"""Per-level LoRA adapters on top of frozen NLLB-200-distilled-600M.

Trains one lightweight LoRA adapter per CEFR level (A2..C2) sequentially,
then generates test predictions using the matching adapter for each example.

Usage (from code/):
    python -m src.mt.train_lora
    python -m src.eval_pipeline --preds outputs/preds_lora.jsonl --out outputs/eval_lora.json
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

MODEL_NAME = "facebook/nllb-200-distilled-600M"
LEVELS = ["A2", "B1", "B2", "C1", "C2"]

TRAIN_FILE = Path("data/processed/train.jsonl")
VAL_FILE = Path("data/processed/val.jsonl")
TEST_FILE = Path("data/processed/test.jsonl")
OUT_DIR = Path("outputs/mt_lora")
PREDS_FILE = Path("outputs/preds_lora.jsonl")

SEED = 42
EPOCHS = 3
BATCH_SIZE = 4
GRAD_ACCUM = 4
LR = 1.5e-4
MAX_LEN = 128

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "out_proj"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> List[Dict]:
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


class PairDataset(Dataset):
    def __init__(self, rows: List[Dict]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict:
        return {"src": self.rows[idx]["src"], "tgt": self.rows[idx]["tgt"]}


def make_collate_fn(tokenizer, max_len: int):
    def collate(batch: List[Dict]) -> Dict[str, torch.Tensor]:
        enc = tokenizer(
            [b["src"] for b in batch],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_len,
        )
        lab = tokenizer(
            text_target=[b["tgt"] for b in batch],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_len,
        )
        labels = lab["input_ids"]
        labels[labels == tokenizer.pad_token_id] = -100
        enc["labels"] = labels
        return enc

    return collate


@torch.inference_mode()
def eval_loss(model, loader, device: str, use_amp: bool) -> float:
    model.eval()
    total, steps = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.amp.autocast("cuda", enabled=use_amp):
            total += float(model(**batch).loss.item())
        steps += 1
    return total / max(1, steps)


def train_one_level(
    level: str,
    train_rows: List[Dict],
    val_rows: List[Dict],
    tokenizer,
    device: str,
    use_amp: bool,
) -> Dict:
    print(
        f"\n=== Training LoRA adapter for level {level} (train={len(train_rows)}, val={len(val_rows)}) ==="
    )
    base = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    base.config.forced_bos_token_id = tokenizer.convert_tokens_to_ids("eng_Latn")
    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=TARGET_MODULES,
    )
    model = get_peft_model(base, lora_cfg).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(
        f"[{level}] Trainable: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)"
    )

    collate = make_collate_fn(tokenizer, MAX_LEN)
    tr_loader = DataLoader(
        PairDataset(train_rows), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate
    )
    va_loader = DataLoader(
        PairDataset(val_rows), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate
    )

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=LR, weight_decay=0.01
    )
    total_steps = math.ceil(len(tr_loader) / GRAD_ACCUM) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(0.1 * total_steps), total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    lvl_dir = OUT_DIR / level
    lvl_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    if use_amp:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        running = 0.0
        for step, batch in enumerate(
            tqdm(tr_loader, desc=f"{level} E{epoch}/{EPOCHS}"), start=1
        ):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(**batch)
                loss = out.loss / GRAD_ACCUM
            scaler.scale(loss).backward()
            running += float(out.loss.item())
            if step % GRAD_ACCUM == 0 or step == len(tr_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

        va_loss = eval_loss(model, va_loader, device, use_amp)
        print(
            f"  [{level}] Epoch {epoch}: train_loss={running / len(tr_loader):.4f} | val_loss={va_loss:.4f}"
        )
        if va_loss < best_val:
            best_val = va_loss
            model.save_pretrained(lvl_dir)

    elapsed = time.time() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if use_amp else 0.0
    del model, base, optimizer, scheduler
    if use_amp:
        torch.cuda.empty_cache()

    return {
        "level": level,
        "best_val_loss": round(best_val, 4),
        "train_time_sec": round(elapsed, 1),
        "peak_vram_gb": round(peak_gb, 2),
        "trainable_params": trainable,
        "total_params": total,
    }


@torch.inference_mode()
def generate_all_levels(test_rows: List[Dict], tokenizer, device: str) -> None:
    forced_bos_id = tokenizer.convert_tokens_to_ids("eng_Latn")
    preds_by_idx: Dict[int, str] = {}

    for lvl in LEVELS:
        idxs = [i for i, r in enumerate(test_rows) if r["cefr_level"] == lvl]
        if not idxs:
            continue
        base = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
        model = PeftModel.from_pretrained(base, OUT_DIR / lvl).to(device)
        model.eval()

        for start in tqdm(range(0, len(idxs), 8), desc=f"Generating test ({lvl})"):
            chunk = idxs[start : start + 8]
            srcs = [test_rows[i]["src"] for i in chunk]
            enc = tokenizer(
                srcs,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_LEN,
            ).to(device)
            gen = model.generate(
                **enc,
                forced_bos_token_id=forced_bos_id,
                max_new_tokens=MAX_LEN,
                num_beams=4,
            )
            decoded = [
                s.strip() for s in tokenizer.batch_decode(gen, skip_special_tokens=True)
            ]
            for i, text in zip(chunk, decoded):
                preds_by_idx[i] = text

        del model, base
        if device == "cuda":
            torch.cuda.empty_cache()

    PREDS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with PREDS_FILE.open("w", encoding="utf-8") as f:
        for i, r in enumerate(test_rows):
            f.write(
                json.dumps(
                    {
                        "src": r["src"],
                        "ref": r["tgt"],
                        "hyp": preds_by_idx[i],
                        "target_level": r["cefr_level"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(f"Saved predictions to {PREDS_FILE}")


def main() -> None:
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, src_lang="rus_Cyrl", tgt_lang="eng_Latn"
    )

    train_all = load_jsonl(TRAIN_FILE)
    val_all = load_jsonl(VAL_FILE)
    test_all = load_jsonl(TEST_FILE)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stats = []
    for lvl in LEVELS:
        tr = [r for r in train_all if r["cefr_level"] == lvl]
        va = [r for r in val_all if r["cefr_level"] == lvl]
        stats.append(train_one_level(lvl, tr, va, tokenizer, device, use_amp))

    summary = {
        "method": "per_level_lora",
        "epochs_per_level": EPOCHS,
        "total_train_time_sec": round(sum(s["train_time_sec"] for s in stats), 1),
        "max_peak_vram_gb": max(s["peak_vram_gb"] for s in stats),
        "trainable_params_per_adapter": stats[0]["trainable_params"],
        "trainable_params_all_5": stats[0]["trainable_params"] * len(LEVELS),
        "per_level": stats,
    }
    (OUT_DIR / "train_stats.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("\nSummary:", json.dumps(summary, indent=2))

    generate_all_levels(test_all, tokenizer, device)


if __name__ == "__main__":
    main()
