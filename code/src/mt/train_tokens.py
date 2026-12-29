"""Single NLLB-200 controlled by prefix tokens <A2>..<C2>.

Standalone script optimized for 8 GB VRAM (fp16 + gradient accumulation).

Usage (from code/):
    python -m src.mt.train_tokens
    python -m src.eval_pipeline --preds outputs/preds_tokens.jsonl --out outputs/eval_tokens.json
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

MODEL_NAME = "facebook/nllb-200-distilled-600M"
LEVELS = ["A2", "B1", "B2", "C1", "C2"]
CONTROL_TOKENS = [f"<{lvl}>" for lvl in LEVELS]

TRAIN_FILE = Path("data/processed/train.jsonl")
VAL_FILE = Path("data/processed/val.jsonl")
TEST_FILE = Path("data/processed/test.jsonl")
OUT_DIR = Path("outputs/mt_tokens")
PREDS_FILE = Path("outputs/preds_tokens.jsonl")

SEED = 42
EPOCHS = 3
BATCH_SIZE = 4
GRAD_ACCUM = 4
LR = 2e-5
MAX_LEN = 128
LABEL_SMOOTHING = 0.1


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> List[Dict]:
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


class ControlTokenDataset(Dataset):
    def __init__(self, rows: List[Dict], tokenizer, max_len: int = MAX_LEN) -> None:
        self.rows = rows
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict:
        r = self.rows[idx]
        src_text = f"<{r['cefr_level']}> {r['src']}"
        tgt_text = r["tgt"]
        return {"src": src_text, "tgt": tgt_text}


def make_collate_fn(tokenizer, max_len: int):
    def collate(batch: List[Dict]) -> Dict[str, torch.Tensor]:
        srcs = [b["src"] for b in batch]
        tgts = [b["tgt"] for b in batch]
        enc = tokenizer(
            srcs, return_tensors="pt", padding=True, truncation=True, max_length=max_len
        )
        lab = tokenizer(
            text_target=tgts,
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
            loss = model(**batch).loss
        total += float(loss.item())
        steps += 1
    return total / max(1, steps)


@torch.inference_mode()
def generate_test(
    model, tokenizer, rows: List[Dict], device: str, out_path: Path
) -> None:
    model.eval()
    forced_bos_id = tokenizer.convert_tokens_to_ids("eng_Latn")
    hyps: List[str] = []
    for i in tqdm(range(0, len(rows), 8), desc="Generating test (Control Tokens)"):
        batch_rows = rows[i : i + 8]
        srcs = [f"<{r['cefr_level']}> {r['src']}" for r in batch_rows]
        enc = tokenizer(
            srcs, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN
        ).to(device)
        gen = model.generate(
            **enc,
            forced_bos_token_id=forced_bos_id,
            max_new_tokens=MAX_LEN,
            num_beams=4,
        )
        hyps.extend(
            [s.strip() for s in tokenizer.batch_decode(gen, skip_special_tokens=True)]
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r, h in zip(rows, hyps):
            f.write(
                json.dumps(
                    {
                        "src": r["src"],
                        "ref": r["tgt"],
                        "hyp": h,
                        "target_level": r["cefr_level"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(f"Saved predictions to {out_path}")


def main() -> None:
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, src_lang="rus_Cyrl", tgt_lang="eng_Latn"
    )
    tokenizer.add_special_tokens({"additional_special_tokens": CONTROL_TOKENS})

    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    model.resize_token_embeddings(len(tokenizer))
    model.generation_config.forced_bos_token_id = tokenizer.convert_tokens_to_ids(
        "eng_Latn"
    )
    model.to(device)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Device: {device} | Trainable: {trainable_params:,} / {total_params:,}")

    train_rows = load_jsonl(TRAIN_FILE)
    val_rows = load_jsonl(VAL_FILE)
    test_rows = load_jsonl(TEST_FILE)

    collate = make_collate_fn(tokenizer, MAX_LEN)
    train_loader = DataLoader(
        ControlTokenDataset(train_rows, tokenizer),
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate,
    )
    val_loader = DataLoader(
        ControlTokenDataset(val_rows, tokenizer),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = math.ceil(len(train_loader) / GRAD_ACCUM) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(0.1 * total_steps), total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    if use_amp:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        running = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")
        for step, batch in enumerate(pbar, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(**batch)
                loss = out.loss / GRAD_ACCUM
            scaler.scale(loss).backward()
            running += float(out.loss.item())

            if step % GRAD_ACCUM == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
            pbar.set_postfix(loss=f"{running / step:.4f}")

        tr_loss = running / len(train_loader)
        va_loss = eval_loss(model, val_loader, device, use_amp)
        print(f"Epoch {epoch}: train_loss={tr_loss:.4f} | val_loss={va_loss:.4f}")
        if va_loss < best_val:
            best_val = va_loss
            model.save_pretrained(OUT_DIR)
            tokenizer.save_pretrained(OUT_DIR)
            print(f"  -> Saved best checkpoint (val_loss={best_val:.4f})")

    elapsed = time.time() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if use_amp else 0.0
    stats = {
        "method": "control_tokens",
        "epochs": EPOCHS,
        "best_val_loss": round(best_val, 4),
        "train_time_sec": round(elapsed, 1),
        "peak_vram_gb": round(peak_gb, 2),
        "trainable_params": trainable_params,
        "total_params": total_params,
    }
    (OUT_DIR / "train_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    print("Train stats:", json.dumps(stats, indent=2))

    # Reload best checkpoint for test inference
    best_model = AutoModelForSeq2SeqLM.from_pretrained(OUT_DIR).to(device)
    generate_test(best_model, tokenizer, test_rows, device, PREDS_FILE)


if __name__ == "__main__":
    main()
