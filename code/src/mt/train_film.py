"""Custom Controlled MT architecture: NLLB-200 + Layer-wise FiLM + Aux CEFR Loss.

Two-stage training optimized for 8 GB VRAM:
  Stage 1 (warmup_epochs): train only LevelEmbedding + FiLM + AuxHead.
  Stage 2 (joint_epochs):  unfreeze decoder (encoder stays frozen) and train jointly.

Usage (from code/):
    python -m src.mt.train_film
    python -m src.eval_pipeline --preds outputs/preds_film.jsonl --out outputs/eval_film.json

Ablation without Aux CEFR Loss:
    python -m src.mt.train_film --aux-weight 0.0 --out-dir outputs/mt_film_noaux --preds-file outputs/preds_film_noaux.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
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


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> List[Dict]:
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


class CEFRDataset(Dataset):
    def __init__(self, rows: List[Dict]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict:
        r = self.rows[idx]
        return {"src": r["src"], "tgt": r["tgt"], "level_id": int(r["level_id"])}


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
        enc["level_id"] = torch.tensor([b["level_id"] for b in batch], dtype=torch.long)
        return enc

    return collate


class FiLMGenerator(nn.Module):
    """Generates per-layer (gamma, beta) modulation parameters from level_id."""

    def __init__(
        self, num_levels: int, num_layers: int, d_model: int, emb_dim: int = 64
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.d_model = d_model
        # +1 reserved slot for optional level dropout (<UNK_LEVEL>)
        self.level_emb = nn.Embedding(num_levels + 1, emb_dim)
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, emb_dim * 2),
            nn.GELU(),
            nn.Linear(emb_dim * 2, num_layers * 2 * d_model),
        )
        # Identity initialization: gamma = 1, beta = 0 at start of training
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, level_id: torch.Tensor) -> torch.Tensor:
        e = self.level_emb(level_id)
        out = self.mlp(e).view(-1, self.num_layers, 2, self.d_model)
        return out


class NLLBWithFiLM(nn.Module):
    """NLLB-200 wrapped with decoder-layer FiLM modulation and Aux CEFR head."""

    def __init__(
        self,
        model_name: str,
        num_levels: int = 5,
        emb_dim: int = 64,
        level_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.backbone = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        cfg = self.backbone.config
        self.num_levels = num_levels
        self.unk_level_id = num_levels
        self.level_dropout = level_dropout
        self.d_model = int(cfg.d_model)
        self.num_dec_layers = int(cfg.decoder_layers)

        self.film = FiLMGenerator(
            num_levels, self.num_dec_layers, self.d_model, emb_dim=emb_dim
        )
        self.aux_head = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(self.d_model, num_levels),
        )
        self.ce_loss = nn.CrossEntropyLoss()

        self._active_film: Optional[torch.Tensor] = None
        self._hooks = []
        for idx, layer in enumerate(self.backbone.model.decoder.layers):
            self._hooks.append(layer.register_forward_hook(self._make_hook(idx)))

    def _make_hook(self, layer_idx: int):
        def hook(_module, _inp, output):
            if self._active_film is None:
                return output
            hidden = output[0] if isinstance(output, tuple) else output
            gamma = 1.0 + self._active_film[:, layer_idx, 0, :].unsqueeze(1).to(
                hidden.dtype
            )
            beta = self._active_film[:, layer_idx, 1, :].unsqueeze(1).to(hidden.dtype)
            # During beam search, batch may be expanded by num_beams
            if (
                gamma.shape[0] != hidden.shape[0]
                and hidden.shape[0] % gamma.shape[0] == 0
            ):
                repeat = hidden.shape[0] // gamma.shape[0]
                gamma = gamma.repeat_interleave(repeat, dim=0)
                beta = beta.repeat_interleave(repeat, dim=0)
            mod = gamma * hidden + beta
            if isinstance(output, tuple):
                return (mod,) + output[1:]
            return mod

        return hook

    def _prepare_film(self, level_id: torch.Tensor, apply_dropout: bool) -> None:
        if apply_dropout and self.training and self.level_dropout > 0:
            drop_mask = (
                torch.rand_like(level_id, dtype=torch.float) < self.level_dropout
            )
            lvl_in = torch.where(
                drop_mask, torch.full_like(level_id, self.unk_level_id), level_id
            )
        else:
            lvl_in = level_id
        self._active_film = self.film(lvl_in)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        level_id: torch.Tensor,
        aux_weight: float = 0.2,
    ) -> Dict[str, torch.Tensor]:
        self._prepare_film(level_id, apply_dropout=True)
        try:
            out = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                output_hidden_states=True,
            )
            mt_loss = out.loss
            # Mean-pool final decoder hidden states over valid target tokens for Aux CEFR loss
            dec_h = out.decoder_hidden_states[-1]
            mask = (labels != -100).unsqueeze(-1).to(dec_h.dtype)
            pooled = (dec_h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            aux_logits = self.aux_head(pooled)
            aux_loss = self.ce_loss(aux_logits, level_id)
            total_loss = mt_loss + aux_weight * aux_loss
            return {"loss": total_loss, "mt_loss": mt_loss, "aux_loss": aux_loss}
        finally:
            self._active_film = None

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        level_id: torch.Tensor,
        **gen_kwargs,
    ):
        self._prepare_film(level_id, apply_dropout=False)
        try:
            return self.backbone.generate(
                input_ids=input_ids, attention_mask=attention_mask, **gen_kwargs
            )
        finally:
            self._active_film = None


@torch.inference_mode()
def evaluate(
    model: NLLBWithFiLM,
    loader: DataLoader,
    device: str,
    use_amp: bool,
    aux_weight: float,
) -> Dict[str, float]:
    model.eval()
    mt_sum, aux_sum, steps = 0.0, 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.amp.autocast("cuda", enabled=use_amp):
            res = model(**batch, aux_weight=aux_weight)
        mt_sum += float(res["mt_loss"].item())
        aux_sum += float(res["aux_loss"].item())
        steps += 1
    return {"mt_loss": mt_sum / max(1, steps), "aux_loss": aux_sum / max(1, steps)}


@torch.inference_mode()
def generate_test(
    model: NLLBWithFiLM,
    tokenizer,
    rows: List[Dict],
    device: str,
    out_path: Path,
    max_len: int,
) -> None:
    model.eval()
    forced_bos_id = tokenizer.convert_tokens_to_ids("eng_Latn")
    hyps: List[str] = []
    for i in tqdm(range(0, len(rows), 8), desc="Generating test (FiLM)"):
        chunk = rows[i : i + 8]
        enc = tokenizer(
            [r["src"] for r in chunk],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_len,
        ).to(device)
        lvl_id = torch.tensor(
            [int(r["level_id"]) for r in chunk], dtype=torch.long, device=device
        )
        gen = model.generate(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            level_id=lvl_id,
            forced_bos_token_id=forced_bos_id,
            max_new_tokens=max_len,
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


def set_trainable_stage(model: NLLBWithFiLM, stage: int) -> None:
    for p in model.backbone.parameters():
        p.requires_grad = False
    for p in model.film.parameters():
        p.requires_grad = True
    for p in model.aux_head.parameters():
        p.requires_grad = True

    if stage == 2:
        # Unfreeze decoder + lm_head while keeping encoder frozen for 8 GB VRAM
        for p in model.backbone.model.decoder.parameters():
            p.requires_grad = True
        for p in model.backbone.lm_head.parameters():
            p.requires_grad = True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--joint-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr-new", type=float, default=1e-4)
    parser.add_argument("--lr-decoder", type=float, default=2e-5)
    parser.add_argument("--aux-weight", type=float, default=0.2)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--out-dir", type=str, default="outputs/mt_film")
    parser.add_argument("--preds-file", type=str, default="outputs/preds_film.jsonl")
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, src_lang="rus_Cyrl", tgt_lang="eng_Latn"
    )
    model = NLLBWithFiLM(MODEL_NAME, num_levels=len(LEVELS)).to(device)
    model.backbone.config.forced_bos_token_id = tokenizer.convert_tokens_to_ids(
        "eng_Latn"
    )

    collate = make_collate_fn(tokenizer, args.max_len)
    tr_loader = DataLoader(
        CEFRDataset(load_jsonl(TRAIN_FILE)),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
    )
    va_loader = DataLoader(
        CEFRDataset(load_jsonl(VAL_FILE)),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate,
    )
    test_rows = load_jsonl(TEST_FILE)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "best_film.pt"

    total_params = sum(p.numel() for p in model.parameters())
    best_val_mt = float("inf")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    if use_amp:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    stages = [(1, args.warmup_epochs), (2, args.joint_epochs)]
    trainable_stage2 = 0
    for stage, n_epochs in stages:
        if n_epochs <= 0:
            continue
        set_trainable_stage(model, stage)
        new_params = list(model.film.parameters()) + list(model.aux_head.parameters())
        if stage == 1:
            param_groups = [{"params": new_params, "lr": args.lr_new}]
        else:
            dec_params = [
                p for n, p in model.backbone.named_parameters() if p.requires_grad
            ]
            param_groups = [
                {"params": new_params, "lr": args.lr_new},
                {"params": dec_params, "lr": args.lr_decoder},
            ]
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if stage == 2:
            trainable_stage2 = trainable
        print(
            f"\n=== Stage {stage} ({n_epochs} epoch(s)) | Trainable: {trainable:,} / {total_params:,} ==="
        )

        optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)
        total_steps = math.ceil(len(tr_loader) / args.grad_accum) * n_epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer, int(0.1 * total_steps), total_steps
        )

        for ep in range(1, n_epochs + 1):
            model.train()
            optimizer.zero_grad()
            mt_run, aux_run = 0.0, 0.0
            pbar = tqdm(tr_loader, desc=f"S{stage} E{ep}/{n_epochs}")
            for step, batch in enumerate(pbar, start=1):
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.amp.autocast("cuda", enabled=use_amp):
                    res = model(**batch, aux_weight=args.aux_weight)
                    loss = res["loss"] / args.grad_accum
                scaler.scale(loss).backward()
                mt_run += float(res["mt_loss"].item())
                aux_run += float(res["aux_loss"].item())
                if step % args.grad_accum == 0 or step == len(tr_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
                    scheduler.step()
                pbar.set_postfix(mt=f"{mt_run / step:.3f}", aux=f"{aux_run / step:.3f}")

            val_res = evaluate(model, va_loader, device, use_amp, args.aux_weight)
            print(
                f"  [S{stage} E{ep}] val_mt_loss={val_res['mt_loss']:.4f} | val_aux_loss={val_res['aux_loss']:.4f}"
            )
            if val_res["mt_loss"] < best_val_mt:
                best_val_mt = val_res["mt_loss"]
                torch.save(model.state_dict(), ckpt_path)
                print(
                    f"  -> Saved best FiLM checkpoint (val_mt_loss={best_val_mt:.4f})"
                )

    elapsed = time.time() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if use_amp else 0.0
    stats = {
        "method": "film_aux",
        "aux_weight": args.aux_weight,
        "best_val_mt_loss": round(best_val_mt, 4),
        "train_time_sec": round(elapsed, 1),
        "peak_vram_gb": round(peak_gb, 2),
        "trainable_params_stage2": trainable_stage2,
        "total_params": total_params,
    }
    (out_dir / "train_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    print("\nTrain stats:", json.dumps(stats, indent=2))

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    generate_test(
        model, tokenizer, test_rows, device, Path(args.preds_file), args.max_len
    )


if __name__ == "__main__":
    main()
