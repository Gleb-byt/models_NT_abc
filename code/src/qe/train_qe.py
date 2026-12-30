"""Reference-free Quality Estimation model: XLM-RoBERTa-base + Regression Head.

Usage (from code/):
    python -m src.qe.train_qe --config en-de --epochs 3 --batch-size 16
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from scipy.stats import kendalltau, pearsonr, spearmanr
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

MODEL_NAME = "xlm-roberta-base"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_wmt_mlqe(config_name: str) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    ds = load_dataset("wmt/wmt20_mlqe_task1", config_name)

    def convert(split_name: str) -> List[Dict]:
        rows: List[Dict] = []
        for ex in ds[split_name]:
            tr = ex.get("translation", {})
            # Extract source and machine translation dynamically for any pair
            vals = list(tr.values()) if isinstance(tr, dict) else []
            if len(vals) < 2:
                continue
            src, mt = str(vals[0]).strip(), str(vals[1]).strip()
            raw_score = ex.get("z_mean", ex.get("mean", None))
            if raw_score is None or not src or not mt:
                continue
            rows.append({"src": src, "mt": mt, "score": float(raw_score)})
        return rows

    train = convert("train")
    val = convert("validation") if "validation" in ds else []
    test = convert("test") if "test" in ds else val
    # Map z_mean (~[-2.5, 2.5]) to [0, 1] using train statistics
    all_s = np.array([r["score"] for r in train], dtype=np.float32)
    lo, hi = float(np.percentile(all_s, 1)), float(np.percentile(all_s, 99))
    span = max(1e-6, hi - lo)
    for split in (train, val, test):
        for r in split:
            r["score"] = float(np.clip((r["score"] - lo) / span, 0.0, 1.0))
    return train, val, test


class QEDataset(Dataset):
    def __init__(self, rows: List[Dict]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict:
        return self.rows[idx]


def make_collate_fn(tokenizer, max_len: int):
    def collate(batch: List[Dict]) -> Dict[str, torch.Tensor]:
        enc = tokenizer(
            [b["src"] for b in batch],
            [b["mt"] for b in batch],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_len,
        )
        if "score" in batch[0]:
            enc["labels"] = torch.tensor([b["score"] for b in batch], dtype=torch.float)
        return enc

    return collate


class XLMRQualityEstimator(nn.Module):
    def __init__(self, model_name: str = MODEL_NAME, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = int(self.encoder.config.hidden_size)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.head(pooled).squeeze(-1)


@torch.inference_mode()
def predict_scores(
    model: XLMRQualityEstimator, loader: DataLoader, device: str, use_amp: bool
) -> np.ndarray:
    model.eval()
    preds: List[float] = []
    for batch in loader:
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        with torch.amp.autocast("cuda", enabled=use_amp):
            p = model(ids, mask)
        preds.extend(p.float().cpu().tolist())
    return np.array(preds, dtype=np.float32)


def correlations(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "spearman": round(float(spearmanr(y_true, y_pred).statistic), 4),
        "pearson": round(float(pearsonr(y_true, y_pred).statistic), 4),
        "kendall": round(float(kendalltau(y_true, y_pred).statistic), 4),
        "rmse": round(float(np.sqrt(np.mean((y_true - y_pred) ** 2))), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=str, default="en-de", help="wmt20_mlqe_task1 config"
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="outputs/qe_xlmr")
    parser.add_argument("--eval-mt-preds", type=str, default="outputs/preds_film.jsonl")
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"

    print(f"Loading wmt/wmt20_mlqe_task1 ({args.config}) ...")
    train_rows, val_rows, test_rows = load_wmt_mlqe(args.config)
    print(
        f"Splits: train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)}"
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    collate = make_collate_fn(tokenizer, args.max_len)
    tr_loader = DataLoader(
        QEDataset(train_rows),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
    )
    va_loader = DataLoader(
        QEDataset(val_rows),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate,
    )
    te_loader = DataLoader(
        QEDataset(test_rows),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate,
    )

    model = XLMRQualityEstimator(MODEL_NAME).to(device)
    criterion = nn.HuberLoss(delta=0.15)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = math.ceil(len(tr_loader)) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(0.1 * total_steps), total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "best_qe.pt"

    val_y = np.array([r["score"] for r in val_rows], dtype=np.float32)
    test_y = np.array([r["score"] for r in test_rows], dtype=np.float32)
    best_spearman = -1.0
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        pbar = tqdm(tr_loader, desc=f"QE Epoch {ep}/{args.epochs}")
        for step, batch in enumerate(pbar, start=1):
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            y = batch["labels"].to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = model(ids, mask)
                loss = criterion(pred, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += float(loss.item())
            pbar.set_postfix(loss=f"{running / step:.4f}")

        val_pred = predict_scores(model, va_loader, device, use_amp)
        val_corr = correlations(val_y, val_pred)
        print(f"Epoch {ep}: val={val_corr}")
        if val_corr["spearman"] > best_spearman:
            best_spearman = val_corr["spearman"]
            torch.save(model.state_dict(), ckpt_path)
            print(f"  -> Saved best QE checkpoint (spearman={best_spearman:.4f})")

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    test_pred = predict_scores(model, te_loader, device, use_amp)
    test_corr = correlations(test_y, test_pred)

    report: Dict = {
        "dataset": f"wmt/wmt20_mlqe_task1:{args.config}",
        "train_time_sec": round(time.time() - t0, 1),
        "best_val_spearman": round(best_spearman, 4),
        "test": test_corr,
    }

    # Optional diagnostic: check QE score distribution across A2..C2 on our MT predictions
    mt_preds_path = Path(args.eval_mt_preds)
    if mt_preds_path.exists():
        mt_rows = [
            json.loads(l) for l in mt_preds_path.open(encoding="utf-8") if l.strip()
        ]
        mt_items = [{"src": r["src"], "mt": r["hyp"]} for r in mt_rows]
        mt_loader = DataLoader(
            QEDataset(mt_items),
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate,
        )
        mt_scores = predict_scores(model, mt_loader, device, use_amp)
        by_lvl: Dict[str, List[float]] = defaultdict(list)
        for r, s in zip(mt_rows, mt_scores):
            by_lvl[r["target_level"]].append(float(s))
        report["mt_preds_qe_by_level"] = {
            lvl: round(float(np.mean(by_lvl[lvl])), 4)
            for lvl in ["A2", "B1", "B2", "C1", "C2"]
            if lvl in by_lvl
        }

    (out_dir / "eval_qe.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print("\nQE Report:", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
