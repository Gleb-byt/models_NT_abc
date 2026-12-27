"""Merge aligned book JSONL files, re-bin into balanced monotonic CEFR levels,
and create leak-free group splits (by src text).

Usage (from code/):
    python -m src.data_prep.prepare_splits
"""

from __future__ import annotations

import glob
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

LEVELS = ["A2", "B1", "B2", "C1", "C2"]


def compute_complexity(feats: Dict[str, float]) -> float:
    """Continuous complexity score in [0, 1] (higher = harder text)."""
    zipf_hard = max(0.0, min(1.0, (6.3 - feats["mean_zipf"]) / 1.8))
    rare_norm = max(0.0, min(1.0, feats["rare_ratio"] / 0.30))
    fkgl_norm = max(0.0, min(1.0, feats["fkgl"] / 12.0))
    len_norm = max(0.0, min(1.0, feats["num_words"] / 60.0))
    return 0.40 * zipf_hard + 0.25 * rare_norm + 0.25 * fkgl_norm + 0.10 * len_norm


def load_and_dedup(pattern: str) -> List[Dict]:
    seen = set()
    rows: List[Dict] = []
    for fp in sorted(glob.glob(pattern)):
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                key = (r["src"].strip().lower(), r["tgt"].strip().lower())
                if key in seen or not r["src"].strip() or not r["tgt"].strip():
                    continue
                seen.add(key)
                r["book_level"] = r.get("cefr_level")
                r["complexity_score"] = round(compute_complexity(r["features"]), 5)
                rows.append(r)
    return rows


def assign_quantile_levels(rows: List[Dict]) -> None:
    """Sort by complexity_score and split into 5 balanced CEFR bins."""
    rows.sort(key=lambda r: r["complexity_score"])
    n = len(rows)
    k = len(LEVELS)
    for i, r in enumerate(rows):
        level_id = min(k - 1, (i * k) // n)
        r["level_id"] = level_id
        r["cefr_level"] = LEVELS[level_id]


def group_split(
    rows: List[Dict],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Split strictly by unique src text to prevent data leakage."""
    groups: Dict[str, List[Dict]] = defaultdict(list)
    for r in rows:
        groups[r["src"]].append(r)

    keys = sorted(groups.keys())
    random.Random(seed).shuffle(keys)
    n = len(keys)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train, val, test = [], [], []
    for i, key in enumerate(keys):
        if i < n_train:
            train.extend(groups[key])
        elif i < n_train + n_val:
            val.extend(groups[key])
        else:
            test.extend(groups[key])
    return train, val, test


def write_jsonl(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    rows = load_and_dedup("data/raw/aligned_*.jsonl")
    assign_quantile_levels(rows)
    train, val, test = group_split(rows)

    out_dir = Path("data/processed")
    write_jsonl(out_dir / "train.jsonl", train)
    write_jsonl(out_dir / "val.jsonl", val)
    write_jsonl(out_dir / "test.jsonl", test)

    level_stats = {}
    print("\nLevel |   n | score | words |  zipf |  rare |  fkgl")
    print("-" * 52)
    for lvl in LEVELS:
        sub = [r for r in rows if r["cefr_level"] == lvl]
        st = {
            "n": len(sub),
            "score": round(statistics.mean(r["complexity_score"] for r in sub), 3),
            "words": round(statistics.mean(r["features"]["num_words"] for r in sub), 1),
            "zipf": round(statistics.mean(r["features"]["mean_zipf"] for r in sub), 3),
            "rare": round(statistics.mean(r["features"]["rare_ratio"] for r in sub), 3),
            "fkgl": round(statistics.mean(r["features"]["fkgl"] for r in sub), 2),
        }
        level_stats[lvl] = st
        print(
            f"  {lvl}  | {st['n']:3d} | {st['score']:.3f} | {st['words']:5.1f} | "
            f"{st['zipf']:.3f} | {st['rare']:.3f} | {st['fkgl']:5.2f}"
        )

    summary = {
        "total": len(rows),
        "splits": {"train": len(train), "val": len(val), "test": len(test)},
        "level_stats": level_stats,
        "train_levels": dict(Counter(r["cefr_level"] for r in train)),
        "val_levels": dict(Counter(r["cefr_level"] for r in val)),
        "test_levels": dict(Counter(r["cefr_level"] for r in test)),
    }
    (out_dir / "stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSaved train/val/test.jsonl and stats.json to data/processed/")


if __name__ == "__main__":
    main()
