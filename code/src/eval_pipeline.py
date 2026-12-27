"""Standalone evaluation pipeline for Controlled MT predictions.

Input JSONL format:
{"src": "...", "ref": "...", "hyp": "...", "target_level": "B1"}

Usage (from code/):
    python -m src.eval_pipeline --preds outputs/preds_zeroshot.jsonl --out outputs/eval_zeroshot.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import sacrebleu
from wordfreq import zipf_frequency

LEVELS = ["A2", "B1", "B2", "C1", "C2"]
_WORD_RE = re.compile(r"[A-Za-z']+")
_VOWEL_RE = re.compile(r"[aeiouyAEIOUY]+")


def text_features(text: str) -> Dict[str, float]:
    words = _WORD_RE.findall(text)
    if not words:
        return {
            "num_words": 0.0,
            "mean_zipf": 0.0,
            "rare_ratio": 0.0,
            "ttr": 0.0,
            "fkgl": 0.0,
        }
    low = [w.lower() for w in words]
    zipfs = [zipf_frequency(w, "en") for w in low]
    sents = max(1, len([s for s in re.split(r"[.!?]+", text) if s.strip()]))
    syls = sum(
        max(
            1,
            len(_VOWEL_RE.findall(w))
            - (1 if w.endswith("e") and len(_VOWEL_RE.findall(w)) > 1 else 0),
        )
        for w in low
    )
    fkgl = 0.39 * (len(words) / sents) + 11.8 * (syls / len(words)) - 15.59
    return {
        "num_words": float(len(words)),
        "mean_zipf": float(sum(zipfs) / len(zipfs)),
        "rare_ratio": float(sum(1 for z in zipfs if z < 4.0) / len(zipfs)),
        "ttr": float(len(set(low)) / len(low)),
        "fkgl": float(max(0.0, fkgl)),
    }


def complexity_score(f: Dict[str, float]) -> float:
    zipf_hard = max(0.0, min(1.0, (6.3 - f["mean_zipf"]) / 1.8))
    rare_norm = max(0.0, min(1.0, f["rare_ratio"] / 0.30))
    fkgl_norm = max(0.0, min(1.0, f["fkgl"] / 12.0))
    len_norm = max(0.0, min(1.0, f["num_words"] / 60.0))
    return 0.40 * zipf_hard + 0.25 * rare_norm + 0.25 * fkgl_norm + 0.10 * len_norm


def assign_level_from_thresholds(score: float, thresholds: List[float]) -> int:
    for i, thr in enumerate(thresholds):
        if score <= thr:
            return i
    return len(LEVELS) - 1


def load_train_thresholds(train_path: Path) -> List[float]:
    scores = sorted(
        json.loads(l)["complexity_score"]
        for l in train_path.open(encoding="utf-8")
        if l.strip()
    )
    n = len(scores)
    return [scores[(n * i) // len(LEVELS)] for i in range(1, len(LEVELS))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preds", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--train-file", type=str, default="data/processed/train.jsonl")
    parser.add_argument("--with-comet", action="store_true")
    parser.add_argument("--with-cometkiwi", action="store_true")
    parser.add_argument("--gpus", type=int, default=1)
    args = parser.parse_args()

    rows = [json.loads(l) for l in Path(args.preds).open(encoding="utf-8") if l.strip()]
    srcs = [r["src"] for r in rows]
    refs = [r["ref"] for r in rows]
    hyps = [r["hyp"] for r in rows]
    lvls = [r["target_level"] for r in rows]

    bleu = float(sacrebleu.corpus_bleu(hyps, [refs]).score)
    chrf = float(sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score)
    mt_metrics: Dict[str, float] = {"bleu": round(bleu, 2), "chrf_pp": round(chrf, 2)}

    if args.with_comet or args.with_cometkiwi:
        from comet import download_model, load_from_checkpoint

        if args.with_comet:
            m = load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))
            data = [{"src": s, "mt": h, "ref": r} for s, h, r in zip(srcs, hyps, refs)]
            mt_metrics["comet"] = round(
                float(m.predict(data, batch_size=16, gpus=args.gpus).system_score), 4
            )
        if args.with_cometkiwi:
            m = load_from_checkpoint(download_model("Unbabel/wmt22-cometkiwi-da"))
            data = [{"src": s, "mt": h} for s, h in zip(srcs, hyps)]
            mt_metrics["cometkiwi"] = round(
                float(m.predict(data, batch_size=16, gpus=args.gpus).system_score), 4
            )

    thresholds = load_train_thresholds(Path(args.train_file))
    lvl_to_id = {l: i for i, l in enumerate(LEVELS)}
    y_true = np.array([lvl_to_id[l] for l in lvls])
    feats = [text_features(h) for h in hyps]
    scores = [complexity_score(f) for f in feats]
    y_pred = np.array([assign_level_from_thresholds(s, thresholds) for s in scores])
    diffs = np.abs(y_true - y_pred)

    per_level = {}
    for idx, lvl in enumerate(LEVELS):
        mask = y_true == idx
        if not np.any(mask):
            continue
        idxs = np.where(mask)[0]
        per_level[lvl] = {
            "n": int(len(idxs)),
            "acc": round(float(np.mean(y_pred[idxs] == idx)), 4),
            "mae": round(float(np.mean(diffs[idxs])), 4),
            "score": round(float(np.mean([scores[i] for i in idxs])), 3),
            "zipf": round(float(np.mean([feats[i]["mean_zipf"] for i in idxs])), 3),
            "fkgl": round(float(np.mean([feats[i]["fkgl"] for i in idxs])), 2),
        }

    report = {
        "num_samples": len(rows),
        "mt": mt_metrics,
        "cefr": {
            "acc": round(float(np.mean(y_true == y_pred)), 4),
            "acc_within_1": round(float(np.mean(diffs <= 1)), 4),
            "mae": round(float(np.mean(diffs)), 4),
            "per_level": per_level,
        },
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
