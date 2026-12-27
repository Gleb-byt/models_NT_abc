"""Align parallel RU and EN books using LaBSE embeddings and label CEFR levels.

Usage (from code/):
    pip install sentence-transformers
    python -m src.data_prep.align_books \
        --src-file data/raw/book_ru.txt \
        --tgt-file data/raw/book_en.txt \
        --output data/raw/aligned_book.jsonl \
        --unit sentence \
        --min-sim 0.72
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

from src.data_prep.cefr_labeler import CEFRLabeler, tokenize_words

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+(?=[A-ZА-ЯЁ\"'«—])")
_WHITESPACE_RE = re.compile(r"\s+")


def split_book_text(
    text: str,
    unit: str = "sentence",
    min_words: int = 4,
    max_words: int = 60,
) -> List[str]:
    """Split raw book text into cleaned sentences or paragraphs."""
    # Split into paragraphs first so sentence splitting respects paragraph breaks
    raw_paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
    chunks: List[str] = []

    for para in raw_paragraphs:
        para_clean = _WHITESPACE_RE.sub(" ", para).strip()
        if unit == "paragraph":
            candidates = [para_clean]
        else:
            candidates = [s.strip() for s in _SENT_SPLIT_RE.split(para_clean) if s.strip()]

        for c in candidates:
            wc = len(tokenize_words(c))
            if min_words <= wc <= max_words:
                chunks.append(c)

    return chunks


def encode_texts(texts: List[str], model_name: str, batch_size: int = 64) -> np.ndarray:
    """Encode texts into L2-normalized multilingual embeddings."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    emb = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return emb.astype(np.float32)


def monotonic_align_dp(
    src_emb: np.ndarray,
    tgt_emb: np.ndarray,
    gap_penalty: float = -0.15,
    band_ratio: float = 0.12,
    min_band: int = 40,
) -> List[Tuple[int, int, float]]:
    """Banded monotonic 1-to-1 alignment via dynamic programming.

    Allows skipping unmatched sentences on either side (gap_penalty) while
    constraining search around the diagonal for speed on long books.
    """
    n, m = src_emb.shape[0], tgt_emb.shape[0]
    if n == 0 or m == 0:
        return []

    band = max(min_band, int(max(n, m) * band_ratio))
    neg_inf = -1e9

    # Store sparse DP states per row using dicts to keep memory low on long books
    dp: List[Dict[int, float]] = [{} for _ in range(n + 1)]
    bt: List[Dict[int, int]] = [{} for _ in range(n + 1)]  # 0: diag, 1: skip src, 2: skip tgt

    dp[0][0] = 0.0
    for j in range(1, min(m, band) + 1):
        dp[0][j] = j * gap_penalty
        bt[0][j] = 2

    for i in range(1, n + 1):
        center = int(round(i * (m / n)))
        j_start = max(0, center - band)
        j_end = min(m, center + band)

        # Precompute similarities for the active window in row i-1
        if j_end > 0:
            win_lo = max(0, j_start - 1)
            sims = tgt_emb[win_lo:j_end] @ src_emb[i - 1]
        else:
            win_lo = 0
            sims = np.empty(0, dtype=np.float32)

        for j in range(j_start, j_end + 1):
            best = neg_inf
            move = -1

            if j in dp[i - 1]:
                cand = dp[i - 1][j] + gap_penalty
                if cand > best:
                    best, move = cand, 1

            if (j - 1) in dp[i]:
                cand = dp[i][j - 1] + gap_penalty
                if cand > best:
                    best, move = cand, 2

            if j > 0 and (j - 1) in dp[i - 1]:
                sim = float(sims[(j - 1) - win_lo])
                cand = dp[i - 1][j - 1] + sim
                if cand > best:
                    best, move = cand, 0

            if move != -1:
                dp[i][j] = best
                bt[i][j] = move

    # Backtrack from the best reachable end state
    end_j = m if m in dp[n] else max(dp[n], key=dp[n].get)
    i, j = n, end_j
    pairs: List[Tuple[int, int, float]] = []
    while i > 0 or j > 0:
        move = bt[i].get(j, 1 if i > 0 else 2)
        if move == 0:
            sim = float(src_emb[i - 1] @ tgt_emb[j - 1])
            pairs.append((i - 1, j - 1, sim))
            i -= 1
            j -= 1
        elif move == 1:
            i -= 1
        else:
            j -= 1

    pairs.reverse()
    return pairs


def align_and_label(
    src_texts: List[str],
    tgt_texts: List[str],
    model_name: str,
    min_sim: float,
    book_level: Optional[str] = None,
    hf_cefr_model: Optional[str] = None,
) -> List[Dict]:
    print(f"Encoding {len(src_texts)} SRC chunks and {len(tgt_texts)} TGT chunks with {model_name} ...")
    src_emb = encode_texts(src_texts, model_name=model_name)
    tgt_emb = encode_texts(tgt_texts, model_name=model_name)

    aligned = monotonic_align_dp(src_emb, tgt_emb)
    print(f"Raw aligned pairs: {len(aligned)}")

    labeler = CEFRLabeler(lang="en", hf_model_name=hf_cefr_model)
    records: List[Dict] = []

    for si, ti, sim in tqdm(aligned, desc="Filtering & labeling"):
        if sim < min_sim:
            continue
        src = src_texts[si]
        tgt = tgt_texts[ti]
        pred = labeler.predict_one(tgt)
        records.append(
            {
                "src": src,
                "tgt": tgt,
                "align_sim": round(sim, 4),
                "cefr_level": pred.level,
                "cefr_confidence": round(pred.confidence, 4),
                "book_cefr_level": book_level,  # optional ground-truth label from book cover
                "features": {k: round(v, 4) for k, v in pred.features.items()},
            }
        )

    print(f"Kept {len(records)} pairs with similarity >= {min_sim}.")
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-file", type=str, required=True, help="Russian book .txt file")
    parser.add_argument("--tgt-file", type=str, required=True, help="English book .txt file")
    parser.add_argument("--output", type=str, required=True, help="Output JSONL file")
    parser.add_argument("--unit", choices=["sentence", "paragraph"], default="sentence")
    parser.add_argument("--model", type=str, default="sentence-transformers/LaBSE")
    parser.add_argument("--min-sim", type=float, default=0.72)
    parser.add_argument("--min-words", type=int, default=4)
    parser.add_argument("--max-words", type=int, default=60)
    parser.add_argument("--book-level", type=str, default=None, help="Optional cover CEFR level (e.g. B1)")
    parser.add_argument("--hf-cefr-model", type=str, default=None)
    args = parser.parse_args()

    src_raw = Path(args.src_file).read_text(encoding="utf-8")
    tgt_raw = Path(args.tgt_file).read_text(encoding="utf-8")

    src_chunks = split_book_text(src_raw, args.unit, args.min_words, args.max_words)
    tgt_chunks = split_book_text(tgt_raw, args.unit, args.min_words, args.max_words)

    records = align_and_label(
        src_texts=src_chunks,
        tgt_texts=tgt_chunks,
        model_name=args.model,
        min_sim=args.min_sim,
        book_level=args.book_level,
        hf_cefr_model=args.hf_cefr_model,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()