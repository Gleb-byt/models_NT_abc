"""Generate Russian source text for EN-only books using NLLB-200.

Standalone script (no local sibling imports required).

Usage (from code/):
    python -m src.data_prep.backtranslate_books \
        --tgt-file data/raw/books/A2/wizard_of_oz_en.txt \
        --book-level A2 \
        --output data/raw/aligned_A2.jsonl \
        --max-chunks 800 \
        --num-beams 1 \
        --batch-size 16
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Dict, List

import torch
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from wordfreq import zipf_frequency

_WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁё']+")
_VOWEL_GROUP_RE = re.compile(r"[aeiouyAEIOUY]+")
_WS_RE = re.compile(r"\s+")
_GUT_START_RE = re.compile(
    r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S
)
_GUT_END_RE = re.compile(
    r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S
)

LEVEL_ORDER = ["A2", "B1", "B2", "C1", "C2"]


def strip_gutenberg(text: str) -> str:
    start_m = _GUT_START_RE.search(text)
    if start_m:
        text = text[start_m.end() :]
    end_m = _GUT_END_RE.search(text)
    if end_m:
        text = text[: end_m.start()]
    return text.strip()


def tokenize_words(text: str) -> List[str]:
    return _WORD_RE.findall(text)


def count_syllables(word: str) -> int:
    w = word.lower()
    count = len(_VOWEL_GROUP_RE.findall(w))
    if w.endswith("e") and count > 1:
        count -= 1
    return max(1, count)


def compute_text_features(text: str, lang: str = "en") -> Dict[str, float]:
    words = tokenize_words(text)
    if not words:
        return {
            "num_words": 0.0,
            "mean_zipf": 0.0,
            "rare_ratio": 0.0,
            "ttr": 0.0,
            "fkgl": 0.0,
        }

    low = [w.lower() for w in words]
    zipfs = [zipf_frequency(w, lang) for w in low]
    sentences = max(1, len([s for s in re.split(r"[.!?]+", text) if s.strip()]))
    syllables = sum(count_syllables(w) for w in low)
    fkgl = 0.39 * (len(words) / sentences) + 11.8 * (syllables / len(words)) - 15.59

    return {
        "num_words": float(len(words)),
        "mean_zipf": float(sum(zipfs) / len(zipfs)),
        "rare_ratio": float(sum(1 for z in zipfs if z < 4.0) / len(zipfs)),
        "ttr": float(len(set(low)) / len(low)),
        "fkgl": float(max(0.0, fkgl)),
    }


def split_paragraphs(text: str, min_words: int, max_words: int) -> List[str]:
    text = strip_gutenberg(text)
    raw_paras = re.split(r"\n\s*\n+", text)
    chunks: List[str] = []
    for p in raw_paras:
        clean = _WS_RE.sub(" ", p).strip()
        wc = len(tokenize_words(clean))
        if min_words <= wc <= max_words:
            chunks.append(clean)
    return chunks


@torch.inference_mode()
def backtranslate_batch(
    texts: List[str],
    model_name: str,
    batch_size: int = 16,
    max_length: int = 128,
    num_beams: int = 1,
) -> List[str]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(
        f"Using device: {device} (dtype={dtype}), chunks={len(texts)}, beams={num_beams}"
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name, src_lang="eng_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, torch_dtype=dtype).to(
        device
    )
    model.eval()

    forced_bos_id = tokenizer.convert_tokens_to_ids("rus_Cyrl")
    outputs: List[str] = []

    for start in tqdm(
        range(0, len(texts), batch_size), desc="Back-translating EN -> RU"
    ):
        batch = texts[start : start + batch_size]
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(device)
        gen = model.generate(
            **enc,
            forced_bos_token_id=forced_bos_id,
            max_new_tokens=max_length,
            num_beams=num_beams,
        )
        outputs.extend(
            [s.strip() for s in tokenizer.batch_decode(gen, skip_special_tokens=True)]
        )

    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tgt-file", type=str, required=True)
    parser.add_argument("--book-level", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--model", type=str, default="facebook/nllb-200-distilled-600M")
    parser.add_argument("--min-words", type=int, default=10)
    parser.add_argument("--max-words", type=int, default=80)
    parser.add_argument(
        "--max-chunks", type=int, default=800, help="0 = use all paragraphs"
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_en = Path(args.tgt_file).read_text(encoding="utf-8")
    en_chunks = split_paragraphs(raw_en, args.min_words, args.max_words)
    print(f"Found {len(en_chunks)} valid paragraphs in {args.tgt_file}.")

    if args.max_chunks > 0 and len(en_chunks) > args.max_chunks:
        rng = random.Random(args.seed)
        en_chunks = rng.sample(en_chunks, args.max_chunks)
        print(f"Sampled {len(en_chunks)} paragraphs (--max-chunks {args.max_chunks}).")

    ru_chunks = backtranslate_batch(
        en_chunks,
        model_name=args.model,
        batch_size=args.batch_size,
        num_beams=args.num_beams,
    )

    level = args.book_level.upper()
    level_id = LEVEL_ORDER.index(level)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as f:
        for src_ru, tgt_en in zip(ru_chunks, en_chunks):
            feats = compute_text_features(tgt_en, lang="en")
            src_words = max(1, len(tokenize_words(src_ru)))
            length_ratio = feats["num_words"] / src_words
            mean_zipf_norm = max(0.0, min(1.0, (feats["mean_zipf"] - 2.0) / 5.0))
            rec: Dict = {
                "src": src_ru,
                "tgt": tgt_en,
                "cefr_level": level,
                "level_id": level_id,
                "complexity_feats": [round(length_ratio, 4), round(mean_zipf_norm, 4)],
                "features": {k: round(v, 4) for k, v in feats.items()},
                "source_file": Path(args.tgt_file).name,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Saved {len(en_chunks)} pairs to {out_path}")


if __name__ == "__main__":
    main()
