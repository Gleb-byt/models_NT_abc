"""Generate Zero-shot NLLB-200 baseline predictions on test.jsonl.

Usage (from code/):
    python -m src.mt.run_zeroshot
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_NAME = "facebook/nllb-200-distilled-600M"
TEST_FILE = Path("data/processed/test.jsonl")
OUT_FILE = Path("outputs/preds_zeroshot.jsonl")
BATCH_SIZE = 8
MAX_LEN = 128


@torch.inference_mode()
def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, src_lang="rus_Cyrl")
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, torch_dtype=dtype).to(
        device
    )
    model.eval()
    forced_bos_id = tokenizer.convert_tokens_to_ids("eng_Latn")

    rows = [json.loads(l) for l in TEST_FILE.open(encoding="utf-8") if l.strip()]
    t0 = time.time()
    hyps = []
    for i in tqdm(range(0, len(rows), BATCH_SIZE), desc="Zero-shot RU -> EN"):
        batch = [r["src"] for r in rows[i : i + BATCH_SIZE]]
        enc = tokenizer(
            batch,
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
        hyps.extend(
            [s.strip() for s in tokenizer.batch_decode(gen, skip_special_tokens=True)]
        )

    elapsed = time.time() - t0
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUT_FILE.open("w", encoding="utf-8") as f:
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
    print(f"Saved {len(hyps)} predictions to {OUT_FILE} in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
