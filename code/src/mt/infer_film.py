"""Generate test predictions from a saved FiLM checkpoint (best_film.pt).

Usage (from code/):
    python -m src.mt.infer_film
    python -m src.eval_pipeline --preds outputs/preds_film.jsonl --out outputs/eval_film.json
"""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoTokenizer

from src.mt.train_film import (
    LEVELS,
    MODEL_NAME,
    NLLBWithFiLM,
    TEST_FILE,
    generate_test,
    load_jsonl,
)

CKPT_PATH = Path("outputs/mt_film/best_film.pt")
PREDS_FILE = Path("outputs/preds_film.jsonl")
MAX_LEN = 128


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, src_lang="rus_Cyrl", tgt_lang="eng_Latn"
    )

    model = NLLBWithFiLM(MODEL_NAME, num_levels=len(LEVELS)).to(device)
    model.backbone.config.forced_bos_token_id = tokenizer.convert_tokens_to_ids(
        "eng_Latn"
    )
    model.load_state_dict(torch.load(CKPT_PATH, map_location=device))
    model.eval()

    test_rows = load_jsonl(TEST_FILE)
    generate_test(model, tokenizer, test_rows, device, PREDS_FILE, max_len=MAX_LEN)


if __name__ == "__main__":
    main()
