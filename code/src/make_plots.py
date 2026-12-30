"""Generate publication-ready figures for report/main.tex.

Usage (from code/):
    python -m src.make_plots
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path("../report/figures")
LEVELS = ["A2", "B1", "B2", "C1", "C2"]

SYSTEMS = [
    ("Zero-shot", "outputs/eval_zeroshot.json", "#7f8c8d", "o"),
    ("Per-level LoRA", "outputs/eval_lora.json", "#e67e22", "s"),
    ("FiLM + Aux (ours)", "outputs/eval_film.json", "#2980b9", "^"),
    ("Control Tokens", "outputs/eval_tokens.json", "#27ae60", "D"),
]


def load_evals():
    data = []
    for name, path, color, marker in SYSTEMS:
        p = Path(path)
        if p.exists():
            data.append(
                (name, json.loads(p.read_text(encoding="utf-8")), color, marker)
            )
    return data


def plot_tradeoff(evals) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for name, d, color, marker in evals:
        x = d["mt"]["bleu"]
        y = d["cefr"]["acc"] * 100.0
        ax.scatter(x, y, s=130, color=color, marker=marker, zorder=3, label=name)
        ax.annotate(
            f"{name}\n({x:.1f}, {y:.1f}%)",
            (x, y),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=8.5,
        )
    ax.set_xlabel("Translation Quality (BLEU)")
    ax.set_ylabel("CEFR Exact Accuracy (%)")
    ax.set_title("Trade-off: Translation Quality vs CEFR Controllability")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.set_xlim(25, 41)
    ax.set_ylim(39, 58)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "tradeoff_bleu_cefr.png", dpi=200)
    plt.close(fig)


def plot_monotonicity_fkgl(evals) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    xs = np.arange(len(LEVELS))
    for name, d, color, marker in evals:
        ys = [d["cefr"]["per_level"][lvl]["fkgl"] for lvl in LEVELS]
        ax.plot(
            xs, ys, marker=marker, linewidth=2.0, markersize=7, color=color, label=name
        )
    ax.set_xticks(xs)
    ax.set_xticklabels(LEVELS)
    ax.set_xlabel("Target CEFR Level")
    ax.set_ylabel("Mean Flesch-Kincaid Grade Level (FKGL)")
    ax.set_title("Readability Monotonicity Across Target CEFR Levels")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "monotonicity_fkgl.png", dpi=200)
    plt.close(fig)


def plot_per_level_acc(evals) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    n = len(evals)
    width = 0.8 / max(1, n)
    xs = np.arange(len(LEVELS))
    for i, (name, d, color, _marker) in enumerate(evals):
        ys = [d["cefr"]["per_level"][lvl]["acc"] * 100.0 for lvl in LEVELS]
        offset = (i - (n - 1) / 2.0) * width
        ax.bar(xs + offset, ys, width=width, color=color, label=name, alpha=0.92)
    ax.set_xticks(xs)
    ax.set_xticklabels(LEVELS)
    ax.set_ylabel("Exact Level Accuracy (%)")
    ax.set_title("CEFR Accuracy by Target Level")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax.legend(ncol=2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "per_level_acc.png", dpi=200)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    evals = load_evals()
    if not evals:
        raise SystemExit("No eval_*.json files found in outputs/.")
    plot_tradeoff(evals)
    plot_monotonicity_fkgl(evals)
    plot_per_level_acc(evals)
    print(f"Saved 3 figures to {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
