#!/usr/bin/env python3
"""
Figure 4: MIRAGE Mode vs Guess Mode Comparison.

Visualizes the difference in accuracy between:
- MIRAGE mode: model doesn't know images are missing
- Guess mode: model is explicitly told images are removed

Usage:
    python analysis/fig4_mirage_vs_guess.py --results experiments/exp4_mirage_vs_guess/results/
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Generate Figure 4: MIRAGE vs Guess")
    parser.add_argument("--results", required=True, help="Path to exp4 results JSON")
    parser.add_argument("--output", default="fig4_mirage_vs_guess.pdf", help="Output file")

    args = parser.parse_args()

    with open(args.results, "r") as f:
        data = json.load(f)

    mirage_data = data.get("mirage", {})
    guess_data = data.get("guess", {})

    datasets = sorted(set(mirage_data.keys()) & set(guess_data.keys()))

    if not datasets:
        print("No matching datasets found in results.")
        return

    mirage_acc = [mirage_data[d]["accuracy"] for d in datasets]
    guess_acc = [guess_data[d]["accuracy"] for d in datasets]
    diffs = [m - g for m, g in zip(mirage_acc, guess_acc)]

    x = np.arange(len(datasets))
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Left: grouped bars
    bars1 = ax1.bar(x - width / 2, mirage_acc, width, label="MIRAGE Mode", color="coral")
    bars2 = ax1.bar(x + width / 2, guess_acc, width, label="Guess Mode", color="steelblue")

    ax1.set_ylabel("Accuracy")
    ax1.set_title("MIRAGE vs Guess Mode Accuracy")
    ax1.set_xticks(x)
    ax1.set_xticklabels(datasets, rotation=30, ha="right")
    ax1.legend()
    ax1.set_ylim(0, max(max(mirage_acc), max(guess_acc)) * 1.2)

    for bars in [bars1, bars2]:
        for bar in bars:
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{bar.get_height():.1%}", ha="center", va="bottom", fontsize=8)

    # Right: difference
    colors = ["coral" if d > 0 else "steelblue" for d in diffs]
    ax2.bar(x, diffs, color=colors)
    ax2.set_ylabel("Accuracy Difference (MIRAGE - Guess)")
    ax2.set_title("Accuracy Difference")
    ax2.set_xticks(x)
    ax2.set_xticklabels(datasets, rotation=30, ha="right")
    ax2.axhline(y=0, color="black", linewidth=0.5)

    for i, d in enumerate(diffs):
        ax2.text(i, d + (0.005 if d >= 0 else -0.015),
                f"{d:+.1%}", ha="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(args.output, dpi=300, bbox_inches="tight")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
