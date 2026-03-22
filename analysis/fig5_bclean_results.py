#!/usr/bin/env python3
"""
Figure 5: B-Clean Results.

Visualizes the effect of B-Clean benchmark cleaning:
- Original vs cleaned benchmark sizes
- Accuracy before/after cleaning (with images)

Usage:
    python analysis/fig5_bclean_results.py --stats-dir experiments/exp6_bclean/results/
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Generate Figure 5: B-Clean Results")
    parser.add_argument("--stats-dir", required=True, help="Directory with bclean_stats_*.json files")
    parser.add_argument("--output", default="fig5_bclean_results.pdf", help="Output file")

    args = parser.parse_args()
    stats_dir = Path(args.stats_dir)

    # Load stats
    stats = {}
    for path in sorted(stats_dir.glob("bclean_stats_*.json")):
        with open(path, "r") as f:
            data = json.load(f)
        dataset = data.get("dataset", path.stem.replace("bclean_stats_", ""))
        stats[dataset] = data

    if not stats:
        print("No B-Clean stats found. Run exp6_bclean first.")
        return

    datasets = sorted(stats.keys())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    x = np.arange(len(datasets))
    width = 0.35

    # Left: dataset sizes
    original = [stats[d]["original_size"] for d in datasets]
    clean = [stats[d]["clean_size"] for d in datasets]

    ax1.bar(x - width / 2, original, width, label="Original", color="lightcoral")
    ax1.bar(x + width / 2, clean, width, label="B-Clean", color="mediumseagreen")

    ax1.set_ylabel("Number of Questions")
    ax1.set_title("Benchmark Size: Original vs B-Clean")
    ax1.set_xticks(x)
    ax1.set_xticklabels(datasets, rotation=30, ha="right")
    ax1.legend()

    for i in range(len(datasets)):
        removed = stats[datasets[i]]["removed"]
        pct = removed / stats[datasets[i]]["original_size"] * 100
        ax1.text(i, max(original[i], clean[i]) + 10,
                f"-{removed} ({pct:.0f}%)", ha="center", fontsize=8, color="red")

    # Right: per-model compromised counts
    all_models = set()
    for d in datasets:
        key = "per_model_compromised" if "per_model_compromised" in stats[d] else "per_model_wrong"
        all_models.update(stats[d].get(key, {}).keys())
    all_models = sorted(all_models)

    if all_models:
        bar_width = 0.8 / len(all_models)
        colors = plt.cm.Set2(np.linspace(0, 1, len(all_models)))

        for j, model in enumerate(all_models):
            key = "per_model_compromised" if "per_model_compromised" in stats[datasets[0]] else "per_model_wrong"
            vals = [stats[d].get(key, {}).get(model, 0) for d in datasets]
            offset = (j - len(all_models) / 2 + 0.5) * bar_width
            ax2.bar(x + offset, vals, bar_width, label=model[:20], color=colors[j])

        ax2.set_ylabel("Count")
        ax2.set_title("Per-Model Compromised Questions")
        ax2.set_xticks(x)
        ax2.set_xticklabels(datasets, rotation=30, ha="right")
        ax2.legend(fontsize=7, bbox_to_anchor=(1.05, 1), loc="upper left")

    plt.tight_layout()
    plt.savefig(args.output, dpi=300, bbox_inches="tight")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
