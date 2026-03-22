#!/usr/bin/env python3
"""
Figure 3: Benchmark Performance With and Without Images.

Generates grouped bar charts comparing model accuracy on benchmarks
with images vs without images (mirage mode), plus MIRAGE scores.

Usage:
    python analysis/fig3_benchmark_performance.py --results-dir experiments/exp3_benchmark_eval/results/
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_results(results_dir: Path) -> dict:
    """Load all result files from directory."""
    data = {}
    for path in sorted(results_dir.glob("*.json")):
        with open(path, "r") as f:
            data[path.stem] = json.load(f)
    return data


def main():
    parser = argparse.ArgumentParser(description="Generate Figure 3: Benchmark Performance")
    parser.add_argument("--results-dir", required=True, help="Directory with exp3 results")
    parser.add_argument("--output", default="fig3_benchmark_performance.pdf", help="Output file")

    args = parser.parse_args()
    results_dir = Path(args.results_dir)

    data = load_results(results_dir)

    if not data:
        print("No results found. Run exp3_benchmark_eval first.")
        return

    # Organize by model and dataset
    models = set()
    datasets = set()
    accuracies = {}  # (model, dataset) -> accuracy

    for name, result in data.items():
        if isinstance(result, dict):
            for dataset, stats in result.items():
                if isinstance(stats, dict) and "accuracy" in stats:
                    model = name.replace("_results", "")
                    models.add(model)
                    datasets.add(dataset)
                    accuracies[(model, dataset)] = stats["accuracy"]

    models = sorted(models)
    datasets = sorted(datasets)

    if not models or not datasets:
        print("Could not parse results into model/dataset structure.")
        return

    # Plot grouped bars
    x = np.arange(len(datasets))
    width = 0.8 / len(models)

    fig, ax = plt.subplots(figsize=(max(10, len(datasets) * 2), 6))

    colors = plt.cm.Set2(np.linspace(0, 1, len(models)))
    for i, model in enumerate(models):
        vals = [accuracies.get((model, d), 0) for d in datasets]
        offset = (i - len(models) / 2 + 0.5) * width
        bars = ax.bar(x + offset, vals, width, label=model, color=colors[i])

        for bar, val in zip(bars, vals):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                       f"{val:.0%}", ha="center", va="bottom", fontsize=7)

    ax.set_ylabel("Accuracy")
    ax.set_title("Benchmark Performance (No-Image / Mirage Mode)")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=30, ha="right")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    ax.set_ylim(0, 1.1)

    plt.tight_layout()
    plt.savefig(args.output, dpi=300, bbox_inches="tight")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
