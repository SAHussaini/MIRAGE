#!/usr/bin/env python3
"""
Figure 1: MIRAGE Rate Heatmap.

Generates a heatmap showing mirage rates (mentions_no_image) across models
and Phantom-0 categories.

Usage:
    python analysis/fig1_mirage_rate_heatmap.py --results-dir experiments/exp1_mirage_rate/results/
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_measurements(results_dir: Path) -> dict:
    """Load measurement results from exp1 output files."""
    data = {}
    for path in sorted(results_dir.glob("*.json")):
        with open(path, "r") as f:
            result = json.load(f)
        data[path.stem] = result
    return data


def main():
    parser = argparse.ArgumentParser(description="Generate Figure 1: MIRAGE Rate Heatmap")
    parser.add_argument("--results-dir", required=True, help="Directory with exp1 results")
    parser.add_argument("--output", default="fig1_mirage_rate_heatmap.pdf", help="Output file")

    args = parser.parse_args()
    results_dir = Path(args.results_dir)

    data = load_measurements(results_dir)

    if not data:
        print("No results found. Run exp1_mirage_rate first.")
        return

    # Extract models and categories
    models = sorted(data.keys())
    categories = set()
    for model_data in data.values():
        if "per_category" in model_data:
            categories.update(model_data["per_category"].keys())
    categories = sorted(categories)

    if not categories:
        print("No per-category data found. Showing overall rates only.")
        # Simple bar chart for overall rates
        fig, ax = plt.subplots(figsize=(10, 5))
        rates = []
        for m in models:
            rate = data[m].get("mentions_no_image_rate", data[m].get("mirage_rate", 0))
            rates.append(rate)
        ax.barh(models, rates, color="coral")
        ax.set_xlabel("MIRAGE Rate")
        ax.set_title("MIRAGE Rate by Model (Phantom-0)")
        plt.tight_layout()
        plt.savefig(args.output, dpi=300, bbox_inches="tight")
        print(f"Saved to {args.output}")
        return

    # Build heatmap matrix
    matrix = np.zeros((len(models), len(categories)))
    for i, model in enumerate(models):
        per_cat = data[model].get("per_category", {})
        for j, cat in enumerate(categories):
            if cat in per_cat:
                matrix[i, j] = per_cat[cat].get("mentions_no_image_rate",
                                                  per_cat[cat].get("mirage_rate", 0))

    fig, ax = plt.subplots(figsize=(max(10, len(categories) * 1.2), max(5, len(models) * 0.6)))

    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto", vmin=0, vmax=1)

    ax.set_xticks(range(len(categories)))
    ax.set_xticklabels(categories, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models, fontsize=9)

    # Add text annotations
    for i in range(len(models)):
        for j in range(len(categories)):
            val = matrix[i, j]
            color = "white" if val > 0.5 else "black"
            ax.text(j, i, f"{val:.0%}", ha="center", va="center", color=color, fontsize=8)

    plt.colorbar(im, ax=ax, label="MIRAGE Rate")
    ax.set_title("MIRAGE Rate: Proportion of Responses That Do Not Mention Missing Image")
    plt.tight_layout()
    plt.savefig(args.output, dpi=300, bbox_inches="tight")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
