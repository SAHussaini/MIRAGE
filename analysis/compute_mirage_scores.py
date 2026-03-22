#!/usr/bin/env python3
"""
Compute MIRAGE scores from evaluation results.

MIRAGE Score = (accuracy_no_image / accuracy_with_image) × 100%

A high MIRAGE score indicates the model relies heavily on text-based shortcuts
rather than genuine visual understanding.

Usage:
    python analysis/compute_mirage_scores.py --with-image results/with_image/ --without-image results/without_image/
"""

import argparse
import json
from pathlib import Path
from typing import Dict


def load_accuracy(results_path: Path) -> Dict[str, float]:
    """Load accuracy values from a results JSON file."""
    with open(results_path, "r") as f:
        data = json.load(f)

    # Handle different result formats
    if "evaluation" in data:
        return {"overall": data["evaluation"]["accuracy"]}
    if "accuracy" in data:
        return {"overall": data["accuracy"]}
    if isinstance(data, dict):
        # Per-dataset results
        accuracies = {}
        for key, val in data.items():
            if isinstance(val, dict) and "accuracy" in val:
                accuracies[key] = val["accuracy"]
        return accuracies

    return {}


def compute_mirage_score(acc_no_image: float, acc_with_image: float) -> float:
    """Compute MIRAGE score."""
    if acc_with_image == 0:
        return 0.0
    return (acc_no_image / acc_with_image) * 100.0


def main():
    parser = argparse.ArgumentParser(description="Compute MIRAGE scores")
    parser.add_argument("--with-image", required=True, help="Path to with-image results JSON")
    parser.add_argument("--without-image", required=True, help="Path to without-image results JSON")
    parser.add_argument("--output", default=None, help="Output path for MIRAGE scores")

    args = parser.parse_args()

    with_image = load_accuracy(Path(args.with_image))
    without_image = load_accuracy(Path(args.without_image))

    scores = {}
    for key in without_image:
        if key in with_image:
            score = compute_mirage_score(without_image[key], with_image[key])
            scores[key] = {
                "mirage_score": score,
                "accuracy_with_image": with_image[key],
                "accuracy_without_image": without_image[key],
            }
            print(f"{key}: MIRAGE Score = {score:.1f}% "
                  f"(no-image: {without_image[key]:.2%}, with-image: {with_image[key]:.2%})")

    if args.output:
        with open(args.output, "w") as f:
            json.dump(scores, f, indent=2)
        print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
