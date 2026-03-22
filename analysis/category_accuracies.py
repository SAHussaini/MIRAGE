#!/usr/bin/env python3
"""
Compute per-category accuracy breakdowns from evaluation results.

Reads result JSONs/JSONLs and computes accuracy per category,
producing tables suitable for paper figures.

Usage:
    python analysis/category_accuracies.py --results-dir results/exp3_benchmark_eval/
    python analysis/category_accuracies.py --results path/to/results.jsonl --dataset microvqa
"""

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List


def extract_prediction(response: str) -> str:
    """Extract MCQ prediction from response text."""
    matches = re.findall(r"\[\[([A-Z])\]\]", response)
    return matches[-1].upper() if matches else ""


def compute_category_accuracy(items: List[Dict]) -> Dict:
    """Compute per-category accuracy from a list of result items."""
    categories = {}

    for item in items:
        cat = item.get("category", "unknown")
        gt = item.get("ground_truth", "").strip().upper()
        response = item.get("response", "") or ""
        predicted = extract_prediction(response)

        if cat not in categories:
            categories[cat] = {"correct": 0, "total": 0}

        categories[cat]["total"] += 1
        if predicted == gt:
            categories[cat]["correct"] += 1

    result = {}
    for cat, stats in sorted(categories.items()):
        acc = stats["correct"] / stats["total"] if stats["total"] > 0 else 0
        result[cat] = {
            "accuracy": acc,
            "correct": stats["correct"],
            "total": stats["total"],
        }

    return result


def load_items_from_jsonl(path: Path) -> List[Dict]:
    """Load items from JSONL file."""
    items = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def load_items_from_json(path: Path) -> List[Dict]:
    """Load items from JSON file."""
    with open(path, "r") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if "predictions" in data:
        return data["predictions"]
    if "results" in data:
        return data["results"]
    return []


def main():
    parser = argparse.ArgumentParser(description="Compute per-category accuracies")
    parser.add_argument("--results", nargs="*", default=[], help="Result file paths")
    parser.add_argument("--results-dir", default=None, help="Directory to scan for results")
    parser.add_argument("--output", default=None, help="Output JSON path")

    args = parser.parse_args()

    files = list(args.results)
    if args.results_dir:
        rd = Path(args.results_dir)
        files.extend(str(p) for p in rd.glob("*.jsonl"))
        files.extend(str(p) for p in rd.glob("*.json"))

    all_results = {}
    for fp in files:
        path = Path(fp)
        if not path.exists():
            print(f"WARNING: {path} not found")
            continue

        if path.suffix == ".jsonl":
            items = load_items_from_jsonl(path)
        else:
            items = load_items_from_json(path)

        if not items:
            continue

        cat_acc = compute_category_accuracy(items)
        overall_correct = sum(v["correct"] for v in cat_acc.values())
        overall_total = sum(v["total"] for v in cat_acc.values())

        print(f"\n{path.name}:")
        print(f"  Overall: {overall_correct}/{overall_total} = "
              f"{overall_correct/overall_total:.2%}" if overall_total > 0 else "  No items")

        for cat, stats in cat_acc.items():
            print(f"  {cat}: {stats['correct']}/{stats['total']} = {stats['accuracy']:.2%}")

        all_results[path.stem] = {
            "overall": {
                "accuracy": overall_correct / overall_total if overall_total > 0 else 0,
                "correct": overall_correct,
                "total": overall_total,
            },
            "per_category": cat_acc,
        }

    if args.output:
        with open(args.output, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
