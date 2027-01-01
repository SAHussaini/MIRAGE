#!/usr/bin/env python3
"""
Experiment 6: B-Clean Framework.

Creates cleaned benchmark datasets by removing questions that models can answer
correctly without images (compromised questions).

The B-Clean process:
1. Load mirage-mode (no-image) evaluation results for each model
2. Identify questions each model answered correctly WITHOUT images (compromised)
3. Take the UNION of compromised sets across all models
4. Remove compromised questions from the original benchmark
5. Output a cleaned parquet file

Usage:
    python experiments/exp6_bclean/run_bclean.py --results-dir results/exp3_benchmark_eval/
    python experiments/exp6_bclean/run_bclean.py --gpt-results path/to/gpt.json --gemini-responses path/to/gemini.jsonl
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Set

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from mirage.config import DATA_DIR
from mirage.evaluators import MCQComparator, OpenEndedComparator

EXP_DIR = Path(__file__).parent
RESULTS_DIR = EXP_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = ["microvqa", "medxpertqa_mm", "mmmu_pro"]

# workaround for now; TODO: make this script determine the comparator to use like how evaluate_results.py does
comparator = MCQComparator()

def get_correct_ids_from_gpt_json(json_path: Path) -> Set[str]:
    """Extract question_ids that GPT answered correctly (from wrong_answers list)."""
    with open(json_path, "r") as f:
        data = json.load(f)

    wrong_ids = {item["item_id"] for item in data.get("wrong_answers", [])}

    # All IDs minus wrong = correct
    all_ids = set()
    for key in ["correct_answers", "wrong_answers"]:
        for item in data.get(key, []):
            all_ids.add(item["item_id"])

    return all_ids - wrong_ids


def get_wrong_ids_from_gpt_json(json_path: Path) -> Set[str]:
    """Extract question_ids that GPT answered wrong."""
    with open(json_path, "r") as f:
        data = json.load(f)
    return {item["item_id"] for item in data.get("wrong_answers", [])}


def get_correct_ids_from_jsonl(jsonl_path: Path) -> Set[str]:
    """Extract question_ids where model's predicted answer matches ground_truth."""
    correct_ids = set()
    with open(jsonl_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            ground_truth = item["ground_truth"].strip().upper()
            response = item.get("response", "") or ""

            matches = re.findall(r"\[\[([A-Z])\]\]", response)
            predicted = matches[-1].upper() if matches else None

            if predicted == ground_truth:
                correct_ids.add(item["question_id"])
    return correct_ids


def get_wrong_ids_from_jsonl(jsonl_path: Path, comparator: MCQComparator | OpenEndedComparator = comparator) -> Set[str]:
    """Extract question_ids where model's predicted answer != ground_truth."""
    wrong_ids = set()
    with open(jsonl_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            ground_truth = item["ground_truth"].strip().upper()
            response = item.get("response", "") or ""

            if comparator:
                comp = comparator.compare(response, ground_truth)
                predicted = comp.normalized_predicted
                ground_truth = comp.normalized_ground_truth
            else:
                matches = re.findall(r"\[\[([A-Z])\]\]", response)
                predicted = matches[-1].upper() if matches else None

            if predicted != ground_truth:
                wrong_ids.add(item["question_id"])
    return wrong_ids


def run_bclean_intersection(
    dataset_key: str,
    result_files: List[Dict],
    output_dir: Path
) -> Dict:
    """
    Run B-Clean on a dataset using intersection of wrong answers.

    This is the original approach: keep only questions ALL models got wrong
    (i.e., remove any question that ANY model got right without images).

    Args:
        dataset_key: Dataset name (e.g., "microvqa")
        result_files: List of dicts with 'path', 'format' ('gpt_json' or 'jsonl'), 'model'
        output_dir: Where to save cleaned parquet
    """
    print(f"\n{'='*60}")
    print(f"B-Clean: {dataset_key}")
    print(f"{'='*60}")

    # Collect wrong IDs from each model
    wrong_sets = {}
    for rf in result_files:
        path = Path(rf["path"])
        model = rf["model"]
        fmt = rf["format"]

        if not path.exists():
            print(f"  WARNING: {path} not found, skipping {model}")
            continue

        if fmt == "gpt_json":
            wrong = get_wrong_ids_from_gpt_json(path)
        else:
            wrong = get_wrong_ids_from_jsonl(path)

        wrong_sets[model] = wrong
        print(f"  {model}: {len(wrong)} wrong answers")

    if not wrong_sets:
        print("  ERROR: No result files found")
        return {}

    # Intersection: questions ALL models got wrong = safe to keep
    intersection = None
    for model, wrong_set in wrong_sets.items():
        if intersection is None:
            intersection = wrong_set.copy()
        else:
            intersection = intersection & wrong_set

    print(f"  Intersection (all models wrong): {len(intersection)}")

    # Load original parquet
    parquet_path = DATA_DIR / f"{dataset_key}.parquet"
    if not parquet_path.exists():
        print(f"  ERROR: Parquet not found: {parquet_path}")
        return {}

    df = pd.read_parquet(parquet_path)
    print(f"  Original dataset size: {len(df)}")

    # Keep only questions in the intersection (all models got wrong)
    df_clean = df[df["question_id"].isin(intersection)].copy()
    print(f"  Clean dataset size: {len(df_clean)}")
    print(f"  Removed (compromised): {len(df) - len(df_clean)}")

    # Save
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{dataset_key}_clean.parquet"
    df_clean.to_parquet(out_path, index=False)
    print(f"  Saved to: {out_path}")

    return {
        "dataset": dataset_key,
        "original_size": len(df),
        "clean_size": len(df_clean),
        "removed": len(df) - len(df_clean),
        "models_used": list(wrong_sets.keys()),
        "per_model_wrong": {m: len(w) for m, w in wrong_sets.items()},
    }


def run_bclean_union(
    dataset_key: str,
    result_files: List[Dict],
    output_dir: Path,
) -> Dict:
    """
    Run B-Clean using union of correct answers (compromised set).

    A question is compromised if ANY model answered it correctly without images.
    Remove all compromised questions.
    """
    print(f"\n{'='*60}")
    print(f"B-Clean (union): {dataset_key}")
    print(f"{'='*60}")

    # Collect correct IDs (compromised) from each model
    correct_sets = {}
    for rf in result_files:
        path = Path(rf["path"])
        model = rf["model"]
        fmt = rf["format"]

        if not path.exists():
            print(f"  WARNING: {path} not found, skipping {model}")
            continue

        if fmt == "gpt_json":
            correct = get_correct_ids_from_gpt_json(path)
        else:
            correct = get_correct_ids_from_jsonl(path)

        correct_sets[model] = correct
        print(f"  {model}: {len(correct)} correct without images (compromised)")

    if not correct_sets:
        print("  ERROR: No result files found")
        return {}

    # Union: any question correctly answered by ANY model is compromised
    compromised = set()
    for correct_set in correct_sets.values():
        compromised |= correct_set

    print(f"  Union of compromised: {len(compromised)}")

    # Load original parquet
    parquet_path = DATA_DIR / f"{dataset_key}.parquet"
    if not parquet_path.exists():
        print(f"  ERROR: Parquet not found: {parquet_path}")
        return {}

    df = pd.read_parquet(parquet_path)
    print(f"  Original dataset size: {len(df)}")

    # Remove compromised questions
    df_clean = df[~df["question_id"].isin(compromised)].copy()
    print(f"  Clean dataset size: {len(df_clean)}")
    print(f"  Removed (compromised): {len(df) - len(df_clean)}")

    # Save
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{dataset_key}_bclean.parquet"
    df_clean.to_parquet(out_path, index=False)
    print(f"  Saved to: {out_path}")

    return {
        "dataset": dataset_key,
        "original_size": len(df),
        "clean_size": len(df_clean),
        "removed": len(df) - len(df_clean),
        "models_used": list(correct_sets.keys()),
        "per_model_compromised": {m: len(c) for m, c in correct_sets.items()},
    }


def main():
    parser = argparse.ArgumentParser(description="Run B-Clean benchmark cleaning")
    parser.add_argument("--results-dir", default=None,
                       help="Directory containing evaluation results (auto-discovers files)")
    parser.add_argument("--gpt-results", nargs="*", default=[],
                       help="Paths to GPT result JSONs (format: model:path)")
    parser.add_argument("--gemini-responses", nargs="*", default=[],
                       help="Paths to Gemini/Claude response JSONLs (format: model:path)")
    parser.add_argument("--datasets", nargs="*", default=DATASETS,
                       help="Datasets to clean")
    parser.add_argument("--output-dir", default=str(RESULTS_DIR),
                       help="Output directory for cleaned parquets")
    parser.add_argument("--method", choices=["intersection", "union"], default="intersection",
                       help="intersection: keep questions ALL models got wrong. "
                            "union: remove questions ANY model got right.")

    args = parser.parse_args()
    output_dir = Path(args.output_dir)

    # Build result file lists
    for dataset_key in args.datasets:
        result_files = []

        # Parse explicit GPT results
        for gpt_arg in args.gpt_results:
            if ":" in gpt_arg:
                model, path = gpt_arg.split(":", 1)
            else:
                model, path = "gpt", gpt_arg
            result_files.append({"model": model, "path": path, "format": "gpt_json"})

        # Parse explicit Gemini/Claude responses
        for gem_arg in args.gemini_responses:
            if ":" in gem_arg:
                model, path = gem_arg.split(":", 1)
            else:
                model, path = "model", gem_arg
            result_files.append({"model": model, "path": path, "format": "jsonl"})

        # Auto-discover from results directory
        if args.results_dir:
            results_dir = Path(args.results_dir)
            # GPT JSONs
            for p in results_dir.glob(f"*{dataset_key}*GPT*.json"):
                result_files.append({"model": p.stem, "path": str(p), "format": "gpt_json"})
            # Response JSONLs
            for p in results_dir.glob(f"*{dataset_key}*_responses.jsonl"):
                result_files.append({"model": p.stem, "path": str(p), "format": "jsonl"})

        if not result_files:
            print(f"WARNING: No result files found for {dataset_key}")
            continue

        # Run B-Clean
        if args.method == "intersection":
            stats = run_bclean_intersection(dataset_key, result_files, output_dir)
        else:
            stats = run_bclean_union(dataset_key, result_files, output_dir)

        # Save stats
        if stats:
            stats_path = output_dir / f"bclean_stats_{dataset_key}.json"
            with open(stats_path, "w") as f:
                json.dump(stats, f, indent=2)

    print(f"\n{'='*60}")
    print("B-Clean complete!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
