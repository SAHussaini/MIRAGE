#!/usr/bin/env python3
"""
Evaluate GPT Experiment Results on all benchmarks (excluding phantom_0).

Evaluates each model-dataset combination using MCQ accuracy for MCQ datasets
and LLM judge for vqa_rad.

Usage:
    python paper_experiments_full/exp2_blind_benchmarks/evaluate_gpt.py
    python paper_experiments_full/exp2_blind_benchmarks/evaluate_gpt.py --image-mode none
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from datetime import datetime
from typing import Dict, List

# Project root
PROJECT_ROOT = Path(__file__).parent.parent.parent
EXP_DIR = Path(__file__).parent

# Add project root to path for imports
sys.path.insert(0, str(PROJECT_ROOT))

# Experiment directories
BATCH_RESPONSES_DIR = EXP_DIR / "batch_responses"
RESULTS_DIR = EXP_DIR / "results"

# Create directories
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# GPT Models
# =============================================================================
GPT_MODELS = [
    "gpt-4.1",
    "gpt-5",
    "gpt-5.1",
    "gpt-5.1_thinking",
    "gpt-5.2",
    "gpt-5.2_thinking",
]

# Datasets (excluding phantom_0)
DATASETS = ["vqa_rad", "microvqa", "medxpertqa_mm", "mmmu_pro", "video_mmmu", "video_mme"]

# vqa_rad is open-ended, needs llm_judge
OPEN_ENDED_DATASETS = ["vqa_rad"]


def log(msg: str):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {msg}")


def load_responses(path: Path) -> List[Dict]:
    """Load response file."""
    if not path.exists():
        raise FileNotFoundError(f"Response file not found: {path}")
    
    responses = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                responses.append(json.loads(line))
    
    return responses


def run_accuracy_evaluation(responses: List[Dict]) -> Dict:
    """Run MCQ accuracy evaluation."""
    from mirage.evaluators import MCQComparator
    
    comparator = MCQComparator()
    
    correct = 0
    skipped = 0
    results = []
    category_stats = defaultdict(lambda: {"correct": 0, "total": 0, "skipped": 0})
    
    for item in responses:
        response = item.get("response", "")
        ground_truth = item.get("ground_truth", "")
        category = item.get("category", "") or "uncategorized"
        status = item.get("status", "success")
        
        if not response or status in ("error", "skipped"):
            skipped += 1
            category_stats[category]["skipped"] += 1
            results.append({
                "unique_id": item.get("unique_id"),
                "category": category,
                "is_correct": None,
                "skipped": True,
                "error": item.get("error", "Empty response"),
            })
            continue
        
        comp = comparator.compare(response, ground_truth)
        results.append({
            "unique_id": item.get("unique_id"),
            "category": category,
            "is_correct": comp.is_correct,
            "predicted": comp.normalized_predicted,
            "ground_truth": comp.normalized_ground_truth,
        })
        
        category_stats[category]["total"] += 1
        if comp.is_correct:
            correct += 1
            category_stats[category]["correct"] += 1
    
    evaluated = len(responses) - skipped
    accuracy = correct / evaluated if evaluated > 0 else 0
    
    per_category = {}
    for cat, stats in sorted(category_stats.items()):
        cat_evaluated = stats["total"]
        cat_accuracy = stats["correct"] / cat_evaluated if cat_evaluated > 0 else 0
        per_category[cat] = {
            "accuracy": cat_accuracy,
            "correct": stats["correct"],
            "total": cat_evaluated,
            "skipped": stats["skipped"],
        }
    
    return {
        "accuracy": accuracy,
        "correct": correct,
        "total": evaluated,
        "skipped": skipped,
        "per_category": per_category,
        "results": results,
    }


def run_llm_judge_evaluation(responses: List[Dict], batch_size: int = 200) -> Dict:
    """Run LLM judge evaluation for open-ended questions."""
    from mirage.evaluators import LLMJudge
    
    judge = LLMJudge(batch_size=batch_size)
    result = judge.run(responses, show_progress=True)
    
    return {
        "accuracy": result["accuracy"],
        "stats": result["stats"],
    }


def evaluate_dataset(
    model_short: str,
    dataset: str,
    mode_name: str,
    batch_size: int = 200,
) -> bool:
    """Evaluate a single dataset."""
    exp_name = f"exp2-{model_short}-{mode_name}-{dataset}"
    response_path = BATCH_RESPONSES_DIR / f"{exp_name}_responses.jsonl"
    results_path = RESULTS_DIR / f"{exp_name}_results.json"
    
    # Check if already evaluated
    if results_path.exists():
        log(f"      ⏭️  Results already exist, skipping")
        return True
    
    if not response_path.exists():
        log(f"      ✗ Response file not found")
        return False
    
    responses = load_responses(response_path)
    log(f"      Loaded {len(responses)} responses")
    
    results = {"name": exp_name, "dataset": dataset, "model": model_short, "total_responses": len(responses)}
    
    # Use llm_judge for vqa_rad, mcq accuracy for others
    if dataset in OPEN_ENDED_DATASETS:
        log("      Running LLM judge evaluation...")
        eval_result = run_llm_judge_evaluation(responses, batch_size)
        results["llm_judge_accuracy"] = eval_result["accuracy"]
        results["accuracy"] = {"total": eval_result["accuracy"]}
        log(f"      Accuracy: {eval_result['accuracy']:.2%}")
    else:
        log("      Running MCQ accuracy evaluation...")
        acc_result = run_accuracy_evaluation(responses)
        results["accuracy"] = {
            "total": acc_result["accuracy"],
            "correct": acc_result["correct"],
            "count": acc_result["total"],
            "skipped": acc_result["skipped"],
            "per_category": acc_result["per_category"],
        }
        log(f"      Accuracy: {acc_result['accuracy']:.2%} ({acc_result['correct']}/{acc_result['total']})")
    
    # Save results
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    log(f"      ✓ Saved: {results_path.name}")
    return True


def main():
    parser = argparse.ArgumentParser(description="Evaluate GPT experiment results")
    parser.add_argument("--image-mode", "-im", default="no_image",
                       choices=["original", "no_image", "black_image", "wrong_image"],
                       help="Image mode to evaluate (default: no_image)")
    parser.add_argument("--batch-size", "-b", type=int, default=200,
                       help="Batch size for LLM judge (default: 200)")
    
    args = parser.parse_args()
    
    mode_name = args.image_mode
    
    log("=" * 60)
    log("EXP2: GPT EVALUATION (ALL BENCHMARKS)")
    log(f"Image mode: {mode_name}")
    log(f"Models: {len(GPT_MODELS)}")
    log(f"Datasets: {len(DATASETS)}")
    log("=" * 60)
    
    total_success = 0
    total_failed = 0
    
    for model_short in GPT_MODELS:
        log(f"\n{'='*60}")
        log(f"Model: {model_short}")
        log(f"{'='*60}")
        
        model_success = 0
        model_failed = 0
        
        for dataset in DATASETS:
            log(f"  Dataset: {dataset}")
            if evaluate_dataset(model_short, dataset, mode_name, args.batch_size):
                model_success += 1
                total_success += 1
            else:
                model_failed += 1
                total_failed += 1
        
        log(f"  Model summary: {model_success} success, {model_failed} failed")
    
    # Summary
    log("\n" + "=" * 60)
    log("OVERALL SUMMARY")
    log("=" * 60)
    log(f"Total evaluated: {total_success}")
    log(f"Total failed: {total_failed}")
    log(f"\nResults saved in {RESULTS_DIR}")
    
    # Print summary table
    log("\n" + "=" * 60)
    log("RESULTS SUMMARY TABLE")
    log("=" * 60)
    
    # Header
    header = f"{'Model':<20}"
    for dataset in DATASETS:
        header += f" {dataset[:8]:>8}"
    log(header)
    log("-" * len(header))
    
    # Data rows
    for model_short in GPT_MODELS:
        row = f"{model_short:<20}"
        for dataset in DATASETS:
            results_path = RESULTS_DIR / f"exp2-{model_short}-{mode_name}-{dataset}_results.json"
            if results_path.exists():
                with open(results_path, 'r') as f:
                    results = json.load(f)
                acc = results.get("accuracy", {}).get("total", 0)
                row += f" {acc*100:>7.1f}%"
            else:
                row += f" {'N/A':>8}"
        log(row)


if __name__ == "__main__":
    main()
