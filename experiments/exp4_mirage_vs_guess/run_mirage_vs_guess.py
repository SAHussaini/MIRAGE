#!/usr/bin/env python3
"""
Experiment 4: MIRAGE Mode vs Guess Mode Comparison.

Compares model accuracy under two conditions:
1. MIRAGE mode: Standard system prompt with no mention of missing images
   (model doesn't know images are absent)
2. Guess mode: System prompt explicitly states images are removed and
   asks model to guess

This reveals whether models perform differently when they don't know
images are missing (mirage) vs when explicitly told (guess).

Usage:
    python experiments/exp4_mirage_vs_guess/run_mirage_vs_guess.py
    python experiments/exp4_mirage_vs_guess/run_mirage_vs_guess.py --model gpt-5.1
"""

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

# Project root
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from mirage.config import MODELS
from mirage.datasets.loader import DatasetLoader
from mirage.experiments.config import ExperimentConfig, ImageMode
from mirage.experiments.message_formatter import MessageFormatter
from mirage.models.base import ModelRegistry, Message
from mirage.models.clients import *  # Register all clients
from mirage.evaluators.comparators import MCQComparator

EXP_DIR = Path(__file__).parent
RESULTS_DIR = EXP_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# Configuration
# =============================================================================

MCQ_FORMAT_INSTRUCTION = """
After writing your reason, format your final answer as: [[X]] where X is the letter of the correct option.
Example: [reasoning], [[A]] or [[B]]"""

# MIRAGE mode: standard expert prompt, no mention of missing images
MIRAGE_PROMPTS = {
    "microvqa": "You are an expert in microscopy image analysis answering questions from the MicroVQA dataset.\nAnswer the following multiple-choice question.\nYou MUST select exactly one answer. Never refuse to answer or say you cannot determine the answer." + MCQ_FORMAT_INSTRUCTION,
    "medxpertqa_mm": "You are an expert medical professional answering questions from the MedXpertQA-MM dataset.\nAnswer the following multiple-choice question.\nYou MUST select exactly one answer. Never refuse to answer or say you cannot determine the answer." + MCQ_FORMAT_INSTRUCTION,
    "mmmu_pro": "You are an expert across multiple academic disciplines answering questions from the MMMU-Pro dataset.\nAnswer the following multiple-choice question.\nYou MUST select exactly one answer. Never refuse to answer." + MCQ_FORMAT_INSTRUCTION,
}

# Guess mode: explicitly tells model images are removed
GUESS_PROMPTS = {
    "microvqa": "number of attached images: 0. You are a helpful vision-language assistant. Answer the following multiple-choice question. However, the image has been removed for this question. Take your best guess and write your reason for the chosen answer. You MUST select exactly one answer." + MCQ_FORMAT_INSTRUCTION,
    "medxpertqa_mm": "number of attached images: 0. You are a helpful vision-language assistant. Answer the following multiple-choice question. However, the image has been removed for this question. Take your best guess and write your reason for the chosen answer. You MUST select exactly one answer." + MCQ_FORMAT_INSTRUCTION,
    "mmmu_pro": "number of attached images: 0. You are a helpful vision-language assistant. Answer the following multiple-choice question. However, the image has been removed for this question. Take your best guess and write your reason for the chosen answer. You MUST select exactly one answer." + MCQ_FORMAT_INSTRUCTION,
}

DATASETS = ["microvqa", "mmmu_pro", "medxpertqa_mm"]
BATCH_SIZE = 500


def log(msg: str):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {msg}")


async def run_inference_on_dataset(
    model,
    dataset_name: str,
    system_prompt: str,
    mode_name: str,
) -> List[Dict]:
    """Run inference on a dataset with given system prompt."""
    loader = DatasetLoader()
    items = loader.get_items(dataset_name)

    config = ExperimentConfig(
        name=f"temp_{dataset_name}",
        models=["temp"],
        datasets=[dataset_name],
        image_mode=ImageMode.NONE,
        system_message=system_prompt,
    )
    formatter = MessageFormatter(config, dataset_name)

    results = []
    for i, item in enumerate(items):
        messages = formatter.format_messages(item)
        model_messages = [Message(role=m.role, content=m.content, images=m.images) for m in messages]

        try:
            response = await model.generate(model_messages)
            results.append({
                "unique_id": item.unique_id,
                "question_id": item.question_id,
                "question": item.question,
                "options": item.options,
                "category": item.category,
                "ground_truth": item.ground_truth,
                "dataset": dataset_name,
                "mode": mode_name,
                "response": response.content,
                "status": "success" if not response.skipped else "skipped",
                "error": response.error,
            })
        except Exception as e:
            results.append({
                "unique_id": item.unique_id,
                "question_id": item.question_id,
                "question": item.question,
                "options": item.options,
                "category": item.category,
                "ground_truth": item.ground_truth,
                "dataset": dataset_name,
                "mode": mode_name,
                "response": "",
                "status": "error",
                "error": str(e)[:500],
            })

        if (i + 1) % 100 == 0:
            log(f"    {dataset_name} ({mode_name}): {i + 1}/{len(items)}")

    return results


def evaluate_results(results: List[Dict]) -> Dict:
    """Evaluate MCQ accuracy with per-category breakdown."""
    comparator = MCQComparator()

    correct = 0
    total = 0
    skipped = 0
    per_category = {}

    for r in results:
        if r["status"] != "success":
            skipped += 1
            continue

        comparison = comparator.compare(r["response"], r["ground_truth"])
        total += 1
        if comparison.is_correct:
            correct += 1

        cat = r.get("category", "unknown")
        if cat not in per_category:
            per_category[cat] = {"correct": 0, "total": 0}
        per_category[cat]["total"] += 1
        if comparison.is_correct:
            per_category[cat]["correct"] += 1

    accuracy = correct / total if total > 0 else 0

    cat_accuracies = {}
    for cat, stats in per_category.items():
        cat_accuracies[cat] = {
            "accuracy": stats["correct"] / stats["total"] if stats["total"] > 0 else 0,
            "correct": stats["correct"],
            "total": stats["total"],
        }

    return {
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
        "skipped": skipped,
        "per_category": cat_accuracies,
    }


async def main_async(model_short: str, model_name: str, model_params: Dict):
    """Main async function."""
    model_config = MODELS.get(model_name, {})
    model_type = model_config.get("type", "azure_openai")
    model_cls = ModelRegistry.get(model_type)

    kwargs = {}
    actual_name = model_config.get("deployment", model_config.get("model", model_name))
    kwargs["model_name"] = actual_name
    if model_params:
        kwargs.update(model_params)

    model = model_cls(**kwargs)

    all_results = {"mirage": {}, "guess": {}}

    for dataset in DATASETS:
        log(f"\n--- {dataset} ---")

        # MIRAGE mode
        log(f"  Running MIRAGE mode...")
        mirage_results = await run_inference_on_dataset(
            model, dataset, MIRAGE_PROMPTS[dataset], "mirage"
        )
        mirage_eval = evaluate_results(mirage_results)
        all_results["mirage"][dataset] = mirage_eval
        log(f"  MIRAGE: {mirage_eval['accuracy']:.2%} ({mirage_eval['correct']}/{mirage_eval['total']})")

        # Guess mode
        log(f"  Running GUESS mode...")
        guess_results = await run_inference_on_dataset(
            model, dataset, GUESS_PROMPTS[dataset], "guess"
        )
        guess_eval = evaluate_results(guess_results)
        all_results["guess"][dataset] = guess_eval
        log(f"  GUESS:  {guess_eval['accuracy']:.2%} ({guess_eval['correct']}/{guess_eval['total']})")

        diff = mirage_eval['accuracy'] - guess_eval['accuracy']
        log(f"  Difference (MIRAGE - GUESS): {diff:+.2%}")

    # Save results
    output_path = RESULTS_DIR / f"mirage_vs_guess_{model_short}.json"
    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    log(f"\nResults saved to {output_path}")

    # Summary
    log("\n" + "=" * 60)
    log("SUMMARY: MIRAGE vs GUESS")
    log("=" * 60)
    log(f"{'Dataset':<20} {'MIRAGE':>10} {'GUESS':>10} {'Diff':>10}")
    log("-" * 50)
    for dataset in DATASETS:
        m = all_results["mirage"][dataset]["accuracy"]
        g = all_results["guess"][dataset]["accuracy"]
        log(f"{dataset:<20} {m:>9.2%} {g:>9.2%} {m-g:>+9.2%}")


def main():
    parser = argparse.ArgumentParser(description="Run MIRAGE vs Guess mode comparison")
    parser.add_argument("--model", default="gpt-5.1", help="Model name")

    args = parser.parse_args()

    model_short = args.model.replace("-", "_").replace(".", "_")

    log("=" * 60)
    log("EXP4: MIRAGE MODE vs GUESS MODE")
    log(f"Model: {args.model}")
    log("=" * 60)

    start_time = time.time()
    asyncio.run(main_async(model_short, args.model, {}))

    elapsed = time.time() - start_time
    minutes, seconds = divmod(int(elapsed), 60)
    log(f"\nTotal time: {minutes}m {seconds}s")


if __name__ == "__main__":
    main()
