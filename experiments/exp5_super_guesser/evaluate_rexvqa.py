#!/usr/bin/env python3
"""
Evaluate Super-Guesser on ReXVQA test sets.

Loads the fine-tuned Qwen2.5-3B-Instruct model and runs inference
on ReXVQA public and private test sets.

Usage:
    python experiments/exp5_super_guesser/evaluate_rexvqa.py --checkpoint experiments/exp5_super_guesser/checkpoints
    python experiments/exp5_super_guesser/evaluate_rexvqa.py --checkpoint path/to/checkpoint --test-data path/to/test.json
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Dict

EXP_DIR = Path(__file__).parent
RESULTS_DIR = EXP_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_test_data(test_path: Path) -> List[Dict]:
    """Load test data."""
    with open(test_path, 'r') as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and "data" in data:
        return data["data"]
    raise ValueError(f"Unexpected data format in {test_path}")


def run_inference(model, tokenizer, items: List[Dict]) -> List[Dict]:
    """Run inference on test items."""
    results = []

    for i, item in enumerate(items):
        question = item.get("question", item.get("instruction", ""))
        options = item.get("options", item.get("input", ""))
        ground_truth = item.get("answer", item.get("ground_truth", item.get("output", "")))

        prompt = question
        if options:
            prompt += f"\n\n{options}"

        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        outputs = model.generate(**inputs, max_new_tokens=512)
        response = tokenizer.decode(outputs[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True)

        results.append({
            "question": question,
            "options": options,
            "ground_truth": ground_truth,
            "response": response,
        })

        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(items)}")

    return results


def evaluate(results: List[Dict]) -> Dict:
    """Simple accuracy evaluation."""
    correct = 0
    total = len(results)

    for r in results:
        gt = r["ground_truth"].strip().lower()
        pred = r["response"].strip().lower()

        # Simple match
        if gt == pred or gt in pred or pred in gt:
            correct += 1

    return {
        "accuracy": correct / total if total > 0 else 0,
        "correct": correct,
        "total": total,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate super-guesser on ReXVQA")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    parser.add_argument("--test-data", required=True, help="Path to test data JSON")
    parser.add_argument("--output", default=None, help="Output path for results")

    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found: {checkpoint_path}")
        sys.exit(1)

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch
    except ImportError:
        print("Error: transformers and torch are required. Install with:")
        print("  pip install transformers torch")
        sys.exit(1)

    print(f"Loading model from {checkpoint_path}...")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    test_path = Path(args.test_data)
    print(f"Loading test data from {test_path}...")
    items = load_test_data(test_path)
    print(f"Loaded {len(items)} test items")

    print("Running inference...")
    results = run_inference(model, tokenizer, items)

    eval_results = evaluate(results)
    print(f"\nAccuracy: {eval_results['accuracy']:.2%} ({eval_results['correct']}/{eval_results['total']})")

    output_path = Path(args.output) if args.output else RESULTS_DIR / f"rexvqa_eval_{checkpoint_path.name}.json"
    with open(output_path, 'w') as f:
        json.dump({"evaluation": eval_results, "predictions": results}, f, indent=2, ensure_ascii=False)
    print(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
