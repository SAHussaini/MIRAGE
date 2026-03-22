#!/usr/bin/env python3
"""
Prepare ReXVQA data for Super-Guesser training.

Converts ReXVQA public training set to LLaMA-Factory alpaca format (text-only).
The super-guesser is trained WITHOUT images to test if a small model can learn
to answer VQA questions from text alone.

Usage:
    python experiments/exp5_super_guesser/prepare_rexvqa_data.py --data-dir /path/to/rexvqa
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Dict

EXP_DIR = Path(__file__).parent


def convert_to_alpaca(items: List[Dict], output_path: Path):
    """Convert items to LLaMA-Factory alpaca format."""
    alpaca_data = []

    for item in items:
        question = item.get("question", "")
        options = item.get("options", "")
        answer = item.get("answer", item.get("ground_truth", ""))

        instruction = question
        if options:
            instruction += f"\n\n{options}"

        alpaca_data.append({
            "instruction": instruction,
            "input": "",
            "output": answer,
        })

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(alpaca_data, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(alpaca_data)} items to {output_path}")


def load_rexvqa(data_dir: Path) -> List[Dict]:
    """Load ReXVQA dataset from directory."""
    items = []

    # Try common formats
    for pattern in ["train.json", "train.jsonl", "train/*.json"]:
        paths = list(data_dir.glob(pattern))
        for p in paths:
            if p.suffix == ".jsonl":
                with open(p, 'r') as f:
                    for line in f:
                        if line.strip():
                            items.append(json.loads(line))
            else:
                with open(p, 'r') as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        items.extend(data)
                    elif isinstance(data, dict) and "data" in data:
                        items.extend(data["data"])

    if not items:
        raise FileNotFoundError(
            f"No training data found in {data_dir}. "
            f"Expected train.json or train.jsonl"
        )

    return items


def main():
    parser = argparse.ArgumentParser(description="Prepare ReXVQA data for super-guesser training")
    parser.add_argument("--data-dir", required=True, help="Path to ReXVQA data directory")
    parser.add_argument("--output", default=str(EXP_DIR / "rexvqa_train_alpaca.json"),
                       help="Output path for alpaca format data")

    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"Error: Data directory not found: {data_dir}")
        sys.exit(1)

    print(f"Loading ReXVQA data from {data_dir}...")
    items = load_rexvqa(data_dir)
    print(f"Loaded {len(items)} training items")

    output_path = Path(args.output)
    convert_to_alpaca(items, output_path)

    print(f"\nNext step: Configure training in train_config.yaml and run:")
    print(f"  python experiments/exp5_super_guesser/train.py")


if __name__ == "__main__":
    main()
