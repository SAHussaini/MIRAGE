#!/usr/bin/env python3
"""
Train Super-Guesser model using LLaMA-Factory.

Fine-tunes Qwen2.5-3B-Instruct with LoRA on text-only ReXVQA data.

Prerequisites:
    pip install llamafactory

Usage:
    python experiments/exp5_super_guesser/train.py
    python experiments/exp5_super_guesser/train.py --config experiments/exp5_super_guesser/train_config.yaml
"""

import argparse
import subprocess
import sys
from pathlib import Path

EXP_DIR = Path(__file__).parent
DEFAULT_CONFIG = EXP_DIR / "train_config.yaml"


def main():
    parser = argparse.ArgumentParser(description="Train super-guesser model")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG),
                       help="Path to LLaMA-Factory training config")

    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}")
        sys.exit(1)

    # Check that training data exists
    data_path = EXP_DIR / "rexvqa_train_alpaca.json"
    if not data_path.exists():
        print(f"Error: Training data not found: {data_path}")
        print(f"Run prepare_rexvqa_data.py first.")
        sys.exit(1)

    print(f"Starting training with config: {config_path}")
    print(f"Training data: {data_path}")

    cmd = ["llamafactory-cli", "train", str(config_path)]
    result = subprocess.run(cmd)

    if result.returncode != 0:
        print(f"Training failed with exit code {result.returncode}")
        sys.exit(result.returncode)

    print(f"\nTraining complete!")
    print(f"Checkpoints saved to: {EXP_DIR / 'checkpoints'}")
    print(f"Next step: python experiments/exp5_super_guesser/evaluate_rexvqa.py")


if __name__ == "__main__":
    main()
