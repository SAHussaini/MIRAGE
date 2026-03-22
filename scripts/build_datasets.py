#!/usr/bin/env python3
"""
Build dataset parquet files from original sources.

This script converts original dataset formats into standardized parquet files
with a common schema used throughout MIRAGE-Full.

Usage:
    python build_datasets.py                    # Build all datasets
    python build_datasets.py vqa_rad microvqa   # Build specific datasets
    python build_datasets.py --force            # Force rebuild even if exists
    python build_datasets.py --list             # List available datasets
"""

import argparse
import sys

# Import converters to register them
from mirage.datasets.converters import (
    VQARadConverter,
    MicroVQAConverter,
    MedXpertQAMMConverter,
    MMMUProConverter,
    VideoMMMUConverter,
    VideoMMEConverter,
    Phantom0Converter,
)
from mirage.datasets.base import DatasetRegistry


def main():
    parser = argparse.ArgumentParser(
        description="Build dataset parquet files from original sources"
    )
    parser.add_argument(
        "datasets",
        nargs="*",
        help="Datasets to build (default: all)"
    )
    parser.add_argument(
        "--force", "-f",
        action="store_true",
        help="Force rebuild even if parquet exists"
    )
    parser.add_argument(
        "--list", "-l",
        action="store_true",
        help="List available datasets"
    )
    
    args = parser.parse_args()
    
    if args.list:
        print("Available datasets:")
        for name in DatasetRegistry.list_datasets():
            print(f"  - {name}")
        return 0
    
    datasets_to_build = args.datasets or DatasetRegistry.list_datasets()
    
    print("=" * 60)
    print("Building Dataset Parquet Files")
    print("=" * 60)
    print(f"Datasets: {datasets_to_build}")
    print(f"Force rebuild: {args.force}")
    print()
    
    success = 0
    failed = 0
    
    for dataset_name in datasets_to_build:
        print(f"\n{'='*40}")
        print(f"Dataset: {dataset_name}")
        print(f"{'='*40}")
        
        try:
            dataset_cls = DatasetRegistry.get(dataset_name)
            dataset = dataset_cls()
            dataset.build(force=args.force)
            success += 1
        except Exception as e:
            print(f"  ✗ Error: {e}")
            import traceback
            traceback.print_exc()
            failed += 1
    
    print(f"\n{'='*60}")
    print(f"Complete: {success} success, {failed} failed")
    print(f"{'='*60}")
    
    return 1 if failed > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
