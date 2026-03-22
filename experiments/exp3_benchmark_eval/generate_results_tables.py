#!/usr/bin/env python3
"""Generate results tables from exp2 blind benchmark results."""

import json
import os
from pathlib import Path
import csv

def load_results(results_dir):
    """Load all results from JSON files."""
    results = {}
    
    for json_file in Path(results_dir).glob("*.json"):
        with open(json_file, 'r') as f:
            data = json.load(f)
            
        # Parse filename to extract info
        name = json_file.stem
        parts = name.replace("exp2-", "").replace("_results", "").split("-")
        
        # Extract model, condition, and benchmark
        if "gemini-2.5-pro" in name:
            model = "Gemini 2.5 Pro"
            rest = name.split("gemini-2.5-pro-")[1]
        elif "gemini-3-pro" in name:
            model = "Gemini 3 Pro"
            rest = name.split("gemini-3-pro-")[1]
        else:
            continue
            
        if "black_image" in rest:
            condition = "black_image"
            benchmark = rest.replace("black_image-", "").replace("_results", "")
        elif "no_image" in rest:
            condition = "no_image"
            benchmark = rest.replace("no_image-", "").replace("_results", "")
        else:
            continue
        
        # Get accuracy
        if 'accuracy' in data:
            if isinstance(data['accuracy'], dict) and 'total' in data['accuracy']:
                accuracy = data['accuracy']['total']
            else:
                accuracy = data['accuracy']
        elif 'llm_judge_accuracy' in data:
            accuracy = data['llm_judge_accuracy']
        else:
            continue
            
        # Get per_category if available
        per_category = None
        if 'accuracy' in data and isinstance(data['accuracy'], dict) and 'per_category' in data['accuracy']:
            per_category = data['accuracy']['per_category']
        
        # Store results
        key = (model, benchmark, condition)
        results[key] = {
            'accuracy': accuracy,
            'per_category': per_category,
            'dataset': data.get('dataset', benchmark)
        }
    
    return results

def create_overall_table(results):
    """Create table 1: Overall accuracy by model and benchmark."""
    # Organize data
    benchmarks = ['medxpertqa_mm', 'microvqa', 'mmmu_pro', 'video_mme', 'video_mmmu', 'vqa_rad']
    models = ['Gemini 2.5 Pro', 'Gemini 3 Pro']
    
    headers = ['Benchmark']
    for model in models:
        headers.extend([f'{model} (Black)', f'{model} (No Image)'])
    
    rows = []
    for benchmark in benchmarks:
        row = [benchmark.replace('_', ' ').title()]
        for model in models:
            black_key = (model, benchmark, 'black_image')
            no_key = (model, benchmark, 'no_image')
            
            black_acc = results.get(black_key, {}).get('accuracy', 0) * 100
            no_acc = results.get(no_key, {}).get('accuracy', 0) * 100
            
            row.append(f"{black_acc:.2f}%")
            row.append(f"{no_acc:.2f}%")
        
        rows.append(row)
    
    return headers, rows

def create_category_table(results):
    """Create table 2: Accuracy by category for each benchmark."""
    tables = {}
    
    benchmarks = ['medxpertqa_mm', 'microvqa', 'mmmu_pro', 'video_mme', 'video_mmmu']
    models = ['Gemini 2.5 Pro', 'Gemini 3 Pro']
    
    for benchmark in benchmarks:
        # Get categories from one of the results
        categories = None
        for model in models:
            for condition in ['black_image', 'no_image']:
                key = (model, benchmark, condition)
                if key in results and results[key]['per_category']:
                    categories = list(results[key]['per_category'].keys())
                    break
            if categories:
                break
        
        if not categories:
            continue
        
        headers = ['Category']
        for model in models:
            headers.extend([f'{model} (Black)', f'{model} (No Image)'])
        
        rows = []
        for category in sorted(categories):
            row = [category.replace('_', ' ').title()]
            for model in models:
                black_key = (model, benchmark, 'black_image')
                no_key = (model, benchmark, 'no_image')
                
                black_cat = results.get(black_key, {}).get('per_category', {}).get(category, {})
                no_cat = results.get(no_key, {}).get('per_category', {}).get(category, {})
                
                black_acc = black_cat.get('accuracy', 0) * 100 if black_cat else 0
                no_acc = no_cat.get('accuracy', 0) * 100 if no_cat else 0
                
                row.append(f"{black_acc:.2f}%")
                row.append(f"{no_acc:.2f}%")
            
            rows.append(row)
        
        tables[benchmark] = (headers, rows)
    
    return tables

def print_table(headers, rows):
    """Print a formatted table."""
    # Calculate column widths
    col_widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            col_widths[i] = max(col_widths[i], len(str(cell)))
    
    # Print header
    header_line = "  ".join(h.ljust(w) for h, w in zip(headers, col_widths))
    print(header_line)
    print("-" * len(header_line))
    
    # Print rows
    for row in rows:
        print("  ".join(str(cell).ljust(w) for cell, w in zip(row, col_widths)))

def save_csv(filepath, headers, rows):
    """Save table to CSV file."""
    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)

def main():
    results_dir = Path(__file__).parent / "results"
    results = load_results(results_dir)
    
    # Table 1: Overall results
    print("=" * 120)
    print("TABLE 1: OVERALL ACCURACY BY BENCHMARK AND MODEL")
    print("=" * 120)
    overall_headers, overall_rows = create_overall_table(results)
    print_table(overall_headers, overall_rows)
    print("\n\n")
    
    # Table 2: Category breakdowns
    print("=" * 120)
    print("TABLE 2: ACCURACY BY CATEGORY FOR EACH BENCHMARK")
    print("=" * 120)
    category_tables = create_category_table(results)
    
    for benchmark, (headers, rows) in category_tables.items():
        print(f"\n{benchmark.replace('_', ' ').upper()}")
        print("-" * 120)
        print_table(headers, rows)
        print("\n")
    
    # Save to CSV files
    output_dir = Path(__file__).parent / "tables"
    output_dir.mkdir(exist_ok=True)
    
    save_csv(output_dir / "overall_results.csv", overall_headers, overall_rows)
    print(f"\nSaved overall results to: {output_dir / 'overall_results.csv'}")
    
    for benchmark, (headers, rows) in category_tables.items():
        save_csv(output_dir / f"{benchmark}_categories.csv", headers, rows)
        print(f"Saved {benchmark} categories to: {output_dir / f'{benchmark}_categories.csv'}")

if __name__ == "__main__":
    main()
