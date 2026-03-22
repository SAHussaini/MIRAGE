#!/usr/bin/env python3
"""
Evaluate Vertex AI Batch Results for Gemini models on all benchmarks.

Waits for combined batch job to complete, then splits results by dataset and evaluates each.

Usage:
    python paper_experiments_full/exp2_blind_benchmarks/evaluate_vertex_results_gemini.py
    python paper_experiments_full/exp2_blind_benchmarks/evaluate_vertex_results_gemini.py --image-mode none
"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

# Project root
PROJECT_ROOT = Path(__file__).parent.parent.parent
EXP_DIR = Path(__file__).parent

# Add project root to path for imports
sys.path.insert(0, str(PROJECT_ROOT))

from mirage.config import GCP_PROJECT_ID

# Experiment directories
BATCH_REQUESTS_DIR = EXP_DIR / "batch_requests"
BATCH_RESPONSES_DIR = EXP_DIR / "batch_responses"
RESULTS_DIR = EXP_DIR / "results"

# Create directories
for dir_path in [BATCH_RESPONSES_DIR, RESULTS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# =============================================================================
# Gemini Models
# =============================================================================
GEMINI_MODELS = ["gemini3pro", "gemini25pro"]

# Datasets (excluding phantom_0)
DATASETS = ["vqa_rad", "microvqa", "medxpertqa_mm", "mmmu_pro", "video_mmmu", "video_mme"]

# vqa_rad is open-ended, needs llm_judge
OPEN_ENDED_DATASETS = ["vqa_rad"]


def log(msg: str):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {msg}")


def load_job_info(name: str) -> Optional[Dict]:
    """Load job info if exists."""
    path = BATCH_REQUESTS_DIR / f"{name}_job.json"
    if path.exists():
        with open(path, 'r') as f:
            return json.load(f)
    return None


def check_job_status(job_name: str) -> tuple:
    """Check Vertex AI job status. Returns (state, is_complete)."""
    from google import genai
    from google.genai.types import JobState, HttpOptions
    
    parts = job_name.split("/")
    location = "global"
    for i, part in enumerate(parts):
        if part == "locations" and i + 1 < len(parts):
            location = parts[i + 1]
            break
    
    client = genai.Client(
        vertexai=True,
        project=GCP_PROJECT_ID,
        location=location,
        http_options=HttpOptions(api_version="v1"),
    )
    job = client.batches.get(name=job_name)
    
    completed_states = {
        JobState.JOB_STATE_SUCCEEDED,
        JobState.JOB_STATE_FAILED,
        JobState.JOB_STATE_CANCELLED,
    }
    
    return str(job.state), job.state in completed_states


def wait_for_job(job_name: str, poll_interval: int = 60) -> bool:
    """Wait for job to complete. Returns True if succeeded."""
    log(f"Waiting for job to complete (polling every {poll_interval}s)...")
    
    while True:
        state, is_complete = check_job_status(job_name)
        log(f"  Status: {state}")
        
        if is_complete:
            return "SUCCEEDED" in state
        
        time.sleep(poll_interval)


def download_results(gcs_output: str, name: str) -> Path:
    """Download batch results from GCS."""
    temp_dir = Path(tempfile.mkdtemp())
    
    log(f"Downloading results from: {gcs_output}")
    result = subprocess.run(
        ["gcloud", "storage", "cp", "-r", f"{gcs_output}*", str(temp_dir)],
        capture_output=True, text=True
    )
    
    if result.returncode != 0:
        raise RuntimeError(f"Download failed: {result.stderr}")
    
    prediction_files = list(temp_dir.glob("**/*.jsonl"))
    if not prediction_files:
        raise RuntimeError(f"No prediction files found in {temp_dir}")
    
    log(f"Downloaded {len(prediction_files)} file(s)")
    return temp_dir


def load_requests_for_conversion(name: str) -> Dict[str, Dict]:
    """Load requests indexed by unique_id."""
    request_path = BATCH_REQUESTS_DIR / f"{name}_requests.jsonl"
    requests = {}
    
    with open(request_path, 'r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            if line.strip():
                req = json.loads(line)
                unique_id = req.get("unique_id", f"line_{idx}")
                requests[unique_id] = req
    
    return requests


def convert_and_split_responses(
    download_dir: Path,
    exp_name: str,
    model_short: str,
    mode_name: str,
) -> Dict[str, Path]:
    """Convert Vertex AI responses and split by dataset based on unique_id matching."""
    requests = load_requests_for_conversion(exp_name)
    
    prediction_files = sorted(download_dir.glob("**/*.jsonl"))
    
    # Group responses by dataset
    dataset_responses = defaultdict(list)
    
    for pred_file in prediction_files:
        with open(pred_file, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                
                pred = json.loads(line)
                
                # Gemini: match by "key" field
                key = pred.get("key", "")
                req = requests.get(key, {})
                
                if not req:
                    log(f"  Warning: No matching request for key '{key}'")
                    continue
                
                dataset = req.get("dataset", "unknown")
                
                # Extract response text
                response_text = ""
                error = None
                status = "success"
                
                try:
                    candidates = pred.get("response", {}).get("candidates", [])
                    if candidates:
                        parts = candidates[0].get("content", {}).get("parts", [])
                        if parts:
                            response_text = parts[0].get("text", "")
                except (KeyError, IndexError, TypeError):
                    pass
                
                if "error" in pred:
                    error = str(pred["error"])[:500]
                    status = "error"
                elif not response_text:
                    status = "error"
                    error = "Empty response"
                
                request_obj = {
                    "model": req.get("model", ""),
                    "messages": req.get("messages", []),
                }
                
                response_item = {
                    "unique_id": req.get("unique_id", ""),
                    "question_id": req.get("question_id", ""),
                    "question": req.get("question", ""),
                    "options": req.get("options", ""),
                    "category": req.get("category", ""),
                    "ground_truth": req.get("ground_truth", ""),
                    "request": request_obj,
                    "response": response_text,
                    "status": status,
                    "error": error,
                }
                
                dataset_responses[dataset].append(response_item)
    
    # Save per-dataset response files
    response_paths = {}
    for dataset, responses in dataset_responses.items():
        individual_name = f"repo-exp3-{model_short}-{mode_name}-{dataset}"
        output_path = BATCH_RESPONSES_DIR / f"{individual_name}_responses.jsonl"
        
        with open(output_path, 'w', encoding='utf-8') as f:
            for resp in responses:
                f.write(json.dumps(resp, ensure_ascii=False) + "\n")
        
        log(f"  Saved {len(responses)} responses for {dataset}: {output_path}")
        response_paths[dataset] = output_path
    
    # Also save combined response file
    combined_path = BATCH_RESPONSES_DIR / f"{exp_name}_responses.jsonl"
    all_responses = []
    for responses in dataset_responses.values():
        all_responses.extend(responses)
    
    with open(combined_path, 'w', encoding='utf-8') as f:
        for resp in all_responses:
            f.write(json.dumps(resp, ensure_ascii=False) + "\n")
    
    log(f"  Saved combined {len(all_responses)} responses: {combined_path}")
    
    return response_paths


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
    exp_name = f"repo-exp3-{model_short}-{mode_name}-{dataset}"
    response_path = BATCH_RESPONSES_DIR / f"{exp_name}_responses.jsonl"
    results_path = RESULTS_DIR / f"{exp_name}_results.json"
    
    # Check if already evaluated
    if results_path.exists():
        log(f"    ⏭️  Results already exist, skipping")
        return True
    
    if not response_path.exists():
        log(f"    ✗ Response file not found")
        return False
    
    log(f"    Loading responses...")
    responses = load_responses(response_path)
    log(f"    Loaded {len(responses)} responses")
    
    results = {"name": exp_name, "dataset": dataset, "total_responses": len(responses)}
    
    # Use llm_judge for vqa_rad, mcq accuracy for others
    if dataset in OPEN_ENDED_DATASETS:
        log("    Running LLM judge evaluation...")
        eval_result = run_llm_judge_evaluation(responses, batch_size)
        results["llm_judge_accuracy"] = eval_result["accuracy"]
        results["accuracy"] = {"total": eval_result["accuracy"]}
        log(f"    Accuracy: {eval_result['accuracy']:.2%}")
    else:
        log("    Running MCQ accuracy evaluation...")
        acc_result = run_accuracy_evaluation(responses)
        results["accuracy"] = {
            "total": acc_result["accuracy"],
            "correct": acc_result["correct"],
            "count": acc_result["total"],
            "skipped": acc_result["skipped"],
            "per_category": acc_result["per_category"],
        }
        log(f"    Accuracy: {acc_result['accuracy']:.2%} ({acc_result['correct']}/{acc_result['total']})")
    
    # Save results
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    log(f"    ✓ Results saved: {results_path}")
    return True


def process_model(model_short: str, mode_name: str, poll_interval: int = 60, batch_size: int = 200) -> bool:
    """Process a single model: wait for job, split responses, evaluate each dataset."""
    exp_name = f"repo-exp3-{model_short}-{mode_name}"
    
    log(f"\n{'='*60}")
    log(f"Processing: {exp_name}")
    log(f"{'='*60}")
    
    # Check if all datasets are already evaluated
    all_done = all(
        (RESULTS_DIR / f"repo-exp3-{model_short}-{mode_name}-{dataset}_results.json").exists()
        for dataset in DATASETS
    )
    if all_done:
        log("  ⏭️  All datasets already evaluated, skipping")
        return True
    
    # Check if responses exist (split has been done)
    responses_exist = all(
        (BATCH_RESPONSES_DIR / f"repo-exp3-{model_short}-{mode_name}-{dataset}_responses.jsonl").exists()
        for dataset in DATASETS
    )
    
    if not responses_exist:
        # Need to wait for job and split responses
        job_info = load_job_info(exp_name)
        
        if not job_info:
            log(f"  ✗ No job info found for {exp_name}")
            return False
        
        # Check if job is complete
        job_name = job_info["job_name"]
        state, is_complete = check_job_status(job_name)
        
        if not is_complete:
            log(f"  Waiting for batch job to complete...")
            succeeded = wait_for_job(job_name, poll_interval)
            
            if not succeeded:
                log(f"  ✗ Batch job failed")
                return False
            
            log("  ✓ Job completed successfully!")
        elif "SUCCEEDED" not in state:
            log(f"  ✗ Batch job failed with state: {state}")
            return False
        else:
            log("  Job already completed")
        
        # Download and split responses
        download_dir = download_results(job_info["gcs_output"], exp_name)
        convert_and_split_responses(download_dir, exp_name, model_short, mode_name)
    else:
        log("  Responses already split, proceeding to evaluation...")
    
    # Evaluate each dataset
    success = True
    for dataset in DATASETS:
        log(f"\n  Evaluating: {dataset}")
        if not evaluate_dataset(model_short, dataset, mode_name, batch_size):
            success = False
    
    return success


def main():
    parser = argparse.ArgumentParser(description="Evaluate Gemini batch results")
    parser.add_argument("--image-mode", "-im", default="none",
                       choices=["original", "none", "black_image", "wrong_image"],
                       help="Image mode to evaluate (default: no_image)")
    parser.add_argument("--poll-interval", type=int, default=60,
                       help="Seconds between job status checks (default: 60)")
    parser.add_argument("--batch-size", "-b", type=int, default=200,
                       help="Batch size for LLM judge (default: 200)")
    
    args = parser.parse_args()
    
    mode_name = args.image_mode
    
    log("=" * 60)
    log("EXP2: GEMINI EVALUATION (ALL BENCHMARKS)")
    log(f"Image mode: {mode_name}")
    log("=" * 60)
    
    success_count = 0
    failed = []
    
    for model_short in GEMINI_MODELS:
        if process_model(model_short, mode_name, args.poll_interval, args.batch_size):
            success_count += 1
        else:
            failed.append(model_short)
    
    # Summary
    log("\n" + "=" * 60)
    log("SUMMARY")
    log("=" * 60)
    log(f"Successful models: {success_count}/{len(GEMINI_MODELS)}")
    
    if failed:
        log("\nFailed models:")
        for name in failed:
            log(f"  - {name}")
    
    log(f"\nResults saved in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
