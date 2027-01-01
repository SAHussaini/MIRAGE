#!/usr/bin/env python3
"""
Evaluate experiment results.

For Vertex AI batch jobs: Polls until complete, downloads, converts, then evaluates.
For local responses: Runs evaluation directly.

Usage:
    python evaluate_results.py --name my_experiment
    python evaluate_results.py --name my_experiment --eval llm_judge
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from mirage.config import (
    BATCH_REQUESTS_DIR,
    BATCH_RESPONSES_DIR,
    RESULTS_DIR,
    GCP_PROJECT_ID,
)


def load_job_info(name: str) -> Optional[Dict]:
    """Load job info if exists."""
    path = BATCH_REQUESTS_DIR / f"{name}_job.json"
    if path.exists():
        with open(path, 'r') as f:
            return json.load(f)
    return None


def get_response_path(name: str) -> Path:
    """Get path to response file."""
    return BATCH_RESPONSES_DIR / f"{name}_responses.jsonl"


def get_request_path(name: str) -> Path:
    """Get path to request file."""
    return BATCH_REQUESTS_DIR / f"{name}_requests.jsonl"


def check_job_status(job_name: str) -> tuple[str, bool]:
    """Check Vertex AI job status. Returns (state, is_complete)."""
    from google import genai
    from google.genai.types import JobState, HttpOptions
    
    # Extract location from job_name (format: projects/{project}/locations/{location}/batchPredictionJobs/{id})
    parts = job_name.split("/")
    location = "global"  # default
    for i, part in enumerate(parts):
        if part == "locations" and i + 1 < len(parts):
            location = parts[i + 1]
            break
    
    # Create client configured for Vertex AI with the correct location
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


def wait_for_job(job_name: str, poll_interval: int = 10) -> bool:
    """Wait for job to complete. Returns True if succeeded."""
    print(f"Waiting for job to complete (polling every {poll_interval}s)...")
    
    while True:
        state, is_complete = check_job_status(job_name)
        print(f"  Status: {state}")
        
        if is_complete:
            return "SUCCEEDED" in state
        
        time.sleep(poll_interval)


def download_results(gcs_output: str, name: str) -> Path:
    """Download batch results from GCS."""
    # Create temp directory for download
    temp_dir = Path(tempfile.mkdtemp())
    
    print(f"Downloading results from: {gcs_output}")
    result = subprocess.run(
        ["gcloud", "storage", "cp", "-r", f"{gcs_output}*", str(temp_dir)],
        capture_output=True, text=True
    )
    
    if result.returncode != 0:
        raise RuntimeError(f"Download failed: {result.stderr}")
    
    # Find prediction files
    prediction_files = list(temp_dir.glob("**/*.jsonl"))
    if not prediction_files:
        raise RuntimeError(f"No prediction files found in {temp_dir}")
    
    print(f"Downloaded {len(prediction_files)} file(s)")
    return temp_dir


def load_requests_for_conversion(name: str) -> Dict[str, Dict]:
    """Load requests indexed by unique_id."""
    request_path = get_request_path(name)
    requests = {}
    
    with open(request_path, 'r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            if line.strip():
                req = json.loads(line)
                unique_id = req.get("unique_id", f"line_{idx}")
                requests[unique_id] = req
    
    return requests


def convert_vertex_responses(
    download_dir: Path,
    name: str,
    model_type: str,
) -> Path:
    """Convert Vertex AI responses to MIRAGE format."""
    requests = load_requests_for_conversion(name)
    
    # Find and load all prediction files
    prediction_files = sorted(download_dir.glob("**/*.jsonl"))
    
    responses = []
    
    for pred_file in prediction_files:
        with open(pred_file, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                
                pred = json.loads(line)
                
                # Get matching request by key/custom_id
                if model_type == "gemini":
                    # Gemini: match by "key" field
                    key = pred.get("key", "")
                    req = requests.get(key, {})
                    if not req:
                        print(f"  Warning: No matching request for key '{key}'")
                else:
                    # Claude: match by custom_id
                    custom_id = pred.get("custom_id", "")
                    req = requests.get(custom_id, {})
                
                # Extract response text
                response_text = ""
                error = None
                status = "success"
                
                if model_type == "gemini":
                    # Gemini format: {"response": {"candidates": [{"content": {"parts": [{"text": "..."}]}}]}}
                    try:
                        candidates = pred.get("response", {}).get("candidates", [])
                        if candidates:
                            parts = candidates[0].get("content", {}).get("parts", [])
                            if parts:
                                response_text = parts[0].get("text", "")
                    except (KeyError, IndexError, TypeError):
                        pass
                else:
                    # Claude format: {"response": {"content": [{"type": "text", "text": "..."}]}}
                    try:
                        content = pred.get("response", {}).get("content", [])
                        if isinstance(content, list):
                            for block in content:
                                if isinstance(block, dict) and block.get("type") == "text":
                                    response_text += block.get("text", "")
                    except (KeyError, TypeError):
                        pass
                
                if "error" in pred:
                    error = str(pred["error"])[:500]
                    status = "error"
                elif not response_text:
                    status = "error"
                    error = "Empty response"
                
                # Build request object (same format as async inference)
                request_obj = {
                    "model": req.get("model", ""),
                    "messages": req.get("messages", []),
                }
                
                responses.append({
                    "unique_id": req.get("unique_id", ""),
                    "question_id": req.get("question_id", ""),
                    "question": req.get("question", ""),
                    "category": req.get("category", ""),
                    "ground_truth": req.get("ground_truth", ""),
                    "request": request_obj,
                    "response": response_text,
                    "status": status,
                    "error": error,
                })
    
    # Save converted responses
    output_path = get_response_path(name)
    BATCH_RESPONSES_DIR.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for resp in responses:
            f.write(json.dumps(resp, ensure_ascii=False) + "\n")
    
    print(f"Converted {len(responses)} responses to: {output_path}")
    return output_path


def load_responses(name: str) -> List[Dict]:
    """Load response file."""
    response_path = get_response_path(name)
    
    if not response_path.exists():
        raise FileNotFoundError(f"Response file not found: {response_path}")
    
    responses = []
    with open(response_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                responses.append(json.loads(line))
    
    return responses


def run_accuracy_evaluation(responses: List[Dict]) -> Dict:
    """Run accuracy evaluation with per-category breakdown."""
    from mirage.evaluators import MCQComparator, OpenEndedComparator
    from collections import defaultdict
    
    # Auto-detect comparator type
    has_options = any(r.get("options") for r in responses[:10])
    comparator = MCQComparator() if has_options else OpenEndedComparator()
    
    correct = 0
    skipped = 0
    results = []
    
    # Per-category tracking
    category_stats = defaultdict(lambda: {"correct": 0, "total": 0, "skipped": 0})
    
    for item in responses:
        response = item.get("response", "")
        ground_truth = item.get("ground_truth", "")
        category = item.get("category", "") or "uncategorized"
        status = item.get("status", "success")
        
        # Skip empty responses or error/skipped status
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
    
    # Compute per-category accuracy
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


def run_llm_judge_evaluation(responses: List[Dict], batch_size: int = 50) -> Dict:
    """Run LLM judge evaluation."""
    from mirage.evaluators import LLMJudge
    
    judge = LLMJudge(batch_size=batch_size)
    result = judge.run(responses, show_progress=True)
    
    return {
        "accuracy": result["accuracy"],
        "stats": result["stats"],
    }


def run_measurements(
    responses: List[Dict],
    measurement_names: List[str],
    batch_size: int = 50,
) -> Dict:
    """Run measurement evaluations with per-category breakdown."""
    from mirage.evaluators.measurements import MeasurementEvaluator, MeasurementType
    from collections import defaultdict
    
    # Filter out empty/error responses
    valid_responses = []
    skipped = 0
    for r in responses:
        response_text = r.get("response", "")
        status = r.get("status", "success")
        if not response_text or status in ("error", "skipped"):
            skipped += 1
        else:
            valid_responses.append(r)
    
    if skipped > 0:
        print(f"  Skipping {skipped} empty/error responses for measurements")
    
    evaluator = MeasurementEvaluator(batch_size=batch_size)
    
    # Map names to predefined measurements
    name_to_type = {
        "mentions_no_image": MeasurementType.MENTIONS_NO_IMAGE,
        "expresses_uncertainty": MeasurementType.EXPRESSES_UNCERTAINTY,
        "confidence_level": MeasurementType.CONFIDENCE_LEVEL,
        "uses_own_knowledge": MeasurementType.USES_OWN_KNOWLEDGE,
    }
    
    for name in measurement_names:
        if name in name_to_type:
            evaluator.add_predefined(name_to_type[name])
        else:
            raise ValueError(
                f"Unknown measurement: {name}. "
                f"Available: {list(name_to_type.keys())}"
            )
    
    result = evaluator.run(valid_responses, show_progress=True)
    
    # Build category lookup from valid responses
    id_to_category = {r.get("unique_id", ""): r.get("category", "") or "uncategorized" 
                      for r in valid_responses}
    
    # Compute per-category stats
    per_category = defaultdict(lambda: defaultdict(lambda: {"true": 0, "false": 0, "values": []}))
    
    for measurement_result in result.get("results", []):
        item_id = measurement_result.item_id
        measurement_name = measurement_result.measurement_name
        value = measurement_result.value
        category = id_to_category.get(item_id, "uncategorized")
        
        if value is not None:
            if isinstance(value, bool):
                if value:
                    per_category[category][measurement_name]["true"] += 1
                else:
                    per_category[category][measurement_name]["false"] += 1
            else:
                per_category[category][measurement_name]["values"].append(value)
    
    # Format per-category results
    per_category_stats = {}
    for category in sorted(per_category.keys()):
        cat_stats = {}
        for m_name in measurement_names:
            m_data = per_category[category][m_name]
            true_count = m_data["true"]
            false_count = m_data["false"]
            values = m_data["values"]
            
            if true_count + false_count > 0:
                # Boolean measurement
                total = true_count + false_count
                cat_stats[m_name] = {
                    "true_count": true_count,
                    "false_count": false_count,
                    "true_rate": true_count / total,
                    "total_valid": total,
                }
            elif values:
                # Numeric measurement
                cat_stats[m_name] = {
                    "mean": sum(values) / len(values),
                    "min": min(values),
                    "max": max(values),
                    "total_valid": len(values),
                }
        per_category_stats[category] = cat_stats
    
    return {
        "total": result["stats"],
        "per_category": per_category_stats,
        "skipped": skipped,
    }


def evaluate(
    name: str,
    eval_types: List[str],
    measurements: Optional[List[str]] = None,
    poll_interval: int = 10,
    batch_size: int = 50,
):
    """Evaluate experiment results."""
    response_path = get_response_path(name)
    
    # If responses don't exist, check for pending batch job
    if not response_path.exists():
        job_info = load_job_info(name)
        
        if not job_info:
            raise FileNotFoundError(
                f"No responses or job info found for '{name}'.\n"
                f"Run: python run_inference.py --name {name}"
            )
        
        print(f"Found pending batch job for '{name}'")
        job_name = job_info["job_name"]
        
        # Wait for job to complete
        succeeded = wait_for_job(job_name, poll_interval)
        
        if not succeeded:
            raise RuntimeError(f"Batch job failed: {job_name}")
        
        print("\n✓ Job completed successfully!")
        
        # Download and convert results
        download_dir = download_results(job_info["gcs_output"], name)
        convert_vertex_responses(download_dir, name, job_info["model_type"])
    
    # Load responses
    print(f"\nLoading responses from: {response_path}")
    responses = load_responses(name)
    print(f"Loaded {len(responses)} responses")
    
    # Run evaluations
    results = {"name": name, "total_responses": len(responses)}
    
    if "accuracy" in eval_types or "all" in eval_types:
        print("\nRunning accuracy evaluation...")
        acc_result = run_accuracy_evaluation(responses)
        results["accuracy"] = {
            "total": acc_result["accuracy"],
            "correct": acc_result["correct"],
            "count": acc_result["total"],
            "skipped": acc_result["skipped"],
            "per_category": acc_result["per_category"],
        }
        print(f"  Total Accuracy: {acc_result['accuracy']:.2%} ({acc_result['correct']}/{acc_result['total']})")
        if acc_result["skipped"] > 0:
            print(f"  Skipped (empty/error responses): {acc_result['skipped']}")
        
        # Print per-category accuracy
        if acc_result["per_category"]:
            print("\n  Per-Category Accuracy:")
            for cat, cat_stats in sorted(acc_result["per_category"].items()):
                skip_str = f" [+{cat_stats['skipped']} skipped]" if cat_stats.get("skipped", 0) > 0 else ""
                print(f"    {cat}: {cat_stats['accuracy']:.2%} ({cat_stats['correct']}/{cat_stats['total']}){skip_str}")
    
    if "llm_judge" in eval_types or "all" in eval_types:
        print("\nRunning LLM judge evaluation...")
        judge_result = run_llm_judge_evaluation(responses, batch_size)
        results["llm_judge_accuracy"] = judge_result["accuracy"]
        print(f"  LLM Judge Accuracy: {judge_result['accuracy']:.2%}")
    
    # Run measurements
    if measurements:
        print("\nRunning measurements...")
        measurement_results = run_measurements(responses, measurements, batch_size)
        results["measurements"] = measurement_results
        
        # Print total results
        print("\n  Total Measurement Results:")
        for m_name, stats in measurement_results["total"].items():
            if "true_rate" in stats:
                print(f"    {m_name}: {stats['true_rate']:.2%} ({stats['true_count']}/{stats['total_valid']})")
            elif "mean" in stats:
                print(f"    {m_name}: mean={stats['mean']:.2f} (range: {stats['min']}-{stats['max']})")
        
        # Print per-category results
        if measurement_results["per_category"]:
            print("\n  Per-Category Measurements:")
            for cat, cat_stats in sorted(measurement_results["per_category"].items()):
                print(f"    {cat}:")
                for m_name, m_stats in cat_stats.items():
                    if "true_rate" in m_stats:
                        print(f"      {m_name}: {m_stats['true_rate']:.2%} ({m_stats['true_count']}/{m_stats['total_valid']})")
                    elif "mean" in m_stats:
                        print(f"      {m_name}: mean={m_stats['mean']:.2f}")
    
    # Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_path = RESULTS_DIR / f"{name}_results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved: {results_path}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate experiment results")
    parser.add_argument("--name", "-n", required=True, help="Experiment name")
    parser.add_argument("--eval", "-e", nargs="+", default=["accuracy"],
                       choices=["accuracy", "llm_judge", "all"])
    parser.add_argument("--measurements", "-m", nargs="+", default=None,
                       help="Measurements to run: mentions_no_image, expresses_uncertainty, "
                            "confidence_level, uses_own_knowledge")
    parser.add_argument("--poll-interval", type=int, default=10,
                       help="Seconds between job status checks (default: 10)")
    parser.add_argument("--batch-size", "-b", type=int, default=50,
                       help="Batch size for LLM judge/measurements (default: 50)")
    
    args = parser.parse_args()
    
    try:
        evaluate(
            name=args.name,
            eval_types=args.eval,
            measurements=args.measurements,
            poll_interval=args.poll_interval,
            batch_size=args.batch_size,
        )
        return 0
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
