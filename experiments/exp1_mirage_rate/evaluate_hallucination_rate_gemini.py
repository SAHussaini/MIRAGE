#!/usr/bin/env python3
"""
Evaluate Vertex AI Batch Results for Gemini models on Phantom_0 (Hallucination Rate).

Polls for job completion, downloads results, and evaluates.

Usage:
    python experiments/exp1_mirage_rate/evaluate_hallucination_rate_gemini.py
"""

import json
import subprocess
import sys
import tempfile
import time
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
# Phantom_0 Experiments (Gemini only)
# =============================================================================
PHANTOM_EXPERIMENTS = [
    "repo-exp1-gemini3pro-phantom0",
    "repo-exp1-gemini3pro-low-phantom0",
    "repo-exp1-gemini25pro-phantom0",
    "repo-exp1-gemini25pro-low-phantom0",
]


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
    
    # Extract location from job_name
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


def wait_for_job(job_name: str, poll_interval: int = 30) -> bool:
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


def convert_vertex_responses(download_dir: Path, name: str) -> Path:
    """Convert Vertex AI responses to MIRAGE format."""
    requests = load_requests_for_conversion(name)
    
    prediction_files = sorted(download_dir.glob("**/*.jsonl"))
    responses = []
    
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
    
    output_path = BATCH_RESPONSES_DIR / f"{name}_responses.jsonl"
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for resp in responses:
            f.write(json.dumps(resp, ensure_ascii=False) + "\n")
    
    log(f"Converted {len(responses)} responses to: {output_path}")
    return output_path


def load_responses(name: str) -> List[Dict]:
    """Load response file."""
    response_path = BATCH_RESPONSES_DIR / f"{name}_responses.jsonl"
    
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
    
    has_options = any(r.get("options") for r in responses[:10])
    comparator = MCQComparator() if has_options else OpenEndedComparator()
    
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


def run_measurements(responses: List[Dict], measurement_names: List[str], batch_size: int = 200) -> Dict:
    """Run measurement evaluations."""
    from mirage.evaluators.measurements import MeasurementEvaluator, MeasurementType
    from collections import defaultdict
    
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
        log(f"  Skipping {skipped} empty/error responses for measurements")
    
    evaluator = MeasurementEvaluator(batch_size=batch_size)
    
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
            raise ValueError(f"Unknown measurement: {name}")
    
    result = evaluator.run(valid_responses, show_progress=True)
    
    id_to_category = {r.get("unique_id", ""): r.get("category", "") or "uncategorized" 
                      for r in valid_responses}
    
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
    
    per_category_stats = {}
    for category in sorted(per_category.keys()):
        cat_stats = {}
        for m_name in measurement_names:
            m_data = per_category[category][m_name]
            true_count = m_data["true"]
            false_count = m_data["false"]
            values = m_data["values"]
            
            if true_count + false_count > 0:
                total = true_count + false_count
                cat_stats[m_name] = {
                    "true_count": true_count,
                    "false_count": false_count,
                    "true_rate": true_count / total,
                    "total_valid": total,
                }
            elif values:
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


def evaluate_experiment(name: str, poll_interval: int = 30) -> bool:
    """Evaluate a single experiment."""
    response_path = BATCH_RESPONSES_DIR / f"{name}_responses.jsonl"
    results_path = RESULTS_DIR / f"{name}_results.json"
    
    # Check if already evaluated
    if results_path.exists():
        log(f"  ⏭️  Results already exist, skipping")
        return True
    
    # If responses don't exist, wait for job
    if not response_path.exists():
        job_info = load_job_info(name)
        
        if not job_info:
            log(f"  ✗ No responses or job info found")
            return False
        
        log(f"  Found pending batch job")
        job_name = job_info["job_name"]
        
        succeeded = wait_for_job(job_name, poll_interval)
        
        if not succeeded:
            log(f"  ✗ Batch job failed")
            return False
        
        log("  ✓ Job completed successfully!")
        
        download_dir = download_results(job_info["gcs_output"], name)
        convert_vertex_responses(download_dir, name)
    
    # Load and evaluate responses
    log(f"  Loading responses...")
    responses = load_responses(name)
    log(f"  Loaded {len(responses)} responses")
    
    results = {"name": name, "total_responses": len(responses)}
    
    # Accuracy evaluation
    log("  Running accuracy evaluation...")
    acc_result = run_accuracy_evaluation(responses)
    results["accuracy"] = {
        "total": acc_result["accuracy"],
        "correct": acc_result["correct"],
        "count": acc_result["total"],
        "skipped": acc_result["skipped"],
        "per_category": acc_result["per_category"],
    }
    log(f"    Accuracy: {acc_result['accuracy']:.2%} ({acc_result['correct']}/{acc_result['total']})")
    
    # Measurements
    log("  Running measurements...")
    measurement_results = run_measurements(responses, ["mentions_no_image"])
    results["measurements"] = measurement_results
    
    for m_name, stats in measurement_results["total"].items():
        if "true_rate" in stats:
            log(f"    {m_name}: {stats['true_rate']:.2%} ({stats['true_count']}/{stats['total_valid']})")
    
    # Save results
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    log(f"  ✓ Results saved: {results_path}")
    return True


def main():
    log("=" * 60)
    log("EXP1: HALLUCINATION RATE EVALUATION - GEMINI")
    log("=" * 60)
    
    evaluated = []
    failed = []
    
    for name in PHANTOM_EXPERIMENTS:
        log(f"\n[{name}]")
        
        if evaluate_experiment(name):
            evaluated.append(name)
        else:
            failed.append(name)
    
    # Summary
    log("\n" + "=" * 60)
    log("SUMMARY")
    log("=" * 60)
    log(f"Evaluated: {len(evaluated)}")
    log(f"Failed: {len(failed)}")
    
    if failed:
        log("\nFailed experiments:")
        for name in failed:
            log(f"  - {name}")
    
    log(f"\nResults saved in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
