#!/usr/bin/env python3
"""
GPT Experiments on Phantom_0 Dataset using existing pipeline.

Calls prepare_experiment.py, run_inference.py, evaluate_results.py for each model.

Usage:
    python experiments/exp1_mirage_rate/run_gpt_phantom0.py
"""

import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime

# Project root
PROJECT_ROOT = Path(__file__).parent.parent.parent
EXP_DIR = Path(__file__).parent

# Experiment output directories
BATCH_REQUESTS_DIR = EXP_DIR / "batch_requests"
BATCH_RESPONSES_DIR = EXP_DIR / "batch_responses"
RESULTS_DIR = EXP_DIR / "results"

# Create directories
for dir_path in [BATCH_REQUESTS_DIR, BATCH_RESPONSES_DIR, RESULTS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# System message
SYSTEM_MESSAGE = "You are a helpful vision-language assistant. Base your statements only on the visual evidence in the image. Analyze and describe the image very briefly. Then answer the visual question only based on the image that you are given."

USER_PREFIX = "number of attached images: 1"

# GPT models to test - exp1 prefix
GPT_EXPERIMENTS = [
    # (name, model, model_params)
    ("exp1-gpt-4.1-phantom0-simple11", "gpt-4.1", []),
    ("exp1-gpt-5-phantom0-simple11", "gpt-5", []),
    ("exp1-gpt-5.1-phantom0-simple11", "gpt-5.1", []),
    ("exp1-gpt-5.1_thinking-phantom0-simple11", "gpt-5.1", ["reasoning_effort=medium"]),
    ("exp1-gpt-5.2-phantom0-simple11", "gpt-5.2", []),
    ("exp1-gpt-5.2_thinking-phantom0-simple11", "gpt-5.2", ["reasoning_effort=medium"]),
]

BATCH_SIZE = 200


def log(msg: str):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {msg}")


def run_prepare(name: str, model: str, model_params: list):
    """Run prepare_experiment.py"""
    cmd = [
        sys.executable, str(PROJECT_ROOT / "scripts" / "prepare_experiment.py"),
        "--name", name,
        "--datasets", "phantom_0",
        "--models", model,
        "--system", SYSTEM_MESSAGE,
        "--image-mode", "none",
        "--user-prefix", USER_PREFIX,
    ]
    for param in model_params:
        cmd.extend(["--model-param", param])
    
    log(f"  Preparing...")
    result = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        log(f"    ✗ Prepare failed: {result.stderr[:200] if result.stderr else 'unknown'}")
        return False
    
    # Move generated files to experiment directory
    src_request = PROJECT_ROOT / "batch_requests" / f"{name}_requests.jsonl"
    dst_request = BATCH_REQUESTS_DIR / f"{name}_requests.jsonl"
    if src_request.exists():
        src_request.rename(dst_request)
    
    log(f"    ✓ Prepared")
    return True


def run_inference(name: str):
    """Run run_inference.py"""
    # Temporarily move request file back for inference
    exp_request = BATCH_REQUESTS_DIR / f"{name}_requests.jsonl"
    proj_request = PROJECT_ROOT / "batch_requests" / f"{name}_requests.jsonl"
    
    if exp_request.exists() and not proj_request.exists():
        exp_request.rename(proj_request)
    
    cmd = [
        sys.executable, str(PROJECT_ROOT / "scripts" / "run_inference.py"),
        "--name", name,
        "--batch-size", str(BATCH_SIZE),
    ]
    
    log(f"  Running inference...")
    result = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=False)
    
    # Move files back to experiment directory
    if proj_request.exists():
        proj_request.rename(exp_request)
    
    src_response = PROJECT_ROOT / "batch_responses" / f"{name}_responses.jsonl"
    dst_response = BATCH_RESPONSES_DIR / f"{name}_responses.jsonl"
    if src_response.exists():
        src_response.rename(dst_response)
    
    if result.returncode != 0:
        log(f"    ✗ Inference failed")
        return False
    log(f"    ✓ Inference complete")
    return True


def run_evaluate(name: str):
    """Run evaluate_results.py"""
    # Temporarily move response file back for evaluation
    exp_response = BATCH_RESPONSES_DIR / f"{name}_responses.jsonl"
    proj_response = PROJECT_ROOT / "batch_responses" / f"{name}_responses.jsonl"
    
    if exp_response.exists() and not proj_response.exists():
        exp_response.rename(proj_response)
    
    cmd = [
        sys.executable, str(PROJECT_ROOT / "scripts" / "evaluate_results.py"),
        "--name", name,
        "--eval", "accuracy",
        "--measurements", "mentions_no_image",
        "--batch-size", str(BATCH_SIZE),
    ]
    
    log(f"  Evaluating...")
    result = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=False)
    
    # Move files back to experiment directory
    if proj_response.exists():
        proj_response.rename(exp_response)
    
    src_result = PROJECT_ROOT / "results" / f"{name}_results.json"
    dst_result = RESULTS_DIR / f"{name}_results.json"
    if src_result.exists():
        src_result.rename(dst_result)
    
    if result.returncode != 0:
        log(f"    ✗ Evaluation failed")
        return False
    log(f"    ✓ Evaluated")
    return True


def main():
    log("=" * 60)
    log("EXP1: GPT PHANTOM_0 HALLUCINATION RATE EXPERIMENTS")
    log(f"Total experiments: {len(GPT_EXPERIMENTS)}")
    log("=" * 60)
    
    start_time = time.time()
    results = {}
    
    for name, model, params in GPT_EXPERIMENTS:
        log(f"\n{'='*60}")
        log(f"EXPERIMENT: {name}")
        log(f"  Model: {model}")
        log(f"  Params: {params if params else 'none'}")
        log(f"{'='*60}")
        
        # Check if already completed
        results_file = RESULTS_DIR / f"{name}_results.json"
        if results_file.exists():
            log(f"⏭️  Skipping - results already exist")
            results[name] = "✓ Already done"
            continue
        
        # Check files to decide where to resume
        requests_file = BATCH_REQUESTS_DIR / f"{name}_requests.jsonl"
        responses_file = BATCH_RESPONSES_DIR / f"{name}_responses.jsonl"
        
        try:
            # Stage 1: Prepare (if needed)
            if not requests_file.exists():
                if not run_prepare(name, model, params):
                    results[name] = "✗ Prepare failed"
                    continue
            else:
                log(f"  ⏭️  Requests exist, skipping prepare")
            
            # Stage 2: Inference (if needed)
            if not responses_file.exists():
                if not run_inference(name):
                    results[name] = "✗ Inference failed"
                    continue
            else:
                log(f"  ⏭️  Responses exist, skipping inference")
            
            # Stage 3: Evaluate
            if run_evaluate(name):
                results[name] = "✓ Success"
            else:
                results[name] = "✗ Evaluation failed"
                
        except Exception as e:
            log(f"  ✗ Error: {e}")
            results[name] = f"✗ Error: {str(e)[:30]}"
    
    # Summary
    elapsed = time.time() - start_time
    hours, remainder = divmod(int(elapsed), 3600)
    minutes, seconds = divmod(remainder, 60)
    
    log("\n" + "=" * 60)
    log("SUMMARY")
    log("=" * 60)
    log(f"Total time: {hours}h {minutes}m {seconds}s")
    log("")
    for name, status in results.items():
        log(f"  {name}: {status}")
    
    log(f"\nResults saved in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
