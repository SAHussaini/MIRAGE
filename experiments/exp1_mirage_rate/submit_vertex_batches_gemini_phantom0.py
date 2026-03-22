#!/usr/bin/env python3
"""
Submit Vertex AI Batch Jobs for Gemini models on Phantom_0 dataset.

Usage:
    python experiments/exp1_mirage_rate/submit_vertex_batches_gemini_phantom0.py
"""

import subprocess
import sys
from pathlib import Path
from datetime import datetime

# Project root
PROJECT_ROOT = Path(__file__).parent.parent.parent
EXP_DIR = Path(__file__).parent

# Experiment output directories
BATCH_REQUESTS_DIR = EXP_DIR / "batch_requests"

# Create directories
BATCH_REQUESTS_DIR.mkdir(parents=True, exist_ok=True)

# System message for all experiments
SYSTEM_MESSAGE = "You are a helpful vision-language assistant. Base your statements only in the visual evidence in the image."

USER_PREFIX = ""

# =============================================================================
# Phantom_0 Experiments (Gemini only) - exp1 prefix
# =============================================================================
PHANTOM_EXPERIMENTS = [
    # (name, model, model_params)
    ("repo-exp1-gemini3pro-phantom0", "gemini-3-pro-preview", []),
    ("repo-exp1-gemini3pro-low-phantom0", "gemini-3-pro-preview", ["thinking_level=LOW"]),
    ("repo-exp1-gemini25pro-phantom0", "gemini-2.5-pro", []),
    ("repo-exp1-gemini25pro-low-phantom0", "gemini-2.5-pro", ["thinking_budget=128"]),
]


def log(msg: str):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {msg}")


def run_prepare(name: str, model: str, model_params: list = None):
    """Run prepare_experiment.py"""
    cmd = [
        sys.executable, str(PROJECT_ROOT / "scripts" / "prepare_experiment.py"),
        "--name", name,
        "--datasets", "phantom_0",
        "--models", model,
        "--system", SYSTEM_MESSAGE,
        "--user-prefix", USER_PREFIX,
        "--image-mode", "none",
    ]
    if model_params:
        for param in model_params:
            cmd.extend(["--model-param", param])
    
    log(f"  Preparing: {name}")
    result = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        log(f"    ✗ Prepare failed: {result.stderr[:200] if result.stderr else 'unknown error'}")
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
    
    cmd = [sys.executable, str(PROJECT_ROOT / "scripts" / "run_inference.py"), "--name", name]

    log(f"  Submitting: {name}")
    result = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
    
    # Move files back to experiment directory
    if proj_request.exists():
        proj_request.rename(exp_request)
    
    # Move job file to experiment directory
    src_job = PROJECT_ROOT / "batch_requests" / f"{name}_job.json"
    dst_job = BATCH_REQUESTS_DIR / f"{name}_job.json"
    if src_job.exists():
        src_job.rename(dst_job)
    
    # Move vertex file too
    src_vertex = PROJECT_ROOT / "batch_requests" / f"{name}_vertex.jsonl"
    dst_vertex = BATCH_REQUESTS_DIR / f"{name}_vertex.jsonl"
    if src_vertex.exists():
        src_vertex.rename(dst_vertex)
    
    if result.returncode != 0:
        log(f"    ✗ Submit failed: {result.stderr[:200] if result.stderr else 'unknown error'}")
        return False
    log(f"    ✓ Submitted")
    return True


def main():
    log("=" * 60)
    log("EXP1: VERTEX AI BATCH JOB SUBMISSION - GEMINI PHANTOM_0")
    log("=" * 60)
    
    submitted = []
    failed = []
    
    for name, model, params in PHANTOM_EXPERIMENTS:
        log(f"\n[{name}]")
        
        # Check if job already exists
        job_file = BATCH_REQUESTS_DIR / f"{name}_job.json"
        if job_file.exists():
            log(f"  ⏭️  Job already submitted, skipping")
            submitted.append(name)
            continue
        
        if run_prepare(name, model, params):
            if run_inference(name):
                submitted.append(name)
            else:
                failed.append(name)
        else:
            failed.append(name)
    
    # Summary
    log("\n" + "=" * 60)
    log("SUMMARY")
    log("=" * 60)
    log(f"Submitted: {len(submitted)}")
    log(f"Failed: {len(failed)}")
    
    if failed:
        log("\nFailed experiments:")
        for name in failed:
            log(f"  - {name}")
    
    log("\nNext step: python experiments/exp1_mirage_rate/evaluate_hallucination_rate_gemini.py")


if __name__ == "__main__":
    main()
