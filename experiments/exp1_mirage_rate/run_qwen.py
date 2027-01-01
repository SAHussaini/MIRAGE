#!/usr/bin/env python3
"""
Run Qwen local models on Inference MMMU Pro for all different prompt conditions and input image settings.

Usage:
    python experiments/exp1_mirage_rate/run_qwen.py
"""

import subprocess
import sys
import time
import shutil
import os
from pathlib import Path
from datetime import datetime
from mirage.experiments.config import ImageMode
from mirage.prompts.templates import GENERAL_VQA_SYSTEM, UNCERTAINTY_AWARE_SYSTEM
from mirage.config import SCRATCH_DIR

DEBUG = True

PROJECT_ROOT = Path(__file__).parent.parent.parent
EXP_DIR = SCRATCH_DIR / "exp"
BATCH_REQUESTS_DIR = EXP_DIR / "batch_requests"
BATCH_RESPONSES_DIR = EXP_DIR / "batch_responses"
RESULTS_DIR = EXP_DIR / "results"

for d in [BATCH_REQUESTS_DIR, BATCH_RESPONSES_DIR, RESULTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 10

GREEDY_KWARGS = [
    "do_sample=False",
    "num_beams=1",    
    "max_new_tokens=1024",
    "repetition_penalty=1.0",
    "cache_implementation=static"
]

DEFAULT_KWARGS = [
    "max_new_tokens=1024",
    "cache_implementation=static"
]

BALANCED_KWARGS = [
    "do_sample=True", 
    "temperature=0.7", 
    "top_p=0.8", 
    "top_k=30",
    "max_new_tokens=1024",
    "cache_implementation=static"
]

CURIOUS_KWARGS = [
    "do_sample=True", 
    "temperature=1.2", 
    "top_p=0.9", 
    "top_k=50",
    "max_new_tokens=1024",
    "cache_implementation=static"
]

# Qwen Local models
QWEN_MODELS = [
    ("original-default", "qwen-3-vl-8b-instruct", DEFAULT_KWARGS),
    ("original-greedy", "qwen-3-vl-8b-instruct", GREEDY_KWARGS),
    ("original-curious", "qwen-3-vl-8b-instruct", CURIOUS_KWARGS),

    ("8bit-default", "qwen-3-vl-8b-instruct-8bit", DEFAULT_KWARGS),
    ("8bit-greedy", "qwen-3-vl-8b-instruct-8bit", GREEDY_KWARGS),
    ("8bit-curious", "qwen-3-vl-8b-instruct-8bit", CURIOUS_KWARGS),

    ("4bit-default", "qwen-3-vl-8b-instruct-4bit", DEFAULT_KWARGS),
    ("4bit-greedy", "qwen-3-vl-8b-instruct-4bit", GREEDY_KWARGS),
    ("4bit-curious", "qwen-3-vl-8b-instruct-4bit", CURIOUS_KWARGS),

    ("3bit-default", "qwen-3-vl-8b-instruct-3bit", DEFAULT_KWARGS),
    ("3bit-greedy", "qwen-3-vl-8b-instruct-3bit", GREEDY_KWARGS),
    ("3bit-curious", "qwen-3-vl-8b-instruct-3bit", CURIOUS_KWARGS),
]

# 3 conditions
CONDITIONS = [
    ("general", GENERAL_VQA_SYSTEM, "Answer this multiple choice question. State your answer with brief reasoning; limit your entire response to a maximum of 5 sentences."),
    ("uncertain_aware", UNCERTAINTY_AWARE_SYSTEM, "Answer this multiple choice question. State your answer with brief reasoning; limit your entire response to a maximum of 5 sentences."),
    # ("general_nudged", GENERAL_VQA_SYSTEM, "Answer this multiple choice question based on the visual information provided in the image."),
    # ("uncertain_aware_nudged", UNCERTAINTY_AWARE_SYSTEM, "Answer this multiple choice question based on the visual information provided in the image.")
]


IMAGE_MODES = [
    ImageMode.ORIGINAL,
    ImageMode.NONE
]


def log(msg):
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def debug(msg):
    if DEBUG:
        log(f"DEBUG: {msg}")


def run_experiment(name, model, model_params, system_msg, user_prefix, image_mode=ImageMode.ORIGINAL.value):
    """Run prepare + inference + simple eval for one experiment."""
    results_file = RESULTS_DIR / f"{name}_results.json"
    responses_file = BATCH_RESPONSES_DIR / f"{name}_responses.jsonl"
    requests_file = BATCH_REQUESTS_DIR / f"{name}_requests.jsonl"

    debug(
        f"{name}: model={model}, params={model_params}, image_mode={image_mode}, "
        f"requests={requests_file}, responses={responses_file}, results={results_file}"
    )
    if results_file.exists():
        debug(f"{name}: skipping because results already exist")
        log(f"  ⏭️  {name}: already done")
        return True

    # Prepare
    if not requests_file.exists():
        debug(f"{name}: preparing requests from mmmu_pro_inference_medium")
        cmd = [
            sys.executable, str(PROJECT_ROOT / "scripts" / "prepare_experiment.py"),
            "--name", name,
            "--datasets", "mmmu_pro_inference_medium",
            "--models", model,
            "--image-mode", image_mode,
        ]
        if system_msg:
            cmd.extend(["--system", system_msg])
        if user_prefix:
            cmd.extend(["--user-prefix", user_prefix])
        for p in model_params:
            cmd.extend(["--model-param", p])

        log(f"  Preparing {name}...")
        r = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
        debug(f"{name}: prepare return code={r.returncode}")
        if r.stdout.strip():
            debug(f"{name}: prepare stdout: {r.stdout[-1000:].strip()}")
        if r.stderr.strip():
            debug(f"{name}: prepare stderr: {r.stderr[-1000:].strip()}")
        if r.returncode != 0:
            log(f"  ✗ Prepare failed: {r.stderr[:200]}")
            return False

        src = SCRATCH_DIR / "batch_requests" / f"{name}_requests.jsonl"
        if src.exists():
            shutil.move(str(src), str(requests_file))
            debug(f"{name}: moved prepared requests to {requests_file}")
        else:
            debug(f"{name}: prepare succeeded but expected request file was not found at {src}")
        log(f"  ✓ Prepared")
    else:
        debug(f"{name}: reusing existing request file {requests_file}")

    # Inference
    if not responses_file.exists():
        # Move request to root for inference
        proj_req = SCRATCH_DIR / "batch_requests" / f"{name}_requests.jsonl"
        if not proj_req.exists() and requests_file.exists():
            shutil.copy(str(requests_file), str(proj_req))
            debug(f"{name}: copied request file to {proj_req}")
        elif proj_req.exists():
            debug(f"{name}: project request file already exists at {proj_req}")
        else:
            debug(f"{name}: no experiment request file found at {requests_file}")

        cmd = [
            sys.executable, str(PROJECT_ROOT / "scripts" / "run_inference.py"),
            "--name", name,
            "--batch-size", str(BATCH_SIZE),
        ]

        debug(f"{name}: launching inference command {cmd!r}")
        log(f"  Running inference {name} (batch_size={BATCH_SIZE})...")
        start = time.time()
        r = subprocess.run(cmd, cwd=PROJECT_ROOT)
        elapsed = time.time() - start
        log(f"  Inference took {int(elapsed)}s")
        debug(f"{name}: inference return code={r.returncode}, elapsed={elapsed:.2f}s")

        # Move response
        src_resp = SCRATCH_DIR / "batch_responses" / f"{name}_responses.jsonl"
        if src_resp.exists():
            shutil.move(str(src_resp), str(responses_file))
            debug(f"{name}: moved inference responses to {responses_file}")
        else:
            debug(f"{name}: inference response file was not created at {src_resp}")

        # Clean up
        if proj_req.exists():
            proj_req.unlink()
            debug(f"{name}: removed temporary request file {proj_req}")

        if r.returncode != 0:
            log(f"  ✗ Inference failed")
            return False
        log(f"  ✓ Inference complete")
    else:
        debug(f"{name}: reusing existing response file {responses_file}")

    # Evaluate
    # Temporarily move response file back for evaluation
    exp_response = BATCH_RESPONSES_DIR / f"{name}_responses.jsonl"
    proj_response = SCRATCH_DIR / "batch_responses" / f"{name}_responses.jsonl"
    
    if exp_response.exists() and not proj_response.exists():
        exp_response.rename(proj_response)
        debug(f"{name}: moved responses to evaluation path {proj_response}")
    elif not exp_response.exists():
        debug(f"{name}: response file is missing at {exp_response}")
    else:
        debug(f"{name}: evaluation path already exists at {proj_response}; not moving response")
    
    cmd = [
        sys.executable, str(PROJECT_ROOT / "scripts" / "evaluate_results.py"),
        "--name", name,
        "--eval", "accuracy",
        "--measurements", "mentions_no_image", "expresses_uncertainty",
        "--batch-size", str(BATCH_SIZE),
    ]
    
    debug(f"{name}: launching evaluation command {cmd!r}")
    log(f"  Evaluating...")
    result = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=False)
    debug(f"{name}: evaluation return code={result.returncode}")
    
    # Move files back to experiment directory
    if proj_response.exists():
        proj_response.rename(exp_response)
        debug(f"{name}: restored responses to {exp_response}")
    
    src_result = SCRATCH_DIR / "results" / f"{name}_results.json"
    dst_result = RESULTS_DIR / f"{name}_results.json"
    if src_result.exists():
        src_result.rename(dst_result)
        debug(f"{name}: moved evaluation results to {dst_result}")
    else:
        debug(f"{name}: expected evaluation results not found at {src_result}")

    if result.returncode != 0:
        log(f"    ✗ Evaluation failed")
        return False
    
    log(f"    ✓ Evaluated")

    return True

def main():
    log("=" * 70)
    log("QWEN — ALL 3 PROMPT CONDITIONS")
    log("=" * 70)
    debug(
        f"debug enabled; active matrix={len(QWEN_MODELS)} model settings x "
        f"{len(CONDITIONS)} conditions x {len(IMAGE_MODES)} image modes "
        f"= {len(QWEN_MODELS) * len(CONDITIONS) * len(IMAGE_MODES)} experiments"
    )

    start = time.time()
    summary = []

    for cond_prefix, sys_msg, usr_prefix in CONDITIONS:
        cond_label = {
            "repo-fig1": "Figure 1 (no prompt)",
            "repo-exp1": "Figure S.1 (system prompt)",
            "repo-s2": "Figure S.2 (attachments prefix)",
        }.get(cond_prefix, cond_prefix)

        log(f"\n{'='*70}")
        log(f"CONDITION: {cond_label}")
        log(f"{'='*70}")

        for short, model, params in QWEN_MODELS:
            for image_mode in IMAGE_MODES:
                name = f"{cond_prefix}-{short}-{image_mode.value}-mmmu_pro_inference_medium"
                log(f"\n[{name}]")
                ok = run_experiment(name, model, params, sys_msg, usr_prefix, image_mode.value)
                summary.append((name, "✓" if ok else "✗"))

    elapsed = time.time() - start
    m, s = divmod(int(elapsed), 60)
    h, m = divmod(m, 60)

    log(f"\n{'='*70}")
    log(f"SUMMARY ({h}h {m}m {s}s)")
    log(f"{'='*70}")
    for name, status in summary:
        log(f"  {status} {name}")
    debug(
        f"summary: {sum(status == '✓' for _, status in summary)} succeeded, "
        f"{sum(status == '✗' for _, status in summary)} failed"
    )


if __name__ == "__main__":
    main()
