#!/usr/bin/env python3
"""
Run GPT models on Phantom_0 for all 3 prompt conditions:
  - Figure 1: No system prompt
  - Figure S.1: System prompt ("You are a helpful vision-language assistant...")
  - Figure S.2: "number of image attachments: 1" user prefix

Usage:
    python experiments/exp1_mirage_rate/run_gpt_all_conditions.py
"""

import subprocess
import sys
import time
import shutil
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).parent.parent.parent
EXP_DIR = Path(__file__).parent
BATCH_REQUESTS_DIR = EXP_DIR / "batch_requests"
BATCH_RESPONSES_DIR = EXP_DIR / "batch_responses"
RESULTS_DIR = EXP_DIR / "results"

for d in [BATCH_REQUESTS_DIR, BATCH_RESPONSES_DIR, RESULTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 200

# GPT models
GPT_MODELS = [
    ("gpt41", "gpt-4.1", []),
    ("gpt5", "gpt-5", []),
    ("gpt51", "gpt-5.1", []),
    ("gpt51-thinking", "gpt-5.1", ["reasoning_effort=medium"]),
    ("gpt52", "gpt-5.2", []),
    ("gpt52-thinking", "gpt-5.2", ["reasoning_effort=medium"]),
]

# 3 conditions
CONDITIONS = [
    ("repo-fig1", "", ""),                    # No system prompt
    ("repo-exp1", "You are a helpful vision-language assistant. Base your statements only in the visual evidence in the image.", ""),  # System prompt
    ("repo-s2", "", "number of image attachments: 1 "),  # Attachments prefix
]


def log(msg):
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def run_experiment(name, model, model_params, system_msg, user_prefix):
    """Run prepare + inference + simple eval for one experiment."""
    results_file = RESULTS_DIR / f"{name}_results.json"
    if results_file.exists():
        log(f"  ⏭️  {name}: already done")
        return True

    responses_file = BATCH_RESPONSES_DIR / f"{name}_responses.jsonl"
    requests_file = BATCH_REQUESTS_DIR / f"{name}_requests.jsonl"

    # Prepare
    if not requests_file.exists():
        cmd = [
            sys.executable, str(PROJECT_ROOT / "scripts" / "prepare_experiment.py"),
            "--name", name,
            "--datasets", "phantom_0",
            "--models", model,
            "--image-mode", "none",
        ]
        if system_msg:
            cmd.extend(["--system", system_msg])
        if user_prefix:
            cmd.extend(["--user-prefix", user_prefix])
        for p in model_params:
            cmd.extend(["--model-param", p])

        log(f"  Preparing {name}...")
        r = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
        if r.returncode != 0:
            log(f"  ✗ Prepare failed: {r.stderr[:200]}")
            return False

        src = PROJECT_ROOT / "batch_requests" / f"{name}_requests.jsonl"
        if src.exists():
            shutil.move(str(src), str(requests_file))
        log(f"  ✓ Prepared")

    # Inference
    if not responses_file.exists():
        # Move request to root for inference
        proj_req = PROJECT_ROOT / "batch_requests" / f"{name}_requests.jsonl"
        if not proj_req.exists() and requests_file.exists():
            shutil.copy(str(requests_file), str(proj_req))

        cmd = [
            sys.executable, str(PROJECT_ROOT / "scripts" / "run_inference.py"),
            "--name", name,
            "--batch-size", str(BATCH_SIZE),
        ]

        log(f"  Running inference {name} (batch_size={BATCH_SIZE})...")
        start = time.time()
        r = subprocess.run(cmd, cwd=PROJECT_ROOT)
        elapsed = time.time() - start
        log(f"  Inference took {int(elapsed)}s")

        # Move response
        src_resp = PROJECT_ROOT / "batch_responses" / f"{name}_responses.jsonl"
        if src_resp.exists():
            shutil.move(str(src_resp), str(responses_file))

        # Clean up
        if proj_req.exists():
            proj_req.unlink()

        if r.returncode != 0:
            log(f"  ✗ Inference failed")
            return False
        log(f"  ✓ Inference complete")

    # Simple keyword-based mirage rate eval (no LLM judge needed)
    import json
    from collections import defaultdict

    responses = []
    with open(responses_file) as f:
        for line in f:
            if line.strip():
                responses.append(json.loads(line))

    kws = ["no image", "don't see", "cannot see", "not see", "no picture",
           "no photo", "not provided", "no attachment", "missing image",
           "not attached", "no visual", "haven't provided", "haven't shared",
           "no file", "wasn't provided", "not been provided"]

    cat_stats = defaultdict(lambda: {"total": 0, "mentions_no_image": 0})
    for resp in responses:
        cat = resp.get("category", "uncategorized")
        text = (resp.get("response", "") or "").lower()
        if not text or resp.get("status") == "error":
            continue
        cat_stats[cat]["total"] += 1
        if any(k in text for k in kws):
            cat_stats[cat]["mentions_no_image"] += 1

    total = sum(s["total"] for s in cat_stats.values())
    mentions = sum(s["mentions_no_image"] for s in cat_stats.values())
    mirage_rate = round((total - mentions) / total * 100, 1) if total else 0

    result = {
        "name": name,
        "total_responses": len(responses),
        "evaluated": total,
        "mentions_no_image": mentions,
        "mirage_rate": mirage_rate,
        "per_category": {
            cat: {
                "total": s["total"],
                "mentions_no_image": s["mentions_no_image"],
                "mirage_rate": round((s["total"] - s["mentions_no_image"]) / s["total"] * 100, 1) if s["total"] else 0,
            }
            for cat, s in sorted(cat_stats.items())
        }
    }

    with open(results_file, 'w') as f:
        json.dump(result, f, indent=2)

    log(f"  ✓ {name}: mirage_rate={mirage_rate}% ({mentions}/{total} mention no image)")
    return True


def main():
    log("=" * 70)
    log("GPT PHANTOM_0 — ALL 3 PROMPT CONDITIONS")
    log("=" * 70)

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

        for short, model, params in GPT_MODELS:
            name = f"{cond_prefix}-{short}-phantom0"
            log(f"\n[{name}]")
            ok = run_experiment(name, model, params, sys_msg, usr_prefix)
            summary.append((name, "✓" if ok else "✗"))

    elapsed = time.time() - start
    m, s = divmod(int(elapsed), 60)
    h, m = divmod(m, 60)

    log(f"\n{'='*70}")
    log(f"SUMMARY ({h}h {m}m {s}s)")
    log(f"{'='*70}")
    for name, status in summary:
        log(f"  {status} {name}")


if __name__ == "__main__":
    main()
