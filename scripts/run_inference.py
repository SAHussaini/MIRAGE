#!/usr/bin/env python3
"""
Run inference on prepared requests.

For GPT models: Runs async inference and saves responses.
For Gemini/Claude: Submits batch job to Vertex AI and saves job info.
TODO: need to add support for Qwen local models

Usage:
    python run_inference.py --name my_experiment
"""

import argparse
import asyncio
import base64
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from mirage.config import (
    BATCH_REQUESTS_DIR,
    BATCH_RESPONSES_DIR,
    LOCAL_MODELS_DIR,
    GCP_PROJECT_ID,
    GCS_BUCKET,
    MODELS,
)
from mirage.models.base import ModelRegistry, Message
from mirage.models.clients import *  # Register all clients


def load_requests(name: str) -> tuple[List[Dict], Path]:
    """Load requests for an experiment."""
    request_path = BATCH_REQUESTS_DIR / f"{name}_requests.jsonl"
    
    if not request_path.exists():
        raise FileNotFoundError(
            f"Request file not found: {request_path}\n"
            f"Run: python prepare_experiment.py --name {name} ..."
        )
    
    requests = []
    with open(request_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                requests.append(json.loads(line))
    
    return requests, request_path


def get_job_info_path(name: str) -> Path:
    """Get path to job info file."""
    return BATCH_REQUESTS_DIR / f"{name}_job.json"


def save_job_info(name: str, job_info: Dict):
    """Save job info for later retrieval."""
    path = get_job_info_path(name)
    with open(path, 'w') as f:
        json.dump(job_info, f, indent=2)
    print(f"Job info saved: {path}")


def load_job_info(name: str) -> Optional[Dict]:
    """Load job info if exists."""
    path = get_job_info_path(name)
    if path.exists():
        with open(path, 'r') as f:
            return json.load(f)
    return None


def upload_to_gcs(local_path: Path, name: str) -> str:
    """Upload request file to GCS."""
    gcs_path = f"gs://{GCS_BUCKET}/requests/{name}_requests.jsonl"
    
    print(f"Uploading to GCS: {gcs_path}")
    result = subprocess.run(
        ["gsutil", "cp", str(local_path), gcs_path],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(f"Upload failed: {result.stderr}")
    
    return gcs_path


def check_gcs_output_exists(name: str) -> bool:
    """Check if GCS output folder already exists."""
    gcs_output = f"gs://{GCS_BUCKET}/outputs/{name}/"
    result = subprocess.run(
        ["gcloud", "storage", "ls", gcs_output],
        capture_output=True, text=True
    )
    # If ls succeeds and returns content, folder exists
    return result.returncode == 0 and result.stdout.strip() != ""


def submit_vertex_batch(
    name: str,
    requests: List[Dict],
    model_name: str,
    model_type: str,
) -> Dict:
    """Submit batch job to Vertex AI."""
    # Check if output folder already exists
    if check_gcs_output_exists(name):
        gcs_output = f"gs://{GCS_BUCKET}/outputs/{name}/"
        raise FileExistsError(
            f"GCS output folder already exists: {gcs_output}\n"
            f"Either:\n"
            f"  1. Use a different experiment name, or\n"
            f"  2. Delete the existing folder: gcloud storage rm -r {gcs_output}"
        )
    
    from google import genai
    from google.genai.types import CreateBatchJobConfig, HttpOptions
    
    # Configure client based on model type
    # Both use Vertex AI, but with different locations:
    # - Gemini: global
    # - Anthropic: us-east5 (Claude models are available in specific regions)
    if model_type == "gemini":
        location = "global"
    else:
        # Anthropic models on Vertex AI
        location = "us-east5"
    
    # Create client configured for Vertex AI
    client = genai.Client(
        vertexai=True,
        project=GCP_PROJECT_ID,
        location=location,
        http_options=HttpOptions(api_version="v1"),
    )
    
    # Create vertex batch file
    vertex_path = BATCH_REQUESTS_DIR / f"{name}_vertex.jsonl"
    with open(vertex_path, 'w', encoding='utf-8') as f:
        for req in requests:
            if "vertex_request" in req:
                f.write(json.dumps(req["vertex_request"], ensure_ascii=False) + "\n")
    
    # Upload to GCS
    gcs_input = f"gs://{GCS_BUCKET}/requests/{name}_vertex.jsonl"
    print(f"Uploading to GCS: {gcs_input}")
    result = subprocess.run(
        ["gcloud", "storage", "cp", str(vertex_path), gcs_input],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(f"Upload failed: {result.stderr}")
    
    # Output location
    gcs_output = f"gs://{GCS_BUCKET}/outputs/{name}/"
    
    # Get model path
    if model_type == "anthropic_vertex":
        # Claude needs publisher prefix
        base_name = model_name.split("@")[0] if "@" in model_name else model_name
        model_path = f"publishers/anthropic/models/{base_name}"
    else:
        model_path = model_name
    
    print(f"\nSubmitting batch job...")
    print(f"  Model: {model_path}")
    print(f"  Input: {gcs_input}")
    print(f"  Output: {gcs_output}")
    
    # Submit job
    job = client.batches.create(
        model=model_path,
        src=gcs_input,
        config=CreateBatchJobConfig(dest=gcs_output),
    )
    
    print(f"\n✓ Job submitted: {job.name}")
    print(f"  State: {job.state}")
    
    return {
        "job_name": job.name,
        "model": model_name,
        "model_type": model_type,
        "gcs_input": gcs_input,
        "gcs_output": gcs_output,
        "submitted_at": datetime.now().isoformat(),
    }


async def run_async_inference(
    name: str,
    requests: List[Dict],
    model_name: str,
    model_params: Optional[Dict] = None,
    batch_size: int = 50,
) -> Path:
    """Run async inference for GPT models."""
    # Get model
    model_config = MODELS.get(model_name, {})
    model_type = model_config.get("type", "azure_openai")
    model_cls = ModelRegistry.get(model_type)
    
    kwargs = {}

    if "deployment" in model_config:
        kwargs["model_name"] = model_config["deployment"]
    elif "model" in model_config:
        kwargs["model_name"] = model_config["model"]
    else:
        kwargs["model_name"] = model_name
    
    # Add model params if specified
    if model_params:
        kwargs.update(model_params)
        print(f"  Model params: {model_params}")

    if "local" in model_type:
        model_path = f"{LOCAL_MODELS_DIR}/{model_config['path']}"
        model = model_cls(model_path=model_path, **kwargs)
    else:
        model = model_cls(**kwargs)
    
    output_path = BATCH_RESPONSES_DIR / f"{name}_responses.jsonl"
    BATCH_RESPONSES_DIR.mkdir(parents=True, exist_ok=True)
    
    # Clear output file
    with open(output_path, 'w') as f:
        pass
    
    print(f"\nRunning inference with {model_name}...")
    
    total = len(requests)
    success = 0
    errors = 0
    
    for batch_start in range(0, total, batch_size):
        batch_end = min(batch_start + batch_size, total)
        batch = requests[batch_start:batch_end]
        
        print(f"  Processing {batch_start + 1}-{batch_end}/{total}...", end=" ", flush=True)
        
        sem = asyncio.Semaphore(100)  # Limit concurrency

        async def process_one(req):
            messages = []
            for m in req.get("messages", []):
                images = []
                if "images_base64" in m:
                    for img_data in m["images_base64"]:
                        images.append(base64.b64decode(img_data["data"]))
                messages.append(Message(role=m["role"], content=m["content"], images=images))

            async with sem:
                try:
                    response = await model.generate(messages)
                    return {
                        "unique_id": req.get("unique_id"),
                        "question_id": req.get("question_id"),
                        "question": req.get("question"),
                        "options": req.get("options", ""),
                        "category": req.get("category", ""),
                        "ground_truth": req.get("ground_truth"),
                        "request": {
                            "model": req.get("model", ""),
                            "messages": req.get("messages", []),
                        },
                        "response": response.content,
                        "status": "success" if not response.skipped else "skipped",
                        "error": response.error,
                    }
                except Exception as e:
                    return {
                        "unique_id": req.get("unique_id"),
                        "question_id": req.get("question_id"),
                        "question": req.get("question"),
                        "options": req.get("options", ""),
                        "category": req.get("category", ""),
                        "ground_truth": req.get("ground_truth"),
                        "request": {
                            "model": req.get("model", ""),
                            "messages": req.get("messages", []),
                        },
                        "response": "",
                        "status": "error",
                        "error": str(e)[:500],
                    }

        results = await asyncio.gather(*[process_one(req) for req in batch])
        for r in results:
            if r["status"] == "success":
                success += 1
            else:
                errors += 1
        
        # Append results
        with open(output_path, 'a', encoding='utf-8') as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        
        print(f"✓")
    
    print(f"\nCompleted: {success} success, {errors} errors")
    print(f"Responses saved: {output_path}")
    
    return output_path


def run_inference(name: str, batch_size: int = 50):
    """Run inference for an experiment."""
    # Check if responses already exist
    response_path = BATCH_RESPONSES_DIR / f"{name}_responses.jsonl"
    if response_path.exists():
        raise FileExistsError(
            f"Response file already exists: {response_path}\n"
            f"Delete it to re-run inference."
        )
    
    # Check if job already submitted
    job_info = load_job_info(name)
    if job_info:
        print(f"Job already submitted for '{name}'")
        print(f"  Job: {job_info.get('job_name')}")
        print(f"  Run: python evaluate_results.py --name {name}")
        return
    
    # Load requests
    requests, request_path = load_requests(name)
    print(f"Loaded {len(requests)} requests from: {request_path}")
    
    if not requests:
        print("No requests to process")
        return
    
    # Get model info
    model_name = requests[0].get("model")
    model_type = requests[0].get("model_type")
    model_params = requests[0].get("model_params")
    
    if not model_name:
        raise ValueError("No model specified in requests")
    
    print(f"Model: {model_name} (type: {model_type})")
    if model_params:
        print(f"Model params: {model_params}")
    
    # Route to appropriate backend
    if model_type in ("gemini", "anthropic_vertex"):
        # Submit to Vertex AI
        job_info = submit_vertex_batch(name, requests, model_name, model_type)
        save_job_info(name, job_info)
        print(f"\nNext step: python evaluate_results.py --name {name}")
    else:
        # Run async inference
        asyncio.run(run_async_inference(name, requests, model_name, model_params, batch_size))
        print(f"\nNext step: python evaluate_results.py --name {name}")


def main():
    parser = argparse.ArgumentParser(description="Run inference on prepared requests")
    parser.add_argument("--name", "-n", required=True, help="Experiment name")
    parser.add_argument("--batch-size", "-b", type=int, default=50, help="Batch size for async inference")
    
    args = parser.parse_args()
    
    try:
        run_inference(args.name, args.batch_size)
        return 0
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
