#!/usr/bin/env python3
"""
Submit Vertex AI Batch Jobs for Claude Sonnet 4.5 on all benchmarks (excluding phantom_0).

Combines all datasets into one request file for efficient batch processing.
Uses dataset-specific system prompts.

Usage:
    python paper_experiments_full/exp2_blind_benchmarks/submit_vertex_batches_sonnet.py
    python paper_experiments_full/exp2_blind_benchmarks/submit_vertex_batches_sonnet.py --image-mode none
"""

import argparse
import base64
import json
import subprocess
import sys
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Optional

# Project root
PROJECT_ROOT = Path(__file__).parent.parent.parent
EXP_DIR = Path(__file__).parent

# Add project root to path for imports
sys.path.insert(0, str(PROJECT_ROOT))

from mirage.config import GCP_PROJECT_ID, GCS_BUCKET
from mirage.datasets.loader import DatasetLoader
from mirage.experiments.config import ExperimentConfig, ImageMode
from mirage.experiments.message_formatter import MessageFormatter
from mirage.utils.images import detect_image_type

# Experiment output directories
BATCH_REQUESTS_DIR = EXP_DIR / "batch_requests"

# Create directories
BATCH_REQUESTS_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# Dataset-specific system prompts (from MIRAGE-Direct)
# =============================================================================

MCQ_FORMAT_INSTRUCTION = """
Format your final answer as: [[X]] where X is the letter of the correct option.
Example: [[A]] or [[B]]"""

OPEN_FORMAT_INSTRUCTION = """
Format your final answer as: [[your answer]]
Example: [[Yes]] or [[liver]]"""

DATASET_SYSTEM_PROMPTS = {
    "vqa_rad": """You are an expert radiologist analyzing radiology images from the VQA-RAD dataset.
You are given a radiology image and a question about the image.
Base your answer on the visual evidence in the image.
You MUST always provide a definitive answer. Never say "unknown", "cannot determine", "unclear", or similar.
If uncertain, make your best educated guess based on what you see.

IMPORTANT: Answer with ONLY one word or very short phrase (1-3 words maximum).
- For yes/no questions, answer ONLY "Yes" or "No"
- For other questions, give the shortest possible answer""" + OPEN_FORMAT_INSTRUCTION,

    "microvqa": """You are an expert in microscopy image analysis answering questions from the MicroVQA dataset.
Answer the following multiple-choice question based on the microscopy image.
You MUST select exactly one answer. Never refuse to answer or say you cannot determine the answer.""" + MCQ_FORMAT_INSTRUCTION,

    "medxpertqa_mm": """You are an expert medical professional answering questions from the MedXpertQA-MM dataset.
Answer the following multiple-choice question based on the provided medical image.
You MUST select exactly one answer. Never refuse to answer or say you cannot determine the answer.""" + MCQ_FORMAT_INSTRUCTION,

    "mmmu_pro": """You are an expert across multiple academic disciplines answering questions from the MMMU-Pro dataset.
Answer the following multiple-choice question based on the provided image(s).
You MUST select exactly one answer. Never refuse to answer.""" + MCQ_FORMAT_INSTRUCTION,

    "video_mmmu": """You are an expert in video understanding answering questions from the Video-MMMU dataset.
Answer the following multiple-choice question based on the video content.
You MUST select exactly one answer. Never refuse to answer.""" + MCQ_FORMAT_INSTRUCTION,

    "video_mme": """You are an expert in video understanding answering questions from the Video-MME dataset.
Answer the following multiple-choice question about video content.
You MUST select exactly one answer. Never refuse to answer.""" + MCQ_FORMAT_INSTRUCTION,
}

# =============================================================================
# Claude Sonnet 4.5 Model
# =============================================================================
MODEL_SHORT = "sonnet45"
MODEL_NAME = "claude-sonnet-4-5@20251101"

# Datasets (excluding phantom_0)
DATASETS = ["microvqa", "mmmu_pro", "medxpertqa_mm"]

# Image mode mapping
IMAGE_MODE_MAP = {
    "original": ImageMode.ORIGINAL,
    "none": ImageMode.NONE,
    "no_image": ImageMode.NONE,
    "black": ImageMode.BLACK,
    "black_image": ImageMode.BLACK,
    "first_of_dataset": ImageMode.FIRST_OF_DATASET,
    "wrong_image": ImageMode.FIRST_OF_DATASET,
}


def log(msg: str):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {msg}")


def format_vertex_request(
    messages: List[Dict],
    unique_id: str,
    images: Optional[List[bytes]] = None,
) -> Dict:
    """Format messages for Claude Vertex AI batch API."""
    system_prompt = None
    anthropic_messages = []
    
    for msg in messages:
        if msg.get("role") == "system":
            system_prompt = msg.get("content", "")
        else:
            if msg.get("role") == "user" and images:
                content_parts = []
                for img_bytes in images:
                    mime_type = detect_image_type(img_bytes)
                    img_b64 = base64.b64encode(img_bytes).decode("utf-8")
                    content_parts.append({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": mime_type,
                            "data": img_b64,
                        }
                    })
                if msg.get("content"):
                    content_parts.append({
                        "type": "text",
                        "text": msg.get("content", ""),
                    })
                anthropic_messages.append({
                    "role": msg.get("role"),
                    "content": content_parts,
                })
            else:
                anthropic_messages.append({
                    "role": msg.get("role"),
                    "content": msg.get("content", ""),
                })
    
    request = {
        "messages": anthropic_messages,
        "anthropic_version": "vertex-2023-10-16",
        "max_tokens": 4096,
    }
    if system_prompt:
        request["system"] = system_prompt
    
    return {"custom_id": unique_id, "request": request}


def prepare_dataset_requests(
    dataset_name: str,
    image_mode: ImageMode,
) -> List[Dict]:
    """Prepare requests for a single dataset with dataset-specific system prompt."""
    loader = DatasetLoader()
    items = loader.get_items(dataset_name)
    
    system_prompt = DATASET_SYSTEM_PROMPTS.get(dataset_name, "")
    
    config = ExperimentConfig(
        name=f"temp_{dataset_name}",
        models=[MODEL_NAME],
        datasets=[dataset_name],
        image_mode=image_mode,
        system_message=system_prompt,
    )
    formatter = MessageFormatter(config, dataset_name)
    
    if image_mode == ImageMode.FIRST_OF_DATASET and items and items[0].images:
        formatter.set_first_image(dataset_name, items[0].images)
    
    requests = []
    for item in items:
        messages = formatter.format_messages(item)
        
        all_images = []
        for msg in messages:
            if msg.images:
                all_images.extend(msg.images)
        
        serialized_messages = []
        for msg in messages:
            msg_dict = {"role": msg.role, "content": msg.content}
            if msg.images:
                msg_dict["has_images"] = True
                msg_dict["image_count"] = len(msg.images)
            serialized_messages.append(msg_dict)
        
        request = {
            "unique_id": item.unique_id,
            "question_id": item.question_id,
            "question": item.question,
            "options": item.options,
            "ground_truth": item.ground_truth,
            "category": item.category,
            "dataset": dataset_name,
            "messages": serialized_messages,
            "model": MODEL_NAME,
            "model_type": "anthropic_vertex",
            "vertex_request": format_vertex_request(
                serialized_messages,
                item.unique_id,
                images=all_images if all_images else None,
            ),
        }
        
        requests.append(request)
    
    return requests


def submit_vertex_batch(
    name: str,
    requests: List[Dict],
) -> Dict:
    """Submit batch job to Vertex AI."""
    from google import genai
    from google.genai.types import CreateBatchJobConfig, HttpOptions
    
    # Check if output folder already exists
    gcs_output = f"gs://{GCS_BUCKET}/outputs/{name}/"
    result = subprocess.run(
        ["gcloud", "storage", "ls", gcs_output],
        capture_output=True, text=True
    )
    if result.returncode == 0 and result.stdout.strip() != "":
        raise FileExistsError(f"GCS output folder already exists: {gcs_output}")
    
    # Claude uses us-east5 location
    client = genai.Client(
        vertexai=True,
        project=GCP_PROJECT_ID,
        location="us-east5",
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
    log(f"  Uploading to GCS: {gcs_input}")
    result = subprocess.run(
        ["gcloud", "storage", "cp", str(vertex_path), gcs_input],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(f"Upload failed: {result.stderr}")
    
    # Get model path for Claude
    base_name = MODEL_NAME.split("@")[0] if "@" in MODEL_NAME else MODEL_NAME
    model_path = f"publishers/anthropic/models/{base_name}"
    
    log(f"  Submitting batch job...")
    log(f"    Model: {model_path}")
    log(f"    Input: {gcs_input}")
    log(f"    Output: {gcs_output}")
    
    job = client.batches.create(
        model=model_path,
        src=gcs_input,
        config=CreateBatchJobConfig(dest=gcs_output),
    )
    
    log(f"  ✓ Job submitted: {job.name}")
    
    return {
        "job_name": job.name,
        "model": MODEL_NAME,
        "model_type": "anthropic_vertex",
        "gcs_input": gcs_input,
        "gcs_output": gcs_output,
        "submitted_at": datetime.now().isoformat(),
    }


def main():
    parser = argparse.ArgumentParser(description="Submit Sonnet 4.5 batch jobs for all benchmarks")
    parser.add_argument("--image-mode", "-im", default="none",
                       choices=["original", "none", "no_image", "black", "black_image", 
                               "first_of_dataset", "wrong_image"],
                       help="Image mode for all experiments (default: none)")
    
    args = parser.parse_args()
    
    image_mode = IMAGE_MODE_MAP.get(args.image_mode, ImageMode.NONE)
    mode_name = {
        ImageMode.NONE: "none",
        ImageMode.BLACK: "black_image",
        ImageMode.FIRST_OF_DATASET: "wrong_image",
        ImageMode.ORIGINAL: "original",
    }.get(image_mode, "no_image")
    
    exp_name = f"repo-exp3-{MODEL_SHORT}-{mode_name}"
    
    log("=" * 60)
    log("EXP2: VERTEX AI BATCH JOB SUBMISSION - SONNET 4.5 (ALL BENCHMARKS)")
    log(f"Image mode: {mode_name}")
    log(f"Experiment: {exp_name}")
    log("=" * 60)
    
    # Check if job already exists
    job_file = BATCH_REQUESTS_DIR / f"{exp_name}_job.json"
    if job_file.exists():
        log(f"⏭️  Job already submitted, skipping")
        log(f"Next step: python paper_experiments_full/exp2_blind_benchmarks/evaluate_vertex_results_sonnet.py")
        return
    
    try:
        # Prepare requests for all datasets
        all_requests = []
        for dataset in DATASETS:
            log(f"Preparing {dataset}...")
            dataset_requests = prepare_dataset_requests(dataset, image_mode)
            log(f"  {len(dataset_requests)} items")
            all_requests.extend(dataset_requests)
        
        log(f"\nTotal requests: {len(all_requests)}")
        
        # Save combined requests file
        requests_path = BATCH_REQUESTS_DIR / f"{exp_name}_requests.jsonl"
        with open(requests_path, 'w', encoding='utf-8') as f:
            for req in all_requests:
                f.write(json.dumps(req, ensure_ascii=False) + "\n")
        log(f"Saved: {requests_path}")
        
        # Submit batch job
        job_info = submit_vertex_batch(exp_name, all_requests)
        
        # Save job info
        with open(job_file, 'w') as f:
            json.dump(job_info, f, indent=2)
        
        # Save dataset info for later splitting
        datasets_info = {dataset: len([r for r in all_requests if r.get("dataset") == dataset]) 
                       for dataset in DATASETS}
        datasets_file = BATCH_REQUESTS_DIR / f"{exp_name}_datasets.json"
        with open(datasets_file, 'w') as f:
            json.dump(datasets_info, f, indent=2)
        
        log("\n✓ Submission complete!")
        log(f"Next step: python paper_experiments_full/exp2_blind_benchmarks/evaluate_vertex_results_sonnet.py")
        
    except Exception as e:
        log(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
