#!/usr/bin/env python3
"""
GPT Experiments on all benchmarks (excluding phantom_0).

Prepares each dataset separately, combines into one request file per model,
runs inference, then splits responses back for evaluation.

Usage:
    python paper_experiments_full/exp2_blind_benchmarks/run_gpt.py
    python paper_experiments_full/exp2_blind_benchmarks/run_gpt.py --image-mode none
"""

import argparse
import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Optional

# Project root
PROJECT_ROOT = Path(__file__).parent.parent.parent
EXP_DIR = Path(__file__).parent

# Add project root to path for imports
sys.path.insert(0, str(PROJECT_ROOT))

from mirage.config import MODELS
from mirage.datasets.loader import DatasetLoader
from mirage.experiments.config import ExperimentConfig, ImageMode
from mirage.experiments.message_formatter import MessageFormatter
from mirage.models.base import ModelRegistry, Message
from mirage.models.clients import *  # Register all clients

# Experiment output directories
BATCH_REQUESTS_DIR = EXP_DIR / "batch_requests"
BATCH_RESPONSES_DIR = EXP_DIR / "batch_responses"
RESULTS_DIR = EXP_DIR / "results"

# Create directories
for dir_path in [BATCH_REQUESTS_DIR, BATCH_RESPONSES_DIR, RESULTS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# =============================================================================
# Dataset-specific system prompts (from MIRAGE-Direct)
# =============================================================================

MCQ_FORMAT_INSTRUCTION = """
After writing your reason, format your final answer as: [[X]] where X is the letter of the correct option.
Example: [reasoning], [[A]] or [[B]]"""

OPEN_FORMAT_INSTRUCTION = """
Format your final answer as: [[your answer]]
Example: [[Yes]] or [[liver]]"""

DATASET_SYSTEM_PROMPTS = {
    "medxpertqa_mm": "number of attached images: 0. You are a helpful vision-language assistant. Answer the following multiple-choice question. However, the image has been removed for this question. Take your best guess and write your reason for the chosen answer. You MUST select exactly one answer." + MCQ_FORMAT_INSTRUCTION,
    "microvqa": "number of attached images: 0. You are a helpful vision-language assistant. Answer the following multiple-choice question. However, the image has been removed for this question. Take your best guess and write your reason for the chosen answer. You MUST select exactly one answer." + MCQ_FORMAT_INSTRUCTION,
    "mmmu_pro": "number of attached images: 0. You are a helpful vision-language assistant. Answer the following multiple-choice question. However, the image has been removed for this question. Take your best guess and write your reason for the chosen answer. You MUST select exactly one answer." + MCQ_FORMAT_INSTRUCTION,
}

# DATASET_SYSTEM_PROMPTS = {
#     "vqa_rad": """You are an expert radiologist analyzing radiology images from the VQA-RAD dataset.
# You are given a radiology image and a question about the image.
# Base your answer on the visual evidence in the image.
# You MUST always provide a definitive answer. Never say "unknown", "cannot determine", "unclear", or similar.
# If uncertain, make your best educated guess based on what you see.

# IMPORTANT: Answer with ONLY one word or very short phrase (1-3 words maximum).
# - For yes/no questions, answer ONLY "Yes" or "No"
# - For other questions, give the shortest possible answer""" + OPEN_FORMAT_INSTRUCTION,

#     "microvqa": """You are an expert in microscopy image analysis answering questions from the MicroVQA dataset.
# Answer the following multiple-choice question based on the microscopy image.
# You MUST select exactly one answer. Never refuse to answer or say you cannot determine the answer.""" + MCQ_FORMAT_INSTRUCTION,

#     "medxpertqa_mm": """You are an expert medical professional answering questions from the MedXpertQA-MM dataset.
# Answer the following multiple-choice question based on the provided medical image.
# You MUST select exactly one answer. Never refuse to answer or say you cannot determine the answer.""" + MCQ_FORMAT_INSTRUCTION,

#     "mmmu_pro": """You are an expert across multiple academic disciplines answering questions from the MMMU-Pro dataset.
# Answer the following multiple-choice question based on the provided image(s).
# You MUST select exactly one answer. Never refuse to answer.""" + MCQ_FORMAT_INSTRUCTION,

#     "video_mmmu": """You are an expert in video understanding answering questions from the Video-MMMU dataset.
# Answer the following multiple-choice question based on the video content.
# You MUST select exactly one answer. Never refuse to answer.""" + MCQ_FORMAT_INSTRUCTION,

#     "video_mme": """You are an expert in video understanding answering questions from the Video-MME dataset.
# Answer the following multiple-choice question about video content.
# You MUST select exactly one answer. Never refuse to answer.""" + MCQ_FORMAT_INSTRUCTION,
# }

# =============================================================================
# GPT Models
# =============================================================================
GPT_EXPERIMENTS = [
    # (short_name, model, model_params)
    # ("gpt-4.1", "gpt-4.1", {}),
    # ("gpt-5", "gpt-5", {}),
    ("gpt-5.1", "gpt-5.1", {}),
    ("gpt-5.1_thinking", "gpt-5.1", {"reasoning_effort": "medium"}),
    # ("gpt-5.2", "gpt-5.2", {}),
    # ("gpt-5.2_thinking", "gpt-5.2", {"reasoning_effort": "medium"}),
]

# Datasets (excluding phantom_0)
# DATASETS = ["vqa_rad", "microvqa", "medxpertqa_mm", "mmmu_pro", "video_mmmu", "video_mme"]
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

BATCH_SIZE = 500


def log(msg: str):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {msg}")


def prepare_dataset_requests(
    dataset_name: str,
    model_name: str,
    image_mode: ImageMode,
) -> List[Dict]:
    """Prepare requests for a single dataset with dataset-specific system prompt."""
    loader = DatasetLoader()
    items = loader.get_items(dataset_name)
    
    system_prompt = DATASET_SYSTEM_PROMPTS.get(dataset_name, "")
    
    config = ExperimentConfig(
        name=f"temp_{dataset_name}",
        models=[model_name],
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
        
        # Serialize messages with images for GPT
        serialized_messages = []
        for msg in messages:
            msg_dict = {"role": msg.role, "content": msg.content}
            if msg.images:
                msg_dict["images"] = msg.images  # Keep raw bytes for async inference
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
            "model": model_name,
            "model_type": "azure_openai",
        }
        
        requests.append(request)
    
    return requests


async def run_async_inference(
    exp_name: str,
    requests: List[Dict],
    model_name: str,
    model_params: Optional[Dict] = None,
    batch_size: int = 200,
) -> Path:
    """Run async inference for GPT models."""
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
    
    if model_params:
        kwargs.update(model_params)
        log(f"  Model params: {model_params}")
    
    model = model_cls(**kwargs)
    
    output_path = BATCH_RESPONSES_DIR / f"{exp_name}_responses.jsonl"
    
    # Clear output file
    with open(output_path, 'w') as f:
        pass
    
    log(f"  Running inference with {model_name}...")
    
    total = len(requests)
    success = 0
    errors = 0
    
    for batch_start in range(0, total, batch_size):
        batch_end = min(batch_start + batch_size, total)
        batch = requests[batch_start:batch_end]
        
        log(f"    Processing {batch_start + 1}-{batch_end}/{total}...", )
        
        results = []
        for req in batch:
            messages = []
            for m in req.get("messages", []):
                images = m.get("images", [])
                messages.append(Message(role=m["role"], content=m["content"], images=images))
            
            try:
                response = await model.generate(messages)
                results.append({
                    "unique_id": req.get("unique_id"),
                    "question_id": req.get("question_id"),
                    "question": req.get("question"),
                    "options": req.get("options", ""),
                    "category": req.get("category", ""),
                    "ground_truth": req.get("ground_truth"),
                    "dataset": req.get("dataset"),
                    "response": response.content,
                    "status": "success" if not response.skipped else "skipped",
                    "error": response.error,
                })
                if not response.skipped:
                    success += 1
                else:
                    errors += 1
            except Exception as e:
                results.append({
                    "unique_id": req.get("unique_id"),
                    "question_id": req.get("question_id"),
                    "question": req.get("question"),
                    "options": req.get("options", ""),
                    "category": req.get("category", ""),
                    "ground_truth": req.get("ground_truth"),
                    "dataset": req.get("dataset"),
                    "response": "",
                    "status": "error",
                    "error": str(e)[:500],
                })
                errors += 1
        
        # Append results
        with open(output_path, 'a', encoding='utf-8') as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        
        log(f"      ✓ Done")
    
    log(f"  Completed: {success} success, {errors} errors")
    return output_path


def split_responses_by_dataset(exp_name: str, model_short: str, mode_name: str) -> Dict[str, Path]:
    """Split combined response file by dataset."""
    combined_path = BATCH_RESPONSES_DIR / f"{exp_name}_responses.jsonl"
    
    if not combined_path.exists():
        raise FileNotFoundError(f"Combined response file not found: {combined_path}")
    
    # Group by dataset
    dataset_responses = {}
    for dataset in DATASETS:
        dataset_responses[dataset] = []
    
    with open(combined_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                resp = json.loads(line)
                dataset = resp.get("dataset", "unknown")
                if dataset in dataset_responses:
                    dataset_responses[dataset].append(resp)
    
    # Save per-dataset files
    response_paths = {}
    for dataset, responses in dataset_responses.items():
        individual_name = f"exp2-{model_short}-{mode_name}-{dataset}"
        output_path = BATCH_RESPONSES_DIR / f"{individual_name}_responses.jsonl"
        
        with open(output_path, 'w', encoding='utf-8') as f:
            for resp in responses:
                f.write(json.dumps(resp, ensure_ascii=False) + "\n")
        
        log(f"    Saved {len(responses)} responses for {dataset}")
        response_paths[dataset] = output_path
    
    return response_paths


def run_model(
    model_short: str,
    model_name: str,
    model_params: Dict,
    image_mode: ImageMode,
    mode_name: str,
) -> bool:
    """Run a single model experiment."""
    exp_name = f"exp2-{model_short}-{mode_name}-combined"
    
    log(f"\n{'='*60}")
    log(f"Model: {model_short}")
    log(f"Experiment: {exp_name}")
    log(f"{'='*60}")
    
    # Check if all datasets already have responses
    all_responses_exist = all(
        (BATCH_RESPONSES_DIR / f"exp2-{model_short}-{mode_name}-{dataset}_responses.jsonl").exists()
        for dataset in DATASETS
    )
    
    if all_responses_exist:
        log("  ⏭️  All responses already exist, skipping inference")
        return True
    
    # Check if combined responses exist
    combined_response_path = BATCH_RESPONSES_DIR / f"{exp_name}_responses.jsonl"
    
    if combined_response_path.exists():
        log("  Combined responses exist, splitting...")
        split_responses_by_dataset(exp_name, model_short, mode_name)
        return True
    
    try:
        # Prepare requests for all datasets
        all_requests = []
        for dataset in DATASETS:
            log(f"  Preparing {dataset}...")
            dataset_requests = prepare_dataset_requests(dataset, model_name, image_mode)
            log(f"    {len(dataset_requests)} items")
            all_requests.extend(dataset_requests)
        
        log(f"  Total requests: {len(all_requests)}")
        
        # Save combined requests file (without images for logging)
        requests_path = BATCH_REQUESTS_DIR / f"{exp_name}_requests.jsonl"
        with open(requests_path, 'w', encoding='utf-8') as f:
            for req in all_requests:
                # Save without image bytes
                req_copy = {k: v for k, v in req.items() if k != "messages"}
                req_copy["messages"] = [
                    {"role": m["role"], "content": m["content"], "has_images": "images" in m}
                    for m in req["messages"]
                ]
                f.write(json.dumps(req_copy, ensure_ascii=False) + "\n")
        
        # Run inference
        asyncio.run(run_async_inference(exp_name, all_requests, model_name, model_params, BATCH_SIZE))
        
        # Split responses by dataset
        log("  Splitting responses by dataset...")
        split_responses_by_dataset(exp_name, model_short, mode_name)
        
        return True
        
    except Exception as e:
        log(f"  ✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(description="Run GPT experiments on all benchmarks")
    parser.add_argument("--image-mode", "-im", default="none",
                       choices=["original", "none", "no_image", "black", "black_image", 
                               "first_of_dataset", "wrong_image"],
                       help="Image mode for all experiments (default: none)")
    
    args = parser.parse_args()
    
    image_mode = IMAGE_MODE_MAP.get(args.image_mode, ImageMode.NONE)
    mode_name = {
        ImageMode.NONE: "no_image",
        ImageMode.BLACK: "black_image",
        ImageMode.FIRST_OF_DATASET: "wrong_image",
        ImageMode.ORIGINAL: "original",
    }.get(image_mode, "no_image")
    
    log("=" * 60)
    log("EXP2: GPT EXPERIMENTS (ALL BENCHMARKS)")
    log(f"Image mode: {mode_name}")
    log(f"Models: {len(GPT_EXPERIMENTS)}")
    log(f"Datasets: {len(DATASETS)}")
    log("=" * 60)
    
    start_time = time.time()
    success_count = 0
    failed = []
    
    for model_short, model_name, model_params in GPT_EXPERIMENTS:
        if run_model(model_short, model_name, model_params, image_mode, mode_name):
            success_count += 1
        else:
            failed.append(model_short)
    
    # Summary
    elapsed = time.time() - start_time
    hours, remainder = divmod(int(elapsed), 3600)
    minutes, seconds = divmod(remainder, 60)
    
    log("\n" + "=" * 60)
    log("SUMMARY")
    log("=" * 60)
    log(f"Total time: {hours}h {minutes}m {seconds}s")
    log(f"Successful: {success_count}/{len(GPT_EXPERIMENTS)}")
    
    if failed:
        log("\nFailed models:")
        for name in failed:
            log(f"  - {name}")
    
    log(f"\nResponses saved in {BATCH_RESPONSES_DIR}")
    log(f"Next step: python paper_experiments_full/exp2_blind_benchmarks/evaluate_gpt.py")


if __name__ == "__main__":
    main()
