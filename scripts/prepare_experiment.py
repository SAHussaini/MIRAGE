#!/usr/bin/env python3
"""
Prepare experiment requests.

Creates a request file that can be processed by run_inference.py.

Usage:
    python prepare_experiment.py --name my_experiment --datasets vqa_rad --models gpt-5
    python prepare_experiment.py --name no_image_test --datasets phantom_0 --models gemini-3-pro-preview --image-mode none
"""

import argparse
import base64
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from mirage.config import BATCH_REQUESTS_DIR, MODELS
from mirage.datasets.loader import DatasetLoader
from mirage.experiments.config import ExperimentConfig, ImageMode
from mirage.experiments.message_formatter import MessageFormatter
from mirage.utils.images import detect_image_type


def parse_model_params(param_strings: Optional[List[str]]) -> Dict[str, Any]:
    """
    Parse model parameter strings into a dictionary.
    
    Args:
        param_strings: List of "key=value" strings
        
    Returns:
        Dictionary of parsed parameters with appropriate types
    """
    if not param_strings:
        return {}
    
    params = {}
    for param in param_strings:
        if "=" not in param:
            raise ValueError(f"Invalid model param format: '{param}'. Expected 'key=value'")
        
        key, value = param.split("=", 1)
        key = key.strip()
        value = value.strip()
        
        # Try to parse value as appropriate type
        # Try int
        try:
            params[key] = int(value)
            continue
        except ValueError:
            pass
        
        # Try float
        try:
            params[key] = float(value)
            continue
        except ValueError:
            pass
        
        # Try bool
        if value.lower() in ("true", "false"):
            params[key] = value.lower() == "true"
            continue
        
        # Keep as string
        params[key] = value
    
    return params


def get_model_type(model_name: str) -> str:
    """Get model type from config or infer from name."""
    if model_name in MODELS:
        return MODELS[model_name].get("type", "azure_openai")
    
    name_lower = model_name.lower()
    if "gemini" in name_lower:
        return "gemini"
    elif "claude" in name_lower:
        return "anthropic_vertex"
    elif "gpt" in name_lower:
        return "azure_openai"
    elif "qwen" in name_lower:
        return "qwen_local"
    return "azure_openai"


def format_vertex_request(
    messages: List[Dict],
    unique_id: str,
    model_type: str,
    model_name: str,
    model_params: Optional[Dict[str, Any]] = None,
    images: Optional[List[bytes]] = None,
) -> Dict:
    """
    Format messages for Vertex AI batch API.
    
    Args:
        messages: List of message dicts with role and content
        unique_id: Unique identifier for matching responses
        model_type: "gemini" or "anthropic_vertex"
        model_name: Model name string
        model_params: Optional generation parameters
        images: Optional list of image bytes to include
    """
    if model_type == "gemini":
        # Gemini format: {"key": "...", "request": {"contents": [...], "systemInstruction": {...}, "generationConfig": {...}}}
        # The "key" field is required to match responses since Gemini doesn't preserve order
        system_instruction = None
        contents = []
        
        for msg in messages:
            if msg.get("role") == "system":
                system_instruction = msg.get("content", "")
            else:
                # Build parts: images first, then text
                parts = []
                
                # Add images if this is a user message and we have images
                if msg.get("role") == "user" and images:
                    for img_bytes in images:
                        mime_type = detect_image_type(img_bytes)
                        img_b64 = base64.b64encode(img_bytes).decode("utf-8")
                        parts.append({
                            "inlineData": {
                                "mimeType": mime_type,
                                "data": img_b64,
                            }
                        })
                
                # Add text content
                if msg.get("content"):
                    parts.append({"text": msg.get("content", "")})
                
                contents.append({
                    "role": "user" if msg.get("role") == "user" else "model",
                    "parts": parts,
                })
        
        request = {"contents": contents}
        if system_instruction:
            request["systemInstruction"] = {"parts": [{"text": system_instruction}]}
        
        # Add generation config params if specified
        if model_params:
            gen_config = {}
            params_copy = model_params.copy()
            
            # Handle thinking configuration for specific Gemini models
            # gemini-3-pro-preview uses thinking_level (HIGH, MEDIUM, LOW, NONE)
            if "gemini-3" in model_name.lower() and "thinking_level" in params_copy:
                thinking_level = params_copy.pop("thinking_level")
                gen_config["thinkingConfig"] = {
                    "thinkingLevel": thinking_level.upper() if isinstance(thinking_level, str) else thinking_level
                }
            
            # gemini-2.5-pro uses thinking_budget (integer token count)
            if "gemini-2.5" in model_name.lower() and "thinking_budget" in params_copy:
                thinking_budget = params_copy.pop("thinking_budget")
                gen_config["thinkingConfig"] = {
                    "thinkingBudget": thinking_budget
                }
            
            # Add remaining params directly to generationConfig
            gen_config.update(params_copy)
            
            if gen_config:
                request["generationConfig"] = gen_config
        
        return {"key": unique_id, "request": request}
    
    else:  # Claude/Anthropic
        # Claude format: {"custom_id": "...", "request": {"messages": [...], "anthropic_version": "...", "max_tokens": ...}}
        system_prompt = None
        anthropic_messages = []
        
        for msg in messages:
            if msg.get("role") == "system":
                system_prompt = msg.get("content", "")
            else:
                # Build content: images first, then text (for user messages with images)
                if msg.get("role") == "user" and images:
                    content_parts = []
                    # Add images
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
                    # Add text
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
                    # No images - simple text content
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
        
        # Add model params if specified (Claude supports temperature, top_p, etc.)
        if model_params:
            request.update(model_params)
        
        return {"custom_id": unique_id, "request": request}


def prepare_requests(
    name: str,
    models: List[str],
    datasets: List[str],
    image_mode: ImageMode,
    system_message: str = "",
    user_prefix: str = "",
    user_suffix: str = "",
    model_params: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Prepare request file for an experiment.
    
    Returns path to the created request file.
    """
    output_path = BATCH_REQUESTS_DIR / f"{name}_requests.jsonl"
    
    # Check if file already exists
    if output_path.exists():
        raise FileExistsError(
            f"Request file already exists: {output_path}\n"
            f"Use a different experiment name or delete the existing file."
        )
    
    # Only support single model/dataset for simplicity
    if len(models) > 1 or len(datasets) > 1:
        raise ValueError(
            "For simplicity, prepare_experiment supports one model and one dataset.\n"
            "Run multiple times for different combinations."
        )
    
    model_name = models[0]
    dataset_name = datasets[0]
    model_type = get_model_type(model_name)
    
    print(f"Preparing experiment: {name}")
    print(f"  Model: {model_name} (type: {model_type})")
    print(f"  Dataset: {dataset_name}")
    print(f"  Image mode: {image_mode.value}")
    if model_params:
        print(f"  Model params: {model_params}")
    
    # Load dataset
    loader = DatasetLoader()
    items = loader.get_items(dataset_name)
    print(f"  Loaded {len(items)} items")
    
    # Create config and formatter
    config = ExperimentConfig(
        name=name,
        models=[model_name],
        datasets=[dataset_name],
        image_mode=image_mode,
        system_message=system_message,
        user_prompt_prefix=user_prefix,
        user_prompt_suffix=user_suffix,
    )
    formatter = MessageFormatter(config, dataset_name)
    
    # Cache first image if needed
    if image_mode == ImageMode.FIRST_OF_DATASET and items and items[0].images:
        formatter.set_first_image(dataset_name, items[0].images)
    
    # Build requests
    requests = []
    for item in items:
        messages = formatter.format_messages(item)
        
        # Collect images from messages (typically from the user message)
        all_images = []
        for msg in messages:
            if msg.images:
                all_images.extend(msg.images)
        
        # Serialize messages
        # For GPT models and Qwen local: embed images as base64 so run_inference can use them
        # For Vertex models: images go in vertex_request, just store metadata here
        serialized_messages = []
        for msg in messages:
            msg_dict = {"role": msg.role, "content": msg.content}
            if msg.images:
                if model_type in ("gemini", "anthropic_vertex"):
                    # For Vertex, just store metadata (images are in vertex_request)
                    msg_dict["has_images"] = True
                    msg_dict["image_count"] = len(msg.images)
                else:
                    # For GPT/Azure/Qwen local, embed images as base64
                    msg_dict["images_base64"] = [
                        {
                            "data": base64.b64encode(img).decode("utf-8"),
                            "mime_type": detect_image_type(img),
                        }
                        for img in msg.images
                    ]
            serialized_messages.append(msg_dict)
        
        request = {
            "unique_id": item.unique_id,
            "question_id": item.question_id,
            "question": item.question,
            "options": item.options,
            "ground_truth": item.ground_truth,
            "category": item.category,
            "messages": serialized_messages,
            "model": model_name,
            "model_type": model_type,
        }
        
        # Add model params if specified
        if model_params:
            request["model_params"] = model_params
        
        # Add Vertex AI format for Gemini/Claude (with images embedded as base64)
        if model_type in ("gemini", "anthropic_vertex"):
            request["vertex_request"] = format_vertex_request(
                serialized_messages, 
                item.unique_id, 
                model_type, 
                model_name, 
                model_params,
                images=all_images if all_images else None,
            )
        
        requests.append(request)
    
    # Save
    BATCH_REQUESTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        for req in requests:
            f.write(json.dumps(req, ensure_ascii=False) + "\n")
    
    print(f"  Saved {len(requests)} requests to: {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Prepare experiment requests")
    parser.add_argument("--name", "-n", required=True, help="Experiment name (must be unique)")
    parser.add_argument("--datasets", "-d", nargs="+", required=True, help="Dataset name")
    parser.add_argument("--models", "-m", nargs="+", required=True, help="Model name")
    parser.add_argument("--image-mode", "-im", default="original",
                       choices=["original", "none", "first_of_dataset", "black"])
    parser.add_argument("--system", "-s", default="", help="System message")
    parser.add_argument("--user-prefix", default="", help="User prompt prefix")
    parser.add_argument("--user-suffix", default="", help="User prompt suffix")
    parser.add_argument("--model-param", "-p", action="append", dest="model_params",
                       help="Model parameter as key=value (can be repeated). "
                            "Examples: --model-param temperature=0.7 --model-param seed=42")
    
    args = parser.parse_args()
    
    try:
        # Parse model params
        model_params = parse_model_params(args.model_params)
        
        prepare_requests(
            name=args.name,
            models=args.models,
            datasets=args.datasets,
            image_mode=ImageMode(args.image_mode),
            system_message=args.system,
            user_prefix=args.user_prefix,
            user_suffix=args.user_suffix,
            model_params=model_params,
        )
        print("\nNext step: python run_inference.py --name", args.name)
        return 0
    except Exception as e:
        print(f"Error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
