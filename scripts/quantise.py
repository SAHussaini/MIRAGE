#!/usr/bin/env python3
"""
Usage:
    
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
    MODELS,
)
from mirage.models.base import ModelRegistry, Message
from mirage.models.clients import QwenClientLocal
from mirage.models.quantise.qwen_quantise import QuantAlgorithms, quantise
from mirage.models.base import BaseModel

# this method is a copy from `run_inference.py`
def get_qwen_model(model_name: str, model_path, model_kwargs: Optional[Dict] = None) -> BaseModel:
    model_config = MODELS.get(model_name, {})
    model_type = model_config.get("type", "qwen_local")
    model_cls = ModelRegistry.get(model_type)
    
    kwargs = {}
    if "deployment" in model_config:
        kwargs["model_name"] = model_config["deployment"]
    elif "model" in model_config:
        kwargs["model_name"] = model_config["model"]
    else:
        kwargs["model_name"] = model_name
    
    # Add model params if specified
    if model_kwargs:
        kwargs.update(model_kwargs)
        print(f"  Model params: {model_kwargs}")
    
    model = model_cls(model_name, model_path, **kwargs)
    return model

def quantise_qwen(models: List[dict], recipe: dict, calibration_data: str):
    for model in models:
        model_instance = get_qwen_model(model['name'], model['path'], model['kwargs'])
        quantise(model_instance.model, model_instance.tokeniser, recipe, calibration_data)

def main():
    parser = argparse.ArgumentParser(description="Quantise select models using the provided options")
    parser.add_argument("--models", "-m", type=str, required=True, help="JSON filepath specifying a list of models to quantise")
    parser.add_argument("--recipes", "-r", type=str, required=True, help="JSON filepath specifying a list of recipes to use for quantisation")
    parser.add_argument("--calibration_data", "-c", type=str, required=False, help="Filepath to the directory containing calibration data.")
    
    args = parser.parse_args()
    
    try:
        with open(args.models, "r") as f:
            models = json.load(f)

        with open(args.recipes, "r") as f:
            recipes = json.load(f)

        for recipe in recipes:
            quantise(models, recipe, args.calibration_data)
        return 0
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
