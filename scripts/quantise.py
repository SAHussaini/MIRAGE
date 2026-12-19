#!/usr/bin/env python3
"""
Usage:
    
TODO: we need to quantise the vision, language and projector in proportion to degradation, and research indicates that precision is a poor proxy for this (e.g. https://arxiv.org/html/2601.15287v1, https://arxiv.org/pdf/2605.19929, https://arxiv.org/pdf/2611.32096). We can reuse others' codes; might need to do our own experiment though.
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
from mirage.models.base import ModelRegistry
from mirage.datasets.loader import DatasetLoader
from mirage.models.quantise.qwen_quantise import quantise
from mirage.models.base import BaseModel

loader = DatasetLoader()

# this method is a copy from `run_inference.py`
def get_qwen_model(model_name: str, model_path: str, model_kwargs: Optional[Dict] = None) -> BaseModel:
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
    
    model = model_cls(model_path, **kwargs)
    return model

async def quantise_qwen(models: List[dict], recipe: dict, calibration_dataset: str):
    for model in models:
        model_instance = get_qwen_model(model['name'], model['path'], model['kwargs'])
        calibration_data = loader.load_datasets_hf([calibration_dataset])[calibration_dataset]
        await quantise(model_instance, recipe, calibration_data)

async def main():
    parser = argparse.ArgumentParser(description="Quantise select models using the provided options")
    parser.add_argument("--models", "-m", type=str, required=True, help="JSON filepath specifying a list of models to quantise")
    parser.add_argument("--recipes", "-r", type=str, required=True, help="JSON filepath specifying a list of recipes to use for quantisation")
    parser.add_argument("--calibration_dataset", "-c", type=str, required=False, help="The name of the dataset to use for calibration.")
    
    args = parser.parse_args()
    
    try:
        with open(args.models, "r") as f:
            models = json.load(f)

        with open(args.recipes, "r") as f:
            recipes = json.load(f)

        for recipe in recipes:
            await quantise_qwen(models, recipe, args.calibration_dataset)
        return 0
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
