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
    
    # Add model params if specified
    if model_kwargs:
        model_kwargs.update(model_kwargs)
        print(f"  Model params: {model_kwargs}")
    
    model = model_cls(model_name, model_path, **model_kwargs)
    return model

async def quantise_qwen(models: List[dict], quantisation_config: dict):
    for model in models:
        model_instance = get_qwen_model(model['name'], model['path'], model['kwargs'])
        calibration_dataset = quantisation_config['calibration_dataset']
        calibration_data = loader.load_datasets_hf([calibration_dataset])[calibration_dataset]
        await quantise(model_instance, quantisation_config, calibration_data)

async def main():
    parser = argparse.ArgumentParser(description="Quantise select models using the provided options")
    parser.add_argument("--models", "-m", type=str, required=True, help="JSON filepath specifying a list of models to quantise")
    parser.add_argument("--quantisation_configs", "-r", type=str, required=True, help="JSON filepath specifying configs to use for quantisation, including recipes, sequential targets, calibration datasetes, etc.")
    
    args = parser.parse_args()
    
    try:
        with open(args.models, "r") as f:
            models = json.load(f)

        with open(args.quantisation_configs, "r") as f:
            quantisation_configs = json.load(f)

        for config in quantisation_configs:
            await quantise_qwen(models, config)
        return 0
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    asyncio.run(main())
