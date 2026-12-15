"""
This class can be used to quantise HF or local models and save them to a local directory.
The LLM Compressor API is used for quantisation.
"""
from llmcompressor import oneshot
from llmcompressor.modifiers.awq import AWQModifier
from llmcompressor.modifiers.quantization.gptq import GPTQModifier
from compressed_tensors.offload import dispatch_model
import os
from mirage.models.base import ModelRegistry, Message
from typing import List
from mirage.config import QUANTISED_MODELS_DIR, SAMPLE_DATA_DIR
from mirage.utils.images import load_image_from_path
from enum import Enum
import torch
from datasets import load_dataset

def data_collator(batch):
    return {
        key: torch.tensor(value) for key, value in batch.items()
    }

async def quantise(model, tokeniser, recipe, calibration_dataset, model_kwargs):
    oneshot(model=model, recipe=recipe, dataset=calibration_dataset, tokenizer=tokeniser, data_collator=data_collator)

    print(f"--- SAMPLE GENERATION FOR {model_id} ---")
    dispatch_model(model)
    response = await model.generate(
        messages=[
            Message(
                role= "user",
                content="Describe this image",
                images=[os.path.join(SAMPLE_DATA_DIR, "sample_image_1")]
            )
        ]
    )
    
    if not response.error:
        print(response.content)
    else:
        print(f"warning: quantise for {model_id} failed to produce a response")
    print("--- GENERATION END ---")

    save_dir = model_name + "_" + recipe['name'].upper()
    model.save_pretrained(QUANTISED_MODELS_DIR / save_dir)
    tokeniser.save_pretrained(QUANTISED_MODELS_DIR / save_dir)
    