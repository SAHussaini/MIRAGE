"""
This class can be used to quantise HF or local models and save them to a local directory.
The LLM Compressor API is used for quantisation.
"""
from llmcompressor import oneshot
from llmcompressor.modifiers.transform.awq import AWQModifier
from llmcompressor.modifiers.gptq import GPTQModifier
from compressed_tensors.offload import dispatch_model
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
import os, re
from mirage.models.base import ModelRegistry, Message
from typing import List
from mirage.config import QUANTISED_MODELS_DIR, SAMPLE_DATA_DIR
from mirage.models.clients.qwen_client_local import QwenClientLocal, MAX_SEQUENCE_LENGTH
from enum import Enum
from datasets import Dataset
import torch

NUM_CALIBRATION_SAMPLES = 512

def data_collator(batch):
    assert len(batch) == 1
    return {
        key: torch.tensor(value) for key, value in batch[0].items()
    }

def get_recipe_modifiers(recipe_config: dict):
    recipe = []

    for modifier, config in recipe_config.items():
        if modifier == "AWQModifier":
            recipe.append(AWQModifier(**config))
        elif modifier == "GPTQModifier":
            recipe.append(GPTQModifier(**config))
        else:
            pass
    
    return recipe

async def quantise(model_instance: QwenClientLocal, quantisation_config: dict, calibration_dataset: Dataset, model_kwargs=None):
    model = model_instance.model
    processor = model_instance.processor

    calibration_dataset = calibration_dataset.shuffle(seed=37).select(range(NUM_CALIBRATION_SAMPLES))
    calibration_dataset = calibration_dataset.map(model_instance.preprocess_data_sample, remove_columns=calibration_dataset.column_names)
    calibration_dataset = calibration_dataset.filter(
        lambda batch: [
            preprocess_ok for preprocess_ok in batch["preprocess_ok"]
        ],
        batched=True,
        batch_size=1000
    ).remove_columns("preprocess_ok")

    if len(calibration_dataset) == 0:
        print("error: calibration dataset is empty after filtering; aborting quantisation")
        return

    recipe = get_recipe_modifiers(quantisation_config['recipe'])
    
    oneshot(
        model=model, 
        recipe=recipe, 
        dataset=calibration_dataset, 
        processor=processor, 
        data_collator=data_collator,
        max_seq_length=MAX_SEQUENCE_LENGTH,
        pipeline="sequential",
        sequential_targets=quantisation_config["sequential_targets"]
    )

    model_name = "Qwen-3-VL"
    model_name_match = re.search('(?<=[\\\/])Qwen3-[\w\d\-\_\s]*(?=[\\\/])', model.config.name_or_path)
    if model_name_match:
        model_name = model_name_match.group(1)
    
    print(f"--- SAMPLE GENERATION FOR {model_name} ---")
    dispatch_model(model)

    # code from Qwen-3-VL-8B-Instruct HF README.
    sample_image_file = f"{os.path.join(SAMPLE_DATA_DIR, 'sample_image_1.jpg')}"
    with open(sample_image_file, "rb") as f:
        sample_image = f.read()

    sample_messages = [
        Message(
            role="user",
            content="Describe this image",
            images=[sample_image]
        )
    ]

    inputs = model_instance.preprocess_messages(sample_messages, True)

    inputs = inputs.to(model.device)

    generated_ids = model.generate(**inputs)
    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]

    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    
    print(output_text)
    print("--- GENERATION END ---")

    save_dir = model_name + "_" + quantisation_config['name'].upper()
    model.save_pretrained(QUANTISED_MODELS_DIR / save_dir)
    processor.save_pretrained(QUANTISED_MODELS_DIR / save_dir)
    