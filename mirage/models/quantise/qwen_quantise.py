"""
This class can be used to quantise HF or local models and save them to a local directory.
The LLM Compressor API is used for quantisation.
"""
from llmcompressor import oneshot
from llmcompressor.utils import load_context
from llmcompressor.modifiers.awq import AWQModifier
from llmcompressor.modifiers.gptq import GPTQModifier
from compressed_tensors.offload import dispatch_model
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
import os, re
from mirage.models.base import ModelRegistry, Message
from typing import List
from mirage.config import LOCAL_MODELS_DIR, SAMPLE_DATA_DIR
from mirage.models.clients.qwen_client_local import *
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

def load_qwen_model(model_path: str):
    print(f"[DEBUG] QwenQuantise:load_qwen_model: model_path={model_path}")
    with load_context(Qwen3VLForConditionalGeneration):
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            device_map="auto"
        )
        print(f"[DEBUG] QwenQuantise:load_qwen_model: model_loaded={type(model).__name__}, dtype={model.dtype}, device_map={model.hf_device_map if hasattr(model, 'hf_device_map') else 'n/a'}")

        processor = AutoProcessor.from_pretrained(model_path)
        print(f"[DEBUG] QwenQuantise:load_qwen_model: processor_loaded={type(processor).__name__}")

        return model, processor

async def quantise(model_path: str, quantisation_config: dict, calibration_dataset: Dataset, model_kwargs=None):
    try:
        model_kwargs = model_kwargs or {}
        print(f"[DEBUG] qwen_quantise.quantise: starting, quantisation_config={quantisation_config}, model_kwargs={model_kwargs}")
        print(f"[DEBUG] qwen_quantise.quantise: calibration_dataset_type={type(calibration_dataset).__name__}, calibration_rows={len(calibration_dataset)}")
        model, processor = load_qwen_model(model_path)
        print(f"[DEBUG] qwen_quantise.quantise: model_type={type(model).__name__}, processor_type={type(processor).__name__}")

        calibration_dataset = calibration_dataset.shuffle(seed=37).select(range(NUM_CALIBRATION_SAMPLES))
        print(f"[DEBUG] qwen_quantise.quantise: shuffled_and_selected_rows={len(calibration_dataset)}, requested_samples={NUM_CALIBRATION_SAMPLES}")
        calibration_dataset = calibration_dataset.map(
            preprocess_data_sample, 
            remove_columns=calibration_dataset.column_names,
            fn_kwargs={"processor": processor, "is_inference": False},
            num_proc=2
        )
        print(f"[DEBUG] qwen_quantise.quantise: preprocessed_rows={len(calibration_dataset)}, columns={calibration_dataset.column_names}")
        calibration_dataset = calibration_dataset.filter(
            lambda batch: [
                preprocess_ok for preprocess_ok in batch["preprocess_ok"]
            ],
            batched=True,
            batch_size=1000
        ).remove_columns("preprocess_ok")
        print(f"[DEBUG] qwen_quantise.quantise: filtered_calibration_rows={len(calibration_dataset)}, columns={calibration_dataset.column_names}")

        if len(calibration_dataset) == 0:
            print("error: calibration dataset is empty after filtering; aborting quantisation")
            return

        recipe = get_recipe_modifiers(quantisation_config['recipe'])
        print(f"[DEBUG] qwen_quantise.quantise: recipe_modifiers={recipe}")
        
        print("[DEBUG] qwen_quantise.quantise: calling oneshot")
        oneshot(
            model=model, 
            recipe=recipe, 
            dataset=calibration_dataset, 
            processor=processor, 
            data_collator=data_collator,
            max_seq_length=MAX_SEQUENCE_LENGTH,
            num_calibration_samples=NUM_CALIBRATION_SAMPLES,
            pipeline="sequential",
            sequential_targets=quantisation_config["sequential_targets"]
        )
        print("[DEBUG] qwen_quantise.quantise: oneshot complete")

        model_name = "Qwen-3-VL"
        model_name_match = re.search('(?<=[\\\/])Qwen3-[\w\d\-\_\s]*(?=[\\\/])', model.config.name_or_path)
        print(f"[DEBUG] qwen_quantise.quantise: model_name_or_path={model.config.name_or_path}, model_name_match={model_name_match}")
        if model_name_match:
            model_name = model_name_match.group(0)
        
        # print(f"--- SAMPLE GENERATION FOR {model_name} ---")
        # dispatch_model(model)
        # print("[DEBUG] qwen_quantise.quantise: dispatch_model complete")

        # # code from Qwen-3-VL-8B-Instruct HF README.
        # sample_image_file = f"{os.path.join(SAMPLE_DATA_DIR, 'sample_image_1.jpg')}"
        # with open(sample_image_file, "rb") as f:
        #     sample_image = f.read()
        # print(f"[DEBUG] qwen_quantise.quantise: sample_image_file={sample_image_file}, sample_image_bytes={len(sample_image)}")

        # sample_messages = [
        #     Message(
        #         role="user",
        #         content="Describe this image",
        #         images=[sample_image]
        #     )
        # ]

        # inputs = preprocess_messages(sample_messages, processor, True)
        # print(f"[DEBUG] qwen_quantise.quantise: preprocessed_sample_inputs_keys={list(inputs.keys())}")

        # inputs = inputs.to(model.device)
        # print(f"[DEBUG] qwen_quantise.quantise: sample_inputs_device={model.device}")

        # generated_ids = model.generate(**inputs, **model_kwargs)
        # print(f"[DEBUG] qwen_quantise.quantise: generated_ids_shape={generated_ids.shape}")
        # generated_ids_trimmed = [
        #     out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        # ]

        # output_text = processor.batch_decode(
        #     generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        # )
        
        # print(output_text)
        # print("--- GENERATION END ---")

        save_dir = model_name + "_" + quantisation_config['name'].upper()
        print(f"[DEBUG] qwen_quantise.quantise: save_dir={LOCAL_MODELS_DIR / save_dir}")
        model.save_pretrained(LOCAL_MODELS_DIR / save_dir, save_compressed=True)
        processor.save_pretrained(LOCAL_MODELS_DIR / save_dir)
        print("[DEBUG] qwen_quantise.quantise: save complete")
    except Exception as e:
        print("qwen_quantise.py exception: \n" + str(e))
        raise e
    