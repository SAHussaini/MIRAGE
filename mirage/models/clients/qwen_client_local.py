"""
This class encapsulates an API to communicate with locally installed Qwen VL models, specifically tailored for Qwen-3-VL.
It supports quantised variants of the local model.
"""
from mirage.models.base import BaseModel, ModelRegistry, Message, ModelResponse
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
import torch
import base64
from typing import List
from qwen_vl_utils import process_vision_info
import traceback

MAX_SEQUENCE_LENGTH=4096

# note that the preprocessing methods are kept outside the QwenClient to avoid expensive hashing when mapping HF datasets
def preprocess_data_sample(data_sample: dict, processor: AutoProcessor, is_inference: bool = None):
    print(f"[DEBUG] QwenClientLocal.preprocess_data_sample: unique_id={data_sample.get('unique_id', 'n/a')}, is_inference={is_inference}, image_count={len(data_sample.get('images', []))}")
    try:
        content_body = []

        for image in data_sample["images"]:
            encoded_image = base64.b64encode(image)
            encoded_image_text = encoded_image.decode("utf-8")
            base64_image = f"data:image;base64,{encoded_image_text}"

            content_body.append({
                "type": "image",
                "image": base64_image
            })

        # TODO: test how placing the text before the image affects mirage behaviour /edge case.
        if data_sample["question"]:
            sample_text = f"{data_sample['question']}. {data_sample['options']}"
            content_body.append({
                "type": "text",
                "text": sample_text
            })

        formatted_data_sample = [{ "role": "user", "content": content_body }]

        templated_data_sample =  processor.apply_chat_template(
            formatted_data_sample,
            tokenize=False,
            add_generation_prompt=True,
        )

        image_inputs, video_inputs = process_vision_info(formatted_data_sample)

        if is_inference:
            return processor(
                text=[templated_data_sample],
                images=image_inputs,
                padding=False,
                max_length=MAX_SEQUENCE_LENGTH,
                truncation=True,
                return_tensors="pt"
            )

        processed_data_sample = processor(
            text=[templated_data_sample],
            images=image_inputs,
            padding=False,
            max_length=MAX_SEQUENCE_LENGTH,
            truncation=True
        )
        print(f"[DEBUG] QwenClientLocal.preprocess_data_sample: processed_keys={list(processed_data_sample.keys())}, unique_id={data_sample.get('unique_id', 'n/a')}")

        return {
            **processed_data_sample,
            "preprocess_ok": True
        }
    except Exception as e:
        print(f"warning: qwen_client_local.preprocess_data_sample failed for sample ID '{data_sample['unique_id']}'\n" + str(e))
        return { 
            "input_ids": None,
            "attention_mask": None,
            "pixel_values": None,
            "image_grid_thw": None,
            "mm_token_type_ids": None,
            "preprocess_ok": False 
        }

def preprocess_data_samples(data_samples: List[dict], processor: AutoProcessor, is_inference: bool = False):
    return [preprocess_data_sample(data_sample, processor, is_inference) for data_sample in data_samples]

def preprocess_messages(messages: List[Message], processor: AutoProcessor, is_inference: bool = False):
    print(f"[DEBUG] QwenClientLocal.preprocess_messages: message_count={len(messages)}, is_inference={is_inference}")
    try:
        formatted_messages = [message.to_qwen_format() for message in messages]

        templated_messages =  processor.apply_chat_template(
            formatted_messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        image_inputs, video_inputs = process_vision_info(formatted_messages)

        if is_inference:
            return processor(
                text=templated_messages,
                images=image_inputs,
                padding=False,
                max_length=MAX_SEQUENCE_LENGTH,
                truncation=True,
                return_tensors="pt"
            )

        processed_messages = processor(
            text=templated_messages,
            images=image_inputs,
            padding=False,
            max_length=MAX_SEQUENCE_LENGTH,
            truncation=True,
            return_tensors="pt"
        )
        print(f"[DEBUG] QwenClientLocal.preprocess_messages: processed_keys={list(processed_messages.keys())}")

        return {
            **processed_messages,
            "preprocess_ok": True
        }
    except Exception as e:
        print("warning: qwen_client_local.preprocess_message failed.\n" + str(e))
        return { 
            "input_ids": None,
            "attention_mask": None,
            "pixel_values": None,
            "image_grid_thw": None,
            "mm_token_type_ids": None,
            "preprocess_ok": False 
        }

@ModelRegistry.register("qwen_local")
class QwenClientLocal(BaseModel):
    MODEL_TYPE = "qwen_local"

    def __init__(
        self,
        model_name,
        model_path,
        **generation_kwargs
    ):
        print(f"[DEBUG] QwenClientLocal.__init__: model_name={model_name}, model_path={model_path}, generation_kwargs={generation_kwargs}")
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation="kernels-community/flash-attn2"
        )
        print(f"[DEBUG] QwenClientLocal.__init__: model_loaded={type(model).__name__}, dtype={model.dtype}, device_map={model.hf_device_map if hasattr(model, 'hf_device_map') else 'n/a'}")

        processor = AutoProcessor.from_pretrained(model_path)
        print(f"[DEBUG] QwenClientLocal.__init__: processor_loaded={type(processor).__name__}")

        super().__init__(model_name=model_name, model=model, processor=processor, **generation_kwargs)

        # run a text-only message to ensure the model's decompression hook fires; for some reason, it wasnt firing for the vision tower when you pass an image response
        try:
            sample_message = [ "Hi" ]

            dummy_message = processor(text=sample_message, return_tensors="pt").to(model.device)

            with torch.no_grad():
                model(**dummy_message)
        except Exception as e:
            print(f"WARNING: The dummy text-only message wasn't processed correctly:\n{str(e)}\n{traceback.print_exec()}")

    async def generate(self, messages: List[Message]) -> ModelResponse:
        print(f"[DEBUG] QwenClientLocal.generate: message_count={len(messages)}")
        try:
            inputs = preprocess_messages(messages, self.processor, True)
            print(f"[DEBUG] QwenClientLocal.generate: preprocessed_input_keys={list(inputs.keys())}")

            inputs = inputs.to(self.model.device)
            print(f"[DEBUG] QwenClientLocal.generate: input_device={self.model.device}")

            generated_ids = self.model.generate(
                **inputs, 
                **self.generation_kwargs
            )
            print(f"[DEBUG] QwenClientLocal.generate: generated_ids_shape={generated_ids.shape}")
            generate_ids_trimmed = generated_ids[:, inputs.input_ids.shape[1]:]

            # # check if truncated
            eos = self.model.generation_config.eos_token_id
            eos = [eos] if isinstance(eos, int) else eos
            eos = torch.tensor(eos, device=generate_ids_trimmed.device)

            is_truncated = ~torch.isin(generate_ids_trimmed, eos).any(dim=1)

            if is_truncated.any():
                raise RuntimeError(f"{is_truncated.sum().item()} reponses were truncated")
            
            output_text = self.processor.batch_decode(
                generate_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )

            return ModelResponse(
                content=output_text[0],
                raw_response=generated_ids
            )
        except Exception as e:
            print("qwen_client_local.py exception: \n" + str(e))
            return ModelResponse(
                content="",
                error=f"warning: generate failed when attempting inference.\n" + str(e),
                skipped=True
            )