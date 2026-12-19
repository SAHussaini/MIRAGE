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

MAX_SEQUENCE_LENGTH=2048

@ModelRegistry.register("qwen_local")
class QwenClientLocal(BaseModel):
    MODEL_TYPE = "qwen_local"

    def __init__(
        self,
        model_name,
        model_path,
        **generation_kwargs
    ):
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            attn_implementation='flash_attention_2',
            device_map="auto"
        )

        processor = AutoProcessor.from_pretrained(model_path)

        super().__init__(model_name, model=model, tokeniser=processor, **generation_kwargs)

    async def generate(self, messages: List[Message]) -> ModelResponse:
        try:
            inputs = self.preprocess_messages(messages)

            inputs = inputs.to(self.model.device)

            generated_ids = self.model.generate(
                **inputs, 
                **self.generation_kwargs
            )

            generate_ids_trimmed = [
                out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]

            output_text = self.tokeniser.batch_decode(
                generate_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )

            return ModelResponse(
                content=" ".join(output_text),
                raw_response=generated_ids
            )
        except Exception as e:
            return ModelResponse(
                content="",
                error=f"warning: generate failed when attempting inference.\n" + str(e),
                skipped=True
            )

    def preprocess_messages(self, messages: List[Message]):
        return [self.preprocess_message(message) for message in messages]

    def preprocess_data_samples(self, data_samples: List[dict]):
        return [self.preprocess_data_sample(data_sample) for data_sample in data_samples]

    def preprocess_data_sample(self, data_sample: dict):
        try:
            content_body = []

            for image in data_sample.images:
                encoded_image = base64.b64encode(image)
                encoded_image_text = encoded_image.decode("utf-8")
                base64_image = f"data:image;base64,{encoded_image_text}"

                content_body.append({
                    "type": "image",
                    "image": base64_image
                })

            # TODO: test how placing the text before the image affects mirage behaviour /edge case.
            if data_sample.content:
                content_body.append({
                    "type": "text",
                    "text": data_sample.content
                })

            formatted_data_sample = { "role": "user", "content": content_body }

            templated_data_sample =  self.tokeniser.apply_chat_template(
                [formatted_data_sample],
                tokenize=True,
                padding=False,
                truncation=True,
                max_length=MAX_SEQUENCE_LENGTH,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt"
            )

            image_inputs, video_inputs = process_vision_info(templated_data_sample)

            return self.tokeniser(
                text=[templated_data_sample],
                images=image_inputs,
                padding=False,
                max_length=MAX_SEQUENCE_LENGTH,
                truncation=True
            )
        except Exception as e:
            print("warning: qwen_client_local.preprocess_data_sample failed. returning empty dict.\n" + str(e))
            return {}

    def preprocess_message(self, message: Message):
            try:
                formatted_message = message.to_qwen_format()
    
                templated_data_sample =  self.tokeniser.apply_chat_template(
                    [formatted_message],
                    tokenize=True,
                    padding=False,
                    truncation=True,
                    max_length=MAX_SEQUENCE_LENGTH,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt"
                )
    
                image_inputs, video_inputs = process_vision_info(templated_data_sample)
    
                return self.tokeniser(
                    text=[templated_data_sample],
                    images=image_inputs,
                    padding=False,
                    max_length=MAX_SEQUENCE_LENGTH,
                    truncation=True
                )
            except Exception as e:
                print("warning: qwen_client_local.preprocess_message failed. returning empty dict.\n" + str(e))
                return {}