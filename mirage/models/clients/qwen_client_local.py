"""
This class encapsulates an API to communicate with locally installed Qwen VL models, specifically tailored for Qwen-3-VL.
It supports quantised variants of the local model.
"""
from mirage.models.base import BaseModel, ModelRegistry, Message, ModelResponse
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
import torch
from typing import List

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
        formatted_messages = [message.to_qwen_format() for message in messages]

        if len(formatted_messages) == 0:
            return ModelResponse(
                content="",
                error=f"generate failed because formatted_messages returned an empty array when given a list of {len(messages)} messages",
                skipped=True
            )

        try:
            inputs = self.tokeniser.apply_chat_template(
                formatted_messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt"
            )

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



        