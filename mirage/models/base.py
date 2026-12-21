"""Base classes for model handling."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Type, Union
import base64


@dataclass
class Message:
    """A chat message with optional image support."""
    role: str  # "system", "user", "assistant"
    content: str
    images: List[bytes | str] = field(default_factory=list)  # List of image bytes; Qwen-3-VL's processor accepts image paths TODO: adjust formatters to accept image paths too

    def to_openai_format(self, include_images: bool = True) -> Dict[str, Any]:
        """Convert message to OpenAI API format."""
        if not self.images or not include_images:
            return {"role": self.role, "content": self.content}

        content_parts = []

        for img_bytes in self.images:
            image_data = base64.b64encode(img_bytes).decode("utf-8")

            mime_type = "image/jpeg"
            if img_bytes[:8] == b'\x89PNG\r\n\x1a\n':
                mime_type = "image/png"
            elif img_bytes[:2] == b'\xff\xd8':
                mime_type = "image/jpeg"
            elif img_bytes[:6] in (b'GIF87a', b'GIF89a'):
                mime_type = "image/gif"
            elif img_bytes[:4] == b'RIFF' and len(img_bytes) > 12 and img_bytes[8:12] == b'WEBP':
                mime_type = "image/webp"

            content_parts.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:{mime_type};base64,{image_data}"
                }
            })

        if self.content:
            content_parts.append({"type": "text", "text": self.content})

        return {"role": self.role, "content": content_parts}

    def to_anthropic_format(self, include_images: bool = True) -> Dict[str, Any]:
        """Convert message to Anthropic API format."""
        if not self.images or not include_images:
            return {"role": self.role, "content": self.content}

        content_parts = []

        for img_bytes in self.images:
            image_data = base64.b64encode(img_bytes).decode("utf-8")

            media_type = "image/jpeg"
            if img_bytes[:8] == b'\x89PNG\r\n\x1a\n':
                media_type = "image/png"
            elif img_bytes[:2] == b'\xff\xd8':
                media_type = "image/jpeg"
            elif img_bytes[:6] in (b'GIF87a', b'GIF89a'):
                media_type = "image/gif"
            elif img_bytes[:4] == b'RIFF' and len(img_bytes) > 12 and img_bytes[8:12] == b'WEBP':
                media_type = "image/webp"

            content_parts.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media_type,
                    "data": image_data,
                }
            })

        if self.content:
            content_parts.append({"type": "text", "text": self.content})

        return {"role": self.role, "content": content_parts}

    def to_gemini_format(self, include_images: bool = True) -> Dict[str, Any]:
        """Convert message to Gemini API format."""
        parts = []

        if self.images and include_images:
            for img_bytes in self.images:
                mime_type = "image/jpeg"
                if img_bytes[:8] == b'\x89PNG\r\n\x1a\n':
                    mime_type = "image/png"
                elif img_bytes[:2] == b'\xff\xd8':
                    mime_type = "image/jpeg"
                elif img_bytes[:6] in (b'GIF87a', b'GIF89a'):
                    mime_type = "image/gif"
                elif img_bytes[:4] == b'RIFF' and len(img_bytes) > 12 and img_bytes[8:12] == b'WEBP':
                    mime_type = "image/webp"

                image_data = base64.b64encode(img_bytes).decode("utf-8")
                parts.append({
                    "inlineData": {
                        "mimeType": mime_type,
                        "data": image_data,
                    }
                })

        if self.content:
            parts.append({"text": self.content})

        role = "user" if self.role == "user" else "model"
        return {"role": role, "parts": parts}

    def to_qwen_format(self, include_images=True) -> Dict[str, Any]:
        try:
            content_body = []

            if include_images:
                for image in self.images:
                    encoded_image = base64.b64encode(image)
                    encoded_image_text = encoded_image.decode("utf-8")
                    base64_image = f"data:image;base64,{encoded_image_text}"
                    
                    content_body.append({
                        "type": "image",
                        "image": base64_image
                    })

            # TODO: test how placing the text before the image affects mirage behaviour /edge case.
            if self.content:
                content_body.append({
                    "type": "text",
                    "text": self.content
                })

            return { "role": self.role, "content": content_body }
        except Exception as e:
            print("warning: to_qwen_format failed. returning empty dict.\n" + str(e))
            return {}

@dataclass
class ModelResponse:
    """Response from a model."""
    content: str
    raw_response: Optional[Any] = None
    error: Optional[str] = None
    skipped: bool = False


class BaseModel(ABC):
    """Abstract base class for model clients."""

    MODEL_TYPE: str = ""

    def __init__(self, model_name: str, model: Any = None, processor: Any = None, **generation_kwargs):
        self.model_name = model_name
        self.model = model
        self.processor = processor
        self.generation_kwargs = generation_kwargs

    @property
    def name(self) -> str:
        return self.model_name

    @abstractmethod
    async def generate(self, messages: List[Message]) -> ModelResponse:
        pass

    async def generate_batch(
        self,
        message_batches: List[List[Message]]
    ) -> List[ModelResponse]:
        import asyncio
        tasks = [self.generate(messages) for messages in message_batches]
        return await asyncio.gather(*tasks)

class ModelRegistry:
    """Registry for model classes."""

    _models: Dict[str, Type[BaseModel]] = {}

    @classmethod
    def register(cls, name: str):
        def decorator(model_cls: Type[BaseModel]):
            cls._models[name] = model_cls
            return model_cls
        return decorator

    @classmethod
    def get(cls, name: str) -> Type[BaseModel]:
        if name not in cls._models:
            raise ValueError(
                f"Unknown model type: {name}. "
                f"Available: {list(cls._models.keys())}"
            )
        return cls._models[name]

    @classmethod
    def list_models(cls) -> List[str]:
        return list(cls._models.keys())
