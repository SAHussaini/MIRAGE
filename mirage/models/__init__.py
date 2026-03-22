"""Models module for MIRAGE.

Provides model clients for various VLM providers:
- Azure OpenAI (GPT-4o, GPT-5, etc.)
- Google Gemini
- Anthropic Claude (via Vertex AI)
"""

from .base import BaseModel, ModelRegistry, Message, ModelResponse

__all__ = [
    "BaseModel",
    "ModelRegistry",
    "Message",
    "ModelResponse",
]
