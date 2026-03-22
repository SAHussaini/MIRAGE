"""Anthropic model clients (direct API and Vertex AI)."""

import os
import asyncio
from typing import List, Optional

from mirage.models.base import BaseModel, ModelRegistry, Message, ModelResponse


@ModelRegistry.register("anthropic")
class AnthropicClient(BaseModel):
    """Anthropic model client (direct API)."""

    MODEL_TYPE = "anthropic"

    def __init__(
        self,
        model_name: str = "claude-sonnet-4-20250514",
        api_key_env: str = "ANTHROPIC_API_KEY",
        max_tokens: int = 4096,
        **generation_kwargs,
    ):
        super().__init__(model_name, **generation_kwargs)
        self.max_tokens = max_tokens

        try:
            import anthropic
        except ImportError:
            raise ImportError("anthropic is required. Install with: pip install anthropic")

        api_key = os.getenv(api_key_env)
        if not api_key:
            raise ValueError(f"API key not found: {api_key_env}")

        self._client = anthropic.AsyncAnthropic(api_key=api_key)

    async def generate(self, messages: List[Message]) -> ModelResponse:
        import anthropic

        system_prompt = None
        formatted_messages = []

        for msg in messages:
            if msg.role == "system":
                system_prompt = msg.content
            else:
                formatted_messages.append(msg.to_anthropic_format())

        try:
            kwargs = {"max_tokens": self.max_tokens, **self.generation_kwargs}
            if system_prompt:
                kwargs["system"] = system_prompt

            response = await self._client.messages.create(
                model=self.model_name,
                messages=formatted_messages,
                **kwargs,
            )

            content = ""
            for block in response.content:
                if hasattr(block, 'text'):
                    content += block.text

            return ModelResponse(
                content=content,
                raw_response=response,
            )
        except anthropic.BadRequestError as e:
            return ModelResponse(
                content="",
                error=f"Bad request: {str(e)[:200]}",
                skipped=True,
            )
        except anthropic.RateLimitError:
            raise
        except anthropic.APIError as e:
            error_msg = str(e).lower()
            if any(kw in error_msg for kw in ['rate', 'limit', 'quota', 'overload']):
                raise
            return ModelResponse(
                content="",
                error=f"API error: {str(e)[:200]}",
                skipped=True,
            )


@ModelRegistry.register("anthropic_vertex")
class AnthropicVertexClient(BaseModel):
    """Anthropic model client via Vertex AI."""

    MODEL_TYPE = "anthropic_vertex"

    def __init__(
        self,
        model_name: str = "claude-sonnet-4@20250514",
        project_id: Optional[str] = None,
        region: str = "us-east5",
        max_tokens: int = 4096,
        **generation_kwargs,
    ):
        super().__init__(model_name, **generation_kwargs)
        self.max_tokens = max_tokens
        self.project_id = project_id or os.getenv("GCP_PROJECT_ID")
        self.region = region

        try:
            from anthropic import AnthropicVertex
        except ImportError:
            raise ImportError(
                "anthropic with vertex support is required. "
                "Install with: pip install anthropic[vertex]"
            )

        self._client = AnthropicVertex(
            project_id=self.project_id,
            region=self.region,
        )

    async def generate(self, messages: List[Message]) -> ModelResponse:
        import anthropic
        import functools

        system_prompt = None
        formatted_messages = []

        for msg in messages:
            if msg.role == "system":
                system_prompt = msg.content
            else:
                formatted_messages.append(msg.to_anthropic_format())

        try:
            kwargs = {"max_tokens": self.max_tokens, **self.generation_kwargs}
            if system_prompt:
                kwargs["system"] = system_prompt

            api_call = functools.partial(
                self._client.messages.create,
                model=self.model_name,
                messages=formatted_messages,
                **kwargs,
            )

            loop = asyncio.get_running_loop()
            response = await loop.run_in_executor(None, api_call)

            content = ""
            for block in response.content:
                if hasattr(block, 'text'):
                    content += block.text

            return ModelResponse(
                content=content,
                raw_response=response,
            )
        except anthropic.BadRequestError as e:
            return ModelResponse(
                content="",
                error=f"Bad request: {str(e)[:200]}",
                skipped=True,
            )
        except anthropic.RateLimitError:
            raise
        except anthropic.APIError as e:
            error_msg = str(e).lower()
            if any(kw in error_msg for kw in ['rate', 'limit', 'quota', 'overload']):
                raise
            return ModelResponse(
                content="",
                error=f"API error: {str(e)[:200]}",
                skipped=True,
            )
