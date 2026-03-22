"""Google Gemini model client."""

import os
import asyncio
import functools
from typing import List, Optional

from mirage.models.base import BaseModel, ModelRegistry, Message, ModelResponse


@ModelRegistry.register("gemini")
class GeminiClient(BaseModel):
    """Google Gemini model client."""

    MODEL_TYPE = "gemini"

    def __init__(
        self,
        model_name: str = "gemini-2.5-pro",
        api_key_env: str = "GEMINI_API_KEY",
        use_vertex: bool = True,
        project_id: Optional[str] = None,
        location: str = "global",
        **generation_kwargs,
    ):
        super().__init__(model_name, **generation_kwargs)
        self.use_vertex = use_vertex
        self.project_id = project_id or os.getenv("GCP_PROJECT_ID")
        self.location = location

        try:
            from google import genai
            from google.genai import types
        except ImportError:
            raise ImportError(
                "google-genai is required. Install with: pip install google-genai"
            )

        if use_vertex:
            self._client = genai.Client(
                vertexai=True,
                project=self.project_id,
                location=location,
            )
        else:
            api_key = os.getenv(api_key_env)
            if not api_key:
                raise ValueError(f"API key not found: {api_key_env}")
            self._client = genai.Client(api_key=api_key)

    async def generate(self, messages: List[Message]) -> ModelResponse:
        from google.genai import types
        from google.genai.types import GenerateContentConfig

        try:
            system_instruction = None
            contents = []

            for msg in messages:
                if msg.role == "system":
                    system_instruction = msg.content
                else:
                    gemini_format = msg.to_gemini_format()
                    parts = []

                    for part in gemini_format.get("parts", []):
                        if "text" in part:
                            parts.append(types.Part.from_text(text=part["text"]))
                        elif "inlineData" in part:
                            import base64
                            data = base64.b64decode(part["inlineData"]["data"])
                            mime_type = part["inlineData"]["mimeType"]
                            parts.append(types.Part.from_bytes(data=data, mime_type=mime_type))

                    contents.append(types.Content(
                        role=gemini_format["role"],
                        parts=parts,
                    ))

            config_kwargs = {}
            if system_instruction:
                config_kwargs["system_instruction"] = system_instruction

            valid_params = {
                'temperature', 'top_p', 'top_k', 'max_output_tokens',
                'stop_sequences', 'seed',
            }

            for key, value in self.generation_kwargs.items():
                if key in valid_params:
                    config_kwargs[key] = value

            config = GenerateContentConfig(**config_kwargs)

            api_contents = contents if len(contents) > 1 else contents[0] if contents else None

            api_call = functools.partial(
                self._client.models.generate_content,
                model=self.model_name,
                config=config,
                contents=api_contents,
            )

            loop = asyncio.get_running_loop()
            response = await loop.run_in_executor(None, api_call)

            return ModelResponse(
                content=response.text,
                raw_response=response,
            )

        except Exception as e:
            error_str = str(e).lower()
            quota_keywords = [
                'rate', 'limit', 'quota', 'resource', 'exhausted',
                '429', 'exceeded', 'capacity', 'throttl'
            ]
            if any(kw in error_str for kw in quota_keywords):
                raise

            return ModelResponse(
                content="",
                error=f"Gemini error: {str(e)[:200]}",
                skipped=True,
            )
