"""OpenAI-compatible provider — works with any /v1/chat/completions endpoint."""

from __future__ import annotations

import base64
import os
from collections.abc import Mapping
from typing import Any

from openai import AsyncOpenAI

from .base import OmniProvider

# Map mime_type categories to OpenAI content block types.
_CONTENT_BLOCK = {
    "image": lambda mime, b64: {
        "type": "image_url",
        "image_url": {
            "url": f"data:{mime};base64,{b64}",
            "detail": "auto",
        },
    },
    "audio": lambda mime, b64: {
        "type": "input_audio",
        "input_audio": {
            "data": b64,
            "format": mime.removeprefix("audio/"),
        },
    },
    "video": lambda mime, b64: {
        "type": "video_url",
        "video_url": {
            "url": f"data:{mime};base64,{b64}",
        },
    },
}


def _env(key: str, default: str = "") -> str:
    return os.environ.get(key, default).strip()


def _build_user_content(media_path: str, mime_type: str, prompt: str) -> list[Mapping[str, Any]]:
    """Read media file and build the user message content array."""
    with open(media_path, "rb") as f:
        b64 = base64.standard_b64encode(f.read()).decode("ascii")

    category = mime_type.split("/")[0]
    build_block = _CONTENT_BLOCK.get(category)
    if build_block is None:
        raise ValueError(
            f"Unsupported media category '{category}' from mime type '{mime_type}'. "
            f"Expected one of: {', '.join(_CONTENT_BLOCK)}"
        )

    media_block = build_block(mime_type, b64)
    return [media_block, {"type": "text", "text": prompt}]


class OpenAICompatProvider(OmniProvider):
    """Calls any OpenAI-compatible /v1/chat/completions endpoint.

    Configured via environment variables:

    - ``OMNISENSE_BASE_URL`` — endpoint base URL (default: http://localhost:8000/v1)
    - ``OMNISENSE_API_KEY`` — auth key (default: "not-needed")
    - ``OMNISENSE_MODEL``  — model name (default: qwen-omni-turbo)
    """

    def __init__(self) -> None:
        self._client = AsyncOpenAI(
            base_url=_env("OMNISENSE_BASE_URL", "http://localhost:8000/v1"),
            api_key=_env("OMNISENSE_API_KEY", "not-needed"),
        )
        self._model = _env("OMNISENSE_MODEL", "qwen-omni-turbo")

    async def understand(self, *, media_path: str, mime_type: str, prompt: str) -> str:
        content = _build_user_content(media_path, mime_type, prompt)

        response = await self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": content}],
            max_tokens=4096,
        )
        return response.choices[0].message.content or ""
