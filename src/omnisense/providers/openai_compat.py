"""OpenAI-compatible provider — works with any /v1/chat/completions endpoint.

For DashScope (Qwen-Omni), large media files are auto-uploaded to OSS
and referenced by URL instead of base64 to stay under the 6 MB body limit.
"""

from __future__ import annotations

import base64
import logging
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from .base import OmniProvider

logger = logging.getLogger(__name__)

# Files larger than this are uploaded to OSS instead of base64-encoded.
_OSS_UPLOAD_THRESHOLD_BYTES = 4 * 1024 * 1024  # 4 MB

# Content block builders for each media category (base64 variant).
_BASE64_BLOCK = {
    "image": lambda mime, b64: {
        "type": "image_url",
        "image_url": {"url": f"data:{mime};base64,{b64}", "detail": "auto"},
    },
    "audio": lambda mime, b64: {
        "type": "input_audio",
        "input_audio": {"data": b64, "format": mime.removeprefix("audio/")},
    },
    "video": lambda mime, b64: {
        "type": "video_url",
        "video_url": {"url": f"data:{mime};base64,{b64}"},
    },
}

# Content block builders for OSS URL variant.
_OSS_BLOCK = {
    "image": lambda mime, url: {
        "type": "image_url",
        "image_url": {"url": url, "detail": "auto"},
    },
    "audio": lambda mime, url: {
        "type": "input_audio",
        "input_audio": {"data": url, "format": mime.removeprefix("audio/")},
    },
    "video": lambda mime, url: {
        "type": "video_url",
        "video_url": {"url": url},
    },
}


def _env(key: str, default: str = "") -> str:
    return os.environ.get(key, default).strip()


def _build_user_content(
    media_path: str,
    mime_type: str,
    prompt: str,
    *,
    oss_url: str | None = None,
) -> list[Mapping[str, Any]]:
    """Build the user message content array.

    If *oss_url* is provided the media is referenced via that OSS URL.
    Otherwise the file is base64-encoded inline.
    """
    category = mime_type.split("/")[0]

    if oss_url:
        build = _OSS_BLOCK.get(category)
        if build is None:
            raise ValueError(
                f"Unsupported media category '{category}' from '{mime_type}'. "
                f"Expected one of: {', '.join(_OSS_BLOCK)}"
            )
        media_block = build(mime_type, oss_url)
    else:
        build = _BASE64_BLOCK.get(category)
        if build is None:
            raise ValueError(
                f"Unsupported media category '{category}' from '{mime_type}'. "
                f"Expected one of: {', '.join(_BASE64_BLOCK)}"
            )
        with open(media_path, "rb") as f:
            b64 = base64.standard_b64encode(f.read()).decode("ascii")
        media_block = build(mime_type, b64)

    return [media_block, {"type": "text", "text": prompt}]


def _upload_to_oss(file_path: str, model: str) -> str:
    """Upload *file_path* to DashScope OSS and return the ``oss://`` URL.

    Requires the ``dashscope`` SDK.  Uses ``OMNISENSE_API_KEY`` as the
    DashScope API key.
    """
    try:
        from dashscope.utils.oss_utils import OssUtils
    except ImportError:
        raise RuntimeError(
            "File is too large for base64 encoding and the dashscope SDK "
            "is not installed. Install it with: uv add dashscope"
        )

    api_key = _env("OMNISENSE_API_KEY")
    logger.info("Uploading %s to OSS…", file_path)
    oss_url, _ = OssUtils.upload(model=model, file_path=file_path, api_key=api_key)
    logger.info("OSS URL: %s", oss_url)
    return oss_url


class OpenAICompatProvider(OmniProvider):
    """Calls any OpenAI-compatible /v1/chat/completions endpoint.

    Configured via environment variables:

    - ``OMNISENSE_BASE_URL`` — endpoint base URL (default: http://localhost:8000/v1)
    - ``OMNISENSE_API_KEY`` — auth key (default: "not-needed")
    - ``OMNISENSE_MODEL``  — model name (default: qwen-omni-turbo)

    For DashScope endpoints, files larger than 4 MB are auto-uploaded to OSS
    and referenced via URL.  Set ``OMNISENSE_DASHSCOPE=true`` (or any non-empty
    value) to enable the ``X-DashScope-OssResourceResolve`` header.
    """

    def __init__(self) -> None:
        base_url = _env("OMNISENSE_BASE_URL", "http://localhost:8000/v1")
        api_key = _env("OMNISENSE_API_KEY", "not-needed")
        self._is_dashscope = "dashscope" in base_url.lower()
        headers: dict[str, str] = {}
        if self._is_dashscope:
            headers["X-DashScope-OssResourceResolve"] = "enable"
        self._client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            default_headers=headers,
        )
        self._model = _env("OMNISENSE_MODEL", "qwen-omni-turbo")

    async def understand(self, *, media_path: str, mime_type: str, prompt: str) -> str:
        oss_url: str | None = None

        if self._is_dashscope:
            file_size = Path(media_path).stat().st_size
            if file_size > _OSS_UPLOAD_THRESHOLD_BYTES:
                oss_url = _upload_to_oss(media_path, self._model)

        content = _build_user_content(media_path, mime_type, prompt, oss_url=oss_url)

        response = await self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": content}],
            max_tokens=4096,
        )
        return response.choices[0].message.content or ""
