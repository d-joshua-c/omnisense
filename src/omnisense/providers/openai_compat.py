"""OpenAI-compatible provider — works with any /v1/chat/completions endpoint.

For DashScope (Qwen-Omni), large media files are auto-uploaded to OSS
and referenced by URL instead of base64 to stay under the 6 MB body limit.
When multiple files are sent in one call the OSS upload certificate is reused.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI, RateLimitError

from .base import OmniProvider

logger = logging.getLogger(__name__)

# Files larger than this are uploaded to OSS instead of base64-encoded.
_OSS_UPLOAD_THRESHOLD_BYTES = 4 * 1024 * 1024  # 4 MB

# 429 retry: exponential backoff with jitter.
_MAX_RETRIES = int(os.environ.get("OMNISENSE_MAX_RETRIES", "3"))
_RETRY_BASE_DELAY = float(os.environ.get("OMNISENSE_RETRY_BASE_DELAY", "2.0"))
_RETRY_MAX_DELAY = 30.0  # hard cap per attempt


async def _retry_with_backoff(coro_factory):
    """Call *coro_factory* (an async callable that returns an awaitable),
    retrying with exponential backoff + jitter on 429 RateLimitError.
    """
    last_exc: Exception | None = None
    for attempt in range(_MAX_RETRIES + 1):
        try:
            return await coro_factory()
        except RateLimitError as e:
            last_exc = e
            if attempt == _MAX_RETRIES:
                break
            delay = min(_RETRY_BASE_DELAY * (2 ** attempt), _RETRY_MAX_DELAY)
            jitter = delay * 0.3 * (random.random() * 2 - 1)  # ±30%
            wait = delay + jitter
            logger.warning(
                "Rate limited (429). Retrying in %.1fs (attempt %d/%d)…",
                wait, attempt + 1, _MAX_RETRIES,
            )
            await asyncio.sleep(wait)
    raise last_exc  # type: ignore[misc]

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


def _build_content_block(
    file_path: str, mime_type: str, *, oss_url: str | None = None
) -> Mapping[str, Any]:
    """Build a single content block for one media file."""
    category = mime_type.split("/")[0]

    if oss_url:
        build = _OSS_BLOCK.get(category)
        if build is None:
            raise ValueError(
                f"Unsupported media category '{category}' from '{mime_type}'. "
                f"Expected one of: {', '.join(_OSS_BLOCK)}"
            )
        return build(mime_type, oss_url)

    build = _BASE64_BLOCK.get(category)
    if build is None:
        raise ValueError(
            f"Unsupported media category '{category}' from '{mime_type}'. "
            f"Expected one of: {', '.join(_BASE64_BLOCK)}"
        )
    with open(file_path, "rb") as f:
        b64 = base64.standard_b64encode(f.read()).decode("ascii")
    return build(mime_type, b64)


def _build_user_content(
    files: list[tuple[str, str, str | None]],
    prompt: str,
) -> list[Mapping[str, Any]]:
    """Build the user message content array from multiple media files.

    Args:
        files: List of (file_path, mime_type, oss_url_or_none) tuples.
        prompt: The text prompt to send alongside the media.

    Returns:
        A content array suitable for the OpenAI-compatible messages field.
    """
    content: list[Mapping[str, Any]] = []
    for file_path, mime_type, oss_url in files:
        content.append(_build_content_block(file_path, mime_type, oss_url=oss_url))
    content.append({"type": "text", "text": prompt})
    return content


def _upload_to_oss(file_paths: list[str], model: str) -> list[str]:
    """Upload multiple files to DashScope OSS, reusing the upload certificate.

    Returns a list of ``oss://`` URLs in the same order as *file_paths*.
    """
    try:
        from dashscope.utils.oss_utils import OssUtils
    except ImportError:
        raise RuntimeError(
            "Files are too large for base64 encoding and the dashscope SDK "
            "is not installed. Install it with: uv add dashscope"
        )

    api_key = _env("OMNISENSE_API_KEY")
    cert = None
    urls: list[str] = []
    for path in file_paths:
        logger.info("Uploading %s to OSS…", path)
        oss_url, cert = OssUtils.upload(
            model=model,
            file_path=path,
            api_key=api_key,
            upload_certificate=cert,
        )
        logger.info("OSS URL: %s", oss_url)
        urls.append(oss_url)
    return urls


class OpenAICompatProvider(OmniProvider):
    """Calls any OpenAI-compatible /v1/chat/completions endpoint.

    Configured via environment variables:

    - ``OMNISENSE_BASE_URL`` — endpoint base URL (default: http://localhost:8000/v1)
    - ``OMNISENSE_API_KEY`` — auth key (default: "not-needed")
    - ``OMNISENSE_MODEL``  — model name (default: qwen3.5-omni-flash)

    For DashScope endpoints, files larger than 4 MB are auto-uploaded to OSS
    and referenced via URL.  Upload certificates are reused across files
    sent in the same call.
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
        self._model = _env("OMNISENSE_MODEL", "qwen3.5-omni-flash")

    async def understand(
        self,
        *,
        files: list[tuple[str, str]],
        prompt: str,
    ) -> str:
        """Send one or more media files to the model with a single prompt.

        Args:
            files: List of (file_path, mime_type) tuples.
            prompt: The text prompt to send alongside the media.

        Returns:
            The model's text response.
        """
        # Decide which files need OSS upload.
        file_data: list[tuple[str, str, str | None]]
        if self._is_dashscope:
            large = [
                p
                for p, _ in files
                if Path(p).stat().st_size > _OSS_UPLOAD_THRESHOLD_BYTES
            ]
            if large:
                oss_urls = _upload_to_oss(large, self._model)
                url_map = dict(zip(large, oss_urls))
                file_data = [(p, m, url_map.get(p)) for p, m in files]
            else:
                file_data = [(p, m, None) for p, m in files]
        else:
            file_data = [(p, m, None) for p, m in files]

        content = _build_user_content(file_data, prompt)

        response = await _retry_with_backoff(
            lambda: self._client.chat.completions.create(
                model=self._model,
                messages=[{"role": "user", "content": content}],
                max_tokens=4096,
            )
        )
        return response.choices[0].message.content or ""
