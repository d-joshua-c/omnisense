"""Core processing pipeline: resolve → preprocess → provider → format."""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from . import utils
from .providers import OmniProvider

if TYPE_CHECKING:
    from mcp.server.fastmcp import Context

logger = logging.getLogger(__name__)

# System prompts for different detail levels.
_SIMPLE_PROMPT = "Describe this media in one or two concise sentences."
_DETAILED_PROMPT = """Analyze this media thoroughly and provide a structured response:

1. **Summary**: A concise overview in 2-3 sentences.
2. **Description**: Detailed description of the content.
3. **Key Elements**: Notable objects, people, sounds, speech, text, actions, or changes.
4. **Context**: Any implied setting, mood, purpose, or genre.

Format your response in markdown with clear section headings."""


def _build_media_prompt(user_prompt: str | None, detail: str) -> str:
    """Combine the instruction prompt with the detail-level system prompt."""
    base = _DETAILED_PROMPT if detail == "detailed" else _SIMPLE_PROMPT
    if user_prompt:
        return f"{base}\n\nAdditional instruction: {user_prompt}"
    return base


async def process(
    *,
    provider: OmniProvider,
    source: str,
    prompt: str | None,
    detail: str,
    ctx: Context | None = None,
) -> str:
    """Run the full pipeline and return formatted output.

    Args:
        provider: The configured OmniProvider to dispatch to.
        source: Local file path or remote URL.
        prompt: Optional custom instruction/question.
        detail: "simple" or "detailed".
        ctx: Optional MCP context for progress reporting.
    """
    # 1. Resolve source to local path.
    _report(ctx, 0, "Resolving source...")
    local_path = await utils.resolve_source(source)

    try:
        # 2. Validate format and get MIME type.
        mime_type = utils.get_mime_type(local_path)
        metadata = utils.get_metadata(local_path)
        ext = Path(local_path).suffix.lower()

        # 3. Preprocess: convert audio to 16kHz WAV if provider needs it.
        media_path = _preprocess(local_path, ext, mime_type)

        # 4. Build the prompt.
        full_prompt = _build_media_prompt(prompt, detail)

        # 5. Send to provider.
        _report(ctx, 50, f"Analyzing {ext} media...")
        response = await provider.understand(
            media_path=media_path, mime_type=mime_type, prompt=full_prompt,
        )

        # 6. Format output.
        _report(ctx, 90, "Formatting...")
        result = _format(response, detail, metadata)

        _report(ctx, 100, "Done.")
        return result
    finally:
        utils.cleanup_temp_files()


def _preprocess(local_path: str, ext: str, mime_type: str) -> str:
    """Preprocess media file if needed, returning the path to use."""
    category = mime_type.split("/")[0]
    if category == "audio" and ext in {".aac", ".wma"}:
        # Convert non-standard formats to WAV.
        tmpdir = tempfile.mkdtemp(prefix="omnisense_")
        return utils.convert_audio(local_path, tmpdir)
    return local_path


def _format(response: str, detail: str, metadata: dict[str, str]) -> str:
    """Wrap raw provider response into the final output format."""
    if detail == "simple":
        return response

    # Build metadata block.
    meta_lines = [f"- **{k.capitalize()}**: {v}" for k, v in metadata.items()]
    meta_block = "\n".join(meta_lines)

    return f"""{response}

---
## Metadata

{meta_block}
"""


def _report(ctx: Context | None, progress: int, message: str) -> None:
    """Send a progress notification if ctx has a progress token."""
    if ctx is not None:
        try:
            ctx.report_progress(progress, 100, message)
        except Exception:
            pass
    logger.debug("[%d%%] %s", progress, message)
