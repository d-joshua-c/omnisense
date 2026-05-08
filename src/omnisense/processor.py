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
    sources: list[str],
    prompt: str | None,
    detail: str,
    ctx: Context | None = None,
) -> str:
    """Run the full pipeline and return formatted output.

    Args:
        provider: The configured OmniProvider to dispatch to.
        sources: One or more local file paths or remote URLs.
        prompt: Optional custom instruction/question.
        detail: "simple" or "detailed".
        ctx: Optional MCP context for progress reporting.
    """
    # 1. Resolve all sources to local paths.
    _report(ctx, 0, "Resolving sources...")
    local_paths: list[str] = []
    for src in sources:
        local_paths.append(await utils.resolve_source(src))

    try:
        # 2. Validate formats and collect metadata.
        file_infos: list[tuple[str, str]] = []  # (media_path, mime_type)
        all_metadata: list[dict[str, str]] = []
        exts: list[str] = []
        for path in local_paths:
            mime_type = utils.get_mime_type(path)
            file_infos.append((path, mime_type))
            all_metadata.append(utils.get_metadata(path))
            exts.append(Path(path).suffix.lower())

        # 3. Preprocess files that need it.
        preprocessed: list[tuple[str, str]] = []
        for path, mime_type in file_infos:
            ext = Path(path).suffix.lower()
            media_path = _preprocess(path, ext, mime_type)
            preprocessed.append((media_path, mime_type))

        # 4. Build the prompt.
        full_prompt = _build_media_prompt(prompt, detail)

        # 5. Send to provider.
        ext_label = ", ".join(exts)
        _report(ctx, 50, f"Analyzing {ext_label} media...")
        response = await provider.understand(
            files=preprocessed, prompt=full_prompt,
        )

        # 6. Format output.
        _report(ctx, 90, "Formatting...")
        result = _format(response, detail, all_metadata)

        _report(ctx, 100, "Done.")
        return result
    finally:
        utils.cleanup_temp_files()


# Images larger than this are compressed before sending to the model.
_IMAGE_SIZE_LIMIT = 15 * 1024 * 1024  # 15 MB


def _preprocess(local_path: str, ext: str, mime_type: str) -> str:
    """Preprocess media file if needed, returning the path to use."""
    category = mime_type.split("/")[0]
    if category == "image" and Path(local_path).stat().st_size > _IMAGE_SIZE_LIMIT:
        return utils.compress_image(local_path)
    if category == "audio" and ext in {".aac", ".wma"}:
        tmpdir = tempfile.mkdtemp(prefix="omnisense_")
        return utils.convert_audio(local_path, tmpdir)
    return local_path


def _format(response: str, detail: str, metadata_list: list[dict[str, str]]) -> str:
    """Wrap raw provider response into the final output format."""
    if detail == "simple":
        return response

    # Build metadata block for one or more files.
    if len(metadata_list) == 1:
        meta_lines = [f"- **{k.capitalize()}**: {v}" for k, v in metadata_list[0].items()]
    else:
        meta_lines = []
        for i, meta in enumerate(metadata_list, 1):
            filename = Path(meta.get("file", f"file {i}")).name
            meta_lines.append(f"**File {i}** ({filename}):")
            meta_lines.extend(
                f"  - **{k.capitalize()}**: {v}" for k, v in meta.items() if k != "file"
            )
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
