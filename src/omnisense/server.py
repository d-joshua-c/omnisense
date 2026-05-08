"""FastMCP server with the ``understand`` tool."""

from __future__ import annotations

import logging
import os

from mcp.server.fastmcp import Context, FastMCP

logger = logging.getLogger(__name__)

logging.basicConfig(
    level=getattr(logging, os.environ.get("OMNISENSE_LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(levelname)s | %(name)s | %(message)s",
)

mcp = FastMCP(
    "omnisense",
    instructions=(
        "OmniSense provides full-modal understanding for LLMs. "
        "Use the `understand` tool to analyze images, audio, and video files. "
        "Set OMNISENSE_BASE_URL, OMNISENSE_API_KEY, and OMNISENSE_MODEL env vars "
        "to configure the backend multimodal model."
    ),
)


def _create_provider() -> "OmniProvider":
    """Instantiate the provider class named by OMNISENSE_PROVIDER."""
    from .providers import OpenAICompatProvider

    provider_name = os.environ.get("OMNISENSE_PROVIDER", "openai_compat")
    if provider_name == "openai_compat":
        return OpenAICompatProvider()
    raise ValueError(f"Unknown provider: {provider_name}")


@mcp.tool()
async def understand(
    sources: list[str],
    prompt: str | None = None,
    detail: str = "detailed",
    ctx: Context | None = None,
) -> str:
    """Analyze any media (image, audio, video) and return a text description.

    Send one or more media files in a single call to compare or analyze
    them together.

    Args:
        sources: One or more local file paths or remote URLs.
                Supported formats:
                Images — PNG, JPG, GIF, WebP
                Audio  — MP3, WAV, M4A, OGG, FLAC, AAC, WMA
                Video  — MP4, MKV, AVI, MOV, WebM, MTS, M2TS
        prompt: Optional custom instruction. e.g. "What text is in this image?"
                or "Compare the audio quality across these files."
        detail: Output detail level.
                "simple"   — one or two sentences.
                "detailed" — full markdown analysis with sections.
        ctx: MCP context for progress reporting (optional).

    Returns:
        A text description of the media content.
    """
    from .processor import process

    try:
        provider = _create_provider()
        return await process(
            provider=provider,
            sources=sources,
            prompt=prompt,
            detail=detail,
            ctx=ctx,
        )
    except FileNotFoundError as e:
        return f"**Error**: {e}"
    except ValueError as e:
        return f"**Error**: {e}"
    except RuntimeError as e:
        return f"**Error**: {e}"
    except Exception as e:
        logger.exception("unexpected error in understand")
        return f"**Error**: unexpected error — {e}"
