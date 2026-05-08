# OmniSense

An MCP server that gives LLMs full-modal understanding — images, audio, and video — through any OpenAI-compatible omni model (Qwen-Omni, GPT-4o, Gemini via compat layer, vLLM, etc.).

## How it works

```
LLM                    MCP Client              OmniSense (stdio)       Omni Model
 │                          │                  ┌─────────────────┐    ┌──────────┐
 ├─ "what's in this video?"─▶                  │  resolve source │    │          │
 │                          ├─ tool call ─────▶│  preprocess     │───▶│ analyze  │
 │                          │                  │  provider.call()│    │          │
 │                          │◀── text result ──┤  format output  │◀───│ response │
 │◀─ markdown description ──┤                  └─────────────────┘    └──────────┘
```

The server accepts a file path or URL, hands it to a multimodal model, and returns a text description the LLM can read.

## Quick start

### Prerequisites

- Python 3.12+ and [uv](https://docs.astral.sh/uv/)
- ffmpeg (`brew install ffmpeg` on macOS, `apt-get install ffmpeg` on Linux)
- An OpenAI-compatible omni model endpoint (Qwen-Omni, GPT-4o, Gemini, vLLM, etc.)

### Install

```bash
git clone git@github.com:d-joshua-c/omnisense.git
cd omnisense
uv sync
```

### Configure

Set these environment variables:

| Variable              | Required | Default                    | Description                                 |
| --------------------- | -------- | -------------------------- | ------------------------------------------- |
| `OMNISENSE_BASE_URL`  | Yes      | `http://localhost:8000/v1` | Omni model endpoint base URL                |
| `OMNISENSE_API_KEY`   | Yes      | `not-needed`               | API key for the endpoint                    |
| `OMNISENSE_MODEL`     | No       | `qwen3.5-omni-flash`       | Omni model name (e.g. `qwen3.5-omni-flash`) |
| `OMNISENSE_PROVIDER`       | No       | `openai_compat`            | Provider backend                            |
| `OMNISENSE_LOG_LEVEL`      | No       | `INFO`                     | Logging level (DEBUG, INFO, WARNING, ERROR) |
| `OMNISENSE_MAX_RETRIES`    | No       | `3`                        | Max retries on 429 rate limit               |
| `OMNISENSE_RETRY_BASE_DELAY` | No     | `2.0`                      | Base backoff delay in seconds (exponential) |

### Run locally

```bash
export OMNISENSE_BASE_URL="https://your-endpoint/v1"
export OMNISENSE_API_KEY="your-token"

uv run omnisense          # from the project directory
```

### Wire into an MCP client

Claude Desktop / Claude Code (`settings.json`):

```json
{
    "mcpServers": {
        "omnisense": {
            "command": "uvx",
            "args": ["omnisense"],
            "env": {
                "OMNISENSE_BASE_URL": "https://your-endpoint/v1",
                "OMNISENSE_API_KEY": "your-token",
                "OMNISENSE_MODEL": "qwen3.5-omni-flash"
            }
        }
    }
}
```

While developing locally before publishing, use `uv tool install`:

```bash
uv tool install /path/to/omnisense
```

Or run from the local source without installing:

```json
{
    "command": "uvx",
    "args": ["--from", "/path/to/omnisense", "omnisense"],
    "env": { ... }
}
```

## Tool: `understand`

```python
understand(
    sources: list[str],        # One or more local file paths or remote URLs
    prompt: str | None = None, # Custom instruction
    detail: str = "detailed",  # "simple" | "detailed"
)
```

### Parameters

**`sources`** — One or more local file paths or remote URLs. Send multiple files to compare or cross-reference them in a single call. Supported formats:

| Modality | Extensions                                         |
| -------- | -------------------------------------------------- |
| Images   | `.png` `.jpg` `.jpeg` `.gif` `.webp`               |
| Audio    | `.mp3` `.wav` `.m4a` `.ogg` `.flac` `.aac` `.wma`  |
| Video    | `.mp4` `.mkv` `.avi` `.mov` `.webm` `.mts` `.m2ts` |

**`prompt`** — Optional instruction. Examples:

- `"What text is visible in this image?"`
- `"Summarize this lecture."`
- `"Is there a red car in this video?"`
- `"What changed between these two screenshots?"` (multi-file)
- `"Does the audio match the content on the slides?"` (multi-file)

When omitted, the model provides a general description.

**`detail`** — Output verbosity:

- `"simple"` — One or two sentences.
- `"detailed"` — Structured markdown with summary, full description, key elements, context, and file metadata.

### Examples

```python
# Single file
understand(sources=["photo.jpg"], prompt="What breed is this dog?")

# Compare two images
understand(sources=["before.png", "after.png"], prompt="What changed?")

# Cross-reference audio with slides
understand(sources=["lecture.mp3", "slide_deck.png"], prompt="Does the speaker cover all the points on the slides?")

# Multiple pages of a paper
understand(sources=["page_1.png", "page_2.png", "page_3.png"], prompt="Summarize the argument.")
```

## Architecture

```
omnisense/
├── pyproject.toml
├── README.md
├── .gitignore
├── src/omnisense/
│   ├── __init__.py
│   ├── __main__.py         # Entry point
│   ├── server.py           # FastMCP server + understand() tool registration
│   ├── processor.py        # Pipeline: resolve → preprocess → provider → format
│   ├── providers/
│   │   ├── __init__.py
│   │   ├── base.py         # Abstract OmniProvider interface
│   │   └── openai_compat.py # OpenAI-compatible + DashScope OSS upload for large files
│   └── utils.py            # Source resolution, format detection, ffmpeg helpers, metadata
└── tests/                  # Test files (gitignored)
    ├── test1-image/        # Photos + screenshots
    ├── test2-audio/        # Chinese/English MP3/M4A
    ├── test3-vedio/        # Dancing, interview, screen recording
    ├── test4-coding/       # Terminal screenshots, code diffs
    └── test5-research/     # Book pages + Transformer paper
```

### Data flow

```
sources: list[str]                     understand() result: str
       │                                        │
       ▼                                        ▲
┌─────────────────┐                    ┌─────────────────┐
│ resolve_source() │  local paths       │ _format()       │
│ × N              │  + mime types      │ detail=simple?  │
└────────┬────────┘                    │   → plain text  │
         │                             │ detail=detailed?│
         ▼                             │   → markdown    │
┌─────────────────┐                    │   + metadata    │
│ _preprocess()    │                    └────────┬────────┘
│ convert audio    │                             │
│ if needed        │                             │
└────────┬────────┘                             │
         │                                       │
         ▼                             ┌─────────────────┐
┌─────────────────┐                    │ provider         │
│ files>4MB?      │──▶ OSS upload     │ understand()     │
│ (DashScope only)│    reuse cert     │                  │
└────────┬────────┘                    │ build content[]  │
         │                             │ with N media     │
         ▼                             │ + 1 text prompt  │
┌─────────────────┐                    │                  │
│ All files +     │───────────────────▶│ POST /v1/chat/   │
│ prompt → provider│                   │   completions    │
└─────────────────┘                    └─────────────────┘
```

### Adding a new provider

Implement `OmniProvider` and register it:

```python
# providers/my_provider.py
from .base import OmniProvider

class MyProvider(OmniProvider):
    async def understand(self, *, media_path, mime_type, prompt):
        # Call your model API here
        return response_text
```

Then in `server.py`:

```python
elif provider_name == "my_provider":
    return MyProvider()
```

Users select it via `OMNISENSE_PROVIDER=my_provider`.

## License

MIT
