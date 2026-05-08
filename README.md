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
| `OMNISENSE_BASE_URL`  | Yes      | `http://localhost:8000/v1` | Model endpoint base URL                     |
| `OMNISENSE_API_KEY`   | Yes      | `not-needed`               | API key for the endpoint                    |
| `OMNISENSE_MODEL`     | No       | `qwen-omni-turbo`          | Model name to use                           |
| `OMNISENSE_PROVIDER`  | No       | `openai_compat`            | Provider backend                            |
| `OMNISENSE_LOG_LEVEL` | No       | `INFO`                     | Logging level (DEBUG, INFO, WARNING, ERROR) |

### Run directly

```bash
export OMNISENSE_BASE_URL="https://your-endpoint/v1"
export OMNISENSE_API_KEY="your-token"
uv run omnisense
```

### Wire into an MCP client

Claude Desktop / Claude Code (`settings.json`):

```json
{
    "mcpServers": {
        "omnisense": {
            "command": "uv",
            "args": ["--directory", "/path/to/omnisense", "run", "omnisense"],
            "env": {
                "OMNISENSE_BASE_URL": "https://your-endpoint/v1",
                "OMNISENSE_API_KEY": "your-token",
                "OMNISENSE_MODEL": "qwen-omni-turbo"
            }
        }
    }
}
```

## Tool: `understand`

```python
understand(
    source: str,              # Local file path or remote URL
    prompt: str | None = None, # Custom instruction
    detail: str = "detailed",  # "simple" | "detailed"
)
```

### Parameters

**`source`** — Local file path or remote URL. Supported formats:

| Modality | Extensions                                         |
| -------- | -------------------------------------------------- |
| Images   | `.png` `.jpg` `.jpeg` `.gif` `.webp`               |
| Audio    | `.mp3` `.wav` `.m4a` `.ogg` `.flac` `.aac` `.wma`  |
| Video    | `.mp4` `.mkv` `.avi` `.mov` `.webm` `.mts` `.m2ts` |

**`prompt`** — Optional instruction. Examples:

- `"What text is visible in this image?"`
- `"Summarize this lecture."`
- `"Is there a red car in this video?"`

When omitted, the model provides a general description.

**`detail`** — Output verbosity:

- `"simple"` — One or two sentences.
- `"detailed"` — Structured markdown with summary, full description, key elements, context, and file metadata.

## Architecture

```
src/omnisense/
├── __main__.py         # Entry point
├── server.py           # FastMCP server + tool registration
├── processor.py        # resolve → preprocess → provider → format
├── providers/
│   ├── base.py         # Abstract OmniProvider interface
│   └── openai_compat.py # OpenAI-compatible backend
└── utils.py            # Source resolution, format detection, ffmpeg helpers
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
