"""Shared utilities: source resolution, format detection, ffmpeg helpers."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)

# Maps file extensions → MIME type.
_EXT_TO_MIME: dict[str, str] = {
    # Images
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    # Audio
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".aac": "audio/aac",
    ".wma": "audio/x-ms-wma",
    # Video
    ".mp4": "video/mp4",
    ".mkv": "video/x-matroska",
    ".avi": "video/x-msvideo",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mts": "video/mp2t",
    ".m2ts": "video/mp2t",
}

SUPPORTED_FORMATS: set[str] = set(_EXT_TO_MIME.keys())

# Set of temp files created during processing (cleaned up atexit).
_temp_files: set[str] = set()


def _register_temp(path: str) -> str:
    _temp_files.add(path)
    return path


def cleanup_temp_files() -> None:
    """Delete all temp files created during this session."""
    for path in list(_temp_files):
        try:
            os.unlink(path)
        except OSError:
            pass
    _temp_files.clear()


async def resolve_source(source: str) -> str:
    """Resolve *source* to a local file path.

    Remote URLs are downloaded to a temporary file (cleaned up on exit).
    Local paths are checked for existence and returned as absolute.
    """
    if source.startswith(("http://", "https://", "ftp://")):
        return await _download(source)
    path = Path(source).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"File not found: {source}")
    return str(path.resolve())


async def _download(url: str) -> str:
    """Download a URL to a temp file, return its path."""
    logger.info("Downloading %s", url)
    async with httpx.AsyncClient(timeout=300.0, follow_redirects=True) as client:
        resp = await client.get(url)
        resp.raise_for_status()
    # Derive extension from URL path or content-type header.
    url_path = url.split("?")[0]
    suffix = Path(url_path).suffix.lower()
    if suffix not in SUPPORTED_FORMATS:
        ct = resp.headers.get("content-type", "")
        suffix = _ext_from_content_type(ct) or suffix or ".tmp"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(resp.content)
    tmp.close()
    logger.info("Downloaded to %s (%d bytes)", tmp.name, len(resp.content))
    return _register_temp(tmp.name)


def _ext_from_content_type(ct: str) -> str:
    """Best-effort extension from a Content-Type header."""
    ct = ct.split(";")[0].strip().lower()
    for ext, mime in _EXT_TO_MIME.items():
        if mime == ct:
            return ext
    return ""


def get_mime_type(path: str) -> str:
    """Return the MIME type for *path* based on its extension.

    Raises ValueError for unsupported extensions.
    """
    ext = Path(path).suffix.lower()
    mime = _EXT_TO_MIME.get(ext)
    if mime is None:
        raise ValueError(
            f"Unsupported format '{ext}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_FORMATS))}"
        )
    return mime


def get_metadata(path: str) -> dict[str, str]:
    """Return basic file metadata (size, resolution/duration for media)."""
    p = Path(path)
    info: dict[str, str] = {
        "file": str(p.resolve()),
        "size": _human_size(p.stat().st_size),
        "format": p.suffix.upper().lstrip("."),
    }
    # Try ffprobe for richer metadata.
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration,size,bit_rate:stream=width,height,codec_name",
                "-of", "default=noprint_wrappers=1",
                str(path),
            ],
            capture_output=True, text=True, timeout=30,
        )
        if result.returncode == 0:
            for line in result.stdout.strip().split("\n"):
                if "=" in line:
                    k, v = line.split("=", 1)
                    if v == "N/A":
                        continue
                    if k == "duration":
                        info["duration"] = f"{float(v):.1f}s"
                    elif k == "bit_rate":
                        info["bitrate"] = f"{int(v) // 1000}kbps"
                    elif k == "width":
                        info["width"] = v
                    elif k == "height":
                        info["height"] = v
                    elif k == "codec_name":
                        if "video_codec" not in info:
                            info["video_codec"] = v
                        else:
                            info["audio_codec"] = v
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return info


def _human_size(size: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def check_ffmpeg() -> None:
    """Raise RuntimeError if ffmpeg is not installed."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg is required but was not found. "
            "Install it with: brew install ffmpeg (macOS) "
            "or apt-get install ffmpeg (Linux)."
        )


def convert_audio(input_path: str, output_dir: str) -> str:
    """Convert audio to 16kHz mono WAV for compatibility.

    Returns the path to the converted file. If the input is already a
    compatible WAV, it is returned as-is.
    """
    ext = Path(input_path).suffix.lower()
    if ext == ".wav":
        # Check if already 16kHz mono via ffprobe.
        try:
            result = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "a:0",
                 "-show_entries", "stream=sample_rate,channels",
                 "-of", "default=noprint_wrappers=1", input_path],
                capture_output=True, text=True, timeout=10,
            )
            if "sample_rate=16000" in result.stdout and "channels=1" in result.stdout:
                return input_path
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

    output_path = os.path.join(output_dir, "converted_audio.wav")
    check_ffmpeg()
    subprocess.run(
        ["ffmpeg", "-y", "-i", input_path, "-vn", "-acodec", "pcm_s16le",
         "-ar", "16000", "-ac", "1", output_path],
        capture_output=True, check=True, timeout=120,
    )
    logger.info("Audio converted: %s → %s", input_path, output_path)
    return _register_temp(output_path)


def compress_image(input_path: str) -> str:
    """Scale down an oversized image so the model accepts it.

    Resizes to max 4096 px on the longest side, keeping aspect ratio.
    Returns the path to the compressed temp file.
    """
    from PIL import Image

    ext = Path(input_path).suffix.lower()
    output_path = tempfile.mktemp(suffix=ext, prefix="omnisense_compressed_")
    logger.info("Compressing large image: %s", input_path)
    with Image.open(input_path) as img:
        w, h = img.size
        max_dim = max(w, h)
        if max_dim > 4096:
            ratio = 4096 / max_dim
            img = img.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)
        # Convert RGBA→RGB for JPEG output (JPEG doesn't support alpha).
        save_kwargs: dict[str, object] = {}
        if ext in {".jpg", ".jpeg"} and img.mode in ("RGBA", "P"):
            img = img.convert("RGB")
        img.save(output_path, quality=85, **save_kwargs)
    orig = Path(input_path).stat().st_size
    new = Path(output_path).stat().st_size
    logger.info("Image compressed: %s → %s (%s → %s)",
                _human_size(orig), _human_size(new), input_path, output_path)
    return _register_temp(output_path)
