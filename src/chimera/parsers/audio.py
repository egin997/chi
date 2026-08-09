from __future__ import annotations

import json
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any

AUDIO_SUFFIXES = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".opus": "audio/opus",
}


def audio_media_type(path: Path) -> str:
    try:
        return AUDIO_SUFFIXES[path.suffix.lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported audio type: {path.suffix or '<none>'}") from exc


def _probe_wave(path: Path) -> dict[str, Any]:
    with wave.open(str(path), "rb") as stream:
        frames = stream.getnframes()
        sample_rate = stream.getframerate()
        duration_ms = round((frames / sample_rate) * 1000) if sample_rate else 0
        return {
            "duration_ms": duration_ms,
            "sample_rate_hz": sample_rate,
            "channels": stream.getnchannels(),
            "sample_width_bytes": stream.getsampwidth(),
            "frame_count": frames,
            "codec": "pcm",
        }


def _probe_ffprobe(path: Path) -> dict[str, Any]:
    executable = shutil.which("ffprobe")
    if executable is None:
        return {}
    process = subprocess.run(
        [
            executable,
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_name,sample_rate,channels,bit_rate,duration",
            "-show_entries",
            "format=duration,bit_rate",
            "-of",
            "json",
            str(path),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )
    if process.returncode != 0:
        return {}
    try:
        data = json.loads(process.stdout)
    except json.JSONDecodeError:
        return {}
    streams = data.get("streams") or []
    stream = streams[0] if streams else {}
    format_info = data.get("format") or {}

    def as_int(value: Any) -> int | None:
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    def as_float(value: Any) -> float | None:
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    duration = as_float(stream.get("duration"))
    if duration is None:
        duration = as_float(format_info.get("duration"))
    payload: dict[str, Any] = {}
    if duration is not None:
        payload["duration_ms"] = round(duration * 1000)
    sample_rate = as_int(stream.get("sample_rate"))
    if sample_rate is not None:
        payload["sample_rate_hz"] = sample_rate
    channels = as_int(stream.get("channels"))
    if channels is not None:
        payload["channels"] = channels
    codec = stream.get("codec_name")
    if isinstance(codec, str):
        payload["codec"] = codec
    bit_rate = as_int(stream.get("bit_rate")) or as_int(format_info.get("bit_rate"))
    if bit_rate is not None:
        payload["bit_rate"] = bit_rate
    return payload


def probe_audio(path: Path) -> dict[str, Any]:
    if path.suffix.lower() == ".wav":
        try:
            return _probe_wave(path)
        except (wave.Error, EOFError):
            pass
    return _probe_ffprobe(path)
