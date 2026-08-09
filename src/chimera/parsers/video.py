from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from chimera.vault.deduplication import sha256_bytes

VIDEO_SUFFIXES = {
    ".mp4": "video/mp4",
    ".mkv": "video/x-matroska",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".avi": "video/x-msvideo",
    ".m4v": "video/x-m4v",
}


def video_media_type(path: Path) -> str:
    try:
        return VIDEO_SUFFIXES[path.suffix.lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported video type: {path.suffix or '<none>'}") from exc


def _positive_int(value: Any) -> int | None:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _non_negative_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


def _rate(value: Any) -> float | None:
    if not isinstance(value, str) or not value:
        return None
    if "/" in value:
        numerator, denominator = value.split("/", 1)
        try:
            den = float(denominator)
            return float(numerator) / den if den else None
        except ValueError:
            return None
    try:
        return float(value)
    except ValueError:
        return None


def resolve_tool(executable: str) -> Path:
    candidate = Path(executable).expanduser()
    if candidate.parent != Path(".") or candidate.is_absolute():
        resolved = candidate.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Executable does not exist: {resolved}")
        return resolved
    found = shutil.which(executable)
    if found is None:
        raise FileNotFoundError(f"Required executable was not found: {executable}")
    return Path(found).resolve()


def ffmpeg_toolchain_descriptor(
    *, ffmpeg: str = "ffmpeg", ffprobe: str = "ffprobe"
) -> dict[str, Any]:
    ffmpeg_path = resolve_tool(ffmpeg)
    ffprobe_path = resolve_tool(ffprobe)
    version = subprocess.run(
        [str(ffmpeg_path), "-version"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    first_line = version.stdout.splitlines()[0] if version.stdout else "unknown"
    return {
        "name": "ffmpeg",
        "version": first_line.strip(),
        "ffmpeg_path": str(ffmpeg_path),
        "ffmpeg_checksum": sha256_bytes(ffmpeg_path.read_bytes()),
        "ffprobe_path": str(ffprobe_path),
        "ffprobe_checksum": sha256_bytes(ffprobe_path.read_bytes()),
    }


def ffmpeg_toolchain_identity(descriptor: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": descriptor["name"],
        "version": descriptor["version"],
        "ffmpeg_checksum": descriptor["ffmpeg_checksum"],
        "ffprobe_checksum": descriptor["ffprobe_checksum"],
    }


def probe_video(path: Path, *, ffprobe: str = "ffprobe") -> dict[str, Any]:
    executable = resolve_tool(ffprobe)
    process = subprocess.run(
        [
            str(executable),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,pix_fmt,r_frame_rate,avg_frame_rate,nb_frames,duration,bit_rate",
            "-show_entries",
            "format=duration,bit_rate,format_name",
            "-of",
            "json",
            str(path),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if process.returncode != 0:
        message = process.stderr.strip() or "ffprobe returned an error"
        raise ValueError(f"Unable to probe video {path}: {message}")
    try:
        data = json.loads(process.stdout)
    except json.JSONDecodeError as exc:
        raise ValueError(f"ffprobe returned invalid JSON for {path}") from exc
    streams = data.get("streams") or []
    if not streams:
        raise ValueError(f"No video stream found in {path}")
    stream = streams[0]
    format_info = data.get("format") or {}
    duration = _non_negative_float(stream.get("duration"))
    if duration is None:
        duration = _non_negative_float(format_info.get("duration"))
    if duration is None or duration <= 0:
        raise ValueError(f"Video duration is unavailable or zero: {path}")
    width = _positive_int(stream.get("width"))
    height = _positive_int(stream.get("height"))
    if width is None or height is None:
        raise ValueError(f"Video dimensions are unavailable: {path}")
    payload: dict[str, Any] = {
        "duration_ms": round(duration * 1000),
        "width": width,
        "height": height,
        "codec": str(stream.get("codec_name") or "unknown"),
        "pixel_format": str(stream.get("pix_fmt") or "unknown"),
    }
    frame_rate = _rate(stream.get("avg_frame_rate")) or _rate(stream.get("r_frame_rate"))
    if frame_rate is not None:
        payload["frame_rate_fps"] = round(frame_rate, 6)
    frame_count = _positive_int(stream.get("nb_frames"))
    if frame_count is not None:
        payload["frame_count"] = frame_count
    bit_rate = _positive_int(stream.get("bit_rate")) or _positive_int(format_info.get("bit_rate"))
    if bit_rate is not None:
        payload["bit_rate"] = bit_rate
    format_name = format_info.get("format_name")
    if isinstance(format_name, str):
        payload["container"] = format_name
    return payload


def extract_frame_png(
    path: Path,
    *,
    timestamp_ms: int,
    ffmpeg: str = "ffmpeg",
    timeout: float = 30.0,
) -> bytes:
    if timestamp_ms < 0:
        raise ValueError("timestamp_ms cannot be negative")
    executable = resolve_tool(ffmpeg)
    process = subprocess.run(
        [
            str(executable),
            "-v",
            "error",
            "-ss",
            f"{timestamp_ms / 1000:.6f}",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-frames:v",
            "1",
            "-an",
            "-sn",
            "-dn",
            "-map_metadata",
            "-1",
            "-threads",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "pipe:1",
        ],
        check=False,
        capture_output=True,
        timeout=timeout,
    )
    if process.returncode != 0 or not process.stdout:
        message = process.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"Frame extraction failed at {timestamp_ms} ms for {path}: {message or 'empty output'}"
        )
    return bytes(process.stdout)
