from __future__ import annotations

from pathlib import Path
from typing import Any

IMAGE_SUFFIXES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
}


def image_media_type(path: Path) -> str:
    try:
        return IMAGE_SUFFIXES[path.suffix.lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported image type: {path.suffix or '<none>'}") from exc


def probe_image(path: Path) -> dict[str, Any]:
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - packaging boundary
        raise RuntimeError("Image ingestion requires Pillow") from exc

    with Image.open(path) as image:
        width, height = image.size
        payload: dict[str, Any] = {
            "width": int(width),
            "height": int(height),
            "mode": str(image.mode),
            "format": str(image.format or ""),
        }
        dpi = image.info.get("dpi")
        if isinstance(dpi, tuple) and len(dpi) >= 2:
            payload["dpi"] = [float(dpi[0]), float(dpi[1])]
        frames = getattr(image, "n_frames", 1)
        payload["frame_count"] = int(frames)
        return payload
