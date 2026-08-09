from __future__ import annotations

import re
from pathlib import Path

from chimera.core.errors import UnsupportedSourceError

SUPPORTED_SUFFIXES = {".txt": "text/plain", ".md": "text/markdown"}


def decode_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("utf-8", data, 0, 1, "unsupported text encoding")


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def media_type_for(path: Path) -> str:
    try:
        return SUPPORTED_SUFFIXES[path.suffix.lower()]
    except KeyError as exc:
        raise UnsupportedSourceError(f"Unsupported file type: {path.suffix or '<none>'}") from exc
