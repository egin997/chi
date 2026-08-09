from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import Any

from chimera.parsers.text import normalize_text


@dataclass(frozen=True, slots=True)
class ParsedPDF:
    content: str
    page_count: int
    page_characters: tuple[int, ...]
    metadata: dict[str, Any]


def parse_pdf(data: bytes, *, password: str | None = None, max_pages: int | None = None) -> ParsedPDF:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - environment-specific boundary
        raise RuntimeError('PDF support requires `pip install -e ".[pdf]"`') from exc

    reader = PdfReader(BytesIO(data), strict=False)
    if reader.is_encrypted:
        if password is None or reader.decrypt(password) == 0:
            raise ValueError("PDF is encrypted and requires a valid password")
    total_pages = len(reader.pages)
    selected_pages = total_pages if max_pages is None else min(total_pages, max_pages)
    parts: list[str] = []
    counts: list[int] = []
    for index in range(selected_pages):
        text = normalize_text(reader.pages[index].extract_text() or "")
        counts.append(len(text))
        if text:
            parts.append(f"[Page {index + 1}]\n{text}")
    content = normalize_text("\n\n".join(parts))
    raw_metadata = reader.metadata or {}
    metadata = {
        str(key).lstrip("/"): str(value)
        for key, value in raw_metadata.items()
        if value is not None
    }
    metadata["total_pages"] = total_pages
    metadata["extracted_pages"] = selected_pages
    return ParsedPDF(
        content=content,
        page_count=total_pages,
        page_characters=tuple(counts),
        metadata=metadata,
    )
