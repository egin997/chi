from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Iterable

from chimera.compiler.recipes.models import ChunkingSpec
from chimera.parsers.text import normalize_text
from chimera.vault.deduplication import sha256_text, stable_id

_SENTENCE_END = re.compile(r"[.!?](?:[\"')\]]?)(?=\s)")


@dataclass(frozen=True, slots=True)
class ChunkDraft:
    id: str
    document_id: str
    profile_id: str
    ordinal: int
    content: str
    start_char: int
    end_char: int
    checksum: str


def chunk_profile_id(spec: ChunkingSpec) -> str:
    payload = json.dumps(asdict(spec), sort_keys=True, separators=(",", ":"))
    return stable_id("chp", sha256_text(payload))


def _hard_end(text: str, start: int, end: int, minimum_end: int) -> int:
    trimmed = end
    while trimmed > start and text[trimmed - 1].isspace():
        trimmed -= 1
    return trimmed if trimmed >= minimum_end else end


def _preferred_end(text: str, start: int, hard_end: int, minimum_end: int) -> int:
    if hard_end >= len(text):
        return len(text)
    segment = text[start:hard_end]

    paragraph_candidates = [
        start + match.start() for match in re.finditer(r"\n{2,}", segment)
    ]
    valid = [value for value in paragraph_candidates if value >= minimum_end]
    if valid:
        return valid[-1]

    sentence_candidates = [
        start + match.end() for match in _SENTENCE_END.finditer(segment)
    ]
    valid = [value for value in sentence_candidates if value >= minimum_end]
    if valid:
        return valid[-1]

    newline_candidates = [
        start + index for index, value in enumerate(segment) if value == "\n"
    ]
    valid = [value for value in newline_candidates if value >= minimum_end]
    if valid:
        return valid[-1]

    space_candidates = [
        start + index for index, value in enumerate(segment) if value == " "
    ]
    valid = [value for value in space_candidates if value >= minimum_end]
    if valid:
        return valid[-1]

    return _hard_end(text, start, hard_end, minimum_end)


def _skip_whitespace(text: str, position: int) -> int:
    while position < len(text) and text[position].isspace():
        position += 1
    return position


def _next_start(
    text: str,
    *,
    current_start: int,
    current_end: int,
    overlap_chars: int,
    min_chars: int,
) -> int:
    candidate = max(current_start + 1, current_end - overlap_chars)
    if len(text) - candidate < min_chars:
        candidate = max(current_start + 1, len(text) - min_chars)

    if candidate < current_end:
        boundary_positions = [
            value
            for value in (
                text.find(" ", candidate, current_end),
                text.find("\n", candidate, current_end),
            )
            if value >= 0
        ]
        if boundary_positions:
            aligned = _skip_whitespace(text, min(boundary_positions) + 1)
            if aligned > current_start and len(text) - aligned >= min_chars:
                candidate = aligned

    skipped = _skip_whitespace(text, candidate)
    if skipped > current_start and len(text) - skipped >= min_chars:
        return skipped
    return candidate


def make_chunks(document_id: str, content: str, spec: ChunkingSpec) -> list[ChunkDraft]:
    normalized = normalize_text(content)
    if not normalized or len(normalized) < spec.min_chars:
        return []

    profile_id = chunk_profile_id(spec)
    ranges: list[tuple[int, int]] = []
    start = 0
    covered_end = 0

    while start < len(normalized):
        remaining = len(normalized) - start
        hard_end = len(normalized) if remaining <= spec.max_chars else start + spec.max_chars
        minimum_end = min(
            hard_end,
            max(start + spec.min_chars, covered_end + 1),
        )
        end = _preferred_end(normalized, start, hard_end, minimum_end)
        if end < minimum_end:
            end = _hard_end(normalized, start, hard_end, minimum_end)
        if end < minimum_end or end <= covered_end:
            end = hard_end
        if end - start < spec.min_chars or end - start > spec.max_chars:
            raise RuntimeError("Chunking constraints could not be satisfied")

        ranges.append((start, end))
        covered_end = end
        if end == len(normalized):
            break

        next_start = _next_start(
            normalized,
            current_start=start,
            current_end=end,
            overlap_chars=spec.overlap_chars,
            min_chars=spec.min_chars,
        )
        if next_start <= start:
            next_start = end
        if next_start >= len(normalized):
            raise RuntimeError("Chunking failed before covering the document")
        start = next_start

    chunks: list[ChunkDraft] = []
    for ordinal, (start, end) in enumerate(ranges):
        chunk = normalized[start:end]
        checksum = sha256_text(chunk)
        chunk_id = stable_id(
            "chk",
            sha256_text(f"{document_id}\0{profile_id}\0{ordinal}\0{checksum}"),
        )
        chunks.append(
            ChunkDraft(
                id=chunk_id,
                document_id=document_id,
                profile_id=profile_id,
                ordinal=ordinal,
                content=chunk,
                start_char=start,
                end_char=end,
                checksum=checksum,
            )
        )
    return chunks


def chunks_fingerprint(chunks: Iterable[ChunkDraft]) -> str:
    payload = [
        {
            "id": chunk.id,
            "document_id": chunk.document_id,
            "ordinal": chunk.ordinal,
            "checksum": chunk.checksum,
        }
        for chunk in chunks
    ]
    return sha256_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))
