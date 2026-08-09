from __future__ import annotations

import re
from collections import Counter
from typing import Any

from chimera.publisher.models import PublicationDocument

_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_RAW_HEADING = re.compile(r"(?m)^\s*#{1,6}\s+")
_PERSONAL_AUTHORITY = re.compile(
    r"\b(?:pengalaman saya|saya telah|kami telah|klien saya|murid saya|berdasarkan pengalaman pribadi)\b",
    re.IGNORECASE,
)
_GUARANTEE = re.compile(
    r"\b(?:dijamin|pasti berhasil|100\s*%\s*berhasil|tanpa gagal|hasil terjamin)\b",
    re.IGNORECASE,
)


def _normalize_sentence(value: str) -> str:
    return " ".join(value.casefold().split()).strip(" -—–•")


def editorial_audit(document: PublicationDocument) -> dict[str, Any]:
    sections = [section for chapter in document.chapters for section in chapter.sections]
    personal_authority_sections: list[str] = []
    guarantee_sections: list[str] = []
    raw_heading_sections: list[str] = []
    sentence_owners: dict[str, set[str]] = {}

    for section in sections:
        if _PERSONAL_AUTHORITY.search(section.content):
            personal_authority_sections.append(section.id)
        if _GUARANTEE.search(section.content):
            guarantee_sections.append(section.id)
        if _RAW_HEADING.search(section.content):
            raw_heading_sections.append(section.id)
        sentences = [_normalize_sentence(item) for item in _SENTENCE.split(section.content)]
        for sentence in sentences:
            if len(sentence.split()) < 10:
                continue
            sentence_owners.setdefault(sentence, set()).add(section.id)

    repeated = [
        {"sentence": sentence, "section_ids": sorted(owners), "section_count": len(owners)}
        for sentence, owners in sentence_owners.items()
        if len(owners) >= max(2, (len(sections) + 1) // 2)
    ]
    repeated.sort(key=lambda item: (-int(item["section_count"]), str(item["sentence"])))
    blocking: list[str] = []
    if personal_authority_sections:
        blocking.append("fabricated_personal_authority")
    if guarantee_sections:
        blocking.append("unsupported_guarantee_language")
    if raw_heading_sections:
        blocking.append("raw_markdown_headings_in_section")

    warnings: list[str] = []
    if repeated:
        warnings.append("Repeated boilerplate appears across multiple sections.")

    return {
        "contract": "chimera.publication_editorial.v1",
        "status": "pass" if not blocking else "fail",
        "blocking_failures": blocking,
        "metrics": {
            "section_count": len(sections),
            "fabricated_personal_authority_sections": len(personal_authority_sections),
            "guarantee_language_sections": len(guarantee_sections),
            "raw_heading_sections": len(raw_heading_sections),
            "repeated_boilerplate_sentences": len(repeated),
        },
        "details": {
            "fabricated_personal_authority_section_ids": personal_authority_sections,
            "guarantee_language_section_ids": guarantee_sections,
            "raw_heading_section_ids": raw_heading_sections,
            "repeated_boilerplate": repeated,
        },
        "warnings": warnings,
    }
