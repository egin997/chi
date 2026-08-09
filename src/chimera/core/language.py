from __future__ import annotations

import re

_LANGUAGE = re.compile(r"^[A-Za-z]{2,8}(?:[-_][A-Za-z0-9]{1,8})*$")


def normalize_language(value: str | None) -> str:
    if not value or not value.strip():
        return "und"
    raw = value.strip().replace("_", "-")
    if not _LANGUAGE.fullmatch(raw):
        return "und"
    parts = raw.split("-")
    normalized = [parts[0].lower()]
    for part in parts[1:]:
        if len(part) == 2 and part.isalpha():
            normalized.append(part.upper())
        elif len(part) == 4 and part.isalpha():
            normalized.append(part.title())
        else:
            normalized.append(part.lower())
    return "-".join(normalized)
