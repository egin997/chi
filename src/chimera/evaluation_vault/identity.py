from __future__ import annotations

import json
import re
import unicodedata
from typing import Any, Iterable

from chimera.vault.deduplication import sha256_text

EVAL_ITEM_CONTRACT = "chimera.evaluation_item.v1"
EVAL_SNAPSHOT_CONTRACT = "chimera.evaluation_snapshot.v1"
EVAL_RELEASE_CONTRACT = "chimera.evaluation_release.v1"


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def canonical_fingerprint(value: Any) -> str:
    return sha256_text(canonical_json(value))


def normalize_protected_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(r"\s+", " ", normalized).strip()


def protected_text_fingerprint(value: str) -> str | None:
    normalized = normalize_protected_text(value)
    if len(normalized) < 8 or len(normalized.split()) < 2:
        return None
    return sha256_text(normalized)


def iter_text(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key in sorted(value):
            yield from iter_text(value[key])
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from iter_text(item)


def protected_fingerprints(*values: Any) -> tuple[str, ...]:
    fingerprints: set[str] = set()
    for value in values:
        for text in iter_text(value):
            fingerprint = protected_text_fingerprint(text)
            if fingerprint is not None:
                fingerprints.add(fingerprint)
        joined = "\n".join(iter_text(value))
        joined_fingerprint = protected_text_fingerprint(joined)
        if joined_fingerprint is not None:
            fingerprints.add(joined_fingerprint)
    return tuple(sorted(fingerprints))
