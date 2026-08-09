from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

from chimera.compiler.recipes.models import PersonaSpec
from chimera.core.language import normalize_language
from chimera.parsers.text import normalize_text
from chimera.vault.deduplication import sha256_text

_FIELDS = (
    "system_prompt",
    "user_prefix",
    "user_suffix",
    "assistant_prefix",
    "assistant_suffix",
)


@dataclass(frozen=True, slots=True)
class ResolvedPersona:
    id: str
    tags: tuple[str, ...]
    system_prompt: str
    user_prefix: str
    user_suffix: str
    assistant_prefix: str
    assistant_suffix: str
    style_fingerprint: str


def _localized_values(persona: PersonaSpec, language: str) -> dict[str, str]:
    normalized = normalize_language(language)
    normalized_localizations: dict[str, dict[str, str]] = {}
    for raw_key, values in persona.localizations.items():
        key = raw_key if raw_key == "*" else normalize_language(raw_key)
        normalized_localizations[key] = values
    candidates = [normalized]
    if normalized != "und" and "-" in normalized:
        candidates.append(normalized.split("-", 1)[0])
    candidates.append("*")
    merged: dict[str, str] = {}
    for key in reversed(candidates):
        if key in normalized_localizations:
            merged.update(normalized_localizations[key])
    return merged


def resolve_persona(persona: PersonaSpec, language: str) -> ResolvedPersona:
    values = {field: str(getattr(persona, field)) for field in _FIELDS}
    values.update(_localized_values(persona, language))
    canonical = {
        "language": normalize_language(language),
        **{key: normalize_text(value) for key, value in values.items()},
    }
    fingerprint = sha256_text(
        json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )
    return ResolvedPersona(
        id=persona.id.strip(),
        tags=tuple(sorted(tag.strip() for tag in persona.tags)),
        style_fingerprint=fingerprint,
        **{key: normalize_text(value) for key, value in values.items()},
    )


def _join_surface(prefix: str, core: str, suffix: str) -> str:
    # Affixes are semantic style fragments, not whitespace-sensitive templates.
    # The compiler inserts a single separator so normalization cannot collapse
    # an intended prefix boundary into the factual content.
    parts = [normalize_text(value) for value in (prefix, core, suffix)]
    return normalize_text(" ".join(value for value in parts if value))


def render_user(base_user: str, persona: ResolvedPersona | None) -> str:
    if persona is None:
        return normalize_text(base_user)
    return _join_surface(persona.user_prefix, base_user, persona.user_suffix)


def render_assistant(core: str, persona: ResolvedPersona | None) -> str:
    if persona is None:
        return normalize_text(core)
    return _join_surface(persona.assistant_prefix, core, persona.assistant_suffix)


def combine_system(base_system: str, persona: ResolvedPersona | None) -> str:
    base = normalize_text(base_system)
    if persona is None:
        return base
    persona_system = normalize_text(persona.system_prompt)
    if base and persona_system:
        return normalize_text(f"{base}\n\n{persona_system}")
    return persona_system or base


def persona_metadata(persona: ResolvedPersona | None) -> dict[str, Any]:
    if persona is None:
        return {
            "id": None,
            "tags": [],
            "style_fingerprint": None,
            "style_only": True,
        }
    return {
        "id": persona.id,
        "tags": list(persona.tags),
        "style_fingerprint": persona.style_fingerprint,
        "style_only": True,
        "fidelity_labels": list(persona.tags),
    }
