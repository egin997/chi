from __future__ import annotations

from typing import Any

from chimera.compiler.recipes.models import Recipe
from chimera.core.language import normalize_language

_LOCALIZED_DEFAULTS: dict[str, dict[str, str]] = {
    "id": {
        "question_template": (
            "Berdasarkan konteks berikut, sebutkan informasi eksplisit ke-{index}.\n\n"
            "Konteks:\n{chunk}"
        ),
        "summary_template": "Ringkas konteks berikut secara akurat.\n\nKonteks:\n{chunk}",
        "instruction_template": "Jelaskan bagian ke-{index} dari topik berikut secara akurat: {title} (dokumen {document_id})",
    },
    "en": {
        "question_template": (
            "Based on the following context, state explicit information number {index}.\n\n"
            "Context:\n{chunk}"
        ),
        "summary_template": "Summarize the following context accurately.\n\nContext:\n{chunk}",
        "instruction_template": "Explain part {index} of the following topic accurately: {title} (document {document_id})",
    },
    "fr": {
        "question_template": (
            "À partir du contexte suivant, indiquez l'information explicite numéro {index}.\n\n"
            "Contexte :\n{chunk}"
        ),
        "summary_template": "Résumez précisément le contexte suivant.\n\nContexte :\n{chunk}",
        "instruction_template": "Expliquez précisément la partie {index} du sujet suivant : {title} (document {document_id})",
    },
    "es": {
        "question_template": (
            "Según el siguiente contexto, indica la información explícita número {index}.\n\n"
            "Contexto:\n{chunk}"
        ),
        "summary_template": "Resume con precisión el siguiente contexto.\n\nContexto:\n{chunk}",
        "instruction_template": "Explica con precisión la parte {index} del siguiente tema: {title} (documento {document_id})",
    },
}


def document_generation_language(document: dict[str, Any]) -> str:
    frozen = document.get("knowledge_snapshot", {})
    value = frozen.get("language") if frozen else document.get("language")
    return normalize_language(str(value or "und"))


def localized_template(recipe: Recipe, field_name: str, language: str) -> str:
    if recipe.language.prompt_mode == "recipe":
        return str(getattr(recipe.generation, field_name))
    normalized = normalize_language(language)
    language_key = normalized.split("-", 1)[0] if normalized != "und" else "und"
    return _LOCALIZED_DEFAULTS.get(language_key, {}).get(
        field_name, str(getattr(recipe.generation, field_name))
    )
