from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from chimera.compiler.cognitive import evaluate_probe, render_decision
from chimera.compiler.tool_use import evaluate_tool_probe, render_tool_decision, tool_schemas
from chimera.compiler.localization import document_generation_language, localized_template
from chimera.compiler.persona import (
    ResolvedPersona,
    combine_system,
    persona_metadata,
    render_assistant,
    render_user,
    resolve_persona,
)
from chimera.compiler.recipes.models import Recipe
from chimera.core.language import normalize_language
from chimera.core.models import DatasetSample
from chimera.parsers.text import normalize_text
from chimera.vault.deduplication import sha256_text, stable_id

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-Þ0-9\"'“‘(])")


@dataclass(frozen=True, slots=True)
class GeneratedSample:
    sample: DatasetSample
    messages: tuple[dict[str, str], ...]
    fingerprint: str
    grounded_text: str
    factual_text: str
    generation_language: str
    persona: ResolvedPersona | None
    expected_assistant: str
    content_fingerprint: str
    epistemic: dict[str, Any] | None = None
    tool_trajectory: dict[str, Any] | None = None
    tool_schemas: tuple[dict[str, Any], ...] = ()
    evidence_texts: tuple[str, ...] = ()


def split_sentences(text: str) -> list[str]:
    normalized = normalize_text(text).replace("\n", " ")
    parts = [normalize_text(part) for part in _SENTENCE_BOUNDARY.split(normalized)]
    return [part for part in parts if part]


def _format(template: str, values: dict[str, Any], field_name: str) -> str:
    try:
        return normalize_text(template.format(**values))
    except KeyError as exc:
        raise ValueError(
            f"Unknown placeholder {exc.args[0]!r} in generation.{field_name}"
        ) from exc


def _messages(
    recipe: Recipe,
    user: str,
    assistant: str,
    *,
    persona: ResolvedPersona | None,
) -> tuple[dict[str, str], ...]:
    messages: list[dict[str, str]] = []
    system = combine_system(recipe.generation.system_prompt, persona)
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": normalize_text(user)})
    messages.append({"role": "assistant", "content": normalize_text(assistant)})
    return tuple(messages)


def _sample(
    *,
    recipe: Recipe,
    recipe_fingerprint: str,
    chunk: dict[str, Any],
    document: dict[str, Any],
    ordinal: int,
    base_user: str,
    factual_text: str,
    grounded_text: str,
    generation_language: str,
    persona: ResolvedPersona | None,
    epistemic: dict[str, Any] | None = None,
    tool_trajectory: dict[str, Any] | None = None,
    tool_schema_payloads: tuple[dict[str, Any], ...] = (),
    evidence_texts: tuple[str, ...] = (),
) -> GeneratedSample:
    user = render_user(base_user, persona)
    assistant = render_assistant(factual_text, persona)
    messages = _messages(recipe, user, assistant, persona=persona)
    fingerprint_payload: dict[str, Any] = {"task": recipe.task, "messages": messages}
    if persona is not None:
        # Persona identity is part of the training variant. Content identity is tracked
        # separately so style variants can coexist without being mistaken for duplicates.
        fingerprint_payload["persona_id"] = persona.id
    fingerprint = sha256_text(
        json.dumps(
            fingerprint_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    content_fingerprint = sha256_text(normalize_text(factual_text))
    persona_key = persona.id if persona is not None else "default"
    sample_id = stable_id(
        "smp",
        sha256_text(
            f"{recipe_fingerprint}\0{chunk['id']}\0{ordinal}\0{persona_key}\0{fingerprint}"
        ),
    )
    prefix = list(messages[:-1])
    output = [messages[-1]]
    sample_input: dict[str, Any] = {"messages": prefix}
    sample_output: dict[str, Any] = {"messages": output}
    if recipe.task == "tool_sft":
        sample_input["tools"] = [dict(item) for item in tool_schema_payloads]
        sample_output["trajectory"] = list((tool_trajectory or {}).get("tool_events", []))
    sample = DatasetSample(
        id=sample_id,
        task=recipe.task,
        input=sample_input,
        output=sample_output,
        metadata={
            "document_id": document["id"],
            "chunk_id": chunk["id"],
            "chunk_ordinal": chunk["ordinal"],
            "source_title": document["title"],
            "source_checksum": document["normalized_checksum"],
            "generator": (
                "epistemic_policy-v1"
                if recipe.task == "cognitive_sft"
                else "tool_policy-v1"
                if recipe.task == "tool_sft"
                else "extractive_template-v2"
                if recipe.personas or recipe.language.prompt_mode != "recipe"
                else "extractive_template-v1"
            ),
            "sample_ordinal": ordinal,
            "generation_language": generation_language,
            "content_fingerprint": content_fingerprint,
            "persona": persona_metadata(persona),
            "epistemic": epistemic,
            "tool_trajectory": tool_trajectory,
        },
    )
    return GeneratedSample(
        sample=sample,
        messages=messages,
        fingerprint=fingerprint,
        grounded_text=normalize_text(grounded_text),
        factual_text=normalize_text(factual_text),
        generation_language=generation_language,
        persona=persona,
        expected_assistant=assistant,
        content_fingerprint=content_fingerprint,
        epistemic=epistemic,
        tool_trajectory=tool_trajectory,
        tool_schemas=tool_schema_payloads,
        evidence_texts=tuple(normalize_text(item) for item in evidence_texts if normalize_text(item)),
    )


def _personas(recipe: Recipe, language: str) -> tuple[ResolvedPersona | None, ...]:
    if not recipe.personas:
        return (None,)
    return tuple(resolve_persona(persona, language) for persona in recipe.personas)


def generate_samples(
    *,
    recipe: Recipe,
    recipe_fingerprint: str,
    chunk: dict[str, Any],
    document: dict[str, Any],
    knowledge_snapshot: dict[str, Any] | None = None,
) -> list[GeneratedSample]:
    content = normalize_text(str(chunk["content"]))
    title = normalize_text(str(document["title"])) or str(document["id"])
    language = document_generation_language(document)
    if recipe.language.require_known and language == "und":
        raise ValueError(
            f"Document {document['id']} has unknown language but recipe.language.require_known=true"
        )
    values = {
        "chunk": content,
        "title": title,
        "document_id": document["id"],
        "chunk_id": chunk["id"],
    }
    generated: list[GeneratedSample] = []


    if recipe.task == "tool_sft":
        if knowledge_snapshot is None:
            raise ValueError("tool_sft requires a Knowledge Library snapshot")
        if int(chunk["ordinal"]) != 0:
            return []
        schemas = tuple(tool_schemas(recipe.tool_use))
        probes = sorted(
            (
                probe for probe in recipe.tool_use.probes
                if probe.anchor_document_id == str(document["id"])
            ),
            key=lambda probe: probe.id,
        )
        for ordinal, probe in enumerate(probes, 1):
            probe_language = normalize_language(probe.language)
            if probe_language == "und":
                probe_language = language
            decision = evaluate_tool_probe(knowledge_snapshot, recipe.tool_use, probe)
            core = render_tool_decision(decision, probe_language)
            evidence_values = tuple(
                value
                for _, values_for_predicate in decision.selected_values
                for value in values_for_predicate
            )
            for persona in _personas(recipe, probe_language):
                generated.append(
                    _sample(
                        recipe=recipe,
                        recipe_fingerprint=recipe_fingerprint,
                        chunk=chunk,
                        document=document,
                        ordinal=ordinal,
                        base_user=normalize_text(
                            probe.question
                            + f"\nSubject: {probe.subject}"
                            + f"\nFields: {', '.join(probe.predicates)}"
                            + (f"\nAs of: {probe.as_of}" if probe.as_of else "")
                        ),
                        factual_text=core,
                        grounded_text="\n".join(evidence_values),
                        generation_language=probe_language,
                        persona=persona,
                        epistemic=decision.epistemic,
                        tool_trajectory=decision.to_dict(),
                        tool_schema_payloads=schemas,
                        evidence_texts=evidence_values,
                    )
                )
        return generated

    if recipe.task == "cognitive_sft":
        if knowledge_snapshot is None:
            raise ValueError("cognitive_sft requires a Knowledge Library snapshot")
        if int(chunk["ordinal"]) != 0:
            return []
        probes = sorted(
            (
                probe for probe in recipe.cognitive.probes
                if probe.anchor_document_id == str(document["id"])
            ),
            key=lambda probe: probe.id,
        )
        for ordinal, probe in enumerate(probes, 1):
            probe_language = normalize_language(probe.language)
            if probe_language == "und":
                probe_language = language
            decision = evaluate_probe(knowledge_snapshot, probe)
            core = render_decision(decision, probe_language)
            evidence_values = tuple(
                value
                for _, values_for_predicate in decision.selected_values
                for value in values_for_predicate
            )
            for persona in _personas(recipe, probe_language):
                generated.append(
                    _sample(
                        recipe=recipe,
                        recipe_fingerprint=recipe_fingerprint,
                        chunk=chunk,
                        document=document,
                        ordinal=ordinal,
                        base_user=probe.question,
                        factual_text=core,
                        grounded_text="\n".join(evidence_values),
                        generation_language=probe_language,
                        persona=persona,
                        epistemic=decision.to_dict(),
                        evidence_texts=evidence_values,
                    )
                )
        return generated

    personas = _personas(recipe, language)

    if recipe.task == "question_answering":
        candidates = [
            sentence
            for sentence in split_sentences(content)
            if len(sentence) >= recipe.validation.min_assistant_chars
        ]
        if not candidates and content:
            candidates = [content]
        template = localized_template(recipe, "question_template", language)
        for ordinal, answer in enumerate(candidates[: recipe.generation.samples_per_chunk], 1):
            base_user = _format(
                template,
                {**values, "index": ordinal},
                "question_template",
            )
            for persona in personas:
                generated.append(
                    _sample(
                        recipe=recipe,
                        recipe_fingerprint=recipe_fingerprint,
                        chunk=chunk,
                        document=document,
                        ordinal=ordinal,
                        base_user=base_user,
                        factual_text=answer,
                        grounded_text=content,
                        generation_language=language,
                        persona=persona,
                    )
                )
        return generated

    if recipe.task == "summarization":
        sentences = split_sentences(content)
        summary = " ".join(sentences[: recipe.generation.summary_sentences]) or content
        base_user = _format(
            localized_template(recipe, "summary_template", language),
            {**values, "index": int(chunk["ordinal"]) + 1},
            "summary_template",
        )
        for persona in personas:
            generated.append(
                _sample(
                    recipe=recipe,
                    recipe_fingerprint=recipe_fingerprint,
                    chunk=chunk,
                    document=document,
                    ordinal=1,
                    base_user=base_user,
                    factual_text=summary,
                    grounded_text=content,
                    generation_language=language,
                    persona=persona,
                )
            )
        return generated

    if recipe.task == "instruction_sft":
        base_user = _format(
            localized_template(recipe, "instruction_template", language),
            {**values, "index": int(chunk["ordinal"]) + 1},
            "instruction_template",
        )
        for persona in personas:
            generated.append(
                _sample(
                    recipe=recipe,
                    recipe_fingerprint=recipe_fingerprint,
                    chunk=chunk,
                    document=document,
                    ordinal=1,
                    base_user=base_user,
                    factual_text=content,
                    grounded_text=content,
                    generation_language=language,
                    persona=persona,
                )
            )
        return generated

    raise ValueError(f"Unsupported task: {recipe.task}")
