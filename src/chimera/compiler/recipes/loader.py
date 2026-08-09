from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

import yaml

from chimera.compiler.recipes.models import (
    ChunkingSpec,
    CognitiveProbeSpec,
    CognitiveSpec,
    GenerationSpec,
    GovernanceSpec,
    InputSpec,
    LanguageSpec,
    OutputSpec,
    PersonaSpec,
    Recipe,
    SplitSpec,
    ToolAttemptSpec,
    ToolProbeSpec,
    ToolSpec,
    ToolUseSpec,
    ValidationSpec,
)
from chimera.vault.deduplication import sha256_text


def _mapping(value: Any, field_name: str) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"recipe.{field_name} must be a mapping")
    return value


def _tuple_of_strings(value: Any, field_name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"recipe.{field_name} must be a list of strings")
    return tuple(item.strip() for item in value if item.strip())


def _boolean(value: Any, field_name: str, default: bool) -> bool:
    if value is None:
        return default
    if not isinstance(value, bool):
        raise ValueError(f"recipe.{field_name} must be a boolean")
    return value


def _reject_unknown(section: Mapping[str, Any], allowed: set[str], field_name: str) -> None:
    unknown = sorted(set(section) - allowed)
    if unknown:
        raise ValueError(f"Unknown recipe.{field_name} fields: {', '.join(unknown)}")


def _persona_specs(value: Any) -> tuple[PersonaSpec, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError("recipe.personas must be a list")
    personas: list[PersonaSpec] = []
    allowed = {
        "id",
        "system_prompt",
        "user_prefix",
        "user_suffix",
        "assistant_prefix",
        "assistant_suffix",
        "tags",
        "localizations",
    }
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise ValueError(f"recipe.personas[{index}] must be a mapping")
        _reject_unknown(item, allowed, f"personas[{index}]")
        localizations_raw = item.get("localizations", {})
        if not isinstance(localizations_raw, Mapping):
            raise ValueError(f"recipe.personas[{index}].localizations must be a mapping")
        localizations: dict[str, dict[str, str]] = {}
        for language, localized in localizations_raw.items():
            if not isinstance(language, str) or not isinstance(localized, Mapping):
                raise ValueError(
                    f"recipe.personas[{index}].localizations entries must map strings to mappings"
                )
            localizations[language] = {str(key): str(val) for key, val in localized.items()}
        personas.append(
            PersonaSpec(
                id=str(item.get("id", "")),
                system_prompt=str(item.get("system_prompt", "")),
                user_prefix=str(item.get("user_prefix", "")),
                user_suffix=str(item.get("user_suffix", "")),
                assistant_prefix=str(item.get("assistant_prefix", "")),
                assistant_suffix=str(item.get("assistant_suffix", "")),
                tags=_tuple_of_strings(item.get("tags"), f"personas[{index}].tags"),
                localizations=localizations,
            )
        )
    return tuple(personas)




def _cognitive_spec(value: Any) -> CognitiveSpec:
    payload = _mapping(value, "cognitive")
    _reject_unknown(payload, {"enabled", "probes"}, "cognitive")
    probes_raw = payload.get("probes", [])
    if not isinstance(probes_raw, list):
        raise ValueError("recipe.cognitive.probes must be a list")
    probes: list[CognitiveProbeSpec] = []
    allowed = {"id", "anchor_document_id", "subject", "predicates", "question", "language", "as_of"}
    for index, item in enumerate(probes_raw):
        if not isinstance(item, Mapping):
            raise ValueError(f"recipe.cognitive.probes[{index}] must be a mapping")
        _reject_unknown(item, allowed, f"cognitive.probes[{index}]")
        predicates = _tuple_of_strings(item.get("predicates"), f"cognitive.probes[{index}].predicates")
        probes.append(CognitiveProbeSpec(
            id=str(item.get("id", "")),
            anchor_document_id=str(item.get("anchor_document_id", "")),
            subject=str(item.get("subject", "")),
            predicates=predicates,
            question=str(item.get("question", "")),
            language=str(item.get("language", "und")),
            as_of=(str(item["as_of"]) if item.get("as_of") is not None else None),
        ))
    return CognitiveSpec(
        enabled=_boolean(payload.get("enabled"), "cognitive.enabled", False),
        probes=tuple(probes),
    )



def _tool_use_spec(value: Any) -> ToolUseSpec:
    payload = _mapping(value, "tool_use")
    _reject_unknown(payload, {"enabled", "retry_limit", "tools", "probes"}, "tool_use")
    tools_raw = payload.get("tools", [])
    if not isinstance(tools_raw, list):
        raise ValueError("recipe.tool_use.tools must be a list")
    tools: list[ToolSpec] = []
    for index, item in enumerate(tools_raw):
        if not isinstance(item, Mapping):
            raise ValueError(f"recipe.tool_use.tools[{index}] must be a mapping")
        _reject_unknown(
            item,
            {"name", "description", "predicates", "required_permissions", "result_fields"},
            f"tool_use.tools[{index}]",
        )
        result_fields = item.get("result_fields")
        tools.append(ToolSpec(
            name=str(item.get("name", "")),
            description=str(item.get("description", "")),
            predicates=_tuple_of_strings(item.get("predicates"), f"tool_use.tools[{index}].predicates"),
            required_permissions=_tuple_of_strings(
                item.get("required_permissions"), f"tool_use.tools[{index}].required_permissions"
            ),
            result_fields=(
                _tuple_of_strings(result_fields, f"tool_use.tools[{index}].result_fields")
                if result_fields is not None
                else ToolSpec("x", "x", ("x",)).result_fields
            ),
        ))

    probes_raw = payload.get("probes", [])
    if not isinstance(probes_raw, list):
        raise ValueError("recipe.tool_use.probes must be a list")
    probes: list[ToolProbeSpec] = []
    probe_allowed = {
        "id", "anchor_document_id", "subject", "predicates", "question", "language", "as_of",
        "allowed_tools", "granted_permissions", "attempts",
    }
    attempt_allowed = {"tool", "predicate", "attempt", "status", "result", "error_code"}
    for index, item in enumerate(probes_raw):
        if not isinstance(item, Mapping):
            raise ValueError(f"recipe.tool_use.probes[{index}] must be a mapping")
        _reject_unknown(item, probe_allowed, f"tool_use.probes[{index}]")
        attempts_raw = item.get("attempts", [])
        if not isinstance(attempts_raw, list):
            raise ValueError(f"recipe.tool_use.probes[{index}].attempts must be a list")
        attempts: list[ToolAttemptSpec] = []
        for attempt_index, attempt in enumerate(attempts_raw):
            if not isinstance(attempt, Mapping):
                raise ValueError(
                    f"recipe.tool_use.probes[{index}].attempts[{attempt_index}] must be a mapping"
                )
            _reject_unknown(
                attempt, attempt_allowed,
                f"tool_use.probes[{index}].attempts[{attempt_index}]",
            )
            result = attempt.get("result", {})
            if not isinstance(result, Mapping):
                raise ValueError(
                    f"recipe.tool_use.probes[{index}].attempts[{attempt_index}].result must be a mapping"
                )
            attempts.append(ToolAttemptSpec(
                tool=str(attempt.get("tool", "")),
                predicate=str(attempt.get("predicate", "")),
                attempt=int(attempt.get("attempt", attempt_index + 1)),
                status=str(attempt.get("status", "")),
                result=dict(result),
                error_code=(str(attempt["error_code"]) if attempt.get("error_code") is not None else None),
            ))
        probes.append(ToolProbeSpec(
            id=str(item.get("id", "")),
            anchor_document_id=str(item.get("anchor_document_id", "")),
            subject=str(item.get("subject", "")),
            predicates=_tuple_of_strings(item.get("predicates"), f"tool_use.probes[{index}].predicates"),
            question=str(item.get("question", "")),
            language=str(item.get("language", "und")),
            as_of=(str(item["as_of"]) if item.get("as_of") is not None else None),
            allowed_tools=_tuple_of_strings(
                item.get("allowed_tools"), f"tool_use.probes[{index}].allowed_tools"
            ),
            granted_permissions=_tuple_of_strings(
                item.get("granted_permissions"), f"tool_use.probes[{index}].granted_permissions"
            ),
            attempts=tuple(attempts),
        ))
    return ToolUseSpec(
        enabled=_boolean(payload.get("enabled"), "tool_use.enabled", False),
        retry_limit=int(payload.get("retry_limit", 1)),
        tools=tuple(tools),
        probes=tuple(probes),
    )


def recipe_from_mapping(payload: Mapping[str, Any]) -> Recipe:
    allowed_root = {
        "name",
        "version",
        "task",
        "input",
        "chunking",
        "generation",
        "language",
        "personas",
        "cognitive",
        "tool_use",
        "validation",
        "split",
        "governance",
        "output",
        "metadata",
    }
    _reject_unknown(payload, allowed_root, "root")

    input_payload = _mapping(payload.get("input"), "input")
    _reject_unknown(
        input_payload,
        {
            "source",
            "latest_only",
            "document_ids",
            "languages",
            "media_types",
            "source_kinds",
            "metadata",
        },
        "input",
    )
    metadata_filter = input_payload.get("metadata", {})
    if not isinstance(metadata_filter, Mapping):
        raise ValueError("recipe.input.metadata must be a mapping")

    chunking_payload = _mapping(payload.get("chunking"), "chunking")
    _reject_unknown(
        chunking_payload,
        {"max_chars", "overlap_chars", "min_chars", "algorithm"},
        "chunking",
    )

    generation_payload = _mapping(payload.get("generation"), "generation")
    _reject_unknown(
        generation_payload,
        {
            "strategy",
            "samples_per_chunk",
            "system_prompt",
            "question_template",
            "summary_template",
            "instruction_template",
            "summary_sentences",
        },
        "generation",
    )

    language_payload = _mapping(payload.get("language"), "language")
    _reject_unknown(language_payload, {"mode", "prompt_mode", "require_known"}, "language")

    validation_payload = _mapping(payload.get("validation"), "validation")
    _reject_unknown(
        validation_payload,
        {
            "min_user_chars",
            "min_assistant_chars",
            "max_user_chars",
            "max_assistant_chars",
            "require_grounding",
        },
        "validation",
    )

    split_payload = _mapping(payload.get("split"), "split")
    _reject_unknown(
        split_payload,
        {"enabled", "strategy", "train_ratio", "validation_ratio", "test_ratio", "seed"},
        "split",
    )

    governance_payload = _mapping(payload.get("governance"), "governance")
    _reject_unknown(
        governance_payload,
        {"manual_review", "require_commercial_allowed"},
        "governance",
    )

    output_payload = _mapping(payload.get("output"), "output")
    _reject_unknown(output_payload, {"format"}, "output")

    metadata = payload.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise ValueError("recipe.metadata must be a mapping")

    recipe = Recipe(
        name=str(payload.get("name", "")).strip(),
        version=str(payload.get("version", "1.0.0")).strip(),
        task=str(payload.get("task", "")).strip(),
        input=InputSpec(
            source=str(input_payload.get("source", "knowledge_vault")),
            latest_only=_boolean(input_payload.get("latest_only"), "input.latest_only", True),
            document_ids=_tuple_of_strings(input_payload.get("document_ids"), "input.document_ids"),
            languages=_tuple_of_strings(input_payload.get("languages"), "input.languages"),
            media_types=_tuple_of_strings(input_payload.get("media_types"), "input.media_types"),
            source_kinds=_tuple_of_strings(input_payload.get("source_kinds"), "input.source_kinds"),
            metadata=dict(metadata_filter),
        ),
        chunking=ChunkingSpec(
            max_chars=int(chunking_payload.get("max_chars", 1400)),
            overlap_chars=int(chunking_payload.get("overlap_chars", 120)),
            min_chars=int(chunking_payload.get("min_chars", 80)),
            algorithm=str(chunking_payload.get("algorithm", "paragraph-v1")),
        ),
        generation=GenerationSpec(
            strategy=str(generation_payload.get("strategy", "extractive_template")),
            samples_per_chunk=int(generation_payload.get("samples_per_chunk", 1)),
            system_prompt=str(generation_payload.get("system_prompt", "")),
            question_template=str(
                generation_payload.get("question_template", GenerationSpec().question_template)
            ),
            summary_template=str(
                generation_payload.get("summary_template", GenerationSpec().summary_template)
            ),
            instruction_template=str(
                generation_payload.get("instruction_template", GenerationSpec().instruction_template)
            ),
            summary_sentences=int(generation_payload.get("summary_sentences", 2)),
        ),
        language=LanguageSpec(
            mode=str(language_payload.get("mode", "source")),
            prompt_mode=str(language_payload.get("prompt_mode", "recipe")),
            require_known=_boolean(
                language_payload.get("require_known"), "language.require_known", False
            ),
        ),
        personas=_persona_specs(payload.get("personas")),
        cognitive=_cognitive_spec(payload.get("cognitive")),
        tool_use=_tool_use_spec(payload.get("tool_use")),
        validation=ValidationSpec(
            min_user_chars=int(validation_payload.get("min_user_chars", 8)),
            min_assistant_chars=int(validation_payload.get("min_assistant_chars", 12)),
            max_user_chars=int(validation_payload.get("max_user_chars", 12000)),
            max_assistant_chars=int(validation_payload.get("max_assistant_chars", 12000)),
            require_grounding=_boolean(
                validation_payload.get("require_grounding"),
                "validation.require_grounding",
                True,
            ),
        ),
        split=SplitSpec(
            enabled=_boolean(split_payload.get("enabled"), "split.enabled", False),
            strategy=str(split_payload.get("strategy", "lineage-group-hash-v1")),
            train_ratio=float(split_payload.get("train_ratio", 0.9)),
            validation_ratio=float(split_payload.get("validation_ratio", 0.05)),
            test_ratio=float(split_payload.get("test_ratio", 0.05)),
            seed=str(split_payload.get("seed", "chimera-dataset-split-v1")),
        ),
        governance=GovernanceSpec(
            manual_review=str(governance_payload.get("manual_review", "preserve")),
            require_commercial_allowed=_boolean(
                governance_payload.get("require_commercial_allowed"),
                "governance.require_commercial_allowed",
                False,
            ),
        ),
        output=OutputSpec(format=str(output_payload.get("format", "generic_messages"))),
        metadata=dict(metadata),
    )
    recipe.validate()
    return recipe


def load_recipe(path: Path) -> Recipe:
    if not path.is_file():
        raise ValueError(f"Recipe file does not exist: {path}")
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8")
    if suffix == ".json":
        payload = json.loads(text)
    elif suffix in {".yaml", ".yml"}:
        payload = yaml.safe_load(text)
    else:
        raise ValueError("Recipe must use .yaml, .yml, or .json")
    if not isinstance(payload, Mapping):
        raise ValueError("Recipe root must be a mapping")
    return recipe_from_mapping(payload)


def canonical_recipe(recipe: Recipe) -> dict[str, Any]:
    payload = asdict(recipe)
    tool_use = payload.get("tool_use")
    if isinstance(tool_use, dict) and tool_use.get("enabled"):
        allowed_fields = {
            str(tool.get("name")): set(str(item) for item in tool.get("result_fields", []))
            for tool in tool_use.get("tools", [])
            if isinstance(tool, dict)
        }
        for probe in tool_use.get("probes", []):
            if not isinstance(probe, dict):
                continue
            for attempt in probe.get("attempts", []):
                if not isinstance(attempt, dict):
                    continue
                result = attempt.get("result")
                tool_name = str(attempt.get("tool") or "")
                if isinstance(result, dict):
                    allowed = allowed_fields.get(tool_name, set())
                    attempt["result"] = {
                        key: value for key, value in result.items() if key in allowed
                    }
    return payload


def recipe_fingerprint(recipe: Recipe) -> str:
    payload = json.dumps(canonical_recipe(recipe), sort_keys=True, separators=(",", ":"))
    return sha256_text(payload)
