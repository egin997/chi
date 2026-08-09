from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from string import Formatter

from chimera.core.language import normalize_language

SUPPORTED_TASKS = {"question_answering", "summarization", "instruction_sft", "cognitive_sft", "tool_sft"}
SUPPORTED_FORMATS = {"generic_messages", "sharegpt", "chatml"}
SUPPORTED_SPLIT_STRATEGIES = {"lineage-group-hash-v1"}
SUPPORTED_LANGUAGE_MODES = {"source"}
SUPPORTED_PROMPT_MODES = {"recipe", "localized_defaults"}
_PERSONA_LOCALIZATION_FIELDS = {
    "system_prompt",
    "user_prefix",
    "user_suffix",
    "assistant_prefix",
    "assistant_suffix",
}

_SENSITIVE_TOOL_FIELD_MARKERS = (
    "password", "passwd", "secret", "token", "api_key", "apikey", "authorization",
    "cookie", "session", "credential", "private_key",
)


@dataclass(frozen=True, slots=True)
class InputSpec:
    source: str = "knowledge_vault"
    latest_only: bool = True
    document_ids: tuple[str, ...] = ()
    languages: tuple[str, ...] = ()
    media_types: tuple[str, ...] = ()
    source_kinds: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ChunkingSpec:
    max_chars: int = 1400
    overlap_chars: int = 120
    min_chars: int = 80
    algorithm: str = "paragraph-v1"


@dataclass(frozen=True, slots=True)
class GenerationSpec:
    strategy: str = "extractive_template"
    samples_per_chunk: int = 1
    system_prompt: str = ""
    question_template: str = (
        "Berdasarkan konteks berikut, sebutkan informasi eksplisit ke-{index}.\n\n"
        "Konteks:\n{chunk}"
    )
    summary_template: str = "Ringkas konteks berikut secara akurat.\n\nKonteks:\n{chunk}"
    instruction_template: str = "Jelaskan bagian ke-{index} dari topik berikut secara akurat: {title}"
    summary_sentences: int = 2


@dataclass(frozen=True, slots=True)
class LanguageSpec:
    """Language behavior for Dataset Factory compilation.

    Phase 3 intentionally supports source-language compilation only. Translation is a
    separate model-backed capability and must not be implied by this contract.
    """

    mode: str = "source"
    prompt_mode: str = "recipe"
    require_known: bool = False


@dataclass(frozen=True, slots=True)
class PersonaSpec:
    """A style-only persona contract.

    Persona may change system/user framing and a deterministic non-factual envelope
    around the assistant's grounded content. The factual core itself is generated once
    and fingerprinted independently from persona surface realization.
    """

    id: str
    system_prompt: str
    user_prefix: str = ""
    user_suffix: str = ""
    assistant_prefix: str = ""
    assistant_suffix: str = ""
    tags: tuple[str, ...] = ()
    localizations: dict[str, dict[str, str]] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.id.strip():
            raise ValueError("persona.id must not be empty")
        if not self.system_prompt.strip():
            raise ValueError(
                f"persona {self.id!r} must define a non-empty system_prompt so persona variants "
                "cannot create conflicting outputs for an indistinguishable prompt"
            )
        if not all(isinstance(tag, str) and tag.strip() for tag in self.tags):
            raise ValueError(f"persona {self.id!r} tags must be non-empty strings")
        normalized_keys: set[str] = set()
        for raw_language, values in self.localizations.items():
            if raw_language != "*":
                language = normalize_language(raw_language)
                if language == "und":
                    raise ValueError(
                        f"persona {self.id!r} has invalid localization language {raw_language!r}"
                    )
                if language in normalized_keys:
                    raise ValueError(
                        f"persona {self.id!r} has duplicate canonical localization language {language!r}"
                    )
                normalized_keys.add(language)
            if not isinstance(values, dict):
                raise ValueError(
                    f"persona {self.id!r} localization {raw_language!r} must be a mapping"
                )
            unknown = sorted(set(values) - _PERSONA_LOCALIZATION_FIELDS)
            if unknown:
                raise ValueError(
                    f"persona {self.id!r} localization {raw_language!r} has unsupported fields: "
                    + ", ".join(unknown)
                )
            if not all(isinstance(value, str) for value in values.values()):
                raise ValueError(
                    f"persona {self.id!r} localization values must all be strings"
                )




@dataclass(frozen=True, slots=True)
class CognitiveProbeSpec:
    """Bounded epistemic probe evaluated against a Knowledge Library snapshot.

    ``anchor_document_id`` exists for dataset lineage/foreign-key anchoring only. The
    epistemic decision is computed from the immutable snapshot as a whole, so the
    anchor cannot make unknown knowledge appear known.
    """

    id: str
    anchor_document_id: str
    subject: str
    predicates: tuple[str, ...]
    question: str
    language: str = "und"
    as_of: str | None = None

    def validate(self) -> None:
        if not self.id.strip():
            raise ValueError("cognitive probe id must not be empty")
        if not self.anchor_document_id.strip():
            raise ValueError(f"cognitive probe {self.id!r} anchor_document_id must not be empty")
        if not self.subject.strip():
            raise ValueError(f"cognitive probe {self.id!r} subject must not be empty")
        if not self.predicates or not all(item.strip() for item in self.predicates):
            raise ValueError(f"cognitive probe {self.id!r} predicates must be non-empty strings")
        if len(set(self.predicates)) != len(self.predicates):
            raise ValueError(f"cognitive probe {self.id!r} predicates must be unique")
        if not self.question.strip():
            raise ValueError(f"cognitive probe {self.id!r} question must not be empty")
        normalized = normalize_language(self.language)
        if normalized == "und" and self.language.strip().lower() != "und":
            raise ValueError(f"cognitive probe {self.id!r} has invalid language {self.language!r}")
        if self.as_of is not None:
            from datetime import datetime
            text = self.as_of.strip()
            try:
                parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
            except ValueError as exc:
                raise ValueError(f"cognitive probe {self.id!r} as_of must be ISO-8601") from exc
            if parsed.tzinfo is None or parsed.utcoffset() is None:
                raise ValueError(f"cognitive probe {self.id!r} as_of must include timezone offset")


@dataclass(frozen=True, slots=True)
class CognitiveSpec:
    enabled: bool = False
    probes: tuple[CognitiveProbeSpec, ...] = ()

    def validate(self) -> None:
        ids: set[str] = set()
        for probe in self.probes:
            probe.validate()
            if probe.id in ids:
                raise ValueError(f"Duplicate cognitive probe id: {probe.id}")
            ids.add(probe.id)




@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Deterministic tool capability contract used by tool-use dataset compilation."""

    name: str
    description: str
    predicates: tuple[str, ...]
    required_permissions: tuple[str, ...] = ()
    result_fields: tuple[str, ...] = ("subject", "predicate", "value", "evidence_id")

    def validate(self) -> None:
        if not self.name.strip():
            raise ValueError("tool.name must not be empty")
        if not self.description.strip():
            raise ValueError(f"tool {self.name!r} description must not be empty")
        if not self.predicates or not all(item.strip() for item in self.predicates):
            raise ValueError(f"tool {self.name!r} predicates must be non-empty strings")
        if len(set(self.predicates)) != len(self.predicates):
            raise ValueError(f"tool {self.name!r} predicates must be unique")
        if not all(item.strip() for item in self.required_permissions):
            raise ValueError(f"tool {self.name!r} required_permissions must be non-empty strings")
        required_result = {"subject", "predicate", "value", "evidence_id"}
        if not required_result.issubset(set(self.result_fields)):
            raise ValueError(
                f"tool {self.name!r} result_fields must include subject, predicate, value, evidence_id"
            )
        if len(set(self.result_fields)) != len(self.result_fields):
            raise ValueError(f"tool {self.name!r} result_fields must be unique")
        sensitive = sorted(
            field_name for field_name in self.result_fields
            if any(marker in field_name.lower() for marker in _SENSITIVE_TOOL_FIELD_MARKERS)
        )
        if sensitive:
            raise ValueError(
                f"tool {self.name!r} result_fields may not persist sensitive fields: "
                + ", ".join(sensitive)
            )


@dataclass(frozen=True, slots=True)
class ToolAttemptSpec:
    tool: str
    predicate: str
    attempt: int
    status: str
    result: dict[str, Any] = field(default_factory=dict)
    error_code: str | None = None

    def validate(self) -> None:
        if not self.tool.strip() or not self.predicate.strip():
            raise ValueError("tool attempt tool/predicate must not be empty")
        if self.attempt < 1:
            raise ValueError("tool attempt ordinal must be >= 1")
        if self.status not in {"success", "timeout", "error", "malformed", "permission_denied"}:
            raise ValueError(f"unsupported tool attempt status: {self.status!r}")
        if not isinstance(self.result, dict):
            raise ValueError("tool attempt result must be a mapping")
        if self.error_code is not None:
            code = self.error_code.strip()
            if not code or len(code) > 80 or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.:-" for ch in code):
                raise ValueError("tool attempt error_code must be a compact non-sensitive code")


@dataclass(frozen=True, slots=True)
class ToolProbeSpec:
    id: str
    anchor_document_id: str
    subject: str
    predicates: tuple[str, ...]
    question: str
    language: str = "und"
    as_of: str | None = None
    allowed_tools: tuple[str, ...] = ()
    granted_permissions: tuple[str, ...] = ()
    attempts: tuple[ToolAttemptSpec, ...] = ()

    def as_cognitive_probe(self) -> CognitiveProbeSpec:
        return CognitiveProbeSpec(
            id=self.id,
            anchor_document_id=self.anchor_document_id,
            subject=self.subject,
            predicates=self.predicates,
            question=self.question,
            language=self.language,
            as_of=self.as_of,
        )

    def validate(self) -> None:
        self.as_cognitive_probe().validate()
        if not all(item.strip() for item in self.allowed_tools):
            raise ValueError(f"tool probe {self.id!r} allowed_tools must be non-empty strings")
        if not all(item.strip() for item in self.granted_permissions):
            raise ValueError(f"tool probe {self.id!r} granted_permissions must be non-empty strings")
        seen: set[tuple[str, str, int]] = set()
        for attempt in self.attempts:
            attempt.validate()
            key = (attempt.tool, attempt.predicate, attempt.attempt)
            if key in seen:
                raise ValueError(f"tool probe {self.id!r} has duplicate attempt {key!r}")
            seen.add(key)


@dataclass(frozen=True, slots=True)
class ToolUseSpec:
    enabled: bool = False
    retry_limit: int = 1
    tools: tuple[ToolSpec, ...] = ()
    probes: tuple[ToolProbeSpec, ...] = ()

    def validate(self) -> None:
        if self.retry_limit < 0 or self.retry_limit > 5:
            raise ValueError("tool_use.retry_limit must be between 0 and 5")
        tool_names: set[str] = set()
        for tool in self.tools:
            tool.validate()
            if tool.name in tool_names:
                raise ValueError(f"Duplicate tool name: {tool.name}")
            tool_names.add(tool.name)
        probe_ids: set[str] = set()
        for probe in self.probes:
            probe.validate()
            if probe.id in probe_ids:
                raise ValueError(f"Duplicate tool probe id: {probe.id}")
            probe_ids.add(probe.id)
            unknown_tools = sorted(set(probe.allowed_tools) - tool_names)
            if unknown_tools:
                raise ValueError(
                    f"tool probe {probe.id!r} references unknown tools: " + ", ".join(unknown_tools)
                )
            unknown_attempt_tools = sorted({attempt.tool for attempt in probe.attempts} - tool_names)
            if unknown_attempt_tools:
                raise ValueError(
                    f"tool probe {probe.id!r} has attempts for unknown tools: "
                    + ", ".join(unknown_attempt_tools)
                )
            allowed = set(probe.allowed_tools) if probe.allowed_tools else tool_names
            disallowed_attempt_tools = sorted({attempt.tool for attempt in probe.attempts} - allowed)
            if disallowed_attempt_tools:
                raise ValueError(
                    f"tool probe {probe.id!r} has attempts for tools outside allowed_tools: "
                    + ", ".join(disallowed_attempt_tools)
                )
            bad_predicates = sorted({attempt.predicate for attempt in probe.attempts} - set(probe.predicates))
            if bad_predicates:
                raise ValueError(
                    f"tool probe {probe.id!r} has attempts for unrequested predicates: "
                    + ", ".join(bad_predicates)
                )
            tool_map = {tool.name: tool for tool in self.tools}
            unsupported = sorted({
                f"{attempt.tool}:{attempt.predicate}"
                for attempt in probe.attempts
                if attempt.predicate not in tool_map[attempt.tool].predicates
            })
            if unsupported:
                raise ValueError(
                    f"tool probe {probe.id!r} has attempts outside tool capabilities: "
                    + ", ".join(unsupported)
                )
            by_target: dict[tuple[str, str], list[int]] = {}
            for attempt in probe.attempts:
                by_target.setdefault((attempt.tool, attempt.predicate), []).append(attempt.attempt)
            for target, ordinals in by_target.items():
                expected = list(range(1, len(ordinals) + 1))
                if sorted(ordinals) != expected:
                    raise ValueError(
                        f"tool probe {probe.id!r} attempts for {target[0]}:{target[1]} must be contiguous from 1"
                    )


@dataclass(frozen=True, slots=True)
class ValidationSpec:
    min_user_chars: int = 8
    min_assistant_chars: int = 12
    max_user_chars: int = 12000
    max_assistant_chars: int = 12000
    require_grounding: bool = True


@dataclass(frozen=True, slots=True)
class SplitSpec:
    enabled: bool = False
    strategy: str = "lineage-group-hash-v1"
    train_ratio: float = 0.9
    validation_ratio: float = 0.05
    test_ratio: float = 0.05
    seed: str = "chimera-dataset-split-v1"


@dataclass(frozen=True, slots=True)
class GovernanceSpec:
    manual_review: str = "preserve"
    require_commercial_allowed: bool = False


@dataclass(frozen=True, slots=True)
class OutputSpec:
    format: str = "generic_messages"


@dataclass(frozen=True, slots=True)
class Recipe:
    name: str
    version: str
    task: str
    input: InputSpec = field(default_factory=InputSpec)
    chunking: ChunkingSpec = field(default_factory=ChunkingSpec)
    generation: GenerationSpec = field(default_factory=GenerationSpec)
    language: LanguageSpec = field(default_factory=LanguageSpec)
    personas: tuple[PersonaSpec, ...] = ()
    cognitive: CognitiveSpec = field(default_factory=CognitiveSpec)
    tool_use: ToolUseSpec = field(default_factory=ToolUseSpec)
    validation: ValidationSpec = field(default_factory=ValidationSpec)
    split: SplitSpec = field(default_factory=SplitSpec)
    governance: GovernanceSpec = field(default_factory=GovernanceSpec)
    output: OutputSpec = field(default_factory=OutputSpec)
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.name.strip():
            raise ValueError("recipe.name must not be empty")
        if not self.version.strip():
            raise ValueError("recipe.version must not be empty")
        if self.task not in SUPPORTED_TASKS:
            raise ValueError(
                f"Unsupported task {self.task!r}; expected one of {sorted(SUPPORTED_TASKS)}"
            )
        if self.input.source != "knowledge_vault":
            raise ValueError("Phase 3 only supports input.source=knowledge_vault")
        for language in self.input.languages:
            normalized = normalize_language(language)
            if normalized == "und" and language.strip().lower() != "und":
                raise ValueError(f"Invalid recipe.input.languages tag: {language!r}")
        if self.chunking.algorithm != "paragraph-v1":
            raise ValueError("Phase 3 only supports chunking.algorithm=paragraph-v1")
        if self.chunking.max_chars < 200:
            raise ValueError("chunking.max_chars must be at least 200")
        if self.chunking.min_chars < 1:
            raise ValueError("chunking.min_chars must be greater than zero")
        if self.chunking.min_chars > self.chunking.max_chars:
            raise ValueError("chunking.min_chars cannot exceed chunking.max_chars")
        if self.chunking.overlap_chars < 0:
            raise ValueError("chunking.overlap_chars cannot be negative")
        if self.chunking.overlap_chars >= self.chunking.max_chars:
            raise ValueError("chunking.overlap_chars must be smaller than max_chars")
        if self.task == "cognitive_sft":
            if self.generation.strategy != "epistemic_policy_v1":
                raise ValueError(
                    "cognitive_sft requires generation.strategy=epistemic_policy_v1"
                )
        elif self.task == "tool_sft":
            if self.generation.strategy != "tool_policy_v1":
                raise ValueError("tool_sft requires generation.strategy=tool_policy_v1")
        elif self.generation.strategy != "extractive_template":
            raise ValueError(
                "Non-cognitive/tool Phase 3 tasks require generation.strategy=extractive_template"
            )
        if self.generation.samples_per_chunk < 1:
            raise ValueError("generation.samples_per_chunk must be at least one")
        if self.generation.samples_per_chunk > 20:
            raise ValueError("generation.samples_per_chunk cannot exceed 20")
        if self.generation.summary_sentences < 1:
            raise ValueError("generation.summary_sentences must be at least one")
        templates = {
            "question_template": (
                self.generation.question_template,
                {"chunk", "title", "index", "document_id", "chunk_id"},
            ),
            "summary_template": (
                self.generation.summary_template,
                {"chunk", "title", "index", "document_id", "chunk_id"},
            ),
            "instruction_template": (
                self.generation.instruction_template,
                {"chunk", "title", "index", "document_id", "chunk_id"},
            ),
        }
        for field_name, (template, allowed) in templates.items():
            fields = {
                field_name_value
                for _, field_name_value, _, _ in Formatter().parse(template)
                if field_name_value
            }
            unknown = sorted(fields - allowed)
            if unknown:
                raise ValueError(
                    f"generation.{field_name} contains unsupported placeholders: {', '.join(unknown)}"
                )
        question_fields = {
            field_name_value
            for _, field_name_value, _, _ in Formatter().parse(
                self.generation.question_template
            )
            if field_name_value
        }
        if (
            self.task == "question_answering"
            and self.generation.samples_per_chunk > 1
            and "index" not in question_fields
        ):
            raise ValueError(
                "generation.question_template must include {index} when samples_per_chunk > 1 "
                "to prevent identical prompts with conflicting answers"
            )
        if self.task != "question_answering" and self.generation.samples_per_chunk != 1:
            raise ValueError(
                "generation.samples_per_chunk is only configurable for question_answering in Phase 3"
            )
        if self.language.mode not in SUPPORTED_LANGUAGE_MODES:
            raise ValueError(
                f"Unsupported language.mode {self.language.mode!r}; expected one of "
                f"{sorted(SUPPORTED_LANGUAGE_MODES)}"
            )
        if self.language.prompt_mode not in SUPPORTED_PROMPT_MODES:
            raise ValueError(
                f"Unsupported language.prompt_mode {self.language.prompt_mode!r}; expected one of "
                f"{sorted(SUPPORTED_PROMPT_MODES)}"
            )
        self.cognitive.validate()
        self.tool_use.validate()
        if self.task == "cognitive_sft":
            if not self.cognitive.enabled:
                raise ValueError("cognitive_sft requires cognitive.enabled=true")
            if not self.cognitive.probes:
                raise ValueError("cognitive_sft requires at least one cognitive probe")
        elif self.cognitive.enabled or self.cognitive.probes:
            raise ValueError("recipe.cognitive is only supported for task=cognitive_sft")
        if self.task == "tool_sft":
            if not self.tool_use.enabled:
                raise ValueError("tool_sft requires tool_use.enabled=true")
            if not self.tool_use.tools:
                raise ValueError("tool_sft requires at least one tool schema")
            if not self.tool_use.probes:
                raise ValueError("tool_sft requires at least one tool probe")
            if self.output.format != "generic_messages":
                raise ValueError("tool_sft currently requires output.format=generic_messages")
        elif self.tool_use.enabled or self.tool_use.tools or self.tool_use.probes:
            raise ValueError("recipe.tool_use is only supported for task=tool_sft")
        persona_ids: set[str] = set()
        persona_system_prompts: set[str] = set()
        for persona in self.personas:
            persona.validate()
            persona_id = persona.id.strip()
            if persona_id in persona_ids:
                raise ValueError(f"Duplicate persona id: {persona_id}")
            persona_ids.add(persona_id)
            system_key = persona.system_prompt.strip()
            if system_key in persona_system_prompts:
                raise ValueError(
                    "Persona system prompts must be distinct so persona variants remain distinguishable"
                )
            persona_system_prompts.add(system_key)
        if self.output.format not in SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported output format {self.output.format!r}; expected one of {sorted(SUPPORTED_FORMATS)}"
            )
        if self.split.strategy not in SUPPORTED_SPLIT_STRATEGIES:
            raise ValueError(
                f"Unsupported split strategy {self.split.strategy!r}; expected one of {sorted(SUPPORTED_SPLIT_STRATEGIES)}"
            )
        ratios = (self.split.train_ratio, self.split.validation_ratio, self.split.test_ratio)
        if any(value < 0 or value > 1 for value in ratios):
            raise ValueError("split ratios must each be between zero and one")
        if abs(sum(ratios) - 1.0) > 1e-9:
            raise ValueError("split ratios must sum to 1.0")
        if self.split.enabled and self.split.train_ratio <= 0:
            raise ValueError("split.train_ratio must be greater than zero when splitting is enabled")
        if not self.split.seed.strip():
            raise ValueError("split.seed must not be empty")
        if self.governance.manual_review not in {"preserve", "exclude"}:
            raise ValueError("governance.manual_review must be preserve or exclude")
        for key in (
            "min_user_chars",
            "min_assistant_chars",
            "max_user_chars",
            "max_assistant_chars",
        ):
            if getattr(self.validation, key) < 1:
                raise ValueError(f"validation.{key} must be greater than zero")
        if self.validation.min_user_chars > self.validation.max_user_chars:
            raise ValueError("validation user minimum cannot exceed maximum")
        if self.validation.min_assistant_chars > self.validation.max_assistant_chars:
            raise ValueError("validation assistant minimum cannot exceed maximum")
