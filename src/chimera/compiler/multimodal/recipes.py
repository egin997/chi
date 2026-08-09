from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml

from chimera.compiler.recipes.loader import _boolean, _mapping, _reject_unknown, _tuple_of_strings
from chimera.compiler.recipes.models import ChunkingSpec, InputSpec
from chimera.vault.deduplication import sha256_text



def _string(value: Any, field_name: str, default: str | None = None) -> str:
    if value is None:
        if default is None:
            raise ValueError(f"recipe.{field_name} is required")
        return default
    if not isinstance(value, str):
        raise ValueError(f"recipe.{field_name} must be a string")
    return value


def _optional_string(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    return _string(value, field_name)


def _integer(value: Any, field_name: str, default: int | None = None) -> int:
    if value is None:
        if default is None:
            raise ValueError(f"recipe.{field_name} is required")
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"recipe.{field_name} must be an integer")
    return value

TTS_FORMATS = {"chimera_tts_jsonl_v1"}
VISION_FORMATS = {"chimera_multimodal_jsonl_v1"}
VIDEO_FORMATS = {"chimera_video_jsonl_v1"}
VISION_TASKS = {
    "image_captioning",
    "visual_question_answering",
    "image_text_matching",
    "region_description",
    "document_understanding",
}
VIDEO_TASKS = {
    "frame_captioning",
    "temporal_question_answering",
    "action_event_description",
    "timestamped_transcript",
}


@dataclass(frozen=True, slots=True)
class LicensePolicy:
    require_known: bool = False
    allowed: tuple[str, ...] = ()
    denied: tuple[str, ...] = ()

    def validate(self) -> None:
        overlap = set(self.allowed).intersection(self.denied)
        if overlap:
            raise ValueError(
                f"license_policy.allowed and denied overlap: {', '.join(sorted(overlap))}"
            )


@dataclass(frozen=True, slots=True)
class TTSGenerationSpec:
    engine: str = "sidecar"
    manifest: str | None = None
    executable: str = "piper"
    model: str | None = None
    voice_id: str | None = None
    speaker_id: int | None = None
    max_samples: int | None = None
    output_license: dict[str, Any] = field(default_factory=dict)
    options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TTSValidationSpec:
    min_duration_ms: int = 100
    max_duration_ms: int = 120000
    min_sample_rate_hz: int = 8000
    max_sample_rate_hz: int = 192000
    max_text_chars: int = 2000
    allowed_channels: tuple[int, ...] = (1, 2)


@dataclass(frozen=True, slots=True)
class TTSOutputSpec:
    format: str = "chimera_tts_jsonl_v1"


@dataclass(frozen=True, slots=True)
class TTSRecipe:
    name: str
    version: str
    task: str = "text_to_speech"
    input: InputSpec = field(default_factory=InputSpec)
    chunking: ChunkingSpec = field(default_factory=ChunkingSpec)
    generation: TTSGenerationSpec = field(default_factory=TTSGenerationSpec)
    validation: TTSValidationSpec = field(default_factory=TTSValidationSpec)
    license_policy: LicensePolicy = field(default_factory=LicensePolicy)
    output: TTSOutputSpec = field(default_factory=TTSOutputSpec)
    metadata: dict[str, Any] = field(default_factory=dict)
    base_dir: Path = field(default=Path("."), compare=False, repr=False)

    def validate(self) -> None:
        if not self.name.strip() or not self.version.strip():
            raise ValueError("recipe.name and recipe.version must not be empty")
        if self.task != "text_to_speech":
            raise ValueError("TTS recipe.task must be text_to_speech")
        if self.input.source != "knowledge_vault":
            raise ValueError("TTS input.source must be knowledge_vault")
        if self.chunking.algorithm != "paragraph-v1":
            raise ValueError("TTS currently supports chunking.algorithm=paragraph-v1")
        if self.chunking.max_chars < 20:
            raise ValueError("chunking.max_chars must be at least 20")
        if self.chunking.min_chars < 1 or self.chunking.min_chars > self.chunking.max_chars:
            raise ValueError("chunking.min_chars is outside the valid range")
        if self.chunking.overlap_chars < 0 or self.chunking.overlap_chars >= self.chunking.max_chars:
            raise ValueError("chunking.overlap_chars must be non-negative and smaller than max_chars")
        if self.generation.engine not in {"sidecar", "piper"}:
            raise ValueError("generation.engine must be sidecar or piper")
        if self.generation.engine == "sidecar" and not self.generation.manifest:
            raise ValueError("generation.manifest is required for the sidecar engine")
        if self.generation.engine == "piper" and not self.generation.model:
            raise ValueError("generation.model is required for the piper engine")
        if self.generation.speaker_id is not None and self.generation.speaker_id < 0:
            raise ValueError("generation.speaker_id cannot be negative")
        if self.generation.max_samples is not None and self.generation.max_samples < 1:
            raise ValueError("generation.max_samples must be at least one")
        if not isinstance(self.generation.output_license, dict):
            raise ValueError("generation.output_license must be an object")
        if not isinstance(self.generation.options, dict):
            raise ValueError("generation.options must be an object")
        if self.validation.min_duration_ms < 1:
            raise ValueError("validation.min_duration_ms must be positive")
        if self.validation.max_duration_ms < self.validation.min_duration_ms:
            raise ValueError("validation duration minimum exceeds maximum")
        if self.validation.min_sample_rate_hz < 1:
            raise ValueError("validation.min_sample_rate_hz must be positive")
        if self.validation.max_sample_rate_hz < self.validation.min_sample_rate_hz:
            raise ValueError("validation sample-rate minimum exceeds maximum")
        if self.validation.max_text_chars < 1:
            raise ValueError("validation.max_text_chars must be positive")
        if not self.validation.allowed_channels or any(
            value < 1 for value in self.validation.allowed_channels
        ):
            raise ValueError("validation.allowed_channels must contain positive integers")
        self.license_policy.validate()
        if self.output.format not in TTS_FORMATS:
            raise ValueError(f"Unsupported TTS output format: {self.output.format}")


@dataclass(frozen=True, slots=True)
class VisionInputSpec:
    latest_only: bool = True
    document_ids: tuple[str, ...] = ()
    asset_ids: tuple[str, ...] = ()
    annotation_ids: tuple[str, ...] = ()
    languages: tuple[str, ...] = ()
    source_kinds: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class VisionValidationSpec:
    min_text_chars: int = 1
    max_text_chars: int = 12000
    require_image_integrity: bool = True


@dataclass(frozen=True, slots=True)
class VisionOutputSpec:
    format: str = "chimera_multimodal_jsonl_v1"


@dataclass(frozen=True, slots=True)
class VisionRecipe:
    name: str
    version: str
    task: str
    input: VisionInputSpec = field(default_factory=VisionInputSpec)
    validation: VisionValidationSpec = field(default_factory=VisionValidationSpec)
    license_policy: LicensePolicy = field(default_factory=LicensePolicy)
    output: VisionOutputSpec = field(default_factory=VisionOutputSpec)
    metadata: dict[str, Any] = field(default_factory=dict)
    base_dir: Path = field(default=Path("."), compare=False, repr=False)

    def validate(self) -> None:
        if not self.name.strip() or not self.version.strip():
            raise ValueError("recipe.name and recipe.version must not be empty")
        if self.task not in VISION_TASKS:
            raise ValueError(f"Unsupported vision task: {self.task}")
        if self.validation.min_text_chars < 1:
            raise ValueError("validation.min_text_chars must be positive")
        if self.validation.max_text_chars < self.validation.min_text_chars:
            raise ValueError("validation text minimum exceeds maximum")
        self.license_policy.validate()
        if self.output.format not in VISION_FORMATS:
            raise ValueError(f"Unsupported vision output format: {self.output.format}")


@dataclass(frozen=True, slots=True)
class VideoInputSpec:
    latest_only: bool = True
    document_ids: tuple[str, ...] = ()
    asset_ids: tuple[str, ...] = ()
    annotation_ids: tuple[str, ...] = ()
    languages: tuple[str, ...] = ()
    source_kinds: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class VideoValidationSpec:
    min_text_chars: int = 1
    max_text_chars: int = 12000
    max_frame_distance_ms: int = 1000
    require_video_integrity: bool = True
    require_frame_integrity: bool = True
    require_transcript_alignment: bool = False


@dataclass(frozen=True, slots=True)
class VideoOutputSpec:
    format: str = "chimera_video_jsonl_v1"


@dataclass(frozen=True, slots=True)
class VideoRecipe:
    name: str
    version: str
    task: str
    input: VideoInputSpec = field(default_factory=VideoInputSpec)
    validation: VideoValidationSpec = field(default_factory=VideoValidationSpec)
    license_policy: LicensePolicy = field(default_factory=LicensePolicy)
    output: VideoOutputSpec = field(default_factory=VideoOutputSpec)
    metadata: dict[str, Any] = field(default_factory=dict)
    base_dir: Path = field(default=Path("."), compare=False, repr=False)

    def validate(self) -> None:
        if not self.name.strip() or not self.version.strip():
            raise ValueError("recipe.name and recipe.version must not be empty")
        if self.task not in VIDEO_TASKS:
            raise ValueError(f"Unsupported video task: {self.task}")
        if self.validation.min_text_chars < 1:
            raise ValueError("validation.min_text_chars must be positive")
        if self.validation.max_text_chars < self.validation.min_text_chars:
            raise ValueError("validation text minimum exceeds maximum")
        if self.validation.max_frame_distance_ms < 0:
            raise ValueError("validation.max_frame_distance_ms cannot be negative")
        self.license_policy.validate()
        if self.output.format not in VIDEO_FORMATS:
            raise ValueError(f"Unsupported video output format: {self.output.format}")


def _load_mapping(path: Path) -> Mapping[str, Any]:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(f"Recipe not found: {path}") from None
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid recipe YAML {path}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ValueError("Recipe root must be a mapping")
    return raw


def _license_policy(payload: Any) -> LicensePolicy:
    section = _mapping(payload, "license_policy")
    _reject_unknown(section, {"require_known", "allowed", "denied"}, "license_policy")
    return LicensePolicy(
        require_known=_boolean(section.get("require_known"), "license_policy.require_known", False),
        allowed=_tuple_of_strings(section.get("allowed"), "license_policy.allowed"),
        denied=_tuple_of_strings(section.get("denied"), "license_policy.denied"),
    )


def _input_spec(payload: Any) -> InputSpec:
    section = _mapping(payload, "input")
    _reject_unknown(
        section,
        {"source", "latest_only", "document_ids", "languages", "media_types", "source_kinds", "metadata"},
        "input",
    )
    metadata = section.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise ValueError("recipe.input.metadata must be a mapping")
    return InputSpec(
        source=_string(section.get("source"), "input.source", "knowledge_vault"),
        latest_only=_boolean(section.get("latest_only"), "input.latest_only", True),
        document_ids=_tuple_of_strings(section.get("document_ids"), "document_ids"),
        languages=_tuple_of_strings(section.get("languages"), "languages"),
        media_types=_tuple_of_strings(section.get("media_types"), "media_types"),
        source_kinds=_tuple_of_strings(section.get("source_kinds"), "source_kinds"),
        metadata=dict(metadata),
    )


def _chunking(payload: Any) -> ChunkingSpec:
    section = _mapping(payload, "chunking")
    _reject_unknown(section, {"max_chars", "overlap_chars", "min_chars", "algorithm"}, "chunking")
    return ChunkingSpec(
        max_chars=_integer(section.get("max_chars"), "chunking.max_chars", 500),
        overlap_chars=_integer(section.get("overlap_chars"), "chunking.overlap_chars", 0),
        min_chars=_integer(section.get("min_chars"), "chunking.min_chars", 20),
        algorithm=_string(section.get("algorithm"), "chunking.algorithm", "paragraph-v1"),
    )


def load_tts_recipe(path: Path) -> TTSRecipe:
    payload = _load_mapping(path)
    _reject_unknown(
        payload,
        {"schema_version", "name", "version", "task", "input", "chunking", "generation", "validation", "license_policy", "output", "metadata"},
        "root",
    )
    if payload.get("schema_version", "chimera.recipe.tts.v1") != "chimera.recipe.tts.v1":
        raise ValueError("Unsupported TTS recipe schema_version")
    generation = _mapping(payload.get("generation"), "generation")
    _reject_unknown(
        generation,
        {"engine", "manifest", "executable", "model", "voice_id", "speaker_id", "max_samples", "output_license", "options"},
        "generation",
    )
    output_license = generation.get("output_license", {})
    options = generation.get("options", {})
    if not isinstance(output_license, Mapping) or not isinstance(options, Mapping):
        raise ValueError("generation.output_license and generation.options must be mappings")
    validation = _mapping(payload.get("validation"), "validation")
    _reject_unknown(
        validation,
        {"min_duration_ms", "max_duration_ms", "min_sample_rate_hz", "max_sample_rate_hz", "max_text_chars", "allowed_channels"},
        "validation",
    )
    allowed_channels_raw = validation.get("allowed_channels", [1, 2])
    if not isinstance(allowed_channels_raw, list) or not all(
        isinstance(item, int) and not isinstance(item, bool) for item in allowed_channels_raw
    ):
        raise ValueError("validation.allowed_channels must be a list of integers")
    output = _mapping(payload.get("output"), "output")
    _reject_unknown(output, {"format"}, "output")
    metadata = payload.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise ValueError("recipe.metadata must be a mapping")
    recipe = TTSRecipe(
        name=_string(payload.get("name"), "name", ""),
        version=_string(payload.get("version"), "version", ""),
        task=_string(payload.get("task"), "task", "text_to_speech"),
        input=_input_spec(payload.get("input")),
        chunking=_chunking(payload.get("chunking")),
        generation=TTSGenerationSpec(
            engine=_string(generation.get("engine"), "generation.engine", "sidecar"),
            manifest=_optional_string(generation.get("manifest"), "generation.manifest"),
            executable=_string(generation.get("executable"), "generation.executable", "piper"),
            model=_optional_string(generation.get("model"), "generation.model"),
            voice_id=_optional_string(generation.get("voice_id"), "generation.voice_id"),
            speaker_id=(
                _integer(generation.get("speaker_id"), "generation.speaker_id")
                if generation.get("speaker_id") is not None
                else None
            ),
            max_samples=(
                _integer(generation.get("max_samples"), "generation.max_samples")
                if generation.get("max_samples") is not None
                else None
            ),
            output_license=dict(output_license),
            options=dict(options),
        ),
        validation=TTSValidationSpec(
            min_duration_ms=_integer(validation.get("min_duration_ms"), "validation.min_duration_ms", 100),
            max_duration_ms=_integer(validation.get("max_duration_ms"), "validation.max_duration_ms", 120000),
            min_sample_rate_hz=_integer(validation.get("min_sample_rate_hz"), "validation.min_sample_rate_hz", 8000),
            max_sample_rate_hz=_integer(validation.get("max_sample_rate_hz"), "validation.max_sample_rate_hz", 192000),
            max_text_chars=_integer(validation.get("max_text_chars"), "validation.max_text_chars", 2000),
            allowed_channels=tuple(allowed_channels_raw),
        ),
        license_policy=_license_policy(payload.get("license_policy")),
        output=TTSOutputSpec(format=_string(output.get("format"), "output.format", "chimera_tts_jsonl_v1")),
        metadata=dict(metadata),
        base_dir=path.resolve().parent,
    )
    recipe.validate()
    return recipe


def load_vision_recipe(path: Path) -> VisionRecipe:
    payload = _load_mapping(path)
    _reject_unknown(
        payload,
        {"schema_version", "name", "version", "task", "input", "validation", "license_policy", "output", "metadata"},
        "root",
    )
    if payload.get("schema_version", "chimera.recipe.vision.v1") != "chimera.recipe.vision.v1":
        raise ValueError("Unsupported vision recipe schema_version")
    input_payload = _mapping(payload.get("input"), "input")
    _reject_unknown(
        input_payload,
        {"latest_only", "document_ids", "asset_ids", "annotation_ids", "languages", "source_kinds"},
        "input",
    )
    validation = _mapping(payload.get("validation"), "validation")
    _reject_unknown(validation, {"min_text_chars", "max_text_chars", "require_image_integrity"}, "validation")
    output = _mapping(payload.get("output"), "output")
    _reject_unknown(output, {"format"}, "output")
    metadata = payload.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise ValueError("recipe.metadata must be a mapping")
    recipe = VisionRecipe(
        name=_string(payload.get("name"), "name", ""),
        version=_string(payload.get("version"), "version", ""),
        task=_string(payload.get("task"), "task", ""),
        input=VisionInputSpec(
            latest_only=_boolean(input_payload.get("latest_only"), "input.latest_only", True),
            document_ids=_tuple_of_strings(input_payload.get("document_ids"), "document_ids"),
            asset_ids=_tuple_of_strings(input_payload.get("asset_ids"), "asset_ids"),
            annotation_ids=_tuple_of_strings(input_payload.get("annotation_ids"), "annotation_ids"),
            languages=_tuple_of_strings(input_payload.get("languages"), "languages"),
            source_kinds=_tuple_of_strings(input_payload.get("source_kinds"), "source_kinds"),
        ),
        validation=VisionValidationSpec(
            min_text_chars=_integer(validation.get("min_text_chars"), "validation.min_text_chars", 1),
            max_text_chars=_integer(validation.get("max_text_chars"), "validation.max_text_chars", 12000),
            require_image_integrity=_boolean(validation.get("require_image_integrity"), "validation.require_image_integrity", True),
        ),
        license_policy=_license_policy(payload.get("license_policy")),
        output=VisionOutputSpec(format=_string(output.get("format"), "output.format", "chimera_multimodal_jsonl_v1")),
        metadata=dict(metadata),
        base_dir=path.resolve().parent,
    )
    recipe.validate()
    return recipe


def load_video_recipe(path: Path) -> VideoRecipe:
    payload = _load_mapping(path)
    _reject_unknown(
        payload,
        {"schema_version", "name", "version", "task", "input", "validation", "license_policy", "output", "metadata"},
        "root",
    )
    if payload.get("schema_version", "chimera.recipe.video.v1") != "chimera.recipe.video.v1":
        raise ValueError("Unsupported video recipe schema_version")
    input_payload = _mapping(payload.get("input"), "input")
    _reject_unknown(
        input_payload,
        {"latest_only", "document_ids", "asset_ids", "annotation_ids", "languages", "source_kinds"},
        "input",
    )
    validation = _mapping(payload.get("validation"), "validation")
    _reject_unknown(
        validation,
        {
            "min_text_chars", "max_text_chars", "max_frame_distance_ms",
            "require_video_integrity", "require_frame_integrity",
            "require_transcript_alignment",
        },
        "validation",
    )
    output = _mapping(payload.get("output"), "output")
    _reject_unknown(output, {"format"}, "output")
    metadata = payload.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise ValueError("recipe.metadata must be a mapping")
    recipe = VideoRecipe(
        name=_string(payload.get("name"), "name", ""),
        version=_string(payload.get("version"), "version", ""),
        task=_string(payload.get("task"), "task", ""),
        input=VideoInputSpec(
            latest_only=_boolean(input_payload.get("latest_only"), "input.latest_only", True),
            document_ids=_tuple_of_strings(input_payload.get("document_ids"), "document_ids"),
            asset_ids=_tuple_of_strings(input_payload.get("asset_ids"), "asset_ids"),
            annotation_ids=_tuple_of_strings(input_payload.get("annotation_ids"), "annotation_ids"),
            languages=_tuple_of_strings(input_payload.get("languages"), "languages"),
            source_kinds=_tuple_of_strings(input_payload.get("source_kinds"), "source_kinds"),
        ),
        validation=VideoValidationSpec(
            min_text_chars=_integer(validation.get("min_text_chars"), "validation.min_text_chars", 1),
            max_text_chars=_integer(validation.get("max_text_chars"), "validation.max_text_chars", 12000),
            max_frame_distance_ms=_integer(validation.get("max_frame_distance_ms"), "validation.max_frame_distance_ms", 1000),
            require_video_integrity=_boolean(validation.get("require_video_integrity"), "validation.require_video_integrity", True),
            require_frame_integrity=_boolean(validation.get("require_frame_integrity"), "validation.require_frame_integrity", True),
            require_transcript_alignment=_boolean(validation.get("require_transcript_alignment"), "validation.require_transcript_alignment", False),
        ),
        license_policy=_license_policy(payload.get("license_policy")),
        output=VideoOutputSpec(format=_string(output.get("format"), "output.format", "chimera_video_jsonl_v1")),
        metadata=dict(metadata),
        base_dir=path.resolve().parent,
    )
    recipe.validate()
    return recipe


def canonical_recipe(recipe: TTSRecipe | VisionRecipe | VideoRecipe) -> dict[str, Any]:
    payload = asdict(recipe)
    payload.pop("base_dir", None)
    return payload


def recipe_fingerprint(recipe: TTSRecipe | VisionRecipe | VideoRecipe) -> str:
    return sha256_text(
        json.dumps(canonical_recipe(recipe), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )
