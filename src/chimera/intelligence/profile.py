from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from chimera.vault.deduplication import sha256_bytes, sha256_text, stable_id


@dataclass(frozen=True, slots=True)
class DedupInput:
    latest_only: bool = True
    document_ids: tuple[str, ...] = ()
    languages: tuple[str, ...] = ()
    media_types: tuple[str, ...] = ()
    source_kinds: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EmbeddingSpec:
    backend: str = "hashing_lexical_v1"
    dimensions: int = 384
    min_token_length: int = 2
    word_ngram_max: int = 2
    char_ngram_min: int = 3
    char_ngram_max: int = 5
    model_path: str | None = None
    model_checksum: str | None = None
    oov_strategy: str = "zero"


@dataclass(frozen=True, slots=True)
class IndexSpec:
    backend: str = "sqlite_exact_v1"


@dataclass(frozen=True, slots=True)
class CandidateSpec:
    top_k: int = 20
    min_vector_similarity: float = 0.45


@dataclass(frozen=True, slots=True)
class ScoringSpec:
    vector_weight: float = 0.50
    token_jaccard_weight: float = 0.25
    char_ngram_weight: float = 0.20
    length_ratio_weight: float = 0.05


@dataclass(frozen=True, slots=True)
class ThresholdSpec:
    propose: float = 0.80


@dataclass(frozen=True, slots=True)
class BenchmarkGate:
    minimum_precision: float = 0.0
    minimum_recall: float = 0.0
    minimum_f1: float = 0.0
    minimum_f1_delta_vs_baseline: float = 0.0
    require_model_admission: bool = True


@dataclass(frozen=True, slots=True)
class SemanticDedupProfile:
    name: str
    version: str
    schema_version: str = "chimera.semantic_dedup.v1"
    input: DedupInput = field(default_factory=DedupInput)
    embedding: EmbeddingSpec = field(default_factory=EmbeddingSpec)
    index: IndexSpec = field(default_factory=IndexSpec)
    candidate: CandidateSpec = field(default_factory=CandidateSpec)
    scoring: ScoringSpec = field(default_factory=ScoringSpec)
    thresholds: ThresholdSpec = field(default_factory=ThresholdSpec)
    benchmark: BenchmarkGate = field(default_factory=BenchmarkGate)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        embedding = payload["embedding"]
        model_path = embedding.pop("model_path", None)
        if model_path:
            embedding["model_artifact"] = {
                "checksum": embedding.get("model_checksum"),
                "format": "chimera.token_vectors.v1",
            }
        return payload

    @property
    def fingerprint(self) -> str:
        digest = sha256_text(
            json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        )
        return stable_id("dedup-profile", digest)


def _mapping(value: Any, field_name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{field_name} must be a mapping")
    return value


def _strict_fields(value: dict[str, Any], allowed: set[str], field_name: str) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"Unknown {field_name} fields: {', '.join(unknown)}")


def _boolean(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a boolean")
    return value


def _integer(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer")
    return value


def _number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a number")
    return float(value)


def _tuple_strings(value: Any, field_name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{field_name} must be a list of strings")
    return tuple(item.strip() for item in value if item.strip())


def _probability(value: Any, field_name: str) -> float:
    number = _number(value, field_name)
    if not 0.0 <= number <= 1.0:
        raise ValueError(f"{field_name} must be between 0 and 1")
    return number


def load_semantic_profile(path: Path) -> SemanticDedupProfile:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Semantic dedup profile must be a mapping")
    allowed = {
        "schema_version", "name", "version", "input", "embedding", "index",
        "candidate", "scoring", "thresholds", "benchmark",
    }
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ValueError(f"Unknown semantic profile fields: {', '.join(unknown)}")
    schema_version = str(payload.get("schema_version", "chimera.semantic_dedup.v1"))
    if schema_version != "chimera.semantic_dedup.v1":
        raise ValueError(f"Unsupported semantic profile schema: {schema_version}")
    name = str(payload.get("name", "")).strip()
    version = str(payload.get("version", "")).strip()
    if not name or not version:
        raise ValueError("Semantic profile name and version are required")

    input_data = _mapping(payload.get("input"), "input")
    _strict_fields(
        input_data,
        {"latest_only", "document_ids", "languages", "media_types", "source_kinds", "metadata"},
        "input",
    )
    metadata = _mapping(input_data.get("metadata"), "input.metadata")
    input_spec = DedupInput(
        latest_only=_boolean(input_data.get("latest_only", True), "input.latest_only"),
        document_ids=_tuple_strings(input_data.get("document_ids"), "input.document_ids"),
        languages=_tuple_strings(input_data.get("languages"), "input.languages"),
        media_types=_tuple_strings(input_data.get("media_types"), "input.media_types"),
        source_kinds=_tuple_strings(input_data.get("source_kinds"), "input.source_kinds"),
        metadata=metadata,
    )

    embedding_data = _mapping(payload.get("embedding"), "embedding")
    _strict_fields(
        embedding_data,
        {"backend", "dimensions", "min_token_length", "word_ngram_max", "char_ngram_min", "char_ngram_max", "model_path", "model_checksum", "oov_strategy"},
        "embedding",
    )
    backend = str(embedding_data.get("backend", "hashing_lexical_v1"))
    raw_model_path = embedding_data.get("model_path")
    if raw_model_path is not None and not isinstance(raw_model_path, str):
        raise ValueError("embedding.model_path must be a string")
    resolved_model_path: str | None = None
    model_checksum: str | None = None
    if raw_model_path:
        candidate = Path(raw_model_path).expanduser()
        if not candidate.is_absolute():
            candidate = (path.parent / candidate).resolve()
        if not candidate.is_file():
            raise ValueError(f"Embedding model artifact not found: {candidate}")
        resolved_model_path = str(candidate)
        model_checksum = sha256_bytes(candidate.read_bytes())
        expected_checksum = embedding_data.get("model_checksum")
        if expected_checksum is not None:
            if not isinstance(expected_checksum, str):
                raise ValueError("embedding.model_checksum must be a string")
            if expected_checksum != model_checksum:
                raise ValueError("embedding model checksum mismatch")
    embedding = EmbeddingSpec(
        backend=backend,
        dimensions=_integer(embedding_data.get("dimensions", 384), "embedding.dimensions"),
        min_token_length=_integer(embedding_data.get("min_token_length", 2), "embedding.min_token_length"),
        word_ngram_max=_integer(embedding_data.get("word_ngram_max", 2), "embedding.word_ngram_max"),
        char_ngram_min=_integer(embedding_data.get("char_ngram_min", 3), "embedding.char_ngram_min"),
        char_ngram_max=_integer(embedding_data.get("char_ngram_max", 5), "embedding.char_ngram_max"),
        model_path=resolved_model_path,
        model_checksum=model_checksum,
        oov_strategy=str(embedding_data.get("oov_strategy", "zero")),
    )
    if embedding.backend not in {"hashing_lexical_v1", "signed_binary_hash_v1", "local_token_vectors_v1"}:
        raise ValueError(f"Unsupported embedding backend: {embedding.backend}")
    if embedding.backend == "local_token_vectors_v1":
        if not embedding.model_path or not embedding.model_checksum:
            raise ValueError("local_token_vectors_v1 requires embedding.model_path")
        if embedding.oov_strategy not in {"zero", "hash"}:
            raise ValueError("embedding.oov_strategy must be zero or hash")
    elif embedding.model_path is not None:
        raise ValueError("embedding.model_path is only valid for local_token_vectors_v1")
    if embedding.dimensions < 32 or embedding.dimensions > 65536:
        raise ValueError("embedding.dimensions must be between 32 and 65536")
    if embedding.min_token_length < 1:
        raise ValueError("embedding.min_token_length must be positive")
    if not 1 <= embedding.word_ngram_max <= 3:
        raise ValueError("embedding.word_ngram_max must be between 1 and 3")
    if not 2 <= embedding.char_ngram_min <= embedding.char_ngram_max <= 8:
        raise ValueError("Character n-gram range must satisfy 2 <= min <= max <= 8")

    index_data = _mapping(payload.get("index"), "index")
    _strict_fields(index_data, {"backend"}, "index")
    index = IndexSpec(backend=str(index_data.get("backend", "sqlite_exact_v1")))
    if index.backend not in {"sqlite_exact_v1", "jsonl_exact_v1"}:
        raise ValueError(f"Unsupported index backend: {index.backend}")

    candidate_data = _mapping(payload.get("candidate"), "candidate")
    _strict_fields(candidate_data, {"top_k", "min_vector_similarity"}, "candidate")
    candidate = CandidateSpec(
        top_k=_integer(candidate_data.get("top_k", 20), "candidate.top_k"),
        min_vector_similarity=_probability(
            candidate_data.get("min_vector_similarity", 0.45),
            "candidate.min_vector_similarity",
        ),
    )
    if candidate.top_k <= 0 or candidate.top_k > 10000:
        raise ValueError("candidate.top_k must be between 1 and 10000")

    scoring_data = _mapping(payload.get("scoring"), "scoring")
    _strict_fields(
        scoring_data,
        {"vector_weight", "token_jaccard_weight", "char_ngram_weight", "length_ratio_weight"},
        "scoring",
    )
    scoring = ScoringSpec(
        vector_weight=_number(scoring_data.get("vector_weight", 0.50), "scoring.vector_weight"),
        token_jaccard_weight=_number(scoring_data.get("token_jaccard_weight", 0.25), "scoring.token_jaccard_weight"),
        char_ngram_weight=_number(scoring_data.get("char_ngram_weight", 0.20), "scoring.char_ngram_weight"),
        length_ratio_weight=_number(scoring_data.get("length_ratio_weight", 0.05), "scoring.length_ratio_weight"),
    )
    weights = (
        scoring.vector_weight,
        scoring.token_jaccard_weight,
        scoring.char_ngram_weight,
        scoring.length_ratio_weight,
    )
    if any(weight < 0 for weight in weights) or abs(sum(weights) - 1.0) > 1e-9:
        raise ValueError("scoring weights must be non-negative and sum to 1.0")

    thresholds_data = _mapping(payload.get("thresholds"), "thresholds")
    _strict_fields(thresholds_data, {"propose"}, "thresholds")
    thresholds = ThresholdSpec(
        propose=_probability(thresholds_data.get("propose", 0.80), "thresholds.propose")
    )
    benchmark_data = _mapping(payload.get("benchmark"), "benchmark")
    _strict_fields(
        benchmark_data,
        {"minimum_precision", "minimum_recall", "minimum_f1", "minimum_f1_delta_vs_baseline", "require_model_admission"},
        "benchmark",
    )
    benchmark = BenchmarkGate(
        minimum_precision=_probability(
            benchmark_data.get("minimum_precision", 0.0), "benchmark.minimum_precision"
        ),
        minimum_recall=_probability(
            benchmark_data.get("minimum_recall", 0.0), "benchmark.minimum_recall"
        ),
        minimum_f1=_probability(
            benchmark_data.get("minimum_f1", 0.0), "benchmark.minimum_f1"
        ),
        minimum_f1_delta_vs_baseline=_number(
            benchmark_data.get("minimum_f1_delta_vs_baseline", 0.0),
            "benchmark.minimum_f1_delta_vs_baseline",
        ),
        require_model_admission=_boolean(
            benchmark_data.get("require_model_admission", True),
            "benchmark.require_model_admission",
        ),
    )
    if not -1.0 <= benchmark.minimum_f1_delta_vs_baseline <= 1.0:
        raise ValueError("benchmark.minimum_f1_delta_vs_baseline must be between -1 and 1")
    return SemanticDedupProfile(
        name=name,
        version=version,
        schema_version=schema_version,
        input=input_spec,
        embedding=embedding,
        index=index,
        candidate=candidate,
        scoring=scoring,
        thresholds=thresholds,
        benchmark=benchmark,
    )
