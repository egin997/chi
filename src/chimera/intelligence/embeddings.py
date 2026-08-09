from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol

from chimera.intelligence.profile import EmbeddingSpec
from chimera.vault.deduplication import sha256_text, stable_id

_TOKEN = re.compile(r"[^\W_]+", flags=re.UNICODE)


class EmbeddingProvider(Protocol):
    dimensions: int

    @property
    def descriptor(self) -> dict[str, object]: ...

    @property
    def fingerprint(self) -> str: ...

    def embed(self, text: str) -> tuple[float, ...]: ...


@dataclass(frozen=True, slots=True)
class HashingLexicalProvider:
    spec: EmbeddingSpec

    @property
    def dimensions(self) -> int:
        return self.spec.dimensions

    @property
    def descriptor(self) -> dict[str, object]:
        return {
            "backend": "hashing_lexical_v1",
            **asdict(self.spec),
            "normalization": "l2",
            "hash": "sha256-signed-feature-hash",
        }

    @property
    def fingerprint(self) -> str:
        import json

        digest = sha256_text(json.dumps(self.descriptor, sort_keys=True, separators=(",", ":")))
        return stable_id("embedder", digest)

    def tokens(self, text: str) -> tuple[str, ...]:
        return tuple(
            token
            for token in _TOKEN.findall(text.casefold())
            if len(token) >= self.spec.min_token_length
        )

    def features(self, text: str) -> Iterable[str]:
        tokens = self.tokens(text)
        for size in range(1, self.spec.word_ngram_max + 1):
            for index in range(0, max(0, len(tokens) - size + 1)):
                yield "w:" + "\x1f".join(tokens[index : index + size])
        compact = " ".join(tokens)
        for size in range(self.spec.char_ngram_min, self.spec.char_ngram_max + 1):
            for index in range(0, max(0, len(compact) - size + 1)):
                yield f"c{size}:" + compact[index : index + size]

    def _raw(self, text: str) -> list[float]:
        values = [0.0] * self.dimensions
        for feature in self.features(text):
            digest = hashlib.sha256(feature.encode("utf-8")).digest()
            position = int.from_bytes(digest[:8], "big") % self.dimensions
            sign = 1.0 if digest[8] & 1 else -1.0
            values[position] += sign
        return values

    def embed(self, text: str) -> tuple[float, ...]:
        values = self._raw(text)
        norm = math.sqrt(sum(value * value for value in values))
        if norm == 0.0:
            return tuple(values)
        return tuple(value / norm for value in values)


@dataclass(frozen=True, slots=True)
class SignedBinaryHashProvider(HashingLexicalProvider):
    @property
    def descriptor(self) -> dict[str, object]:
        return {
            "backend": "signed_binary_hash_v1",
            **asdict(self.spec),
            "normalization": "signed-nonzero-l2",
            "hash": "sha256-signed-feature-hash",
        }

    def embed(self, text: str) -> tuple[float, ...]:
        raw = self._raw(text)
        binary = [1.0 if value > 0 else -1.0 if value < 0 else 0.0 for value in raw]
        norm = math.sqrt(sum(value * value for value in binary))
        if norm == 0.0:
            return tuple(binary)
        return tuple(value / norm for value in binary)


@dataclass(frozen=True, slots=True)
class LocalTokenVectorProvider:
    """Explicit local embedding model backed by a fingerprinted token-vector artifact.

    This adapter performs deterministic mean pooling. It never downloads a model and the
    artifact path is excluded from the provider identity; only its bytes and contract matter.
    """

    spec: EmbeddingSpec
    _vectors: dict[str, tuple[float, ...]] = None  # type: ignore[assignment]
    _model_metadata: dict[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if not self.spec.model_path or not self.spec.model_checksum:
            raise ValueError("local_token_vectors_v1 requires a model artifact")
        path = Path(self.spec.model_path)
        raw = path.read_bytes()
        actual_checksum = hashlib.sha256(raw).hexdigest()
        if actual_checksum != self.spec.model_checksum:
            raise ValueError("Embedding model artifact changed after profile loading")
        payload = json.loads(raw.decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Token-vector model must be a JSON object")
        allowed = {"schema_version", "dimensions", "vectors", "metadata"}
        unknown = sorted(set(payload) - allowed)
        if unknown:
            raise ValueError(f"Unknown token-vector model fields: {', '.join(unknown)}")
        if payload.get("schema_version") != "chimera.token_vectors.v1":
            raise ValueError("Unsupported token-vector model schema")
        dimensions = payload.get("dimensions")
        if isinstance(dimensions, bool) or not isinstance(dimensions, int):
            raise ValueError("Token-vector model dimensions must be an integer")
        if dimensions != self.spec.dimensions:
            raise ValueError("Token-vector model dimensions do not match profile")
        raw_vectors = payload.get("vectors")
        if not isinstance(raw_vectors, dict) or not raw_vectors:
            raise ValueError("Token-vector model requires a non-empty vectors mapping")
        vectors: dict[str, tuple[float, ...]] = {}
        for raw_token, raw_vector in sorted(raw_vectors.items()):
            if not isinstance(raw_token, str) or not raw_token.strip():
                raise ValueError("Token-vector model contains an invalid token")
            if not isinstance(raw_vector, list) or len(raw_vector) != dimensions:
                raise ValueError(f"Invalid vector dimensions for token: {raw_token}")
            vector: list[float] = []
            for value in raw_vector:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"Non-numeric vector value for token: {raw_token}")
                number = float(value)
                if not math.isfinite(number):
                    raise ValueError(f"Non-finite vector value for token: {raw_token}")
                vector.append(number)
            vectors[raw_token.casefold()] = tuple(vector)
        metadata = payload.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError("Token-vector model metadata must be a mapping")
        object.__setattr__(self, "_vectors", vectors)
        object.__setattr__(self, "_model_metadata", metadata)

    @property
    def dimensions(self) -> int:
        return self.spec.dimensions

    @property
    def descriptor(self) -> dict[str, object]:
        return {
            "backend": "local_token_vectors_v1",
            "dimensions": self.dimensions,
            "min_token_length": self.spec.min_token_length,
            "pooling": "mean-l2",
            "oov_strategy": self.spec.oov_strategy,
            "model_schema": "chimera.token_vectors.v1",
            "model_checksum": self.spec.model_checksum,
            "token_count": len(self._vectors),
            "model_metadata": self._model_metadata,
        }

    @property
    def fingerprint(self) -> str:
        digest = sha256_text(json.dumps(self.descriptor, sort_keys=True, separators=(",", ":")))
        return stable_id("embedder", digest)

    def _hashed_oov(self, token: str) -> tuple[float, ...]:
        values: list[float] = []
        counter = 0
        while len(values) < self.dimensions:
            digest = hashlib.sha256(f"{token}\x1f{counter}".encode("utf-8")).digest()
            for byte in digest:
                values.append((byte / 127.5) - 1.0)
                if len(values) == self.dimensions:
                    break
            counter += 1
        return tuple(values)

    def embed(self, text: str) -> tuple[float, ...]:
        tokens = [
            token for token in _TOKEN.findall(text.casefold())
            if len(token) >= self.spec.min_token_length
        ]
        selected: list[tuple[float, ...]] = []
        for token in tokens:
            vector = self._vectors.get(token)
            if vector is not None:
                selected.append(vector)
            elif self.spec.oov_strategy == "hash":
                selected.append(self._hashed_oov(token))
        if not selected:
            return tuple(0.0 for _ in range(self.dimensions))
        pooled = [sum(vector[index] for vector in selected) / len(selected) for index in range(self.dimensions)]
        norm = math.sqrt(sum(value * value for value in pooled))
        if norm == 0.0:
            return tuple(pooled)
        return tuple(value / norm for value in pooled)


def make_embedding_provider(spec: EmbeddingSpec) -> EmbeddingProvider:
    if spec.backend == "hashing_lexical_v1":
        return HashingLexicalProvider(spec)
    if spec.backend == "signed_binary_hash_v1":
        return SignedBinaryHashProvider(spec)
    if spec.backend == "local_token_vectors_v1":
        return LocalTokenVectorProvider(spec)
    raise ValueError(f"Unsupported embedding backend: {spec.backend}")


def cosine(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if len(left) != len(right):
        raise ValueError("Vector dimensions do not match")
    value = sum(a * b for a, b in zip(left, right, strict=True))
    return max(-1.0, min(1.0, value))
