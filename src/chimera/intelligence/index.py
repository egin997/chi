from __future__ import annotations

import json
import math
import os
import sqlite3
import tempfile
import time
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol

from chimera.compiler.source import load_documents, source_snapshot
from chimera.intelligence.admission import EmbeddingAdmissionService
from chimera.intelligence.embeddings import cosine, make_embedding_provider
from chimera.intelligence.profile import SemanticDedupProfile
from chimera.vault.deduplication import sha256_bytes, sha256_text, stable_id
from chimera.vault.repository import KnowledgeVault
from chimera.vault.sqlite import SQLiteVault

INDEX_CONTRACT_VERSION = "chimera.vector_index.v1"
SUPPORTED_INDEX_BACKENDS = {"sqlite_exact_v1", "jsonl_exact_v1"}


@dataclass(frozen=True, slots=True)
class IndexBuildReport:
    index_id: str
    profile_fingerprint: str
    source_snapshot: str
    index_fingerprint: str
    document_count: int
    dimensions: int
    backend: str
    path: str
    reused: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class IndexVerifyReport:
    index_id: str
    valid: bool
    current: bool
    document_count: int
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class VectorIndexReader(Protocol):
    def get_vector(self, document_id: str) -> tuple[float, ...] | None: ...

    def query(
        self,
        vector: tuple[float, ...],
        *,
        top_k: int,
        exclude_document_id: str | None = None,
        minimum_similarity: float = -1.0,
    ) -> list[tuple[str, float]]: ...


def _rank_records(
    records: Iterable[tuple[str, tuple[float, ...]]],
    vector: tuple[float, ...],
    *,
    top_k: int,
    exclude_document_id: str | None,
    minimum_similarity: float,
) -> list[tuple[str, float]]:
    scored: list[tuple[str, float]] = []
    for document_id, candidate in records:
        if document_id == exclude_document_id:
            continue
        similarity = cosine(vector, candidate)
        if similarity >= minimum_similarity:
            scored.append((document_id, similarity))
    scored.sort(key=lambda item: (-item[1], item[0]))
    return scored[:top_k]


class SQLiteExactVectorIndex:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._records: dict[str, tuple[float, ...]] | None = None

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def _load(self) -> dict[str, tuple[float, ...]]:
        # The exact backend is intentionally for corpora that still fit an exact
        # scan. Parsing every JSON vector on every query made an N-query scan
        # effectively O(N^2) *database/JSON overhead*. Cache the immutable index
        # once per reader so the remaining cost is only the intended cosine scan.
        if self._records is None:
            with closing(self._connect()) as connection:
                rows = connection.execute(
                    "SELECT document_id, vector_json FROM vectors ORDER BY document_id"
                ).fetchall()
            self._records = {
                str(row["document_id"]): tuple(
                    float(item) for item in json.loads(str(row["vector_json"]))
                )
                for row in rows
            }
        return self._records

    def get_vector(self, document_id: str) -> tuple[float, ...] | None:
        return self._load().get(document_id)

    def query(
        self,
        vector: tuple[float, ...],
        *,
        top_k: int,
        exclude_document_id: str | None = None,
        minimum_similarity: float = -1.0,
    ) -> list[tuple[str, float]]:
        return _rank_records(
            sorted(self._load().items()),
            vector,
            top_k=top_k,
            exclude_document_id=exclude_document_id,
            minimum_similarity=minimum_similarity,
        )


class JSONLExactVectorIndex:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._records: dict[str, tuple[float, ...]] | None = None

    def _load(self) -> dict[str, tuple[float, ...]]:
        if self._records is None:
            records: dict[str, tuple[float, ...]] = {}
            for line_number, line in enumerate(
                self.path.read_text(encoding="utf-8").splitlines(), 1
            ):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"JSONL index line {line_number} is not an object")
                document_id = str(value["document_id"])
                records[document_id] = tuple(float(item) for item in value["vector"])
            self._records = records
        return self._records

    def get_vector(self, document_id: str) -> tuple[float, ...] | None:
        return self._load().get(document_id)

    def query(
        self,
        vector: tuple[float, ...],
        *,
        top_k: int,
        exclude_document_id: str | None = None,
        minimum_similarity: float = -1.0,
    ) -> list[tuple[str, float]]:
        return _rank_records(
            sorted(self._load().items()),
            vector,
            top_k=top_k,
            exclude_document_id=exclude_document_id,
            minimum_similarity=minimum_similarity,
        )


class SemanticIndexService:
    def __init__(self, vault: KnowledgeVault) -> None:
        self.vault = vault

    def index_directory(self, profile: SemanticDedupProfile) -> Path:
        return self.vault.config.indexes_path / profile.fingerprint

    def index_path(self, profile: SemanticDedupProfile) -> Path:
        filename = "index.sqlite" if profile.index.backend == "sqlite_exact_v1" else "vectors.jsonl"
        return self.index_directory(profile) / filename

    def manifest_path(self, profile: SemanticDedupProfile) -> Path:
        return self.index_directory(profile) / "manifest.json"

    def _selected_documents(self, profile: SemanticDedupProfile) -> list[dict[str, Any]]:
        with SQLiteVault(self.vault.config.database_path) as database:
            return load_documents(database, profile.input)

    def _manifest(self, profile: SemanticDedupProfile) -> dict[str, Any]:
        value = json.loads(self.manifest_path(profile).read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("Index manifest is not an object")
        return value

    @staticmethod
    def _write_sqlite(
        path: Path,
        *,
        records: list[tuple[str, str, tuple[float, ...]]],
        metadata: dict[str, str],
        dimensions: int,
    ) -> None:
        fd, temporary_name = tempfile.mkstemp(prefix="index-", suffix=".sqlite", dir=path.parent)
        os.close(fd)
        temporary_path = Path(temporary_name)
        try:
            # sqlite3.Connection's context manager commits or rolls back but does not
            # close the handle. Explicit closing is required before atomic replace on
            # Windows, where an open SQLite handle locks the temporary file.
            with closing(sqlite3.connect(temporary_path)) as connection:
                connection.executescript(
                    """
                    PRAGMA journal_mode = DELETE;
                    CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
                    CREATE TABLE vectors(
                        document_id TEXT PRIMARY KEY,
                        normalized_checksum TEXT NOT NULL,
                        dimensions INTEGER NOT NULL,
                        vector_json TEXT NOT NULL
                    );
                    """
                )
                connection.executemany(
                    "INSERT INTO metadata(key, value) VALUES (?, ?)", metadata.items()
                )
                connection.executemany(
                    "INSERT INTO vectors(document_id, normalized_checksum, dimensions, vector_json) "
                    "VALUES (?, ?, ?, ?)",
                    [
                        (
                            document_id,
                            checksum,
                            dimensions,
                            json.dumps(vector, separators=(",", ":")),
                        )
                        for document_id, checksum, vector in records
                    ],
                )
                connection.commit()
                integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
                if integrity != "ok":
                    raise RuntimeError(f"Temporary vector index integrity failure: {integrity}")
            for attempt in range(6):
                try:
                    os.replace(temporary_path, path)
                    break
                except PermissionError:
                    if attempt == 5:
                        raise
                    time.sleep(0.025 * (attempt + 1))
        finally:
            try:
                temporary_path.unlink(missing_ok=True)
            except PermissionError:
                # Preserve the atomic-replace error after bounded retries; a locked
                # unregistered temp file is safer than masking the primary failure.
                pass

    @staticmethod
    def _write_jsonl(
        path: Path, *, records: list[tuple[str, str, tuple[float, ...]]]
    ) -> None:
        temporary_path = path.with_suffix(".jsonl.tmp")
        with temporary_path.open("w", encoding="utf-8", newline="\n") as handle:
            for document_id, checksum, vector in records:
                handle.write(
                    json.dumps(
                        {
                            "document_id": document_id,
                            "normalized_checksum": checksum,
                            "vector": vector,
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
        os.replace(temporary_path, path)

    def build(self, profile: SemanticDedupProfile, *, force: bool = False) -> IndexBuildReport:
        if profile.index.backend not in SUPPORTED_INDEX_BACKENDS:
            raise ValueError(f"Unsupported index backend: {profile.index.backend}")
        if (
            profile.embedding.backend == "local_token_vectors_v1"
            and profile.benchmark.require_model_admission
            and EmbeddingAdmissionService(self.vault).latest_passed(profile) is None
        ):
            raise RuntimeError(
                "Model-backed embedding profile has not passed admission; "
                "run `chimera embedding admit` first"
            )
        documents = self._selected_documents(profile)
        snapshot = source_snapshot(documents)
        directory = self.index_directory(profile)
        index_path = self.index_path(profile)
        manifest_path = self.manifest_path(profile)
        if not force and index_path.is_file() and manifest_path.is_file():
            verification = self.verify(profile)
            if verification.valid and verification.current:
                manifest = self._manifest(profile)
                return IndexBuildReport(
                    index_id=str(manifest["index_id"]),
                    profile_fingerprint=profile.fingerprint,
                    source_snapshot=snapshot,
                    index_fingerprint=str(manifest["index_fingerprint"]),
                    document_count=int(manifest["document_count"]),
                    dimensions=int(manifest["dimensions"]),
                    backend=str(manifest["backend"]),
                    path=index_path.relative_to(self.vault.config.root).as_posix(),
                    reused=True,
                )

        directory.mkdir(parents=True, exist_ok=True)
        provider = make_embedding_provider(profile.embedding)
        records = [
            (
                str(document["id"]),
                str(document["normalized_checksum"]),
                provider.embed(str(document["content"])),
            )
            for document in documents
        ]
        record_fingerprint_payload = [
            {
                "document_id": document_id,
                "normalized_checksum": checksum,
                "vector_checksum": sha256_text(
                    json.dumps(vector, separators=(",", ":"), ensure_ascii=False)
                ),
            }
            for document_id, checksum, vector in records
        ]
        stable_payload = {
            "contract": INDEX_CONTRACT_VERSION,
            "backend": profile.index.backend,
            "profile_fingerprint": profile.fingerprint,
            "source_snapshot": snapshot,
            "provider": provider.descriptor,
            "records": record_fingerprint_payload,
        }
        index_fingerprint = stable_id(
            "index",
            sha256_text(json.dumps(stable_payload, sort_keys=True, separators=(",", ":"))),
        )
        metadata = {
            "contract": INDEX_CONTRACT_VERSION,
            "backend": profile.index.backend,
            "index_id": index_fingerprint,
            "index_fingerprint": index_fingerprint,
            "profile_fingerprint": profile.fingerprint,
            "source_snapshot": snapshot,
            "provider_fingerprint": provider.fingerprint,
            "dimensions": str(provider.dimensions),
        }
        if profile.index.backend == "sqlite_exact_v1":
            self._write_sqlite(
                index_path, records=records, metadata=metadata, dimensions=provider.dimensions
            )
        else:
            self._write_jsonl(index_path, records=records)

        artifact_checksum = sha256_bytes(index_path.read_bytes())
        manifest = {
            **stable_payload,
            "index_id": index_fingerprint,
            "index_fingerprint": index_fingerprint,
            "document_count": len(records),
            "dimensions": provider.dimensions,
            "provider_fingerprint": provider.fingerprint,
            "artifact_checksum": artifact_checksum,
        }
        temporary_manifest = manifest_path.with_suffix(".json.tmp")
        temporary_manifest.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_manifest, manifest_path)
        return IndexBuildReport(
            index_id=index_fingerprint,
            profile_fingerprint=profile.fingerprint,
            source_snapshot=snapshot,
            index_fingerprint=index_fingerprint,
            document_count=len(records),
            dimensions=provider.dimensions,
            backend=profile.index.backend,
            path=index_path.relative_to(self.vault.config.root).as_posix(),
            reused=False,
        )

    @staticmethod
    def _verify_vectors(
        rows: Iterable[tuple[int, list[Any]]], *, expected_dimensions: int
    ) -> list[str]:
        errors: list[str] = []
        for dimensions, vector in rows:
            if dimensions != expected_dimensions or len(vector) != expected_dimensions:
                errors.append("vector dimension mismatch")
                break
            norm = math.sqrt(sum(float(value) ** 2 for value in vector))
            if vector and not (abs(norm - 1.0) <= 1e-6 or norm == 0.0):
                errors.append("vector normalization mismatch")
                break
        return errors

    def verify(self, profile: SemanticDedupProfile) -> IndexVerifyReport:
        errors: list[str] = []
        index_path = self.index_path(profile)
        manifest_path = self.manifest_path(profile)
        if not index_path.is_file():
            errors.append("index artifact is missing")
        if not manifest_path.is_file():
            errors.append("index manifest is missing")
        if errors:
            return IndexVerifyReport(profile.fingerprint, False, False, 0, tuple(errors))
        try:
            manifest = self._manifest(profile)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            return IndexVerifyReport(profile.fingerprint, False, False, 0, (str(exc),))
        if manifest.get("contract") != INDEX_CONTRACT_VERSION:
            errors.append("index contract version mismatch")
        if manifest.get("backend") != profile.index.backend:
            errors.append("index backend mismatch")
        if manifest.get("profile_fingerprint") != profile.fingerprint:
            errors.append("profile fingerprint mismatch")
        if manifest.get("artifact_checksum") != sha256_bytes(index_path.read_bytes()):
            errors.append("index artifact checksum mismatch")
        document_count = 0
        expected_dimensions = int(manifest.get("dimensions", 0))
        actual_records: list[dict[str, str]] = []
        try:
            if profile.index.backend == "sqlite_exact_v1":
                with closing(sqlite3.connect(index_path)) as connection:
                    integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
                    if integrity != "ok":
                        errors.append(f"sqlite integrity failure: {integrity}")
                    stored_metadata = dict(
                        connection.execute("SELECT key, value FROM metadata").fetchall()
                    )
                    for key in (
                        "contract",
                        "backend",
                        "index_id",
                        "index_fingerprint",
                        "profile_fingerprint",
                        "source_snapshot",
                        "provider_fingerprint",
                        "dimensions",
                    ):
                        expected_value = (
                            str(expected_dimensions)
                            if key == "dimensions"
                            else str(manifest.get(key, ""))
                        )
                        if stored_metadata.get(key) != expected_value:
                            errors.append(f"sqlite metadata mismatch: {key}")
                    raw_rows = connection.execute(
                        "SELECT document_id, normalized_checksum, dimensions, vector_json "
                        "FROM vectors ORDER BY document_id"
                    ).fetchall()
                    document_count = len(raw_rows)
                    rows = []
                    for document_id, checksum, dimensions, vector_json in raw_rows:
                        vector = json.loads(vector_json)
                        rows.append((int(dimensions), vector))
                        actual_records.append(
                            {
                                "document_id": str(document_id),
                                "normalized_checksum": str(checksum),
                                "vector_checksum": sha256_text(
                                    json.dumps(vector, separators=(",", ":"), ensure_ascii=False)
                                ),
                            }
                        )
            elif profile.index.backend == "jsonl_exact_v1":
                rows = []
                identifiers: set[str] = set()
                for line_number, line in enumerate(
                    index_path.read_text(encoding="utf-8").splitlines(), 1
                ):
                    if not line.strip():
                        continue
                    value = json.loads(line)
                    if not isinstance(value, dict):
                        raise ValueError(f"JSONL index line {line_number} is not an object")
                    document_id = str(value["document_id"])
                    if document_id in identifiers:
                        errors.append("duplicate document id in JSONL index")
                        break
                    identifiers.add(document_id)
                    vector = value["vector"]
                    rows.append((len(vector), vector))
                    actual_records.append(
                        {
                            "document_id": document_id,
                            "normalized_checksum": str(value["normalized_checksum"]),
                            "vector_checksum": sha256_text(
                                json.dumps(vector, separators=(",", ":"), ensure_ascii=False)
                            ),
                        }
                    )
                document_count = len(rows)
            else:
                errors.append("unsupported index backend")
                rows = []
            errors.extend(self._verify_vectors(rows, expected_dimensions=expected_dimensions))
        except (sqlite3.Error, OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            errors.append(f"index artifact cannot be read: {exc}")
        expected_records = manifest.get("records")
        if not isinstance(expected_records, list) or actual_records != expected_records:
            errors.append("index record manifest mismatch")
        if document_count != int(manifest.get("document_count", -1)):
            errors.append("document count mismatch")
        current_provider = make_embedding_provider(profile.embedding)
        if manifest.get("provider") != current_provider.descriptor:
            errors.append("embedding provider descriptor mismatch")
        fingerprint_payload = {
            "contract": manifest.get("contract"),
            "backend": manifest.get("backend"),
            "profile_fingerprint": manifest.get("profile_fingerprint"),
            "source_snapshot": manifest.get("source_snapshot"),
            "provider": manifest.get("provider"),
            "records": manifest.get("records"),
        }
        expected_fingerprint = stable_id(
            "index",
            sha256_text(
                json.dumps(fingerprint_payload, sort_keys=True, separators=(",", ":"))
            ),
        )
        if manifest.get("index_fingerprint") != expected_fingerprint:
            errors.append("index fingerprint mismatch")
        current_snapshot = source_snapshot(self._selected_documents(profile))
        current = current_snapshot == manifest.get("source_snapshot")
        if not current:
            errors.append("index source snapshot is stale")
        non_stale_errors = [error for error in errors if error != "index source snapshot is stale"]
        return IndexVerifyReport(
            index_id=str(manifest.get("index_id", profile.fingerprint)),
            valid=not non_stale_errors,
            current=current,
            document_count=document_count,
            errors=tuple(errors),
        )

    def open(self, profile: SemanticDedupProfile) -> VectorIndexReader:
        verification = self.verify(profile)
        if not verification.valid or not verification.current:
            raise RuntimeError("Vector index is missing, corrupted, or stale; run `chimera index build`")
        if profile.index.backend == "sqlite_exact_v1":
            return SQLiteExactVectorIndex(self.index_path(profile))
        if profile.index.backend == "jsonl_exact_v1":
            return JSONLExactVectorIndex(self.index_path(profile))
        raise ValueError(f"Unsupported index backend: {profile.index.backend}")
