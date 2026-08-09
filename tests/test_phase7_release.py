from __future__ import annotations

import json
from pathlib import Path

import pytest

from chimera.core.config import StorageConfig
from chimera.intelligence import (
    EmbeddingAdmissionService,
    SemanticIndexService,
    load_semantic_profile,
)
from chimera.intelligence.embeddings import LocalTokenVectorProvider
from chimera.operations import DoctorService, JobService
from chimera.vault.repository import KnowledgeVault


def _vault(tmp_path: Path) -> KnowledgeVault:
    return KnowledgeVault(StorageConfig(tmp_path / "storage"))


def _vector(index: int, dimensions: int = 32) -> list[float]:
    values = [0.0] * dimensions
    values[index] = 1.0
    return values


def _model_bundle(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    model = tmp_path / "model.json"
    model.write_text(
        json.dumps(
            {
                "schema_version": "chimera.token_vectors.v1",
                "dimensions": 32,
                "vectors": {
                    "cat": _vector(0),
                    "feline": _vector(0),
                    "sleeps": _vector(1),
                    "rests": _vector(1),
                    "couch": _vector(2),
                    "sofa": _vector(2),
                    "gold": _vector(10),
                    "inflation": _vector(11),
                    "rises": _vector(12),
                },
                "metadata": {"name": "test-semantic-token-model", "version": "1"},
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    target = tmp_path / "target.yaml"
    target.write_text(
        """
schema_version: chimera.semantic_dedup.v1
name: local-semantic-model
version: 1.0.0
embedding:
  backend: local_token_vectors_v1
  dimensions: 32
  model_path: model.json
  oov_strategy: zero
index:
  backend: sqlite_exact_v1
candidate:
  top_k: 10
  min_vector_similarity: 0.0
scoring:
  vector_weight: 1.0
  token_jaccard_weight: 0.0
  char_ngram_weight: 0.0
  length_ratio_weight: 0.0
thresholds:
  propose: 0.90
benchmark:
  minimum_precision: 0.90
  minimum_recall: 0.90
  minimum_f1: 0.90
  minimum_f1_delta_vs_baseline: 0.50
  require_model_admission: true
""".strip(),
        encoding="utf-8",
    )
    baseline = tmp_path / "baseline.yaml"
    baseline.write_text(
        """
schema_version: chimera.semantic_dedup.v1
name: lexical-baseline
version: 1.0.0
embedding:
  backend: hashing_lexical_v1
  dimensions: 32
index:
  backend: sqlite_exact_v1
candidate:
  top_k: 10
  min_vector_similarity: 0.0
scoring:
  vector_weight: 1.0
  token_jaccard_weight: 0.0
  char_ngram_weight: 0.0
  length_ratio_weight: 0.0
thresholds:
  propose: 0.90
benchmark:
  minimum_precision: 0.0
  minimum_recall: 0.0
  minimum_f1: 0.0
""".strip(),
        encoding="utf-8",
    )
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "semantic-positive",
                        "left": "cat sleeps couch",
                        "right": "feline rests sofa",
                        "label": "duplicate",
                    }
                ),
                json.dumps(
                    {
                        "id": "negative",
                        "left": "cat sleeps couch",
                        "right": "gold inflation rises",
                        "label": "different",
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )
    return model, target, baseline, corpus


def test_local_model_profile_is_path_independent_and_model_backed(tmp_path: Path) -> None:
    model, target_path, _, _ = _model_bundle(tmp_path / "one")
    copied_dir = tmp_path / "two"
    copied_dir.mkdir()
    (copied_dir / "model.json").write_bytes(model.read_bytes())
    copied_profile = copied_dir / "target.yaml"
    copied_profile.write_text(target_path.read_text(encoding="utf-8"), encoding="utf-8")

    first = load_semantic_profile(target_path)
    second = load_semantic_profile(copied_profile)
    assert first.fingerprint == second.fingerprint
    provider = LocalTokenVectorProvider(first.embedding)
    assert provider.embed("cat sleeps couch") == provider.embed("feline rests sofa")
    assert provider.descriptor["model_checksum"] == first.embedding.model_checksum
    assert "model_path" not in provider.descriptor


def test_model_index_requires_persisted_admission(tmp_path: Path) -> None:
    _, target_path, baseline_path, corpus = _model_bundle(tmp_path / "bundle")
    vault = _vault(tmp_path)
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("cat sleeps couch", encoding="utf-8")
    (docs / "b.txt").write_text("feline rests sofa", encoding="utf-8")
    vault.ingest_path(docs)
    target = load_semantic_profile(target_path)
    baseline = load_semantic_profile(baseline_path)

    with pytest.raises(RuntimeError, match="has not passed admission"):
        SemanticIndexService(vault).build(target)
    admission = EmbeddingAdmissionService(vault).admit(target, baseline, corpus)
    assert admission.passed is True
    assert admission.f1_delta >= 0.5
    built = SemanticIndexService(vault).build(target)
    assert built.document_count == 2
    assert SemanticIndexService(vault).verify(target).valid is True


def test_resumable_job_records_failure_then_completes(tmp_path: Path) -> None:
    vault = _vault(tmp_path)
    service = JobService(vault)
    missing_profile = tmp_path / "later.yaml"
    job = service.create(
        "index_build", {"profile": str(missing_profile), "force": False}
    )
    with pytest.raises(OSError):
        service.run(str(job["id"]))
    failed = service.get(str(job["id"]))
    assert failed is not None and failed["status"] == "failed"
    assert failed["attempts"] == 1

    missing_profile.write_text(
        """
schema_version: chimera.semantic_dedup.v1
name: resume-test
version: 1.0.0
embedding:
  backend: hashing_lexical_v1
  dimensions: 32
index:
  backend: sqlite_exact_v1
""".strip(),
        encoding="utf-8",
    )
    completed = service.resume(str(job["id"]))
    assert completed["status"] == "completed"
    assert completed["attempts"] == 2
    assert completed["checkpoint"] == {"phase": "completed"}


def test_doctor_detects_authoritative_object_corruption(tmp_path: Path) -> None:
    vault = _vault(tmp_path)
    source = tmp_path / "note.txt"
    source.write_text("Chimera release integrity test.", encoding="utf-8")
    vault.ingest_path(source)
    healthy = DoctorService(vault).run()
    assert healthy.healthy is True

    document = vault.list_documents()[0]
    normalized_path = vault.config.root / str(document["normalized_path"])
    normalized_path.write_text("corrupted", encoding="utf-8")
    unhealthy = DoctorService(vault).run()
    assert unhealthy.healthy is False
    assert any("normalized object checksum mismatch" in error for error in unhealthy.errors)
