from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from chimera.core.config import StorageConfig
from chimera.intelligence import (
    SemanticDedupService,
    SemanticIndexService,
    load_semantic_profile,
    run_benchmark,
)
from chimera.intelligence.embeddings import (
    HashingLexicalProvider,
    SignedBinaryHashProvider,
)
from chimera.vault.repository import KnowledgeVault


def _vault(tmp_path: Path) -> KnowledgeVault:
    return KnowledgeVault(StorageConfig(tmp_path / "storage"))


def _profile(
    tmp_path: Path,
    *,
    threshold: float = 0.78,
    embedding_backend: str = "hashing_lexical_v1",
    index_backend: str = "sqlite_exact_v1",
) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "profile.yaml"
    path.write_text(
        f"""
schema_version: chimera.semantic_dedup.v1
name: test-near-duplicate
version: 1.0.0
embedding:
  backend: {embedding_backend}
  dimensions: 128
  min_token_length: 2
  word_ngram_max: 2
  char_ngram_min: 3
  char_ngram_max: 5
index:
  backend: {index_backend}
candidate:
  top_k: 10
  min_vector_similarity: 0.40
scoring:
  vector_weight: 0.50
  token_jaccard_weight: 0.25
  char_ngram_weight: 0.20
  length_ratio_weight: 0.05
thresholds:
  propose: {threshold}
benchmark:
  minimum_precision: 0.50
  minimum_recall: 0.50
  minimum_f1: 0.50
""".strip(),
        encoding="utf-8",
    )
    return path


def _documents(tmp_path: Path, vault: KnowledgeVault) -> None:
    source = tmp_path / "docs"
    source.mkdir()
    (source / "a.txt").write_text(
        "Kucing hitam itu tidur di atas sofa ruang tamu.", encoding="utf-8"
    )
    (source / "b.txt").write_text(
        "Kucing hitam tidur di atas sofa ruang tamu.", encoding="utf-8"
    )
    (source / "c.txt").write_text(
        "Harga emas naik setelah laporan inflasi diterbitkan.", encoding="utf-8"
    )
    report = vault.ingest_path(source)
    assert report.created == 3


def test_hashing_provider_is_deterministic_and_normalized(tmp_path: Path) -> None:
    profile = load_semantic_profile(_profile(tmp_path))
    provider = HashingLexicalProvider(profile.embedding)
    first = provider.embed("Chimera menyimpan knowledge secara reproducible.")
    second = provider.embed("Chimera menyimpan knowledge secara reproducible.")
    assert first == second
    assert len(first) == 128
    assert abs(sum(value * value for value in first) - 1.0) < 1e-9


def test_profile_rejects_unknown_nested_fields_and_string_boolean(tmp_path: Path) -> None:
    path = _profile(tmp_path)
    text = path.read_text(encoding="utf-8").replace(
        "embedding:",
        """input:
  unexpected: true
embedding:""",
        1,
    )
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown input fields"):
        load_semantic_profile(path)

    path = _profile(tmp_path / "boolean")
    text = path.read_text(encoding="utf-8").replace(
        "embedding:",
        """input:
  latest_only: 'false'
embedding:""",
        1,
    )
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="must be a boolean"):
        load_semantic_profile(path)


def test_profile_rejects_invalid_weight_sum(tmp_path: Path) -> None:
    path = _profile(tmp_path)
    text = path.read_text(encoding="utf-8").replace(
        "length_ratio_weight: 0.05", "length_ratio_weight: 0.50"
    )
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="sum to 1.0"):
        load_semantic_profile(path)


def test_index_build_is_reusable_rebuildable_and_not_source_of_truth(tmp_path: Path) -> None:
    vault = _vault(tmp_path)
    _documents(tmp_path, vault)
    profile = load_semantic_profile(_profile(tmp_path))
    service = SemanticIndexService(vault)

    first = service.build(profile)
    second = service.build(profile)
    assert first.reused is False
    assert second.reused is True
    assert first.index_fingerprint == second.index_fingerprint
    assert service.verify(profile).valid is True

    service.index_directory(profile).rename(tmp_path / "deleted-index")
    assert len(vault.list_documents()) == 3
    rebuilt = service.build(profile)
    assert rebuilt.reused is False
    assert rebuilt.index_fingerprint == first.index_fingerprint


def test_index_detects_stale_snapshot_and_corruption(tmp_path: Path) -> None:
    vault = _vault(tmp_path)
    _documents(tmp_path, vault)
    profile = load_semantic_profile(_profile(tmp_path))
    service = SemanticIndexService(vault)
    service.build(profile)

    extra = tmp_path / "extra.txt"
    extra.write_text("Dokumen baru mengubah snapshot vault.", encoding="utf-8")
    vault.ingest_path(extra)
    stale = service.verify(profile)
    assert stale.valid is True
    assert stale.current is False
    assert "stale" in " ".join(stale.errors)

    service.build(profile)
    index_path = service.index_path(profile)
    index_path.write_bytes(index_path.read_bytes() + b"corrupt")
    corrupted = service.verify(profile)
    assert corrupted.valid is False
    assert "checksum" in " ".join(corrupted.errors)

    service.build(profile, force=True)
    manifest_path = service.manifest_path(profile)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["records"][0]["normalized_checksum"] = "tampered"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    tampered = service.verify(profile)
    assert tampered.valid is False
    assert "record manifest mismatch" in " ".join(tampered.errors)


def test_scan_creates_reviewable_candidates_without_merging_documents(tmp_path: Path) -> None:
    vault = _vault(tmp_path)
    _documents(tmp_path, vault)
    profile = load_semantic_profile(_profile(tmp_path))
    service = SemanticDedupService(vault)

    before = len(vault.list_documents())
    report = service.scan(profile)
    after = len(vault.list_documents())
    assert before == after == 3
    assert report.candidate_count == 1
    runs = service.list_runs()
    assert runs[0]["id"] == report.run_id
    assert runs[0]["candidate_count"] == 1
    candidates = service.list_candidates(run_id=report.run_id)
    assert len(candidates) == 1
    assert candidates[0]["decision"] == "pending"
    assert candidates[0]["score"] >= profile.thresholds.propose


def test_review_requires_canonical_and_preserves_history(tmp_path: Path) -> None:
    vault = _vault(tmp_path)
    _documents(tmp_path, vault)
    profile = load_semantic_profile(_profile(tmp_path))
    service = SemanticDedupService(vault)
    report = service.scan(profile)
    pair = service.list_candidates(run_id=report.run_id)[0]

    with pytest.raises(ValueError, match="requires --canonical"):
        service.review(pair["pair_id"], decision="duplicate", reviewer="reviewer")
    reviewed = service.review(
        pair["pair_id"],
        decision="duplicate",
        canonical_document_id=pair["left_document_id"],
        reviewer="reviewer",
        note="Same article with a small wording edit.",
    )
    assert reviewed["decision"] == "duplicate"
    assert reviewed["canonical_document_id"] == pair["left_document_id"]
    assert len(reviewed["reviews"]) == 1

    rejected = service.review(
        pair["pair_id"],
        decision="not_duplicate",
        reviewer="second-reviewer",
        note="Human override for test.",
    )
    assert rejected["decision"] == "not_duplicate"
    assert rejected["canonical_document_id"] is None
    assert [item["decision"] for item in rejected["reviews"]] == [
        "duplicate",
        "not_duplicate",
    ]
    run = service.list_runs()[0]
    assert run["current_not_duplicate_count"] == 1
    assert run["current_pending_count"] == 0


def test_review_decision_survives_identical_rescan(tmp_path: Path) -> None:
    vault = _vault(tmp_path)
    _documents(tmp_path, vault)
    profile = load_semantic_profile(_profile(tmp_path))
    service = SemanticDedupService(vault)
    first = service.scan(profile)
    pair = service.list_candidates(run_id=first.run_id)[0]
    service.review(
        pair["pair_id"],
        decision="duplicate",
        canonical_document_id=pair["right_document_id"],
        reviewer="reviewer",
    )
    second = service.scan(profile)
    assert second.run_id == first.run_id
    rescanned = service.list_candidates(run_id=second.run_id)[0]
    assert rescanned["decision"] == "duplicate"
    assert rescanned["canonical_document_id"] == pair["right_document_id"]


def test_benchmark_reports_metrics_and_enforces_gate(tmp_path: Path) -> None:
    profile = load_semantic_profile(_profile(tmp_path))
    corpus = tmp_path / "benchmark.jsonl"
    corpus.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "positive",
                        "left": "Chimera menyimpan data mentah tanpa menimpanya.",
                        "right": "Chimera menyimpan data mentah tanpa pernah menimpanya.",
                        "label": "duplicate",
                    }
                ),
                json.dumps(
                    {
                        "id": "negative",
                        "left": "Chimera menyimpan data mentah tanpa menimpanya.",
                        "right": "Harga emas bergerak naik setelah laporan ekonomi.",
                        "label": "different",
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )
    report = run_benchmark(profile, corpus)
    assert report.passed is True
    assert report.precision == report.recall == report.f1 == 1.0

    persisted_vault = _vault(tmp_path / "persisted")
    persisted = SemanticDedupService(persisted_vault).benchmark(profile, corpus)
    assert persisted.report_path is not None
    assert (persisted_vault.config.root / persisted.report_path).is_file()
    with sqlite3.connect(persisted_vault.config.database_path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM dedup_benchmarks").fetchone()[0] == 1

    strict_profile_path = _profile(tmp_path / "strict", threshold=0.99)
    strict_profile = load_semantic_profile(strict_profile_path)
    failed = run_benchmark(strict_profile, corpus)
    assert failed.passed is False
    assert failed.false_negative == 1



def test_second_embedding_and_index_implementations_are_real(tmp_path: Path) -> None:
    vault = _vault(tmp_path)
    _documents(tmp_path, vault)
    profile = load_semantic_profile(
        _profile(
            tmp_path,
            embedding_backend="signed_binary_hash_v1",
            index_backend="jsonl_exact_v1",
            threshold=0.70,
        )
    )
    provider = SignedBinaryHashProvider(profile.embedding)
    vector = provider.embed("Kucing hitam tidur di sofa.")
    assert len(vector) == 128
    assert abs(sum(value * value for value in vector) - 1.0) < 1e-9

    index_service = SemanticIndexService(vault)
    built = index_service.build(profile)
    assert built.backend == "jsonl_exact_v1"
    assert index_service.index_path(profile).suffix == ".jsonl"
    assert index_service.verify(profile).valid is True
    scan = SemanticDedupService(vault).scan(profile)
    assert scan.candidate_count == 1

def test_dedup_schema_is_migration_safe_for_existing_database(tmp_path: Path) -> None:
    storage = StorageConfig(tmp_path / "storage")
    storage.ensure()
    connection = sqlite3.connect(storage.database_path)
    connection.execute("CREATE TABLE legacy_marker(value TEXT)")
    connection.execute("INSERT INTO legacy_marker(value) VALUES ('kept')")
    connection.commit()
    connection.close()

    vault = KnowledgeVault(storage)
    vault.list_documents()
    with sqlite3.connect(storage.database_path) as migrated:
        assert migrated.execute("SELECT value FROM legacy_marker").fetchone()[0] == "kept"
        tables = {
            row[0]
            for row in migrated.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
    assert {
        "dedup_benchmarks",
        "dedup_runs",
        "dedup_pairs",
        "dedup_candidate_observations",
        "dedup_reviews",
    }.issubset(tables)
