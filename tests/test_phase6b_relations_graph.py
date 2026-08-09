from __future__ import annotations

import json
from pathlib import Path

import pytest

from chimera.core.config import StorageConfig
from chimera.core.models import utc_now_iso
from chimera.relations import GraphService, RelationService
from chimera.vault.deduplication import sha256_text, stable_id
from chimera.vault.repository import KnowledgeVault
from chimera.vault.sqlite import SQLiteVault


def _vault(tmp_path: Path) -> KnowledgeVault:
    return KnowledgeVault(StorageConfig(tmp_path / "storage"))


def _ingest_documents(tmp_path: Path, vault: KnowledgeVault) -> list[str]:
    directory = tmp_path / "docs"
    directory.mkdir()
    (directory / "canonical.txt").write_text(
        "Kucing hitam tidur di atas sofa ruang tamu.", encoding="utf-8"
    )
    (directory / "duplicate.txt").write_text(
        "Kucing hitam itu tidur di atas sofa ruang tamu.", encoding="utf-8"
    )
    (directory / "other.txt").write_text(
        "Harga emas naik setelah laporan inflasi diterbitkan.", encoding="utf-8"
    )
    assert vault.ingest_path(directory).created == 3
    return sorted(item["id"] for item in vault.list_documents())


def _accepted_pair(vault: KnowledgeVault, duplicate: str, canonical: str, *, suffix: str = "a") -> str:
    left, right = sorted((duplicate, canonical))
    pair_id = stable_id("dedup-pair", sha256_text(f"manual-{suffix}:{left}:{right}"))
    now = utc_now_iso()
    with SQLiteVault(vault.config.database_path) as database:
        database.connection.execute(
            """
            INSERT INTO dedup_pairs(
                id, profile_fingerprint, left_document_id, right_document_id,
                decision, canonical_document_id, created_at, updated_at
            ) VALUES (?, ?, ?, ?, 'duplicate', ?, ?, ?)
            """,
            (pair_id, f"manual-profile-{suffix}", left, right, canonical, now, now),
        )
        database.connection.execute(
            """
            INSERT INTO dedup_reviews(
                pair_id, decision, canonical_document_id, reviewer, note, created_at
            ) VALUES (?, 'duplicate', ?, 'test-reviewer', 'Accepted duplicate.', ?)
            """,
            (pair_id, canonical, now),
        )
        database.commit()
    return pair_id


def _ready_vault(tmp_path: Path) -> tuple[KnowledgeVault, list[str]]:
    vault = _vault(tmp_path)
    documents = _ingest_documents(tmp_path, vault)
    _accepted_pair(vault, documents[1], documents[0])
    RelationService(vault).rebuild_all()
    return vault, documents


def test_relation_producers_create_versioned_assertions_and_evidence(tmp_path: Path) -> None:
    vault, _ = _ready_vault(tmp_path)
    service = RelationService(vault)
    relations = service.list_relations(limit=1000)
    predicates = {item["predicate"] for item in relations}
    assert predicates == {"derived_from_source", "duplicate_of"}
    duplicate = next(item for item in relations if item["predicate"] == "duplicate_of")
    detail = service.get_relation(duplicate["id"])
    assert detail is not None
    assert detail["active"] == 1
    assert len(detail["evidence"]) == 1
    assert detail["evidence"][0]["provenance"]["reviewer"] == "test-reviewer"
    assert len(service.list_runs()) == 2


def test_identical_rebuild_is_idempotent_and_does_not_duplicate_evidence(tmp_path: Path) -> None:
    vault, _ = _ready_vault(tmp_path)
    service = RelationService(vault)
    first = service.rebuild("reviewed_duplicates")
    second = service.rebuild("reviewed_duplicates")
    assert first.run_id == second.run_id
    assert second.reused is True
    with SQLiteVault(vault.config.database_path) as database:
        count = database.connection.execute(
            "SELECT COUNT(*) FROM relation_evidence WHERE producer='reviewed_duplicates'"
        ).fetchone()[0]
        active = database.connection.execute(
            "SELECT COUNT(*) FROM relation_evidence WHERE producer='reviewed_duplicates' AND active=1"
        ).fetchone()[0]
    assert count == active == 1


def test_changed_review_deactivates_relation_without_deleting_history(tmp_path: Path) -> None:
    vault, _ = _ready_vault(tmp_path)
    service = RelationService(vault)
    relation = next(item for item in service.list_relations() if item["predicate"] == "duplicate_of")
    with SQLiteVault(vault.config.database_path) as database:
        pair = database.connection.execute(
            "SELECT id FROM dedup_pairs WHERE decision='duplicate'"
        ).fetchone()
        database.connection.execute(
            "UPDATE dedup_pairs SET decision='not_duplicate', canonical_document_id=NULL, updated_at=? WHERE id=?",
            (utc_now_iso(), pair["id"]),
        )
        database.commit()
    report = service.rebuild("reviewed_duplicates")
    assert report.relation_count == 0
    assert not [item for item in service.list_relations() if item["predicate"] == "duplicate_of"]
    detail = service.get_relation(relation["id"])
    assert detail is not None
    assert detail["active"] == 0
    assert len(detail["evidence"]) == 1
    assert detail["evidence"][0]["active"] == 0


def test_admission_requires_two_nonempty_producers(tmp_path: Path) -> None:
    vault = _vault(tmp_path)
    _ingest_documents(tmp_path, vault)
    RelationService(vault).rebuild("vault_lineage")
    report = GraphService(vault).admit()
    assert report.admitted is False
    assert "reviewed_duplicates" in " ".join(report.errors)
    with pytest.raises(ValueError, match="Graph admission failed"):
        GraphService(vault).build()


def test_graph_build_is_rebuildable_and_verifiable(tmp_path: Path) -> None:
    vault, _ = _ready_vault(tmp_path)
    service = GraphService(vault)
    admission = service.admit()
    assert admission.admitted is True
    assert set(admission.active_producers) == {"reviewed_duplicates", "vault_lineage"}
    first = service.build()
    second = service.build()
    assert first.graph_id == second.graph_id
    assert first.reused is False
    assert second.reused is True
    assert first.edge_count >= 4
    verification = service.verify(first.graph_id)
    assert verification.valid is True
    assert verification.current is True
    assert verification.edge_count == first.edge_count
    assert verification.node_count == first.node_count


def test_graph_detects_functional_conflict_across_review_profiles(tmp_path: Path) -> None:
    vault = _vault(tmp_path)
    docs = _ingest_documents(tmp_path, vault)
    duplicate = docs[2]
    _accepted_pair(vault, duplicate, docs[0], suffix="one")
    _accepted_pair(vault, duplicate, docs[1], suffix="two")
    RelationService(vault).rebuild_all()
    report = GraphService(vault).admit()
    assert report.admitted is False
    assert "Functional predicate conflict" in " ".join(report.errors)


def test_graph_detects_duplicate_cycle(tmp_path: Path) -> None:
    vault = _vault(tmp_path)
    docs = _ingest_documents(tmp_path, vault)
    _accepted_pair(vault, docs[1], docs[0], suffix="forward")
    _accepted_pair(vault, docs[0], docs[1], suffix="reverse")
    RelationService(vault).rebuild_all()
    report = GraphService(vault).admit()
    assert report.admitted is False
    assert "cycle detected" in " ".join(report.errors)


def test_graph_becomes_stale_after_relation_snapshot_changes(tmp_path: Path) -> None:
    vault, docs = _ready_vault(tmp_path)
    graph = GraphService(vault)
    built = graph.build()
    _accepted_pair(vault, docs[2], docs[0], suffix="later")
    RelationService(vault).rebuild("reviewed_duplicates")
    verification = graph.verify(built.graph_id)
    assert verification.valid is True
    assert verification.current is False
    assert "stale" in " ".join(verification.errors)


def test_graph_verification_detects_artifact_corruption(tmp_path: Path) -> None:
    vault, _ = _ready_vault(tmp_path)
    graph = GraphService(vault)
    built = graph.build()
    edges = graph.graph_directory(built.graph_id) / "edges.jsonl"
    edges.write_bytes(edges.read_bytes() + b"corrupt\n")
    verification = graph.verify(built.graph_id)
    assert verification.valid is False
    assert "checksum mismatch" in " ".join(verification.errors)


def test_relation_schema_migrates_existing_phase6a_database(tmp_path: Path) -> None:
    path = tmp_path / "legacy.db"
    with SQLiteVault(path) as database:
        database.connection.execute("DROP TABLE relation_evidence")
        database.connection.execute("DROP TABLE relation_assertions")
        database.connection.execute("DROP TABLE relation_runs")
        database.commit()
    with SQLiteVault(path) as database:
        tables = {
            row[0]
            for row in database.connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
    assert {"relation_runs", "relation_assertions", "relation_evidence"} <= tables


def test_graph_registry_detects_manifest_and_checksum_tampering(tmp_path: Path) -> None:
    vault, _ = _ready_vault(tmp_path)
    graph = GraphService(vault)
    built = graph.build()
    manifest_path = graph.graph_directory(built.graph_id) / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    edges_path = graph.graph_directory(built.graph_id) / "edges.jsonl"
    edges_path.write_text(
        edges_path.read_text(encoding="utf-8").replace("duplicate_of", "tampered_predicate"),
        encoding="utf-8",
    )
    manifest["edges_checksum"] = __import__("hashlib").sha256(edges_path.read_bytes()).hexdigest()
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    verification = graph.verify(built.graph_id)
    assert verification.valid is False
    assert "registry" in " ".join(verification.errors)


def test_deleted_graph_files_rebuild_to_same_registered_artifact(tmp_path: Path) -> None:
    vault, _ = _ready_vault(tmp_path)
    graph = GraphService(vault)
    first = graph.build()
    directory = graph.graph_directory(first.graph_id)
    manifest_before = (directory / "manifest.json").read_bytes()
    import shutil

    shutil.rmtree(directory)
    rebuilt = graph.build()
    assert rebuilt.graph_id == first.graph_id
    assert rebuilt.reused is False
    assert (directory / "manifest.json").read_bytes() == manifest_before
    assert graph.verify(first.graph_id).valid is True


def test_lineage_snapshot_ignores_transient_reingestion_timestamps(tmp_path: Path) -> None:
    vault = _vault(tmp_path)
    directory = tmp_path / "docs"
    directory.mkdir()
    path = directory / "same.txt"
    path.write_text("Knowledge relation yang stabil.", encoding="utf-8")
    assert vault.ingest_path(directory).created == 1
    service = RelationService(vault)
    first = service.rebuild("vault_lineage")
    assert vault.ingest_path(directory).duplicates == 1
    second = service.rebuild("vault_lineage")
    assert second.run_id == first.run_id
    assert second.input_snapshot == first.input_snapshot
    assert second.reused is True
    with SQLiteVault(vault.config.database_path) as database:
        assert database.connection.execute(
            "SELECT COUNT(*) FROM relation_evidence WHERE producer='vault_lineage'"
        ).fetchone()[0] == 1
