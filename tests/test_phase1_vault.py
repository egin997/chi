from __future__ import annotations

from pathlib import Path

from chimera.core.config import StorageConfig
from chimera.vault.repository import KnowledgeVault


def test_repeated_ingestion_is_idempotent(tmp_path: Path) -> None:
    source = tmp_path / "knowledge"
    source.mkdir()
    (source / "hello.md").write_text("# Halo\n\nDunia.\n", encoding="utf-8")
    storage = tmp_path / "storage"

    first = KnowledgeVault(StorageConfig(storage)).ingest_path(source)
    second = KnowledgeVault(StorageConfig(storage)).ingest_path(source)

    assert first.created == 1
    assert first.duplicates == 0
    assert second.created == 0
    assert second.duplicates == 1
    assert len(KnowledgeVault(StorageConfig(storage)).list_documents()) == 1


def test_normalized_duplicate_merges_provenance(tmp_path: Path) -> None:
    source = tmp_path / "knowledge"
    source.mkdir()
    (source / "a.txt").write_text("Alpha   beta\n\n\nGamma", encoding="utf-8")
    (source / "b.md").write_text("Alpha beta\n\nGamma\n", encoding="utf-8")
    vault = KnowledgeVault(StorageConfig(tmp_path / "storage"))

    report = vault.ingest_path(source)
    documents = vault.list_documents()
    detail = vault.get_document(documents[0]["id"])

    assert report.created == 1
    assert report.duplicates == 1
    assert len(documents) == 1
    assert detail is not None
    assert len(detail["sources"]) == 2


def test_restart_preserves_state_and_content(tmp_path: Path) -> None:
    source = tmp_path / "note.txt"
    source.write_text("Pengetahuan tetap ada.", encoding="utf-8")
    config = StorageConfig(tmp_path / "storage")

    initial = KnowledgeVault(config)
    initial.ingest_path(source)
    document_id = initial.list_documents()[0]["id"]

    restarted = KnowledgeVault(config)
    document = restarted.get_document(document_id)

    assert document is not None
    assert document["content"] == "Pengetahuan tetap ada."
    assert document["sources"][0]["locator"].startswith("file:")


def test_raw_object_is_content_addressed_and_not_overwritten(tmp_path: Path) -> None:
    source = tmp_path / "note.txt"
    source.write_text("Versi pertama", encoding="utf-8")
    config = StorageConfig(tmp_path / "storage")
    vault = KnowledgeVault(config)

    first = vault.ingest_path(source)
    raw_objects_before = sorted(config.raw_path.rglob("*.txt"))
    first_bytes = raw_objects_before[0].read_bytes()

    source.write_text("Versi kedua", encoding="utf-8")
    second = vault.ingest_path(source)
    raw_objects_after = sorted(config.raw_path.rglob("*.txt"))

    assert first.created == 1
    assert second.created == 1
    assert len(raw_objects_before) == 1
    assert len(raw_objects_after) == 2
    assert raw_objects_before[0].read_bytes() == first_bytes
