from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from chimera.compiler import DatasetFactory, DatasetRegistry
from chimera.compiler.recipes.models import (
    ChunkingSpec,
    GenerationSpec,
    GovernanceSpec,
    InputSpec,
    OutputSpec,
    Recipe,
    SplitSpec,
    ValidationSpec,
)
from chimera.core.config import StorageConfig
from chimera.core.models import Document, Source
from chimera.knowledge_library import build_projection
from chimera.vault.deduplication import sha256_text, stable_id
from chimera.vault.repository import KnowledgeVault
from chimera.vault.sqlite import SQLiteVault

FIXED_TIME = "2026-08-08T00:00:00+00:00"


def make_vault(root: Path) -> KnowledgeVault:
    return KnowledgeVault(StorageConfig(root / "storage"))


def ingest(
    vault: KnowledgeVault,
    *,
    source_id: str,
    content: str,
    license_info: dict[str, str] | None = None,
    collected_at: str = FIXED_TIME,
) -> str:
    source = Source(
        id=source_id,
        kind="phase3_fixture",
        locator=f"urn:phase3:{source_id}",
        collected_at=collected_at,
    )
    outcome = vault.ingest_document(
        source=source,
        document=Document(
            id="",
            source_id=source_id,
            title=f"Document {source_id}",
            content=content,
            media_type="text/plain",
            language="id_ID",
            metadata={"suite": "phase3"},
            provenance={"collector": "phase3-test"},
            license=license_info if license_info is not None else {"spdx": "CC-BY-4.0"},
        ),
        raw_bytes=content.encode("utf-8"),
        raw_suffix=".txt",
    )
    return outcome.document_id


def recipe(*, manual_review: str = "preserve", split: bool = True) -> Recipe:
    return Recipe(
        name="phase3-foundation",
        version="2.0.0a1",
        task="instruction_sft",
        input=InputSpec(metadata={"suite": "phase3"}),
        chunking=ChunkingSpec(max_chars=500, overlap_chars=0, min_chars=20),
        generation=GenerationSpec(
            instruction_template="Jelaskan isi dokumen {document_id} secara akurat."
        ),
        validation=ValidationSpec(
            min_user_chars=8,
            min_assistant_chars=12,
            max_user_chars=1000,
            max_assistant_chars=1000,
        ),
        split=SplitSpec(
            enabled=split,
            train_ratio=0.6,
            validation_ratio=0.2,
            test_ratio=0.2,
            seed="phase3-acceptance-seed",
        ),
        governance=GovernanceSpec(manual_review=manual_review),
        output=OutputSpec(format="generic_messages"),
    )


def long_text(label: str) -> str:
    return (
        f"{label} menjelaskan pengetahuan eksplisit yang cukup panjang untuk dataset. "
        "Informasi ini dipertahankan secara deterministik dan memiliki provenance yang dapat diaudit."
    )


def test_snapshot_boundary_excludes_later_vault_documents(tmp_path: Path) -> None:
    vault = make_vault(tmp_path)
    first_id = ingest(vault, source_id="source-a", content=long_text("Versi awal"))
    snapshot = build_projection(vault)
    later_id = ingest(vault, source_id="source-b", content=long_text("Dokumen sesudah snapshot"))

    report = DatasetFactory(vault, clock=lambda: FIXED_TIME).compile(
        recipe(), knowledge_snapshot=snapshot
    )
    dataset = vault.get_dataset(report.dataset_id)
    manifest = json.loads(Path(report.manifest_path).read_text(encoding="utf-8"))

    assert dataset is not None
    assert {sample["document_id"] for sample in dataset["samples"]} == {first_id}
    assert later_id not in {sample["document_id"] for sample in dataset["samples"]}
    assert manifest["knowledge_snapshot_fingerprint"] == snapshot["fingerprint"]
    assert manifest["lineage"]["parent_knowledge_snapshot"] == snapshot["fingerprint"]


def test_source_versions_share_one_split_and_no_lineage_leakage(tmp_path: Path) -> None:
    vault = make_vault(tmp_path)
    first = ingest(vault, source_id="changing", content=long_text("Versi satu"), collected_at="2026-08-01T00:00:00+00:00")
    second = ingest(vault, source_id="changing", content=long_text("Versi dua"), collected_at="2026-08-02T00:00:00+00:00")
    for index in range(24):
        ingest(vault, source_id=f"independent-{index:02d}", content=long_text(f"Independen {index}"))
    snapshot = build_projection(vault)

    report = DatasetFactory(vault, clock=lambda: FIXED_TIME).compile(recipe(), knowledge_snapshot=snapshot)
    dataset = vault.get_dataset(report.dataset_id)
    manifest = json.loads(Path(report.manifest_path).read_text(encoding="utf-8"))
    assert dataset is not None

    changing = [sample for sample in dataset["samples"] if sample["document_id"] in {first, second} and sample["valid"]]
    assert len(changing) == 2
    assert len({sample["metadata"]["split"] for sample in changing}) == 1
    assert len({sample["metadata"]["lineage_group_id"] for sample in changing}) == 1
    assert manifest["split"]["integrity"]["passed"] is True
    assert manifest["split"]["integrity"]["source_leaks"] == []
    assert sum(manifest["split"]["sample_counts"].values()) == report.sample_count


def test_governance_is_propagated_and_can_exclude_manual_review(tmp_path: Path) -> None:
    vault = make_vault(tmp_path)
    ingest(vault, source_id="unknown-license", content=long_text("Lisensi tidak diketahui"), license_info={})
    snapshot = build_projection(vault)

    preserved = DatasetFactory(vault, clock=lambda: FIXED_TIME).compile(
        recipe(manual_review="preserve", split=False), knowledge_snapshot=snapshot
    )
    preserved_dataset = vault.get_dataset(preserved.dataset_id)
    assert preserved_dataset is not None
    assert preserved.sample_count == 1
    assert preserved_dataset["samples"][0]["metadata"]["knowledge_governance"]["manual_review_required"] is True

    excluded = DatasetFactory(vault, clock=lambda: FIXED_TIME).compile(
        recipe(manual_review="exclude", split=False), knowledge_snapshot=snapshot
    )
    excluded_dataset = vault.get_dataset(excluded.dataset_id)
    assert excluded_dataset is not None
    assert excluded.sample_count == 0
    assert excluded_dataset["samples"][0]["validation"]["errors"] == [
        "knowledge governance requires manual review"
    ]


def _build_reproducible(root: Path) -> tuple[bytes, bytes, str, str]:
    vault = make_vault(root)
    for index in range(12):
        ingest(vault, source_id=f"src-{index:02d}", content=long_text(f"Knowledge {index}"))
    snapshot = build_projection(vault)
    report = DatasetFactory(vault, clock=lambda: FIXED_TIME).compile(recipe(), knowledge_snapshot=snapshot)
    return (
        Path(report.export_path).read_bytes(),
        Path(report.manifest_path).read_bytes(),
        report.dataset_id,
        report.fingerprint,
    )


def test_cross_root_dataset_release_is_byte_reproducible_with_fixed_clock(tmp_path: Path) -> None:
    left = _build_reproducible(tmp_path / "left")
    right = _build_reproducible(tmp_path / "right")
    assert left == right


def test_registry_verifies_export_and_detects_tampering(tmp_path: Path) -> None:
    vault = make_vault(tmp_path)
    ingest(vault, source_id="registry", content=long_text("Registry fixture"))
    snapshot = build_projection(vault)
    report = DatasetFactory(vault, clock=lambda: FIXED_TIME).compile(recipe(), knowledge_snapshot=snapshot)
    registry = DatasetRegistry(vault)

    assert registry.verify(report.dataset_id)["status"] == "pass"
    export = Path(report.export_path)
    export.write_bytes(export.read_bytes() + b"tamper\n")
    result = registry.verify(report.dataset_id)
    assert result["status"] == "fail"
    assert "export checksum mismatch" in result["errors"]





def test_commercial_governance_can_fail_closed(tmp_path: Path) -> None:
    vault = make_vault(tmp_path)
    ingest(
        vault,
        source_id="noncommercial",
        content=long_text("Noncommercial fixture"),
        license_info={"spdx": "CC-BY-NC-4.0"},
    )
    snapshot = build_projection(vault)
    strict = replace(
        recipe(split=False),
        governance=GovernanceSpec(
            manual_review="preserve", require_commercial_allowed=True
        ),
    )
    report = DatasetFactory(vault, clock=lambda: FIXED_TIME).compile(
        strict, knowledge_snapshot=snapshot
    )
    dataset = vault.get_dataset(report.dataset_id)
    assert dataset is not None
    assert report.sample_count == 0
    assert dataset["samples"][0]["validation"]["errors"] == [
        "knowledge license does not allow commercial use"
    ]


def test_registry_detects_split_export_tampering(tmp_path: Path) -> None:
    vault = make_vault(tmp_path)
    for index in range(8):
        ingest(vault, source_id=f"split-tamper-{index}", content=long_text(f"Split {index}"))
    snapshot = build_projection(vault)
    report = DatasetFactory(vault, clock=lambda: FIXED_TIME).compile(
        recipe(), knowledge_snapshot=snapshot
    )
    manifest = json.loads(Path(report.manifest_path).read_text(encoding="utf-8"))
    split_info = manifest["files"]["splits"]["train"]
    split_path = vault.config.root / split_info["path"]
    split_path.write_bytes(split_path.read_bytes() + b"tamper\n")
    verification = DatasetRegistry(vault).verify(report.dataset_id)
    assert verification["status"] == "fail"
    assert "split train checksum mismatch" in verification["errors"]

def test_dataset_registry_rejects_same_id_with_changed_fingerprint(tmp_path: Path) -> None:
    vault = make_vault(tmp_path)
    ingest(vault, source_id="immutable-registry", content=long_text("Immutable registry"))
    snapshot = build_projection(vault)
    report = DatasetFactory(vault, clock=lambda: FIXED_TIME).compile(
        recipe(), knowledge_snapshot=snapshot
    )
    with SQLiteVault(vault.config.database_path) as database:
        result = database.get_dataset(report.dataset_id)
        assert result is not None
        row = dict(result[0])
        row["recipe"] = json.loads(row.pop("recipe_json"))
        row["fingerprint"] = "different-fingerprint"
        try:
            database.store_dataset(dataset=row, samples=[])
        except RuntimeError as exc:
            assert "immutability violation" in str(exc)
        else:
            raise AssertionError("registered dataset IDs must not be mutable")

def test_requested_document_outside_snapshot_fails_closed(tmp_path: Path) -> None:
    vault = make_vault(tmp_path)
    ingest(vault, source_id="inside", content=long_text("Inside"))
    snapshot = build_projection(vault)
    outside = ingest(vault, source_id="outside", content=long_text("Outside"))
    bad_recipe = replace(recipe(), input=replace(recipe().input, document_ids=(outside,)))
    try:
        DatasetFactory(vault, clock=lambda: FIXED_TIME).compile(
            bad_recipe, knowledge_snapshot=snapshot
        )
    except ValueError as exc:
        assert "outside the Knowledge Library snapshot" in str(exc)
    else:
        raise AssertionError("out-of-snapshot dataset membership must fail closed")

def test_recipe_split_validation_is_strict() -> None:
    bad = replace(recipe(), split=SplitSpec(enabled=True, train_ratio=0.8, validation_ratio=0.3, test_ratio=0.0))
    try:
        bad.validate()
    except ValueError as exc:
        assert "sum to 1.0" in str(exc)
    else:
        raise AssertionError("invalid split ratios must be rejected")
