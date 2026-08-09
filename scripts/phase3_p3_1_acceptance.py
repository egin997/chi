from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from chimera import __version__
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
from chimera.vault.repository import KnowledgeVault

FIXED_TIME = "2026-08-08T00:00:00+00:00"


def text(label: str) -> str:
    return (
        f"{label} memuat fakta eksplisit untuk acceptance Dataset Factory 2.0. "
        "Konten ini sengaja deterministik, cukup panjang untuk chunking, dan dapat dilacak ke sumbernya."
    )


def ingest(
    vault: KnowledgeVault,
    *,
    source_id: str,
    content: str,
    collected_at: str,
    license_info: dict[str, str] | None,
) -> str:
    outcome = vault.ingest_document(
        source=Source(
            id=source_id,
            kind="phase3_acceptance",
            locator=f"urn:chimera:phase3:{source_id}",
            collected_at=collected_at,
        ),
        document=Document(
            id="",
            source_id=source_id,
            title=f"Acceptance {source_id}",
            content=content,
            media_type="text/plain",
            language="id_ID",
            metadata={"suite": "phase3-p3.1", "topic": "foundation"},
            provenance={"collector": "phase3-p3.1-acceptance"},
            license=license_info if license_info is not None else {},
        ),
        raw_bytes=content.encode("utf-8"),
        raw_suffix=".txt",
    )
    return outcome.document_id


def recipe() -> Recipe:
    return Recipe(
        name="phase3-p3.1-acceptance",
        version="2.0.0a1",
        task="instruction_sft",
        input=InputSpec(metadata={"suite": "phase3-p3.1"}),
        chunking=ChunkingSpec(max_chars=500, overlap_chars=0, min_chars=40),
        generation=GenerationSpec(
            instruction_template="Jelaskan pengetahuan pada dokumen {document_id} secara akurat."
        ),
        validation=ValidationSpec(
            min_user_chars=12,
            min_assistant_chars=40,
            max_user_chars=1000,
            max_assistant_chars=1000,
            require_grounding=True,
        ),
        split=SplitSpec(
            enabled=True,
            train_ratio=0.8,
            validation_ratio=0.1,
            test_ratio=0.1,
            seed="chimera-phase3-p3.1-acceptance-v1",
        ),
        governance=GovernanceSpec(manual_review="preserve"),
        output=OutputSpec(format="generic_messages"),
    )


def build(root: Path) -> dict[str, object]:
    if root.exists():
        shutil.rmtree(root)
    vault = KnowledgeVault(StorageConfig(root / "storage"))
    independent: list[tuple[str, str]] = []
    unknown_doc_ids: set[str] = set()

    for index in range(240):
        source_id = f"independent-{index:03d}"
        license_info = None if index < 10 else {"spdx": "CC-BY-4.0"}
        document_id = ingest(
            vault,
            source_id=source_id,
            content=text(f"Independent knowledge {index:03d}"),
            collected_at=FIXED_TIME,
            license_info=license_info,
        )
        independent.append((source_id, document_id))
        if index < 10:
            unknown_doc_ids.add(document_id)

    changing_pairs: list[tuple[str, str, str]] = []
    for index in range(30):
        source_id = f"changing-{index:03d}"
        first = ingest(
            vault,
            source_id=source_id,
            content=text(f"Changing knowledge {index:03d} version one"),
            collected_at="2026-08-01T00:00:00+00:00",
            license_info={"spdx": "CC-BY-4.0"},
        )
        second = ingest(
            vault,
            source_id=source_id,
            content=text(f"Changing knowledge {index:03d} version two"),
            collected_at="2026-08-02T00:00:00+00:00",
            license_info={"spdx": "CC-BY-4.0"},
        )
        changing_pairs.append((source_id, first, second))

    # Exact duplicate observations: new sources point to already content-addressed documents.
    for duplicate_index, source_index in enumerate(range(20, 40)):
        _, original_doc = independent[source_index]
        content = text(f"Independent knowledge {source_index:03d}")
        duplicate_doc = ingest(
            vault,
            source_id=f"duplicate-observer-{duplicate_index:03d}",
            content=content,
            collected_at=FIXED_TIME,
            license_info={"spdx": "CC-BY-4.0"},
        )
        assert duplicate_doc == original_doc

    snapshot = build_projection(vault)
    snapshot_ids = {str(item["id"]) for item in snapshot["documents"]}

    later_ids: set[str] = set()
    for index in range(25):
        later_ids.add(
            ingest(
                vault,
                source_id=f"later-{index:03d}",
                content=text(f"Out of snapshot knowledge {index:03d}"),
                collected_at="2026-08-09T00:00:00+00:00",
                license_info={"spdx": "CC-BY-4.0"},
            )
        )

    report = DatasetFactory(vault, clock=lambda: FIXED_TIME).compile(
        recipe(), knowledge_snapshot=snapshot
    )
    dataset = vault.get_dataset(report.dataset_id)
    if dataset is None:
        raise RuntimeError("compiled dataset missing from registry")
    manifest = json.loads(Path(report.manifest_path).read_text(encoding="utf-8"))
    rows = [sample for sample in dataset["samples"] if sample["valid"]]
    row_docs = {str(sample["document_id"]) for sample in rows}

    version_pair_split_ok = all(
        len(
            {
                sample["metadata"]["split"]
                for sample in rows
                if sample["document_id"] in {first, second}
            }
        )
        == 1
        for _, first, second in changing_pairs
    )
    governance_propagated = all(
        sample["metadata"]["knowledge_governance"]["manual_review_required"] is True
        for sample in rows
        if sample["document_id"] in unknown_doc_ids
    )
    registry = DatasetRegistry(vault).verify(report.dataset_id)
    split_counts = manifest["split"]["sample_counts"]

    checks = {
        "snapshot_membership_exact": row_docs == snapshot_ids,
        "later_vault_documents_excluded": not row_docs.intersection(later_ids),
        "knowledge_snapshot_lineage": manifest["knowledge_snapshot_fingerprint"] == snapshot["fingerprint"],
        "split_integrity": manifest["split"]["integrity"]["passed"] is True,
        "all_three_splits_nonempty": all(int(split_counts[name]) > 0 for name in ("train", "validation", "test")),
        "source_versions_same_split": version_pair_split_ok,
        "governance_manual_review_propagated": governance_propagated,
        "registry_verification": registry["status"] == "pass",
        "sample_traceability": all(
            sample["metadata"].get("knowledge_snapshot_fingerprint") == snapshot["fingerprint"]
            and sample["metadata"].get("source_ids")
            and sample["metadata"].get("lineage_group_id")
            for sample in rows
        ),
    }
    return {
        "dataset_id": report.dataset_id,
        "dataset_fingerprint": report.fingerprint,
        "knowledge_snapshot_fingerprint": snapshot["fingerprint"],
        "vault_source_snapshot": report.source_snapshot,
        "documents": report.document_count,
        "chunks": report.chunk_count,
        "generated": report.generated_count,
        "valid_samples": report.sample_count,
        "rejected_samples": report.rejected_count,
        "snapshot_source_observations": sum(len(item["source_ids"]) for item in snapshot["documents"]),
        "lineage_version_pairs": len(changing_pairs),
        "exact_duplicate_source_observations": 20,
        "manual_review_documents": len(unknown_doc_ids),
        "out_of_snapshot_documents_added_after_snapshot": len(later_ids),
        "split_counts": split_counts,
        "split_integrity": manifest["split"]["integrity"],
        "registry": registry,
        "checks": checks,
        "export_bytes": Path(report.export_path).read_bytes(),
        "manifest_bytes": Path(report.manifest_path).read_bytes(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    left = build(args.work_root / "left")
    right = build(args.work_root / "right")
    reproducible = {
        "dataset_id": left["dataset_id"] == right["dataset_id"],
        "dataset_fingerprint": left["dataset_fingerprint"] == right["dataset_fingerprint"],
        "knowledge_snapshot_fingerprint": left["knowledge_snapshot_fingerprint"] == right["knowledge_snapshot_fingerprint"],
        "vault_source_snapshot": left["vault_source_snapshot"] == right["vault_source_snapshot"],
        "export_byte_identical": left.pop("export_bytes") == right.pop("export_bytes"),
        "manifest_byte_identical": left.pop("manifest_bytes") == right.pop("manifest_bytes"),
    }
    right.pop("export_bytes", None)
    right.pop("manifest_bytes", None)
    all_checks = all(left["checks"].values()) and all(reproducible.values())
    payload = {
        "contract": "chimera.dataset_factory_p3_1_acceptance.v1",
        "version": __version__,
        "roadmap_phase": "Phase 3 — Dataset Factory 2.0",
        "milestone": "P3.1 — Snapshot-bound dataset release foundation",
        "milestone_status": "passed" if all_checks else "failed",
        "phase_status": "active",
        "baseline": "chimera-v2-1.2.0",
        "acceptance": {key: value for key, value in left.items() if key not in {"export_bytes", "manifest_bytes"}},
        "cross_root_reproducibility": reproducible,
        "all_acceptance_criteria_passed": all_checks,
        "phase_complete": False,
        "next_milestone": "P3.2 — Multilingual + persona compilation",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2))
    return 0 if all_checks else 1


if __name__ == "__main__":
    raise SystemExit(main())
