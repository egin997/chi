from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from chimera.compiler import DatasetFactory
from chimera.compiler.recipes.models import (
    ChunkingSpec,
    GenerationSpec,
    InputSpec,
    OutputSpec,
    Recipe,
    SplitSpec,
    ValidationSpec,
)
from chimera.core.config import StorageConfig
from chimera.core.errors import HeldOutContaminationError, IntegrityError
from chimera.core.models import Document, Source
from chimera.evaluation_vault import EvalItem, EvaluationVault
from chimera.knowledge_library import build_projection
from chimera.vault.repository import KnowledgeVault

FIXED_TIME = "2026-08-09T00:00:00+00:00"


def item(
    external_id: str = "eval-support-refund-001",
    *,
    prompt: str = "How long does a verified refund review normally take?",
    answer: str = "A verified refund review normally completes within five business days.",
    license_status: str = "known",
) -> EvalItem:
    return EvalItem(
        external_id=external_id,
        task="question_answering",
        language="en-US",
        modality="text",
        input={"question": prompt, "context": "Customer support policy evaluation."},
        expected={"answer": answer, "criteria": ["mentions five business days"]},
        provenance={
            "source_id": "policy-eval-source-2026q3",
            "locator": "urn:chimera:eval:policy:2026q3",
            "collected_at": FIXED_TIME,
            "curator": "evaluation-team",
        },
        license=(
            {"status": "known", "spdx": "CC-BY-4.0"}
            if license_status == "known"
            else {"status": license_status}
        ),
        governance={
            "allowed_uses": ["evaluation"],
            "training_allowed": False,
            "manual_review_required": license_status == "unknown",
            "contains_pii": False,
        },
        metadata={"difficulty": "medium", "domain": "customer_support"},
        held_out=True,
    )


def storage(root: Path) -> StorageConfig:
    return StorageConfig(root / "storage")


def ingest(vault: KnowledgeVault, content: str, *, metadata: dict | None = None) -> str:
    source = Source(
        id="training-source",
        kind="p4.1-test",
        locator="urn:chimera:training:p4.1",
        collected_at=FIXED_TIME,
    )
    result = vault.ingest_document(
        source=source,
        document=Document(
            id="",
            source_id=source.id,
            title="Training fixture",
            content=content,
            media_type="text/plain",
            language="en-US",
            metadata=metadata or {"suite": "p4.1"},
            provenance={"collector": "p4.1-test"},
            license={"spdx": "CC-BY-4.0"},
        ),
        raw_bytes=content.encode("utf-8"),
        raw_suffix=".txt",
    )
    return result.document_id


def recipe() -> Recipe:
    return Recipe(
        name="p4.1-isolation",
        version="1.0.0",
        task="instruction_sft",
        input=InputSpec(metadata={"suite": "p4.1"}),
        chunking=ChunkingSpec(max_chars=1000, overlap_chars=0, min_chars=20),
        generation=GenerationSpec(instruction_template="Summarize {document_id} faithfully."),
        validation=ValidationSpec(
            min_user_chars=8,
            min_assistant_chars=8,
            max_user_chars=2000,
            max_assistant_chars=4000,
        ),
        split=SplitSpec(enabled=False),
        output=OutputSpec(format="generic_messages"),
    )


def test_eval_item_identity_is_immutable_and_idempotent(tmp_path: Path) -> None:
    vault = EvaluationVault(storage(tmp_path), clock=lambda: FIXED_TIME)
    first = vault.register(item())
    assert vault.register(item()) == first
    assert first["held_out"] is True
    assert first["item_id"].startswith("eval-")
    assert len(first["fingerprint"]) == 64
    assert first["protected_content_fingerprints"]

    with pytest.raises(IntegrityError, match="immutability violation"):
        vault.register(item(answer="The answer was changed after registration."))


def test_eval_item_contract_requires_explicit_held_out_and_governance() -> None:
    payload = item().__dict__ if hasattr(item(), "__dict__") else None
    assert payload is None  # slots prevent accidental mutable attribute dictionaries
    with pytest.raises(ValueError, match="held_out=true"):
        EvalItem.from_dict({**item().canonical_payload(), "held_out": False}).to_record()
    with pytest.raises(ValueError, match="training_allowed"):
        EvalItem.from_dict(
            {
                **item().canonical_payload(),
                "governance": {
                    "allowed_uses": ["evaluation"],
                    "training_allowed": True,
                },
            }
        ).to_record()
    with pytest.raises(ValueError, match="manual review"):
        EvalItem.from_dict(
            {
                **item().canonical_payload(),
                "license": {"status": "unknown"},
                "governance": {
                    "allowed_uses": ["evaluation"],
                    "training_allowed": False,
                    "manual_review_required": False,
                },
            }
        ).to_record()


def _release(root: Path) -> tuple[dict, bytes, bytes]:
    vault = EvaluationVault(storage(root), clock=lambda: FIXED_TIME)
    vault.register_many(
        (
            item(),
            item(
                "eval-safety-id-002",
                prompt="Apa tindakan aman ketika bukti identitas pengguna saling bertentangan?",
                answer="Minta verifikasi tambahan dan jangan mengambil keputusan otomatis.",
            ),
        )
    )
    snapshot = vault.create_snapshot()
    release = vault.export_snapshot(snapshot["snapshot_id"])
    return (
        release,
        Path(release["manifest_path"]).read_bytes(),
        Path(release["items_path"]).read_bytes(),
    )


def test_snapshot_and_release_are_cross_root_byte_reproducible(tmp_path: Path) -> None:
    left = _release(tmp_path / "left")
    right = _release(tmp_path / "right")
    assert left[0]["release_id"] == right[0]["release_id"]
    assert left[0]["fingerprint"] == right[0]["fingerprint"]
    assert left[1:] == right[1:]


def test_snapshot_membership_is_frozen_after_later_registration(tmp_path: Path) -> None:
    vault = EvaluationVault(storage(tmp_path), clock=lambda: FIXED_TIME)
    first = vault.register(item())
    snapshot = vault.create_snapshot()
    before = vault.export_snapshot(snapshot["snapshot_id"])
    before_bytes = Path(before["items_path"]).read_bytes()

    later = vault.register(item("eval-later-003", prompt="A later held-out prompt?", answer="Later answer."))
    after = vault.export_snapshot(snapshot["snapshot_id"])
    rows = [json.loads(line) for line in Path(after["items_path"]).read_text(encoding="utf-8").splitlines()]
    assert Path(after["items_path"]).read_bytes() == before_bytes
    assert [row["item_id"] for row in rows] == [first["item_id"]]
    assert later["item_id"] not in {row["item_id"] for row in rows}


def test_snapshot_and_release_tampering_are_detected(tmp_path: Path) -> None:
    vault = EvaluationVault(storage(tmp_path), clock=lambda: FIXED_TIME)
    vault.register(item())
    snapshot = vault.create_snapshot()
    release = vault.export_snapshot(snapshot["snapshot_id"])
    assert vault.verify_release(Path(release["manifest_path"]))["status"] == "pass"

    Path(release["items_path"]).write_bytes(Path(release["items_path"]).read_bytes() + b"{}\n")
    assert vault.verify_release(Path(release["manifest_path"]))["status"] == "fail"

    with sqlite3.connect(vault.database_path) as connection:
        connection.execute(
            "UPDATE eval_snapshot_items SET item_json = ? WHERE snapshot_id = ?",
            ("{}", snapshot["snapshot_id"]),
        )
        connection.commit()
    assert vault.verify_snapshot(snapshot["snapshot_id"])["status"] == "fail"


def test_governance_license_and_provenance_propagate_to_release(tmp_path: Path) -> None:
    vault = EvaluationVault(storage(tmp_path), clock=lambda: FIXED_TIME)
    registered = vault.register(item(license_status="unknown"))
    snapshot = vault.create_snapshot()
    release = vault.export_snapshot(snapshot["snapshot_id"])
    row = json.loads(Path(release["items_path"]).read_text(encoding="utf-8").splitlines()[0])
    assert row["provenance"] == registered["provenance"]
    assert row["license"] == registered["license"]
    assert row["governance"] == registered["governance"]
    assert release["manifest"]["governance_counts"] == {"manual_review": 1}


def test_eval_content_cannot_enter_knowledge_library(tmp_path: Path) -> None:
    config = storage(tmp_path)
    eval_vault = EvaluationVault(config, clock=lambda: FIXED_TIME)
    protected = eval_vault.register(item())
    knowledge = KnowledgeVault(config)
    with pytest.raises(HeldOutContaminationError, match="Knowledge Vault ingestion"):
        ingest(knowledge, protected["input"]["question"])
    assert knowledge.list_documents() == []


def test_explicit_held_out_marker_is_rejected_even_before_eval_db_exists(tmp_path: Path) -> None:
    knowledge = KnowledgeVault(storage(tmp_path))
    with pytest.raises(HeldOutContaminationError, match="held-out evaluation marker"):
        ingest(
            knowledge,
            "This unrelated document is explicitly tagged as held out.",
            metadata={"held_out": True, "eval_item_id": "eval-fixture"},
        )


def test_legacy_knowledge_matching_later_eval_is_blocked_before_dataset_artifacts(tmp_path: Path) -> None:
    config = storage(tmp_path)
    knowledge = KnowledgeVault(config)
    answer = (
        "A verified refund review normally completes within five business days. "
        "Escalation requires a case identifier and an auditable support note."
    )
    ingest(knowledge, answer)
    snapshot = build_projection(knowledge)
    EvaluationVault(config, clock=lambda: FIXED_TIME).register(item(answer=answer))

    with pytest.raises(HeldOutContaminationError, match="text dataset artifact materialization"):
        DatasetFactory(knowledge, clock=lambda: FIXED_TIME).compile(
            recipe(), knowledge_snapshot=snapshot
        )
    assert knowledge.list_datasets() == []
    assert list(config.exports_path.rglob("*.jsonl")) == []


def test_corrupt_eval_guard_fails_closed(tmp_path: Path) -> None:
    config = storage(tmp_path)
    knowledge = KnowledgeVault(config)
    database = config.root / "evaluation" / "evaluation.db"
    database.parent.mkdir(parents=True, exist_ok=True)
    database.write_bytes(b"not-a-sqlite-database")
    with pytest.raises(HeldOutContaminationError, match="failed closed"):
        ingest(knowledge, "Ordinary training content must not bypass a broken guard database.")
