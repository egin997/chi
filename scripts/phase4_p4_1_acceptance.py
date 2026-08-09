from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import Any

from chimera import __version__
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
from chimera.vault.deduplication import sha256_bytes
from chimera.vault.repository import KnowledgeVault
from chimera.vault.sqlite import SQLiteVault

FIXED_TIME = "2026-08-09T00:00:00+00:00"
HERE = Path(__file__).resolve().parent
DEFAULT_CORPUS = HERE.parent / "benchmarks" / "evaluation_p4_1_acceptance.jsonl"


def _load_corpus(path: Path) -> list[EvalItem]:
    items: list[EvalItem] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
            item = EvalItem.from_dict(payload)
            item.to_record()
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid acceptance corpus line {line_number}: {exc}") from exc
        items.append(item)
    if not items:
        raise ValueError("acceptance corpus is empty")
    return items


def _reset(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)


def _register_release(root: Path, items: list[EvalItem]) -> dict[str, Any]:
    config = StorageConfig(root / "storage")
    vault = EvaluationVault(config, clock=lambda: FIXED_TIME)
    records = vault.register_many(items)
    snapshot = vault.create_snapshot()
    release = vault.export_snapshot(snapshot["snapshot_id"])
    manifest_path = Path(release["manifest_path"])
    items_path = Path(release["items_path"])
    return {
        "vault": vault,
        "records": records,
        "snapshot": snapshot,
        "release": release,
        "manifest_bytes": manifest_path.read_bytes(),
        "items_bytes": items_path.read_bytes(),
        "verification": vault.verify_release(manifest_path),
    }


def _ingest(
    vault: KnowledgeVault,
    *,
    source_id: str,
    content: str,
    metadata: dict[str, Any] | None = None,
) -> str:
    source = Source(
        id=source_id,
        kind="p4.1-acceptance",
        locator=f"urn:chimera:p4.1:training:{source_id}",
        collected_at=FIXED_TIME,
    )
    return vault.ingest_document(
        source=source,
        document=Document(
            id="",
            source_id=source.id,
            title=f"Training fixture {source_id}",
            content=content,
            media_type="text/plain",
            language="en-US",
            metadata=metadata or {"suite": "p4.1-acceptance"},
            provenance={"collector": "p4.1-acceptance"},
            license={"spdx": "CC-BY-4.0"},
        ),
        raw_bytes=content.encode("utf-8"),
        raw_suffix=".txt",
    ).document_id


def _recipe() -> Recipe:
    return Recipe(
        name="p4.1-held-out-isolation-acceptance",
        version="1.0.0",
        task="instruction_sft",
        input=InputSpec(metadata={"suite": "p4.1-acceptance"}),
        chunking=ChunkingSpec(max_chars=2000, overlap_chars=0, min_chars=20),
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


def _blocked(action) -> tuple[bool, str]:
    try:
        action()
    except HeldOutContaminationError as exc:
        return True, str(exc)
    return False, ""


def _isolation_fixtures(root: Path, first: dict[str, Any]) -> dict[str, Any]:
    config = StorageConfig(root / "storage")
    evaluation = EvaluationVault(config, clock=lambda: FIXED_TIME)
    evaluation.register(EvalItem.from_dict(first))
    knowledge = KnowledgeVault(config)

    prompt_blocked, prompt_error = _blocked(
        lambda: _ingest(
            knowledge,
            source_id="exact-eval-prompt",
            content=str(first["input"]["question"]),
        )
    )
    marker_blocked, marker_error = _blocked(
        lambda: _ingest(
            knowledge,
            source_id="explicit-held-out-marker",
            content="This is an explicitly marked held-out evaluation fixture.",
            metadata={"held_out": True, "eval_item_id": first["item_id"]},
        )
    )

    marker_registry_blocked, marker_registry_error = _blocked(
        lambda: _store_marker_dataset(config, first)
    )
    return {
        "exact_eval_prompt_ingestion": {"blocked": prompt_blocked, "error": prompt_error},
        "explicit_marker_ingestion": {"blocked": marker_blocked, "error": marker_error},
        "authoritative_registry_marker": {
            "blocked": marker_registry_blocked,
            "error": marker_registry_error,
        },
        "knowledge_document_count": len(knowledge.list_documents()),
        "dataset_registry_count": len(knowledge.list_datasets()),
    }


def _store_marker_dataset(config: StorageConfig, first: dict[str, Any]) -> None:
    with SQLiteVault(config.database_path) as database:
        database.store_dataset(
            dataset={},
            samples=[
                {
                    "input": {"question": "unrelated training request"},
                    "output": {"answer": "unrelated training response"},
                    "metadata": {"held_out": True, "eval_item_id": first["item_id"]},
                }
            ],
        )


def _legacy_compilation_fixture(root: Path, first_item: EvalItem) -> dict[str, Any]:
    config = StorageConfig(root / "storage")
    knowledge = KnowledgeVault(config)
    protected_answer = str(first_item.expected["answer"])
    training_content = (
        protected_answer
        + " This legacy knowledge row existed before the held-out item was registered."
    )
    # Protect the exact compiled assistant surface, including the legacy suffix.
    held_out = replace(
        first_item,
        external_id="eval-legacy-compilation-attempt",
        expected={"answer": training_content, "criteria": ["must remain evaluation only"]},
    )
    _ingest(
        knowledge,
        source_id="legacy-before-evaluation-registration",
        content=training_content,
    )
    snapshot = build_projection(knowledge)
    EvaluationVault(config, clock=lambda: FIXED_TIME).register(held_out)
    blocked, error = _blocked(
        lambda: DatasetFactory(knowledge, clock=lambda: FIXED_TIME).compile(
            _recipe(), knowledge_snapshot=snapshot
        )
    )
    return {
        "blocked": blocked,
        "error": error,
        "dataset_registry_count": len(knowledge.list_datasets()),
        "jsonl_artifact_count": len(list(config.exports_path.rglob("*.jsonl"))),
    }


def _post_snapshot_fixtures(root: Path, items: list[EvalItem]) -> dict[str, Any]:
    result = _register_release(root, items)
    vault: EvaluationVault = result["vault"]
    snapshot = result["snapshot"]
    before = result["items_bytes"]
    later = replace(
        items[0],
        external_id="eval-post-snapshot-later-item",
        input={"question": "This item was registered after the frozen snapshot."},
        expected={"answer": "It must not appear in the earlier snapshot export."},
    )
    later_record = vault.register(later)
    after = vault.export_snapshot(snapshot["snapshot_id"])
    after_bytes = Path(after["items_path"]).read_bytes()
    mutation_rejected = False
    try:
        vault.register(replace(items[0], expected={"answer": "post-registration mutation"}))
    except IntegrityError:
        mutation_rejected = True
    return {
        "later_item_excluded": later_record["item_id"] not in after_bytes.decode("utf-8"),
        "old_snapshot_byte_stable": before == after_bytes,
        "old_release_identity_stable": result["release"]["release_id"] == after["release_id"],
        "api_mutation_rejected": mutation_rejected,
    }


def _tamper_fixtures(root: Path, items: list[EvalItem]) -> dict[str, Any]:
    result = _register_release(root, items)
    vault: EvaluationVault = result["vault"]
    snapshot_id = result["snapshot"]["snapshot_id"]
    items_path = Path(result["release"]["items_path"])
    items_path.write_bytes(items_path.read_bytes() + b"{}\n")
    release_tamper_detected = vault.verify_release(
        Path(result["release"]["manifest_path"])
    )["status"] == "fail"
    with sqlite3.connect(vault.database_path) as connection:
        connection.execute(
            "UPDATE eval_snapshot_items SET item_json = '{}' WHERE snapshot_id = ? AND ordinal = 0",
            (snapshot_id,),
        )
        connection.commit()
    snapshot_tamper_detected = vault.verify_snapshot(snapshot_id)["status"] == "fail"
    return {
        "release_tamper_detected": release_tamper_detected,
        "snapshot_tamper_detected": snapshot_tamper_detected,
    }


def _corrupt_guard_fixture(root: Path) -> dict[str, Any]:
    config = StorageConfig(root / "storage")
    knowledge = KnowledgeVault(config)
    database_path = config.root / "evaluation" / "evaluation.db"
    database_path.parent.mkdir(parents=True, exist_ok=True)
    database_path.write_bytes(b"deliberately-corrupt-evaluation-database")
    blocked, error = _blocked(
        lambda: _ingest(
            knowledge,
            source_id="corrupt-guard-attempt",
            content="Ordinary training content cannot bypass an unavailable held-out guard.",
        )
    )
    return {"blocked": blocked, "error": error}


def _authority_fixture(config: StorageConfig) -> dict[str, Any]:
    with sqlite3.connect(config.database_path) as training:
        training_tables = {
            str(row[0])
            for row in training.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    with sqlite3.connect(config.root / "evaluation" / "evaluation.db") as evaluation:
        evaluation_tables = {
            str(row[0])
            for row in evaluation.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    return {
        "training_registry_has_eval_items": "eval_items" in training_tables,
        "evaluation_vault_has_datasets": "datasets" in evaluation_tables,
        "training_dataset_authority": "datasets" in training_tables and "dataset_samples" in training_tables,
        "evaluation_item_authority": "eval_items" in evaluation_tables,
    }


def run(corpus_path: Path, work_root: Path) -> dict[str, Any]:
    _reset(work_root)
    items = _load_corpus(corpus_path)
    left = _register_release(work_root / "repro-left", items)
    right = _register_release(work_root / "repro-right", items)
    left_manifest = left["release"]["manifest"]
    reproducibility = {
        "snapshot_id": left["snapshot"]["snapshot_id"] == right["snapshot"]["snapshot_id"],
        "snapshot_fingerprint": left["snapshot"]["fingerprint"] == right["snapshot"]["fingerprint"],
        "release_id": left["release"]["release_id"] == right["release"]["release_id"],
        "release_fingerprint": left["release"]["fingerprint"] == right["release"]["fingerprint"],
        "manifest_byte_identical": left["manifest_bytes"] == right["manifest_bytes"],
        "items_byte_identical": left["items_bytes"] == right["items_bytes"],
    }
    isolation = _isolation_fixtures(work_root / "isolation", left["records"][0])
    legacy = _legacy_compilation_fixture(work_root / "legacy", items[0])
    post_snapshot = _post_snapshot_fixtures(work_root / "post-snapshot", items)
    tamper = _tamper_fixtures(work_root / "tamper", items)
    corrupt_guard = _corrupt_guard_fixture(work_root / "corrupt-guard")
    authority = _authority_fixture(StorageConfig(work_root / "isolation" / "storage"))
    dimensions = left_manifest["dimensions"]
    checks = {
        "realistic_corpus_volume": len(items) >= 16,
        "task_coverage": len(dimensions["task"]) >= 6,
        "language_coverage": set(dimensions["language"]) == {"en-US", "id-ID", "fr-FR", "es-ES"},
        "modality_coverage": set(dimensions["modality"]) == {"text", "image", "audio", "video"},
        "held_out_semantics": all(record["held_out"] is True for record in left["records"]),
        "governance_propagated": all(
            record["governance"]["training_allowed"] is False
            and record["governance"]["allowed_uses"] == ["evaluation"]
            for record in left["records"]
        ),
        "license_and_provenance_propagated": all(
            bool(record["license"]) and bool(record["provenance"].get("source_id"))
            for record in left["records"]
        ),
        "manual_review_preserved": left_manifest["governance_counts"].get("manual_review", 0) >= 1,
        "cross_root_reproducible": all(reproducibility.values()),
        "release_verifies": left["verification"]["status"] == "pass" and right["verification"]["status"] == "pass",
        "knowledge_ingestion_contamination_blocked": isolation["exact_eval_prompt_ingestion"]["blocked"],
        "explicit_held_out_marker_blocked": isolation["explicit_marker_ingestion"]["blocked"],
        "registry_hook_blocked": isolation["authoritative_registry_marker"]["blocked"],
        "contamination_attempts_left_no_rows": isolation["knowledge_document_count"] == 0 and isolation["dataset_registry_count"] == 0,
        "legacy_training_compilation_blocked": legacy["blocked"],
        "legacy_attempt_left_no_training_artifacts": legacy["dataset_registry_count"] == 0 and legacy["jsonl_artifact_count"] == 0,
        "post_snapshot_isolation": all(post_snapshot.values()),
        "tamper_detection": all(tamper.values()),
        "corrupt_guard_fails_closed": corrupt_guard["blocked"],
        "no_second_training_authority": (
            not authority["training_registry_has_eval_items"]
            and not authority["evaluation_vault_has_datasets"]
            and authority["training_dataset_authority"]
            and authority["evaluation_item_authority"]
        ),
    }
    return {
        "contract": "chimera.evaluation_vault_p4_1_acceptance.v1",
        "version": __version__,
        "roadmap_phase": "Phase 4 — Evaluation Infrastructure",
        "milestone": "P4.1 — Evaluation Vault + held-out isolation",
        "milestone_status": "passed" if all(checks.values()) else "failed",
        "phase_status": "active",
        "next_milestone": "P4.2 — contamination firewall and Eval Factory foundation",
        "corpus": {
            "item_count": len(items),
            "sha256": sha256_bytes(corpus_path.read_bytes()),
            "dimensions": dimensions,
            "governance_counts": left_manifest["governance_counts"],
        },
        "release": {
            "snapshot_id": left["snapshot"]["snapshot_id"],
            "snapshot_fingerprint": left["snapshot"]["fingerprint"],
            "release_id": left["release"]["release_id"],
            "release_fingerprint": left["release"]["fingerprint"],
            "manifest_sha256": sha256_bytes(left["manifest_bytes"]),
            "items_sha256": sha256_bytes(left["items_bytes"]),
        },
        "reproducibility": reproducibility,
        "isolation_fixtures": isolation,
        "legacy_compilation_fixture": legacy,
        "post_snapshot_fixtures": post_snapshot,
        "tamper_fixtures": tamper,
        "corrupt_guard_fixture": corrupt_guard,
        "authority_audit": authority,
        "checks": checks,
        "all_acceptance_criteria_passed": all(checks.values()),
        "scope_note": (
            "P4.1 proves immutable held-out identity, governance propagation, deterministic frozen release identity, "
            "exact-content and explicit-marker isolation, and fail-closed training authority hooks. "
            "Near/semantic contamination scoring and Eval Factory orchestration remain P4.2 work."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.corpus.resolve(), args.work_root.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "milestone_status": result["milestone_status"],
                "item_count": result["corpus"]["item_count"],
                "release": result["release"],
                "checks": result["checks"],
            },
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )
    )
    if not result["all_acceptance_criteria_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
