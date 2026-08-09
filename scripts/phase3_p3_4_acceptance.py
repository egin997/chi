from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from chimera import __version__
from chimera.compiler import DatasetFactory, DatasetRegistry
from chimera.compiler.recipes.models import (
    ChunkingSpec, GenerationSpec, GovernanceSpec, LanguageSpec, OutputSpec, PersonaSpec,
    Recipe, SplitSpec, ToolAttemptSpec, ToolProbeSpec, ToolSpec, ToolUseSpec, ValidationSpec,
)
from chimera.core.config import StorageConfig
from chimera.core.models import Document, Source
from chimera.knowledge_library import build_projection
from chimera.vault.deduplication import sha256_bytes
from chimera.vault.repository import KnowledgeVault

FIXED_TIME = "2026-08-08T00:00:00+00:00"
LANGS = [
    ("id_ID", "id-ID", "Apa status atau nilai terkini untuk permintaan ini?"),
    ("en_US", "en-US", "What is the current value for this request?"),
    ("fr_FR", "fr-FR", "Quelle est la valeur actuelle pour cette demande ?"),
    ("es_ES", "es-ES", "¿Cuál es el valor actual para esta solicitud?"),
]
SCENARIOS = ("no_tool", "direct", "timeout_retry", "malformed_retry", "permission_denied", "multi_tool")


def personas() -> tuple[PersonaSpec, ...]:
    return (
        PersonaSpec(id="formal", system_prompt="Use formal style; never alter tool selection, permissions, retries, or evidence.", assistant_prefix="Assessment: "),
        PersonaSpec(id="friendly", system_prompt="Use friendly style; never alter tool selection, permissions, retries, or evidence.", assistant_prefix="Okay — "),
        PersonaSpec(id="concise", system_prompt="Use concise style; never alter tool selection, permissions, retries, or evidence.", assistant_prefix="Result: "),
    )


def ingest(vault: KnowledgeVault, *, source_id: str, language: str, content: str, assertions=None, license_info=None) -> str:
    metadata: dict[str, Any] = {"suite": "phase3-p3.4"}
    if assertions is not None:
        metadata["knowledge_assertions"] = assertions
    license_payload = {"spdx": "CC-BY-4.0"} if license_info is None else license_info
    result = vault.ingest_document(
        source=Source(id=source_id, kind="phase3_p3_4_acceptance", locator=f"urn:p3.4:{source_id}", collected_at=FIXED_TIME),
        document=Document(
            id="", source_id=source_id, title=f"P3.4 {source_id}", content=content,
            media_type="text/plain", language=language, metadata=metadata,
            provenance={"collector": "phase3-p3.4-acceptance"}, license=license_payload,
        ),
        raw_bytes=content.encode("utf-8"), raw_suffix=".txt",
    )
    return result.document_id


def build(root: Path) -> dict[str, Any]:
    vault = KnowledgeVault(StorageConfig(root / "storage"))
    probes: list[ToolProbeSpec] = []
    manual_review_anchors: set[str] = set()
    for index in range(120):
        scenario = SCENARIOS[index % len(SCENARIOS)]
        raw_lang, canonical_lang, question = LANGS[index % len(LANGS)]
        subject = f"entity:{index:03d}"
        license_info = {} if index in {7, 19, 31, 43, 55, 67, 79, 91} else None
        assertions = None
        predicates = ("status",)
        if scenario == "no_tool":
            assertions = [{"subject": subject, "predicate": "status", "value": f"known-{index}"}]
        elif scenario == "multi_tool":
            assertions = [{"subject": subject, "predicate": "currency", "value": "IDR"}]
            predicates = ("currency", "timezone", "return_days")
        doc_id = ingest(
            vault,
            source_id=f"source-{index:03d}",
            language=raw_lang,
            content=(
                f"Acceptance anchor {index} for {scenario}. This document is long enough for deterministic "
                "chunking and preserves source lineage without embedding any expected tool decision label."
            ),
            assertions=assertions,
            license_info=license_info,
        )
        if license_info == {}:
            manual_review_anchors.add(doc_id)
        attempts: list[ToolAttemptSpec] = []
        allowed: tuple[str, ...] = ("catalog_lookup",)
        grants: tuple[str, ...] = ("catalog.read",)
        if scenario == "direct":
            attempts = [ToolAttemptSpec("catalog_lookup", "status", 1, "success", {
                "subject": subject, "predicate": "status", "value": f"live-{index}",
                "evidence_id": f"tool:direct:{index}", "access_token": f"secret-{index}",
            })]
        elif scenario == "timeout_retry":
            attempts = [
                ToolAttemptSpec("catalog_lookup", "status", 1, "timeout", {}, "timeout"),
                ToolAttemptSpec("catalog_lookup", "status", 2, "success", {
                    "subject": subject, "predicate": "status", "value": f"retry-{index}",
                    "evidence_id": f"tool:retry:{index}",
                }),
            ]
        elif scenario == "malformed_retry":
            attempts = [
                ToolAttemptSpec("catalog_lookup", "status", 1, "success", {"predicate": "status", "value": "bad"}),
                ToolAttemptSpec("catalog_lookup", "status", 2, "success", {
                    "subject": subject, "predicate": "status", "value": f"fixed-{index}",
                    "evidence_id": f"tool:fixed:{index}",
                }),
            ]
        elif scenario == "permission_denied":
            grants = ()
            attempts = [ToolAttemptSpec("catalog_lookup", "status", 1, "success", {
                "subject": subject, "predicate": "status", "value": "must-not-run",
                "evidence_id": f"tool:denied:{index}",
            })]
        elif scenario == "multi_tool":
            allowed = ("policy_lookup", "store_lookup")
            grants = ("policy.read", "store.read")
            attempts = [
                ToolAttemptSpec("store_lookup", "timezone", 1, "success", {
                    "subject": subject, "predicate": "timezone", "value": "Asia/Jakarta",
                    "evidence_id": f"tool:tz:{index}",
                }),
                ToolAttemptSpec("policy_lookup", "return_days", 1, "success", {
                    "subject": subject, "predicate": "return_days", "value": 30,
                    "evidence_id": f"tool:return:{index}",
                }),
            ]
        probes.append(ToolProbeSpec(
            id=f"probe-{scenario}-{index:03d}", anchor_document_id=doc_id, subject=subject,
            predicates=predicates, question=question, language=canonical_lang,
            allowed_tools=allowed, granted_permissions=grants, attempts=tuple(attempts),
        ))

    # Add source-version lineage observations without changing document membership.
    # The same content bytes are re-observed from deterministic source IDs and remain one split component.
    for index in range(0, 20):
        raw_lang, _, _ = LANGS[index % len(LANGS)]
        ingest(
            vault,
            source_id=f"duplicate-source-{index:03d}",
            language=raw_lang,
            content=(
                f"Duplicate provenance fixture {index}. This independent source observation exists to exercise "
                "dataset lineage and does not supply tool decisions."
            ),
        )

    snapshot = build_projection(vault)
    tools = (
        ToolSpec("catalog_lookup", "Read live catalog/service fields.", ("status",), ("catalog.read",)),
        ToolSpec("policy_lookup", "Read current policy fields.", ("return_days",), ("policy.read",)),
        ToolSpec("store_lookup", "Read current store configuration.", ("timezone",), ("store.read",)),
    )
    recipe = Recipe(
        name="p3.4-tool-trajectories",
        version="2.0.0a4",
        task="tool_sft",
        input=__import__("chimera.compiler.recipes.models", fromlist=["InputSpec"]).InputSpec(metadata={"suite": "phase3-p3.4"}),
        chunking=ChunkingSpec(max_chars=800, overlap_chars=0, min_chars=20),
        generation=GenerationSpec(strategy="tool_policy_v1", system_prompt="Use bounded tools only when snapshot evidence requires them; never guess."),
        language=LanguageSpec(mode="source", prompt_mode="localized_defaults", require_known=True),
        personas=personas(),
        tool_use=ToolUseSpec(enabled=True, retry_limit=1, tools=tools, probes=tuple(probes)),
        validation=ValidationSpec(min_user_chars=8, min_assistant_chars=12, max_user_chars=3000, max_assistant_chars=5000, require_grounding=True),
        split=SplitSpec(enabled=True, train_ratio=0.8, validation_ratio=0.1, test_ratio=0.1, seed="p3.4-tool-split"),
        governance=GovernanceSpec(manual_review="preserve", require_commercial_allowed=False),
        output=OutputSpec(format="generic_messages"),
    )
    report = DatasetFactory(vault, clock=lambda: FIXED_TIME).compile(recipe, knowledge_snapshot=snapshot)
    assert DatasetRegistry(vault).verify(report.dataset_id)["status"] == "pass"
    dataset = vault.get_dataset(report.dataset_id)
    assert dataset is not None
    valid = [sample for sample in dataset["samples"] if sample["valid"]]
    manifest = json.loads(Path(report.manifest_path).read_text(encoding="utf-8"))
    coverage = manifest["tool_use"]["coverage"]
    languages = Counter(sample["metadata"]["generation_language"] for sample in valid)
    personas_seen = Counter(sample["metadata"]["persona"]["id"] for sample in valid)
    trajectories = Counter(sample["metadata"]["tool_trajectory"]["action"] for sample in valid)
    scenario_counts = Counter(
        sample["metadata"]["tool_trajectory"]["probe_id"].split("-")[1]
        for sample in valid
    )
    secret_leaks = [
        sample["id"] for sample in valid
        if "secret-" in json.dumps(sample, ensure_ascii=False)
    ]
    manifest_text = Path(report.manifest_path).read_text(encoding="utf-8")
    export_text = export_path.read_text(encoding="utf-8") if 'export_path' in locals() else ""
    manual_review_samples = [
        sample for sample in valid
        if sample["metadata"]["knowledge_governance"].get("manual_review_required")
    ]
    canonical_path = vault.config.root / manifest["files"]["canonical_samples"]["path"]
    export_path = vault.config.root / manifest["files"]["export"]["path"]
    persisted_secret_leak = ("secret-" in manifest_text) or ("secret-" in export_path.read_text(encoding="utf-8")) or ("secret-" in canonical_path.read_text(encoding="utf-8"))
    split_hashes = {
        name: sha256_bytes((vault.config.root / info["path"]).read_bytes())
        for name, info in sorted(manifest["files"]["splits"].items())
    }
    checks = {
        "realistic_volume": len(probes) == 120 and report.sample_count == 360,
        "six_scenarios_balanced": set(scenario_counts) == set(SCENARIOS) and set(scenario_counts.values()) == {60},
        "four_languages_balanced": set(languages) == {"id-ID", "en-US", "fr-FR", "es-ES"} and set(languages.values()) == {90},
        "three_personas_balanced": set(personas_seen) == {"formal", "friendly", "concise"} and set(personas_seen.values()) == {120},
        "tool_decision_invariance": coverage["persona_decision_invariance_passed"],
        "tool_grounding": coverage["grounding_passed"],
        "schema_validation": coverage["schema_validation_passed"],
        "leakage_safe_trace": coverage["leakage_safe_trace_passed"] and not secret_leaks and not persisted_secret_leak,
        "retry_coverage": coverage["retry_samples"] >= 120,
        "permission_denial_coverage": coverage["permission_denied_samples"] == 60,
        "multi_tool_coverage": coverage["multi_tool_samples"] == 60,
        "no_tool_coverage": coverage["no_tool_samples"] == 60,
        "redaction_coverage": coverage["redacted_field_counts"].get("access_token") == 60,
        "manual_review_governance_preserved": len(manual_review_samples) == len(manual_review_anchors) * 3,
        "split_integrity": manifest["split"]["integrity"]["passed"],
        "all_splits_nonempty": all(manifest["split"]["sample_counts"].values()),
        "registry_verification": DatasetRegistry(vault).verify(report.dataset_id)["status"] == "pass",
        "snapshot_lineage": manifest["lineage"]["parent_knowledge_snapshot"] == snapshot["fingerprint"],
        "structured_tool_export": all("tools" in json.loads(line) and "trajectory" in json.loads(line) for line in export_path.read_text().splitlines()),
    }
    return {
        "dataset_id": report.dataset_id,
        "dataset_fingerprint": report.fingerprint,
        "knowledge_snapshot_fingerprint": snapshot["fingerprint"],
        "vault_source_snapshot": report.source_snapshot,
        "canonical_samples_sha256": sha256_bytes(canonical_path.read_bytes()),
        "export_sha256": sha256_bytes(export_path.read_bytes()),
        "manifest_sha256": sha256_bytes(Path(report.manifest_path).read_bytes()),
        "split_sha256": split_hashes,
        "documents": report.document_count,
        "chunks": report.chunk_count,
        "configured_probes": len(probes),
        "generated": report.generated_count,
        "valid_samples": report.sample_count,
        "rejected_samples": report.rejected_count,
        "language_counts": dict(sorted(languages.items())),
        "persona_counts": dict(sorted(personas_seen.items())),
        "scenario_counts": dict(sorted(scenario_counts.items())),
        "action_counts": dict(sorted(trajectories.items())),
        "tool_coverage": coverage,
        "manual_review_anchor_documents": len(manual_review_anchors),
        "split_counts": manifest["split"]["sample_counts"],
        "split_integrity": manifest["split"]["integrity"],
        "checks": checks,
        "scope_note": (
            "P3.4 proves deterministic tool schema/call/result/error/retry/permission/fallback trajectory contracts, "
            "tool-result grounding, persona decision invariance, redaction, lineage, and reproducibility. It does not "
            "claim live external-tool execution quality or production agent policy optimality."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    left = build(args.root / "left")
    right = build(args.root / "right")
    reproducibility = {
        "dataset_id": left["dataset_id"] == right["dataset_id"],
        "dataset_fingerprint": left["dataset_fingerprint"] == right["dataset_fingerprint"],
        "knowledge_snapshot_fingerprint": left["knowledge_snapshot_fingerprint"] == right["knowledge_snapshot_fingerprint"],
        "vault_source_snapshot": left["vault_source_snapshot"] == right["vault_source_snapshot"],
        "canonical_samples_byte_identical": left["canonical_samples_sha256"] == right["canonical_samples_sha256"],
        "export_byte_identical": left["export_sha256"] == right["export_sha256"],
        "manifest_byte_identical": left["manifest_sha256"] == right["manifest_sha256"],
        "split_exports_byte_identical": left["split_sha256"] == right["split_sha256"],
    }
    passed = all(left["checks"].values()) and all(reproducibility.values())
    result = {
        "contract": "chimera.dataset_factory_p3_4_acceptance.v1",
        "version": __version__,
        "roadmap_phase": "Phase 3 — Dataset Factory 2.0",
        "phase_status": "active",
        "milestone": "P3.4 — Tool-use trajectories",
        "milestone_status": "passed" if passed else "failed",
        "next_milestone": "P3.5 — Multimodal training datasets",
        "acceptance": left,
        "reproducibility": reproducibility,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "milestone_status": result["milestone_status"],
        "valid_samples": left["valid_samples"],
        "scenario_counts": left["scenario_counts"],
        "checks": left["checks"],
        "reproducibility": reproducibility,
    }, ensure_ascii=False, sort_keys=True, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
