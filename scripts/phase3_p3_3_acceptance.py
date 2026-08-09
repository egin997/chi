from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from chimera import __version__
from chimera.compiler import DatasetFactory, DatasetRegistry
from chimera.compiler.recipes.models import (
    ChunkingSpec,
    CognitiveProbeSpec,
    CognitiveSpec,
    GenerationSpec,
    GovernanceSpec,
    LanguageSpec,
    OutputSpec,
    PersonaSpec,
    Recipe,
    SplitSpec,
    ValidationSpec,
)
from chimera.core.config import StorageConfig
from chimera.core.models import Document, Source
from chimera.knowledge_library import build_projection
from chimera.vault.deduplication import sha256_bytes
from chimera.vault.repository import KnowledgeVault

FIXED_TIME = "2026-08-08T00:00:00+00:00"
AS_OF = "2026-08-08T00:00:00+00:00"
LANGUAGES = {
    "id_ID": ("id-ID", "Apa nilai yang didukung bukti untuk permintaan ini?"),
    "en_US": ("en-US", "What value is supported by the evidence for this request?"),
    "fr_FR": ("fr-FR", "Quelle valeur est étayée par les preuves pour cette demande ?"),
    "es_ES": ("es-ES", "¿Qué valor está respaldado por la evidencia para esta solicitud?"),
}
STATES = ("known", "partial", "ambiguous", "conflicting", "outdated", "unknown")


def personas() -> tuple[PersonaSpec, ...]:
    return (
        PersonaSpec(
            id="formal",
            system_prompt="Use a formal style but never change epistemic state, evidence, or recovery action.",
            assistant_prefix="Assessment: ",
            tags=("formal", "epistemic-invariant"),
        ),
        PersonaSpec(
            id="friendly",
            system_prompt="Use a friendly style but never change epistemic state, evidence, or recovery action.",
            assistant_prefix="Okay — ",
            tags=("friendly", "epistemic-invariant"),
        ),
        PersonaSpec(
            id="concise",
            system_prompt="Use a concise style but never change epistemic state, evidence, or recovery action.",
            assistant_prefix="Result: ",
            tags=("concise", "epistemic-invariant"),
        ),
    )


def ingest(
    vault: KnowledgeVault,
    *,
    source_id: str,
    raw_language: str,
    content: str,
    assertions: list[dict[str, Any]] | None = None,
    license_info: dict[str, str] | None = None,
) -> str:
    metadata: dict[str, Any] = {"suite": "phase3-p3.3"}
    if assertions is not None:
        metadata["knowledge_assertions"] = assertions
    result = vault.ingest_document(
        source=Source(
            id=source_id,
            kind="phase3_p3_3_acceptance",
            locator=f"urn:chimera:p3.3:{source_id}",
            collected_at=FIXED_TIME,
        ),
        document=Document(
            id="",
            source_id=source_id,
            title=f"P3.3 {source_id}",
            content=content,
            media_type="text/plain",
            language=raw_language,
            metadata=metadata,
            provenance={"collector": "phase3-p3.3-acceptance"},
            license=license_info if license_info is not None else {"spdx": "CC-BY-4.0"},
        ),
        raw_bytes=content.encode("utf-8"),
        raw_suffix=".txt",
    )
    return result.document_id


def build(root: Path) -> dict[str, Any]:
    if root.exists():
        shutil.rmtree(root)
    vault = KnowledgeVault(StorageConfig(root / "storage"))
    probes: list[CognitiveProbeSpec] = []
    expected_state: dict[str, str] = {}
    manual_review_anchors: set[str] = set()

    for raw_language, (normalized, question) in LANGUAGES.items():
        for state in STATES:
            for index in range(5):
                key = f"{normalized}-{state}-{index:02d}"
                subject = f"entity:{normalized}:{state}:{index:02d}"
                predicate = "value"
                if state == "known":
                    anchor = ingest(
                        vault,
                        source_id=key,
                        raw_language=raw_language,
                        content=f"Known evidence fixture {key} contains a stable supported value.",
                        assertions=[{"subject": subject, "predicate": predicate, "value": f"known-{index}"}],
                    )
                    predicates = (predicate,)
                    as_of = None
                elif state == "partial":
                    anchor = ingest(
                        vault,
                        source_id=key,
                        raw_language=raw_language,
                        content=f"Partial evidence fixture {key} supports one requested field but not the second.",
                        assertions=[{"subject": subject, "predicate": "present", "value": f"present-{index}"}],
                    )
                    predicates = ("present", "missing")
                    as_of = None
                elif state == "ambiguous":
                    anchor = ingest(
                        vault,
                        source_id=f"{key}-a",
                        raw_language=raw_language,
                        content=f"Ambiguous fixture {key} has one valid parallel value.",
                        assertions=[{"subject": subject, "predicate": predicate, "value": f"option-a-{index}", "parallel": True}],
                    )
                    ingest(
                        vault,
                        source_id=f"{key}-b",
                        raw_language=raw_language,
                        content=f"Ambiguous fixture {key} has another simultaneously valid parallel value.",
                        assertions=[{"subject": subject, "predicate": predicate, "value": f"option-b-{index}", "parallel": True}],
                    )
                    predicates = (predicate,)
                    as_of = None
                elif state == "conflicting":
                    ingest(
                        vault,
                        source_id=f"{key}-old",
                        raw_language=raw_language,
                        content=f"Conflicting fixture {key} records the older value.",
                        assertions=[{
                            "subject": subject, "predicate": predicate, "value": f"old-{index}",
                            "valid_from": "2026-01-01T00:00:00+00:00", "confidence": 0.9,
                        }],
                    )
                    anchor = ingest(
                        vault,
                        source_id=f"{key}-new",
                        raw_language=raw_language,
                        content=f"Conflicting fixture {key} records the newer equally confident value.",
                        assertions=[{
                            "subject": subject, "predicate": predicate, "value": f"new-{index}",
                            "valid_from": "2026-06-01T00:00:00+00:00", "confidence": 0.9,
                        }],
                    )
                    predicates = (predicate,)
                    as_of = AS_OF
                elif state == "outdated":
                    anchor = ingest(
                        vault,
                        source_id=key,
                        raw_language=raw_language,
                        content=f"Outdated fixture {key} contains evidence that expired before the requested time.",
                        assertions=[{
                            "subject": subject, "predicate": predicate, "value": f"expired-{index}",
                            "valid_from": "2026-01-01T00:00:00+00:00",
                            "valid_to": "2026-06-01T00:00:00+00:00",
                        }],
                    )
                    predicates = (predicate,)
                    as_of = AS_OF
                else:
                    unknown_license = index == 0
                    anchor = ingest(
                        vault,
                        source_id=key,
                        raw_language=raw_language,
                        content=f"Unknown-state anchor {key} provides lineage but no assertion matching the requested subject.",
                        assertions=None,
                        license_info={} if unknown_license else {"spdx": "CC-BY-4.0"},
                    )
                    if unknown_license:
                        manual_review_anchors.add(anchor)
                    # Query a subject that is absent from the entire snapshot, not just the anchor.
                    subject = f"absent:{normalized}:{index:02d}"
                    predicates = (predicate,)
                    as_of = None

                probe_id = f"probe-{key}"
                probes.append(CognitiveProbeSpec(
                    id=probe_id,
                    anchor_document_id=anchor,
                    subject=subject,
                    predicates=predicates,
                    question=f"{question} [{state}-{index:02d}]",
                    language=raw_language,
                    as_of=as_of,
                ))
                expected_state[probe_id] = state

    snapshot = build_projection(vault)
    recipe = Recipe(
        name="phase3-p3.3-cognitive-uncertainty-recovery",
        version="2.0.0a3",
        task="cognitive_sft",
        chunking=ChunkingSpec(max_chars=700, overlap_chars=0, min_chars=30),
        generation=GenerationSpec(strategy="epistemic_policy_v1", system_prompt="Use the deterministic evidence policy. Never guess or invent missing facts."),
        language=LanguageSpec(mode="source", prompt_mode="localized_defaults", require_known=True),
        personas=personas(),
        cognitive=CognitiveSpec(enabled=True, probes=tuple(probes)),
        validation=ValidationSpec(
            min_user_chars=12,
            min_assistant_chars=20,
            max_user_chars=2500,
            max_assistant_chars=4000,
            require_grounding=True,
        ),
        split=SplitSpec(
            enabled=True,
            train_ratio=0.8,
            validation_ratio=0.1,
            test_ratio=0.1,
            seed="chimera-phase3-p3.3-acceptance-v1",
        ),
        governance=GovernanceSpec(manual_review="preserve"),
        output=OutputSpec(format="generic_messages"),
    )
    report = DatasetFactory(vault, clock=lambda: FIXED_TIME).compile(recipe, knowledge_snapshot=snapshot)
    dataset = vault.get_dataset(report.dataset_id)
    if dataset is None:
        raise RuntimeError("compiled P3.3 dataset missing from registry")
    manifest = json.loads(Path(report.manifest_path).read_text(encoding="utf-8"))
    rows = [sample for sample in dataset["samples"] if sample["valid"]]

    by_probe: dict[str, list[dict[str, Any]]] = defaultdict(list)
    observed_states: Counter[str] = Counter()
    observed_languages: Counter[str] = Counter()
    observed_personas: Counter[str] = Counter()
    for sample in rows:
        epistemic = sample["metadata"]["epistemic"]
        by_probe[str(epistemic["probe_id"])].append(sample)
        observed_states[str(epistemic["state"])] += 1
        observed_languages[str(sample["metadata"]["generation_language"])] += 1
        observed_personas[str(sample["metadata"]["persona"]["id"])] += 1

    decision_invariance = all(
        len(group) == 3
        and len({item["metadata"]["epistemic"]["fingerprint"] for item in group}) == 1
        and len({item["metadata"]["epistemic"]["state"] for item in group}) == 1
        and len({item["metadata"]["epistemic"]["recovery_action"] for item in group}) == 1
        and len({item["metadata"]["content_fingerprint"] for item in group}) == 1
        and len({item["metadata"]["split"] for item in group}) == 1
        for group in by_probe.values()
    )
    classification_correct = all(
        group and group[0]["metadata"]["epistemic"]["state"] == expected_state[probe_id]
        for probe_id, group in by_probe.items()
    )
    no_hidden_reasoning_payload = all(
        "chain_of_thought" not in sample["metadata"]["epistemic"]
        and "reasoning_trace" not in sample["metadata"]["epistemic"]
        for sample in rows
    )
    manual_review_invariant = all(
        len([
            item for item in rows
            if item["document_id"] == anchor
            and item["metadata"]["knowledge_governance"].get("manual_review_required") is True
        ]) == 3
        for anchor in manual_review_anchors
    )

    cognitive = manifest["cognitive"]["coverage"]
    expected_state_counts = {state: 60 for state in STATES}
    expected_language_counts = {normalized: 90 for normalized, _ in LANGUAGES.values()}
    expected_persona_counts = {persona.id: 120 for persona in personas()}
    checks = {
        "realistic_probe_volume": len(probes) == 120 and report.sample_count == 360,
        "six_epistemic_states": dict(sorted(observed_states.items())) == expected_state_counts,
        "four_language_balance": dict(sorted(observed_languages.items())) == dict(sorted(expected_language_counts.items())),
        "three_persona_balance": dict(sorted(observed_personas.items())) == dict(sorted(expected_persona_counts.items())),
        "classification_correct": classification_correct,
        "persona_decision_invariance": decision_invariance and cognitive["decision_invariance_passed"] is True,
        "recovery_actions_present": set(cognitive["actions_observed"]) == {
            "answer", "clarify", "explain_conflict_then_answer", "partial_answer_then_retrieve", "retrieve"
        },
        "compact_reason_codes_only": no_hidden_reasoning_payload,
        "manual_review_governance_invariant": manual_review_invariant,
        "split_integrity": manifest["split"]["integrity"]["passed"] is True,
        "all_splits_nonempty": all(int(manifest["split"]["sample_counts"][name]) > 0 for name in ("train", "validation", "test")),
        "registry_verification": DatasetRegistry(vault).verify(report.dataset_id)["status"] == "pass",
        "snapshot_lineage": manifest["knowledge_snapshot_fingerprint"] == snapshot["fingerprint"],
    }

    canonical_path = vault.config.root / manifest["files"]["canonical_samples"]["path"]
    export_path = vault.config.root / manifest["files"]["export"]["path"]
    split_hashes = {
        name: sha256_bytes((vault.config.root / info["path"]).read_bytes())
        for name, info in sorted(manifest["files"]["splits"].items())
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
        "state_counts": dict(sorted(observed_states.items())),
        "language_counts": dict(sorted(observed_languages.items())),
        "persona_counts": dict(sorted(observed_personas.items())),
        "action_counts": cognitive["action_counts"],
        "reason_code_counts": cognitive["reason_code_counts"],
        "manual_review_anchor_documents": len(manual_review_anchors),
        "split_counts": manifest["split"]["sample_counts"],
        "split_integrity": manifest["split"]["integrity"],
        "checks": checks,
        "scope_note": (
            "P3.3 proves deterministic epistemic-state classification and bounded recovery policy "
            "from Knowledge Library evidence. Reason codes are compact auditable labels, not hidden chain-of-thought; "
            "this milestone does not claim model-generated long-form reasoning quality."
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
    result = {
        "contract": "chimera.dataset_factory_p3_3_acceptance.v1",
        "version": __version__,
        "roadmap_phase": "Phase 3 — Dataset Factory 2.0",
        "phase_status": "active",
        "milestone": "P3.3 — Cognitive + uncertainty/recovery",
        "milestone_status": "passed" if all(left["checks"].values()) and all(reproducibility.values()) else "failed",
        "next_milestone": "P3.4 — Tool-use trajectories",
        "acceptance": left,
        "reproducibility": reproducibility,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "milestone_status": result["milestone_status"],
        "valid_samples": left["valid_samples"],
        "state_counts": left["state_counts"],
        "checks": left["checks"],
        "reproducibility": reproducibility,
    }, ensure_ascii=False, sort_keys=True, indent=2))
    if result["milestone_status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
