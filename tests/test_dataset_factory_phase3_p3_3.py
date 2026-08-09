from __future__ import annotations

import json
from pathlib import Path

import pytest

from chimera.compiler import DatasetFactory
from chimera.compiler.cognitive import evaluate_probe
from chimera.compiler.recipes import recipe_from_mapping
from chimera.compiler.recipes.models import (
    ChunkingSpec,
    CognitiveProbeSpec,
    CognitiveSpec,
    GenerationSpec,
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
from chimera.vault.repository import KnowledgeVault

FIXED_TIME = "2026-08-08T00:00:00+00:00"


def make_vault(root: Path) -> KnowledgeVault:
    return KnowledgeVault(StorageConfig(root / "storage"))


def ingest(
    vault: KnowledgeVault,
    *,
    source_id: str,
    content: str,
    assertions: list[dict] | None = None,
    language: str = "en_US",
) -> str:
    source = Source(
        id=source_id,
        kind="p3_3_fixture",
        locator=f"urn:p3.3:{source_id}",
        collected_at=FIXED_TIME,
    )
    metadata = {"suite": "p3.3"}
    if assertions is not None:
        metadata["knowledge_assertions"] = assertions
    outcome = vault.ingest_document(
        source=source,
        document=Document(
            id="",
            source_id=source_id,
            title=f"Cognitive fixture {source_id}",
            content=content,
            media_type="text/plain",
            language=language,
            metadata=metadata,
            provenance={"collector": "phase3-p3.3-test"},
            license={"spdx": "CC-BY-4.0"},
        ),
        raw_bytes=content.encode("utf-8"),
        raw_suffix=".txt",
    )
    return outcome.document_id


def personas() -> tuple[PersonaSpec, ...]:
    return (
        PersonaSpec(
            id="formal",
            system_prompt="Use a formal style. Do not alter evidence state or recovery policy.",
            assistant_prefix="Assessment: ",
            tags=("formal",),
        ),
        PersonaSpec(
            id="friendly",
            system_prompt="Use a friendly style. Do not alter evidence state or recovery policy.",
            assistant_prefix="Okay — ",
            tags=("friendly",),
        ),
    )


def build_fixture(root: Path):
    vault = make_vault(root)
    known = ingest(
        vault,
        source_id="known",
        content="The account plan is Pro and this statement is evidence for the plan field.",
        assertions=[{"subject": "account:1", "predicate": "plan", "value": "Pro"}],
    )
    partial = ingest(
        vault,
        source_id="partial",
        content="The store currency is IDR; no timezone assertion is present in the snapshot fixture.",
        assertions=[{"subject": "store:1", "predicate": "currency", "value": "IDR"}],
        language="id_ID",
    )
    ambiguous_a = ingest(
        vault,
        source_id="ambiguous-a",
        content="The product can be sold through the online channel as one valid parallel option.",
        assertions=[{
            "subject": "product:1", "predicate": "channel", "value": "online", "parallel": True,
        }],
        language="fr_FR",
    )
    ingest(
        vault,
        source_id="ambiguous-b",
        content="The product can be sold through the retail channel as another valid parallel option.",
        assertions=[{
            "subject": "product:1", "predicate": "channel", "value": "retail", "parallel": True,
        }],
        language="fr_FR",
    )
    ingest(
        vault,
        source_id="price-old",
        content="The historical price is 100 before the later price observation.",
        assertions=[{
            "subject": "product:2", "predicate": "price", "value": 100,
            "valid_from": "2026-01-01T00:00:00+00:00", "confidence": 0.9,
        }],
        language="es_ES",
    )
    conflicting = ingest(
        vault,
        source_id="price-new",
        content="The later price is 120 and is the more recent equally confident observation.",
        assertions=[{
            "subject": "product:2", "predicate": "price", "value": 120,
            "valid_from": "2026-06-01T00:00:00+00:00", "confidence": 0.9,
        }],
        language="es_ES",
    )
    outdated = ingest(
        vault,
        source_id="outdated",
        content="The old return window was 30 days but this assertion expires before August.",
        assertions=[{
            "subject": "policy:1", "predicate": "return_days", "value": 30,
            "valid_from": "2026-01-01T00:00:00+00:00",
            "valid_to": "2026-06-01T00:00:00+00:00",
        }],
    )
    unknown = ingest(
        vault,
        source_id="unknown-anchor",
        content="This anchor document exists only to give the bounded unknown probe dataset lineage.",
    )
    snapshot = build_projection(vault)
    probes = (
        CognitiveProbeSpec("known", known, "account:1", ("plan",), "What is the account plan?", "en_US"),
        CognitiveProbeSpec("partial", partial, "store:1", ("currency", "timezone"), "Apa mata uang dan zona waktu toko?", "id_ID"),
        CognitiveProbeSpec("ambiguous", ambiguous_a, "product:1", ("channel",), "Quel est le canal unique du produit ?", "fr_FR"),
        CognitiveProbeSpec(
            "conflicting", conflicting, "product:2", ("price",), "¿Cuál es el precio actual?", "es_ES",
            "2026-08-08T00:00:00+00:00",
        ),
        CognitiveProbeSpec(
            "outdated", outdated, "policy:1", ("return_days",), "What is the current return window?", "en_US",
            "2026-08-08T00:00:00+00:00",
        ),
        CognitiveProbeSpec("unknown", unknown, "service:missing", ("sla",), "What is the service SLA?", "en_US"),
    )
    recipe = Recipe(
        name="p3.3-cognitive",
        version="2.0.0a3",
        task="cognitive_sft",
        chunking=ChunkingSpec(max_chars=700, overlap_chars=0, min_chars=20),
        generation=GenerationSpec(strategy="epistemic_policy_v1", system_prompt="Use the supplied epistemic policy; never guess."),
        language=LanguageSpec(mode="source", prompt_mode="localized_defaults", require_known=True),
        personas=personas(),
        cognitive=CognitiveSpec(enabled=True, probes=probes),
        validation=ValidationSpec(
            min_user_chars=8,
            min_assistant_chars=12,
            max_user_chars=2000,
            max_assistant_chars=3000,
            require_grounding=True,
        ),
        split=SplitSpec(
            enabled=True,
            train_ratio=0.6,
            validation_ratio=0.2,
            test_ratio=0.2,
            seed="p3.3-split",
        ),
        output=OutputSpec(format="generic_messages"),
    )
    return vault, snapshot, recipe


def test_epistemic_engine_classifies_six_states(tmp_path: Path) -> None:
    _, snapshot, recipe = build_fixture(tmp_path)
    decisions = {probe.id: evaluate_probe(snapshot, probe) for probe in recipe.cognitive.probes}
    assert {key: item.state for key, item in decisions.items()} == {
        "known": "known",
        "partial": "partial",
        "ambiguous": "ambiguous",
        "conflicting": "conflicting",
        "outdated": "outdated",
        "unknown": "unknown",
    }
    assert decisions["known"].recovery_action == "answer"
    assert decisions["partial"].recovery_action == "partial_answer_then_retrieve"
    assert decisions["ambiguous"].recovery_action == "clarify"
    assert decisions["conflicting"].recovery_action == "explain_conflict_then_answer"
    assert decisions["outdated"].recovery_action == "retrieve"
    assert decisions["unknown"].recovery_action == "retrieve"
    assert dict(decisions["conflicting"].selected_values)["price"] == ("120",)


def test_cognitive_dataset_persona_does_not_change_epistemic_decision(tmp_path: Path) -> None:
    vault, snapshot, recipe = build_fixture(tmp_path)
    report = DatasetFactory(vault, clock=lambda: FIXED_TIME).compile(recipe, knowledge_snapshot=snapshot)
    dataset = vault.get_dataset(report.dataset_id)
    assert dataset is not None
    valid = [sample for sample in dataset["samples"] if sample["valid"]]
    assert len(valid) == 12
    by_probe: dict[str, list[dict]] = {}
    for sample in valid:
        epistemic = sample["metadata"]["epistemic"]
        by_probe.setdefault(epistemic["probe_id"], []).append(sample)
    assert set(by_probe) == {"known", "partial", "ambiguous", "conflicting", "outdated", "unknown"}
    for group in by_probe.values():
        assert len(group) == 2
        assert len({item["metadata"]["epistemic"]["fingerprint"] for item in group}) == 1
        assert len({item["metadata"]["content_fingerprint"] for item in group}) == 1
        assert len({item["metadata"]["persona"]["id"] for item in group}) == 2
        assert len({item["metadata"]["split"] for item in group}) == 1

    manifest = json.loads(Path(report.manifest_path).read_text(encoding="utf-8"))
    coverage = manifest["cognitive"]["coverage"]
    assert coverage["decision_invariance_passed"] is True
    assert coverage["probe_count"] == 6
    assert set(coverage["states_observed"]) == {
        "known", "partial", "ambiguous", "conflicting", "outdated", "unknown"
    }
    assert manifest["split"]["integrity"]["passed"] is True


def test_temporal_boundary_is_half_open_for_cognitive_probe(tmp_path: Path) -> None:
    vault = make_vault(tmp_path)
    anchor = ingest(
        vault,
        source_id="boundary",
        content="A bounded temporal assertion exists only until the exact boundary instant.",
        assertions=[{
            "subject": "policy:boundary", "predicate": "status", "value": "legacy",
            "valid_from": "2026-01-01T00:00:00+00:00",
            "valid_to": "2026-06-01T00:00:00+00:00",
        }],
    )
    snapshot = build_projection(vault)
    before = CognitiveProbeSpec(
        "before", anchor, "policy:boundary", ("status",), "Status before boundary?", "en",
        "2026-05-31T23:59:59+00:00",
    )
    at = CognitiveProbeSpec(
        "at", anchor, "policy:boundary", ("status",), "Status at boundary?", "en",
        "2026-06-01T00:00:00+00:00",
    )
    assert evaluate_probe(snapshot, before).state == "known"
    assert evaluate_probe(snapshot, at).state == "outdated"


def test_cognitive_loader_and_anchor_boundary_fail_closed(tmp_path: Path) -> None:
    vault, snapshot, _ = build_fixture(tmp_path)
    anchor = snapshot["documents"][0]["id"]
    loaded = recipe_from_mapping({
        "name": "loader-p3.3",
        "version": "1",
        "task": "cognitive_sft",
        "generation": {"strategy": "epistemic_policy_v1"},
        "cognitive": {
            "enabled": True,
            "probes": [{
                "id": "probe",
                "anchor_document_id": anchor,
                "subject": "missing:subject",
                "predicates": ["field"],
                "question": "What is the field?",
                "language": "en_US",
            }],
        },
    })
    assert loaded.cognitive.probes[0].language == "en_US"

    outside = Recipe(
        name="outside",
        version="1",
        task="cognitive_sft",
        generation=GenerationSpec(strategy="epistemic_policy_v1"),
        cognitive=CognitiveSpec(enabled=True, probes=(
            CognitiveProbeSpec("bad", "doc-not-in-snapshot", "x", ("y",), "What is y?"),
        )),
    )
    with pytest.raises(ValueError, match="outside selected snapshot membership"):
        DatasetFactory(vault, clock=lambda: FIXED_TIME).compile(outside, knowledge_snapshot=snapshot)


def test_cognitive_release_is_byte_reproducible_across_roots(tmp_path: Path) -> None:
    left_vault, left_snapshot, left_recipe = build_fixture(tmp_path / "left")
    right_vault, right_snapshot, right_recipe = build_fixture(tmp_path / "right")
    left = DatasetFactory(left_vault, clock=lambda: FIXED_TIME).compile(left_recipe, knowledge_snapshot=left_snapshot)
    right = DatasetFactory(right_vault, clock=lambda: FIXED_TIME).compile(right_recipe, knowledge_snapshot=right_snapshot)
    assert left.dataset_id == right.dataset_id
    assert left.fingerprint == right.fingerprint
    assert Path(left.export_path).read_bytes() == Path(right.export_path).read_bytes()
    assert Path(left.manifest_path).read_bytes() == Path(right.manifest_path).read_bytes()


def test_cognitive_conflict_reuses_explicit_supersession_semantics(tmp_path: Path) -> None:
    vault = make_vault(tmp_path)
    anchor = ingest(
        vault,
        source_id="sup-old",
        content="The old support tier is silver and has a higher historical confidence.",
        assertions=[{
            "subject": "support:1", "predicate": "tier", "value": "silver", "confidence": 0.99,
        }],
    )
    first_snapshot = build_projection(vault)
    old_id = next(
        item["id"] for item in first_snapshot["assertions"]
        if item["subject"] == "support:1" and item["predicate"] == "tier"
    )
    new_anchor = ingest(
        vault,
        source_id="sup-new",
        content="The new support tier is gold and explicitly supersedes the silver assertion.",
        assertions=[{
            "subject": "support:1", "predicate": "tier", "value": "gold", "confidence": 0.5,
            "supersedes": [old_id],
        }],
    )
    snapshot = build_projection(vault)
    probe = CognitiveProbeSpec(
        "supersession", new_anchor, "support:1", ("tier",), "What is the support tier?", "en"
    )
    decision = evaluate_probe(snapshot, probe)
    assert decision.state == "conflicting"
    assert dict(decision.selected_values)["tier"] == ("gold",)
    assert "knowledge_library_adjudication_applied" in decision.reason_codes


def test_partial_query_preserves_conflict_recovery_for_supported_subset(tmp_path: Path) -> None:
    vault = make_vault(tmp_path)
    ingest(
        vault,
        source_id="mixed-old",
        content="The older mixed fixture value is alpha.",
        assertions=[{
            "subject": "mixed:1", "predicate": "known_field", "value": "alpha",
            "valid_from": "2026-01-01T00:00:00+00:00", "confidence": 0.9,
        }],
    )
    anchor = ingest(
        vault,
        source_id="mixed-new",
        content="The newer mixed fixture value is beta while another requested field remains absent.",
        assertions=[{
            "subject": "mixed:1", "predicate": "known_field", "value": "beta",
            "valid_from": "2026-06-01T00:00:00+00:00", "confidence": 0.9,
        }],
    )
    snapshot = build_projection(vault)
    probe = CognitiveProbeSpec(
        "mixed", anchor, "mixed:1", ("known_field", "missing_field"),
        "What are both fields?", "en", "2026-08-08T00:00:00+00:00",
    )
    decision = evaluate_probe(snapshot, probe)
    assert decision.state == "partial"
    assert decision.recovery_action == "explain_conflict_then_partial_answer_and_retrieve"
    assert dict(decision.selected_values)["known_field"] == ("beta",)
    assert decision.missing_predicates == ("missing_field",)


def test_cognitive_task_rejects_extractive_generator_contract() -> None:
    bad = Recipe(
        name="bad-generator",
        version="1",
        task="cognitive_sft",
        cognitive=CognitiveSpec(enabled=True, probes=(
            CognitiveProbeSpec("p", "doc", "subject", ("field",), "What is the field?"),
        )),
    )
    with pytest.raises(ValueError, match="epistemic_policy_v1"):
        bad.validate()
