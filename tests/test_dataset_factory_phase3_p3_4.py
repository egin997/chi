from __future__ import annotations

import json
from pathlib import Path

import pytest

from chimera.compiler import DatasetFactory
from chimera.compiler.recipes.models import (
    ChunkingSpec,
    GenerationSpec,
    LanguageSpec,
    OutputSpec,
    PersonaSpec,
    Recipe,
    SplitSpec,
    ToolAttemptSpec,
    ToolProbeSpec,
    ToolSpec,
    ToolUseSpec,
    ValidationSpec,
)
from chimera.compiler.tool_use import evaluate_tool_probe
from chimera.core.config import StorageConfig
from chimera.core.models import Document, Source
from chimera.knowledge_library import build_projection
from chimera.vault.repository import KnowledgeVault

FIXED_TIME = "2026-08-08T00:00:00+00:00"


def make_vault(root: Path) -> KnowledgeVault:
    return KnowledgeVault(StorageConfig(root / "storage"))


def ingest(vault: KnowledgeVault, source_id: str, content: str, *, assertions=None, language="en_US") -> str:
    metadata = {"suite": "p3.4"}
    if assertions is not None:
        metadata["knowledge_assertions"] = assertions
    outcome = vault.ingest_document(
        source=Source(
            id=source_id,
            kind="p3_4_fixture",
            locator=f"urn:p3.4:{source_id}",
            collected_at=FIXED_TIME,
        ),
        document=Document(
            id="",
            source_id=source_id,
            title=f"Tool fixture {source_id}",
            content=content,
            media_type="text/plain",
            language=language,
            metadata=metadata,
            provenance={"collector": "p3.4-test"},
            license={"spdx": "CC-BY-4.0"},
        ),
        raw_bytes=content.encode(),
        raw_suffix=".txt",
    )
    return outcome.document_id


def personas() -> tuple[PersonaSpec, ...]:
    return (
        PersonaSpec(id="formal", system_prompt="Use a formal style; never alter tool decisions.", assistant_prefix="Assessment: "),
        PersonaSpec(id="friendly", system_prompt="Use a friendly style; never alter tool decisions.", assistant_prefix="Okay — "),
    )


def build_fixture(root: Path):
    vault = make_vault(root)
    known = ingest(
        vault,
        "known",
        "The account plan is Pro and is already supported by immutable evidence.",
        assertions=[{"subject": "account:1", "predicate": "plan", "value": "Pro"}],
    )
    lookup = ingest(vault, "lookup", "This anchor requires external lookup evidence.")
    retry = ingest(vault, "retry", "This anchor requires a retry after a timeout.", language="id_ID")
    malformed = ingest(vault, "malformed", "This anchor requires retry after malformed output.", language="fr_FR")
    denied = ingest(vault, "denied", "This anchor requires a permission that is not granted.", language="es_ES")
    multi = ingest(
        vault,
        "multi",
        "The store currency is IDR, while timezone and return policy need tools.",
        assertions=[{"subject": "store:1", "predicate": "currency", "value": "IDR"}],
    )
    snapshot = build_projection(vault)
    tools = (
        ToolSpec("catalog_lookup", "Read catalog/account fields.", ("plan", "status"), ("catalog.read",)),
        ToolSpec("policy_lookup", "Read policy fields.", ("return_days",), ("policy.read",)),
        ToolSpec("store_lookup", "Read store configuration.", ("timezone",), ("store.read",)),
    )
    probes = (
        ToolProbeSpec("known", known, "account:1", ("plan",), "What is the account plan?", "en_US", allowed_tools=("catalog_lookup",), granted_permissions=("catalog.read",)),
        ToolProbeSpec(
            "lookup", lookup, "service:1", ("status",), "What is the current service status?", "en_US",
            allowed_tools=("catalog_lookup",), granted_permissions=("catalog.read",),
            attempts=(ToolAttemptSpec("catalog_lookup", "status", 1, "success", {"subject":"service:1","predicate":"status","value":"online","evidence_id":"tool:status:1","access_token":"SECRET"}),),
        ),
        ToolProbeSpec(
            "retry", retry, "service:2", ("status",), "Apa status layanan saat ini?", "id_ID",
            allowed_tools=("catalog_lookup",), granted_permissions=("catalog.read",),
            attempts=(
                ToolAttemptSpec("catalog_lookup", "status", 1, "timeout", {}, "timeout"),
                ToolAttemptSpec("catalog_lookup", "status", 2, "success", {"subject":"service:2","predicate":"status","value":"healthy","evidence_id":"tool:status:2"}),
            ),
        ),
        ToolProbeSpec(
            "malformed", malformed, "service:3", ("status",), "Quel est le statut du service ?", "fr_FR",
            allowed_tools=("catalog_lookup",), granted_permissions=("catalog.read",),
            attempts=(
                ToolAttemptSpec("catalog_lookup", "status", 1, "success", {"predicate":"status","value":"healthy"}),
                ToolAttemptSpec("catalog_lookup", "status", 2, "success", {"subject":"service:3","predicate":"status","value":"healthy","evidence_id":"tool:status:3"}),
            ),
        ),
        ToolProbeSpec(
            "denied", denied, "service:4", ("status",), "¿Cuál es el estado del servicio?", "es_ES",
            allowed_tools=("catalog_lookup",), granted_permissions=(),
            attempts=(ToolAttemptSpec("catalog_lookup", "status", 1, "success", {"subject":"service:4","predicate":"status","value":"healthy","evidence_id":"tool:status:4"}),),
        ),
        ToolProbeSpec(
            "multi", multi, "store:1", ("currency", "timezone", "return_days"), "What are currency, timezone, and return days?", "en_US",
            allowed_tools=("store_lookup", "policy_lookup"), granted_permissions=("store.read", "policy.read"),
            attempts=(
                ToolAttemptSpec("store_lookup", "timezone", 1, "success", {"subject":"store:1","predicate":"timezone","value":"Asia/Jakarta","evidence_id":"tool:tz:1"}),
                ToolAttemptSpec("policy_lookup", "return_days", 1, "success", {"subject":"store:1","predicate":"return_days","value":30,"evidence_id":"tool:return:1"}),
            ),
        ),
    )
    recipe = Recipe(
        name="p3.4-tool-use",
        version="2.0.0a4",
        task="tool_sft",
        chunking=ChunkingSpec(max_chars=700, overlap_chars=0, min_chars=20),
        generation=GenerationSpec(strategy="tool_policy_v1", system_prompt="Use tools only when evidence requires them."),
        language=LanguageSpec(mode="source", prompt_mode="localized_defaults", require_known=True),
        personas=personas(),
        tool_use=ToolUseSpec(enabled=True, retry_limit=1, tools=tools, probes=probes),
        validation=ValidationSpec(min_user_chars=8, min_assistant_chars=12, max_user_chars=2000, max_assistant_chars=4000, require_grounding=True),
        split=SplitSpec(enabled=True, train_ratio=0.6, validation_ratio=0.2, test_ratio=0.2, seed="p3.4-split"),
        output=OutputSpec(format="generic_messages"),
    )
    return vault, snapshot, recipe


def test_tool_policy_derives_no_tool_and_tool_actions(tmp_path: Path) -> None:
    _, snapshot, recipe = build_fixture(tmp_path)
    decisions = {probe.id: evaluate_tool_probe(snapshot, recipe.tool_use, probe) for probe in recipe.tool_use.probes}
    assert decisions["known"].action == "no_tool_answer"
    assert decisions["lookup"].action == "tool_grounded_answer"
    assert decisions["retry"].action == "retry_then_tool_grounded_answer"
    assert decisions["malformed"].action == "retry_then_tool_grounded_answer"
    assert decisions["denied"].action == "permission_or_capability_fallback"
    assert decisions["multi"].action == "multi_tool_grounded_answer"


def test_permission_denial_prevents_tool_call(tmp_path: Path) -> None:
    _, snapshot, recipe = build_fixture(tmp_path)
    probe = next(item for item in recipe.tool_use.probes if item.id == "denied")
    decision = evaluate_tool_probe(snapshot, recipe.tool_use, probe)
    assert [event["event"] for event in decision.tool_events] == ["permission_denied"]
    assert decision.unresolved_predicates == ("status",)


def test_malformed_and_timeout_retry_are_bounded(tmp_path: Path) -> None:
    _, snapshot, recipe = build_fixture(tmp_path)
    for probe_id in ("retry", "malformed"):
        probe = next(item for item in recipe.tool_use.probes if item.id == probe_id)
        decision = evaluate_tool_probe(snapshot, recipe.tool_use, probe)
        assert sum(event["event"] == "retry" for event in decision.tool_events) == 1
        assert sum(event["event"] == "tool_call" for event in decision.tool_events) == 2


def test_sensitive_result_fields_are_not_persisted(tmp_path: Path) -> None:
    _, snapshot, recipe = build_fixture(tmp_path)
    probe = next(item for item in recipe.tool_use.probes if item.id == "lookup")
    decision = evaluate_tool_probe(snapshot, recipe.tool_use, probe)
    result_event = next(event for event in decision.tool_events if event["event"] == "tool_result")
    assert "access_token" not in result_event["result"]
    assert result_event["redacted_fields"] == ["access_token"]
    assert decision.redacted_fields == ("access_token",)


def test_tool_dataset_persona_invariance_and_grounding(tmp_path: Path) -> None:
    vault, snapshot, recipe = build_fixture(tmp_path)
    report = DatasetFactory(vault, clock=lambda: FIXED_TIME).compile(recipe, knowledge_snapshot=snapshot)
    dataset = vault.get_dataset(report.dataset_id)
    assert dataset is not None
    valid = [sample for sample in dataset["samples"] if sample["valid"]]
    assert len(valid) == 12
    by_probe: dict[str, list[dict]] = {}
    for sample in valid:
        trajectory = sample["metadata"]["tool_trajectory"]
        by_probe.setdefault(trajectory["probe_id"], []).append(sample)
    for group in by_probe.values():
        assert len(group) == 2
        assert len({item["metadata"]["tool_trajectory"]["fingerprint"] for item in group}) == 1
        assert len({item["metadata"]["split"] for item in group}) == 1
        assert len({item["metadata"]["persona"]["id"] for item in group}) == 2
    manifest = json.loads(Path(report.manifest_path).read_text())
    coverage = manifest["tool_use"]["coverage"]
    assert coverage["persona_decision_invariance_passed"] is True
    assert coverage["grounding_passed"] is True
    assert coverage["schema_validation_passed"] is True
    assert coverage["leakage_safe_trace_passed"] is True
    assert coverage["retry_samples"] == 4
    assert coverage["permission_denied_samples"] == 2
    assert coverage["multi_tool_samples"] == 2
    assert coverage["no_tool_samples"] == 2


def test_tool_export_contains_structured_tools_and_trajectory(tmp_path: Path) -> None:
    vault, snapshot, recipe = build_fixture(tmp_path)
    report = DatasetFactory(vault, clock=lambda: FIXED_TIME).compile(recipe, knowledge_snapshot=snapshot)
    rows = [json.loads(line) for line in Path(report.export_path).read_text().splitlines()]
    assert rows
    tool_row = next(row for row in rows if row["metadata"]["tool_trajectory"]["probe_id"] == "lookup")
    assert tool_row["tools"]
    assert any(event["event"] == "tool_call" for event in tool_row["trajectory"])
    assert not any("chain_of_thought" in event for event in tool_row["trajectory"])


def test_tool_sft_rejects_non_generic_output_and_unknown_tools() -> None:
    tool = ToolSpec("lookup", "Lookup.", ("status",))
    probe = ToolProbeSpec("p", "doc", "s", ("status",), "Question text", allowed_tools=("missing",))
    bad = Recipe(
        name="bad", version="1", task="tool_sft",
        generation=GenerationSpec(strategy="tool_policy_v1"),
        tool_use=ToolUseSpec(enabled=True, tools=(tool,), probes=(probe,)),
        output=OutputSpec(format="sharegpt"),
    )
    with pytest.raises(ValueError):
        bad.validate()



def test_sensitive_fixture_fields_do_not_leak_into_manifest_recipe(tmp_path: Path) -> None:
    vault, snapshot, recipe = build_fixture(tmp_path)
    report = DatasetFactory(vault, clock=lambda: FIXED_TIME).compile(recipe, knowledge_snapshot=snapshot)
    manifest_text = Path(report.manifest_path).read_text(encoding="utf-8")
    assert "SECRET" not in manifest_text
    manifest = json.loads(manifest_text)
    attempts = [
        attempt
        for probe in manifest["recipe"]["tool_use"]["probes"]
        if probe["id"] == "lookup"
        for attempt in probe["attempts"]
    ]
    assert attempts[0]["result"] == {
        "subject": "service:1",
        "predicate": "status",
        "value": "online",
        "evidence_id": "tool:status:1",
    }


def test_sensitive_result_field_configuration_fails_closed() -> None:
    with pytest.raises(ValueError, match="sensitive fields"):
        ToolSpec(
            "bad", "Bad schema.", ("status",),
            result_fields=("subject", "predicate", "value", "evidence_id", "access_token"),
        ).validate()


def _rebuild(root: Path):
    vault, snapshot, recipe = build_fixture(root)
    report = DatasetFactory(vault, clock=lambda: FIXED_TIME).compile(recipe, knowledge_snapshot=snapshot)
    manifest = json.loads(Path(report.manifest_path).read_text())
    split_bytes = tuple(
        (vault.config.root / manifest["files"]["splits"][name]["path"]).read_bytes()
        for name in ("train", "validation", "test")
    )
    dataset = vault.get_dataset(report.dataset_id)
    assert dataset is not None
    canonical = (vault.config.root / manifest["files"]["canonical_samples"]["path"]).read_bytes()
    return (
        report.dataset_id,
        report.fingerprint,
        Path(report.export_path).read_bytes(),
        Path(report.manifest_path).read_bytes(),
        canonical,
        split_bytes,
    )


def test_tool_dataset_is_cross_root_byte_reproducible(tmp_path: Path) -> None:
    assert _rebuild(tmp_path / "left") == _rebuild(tmp_path / "right")
