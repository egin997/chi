from __future__ import annotations

import json
from pathlib import Path

import pytest

from chimera.compiler.quality import (
    QualityGateConfig,
    apply_quality_splits,
    leakage_report,
    mixture_coverage,
    quality_report,
    verify_quality_release,
)
from chimera.vault.deduplication import sha256_text


class ToySemanticProvider:
    dimensions = 3

    @property
    def descriptor(self):
        return {"backend": "toy_semantic_fixture_v1", "dimensions": 3}

    @property
    def fingerprint(self):
        return "embedder-toy-semantic-fixture"

    def embed(self, text: str):
        value = text.casefold()
        if "felineconcept" in value or "catconcept" in value:
            return (1.0, 0.0, 0.0)
        if "weatherconcept" in value:
            return (0.0, 1.0, 0.0)
        digest = int(sha256_text(value)[:8], 16)
        return (0.0, 0.0, 1.0 if digest % 2 else -1.0)


def sample(
    sample_id: str,
    *,
    text: str,
    split: str,
    task: str = "instruction_sft",
    document_id: str | None = None,
    content_fingerprint: str | None = None,
):
    document_id = document_id or f"doc-{sample_id}"
    return {
        "release_sample_id": sample_id,
        "id": sample_id,
        "document_id": document_id,
        "task": task,
        "input": {"messages": [{"role": "user", "content": f"question {sample_id}"}]},
        "output": {"messages": [{"role": "assistant", "content": text}]},
        "messages": [
            {"role": "user", "content": f"question {sample_id}"},
            {"role": "assistant", "content": text},
        ],
        "metadata": {
            "split": split,
            "source_ids": [f"src-{sample_id}"],
            "source_languages": ["en-US"],
            "knowledge_snapshot_fingerprint": "kls-fixture",
            "knowledge_governance": {"manual_review_required": False},
            "content_fingerprint": content_fingerprint or sha256_text(text),
            "lineage_group_id": f"lin-{sample_id}",
            "persona": {"id": "none"},
        },
        "fingerprint": sha256_text(sample_id + text),
        "valid": True,
        "validation": {"errors": []},
    }


def test_exact_content_leak_is_detected():
    content = sha256_text("shared factual core")
    rows = [
        sample("a", text="alpha wording", split="train", content_fingerprint=content),
        sample("b", text="beta wording", split="test", content_fingerprint=content),
    ]
    report = leakage_report(rows, QualityGateConfig())
    assert report["passed"] is False
    assert len(report["contamination_group_leaks"]) == 1


def test_near_duplicate_cross_task_leak_is_detected():
    rows = [
        sample("a", text="refund policy allows returns within thirty days with receipt", split="train", task="instruction_sft"),
        sample("b", text="refund policy allows returns within thirty days with the receipt", split="test", task="question_answering"),
    ]
    config = QualityGateConfig(near_threshold=0.8)
    report = leakage_report(rows, config)
    assert report["passed"] is False
    assert report["contamination"]["near_pair_count"] == 1
    assert report["contamination"]["cross_task_near_pairs"] == 1


def test_semantic_provider_detects_lexically_disjoint_leak():
    rows = [
        sample("a", text="felineconcept", split="train", task="instruction_sft"),
        sample("b", text="catconcept", split="validation", task="cognitive_sft"),
        sample("c", text="weatherconcept", split="test"),
    ]
    config = QualityGateConfig(near_threshold=1.0, semantic_threshold=0.99, semantic_enabled=True)
    report = leakage_report(rows, config, semantic_provider=ToySemanticProvider())
    assert report["passed"] is False
    assert report["contamination"]["semantic_pair_count"] == 1
    assert report["contamination"]["cross_task_semantic_pairs"] == 1


def test_global_quality_split_contains_exact_near_and_semantic_components():
    rows = [
        sample("a", text="felineconcept", split="train", task="instruction_sft"),
        sample("b", text="catconcept", split="validation", task="cognitive_sft"),
        sample("c", text="returns are accepted in thirty days with receipt", split="train"),
        sample("d", text="returns are accepted in thirty days with the receipt", split="test"),
    ]
    config = QualityGateConfig(near_threshold=0.8, semantic_threshold=0.99, semantic_enabled=True)
    assigned, _ = apply_quality_splits(rows, config, semantic_provider=ToySemanticProvider())
    assert leakage_report(assigned, config, semantic_provider=ToySemanticProvider())["passed"] is True
    by_id = {row["release_sample_id"]: row for row in assigned}
    assert by_id["a"]["metadata"]["split"] == by_id["b"]["metadata"]["split"]
    assert by_id["c"]["metadata"]["split"] == by_id["d"]["metadata"]["split"]
    assert by_id["a"]["metadata"]["original_split"] == "train"


def test_quality_score_is_structural_and_manual_review_does_not_get_erased():
    row = sample("a", text="grounded answer", split="train")
    row["metadata"]["knowledge_governance"] = {"manual_review_required": True}
    leakage = {"passed": True}
    report = quality_report([row], leakage)
    assert report["release_quality_score"] == 100.0
    assert row["metadata"]["knowledge_governance"]["manual_review_required"] is True
    assert "not a human" in report["scope_note"]


def test_mixture_coverage_tracks_task_language_persona_modality_epistemic_and_tool():
    cognitive = sample("c", text="partial answer", split="train", task="cognitive_sft")
    cognitive["metadata"]["generation_language"] = "id-ID"
    cognitive["metadata"]["persona"] = {"id": "friendly"}
    cognitive["metadata"]["epistemic"] = {"state": "partial"}
    tool = sample("t", text="tool answer", split="test", task="tool_sft")
    tool["metadata"]["generation_language"] = "en-US"
    tool["metadata"]["persona"] = {"id": "formal"}
    tool["metadata"]["tool_trajectory"] = {"action": "grounded_answer"}
    media = sample("m", text="caption", split="validation", task="visual_qa")
    media["metadata"]["modality"] = "vision"
    coverage = mixture_coverage([cognitive, tool, media])
    assert coverage["task_counts"]["cognitive_sft"] == 1
    assert coverage["language_counts"]["id-ID"] == 1
    assert coverage["persona_counts"]["friendly"] == 1
    assert coverage["modality_counts"]["vision"] == 1
    assert coverage["epistemic_state_counts"]["partial"] == 1
    assert coverage["tool_action_counts"]["grounded_answer"] == 1


def test_verify_quality_release_detects_tamper_and_path_escape(tmp_path: Path):
    root = tmp_path / "release-root"
    bundle = root / "bundle"
    bundle.mkdir(parents=True)
    samples = bundle / "samples.jsonl"
    samples.write_text('{"x":1}\n', encoding="utf-8")
    checksum = __import__("hashlib").sha256(samples.read_bytes()).hexdigest()
    manifest = {
        "contract": "chimera.dataset_factory_quality_release.v1",
        "release_id": "bundle",
        "fingerprint": "fp",
        "files": {
            "canonical_samples": {"path": "bundle/samples.jsonl", "sha256": checksum},
            "quality": {"path": "bundle/samples.jsonl", "sha256": checksum},
            "coverage": {"path": "bundle/samples.jsonl", "sha256": checksum},
            "contamination": {"path": "bundle/samples.jsonl", "sha256": checksum},
            "splits": {},
        },
    }
    manifest_path = bundle / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert verify_quality_release(manifest_path, output_root=root)["status"] == "pass"
    samples.write_text("tampered\n", encoding="utf-8")
    assert verify_quality_release(manifest_path, output_root=root)["status"] == "fail"
    manifest["files"]["canonical_samples"]["path"] = "../outside.jsonl"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    result = verify_quality_release(manifest_path, output_root=root)
    assert result["status"] == "fail"
    assert any("escapes" in error for error in result["errors"])


def test_semantic_gate_requires_explicit_provider():
    with pytest.raises(ValueError, match="requires a semantic provider"):
        leakage_report([sample("a", text="x", split="train")], QualityGateConfig(semantic_enabled=True))
