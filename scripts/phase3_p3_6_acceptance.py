from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from chimera import __version__
from chimera.compiler.quality import (
    DatasetSource,
    QualityGateConfig,
    apply_quality_splits,
    build_quality_release,
    leakage_report,
    verify_quality_release,
)
from chimera.core.config import StorageConfig
from chimera.vault.deduplication import sha256_bytes, sha256_text
from chimera.vault.repository import KnowledgeVault

HERE = Path(__file__).resolve().parent


class AcceptanceSemanticProvider:
    """Deterministic semantic-contract fixture, not a production embedding model."""

    dimensions = 16
    _ALIASES = {
        "heliosalias": 0,
        "sunconcept": 0,
        "moneybackalias": 1,
        "refundconcept": 1,
        "credentialalias": 2,
        "loginconcept": 2,
        "inventoryalias": 3,
        "catalogconcept": 3,
    }

    @property
    def descriptor(self) -> dict[str, object]:
        return {
            "backend": "phase3_acceptance_semantic_fixture_v1",
            "dimensions": self.dimensions,
            "aliases": sorted(self._ALIASES),
            "fallback": "sha256-signed-token-hash",
            "scope": "contract-fixture-not-production-model",
        }

    @property
    def fingerprint(self) -> str:
        return "embedder-" + sha256_text(json.dumps(self.descriptor, sort_keys=True, separators=(",", ":")))[:24]

    def embed(self, text: str) -> tuple[float, ...]:
        values = [0.0] * self.dimensions
        tokens = [token.casefold() for token in text.replace("_", " ").split()]
        for token in tokens:
            cleaned = "".join(ch for ch in token if ch.isalnum())
            if not cleaned:
                continue
            alias = self._ALIASES.get(cleaned)
            if alias is not None:
                values[alias] += 8.0
                continue
            digest = hashlib.sha256(cleaned.encode("utf-8")).digest()
            position = 4 + (int.from_bytes(digest[:4], "big") % (self.dimensions - 4))
            values[position] += 1.0 if digest[4] & 1 else -1.0
        norm = sum(value * value for value in values) ** 0.5
        if norm == 0.0:
            return tuple(values)
        return tuple(value / norm for value in values)


def _load(name: str):
    path = HERE / f"phase3_p3_{name}_acceptance.py"
    spec = importlib.util.spec_from_file_location(f"chimera_acceptance_p3_{name}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load acceptance helper: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _source(root: Path, result: dict[str, Any]) -> DatasetSource:
    return DatasetSource(KnowledgeVault(StorageConfig(root / "storage")), str(result["dataset_id"]))


def _file_hashes(manifest_path: Path, release_root: Path) -> dict[str, str]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    hashes = {"manifest": sha256_bytes(manifest_path.read_bytes())}
    files = manifest["files"]
    for name in ("canonical_samples", "quality", "coverage", "contamination"):
        path = release_root / files[name]["path"]
        hashes[name] = sha256_bytes(path.read_bytes())
    for split, info in sorted(files["splits"].items()):
        hashes[f"split_{split}"] = sha256_bytes((release_root / info["path"]).read_bytes())
    return hashes


def _fixture_sample(sample_id: str, *, text: str, split: str, task: str) -> dict[str, Any]:
    return {
        "release_sample_id": sample_id,
        "id": sample_id,
        "document_id": f"doc-{sample_id}",
        "task": task,
        "input": {"messages": [{"role": "user", "content": f"fixture question {sample_id}"}]},
        "output": {"messages": [{"role": "assistant", "content": text}]},
        "messages": [
            {"role": "user", "content": f"fixture question {sample_id}"},
            {"role": "assistant", "content": text},
        ],
        "metadata": {
            "split": split,
            "source_ids": [f"fixture-source-{sample_id}"],
            "source_languages": ["en-US"],
            "knowledge_snapshot_fingerprint": "kls-quality-fixture",
            "knowledge_governance": {"manual_review_required": False},
            "content_fingerprint": sha256_text(text),
            "lineage_group_id": f"lin-{sample_id}",
            "persona": {"id": "none"},
        },
        "fingerprint": sha256_text(sample_id + text),
        "valid": True,
        "validation": {"errors": []},
    }


def _contamination_fixture(provider: AcceptanceSemanticProvider) -> dict[str, Any]:
    rows = [
        _fixture_sample("exact-a", text="exact shared factual core", split="train", task="instruction_sft"),
        _fixture_sample("exact-b", text="different surface exact shared factual core", split="test", task="question_answering"),
        _fixture_sample("near-a", text="returns are accepted within thirty days with receipt", split="train", task="instruction_sft"),
        _fixture_sample("near-b", text="returns are accepted within thirty days with the receipt", split="validation", task="question_answering"),
        _fixture_sample("semantic-a", text="heliosalias", split="train", task="cognitive_sft"),
        _fixture_sample("semantic-b", text="sunconcept", split="test", task="tool_sft"),
    ]
    # Force the exact pair to share a content identity while retaining different surfaces/tasks.
    shared = sha256_text("exact-content-identity")
    rows[0]["metadata"]["content_fingerprint"] = shared
    rows[1]["metadata"]["content_fingerprint"] = shared
    config = QualityGateConfig(
        seed="p3.6-contamination-fixture",
        near_threshold=0.8,
        semantic_threshold=0.99,
        semantic_enabled=True,
    )
    before = leakage_report(rows, config, semantic_provider=provider)
    assigned, contamination = apply_quality_splits(rows, config, semantic_provider=provider)
    after = leakage_report(assigned, config, semantic_provider=provider)
    by_id = {row["release_sample_id"]: row for row in assigned}
    return {
        "before_detected": not before["passed"],
        "before_group_leaks": len(before["contamination_group_leaks"]),
        "near_pairs": contamination["near_pair_count"],
        "semantic_pairs": contamination["semantic_pair_count"],
        "cross_task_near_pairs": contamination["cross_task_near_pairs"],
        "cross_task_semantic_pairs": contamination["cross_task_semantic_pairs"],
        "after_passed": after["passed"],
        "exact_pair_same_split": by_id["exact-a"]["metadata"]["split"] == by_id["exact-b"]["metadata"]["split"],
        "near_pair_same_split": by_id["near-a"]["metadata"]["split"] == by_id["near-b"]["metadata"]["split"],
        "semantic_pair_same_split": by_id["semantic-a"]["metadata"]["split"] == by_id["semantic-b"]["metadata"]["split"],
        "provider": {"fingerprint": provider.fingerprint, "descriptor": provider.descriptor},
    }


def build(root: Path, *, exercise_negative: bool) -> dict[str, Any]:
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    modules = {name: _load(name) for name in ("1", "2", "3", "4", "5")}
    results: dict[str, dict[str, Any]] = {}
    roots: dict[str, Path] = {}
    for name in ("1", "2", "3", "4"):
        milestone_root = root / f"p3.{name}"
        roots[name] = milestone_root
        results[name] = modules[name].build(milestone_root)
    milestone_root = root / "p3.5"
    roots["5"] = milestone_root
    results["5"] = modules["5"].build(milestone_root, exercise_negative=exercise_negative)

    sources = [_source(roots[name], results[name]) for name in ("1", "2", "3", "4", "5")]
    provider = AcceptanceSemanticProvider()
    config = QualityGateConfig(
        seed="chimera-phase3-final-release-v1",
        train_ratio=0.8,
        validation_ratio=0.1,
        test_ratio=0.1,
        near_threshold=0.94,
        semantic_threshold=0.9999,
        semantic_enabled=True,
    )
    release_root = root / "final-release"
    built = build_quality_release(
        sources=sources,
        output_root=release_root,
        config=config,
        semantic_provider=provider,
    )
    manifest_path = Path(built["manifest_path"])
    manifest = built["manifest"]
    verification = verify_quality_release(manifest_path, output_root=release_root)
    hashes = _file_hashes(manifest_path, release_root)
    contamination_fixture = _contamination_fixture(provider)

    quality = manifest["quality"]
    mixture = manifest["mixture"]
    contamination = manifest["contamination_summary"]
    task_counts = mixture["task_counts"]
    modalities = mixture["modality_counts"]
    epistemic = mixture["epistemic_state_counts"]
    tool_actions = mixture["tool_action_counts"]
    personas = mixture["persona_counts"]
    languages = mixture["language_counts"]
    split_counts = manifest["split_counts"]
    source_total = sum(int(item["valid_samples"]) for item in results.values())

    checks = {
        "all_prior_milestone_acceptance_checks": all(all(item["checks"].values()) for item in results.values()),
        "realistic_final_volume": manifest["sample_count"] >= 1400 and manifest["sample_count"] == source_total,
        "five_source_datasets": len(manifest["source_datasets"]) == 5,
        "all_splits_nonempty": all(int(split_counts.get(name, 0)) > 0 for name in ("train", "validation", "test")),
        "global_leakage_firewall": bool(contamination["leakage_passed"]),
        "semantic_firewall_provider_bound": manifest["config"]["semantic_enabled"] and bool(provider.fingerprint),
        "cross_task_contamination_fixture_detected": contamination_fixture["before_detected"],
        "cross_task_contamination_fixture_prevented": contamination_fixture["after_passed"],
        "exact_near_semantic_fixture_same_split": all(contamination_fixture[name] for name in ("exact_pair_same_split", "near_pair_same_split", "semantic_pair_same_split")),
        "semantic_fixture_nonlexical_pair_present": contamination_fixture["semantic_pairs"] >= 1,
        "cross_task_fixture_present": contamination_fixture["cross_task_near_pairs"] >= 1 and contamination_fixture["cross_task_semantic_pairs"] >= 1,
        "quality_score_gate": float(quality["release_quality_score"]) >= 95.0 and quality["leakage_gate_passed"],
        "task_family_coverage": len(task_counts) >= 5 and task_counts.get("cognitive_sft", 0) > 0 and task_counts.get("tool_sft", 0) > 0,
        "language_coverage": all(languages.get(language, 0) > 0 for language in ("id-ID", "en-US", "fr-FR", "es-ES")),
        "persona_coverage": all(personas.get(persona, 0) > 0 for persona in ("formal", "friendly", "concise")),
        "multimodal_coverage": all(modalities.get(modality, 0) > 0 for modality in ("ocr", "stt", "vision", "video")),
        "epistemic_coverage": all(epistemic.get(state, 0) > 0 for state in ("known", "partial", "unknown", "ambiguous", "conflicting", "outdated")),
        "tool_action_coverage": len(tool_actions) >= 4,
        "source_registry_verification": verification["status"] == "pass",
        "manual_review_preserved": mixture["governance_counts"].get("manual_review", 0) > 0,
    }

    tamper = None
    if exercise_negative:
        train_info = manifest["files"]["splits"]["train"]
        train_path = release_root / train_info["path"]
        original = train_path.read_bytes()
        train_path.write_bytes(original + b"{\"tampered\":true}\n")
        broken = verify_quality_release(manifest_path, output_root=release_root)
        train_path.write_bytes(original)
        recovered = verify_quality_release(manifest_path, output_root=release_root)
        tamper = {"broken_status": broken["status"], "recovered_status": recovered["status"], "detected": any("checksum mismatch" in item for item in broken["errors"])}
        checks["tamper_detection_and_recovery"] = tamper["broken_status"] == "fail" and tamper["recovered_status"] == "pass" and tamper["detected"]

    return {
        "release_id": manifest["release_id"],
        "release_fingerprint": manifest["fingerprint"],
        "sample_count": manifest["sample_count"],
        "source_sample_count": source_total,
        "split_counts": split_counts,
        "quality": quality,
        "mixture": mixture,
        "contamination_summary": contamination,
        "contamination_fixture": contamination_fixture,
        "source_datasets": manifest["source_datasets"],
        "prior_milestones": {
            f"P3.{name}": {
                "dataset_id": results[name]["dataset_id"],
                "valid_samples": results[name]["valid_samples"],
                "checks_passed": all(results[name]["checks"].values()),
            }
            for name in ("1", "2", "3", "4", "5")
        },
        "verification": verification,
        "tamper": tamper,
        "checks": checks,
        "file_hashes": hashes,
        "scope_note": (
            "P3.6 final quality scoring is deterministic structural/lineage/governance/task-contract scoring, not human-rated answer quality. "
            "The semantic leakage provider is a deterministic acceptance fixture proving the firewall contract; production embedding/model providers require separate admission."
        ),
    }


def _run_single(root: Path, output: Path, *, exercise_negative: bool) -> None:
    print(f"P3.6 single-root start: {root}", file=sys.stderr, flush=True)
    result = build(root, exercise_negative=exercise_negative)
    print(f"P3.6 single-root built: {root}", file=sys.stderr, flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def _compare(left: dict[str, Any], right: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    reproducibility = {
        "release_id": left["release_id"] == right["release_id"],
        "release_fingerprint": left["release_fingerprint"] == right["release_fingerprint"],
        "sample_count": left["sample_count"] == right["sample_count"],
        "split_counts": left["split_counts"] == right["split_counts"],
        "quality": left["quality"] == right["quality"],
        "mixture": left["mixture"] == right["mixture"],
        "contamination_summary": left["contamination_summary"] == right["contamination_summary"],
        "file_hashes_byte_identical": left["file_hashes"] == right["file_hashes"],
    }
    return reproducibility, all(left["checks"].values()) and all(right["checks"].values()) and all(reproducibility.values())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--single-root", type=Path)
    parser.add_argument("--exercise-negative", action="store_true")
    parser.add_argument("--compare-left", type=Path)
    parser.add_argument("--compare-right", type=Path)
    args = parser.parse_args()
    if args.single_root is not None:
        _run_single(args.single_root, args.output, exercise_negative=args.exercise_negative)
        return
    if args.compare_left is None or args.compare_right is None:
        parser.error("use --single-root or provide --compare-left and --compare-right")
    left = json.loads(args.compare_left.read_text(encoding="utf-8"))
    right = json.loads(args.compare_right.read_text(encoding="utf-8"))
    reproducibility, passed = _compare(left, right)
    payload = {
        "contract": "chimera.dataset_factory_p3_6_acceptance.v1",
        "version": __version__,
        "roadmap_phase": "Phase 3 — Dataset Factory 2.0",
        "milestone": "P3.6 — Dataset quality/release hardening",
        "milestone_status": "passed" if passed else "failed",
        "phase_status": "verification_hold" if passed else "active",
        "acceptance": left,
        "cross_root_reproducibility": reproducibility,
        "all_acceptance_criteria_passed": passed,
        "phase_complete": False,
        "next_gate": "final 1.3.0 clean-room promotion" if passed else "fix P3.6 failures",
        "execution_mode": "independent OS process per root; comparison is a separate deterministic step",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"milestone_status": payload["milestone_status"], "sample_count": left["sample_count"], "split_counts": left["split_counts"], "quality": left["quality"], "checks": left["checks"], "reproducibility": reproducibility}, ensure_ascii=False, sort_keys=True, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
