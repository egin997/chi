from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Sequence

from chimera import __version__
from chimera.compiler.registry import DatasetRegistry
from chimera.evaluation_vault.guard import assert_training_samples_allowed
from chimera.intelligence.embeddings import EmbeddingProvider, cosine
from chimera.parsers.text import normalize_text
from chimera.vault.deduplication import sha256_bytes, sha256_text, stable_id
from chimera.vault.repository import KnowledgeVault

_TOKEN = re.compile(r"[^\W_]+", flags=re.UNICODE)


@dataclass(frozen=True, slots=True)
class QualityGateConfig:
    seed: str = "chimera-phase3-final-split-v1"
    train_ratio: float = 0.8
    validation_ratio: float = 0.1
    test_ratio: float = 0.1
    near_threshold: float = 0.82
    semantic_threshold: float = 0.97
    semantic_enabled: bool = False

    def validate(self) -> None:
        if not self.seed:
            raise ValueError("quality gate seed must not be empty")
        ratios = (self.train_ratio, self.validation_ratio, self.test_ratio)
        if any(value < 0.0 or value > 1.0 for value in ratios):
            raise ValueError("quality split ratios must be within [0, 1]")
        if not math.isclose(sum(ratios), 1.0, abs_tol=1e-9):
            raise ValueError("quality split ratios must sum to 1.0")
        if not 0.0 <= self.near_threshold <= 1.0:
            raise ValueError("near_threshold must be within [0, 1]")
        if not 0.0 <= self.semantic_threshold <= 1.0:
            raise ValueError("semantic_threshold must be within [0, 1]")


@dataclass(frozen=True, slots=True)
class DatasetSource:
    vault: KnowledgeVault
    dataset_id: str


class _UnionFind:
    def __init__(self, values: Iterable[str]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        a, b = self.find(left), self.find(right)
        if a == b:
            return
        low, high = sorted((a, b))
        self.parent[high] = low


def _tokens(text: str) -> frozenset[str]:
    return frozenset(token.casefold() for token in _TOKEN.findall(normalize_text(text)) if len(token) > 1)


def _sample_text(sample: dict[str, Any]) -> str:
    messages = sample.get("messages")
    if isinstance(messages, list) and messages:
        assistant = [str(item.get("content", "")) for item in messages if isinstance(item, dict) and item.get("role") == "assistant"]
        if assistant:
            return normalize_text("\n".join(assistant))
    output = sample.get("output", {})
    if isinstance(output, dict):
        return normalize_text(json.dumps(output, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    return normalize_text(str(output))


def _sample_key(dataset_id: str, sample: dict[str, Any]) -> str:
    sample_id = sample.get("id") or sample.get("sample_id")
    if not sample_id:
        raise ValueError("dataset sample is missing id/sample_id")
    return f"{dataset_id}:{sample_id}"


def _unit_interval(seed: str, group_id: str) -> float:
    digest = hashlib.sha256(f"{seed}\0{group_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def _split_for(seed: str, group_id: str, config: QualityGateConfig) -> str:
    value = _unit_interval(seed, group_id)
    if value < config.train_ratio:
        return "train"
    if value < config.train_ratio + config.validation_ratio:
        return "validation"
    return "test"


def _jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _canonical_sample(dataset_id: str, dataset_fingerprint: str, sample: dict[str, Any]) -> dict[str, Any]:
    row = json.loads(json.dumps(sample, ensure_ascii=False, sort_keys=True))
    if "id" not in row and row.get("sample_id"):
        row["id"] = row.pop("sample_id")
    metadata = dict(row.get("metadata") or {})
    metadata["source_dataset_id"] = dataset_id
    metadata["source_dataset_fingerprint"] = dataset_fingerprint
    metadata["original_split"] = str(metadata.get("split") or "unsplit")
    row["metadata"] = metadata
    row["release_sample_id"] = stable_id("rsmp", sha256_text(_sample_key(dataset_id, sample)))
    return row


def collect_registered_samples(sources: Sequence[DatasetSource]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    refs: list[dict[str, Any]] = []
    seen_datasets: set[str] = set()
    for source in sources:
        if source.dataset_id in seen_datasets:
            raise ValueError(f"duplicate source dataset id: {source.dataset_id}")
        seen_datasets.add(source.dataset_id)
        registry = DatasetRegistry(source.vault)
        verification = registry.verify(source.dataset_id)
        if verification["status"] != "pass":
            raise ValueError(f"source dataset {source.dataset_id} failed registry verification: {verification['errors']}")
        dataset = source.vault.get_dataset(source.dataset_id)
        if dataset is None:
            raise ValueError(f"source dataset not found: {source.dataset_id}")
        valid = [sample for sample in dataset["samples"] if sample.get("valid")]
        refs.append({
            "dataset_id": source.dataset_id,
            "fingerprint": str(dataset["fingerprint"]),
            "task": str(dataset["task"]),
            "sample_count": len(valid),
            "source_snapshot": str(dataset["source_snapshot"]),
        })
        rows.extend(_canonical_sample(source.dataset_id, str(dataset["fingerprint"]), sample) for sample in valid)
    rows.sort(key=lambda item: item["release_sample_id"])
    refs.sort(key=lambda item: item["dataset_id"])
    return rows, refs


def _hard_identity_keys(sample: dict[str, Any]) -> list[str]:
    metadata = sample.get("metadata", {})
    keys: list[str] = []
    document_id = sample.get("document_id") or metadata.get("document_id")
    if document_id:
        keys.append(f"document:{document_id}")
    lineage = metadata.get("lineage_group_id")
    if lineage:
        keys.append(f"lineage:{lineage}")
    content = metadata.get("content_fingerprint")
    if content:
        keys.append(f"content:{content}")
    for source_id in metadata.get("source_ids", []) if isinstance(metadata.get("source_ids"), list) else []:
        keys.append(f"source:{source_id}")
    asset_id = sample.get("asset_id")
    if asset_id:
        keys.append(f"asset:{asset_id}")
    media = sample.get("input", {}).get("media") if isinstance(sample.get("input"), dict) else None
    media_items = [media] if isinstance(media, dict) else media if isinstance(media, list) else []
    for item in media_items:
        if isinstance(item, dict) and item.get("asset_id"):
            keys.append(f"asset:{item['asset_id']}")
    return sorted(set(keys))


def contamination_components(
    samples: Sequence[dict[str, Any]],
    config: QualityGateConfig,
    *,
    semantic_provider: EmbeddingProvider | None = None,
) -> tuple[dict[str, str], dict[str, Any]]:
    config.validate()
    if config.semantic_enabled and semantic_provider is None:
        raise ValueError("semantic_enabled=true requires a semantic provider")
    ids = [str(sample["release_sample_id"]) for sample in samples]
    union = _UnionFind(ids)
    by_key: dict[str, str] = {}
    for sample in samples:
        sample_id = str(sample["release_sample_id"])
        for key in _hard_identity_keys(sample):
            first = by_key.setdefault(key, sample_id)
            union.union(sample_id, first)

    texts = {str(sample["release_sample_id"]): _sample_text(sample) for sample in samples}
    token_sets = {sample_id: _tokens(text) for sample_id, text in texts.items()}
    near_pairs: list[dict[str, Any]] = []
    semantic_pairs: list[dict[str, Any]] = []
    pair_count = 0
    sample_by_id = {str(sample["release_sample_id"]): sample for sample in samples}
    ordered = sorted(ids)
    vectors: dict[str, tuple[float, ...]] = {}
    if config.semantic_enabled and semantic_provider is not None:
        vectors = {sample_id: semantic_provider.embed(texts[sample_id]) for sample_id in ordered}

    for index, left in enumerate(ordered):
        left_tokens = token_sets[left]
        for right in ordered[index + 1 :]:
            pair_count += 1
            # Already-connected hard identities need no fuzzy calculation; their split is
            # already constrained by stronger lineage/content evidence.
            if union.find(left) == union.find(right):
                continue
            near = _jaccard(left_tokens, token_sets[right])
            if near >= config.near_threshold:
                union.union(left, right)
                near_pairs.append({
                    "left": left, "right": right, "score": round(near, 12),
                    "cross_task": sample_by_id[left].get("task") != sample_by_id[right].get("task"),
                })
                continue
            if vectors:
                semantic = cosine(vectors[left], vectors[right])
                if semantic >= config.semantic_threshold:
                    union.union(left, right)
                    semantic_pairs.append({
                        "left": left, "right": right, "score": round(semantic, 12),
                        "cross_task": sample_by_id[left].get("task") != sample_by_id[right].get("task"),
                    })

    members: dict[str, list[str]] = defaultdict(list)
    for sample_id in ordered:
        members[union.find(sample_id)].append(sample_id)
    group_by_sample: dict[str, str] = {}
    for component in members.values():
        group_id = stable_id("qgrp", sha256_text(json.dumps(sorted(component), separators=(",", ":"))))
        for sample_id in component:
            group_by_sample[sample_id] = group_id
    report = {
        "sample_count": len(samples),
        "pair_comparisons": pair_count,
        "component_count": len(set(group_by_sample.values())),
        "near_pairs": near_pairs,
        "semantic_pairs": semantic_pairs,
        "near_pair_count": len(near_pairs),
        "semantic_pair_count": len(semantic_pairs),
        "cross_task_near_pairs": sum(1 for pair in near_pairs if pair["cross_task"]),
        "cross_task_semantic_pairs": sum(1 for pair in semantic_pairs if pair["cross_task"]),
        "semantic_provider": None if semantic_provider is None else {
            "fingerprint": semantic_provider.fingerprint,
            "descriptor": semantic_provider.descriptor,
        },
        "scope_note": (
            "Near similarity is deterministic token-set Jaccard. Semantic similarity is provider-backed when enabled; "
            "the source release proves the firewall contract, while production embedding providers require separate admission."
        ),
    }
    return group_by_sample, report


def apply_quality_splits(
    samples: Sequence[dict[str, Any]],
    config: QualityGateConfig,
    *,
    semantic_provider: EmbeddingProvider | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    groups, report = contamination_components(samples, config, semantic_provider=semantic_provider)
    assigned: list[dict[str, Any]] = []
    for source in samples:
        row = json.loads(json.dumps(source, ensure_ascii=False, sort_keys=True))
        metadata = dict(row.get("metadata") or {})
        metadata.setdefault("original_split", str(metadata.get("split") or "unsplit"))
        group_id = groups[str(row["release_sample_id"])]
        metadata["quality_group_id"] = group_id
        metadata["split"] = _split_for(config.seed, group_id, config)
        row["metadata"] = metadata
        assigned.append(row)
    assigned.sort(key=lambda item: item["release_sample_id"])
    return assigned, report


def leakage_report(
    samples: Sequence[dict[str, Any]],
    config: QualityGateConfig,
    *,
    semantic_provider: EmbeddingProvider | None = None,
) -> dict[str, Any]:
    groups, contamination = contamination_components(samples, config, semantic_provider=semantic_provider)
    by_group: dict[str, set[str]] = defaultdict(set)
    for sample in samples:
        split = str(sample.get("metadata", {}).get("split") or "unsplit")
        by_group[groups[str(sample["release_sample_id"])]].add(split)
    leaks = sorted(group for group, splits in by_group.items() if len(splits) > 1)
    return {
        "passed": not leaks,
        "contamination_group_leaks": leaks,
        "contamination": contamination,
    }


def sample_quality(sample: dict[str, Any]) -> dict[str, Any]:
    metadata = sample.get("metadata", {})
    output_text = _sample_text(sample)
    traceability = bool(
        (sample.get("document_id") or metadata.get("document_id"))
        and (metadata.get("source_ids") or sample.get("asset_id"))
        and metadata.get("knowledge_snapshot_fingerprint")
    )
    governance = bool(
        isinstance(metadata.get("knowledge_governance"), dict)
        or isinstance(metadata.get("media_governance"), dict)
    )
    language = bool(metadata.get("generation_language") or metadata.get("source_languages") or metadata.get("modality"))
    task = str(sample.get("task") or "")
    contract = True
    if task == "cognitive_sft":
        contract = isinstance(metadata.get("epistemic"), dict) and bool(metadata["epistemic"].get("state"))
    elif task == "tool_sft":
        contract = isinstance(metadata.get("tool_trajectory"), dict) and bool(metadata["tool_trajectory"].get("tool_events"))
    elif metadata.get("modality"):
        contract = bool(sample.get("asset_id")) and isinstance(metadata.get("annotation_ref"), dict)
    dimensions = {
        "valid": bool(sample.get("valid", True)),
        "content_present": bool(output_text),
        "traceability": traceability,
        "governance_metadata": governance,
        "language_or_modality_metadata": language,
        "task_contract": contract,
    }
    score = round(100.0 * sum(1 for value in dimensions.values() if value) / len(dimensions), 2)
    return {"score": score, "dimensions": dimensions}


def mixture_coverage(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    dimensions: dict[str, Counter[str]] = {
        "task": Counter(), "language": Counter(), "persona": Counter(), "modality": Counter(),
        "epistemic_state": Counter(), "tool_action": Counter(), "governance": Counter(),
    }
    for sample in samples:
        metadata = sample.get("metadata", {})
        dimensions["task"][str(sample.get("task") or "unknown")] += 1
        language = metadata.get("generation_language")
        if not language:
            values = metadata.get("source_languages")
            language = values[0] if isinstance(values, list) and values else "und"
        dimensions["language"][str(language or "und")] += 1
        persona = metadata.get("persona", {})
        dimensions["persona"][str(persona.get("id") if isinstance(persona, dict) and persona.get("id") else "none")] += 1
        dimensions["modality"][str(metadata.get("modality") or "text")] += 1
        epistemic = metadata.get("epistemic")
        if isinstance(epistemic, dict) and epistemic.get("state"):
            dimensions["epistemic_state"][str(epistemic["state"])] += 1
        tool = metadata.get("tool_trajectory")
        if isinstance(tool, dict) and tool.get("action"):
            dimensions["tool_action"][str(tool["action"])] += 1
        governance = metadata.get("media_governance") or metadata.get("knowledge_governance") or {}
        manual = bool(governance.get("manual_review_required")) if isinstance(governance, dict) else False
        dimensions["governance"]["manual_review" if manual else "admitted"] += 1
    return {
        "sample_count": len(samples),
        **{f"{name}_counts": dict(sorted(counter.items())) for name, counter in dimensions.items()},
    }


def quality_report(samples: Sequence[dict[str, Any]], leakage: dict[str, Any]) -> dict[str, Any]:
    per_sample = {str(item["release_sample_id"]): sample_quality(item) for item in samples}
    scores = [item["score"] for item in per_sample.values()]
    structural = round(sum(scores) / len(scores), 2) if scores else 0.0
    final = structural if leakage.get("passed") else 0.0
    dimension_failures: Counter[str] = Counter()
    for item in per_sample.values():
        for name, passed in item["dimensions"].items():
            if not passed:
                dimension_failures[name] += 1
    return {
        "release_quality_score": final,
        "structural_quality_score": structural,
        "leakage_gate_passed": bool(leakage.get("passed")),
        "minimum_sample_score": min(scores) if scores else 0.0,
        "maximum_sample_score": max(scores) if scores else 0.0,
        "dimension_failure_counts": dict(sorted(dimension_failures.items())),
        "scope_note": (
            "This deterministic score measures structural validity, lineage/governance metadata, task-contract completeness, "
            "and leakage safety. It is not a human or model-judge score of answer usefulness or naturalness."
        ),
    }


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> tuple[int, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = b"".join(
        (json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        for row in rows
    )
    path.write_bytes(data)
    return len(rows), sha256_bytes(data)


def _write_json(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    path.write_bytes(data)
    return sha256_bytes(data)


def build_quality_release(
    *,
    sources: Sequence[DatasetSource],
    output_root: Path,
    config: QualityGateConfig,
    semantic_provider: EmbeddingProvider | None = None,
) -> dict[str, Any]:
    rows, refs = collect_registered_samples(sources)
    assigned, contamination = apply_quality_splits(rows, config, semantic_provider=semantic_provider)
    for storage_root in sorted({source.vault.config.root for source in sources}):
        assert_training_samples_allowed(
            storage_root,
            assigned,
            boundary="dataset quality release materialization",
        )
    leakage = leakage_report(assigned, config, semantic_provider=semantic_provider)
    if not leakage["passed"]:
        raise RuntimeError("quality split assignment failed to contain contamination groups")
    mixture = mixture_coverage(assigned)
    quality = quality_report(assigned, leakage)
    source_identity = [{"dataset_id": item["dataset_id"], "fingerprint": item["fingerprint"]} for item in refs]
    release_fingerprint = sha256_text(json.dumps({
        "sources": source_identity,
        "config": asdict(config),
        "compiler_version": __version__,
        "semantic_provider": None if semantic_provider is None else semantic_provider.fingerprint,
        "sample_ids": [item["release_sample_id"] for item in assigned],
        "quality_groups": [item["metadata"]["quality_group_id"] for item in assigned],
    }, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    release_id = stable_id("dsrel", release_fingerprint)
    root = output_root / release_id
    canonical_path = root / "samples.jsonl"
    _, canonical_sha = _write_jsonl(canonical_path, assigned)
    split_files: dict[str, Any] = {}
    for split in ("train", "validation", "test"):
        rows_for_split = [row for row in assigned if row["metadata"]["split"] == split]
        path = root / "splits" / f"{split}.jsonl"
        count, checksum = _write_jsonl(path, rows_for_split)
        split_files[split] = {"path": path.relative_to(output_root).as_posix(), "sample_count": count, "sha256": checksum}
    quality_path = root / "quality.json"
    coverage_path = root / "coverage.json"
    contamination_path = root / "contamination.json"
    quality_sha = _write_json(quality_path, quality)
    coverage_sha = _write_json(coverage_path, mixture)
    contamination_sha = _write_json(contamination_path, {"components": contamination, "leakage": leakage})
    manifest = {
        "contract": "chimera.dataset_factory_quality_release.v1",
        "release_id": release_id,
        "fingerprint": release_fingerprint,
        "compiler_version": __version__,
        "source_datasets": refs,
        "config": asdict(config),
        "sample_count": len(assigned),
        "split_counts": {name: info["sample_count"] for name, info in split_files.items()},
        "quality": quality,
        "mixture": mixture,
        "contamination_summary": {
            "component_count": contamination["component_count"],
            "near_pair_count": contamination["near_pair_count"],
            "semantic_pair_count": contamination["semantic_pair_count"],
            "cross_task_near_pairs": contamination["cross_task_near_pairs"],
            "cross_task_semantic_pairs": contamination["cross_task_semantic_pairs"],
            "leakage_passed": leakage["passed"],
        },
        "files": {
            "canonical_samples": {"path": canonical_path.relative_to(output_root).as_posix(), "sha256": canonical_sha},
            "quality": {"path": quality_path.relative_to(output_root).as_posix(), "sha256": quality_sha},
            "coverage": {"path": coverage_path.relative_to(output_root).as_posix(), "sha256": coverage_sha},
            "contamination": {"path": contamination_path.relative_to(output_root).as_posix(), "sha256": contamination_sha},
            "splits": split_files,
        },
    }
    manifest_path = root / "manifest.json"
    _write_json(manifest_path, manifest)
    return {"manifest": manifest, "manifest_path": str(manifest_path), "samples": assigned}


def verify_quality_release(manifest_path: Path, *, output_root: Path | None = None) -> dict[str, Any]:
    manifest_path = manifest_path.resolve()
    root = (output_root or manifest_path.parent.parent).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    if manifest.get("contract") != "chimera.dataset_factory_quality_release.v1":
        errors.append("unsupported quality release contract")
    files: list[tuple[str, dict[str, Any]]] = []
    file_payload = manifest.get("files", {})
    for name in ("canonical_samples", "quality", "coverage", "contamination"):
        info = file_payload.get(name)
        if isinstance(info, dict):
            files.append((name, info))
        else:
            errors.append(f"{name} file metadata missing")
    for split, info in sorted(file_payload.get("splits", {}).items()):
        if isinstance(info, dict):
            files.append((f"split {split}", info))
    for label, info in files:
        relative = str(info.get("path") or "")
        candidate = (root / relative).resolve()
        if not candidate.is_relative_to(root):
            errors.append(f"{label} path escapes release root")
            continue
        if not candidate.is_file():
            errors.append(f"{label} file missing")
            continue
        expected = str(info.get("sha256") or "")
        if expected and sha256_bytes(candidate.read_bytes()) != expected:
            errors.append(f"{label} checksum mismatch")
    return {
        "release_id": manifest.get("release_id"),
        "fingerprint": manifest.get("fingerprint"),
        "status": "pass" if not errors else "fail",
        "errors": errors,
    }
