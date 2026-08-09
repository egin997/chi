from __future__ import annotations

import json

import yaml
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from chimera import __version__
from chimera.compiler.exporters import write_json, write_jsonl
from chimera.evaluation_vault.guard import assert_training_samples_allowed
from chimera.compiler.lineage import bind_documents_to_snapshot, governance_errors, snapshot_binding
from chimera.compiler.recipes.models import GovernanceSpec, SplitSpec
from chimera.compiler.registry import DatasetRegistry
from chimera.compiler.service import CompilationReport
from chimera.compiler.source import load_documents
from chimera.core.language import normalize_language
from chimera.core.models import utc_now_iso
from chimera.knowledge_library.integrity import validate_snapshot
from chimera.publisher.licensing import classify_license
from chimera.vault.deduplication import sha256_bytes, sha256_text, stable_id
from chimera.vault.repository import KnowledgeVault
from chimera.vault.sqlite import SQLiteVault

SUPPORTED_MODALITIES = {"ocr", "stt", "vision", "video"}
MULTIMODAL_OUTPUT_FORMAT = "chimera_multimodal_training_jsonl_v1"


@dataclass(frozen=True, slots=True)
class MultimodalTrainingSpec:
    name: str
    version: str
    modalities: tuple[str, ...] = ("ocr", "stt", "vision", "video")
    document_ids: tuple[str, ...] = ()
    languages: tuple[str, ...] = ()
    vision_tasks: tuple[str, ...] = ()
    video_tasks: tuple[str, ...] = ()
    split: SplitSpec = field(
        default_factory=lambda: SplitSpec(
            enabled=True,
            train_ratio=0.8,
            validation_ratio=0.1,
            test_ratio=0.1,
            seed="chimera-multimodal-split-v1",
        )
    )
    governance: GovernanceSpec = field(default_factory=GovernanceSpec)
    require_asset_integrity: bool = True
    require_annotation_snapshot_match: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)
    output_format: str = MULTIMODAL_OUTPUT_FORMAT

    def validate(self) -> None:
        if not self.name.strip() or not self.version.strip():
            raise ValueError("multimodal training name/version must not be empty")
        if not self.modalities:
            raise ValueError("multimodal training modalities must not be empty")
        unknown = sorted(set(self.modalities) - SUPPORTED_MODALITIES)
        if unknown:
            raise ValueError("unsupported multimodal modalities: " + ", ".join(unknown))
        if len(set(self.modalities)) != len(self.modalities):
            raise ValueError("multimodal training modalities must be unique")
        for language in self.languages:
            normalized = normalize_language(language)
            if normalized == "und" and language.strip().lower() != "und":
                raise ValueError(f"invalid multimodal language tag: {language!r}")
        if self.split.strategy != "lineage-group-hash-v1":
            raise ValueError("multimodal training requires lineage-group-hash-v1")
        ratios = (
            float(self.split.train_ratio),
            float(self.split.validation_ratio),
            float(self.split.test_ratio),
        )
        if any(value < 0 for value in ratios) or abs(sum(ratios) - 1.0) > 1e-9:
            raise ValueError("multimodal split ratios must be non-negative and sum to 1")
        if self.governance.manual_review not in {"preserve", "exclude"}:
            raise ValueError("governance.manual_review must be preserve or exclude")
        if self.output_format != MULTIMODAL_OUTPUT_FORMAT:
            raise ValueError(f"unsupported multimodal output format: {self.output_format}")


def load_multimodal_training_spec(path: Path) -> MultimodalTrainingSpec:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("multimodal training recipe must be a mapping")
    allowed = {
        "schema_version", "name", "version", "modalities", "document_ids", "languages",
        "vision_tasks", "video_tasks", "split", "governance", "require_asset_integrity",
        "require_annotation_snapshot_match", "metadata", "output_format",
    }
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ValueError("unsupported multimodal training recipe fields: " + ", ".join(unknown))
    schema = str(payload.get("schema_version") or "chimera.recipe.multimodal_training.v1")
    if schema != "chimera.recipe.multimodal_training.v1":
        raise ValueError(f"unsupported multimodal training schema_version: {schema}")
    split_payload = payload.get("split") or {}
    governance_payload = payload.get("governance") or {}
    if not isinstance(split_payload, dict) or not isinstance(governance_payload, dict):
        raise ValueError("multimodal split/governance must be mappings")
    split_unknown = sorted(set(split_payload) - {"enabled", "strategy", "train_ratio", "validation_ratio", "test_ratio", "seed"})
    if split_unknown:
        raise ValueError("unsupported multimodal split fields: " + ", ".join(split_unknown))
    governance_unknown = sorted(set(governance_payload) - {"manual_review", "require_commercial_allowed"})
    if governance_unknown:
        raise ValueError("unsupported multimodal governance fields: " + ", ".join(governance_unknown))
    spec = MultimodalTrainingSpec(
        name=str(payload.get("name") or ""),
        version=str(payload.get("version") or ""),
        modalities=tuple(str(item) for item in payload.get("modalities", ("ocr", "stt", "vision", "video"))),
        document_ids=tuple(str(item) for item in payload.get("document_ids", ())),
        languages=tuple(str(item) for item in payload.get("languages", ())),
        vision_tasks=tuple(str(item) for item in payload.get("vision_tasks", ())),
        video_tasks=tuple(str(item) for item in payload.get("video_tasks", ())),
        split=SplitSpec(**split_payload),
        governance=GovernanceSpec(**governance_payload),
        require_asset_integrity=bool(payload.get("require_asset_integrity", True)),
        require_annotation_snapshot_match=bool(payload.get("require_annotation_snapshot_match", True)),
        metadata=dict(payload.get("metadata") or {}),
        output_format=str(payload.get("output_format") or MULTIMODAL_OUTPUT_FORMAT),
    )
    spec.validate()
    return spec


def _canonical_spec(spec: MultimodalTrainingSpec) -> dict[str, Any]:
    payload = asdict(spec)
    payload["modalities"] = list(spec.modalities)
    payload["document_ids"] = list(spec.document_ids)
    payload["languages"] = [normalize_language(item) for item in spec.languages]
    payload["vision_tasks"] = list(spec.vision_tasks)
    payload["video_tasks"] = list(spec.video_tasks)
    return payload


def _safe_file(root: Path, relative: str) -> Path | None:
    base = root.resolve()
    candidate = (base / relative).resolve()
    return candidate if candidate.is_relative_to(base) else None


def _verify_frozen_file(vault: KnowledgeVault, *, path: str, checksum: str, size_bytes: int | None = None) -> list[str]:
    candidate = _safe_file(vault.config.root, path)
    if candidate is None:
        return ["representation path escapes vault root"]
    if not candidate.is_file():
        return ["representation file is missing"]
    data = candidate.read_bytes()
    errors: list[str] = []
    if sha256_bytes(data) != checksum:
        errors.append("representation checksum mismatch")
    if size_bytes is not None and len(data) != int(size_bytes):
        errors.append("representation size mismatch")
    return errors


def _asset_index(snapshot: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(item["id"]): item for item in snapshot.get("assets", [])}


def _raw_representation(asset: dict[str, Any]) -> dict[str, Any] | None:
    for representation in asset.get("representations", []):
        if representation.get("origin") == "raw":
            return representation
    return None


def _derived_representation(asset: dict[str, Any]) -> dict[str, Any] | None:
    for representation in asset.get("representations", []):
        if representation.get("origin") == "derived":
            return representation
    return None


def _frozen_link_map(frozen_document: dict[str, Any]) -> dict[tuple[str, str, str], dict[str, Any]]:
    return {
        (str(item.get("asset_id") or ""), str(item.get("source_id") or ""), str(item.get("role") or "")): item
        for item in frozen_document.get("asset_links", [])
    }


def _current_link_map(detail: dict[str, Any]) -> dict[tuple[str, str, str], dict[str, Any]]:
    return {
        (str(item.get("id") or ""), str(item.get("source_id") or ""), str(item.get("role") or "")): item
        for item in detail.get("assets", [])
    }


def _annotation_snapshot_errors(
    vault: KnowledgeVault,
    *,
    detail: dict[str, Any],
    frozen_document: dict[str, Any],
) -> list[str]:
    errors: list[str] = []
    frozen_links = _frozen_link_map(frozen_document)
    current_links = _current_link_map(detail)
    for key, frozen in sorted(frozen_links.items()):
        current = current_links.get(key)
        if current is None:
            errors.append(f"frozen asset link missing: {key[0]}:{key[1]}:{key[2]}")
            continue
        frozen_meta = dict(frozen.get("metadata", {}))
        current_meta = dict(current.get("relation_metadata", {}))
        for field in ("annotation_kind", "annotation_checksum", "annotation_path"):
            if frozen_meta.get(field) != current_meta.get(field):
                errors.append(f"annotation snapshot mismatch for {key[0]}:{field}")
        annotation_path = frozen_meta.get("annotation_path")
        annotation_checksum = frozen_meta.get("annotation_checksum")
        if isinstance(annotation_path, str) and isinstance(annotation_checksum, str):
            errors.extend(
                f"annotation sidecar {key[0]}: {item}"
                for item in _verify_frozen_file(
                    vault, path=annotation_path, checksum=annotation_checksum
                )
            )
    expected = frozen_document.get("annotation_counts", {})
    observed = {
        "ocr_regions": len(detail.get("ocr_regions", [])),
        "transcript_segments": len(detail.get("transcript_segments", [])),
        "vision_annotations": sum(1 for item in detail.get("vision_annotations", []) if int(item.get("active", 1)) == 1),
        "video_frames": sum(1 for item in detail.get("video_frames", []) if int(item.get("active", 1)) == 1),
        "temporal_annotations": sum(1 for item in detail.get("temporal_annotations", []) if int(item.get("active", 1)) == 1),
    }
    for key, value in observed.items():
        if int(expected.get(key, 0)) != value:
            errors.append(f"annotation count mismatch for {key}: expected {expected.get(key, 0)}, observed {value}")
    return errors


def _reachable_derived_lineage(snapshot: dict[str, Any], frozen_document: dict[str, Any]) -> list[dict[str, Any]]:
    """Return frozen derived-asset lineage reachable from this document's raw assets.

    Content-addressed derived assets may have one lineage record keyed by parent asset and
    be reused by multiple documents/sources. Requiring parent_document_id equality would
    incorrectly break that valid shared-asset case.
    """
    document_id = str(frozen_document["id"])
    reachable_assets = {str(item) for item in frozen_document.get("asset_ids", [])}
    selected: list[dict[str, Any]] = []
    selected_keys: set[str] = set()
    changed = True
    while changed:
        changed = False
        for item in snapshot.get("asset_lineage", []):
            key = str(item.get("lineage_key") or "")
            if key in selected_keys:
                continue
            parent_asset = str(item.get("parent_asset_id") or "")
            parent_document = str(item.get("parent_document_id") or "")
            asset_id = str(item.get("asset_id") or "")
            reachable = bool(parent_asset and parent_asset in reachable_assets) or (not parent_asset and parent_document == document_id)
            if reachable and asset_id:
                selected.append(item)
                selected_keys.add(key)
                if asset_id not in reachable_assets:
                    reachable_assets.add(asset_id)
                changed = True
    return selected


def _allowed_derived_assets(snapshot: dict[str, Any], frozen_document: dict[str, Any]) -> set[str]:
    allowed = {str(item) for item in frozen_document.get("asset_ids", [])}
    allowed.update(str(item.get("asset_id")) for item in _reachable_derived_lineage(snapshot, frozen_document) if item.get("asset_id"))
    return allowed


class _UnionFind:
    def __init__(self, values: list[str]) -> None:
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


def _media_lineage_groups(documents: list[dict[str, Any]], details: dict[str, dict[str, Any]], snapshot: dict[str, Any]) -> dict[str, str]:
    doc_ids = [str(item["id"]) for item in documents]
    union = _UnionFind(doc_ids)
    first_by_source: dict[str, str] = {}
    first_by_asset: dict[str, str] = {}
    source_ids_by_doc: dict[str, set[str]] = {}
    asset_ids_by_doc: dict[str, set[str]] = {}
    binding = snapshot_binding(snapshot)
    for document in documents:
        doc_id = str(document["id"])
        sources = {str(item) for item in document.get("source_ids", ())}
        source_ids_by_doc[doc_id] = sources
        frozen = binding[doc_id]
        allowed_assets = _allowed_derived_assets(snapshot, frozen)
        detail = details[doc_id]
        referenced = set(str(item) for item in frozen.get("asset_ids", []))
        referenced.update(
            str(item.get("frame_asset_id"))
            for item in detail.get("video_frames", [])
            if int(item.get("active", 1)) == 1 and str(item.get("frame_asset_id")) in allowed_assets
        )
        asset_ids_by_doc[doc_id] = referenced
        for source_id in sorted(sources):
            first = first_by_source.setdefault(source_id, doc_id)
            union.union(doc_id, first)
        for asset_id in sorted(referenced):
            first = first_by_asset.setdefault(asset_id, doc_id)
            union.union(doc_id, first)
    members: dict[str, list[str]] = {}
    for doc_id in doc_ids:
        members.setdefault(union.find(doc_id), []).append(doc_id)
    result: dict[str, str] = {}
    for component in members.values():
        payload = {
            "documents": sorted(component),
            "sources": sorted({item for doc in component for item in source_ids_by_doc[doc]}),
            "assets": sorted({item for doc in component for item in asset_ids_by_doc[doc]}),
        }
        group_id = stable_id("mlin", sha256_text(json.dumps(payload, sort_keys=True, separators=(",", ":"))))
        for doc_id in component:
            result[doc_id] = group_id
    return result


def _unit_interval(seed: str, group_id: str) -> float:
    digest = sha256_bytes(f"{seed}\0{group_id}".encode("utf-8"))
    return int(digest[:16], 16) / 16**16


def _split_assignments(group_ids: dict[str, str], spec: SplitSpec) -> dict[str, str]:
    if not spec.enabled:
        return {doc_id: "unsplit" for doc_id in group_ids}
    groups = sorted(set(group_ids.values()))
    train_end = float(spec.train_ratio)
    validation_end = train_end + float(spec.validation_ratio)
    group_split: dict[str, str] = {}
    for group_id in groups:
        value = _unit_interval(str(spec.seed), group_id)
        group_split[group_id] = "train" if value < train_end else "validation" if value < validation_end else "test"
    return {doc_id: group_split[group_id] for doc_id, group_id in group_ids.items()}


def _asset_payload(asset_id: str, snapshot_assets: dict[str, dict[str, Any]], *, origin: str) -> dict[str, Any]:
    frozen = snapshot_assets.get(asset_id)
    if frozen is None:
        raise RuntimeError(f"asset {asset_id} missing from Knowledge Library snapshot")
    representation = _raw_representation(frozen) if origin == "raw" else _derived_representation(frozen)
    if representation is None:
        raise RuntimeError(f"asset {asset_id} missing {origin} representation in Knowledge Library snapshot")
    return {
        "asset_id": asset_id,
        "kind": frozen.get("kind"),
        "origin": origin,
        "media_type": representation.get("media_type"),
        "path": representation.get("path"),
        "checksum": frozen.get("checksum"),
        "size_bytes": representation.get("size_bytes"),
        "license": representation.get("license", {}),
        "metadata": representation.get("metadata", {}),
    }


def _license_label(value: dict[str, Any]) -> str:
    for key in ("spdx", "id", "name", "license"):
        item = value.get(key)
        if isinstance(item, str) and item.strip():
            return item.strip()
    return "unknown"


def _media_governance(input_payload: dict[str, Any]) -> dict[str, Any]:
    media = input_payload.get("media", {})
    rows = [media] if isinstance(media, dict) else list(media) if isinstance(media, list) else []
    semantics = [classify_license(_license_label(dict(item.get("license") or {}))) for item in rows if isinstance(item, dict)]
    return {
        "licenses": sorted({item.license_id for item in semantics}),
        "commercial_allowed": bool(semantics) and all(item.commercial_allowed for item in semantics),
        "manual_review_required": any(item.manual_review_required for item in semantics) or not semantics,
        "attribution_required": any(item.attribution_required for item in semantics),
        "share_alike": any(item.share_alike for item in semantics),
    }


def _media_governance_errors(input_payload: dict[str, Any], governance_spec: GovernanceSpec) -> list[str]:
    governance = _media_governance(input_payload)
    errors: list[str] = []
    if governance_spec.manual_review == "exclude" and governance["manual_review_required"]:
        errors.append("media governance requires manual review")
    if governance_spec.require_commercial_allowed and not governance["commercial_allowed"]:
        errors.append("media license does not allow or prove commercial use")
    return errors


def _sample_fingerprint(payload: dict[str, Any]) -> str:
    return sha256_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


def _sample(
    *,
    document: dict[str, Any],
    modality: str,
    task: str,
    input_payload: dict[str, Any],
    output_payload: dict[str, Any],
    asset_id: str,
    annotation_ref: dict[str, Any],
    split: str,
    lineage_group_id: str,
    governance_errors_list: list[str],
    knowledge_snapshot_fingerprint: str,
    source_snapshot: str,
    annotation_id: str | None = None,
    temporal_annotation_id: str | None = None,
) -> dict[str, Any]:
    media_governance = _media_governance(input_payload)
    metadata = {
        "modality": modality,
        "split": split,
        "lineage_group_id": lineage_group_id,
        "source_ids": list(document.get("source_ids", ())),
        "source_licenses": list(document.get("knowledge_snapshot", {}).get("licenses", [])),
        "knowledge_governance": dict(document.get("knowledge_snapshot", {}).get("governance", {})),
        "media_governance": media_governance,
        "knowledge_snapshot_fingerprint": knowledge_snapshot_fingerprint,
        "vault_source_snapshot": source_snapshot,
        "annotation_ref": annotation_ref,
    }
    core = {
        "document_id": str(document["id"]),
        "asset_id": asset_id,
        "annotation_id": annotation_id,
        "temporal_annotation_id": temporal_annotation_id,
        "task": task,
        "input": input_payload,
        "output": output_payload,
        "metadata": metadata,
        "errors": governance_errors_list,
    }
    fingerprint = _sample_fingerprint(core)
    return {
        "id": stable_id("sample", fingerprint),
        "chunk_id": None,
        "document_id": str(document["id"]),
        "asset_id": asset_id,
        "annotation_id": annotation_id,
        "temporal_annotation_id": temporal_annotation_id,
        "task": task,
        "input": input_payload,
        "output": output_payload,
        "metadata": metadata,
        "fingerprint": fingerprint,
        "valid": not governance_errors_list,
        "validation": {"errors": list(governance_errors_list)},
    }


def multimodal_split_integrity(samples: list[dict[str, Any]]) -> dict[str, Any]:
    dimensions: dict[str, dict[str, set[str]]] = {
        "document": {}, "source": {}, "lineage_group": {}, "asset": {}, "annotation": {}
    }
    for sample in samples:
        if not sample.get("valid"):
            continue
        split = str(sample["metadata"].get("split", "unsplit"))
        dimensions["document"].setdefault(str(sample["document_id"]), set()).add(split)
        group_id = str(sample["metadata"].get("lineage_group_id") or "")
        if group_id:
            dimensions["lineage_group"].setdefault(group_id, set()).add(split)
        for source_id in sample["metadata"].get("source_ids", []):
            dimensions["source"].setdefault(str(source_id), set()).add(split)
        media = sample.get("input", {}).get("media", {})
        assets = [media] if isinstance(media, dict) else list(media) if isinstance(media, list) else []
        for asset in assets:
            if isinstance(asset, dict) and asset.get("asset_id"):
                dimensions["asset"].setdefault(str(asset["asset_id"]), set()).add(split)
        ref = sample["metadata"].get("annotation_ref", {})
        if isinstance(ref, dict) and ref.get("id"):
            dimensions["annotation"].setdefault(str(ref["id"]), set()).add(split)
    report: dict[str, Any] = {}
    any_leaks = False
    for name, values in dimensions.items():
        leaks = sorted(key for key, splits in values.items() if len(splits) > 1)
        report[f"{name}_leaks"] = leaks
        any_leaks = any_leaks or bool(leaks)
    report["passed"] = not any_leaks
    return report


def _vision_output(item: dict[str, Any]) -> dict[str, Any]:
    return dict(item.get("payload", {}))


def _video_output(item: dict[str, Any]) -> dict[str, Any]:
    return dict(item.get("payload", {}))


class MultimodalDatasetFactory:
    """Strategic multimodal Dataset Factory bound to a frozen Knowledge Library snapshot."""

    def __init__(self, vault: KnowledgeVault, *, clock: Callable[[], str] = utc_now_iso) -> None:
        self.vault = vault
        self.clock = clock

    def compile(self, spec: MultimodalTrainingSpec, *, knowledge_snapshot: dict[str, Any]) -> CompilationReport:
        spec.validate()
        validate_snapshot(knowledge_snapshot)
        binding = snapshot_binding(knowledge_snapshot)
        requested = set(spec.document_ids)
        outside = sorted(requested - set(binding))
        if outside:
            raise ValueError("multimodal document_ids outside Knowledge Library snapshot: " + ", ".join(outside))

        class _Input:
            latest_only = False
            media_types: tuple[str, ...] = ()
            source_kinds: tuple[str, ...] = ()
            metadata: dict[str, Any] = {}
            def __init__(self) -> None:
                self.document_ids = tuple(sorted(requested or set(binding)))
                self.languages = tuple(normalize_language(item) for item in spec.languages)

        with SQLiteVault(self.vault.config.database_path) as database:
            documents = load_documents(database, _Input())
        documents = bind_documents_to_snapshot(documents, knowledge_snapshot)
        if not documents:
            raise ValueError("multimodal snapshot selection produced zero documents")

        details: dict[str, dict[str, Any]] = {}
        snapshot_assets = _asset_index(knowledge_snapshot)
        frozen_errors: dict[str, list[str]] = {}
        for document in documents:
            doc_id = str(document["id"])
            detail = self.vault.get_document(doc_id)
            if detail is None:
                raise RuntimeError(f"snapshot document missing from Vault: {doc_id}")
            details[doc_id] = detail
            frozen = binding[doc_id]
            errors: list[str] = []
            allowed_assets = set(str(item) for item in frozen.get("asset_ids", []))
            current_raw = {str(item.get("id")) for item in detail.get("assets", [])}
            missing_assets = sorted(allowed_assets - current_raw)
            if missing_assets:
                errors.append("frozen raw assets missing: " + ", ".join(missing_assets))
            if spec.require_annotation_snapshot_match:
                errors.extend(_annotation_snapshot_errors(self.vault, detail=detail, frozen_document=frozen))
            if spec.require_asset_integrity:
                for asset_id in sorted(allowed_assets):
                    frozen_asset = snapshot_assets.get(asset_id)
                    if frozen_asset is None:
                        errors.append(f"raw asset absent from snapshot assets: {asset_id}")
                        continue
                    rep = _raw_representation(frozen_asset)
                    if rep is None:
                        errors.append(f"raw representation absent from snapshot: {asset_id}")
                        continue
                    errors.extend(
                        f"raw asset {asset_id}: {item}"
                        for item in _verify_frozen_file(
                            self.vault,
                            path=str(rep["path"]),
                            checksum=str(frozen_asset["checksum"]),
                            size_bytes=int(rep["size_bytes"]),
                        )
                    )
                for lineage in _reachable_derived_lineage(knowledge_snapshot, frozen):
                    asset_id = str(lineage.get("asset_id") or "")
                    frozen_asset = snapshot_assets.get(asset_id)
                    if not asset_id or frozen_asset is None:
                        errors.append(f"derived asset missing from snapshot lineage: {asset_id}")
                        continue
                    rep = _derived_representation(frozen_asset)
                    if rep is None:
                        errors.append(f"derived representation absent from snapshot: {asset_id}")
                        continue
                    errors.extend(
                        f"derived asset {asset_id}: {item}"
                        for item in _verify_frozen_file(
                            self.vault,
                            path=str(rep["path"]),
                            checksum=str(frozen_asset["checksum"]),
                            size_bytes=int(rep["size_bytes"]),
                        )
                    )
            frozen_errors[doc_id] = list(dict.fromkeys(errors))
        mismatch = {doc: errors for doc, errors in frozen_errors.items() if errors}
        if mismatch:
            first_doc = sorted(mismatch)[0]
            raise RuntimeError(
                f"multimodal snapshot binding failed for {first_doc}: " + "; ".join(mismatch[first_doc])
            )

        group_ids = _media_lineage_groups(documents, details, knowledge_snapshot)
        splits = _split_assignments(group_ids, spec.split)
        recipe_payload = _canonical_spec(spec)
        recipe_fingerprint = sha256_text(json.dumps(recipe_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
        source_payload = {
            "knowledge_snapshot": str(knowledge_snapshot["fingerprint"]),
            "documents": [
                {
                    "id": str(document["id"]),
                    "checksum": str(document["normalized_checksum"]),
                    "asset_links": binding[str(document["id"])].get("asset_links", []),
                    "annotation_counts": binding[str(document["id"])].get("annotation_counts", {}),
                }
                for document in sorted(documents, key=lambda item: str(item["id"]))
            ],
        }
        source_snapshot = stable_id("vault", sha256_text(json.dumps(source_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))))

        samples: list[dict[str, Any]] = []
        modalities = set(spec.modalities)
        vision_tasks = set(spec.vision_tasks)
        video_tasks = set(spec.video_tasks)
        for document in documents:
            doc_id = str(document["id"])
            detail = details[doc_id]
            frozen = binding[doc_id]
            frozen_asset_ids = set(str(item) for item in frozen.get("asset_ids", []))
            allowed_derived = _allowed_derived_assets(knowledge_snapshot, frozen)
            base_errors = governance_errors(document, spec.governance)
            split = splits[doc_id]
            group_id = group_ids[doc_id]

            if "ocr" in modalities:
                for region in detail.get("ocr_regions", []):
                    asset_id = str(region.get("asset_id") or "")
                    if asset_id not in frozen_asset_ids:
                        continue
                    media = _asset_payload(asset_id, snapshot_assets, origin="raw")
                    if media.get("kind") != "image":
                        continue
                    annotation_ref = {"kind": "ocr_region", "id": str(region["region_id"]), "ordinal": int(region["ordinal"])}
                    samples.append(_sample(
                        document=document, modality="ocr", task="ocr_transcription",
                        input_payload={"media": media, "bbox": region.get("bbox"), "page_number": region.get("page_number")},
                        output_payload={"text": str(region.get("text") or "")}, asset_id=asset_id,
                        annotation_ref=annotation_ref, split=split, lineage_group_id=group_id,
                        governance_errors_list=list(dict.fromkeys([*base_errors, *_media_governance_errors({"media": media, "bbox": region.get("bbox"), "page_number": region.get("page_number")}, spec.governance)])),
                        knowledge_snapshot_fingerprint=str(knowledge_snapshot["fingerprint"]), source_snapshot=source_snapshot,
                    ))

            if "stt" in modalities:
                for segment in detail.get("transcript_segments", []):
                    asset_id = str(segment.get("asset_id") or "")
                    if asset_id not in frozen_asset_ids:
                        continue
                    media = _asset_payload(asset_id, snapshot_assets, origin="raw")
                    if media.get("kind") != "audio":
                        continue
                    annotation_ref = {"kind": "transcript_segment", "id": str(segment["segment_id"]), "ordinal": int(segment["ordinal"])}
                    samples.append(_sample(
                        document=document, modality="stt", task="speech_transcription",
                        input_payload={"media": media, "start_ms": int(segment["start_ms"]), "end_ms": int(segment["end_ms"]), "speaker": segment.get("speaker")},
                        output_payload={"text": str(segment.get("text") or "")}, asset_id=asset_id,
                        annotation_ref=annotation_ref, split=split, lineage_group_id=group_id,
                        governance_errors_list=list(dict.fromkeys([*base_errors, *_media_governance_errors({"media": media, "start_ms": int(segment["start_ms"]), "end_ms": int(segment["end_ms"]), "speaker": segment.get("speaker")}, spec.governance)])),
                        knowledge_snapshot_fingerprint=str(knowledge_snapshot["fingerprint"]), source_snapshot=source_snapshot,
                    ))

            if "vision" in modalities:
                for annotation in detail.get("vision_annotations", []):
                    if int(annotation.get("active", 1)) != 1:
                        continue
                    if vision_tasks and str(annotation.get("task")) not in vision_tasks:
                        continue
                    asset_id = str(annotation.get("asset_id") or "")
                    if asset_id not in frozen_asset_ids:
                        continue
                    media = _asset_payload(asset_id, snapshot_assets, origin="raw")
                    annotation_ref = {"kind": "vision_annotation", "id": str(annotation["id"]), "fingerprint": str(annotation.get("fingerprint") or "")}
                    samples.append(_sample(
                        document=document, modality="vision", task=str(annotation["task"]),
                        input_payload={"media": media}, output_payload=_vision_output(annotation), asset_id=asset_id,
                        annotation_ref=annotation_ref, split=split, lineage_group_id=group_id,
                        governance_errors_list=list(dict.fromkeys([*base_errors, *_media_governance_errors({"media": media}, spec.governance)])),
                        knowledge_snapshot_fingerprint=str(knowledge_snapshot["fingerprint"]), source_snapshot=source_snapshot,
                        annotation_id=str(annotation["id"]),
                    ))

            if "video" in modalities:
                with SQLiteVault(self.vault.config.database_path) as database:
                    for annotation in detail.get("temporal_annotations", []):
                        if int(annotation.get("active", 1)) != 1:
                            continue
                        if video_tasks and str(annotation.get("task")) not in video_tasks:
                            continue
                        asset_id = str(annotation.get("video_asset_id") or "")
                        if asset_id not in frozen_asset_ids:
                            continue
                        raw_media = _asset_payload(asset_id, snapshot_assets, origin="raw")
                        frame_rows = database.frames_for_temporal_annotation(str(annotation["id"]))
                        frames: list[dict[str, Any]] = []
                        invalid_frame = False
                        for row in frame_rows:
                            frame_id = str(row["frame_asset_id"])
                            if frame_id not in allowed_derived:
                                invalid_frame = True
                                break
                            payload = _asset_payload(frame_id, snapshot_assets, origin="derived")
                            payload.update({"timestamp_ms": int(row["timestamp_ms"]), "role": str(row["role"]), "distance_ms": int(row["distance_ms"])})
                            frames.append(payload)
                        if invalid_frame:
                            raise RuntimeError(f"temporal annotation {annotation['id']} references a frame outside frozen snapshot lineage")
                        annotation_ref = {
                            "kind": "temporal_annotation", "id": str(annotation["id"]),
                            "fingerprint": str(annotation.get("fingerprint") or ""),
                            "start_ms": int(annotation["start_ms"]), "end_ms": int(annotation["end_ms"]),
                        }
                        samples.append(_sample(
                            document=document, modality="video", task=str(annotation["task"]),
                            input_payload={"media": [raw_media, *frames], "start_ms": int(annotation["start_ms"]), "end_ms": int(annotation["end_ms"])},
                            output_payload=_video_output(annotation), asset_id=asset_id,
                            annotation_ref=annotation_ref, split=split, lineage_group_id=group_id,
                            governance_errors_list=list(dict.fromkeys([*base_errors, *_media_governance_errors({"media": [raw_media, *frames], "start_ms": int(annotation["start_ms"]), "end_ms": int(annotation["end_ms"])}, spec.governance)])),
                            knowledge_snapshot_fingerprint=str(knowledge_snapshot["fingerprint"]), source_snapshot=source_snapshot,
                            temporal_annotation_id=str(annotation["id"]),
                        ))

        if not samples:
            raise ValueError("multimodal training selected zero annotations/samples")
        samples.sort(key=lambda item: item["id"])
        integrity = multimodal_split_integrity(samples)
        if spec.split.enabled and not integrity["passed"]:
            raise RuntimeError("multimodal split integrity failed")
        valid = [item for item in samples if item["valid"]]
        generated_count = len(samples)
        sample_count = len(valid)
        rejected_count = generated_count - sample_count
        quality_score = round(100.0 * sample_count / generated_count, 2) if generated_count else 0.0

        dataset_fingerprint = sha256_text(json.dumps({
            "recipe_fingerprint": recipe_fingerprint,
            "source_snapshot": source_snapshot,
            "knowledge_snapshot_fingerprint": knowledge_snapshot["fingerprint"],
            "compiler_version": __version__,
            "samples": [{"id": item["id"], "fingerprint": item["fingerprint"], "split": item["metadata"]["split"]} for item in valid],
        }, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
        dataset_id = stable_id("ds", sha256_text(f"{recipe_fingerprint}\0{source_snapshot}\0{knowledge_snapshot['fingerprint']}\0{spec.output_format}\0{__version__}"))
        with SQLiteVault(self.vault.config.database_path) as database:
            existing = database.get_dataset(dataset_id)
            if existing is not None and str(existing[0]["fingerprint"]) != dataset_fingerprint:
                raise RuntimeError("existing multimodal dataset id has a different fingerprint")
            created_at = str(existing[0]["created_at"]) if existing is not None else self.clock()
        now = self.clock()

        derived_file = self.vault.config.derived_path / dataset_id / "samples.jsonl"
        export_file = self.vault.config.exports_path / dataset_id / f"{spec.output_format}.jsonl"
        manifest_file = self.vault.config.exports_path / dataset_id / "manifest.json"
        assert_training_samples_allowed(
            self.vault.config.root,
            samples,
            boundary="strategic multimodal training artifact materialization",
        )
        _, canonical_checksum = write_jsonl(derived_file, (
            {key: item[key] for key in ("id", "task", "input", "output", "metadata", "fingerprint", "valid", "validation")}
            for item in samples
        ))
        _, export_checksum = write_jsonl(export_file, (
            {"id": item["id"], "task": item["task"], "input": item["input"], "output": item["output"], "metadata": item["metadata"]}
            for item in valid
        ))
        split_files: dict[str, dict[str, Any]] = {}
        if spec.split.enabled:
            for split_name in ("train", "validation", "test"):
                path = self.vault.config.exports_path / dataset_id / "splits" / f"{split_name}.{spec.output_format}.jsonl"
                rows = [
                    {"id": item["id"], "task": item["task"], "input": item["input"], "output": item["output"], "metadata": item["metadata"]}
                    for item in valid if item["metadata"]["split"] == split_name
                ]
                count, checksum = write_jsonl(path, rows)
                split_files[split_name] = {"path": path.relative_to(self.vault.config.root).as_posix(), "sha256": checksum, "sample_count": count}

        modality_counts: dict[str, int] = {}
        task_counts: dict[str, int] = {}
        for item in valid:
            modality = str(item["metadata"]["modality"])
            modality_counts[modality] = modality_counts.get(modality, 0) + 1
            task_counts[str(item["task"])] = task_counts.get(str(item["task"]), 0) + 1
        manifest = {
            "dataset_id": dataset_id,
            "name": spec.name,
            "task": "multimodal_training",
            "version": spec.version,
            "source_snapshot": source_snapshot,
            "knowledge_snapshot_fingerprint": str(knowledge_snapshot["fingerprint"]),
            "generated_count": generated_count,
            "sample_count": sample_count,
            "rejected_count": rejected_count,
            "quality_score": quality_score,
            "quality_scope": "multimodal_integrity_lineage_governance_and_split_structure_only",
            "recipe": recipe_payload,
            "recipe_fingerprint": recipe_fingerprint,
            "compiler_version": __version__,
            "fingerprint": dataset_fingerprint,
            "created_at": created_at,
            "updated_at": now,
            "document_count": len(documents),
            "modality_counts": dict(sorted(modality_counts.items())),
            "task_counts": dict(sorted(task_counts.items())),
            "split": {**asdict(spec.split), "integrity": integrity, "sample_counts": {name: info["sample_count"] for name, info in split_files.items()}},
            "governance": asdict(spec.governance),
            "lineage": {
                "parent_knowledge_snapshot": str(knowledge_snapshot["fingerprint"]),
                "vault_media_snapshot": source_snapshot,
                "grouping": "shared-source-or-asset connected components",
                "lineage_group_count": len(set(group_ids.values())),
                "annotation_binding": "snapshot-sidecar-checksum-and-count-v1",
            },
            "files": {
                "canonical_samples": {"path": derived_file.relative_to(self.vault.config.root).as_posix(), "sha256": canonical_checksum},
                "export": {"path": export_file.relative_to(self.vault.config.root).as_posix(), "sha256": export_checksum},
                "splits": split_files,
            },
        }
        write_json(manifest_file, manifest)
        dataset_payload = {
            "id": dataset_id, "name": spec.name, "task": "multimodal_training", "version": spec.version,
            "recipe": recipe_payload, "recipe_fingerprint": recipe_fingerprint, "source_snapshot": source_snapshot,
            "output_format": spec.output_format, "status": "completed" if valid else "completed_empty",
            "generated_count": generated_count, "sample_count": sample_count, "rejected_count": rejected_count,
            "quality_score": quality_score, "fingerprint": dataset_fingerprint,
            "export_path": export_file.relative_to(self.vault.config.root).as_posix(),
            "manifest_path": manifest_file.relative_to(self.vault.config.root).as_posix(),
            "created_at": created_at, "updated_at": now,
        }
        with SQLiteVault(self.vault.config.database_path) as database:
            database.store_dataset(dataset=dataset_payload, samples=samples)
            database.commit()
        if DatasetRegistry(self.vault).verify(dataset_id)["status"] != "pass":
            raise RuntimeError("multimodal dataset registry verification failed after persistence")
        return CompilationReport(
            dataset_id=dataset_id, status=dataset_payload["status"], document_count=len(documents),
            chunk_count=0, generated_count=generated_count, sample_count=sample_count, rejected_count=rejected_count,
            quality_score=quality_score, source_snapshot=source_snapshot, fingerprint=dataset_fingerprint,
            output_format=spec.output_format, export_path=str(export_file), manifest_path=str(manifest_file),
        )
