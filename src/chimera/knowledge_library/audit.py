from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from chimera.compiler.source import license_label
from chimera.intelligence.scoring import char_ngram_cosine, token_jaccard
from chimera.knowledge_library.integrity import compute_snapshot_fingerprint
from chimera.publisher.licensing import classify_license
from chimera.vault.deduplication import sha256_bytes, sha256_text, stable_id
from chimera.vault.repository import KnowledgeVault
from chimera.vault.sqlite import SQLiteVault

_EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
_PHONE = re.compile(r"(?<!\d)(?:\+?62|0)8\d{7,11}(?!\d)")
_NIK = re.compile(r"(?<!\d)\d{16}(?!\d)")


def _integrity_issue(code: str, **payload: Any) -> dict[str, Any]:
    return {"severity": "error", "code": code, **payload}


def _safe_vault_path(root: Path, relative_path: str) -> Path | None:
    relative = Path(relative_path)
    if relative.is_absolute():
        return None
    root_resolved = root.resolve()
    candidate = (root_resolved / relative).resolve()
    if not candidate.is_relative_to(root_resolved):
        return None
    return candidate


def _path_integrity(path: Path, *, checksum: str, size_bytes: int | None = None) -> str:
    if not path.is_file():
        return "missing"
    data = path.read_bytes()
    if size_bytes is not None and len(data) != size_bytes:
        return "size_mismatch"
    if sha256_bytes(data) != checksum:
        return "checksum_mismatch"
    return "ok"


def _asset_governance(snapshot: dict[str, Any]) -> dict[str, int]:
    semantics = []
    for asset in snapshot.get("assets", []):
        for representation in asset.get("representations", []):
            semantics.append(classify_license(license_label(representation.get("license") or {})))
    return {
        "commercial_disallowed_representations": sum(not item.commercial_allowed for item in semantics),
        "manual_review_representations": sum(item.manual_review_required for item in semantics),
        "attribution_required_representations": sum(item.attribution_required for item in semantics),
    }


def audit_library(vault: KnowledgeVault, snapshot: dict[str, Any]) -> dict[str, Any]:
    integrity_issues = list(snapshot.get("integrity_issues", []))
    expected_snapshot_fingerprint = compute_snapshot_fingerprint(snapshot)
    if snapshot.get("fingerprint") != expected_snapshot_fingerprint:
        integrity_issues.append(_integrity_issue(
            "snapshot_fingerprint_mismatch",
            expected_fingerprint=expected_snapshot_fingerprint,
        ))
    pii_counts = {"email": 0, "phone": 0, "nik_candidate": 0}
    documents = snapshot["documents"]
    verified_normalized = 0
    for item in documents:
        path = vault.normalized_store.path_for(str(item["normalized_checksum"]), ".txt")
        status = _path_integrity(path, checksum=str(item["normalized_checksum"]))
        if status == "missing":
            integrity_issues.append(_integrity_issue("normalized_object_missing", document_id=item["id"]))
        elif status != "ok":
            integrity_issues.append(_integrity_issue("normalized_object_checksum_mismatch", document_id=item["id"]))
        else:
            verified_normalized += 1
        content = str(item["content"])
        pii_counts["email"] += len(_EMAIL.findall(content))
        pii_counts["phone"] += len(_PHONE.findall(content))
        pii_counts["nik_candidate"] += len(_NIK.findall(content))

    # Multimodal/asset integrity is part of Knowledge Library integrity. Assets
    # stay authoritative in Vault; the snapshot only carries stable references.
    assets = snapshot.get("assets", [])
    asset_ids = {str(item["id"]) for item in assets}
    raw_linked_ids = {
        str(link["asset_id"])
        for document in documents
        for link in document.get("asset_links", [])
    }
    derived_lineage_ids = {
        str(item["asset_id"])
        for item in snapshot.get("asset_lineage", [])
    }
    total_representations = 0
    verified_representations = 0
    raw_representations = 0
    derived_representations = 0
    raw_linked_representations = 0
    derived_with_lineage = 0
    for asset in assets:
        asset_id = str(asset["id"])
        expected_checksum = str(asset["checksum"])
        for representation in asset.get("representations", []):
            total_representations += 1
            origin = str(representation["origin"])
            path = _safe_vault_path(vault.config.root, str(representation["path"]))
            status = "unsafe_path" if path is None else _path_integrity(
                path,
                checksum=expected_checksum,
                size_bytes=int(representation["size_bytes"]),
            )
            if status == "ok":
                verified_representations += 1
            else:
                integrity_issues.append(_integrity_issue(
                    f"asset_representation_{status}",
                    asset_id=asset_id,
                    origin=origin,
                    path=str(representation["path"]),
                ))
            if origin == "raw":
                raw_representations += 1
                if asset_id in raw_linked_ids:
                    raw_linked_representations += 1
                else:
                    integrity_issues.append(_integrity_issue(
                        "raw_asset_without_document_link", asset_id=asset_id
                    ))
            elif origin == "derived":
                derived_representations += 1
                if asset_id in derived_lineage_ids:
                    derived_with_lineage += 1
                else:
                    integrity_issues.append(_integrity_issue(
                        "derived_asset_without_lineage", asset_id=asset_id
                    ))

    # Annotation sidecars are derived evidence artifacts but intentionally are not
    # first-class assets. Verify the checksum/path recorded on document_assets.
    sidecars_seen: set[tuple[str, str]] = set()
    verified_sidecars = 0
    for document in documents:
        for link in document.get("asset_links", []):
            metadata = link.get("metadata") or {}
            checksum = metadata.get("annotation_checksum")
            relative_path = metadata.get("annotation_path")
            if not isinstance(checksum, str) or not isinstance(relative_path, str):
                continue
            key = (checksum, relative_path)
            if key in sidecars_seen:
                continue
            sidecars_seen.add(key)
            sidecar_path = _safe_vault_path(vault.config.root, relative_path)
            status = "unsafe_path" if sidecar_path is None else _path_integrity(sidecar_path, checksum=checksum)
            if status == "ok":
                verified_sidecars += 1
            else:
                integrity_issues.append(_integrity_issue(
                    f"annotation_sidecar_{status}",
                    document_id=document["id"],
                    asset_id=link["asset_id"],
                    annotation_kind=metadata.get("annotation_kind"),
                ))

    # Validate lineage references independently of SQLite foreign keys so a
    # snapshot can be audited after export/reconstruction.
    document_ids = {str(item["id"]) for item in documents}
    for lineage in snapshot.get("asset_lineage", []):
        if str(lineage["asset_id"]) not in asset_ids:
            integrity_issues.append(_integrity_issue(
                "asset_lineage_missing_child_asset", lineage_key=lineage["lineage_key"]
            ))
        parent_document_id = lineage.get("parent_document_id")
        parent_asset_id = lineage.get("parent_asset_id")
        if parent_document_id is not None and str(parent_document_id) not in document_ids:
            integrity_issues.append(_integrity_issue(
                "asset_lineage_missing_parent_document", lineage_key=lineage["lineage_key"]
            ))
        if parent_asset_id is not None and str(parent_asset_id) not in asset_ids:
            integrity_issues.append(_integrity_issue(
                "asset_lineage_missing_parent_asset", lineage_key=lineage["lineage_key"]
            ))

    # Corpus-adaptive rare-token buckets avoid common boilerplate exploding into
    # O(n^2) candidate sets. Token sets are materialized once, so scoring does
    # not repeatedly tokenize the same documents. Semantic dedup remains a
    # separate model-backed path; this audit is deliberately lexical/near-exact.
    token_re = re.compile(r"[^\W_]+", flags=re.UNICODE)
    token_sets = [set(token_re.findall(str(item["content"]).casefold())) for item in documents]
    document_frequency: dict[str, int] = {}
    for tokens in token_sets:
        for token in tokens:
            document_frequency[token] = document_frequency.get(token, 0) + 1
    max_bucket_frequency = max(8, min(64, max(1, len(documents) // 20)))
    buckets: dict[str, list[int]] = {}
    for index, tokens in enumerate(token_sets):
        signature = sorted(
            tokens,
            key=lambda token: (document_frequency[token], sha256_text(token), token),
        )[:8]
        for token in signature:
            if document_frequency[token] <= max_bucket_frequency:
                buckets.setdefault(token, []).append(index)
    candidate_pairs: set[tuple[int, int]] = set()
    for members in buckets.values():
        unique = sorted(set(members))
        for left_i, left_index in enumerate(unique):
            for right_index in unique[left_i + 1:]:
                candidate_pairs.add((left_index, right_index))

    near_pairs: list[dict[str, Any]] = []
    for left_index, right_index in sorted(candidate_pairs):
        left, right = documents[left_index], documents[right_index]
        if left["normalized_checksum"] == right["normalized_checksum"]:
            continue
        left_tokens, right_tokens = token_sets[left_index], token_sets[right_index]
        union = left_tokens | right_tokens
        jac = len(left_tokens & right_tokens) / len(union) if union else 1.0
        if jac < 0.80:
            continue
        char = char_ngram_cosine(str(left["content"]), str(right["content"]))
        if char >= 0.82:
            near_pairs.append({
                "left": left["id"], "right": right["id"],
                "token_jaccard": round(jac, 6), "char_ngram_cosine": round(char, 6),
            })
            if len(near_pairs) >= 250:
                break

    source_count = sum(len(item["source_ids"]) for item in documents)
    lineage_versions = sum(
        len(line["versions"])
        for item in documents for line in item["lineage"]
    )
    known_license = sum(1 for item in documents if item["licenses"] != ["unknown"])
    known_language = sum(1 for item in documents if item["language"] != "und")
    assertions = snapshot["assertions"]
    provenance_assertions = sum(1 for item in assertions if item.get("evidence"))
    annotation_counts = {
        key: sum(int(item.get("annotation_counts", {}).get(key, 0)) for item in documents)
        for key in (
            "ocr_regions", "transcript_segments", "vision_annotations",
            "video_frames", "temporal_annotations",
        )
    }
    report = {
        "contract": "chimera.knowledge_library_audit.v3",
        "snapshot_fingerprint": snapshot["fingerprint"],
        "counts": {
            "documents": len(documents), "assertions": len(assertions), "sources": source_count,
            "exact_duplicate_source_observations": max(0, source_count - len(documents)),
            "lineage_versions": lineage_versions, "near_duplicate_candidates": len(near_pairs),
            "near_duplicate_candidate_pairs_scored": len(candidate_pairs),
            "assets": len(assets),
            "asset_representations": total_representations,
            "raw_asset_representations": raw_representations,
            "derived_asset_representations": derived_representations,
            "asset_lineage_records": len(snapshot.get("asset_lineage", [])),
            "annotation_sidecars": len(sidecars_seen),
            **annotation_counts,
        },
        "coverage": {
            "language": known_language / len(documents) if documents else 1.0,
            "known_license": known_license / len(documents) if documents else 1.0,
            "assertion_provenance": provenance_assertions / len(assertions) if assertions else 1.0,
            "normalized_integrity": verified_normalized / len(documents) if documents else 1.0,
            "asset_representation_integrity": verified_representations / total_representations if total_representations else 1.0,
            "raw_asset_document_linkage": raw_linked_representations / raw_representations if raw_representations else 1.0,
            "derived_asset_lineage": derived_with_lineage / derived_representations if derived_representations else 1.0,
            "annotation_sidecar_integrity": verified_sidecars / len(sidecars_seen) if sidecars_seen else 1.0,
        },
        "governance": {
            "commercial_disallowed_documents": sum(1 for item in documents if not item["governance"]["commercial_allowed"]),
            "manual_review_documents": sum(1 for item in documents if item["governance"]["manual_review_required"]),
            "attribution_required_documents": sum(1 for item in documents if item["governance"]["attribution_required"]),
            **_asset_governance(snapshot),
        },
        "privacy": {
            "candidate_counts": pii_counts,
            "raw_values_recorded": False,
            "review_required": any(pii_counts.values()),
        },
        "integrity_issues": sorted(
            integrity_issues,
            key=lambda item: (
                str(item.get("document_id", "")), str(item.get("asset_id", "")),
                str(item.get("lineage_key", "")), str(item.get("code", "")),
            ),
        ),
        "near_duplicate_candidates": near_pairs,
    }
    stable = json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    report["audit_id"] = stable_id("klaudit", sha256_text(stable))
    report["status"] = "pass" if not any(item.get("severity") == "error" for item in integrity_issues) else "fail"
    return report


def repair_normalized(vault: KnowledgeVault, snapshot: dict[str, Any]) -> int:
    repaired = 0
    by_id = {item["id"]: item for item in snapshot["documents"]}
    for row in vault.list_documents():
        document_id = str(row["id"])
        item = by_id.get(document_id)
        if item is None:
            continue
        expected = str(item["normalized_checksum"])
        matches = list(vault.config.normalized_path.rglob(f"{expected}*"))
        path = matches[0] if matches else None
        if path is not None and path.is_file() and sha256_bytes(path.read_bytes()) == expected:
            continue
        content = str(item["content"]).encode("utf-8")
        if sha256_bytes(content) != expected:
            continue
        target = vault.normalized_store.path_for(expected, ".txt")
        if target.exists():
            target.unlink()
        vault.normalized_store.put_bytes(content, expected, ".txt")
        repaired += 1
    return repaired


def repair_asset_representation(
    vault: KnowledgeVault,
    *,
    asset_id: str,
    origin: str,
    trusted_bytes: bytes,
) -> bool:
    """Repair one corrupted/missing asset representation from trusted bytes.

    The bytes must match the immutable asset checksum already recorded in Vault.
    This is intentionally fail-closed: Knowledge Library never regenerates or
    guesses media content on its own.
    """
    if origin not in {"raw", "derived"}:
        raise ValueError("origin must be raw or derived")
    with SQLiteVault(vault.config.database_path) as database:
        row = database.get_asset(asset_id, origin=origin)
    if row is None:
        raise ValueError(f"Asset representation not found: {asset_id}/{origin}")
    expected = str(row["checksum"])
    if sha256_bytes(trusted_bytes) != expected:
        raise ValueError("Trusted repair bytes do not match persisted asset checksum")
    relative_path = Path(str(row["path"]))
    target = _safe_vault_path(vault.config.root, str(relative_path))
    if target is None:
        raise ValueError("Persisted asset representation path escapes Vault root")
    suffix = "".join(relative_path.suffixes) or ".bin"
    if target.exists():
        target.unlink()
    store = vault.asset_store if origin == "raw" else vault.derived_store
    repaired = store.put_bytes(trusted_bytes, expected, suffix)
    if repaired != target:
        # ObjectStore paths are checksum-addressed. A mismatch would mean the
        # persisted representation contract drifted and must not be hidden.
        if repaired.exists():
            repaired.unlink()
        raise RuntimeError("Asset repair path conflicts with persisted representation path")
    return True


def repair_annotation_sidecar(
    vault: KnowledgeVault,
    *,
    relative_path: str,
    expected_checksum: str,
    trusted_bytes: bytes,
) -> bool:
    """Restore a checksum-addressed annotation sidecar from trusted bytes."""
    if sha256_bytes(trusted_bytes) != expected_checksum:
        raise ValueError("Trusted annotation bytes do not match expected checksum")
    target = _safe_vault_path(vault.config.root, relative_path)
    if target is None or not target.is_relative_to(vault.config.derived_path.resolve()):
        raise ValueError("Annotation sidecar path must stay inside the derived object store")
    relative = Path(relative_path)
    suffix = "".join(relative.suffixes) or ".json"
    if target.exists():
        target.unlink()
    repaired = vault.derived_store.put_bytes(trusted_bytes, expected_checksum, suffix)
    if repaired != target:
        if repaired.exists():
            repaired.unlink()
        raise RuntimeError("Annotation repair path conflicts with persisted sidecar path")
    return True
