from __future__ import annotations

import json
from datetime import datetime, timezone
from collections import defaultdict
from typing import Any

from chimera.compiler.source import document_licenses
from chimera.knowledge_library.language import normalize_language
from chimera.knowledge_library.integrity import compute_snapshot_fingerprint
from chimera.knowledge_library.models import Assertion, ConflictDecision, EvidenceSpan
from chimera.publisher.licensing import classify_license
from chimera.vault.deduplication import sha256_text, stable_id
from chimera.vault.repository import KnowledgeVault
from chimera.vault.sqlite import SQLiteVault


def _stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _document_language(document: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    issues: list[dict[str, Any]] = []
    observed = sorted({
        normalize_language(str(item["provenance"].get("source_language")))
        for item in document.get("source_observations", [])
        if item["provenance"].get("source_language")
    } - {"und"})
    canonical = normalize_language(document.get("language"))
    if len(observed) > 1:
        issues.append({
            "severity": "error",
            "code": "language_metadata_conflict",
            "document_id": document["id"],
            "languages": observed,
        })
        return "und", issues
    if observed:
        if canonical != "und" and canonical != observed[0]:
            issues.append({
                "severity": "error",
                "code": "language_metadata_conflict",
                "document_id": document["id"],
                "languages": sorted({canonical, observed[0]}),
            })
            return "und", issues
        return observed[0], issues
    return canonical, issues


def _load_documents(vault: KnowledgeVault) -> list[dict[str, Any]]:
    # Projection reads are bulked deliberately: realistic libraries cannot afford
    # KnowledgeVault.get_document()'s multimodal fan-out queries per document.
    with SQLiteVault(vault.config.database_path) as database:
        document_rows = database.connection.execute(
            "SELECT * FROM documents ORDER BY id"
        ).fetchall()
        source_rows = database.connection.execute(
            """
            SELECT ds.document_id, s.id AS source_id, s.kind, s.locator,
                   s.metadata_json, s.collected_at, ds.provenance_json,
                   ds.license_json, ds.observed_at
            FROM document_sources ds
            JOIN sources s ON s.id = ds.source_id
            ORDER BY ds.document_id, s.id
            """
        ).fetchall()
        version_rows = database.connection.execute(
            """
            SELECT source_id, document_id, raw_checksum, normalized_checksum,
                   first_observed_at, last_observed_at, observation_count
            FROM source_versions
            ORDER BY source_id, first_observed_at, id
            """
        ).fetchall()
        asset_rows = database.connection.execute(
            "SELECT document_id, COUNT(*) AS asset_count FROM document_assets GROUP BY document_id"
        ).fetchall()

    observations: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in source_rows:
        item = dict(row)
        document_id = str(item.pop("document_id"))
        observations[document_id].append({
            "id": item["source_id"],
            "source_id": item["source_id"],
            "kind": item["kind"],
            "locator": item["locator"],
            "metadata": json.loads(item["metadata_json"]),
            "collected_at": item["collected_at"],
            "provenance": json.loads(item["provenance_json"]),
            "license": json.loads(item["license_json"]),
            "observed_at": item["observed_at"],
        })
    versions: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in version_rows:
        item = dict(row)
        versions[str(item.pop("source_id"))].append(item)
    asset_counts = {str(row["document_id"]): int(row["asset_count"]) for row in asset_rows}

    documents: list[dict[str, Any]] = []
    for row in document_rows:
        item = dict(row)
        document_id = str(item["id"])
        item["metadata"] = json.loads(item.pop("metadata_json"))
        item["license"] = json.loads(item.pop("license_json"))
        item["source_observations"] = observations.get(document_id, [])
        item["lineage_versions"] = versions
        item["asset_count"] = asset_counts.get(document_id, 0)
        documents.append(item)
    return documents



def _load_assets(vault: KnowledgeVault) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, dict[str, int]]]:
    """Load asset representations and lineage in deterministic bulk form.

    Knowledge Library snapshots must be able to prove that multimodal knowledge is
    backed by the same Vault assets/annotations that produced the normalized text.
    Volatile database timestamps are deliberately excluded from the projection.
    """
    with SQLiteVault(vault.config.database_path) as database:
        representation_rows = database.connection.execute(
            """
            SELECT a.id, a.kind, a.checksum, ar.origin, ar.media_type, ar.path,
                   ar.size_bytes, ar.license_json, ar.metadata_json
            FROM assets a
            JOIN asset_representations ar ON ar.asset_id = a.id
            ORDER BY a.id, ar.origin
            """
        ).fetchall()
        link_rows = database.connection.execute(
            """
            SELECT document_id, asset_id, source_id, role, metadata_json
            FROM document_assets
            ORDER BY document_id, asset_id, source_id, role
            """
        ).fetchall()
        lineage_rows = database.connection.execute(
            """
            SELECT lineage_key, asset_id, parent_document_id, parent_asset_id,
                   parent_chunk_id, recipe_fingerprint, generator_fingerprint,
                   generator_json, metadata_json, license_json
            FROM asset_lineage
            ORDER BY lineage_key
            """
        ).fetchall()
        count_rows: dict[str, list[Any]] = {
            "ocr_regions": database.connection.execute(
                "SELECT document_id, COUNT(*) AS count FROM ocr_regions GROUP BY document_id"
            ).fetchall(),
            "transcript_segments": database.connection.execute(
                "SELECT document_id, COUNT(*) AS count FROM transcript_segments GROUP BY document_id"
            ).fetchall(),
            "vision_annotations": database.connection.execute(
                "SELECT document_id, COUNT(*) AS count FROM vision_annotations WHERE active = 1 GROUP BY document_id"
            ).fetchall(),
            "video_frames": database.connection.execute(
                "SELECT document_id, COUNT(*) AS count FROM video_frames WHERE active = 1 GROUP BY document_id"
            ).fetchall(),
            "temporal_annotations": database.connection.execute(
                "SELECT document_id, COUNT(*) AS count FROM temporal_annotations WHERE active = 1 GROUP BY document_id"
            ).fetchall(),
        }

    representations_by_asset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    asset_headers: dict[str, dict[str, Any]] = {}
    for row in representation_rows:
        item = dict(row)
        asset_id = str(item["id"])
        asset_headers[asset_id] = {
            "id": asset_id,
            "kind": str(item["kind"]),
            "checksum": str(item["checksum"]),
        }
        representations_by_asset[asset_id].append({
            "origin": str(item["origin"]),
            "media_type": str(item["media_type"]),
            "path": str(item["path"]),
            "size_bytes": int(item["size_bytes"]),
            "license": json.loads(str(item["license_json"])),
            "metadata": json.loads(str(item["metadata_json"])),
        })

    assets = [
        {**asset_headers[asset_id], "representations": representations_by_asset[asset_id]}
        for asset_id in sorted(asset_headers)
    ]

    links_by_document: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in link_rows:
        item = dict(row)
        links_by_document[str(item["document_id"])].append({
            "asset_id": str(item["asset_id"]),
            "source_id": str(item["source_id"]),
            "role": str(item["role"]),
            "metadata": json.loads(str(item["metadata_json"])),
        })

    lineage: list[dict[str, Any]] = []
    for row in lineage_rows:
        item = dict(row)
        lineage.append({
            "lineage_key": str(item["lineage_key"]),
            "asset_id": str(item["asset_id"]),
            "parent_document_id": item["parent_document_id"],
            "parent_asset_id": item["parent_asset_id"],
            "parent_chunk_id": item["parent_chunk_id"],
            "recipe_fingerprint": str(item["recipe_fingerprint"]),
            "generator_fingerprint": str(item["generator_fingerprint"]),
            "generator": json.loads(str(item["generator_json"])),
            "metadata": json.loads(str(item["metadata_json"])),
            "license": json.loads(str(item["license_json"])),
        })

    annotation_counts: dict[str, dict[str, int]] = defaultdict(dict)
    for label, rows in count_rows.items():
        for row in rows:
            annotation_counts[str(row["document_id"])][label] = int(row["count"])
    return assets, lineage, links_by_document, annotation_counts

def _evidence(document: dict[str, Any], language: str) -> tuple[EvidenceSpan, ...]:
    content = str(document["content"])
    checksum = sha256_text(content)
    refs = []
    for source in document.get("source_observations", []):
        refs.append(EvidenceSpan(
            document_id=str(document["id"]),
            source_id=str(source["id"]),
            start_char=0,
            end_char=len(content),
            checksum=checksum,
        ))
    return tuple(sorted(refs, key=lambda item: item.source_id))


def _normalize_timestamp(value: Any, *, field: str) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field} must be an ISO-8601 timestamp: {text!r}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field} must include a timezone offset: {text!r}")
    return parsed.astimezone(timezone.utc).isoformat()


def _search_metadata(document: dict[str, Any]) -> dict[str, Any]:
    raw = document.get("metadata", {}).get("knowledge_search_metadata")
    return dict(raw) if isinstance(raw, dict) else {}


def _explicit_assertions(document: dict[str, Any], language: str) -> list[Assertion]:
    raw = document.get("metadata", {}).get("knowledge_assertions")
    if not isinstance(raw, list):
        return []
    result: list[Assertion] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        subject = str(entry.get("subject", "")).strip()
        predicate = str(entry.get("predicate", "")).strip()
        if not subject or not predicate or "value" not in entry:
            continue
        assertion_language = normalize_language(entry.get("language") or language)
        valid_from = _normalize_timestamp(entry.get("valid_from"), field="valid_from")
        valid_to = _normalize_timestamp(entry.get("valid_to"), field="valid_to")
        if valid_from is not None and valid_to is not None and valid_from >= valid_to:
            raise ValueError("valid_to must be later than valid_from")
        payload = {
            "subject": subject,
            "predicate": predicate,
            "value": entry["value"],
            "language": assertion_language,
            "valid_from": valid_from,
            "valid_to": valid_to,
            "document_id": document["id"],
        }
        assertion_id = stable_id("ka", sha256_text(_stable_json(payload)))
        result.append(Assertion(
            id=assertion_id,
            subject=subject,
            predicate=predicate,
            value=entry["value"],
            language=assertion_language,
            valid_from=valid_from,
            valid_to=valid_to,
            confidence=float(entry.get("confidence", 1.0)),
            evidence=_evidence(document, assertion_language),
            supersedes=tuple(sorted(str(x) for x in entry.get("supersedes", []) if x)),
            parallel=bool(entry.get("parallel", False)),
            metadata={**_search_metadata(document), "document_id": document["id"], **dict(entry.get("metadata") or {})},
        ))
    return result


def _fallback_assertion(document: dict[str, Any], language: str) -> Assertion:
    value = str(document["content"])
    payload = {
        "subject": f"document:{document['id']}",
        "predicate": "states",
        "value_checksum": document["normalized_checksum"],
        "language": language,
    }
    return Assertion(
        id=stable_id("ka", sha256_text(_stable_json(payload))),
        subject=payload["subject"],
        predicate="states",
        value=value,
        language=language,
        evidence=_evidence(document, language),
        parallel=True,
        metadata={**_search_metadata(document), "document_id": document["id"], "fallback": True},
    )


def _active_at(assertion: Assertion, at: str | None) -> bool:
    # None means an all-history deterministic scan. Point-in-time views must pass
    # an explicit timestamp so snapshot identity never depends on wall-clock time.
    if at is None:
        return True
    point = _normalize_timestamp(at, field="at")
    assert point is not None
    return (assertion.valid_from is None or assertion.valid_from <= point) and (
        assertion.valid_to is None or point < assertion.valid_to
    )


def _supersession_issues(assertions: list[Assertion]) -> list[dict[str, Any]]:
    known = {item.id for item in assertions}
    edges: dict[str, tuple[str, ...]] = {}
    issues: list[dict[str, Any]] = []
    for item in assertions:
        edges[item.id] = tuple(ref for ref in item.supersedes if ref in known and ref != item.id)
        for ref in item.supersedes:
            if ref == item.id:
                issues.append({"code": "self_supersession", "assertion_id": item.id})
            elif ref not in known:
                issues.append({"code": "unknown_superseded_assertion", "assertion_id": item.id, "superseded_id": ref})

    state: dict[str, int] = {}
    stack: list[str] = []
    cycles: set[tuple[str, ...]] = set()

    def visit(node: str) -> None:
        mark = state.get(node, 0)
        if mark == 2:
            return
        if mark == 1:
            if node in stack:
                cycle = tuple(sorted(stack[stack.index(node):]))
                cycles.add(cycle)
            return
        state[node] = 1
        stack.append(node)
        for target in edges.get(node, ()):
            visit(target)
        stack.pop()
        state[node] = 2

    for node in sorted(known):
        visit(node)
    for cycle in sorted(cycles):
        issues.append({"code": "supersession_cycle", "assertion_ids": list(cycle)})
    return issues


def adjudicate(assertions: list[Assertion], *, at: str | None = None) -> list[ConflictDecision]:
    groups: dict[tuple[str, str], list[Assertion]] = defaultdict(list)
    for assertion in assertions:
        if _active_at(assertion, at):
            groups[(assertion.subject, assertion.predicate)].append(assertion)
    decisions: list[ConflictDecision] = []
    for (subject, predicate), items in sorted(groups.items()):
        if len(items) < 2:
            continue
        values = {_stable_json(item.value) for item in items}
        if len(values) < 2:
            continue
        key = f"{subject}|{predicate}"
        ids = tuple(sorted(item.id for item in items))
        if all(item.parallel for item in items):
            decisions.append(ConflictDecision(key, "parallel", ids, None, "all_assertions_parallel"))
            continue
        non_parallel = [item for item in items if not item.parallel]
        active_ids = {item.id for item in non_parallel}
        superseded = {
            target
            for item in non_parallel
            for target in item.supersedes
            if target in active_ids and target != item.id
        }
        candidates = [item for item in non_parallel if item.id not in superseded] or non_parallel
        # Explicit supersession removes superseded active facts first. Confidence and
        # normalized temporal recency then decide; stable IDs make exact ties deterministic.
        best_confidence = max(item.confidence for item in candidates)
        candidates = [item for item in candidates if item.confidence == best_confidence]
        newest = max((item.valid_from or "") for item in candidates)
        candidates = [item for item in candidates if (item.valid_from or "") == newest]
        winner = min(candidates, key=lambda item: item.id)
        reason = "explicit_supersession_then_confidence_then_temporal_recency_then_id" if superseded else "confidence_then_temporal_recency_then_id"
        decisions.append(ConflictDecision(key, "resolved", ids, winner.id, reason))
    return decisions


def build_projection(vault: KnowledgeVault, *, at: str | None = None) -> dict[str, Any]:
    documents = _load_documents(vault)
    assets, asset_lineage, asset_links_by_document, annotation_counts = _load_assets(vault)
    assertions: list[Assertion] = []
    issues: list[dict[str, Any]] = []
    document_rows: list[dict[str, Any]] = []
    for document in documents:
        language, language_issues = _document_language(document)
        issues.extend(language_issues)
        source_ids = sorted(str(item["id"]) for item in document["source_observations"])
        licenses = sorted(document_licenses(document))
        versions_by_source = document.get("lineage_versions", {})
        lineage = [
            {"source_id": source_id, "versions": list(versions_by_source.get(source_id, []))}
            for source_id in source_ids
        ]
        semantics = [classify_license(label) for label in licenses]
        document_rows.append({
            "id": document["id"],
            "title": document["title"],
            "content": document["content"],
            "normalized_checksum": document["normalized_checksum"],
            "language": language,
            "licenses": licenses,
            "governance": {
                "commercial_allowed": all(item.commercial_allowed for item in semantics),
                "manual_review_required": any(item.manual_review_required for item in semantics),
                "attribution_required": any(item.attribution_required for item in semantics),
            },
            "source_ids": source_ids,
            "lineage": lineage,
            "asset_count": int(document.get("asset_count", 0)),
            "asset_ids": sorted({
                str(link["asset_id"])
                for link in asset_links_by_document.get(str(document["id"]), [])
            }),
            "asset_links": asset_links_by_document.get(str(document["id"]), []),
            "annotation_counts": {
                key: annotation_counts.get(str(document["id"]), {}).get(key, 0)
                for key in (
                    "ocr_regions", "transcript_segments", "vision_annotations",
                    "video_frames", "temporal_annotations"
                )
            },
        })
        explicit = _explicit_assertions(document, language)
        assertions.extend(explicit or [_fallback_assertion(document, language)])
    issues.extend(_supersession_issues(assertions))
    decisions = adjudicate(assertions, at=at)
    stable = {
        "contract": "chimera.knowledge_library_projection.v3",
        "documents": sorted(document_rows, key=lambda item: item["id"]),
        "assets": assets,
        "asset_lineage": asset_lineage,
        "assertions": [item.to_dict() for item in sorted(assertions, key=lambda item: item.id)],
        "conflicts": [item.to_dict() for item in decisions],
        "integrity_issues": sorted(issues, key=lambda item: (item.get("document_id", ""), item["code"])),
    }
    snapshot = dict(stable)
    snapshot["fingerprint"] = compute_snapshot_fingerprint(snapshot)
    return snapshot
