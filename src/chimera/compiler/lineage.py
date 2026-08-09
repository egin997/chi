from __future__ import annotations

from typing import Any

from chimera.knowledge_library.integrity import validate_snapshot


def snapshot_binding(snapshot: dict[str, Any]) -> dict[str, dict[str, Any]]:
    validate_snapshot(snapshot)
    return {str(document["id"]): document for document in snapshot["documents"]}


def bind_documents_to_snapshot(
    documents: list[dict[str, Any]], snapshot: dict[str, Any]
) -> list[dict[str, Any]]:
    """Bound Vault documents to immutable Knowledge Library snapshot membership.

    Vault remains authoritative for immutable document content. Snapshot membership,
    source IDs, languages, licenses, governance, and asset IDs are preserved as the
    compilation-time knowledge contract so later Vault observations cannot silently
    enter a historical dataset build.
    """
    binding = snapshot_binding(snapshot)
    selected: list[dict[str, Any]] = []
    for document in documents:
        document_id = str(document["id"])
        frozen = binding.get(document_id)
        if frozen is None:
            continue
        if str(document["normalized_checksum"]) != str(frozen["normalized_checksum"]):
            raise RuntimeError(
                f"Vault document checksum diverges from Knowledge Library snapshot: {document_id}"
            )
        allowed_sources = {str(item) for item in frozen.get("source_ids", [])}
        bound = dict(document)
        bound["source_observations"] = [
            item for item in document.get("source_observations", [])
            if str(item["source_id"]) in allowed_sources
        ]
        bound["source_ids"] = tuple(sorted(allowed_sources))
        bound["source_kinds"] = tuple(
            sorted({str(item["kind"]) for item in bound["source_observations"]})
        )
        bound["knowledge_snapshot"] = {
            "fingerprint": str(snapshot["fingerprint"]),
            "language": str(frozen.get("language") or "und"),
            "licenses": list(frozen.get("licenses", [])),
            "governance": dict(frozen.get("governance", {})),
            "asset_ids": list(frozen.get("asset_ids", [])),
            "lineage": list(frozen.get("lineage", [])),
        }
        selected.append(bound)
    return selected


def governance_errors(document: dict[str, Any], governance_spec: Any) -> list[str]:
    frozen = document.get("knowledge_snapshot", {})
    governance = frozen.get("governance", {})
    errors: list[str] = []
    if governance_spec.manual_review == "exclude" and governance.get("manual_review_required"):
        errors.append("knowledge governance requires manual review")
    if governance_spec.require_commercial_allowed and governance.get("commercial_allowed") is False:
        errors.append("knowledge license does not allow commercial use")
    return errors
