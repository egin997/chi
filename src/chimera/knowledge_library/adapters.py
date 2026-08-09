from __future__ import annotations

from typing import Any

from chimera.compiler.recipes.models import InputSpec
from chimera.knowledge_library.integrity import validate_snapshot


def snapshot_document_ids(snapshot: dict[str, Any]) -> tuple[str, ...]:
    validate_snapshot(snapshot)
    return tuple(sorted(str(item["id"]) for item in snapshot["documents"]))


def compiler_input(snapshot: dict[str, Any], *, latest_only: bool = True) -> InputSpec:
    """Bind Dataset Factory selection to an immutable library snapshot.

    This does not copy knowledge out of the Vault; it narrows the existing compiler
    contract to the exact document IDs represented by the snapshot. Snapshot integrity
    is verified before any downstream contract receives membership data.
    """
    return InputSpec(
        source="knowledge_vault",
        latest_only=latest_only,
        document_ids=snapshot_document_ids(snapshot),
    )


def publisher_source_query(
    snapshot: dict[str, Any], base_query: dict[str, object] | None = None
) -> dict[str, object]:
    """Bind Publisher retrieval to snapshot membership while preserving its own gates."""
    query = dict(base_query or {})
    requested = {str(item) for item in query.get("document_ids", ())}
    snapshot_ids = set(snapshot_document_ids(snapshot))
    selected = snapshot_ids if not requested else snapshot_ids.intersection(requested)
    query["document_ids"] = tuple(sorted(selected))
    return query
