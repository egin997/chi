from __future__ import annotations

import json
from typing import Any

from chimera.vault.deduplication import sha256_text, stable_id

SUPPORTED_PROJECTION_CONTRACTS = {
    "chimera.knowledge_library_projection.v2",
    "chimera.knowledge_library_projection.v3",
}


def compute_snapshot_fingerprint(snapshot: dict[str, Any]) -> str:
    stable = {key: value for key, value in snapshot.items() if key != "fingerprint"}
    digest = sha256_text(
        json.dumps(stable, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )
    return stable_id("kls", digest)


def validate_snapshot(snapshot: dict[str, Any]) -> None:
    contract = snapshot.get("contract")
    if contract not in SUPPORTED_PROJECTION_CONTRACTS:
        raise ValueError(f"Unsupported Knowledge Library snapshot contract: {contract}")
    fingerprint = snapshot.get("fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint:
        raise ValueError("Knowledge Library snapshot fingerprint is missing")
    expected = compute_snapshot_fingerprint(snapshot)
    if fingerprint != expected:
        raise ValueError("Knowledge Library snapshot fingerprint mismatch")
    documents = snapshot.get("documents")
    if not isinstance(documents, list):
        raise ValueError("Knowledge Library snapshot documents must be a list")
