from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Iterable

from chimera.core.errors import HeldOutContaminationError
from chimera.evaluation_vault.identity import protected_fingerprints

EVALUATION_DATABASE = Path("evaluation") / "evaluation.db"


def _marker_present(value: Any) -> bool:
    if isinstance(value, dict):
        for key, item in value.items():
            normalized = str(key).casefold()
            if normalized == "held_out" and item is True:
                return True
            if normalized in {"eval_item_id", "evaluation_item_id", "eval_fingerprint"}:
                return True
            if _marker_present(item):
                return True
    elif isinstance(value, (list, tuple)):
        return any(_marker_present(item) for item in value)
    return False


def _load_protected(storage_root: Path) -> dict[str, set[str]]:
    database_path = storage_root / EVALUATION_DATABASE
    if not database_path.exists():
        return {}
    try:
        connection = sqlite3.connect(database_path)
        connection.row_factory = sqlite3.Row
        metadata = connection.execute(
            "SELECT value FROM evaluation_metadata WHERE key = 'schema_version'"
        ).fetchone()
        if metadata is None or str(metadata["value"]) != "1":
            raise RuntimeError("unsupported or missing Evaluation Vault schema")
        rows = connection.execute(
            "SELECT item_id, protected_fingerprints_json FROM eval_items ORDER BY item_id"
        ).fetchall()
    except (sqlite3.Error, OSError, RuntimeError, ValueError) as exc:
        raise HeldOutContaminationError(
            "Evaluation Vault contamination guard is unavailable; training boundary failed closed"
        ) from exc
    finally:
        if "connection" in locals():
            connection.close()
    index: dict[str, set[str]] = {}
    try:
        for row in rows:
            fingerprints = json.loads(str(row["protected_fingerprints_json"]))
            if not isinstance(fingerprints, list) or not all(
                isinstance(item, str) and item for item in fingerprints
            ):
                raise ValueError("invalid protected fingerprint index")
            for fingerprint in fingerprints:
                index.setdefault(fingerprint, set()).add(str(row["item_id"]))
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise HeldOutContaminationError(
            "Evaluation Vault contamination index is invalid; training boundary failed closed"
        ) from exc
    return index


def _assert_values_allowed(
    storage_root: Path,
    values: Iterable[Any],
    *,
    boundary: str,
    marker_values: Iterable[Any] = (),
) -> None:
    markers = list(marker_values)
    if any(_marker_present(value) for value in markers):
        raise HeldOutContaminationError(
            f"held-out evaluation marker rejected at {boundary}"
        )
    protected = _load_protected(storage_root)
    if not protected:
        return
    candidate_fingerprints = set(protected_fingerprints(*values))
    collisions = sorted(candidate_fingerprints.intersection(protected))
    if collisions:
        item_ids = sorted({item_id for key in collisions for item_id in protected[key]})
        raise HeldOutContaminationError(
            f"held-out evaluation content rejected at {boundary}; "
            f"matching item identities: {', '.join(item_ids)}"
        )


def assert_document_allowed(
    storage_root: Path, content: str, *, metadata: Any = None, provenance: Any = None
) -> None:
    _assert_values_allowed(
        storage_root,
        (content,),
        boundary="Knowledge Vault ingestion",
        marker_values=(metadata, provenance),
    )


def assert_training_samples_allowed(
    storage_root: Path,
    samples: Iterable[dict[str, Any]],
    *,
    boundary: str = "dataset training compilation",
) -> None:
    rows = list(samples)
    values: list[Any] = []
    for row in rows:
        values.extend((row.get("input", {}), row.get("output", {}), row.get("messages", [])))
    _assert_values_allowed(
        storage_root,
        values,
        boundary=boundary,
        marker_values=rows,
    )
