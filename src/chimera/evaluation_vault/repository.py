from __future__ import annotations

import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable

from chimera import __version__
from chimera.core.config import StorageConfig
from chimera.core.errors import IntegrityError
from chimera.core.models import utc_now_iso
from chimera.evaluation_vault.guard import EVALUATION_DATABASE
from chimera.evaluation_vault.identity import (
    EVAL_RELEASE_CONTRACT,
    EVAL_SNAPSHOT_CONTRACT,
    canonical_fingerprint,
    canonical_json,
)
from chimera.evaluation_vault.models import EvalItem
from chimera.vault.deduplication import sha256_bytes, stable_id

SCHEMA_VERSION = 1

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS evaluation_metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS eval_items (
    item_id TEXT PRIMARY KEY,
    external_id TEXT NOT NULL UNIQUE,
    fingerprint TEXT NOT NULL UNIQUE,
    item_json TEXT NOT NULL,
    protected_fingerprints_json TEXT NOT NULL,
    registered_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS eval_snapshots (
    snapshot_id TEXT PRIMARY KEY,
    fingerprint TEXT NOT NULL UNIQUE,
    item_count INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS eval_snapshot_items (
    snapshot_id TEXT NOT NULL REFERENCES eval_snapshots(snapshot_id) ON DELETE RESTRICT,
    item_id TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    item_json TEXT NOT NULL,
    ordinal INTEGER NOT NULL,
    PRIMARY KEY(snapshot_id, item_id),
    UNIQUE(snapshot_id, ordinal)
);
CREATE TABLE IF NOT EXISTS eval_releases (
    release_id TEXT PRIMARY KEY,
    fingerprint TEXT NOT NULL UNIQUE,
    snapshot_id TEXT NOT NULL REFERENCES eval_snapshots(snapshot_id) ON DELETE RESTRICT,
    manifest_json TEXT NOT NULL,
    registered_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_eval_items_dimensions
    ON eval_items(item_id, external_id);
"""


def _json_bytes(value: Any, *, pretty: bool = False) -> bytes:
    if pretty:
        text = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)
    else:
        text = canonical_json(value)
    return (text + "\n").encode("utf-8")


class EvaluationVault:
    """The sole authority for held-out evaluation items.

    It owns evaluation membership and snapshots only. Training datasets remain owned by
    the pre-existing Vault dataset registry, whose write boundary consults this vault.
    """

    def __init__(
        self,
        config: StorageConfig,
        *,
        clock: Callable[[], str] = utc_now_iso,
    ) -> None:
        self.config = config
        self.clock = clock
        self.root = config.root / "evaluation"
        self.database_path = config.root / EVALUATION_DATABASE
        self.exports_path = self.root / "exports"
        self.root.mkdir(parents=True, exist_ok=True)
        self.exports_path.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            user_version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            if user_version > SCHEMA_VERSION:
                raise RuntimeError(
                    f"Evaluation Vault schema {user_version} is newer than supported {SCHEMA_VERSION}"
                )
            connection.executescript(SCHEMA)
            connection.execute(
                "INSERT INTO evaluation_metadata(key, value) VALUES ('schema_version', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (str(SCHEMA_VERSION),),
            )
            connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            connection.commit()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def register(self, item: EvalItem) -> dict[str, Any]:
        return self.register_many((item,))[0]

    def register_many(self, items: Iterable[EvalItem]) -> list[dict[str, Any]]:
        records = [item.to_record() for item in items]
        if not records:
            return []
        if len({item["external_id"] for item in records}) != len(records):
            raise ValueError("duplicate evaluation external_id in registration batch")
        now = self.clock()
        with self._connect() as connection:
            try:
                for record in records:
                    existing = connection.execute(
                        "SELECT item_id, fingerprint FROM eval_items WHERE external_id = ?",
                        (record["external_id"],),
                    ).fetchone()
                    if existing is not None and (
                        str(existing["item_id"]) != record["item_id"]
                        or str(existing["fingerprint"]) != record["fingerprint"]
                    ):
                        raise IntegrityError(
                            "Evaluation item immutability violation: external_id already binds "
                            "to different governed content"
                        )
                    connection.execute(
                        """
                        INSERT INTO eval_items(
                            item_id, external_id, fingerprint, item_json,
                            protected_fingerprints_json, registered_at
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(item_id) DO NOTHING
                        """,
                        (
                            record["item_id"], record["external_id"], record["fingerprint"],
                            canonical_json(record),
                            canonical_json(record["protected_content_fingerprints"]), now,
                        ),
                    )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
        return records

    def list_items(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT item_json FROM eval_items ORDER BY item_id"
            ).fetchall()
        return [json.loads(str(row["item_json"])) for row in rows]

    def create_snapshot(self) -> dict[str, Any]:
        items = self.list_items()
        if not items:
            raise ValueError("cannot snapshot an empty Evaluation Vault")
        identity = {
            "contract": EVAL_SNAPSHOT_CONTRACT,
            "items": [
                {"item_id": item["item_id"], "fingerprint": item["fingerprint"]}
                for item in items
            ],
        }
        fingerprint = canonical_fingerprint(identity)
        snapshot_id = stable_id("evalsnap", fingerprint)
        created_at = self.clock()
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO eval_snapshots(snapshot_id, fingerprint, item_count, created_at) "
                "VALUES (?, ?, ?, ?) ON CONFLICT(snapshot_id) DO NOTHING",
                (snapshot_id, fingerprint, len(items), created_at),
            )
            for ordinal, item in enumerate(items):
                connection.execute(
                    """
                    INSERT INTO eval_snapshot_items(
                        snapshot_id, item_id, fingerprint, item_json, ordinal
                    ) VALUES (?, ?, ?, ?, ?) ON CONFLICT(snapshot_id, item_id) DO NOTHING
                    """,
                    (
                        snapshot_id, item["item_id"], item["fingerprint"],
                        canonical_json(item), ordinal,
                    ),
                )
            connection.commit()
        persisted = self.get_snapshot(snapshot_id)
        assert persisted is not None
        return persisted

    def get_snapshot(self, snapshot_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM eval_snapshots WHERE snapshot_id = ?", (snapshot_id,)
            ).fetchone()
            if row is None:
                return None
            items = connection.execute(
                "SELECT item_json FROM eval_snapshot_items WHERE snapshot_id = ? ORDER BY ordinal",
                (snapshot_id,),
            ).fetchall()
        return {
            "contract": EVAL_SNAPSHOT_CONTRACT,
            "snapshot_id": str(row["snapshot_id"]),
            "fingerprint": str(row["fingerprint"]),
            "item_count": int(row["item_count"]),
            "created_at": str(row["created_at"]),
            "items": [json.loads(str(item["item_json"])) for item in items],
        }

    def verify_snapshot(self, snapshot_id: str) -> dict[str, Any]:
        snapshot = self.get_snapshot(snapshot_id)
        errors: list[str] = []
        if snapshot is None:
            return {"snapshot_id": snapshot_id, "status": "missing", "errors": ["snapshot not found"]}
        items = snapshot["items"]
        if len(items) != snapshot["item_count"]:
            errors.append("snapshot item count mismatch")
        with self._connect() as connection:
            stored_rows = connection.execute(
                "SELECT item_id, fingerprint, item_json FROM eval_snapshot_items "
                "WHERE snapshot_id = ? ORDER BY ordinal",
                (snapshot_id,),
            ).fetchall()
        for item, stored in zip(items, stored_rows):
            if str(stored["item_id"]) != item.get("item_id"):
                errors.append("snapshot item_id column mismatch")
            if str(stored["fingerprint"]) != item.get("fingerprint"):
                errors.append(f"snapshot fingerprint column mismatch: {item.get('item_id')}")
            try:
                rebuilt = EvalItem.from_dict(item).to_record()
            except (TypeError, ValueError) as exc:
                errors.append(f"invalid snapshot item {item.get('item_id', '<unknown>')}: {exc}")
                continue
            if rebuilt != item:
                errors.append(f"snapshot item identity mismatch: {item.get('item_id')}")
        identity = {
            "contract": EVAL_SNAPSHOT_CONTRACT,
            "items": [
                {"item_id": item.get("item_id"), "fingerprint": item.get("fingerprint")}
                for item in items
            ],
        }
        fingerprint = canonical_fingerprint(identity)
        if fingerprint != snapshot["fingerprint"]:
            errors.append("snapshot fingerprint mismatch")
        if stable_id("evalsnap", fingerprint) != snapshot_id:
            errors.append("snapshot identity mismatch")
        return {"snapshot_id": snapshot_id, "status": "pass" if not errors else "fail", "errors": errors}

    def verify_integrity(self) -> dict[str, Any]:
        errors: list[str] = []
        with self._connect() as connection:
            item_rows = connection.execute(
                "SELECT * FROM eval_items ORDER BY item_id"
            ).fetchall()
        for row in item_rows:
            try:
                item = json.loads(str(row["item_json"]))
            except json.JSONDecodeError as exc:
                errors.append(f"invalid item JSON in row {row['item_id']}: {exc}")
                continue
            try:
                rebuilt = EvalItem.from_dict(item).to_record()
            except (TypeError, ValueError) as exc:
                errors.append(f"invalid item {item.get('item_id', '<unknown>')}: {exc}")
                continue
            if rebuilt != item:
                errors.append(f"evaluation item identity mismatch: {item.get('item_id')}")
            if str(row["item_id"]) != item.get("item_id"):
                errors.append("evaluation item_id column mismatch")
            if str(row["external_id"]) != item.get("external_id"):
                errors.append(f"evaluation external_id column mismatch: {item.get('item_id')}")
            if str(row["fingerprint"]) != item.get("fingerprint"):
                errors.append(f"evaluation fingerprint column mismatch: {item.get('item_id')}")
            try:
                protected = json.loads(str(row["protected_fingerprints_json"]))
            except json.JSONDecodeError:
                protected = None
            if protected != item.get("protected_content_fingerprints"):
                errors.append(f"evaluation protection index mismatch: {item.get('item_id')}")
        with self._connect() as connection:
            snapshot_ids = [
                str(row["snapshot_id"])
                for row in connection.execute("SELECT snapshot_id FROM eval_snapshots ORDER BY snapshot_id")
            ]
        for snapshot_id in snapshot_ids:
            result = self.verify_snapshot(snapshot_id)
            errors.extend(result["errors"])
        return {"status": "pass" if not errors else "fail", "errors": errors}

    def export_snapshot(
        self, snapshot_id: str, *, output_root: Path | None = None
    ) -> dict[str, Any]:
        verification = self.verify_snapshot(snapshot_id)
        if verification["status"] != "pass":
            raise IntegrityError(
                "Evaluation snapshot cannot be exported: " + "; ".join(verification["errors"])
            )
        snapshot = self.get_snapshot(snapshot_id)
        assert snapshot is not None
        release_identity = {
            "contract": EVAL_RELEASE_CONTRACT,
            "snapshot_id": snapshot_id,
            "snapshot_fingerprint": snapshot["fingerprint"],
            "format": "canonical-jsonl-v1",
            "compiler_version": __version__,
        }
        release_fingerprint = canonical_fingerprint(release_identity)
        release_id = stable_id("evalrel", release_fingerprint)
        root = (output_root or self.exports_path) / release_id
        root.mkdir(parents=True, exist_ok=True)
        items_bytes = b"".join(_json_bytes(item) for item in snapshot["items"])
        items_path = root / "items.jsonl"
        items_path.write_bytes(items_bytes)
        dimensions: dict[str, dict[str, int]] = {}
        for name in ("task", "language", "modality"):
            dimensions[name] = dict(sorted(Counter(str(item[name]) for item in snapshot["items"]).items()))
        governance = Counter(
            "manual_review" if item["governance"].get("manual_review_required") else "admitted"
            for item in snapshot["items"]
        )
        manifest = {
            **release_identity,
            "release_id": release_id,
            "fingerprint": release_fingerprint,
            "held_out": True,
            "training_allowed": False,
            "item_count": snapshot["item_count"],
            "dimensions": dimensions,
            "governance_counts": dict(sorted(governance.items())),
            "files": {
                "items": {
                    "path": "items.jsonl",
                    "sha256": sha256_bytes(items_bytes),
                    "item_count": snapshot["item_count"],
                }
            },
        }
        manifest_path = root / "manifest.json"
        manifest_bytes = _json_bytes(manifest, pretty=True)
        manifest_path.write_bytes(manifest_bytes)
        with self._connect() as connection:
            existing = connection.execute(
                "SELECT fingerprint, manifest_json FROM eval_releases WHERE release_id = ?",
                (release_id,),
            ).fetchone()
            if existing is not None and (
                str(existing["fingerprint"]) != release_fingerprint
                or str(existing["manifest_json"]) != canonical_json(manifest)
            ):
                raise IntegrityError("Evaluation release registry immutability violation")
            connection.execute(
                "INSERT INTO eval_releases(release_id, fingerprint, snapshot_id, manifest_json, registered_at) "
                "VALUES (?, ?, ?, ?, ?) ON CONFLICT(release_id) DO NOTHING",
                (release_id, release_fingerprint, snapshot_id, canonical_json(manifest), self.clock()),
            )
            connection.commit()
        return {
            "release_id": release_id,
            "fingerprint": release_fingerprint,
            "manifest": manifest,
            "manifest_path": str(manifest_path),
            "items_path": str(items_path),
        }

    def verify_release(self, manifest_path: Path) -> dict[str, Any]:
        manifest_path = manifest_path.resolve()
        errors: list[str] = []
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return {"status": "fail", "errors": [f"manifest unreadable: {exc}"]}
        identity = {
            "contract": manifest.get("contract"),
            "snapshot_id": manifest.get("snapshot_id"),
            "snapshot_fingerprint": manifest.get("snapshot_fingerprint"),
            "format": manifest.get("format"),
            "compiler_version": manifest.get("compiler_version"),
        }
        fingerprint = canonical_fingerprint(identity)
        if manifest.get("contract") != EVAL_RELEASE_CONTRACT:
            errors.append("unsupported evaluation release contract")
        if fingerprint != manifest.get("fingerprint"):
            errors.append("release fingerprint mismatch")
        if stable_id("evalrel", fingerprint) != manifest.get("release_id"):
            errors.append("release identity mismatch")
        info = manifest.get("files", {}).get("items", {})
        relative = str(info.get("path") or "")
        path = (manifest_path.parent / relative).resolve()
        if not path.is_relative_to(manifest_path.parent):
            errors.append("items path escapes release root")
            rows: list[dict[str, Any]] = []
        elif not path.is_file():
            errors.append("items file missing")
            rows = []
        else:
            data = path.read_bytes()
            if sha256_bytes(data) != info.get("sha256"):
                errors.append("items checksum mismatch")
            try:
                rows = [json.loads(line) for line in data.decode("utf-8").splitlines()]
            except (UnicodeDecodeError, json.JSONDecodeError):
                errors.append("items file is not canonical JSONL")
                rows = []
        if len(rows) != int(manifest.get("item_count", -1)):
            errors.append("release item count mismatch")
        if any(item.get("held_out") is not True for item in rows):
            errors.append("release contains an item without held_out=true")
        snapshot = self.get_snapshot(str(manifest.get("snapshot_id")))
        if snapshot is None:
            errors.append("release snapshot is not registered")
        elif snapshot["fingerprint"] != manifest.get("snapshot_fingerprint"):
            errors.append("release snapshot fingerprint mismatch")
        elif rows != snapshot["items"]:
            errors.append("release rows do not match frozen snapshot membership")
        with self._connect() as connection:
            registered = connection.execute(
                "SELECT fingerprint, manifest_json FROM eval_releases WHERE release_id = ?",
                (manifest.get("release_id"),),
            ).fetchone()
        if registered is None:
            errors.append("evaluation release is not registered")
        elif (
            str(registered["fingerprint"]) != manifest.get("fingerprint")
            or str(registered["manifest_json"]) != canonical_json(manifest)
        ):
            errors.append("evaluation release registry mismatch")
        return {"status": "pass" if not errors else "fail", "errors": errors}
