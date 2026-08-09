from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from chimera.relations import GraphService
from chimera.vault.deduplication import sha256_bytes
from chimera.vault.repository import KnowledgeVault
from chimera.vault.sqlite import VAULT_SCHEMA_VERSION, SQLiteVault


@dataclass(frozen=True, slots=True)
class DoctorReport:
    healthy: bool
    checks: dict[str, Any]
    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DoctorService:
    """Read-only integrity audit for authoritative and derived Chimera state."""

    def __init__(self, vault: KnowledgeVault) -> None:
        self.vault = vault

    def _check_file(
        self,
        *,
        relative_path: str,
        expected_checksum: str | None,
        label: str,
        errors: list[str],
    ) -> bool:
        path = self.vault.config.root / relative_path
        if not path.is_file():
            errors.append(f"{label} missing: {relative_path}")
            return False
        if expected_checksum and sha256_bytes(path.read_bytes()) != expected_checksum:
            errors.append(f"{label} checksum mismatch: {relative_path}")
            return False
        return True

    def run(self) -> DoctorReport:
        errors: list[str] = []
        warnings: list[str] = []
        checks: dict[str, Any] = {}
        with SQLiteVault(self.vault.config.database_path) as database:
            integrity = str(database.connection.execute("PRAGMA integrity_check").fetchone()[0])
            foreign_keys = database.connection.execute("PRAGMA foreign_key_check").fetchall()
            schema_row = database.connection.execute(
                "SELECT value FROM vault_metadata WHERE key = 'schema_version'"
            ).fetchone()
            schema_version = int(schema_row["value"]) if schema_row is not None else 0
            checks["vault_schema_version"] = schema_version
            checks["expected_vault_schema_version"] = VAULT_SCHEMA_VERSION
            checks["sqlite_integrity"] = integrity
            checks["foreign_key_violations"] = len(foreign_keys)
            if schema_version != VAULT_SCHEMA_VERSION:
                errors.append(
                    f"Vault schema version mismatch: {schema_version} != {VAULT_SCHEMA_VERSION}"
                )
            if integrity != "ok":
                errors.append(f"SQLite integrity failure: {integrity}")
            if foreign_keys:
                errors.append(f"SQLite foreign-key violations: {len(foreign_keys)}")

            documents = database.connection.execute(
                "SELECT id, raw_path, raw_checksum, normalized_path, normalized_checksum FROM documents"
            ).fetchall()
            document_files = 0
            for row in documents:
                document_files += int(
                    self._check_file(
                        relative_path=str(row["raw_path"]),
                        expected_checksum=str(row["raw_checksum"]),
                        label=f"document {row['id']} raw object",
                        errors=errors,
                    )
                )
                document_files += int(
                    self._check_file(
                        relative_path=str(row["normalized_path"]),
                        expected_checksum=str(row["normalized_checksum"]),
                        label=f"document {row['id']} normalized object",
                        errors=errors,
                    )
                )
            checks["documents"] = len(documents)
            checks["verified_document_files"] = document_files

            representations = database.connection.execute(
                """
                SELECT ar.asset_id, ar.origin, ar.path, a.checksum
                FROM asset_representations ar JOIN assets a ON a.id = ar.asset_id
                """
            ).fetchall()
            verified_representations = 0
            for row in representations:
                verified_representations += int(
                    self._check_file(
                        relative_path=str(row["path"]),
                        expected_checksum=str(row["checksum"]),
                        label=f"asset {row['asset_id']} {row['origin']} representation",
                        errors=errors,
                    )
                )
            checks["asset_representations"] = len(representations)
            checks["verified_asset_representations"] = verified_representations

            datasets = database.connection.execute(
                "SELECT id, export_path, manifest_path FROM datasets"
            ).fetchall()
            verified_datasets = 0
            for row in datasets:
                export_ok = self._check_file(
                    relative_path=str(row["export_path"]),
                    expected_checksum=None,
                    label=f"dataset {row['id']} export",
                    errors=errors,
                )
                manifest_ok = self._check_file(
                    relative_path=str(row["manifest_path"]),
                    expected_checksum=None,
                    label=f"dataset {row['id']} manifest",
                    errors=errors,
                )
                if manifest_ok:
                    try:
                        payload = json.loads(
                            (self.vault.config.root / str(row["manifest_path"])).read_text(
                                encoding="utf-8"
                            )
                        )
                        if str(payload.get("dataset_id", payload.get("id", ""))) != str(row["id"]):
                            errors.append(f"dataset manifest identity mismatch: {row['id']}")
                            manifest_ok = False
                    except (OSError, json.JSONDecodeError, AttributeError) as exc:
                        errors.append(f"dataset manifest unreadable {row['id']}: {exc}")
                        manifest_ok = False
                verified_datasets += int(export_ok and manifest_ok)
            checks["datasets"] = len(datasets)
            checks["verified_datasets"] = verified_datasets

            graphs = database.connection.execute("SELECT id FROM graph_projections").fetchall()
            verified_graphs = 0
            for row in graphs:
                report = GraphService(self.vault).verify(str(row["id"]))
                if not report.valid:
                    errors.append(f"graph {row['id']} invalid: {'; '.join(report.errors)}")
                elif not report.current:
                    warnings.append(f"graph {row['id']} is stale")
                else:
                    verified_graphs += 1
            checks["graph_projections"] = len(graphs)
            checks["verified_current_graphs"] = verified_graphs

            running_jobs = database.connection.execute(
                "SELECT COUNT(*) FROM operation_jobs WHERE status = 'running'"
            ).fetchone()[0]
            running_crawls = database.connection.execute(
                "SELECT COUNT(*) FROM crawl_runs WHERE status = 'running'"
            ).fetchone()[0]
            checks["running_jobs"] = int(running_jobs)
            checks["running_crawls"] = int(running_crawls)
            if running_jobs:
                warnings.append(f"{running_jobs} operation job(s) remain in running state")
            if running_crawls:
                warnings.append(f"{running_crawls} crawl run(s) remain in running state")

        index_manifests = sorted(self.vault.config.indexes_path.glob("*/manifest.json"))
        verified_indexes = 0
        for manifest_path in index_manifests:
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                backend = manifest.get("backend")
                artifact = manifest_path.parent / (
                    "index.sqlite" if backend == "sqlite_exact_v1" else "vectors.jsonl"
                )
                if not artifact.is_file():
                    errors.append(f"index artifact missing: {artifact.relative_to(self.vault.config.root)}")
                    continue
                if sha256_bytes(artifact.read_bytes()) != manifest.get("artifact_checksum"):
                    errors.append(f"index artifact checksum mismatch: {artifact.relative_to(self.vault.config.root)}")
                    continue
                if backend == "sqlite_exact_v1":
                    with sqlite3.connect(artifact) as connection:
                        if connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                            errors.append(f"index SQLite integrity failure: {artifact.relative_to(self.vault.config.root)}")
                            continue
                verified_indexes += 1
            except (OSError, json.JSONDecodeError, sqlite3.Error, AttributeError) as exc:
                errors.append(f"index manifest unreadable {manifest_path}: {exc}")
        checks["index_manifests"] = len(index_manifests)
        checks["verified_indexes"] = verified_indexes
        return DoctorReport(
            healthy=not errors,
            checks=checks,
            errors=tuple(errors),
            warnings=tuple(warnings),
        )
