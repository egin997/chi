from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from chimera.core.models import utc_now_iso
from chimera.intelligence import EmbeddingAdmissionService, SemanticIndexService, load_semantic_profile
from chimera.operations.doctor import DoctorService
from chimera.relations import GraphService, RelationService
from chimera.vault.deduplication import sha256_text, stable_id
from chimera.vault.repository import KnowledgeVault
from chimera.vault.sqlite import SQLiteVault

SUPPORTED_JOB_KINDS = {
    "embedding_admit",
    "index_build",
    "relation_rebuild",
    "graph_build",
    "doctor",
}


class JobService:
    """Persistent, idempotent operation-level local jobs.

    Jobs can be resumed after process interruption. Individual domain services remain
    responsible for deterministic artifacts and finer-grained idempotency.
    """

    def __init__(self, vault: KnowledgeVault) -> None:
        self.vault = vault

    @staticmethod
    def _normalize_payload(payload: dict[str, Any]) -> dict[str, Any]:
        return json.loads(json.dumps(payload, ensure_ascii=False, sort_keys=True))

    def create(self, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        if kind not in SUPPORTED_JOB_KINDS:
            raise ValueError(f"Unsupported job kind: {kind}")
        normalized = self._normalize_payload(payload)
        fingerprint = sha256_text(
            json.dumps(normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        )
        job_id = stable_id("job", sha256_text(f"{kind}\x1f{fingerprint}"))
        now = utc_now_iso()
        with SQLiteVault(self.vault.config.database_path) as database:
            database.connection.execute(
                """
                INSERT INTO operation_jobs(
                    id, kind, input_fingerprint, payload_json, status,
                    checkpoint_json, result_json, error, attempts, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'pending', '{}', NULL, NULL, 0, ?, ?)
                ON CONFLICT(kind, input_fingerprint) DO NOTHING
                """,
                (job_id, kind, fingerprint, json.dumps(normalized, sort_keys=True), now, now),
            )
            database.commit()
        result = self.get(job_id)
        assert result is not None
        return result

    def get(self, job_id: str) -> dict[str, Any] | None:
        with SQLiteVault(self.vault.config.database_path) as database:
            row = database.connection.execute(
                "SELECT * FROM operation_jobs WHERE id = ?", (job_id,)
            ).fetchone()
        if row is None:
            return None
        payload = dict(row)
        payload["payload"] = json.loads(str(payload.pop("payload_json")))
        payload["checkpoint"] = json.loads(str(payload.pop("checkpoint_json")))
        raw_result = payload.pop("result_json")
        payload["result"] = json.loads(str(raw_result)) if raw_result else None
        return payload

    def list(self, *, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        if status not in {None, "pending", "running", "completed", "failed"}:
            raise ValueError("Unknown job status")
        if limit <= 0 or limit > 10000:
            raise ValueError("limit must be between 1 and 10000")
        query = "SELECT id FROM operation_jobs"
        params: list[Any] = []
        if status:
            query += " WHERE status = ?"
            params.append(status)
        query += " ORDER BY updated_at DESC, id DESC LIMIT ?"
        params.append(limit)
        with SQLiteVault(self.vault.config.database_path) as database:
            rows = database.connection.execute(query, tuple(params)).fetchall()
        return [item for row in rows if (item := self.get(str(row["id"]))) is not None]

    def _checkpoint(self, job_id: str, phase: str, **details: Any) -> None:
        now = utc_now_iso()
        with SQLiteVault(self.vault.config.database_path) as database:
            database.connection.execute(
                "UPDATE operation_jobs SET checkpoint_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps({"phase": phase, **details}, sort_keys=True), now, job_id),
            )
            database.commit()

    def _dispatch(self, job_id: str, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        if kind == "embedding_admit":
            self._checkpoint(job_id, "loading_profiles")
            target = load_semantic_profile(Path(payload["target_profile"]))
            baseline = load_semantic_profile(Path(payload["baseline_profile"]))
            self._checkpoint(job_id, "benchmarking")
            return EmbeddingAdmissionService(self.vault).admit(
                target, baseline, Path(payload["corpus"])
            ).to_dict()
        if kind == "index_build":
            self._checkpoint(job_id, "loading_profile")
            profile = load_semantic_profile(Path(payload["profile"]))
            self._checkpoint(job_id, "building_index")
            return SemanticIndexService(self.vault).build(
                profile, force=bool(payload.get("force", False))
            ).to_dict()
        if kind == "relation_rebuild":
            producer = str(payload.get("producer", "all"))
            self._checkpoint(job_id, "rebuilding_relations", producer=producer)
            service = RelationService(self.vault)
            reports = service.rebuild_all() if producer == "all" else [service.rebuild(producer)]
            return {"reports": [report.to_dict() for report in reports]}
        if kind == "graph_build":
            self._checkpoint(job_id, "admission")
            service = GraphService(self.vault)
            admission = service.admit()
            if not admission.admitted:
                raise ValueError("Graph admission failed: " + "; ".join(admission.errors))
            self._checkpoint(job_id, "building_graph")
            return service.build().to_dict()
        if kind == "doctor":
            self._checkpoint(job_id, "auditing")
            return DoctorService(self.vault).run().to_dict()
        raise ValueError(f"Unsupported job kind: {kind}")

    def run(self, job_id: str) -> dict[str, Any]:
        job = self.get(job_id)
        if job is None:
            raise ValueError(f"Job not found: {job_id}")
        if job["status"] == "completed":
            return job
        now = utc_now_iso()
        with SQLiteVault(self.vault.config.database_path) as database:
            database.connection.execute(
                """
                UPDATE operation_jobs
                SET status = 'running', attempts = attempts + 1, error = NULL,
                    updated_at = ?
                WHERE id = ?
                """,
                (now, job_id),
            )
            database.commit()
        try:
            result = self._dispatch(job_id, str(job["kind"]), dict(job["payload"]))
        except Exception as exc:
            with SQLiteVault(self.vault.config.database_path) as database:
                database.connection.execute(
                    """
                    UPDATE operation_jobs
                    SET status = 'failed', error = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (f"{type(exc).__name__}: {exc}", utc_now_iso(), job_id),
                )
                database.commit()
            raise
        with SQLiteVault(self.vault.config.database_path) as database:
            database.connection.execute(
                """
                UPDATE operation_jobs
                SET status = 'completed', checkpoint_json = ?, result_json = ?,
                    error = NULL, updated_at = ?
                WHERE id = ?
                """,
                (
                    json.dumps({"phase": "completed"}, sort_keys=True),
                    json.dumps(result, ensure_ascii=False, sort_keys=True),
                    utc_now_iso(),
                    job_id,
                ),
            )
            database.commit()
        completed = self.get(job_id)
        assert completed is not None
        return completed

    def resume(self, job_id: str) -> dict[str, Any]:
        return self.run(job_id)
