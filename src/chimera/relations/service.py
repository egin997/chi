from __future__ import annotations

import json
from typing import Any

from chimera.core.models import utc_now_iso
from chimera.relations.models import RelationBuildReport, RelationEvidenceInput
from chimera.relations.producers import PRODUCERS, RelationProducer
from chimera.vault.deduplication import sha256_text, stable_id
from chimera.vault.repository import KnowledgeVault
from chimera.vault.sqlite import SQLiteVault


class RelationService:
    def __init__(self, vault: KnowledgeVault) -> None:
        self.vault = vault

    @staticmethod
    def _relation_id(item: RelationEvidenceInput) -> str:
        payload = "\x1f".join(
            (item.subject_type, item.subject_id, item.predicate, item.object_type, item.object_id)
        )
        return stable_id("rel", sha256_text(payload))

    @staticmethod
    def _evidence_fingerprint(item: RelationEvidenceInput) -> str:
        payload = {
            "subject_type": item.subject_type,
            "subject_id": item.subject_id,
            "predicate": item.predicate,
            "object_type": item.object_type,
            "object_id": item.object_id,
            "confidence": item.confidence,
            "provenance": item.provenance,
            "license": item.license,
        }
        return sha256_text(json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")))

    def rebuild(self, producer_name: str) -> RelationBuildReport:
        if producer_name not in PRODUCERS:
            raise ValueError(f"Unknown relation producer: {producer_name}")
        producer = PRODUCERS[producer_name]
        with SQLiteVault(self.vault.config.database_path) as database:
            snapshot = producer.input_snapshot(database)
            run_id = stable_id("relation-run", sha256_text(f"{producer.fingerprint}\x1f{snapshot}"))
            existing = database.connection.execute(
                "SELECT status, relation_count FROM relation_runs WHERE id = ?", (run_id,)
            ).fetchone()
            relations = producer.produce(database)
            for item in relations:
                item.validate()
            now = utc_now_iso()
            database.connection.execute(
                "UPDATE relation_evidence SET active = 0, updated_at = ? WHERE producer = ? AND active = 1",
                (now, producer.name),
            )
            database.connection.execute(
                """
                INSERT INTO relation_runs(
                    id, producer, producer_version, producer_fingerprint, input_snapshot,
                    status, relation_count, metrics_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 'running', 0, '{}', ?, ?)
                ON CONFLICT(id) DO UPDATE SET status='running', updated_at=excluded.updated_at
                """,
                (run_id, producer.name, producer.version, producer.fingerprint, snapshot, now, now),
            )
            created = 0
            touched: set[str] = set()
            for item in relations:
                relation_id = self._relation_id(item)
                evidence_fingerprint = self._evidence_fingerprint(item)
                evidence_id = stable_id(
                    "relation-evidence", sha256_text(f"{run_id}\x1f{evidence_fingerprint}")
                )
                database.connection.execute(
                    """
                    INSERT INTO relation_assertions(
                        id, subject_type, subject_id, predicate, object_type, object_id,
                        confidence, active, first_seen_at, last_seen_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        confidence = MAX(relation_assertions.confidence, excluded.confidence),
                        active = 1,
                        last_seen_at = excluded.last_seen_at
                    """,
                    (
                        relation_id, item.subject_type, item.subject_id, item.predicate,
                        item.object_type, item.object_id, item.confidence, now, now,
                    ),
                )
                evidence_existed = database.connection.execute(
                    "SELECT 1 FROM relation_evidence WHERE id = ?", (evidence_id,)
                ).fetchone() is not None
                database.connection.execute(
                    """
                    INSERT INTO relation_evidence(
                        id, relation_id, run_id, producer, evidence_fingerprint, confidence,
                        provenance_json, license_json, active, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        relation_id=excluded.relation_id,
                        confidence=excluded.confidence,
                        provenance_json=excluded.provenance_json,
                        license_json=excluded.license_json,
                        active=1,
                        updated_at=excluded.updated_at
                    """,
                    (
                        evidence_id, relation_id, run_id, producer.name, evidence_fingerprint,
                        item.confidence, json.dumps(item.provenance, sort_keys=True),
                        json.dumps(item.license, sort_keys=True), now, now,
                    ),
                )
                if not evidence_existed:
                    created += 1
                touched.add(relation_id)
            # Assertion activity and confidence are projections from active evidence.
            database.connection.execute(
                """
                UPDATE relation_assertions
                SET active = CASE WHEN EXISTS(
                    SELECT 1 FROM relation_evidence e
                    WHERE e.relation_id = relation_assertions.id AND e.active = 1
                ) THEN 1 ELSE 0 END,
                confidence = COALESCE((
                    SELECT MAX(e.confidence) FROM relation_evidence e
                    WHERE e.relation_id = relation_assertions.id AND e.active = 1
                ), confidence)
                """
            )
            database.connection.execute(
                """
                UPDATE relation_runs SET status='completed', relation_count=?,
                    metrics_json=?, updated_at=? WHERE id=?
                """,
                (
                    len(touched),
                    json.dumps({"evidence_count": len(relations)}, sort_keys=True),
                    now,
                    run_id,
                ),
            )
            database.commit()
        return RelationBuildReport(
            run_id=run_id,
            producer=producer.name,
            producer_version=producer.version,
            producer_fingerprint=producer.fingerprint,
            input_snapshot=snapshot,
            relation_count=len(touched),
            created_evidence_count=created,
            reused=existing is not None and str(existing["status"]) == "completed",
        )

    def rebuild_all(self) -> list[RelationBuildReport]:
        return [self.rebuild(name) for name in sorted(PRODUCERS)]

    def list_runs(self, *, limit: int = 100) -> list[dict[str, Any]]:
        if limit <= 0 or limit > 10000:
            raise ValueError("limit must be between 1 and 10000")
        with SQLiteVault(self.vault.config.database_path) as database:
            rows = database.connection.execute(
                "SELECT * FROM relation_runs ORDER BY updated_at DESC, id DESC LIMIT ?", (limit,)
            ).fetchall()
        output=[]
        for row in rows:
            item=dict(row); item["metrics"]=json.loads(item.pop("metrics_json")); output.append(item)
        return output

    def list_relations(self, *, predicate: str | None = None, active_only: bool = True, limit: int = 100) -> list[dict[str, Any]]:
        if limit <= 0 or limit > 10000:
            raise ValueError("limit must be between 1 and 10000")
        clauses=[]; params: list[Any]=[]
        if active_only: clauses.append("a.active = 1")
        if predicate: clauses.append("a.predicate = ?"); params.append(predicate)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        params.append(limit)
        with SQLiteVault(self.vault.config.database_path) as database:
            rows=database.connection.execute(
                f"""
                SELECT a.*, COUNT(CASE WHEN e.active=1 THEN 1 END) AS active_evidence_count,
                       GROUP_CONCAT(DISTINCT CASE WHEN e.active=1 THEN e.producer END) AS producers
                FROM relation_assertions a
                LEFT JOIN relation_evidence e ON e.relation_id=a.id
                {where}
                GROUP BY a.id
                ORDER BY a.predicate, a.subject_type, a.subject_id, a.object_type, a.object_id
                LIMIT ?
                """, params).fetchall()
        result=[]
        for row in rows:
            item=dict(row); item["producers"]=sorted(filter(None, str(item.get("producers") or "").split(","))); result.append(item)
        return result

    def get_relation(self, relation_id: str) -> dict[str, Any] | None:
        with SQLiteVault(self.vault.config.database_path) as database:
            row=database.connection.execute("SELECT * FROM relation_assertions WHERE id=?",(relation_id,)).fetchone()
            if row is None: return None
            evidence=database.connection.execute(
                """SELECT e.*, r.producer_version, r.input_snapshot, r.status AS run_status
                   FROM relation_evidence e JOIN relation_runs r ON r.id=e.run_id
                   WHERE e.relation_id=? ORDER BY e.created_at, e.id""",(relation_id,)).fetchall()
        result=dict(row)
        result["evidence"]=[]
        for item in evidence:
            payload=dict(item); payload["provenance"]=json.loads(payload.pop("provenance_json")); payload["license"]=json.loads(payload.pop("license_json")); result["evidence"].append(payload)
        return result
