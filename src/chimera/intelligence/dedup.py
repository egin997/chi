from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from chimera.compiler.source import load_documents, source_snapshot
from chimera.core.models import utc_now_iso
from chimera.intelligence.benchmark import BenchmarkReport, run_benchmark
from chimera.intelligence.index import SemanticIndexService
from chimera.intelligence.profile import SemanticDedupProfile
from chimera.intelligence.scoring import SCORER_VERSION, score_pair
from chimera.vault.deduplication import sha256_text, stable_id
from chimera.vault.repository import KnowledgeVault
from chimera.vault.sqlite import SQLiteVault



@dataclass(frozen=True, slots=True)
class DedupScanReport:
    run_id: str
    profile_fingerprint: str
    source_snapshot: str
    index_fingerprint: str
    document_count: int
    evaluated_pair_count: int
    candidate_count: int
    pending_count: int
    duplicate_count: int
    not_duplicate_count: int
    index_reused: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SemanticDedupService:
    def __init__(self, vault: KnowledgeVault) -> None:
        self.vault = vault
        self.index_service = SemanticIndexService(vault)

    def benchmark(
        self, profile: SemanticDedupProfile, corpus: Path
    ) -> BenchmarkReport:
        report = run_benchmark(profile, corpus)
        directory = self.vault.config.derived_path / "benchmarks"
        directory.mkdir(parents=True, exist_ok=True)
        report_path = directory / f"{report.benchmark_id}.json"
        relative_path = report_path.relative_to(self.vault.config.root).as_posix()
        persisted = replace(report, report_path=relative_path)
        payload = persisted.to_dict()
        temporary = report_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(report_path)
        now = utc_now_iso()
        with SQLiteVault(self.vault.config.database_path) as database:
            database.connection.execute(
                """
                INSERT INTO dedup_benchmarks(
                    id, profile_fingerprint, corpus_checksum, scorer_version, passed,
                    report_json, report_path, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    passed = excluded.passed,
                    report_json = excluded.report_json,
                    report_path = excluded.report_path,
                    updated_at = excluded.updated_at
                """,
                (
                    persisted.benchmark_id,
                    persisted.profile_fingerprint,
                    persisted.corpus_checksum,
                    persisted.scorer_version,
                    int(persisted.passed),
                    json.dumps(payload, sort_keys=True),
                    relative_path,
                    now,
                    now,
                ),
            )
            database.commit()
        return persisted

    def list_runs(self, *, limit: int = 100) -> list[dict[str, Any]]:
        if limit <= 0 or limit > 10000:
            raise ValueError("limit must be between 1 and 10000")
        with SQLiteVault(self.vault.config.database_path) as database:
            rows = database.connection.execute(
                """
                SELECT r.id, r.profile_fingerprint, r.source_snapshot, r.index_fingerprint,
                       r.scorer_version, r.status, r.evaluated_pair_count, r.candidate_count,
                       r.metrics_json, r.created_at, r.updated_at,
                       SUM(CASE WHEN p.decision = 'pending' THEN 1 ELSE 0 END) AS current_pending_count,
                       SUM(CASE WHEN p.decision = 'duplicate' THEN 1 ELSE 0 END) AS current_duplicate_count,
                       SUM(CASE WHEN p.decision = 'not_duplicate' THEN 1 ELSE 0 END) AS current_not_duplicate_count
                FROM dedup_runs r
                LEFT JOIN dedup_candidate_observations o ON o.run_id = r.id
                LEFT JOIN dedup_pairs p ON p.id = o.pair_id
                GROUP BY r.id
                ORDER BY r.updated_at DESC, r.id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            payload = dict(row)
            payload["metrics"] = json.loads(payload.pop("metrics_json"))
            result.append(payload)
        return result

    @staticmethod
    def _pair_id(profile: SemanticDedupProfile, left: str, right: str) -> str:
        payload = f"{profile.fingerprint}\x1f{left}\x1f{right}"
        return stable_id("dedup-pair", sha256_text(payload))

    def scan(self, profile: SemanticDedupProfile, *, rebuild_index: bool = False) -> DedupScanReport:
        build = self.index_service.build(profile, force=rebuild_index)
        vector_index = self.index_service.open(profile)
        with SQLiteVault(self.vault.config.database_path) as database:
            documents = load_documents(database, profile.input)
            snapshot = source_snapshot(documents)
            document_by_id = {str(item["id"]): item for item in documents}
            run_payload = {
                "profile_fingerprint": profile.fingerprint,
                "source_snapshot": snapshot,
                "index_fingerprint": build.index_fingerprint,
                "scorer_version": SCORER_VERSION,
            }
            run_id = stable_id(
                "dedup-run",
                sha256_text(json.dumps(run_payload, sort_keys=True, separators=(",", ":"))),
            )
            now = utc_now_iso()
            database.connection.execute(
                """
                INSERT INTO dedup_runs(
                    id, profile_fingerprint, profile_json, source_snapshot,
                    index_fingerprint, scorer_version, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'running', ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    profile_json = excluded.profile_json,
                    status = 'running',
                    updated_at = excluded.updated_at
                """,
                (
                    run_id,
                    profile.fingerprint,
                    json.dumps(profile.to_dict(), sort_keys=True),
                    snapshot,
                    build.index_fingerprint,
                    SCORER_VERSION,
                    now,
                    now,
                ),
            )
            database.connection.execute(
                "DELETE FROM dedup_candidate_observations WHERE run_id = ?", (run_id,)
            )
            seen_pairs: set[tuple[str, str]] = set()
            evaluated = 0
            candidate_count = 0
            for document_id in sorted(document_by_id):
                vector = vector_index.get_vector(document_id)
                if vector is None:
                    raise RuntimeError(f"Document missing from current index: {document_id}")
                neighbors = vector_index.query(
                    vector,
                    top_k=profile.candidate.top_k,
                    exclude_document_id=document_id,
                    minimum_similarity=profile.candidate.min_vector_similarity,
                )
                for neighbor_id, vector_similarity in neighbors:
                    left, right = sorted((document_id, neighbor_id))
                    pair_key = (left, right)
                    if pair_key in seen_pairs:
                        continue
                    seen_pairs.add(pair_key)
                    evaluated += 1
                    evidence = score_pair(
                        str(document_by_id[left]["content"]),
                        str(document_by_id[right]["content"]),
                        vector_similarity=vector_similarity,
                        spec=profile.scoring,
                    )
                    if evidence.score < profile.thresholds.propose:
                        continue
                    candidate_count += 1
                    pair_id = self._pair_id(profile, left, right)
                    database.connection.execute(
                        """
                        INSERT INTO dedup_pairs(
                            id, profile_fingerprint, left_document_id, right_document_id,
                            decision, canonical_document_id, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, 'pending', NULL, ?, ?)
                        ON CONFLICT(profile_fingerprint, left_document_id, right_document_id)
                        DO UPDATE SET updated_at = excluded.updated_at
                        """,
                        (pair_id, profile.fingerprint, left, right, now, now),
                    )
                    database.connection.execute(
                        """
                        INSERT INTO dedup_candidate_observations(
                            run_id, pair_id, vector_similarity, score, evidence_json, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            run_id,
                            pair_id,
                            evidence.vector_similarity,
                            evidence.score,
                            json.dumps(evidence.to_dict(), sort_keys=True),
                            now,
                        ),
                    )
            counts = {
                str(row["decision"]): int(row["count"])
                for row in database.connection.execute(
                    """
                    SELECT p.decision, COUNT(*) AS count
                    FROM dedup_candidate_observations o
                    JOIN dedup_pairs p ON p.id = o.pair_id
                    WHERE o.run_id = ?
                    GROUP BY p.decision
                    """,
                    (run_id,),
                ).fetchall()
            }
            database.connection.execute(
                """
                UPDATE dedup_runs
                SET status = 'completed', evaluated_pair_count = ?, candidate_count = ?,
                    metrics_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    evaluated,
                    candidate_count,
                    json.dumps({"decision_counts": counts}, sort_keys=True),
                    utc_now_iso(),
                    run_id,
                ),
            )
            database.commit()
        return DedupScanReport(
            run_id=run_id,
            profile_fingerprint=profile.fingerprint,
            source_snapshot=snapshot,
            index_fingerprint=build.index_fingerprint,
            document_count=len(documents),
            evaluated_pair_count=evaluated,
            candidate_count=candidate_count,
            pending_count=counts.get("pending", 0),
            duplicate_count=counts.get("duplicate", 0),
            not_duplicate_count=counts.get("not_duplicate", 0),
            index_reused=build.reused,
        )

    def list_candidates(
        self,
        *,
        run_id: str | None = None,
        decision: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        if limit <= 0 or limit > 10000:
            raise ValueError("limit must be between 1 and 10000")
        if decision not in {None, "pending", "duplicate", "not_duplicate"}:
            raise ValueError("Unknown dedup decision")
        with SQLiteVault(self.vault.config.database_path) as database:
            selected_run = run_id
            if selected_run is None:
                row = database.connection.execute(
                    "SELECT id FROM dedup_runs WHERE status = 'completed' ORDER BY updated_at DESC, id DESC LIMIT 1"
                ).fetchone()
                if row is None:
                    return []
                selected_run = str(row["id"])
            parameters: list[Any] = [selected_run]
            condition = ""
            if decision is not None:
                condition = "AND p.decision = ?"
                parameters.append(decision)
            parameters.append(limit)
            rows = database.connection.execute(
                f"""
                SELECT o.run_id, o.pair_id, o.vector_similarity, o.score, o.evidence_json,
                       p.profile_fingerprint, p.left_document_id, p.right_document_id,
                       p.decision, p.canonical_document_id, p.updated_at,
                       ld.title AS left_title, rd.title AS right_title
                FROM dedup_candidate_observations o
                JOIN dedup_pairs p ON p.id = o.pair_id
                JOIN documents ld ON ld.id = p.left_document_id
                JOIN documents rd ON rd.id = p.right_document_id
                WHERE o.run_id = ? {condition}
                ORDER BY o.score DESC, o.pair_id
                LIMIT ?
                """,
                tuple(parameters),
            ).fetchall()
        return [self._candidate_payload(row) for row in rows]

    @staticmethod
    def _candidate_payload(row: Any) -> dict[str, Any]:
        payload = dict(row)
        payload["evidence"] = json.loads(payload.pop("evidence_json"))
        return payload

    def get_candidate(self, pair_id: str) -> dict[str, Any] | None:
        with SQLiteVault(self.vault.config.database_path) as database:
            pair = database.connection.execute(
                """
                SELECT p.*, ld.title AS left_title, ld.content AS left_content,
                       rd.title AS right_title, rd.content AS right_content
                FROM dedup_pairs p
                JOIN documents ld ON ld.id = p.left_document_id
                JOIN documents rd ON rd.id = p.right_document_id
                WHERE p.id = ?
                """,
                (pair_id,),
            ).fetchone()
            if pair is None:
                return None
            observations = database.connection.execute(
                """
                SELECT o.*, r.source_snapshot, r.index_fingerprint, r.updated_at AS run_updated_at
                FROM dedup_candidate_observations o
                JOIN dedup_runs r ON r.id = o.run_id
                WHERE o.pair_id = ?
                ORDER BY r.updated_at DESC, o.run_id DESC
                """,
                (pair_id,),
            ).fetchall()
            reviews = database.connection.execute(
                "SELECT * FROM dedup_reviews WHERE pair_id = ? ORDER BY id", (pair_id,)
            ).fetchall()
        result = dict(pair)
        result["observations"] = [
            {**dict(row), "evidence": json.loads(str(row["evidence_json"]))}
            for row in observations
        ]
        for item in result["observations"]:
            item.pop("evidence_json", None)
        result["reviews"] = [dict(row) for row in reviews]
        return result

    def review(
        self,
        pair_id: str,
        *,
        decision: str,
        reviewer: str,
        canonical_document_id: str | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        if decision not in {"pending", "duplicate", "not_duplicate"}:
            raise ValueError("decision must be pending, duplicate, or not_duplicate")
        reviewer = reviewer.strip()
        if not reviewer:
            raise ValueError("reviewer is required")
        with SQLiteVault(self.vault.config.database_path) as database:
            pair = database.connection.execute(
                "SELECT * FROM dedup_pairs WHERE id = ?", (pair_id,)
            ).fetchone()
            if pair is None:
                raise ValueError(f"Dedup pair not found: {pair_id}")
            allowed = {str(pair["left_document_id"]), str(pair["right_document_id"])}
            if decision == "duplicate":
                if canonical_document_id not in allowed:
                    raise ValueError(
                        "duplicate decision requires --canonical equal to one document in the pair"
                    )
            else:
                canonical_document_id = None
            now = utc_now_iso()
            database.connection.execute(
                """
                UPDATE dedup_pairs
                SET decision = ?, canonical_document_id = ?, updated_at = ?
                WHERE id = ?
                """,
                (decision, canonical_document_id, now, pair_id),
            )
            database.connection.execute(
                """
                INSERT INTO dedup_reviews(
                    pair_id, decision, canonical_document_id, reviewer, note, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (pair_id, decision, canonical_document_id, reviewer, note, now),
            )
            database.commit()
        result = self.get_candidate(pair_id)
        assert result is not None
        return result
