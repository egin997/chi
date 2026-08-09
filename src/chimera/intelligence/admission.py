from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from chimera.core.models import utc_now_iso
from chimera.intelligence.benchmark import BenchmarkReport, run_benchmark
from chimera.intelligence.profile import SemanticDedupProfile
from chimera.vault.deduplication import sha256_text, stable_id
from chimera.vault.repository import KnowledgeVault
from chimera.vault.sqlite import SQLiteVault

ADMISSION_CONTRACT_VERSION = "chimera.embedding_admission.v1"


@dataclass(frozen=True, slots=True)
class EmbeddingAdmissionReport:
    admission_id: str
    contract: str
    target_profile_fingerprint: str
    baseline_profile_fingerprint: str
    model_checksum: str
    corpus_checksum: str
    target_benchmark: dict[str, Any]
    baseline_benchmark: dict[str, Any]
    f1_delta: float
    required_f1_delta: float
    passed: bool
    failures: tuple[str, ...]
    report_path: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EmbeddingAdmissionService:
    def __init__(self, vault: KnowledgeVault) -> None:
        self.vault = vault

    def _directory(self) -> Path:
        path = self.vault.config.derived_path / "embedding-admissions"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def admit(
        self,
        target: SemanticDedupProfile,
        baseline: SemanticDedupProfile,
        corpus: Path,
    ) -> EmbeddingAdmissionReport:
        if target.embedding.backend != "local_token_vectors_v1":
            raise ValueError("Target profile must use local_token_vectors_v1")
        if not target.embedding.model_checksum:
            raise ValueError("Target profile has no model checksum")
        if baseline.embedding.backend == "local_token_vectors_v1":
            raise ValueError("Baseline profile must use a non-model embedding backend")

        target_benchmark = run_benchmark(target, corpus)
        baseline_benchmark = run_benchmark(baseline, corpus)
        f1_delta = round(target_benchmark.f1 - baseline_benchmark.f1, 12)
        failures = list(target_benchmark.failures)
        required_delta = target.benchmark.minimum_f1_delta_vs_baseline
        if f1_delta < required_delta:
            failures.append("f1 regression gate failed")
        corpus_checksum = target_benchmark.corpus_checksum
        identity = {
            "contract": ADMISSION_CONTRACT_VERSION,
            "target_profile_fingerprint": target.fingerprint,
            "baseline_profile_fingerprint": baseline.fingerprint,
            "model_checksum": target.embedding.model_checksum,
            "corpus_checksum": corpus_checksum,
            "target_benchmark_id": target_benchmark.benchmark_id,
            "baseline_benchmark_id": baseline_benchmark.benchmark_id,
            "required_f1_delta": required_delta,
        }
        admission_id = stable_id(
            "embedding-admission",
            sha256_text(json.dumps(identity, sort_keys=True, separators=(",", ":"))),
        )
        provisional = EmbeddingAdmissionReport(
            admission_id=admission_id,
            contract=ADMISSION_CONTRACT_VERSION,
            target_profile_fingerprint=target.fingerprint,
            baseline_profile_fingerprint=baseline.fingerprint,
            model_checksum=target.embedding.model_checksum,
            corpus_checksum=corpus_checksum,
            target_benchmark=target_benchmark.to_dict(),
            baseline_benchmark=baseline_benchmark.to_dict(),
            f1_delta=f1_delta,
            required_f1_delta=required_delta,
            passed=not failures,
            failures=tuple(failures),
            report_path=None,
        )
        directory = self._directory()
        relative = Path("derived") / "embedding-admissions" / f"{admission_id}.json"
        absolute = directory / f"{admission_id}.json"
        temp = absolute.with_suffix(".json.tmp")
        payload = provisional.to_dict()
        payload["report_path"] = str(relative)
        temp.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temp, absolute)
        report = replace(provisional, report_path=str(relative))
        now = utc_now_iso()
        with SQLiteVault(self.vault.config.database_path) as database:
            database.connection.execute(
                """
                INSERT INTO embedding_admissions(
                    id, target_profile_fingerprint, baseline_profile_fingerprint,
                    model_checksum, corpus_checksum, passed, report_json, report_path,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    passed = excluded.passed,
                    report_json = excluded.report_json,
                    report_path = excluded.report_path,
                    updated_at = excluded.updated_at
                """,
                (
                    report.admission_id,
                    report.target_profile_fingerprint,
                    report.baseline_profile_fingerprint,
                    report.model_checksum,
                    report.corpus_checksum,
                    int(report.passed),
                    json.dumps(report.to_dict(), ensure_ascii=False, sort_keys=True),
                    str(relative),
                    now,
                    now,
                ),
            )
            database.commit()
        return report

    def latest_passed(self, profile: SemanticDedupProfile) -> dict[str, Any] | None:
        if not profile.embedding.model_checksum:
            return None
        with SQLiteVault(self.vault.config.database_path) as database:
            row = database.connection.execute(
                """
                SELECT * FROM embedding_admissions
                WHERE target_profile_fingerprint = ? AND model_checksum = ? AND passed = 1
                ORDER BY updated_at DESC, id DESC
                LIMIT 1
                """,
                (profile.fingerprint, profile.embedding.model_checksum),
            ).fetchone()
        if row is None:
            return None
        payload = dict(row)
        payload["report"] = json.loads(str(payload.pop("report_json")))
        return payload

    def list(self, *, limit: int = 100) -> list[dict[str, Any]]:
        if limit <= 0 or limit > 10000:
            raise ValueError("limit must be between 1 and 10000")
        with SQLiteVault(self.vault.config.database_path) as database:
            rows = database.connection.execute(
                "SELECT * FROM embedding_admissions ORDER BY updated_at DESC, id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            payload = dict(row)
            payload["report"] = json.loads(str(payload.pop("report_json")))
            result.append(payload)
        return result
