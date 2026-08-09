from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Protocol

from chimera.relations.models import RelationEvidenceInput
from chimera.vault.deduplication import sha256_text
from chimera.vault.sqlite import SQLiteVault


class RelationProducer(Protocol):
    name: str
    version: str

    @property
    def fingerprint(self) -> str: ...

    def input_snapshot(self, database: SQLiteVault) -> str: ...

    def produce(self, database: SQLiteVault) -> list[RelationEvidenceInput]: ...


def _snapshot(rows: list[dict[str, object]]) -> str:
    return sha256_text(json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(",", ":")))


@dataclass(frozen=True, slots=True)
class ReviewedDuplicateProducer:
    name: str = "reviewed_duplicates"
    version: str = "1.0.0"

    @property
    def fingerprint(self) -> str:
        return sha256_text(f"chimera.relation-producer.v1:{self.name}:{self.version}")

    def _rows(self, database: SQLiteVault) -> list[dict[str, object]]:
        rows = database.connection.execute(
            """
            SELECT p.id, p.left_document_id, p.right_document_id,
                   p.canonical_document_id, p.updated_at,
                   COALESCE((
                     SELECT o.score FROM dedup_candidate_observations o
                     JOIN dedup_runs r ON r.id = o.run_id
                     WHERE o.pair_id = p.id
                     ORDER BY r.updated_at DESC, o.run_id DESC LIMIT 1
                   ), 1.0) AS score,
                   COALESCE((
                     SELECT reviewer FROM dedup_reviews rv
                     WHERE rv.pair_id = p.id AND rv.decision = 'duplicate'
                     ORDER BY rv.id DESC LIMIT 1
                   ), 'unknown') AS reviewer,
                   COALESCE((
                     SELECT note FROM dedup_reviews rv
                     WHERE rv.pair_id = p.id AND rv.decision = 'duplicate'
                     ORDER BY rv.id DESC LIMIT 1
                   ), '') AS note
            FROM dedup_pairs p
            WHERE p.decision = 'duplicate' AND p.canonical_document_id IS NOT NULL
            ORDER BY p.id
            """
        ).fetchall()
        return [dict(row) for row in rows]

    def input_snapshot(self, database: SQLiteVault) -> str:
        return _snapshot(self._rows(database))

    def produce(self, database: SQLiteVault) -> list[RelationEvidenceInput]:
        output: list[RelationEvidenceInput] = []
        for row in self._rows(database):
            canonical = str(row["canonical_document_id"])
            left = str(row["left_document_id"])
            right = str(row["right_document_id"])
            duplicate = right if canonical == left else left
            output.append(
                RelationEvidenceInput(
                    subject_type="document",
                    subject_id=duplicate,
                    predicate="duplicate_of",
                    object_type="document",
                    object_id=canonical,
                    confidence=1.0,
                    provenance={
                        "dedup_pair_id": row["id"],
                        "reviewer": row["reviewer"],
                        "note": row["note"],
                        "candidate_score": float(row["score"]),
                        "decision_updated_at": row["updated_at"],
                    },
                )
            )
        return output


@dataclass(frozen=True, slots=True)
class VaultLineageProducer:
    name: str = "vault_lineage"
    version: str = "1.0.0"

    @property
    def fingerprint(self) -> str:
        return sha256_text(f"chimera.relation-producer.v1:{self.name}:{self.version}")

    @staticmethod
    def _stable_source_provenance(raw: str) -> dict[str, object]:
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            return {}
        # Collection time and observation status are operational state, not relation identity.
        return {
            key: value
            for key, value in payload.items()
            if key not in {"collected_at", "source_status"}
        }

    def _rows(self, database: SQLiteVault) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for row in database.connection.execute(
            """
            SELECT document_id, source_id, provenance_json, license_json
            FROM document_sources ORDER BY document_id, source_id
            """
        ).fetchall():
            rows.append(
                {
                    "kind": "source",
                    "document_id": str(row["document_id"]),
                    "source_id": str(row["source_id"]),
                    "provenance": self._stable_source_provenance(str(row["provenance_json"])),
                    "license": json.loads(str(row["license_json"])),
                }
            )
        for row in database.connection.execute(
            """
            SELECT document_id, asset_id, source_id, role, metadata_json
            FROM document_assets ORDER BY document_id, asset_id, source_id, role
            """
        ).fetchall():
            rows.append(
                {
                    "kind": "asset",
                    "document_id": str(row["document_id"]),
                    "asset_id": str(row["asset_id"]),
                    "source_id": str(row["source_id"]),
                    "role": str(row["role"]),
                    "metadata": json.loads(str(row["metadata_json"])),
                }
            )
        return rows

    def input_snapshot(self, database: SQLiteVault) -> str:
        return _snapshot(self._rows(database))

    def produce(self, database: SQLiteVault) -> list[RelationEvidenceInput]:
        output: list[RelationEvidenceInput] = []
        for row in self._rows(database):
            if row["kind"] == "source":
                output.append(
                    RelationEvidenceInput(
                        subject_type="document",
                        subject_id=str(row["document_id"]),
                        predicate="derived_from_source",
                        object_type="source",
                        object_id=str(row["source_id"]),
                        confidence=1.0,
                        provenance={
                            "document_source_provenance": row["provenance"],
                        },
                        license=dict(row["license"]),
                    )
                )
            else:
                output.append(
                    RelationEvidenceInput(
                        subject_type="document",
                        subject_id=str(row["document_id"]),
                        predicate="has_asset",
                        object_type="asset",
                        object_id=str(row["asset_id"]),
                        confidence=1.0,
                        provenance={
                            "source_id": row["source_id"],
                            "role": row["role"],
                            "attachment_metadata": row["metadata"],
                        },
                    )
                )
        return output


PRODUCERS: dict[str, RelationProducer] = {
    "reviewed_duplicates": ReviewedDuplicateProducer(),
    "vault_lineage": VaultLineageProducer(),
}
