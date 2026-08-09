from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chimera.compiler.materialization import materialize_chunks
from chimera.compiler.source import load_documents
from chimera.compiler.recipes.models import ChunkingSpec
from chimera.core.config import StorageConfig
from chimera.core.models import Document, Source
from chimera.intelligence.embeddings import LocalTokenVectorProvider
from chimera.intelligence.dedup import SemanticDedupService
from chimera.intelligence.profile import (
    BenchmarkGate, CandidateSpec, DedupInput, EmbeddingSpec, IndexSpec,
    ScoringSpec, SemanticDedupProfile, ThresholdSpec,
)
from chimera.knowledge_library import (
    audit_library,
    build_projection,
    compiler_input,
    publisher_source_query,
    repair_normalized,
    search,
)
from chimera.vault.deduplication import sha256_bytes
from chimera.vault.repository import DocumentIngestRequest, KnowledgeVault
from chimera.vault.sqlite import SQLiteVault

OUT = ROOT / "phase2-verification"
VAULT_ROOT = OUT / "vault"

LANGUAGES = {
    "id_ID": {
        "refund": "pengembalian dana",
        "shipping": "pengiriman paket",
        "security": "keamanan akun",
        "catalog": "katalog produk",
    },
    "en_US": {
        "refund": "refund",
        "shipping": "shipping package",
        "security": "account security",
        "catalog": "product catalog",
    },
    "fr_FR": {
        "refund": "remboursement",
        "shipping": "expedition colis",
        "security": "securite compte",
        "catalog": "catalogue produit",
    },
    "de_DE": {
        "refund": "rueckerstattung",
        "shipping": "paketversand",
        "security": "kontosicherheit",
        "catalog": "produktkatalog",
    },
}


def ingest(
    vault: KnowledgeVault,
    *,
    source_id: str,
    content: str,
    language: str = "id_ID",
    license_id: str = "internal",
    metadata: dict | None = None,
    collected_at: str = "2026-08-08T00:00:00+00:00",
):
    source = Source(
        id=source_id,
        kind="phase2-acceptance",
        locator=f"urn:phase2:{source_id}",
        metadata={"acceptance": True},
        collected_at=collected_at,
    )
    document = Document(
        id="",
        source_id=source_id,
        title=f"Knowledge {source_id}",
        content=content,
        media_type="text/plain",
        language=language,
        metadata=metadata or {},
        provenance={"collector": "phase2-acceptance"},
        license={"id": license_id},
    )
    return vault.ingest_document(
        source=source,
        document=document,
        raw_bytes=content.encode("utf-8"),
        raw_suffix=".txt",
    )


def make_semantic_provider(path: Path) -> LocalTokenVectorProvider:
    topic_vectors = {
        "refund": [1, 0, 0, 0, 0, 0],
        "shipping": [0, 1, 0, 0, 0, 0],
        "security": [0, 0, 1, 0, 0, 0],
        "catalog": [0, 0, 0, 1, 0, 0],
    }
    vectors: dict[str, list[int]] = {}
    for language_map in LANGUAGES.values():
        for topic, phrase in language_map.items():
            for token in phrase.split():
                vectors[token] = topic_vectors[topic]
    vectors.update({topic: vector for topic, vector in topic_vectors.items()})
    vectors.update({"package": topic_vectors["shipping"], "account": topic_vectors["security"], "product": topic_vectors["catalog"]})
    payload = {
        "schema_version": "chimera.token_vectors.v1",
        "dimensions": 6,
        "vectors": vectors,
        "metadata": {"purpose": "Phase 2 multilingual semantic acceptance smoke; deterministic local artifact"},
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    path.write_bytes(raw)
    return LocalTokenVectorProvider(EmbeddingSpec(
        backend="local_token_vectors_v1",
        dimensions=6,
        min_token_length=2,
        model_path=str(path),
        model_checksum=sha256_bytes(raw),
        oov_strategy="zero",
    ))


def build_bulk(vault: KnowledgeVault, start: int, count: int) -> list[dict]:
    rows: list[dict] = []
    requests: list[DocumentIngestRequest] = []
    language_keys = list(LANGUAGES)
    topics = list(next(iter(LANGUAGES.values())))
    licenses = ["internal", "CC-BY-4.0", "CC0", "MIT"]
    for index in range(start, start + count):
        language = language_keys[index % len(language_keys)]
        topic = topics[(index // len(language_keys)) % len(topics)]
        phrase = LANGUAGES[language][topic]
        license_id = licenses[(index // 7) % len(licenses)]
        content = (
            f"{phrase}. Knowledge record {index} explains {phrase} workflow for users. "
            f"Stable marker item{index}."
        )
        metadata = {"knowledge_assertions": [{
            "subject": f"knowledge:{index}",
            "predicate": "guidance",
            "value": content,
            "language": language,
            "confidence": 0.95,
            "metadata": {"topic": topic, "ordinal": index},
        }]}
        source_id = f"bulk-{index}"
        source = Source(
            id=source_id,
            kind="phase2-acceptance",
            locator=f"urn:phase2:{source_id}",
            metadata={"acceptance": True},
            collected_at="2026-08-08T00:00:00+00:00",
        )
        document = Document(
            id="",
            source_id=source_id,
            title=f"Knowledge {source_id}",
            content=content,
            media_type="text/plain",
            language=language,
            metadata=metadata,
            provenance={"collector": "phase2-acceptance"},
            license={"id": license_id},
        )
        requests.append(DocumentIngestRequest(
            source=source,
            document=document,
            raw_bytes=content.encode("utf-8"),
            raw_suffix=".txt",
        ))
        rows.append({"index": index, "document_id": None, "content": content, "language": language, "topic": topic})
    outcomes = vault.ingest_documents_batch(requests)
    for row, outcome in zip(rows, outcomes, strict=True):
        row["document_id"] = outcome.document_id
    return rows


def main() -> int:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    vault = KnowledgeVault(StorageConfig(VAULT_ROOT))

    started = time.perf_counter()
    initial_rows = build_bulk(vault, 0, 800)
    initial_snapshot = build_projection(vault)
    initial_assertion_ids = {item["id"] for item in initial_snapshot["assertions"]}
    initial_seconds = time.perf_counter() - started

    # Exact duplicate sources must collapse to canonical documents without losing provenance.
    for duplicate_index, row in enumerate(initial_rows[:40]):
        ingest(
            vault,
            source_id=f"duplicate-{duplicate_index}",
            content=row["content"],
            language=row["language"],
            license_id="internal",
        )

    incremental_started = time.perf_counter()
    incremental_rows = build_bulk(vault, 800, 200)

    # Source version lineage: same source IDs, changed contents over time.
    for index in range(10):
        sid = f"versioned-{index}"
        ingest(vault, source_id=sid, content=f"Versioned knowledge {index} old value", collected_at="2026-01-01T00:00:00+00:00")
        ingest(vault, source_id=sid, content=f"Versioned knowledge {index} new value", collected_at="2026-07-01T00:00:00+00:00")

    # Deliberate near-duplicate pairs: high lexical/character similarity but different checksums.
    for index in range(10):
        base = f"Panduan lengkap mengatur katalog produk toko online batch {index} dengan cepat dan aman"
        variant = f"Panduan lengkap mengatur katalog produk toko online batch {index} dengan cepat serta aman"
        ingest(vault, source_id=f"near-{index}-a", content=base, language="id_ID")
        ingest(vault, source_id=f"near-{index}-b", content=variant, language="id_ID")

    # Broader temporal/conflict cases.
    ingest(vault, source_id="price-old", content="Alpha price 100", metadata={"knowledge_assertions": [{
        "subject": "product:alpha", "predicate": "price", "value": 100,
        "valid_from": "2026-01-01T00:00:00+00:00", "confidence": 0.9,
    }]})
    ingest(vault, source_id="price-new", content="Alpha price 120", metadata={"knowledge_assertions": [{
        "subject": "product:alpha", "predicate": "price", "value": 120,
        "valid_from": "2026-06-01T00:00:00+00:00", "confidence": 0.9,
    }]})
    ingest(vault, source_id="color-red", content="Flag supports red", metadata={"knowledge_assertions": [{
        "subject": "flag:alpha", "predicate": "color", "value": "red", "parallel": True,
    }]})
    ingest(vault, source_id="color-blue", content="Flag supports blue", metadata={"knowledge_assertions": [{
        "subject": "flag:alpha", "predicate": "color", "value": "blue", "parallel": True,
    }]})
    ingest(vault, source_id="expired-old", content="Old policy", metadata={"knowledge_assertions": [{
        "subject": "policy:alpha", "predicate": "status", "value": "old",
        "valid_from": "2025-01-01T00:00:00+00:00", "valid_to": "2026-01-01T00:00:00+00:00",
    }]})
    ingest(vault, source_id="current-new", content="Current policy", metadata={"knowledge_assertions": [{
        "subject": "policy:alpha", "predicate": "status", "value": "current",
        "valid_from": "2026-01-01T00:00:00+00:00",
    }]})

    # Governance/privacy negative cases are intentionally present and must be surfaced, not silently admitted.
    ingest(vault, source_id="license-unknown", content="Unknown license source", language="en_US", license_id="unknown")
    ingest(vault, source_id="license-nc", content="Noncommercial source", language="en_US", license_id="CC-BY-NC-SA-4.0")
    ingest(vault, source_id="privacy-case", content="Contact audit@example.com or 081234567890; candidate 3273010101010001", language="en_US")

    final_snapshot_started = time.perf_counter()
    snapshot = build_projection(vault, at="2026-08-08T00:00:00+00:00")
    snapshot_seconds = time.perf_counter() - final_snapshot_started
    deterministic_snapshot = build_projection(vault, at="2026-08-08T00:00:00+00:00")
    final_assertion_ids = {item["id"] for item in snapshot["assertions"]}
    incremental_seconds = time.perf_counter() - incremental_started

    audit_started = time.perf_counter()
    audit = audit_library(vault, snapshot)
    audit_seconds = time.perf_counter() - audit_started

    # Existing Dataset Factory contract consumes the exact snapshot membership and materializes >1000 chunks.
    compiler_spec = compiler_input(snapshot, latest_only=False)
    with SQLiteVault(vault.config.database_path) as database:
        selected = load_documents(database, compiler_spec)
        profile_id, chunks = materialize_chunks(
            database,
            selected,
            ChunkingSpec(max_chars=240, overlap_chars=20, min_chars=1, algorithm="paragraph-v1"),
        )

    # Existing Publisher contract receives only snapshot document IDs; its license/quality gates remain independent.
    publisher_query = publisher_source_query(snapshot, {"minimum_quality_score": 0.0})

    semantic_model_path = OUT / "phase2-semantic-token-vectors.json"
    provider = make_semantic_provider(semantic_model_path)
    semantic_profile = SemanticDedupProfile(
        name="phase2-realistic-semantic-dedup",
        version="1",
        input=DedupInput(latest_only=True),
        embedding=EmbeddingSpec(
            backend="local_token_vectors_v1", dimensions=6, min_token_length=2,
            model_path=str(semantic_model_path), model_checksum=sha256_bytes(semantic_model_path.read_bytes()),
            oov_strategy="zero",
        ),
        index=IndexSpec(backend="sqlite_exact_v1"),
        candidate=CandidateSpec(top_k=5, min_vector_similarity=0.90),
        scoring=ScoringSpec(vector_weight=0.70, token_jaccard_weight=0.15, char_ngram_weight=0.10, length_ratio_weight=0.05),
        thresholds=ThresholdSpec(propose=0.72),
        benchmark=BenchmarkGate(require_model_admission=False),
    )
    semantic_dedup_started = time.perf_counter()
    semantic_dedup = SemanticDedupService(vault).scan(semantic_profile, rebuild_index=True)
    semantic_dedup_seconds = time.perf_counter() - semantic_dedup_started

    lexical_cases = []
    lexical_queries = [
        ("id-ID", "pengembalian dana", "pengembalian dana"),
        ("en-US", "shipping package", "shipping package"),
        ("fr-FR", "securite compte", "securite compte"),
        ("de-DE", "produktkatalog", "produktkatalog"),
    ]
    for language, query, expected in lexical_queries:
        hits = search(snapshot, query, language=language, top_k=5)
        lexical_cases.append({
            "language": language,
            "query": query,
            "pass": bool(hits and expected in str(hits[0].value).casefold()),
            "top_score": hits[0].score if hits else 0.0,
        })

    semantic_cases = []
    semantic_queries = [
        ("id-ID", "refund", "pengembalian dana"),
        ("fr-FR", "shipping", "expedition colis"),
        ("de-DE", "security", "kontosicherheit"),
        ("id-ID", "catalog", "katalog produk"),
    ]
    for language, query, expected in semantic_queries:
        hits = search(snapshot, query, language=language, semantic_provider=provider, semantic_weight=1.0, top_k=5)
        semantic_cases.append({
            "language": language,
            "query": query,
            "pass": bool(hits and expected in str(hits[0].value).casefold()),
            "top_semantic_score": hits[0].semantic_score if hits else 0.0,
        })

    # Metadata filters on assertion subject/predicate.
    target = snapshot["assertions"][100]
    filtered = search(
        snapshot,
        str(target["value"]).split()[0],
        subject=target["subject"],
        predicate=target["predicate"],
        top_k=3,
    )

    # Corruption detection and recovery on the realistic Vault.
    target_doc = snapshot["documents"][0]
    normalized_path = vault.normalized_store.path_for(str(target_doc["normalized_checksum"]), ".txt")
    normalized_path.write_bytes(b"CORRUPTED-PHASE2-ACCEPTANCE")
    corruption_report = audit_library(vault, snapshot)
    repaired_count = repair_normalized(vault, snapshot)
    recovered_report = audit_library(vault, snapshot)

    conflict_by_key = {item["key"]: item for item in snapshot["conflicts"]}
    price = conflict_by_key.get("product:alpha|price")
    price_winner = next((item for item in snapshot["assertions"] if price and item["id"] == price["winner_id"]), None)
    parallel = conflict_by_key.get("flag:alpha|color")
    expired_conflict = conflict_by_key.get("policy:alpha|status")

    gates = {
        "snapshot_deterministic": snapshot["fingerprint"] == deterministic_snapshot["fingerprint"],
        "incremental_preserves_existing_assertion_ids": initial_assertion_ids.issubset(final_assertion_ids),
        "realistic_document_volume": len(snapshot["documents"]) >= 1000,
        "realistic_chunk_volume": len(chunks) >= 1000,
        "lineage_multiple_versions": audit["counts"]["lineage_versions"] > audit["counts"]["sources"],
        "exact_dedup_preserves_source_observations": audit["counts"]["exact_duplicate_source_observations"] >= 40,
        "near_dedup_candidates_present": audit["counts"]["near_duplicate_candidates"] > 0,
        "semantic_dedup_realistic_scan": semantic_dedup.document_count >= 1000 and semantic_dedup.candidate_count > 0,
        "lexical_multilingual_retrieval": all(item["pass"] for item in lexical_cases),
        "model_backed_multilingual_semantic_retrieval": all(item["pass"] for item in semantic_cases),
        "metadata_filtering": len(filtered) == 1 and filtered[0].assertion_id == target["id"],
        "governance_unknown_or_nc_detected": audit["governance"]["commercial_disallowed_documents"] >= 2,
        "privacy_candidates_detected_without_raw_values": audit["privacy"]["review_required"] and not audit["privacy"]["raw_values_recorded"],
        "provenance_coverage": audit["coverage"]["assertion_provenance"] == 1.0,
        "language_coverage": audit["coverage"]["language"] == 1.0,
        "normalized_integrity_before_corruption": audit["coverage"]["normalized_integrity"] == 1.0,
        "corruption_detected": corruption_report["status"] == "fail",
        "corruption_repaired": repaired_count == 1 and recovered_report["status"] == "pass",
        "temporal_price_resolved_newest": bool(price and price_winner and price_winner["value"] == 120),
        "parallel_conflict_preserved": bool(parallel and parallel["status"] == "parallel" and parallel["winner_id"] is None),
        "expired_fact_not_active_conflict": expired_conflict is None,
        "compiler_snapshot_adapter": set(compiler_spec.document_ids) == {item["id"] for item in snapshot["documents"]},
        "publisher_snapshot_adapter": set(publisher_query["document_ids"]) == {item["id"] for item in snapshot["documents"]},
    }

    report = {
        "contract": "chimera.phase2_verification_acceptance.v1",
        "roadmap_phase": "Phase 2 — Knowledge Library 2.0",
        "phase_status": "verification_hold",
        "baseline": "chimera-v2-1.1.0",
        "checkpoint_version": "1.2.0rc1",
        "snapshot": {
            "fingerprint": snapshot["fingerprint"],
            "documents": len(snapshot["documents"]),
            "assertions": len(snapshot["assertions"]),
            "conflicts": len(snapshot["conflicts"]),
            "initial_documents": len(initial_snapshot["documents"]),
            "incremental_unique_documents_added": len(snapshot["documents"]) - len(initial_snapshot["documents"]),
        },
        "chunk_materialization": {"profile_id": profile_id, "chunks": len(chunks), "documents_selected": len(selected)},
        "audit": audit,
        "retrieval": {"lexical_cases": lexical_cases, "semantic_cases": semantic_cases, "metadata_filter_hits": len(filtered)},
        "semantic_dedup": semantic_dedup.to_dict(),
        "corruption_recovery": {
            "detected_status": corruption_report["status"],
            "repaired_objects": repaired_count,
            "recovered_status": recovered_report["status"],
        },
        "timings_seconds": {
            "initial_800_ingest_and_snapshot": round(initial_seconds, 4),
            "incremental_and_special_ingest": round(incremental_seconds, 4),
            "final_snapshot": round(snapshot_seconds, 4),
            "library_audit": round(audit_seconds, 4),
            "semantic_dedup_scan": round(semantic_dedup_seconds, 4),
        },
        "gates": gates,
        "all_gates_passed": all(gates.values()),
        "scope_notes": [
            "Semantic acceptance uses a deterministic local token-vector artifact with explicit multilingual synonym vectors; it proves model-backed plumbing and cross-language retrieval behavior, not production semantic-model quality.",
            "This run hardens text Knowledge Library scale and contracts. Multimodal asset-heavy realistic-volume acceptance remains a separate Phase 2 verification item even though baseline multimodal regression tests are run.",
            "Phase 2 remains on VERIFICATION HOLD until release-wide regression/build/install/manifests and remaining hardening items pass.",
        ],
    }
    (OUT / "phase2-verification-acceptance.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT / "phase2-library-audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT / "phase2-snapshot.json").write_text(json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "all_gates_passed": report["all_gates_passed"],
        "documents": report["snapshot"]["documents"],
        "assertions": report["snapshot"]["assertions"],
        "chunks": report["chunk_materialization"]["chunks"],
        "near_duplicate_candidates": audit["counts"]["near_duplicate_candidates"],
        "lineage_versions": audit["counts"]["lineage_versions"],
        "semantic_dedup_candidates": semantic_dedup.candidate_count,
        "failed_gates": [key for key, value in gates.items() if not value],
    }, indent=2))
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
