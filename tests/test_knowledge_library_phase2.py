from __future__ import annotations

import copy
import json
from pathlib import Path

from chimera.core.config import StorageConfig
from chimera.core.models import Document, OCRRegion, Source
from chimera.intelligence.embeddings import LocalTokenVectorProvider
from chimera.intelligence.profile import EmbeddingSpec
from chimera.knowledge_library import RetrievalBenchmarkCase, audit_library, build_projection, normalize_language, repair_asset_representation, repair_normalized, run_retrieval_benchmark, search
from chimera.vault.deduplication import sha256_bytes, stable_id
from chimera.vault.repository import DocumentIngestRequest, KnowledgeVault


def make_vault(tmp_path: Path) -> KnowledgeVault:
    return KnowledgeVault(StorageConfig(tmp_path / "vault"))


def ingest(
    vault: KnowledgeVault,
    *,
    source_id: str,
    content: str,
    language: str | None = "id_ID",
    license_id: str = "internal",
    metadata: dict | None = None,
    collected_at: str = "2026-08-08T00:00:00+00:00",
):
    source = Source(
        id=source_id,
        kind="test",
        locator=f"urn:test:{source_id}",
        metadata={"suite": "phase2"},
        collected_at=collected_at,
    )
    document = Document(
        id="",
        source_id=source_id,
        title=f"Title {source_id}",
        content=content,
        media_type="text/plain",
        language=language,
        metadata=metadata or {},
        provenance={"collector": "phase2-test"},
        license={"id": license_id},
    )
    return vault.ingest_document(
        source=source,
        document=document,
        raw_bytes=content.encode("utf-8"),
        raw_suffix=".txt",
    )


def test_language_normalization_and_conflicting_source_metadata(tmp_path: Path):
    vault = make_vault(tmp_path)
    ingest(vault, source_id="src-id", content="Konten identik", language="id_ID")
    ingest(vault, source_id="src-en", content="Konten identik", language="en_US")
    snapshot = build_projection(vault)
    assert normalize_language("id_ID") == "id-ID"
    assert normalize_language("zh_hans_cn") == "zh-Hans-CN"
    assert snapshot["documents"][0]["language"] == "und"
    assert any(item["code"] == "language_metadata_conflict" for item in snapshot["integrity_issues"])


def test_lineage_records_multiple_source_versions(tmp_path: Path):
    vault = make_vault(tmp_path)
    ingest(vault, source_id="src-price", content="Harga lama 100", collected_at="2026-01-01T00:00:00+00:00")
    ingest(vault, source_id="src-price", content="Harga baru 120", collected_at="2026-06-01T00:00:00+00:00")
    snapshot = build_projection(vault)
    versions = [
        version
        for document in snapshot["documents"]
        for lineage in document["lineage"]
        if lineage["source_id"] == "src-price"
        for version in lineage["versions"]
    ]
    assert len({item["document_id"] for item in versions}) == 2
    assert all(item["observation_count"] >= 1 for item in versions)


def test_temporal_conflict_resolves_at_explicit_time(tmp_path: Path):
    vault = make_vault(tmp_path)
    ingest(
        vault,
        source_id="src-old",
        content="Harga produk tercatat 100.",
        metadata={"knowledge_assertions": [{
            "subject": "product:alpha", "predicate": "price", "value": 100,
            "valid_from": "2026-01-01T00:00:00+00:00", "confidence": 0.9,
        }]},
    )
    ingest(
        vault,
        source_id="src-new",
        content="Harga produk tercatat 120.",
        metadata={"knowledge_assertions": [{
            "subject": "product:alpha", "predicate": "price", "value": 120,
            "valid_from": "2026-06-01T00:00:00+00:00", "confidence": 0.9,
        }]},
    )
    snapshot = build_projection(vault, at="2026-08-08T00:00:00+00:00")
    decision = snapshot["conflicts"][0]
    assert decision["status"] == "resolved"
    winner = next(item for item in snapshot["assertions"] if item["id"] == decision["winner_id"])
    assert winner["value"] == 120


def test_parallel_facts_do_not_force_winner(tmp_path: Path):
    vault = make_vault(tmp_path)
    for index, value in enumerate(("red", "blue")):
        ingest(
            vault,
            source_id=f"src-{index}", content=f"Warna {value}",
            metadata={"knowledge_assertions": [{
                "subject": "flag:demo", "predicate": "color", "value": value, "parallel": True,
            }]},
        )
    snapshot = build_projection(vault)
    assert snapshot["conflicts"][0]["status"] == "parallel"
    assert snapshot["conflicts"][0]["winner_id"] is None


def test_lexical_search_language_and_metadata_filters(tmp_path: Path):
    vault = make_vault(tmp_path)
    ingest(vault, source_id="id", content="Panduan pengembalian dana pelanggan", language="id_ID")
    ingest(vault, source_id="en", content="Customer refund guide", language="en_US")
    snapshot = build_projection(vault)
    hits = search(snapshot, "pengembalian dana", language="id-ID")
    assert hits and hits[0].language == "id-ID"
    assert "pengembalian" in str(hits[0].value)


def test_model_backed_semantic_search_cross_language(tmp_path: Path):
    vault = make_vault(tmp_path)
    ingest(vault, source_id="id-refund", content="Prosedur pengembalian dana", language="id_ID")
    ingest(vault, source_id="id-ship", content="Prosedur pengiriman paket", language="id_ID")
    snapshot = build_projection(vault)
    model = {
        "schema_version": "chimera.token_vectors.v1",
        "dimensions": 3,
        "vectors": {
            "refund": [1, 0, 0], "pengembalian": [1, 0, 0], "dana": [1, 0, 0],
            "shipping": [0, 1, 0], "pengiriman": [0, 1, 0], "paket": [0, 1, 0],
            "prosedur": [0, 0, 0.1],
        },
        "metadata": {"purpose": "phase2 multilingual semantic smoke"},
    }
    path = tmp_path / "semantic.json"
    raw = json.dumps(model, sort_keys=True).encode()
    path.write_bytes(raw)
    provider = LocalTokenVectorProvider(EmbeddingSpec(
        backend="local_token_vectors_v1", dimensions=3, min_token_length=2,
        model_path=str(path), model_checksum=sha256_bytes(raw), oov_strategy="zero",
    ))
    hits = search(snapshot, "refund", language="id-ID", semantic_provider=provider, semantic_weight=1.0)
    assert hits
    assert "pengembalian" in str(hits[0].value)
    assert hits[0].semantic_score is not None and hits[0].semantic_score > 0.9


def test_governance_reuses_publisher_license_semantics(tmp_path: Path):
    vault = make_vault(tmp_path)
    ingest(vault, source_id="cc", content="Licensed source", language="en", license_id="CC-BY-NC-SA-4.0")
    snapshot = build_projection(vault)
    governance = snapshot["documents"][0]["governance"]
    assert governance["commercial_allowed"] is False
    assert governance["attribution_required"] is True


def test_audit_detects_pii_without_recording_raw_values(tmp_path: Path):
    vault = make_vault(tmp_path)
    ingest(vault, source_id="pii", content="Kontak admin@example.com atau 081234567890")
    report = audit_library(vault, build_projection(vault))
    assert report["privacy"]["review_required"] is True
    assert report["privacy"]["raw_values_recorded"] is False
    serialized = json.dumps(report)
    assert "admin@example.com" not in serialized
    assert "081234567890" not in serialized


def test_integrity_corruption_is_detected_and_repaired(tmp_path: Path):
    vault = make_vault(tmp_path)
    outcome = ingest(vault, source_id="repair", content="Konten yang harus utuh")
    snapshot = build_projection(vault)
    document = vault.get_document(outcome.document_id)
    assert document is not None
    checksum = document["normalized_checksum"]
    path = vault.normalized_store.path_for(checksum, ".txt")
    path.write_text("CORRUPTED", encoding="utf-8")
    broken = audit_library(vault, snapshot)
    assert broken["status"] == "fail"
    assert any(item["code"] == "normalized_object_checksum_mismatch" for item in broken["integrity_issues"])
    assert repair_normalized(vault, snapshot) == 1
    repaired = audit_library(vault, snapshot)
    assert repaired["status"] == "pass"


def test_snapshot_is_order_invariant(tmp_path: Path):
    left = make_vault(tmp_path / "left")
    right = make_vault(tmp_path / "right")
    records = [("a", "Alpha knowledge", "en"), ("b", "Beta knowledge", "id_ID"), ("c", "Gamma knowledge", "fr")]
    for source_id, content, language in records:
        ingest(left, source_id=source_id, content=content, language=language)
    for source_id, content, language in reversed(records):
        ingest(right, source_id=source_id, content=content, language=language)
    assert build_projection(left)["fingerprint"] == build_projection(right)["fingerprint"]


def test_near_duplicate_audit(tmp_path: Path):
    vault = make_vault(tmp_path)
    ingest(vault, source_id="a", content="Panduan lengkap mengatur katalog produk toko online dengan cepat dan aman")
    ingest(vault, source_id="b", content="Panduan lengkap mengatur katalog produk toko online dengan cepat serta aman")
    report = audit_library(vault, build_projection(vault))
    assert report["counts"]["near_duplicate_candidates"] >= 1


def test_exact_duplicate_collapses_document_but_preserves_sources(tmp_path: Path):
    vault = make_vault(tmp_path)
    first = ingest(vault, source_id="a", content="Exact duplicate")
    second = ingest(vault, source_id="b", content="Exact duplicate")
    assert first.document_id == second.document_id
    snapshot = build_projection(vault)
    assert len(snapshot["documents"]) == 1
    assert snapshot["documents"][0]["source_ids"] == ["a", "b"]


def test_multi_use_adapters_bind_existing_contracts_without_bypass(tmp_path: Path):
    from chimera.knowledge_library import compiler_input, publisher_source_query
    vault = make_vault(tmp_path)
    a = ingest(vault, source_id="a", content="Knowledge A")
    b = ingest(vault, source_id="b", content="Knowledge B")
    snapshot = build_projection(vault)
    compiler = compiler_input(snapshot)
    assert compiler.source == "knowledge_vault"
    assert set(compiler.document_ids) == {a.document_id, b.document_id}
    publisher = publisher_source_query(snapshot, {"minimum_quality_score": 0.8})
    assert set(publisher["document_ids"]) == {a.document_id, b.document_id}
    assert publisher["minimum_quality_score"] == 0.8



def test_multimodal_asset_lineage_integrity_and_trusted_repair(tmp_path: Path):
    vault = make_vault(tmp_path)
    media = b"phase2-raw-image-fixture"
    source = Source(
        id="media-src",
        kind="image_ocr",
        locator="urn:test:media-src",
        metadata={"suite": "phase2"},
        collected_at="2026-08-08T00:00:00+00:00",
    )
    document = Document(
        id="",
        source_id=source.id,
        title="OCR fixture",
        content="Teks hasil OCR",
        media_type="text/plain",
        language="id_ID",
        metadata={"derivation": "ocr"},
        provenance={"collector": "phase2-test"},
        license={"id": "internal"},
    )
    region = OCRRegion(
        id="region-fixture",
        ordinal=0,
        text="Teks hasil OCR",
        bbox={"x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0, "unit": "normalized"},
        confidence=1.0,
        language="id_ID",
        page_number=1,
    )
    outcome = vault.ingest_media_document(
        source=source,
        document=document,
        media_bytes=media,
        media_suffix=".png",
        asset_kind="image",
        asset_media_type="image/png",
        asset_metadata={"fixture": True},
        annotation_kind="ocr",
        annotation_bytes=b'{"fixture":"ocr"}',
        annotation_metadata={"fixture": True},
        ocr_regions=(region,),
        asset_license={"id": "internal"},
    )
    detail = vault.get_document(outcome.document_id)
    assert detail is not None
    raw_asset_id = detail["assets"][0]["id"]
    derived = vault.persist_derived_asset(
        data=b"derived-preview-fixture",
        suffix=".bin",
        kind="preview",
        media_type="application/octet-stream",
        metadata={"fixture": True},
        license_info={"id": "internal"},
        parent_document_id=outcome.document_id,
        recipe_fingerprint="recipe-phase2",
        generator_fingerprint="generator-phase2",
        generator={"name": "fixture", "version": "1"},
    )

    snapshot = build_projection(vault)
    document_row = next(item for item in snapshot["documents"] if item["id"] == outcome.document_id)
    assert document_row["asset_ids"] == [raw_asset_id]
    assert document_row["annotation_counts"]["ocr_regions"] == 1
    assert {item["id"] for item in snapshot["assets"]} == {raw_asset_id, derived["id"]}
    assert snapshot["asset_lineage"][0]["asset_id"] == derived["id"]
    assert snapshot["asset_lineage"][0]["parent_document_id"] == outcome.document_id

    audit = audit_library(vault, snapshot)
    assert audit["status"] == "pass"
    assert audit["coverage"]["asset_representation_integrity"] == 1.0
    assert audit["coverage"]["raw_asset_document_linkage"] == 1.0
    assert audit["coverage"]["derived_asset_lineage"] == 1.0
    assert audit["coverage"]["annotation_sidecar_integrity"] == 1.0

    raw_asset = next(item for item in snapshot["assets"] if item["id"] == raw_asset_id)
    raw_rep = next(item for item in raw_asset["representations"] if item["origin"] == "raw")
    raw_path = vault.config.root / raw_rep["path"]
    raw_path.write_bytes(b"corrupted")
    broken = audit_library(vault, snapshot)
    assert broken["status"] == "fail"
    assert any(item["code"] == "asset_representation_size_mismatch" for item in broken["integrity_issues"])
    assert repair_asset_representation(
        vault, asset_id=raw_asset_id, origin="raw", trusted_bytes=media
    ) is True
    assert audit_library(vault, snapshot)["status"] == "pass"



def test_labeled_retrieval_benchmark_distinguishes_semantic_from_lexical(tmp_path: Path):
    vault = make_vault(tmp_path)
    refund = ingest(vault, source_id="refund", content="Prosedur pengembalian dana pelanggan", language="id_ID")
    ingest(vault, source_id="ship", content="Prosedur pengiriman paket pelanggan", language="id_ID")
    snapshot = build_projection(vault)
    model = {
        "schema_version": "chimera.token_vectors.v1",
        "dimensions": 2,
        "vectors": {
            "moneyback": [1, 0], "pengembalian": [1, 0], "dana": [1, 0],
            "parcelmove": [0, 1], "pengiriman": [0, 1], "paket": [0, 1],
        },
        "metadata": {"purpose": "retrieval benchmark fixture"},
    }
    path = tmp_path / "benchmark-vectors.json"
    raw = json.dumps(model, sort_keys=True).encode()
    path.write_bytes(raw)
    provider = LocalTokenVectorProvider(EmbeddingSpec(
        backend="local_token_vectors_v1", dimensions=2, min_token_length=2,
        model_path=str(path), model_checksum=sha256_bytes(raw), oov_strategy="zero",
    ))
    cases = (RetrievalBenchmarkCase(
        id="id-refund-alias",
        query="moneyback",
        language="id-ID",
        relevant_document_ids=(refund.document_id,),
    ),)
    lexical = run_retrieval_benchmark(snapshot, cases, top_k=1)
    semantic = run_retrieval_benchmark(
        snapshot, cases, top_k=1, semantic_provider=provider, semantic_weight=1.0
    )
    assert lexical.mrr == 0.0
    assert semantic.mrr == 1.0
    assert semantic.ndcg_at_k == 1.0
    assert semantic.recall_at_k == 1.0



def test_snapshot_tampering_is_detected_by_audit(tmp_path: Path):
    vault = make_vault(tmp_path)
    ingest(vault, source_id="tamper", content="Immutable knowledge")
    snapshot = build_projection(vault)
    tampered = copy.deepcopy(snapshot)
    tampered["documents"][0]["content"] = "Tampered knowledge"
    report = audit_library(vault, tampered)
    assert report["status"] == "fail"
    assert any(item["code"] == "snapshot_fingerprint_mismatch" for item in report["integrity_issues"])



def test_batch_ingestion_preserves_single_ingest_semantics(tmp_path: Path):
    vault = make_vault(tmp_path)
    requests = []
    for index in range(40):
        source = Source(
            id=f"batch-{index}",
            kind="batch-test",
            locator=f"urn:test:batch-{index}",
            metadata={},
            collected_at="2026-08-08T00:00:00+00:00",
        )
        content = f"Batch knowledge {index}"
        document = Document(
            id="",
            source_id=source.id,
            title=f"Batch {index}",
            content=content,
            media_type="text/plain",
            language="en",
            metadata={},
            provenance={"collector": "batch-test"},
            license={"id": "internal"},
        )
        requests.append(DocumentIngestRequest(
            source=source,
            document=document,
            raw_bytes=content.encode(),
            raw_suffix=".txt",
        ))
    outcomes = vault.ingest_documents_batch(requests)
    assert len(outcomes) == 40
    assert all(item.document_created for item in outcomes)
    assert len(vault.list_documents()) == 40
    snapshot = build_projection(vault)
    assert len(snapshot["documents"]) == 40
    assert audit_library(vault, snapshot)["status"] == "pass"


def test_temporal_normalization_half_open_boundary_and_timezone_ordering(tmp_path: Path):
    vault = make_vault(tmp_path)
    ingest(
        vault,
        source_id="tz-old",
        content="Old timezone fact",
        metadata={"knowledge_assertions": [{
            "subject": "policy:timezone", "predicate": "state", "value": "old",
            "valid_from": "2026-08-08T07:00:00+07:00",
            "valid_to": "2026-08-08T08:00:00+07:00",
        }]},
    )
    ingest(
        vault,
        source_id="tz-new",
        content="New timezone fact",
        metadata={"knowledge_assertions": [{
            "subject": "policy:timezone", "predicate": "state", "value": "new",
            "valid_from": "2026-08-08T01:00:00+00:00",
        }]},
    )
    # 08:00+07 is exactly 01:00Z: old validity is half-open and therefore
    # inactive at the boundary, while the new assertion is active.
    snapshot = build_projection(vault, at="2026-08-08T08:00:00+07:00")
    assert snapshot["conflicts"] == []
    normalized = {item["value"]: item for item in snapshot["assertions"]}
    assert normalized["old"]["valid_from"] == "2026-08-08T00:00:00+00:00"
    assert normalized["old"]["valid_to"] == "2026-08-08T01:00:00+00:00"
    assert normalized["new"]["valid_from"] == "2026-08-08T01:00:00+00:00"


def test_explicit_supersession_precedes_confidence_in_conflict_resolution(tmp_path: Path):
    vault = make_vault(tmp_path)
    ingest(
        vault,
        source_id="sup-old",
        content="Old authoritative policy",
        metadata={"knowledge_assertions": [{
            "subject": "policy:refund", "predicate": "window_days", "value": 30,
            "valid_from": "2026-01-01T00:00:00Z", "confidence": 1.0,
        }]},
    )
    old_snapshot = build_projection(vault)
    old_id = next(item["id"] for item in old_snapshot["assertions"] if item["value"] == 30)
    ingest(
        vault,
        source_id="sup-new",
        content="New policy explicitly supersedes old",
        metadata={"knowledge_assertions": [{
            "subject": "policy:refund", "predicate": "window_days", "value": 14,
            "valid_from": "2026-07-01T00:00:00Z", "confidence": 0.2,
            "supersedes": [old_id],
        }]},
    )
    snapshot = build_projection(vault, at="2026-08-08T00:00:00Z")
    decision = snapshot["conflicts"][0]
    winner = next(item for item in snapshot["assertions"] if item["id"] == decision["winner_id"])
    assert winner["value"] == 14
    assert decision["reason"].startswith("explicit_supersession")
    assert not any(item["code"].startswith("unknown_superseded") for item in snapshot["integrity_issues"])


def test_search_supports_explicit_structured_metadata_filter(tmp_path: Path):
    vault = make_vault(tmp_path)
    ingest(
        vault,
        source_id="meta-refund",
        content="Customer operations handbook refund process",
        language="en_US",
        metadata={"knowledge_search_metadata": {"topic": "refund", "tier": 2}},
    )
    ingest(
        vault,
        source_id="meta-shipping",
        content="Customer operations handbook shipping process",
        language="en_US",
        metadata={"knowledge_search_metadata": {"topic": "shipping", "tier": 2}},
    )
    snapshot = build_projection(vault)
    hits = search(snapshot, "customer operations handbook process", language="en-US", metadata={"topic": "refund", "tier": 2})
    assert len(hits) == 1
    assert hits[0].document_id == next(item["id"] for item in snapshot["documents"] if "refund" in item["content"])
