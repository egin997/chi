from __future__ import annotations

import copy
import json
import math
import shutil
import struct
import subprocess
import sys
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SCRIPT_DIR))

from PIL import Image

import phase2_verification_acceptance as rc1
from chimera.collector.media import OCRCollector, STTCollector, VideoCollector, VisionCollector
from chimera.compiler.materialization import materialize_chunks
from chimera.compiler.recipes.models import ChunkingSpec
from chimera.compiler.source import load_documents
from chimera.core.config import StorageConfig
from chimera.intelligence.benchmark import run_benchmark
from chimera.intelligence.dedup import SemanticDedupService
from chimera.intelligence.embeddings import LocalTokenVectorProvider
from chimera.intelligence.profile import (
    BenchmarkGate,
    CandidateSpec,
    DedupInput,
    EmbeddingSpec,
    IndexSpec,
    ScoringSpec,
    SemanticDedupProfile,
    ThresholdSpec,
)
from chimera.knowledge_library import (
    RetrievalBenchmarkCase,
    audit_library,
    build_projection,
    compiler_input,
    publisher_source_query,
    repair_annotation_sidecar,
    repair_asset_representation,
    run_retrieval_benchmark,
    search,
)
from chimera.multimodal.ocr import SidecarOCREngine
from chimera.multimodal.stt import SidecarSTTEngine
from chimera.multimodal.video import SidecarVideoEngine
from chimera.multimodal.vision import SidecarVisionEngine
from chimera.vault.deduplication import sha256_bytes
from chimera.vault.repository import KnowledgeVault
from chimera.vault.sqlite import SQLiteVault

OUT = ROOT / "phase2-rc2-verification"
QUALITY_ROOT = OUT / "retrieval-quality-vault"

TOPIC_VECTORS = {
    "refund": [1, 0, 0, 0],
    "shipping": [0, 1, 0, 0],
    "security": [0, 0, 1, 0],
    "catalog": [0, 0, 0, 1],
}
ALIASES = {
    "refund": ("moneyback", "reversaldesk"),
    "shipping": ("parcelroute", "dispatchflow"),
    "security": ("loginshield", "credentialguard"),
    "catalog": ("inventorymap", "listingindex"),
}


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _semantic_model(path: Path) -> LocalTokenVectorProvider:
    vectors: dict[str, list[int]] = {}
    for language_map in rc1.LANGUAGES.values():
        for topic, phrase in language_map.items():
            for token in phrase.casefold().split():
                vectors[token] = TOPIC_VECTORS[topic]
    for topic, values in TOPIC_VECTORS.items():
        vectors[topic] = values
        for alias in ALIASES[topic]:
            vectors[alias] = values
    # Additional English bridge terms used by scale queries.
    vectors.update({
        "package": TOPIC_VECTORS["shipping"],
        "account": TOPIC_VECTORS["security"],
        "product": TOPIC_VECTORS["catalog"],
    })
    payload = {
        "schema_version": "chimera.token_vectors.v1",
        "dimensions": 4,
        "vectors": vectors,
        "metadata": {
            "purpose": "Phase 2 RC2 deterministic labeled multilingual retrieval/dedup fixture",
            "production_model_claim": False,
        },
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    path.write_bytes(raw)
    return LocalTokenVectorProvider(EmbeddingSpec(
        backend="local_token_vectors_v1",
        dimensions=4,
        min_token_length=2,
        model_path=str(path),
        model_checksum=sha256_bytes(raw),
        oov_strategy="zero",
    ))


def _make_quality_corpus(provider: LocalTokenVectorProvider) -> tuple[dict, tuple[RetrievalBenchmarkCase, ...]]:
    if QUALITY_ROOT.exists():
        shutil.rmtree(QUALITY_ROOT)
    vault = KnowledgeVault(StorageConfig(QUALITY_ROOT))
    relevant: dict[tuple[str, str], list[str]] = {}
    for language, mapping in rc1.LANGUAGES.items():
        for topic, phrase in mapping.items():
            ids: list[str] = []
            for ordinal in range(3):
                content = (
                    f"{phrase}. Reference example {ordinal} for this workflow. "
                    f"Distinct quality marker q{language.replace('_', '')}{topic}{ordinal}."
                )
                outcome = rc1.ingest(
                    vault,
                    source_id=f"quality-{language}-{topic}-{ordinal}",
                    content=content,
                    language=language,
                    license_id="internal",
                    metadata={"knowledge_assertions": [{
                        "subject": f"quality:{language}:{topic}:{ordinal}",
                        "predicate": "guidance",
                        "value": content,
                        "language": language,
                        "metadata": {"topic": topic, "quality_fixture": True},
                    }]},
                )
                ids.append(outcome.document_id)
            relevant[(language, topic)] = ids
    print("RC2_STAGE snapshot:start", flush=True)
    snapshot = build_projection(vault, at="2026-08-08T00:00:00+00:00")
    cases: list[RetrievalBenchmarkCase] = []
    for language, mapping in rc1.LANGUAGES.items():
        normalized = language.replace("_", "-")
        for topic in mapping:
            for alias in ALIASES[topic]:
                cases.append(RetrievalBenchmarkCase(
                    id=f"{normalized}-{topic}-{alias}",
                    query=alias,
                    language=normalized,
                    relevant_document_ids=tuple(sorted(relevant[(language, topic)])),
                    metadata={"topic": topic, "quality_fixture": True},
                ))
    return snapshot, tuple(cases)


def _temporal_supersession_contract() -> dict[str, object]:
    root = OUT / "temporal-contract-vault"
    if root.exists():
        shutil.rmtree(root)
    vault = KnowledgeVault(StorageConfig(root))
    rc1.ingest(
        vault, source_id="boundary-old", content="Old boundary policy", language="en_US", license_id="internal",
        metadata={"knowledge_assertions": [{
            "subject": "policy:boundary", "predicate": "state", "value": "old",
            "valid_from": "2026-08-08T07:00:00+07:00",
            "valid_to": "2026-08-08T08:00:00+07:00",
        }]},
    )
    rc1.ingest(
        vault, source_id="boundary-new", content="New boundary policy", language="en_US", license_id="internal",
        metadata={"knowledge_assertions": [{
            "subject": "policy:boundary", "predicate": "state", "value": "new",
            "valid_from": "2026-08-08T01:00:00Z",
        }]},
    )
    boundary = build_projection(vault, at="2026-08-08T08:00:00+07:00")
    by_value = {item["value"]: item for item in boundary["assertions"]}
    boundary_pass = (
        not any(item["key"] == "policy:boundary|state" for item in boundary["conflicts"])
        and by_value["old"]["valid_to"] == "2026-08-08T01:00:00+00:00"
        and by_value["new"]["valid_from"] == "2026-08-08T01:00:00+00:00"
    )

    rc1.ingest(
        vault, source_id="sup-old", content="Legacy refund window", language="en_US", license_id="internal",
        metadata={"knowledge_assertions": [{
            "subject": "policy:refund", "predicate": "window_days", "value": 30,
            "valid_from": "2026-01-01T00:00:00Z", "confidence": 1.0,
        }]},
    )
    preliminary = build_projection(vault)
    old_id = next(item["id"] for item in preliminary["assertions"] if item["subject"] == "policy:refund")
    rc1.ingest(
        vault, source_id="sup-new", content="Replacement refund window", language="en_US", license_id="internal",
        metadata={"knowledge_assertions": [{
            "subject": "policy:refund", "predicate": "window_days", "value": 14,
            "valid_from": "2026-07-01T00:00:00Z", "confidence": 0.2,
            "supersedes": [old_id],
        }]},
    )
    final = build_projection(vault, at="2026-08-08T00:00:00Z")
    decision = next(item for item in final["conflicts"] if item["key"] == "policy:refund|window_days")
    winner = next(item for item in final["assertions"] if item["id"] == decision["winner_id"])
    supersession_pass = (
        winner["value"] == 14
        and decision["reason"].startswith("explicit_supersession")
        and not any(item["code"] in {"unknown_superseded_assertion", "supersession_cycle"} for item in final["integrity_issues"])
    )
    return {
        "timezone_normalization_and_half_open_boundary": boundary_pass,
        "explicit_supersession_precedes_stale_confidence": supersession_pass,
        "winner_id": decision["winner_id"],
        "decision_reason": decision["reason"],
    }


def _write_dedup_corpus(path: Path) -> None:
    rows: list[dict[str, object]] = []
    languages = list(rc1.LANGUAGES.items())
    topics = list(TOPIC_VECTORS)
    case_index = 0
    # Semantic positives use lexically disjoint aliases vs localized topic terms.
    for lang_index, (language, mapping) in enumerate(languages):
        for topic in topics:
            for alias in ALIASES[topic]:
                rows.append({
                    "id": f"positive-{case_index}",
                    "left": f"{alias} alpha marker p{case_index}",
                    "right": f"{mapping[topic]} beta marker z{case_index}",
                    "label": "duplicate",
                })
                case_index += 1
    # Hard negatives keep similar boilerplate/length but change semantic topic.
    for lang_index, (language, mapping) in enumerate(languages):
        for topic_index, topic in enumerate(topics):
            wrong = topics[(topic_index + 1) % len(topics)]
            for alias in ALIASES[topic]:
                rows.append({
                    "id": f"negative-{case_index}",
                    "left": f"{alias} common workflow marker n{case_index}",
                    "right": f"{mapping[wrong]} common workflow marker x{case_index}",
                    "label": "different",
                })
                case_index += 1
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")


def _make_png(path: Path, index: int) -> None:
    color = ((index * 37) % 255, (index * 71) % 255, (index * 113) % 255)
    Image.new("RGB", (96, 48), color).save(path)


def _make_wav(path: Path, index: int, *, duration_ms: int = 1000, sample_rate: int = 8000) -> None:
    frames = round(duration_ms * sample_rate / 1000)
    amplitude = (index % 50) + 1
    sample = struct.pack("<h", amplitude)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(sample_rate)
        stream.writeframes(sample * frames)


def _make_video(path: Path, color: str) -> None:
    process = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
            f"color=c={color}:s=64x48:r=2:d=1.2",
            "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-y", str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if process.returncode != 0:
        raise RuntimeError(f"ffmpeg fixture creation failed: {process.stderr}")


def _make_multimodal_corpus(vault: KnowledgeVault) -> dict[str, object]:
    fixtures = OUT / "multimodal-fixtures"
    ocr_dir, stt_dir, vision_dir, video_dir = [fixtures / name for name in ("ocr", "stt", "vision", "video")]
    for directory in (ocr_dir, stt_dir, vision_dir, video_dir):
        directory.mkdir(parents=True, exist_ok=True)

    language_codes = ["id", "en", "fr", "de"]
    for index in range(24):
        image = ocr_dir / f"ocr-{index:03d}.png"
        _make_png(image, index)
        text = f"OCR knowledge record {index} about catalog workflow marker ocr{index}."
        _write_json(image.with_name(f"{image.name}.ocr.json"), {
            "schema_version": "chimera.ocr.v1",
            "engine": {"name": "rc2-fixture", "version": "1"},
            "language": language_codes[index % 4],
            "text": text,
            "regions": [{
                "text": text,
                "bbox": {"x": 2, "y": 2, "width": 90, "height": 40, "unit": "pixel"},
                "confidence": 0.99,
                "page_number": 1,
            }],
        })

    for index in range(24):
        audio = stt_dir / f"stt-{index:03d}.wav"
        _make_wav(audio, index)
        text = f"Audio knowledge record {index} about account security marker stt{index}."
        _write_json(audio.with_name(f"{audio.name}.stt.json"), {
            "schema_version": "chimera.stt.v1",
            "engine": {"name": "rc2-fixture", "version": "1"},
            "language": language_codes[index % 4],
            "text": text,
            "segments": [{
                "start_ms": 0,
                "end_ms": 900,
                "text": text,
                "speaker": f"SPEAKER_{index % 2:02d}",
                "confidence": 0.98,
            }],
        })

    for index in range(24):
        image = vision_dir / f"vision-{index:03d}.png"
        _make_png(image, index + 100)
        caption = f"Vision knowledge record {index} shows a shipping workflow marker vision{index}."
        _write_json(image.with_name(f"{image.name}.vision.json"), {
            "schema_version": "chimera.vision.v1",
            "engine": {"name": "rc2-fixture", "version": "1"},
            "language": language_codes[index % 4],
            "license": {"spdx": "CC0-1.0"},
            "annotations": [{
                "task": "image_captioning",
                "caption": caption,
                "metadata": {"fixture_index": index},
            }],
        })

    base_videos: list[Path] = []
    for index, color in enumerate(("red", "green", "blue", "white")):
        base = video_dir / f"base-{index}.mp4"
        _make_video(base, color)
        base_videos.append(base)
    # Base fixtures must not themselves be collected because they have no sidecars.
    source_dir = video_dir / "sources"
    source_dir.mkdir()
    for index in range(8):
        clip = source_dir / f"clip-{index:03d}.mp4"
        shutil.copy2(base_videos[index % len(base_videos)], clip)
        text = f"Video knowledge record {index} describes a stable event marker video{index}."
        _write_json(clip.with_name(f"{clip.name}.video.json"), {
            "schema_version": "chimera.video.v1",
            "engine": {"name": "rc2-fixture", "version": "1"},
            "language": language_codes[index % 4],
            "license": {"spdx": "CC0-1.0"},
            "text": text,
            "segments": [{"start_ms": 0, "end_ms": 1000, "text": text, "speaker": "NARRATOR"}],
            "frames": [0, 600],
            "annotations": [
                {
                    "task": "action_event_description",
                    "start_ms": 0,
                    "end_ms": 1000,
                    "description": f"Stable color event {index} remains visible.",
                },
                {
                    "task": "timestamped_transcript",
                    "start_ms": 0,
                    "end_ms": 1000,
                    "text": text,
                },
            ],
        })

    before = {str(row["id"]) for row in vault.list_documents()}
    fixed_clock = lambda: "2026-08-08T00:00:00+00:00"
    ocr_report = OCRCollector(
        vault, SidecarOCREngine(), source_namespace="phase2-rc2/ocr", clock=fixed_clock
    ).collect(ocr_dir)
    stt_report = STTCollector(
        vault, SidecarSTTEngine(), source_namespace="phase2-rc2/stt", clock=fixed_clock
    ).collect(stt_dir)
    vision_report = VisionCollector(
        vault, SidecarVisionEngine(), source_namespace="phase2-rc2/vision", clock=fixed_clock
    ).collect(vision_dir)
    video_report = VideoCollector(
        vault, SidecarVideoEngine(), source_namespace="phase2-rc2/video", clock=fixed_clock
    ).collect(source_dir)
    after = {str(row["id"]) for row in vault.list_documents()}
    added_document_ids = sorted(after - before)

    # Add one deterministic derived representation per multimodal document. This
    # exercises general asset-lineage semantics in addition to video-frame lineage.
    for document_id in added_document_ids:
        vault.persist_derived_asset(
            data=json.dumps({"document_id": document_id, "preview": "rc2"}, sort_keys=True).encode(),
            suffix=".preview.json",
            kind="knowledge_preview",
            media_type="application/json",
            metadata={"acceptance": "phase2-rc2"},
            license_info={"id": "internal"},
            parent_document_id=document_id,
            recipe_fingerprint="phase2-rc2-preview-v1",
            generator_fingerprint="phase2-rc2-fixture-generator-v1",
            generator={"name": "phase2-rc2-fixture", "version": "1"},
        )

    return {
        "added_documents": len(added_document_ids),
        "added_document_ids": added_document_ids,
        "collector_reports": {
            "ocr": ocr_report.to_dict(),
            "stt": stt_report.to_dict(),
            "vision": vision_report.to_dict(),
            "video": video_report.to_dict(),
        },
    }


def main() -> int:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    # Rebuild RC1 text-scale acceptance from source, never from a cached Vault.
    base_started = time.perf_counter()
    print("RC2_STAGE rc1_rebuild:start", flush=True)
    rc1_status = rc1.main()
    print("RC2_STAGE rc1_rebuild:done", flush=True)
    base_seconds = time.perf_counter() - base_started
    if rc1_status != 0:
        raise RuntimeError("RC1 text-scale acceptance did not pass during RC2 reconstruction")
    base_report = json.loads((rc1.OUT / "phase2-verification-acceptance.json").read_text(encoding="utf-8"))
    vault = KnowledgeVault(StorageConfig(rc1.VAULT_ROOT))

    multimodal_started = time.perf_counter()
    print("RC2_STAGE multimodal:start", flush=True)
    multimodal = _make_multimodal_corpus(vault)
    print("RC2_STAGE multimodal:done", flush=True)
    multimodal_seconds = time.perf_counter() - multimodal_started

    snapshot_started = time.perf_counter()
    print("RC2_STAGE snapshot:start", flush=True)
    snapshot = build_projection(vault, at="2026-08-08T00:00:00+00:00")
    deterministic = build_projection(vault, at="2026-08-08T00:00:00+00:00")
    snapshot_seconds = time.perf_counter() - snapshot_started
    print("RC2_STAGE snapshot:done", flush=True)

    audit_started = time.perf_counter()
    print("RC2_STAGE audit:start", flush=True)
    audit = audit_library(vault, snapshot)
    audit_seconds = time.perf_counter() - audit_started
    print("RC2_STAGE audit:done", flush=True)

    # Scale adapters continue to consume the same Vault-backed snapshot.
    compiler_spec = compiler_input(snapshot, latest_only=False)
    with SQLiteVault(vault.config.database_path) as database:
        selected = load_documents(database, compiler_spec)
        profile_id, chunks = materialize_chunks(
            database,
            selected,
            ChunkingSpec(max_chars=240, overlap_chars=20, min_chars=1, algorithm="paragraph-v1"),
        )
    publisher_query = publisher_source_query(snapshot, {"minimum_quality_score": 0.0})

    model_path = OUT / "phase2-rc2-semantic-token-vectors.json"
    provider = _semantic_model(model_path)

    # Quality benchmark uses an isolated labeled corpus so relevance is exact.
    print("RC2_STAGE quality_corpus:start", flush=True)
    quality_snapshot, quality_cases = _make_quality_corpus(provider)
    print("RC2_STAGE quality_corpus:done", flush=True)
    lexical_quality = run_retrieval_benchmark(quality_snapshot, quality_cases, top_k=3)
    print("RC2_STAGE retrieval_benchmark:start", flush=True)
    semantic_quality = run_retrieval_benchmark(
        quality_snapshot,
        quality_cases,
        top_k=3,
        semantic_provider=provider,
        semantic_weight=1.0,
    )

    print("RC2_STAGE retrieval_benchmark:done", flush=True)
    metadata_hits = search(
        quality_snapshot,
        "reference example workflow",
        language="en-US",
        metadata={"topic": "refund", "quality_fixture": True},
        top_k=10,
    )
    metadata_filter_pass = bool(metadata_hits) and all(
        hit.subject.startswith("quality:en_US:refund:") for hit in metadata_hits
    ) and len(metadata_hits) == 3
    temporal_contract = _temporal_supersession_contract()
    # Scale retrieval is separately checked on the >1k-document final snapshot.
    scale_semantic_cases = []
    for language, query, expected in (
        ("id-ID", "moneyback", "pengembalian dana"),
        ("fr-FR", "parcelroute", "expedition colis"),
        ("de-DE", "loginshield", "kontosicherheit"),
        ("id-ID", "inventorymap", "katalog produk"),
    ):
        hits = search(
            snapshot,
            query,
            language=language,
            semantic_provider=provider,
            semantic_weight=1.0,
            top_k=10,
        )
        scale_semantic_cases.append({
            "language": language,
            "query": query,
            "expected": expected,
            "pass": bool(hits and expected in str(hits[0].value).casefold()),
            "top_score": hits[0].semantic_score if hits else 0.0,
        })

    # Labeled semantic dedup benchmark, plus lexical-vector baseline on same cases.
    dedup_corpus = OUT / "phase2-rc2-dedup-benchmark.jsonl"
    _write_dedup_corpus(dedup_corpus)
    semantic_profile = SemanticDedupProfile(
        name="phase2-rc2-semantic-quality",
        version="1",
        input=DedupInput(latest_only=True),
        embedding=provider.spec,
        index=IndexSpec(backend="sqlite_exact_v1"),
        candidate=CandidateSpec(top_k=5, min_vector_similarity=0.80),
        scoring=ScoringSpec(
            vector_weight=0.85,
            token_jaccard_weight=0.05,
            char_ngram_weight=0.05,
            length_ratio_weight=0.05,
        ),
        thresholds=ThresholdSpec(propose=0.75),
        benchmark=BenchmarkGate(
            minimum_precision=0.95,
            minimum_recall=0.95,
            minimum_f1=0.95,
            require_model_admission=False,
        ),
    )
    print("RC2_STAGE dedup_benchmark:start", flush=True)
    semantic_dedup_quality = run_benchmark(semantic_profile, dedup_corpus)
    lexical_profile = SemanticDedupProfile(
        name="phase2-rc2-lexical-baseline",
        version="1",
        input=DedupInput(latest_only=True),
        embedding=EmbeddingSpec(
            backend="hashing_lexical_v1",
            dimensions=256,
            min_token_length=2,
            word_ngram_max=2,
            char_ngram_min=3,
            char_ngram_max=4,
        ),
        index=IndexSpec(backend="sqlite_exact_v1"),
        candidate=CandidateSpec(top_k=5, min_vector_similarity=0.0),
        scoring=semantic_profile.scoring,
        thresholds=semantic_profile.thresholds,
        benchmark=BenchmarkGate(require_model_admission=False),
    )
    lexical_dedup_quality = run_benchmark(lexical_profile, dedup_corpus)
    print("RC2_STAGE dedup_benchmark:done", flush=True)

    # Final realistic semantic-dedup scan must include multimodal-derived documents too.
    realistic_profile = SemanticDedupProfile(
        name="phase2-rc2-realistic-semantic-scan",
        version="1",
        input=DedupInput(latest_only=True),
        embedding=provider.spec,
        index=IndexSpec(backend="sqlite_exact_v1"),
        candidate=CandidateSpec(top_k=5, min_vector_similarity=0.90),
        scoring=ScoringSpec(
            vector_weight=0.70,
            token_jaccard_weight=0.15,
            char_ngram_weight=0.10,
            length_ratio_weight=0.05,
        ),
        thresholds=ThresholdSpec(propose=0.72),
        benchmark=BenchmarkGate(require_model_admission=False),
    )
    scan_started = time.perf_counter()
    print("RC2_STAGE semantic_scan:start", flush=True)
    semantic_scan = SemanticDedupService(vault).scan(realistic_profile, rebuild_index=True)
    print("RC2_STAGE semantic_scan:done", flush=True)
    scan_seconds = time.perf_counter() - scan_started

    # Corrupt raw, derived, and annotation evidence together, then recover only
    # from trusted bytes that match the persisted immutable checksum.
    raw_asset = next(
        asset for asset in snapshot["assets"]
        if any(rep["origin"] == "raw" for rep in asset["representations"])
    )
    raw_rep = next(rep for rep in raw_asset["representations"] if rep["origin"] == "raw")
    raw_path = vault.config.root / raw_rep["path"]
    raw_trusted = raw_path.read_bytes()

    derived_asset = next(
        asset for asset in snapshot["assets"]
        if any(rep["origin"] == "derived" for rep in asset["representations"])
    )
    derived_rep = next(rep for rep in derived_asset["representations"] if rep["origin"] == "derived")
    derived_path = vault.config.root / derived_rep["path"]
    derived_trusted = derived_path.read_bytes()

    sidecar_link = next(
        link
        for document in snapshot["documents"]
        for link in document.get("asset_links", [])
        if isinstance(link.get("metadata", {}).get("annotation_path"), str)
    )
    sidecar_meta = sidecar_link["metadata"]
    sidecar_path = vault.config.root / sidecar_meta["annotation_path"]
    sidecar_trusted = sidecar_path.read_bytes()

    raw_path.write_bytes(b"CORRUPTED-RAW-RC2")
    derived_path.write_bytes(b"CORRUPTED-DERIVED-RC2")
    sidecar_path.write_bytes(b"CORRUPTED-SIDECAR-RC2")
    print("RC2_STAGE corruption_audit:start", flush=True)
    broken_audit = audit_library(vault, snapshot)
    broken_codes = {item["code"] for item in broken_audit["integrity_issues"]}
    repair_asset_representation(vault, asset_id=raw_asset["id"], origin="raw", trusted_bytes=raw_trusted)
    repair_asset_representation(vault, asset_id=derived_asset["id"], origin="derived", trusted_bytes=derived_trusted)
    repair_annotation_sidecar(
        vault,
        relative_path=sidecar_meta["annotation_path"],
        expected_checksum=sidecar_meta["annotation_checksum"],
        trusted_bytes=sidecar_trusted,
    )
    recovered_audit = audit_library(vault, snapshot)
    print("RC2_STAGE corruption_audit:done", flush=True)

    preview_lineage_count = sum(
        1 for item in snapshot["asset_lineage"]
        if item["recipe_fingerprint"] == "phase2-rc2-preview-v1"
    )
    video_frame_lineage_count = sum(
        1 for item in snapshot["asset_lineage"]
        if item.get("metadata", {}).get("derivation") == "video_frame"
    )
    raw_video_asset_count = sum(
        1 for asset in snapshot["assets"]
        if asset["kind"] == "video"
        and any(rep["origin"] == "raw" for rep in asset["representations"])
    )
    collector_reports = multimodal["collector_reports"]
    all_collectors_clean = all(
        report["failed"] == 0
        for report in collector_reports.values()
    )
    annotation_counts = audit["counts"]
    all_snapshot_ids = {item["id"] for item in snapshot["documents"]}
    gates = {
        "rc1_text_scale_reconstructed": bool(base_report.get("all_gates_passed")),
        "snapshot_deterministic": snapshot["fingerprint"] == deterministic["fingerprint"],
        "realistic_document_volume": len(snapshot["documents"]) >= 1100,
        "realistic_chunk_volume": len(chunks) >= 1100,
        "multimodal_documents_added": int(multimodal["added_documents"]) >= 80,
        "multimodal_collectors_clean": all_collectors_clean,
        "ocr_regions_present": annotation_counts["ocr_regions"] >= 24,
        "stt_segments_present": annotation_counts["transcript_segments"] >= 32,
        "vision_annotations_present": annotation_counts["vision_annotations"] >= 24,
        "video_frames_present": annotation_counts["video_frames"] >= 16,
        "temporal_annotations_present": annotation_counts["temporal_annotations"] >= 16,
        "asset_volume": annotation_counts["assets"] >= 150,
        "preview_lineage_complete": preview_lineage_count == int(multimodal["added_documents"]),
        "video_frame_lineage_complete": video_frame_lineage_count >= raw_video_asset_count * 2,
        "asset_integrity_full": audit["coverage"]["asset_representation_integrity"] == 1.0,
        "raw_asset_document_linkage_full": audit["coverage"]["raw_asset_document_linkage"] == 1.0,
        "derived_asset_lineage_full": audit["coverage"]["derived_asset_lineage"] == 1.0,
        "annotation_sidecar_integrity_full": audit["coverage"]["annotation_sidecar_integrity"] == 1.0,
        "asset_corruption_detected": (
            broken_audit["status"] == "fail"
            and any(code.startswith("asset_representation_") for code in broken_codes)
            and any(code.startswith("annotation_sidecar_") for code in broken_codes)
        ),
        "asset_corruption_recovered": recovered_audit["status"] == "pass",
        "explicit_metadata_filter": metadata_filter_pass,
        "temporal_timezone_half_open_boundary": bool(temporal_contract["timezone_normalization_and_half_open_boundary"]),
        "explicit_supersession_resolution": bool(temporal_contract["explicit_supersession_precedes_stale_confidence"]),
        "labeled_semantic_retrieval_precision": semantic_quality.precision_at_k >= 0.95,
        "labeled_semantic_retrieval_recall": semantic_quality.recall_at_k >= 0.95,
        "labeled_semantic_retrieval_mrr": semantic_quality.mrr >= 0.95,
        "labeled_semantic_retrieval_ndcg": semantic_quality.ndcg_at_k >= 0.95,
        "semantic_retrieval_beats_lexical": semantic_quality.mrr - lexical_quality.mrr >= 0.75,
        "semantic_scale_queries": all(item["pass"] for item in scale_semantic_cases),
        "semantic_dedup_quality": semantic_dedup_quality.passed,
        "semantic_dedup_precision": semantic_dedup_quality.precision >= 0.95,
        "semantic_dedup_recall": semantic_dedup_quality.recall >= 0.95,
        "semantic_dedup_beats_lexical": semantic_dedup_quality.f1 - lexical_dedup_quality.f1 >= 0.50,
        "semantic_dedup_realistic_scan": semantic_scan.document_count >= 1100 and semantic_scan.candidate_count > 0,
        "lineage_multiple_versions": audit["counts"]["lineage_versions"] > audit["counts"]["sources"],
        "exact_dedup_sources_preserved": audit["counts"]["exact_duplicate_source_observations"] >= 40,
        "near_dedup_candidates_present": audit["counts"]["near_duplicate_candidates"] > 0,
        "provenance_coverage": audit["coverage"]["assertion_provenance"] == 1.0,
        "language_coverage": audit["coverage"]["language"] == 1.0,
        "normalized_integrity": audit["coverage"]["normalized_integrity"] == 1.0,
        "compiler_snapshot_adapter": set(compiler_spec.document_ids) == all_snapshot_ids,
        "publisher_snapshot_adapter": set(publisher_query["document_ids"]) == all_snapshot_ids,
    }

    report = {
        "contract": "chimera.phase2_rc2_acceptance.v1",
        "roadmap_phase": "Phase 2 — Knowledge Library 2.0",
        "phase_status": "verification_hold",
        "baseline": "chimera-v2-1.1.0",
        "checkpoint_version": "1.2.0rc2",
        "base_rc1": {
            "all_gates_passed": base_report.get("all_gates_passed"),
            "documents": base_report.get("snapshot", {}).get("documents"),
            "assertions": base_report.get("snapshot", {}).get("assertions"),
        },
        "snapshot": {
            "fingerprint": snapshot["fingerprint"],
            "contract": snapshot["contract"],
            "documents": len(snapshot["documents"]),
            "assertions": len(snapshot["assertions"]),
            "assets": len(snapshot["assets"]),
            "asset_lineage_records": len(snapshot["asset_lineage"]),
            "conflicts": len(snapshot["conflicts"]),
        },
        "multimodal": {
            **multimodal,
            "preview_lineage_records": preview_lineage_count,
            "video_frame_lineage_records": video_frame_lineage_count,
            "raw_video_assets": raw_video_asset_count,
        },
        "chunk_materialization": {
            "profile_id": profile_id,
            "chunks": len(chunks),
            "documents_selected": len(selected),
        },
        "audit": audit,
        "temporal_conflict_contract": temporal_contract,
        "metadata_filter_case": {
            "passed": metadata_filter_pass,
            "hit_count": len(metadata_hits),
            "document_ids": [hit.document_id for hit in metadata_hits],
        },
        "retrieval_quality": {
            "lexical_baseline": lexical_quality.to_dict(),
            "model_backed_semantic": semantic_quality.to_dict(),
            "scale_cases": scale_semantic_cases,
            "scope_note": (
                "The deterministic local token-vector artifact is a labeled contract fixture. "
                "These metrics prove retrieval-quality measurement and model-backed multilingual behavior; "
                "they are not a claim that this fixture is a production embedding model."
            ),
        },
        "dedup_quality": {
            "semantic": semantic_dedup_quality.to_dict(),
            "lexical_baseline": lexical_dedup_quality.to_dict(),
            "realistic_scan": semantic_scan.to_dict(),
        },
        "corruption_recovery": {
            "broken_status": broken_audit["status"],
            "broken_codes": sorted(broken_codes),
            "recovered_status": recovered_audit["status"],
        },
        "timings_seconds": {
            "rc1_reconstruction": round(base_seconds, 4),
            "multimodal_ingestion": round(multimodal_seconds, 4),
            "final_snapshot_and_determinism": round(snapshot_seconds, 4),
            "library_audit": round(audit_seconds, 4),
            "semantic_dedup_scan": round(scan_seconds, 4),
        },
        "gates": gates,
        "all_gates_passed": all(gates.values()),
        "scope_notes": [
            "RC2 closes the realistic multimodal/asset-heavy acceptance gap and adds labeled semantic retrieval/dedup quality metrics.",
            "Unknown OCR/STT media licenses remain conservatively visible as governance/manual-review cases; they are not converted to known licenses by the acceptance fixture.",
            "Phase 2 remains on VERIFICATION HOLD until release-wide regression, wheel install, clean-room reconstruction, manifests/checksums, and final sign-off all pass from the same RC2 tree.",
        ],
    }
    _write_json(OUT / "phase2-rc2-acceptance.json", report)
    _write_json(OUT / "phase2-rc2-library-audit.json", audit)
    _write_json(OUT / "phase2-rc2-snapshot.json", snapshot)
    _write_json(OUT / "phase2-rc2-retrieval-benchmark.json", report["retrieval_quality"])
    _write_json(OUT / "phase2-rc2-dedup-benchmark.json", report["dedup_quality"])
    print(json.dumps({
        "all_gates_passed": report["all_gates_passed"],
        "documents": report["snapshot"]["documents"],
        "assets": report["snapshot"]["assets"],
        "asset_lineage_records": report["snapshot"]["asset_lineage_records"],
        "chunks": report["chunk_materialization"]["chunks"],
        "semantic_retrieval_mrr": semantic_quality.mrr,
        "lexical_retrieval_mrr": lexical_quality.mrr,
        "semantic_dedup_f1": semantic_dedup_quality.f1,
        "lexical_dedup_f1": lexical_dedup_quality.f1,
        "failed_gates": [key for key, passed in gates.items() if not passed],
    }, indent=2))
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
