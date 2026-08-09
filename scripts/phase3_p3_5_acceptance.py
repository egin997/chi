from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import wave
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

from chimera import __version__
from chimera.collector.media import OCRCollector, STTCollector, VideoCollector, VisionCollector
from chimera.compiler import DatasetFactory, DatasetRegistry, MultimodalTrainingSpec
from chimera.compiler.recipes.models import GovernanceSpec, SplitSpec
from chimera.core.config import StorageConfig
from chimera.knowledge_library import build_projection
from chimera.multimodal.ocr import SidecarOCREngine
from chimera.multimodal.stt import SidecarSTTEngine
from chimera.multimodal.video import SidecarVideoEngine
from chimera.multimodal.vision import SidecarVisionEngine
from chimera.vault.deduplication import sha256_bytes
from chimera.vault.repository import KnowledgeVault

FIXED_TIME = "2026-08-09T00:00:00+00:00"
OCR_COUNT = 16
STT_COUNT = 16
VISION_COUNT = 16
VIDEO_COUNT = 8


def make_png(path: Path, index: int) -> None:
    Image.new("RGB", (80, 60), (index % 255, (index * 7) % 255, (index * 13) % 255)).save(path)


def make_wav(path: Path, index: int) -> None:
    sample_rate = 8000
    frames = bytearray()
    value = (index * 257) % 32767
    sample = int(value).to_bytes(2, "little", signed=True)
    for _ in range(sample_rate):
        frames.extend(sample)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1); stream.setsampwidth(2); stream.setframerate(sample_rate)
        stream.writeframes(bytes(frames))


def make_video(path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required for P3.5 acceptance")
    process = subprocess.run(
        [ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=64x48:r=2:d=1.2", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-y", str(path)],
        capture_output=True, text=True, timeout=30, check=False,
    )
    if process.returncode != 0:
        raise RuntimeError(f"ffmpeg fixture failed: {process.stderr}")


def build(root: Path, *, exercise_negative: bool = True) -> dict[str, Any]:
    source_root = root / "media"
    source_root.mkdir(parents=True, exist_ok=True)
    vault = KnowledgeVault(StorageConfig(root / "storage"))
    expected_docs: set[str] = set()
    ocr_paths: list[Path] = []

    for index in range(OCR_COUNT):
        path = source_root / f"ocr-{index:02d}.png"
        make_png(path, index + 1)
        sidecar = path.with_name(path.name + ".ocr.json")
        sidecar.write_text(json.dumps({
            "schema_version": "chimera.ocr.v1", "language": "id_ID", "text": f"teks ocr {index}",
            "regions": [{"text": f"teks ocr {index}", "bbox": {"x": 2, "y": 3, "width": 40, "height": 12, "unit": "pixel"}, "confidence": 0.95, "page_number": 1}],
        }, ensure_ascii=False), encoding="utf-8")
        before = set(item["id"] for item in vault.list_documents())
        report = OCRCollector(vault, SidecarOCREngine(), source_namespace=f"p3.5-ocr-{index:02d}", clock=lambda: FIXED_TIME).collect(path)
        if report.failed:
            raise RuntimeError(report.errors)
        after = set(item["id"] for item in vault.list_documents())
        expected_docs.update(after - before)
        ocr_paths.append(path)

    for index in range(STT_COUNT):
        path = source_root / f"stt-{index:02d}.wav"
        make_wav(path, index + 1)
        path.with_name(path.name + ".stt.json").write_text(json.dumps({
            "schema_version": "chimera.stt.v1", "language": "en_US", "text": f"hello {index} audio {index}",
            "segments": [
                {"start_ms": 0, "end_ms": 400, "text": f"hello {index}", "speaker": "A", "confidence": 0.96},
                {"start_ms": 450, "end_ms": 900, "text": f"audio {index}", "speaker": "A", "confidence": 0.94},
            ],
        }, ensure_ascii=False), encoding="utf-8")
        before = set(item["id"] for item in vault.list_documents())
        report = STTCollector(vault, SidecarSTTEngine(), source_namespace=f"p3.5-stt-{index:02d}", clock=lambda: FIXED_TIME).collect(path)
        if report.failed:
            raise RuntimeError(report.errors)
        expected_docs.update(set(item["id"] for item in vault.list_documents()) - before)

    for index in range(VISION_COUNT):
        path = source_root / f"vision-{index:02d}.png"
        make_png(path, 80 + index)
        path.with_name(path.name + ".vision.json").write_text(json.dumps({
            "schema_version": "chimera.vision.v1", "language": "fr_FR", "license": {"spdx": "CC-BY-4.0"},
            "annotations": [
                {"task": "image_captioning", "caption": f"scène visuelle {index}"},
                {"task": "visual_question_answering", "question": "Quel index ?", "answer": str(index)},
            ],
        }, ensure_ascii=False), encoding="utf-8")
        before = set(item["id"] for item in vault.list_documents())
        report = VisionCollector(vault, SidecarVisionEngine(), source_namespace=f"p3.5-vision-{index:02d}", clock=lambda: FIXED_TIME).collect(path)
        if report.failed:
            raise RuntimeError(report.errors)
        expected_docs.update(set(item["id"] for item in vault.list_documents()) - before)

    shared_video = source_root / "shared-video.mp4"
    make_video(shared_video)
    for index in range(VIDEO_COUNT):
        shared_video.with_name(shared_video.name + ".video.json").write_text(json.dumps({
            "schema_version": "chimera.video.v1", "language": "es_ES", "license": {"spdx": "CC0-1.0"},
            "text": f"objeto quieto {index}",
            "segments": [{"start_ms": 0, "end_ms": 1000, "text": f"objeto quieto {index}"}],
            "frames": [0, 600],
            "annotations": [
                {"task": "action_event_description", "start_ms": 0, "end_ms": 1000, "description": f"permanece quieto {index}"},
                {"task": "timestamped_transcript", "start_ms": 0, "end_ms": 1000, "text": f"objeto quieto {index}"},
            ],
        }, ensure_ascii=False), encoding="utf-8")
        before = set(item["id"] for item in vault.list_documents())
        report = VideoCollector(vault, SidecarVideoEngine(), source_namespace=f"p3.5-video-{index:02d}", clock=lambda: FIXED_TIME, frame_interval_ms=None).collect(shared_video)
        if report.failed:
            raise RuntimeError(report.errors)
        expected_docs.update(set(item["id"] for item in vault.list_documents()) - before)

    snapshot = build_projection(vault)
    snapshot_docs = {item["id"] for item in snapshot["documents"]}

    # Post-snapshot media must not silently enter the historical build.
    later_ids: set[str] = set()
    for index in range(4):
        path = source_root / f"later-{index}.png"
        make_png(path, 150 + index)
        path.with_name(path.name + ".vision.json").write_text(json.dumps({
            "language": "id", "license": {"spdx": "CC0-1.0"},
            "annotations": [{"task": "image_captioning", "caption": f"later {index}"}],
        }), encoding="utf-8")
        before = set(item["id"] for item in vault.list_documents())
        report = VisionCollector(vault, SidecarVisionEngine(), source_namespace=f"p3.5-later-{index}", clock=lambda: FIXED_TIME).collect(path)
        if report.failed:
            raise RuntimeError(report.errors)
        later_ids.update(set(item["id"] for item in vault.list_documents()) - before)

    spec = MultimodalTrainingSpec(
        name="p3.5-multimodal-training", version="2.0.0a5",
        split=SplitSpec(enabled=True, train_ratio=0.8, validation_ratio=0.1, test_ratio=0.1, seed="p3.5-acceptance"),
        governance=GovernanceSpec(manual_review="preserve", require_commercial_allowed=False),
        metadata={"suite": "phase3-p3.5"},
    )
    report = DatasetFactory(vault, clock=lambda: FIXED_TIME).compile_multimodal(spec, knowledge_snapshot=snapshot)
    registry = DatasetRegistry(vault)
    if registry.verify(report.dataset_id)["status"] != "pass":
        raise RuntimeError("registry verification failed")
    dataset = vault.get_dataset(report.dataset_id)
    assert dataset is not None
    manifest_path = Path(report.manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    valid = [item for item in dataset["samples"] if item["valid"]]
    modality_counts = Counter(item["metadata"]["modality"] for item in valid)
    language_counts = Counter()
    manual_review = 0
    video_frame_refs = 0
    raw_asset_ids: set[str] = set()
    derived_asset_ids: set[str] = set()
    for item in valid:
        governance = item["metadata"]["media_governance"]
        manual_review += int(bool(governance.get("manual_review_required")))
        media = item["input"]["media"]
        rows = [media] if isinstance(media, dict) else list(media)
        for asset in rows:
            if asset["origin"] == "raw": raw_asset_ids.add(asset["asset_id"])
            else:
                derived_asset_ids.add(asset["asset_id"])
                video_frame_refs += 1
        doc = next(doc for doc in snapshot["documents"] if doc["id"] == item["document_id"])
        language_counts[doc["language"]] += 1

    canonical = vault.config.root / manifest["files"]["canonical_samples"]["path"]
    export = vault.config.root / manifest["files"]["export"]["path"]
    split_hashes = {name: sha256_bytes((vault.config.root / info["path"]).read_bytes()) for name, info in sorted(manifest["files"]["splits"].items())}
    persisted_doc_ids = {item["document_id"] for item in valid}

    negative_snapshot_mismatch = False
    tamper_detected = False
    if exercise_negative:
        # Tamper a split, verify failure, then restore exactly.
        split_name, split_info = next((name, info) for name, info in manifest["files"]["splits"].items() if info["sample_count"])
        split_path = vault.config.root / split_info["path"]
        original = split_path.read_bytes()
        split_path.write_bytes(original + b"tamper\n")
        tamper_detected = registry.verify(report.dataset_id)["status"] == "fail"
        split_path.write_bytes(original)
        if registry.verify(report.dataset_id)["status"] != "pass":
            raise RuntimeError("registry failed after tamper restoration")

        # Re-observe one OCR source with the same text but changed geometry. Old snapshot must fail closed.
        target = ocr_paths[0]
        sidecar = target.with_name(target.name + ".ocr.json")
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
        payload["regions"][0]["bbox"]["x"] = 12
        sidecar.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        changed = OCRCollector(vault, SidecarOCREngine(), source_namespace="p3.5-ocr-00", clock=lambda: FIXED_TIME).collect(target)
        if changed.failed:
            raise RuntimeError(changed.errors)
        try:
            DatasetFactory(vault, clock=lambda: FIXED_TIME).compile_multimodal(spec, knowledge_snapshot=snapshot)
        except RuntimeError as exc:
            negative_snapshot_mismatch = "annotation snapshot mismatch" in str(exc)

    checks = {
        "snapshot_document_count": len(snapshot_docs) == OCR_COUNT + STT_COUNT + VISION_COUNT + VIDEO_COUNT,
        "all_snapshot_documents_selected": report.document_count == len(snapshot_docs),
        "post_snapshot_media_excluded": not persisted_doc_ids.intersection(later_ids),
        "four_modalities_present": set(modality_counts) == {"ocr", "stt", "vision", "video"},
        "expected_sample_volume": report.sample_count == OCR_COUNT + STT_COUNT * 2 + VISION_COUNT * 2 + VIDEO_COUNT * 2,
        "unknown_media_governance_preserved": manual_review == OCR_COUNT + STT_COUNT * 2,
        "raw_asset_lineage_present": len(raw_asset_ids) >= OCR_COUNT + STT_COUNT + VISION_COUNT + 1,
        "derived_video_frame_lineage_present": bool(derived_asset_ids) and video_frame_refs >= VIDEO_COUNT * 2,
        "modality_split_integrity": manifest["split"]["integrity"]["passed"],
        "asset_split_leaks_zero": manifest["split"]["integrity"]["asset_leaks"] == [],
        "annotation_split_leaks_zero": manifest["split"]["integrity"]["annotation_leaks"] == [],
        "all_splits_nonempty": all(manifest["split"]["sample_counts"].values()),
        "snapshot_lineage": manifest["lineage"]["parent_knowledge_snapshot"] == snapshot["fingerprint"],
        "annotation_binding_contract": manifest["lineage"]["annotation_binding"] == "snapshot-sidecar-checksum-and-count-v1",
        "registry_verification": registry.verify(report.dataset_id)["status"] == "pass",
        "tamper_detection": tamper_detected if exercise_negative else True,
        "old_snapshot_rejects_changed_sidecar": negative_snapshot_mismatch if exercise_negative else True,
    }
    return {
        "dataset_id": report.dataset_id,
        "dataset_fingerprint": report.fingerprint,
        "knowledge_snapshot_fingerprint": snapshot["fingerprint"],
        "vault_media_snapshot": report.source_snapshot,
        "canonical_samples_sha256": sha256_bytes(canonical.read_bytes()),
        "export_sha256": sha256_bytes(export.read_bytes()),
        "manifest_sha256": sha256_bytes(manifest_path.read_bytes()),
        "split_sha256": split_hashes,
        "documents": report.document_count,
        "post_snapshot_documents": len(later_ids),
        "generated": report.generated_count,
        "valid_samples": report.sample_count,
        "rejected_samples": report.rejected_count,
        "modality_counts": dict(sorted(modality_counts.items())),
        "language_counts": dict(sorted(language_counts.items())),
        "manual_review_samples": manual_review,
        "raw_assets_referenced": len(raw_asset_ids),
        "derived_assets_referenced": len(derived_asset_ids),
        "video_derived_frame_references": video_frame_refs,
        "split_counts": manifest["split"]["sample_counts"],
        "split_integrity": manifest["split"]["integrity"],
        "checks": checks,
        "scope_note": (
            "P3.5 proves snapshot-bound OCR/STT/vision/video training materialization, raw/derived asset and annotation lineage, "
            "media-license governance propagation, modality-aware split integrity, corruption/tamper handling, and deterministic release bytes. "
            "It does not claim model-side multimodal understanding quality."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    left = build(args.root / "left", exercise_negative=True)
    right = build(args.root / "right", exercise_negative=False)
    reproducibility = {
        "dataset_id": left["dataset_id"] == right["dataset_id"],
        "dataset_fingerprint": left["dataset_fingerprint"] == right["dataset_fingerprint"],
        "knowledge_snapshot_fingerprint": left["knowledge_snapshot_fingerprint"] == right["knowledge_snapshot_fingerprint"],
        "vault_media_snapshot": left["vault_media_snapshot"] == right["vault_media_snapshot"],
        "canonical_samples_byte_identical": left["canonical_samples_sha256"] == right["canonical_samples_sha256"],
        "export_byte_identical": left["export_sha256"] == right["export_sha256"],
        "manifest_byte_identical": left["manifest_sha256"] == right["manifest_sha256"],
        "split_exports_byte_identical": left["split_sha256"] == right["split_sha256"],
    }
    passed = all(left["checks"].values()) and all(reproducibility.values())
    result = {
        "contract": "chimera.dataset_factory_p3_5_acceptance.v1",
        "version": __version__,
        "roadmap_phase": "Phase 3 — Dataset Factory 2.0",
        "phase_status": "active",
        "milestone": "P3.5 — Multimodal training datasets",
        "milestone_status": "passed" if passed else "failed",
        "next_milestone": "P3.6 — Dataset quality/release hardening",
        "acceptance": left,
        "reproducibility": reproducibility,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"milestone_status": result["milestone_status"], "acceptance": left, "reproducibility": reproducibility}, ensure_ascii=False, sort_keys=True, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
