from __future__ import annotations

import json
import shutil
import subprocess
import wave
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

from chimera.collector.media import OCRCollector, STTCollector, VideoCollector, VisionCollector
from chimera.compiler import DatasetFactory, DatasetRegistry, MultimodalTrainingSpec
from chimera.compiler.multimodal_training import multimodal_split_integrity
from chimera.compiler.recipes.models import GovernanceSpec, SplitSpec
from chimera.core.config import StorageConfig
from chimera.knowledge_library import build_projection
from chimera.multimodal.ocr import SidecarOCREngine
from chimera.multimodal.stt import SidecarSTTEngine
from chimera.multimodal.video import SidecarVideoEngine
from chimera.multimodal.vision import SidecarVisionEngine
from chimera.vault.repository import KnowledgeVault

FIXED_TIME = "2026-08-09T00:00:00+00:00"


def vault(root: Path) -> KnowledgeVault:
    return KnowledgeVault(StorageConfig(root / "storage"))


def png(path: Path) -> None:
    Image.new("RGB", (64, 48), "white").save(path)


def wav(path: Path) -> None:
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(8000)
        stream.writeframes(b"\x00\x00" * 8000)


def video(path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg unavailable")
    process = subprocess.run(
        [ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=64x48:r=2:d=1.2", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-y", str(path)],
        capture_output=True, text=True, timeout=30, check=False,
    )
    if process.returncode != 0:
        pytest.skip("ffmpeg encoder unavailable")


def add_ocr(v: KnowledgeVault, root: Path, name: str = "ocr.png") -> str:
    path = root / name
    png(path)
    path.with_name(path.name + ".ocr.json").write_text(json.dumps({
        "schema_version": "chimera.ocr.v1", "language": "id", "text": "teks OCR",
        "regions": [{"text": "teks OCR", "bbox": {"x": 1, "y": 2, "width": 30, "height": 10, "unit": "pixel"}, "confidence": 0.99, "page_number": 1}],
    }), encoding="utf-8")
    report = OCRCollector(v, SidecarOCREngine(), source_namespace="p3.5", clock=lambda: FIXED_TIME).collect(path)
    assert report.failed == 0
    return next(item["id"] for item in v.list_documents() if v.get_document(item["id"])["metadata"].get("derivation") == "ocr")


def add_stt(v: KnowledgeVault, root: Path, name: str = "speech.wav") -> str:
    path = root / name
    wav(path)
    path.with_name(path.name + ".stt.json").write_text(json.dumps({
        "schema_version": "chimera.stt.v1", "language": "en", "text": "hello audio",
        "segments": [
            {"start_ms": 0, "end_ms": 400, "text": "hello", "speaker": "A"},
            {"start_ms": 500, "end_ms": 900, "text": "audio", "speaker": "A"},
        ],
    }), encoding="utf-8")
    report = STTCollector(v, SidecarSTTEngine(), source_namespace="p3.5", clock=lambda: FIXED_TIME).collect(path)
    assert report.failed == 0
    return next(item["id"] for item in v.list_documents() if v.get_document(item["id"])["metadata"].get("derivation") == "stt")


def add_vision(v: KnowledgeVault, root: Path, name: str = "vision.png") -> str:
    path = root / name
    png(path)
    path.with_name(path.name + ".vision.json").write_text(json.dumps({
        "schema_version": "chimera.vision.v1", "language": "fr", "license": {"spdx": "CC-BY-4.0"},
        "annotations": [
            {"task": "image_captioning", "caption": "une scène blanche"},
            {"task": "visual_question_answering", "question": "Couleur ?", "answer": "blanche"},
        ],
    }), encoding="utf-8")
    report = VisionCollector(v, SidecarVisionEngine(), source_namespace="p3.5", clock=lambda: FIXED_TIME).collect(path)
    assert report.failed == 0
    return next(item["id"] for item in v.list_documents() if v.get_document(item["id"])["metadata"].get("derivation") == "vision_annotation")


def add_video(v: KnowledgeVault, root: Path, name: str = "clip.mp4") -> str:
    path = root / name
    video(path)
    path.with_name(path.name + ".video.json").write_text(json.dumps({
        "schema_version": "chimera.video.v1", "language": "es", "license": {"spdx": "CC0-1.0"},
        "text": "objeto quieto", "segments": [{"start_ms": 0, "end_ms": 1000, "text": "objeto quieto"}],
        "frames": [0, 600],
        "annotations": [
            {"task": "action_event_description", "start_ms": 0, "end_ms": 1000, "description": "permanece quieto"},
            {"task": "timestamped_transcript", "start_ms": 0, "end_ms": 1000, "text": "objeto quieto"},
        ],
    }), encoding="utf-8")
    report = VideoCollector(v, SidecarVideoEngine(), source_namespace="p3.5", clock=lambda: FIXED_TIME, frame_interval_ms=None).collect(path)
    assert report.failed == 0
    return next(item["id"] for item in v.list_documents() if v.get_document(item["id"])["metadata"].get("derivation") == "video_temporal_annotation")


def spec(**kwargs) -> MultimodalTrainingSpec:
    base = MultimodalTrainingSpec(
        name="p3.5-multimodal", version="2.0.0a5",
        split=SplitSpec(enabled=True, train_ratio=0.6, validation_ratio=0.2, test_ratio=0.2, seed="p3.5-test"),
        governance=GovernanceSpec(manual_review="preserve", require_commercial_allowed=False),
    )
    return replace(base, **kwargs)


def test_multimodal_factory_binds_four_modalities_and_lineage(tmp_path: Path) -> None:
    v = vault(tmp_path)
    add_ocr(v, tmp_path); add_stt(v, tmp_path); add_vision(v, tmp_path); add_video(v, tmp_path)
    snapshot = build_projection(v)
    report = DatasetFactory(v, clock=lambda: FIXED_TIME).compile_multimodal(spec(), knowledge_snapshot=snapshot)
    dataset = v.get_dataset(report.dataset_id)
    manifest = json.loads(Path(report.manifest_path).read_text())
    assert dataset is not None
    valid = [item for item in dataset["samples"] if item["valid"]]
    assert {item["metadata"]["modality"] for item in valid} == {"ocr", "stt", "vision", "video"}
    assert manifest["lineage"]["parent_knowledge_snapshot"] == snapshot["fingerprint"]
    assert manifest["split"]["integrity"]["passed"] is True
    assert DatasetRegistry(v).verify(report.dataset_id)["status"] == "pass"
    video_samples = [item for item in valid if item["metadata"]["modality"] == "video"]
    assert video_samples and any(len(item["input"]["media"]) > 1 for item in video_samples)
    assert all(item["metadata"]["media_governance"] for item in valid)


def test_snapshot_sidecar_change_fails_closed(tmp_path: Path) -> None:
    v = vault(tmp_path)
    doc_id = add_ocr(v, tmp_path)
    snapshot = build_projection(v)
    sidecar = tmp_path / "ocr.png.ocr.json"
    payload = json.loads(sidecar.read_text())
    payload["regions"][0]["bbox"]["x"] = 10
    sidecar.write_text(json.dumps(payload), encoding="utf-8")
    assert OCRCollector(v, SidecarOCREngine(), source_namespace="p3.5", clock=lambda: FIXED_TIME).collect(tmp_path / "ocr.png").failed == 0
    with pytest.raises(RuntimeError, match="annotation snapshot mismatch"):
        DatasetFactory(v, clock=lambda: FIXED_TIME).compile_multimodal(spec(document_ids=(doc_id,)), knowledge_snapshot=snapshot)


def test_shared_media_asset_cannot_cross_splits(tmp_path: Path) -> None:
    v = vault(tmp_path)
    path = tmp_path / "shared.png"
    png(path)
    path.with_name(path.name + ".ocr.json").write_text(json.dumps({"language": "id", "text": "shared OCR", "regions": [{"text": "shared OCR", "bbox": {"x": 1, "y": 1, "width": 20, "height": 10, "unit": "pixel"}}]}), encoding="utf-8")
    path.with_name(path.name + ".vision.json").write_text(json.dumps({"language": "id", "license": {"spdx": "CC0-1.0"}, "annotations": [{"task": "image_captioning", "caption": "shared vision"}]}), encoding="utf-8")
    assert OCRCollector(v, SidecarOCREngine(), source_namespace="ocr-ns", clock=lambda: FIXED_TIME).collect(path).failed == 0
    assert VisionCollector(v, SidecarVisionEngine(), source_namespace="vision-ns", clock=lambda: FIXED_TIME).collect(path).failed == 0
    snapshot = build_projection(v)
    report = DatasetFactory(v, clock=lambda: FIXED_TIME).compile_multimodal(spec(), knowledge_snapshot=snapshot)
    dataset = v.get_dataset(report.dataset_id); assert dataset is not None
    valid = [item for item in dataset["samples"] if item["valid"]]
    assert len({item["metadata"]["split"] for item in valid}) == 1
    assert len({item["metadata"]["lineage_group_id"] for item in valid}) == 1
    assert multimodal_split_integrity(valid)["asset_leaks"] == []


def test_media_governance_unknown_license_preserve_and_exclude(tmp_path: Path) -> None:
    v = vault(tmp_path)
    add_ocr(v, tmp_path)
    snapshot = build_projection(v)
    preserved = DatasetFactory(v, clock=lambda: FIXED_TIME).compile_multimodal(spec(), knowledge_snapshot=snapshot)
    dataset = v.get_dataset(preserved.dataset_id); assert dataset is not None
    assert preserved.sample_count == 1
    assert dataset["samples"][0]["metadata"]["media_governance"]["manual_review_required"] is True
    excluded_spec = spec(governance=GovernanceSpec(manual_review="exclude", require_commercial_allowed=False))
    excluded = DatasetFactory(v, clock=lambda: FIXED_TIME).compile_multimodal(excluded_spec, knowledge_snapshot=snapshot)
    excluded_dataset = v.get_dataset(excluded.dataset_id); assert excluded_dataset is not None
    assert excluded.sample_count == 0
    assert "media governance requires manual review" in excluded_dataset["samples"][0]["validation"]["errors"]


def test_commercial_media_governance_fails_closed_for_unknown(tmp_path: Path) -> None:
    v = vault(tmp_path)
    add_stt(v, tmp_path)
    snapshot = build_projection(v)
    strict = spec(governance=GovernanceSpec(manual_review="preserve", require_commercial_allowed=True))
    report = DatasetFactory(v, clock=lambda: FIXED_TIME).compile_multimodal(strict, knowledge_snapshot=snapshot)
    dataset = v.get_dataset(report.dataset_id); assert dataset is not None
    assert report.sample_count == 0
    assert "media license does not allow or prove commercial use" in dataset["samples"][0]["validation"]["errors"]


def test_registry_detects_multimodal_split_tamper(tmp_path: Path) -> None:
    v = vault(tmp_path)
    add_vision(v, tmp_path)
    snapshot = build_projection(v)
    report = DatasetFactory(v, clock=lambda: FIXED_TIME).compile_multimodal(spec(), knowledge_snapshot=snapshot)
    manifest = json.loads(Path(report.manifest_path).read_text())
    split = next(info for info in manifest["files"]["splits"].values() if info["sample_count"])
    path = v.config.root / split["path"]
    path.write_bytes(path.read_bytes() + b"tamper\n")
    assert DatasetRegistry(v).verify(report.dataset_id)["status"] == "fail"


def test_cross_root_multimodal_release_is_byte_reproducible(tmp_path: Path) -> None:
    def build(root: Path):
        v = vault(root)
        add_vision(v, root)
        snapshot = build_projection(v)
        report = DatasetFactory(v, clock=lambda: FIXED_TIME).compile_multimodal(spec(), knowledge_snapshot=snapshot)
        manifest = json.loads(Path(report.manifest_path).read_text())
        return report.dataset_id, report.fingerprint, Path(report.export_path).read_bytes(), Path(report.manifest_path).read_bytes(), {
            name: (v.config.root / info["path"]).read_bytes() for name, info in manifest["files"]["splits"].items()
        }
    assert build(tmp_path / "left") == build(tmp_path / "right")


def test_legacy_multimodal_asset_verifier_rejects_path_escape(tmp_path: Path) -> None:
    from chimera.compiler.multimodal.common import verify_asset
    v = vault(tmp_path)
    assert verify_asset(v, {"path": "../../etc/passwd", "checksum": "0" * 64, "size_bytes": 1}) == [
        "asset path escapes vault root"
    ]


def test_multimodal_training_yaml_loader_is_strict(tmp_path: Path) -> None:
    from chimera.compiler import load_multimodal_training_spec
    path = tmp_path / "multimodal.yaml"
    path.write_text(
        """
schema_version: chimera.recipe.multimodal_training.v1
name: multimodal-release
version: 2.0.0a5
modalities: [ocr, stt, vision, video]
split:
  enabled: true
  train_ratio: 0.8
  validation_ratio: 0.1
  test_ratio: 0.1
  seed: fixed
governance:
  manual_review: preserve
""".strip(), encoding="utf-8")
    loaded = load_multimodal_training_spec(path)
    assert loaded.name == "multimodal-release"
    assert loaded.modalities == ("ocr", "stt", "vision", "video")
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\nversion: 1\nunknown_field: true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported multimodal training recipe fields"):
        load_multimodal_training_spec(bad)
