from __future__ import annotations

import json
import sqlite3
import sys
import types
import wave
from pathlib import Path

import pytest
from PIL import Image

from chimera.collector.media import OCRCollector, STTCollector
from chimera.core.config import StorageConfig
from chimera.multimodal.ocr import SidecarOCREngine, TesseractOCREngine
from chimera.multimodal.sidecar import load_ocr_sidecar, load_stt_sidecar
from chimera.multimodal.stt import FasterWhisperSTTEngine, SidecarSTTEngine
from chimera.vault.repository import KnowledgeVault


def make_png(path: Path, *, width: int = 120, height: int = 60) -> None:
    Image.new("RGB", (width, height), "white").save(path)


def make_wav(path: Path, *, duration_ms: int = 1000, sample_rate: int = 8000) -> None:
    frame_count = round(duration_ms * sample_rate / 1000)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(sample_rate)
        stream.writeframes(b"\x00\x00" * frame_count)


def write_ocr_sidecar(path: Path, *, x: int = 5, text: str = "Halo dunia") -> Path:
    sidecar = path.with_name(f"{path.name}.ocr.json")
    sidecar.write_text(
        json.dumps(
            {
                "schema_version": "chimera.ocr.v1",
                "engine": {"name": "fixture", "version": "1"},
                "language": "id",
                "text": text,
                "regions": [
                    {
                        "text": text,
                        "bbox": {
                            "x": x,
                            "y": 8,
                            "width": 80,
                            "height": 20,
                            "unit": "pixel",
                        },
                        "confidence": 0.97,
                        "page_number": 1,
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return sidecar


def write_stt_sidecar(path: Path, *, text: str = "Halo dari audio") -> Path:
    sidecar = path.with_name(f"{path.name}.stt.json")
    sidecar.write_text(
        json.dumps(
            {
                "schema_version": "chimera.stt.v1",
                "engine": {"name": "fixture", "version": "1"},
                "language": "id",
                "text": text,
                "segments": [
                    {
                        "start_ms": 0,
                        "end_ms": 400,
                        "text": "Halo",
                        "speaker": "SPEAKER_00",
                        "confidence": 0.94,
                    },
                    {
                        "start_ms": 450,
                        "end_ms": 900,
                        "text": "dari audio",
                        "speaker": "SPEAKER_00",
                        "confidence": 0.92,
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return sidecar


def test_ocr_sidecar_ingests_document_asset_and_exact_regions(tmp_path: Path) -> None:
    image = tmp_path / "scan.png"
    make_png(image)
    write_ocr_sidecar(image)
    vault = KnowledgeVault(StorageConfig(tmp_path / "storage"))

    first = OCRCollector(vault, SidecarOCREngine()).collect(image)
    second = OCRCollector(vault, SidecarOCREngine()).collect(image)

    assert first.to_dict() == {
        "discovered": 1,
        "created": 1,
        "duplicates": 0,
        "changed_sources": 0,
        "failed": 0,
        "errors": [],
    }
    assert second.duplicates == 1
    assert second.changed_sources == 0
    document_id = vault.list_documents()[0]["id"]
    detail = vault.get_document(document_id)
    assert detail is not None
    assert detail["content"] == "Halo dunia"
    assert detail["metadata"]["derivation"] == "ocr"
    assert len(detail["assets"]) == 1
    assert detail["assets"][0]["kind"] == "image"
    assert detail["assets"][0]["media_type"] == "image/png"
    assert detail["ocr_regions"][0]["bbox"] == {
        "height": 20.0,
        "unit": "pixel",
        "width": 80.0,
        "x": 5.0,
        "y": 8.0,
    }
    assert detail["ocr_regions"][0]["confidence"] == pytest.approx(0.97)
    assert detail["transcript_segments"] == []
    raw_path = tmp_path / "storage" / detail["raw_path"]
    assert raw_path.read_bytes() == image.read_bytes()
    assert detail["raw_path"].startswith("assets/")
    assert not any((tmp_path / "storage" / "raw").rglob("*.png"))


def test_changed_ocr_geometry_is_preserved_as_new_observation(tmp_path: Path) -> None:
    image = tmp_path / "scan.png"
    make_png(image)
    write_ocr_sidecar(image, x=5)
    vault = KnowledgeVault(StorageConfig(tmp_path / "storage"))
    collector = OCRCollector(vault, SidecarOCREngine())
    collector.collect(image)

    write_ocr_sidecar(image, x=15)
    changed = collector.collect(image)

    assert changed.duplicates == 1
    assert changed.changed_sources == 1
    document_id = vault.list_documents()[0]["id"]
    detail = vault.get_document(document_id)
    assert detail is not None
    assert detail["ocr_regions"][0]["bbox"]["x"] == 15.0
    with sqlite3.connect(vault.config.database_path) as connection:
        count = connection.execute("SELECT COUNT(*) FROM source_observations").fetchone()[0]
    assert count == 2


def test_ocr_rejects_bounding_box_outside_image(tmp_path: Path) -> None:
    image = tmp_path / "scan.png"
    make_png(image, width=100, height=50)
    sidecar = write_ocr_sidecar(image)
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    payload["regions"][0]["bbox"]["x"] = 90
    payload["regions"][0]["bbox"]["width"] = 20
    sidecar.write_text(json.dumps(payload), encoding="utf-8")

    report = OCRCollector(
        KnowledgeVault(StorageConfig(tmp_path / "storage")), SidecarOCREngine()
    ).collect(image)

    assert report.failed == 1
    assert "exceeds image" in report.errors[0]["error"]


def test_stt_sidecar_ingests_timestamped_segments_and_audio_metadata(tmp_path: Path) -> None:
    audio = tmp_path / "speech.wav"
    make_wav(audio)
    write_stt_sidecar(audio)
    vault = KnowledgeVault(StorageConfig(tmp_path / "storage"))

    report = STTCollector(vault, SidecarSTTEngine()).collect(audio)

    assert report.created == 1
    detail = vault.get_document(vault.list_documents()[0]["id"])
    assert detail is not None
    assert detail["content"] == "Halo dari audio"
    assert detail["metadata"]["derivation"] == "stt"
    assert detail["assets"][0]["metadata"]["duration_ms"] == 1000
    assert detail["assets"][0]["metadata"]["sample_rate_hz"] == 8000
    assert [item["speaker"] for item in detail["transcript_segments"]] == [
        "SPEAKER_00",
        "SPEAKER_00",
    ]
    assert [(item["start_ms"], item["end_ms"]) for item in detail["transcript_segments"]] == [
        (0, 400),
        (450, 900),
    ]
    assert detail["ocr_regions"] == []


def test_stt_rejects_segment_beyond_known_duration(tmp_path: Path) -> None:
    audio = tmp_path / "speech.wav"
    make_wav(audio, duration_ms=500)
    sidecar = write_stt_sidecar(audio)
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    payload["segments"][1]["end_ms"] = 900
    sidecar.write_text(json.dumps(payload), encoding="utf-8")

    report = STTCollector(
        KnowledgeVault(StorageConfig(tmp_path / "storage")), SidecarSTTEngine()
    ).collect(audio)

    assert report.failed == 1
    assert "exceeds audio duration" in report.errors[0]["error"]


def test_identical_transcript_can_link_multiple_distinct_audio_assets(tmp_path: Path) -> None:
    first_audio = tmp_path / "a.wav"
    second_audio = tmp_path / "b.wav"
    make_wav(first_audio, duration_ms=1000, sample_rate=8000)
    make_wav(second_audio, duration_ms=1200, sample_rate=16000)
    write_stt_sidecar(first_audio)
    write_stt_sidecar(second_audio)
    vault = KnowledgeVault(StorageConfig(tmp_path / "storage"))

    report = STTCollector(vault, SidecarSTTEngine()).collect(tmp_path)

    assert report.created == 1
    assert report.duplicates == 1
    detail = vault.get_document(vault.list_documents()[0]["id"])
    assert detail is not None
    assert len(detail["assets"]) == 2
    assert len(detail["sources"]) == 2
    assert len(detail["transcript_segments"]) == 4


def test_sidecar_parsers_can_reconstruct_top_level_text(tmp_path: Path) -> None:
    ocr_path = tmp_path / "ocr.json"
    ocr_path.write_text(
        json.dumps(
            {
                "regions": [
                    {
                        "text": "baris satu",
                        "bbox": {"x": 0, "y": 0, "width": 0.5, "height": 0.2, "unit": "normalized"},
                    },
                    {
                        "text": "baris dua",
                        "bbox": {"x": 0, "y": 0.2, "width": 0.5, "height": 0.2, "unit": "normalized"},
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    stt_path = tmp_path / "stt.json"
    stt_path.write_text(
        json.dumps(
            {
                "segments": [
                    {"start_ms": 0, "end_ms": 100, "text": "satu"},
                    {"start_ms": 100, "end_ms": 200, "text": "dua"},
                ]
            }
        ),
        encoding="utf-8",
    )

    assert load_ocr_sidecar(ocr_path).text == "baris satu\nbaris dua"
    assert load_stt_sidecar(stt_path).text == "satu dua"


def test_tesseract_tsv_is_grouped_into_line_regions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    image = tmp_path / "scan.png"
    make_png(image)
    tsv = (
        "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
        "5\t1\t1\t1\t1\t1\t5\t8\t20\t10\t90\tHalo\n"
        "5\t1\t1\t1\t1\t2\t30\t8\t30\t10\t80\tdunia\n"
    )

    class Process:
        def __init__(self, stdout: str, returncode: int = 0) -> None:
            self.stdout = stdout
            self.stderr = ""
            self.returncode = returncode

    monkeypatch.setattr("chimera.multimodal.ocr.shutil.which", lambda _: "/usr/bin/tesseract")
    calls = iter([Process(tsv), Process("tesseract 5.3.0\n")])
    monkeypatch.setattr("chimera.multimodal.ocr.subprocess.run", lambda *args, **kwargs: next(calls))

    result = TesseractOCREngine(language="ind").run(image, image_width=120, image_height=60)

    assert result.text == "Halo dunia"
    assert result.regions[0].bbox["width"] == 55.0
    assert result.regions[0].confidence == pytest.approx(0.85)
    assert result.engine["version"] == "tesseract 5.3.0"


def test_faster_whisper_adapter_preserves_word_timestamps(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    audio = tmp_path / "speech.wav"
    make_wav(audio)

    class Word:
        start = 0.0
        end = 0.3
        word = " Halo"
        probability = 0.91

    class Segment:
        start = 0.0
        end = 0.4
        text = " Halo"
        words = [Word()]
        avg_logprob = -0.2
        no_speech_prob = 0.01

    class Info:
        language = "id"
        language_probability = 0.99

    class Model:
        def __init__(self, *args, **kwargs) -> None:
            self.args = args
            self.kwargs = kwargs

        def transcribe(self, *args, **kwargs):
            return iter([Segment()]), Info()

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=Model))

    result = FasterWhisperSTTEngine(model="tiny").run(audio, duration_ms=1000)

    assert result.text == "Halo"
    assert result.language == "id"
    assert result.segments[0].metadata["words"][0]["probability"] == pytest.approx(0.91)
    assert result.segments[0].start_ms == 0
    assert result.segments[0].end_ms == 400


def test_phase3_database_migrates_multimodal_tables(tmp_path: Path) -> None:
    database_path = tmp_path / "vault.db"
    with sqlite3.connect(database_path) as connection:
        connection.execute("CREATE TABLE legacy_marker (id INTEGER PRIMARY KEY)")

    vault = KnowledgeVault(StorageConfig(tmp_path))
    vault.list_documents()

    with sqlite3.connect(database_path) as connection:
        tables = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    assert {"assets", "document_assets", "ocr_regions", "transcript_segments", "source_observations"} <= tables

@pytest.mark.parametrize("kind", ["ocr", "stt"])
def test_structured_annotations_cannot_contradict_document_text(
    tmp_path: Path, kind: str
) -> None:
    path = tmp_path / f"{kind}.json"
    if kind == "ocr":
        payload = {
            "text": "Teks yang berbeda",
            "regions": [
                {
                    "text": "Isi region",
                    "bbox": {"x": 0, "y": 0, "width": 1, "height": 1, "unit": "normalized"},
                }
            ],
        }
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError, match="conflicts"):
            load_ocr_sidecar(path)
    else:
        payload = {
            "text": "Teks yang berbeda",
            "segments": [{"start_ms": 0, "end_ms": 100, "text": "Isi segment"}],
        }
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError, match="conflicts"):
            load_stt_sidecar(path)

@pytest.mark.parametrize("kind", ["ocr", "stt"])
def test_multimodal_sidecars_require_structured_annotations(tmp_path: Path, kind: str) -> None:
    path = tmp_path / f"empty-{kind}.json"
    path.write_text(json.dumps({"text": "plain text only"}), encoding="utf-8")
    with pytest.raises(ValueError, match="at least one"):
        if kind == "ocr":
            load_ocr_sidecar(path)
        else:
            load_stt_sidecar(path)


def test_ocr_document_can_feed_existing_text_compiler_by_source_kind(tmp_path: Path) -> None:
    from chimera.compiler import TextDatasetCompiler
    from chimera.compiler.recipes.models import (
        ChunkingSpec,
        GenerationSpec,
        InputSpec,
        OutputSpec,
        Recipe,
        ValidationSpec,
    )

    image = tmp_path / "science.png"
    make_png(image, width=800, height=300)
    content = (
        "Fotosintesis adalah proses tumbuhan mengubah energi cahaya menjadi energi kimia. "
        "Klorofil menyerap cahaya, air diserap melalui akar, dan karbon dioksida masuk melalui stomata. "
        "Proses ini menghasilkan glukosa serta melepaskan oksigen ke lingkungan."
    )
    sidecar = image.with_name(f"{image.name}.ocr.json")
    sidecar.write_text(
        json.dumps(
            {
                "language": "id",
                "text": content,
                "regions": [
                    {
                        "text": content,
                        "bbox": {"x": 10, "y": 10, "width": 780, "height": 200, "unit": "pixel"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    vault = KnowledgeVault(StorageConfig(tmp_path / "storage"))
    OCRCollector(vault, SidecarOCREngine()).collect(image)
    recipe = Recipe(
        name="ocr-summary",
        version="1.0.0",
        task="summarization",
        input=InputSpec(source_kinds=("image_ocr",)),
        chunking=ChunkingSpec(max_chars=500, overlap_chars=0, min_chars=80),
        generation=GenerationSpec(),
        validation=ValidationSpec(min_assistant_chars=20, max_assistant_chars=500),
        output=OutputSpec(format="generic_messages"),
    )

    report = TextDatasetCompiler(vault).compile(recipe)

    assert report.document_count == 1
    assert report.sample_count == 1
