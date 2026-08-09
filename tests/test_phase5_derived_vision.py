from __future__ import annotations

import json
import sqlite3
import wave
from pathlib import Path

import pytest
from PIL import Image

from chimera.collector.media import VisionCollector
from chimera.compiler.multimodal import (
    TTSDatasetCompiler,
    VisionDatasetCompiler,
    load_tts_recipe,
    load_vision_recipe,
)
from chimera.core.config import StorageConfig
from chimera.multimodal.vision import SidecarVisionEngine
from chimera.vault.repository import KnowledgeVault


def _vault(tmp_path: Path) -> KnowledgeVault:
    return KnowledgeVault(StorageConfig(tmp_path / "storage"))


def _wav(path: Path, *, duration_ms: int = 250, sample_rate: int = 16000) -> None:
    frames = round(sample_rate * duration_ms / 1000)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(sample_rate)
        stream.writeframes(b"\x00\x00" * frames)


def test_vision_ingestion_and_caption_compilation(tmp_path: Path) -> None:
    image = tmp_path / "scene.png"
    Image.new("RGB", (64, 32), "white").save(image)
    sidecar = image.with_name(f"{image.name}.vision.json")
    sidecar.write_text(
        json.dumps(
            {
                "schema_version": "chimera.vision.v1",
                "language": "id",
                "license": {"spdx": "CC-BY-4.0"},
                "annotations": [
                    {"task": "image_captioning", "caption": "Seekor kucing tidur."},
                    {
                        "task": "region_description",
                        "description": "Kepala kucing",
                        "bbox": {"x": 1, "y": 2, "width": 20, "height": 15},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    vault = _vault(tmp_path)
    report = VisionCollector(vault, SidecarVisionEngine()).collect(image)
    assert report.created == 1
    document = vault.get_document(vault.list_documents()[0]["id"])
    assert document is not None
    assert len(document["vision_annotations"]) == 2
    assert document["assets"][0]["origin"] == "raw"
    assert document["assets"][0]["license"]["spdx"] == "CC-BY-4.0"

    recipe = tmp_path / "vision.yaml"
    recipe.write_text(
        """
schema_version: chimera.recipe.vision.v1
name: cat-captions
version: 1.0.0
task: image_captioning
license_policy:
  require_known: true
  allowed: [CC-BY-4.0]
output:
  format: chimera_multimodal_jsonl_v1
""".strip(),
        encoding="utf-8",
    )
    result = VisionDatasetCompiler(vault).compile(load_vision_recipe(recipe))
    assert result.sample_count == 1
    dataset = vault.get_dataset(result.dataset_id)
    assert dataset is not None
    sample = dataset["samples"][0]
    assert sample["chunk_id"] is None
    assert sample["asset_id"]
    assert sample["annotation_id"]
    exported = (vault.config.root / result.export_path).read_text(encoding="utf-8")
    assert "Seekor kucing tidur." in exported


def test_vision_bbox_outside_image_is_rejected(tmp_path: Path) -> None:
    image = tmp_path / "bad.png"
    Image.new("RGB", (10, 10), "white").save(image)
    image.with_name(f"{image.name}.vision.json").write_text(
        json.dumps(
            {
                "annotations": [
                    {
                        "task": "region_description",
                        "description": "outside",
                        "bbox": {"x": 9, "y": 9, "width": 5, "height": 5},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    report = VisionCollector(_vault(tmp_path), SidecarVisionEngine()).collect(image)
    assert report.failed == 1
    assert "exceeds image bounds" in report.errors[0]["error"]


def test_tts_sidecar_compilation_persists_derived_lineage_and_reuses_cache(
    tmp_path: Path,
) -> None:
    source = tmp_path / "knowledge.txt"
    text = "Chimera menyimpan data secara reproducible."
    source.write_text(text, encoding="utf-8")
    vault = _vault(tmp_path)
    assert vault.ingest_path(source).created == 1

    audio = tmp_path / "speech.wav"
    _wav(audio)
    manifest = tmp_path / "tts-sidecar.yaml"
    manifest.write_text(
        f"""
schema_version: chimera.tts.sidecar.v1
items:
  - text: {json.dumps(text)}
    audio: {audio.name}
    voice:
      id: test-voice
      language: id
    license:
      spdx: CC0-1.0
""".strip(),
        encoding="utf-8",
    )
    recipe = tmp_path / "tts.yaml"
    recipe.write_text(
        f"""
schema_version: chimera.recipe.tts.v1
name: indonesian-tts
version: 1.0.0
input:
  source_kinds: [filesystem]
chunking:
  max_chars: 500
  min_chars: 20
  overlap_chars: 0
generation:
  engine: sidecar
  manifest: {manifest.name}
license_policy:
  require_known: false
  allowed: [CC0-1.0, unknown]
validation:
  min_duration_ms: 100
  max_duration_ms: 1000
  allowed_channels: [1]
""".strip(),
        encoding="utf-8",
    )
    loaded = load_tts_recipe(recipe)
    first = TTSDatasetCompiler(vault).compile(loaded)
    second = TTSDatasetCompiler(vault).compile(loaded)
    assert first.dataset_id == second.dataset_id
    assert first.fingerprint == second.fingerprint
    assert first.sample_count == 1
    dataset = vault.get_dataset(first.dataset_id)
    assert dataset is not None
    sample = dataset["samples"][0]
    assert sample["asset_id"]
    document = vault.get_document(sample["document_id"])
    assert document is not None
    assert len(document["derived_assets"]) == 1
    assert document["derived_assets"][0]["origin"] == "derived"
    manifest_payload = json.loads(
        (vault.config.root / first.manifest_path).read_text(encoding="utf-8")
    )
    assert manifest_payload["cache_hits"] == 1


def test_tts_rejects_unknown_output_license_when_required(tmp_path: Path) -> None:
    source = tmp_path / "knowledge.txt"
    text = "Kalimat untuk suara."
    source.write_text(text, encoding="utf-8")
    vault = _vault(tmp_path)
    vault.ingest_path(source)
    audio = tmp_path / "speech.wav"
    _wav(audio)
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(
        f"""
items:
  - text: {json.dumps(text)}
    audio: {audio.name}
""".strip(),
        encoding="utf-8",
    )
    recipe = tmp_path / "tts.yaml"
    recipe.write_text(
        f"""
name: strict-tts
version: 1.0.0
generation:
  engine: sidecar
  manifest: {manifest.name}
license_policy:
  require_known: true
chunking:
  max_chars: 500
  min_chars: 10
  overlap_chars: 0
""".strip(),
        encoding="utf-8",
    )
    result = TTSDatasetCompiler(vault).compile(load_tts_recipe(recipe))
    assert result.sample_count == 0
    dataset = vault.get_dataset(result.dataset_id)
    assert dataset is not None
    errors = dataset["samples"][0]["validation"]["errors"]
    assert "license is unknown" in errors


def test_phase4_database_migrates_dataset_samples_for_multimodal_links(tmp_path: Path) -> None:
    vault = _vault(tmp_path)
    vault.list_documents()
    database = vault.config.database_path
    connection = sqlite3.connect(database)
    connection.executescript(
        """
        DROP TABLE dataset_samples;
        CREATE TABLE dataset_samples (
            dataset_id TEXT NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
            sample_id TEXT NOT NULL,
            chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE RESTRICT,
            document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE RESTRICT,
            task TEXT NOT NULL,
            input_json TEXT NOT NULL,
            output_json TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            fingerprint TEXT NOT NULL,
            valid INTEGER NOT NULL,
            validation_json TEXT NOT NULL,
            PRIMARY KEY(dataset_id, sample_id),
            UNIQUE(dataset_id, fingerprint)
        );
        """
    )
    connection.close()

    # Reopening the vault must rebuild the Phase 4 table without losing compatibility.
    assert KnowledgeVault(StorageConfig(vault.config.root)).list_datasets() == []
    connection = sqlite3.connect(database)
    columns = {row[1]: row for row in connection.execute("PRAGMA table_info(dataset_samples)")}
    connection.close()
    assert columns["chunk_id"][3] == 0
    assert "asset_id" in columns
    assert "annotation_id" in columns


def test_identical_derived_audio_can_keep_multiple_lineages(tmp_path: Path) -> None:
    source = tmp_path / "knowledge.txt"
    source.write_text("Kalimat pertama.\n\nKalimat kedua.", encoding="utf-8")
    vault = _vault(tmp_path)
    vault.ingest_path(source)
    audio = tmp_path / "same.wav"
    _wav(audio)
    sidecar = tmp_path / "tts.yaml"
    sidecar.write_text(
        f"""
items:
  - text: "Kalimat pertama."
    audio: {audio.name}
    license: {{spdx: CC0-1.0}}
  - text: "Kalimat kedua."
    audio: {audio.name}
    license: {{spdx: CC0-1.0}}
""".strip(),
        encoding="utf-8",
    )
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        f"""
name: multi-lineage
version: 1.0.0
chunking:
  max_chars: 20
  min_chars: 10
  overlap_chars: 0
generation:
  engine: sidecar
  manifest: {sidecar.name}
license_policy:
  allowed: [CC0-1.0, unknown]
validation:
  max_duration_ms: 1000
""".strip(),
        encoding="utf-8",
    )
    result = TTSDatasetCompiler(vault).compile(load_tts_recipe(recipe))
    assert result.sample_count == 2
    connection = sqlite3.connect(vault.config.database_path)
    asset_count = connection.execute(
        "SELECT COUNT(*) FROM asset_representations WHERE origin = 'derived'"
    ).fetchone()[0]
    lineage_count = connection.execute("SELECT COUNT(*) FROM asset_lineage").fetchone()[0]
    connection.close()
    assert asset_count == 1
    assert lineage_count == 2
    document_id = vault.list_documents()[0]["id"]
    detail = vault.get_document(document_id)
    assert detail is not None
    assert len(detail["derived_assets"]) == 2
    assert len(
        {item["metadata"]["text_checksum"] for item in detail["derived_assets"]}
    ) == 2
    assert all(
        item["representation_metadata"]["derivation"] == "tts"
        for item in detail["derived_assets"]
    )


def test_identical_vision_annotation_on_two_images_keeps_two_observations(
    tmp_path: Path,
) -> None:
    vault = _vault(tmp_path)
    for name, size in (("one.png", (20, 20)), ("two.png", (30, 20))):
        image = tmp_path / name
        Image.new("RGB", size, "white").save(image)
        image.with_name(f"{image.name}.vision.json").write_text(
            json.dumps(
                {
                    "license": {"spdx": "CC0-1.0"},
                    "annotations": [
                        {"task": "image_captioning", "caption": "Caption identik."}
                    ],
                }
            ),
            encoding="utf-8",
        )
    report = VisionCollector(vault, SidecarVisionEngine()).collect(tmp_path)
    assert report.discovered == 2
    assert report.created == 1
    assert report.duplicates == 1
    connection = sqlite3.connect(vault.config.database_path)
    count = connection.execute("SELECT COUNT(*) FROM vision_annotations").fetchone()[0]
    distinct_assets = connection.execute(
        "SELECT COUNT(DISTINCT asset_id) FROM vision_annotations"
    ).fetchone()[0]
    connection.close()
    assert count == 2
    assert distinct_assets == 2


def test_piper_adapter_generates_valid_derived_wav_without_shell(tmp_path: Path) -> None:
    source = tmp_path / "knowledge.txt"
    source.write_text("Suara dari adapter Piper.", encoding="utf-8")
    vault = _vault(tmp_path)
    vault.ingest_path(source)
    model = tmp_path / "voice.onnx"
    model.write_bytes(b"fake-model-for-contract-test")
    executable = tmp_path / "fake-piper"
    executable.write_text(
        """#!/usr/bin/env python3
import sys, wave
from pathlib import Path
if '--version' in sys.argv:
    print('fake-piper 1.0')
    raise SystemExit(0)
out = Path(sys.argv[sys.argv.index('--output_file') + 1])
text = sys.stdin.read()
if not text.strip():
    raise SystemExit(3)
with wave.open(str(out), 'wb') as stream:
    stream.setnchannels(1)
    stream.setsampwidth(2)
    stream.setframerate(16000)
    stream.writeframes(b'\\x00\\x00' * 4000)
""",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    recipe = tmp_path / "piper-recipe.yaml"
    recipe.write_text(
        f"""
name: piper-contract
version: 1.0.0
chunking:
  max_chars: 500
  min_chars: 10
  overlap_chars: 0
generation:
  engine: piper
  executable: {executable.name}
  model: {model.name}
  voice_id: fake-id
  output_license:
    spdx: CC0-1.0
license_policy:
  allowed: [CC0-1.0, unknown]
validation:
  min_duration_ms: 100
  max_duration_ms: 1000
""".strip(),
        encoding="utf-8",
    )
    result = TTSDatasetCompiler(vault).compile(load_tts_recipe(recipe))
    assert result.sample_count == 1
    manifest = json.loads(
        (vault.config.root / result.manifest_path).read_text(encoding="utf-8")
    )
    assert manifest["engine"]["name"] == "piper"
    assert manifest["engine"]["version"] == "fake-piper 1.0"


def test_multimodal_recipe_rejects_boolean_integer_fields(tmp_path: Path) -> None:
    recipe = tmp_path / "bad.yaml"
    recipe.write_text(
        """
name: bad
version: 1.0.0
generation:
  engine: sidecar
  manifest: missing.yaml
  max_samples: true
""".strip(),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="generation.max_samples must be an integer"):
        load_tts_recipe(recipe)


def test_tts_sidecar_engine_uses_one_immutable_audio_snapshot(tmp_path: Path) -> None:
    from chimera.compiler.multimodal.tts_engine import SidecarTTSEngine
    from chimera.vault.deduplication import sha256_bytes

    text = "Snapshot audio."
    audio = tmp_path / "voice.wav"
    _wav(audio, duration_ms=250)
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(
        f"items:\n  - text: {json.dumps(text)}\n    audio: {audio.name}\n",
        encoding="utf-8",
    )
    engine = SidecarTTSEngine(manifest)
    first = engine.synthesize(text)
    _wav(audio, duration_ms=500)
    second = engine.synthesize(text)
    assert sha256_bytes(first.audio) == sha256_bytes(second.audio)
    assert engine.descriptor["manifest_checksum"]


def test_phase4_dataset_sample_rows_survive_multimodal_migration(tmp_path: Path) -> None:
    from chimera.compiler import TextDatasetCompiler
    from chimera.compiler.recipes.models import ChunkingSpec, Recipe, ValidationSpec

    source = tmp_path / "knowledge.txt"
    source.write_text(
        "Chimera mempertahankan provenance dan menyimpan raw source secara immutable. " * 5,
        encoding="utf-8",
    )
    vault = _vault(tmp_path)
    vault.ingest_path(source)
    result = TextDatasetCompiler(vault).compile(
        Recipe(
            name="legacy-text",
            version="1.0.0",
            task="summarization",
            chunking=ChunkingSpec(max_chars=500, min_chars=20, overlap_chars=0),
            validation=ValidationSpec(
                min_user_chars=1,
                min_assistant_chars=1,
                max_user_chars=12000,
                max_assistant_chars=12000,
            ),
        )
    )
    before = vault.get_dataset(result.dataset_id)
    assert before is not None and before["samples"]

    connection = sqlite3.connect(vault.config.database_path)
    connection.executescript(
        """
        ALTER TABLE dataset_samples RENAME TO dataset_samples_current;
        CREATE TABLE dataset_samples (
            dataset_id TEXT NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
            sample_id TEXT NOT NULL,
            chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE RESTRICT,
            document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE RESTRICT,
            task TEXT NOT NULL,
            input_json TEXT NOT NULL,
            output_json TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            fingerprint TEXT NOT NULL,
            valid INTEGER NOT NULL,
            validation_json TEXT NOT NULL,
            PRIMARY KEY(dataset_id, sample_id),
            UNIQUE(dataset_id, fingerprint)
        );
        INSERT INTO dataset_samples(
            dataset_id, sample_id, chunk_id, document_id, task, input_json,
            output_json, metadata_json, fingerprint, valid, validation_json
        )
        SELECT dataset_id, sample_id, chunk_id, document_id, task, input_json,
               output_json, metadata_json, fingerprint, valid, validation_json
        FROM dataset_samples_current;
        DROP TABLE dataset_samples_current;
        """
    )
    connection.close()

    after = KnowledgeVault(StorageConfig(vault.config.root)).get_dataset(result.dataset_id)
    assert after is not None
    assert len(after["samples"]) == len(before["samples"])
    assert after["samples"][0]["asset_id"] is None
    assert after["samples"][0]["annotation_id"] is None


def test_identical_bytes_can_have_raw_and_derived_representations(tmp_path: Path) -> None:
    from chimera.collector.media import STTCollector
    from chimera.multimodal.stt import SidecarSTTEngine
    from chimera.vault.deduplication import sha256_bytes

    text = "Audio yang sama dapat memiliki dua peran."
    audio = tmp_path / "shared.wav"
    _wav(audio, duration_ms=250)
    audio.with_name(f"{audio.name}.stt.json").write_text(
        json.dumps(
            {
                "schema_version": "chimera.stt.v1",
                "language": "id",
                "text": text,
                "segments": [
                    {
                        "start_ms": 0,
                        "end_ms": 250,
                        "text": text,
                        "speaker": "SPEAKER_00",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    vault = _vault(tmp_path)
    assert STTCollector(vault, SidecarSTTEngine()).collect(audio).created == 1

    source = tmp_path / "knowledge.txt"
    source.write_text(text, encoding="utf-8")
    vault.ingest_path(source)

    tts_manifest = tmp_path / "tts-sidecar.yaml"
    tts_manifest.write_text(
        f"""
schema_version: chimera.tts.sidecar.v1
items:
  - text: {json.dumps(text)}
    audio: {audio.name}
    license:
      spdx: CC0-1.0
""".strip(),
        encoding="utf-8",
    )
    recipe = tmp_path / "tts-recipe.yaml"
    recipe.write_text(
        f"""
schema_version: chimera.recipe.tts.v1
name: raw-derived-collision
version: 1.0.0
input:
  source_kinds: [filesystem]
chunking:
  max_chars: 500
  min_chars: 10
  overlap_chars: 0
generation:
  engine: sidecar
  manifest: {tts_manifest.name}
license_policy:
  allowed: [CC0-1.0, unknown]
validation:
  min_duration_ms: 100
  max_duration_ms: 1000
""".strip(),
        encoding="utf-8",
    )

    result = TTSDatasetCompiler(vault).compile(load_tts_recipe(recipe))
    assert result.sample_count == 1

    checksum = sha256_bytes(audio.read_bytes())
    with sqlite3.connect(vault.config.database_path) as connection:
        connection.row_factory = sqlite3.Row
        asset = connection.execute(
            "SELECT * FROM assets WHERE checksum = ?", (checksum,)
        ).fetchone()
        assert asset is not None
        representations = connection.execute(
            "SELECT origin, path FROM asset_representations WHERE asset_id = ? ORDER BY origin",
            (asset["id"],),
        ).fetchall()
        assert [row["origin"] for row in representations] == ["derived", "raw"]
        assert representations[0]["path"].startswith("derived/")
        assert representations[1]["path"].startswith("assets/")

    stt_document = next(
        item for item in vault.list_documents()
        if vault.get_document(item["id"])["metadata"].get("derivation") == "stt"
    )
    stt_detail = vault.get_document(stt_document["id"])
    assert stt_detail is not None
    assert stt_detail["assets"][0]["origin"] == "raw"
    assert stt_detail["assets"][0]["path"].startswith("assets/")

    dataset = vault.get_dataset(result.dataset_id)
    assert dataset is not None
    tts_document = vault.get_document(dataset["samples"][0]["document_id"])
    assert tts_document is not None
    assert tts_document["derived_assets"][0]["origin"] == "derived"
    assert tts_document["derived_assets"][0]["path"].startswith("derived/")


def test_phase5_lineage_table_adds_per_derivation_metadata_column(tmp_path: Path) -> None:
    vault = _vault(tmp_path)
    vault.list_documents()
    connection = sqlite3.connect(vault.config.database_path)
    connection.executescript(
        """
        DROP TABLE asset_lineage;
        CREATE TABLE asset_lineage (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
            parent_document_id TEXT REFERENCES documents(id) ON DELETE RESTRICT,
            parent_asset_id TEXT REFERENCES assets(id) ON DELETE RESTRICT,
            parent_chunk_id TEXT REFERENCES chunks(id) ON DELETE RESTRICT,
            recipe_fingerprint TEXT NOT NULL,
            generator_fingerprint TEXT NOT NULL,
            generator_json TEXT NOT NULL,
            license_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(parent_chunk_id, recipe_fingerprint, generator_fingerprint)
        );
        """
    )
    connection.close()

    KnowledgeVault(StorageConfig(vault.config.root)).list_documents()
    connection = sqlite3.connect(vault.config.database_path)
    columns = {
        row[1] for row in connection.execute("PRAGMA table_info(asset_lineage)")
    }
    connection.close()
    assert "metadata_json" in columns


def test_vision_reingestion_marks_previous_observation_inactive(tmp_path: Path) -> None:
    image = tmp_path / "versioned.png"
    Image.new("RGB", (32, 32), "white").save(image)
    sidecar = image.with_name(f"{image.name}.vision.json")
    sidecar.write_text(
        json.dumps(
            {
                "license": {"spdx": "CC0-1.0"},
                "annotations": [
                    {"task": "image_captioning", "caption": "Gambar putih."}
                ],
            }
        ),
        encoding="utf-8",
    )
    vault = _vault(tmp_path)
    collector = VisionCollector(vault, SidecarVisionEngine())
    assert collector.collect(image).created == 1

    recipe = tmp_path / "vision-versioned.yaml"
    recipe.write_text(
        """
name: versioned-captions
version: 1.0.0
task: image_captioning
""".strip(),
        encoding="utf-8",
    )
    first = VisionDatasetCompiler(vault).compile(load_vision_recipe(recipe))
    old_annotation_id = vault.get_dataset(first.dataset_id)["samples"][0]["annotation_id"]

    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    payload["license"] = {"spdx": "CC-BY-4.0"}
    sidecar.write_text(json.dumps(payload), encoding="utf-8")
    report = collector.collect(image)
    assert report.failed == 0
    assert report.changed_sources == 1

    with sqlite3.connect(vault.config.database_path) as connection:
        rows = connection.execute(
            "SELECT id, active FROM vision_annotations ORDER BY created_at, id"
        ).fetchall()
    assert len(rows) == 2
    assert sum(active for _, active in rows) == 1
    assert next(identifier for identifier, active in rows if not active) == old_annotation_id

    second = VisionDatasetCompiler(vault).compile(load_vision_recipe(recipe))
    dataset = vault.get_dataset(second.dataset_id)
    assert dataset is not None
    assert len(dataset["samples"]) == 1
    assert dataset["samples"][0]["annotation_id"] != old_annotation_id
    assert dataset["samples"][0]["metadata"]["license"]["spdx"] == "CC-BY-4.0"
