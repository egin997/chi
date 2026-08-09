from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
from pathlib import Path

import pytest

from chimera.collector.media import VideoCollector
from chimera.compiler.multimodal import VideoDatasetCompiler, load_video_recipe
from chimera.core.config import StorageConfig
from chimera.multimodal.video import SidecarVideoEngine
from chimera.vault.repository import KnowledgeVault


def _vault(tmp_path: Path) -> KnowledgeVault:
    return KnowledgeVault(StorageConfig(tmp_path / "storage"))


def _video(path: Path, *, duration_seconds: float = 2.0) -> None:
    executable = shutil.which("ffmpeg")
    if executable is None:
        pytest.skip("ffmpeg is unavailable")
    process = subprocess.run(
        [
            executable,
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c=black:s=64x48:r=2:d={duration_seconds}",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-y",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if process.returncode != 0:
        pytest.skip(f"ffmpeg test encoder unavailable: {process.stderr}")


def _sidecar(video: Path) -> Path:
    sidecar = video.with_name(f"{video.name}.video.json")
    sidecar.write_text(
        json.dumps(
            {
                "schema_version": "chimera.video.v1",
                "language": "id",
                "license": {"spdx": "CC0-1.0"},
                "text": "Objek diam kemudian tetap berada di tempat.",
                "segments": [
                    {
                        "start_ms": 0,
                        "end_ms": 1900,
                        "text": "Objek diam kemudian tetap berada di tempat.",
                        "speaker": "NARRATOR",
                    }
                ],
                "frames": [0, 1000],
                "annotations": [
                    {
                        "task": "action_event_description",
                        "start_ms": 0,
                        "end_ms": 1500,
                        "description": "Objek tetap diam sepanjang interval.",
                    },
                    {
                        "task": "timestamped_transcript",
                        "start_ms": 0,
                        "end_ms": 1900,
                        "text": "Objek diam kemudian tetap berada di tempat.",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    return sidecar


def test_video_ingestion_extracts_frames_and_compiles_temporal_dataset(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    _video(video)
    _sidecar(video)
    vault = _vault(tmp_path)

    report = VideoCollector(vault, SidecarVideoEngine()).collect(video)
    assert report.created == 1
    assert report.failed == 0

    document_id = vault.list_documents()[0]["id"]
    detail = vault.get_document(document_id)
    assert detail is not None
    assert detail["assets"][0]["kind"] == "video"
    assert len(detail["video_frames"]) == 2
    assert len(detail["temporal_annotations"]) == 2
    assert len(detail["transcript_segments"]) == 1

    recipe = tmp_path / "video.yaml"
    recipe.write_text(
        """
schema_version: chimera.recipe.video.v1
name: temporal-actions
version: 1.0.0
task: action_event_description
input:
  source_kinds: [video_temporal]
license_policy:
  require_known: true
  allowed: [CC0-1.0]
validation:
  require_transcript_alignment: true
  max_frame_distance_ms: 1000
output:
  format: chimera_video_jsonl_v1
""".strip(),
        encoding="utf-8",
    )
    result = VideoDatasetCompiler(vault).compile(load_video_recipe(recipe))
    assert result.sample_count == 1
    dataset = vault.get_dataset(result.dataset_id)
    assert dataset is not None
    sample = dataset["samples"][0]
    assert sample["temporal_annotation_id"]
    assert sample["asset_id"] == detail["assets"][0]["id"]
    assert len(sample["input"]["frame_asset_ids"]) == 2
    exported = (vault.config.root / result.export_path).read_text(encoding="utf-8")
    assert "Objek tetap diam" in exported


def test_identical_video_frames_keep_distinct_lineages(tmp_path: Path) -> None:
    video = tmp_path / "still.mp4"
    _video(video)
    _sidecar(video)
    vault = _vault(tmp_path)
    assert VideoCollector(vault, SidecarVideoEngine()).collect(video).created == 1

    with sqlite3.connect(vault.config.database_path) as connection:
        frame_rows = connection.execute(
            "SELECT frame_asset_id, timestamp_ms FROM video_frames ORDER BY timestamp_ms"
        ).fetchall()
        lineage_count = connection.execute(
            "SELECT COUNT(*) FROM asset_lineage WHERE parent_asset_id IS NOT NULL"
        ).fetchone()[0]
    assert len(frame_rows) == 2
    assert frame_rows[0][0] == frame_rows[1][0]
    assert lineage_count == 2


def test_video_sidecar_rejects_annotation_outside_duration(tmp_path: Path) -> None:
    video = tmp_path / "bad.mp4"
    _video(video, duration_seconds=1.0)
    video.with_name(f"{video.name}.video.json").write_text(
        json.dumps(
            {
                "frames": [0],
                "annotations": [
                    {
                        "task": "action_event_description",
                        "start_ms": 0,
                        "end_ms": 5000,
                        "description": "Melewati durasi.",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    report = VideoCollector(_vault(tmp_path), SidecarVideoEngine()).collect(video)
    assert report.failed == 1
    assert "exceeds video duration" in report.errors[0]["error"]


def test_video_dataset_rejects_conflicting_timestamped_transcript(tmp_path: Path) -> None:
    video = tmp_path / "transcript.mp4"
    _video(video)
    sidecar = _sidecar(video)
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    payload["annotations"][1]["text"] = "Teks yang sepenuhnya berbeda."
    sidecar.write_text(json.dumps(payload), encoding="utf-8")
    vault = _vault(tmp_path)
    assert VideoCollector(vault, SidecarVideoEngine()).collect(video).created == 1

    recipe = tmp_path / "transcript.yaml"
    recipe.write_text(
        """
name: aligned-transcript
version: 1.0.0
task: timestamped_transcript
validation:
  require_transcript_alignment: true
""".strip(),
        encoding="utf-8",
    )
    result = VideoDatasetCompiler(vault).compile(load_video_recipe(recipe))
    assert result.sample_count == 0
    dataset = vault.get_dataset(result.dataset_id)
    assert dataset is not None
    assert "conflicts with overlapping segments" in dataset["samples"][0]["validation"]["errors"][0]


def test_phase5_schema_migrates_lineage_key_and_temporal_sample_link(tmp_path: Path) -> None:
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
            chunk_id TEXT REFERENCES chunks(id) ON DELETE RESTRICT,
            document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE RESTRICT,
            asset_id TEXT REFERENCES assets(id) ON DELETE RESTRICT,
            annotation_id TEXT REFERENCES vision_annotations(id) ON DELETE RESTRICT,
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
            metadata_json TEXT NOT NULL DEFAULT '{}',
            license_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(parent_chunk_id, recipe_fingerprint, generator_fingerprint)
        );
        """
    )
    connection.close()

    KnowledgeVault(StorageConfig(vault.config.root)).list_documents()
    connection = sqlite3.connect(database)
    sample_columns = {
        row[1] for row in connection.execute("PRAGMA table_info(dataset_samples)")
    }
    lineage_columns = {
        row[1] for row in connection.execute("PRAGMA table_info(asset_lineage)")
    }
    connection.close()
    assert "temporal_annotation_id" in sample_columns
    assert "lineage_key" in lineage_columns


def test_video_reingestion_preserves_old_dataset_annotation_and_activates_latest(
    tmp_path: Path,
) -> None:
    video = tmp_path / "versioned.mp4"
    _video(video)
    sidecar = _sidecar(video)
    vault = _vault(tmp_path)
    collector = VideoCollector(vault, SidecarVideoEngine())
    assert collector.collect(video).created == 1

    recipe = tmp_path / "actions.yaml"
    recipe.write_text(
        """
name: versioned-actions
version: 1.0.0
task: action_event_description
""".strip(),
        encoding="utf-8",
    )
    first = VideoDatasetCompiler(vault).compile(load_video_recipe(recipe))
    first_dataset = vault.get_dataset(first.dataset_id)
    assert first_dataset is not None
    old_annotation_id = first_dataset["samples"][0]["temporal_annotation_id"]

    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    payload["annotations"][0]["description"] = "Deskripsi observasi terbaru."
    sidecar.write_text(json.dumps(payload), encoding="utf-8")
    report = collector.collect(video)
    assert report.failed == 0
    assert report.changed_sources == 1

    # The old dataset remains inspectable and its foreign key is still valid.
    preserved = vault.get_dataset(first.dataset_id)
    assert preserved is not None
    assert preserved["samples"][0]["temporal_annotation_id"] == old_annotation_id

    with sqlite3.connect(vault.config.database_path) as connection:
        rows = connection.execute(
            "SELECT id, active FROM temporal_annotations "
            "WHERE task = 'action_event_description' ORDER BY created_at, id"
        ).fetchall()
    assert len(rows) == 2
    assert sum(active for _, active in rows) == 1
    assert next(identifier for identifier, active in rows if not active) == old_annotation_id

    second = VideoDatasetCompiler(vault).compile(load_video_recipe(recipe))
    assert second.dataset_id != first.dataset_id
    current = vault.get_dataset(second.dataset_id)
    assert current is not None
    assert current["samples"][0]["temporal_annotation_id"] != old_annotation_id
    assert current["samples"][0]["output"]["description"] == "Deskripsi observasi terbaru."


def test_ffmpeg_toolchain_identity_excludes_machine_local_paths() -> None:
    from chimera.parsers.video import ffmpeg_toolchain_identity

    left = {
        "name": "ffmpeg",
        "version": "ffmpeg version 7.1",
        "ffmpeg_path": "/usr/bin/ffmpeg",
        "ffmpeg_checksum": "a" * 64,
        "ffprobe_path": "/usr/bin/ffprobe",
        "ffprobe_checksum": "b" * 64,
    }
    right = {
        **left,
        "ffmpeg_path": "/opt/tools/ffmpeg",
        "ffprobe_path": "/opt/tools/ffprobe",
    }

    assert ffmpeg_toolchain_identity(left) == ffmpeg_toolchain_identity(right)
    assert "ffmpeg_path" not in ffmpeg_toolchain_identity(left)
    assert "ffprobe_path" not in ffmpeg_toolchain_identity(left)
