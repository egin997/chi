from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Iterable

from chimera.evaluation_vault.guard import assert_training_samples_allowed

VAULT_SCHEMA_VERSION = 10

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS vault_metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sources (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    locator TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    collected_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    media_type TEXT NOT NULL,
    language TEXT,
    metadata_json TEXT NOT NULL,
    license_json TEXT NOT NULL,
    raw_checksum TEXT NOT NULL,
    normalized_checksum TEXT NOT NULL UNIQUE,
    raw_path TEXT NOT NULL,
    normalized_path TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS assets (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    media_type TEXT NOT NULL,
    path TEXT NOT NULL,
    checksum TEXT NOT NULL UNIQUE,
    size_bytes INTEGER NOT NULL,
    origin TEXT NOT NULL DEFAULT 'raw' CHECK(origin IN ('raw', 'derived')),
    license_json TEXT NOT NULL DEFAULT '{}',
    metadata_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS asset_representations (
    asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    origin TEXT NOT NULL CHECK(origin IN ('raw', 'derived')),
    media_type TEXT NOT NULL,
    path TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    license_json TEXT NOT NULL DEFAULT '{}',
    metadata_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY(asset_id, origin)
);

CREATE TABLE IF NOT EXISTS document_assets (
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE RESTRICT,
    source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    observed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (document_id, asset_id, source_id, role)
);

CREATE TABLE IF NOT EXISTS ocr_regions (
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE RESTRICT,
    source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    region_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL,
    text TEXT NOT NULL,
    bbox_json TEXT NOT NULL,
    confidence REAL,
    language TEXT,
    page_number INTEGER,
    metadata_json TEXT NOT NULL,
    PRIMARY KEY (document_id, asset_id, source_id, region_id),
    UNIQUE(document_id, asset_id, source_id, ordinal)
);

CREATE TABLE IF NOT EXISTS transcript_segments (
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE RESTRICT,
    source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    segment_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL,
    start_ms INTEGER NOT NULL,
    end_ms INTEGER NOT NULL,
    text TEXT NOT NULL,
    speaker TEXT,
    confidence REAL,
    language TEXT,
    metadata_json TEXT NOT NULL,
    PRIMARY KEY (document_id, asset_id, source_id, segment_id),
    UNIQUE(document_id, asset_id, source_id, ordinal)
);

CREATE TABLE IF NOT EXISTS source_observations (
    source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    observation_fingerprint TEXT NOT NULL,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    raw_checksum TEXT NOT NULL,
    normalized_checksum TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    first_observed_at TEXT NOT NULL,
    last_observed_at TEXT NOT NULL,
    observation_count INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (source_id, observation_fingerprint)
);

CREATE INDEX IF NOT EXISTS idx_document_assets_document ON document_assets(document_id, role);
CREATE INDEX IF NOT EXISTS idx_ocr_regions_document ON ocr_regions(document_id, asset_id, ordinal);
CREATE INDEX IF NOT EXISTS idx_transcript_segments_document ON transcript_segments(document_id, asset_id, ordinal);
CREATE INDEX IF NOT EXISTS idx_source_observations_source ON source_observations(source_id, last_observed_at);

CREATE TABLE IF NOT EXISTS vision_annotations (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE RESTRICT,
    source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    task TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    language TEXT,
    license_json TEXT NOT NULL DEFAULT '{}',
    metadata_json TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(document_id, asset_id, source_id, fingerprint)
);

CREATE TABLE IF NOT EXISTS video_frames (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    video_asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE RESTRICT,
    frame_asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE RESTRICT,
    source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    timestamp_ms INTEGER NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    extraction_fingerprint TEXT NOT NULL,
    generator_json TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(document_id, video_asset_id, source_id, extraction_fingerprint)
);

CREATE TABLE IF NOT EXISTS temporal_annotations (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    video_asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE RESTRICT,
    source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    task TEXT NOT NULL,
    start_ms INTEGER NOT NULL,
    end_ms INTEGER NOT NULL,
    payload_json TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    language TEXT,
    license_json TEXT NOT NULL DEFAULT '{}',
    metadata_json TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(document_id, video_asset_id, source_id, fingerprint)
);

CREATE TABLE IF NOT EXISTS temporal_annotation_frames (
    annotation_id TEXT NOT NULL REFERENCES temporal_annotations(id) ON DELETE CASCADE,
    frame_id TEXT NOT NULL REFERENCES video_frames(id) ON DELETE CASCADE,
    distance_ms INTEGER NOT NULL,
    role TEXT NOT NULL,
    PRIMARY KEY(annotation_id, frame_id)
);

CREATE INDEX IF NOT EXISTS idx_video_frames_video_time
    ON video_frames(video_asset_id, timestamp_ms);
CREATE INDEX IF NOT EXISTS idx_temporal_annotations_task
    ON temporal_annotations(task, document_id, start_ms);

CREATE TABLE IF NOT EXISTS asset_lineage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    lineage_key TEXT NOT NULL UNIQUE,
    asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    parent_document_id TEXT REFERENCES documents(id) ON DELETE RESTRICT,
    parent_asset_id TEXT REFERENCES assets(id) ON DELETE RESTRICT,
    parent_chunk_id TEXT REFERENCES chunks(id) ON DELETE RESTRICT,
    recipe_fingerprint TEXT NOT NULL,
    generator_fingerprint TEXT NOT NULL,
    generator_json TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    license_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_vision_annotations_task ON vision_annotations(task, document_id);
CREATE INDEX IF NOT EXISTS idx_asset_lineage_parent_document ON asset_lineage(parent_document_id);

CREATE TABLE IF NOT EXISTS document_sources (
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    provenance_json TEXT NOT NULL,
    license_json TEXT NOT NULL DEFAULT '{}',
    observed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (document_id, source_id)
);

CREATE TABLE IF NOT EXISTS source_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    raw_checksum TEXT NOT NULL,
    normalized_checksum TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    first_observed_at TEXT NOT NULL,
    last_observed_at TEXT NOT NULL,
    observation_count INTEGER NOT NULL DEFAULT 1,
    UNIQUE(source_id, raw_checksum, normalized_checksum)
);

CREATE TABLE IF NOT EXISTS source_state (
    source_id TEXT PRIMARY KEY REFERENCES sources(id) ON DELETE CASCADE,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    raw_checksum TEXT NOT NULL,
    normalized_checksum TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    observed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS crawl_runs (
    id TEXT PRIMARY KEY,
    mode TEXT NOT NULL,
    seed_url TEXT NOT NULL,
    options_json TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS crawl_queue (
    run_id TEXT NOT NULL REFERENCES crawl_runs(id) ON DELETE CASCADE,
    url TEXT NOT NULL,
    depth INTEGER NOT NULL,
    discovered_from TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    attempts INTEGER NOT NULL DEFAULT 0,
    http_status INTEGER,
    document_id TEXT,
    last_error TEXT,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (run_id, url)
);

CREATE INDEX IF NOT EXISTS idx_documents_raw_checksum ON documents(raw_checksum);
CREATE INDEX IF NOT EXISTS idx_sources_locator ON sources(locator);
CREATE INDEX IF NOT EXISTS idx_source_versions_source ON source_versions(source_id, last_observed_at);
CREATE INDEX IF NOT EXISTS idx_crawl_queue_status ON crawl_queue(run_id, status, depth);

CREATE TABLE IF NOT EXISTS chunk_profiles (
    id TEXT PRIMARY KEY,
    config_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    profile_id TEXT NOT NULL REFERENCES chunk_profiles(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    content TEXT NOT NULL,
    start_char INTEGER NOT NULL,
    end_char INTEGER NOT NULL,
    checksum TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(document_id, profile_id, ordinal)
);

CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    task TEXT NOT NULL,
    version TEXT NOT NULL,
    recipe_json TEXT NOT NULL,
    recipe_fingerprint TEXT NOT NULL,
    source_snapshot TEXT NOT NULL,
    output_format TEXT NOT NULL,
    status TEXT NOT NULL,
    generated_count INTEGER NOT NULL,
    sample_count INTEGER NOT NULL,
    rejected_count INTEGER NOT NULL,
    quality_score REAL NOT NULL,
    fingerprint TEXT NOT NULL,
    export_path TEXT NOT NULL,
    manifest_path TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dataset_samples (
    dataset_id TEXT NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    sample_id TEXT NOT NULL,
    chunk_id TEXT REFERENCES chunks(id) ON DELETE RESTRICT,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE RESTRICT,
    asset_id TEXT REFERENCES assets(id) ON DELETE RESTRICT,
    annotation_id TEXT REFERENCES vision_annotations(id) ON DELETE RESTRICT,
    temporal_annotation_id TEXT REFERENCES temporal_annotations(id) ON DELETE RESTRICT,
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

CREATE INDEX IF NOT EXISTS idx_chunks_document_profile ON chunks(document_id, profile_id, ordinal);
CREATE INDEX IF NOT EXISTS idx_dataset_samples_dataset_valid ON dataset_samples(dataset_id, valid);

CREATE TABLE IF NOT EXISTS embedding_admissions (
    id TEXT PRIMARY KEY,
    target_profile_fingerprint TEXT NOT NULL,
    baseline_profile_fingerprint TEXT NOT NULL,
    model_checksum TEXT NOT NULL,
    corpus_checksum TEXT NOT NULL,
    passed INTEGER NOT NULL,
    report_json TEXT NOT NULL,
    report_path TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_embedding_admissions_target
    ON embedding_admissions(target_profile_fingerprint, passed, updated_at);

CREATE TABLE IF NOT EXISTS dedup_benchmarks (
    id TEXT PRIMARY KEY,
    profile_fingerprint TEXT NOT NULL,
    corpus_checksum TEXT NOT NULL,
    scorer_version TEXT NOT NULL,
    passed INTEGER NOT NULL,
    report_json TEXT NOT NULL,
    report_path TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_dedup_benchmarks_profile
    ON dedup_benchmarks(profile_fingerprint, updated_at);

CREATE TABLE IF NOT EXISTS dedup_runs (
    id TEXT PRIMARY KEY,
    profile_fingerprint TEXT NOT NULL,
    profile_json TEXT NOT NULL,
    source_snapshot TEXT NOT NULL,
    index_fingerprint TEXT NOT NULL,
    scorer_version TEXT NOT NULL,
    status TEXT NOT NULL,
    evaluated_pair_count INTEGER NOT NULL DEFAULT 0,
    candidate_count INTEGER NOT NULL DEFAULT 0,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dedup_pairs (
    id TEXT PRIMARY KEY,
    profile_fingerprint TEXT NOT NULL,
    left_document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE RESTRICT,
    right_document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE RESTRICT,
    decision TEXT NOT NULL DEFAULT 'pending'
        CHECK(decision IN ('pending', 'duplicate', 'not_duplicate')),
    canonical_document_id TEXT REFERENCES documents(id) ON DELETE RESTRICT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(profile_fingerprint, left_document_id, right_document_id),
    CHECK(left_document_id < right_document_id),
    CHECK(
        (decision = 'duplicate' AND canonical_document_id IN (left_document_id, right_document_id))
        OR (decision != 'duplicate' AND canonical_document_id IS NULL)
    )
);

CREATE TABLE IF NOT EXISTS dedup_candidate_observations (
    run_id TEXT NOT NULL REFERENCES dedup_runs(id) ON DELETE CASCADE,
    pair_id TEXT NOT NULL REFERENCES dedup_pairs(id) ON DELETE CASCADE,
    vector_similarity REAL NOT NULL,
    score REAL NOT NULL,
    evidence_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY(run_id, pair_id)
);

CREATE TABLE IF NOT EXISTS dedup_reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pair_id TEXT NOT NULL REFERENCES dedup_pairs(id) ON DELETE CASCADE,
    decision TEXT NOT NULL CHECK(decision IN ('pending', 'duplicate', 'not_duplicate')),
    canonical_document_id TEXT REFERENCES documents(id) ON DELETE RESTRICT,
    reviewer TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_dedup_runs_profile ON dedup_runs(profile_fingerprint, updated_at);
CREATE INDEX IF NOT EXISTS idx_dedup_pairs_decision ON dedup_pairs(profile_fingerprint, decision);
CREATE INDEX IF NOT EXISTS idx_dedup_observations_score ON dedup_candidate_observations(run_id, score DESC);
CREATE INDEX IF NOT EXISTS idx_dedup_reviews_pair ON dedup_reviews(pair_id, created_at);

CREATE TABLE IF NOT EXISTS relation_runs (
    id TEXT PRIMARY KEY,
    producer TEXT NOT NULL,
    producer_version TEXT NOT NULL,
    producer_fingerprint TEXT NOT NULL,
    input_snapshot TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('running', 'completed', 'failed')),
    relation_count INTEGER NOT NULL DEFAULT 0,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(producer_fingerprint, input_snapshot)
);

CREATE TABLE IF NOT EXISTS relation_assertions (
    id TEXT PRIMARY KEY,
    subject_type TEXT NOT NULL,
    subject_id TEXT NOT NULL,
    predicate TEXT NOT NULL,
    object_type TEXT NOT NULL,
    object_id TEXT NOT NULL,
    confidence REAL NOT NULL CHECK(confidence >= 0.0 AND confidence <= 1.0),
    active INTEGER NOT NULL DEFAULT 1,
    first_seen_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL,
    UNIQUE(subject_type, subject_id, predicate, object_type, object_id),
    CHECK(NOT(subject_type = object_type AND subject_id = object_id))
);

CREATE TABLE IF NOT EXISTS relation_evidence (
    id TEXT PRIMARY KEY,
    relation_id TEXT NOT NULL REFERENCES relation_assertions(id) ON DELETE CASCADE,
    run_id TEXT NOT NULL REFERENCES relation_runs(id) ON DELETE CASCADE,
    producer TEXT NOT NULL,
    evidence_fingerprint TEXT NOT NULL,
    confidence REAL NOT NULL CHECK(confidence >= 0.0 AND confidence <= 1.0),
    provenance_json TEXT NOT NULL,
    license_json TEXT NOT NULL DEFAULT '{}',
    active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(run_id, evidence_fingerprint)
);

CREATE INDEX IF NOT EXISTS idx_relation_runs_producer
    ON relation_runs(producer, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_relation_assertions_active
    ON relation_assertions(active, predicate, subject_type, subject_id);
CREATE INDEX IF NOT EXISTS idx_relation_evidence_relation
    ON relation_evidence(relation_id, active, producer);
CREATE INDEX IF NOT EXISTS idx_relation_evidence_run
    ON relation_evidence(run_id, active);

CREATE TABLE IF NOT EXISTS operation_jobs (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    input_fingerprint TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('pending', 'running', 'completed', 'failed')),
    checkpoint_json TEXT NOT NULL DEFAULT '{}',
    result_json TEXT,
    error TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(kind, input_fingerprint)
);

CREATE INDEX IF NOT EXISTS idx_operation_jobs_status
    ON operation_jobs(status, updated_at DESC);

CREATE TABLE IF NOT EXISTS graph_projections (
    id TEXT PRIMARY KEY,
    schema_version TEXT NOT NULL,
    relation_snapshot TEXT NOT NULL,
    graph_path TEXT NOT NULL,
    manifest_checksum TEXT NOT NULL,
    nodes_checksum TEXT NOT NULL,
    edges_checksum TEXT NOT NULL,
    node_count INTEGER NOT NULL,
    edge_count INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_graph_projections_snapshot
    ON graph_projections(relation_snapshot, created_at);
"""


class SQLiteVault:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.connection = sqlite3.connect(path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        user_version = int(self.connection.execute("PRAGMA user_version").fetchone()[0])
        if user_version > VAULT_SCHEMA_VERSION:
            self.connection.close()
            raise RuntimeError(
                f"Vault schema version {user_version} is newer than supported "
                f"version {VAULT_SCHEMA_VERSION}"
            )
        if user_version < VAULT_SCHEMA_VERSION or not self._schema_shape_current():
            # Schema creation/migration is intentionally paid once per schema
            # version (or when structural drift is detected), not once per
            # short-lived repository operation.
            self.connection.executescript(SCHEMA)
            self._migrate()
            self.connection.execute(f"PRAGMA user_version = {VAULT_SCHEMA_VERSION}")
            self.connection.commit()

    def _schema_shape_current(self) -> bool:
        required_tables = {
            "vault_metadata", "sources", "documents", "assets", "asset_representations",
            "document_assets", "ocr_regions", "transcript_segments", "source_observations",
            "vision_annotations", "video_frames", "temporal_annotations",
            "temporal_annotation_frames", "asset_lineage", "document_sources",
            "source_versions", "source_state", "crawl_runs", "crawl_queue",
            "chunk_profiles", "chunks", "datasets", "dataset_samples",
            "embedding_admissions", "dedup_benchmarks", "dedup_runs", "dedup_pairs",
            "dedup_candidate_observations", "dedup_reviews", "relation_runs",
            "relation_assertions", "relation_evidence", "operation_jobs", "graph_projections",
        }
        existing_tables = {
            str(row[0])
            for row in self.connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        if not required_tables.issubset(existing_tables):
            return False

        def columns(table: str) -> dict[str, sqlite3.Row]:
            return {
                str(row["name"]): row
                for row in self.connection.execute(f"PRAGMA table_info({table})").fetchall()
            }

        document_sources = columns("document_sources")
        assets = columns("assets")
        representations = columns("asset_representations")
        samples = columns("dataset_samples")
        lineage = columns("asset_lineage")
        if not document_sources or "license_json" not in document_sources:
            return False
        if not assets or not {"origin", "license_json"}.issubset(assets):
            return False
        if not representations or not {"asset_id", "origin", "license_json"}.issubset(representations):
            return False
        if not samples or not {"asset_id", "annotation_id", "temporal_annotation_id"}.issubset(samples):
            return False
        if int(samples["chunk_id"]["notnull"]) != 0:
            return False
        if not lineage or not {"lineage_key", "metadata_json"}.issubset(lineage):
            return False
        if int(lineage["asset_id"]["pk"]) != 0:
            return False
        for table in ("vision_annotations", "video_frames", "temporal_annotations"):
            table_columns = columns(table)
            if not table_columns or "active" not in table_columns:
                return False
        return True

    def _migrate(self) -> None:
        columns = {
            str(row["name"])
            for row in self.connection.execute("PRAGMA table_info(document_sources)").fetchall()
        }
        if "license_json" not in columns:
            self.connection.execute(
                "ALTER TABLE document_sources ADD COLUMN license_json TEXT NOT NULL DEFAULT '{}'"
            )
        asset_columns = {
            str(row["name"])
            for row in self.connection.execute("PRAGMA table_info(assets)").fetchall()
        }
        if "origin" not in asset_columns:
            self.connection.execute(
                "ALTER TABLE assets ADD COLUMN origin TEXT NOT NULL DEFAULT 'raw'"
            )
        if "license_json" not in asset_columns:
            self.connection.execute(
                "ALTER TABLE assets ADD COLUMN license_json TEXT NOT NULL DEFAULT '{}'"
            )
        self._migrate_dataset_samples()
        self._migrate_asset_lineage()
        self._migrate_asset_representations()
        self._migrate_video_schema()
        self._migrate_annotation_activity()
        self.connection.execute(
            "INSERT INTO vault_metadata(key, value) VALUES ('schema_version', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (str(VAULT_SCHEMA_VERSION),),
        )
        self.connection.commit()

    def _migrate_dataset_samples(self) -> None:
        columns = list(
            self.connection.execute("PRAGMA table_info(dataset_samples)").fetchall()
        )
        if not columns:
            return
        by_name = {str(row["name"]): row for row in columns}
        needs_rebuild = (
            "asset_id" not in by_name
            or "annotation_id" not in by_name
            or "temporal_annotation_id" not in by_name
            or int(by_name["chunk_id"]["notnull"]) == 1
        )
        if not needs_rebuild:
            return
        asset_expr = "asset_id" if "asset_id" in by_name else "NULL"
        annotation_expr = "annotation_id" if "annotation_id" in by_name else "NULL"
        temporal_expr = (
            "temporal_annotation_id"
            if "temporal_annotation_id" in by_name
            else "NULL"
        )
        self.connection.execute("ALTER TABLE dataset_samples RENAME TO dataset_samples_legacy")
        self.connection.execute(
            """
            CREATE TABLE dataset_samples (
                dataset_id TEXT NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
                sample_id TEXT NOT NULL,
                chunk_id TEXT REFERENCES chunks(id) ON DELETE RESTRICT,
                document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE RESTRICT,
                asset_id TEXT REFERENCES assets(id) ON DELETE RESTRICT,
                annotation_id TEXT REFERENCES vision_annotations(id) ON DELETE RESTRICT,
                temporal_annotation_id TEXT REFERENCES temporal_annotations(id) ON DELETE RESTRICT,
                task TEXT NOT NULL,
                input_json TEXT NOT NULL,
                output_json TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                valid INTEGER NOT NULL,
                validation_json TEXT NOT NULL,
                PRIMARY KEY(dataset_id, sample_id),
                UNIQUE(dataset_id, fingerprint)
            )
            """
        )
        self.connection.execute(
            f"""
            INSERT INTO dataset_samples(
                dataset_id, sample_id, chunk_id, document_id, asset_id, annotation_id,
                temporal_annotation_id, task, input_json, output_json, metadata_json,
                fingerprint, valid, validation_json
            )
            SELECT dataset_id, sample_id, chunk_id, document_id, {asset_expr},
                   {annotation_expr}, {temporal_expr}, task, input_json, output_json,
                   metadata_json, fingerprint, valid, validation_json
            FROM dataset_samples_legacy
            """
        )
        self.connection.execute("DROP TABLE dataset_samples_legacy")
        self.connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_dataset_samples_dataset_valid "
            "ON dataset_samples(dataset_id, valid)"
        )

    def _migrate_asset_lineage(self) -> None:
        columns = list(
            self.connection.execute("PRAGMA table_info(asset_lineage)").fetchall()
        )
        if not columns:
            return
        names = {str(row["name"]) for row in columns}
        asset_column = next((row for row in columns if str(row["name"]) == "asset_id"), None)
        if asset_column is not None and int(asset_column["pk"]) != 0:
            legacy_has_metadata = "metadata_json" in names
            self.connection.execute("ALTER TABLE asset_lineage RENAME TO asset_lineage_legacy")
            self.connection.execute(
                """
                CREATE TABLE asset_lineage (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    lineage_key TEXT NOT NULL UNIQUE,
                    asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
                    parent_document_id TEXT REFERENCES documents(id) ON DELETE RESTRICT,
                    parent_asset_id TEXT REFERENCES assets(id) ON DELETE RESTRICT,
                    parent_chunk_id TEXT REFERENCES chunks(id) ON DELETE RESTRICT,
                    recipe_fingerprint TEXT NOT NULL,
                    generator_fingerprint TEXT NOT NULL,
                    generator_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    license_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            metadata_expression = "metadata_json" if legacy_has_metadata else "'{}'"
            self.connection.execute(
                f"""
                INSERT INTO asset_lineage(
                    lineage_key, asset_id, parent_document_id, parent_asset_id, parent_chunk_id,
                    recipe_fingerprint, generator_fingerprint, generator_json,
                    metadata_json, license_json, created_at
                )
                SELECT CASE
                           WHEN parent_chunk_id IS NOT NULL THEN 'chunk:' || parent_chunk_id
                           WHEN parent_asset_id IS NOT NULL THEN 'asset:' || parent_asset_id
                           ELSE 'document:' || COALESCE(parent_document_id, '')
                       END || '|' || recipe_fingerprint || '|' || generator_fingerprint,
                       asset_id, parent_document_id, parent_asset_id, parent_chunk_id,
                       recipe_fingerprint, generator_fingerprint, generator_json,
                       {metadata_expression}, license_json, created_at
                FROM asset_lineage_legacy
                """
            )
            self.connection.execute("DROP TABLE asset_lineage_legacy")
        else:
            if "metadata_json" not in names:
                self.connection.execute(
                    "ALTER TABLE asset_lineage "
                    "ADD COLUMN metadata_json TEXT NOT NULL DEFAULT '{}'"
                )
            if "lineage_key" not in names:
                self.connection.execute("ALTER TABLE asset_lineage ADD COLUMN lineage_key TEXT")
                self.connection.execute(
                    """
                    UPDATE asset_lineage
                    SET lineage_key = CASE
                        WHEN parent_chunk_id IS NOT NULL THEN 'chunk:' || parent_chunk_id
                        WHEN parent_asset_id IS NOT NULL THEN 'asset:' || parent_asset_id
                        ELSE 'document:' || COALESCE(parent_document_id, '')
                    END || '|' || recipe_fingerprint || '|' || generator_fingerprint
                    WHERE lineage_key IS NULL
                    """
                )
        self.connection.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_asset_lineage_key "
            "ON asset_lineage(lineage_key)"
        )
        self.connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_asset_lineage_parent_document "
            "ON asset_lineage(parent_document_id)"
        )

    def _migrate_asset_representations(self) -> None:
        self.connection.execute(
            """
            INSERT OR IGNORE INTO asset_representations(
                asset_id, origin, media_type, path, size_bytes, license_json, metadata_json, created_at
            )
            SELECT id, origin, media_type, path, size_bytes, license_json, metadata_json, created_at
            FROM assets
            """
        )

    def _migrate_video_schema(self) -> None:
        # Tables are created by SCHEMA. This hook exists to keep migration order explicit
        # before dataset_samples begins referencing temporal_annotations.
        self.connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_video_frames_video_time "
            "ON video_frames(video_asset_id, timestamp_ms)"
        )
        self.connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_temporal_annotations_task "
            "ON temporal_annotations(task, document_id, start_ms)"
        )

    def _migrate_annotation_activity(self) -> None:
        for table in ("vision_annotations", "video_frames", "temporal_annotations"):
            columns = {
                str(row["name"])
                for row in self.connection.execute(f"PRAGMA table_info({table})").fetchall()
            }
            if "active" not in columns:
                self.connection.execute(
                    f"ALTER TABLE {table} ADD COLUMN active INTEGER NOT NULL DEFAULT 1"
                )

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "SQLiteVault":
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

    def upsert_source(
        self,
        *,
        source_id: str,
        kind: str,
        locator: str,
        metadata: dict[str, Any],
        collected_at: str,
    ) -> None:
        self.connection.execute(
            """
            INSERT INTO sources(id, kind, locator, metadata_json, collected_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                kind = excluded.kind,
                locator = excluded.locator,
                metadata_json = excluded.metadata_json,
                collected_at = excluded.collected_at
            """,
            (source_id, kind, locator, json.dumps(metadata, sort_keys=True), collected_at),
        )

    def find_document_by_normalized_checksum(self, checksum: str) -> sqlite3.Row | None:
        return self.connection.execute(
            "SELECT * FROM documents WHERE normalized_checksum = ?", (checksum,)
        ).fetchone()

    def insert_document(
        self,
        *,
        document_id: str,
        title: str,
        content: str,
        media_type: str,
        language: str | None,
        metadata: dict[str, Any],
        license_info: dict[str, Any],
        raw_checksum: str,
        normalized_checksum: str,
        raw_path: str,
        normalized_path: str,
    ) -> None:
        self.connection.execute(
            """
            INSERT INTO documents(
                id, title, content, media_type, language, metadata_json,
                license_json, raw_checksum, normalized_checksum, raw_path,
                normalized_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                document_id,
                title,
                content,
                media_type,
                language,
                json.dumps(metadata, sort_keys=True),
                json.dumps(license_info, sort_keys=True),
                raw_checksum,
                normalized_checksum,
                raw_path,
                normalized_path,
            ),
        )

    def attach_source(
        self,
        *,
        document_id: str,
        source_id: str,
        provenance: dict[str, Any],
        license_info: dict[str, Any],
    ) -> None:
        effective_license = dict(license_info)
        if not effective_license:
            existing = self.connection.execute(
                """
                SELECT license_json FROM document_sources
                WHERE document_id = ? AND source_id = ?
                """,
                (document_id, source_id),
            ).fetchone()
            if existing is not None:
                stored = json.loads(str(existing["license_json"]))
                if isinstance(stored, dict):
                    effective_license = stored
        self.connection.execute(
            """
            INSERT INTO document_sources(
                document_id, source_id, provenance_json, license_json
            ) VALUES (?, ?, ?, ?)
            ON CONFLICT(document_id, source_id) DO UPDATE SET
                provenance_json = excluded.provenance_json,
                license_json = excluded.license_json,
                observed_at = CURRENT_TIMESTAMP
            """,
            (
                document_id,
                source_id,
                json.dumps(provenance, sort_keys=True),
                json.dumps(effective_license, sort_keys=True),
            ),
        )

    def get_source_state(self, source_id: str) -> sqlite3.Row | None:
        return self.connection.execute(
            "SELECT * FROM source_state WHERE source_id = ?", (source_id,)
        ).fetchone()

    def get_source_state_by_locator(self, locator: str) -> sqlite3.Row | None:
        return self.connection.execute(
            """
            SELECT ss.*, s.locator, s.kind
            FROM source_state ss
            JOIN sources s ON s.id = ss.source_id
            WHERE s.locator = ?
            """,
            (locator,),
        ).fetchone()

    def record_source_version(
        self,
        *,
        source_id: str,
        document_id: str,
        raw_checksum: str,
        normalized_checksum: str,
        metadata: dict[str, Any],
        observed_at: str,
    ) -> None:
        metadata_json = json.dumps(metadata, sort_keys=True)
        self.connection.execute(
            """
            INSERT INTO source_versions(
                source_id, document_id, raw_checksum, normalized_checksum,
                metadata_json, first_observed_at, last_observed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_id, raw_checksum, normalized_checksum) DO UPDATE SET
                document_id = excluded.document_id,
                metadata_json = excluded.metadata_json,
                last_observed_at = excluded.last_observed_at,
                observation_count = source_versions.observation_count + 1
            """,
            (
                source_id,
                document_id,
                raw_checksum,
                normalized_checksum,
                metadata_json,
                observed_at,
                observed_at,
            ),
        )
        self.connection.execute(
            """
            INSERT INTO source_state(
                source_id, document_id, raw_checksum, normalized_checksum,
                metadata_json, observed_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_id) DO UPDATE SET
                document_id = excluded.document_id,
                raw_checksum = excluded.raw_checksum,
                normalized_checksum = excluded.normalized_checksum,
                metadata_json = excluded.metadata_json,
                observed_at = excluded.observed_at
            """,
            (
                source_id,
                document_id,
                raw_checksum,
                normalized_checksum,
                metadata_json,
                observed_at,
            ),
        )

    def prepare_crawl_run(
        self,
        *,
        run_id: str,
        mode: str,
        seed_url: str,
        options: dict[str, Any],
    ) -> None:
        self.connection.execute(
            """
            INSERT INTO crawl_runs(id, mode, seed_url, options_json, status)
            VALUES (?, ?, ?, ?, 'running')
            ON CONFLICT(id) DO UPDATE SET
                options_json = excluded.options_json,
                status = 'running',
                updated_at = CURRENT_TIMESTAMP
            """,
            (run_id, mode, seed_url, json.dumps(options, sort_keys=True)),
        )
        self.connection.execute(
            """
            UPDATE crawl_queue
            SET status = 'pending', updated_at = CURRENT_TIMESTAMP
            WHERE run_id = ? AND status = 'fetching'
            """,
            (run_id,),
        )
        self.connection.commit()

    def get_crawl_run(self, run_id: str) -> sqlite3.Row | None:
        return self.connection.execute(
            "SELECT * FROM crawl_runs WHERE id = ?", (run_id,)
        ).fetchone()

    def enqueue_crawl_url(
        self,
        *,
        run_id: str,
        url: str,
        depth: int,
        discovered_from: str | None,
    ) -> bool:
        cursor = self.connection.execute(
            """
            INSERT OR IGNORE INTO crawl_queue(run_id, url, depth, discovered_from)
            VALUES (?, ?, ?, ?)
            """,
            (run_id, url, depth, discovered_from),
        )
        return cursor.rowcount > 0

    def claim_next_crawl_url(self, run_id: str) -> sqlite3.Row | None:
        row = self.connection.execute(
            """
            SELECT * FROM crawl_queue
            WHERE run_id = ? AND status = 'pending'
            ORDER BY depth, rowid
            LIMIT 1
            """,
            (run_id,),
        ).fetchone()
        if row is None:
            return None
        self.connection.execute(
            """
            UPDATE crawl_queue
            SET status = 'fetching', attempts = attempts + 1, updated_at = CURRENT_TIMESTAMP
            WHERE run_id = ? AND url = ?
            """,
            (run_id, row["url"]),
        )
        self.connection.commit()
        return row

    def finish_crawl_url(
        self,
        *,
        run_id: str,
        url: str,
        status: str,
        error: str | None = None,
        http_status: int | None = None,
        document_id: str | None = None,
    ) -> None:
        self.connection.execute(
            """
            UPDATE crawl_queue
            SET status = ?, last_error = ?, http_status = ?, document_id = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE run_id = ? AND url = ?
            """,
            (status, error, http_status, document_id, run_id, url),
        )

    def count_pending_crawl_urls(self, run_id: str) -> int:
        row = self.connection.execute(
            """
            SELECT COUNT(*) AS count
            FROM crawl_queue
            WHERE run_id = ? AND status IN ('pending', 'fetching')
            """,
            (run_id,),
        ).fetchone()
        return int(row["count"])

    def crawl_queue_counts(self, run_id: str) -> dict[str, int]:
        rows = self.connection.execute(
            """
            SELECT status, COUNT(*) AS count
            FROM crawl_queue
            WHERE run_id = ?
            GROUP BY status
            """,
            (run_id,),
        ).fetchall()
        return {str(row["status"]): int(row["count"]) for row in rows}

    def finish_crawl_run(self, run_id: str, status: str) -> None:
        self.connection.execute(
            """
            UPDATE crawl_runs
            SET status = ?, updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (status, run_id),
        )

    def upsert_chunk_profile(self, *, profile_id: str, config: dict[str, Any]) -> None:
        self.connection.execute(
            """
            INSERT INTO chunk_profiles(id, config_json)
            VALUES (?, ?)
            ON CONFLICT(id) DO UPDATE SET config_json = excluded.config_json
            """,
            (profile_id, json.dumps(config, sort_keys=True)),
        )

    def insert_chunk(
        self,
        *,
        chunk_id: str,
        document_id: str,
        profile_id: str,
        ordinal: int,
        content: str,
        start_char: int,
        end_char: int,
        checksum: str,
    ) -> None:
        self.connection.execute(
            """
            INSERT OR IGNORE INTO chunks(
                id, document_id, profile_id, ordinal, content, start_char, end_char, checksum
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                chunk_id,
                document_id,
                profile_id,
                ordinal,
                content,
                start_char,
                end_char,
                checksum,
            ),
        )

    def list_chunks(self, *, document_id: str, profile_id: str) -> list[sqlite3.Row]:
        return list(
            self.connection.execute(
                """
                SELECT * FROM chunks
                WHERE document_id = ? AND profile_id = ?
                ORDER BY ordinal
                """,
                (document_id, profile_id),
            ).fetchall()
        )

    def documents_for_compiler(self, *, latest_only: bool) -> list[sqlite3.Row]:
        if latest_only:
            return list(
                self.connection.execute(
                    """
                    SELECT d.*,
                           GROUP_CONCAT(DISTINCT ss.source_id) AS source_ids,
                           GROUP_CONCAT(DISTINCT s.kind) AS source_kinds
                    FROM documents d
                    JOIN source_state ss ON ss.document_id = d.id
                    JOIN sources s ON s.id = ss.source_id
                    GROUP BY d.id
                    ORDER BY d.id
                    """
                ).fetchall()
            )
        return list(
            self.connection.execute(
                """
                SELECT d.*,
                       GROUP_CONCAT(DISTINCT ds.source_id) AS source_ids,
                       GROUP_CONCAT(DISTINCT s.kind) AS source_kinds
                FROM documents d
                LEFT JOIN document_sources ds ON ds.document_id = d.id
                LEFT JOIN sources s ON s.id = ds.source_id
                GROUP BY d.id
                ORDER BY d.id
                """
            ).fetchall()
        )

    def source_observations_for_document(
        self, *, document_id: str, latest_only: bool
    ) -> list[sqlite3.Row]:
        latest_clause = "AND ss.source_id IS NOT NULL" if latest_only else ""
        return list(
            self.connection.execute(
                f"""
                SELECT s.id AS source_id, s.kind, s.locator,
                       ds.provenance_json, ds.license_json, ds.observed_at
                FROM document_sources ds
                JOIN sources s ON s.id = ds.source_id
                LEFT JOIN source_state ss
                  ON ss.source_id = ds.source_id AND ss.document_id = ds.document_id
                WHERE ds.document_id = ? {latest_clause}
                ORDER BY s.id
                """,
                (document_id,),
            ).fetchall()
        )

    def store_dataset(
        self,
        *,
        dataset: dict[str, Any],
        samples: list[dict[str, Any]],
    ) -> None:
        assert_training_samples_allowed(
            self.path.parent,
            samples,
            boundary="authoritative dataset registry persistence",
        )
        existing = self.connection.execute(
            "SELECT fingerprint FROM datasets WHERE id = ?", (dataset["id"],)
        ).fetchone()
        if existing is not None and str(existing["fingerprint"]) != str(dataset["fingerprint"]):
            raise RuntimeError(
                "Dataset registry immutability violation: existing dataset_id has a different fingerprint; "
                "bump the compiler/recipe version instead of mutating a registered dataset"
            )
        self.connection.execute(
            """
            INSERT INTO datasets(
                id, name, task, version, recipe_json, recipe_fingerprint,
                source_snapshot, output_format, status, generated_count,
                sample_count, rejected_count, quality_score, fingerprint,
                export_path, manifest_path, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                name = excluded.name,
                task = excluded.task,
                version = excluded.version,
                recipe_json = excluded.recipe_json,
                recipe_fingerprint = excluded.recipe_fingerprint,
                source_snapshot = excluded.source_snapshot,
                output_format = excluded.output_format,
                status = excluded.status,
                generated_count = excluded.generated_count,
                sample_count = excluded.sample_count,
                rejected_count = excluded.rejected_count,
                quality_score = excluded.quality_score,
                fingerprint = excluded.fingerprint,
                export_path = excluded.export_path,
                manifest_path = excluded.manifest_path,
                updated_at = excluded.updated_at
            """,
            (
                dataset["id"],
                dataset["name"],
                dataset["task"],
                dataset["version"],
                json.dumps(dataset["recipe"], ensure_ascii=False, sort_keys=True),
                dataset["recipe_fingerprint"],
                dataset["source_snapshot"],
                dataset["output_format"],
                dataset["status"],
                dataset["generated_count"],
                dataset["sample_count"],
                dataset["rejected_count"],
                dataset["quality_score"],
                dataset["fingerprint"],
                dataset["export_path"],
                dataset["manifest_path"],
                dataset["created_at"],
                dataset["updated_at"],
            ),
        )
        self.connection.execute(
            "DELETE FROM dataset_samples WHERE dataset_id = ?", (dataset["id"],)
        )
        self.connection.executemany(
            """
            INSERT INTO dataset_samples(
                dataset_id, sample_id, chunk_id, document_id, asset_id, annotation_id,
                temporal_annotation_id, task, input_json, output_json, metadata_json, fingerprint, valid,
                validation_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    dataset["id"],
                    sample["id"],
                    sample["chunk_id"],
                    sample["document_id"],
                    sample.get("asset_id"),
                    sample.get("annotation_id"),
                    sample.get("temporal_annotation_id"),
                    sample["task"],
                    json.dumps(sample["input"], ensure_ascii=False, sort_keys=True),
                    json.dumps(sample["output"], ensure_ascii=False, sort_keys=True),
                    json.dumps(sample["metadata"], ensure_ascii=False, sort_keys=True),
                    sample["fingerprint"],
                    1 if sample["valid"] else 0,
                    json.dumps(sample["validation"], ensure_ascii=False, sort_keys=True),
                )
                for sample in samples
            ],
        )

    def list_datasets(self) -> list[sqlite3.Row]:
        return list(
            self.connection.execute(
                "SELECT * FROM datasets ORDER BY created_at, id"
            ).fetchall()
        )

    def get_dataset(self, dataset_id: str) -> tuple[sqlite3.Row, list[sqlite3.Row]] | None:
        dataset = self.connection.execute(
            "SELECT * FROM datasets WHERE id = ?", (dataset_id,)
        ).fetchone()
        if dataset is None:
            return None
        samples = self.connection.execute(
            """
            SELECT * FROM dataset_samples
            WHERE dataset_id = ?
            ORDER BY sample_id
            """,
            (dataset_id,),
        ).fetchall()
        return dataset, list(samples)

    def upsert_asset(
        self,
        *,
        asset_id: str,
        kind: str,
        media_type: str,
        path: str,
        checksum: str,
        size_bytes: int,
        metadata: dict[str, Any],
        origin: str = "raw",
        license_info: dict[str, Any] | None = None,
    ) -> None:
        if origin not in {"raw", "derived"}:
            raise ValueError("asset origin must be raw or derived")
        existing = self.connection.execute(
            "SELECT * FROM assets WHERE id = ?", (asset_id,)
        ).fetchone()
        if existing is None:
            self.connection.execute(
                """
                INSERT INTO assets(
                    id, kind, media_type, path, checksum, size_bytes, origin,
                    license_json, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    asset_id, kind, media_type, path, checksum, size_bytes, origin,
                    json.dumps(license_info or {}, ensure_ascii=False, sort_keys=True),
                    json.dumps(metadata, ensure_ascii=False, sort_keys=True),
                ),
            )
        else:
            if (
                str(existing["checksum"]) != checksum
                or int(existing["size_bytes"]) != size_bytes
                or str(existing["kind"]) != kind
            ):
                raise ValueError(
                    "asset identity conflicts with persisted checksum, size, or kind"
                )
        representation = self.connection.execute(
            "SELECT * FROM asset_representations WHERE asset_id = ? AND origin = ?",
            (asset_id, origin),
        ).fetchone()
        if representation is None:
            self.connection.execute(
                """
                INSERT INTO asset_representations(
                    asset_id, origin, media_type, path, size_bytes, license_json, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    asset_id, origin, media_type, path, size_bytes,
                    json.dumps(license_info or {}, ensure_ascii=False, sort_keys=True),
                    json.dumps(metadata, ensure_ascii=False, sort_keys=True),
                ),
            )
        elif (
            str(representation["media_type"]) != media_type
            or str(representation["path"]) != path
            or int(representation["size_bytes"]) != size_bytes
        ):
            raise ValueError(
                "asset representation conflicts with persisted media type, path, or size"
            )

    def attach_asset(
        self,
        *,
        document_id: str,
        asset_id: str,
        source_id: str,
        role: str,
        metadata: dict[str, Any],
    ) -> None:
        self.connection.execute(
            """
            INSERT INTO document_assets(
                document_id, asset_id, source_id, role, metadata_json
            ) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(document_id, asset_id, source_id, role) DO UPDATE SET
                metadata_json = excluded.metadata_json,
                observed_at = CURRENT_TIMESTAMP
            """,
            (
                document_id,
                asset_id,
                source_id,
                role,
                json.dumps(metadata, ensure_ascii=False, sort_keys=True),
            ),
        )

    def replace_ocr_regions(
        self,
        *,
        document_id: str,
        asset_id: str,
        source_id: str,
        regions: Iterable[dict[str, Any]],
    ) -> None:
        self.connection.execute(
            """
            DELETE FROM ocr_regions
            WHERE document_id = ? AND asset_id = ? AND source_id = ?
            """,
            (document_id, asset_id, source_id),
        )
        self.connection.executemany(
            """
            INSERT INTO ocr_regions(
                document_id, asset_id, source_id, region_id, ordinal, text,
                bbox_json, confidence, language, page_number, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    document_id, asset_id, source_id, region["id"],
                    region["ordinal"], region["text"],
                    json.dumps(region["bbox"], ensure_ascii=False, sort_keys=True),
                    region.get("confidence"), region.get("language"),
                    region.get("page_number"),
                    json.dumps(region.get("metadata", {}), ensure_ascii=False, sort_keys=True),
                )
                for region in regions
            ],
        )

    def replace_transcript_segments(
        self,
        *,
        document_id: str,
        asset_id: str,
        source_id: str,
        segments: Iterable[dict[str, Any]],
    ) -> None:
        self.connection.execute(
            """
            DELETE FROM transcript_segments
            WHERE document_id = ? AND asset_id = ? AND source_id = ?
            """,
            (document_id, asset_id, source_id),
        )
        self.connection.executemany(
            """
            INSERT INTO transcript_segments(
                document_id, asset_id, source_id, segment_id, ordinal,
                start_ms, end_ms, text, speaker, confidence, language, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    document_id, asset_id, source_id, segment["id"],
                    segment["ordinal"], segment["start_ms"], segment["end_ms"],
                    segment["text"], segment.get("speaker"),
                    segment.get("confidence"), segment.get("language"),
                    json.dumps(segment.get("metadata", {}), ensure_ascii=False, sort_keys=True),
                )
                for segment in segments
            ],
        )

    def insert_vision_annotations(
        self,
        *,
        document_id: str,
        asset_id: str,
        source_id: str,
        annotations: Iterable[dict[str, Any]],
    ) -> None:
        self.connection.execute(
            """
            UPDATE vision_annotations SET active = 0
            WHERE document_id = ? AND asset_id = ? AND source_id = ?
            """,
            (document_id, asset_id, source_id),
        )
        self.connection.executemany(
            """
            INSERT INTO vision_annotations(
                id, document_id, asset_id, source_id, task, payload_json,
                fingerprint, schema_version, language, license_json, metadata_json, active
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
            ON CONFLICT(id) DO UPDATE SET
                payload_json = excluded.payload_json,
                language = excluded.language,
                license_json = excluded.license_json,
                metadata_json = excluded.metadata_json,
                active = 1
            """,
            [
                (
                    annotation["id"], document_id, asset_id, source_id,
                    annotation["task"],
                    json.dumps(annotation["payload"], ensure_ascii=False, sort_keys=True),
                    annotation["fingerprint"], annotation["schema_version"],
                    annotation.get("language"),
                    json.dumps(annotation.get("license", {}), ensure_ascii=False, sort_keys=True),
                    json.dumps(annotation.get("metadata", {}), ensure_ascii=False, sort_keys=True),
                )
                for annotation in annotations
            ],
        )

    def vision_annotations_for_document(self, document_id: str) -> list[sqlite3.Row]:
        return list(
            self.connection.execute(
                """
                SELECT * FROM vision_annotations
                WHERE document_id = ?
                ORDER BY asset_id, source_id, task, id
                """,
                (document_id,),
            ).fetchall()
        )

    def vision_annotations_for_compiler(
        self, *, task: str, latest_only: bool
    ) -> list[sqlite3.Row]:
        latest_join = (
            "JOIN source_state ss ON ss.source_id = va.source_id "
            "AND ss.document_id = va.document_id"
            if latest_only else ""
        )
        return list(
            self.connection.execute(
                f"""
                SELECT va.*, a.kind AS asset_kind, ar.media_type AS asset_media_type,
                       ar.path AS asset_path, a.checksum AS asset_checksum,
                       ar.size_bytes AS asset_size_bytes, ar.origin AS asset_origin,
                       ar.license_json AS asset_license_json,
                       ar.metadata_json AS asset_metadata_json,
                       s.kind AS source_kind, s.locator AS source_locator,
                       d.title AS document_title, d.language AS document_language
                FROM vision_annotations va
                JOIN assets a ON a.id = va.asset_id
                JOIN asset_representations ar
                  ON ar.asset_id = a.id AND ar.origin = 'raw'
                JOIN sources s ON s.id = va.source_id
                JOIN documents d ON d.id = va.document_id
                {latest_join}
                WHERE va.task = ? AND va.active = 1
                ORDER BY va.id
                """,
                (task,),
            ).fetchall()
        )

    def replace_video_frames(
        self,
        *,
        document_id: str,
        video_asset_id: str,
        source_id: str,
        frames: Iterable[dict[str, Any]],
    ) -> None:
        self.connection.execute(
            """
            UPDATE video_frames SET active = 0
            WHERE document_id = ? AND video_asset_id = ? AND source_id = ?
            """,
            (document_id, video_asset_id, source_id),
        )
        self.connection.executemany(
            """
            INSERT INTO video_frames(
                id, document_id, video_asset_id, frame_asset_id, source_id, ordinal,
                timestamp_ms, width, height, extraction_fingerprint, generator_json, metadata_json, active
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
            ON CONFLICT(id) DO UPDATE SET
                frame_asset_id = excluded.frame_asset_id,
                ordinal = excluded.ordinal,
                timestamp_ms = excluded.timestamp_ms,
                width = excluded.width,
                height = excluded.height,
                generator_json = excluded.generator_json,
                metadata_json = excluded.metadata_json,
                active = 1
            """,
            [
                (
                    frame["id"], document_id, video_asset_id, frame["asset_id"], source_id,
                    frame["ordinal"], frame["timestamp_ms"], frame["width"], frame["height"],
                    frame["extraction_fingerprint"],
                    json.dumps(frame["generator"], ensure_ascii=False, sort_keys=True),
                    json.dumps(frame.get("metadata", {}), ensure_ascii=False, sort_keys=True),
                )
                for frame in frames
            ],
        )

    def replace_temporal_annotations(
        self,
        *,
        document_id: str,
        video_asset_id: str,
        source_id: str,
        annotations: Iterable[dict[str, Any]],
    ) -> None:
        self.connection.execute(
            """
            UPDATE temporal_annotations SET active = 0
            WHERE document_id = ? AND video_asset_id = ? AND source_id = ?
            """,
            (document_id, video_asset_id, source_id),
        )
        self.connection.executemany(
            """
            INSERT INTO temporal_annotations(
                id, document_id, video_asset_id, source_id, task, start_ms, end_ms,
                payload_json, fingerprint, schema_version, language, license_json, metadata_json, active
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
            ON CONFLICT(id) DO UPDATE SET
                payload_json = excluded.payload_json,
                language = excluded.language,
                license_json = excluded.license_json,
                metadata_json = excluded.metadata_json,
                active = 1
            """,
            [
                (
                    annotation["id"], document_id, video_asset_id, source_id,
                    annotation["task"], annotation["start_ms"], annotation["end_ms"],
                    json.dumps(annotation["payload"], ensure_ascii=False, sort_keys=True),
                    annotation["fingerprint"], annotation["schema_version"],
                    annotation.get("language"),
                    json.dumps(annotation.get("license", {}), ensure_ascii=False, sort_keys=True),
                    json.dumps(annotation.get("metadata", {}), ensure_ascii=False, sort_keys=True),
                )
                for annotation in annotations
            ],
        )

    def link_temporal_annotation_frames(
        self, *, annotation_id: str, links: Iterable[dict[str, Any]]
    ) -> None:
        self.connection.execute(
            "DELETE FROM temporal_annotation_frames WHERE annotation_id = ?",
            (annotation_id,),
        )
        self.connection.executemany(
            """
            INSERT INTO temporal_annotation_frames(annotation_id, frame_id, distance_ms, role)
            VALUES (?, ?, ?, ?)
            """,
            [
                (annotation_id, link["frame_id"], link["distance_ms"], link["role"])
                for link in links
            ],
        )

    def video_frames_for_document(self, document_id: str) -> list[sqlite3.Row]:
        return list(
            self.connection.execute(
                """
                SELECT vf.*, a.checksum AS frame_checksum, ar.path AS frame_path,
                       ar.media_type AS frame_media_type, ar.size_bytes AS frame_size_bytes
                FROM video_frames vf
                JOIN assets a ON a.id = vf.frame_asset_id
                JOIN asset_representations ar
                  ON ar.asset_id = a.id AND ar.origin = 'derived'
                WHERE vf.document_id = ?
                ORDER BY vf.video_asset_id, vf.source_id, vf.ordinal
                """,
                (document_id,),
            ).fetchall()
        )

    def temporal_annotations_for_document(self, document_id: str) -> list[sqlite3.Row]:
        return list(
            self.connection.execute(
                """
                SELECT * FROM temporal_annotations
                WHERE document_id = ?
                ORDER BY video_asset_id, source_id, start_ms, id
                """,
                (document_id,),
            ).fetchall()
        )

    def temporal_annotations_for_compiler(
        self, *, task: str, latest_only: bool
    ) -> list[sqlite3.Row]:
        latest_join = (
            "JOIN source_state ss ON ss.source_id = ta.source_id "
            "AND ss.document_id = ta.document_id"
            if latest_only else ""
        )
        return list(
            self.connection.execute(
                f"""
                SELECT ta.*, a.kind AS asset_kind, ar.media_type AS asset_media_type,
                       ar.path AS asset_path, a.checksum AS asset_checksum,
                       ar.size_bytes AS asset_size_bytes, ar.origin AS asset_origin,
                       ar.license_json AS asset_license_json,
                       ar.metadata_json AS asset_metadata_json,
                       s.kind AS source_kind, s.locator AS source_locator,
                       d.title AS document_title, d.language AS document_language
                FROM temporal_annotations ta
                JOIN assets a ON a.id = ta.video_asset_id
                JOIN asset_representations ar
                  ON ar.asset_id = a.id AND ar.origin = 'raw'
                JOIN sources s ON s.id = ta.source_id
                JOIN documents d ON d.id = ta.document_id
                {latest_join}
                WHERE ta.task = ? AND ta.active = 1
                ORDER BY ta.id
                """,
                (task,),
            ).fetchall()
        )

    def frames_for_temporal_annotation(self, annotation_id: str) -> list[sqlite3.Row]:
        return list(
            self.connection.execute(
                """
                SELECT vf.*, taf.distance_ms, taf.role, a.checksum AS frame_checksum,
                       ar.path AS frame_path, ar.media_type AS frame_media_type,
                       ar.size_bytes AS frame_size_bytes
                FROM temporal_annotation_frames taf
                JOIN video_frames vf ON vf.id = taf.frame_id
                JOIN assets a ON a.id = vf.frame_asset_id
                JOIN asset_representations ar
                  ON ar.asset_id = a.id AND ar.origin = 'derived'
                WHERE taf.annotation_id = ?
                ORDER BY vf.timestamp_ms, vf.id
                """,
                (annotation_id,),
            ).fetchall()
        )

    def transcript_segments_for_interval(
        self, *, document_id: str, asset_id: str, source_id: str, start_ms: int, end_ms: int
    ) -> list[sqlite3.Row]:
        return list(
            self.connection.execute(
                """
                SELECT * FROM transcript_segments
                WHERE document_id = ? AND asset_id = ? AND source_id = ?
                  AND end_ms >= ? AND start_ms <= ?
                ORDER BY ordinal
                """,
                (document_id, asset_id, source_id, start_ms, end_ms),
            ).fetchall()
        )

    def record_asset_lineage(
        self,
        *,
        lineage_key: str,
        asset_id: str,
        parent_document_id: str | None,
        parent_asset_id: str | None,
        parent_chunk_id: str | None,
        recipe_fingerprint: str,
        generator_fingerprint: str,
        generator: dict[str, Any],
        metadata: dict[str, Any],
        license_info: dict[str, Any],
    ) -> None:
        self.connection.execute(
            """
            INSERT INTO asset_lineage(
                lineage_key, asset_id, parent_document_id, parent_asset_id, parent_chunk_id,
                recipe_fingerprint, generator_fingerprint, generator_json,
                metadata_json, license_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(lineage_key) DO UPDATE SET
                asset_id = excluded.asset_id,
                parent_document_id = excluded.parent_document_id,
                parent_asset_id = excluded.parent_asset_id,
                parent_chunk_id = excluded.parent_chunk_id,
                generator_json = excluded.generator_json,
                metadata_json = excluded.metadata_json,
                license_json = excluded.license_json
            """,
            (
                lineage_key, asset_id, parent_document_id, parent_asset_id, parent_chunk_id,
                recipe_fingerprint, generator_fingerprint,
                json.dumps(generator, ensure_ascii=False, sort_keys=True),
                json.dumps(metadata, ensure_ascii=False, sort_keys=True),
                json.dumps(license_info, ensure_ascii=False, sort_keys=True),
            ),
        )

    def find_derived_asset_by_lineage(self, lineage_key: str) -> sqlite3.Row | None:
        return self.connection.execute(
            """
            SELECT a.id, a.kind, ar.media_type, ar.path, a.checksum,
                   ar.size_bytes, ar.origin, ar.license_json,
                   ar.metadata_json AS representation_metadata_json,
                   al.metadata_json AS lineage_metadata_json,
                   a.created_at, al.lineage_key, al.parent_document_id, al.parent_asset_id,
                   al.parent_chunk_id, al.recipe_fingerprint,
                   al.generator_fingerprint, al.generator_json,
                   al.license_json AS lineage_license_json
            FROM asset_lineage al
            JOIN assets a ON a.id = al.asset_id
            JOIN asset_representations ar
              ON ar.asset_id = a.id AND ar.origin = 'derived'
            WHERE al.lineage_key = ?
            """,
            (lineage_key,),
        ).fetchone()

    def find_derived_asset(
        self, *, parent_chunk_id: str, recipe_fingerprint: str, generator_fingerprint: str
    ) -> sqlite3.Row | None:
        lineage_key = f"chunk:{parent_chunk_id}|{recipe_fingerprint}|{generator_fingerprint}"
        return self.find_derived_asset_by_lineage(lineage_key)

    def derived_assets_for_document(self, document_id: str) -> list[sqlite3.Row]:
        return list(
            self.connection.execute(
                """
                SELECT a.id, a.kind, ar.media_type, ar.path, a.checksum,
                       ar.size_bytes, ar.origin, ar.license_json,
                       al.metadata_json AS metadata_json,
                       ar.metadata_json AS representation_metadata_json,
                       a.created_at, al.parent_document_id, al.parent_asset_id,
                       al.parent_chunk_id, al.recipe_fingerprint,
                       al.generator_fingerprint, al.generator_json,
                       al.license_json AS lineage_license_json
                FROM asset_lineage al
                JOIN assets a ON a.id = al.asset_id
                JOIN asset_representations ar
                  ON ar.asset_id = a.id AND ar.origin = 'derived'
                WHERE al.parent_document_id = ?
                ORDER BY a.id
                """,
                (document_id,),
            ).fetchall()
        )

    def get_asset(self, asset_id: str, *, origin: str | None = None) -> sqlite3.Row | None:
        if origin is None:
            return self.connection.execute(
                "SELECT * FROM assets WHERE id = ?", (asset_id,)
            ).fetchone()
        return self.connection.execute(
            """
            SELECT a.id, a.kind, ar.media_type, ar.path, a.checksum, ar.size_bytes,
                   ar.origin, ar.license_json, ar.metadata_json, a.created_at
            FROM assets a
            JOIN asset_representations ar ON ar.asset_id = a.id
            WHERE a.id = ? AND ar.origin = ?
            """,
            (asset_id, origin),
        ).fetchone()

    def record_source_observation(
        self,
        *,
        source_id: str,
        observation_fingerprint: str,
        document_id: str,
        raw_checksum: str,
        normalized_checksum: str,
        metadata: dict[str, Any],
        observed_at: str,
    ) -> None:
        self.connection.execute(
            """
            INSERT INTO source_observations(
                source_id, observation_fingerprint, document_id, raw_checksum,
                normalized_checksum, metadata_json, first_observed_at, last_observed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_id, observation_fingerprint) DO UPDATE SET
                document_id = excluded.document_id,
                metadata_json = excluded.metadata_json,
                last_observed_at = excluded.last_observed_at,
                observation_count = source_observations.observation_count + 1
            """,
            (
                source_id, observation_fingerprint, document_id, raw_checksum,
                normalized_checksum, json.dumps(metadata, ensure_ascii=False, sort_keys=True),
                observed_at, observed_at,
            ),
        )

    def assets_for_document(self, document_id: str) -> list[sqlite3.Row]:
        return list(
            self.connection.execute(
                """
                SELECT a.id, a.kind, ar.media_type, ar.path, a.checksum,
                       ar.size_bytes, ar.origin, ar.license_json, ar.metadata_json,
                       a.created_at, da.source_id, da.role,
                       da.metadata_json AS relation_metadata_json, da.observed_at
                FROM document_assets da
                JOIN assets a ON a.id = da.asset_id
                JOIN asset_representations ar
                  ON ar.asset_id = a.id AND ar.origin = 'raw'
                WHERE da.document_id = ?
                ORDER BY da.role, a.id, da.source_id
                """,
                (document_id,),
            ).fetchall()
        )

    def ocr_regions_for_document(self, document_id: str) -> list[sqlite3.Row]:
        return list(
            self.connection.execute(
                """
                SELECT * FROM ocr_regions
                WHERE document_id = ?
                ORDER BY asset_id, source_id, ordinal
                """,
                (document_id,),
            ).fetchall()
        )

    def transcript_segments_for_document(self, document_id: str) -> list[sqlite3.Row]:
        return list(
            self.connection.execute(
                """
                SELECT * FROM transcript_segments
                WHERE document_id = ?
                ORDER BY asset_id, source_id, ordinal
                """,
                (document_id,),
            ).fetchall()
        )

    def commit(self) -> None:
        self.connection.commit()

    def list_documents(self) -> Iterable[sqlite3.Row]:
        return self.connection.execute(
            """
            SELECT d.*, COUNT(ds.source_id) AS source_count
            FROM documents d
            LEFT JOIN document_sources ds ON ds.document_id = d.id
            GROUP BY d.id
            ORDER BY d.created_at, d.id
            """
        ).fetchall()

    def get_document(self, document_id: str) -> tuple[sqlite3.Row, list[sqlite3.Row]] | None:
        document = self.connection.execute(
            "SELECT * FROM documents WHERE id = ?", (document_id,)
        ).fetchone()
        if document is None:
            return None
        sources = self.connection.execute(
            """
            SELECT s.*, ds.provenance_json, ds.license_json AS source_license_json,
                   ds.observed_at, ss.document_id AS latest_document_id,
                   ss.observed_at AS latest_observed_at
            FROM document_sources ds
            JOIN sources s ON s.id = ds.source_id
            LEFT JOIN source_state ss ON ss.source_id = s.id
            WHERE ds.document_id = ?
            ORDER BY s.locator
            """,
            (document_id,),
        ).fetchall()
        return document, list(sources)
