from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from chimera.compiler import TextDatasetCompiler
from chimera.compiler.recipes import load_recipe, recipe_from_mapping
from chimera.compiler.recipes.models import (
    ChunkingSpec,
    GenerationSpec,
    InputSpec,
    OutputSpec,
    Recipe,
    ValidationSpec,
)
from chimera.core.config import StorageConfig
from chimera.core.models import Document, Source
from chimera.vault.deduplication import sha256_text, stable_id
from chimera.vault.repository import KnowledgeVault
from chimera.vault.sqlite import SQLiteVault


def ingest(
    vault: KnowledgeVault,
    *,
    locator: str,
    content: str,
    title: str = "Pengetahuan",
    language: str | None = "id",
    license_info: dict[str, str] | None = None,
    kind: str = "test",
) -> str:
    source_id = stable_id("src", sha256_text(locator))
    outcome = vault.ingest_document(
        source=Source(id=source_id, kind=kind, locator=locator),
        document=Document(
            id="",
            source_id=source_id,
            title=title,
            content=content,
            media_type="text/plain",
            language=language,
            metadata={"domain": "science"},
            provenance={"collector": "test"},
            license=license_info or {},
        ),
        raw_bytes=content.encode("utf-8"),
        raw_suffix=".txt",
    )
    return outcome.document_id


def qa_recipe(*, output_format: str = "generic_messages") -> Recipe:
    return Recipe(
        name="qa_test",
        version="1.0.0",
        task="question_answering",
        input=InputSpec(latest_only=True, languages=("id", "und")),
        chunking=ChunkingSpec(max_chars=500, overlap_chars=40, min_chars=40),
        generation=GenerationSpec(
            samples_per_chunk=2,
            question_template=(
                "Ambil informasi eksplisit ke-{index} dari konteks berikut.\n\n{chunk}"
            ),
        ),
        validation=ValidationSpec(
            min_user_chars=10,
            min_assistant_chars=10,
            max_user_chars=2000,
            max_assistant_chars=500,
        ),
        output=OutputSpec(format=output_format),
    )


def long_content() -> str:
    return (
        "Fotosintesis mengubah energi cahaya menjadi energi kimia pada tumbuhan. "
        "Klorofil menyerap cahaya merah dan biru untuk mendukung proses tersebut.\n\n"
        "Karbon dioksida dan air digunakan untuk membentuk glukosa. "
        "Oksigen dilepaskan sebagai salah satu produk samping fotosintesis."
    )


def test_recipe_loader_is_strict_and_requires_index_for_multiple_qa_samples(
    tmp_path: Path,
) -> None:
    recipe_path = tmp_path / "bad.yaml"
    recipe_path.write_text(
        """
name: bad
task: question_answering
unknown: true
generation:
  samples_per_chunk: 2
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown recipe.root fields"):
        load_recipe(recipe_path)

    with pytest.raises(ValueError, match=r"must include \{index\}"):
        recipe_from_mapping(
            {
                "name": "bad_prompt",
                "task": "question_answering",
                "generation": {
                    "samples_per_chunk": 2,
                    "question_template": "Baca konteks: {chunk}",
                },
            }
        )


def test_compile_creates_chunks_samples_manifest_and_audit(tmp_path: Path) -> None:
    vault = KnowledgeVault(StorageConfig(tmp_path / "storage"))
    ingest(vault, locator="test://science/1", content=long_content())

    report = TextDatasetCompiler(vault).compile(qa_recipe())
    manifest = json.loads(Path(report.manifest_path).read_text(encoding="utf-8"))
    export_rows = [
        json.loads(line)
        for line in Path(report.export_path).read_text(encoding="utf-8").splitlines()
    ]

    assert report.status == "completed"
    assert report.document_count == 1
    assert report.chunk_count >= 1
    assert report.sample_count == len(export_rows) >= 2
    assert report.rejected_count == 0
    assert manifest["dataset_id"] == report.dataset_id
    assert manifest["source_snapshot"].startswith("vault-")
    assert manifest["quality_metrics"]["scope"] == "technical_structure_only"
    assert manifest["sample_count"] == report.sample_count
    assert manifest["languages"] == ["id"]
    assert manifest["licenses"] == ["unknown"]
    assert all(row["metadata"]["chunk_id"].startswith("chk-") for row in export_rows)
    assert len({json.dumps(row["messages"][:-1], sort_keys=True) for row in export_rows}) == len(
        export_rows
    )


def test_recompile_is_idempotent_and_reuses_persisted_chunks(tmp_path: Path) -> None:
    vault = KnowledgeVault(StorageConfig(tmp_path / "storage"))
    ingest(vault, locator="test://science/1", content=long_content())
    compiler = TextDatasetCompiler(vault)

    first = compiler.compile(qa_recipe())
    first_export = Path(first.export_path).read_bytes()
    second = compiler.compile(qa_recipe())
    second_export = Path(second.export_path).read_bytes()

    assert second.dataset_id == first.dataset_id
    assert second.source_snapshot == first.source_snapshot
    assert second.fingerprint == first.fingerprint
    assert second_export == first_export
    assert len(vault.list_datasets()) == 1
    dataset = vault.get_dataset(first.dataset_id)
    assert dataset is not None
    assert len(dataset["samples"]) == first.sample_count

    with sqlite3.connect(vault.config.database_path) as connection:
        chunk_count = connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    assert chunk_count == first.chunk_count


def test_latest_only_snapshot_moves_when_source_content_changes(tmp_path: Path) -> None:
    vault = KnowledgeVault(StorageConfig(tmp_path / "storage"))
    locator = "test://changing/source"
    ingest(vault, locator=locator, content=long_content())
    first = TextDatasetCompiler(vault).compile(qa_recipe())

    changed_content = long_content().replace(
        "Oksigen dilepaskan", "Oksigen dan senyawa energi dihasilkan"
    )
    ingest(vault, locator=locator, content=changed_content)
    second = TextDatasetCompiler(vault).compile(qa_recipe())

    assert second.source_snapshot != first.source_snapshot
    assert second.dataset_id != first.dataset_id
    assert second.document_count == 1
    assert len(vault.list_documents()) == 2


def test_source_specific_licenses_and_titles_survive_document_dedup(tmp_path: Path) -> None:
    vault = KnowledgeVault(StorageConfig(tmp_path / "storage"))
    content = long_content()
    document_id = ingest(
        vault,
        locator="test://source/a",
        content=content,
        title="Judul A",
        license_info={"spdx": "CC-BY-4.0"},
    )
    ingest(
        vault,
        locator="test://source/b",
        content=content,
        title="Judul B",
        license_info={"spdx": "CC0-1.0"},
    )

    detail = vault.get_document(document_id)
    assert detail is not None
    assert {item["provenance"]["source_title"] for item in detail["sources"]} == {
        "Judul A",
        "Judul B",
    }
    assert {item["license"]["spdx"] for item in detail["sources"]} == {
        "CC-BY-4.0",
        "CC0-1.0",
    }

    report = TextDatasetCompiler(vault).compile(qa_recipe())
    manifest = json.loads(Path(report.manifest_path).read_text(encoding="utf-8"))
    assert manifest["source_count"] == 2
    assert manifest["licenses"] == ["CC-BY-4.0", "CC0-1.0"]


@pytest.mark.parametrize("output_format", ["generic_messages", "sharegpt", "chatml"])
def test_all_initial_export_profiles_are_valid_jsonl(
    tmp_path: Path, output_format: str
) -> None:
    vault = KnowledgeVault(StorageConfig(tmp_path / output_format / "storage"))
    ingest(vault, locator=f"test://{output_format}", content=long_content())
    report = TextDatasetCompiler(vault).compile(qa_recipe(output_format=output_format))
    first = json.loads(Path(report.export_path).read_text(encoding="utf-8").splitlines()[0])

    if output_format == "sharegpt":
        assert first["conversations"][-1]["from"] == "gpt"
    else:
        assert first["messages"][-1]["role"] == "assistant"
    if output_format == "chatml":
        assert first["format"] == "chatml-messages-v1"


def test_conflicting_prompts_are_rejected_instead_of_exported(tmp_path: Path) -> None:
    vault = KnowledgeVault(StorageConfig(tmp_path / "storage"))
    content = "\n\n".join(
        [
            "Bagian pertama menjelaskan fakta yang berbeda dan cukup panjang untuk menjadi chunk tersendiri.",
            "Bagian kedua menjelaskan fakta lain dan juga cukup panjang untuk menjadi chunk tersendiri.",
            "Bagian ketiga menyediakan informasi tambahan agar pemotongan dokumen menghasilkan beberapa chunk.",
        ]
    )
    ingest(vault, locator="test://conflict", content=content, title="Topik Sama")
    recipe = Recipe(
        name="conflict",
        version="1.0.0",
        task="instruction_sft",
        chunking=ChunkingSpec(max_chars=200, overlap_chars=0, min_chars=20),
        generation=GenerationSpec(instruction_template="Jelaskan topik: {title}"),
        validation=ValidationSpec(min_assistant_chars=10, max_assistant_chars=500),
    )

    report = TextDatasetCompiler(vault).compile(recipe)
    manifest = json.loads(Path(report.manifest_path).read_text(encoding="utf-8"))

    assert report.chunk_count >= 2
    assert report.sample_count == 0
    assert report.status == "completed_empty"
    assert manifest["quality_metrics"]["conflicting_prompt_groups"] == 1
    assert manifest["quality_metrics"]["rejection_reasons"][
        "identical prompt has conflicting assistant outputs"
    ] == report.generated_count
    assert Path(report.export_path).read_text(encoding="utf-8") == ""


def test_tiny_documents_do_not_bypass_minimum_chunk_size(tmp_path: Path) -> None:
    vault = KnowledgeVault(StorageConfig(tmp_path / "storage"))
    ingest(vault, locator="test://tiny", content="Terlalu pendek.")
    recipe = replace(
        qa_recipe(),
        generation=replace(qa_recipe().generation, samples_per_chunk=1),
        chunking=ChunkingSpec(max_chars=500, overlap_chars=0, min_chars=100),
    )
    with pytest.raises(ValueError, match="zero chunks"):
        TextDatasetCompiler(vault).compile(recipe)


def test_phase2_database_is_migrated_with_source_license_column(tmp_path: Path) -> None:
    path = tmp_path / "legacy.db"
    with sqlite3.connect(path) as connection:
        connection.execute(
            """
            CREATE TABLE document_sources (
                document_id TEXT NOT NULL,
                source_id TEXT NOT NULL,
                provenance_json TEXT NOT NULL,
                observed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (document_id, source_id)
            )
            """
        )
    with SQLiteVault(path) as database:
        columns = {
            row["name"]
            for row in database.connection.execute(
                "PRAGMA table_info(document_sources)"
            ).fetchall()
        }
    assert "license_json" in columns


def test_language_filter_uses_all_current_source_observations(tmp_path: Path) -> None:
    vault = KnowledgeVault(StorageConfig(tmp_path / "storage"))
    content = long_content()
    ingest(
        vault,
        locator="test://language/en",
        content=content,
        language="en",
    )
    ingest(
        vault,
        locator="test://language/id",
        content=content,
        language="id",
    )
    recipe = replace(qa_recipe(), input=InputSpec(languages=("id",)))

    report = TextDatasetCompiler(vault).compile(recipe)
    manifest = json.loads(Path(report.manifest_path).read_text(encoding="utf-8"))

    assert report.document_count == 1
    assert manifest["languages"] == ["en", "id"]


def test_unknown_license_does_not_erase_known_source_license(tmp_path: Path) -> None:
    vault = KnowledgeVault(StorageConfig(tmp_path / "storage"))
    locator = "test://license/preserved"
    document_id = ingest(
        vault,
        locator=locator,
        content=long_content(),
        license_info={"spdx": "CC-BY-4.0"},
    )
    ingest(vault, locator=locator, content=long_content(), license_info={})

    detail = vault.get_document(document_id)
    assert detail is not None
    assert detail["sources"][0]["license"] == {"spdx": "CC-BY-4.0"}


def test_chunk_offsets_are_exact_even_for_long_repeated_paragraphs() -> None:
    from chimera.compiler.chunking import make_chunks
    from chimera.parsers.text import normalize_text

    content = "\n\n".join(
        [f"Paragraph {index} " + ("word " * 60) for index in range(6)]
    )
    normalized = normalize_text(content)
    spec = ChunkingSpec(max_chars=300, overlap_chars=60, min_chars=40)
    chunks = make_chunks("doc-repeat", content, spec)

    assert len(chunks) > 1
    assert all(chunk.content == normalized[chunk.start_char : chunk.end_char] for chunk in chunks)
    assert all(spec.min_chars <= len(chunk.content) <= spec.max_chars for chunk in chunks)
    assert all(chunks[index].start_char > chunks[index - 1].start_char for index in range(1, len(chunks)))
    assert all(chunks[index].end_char > chunks[index - 1].end_char for index in range(1, len(chunks)))
    assert chunks[-1].end_char == len(normalized)


def test_unchanged_reingestion_keeps_source_snapshot_stable(tmp_path: Path) -> None:
    vault = KnowledgeVault(StorageConfig(tmp_path / "storage"))
    locator = "test://stable/source"
    ingest(vault, locator=locator, content=long_content())
    first = TextDatasetCompiler(vault).compile(qa_recipe())
    ingest(vault, locator=locator, content=long_content())
    second = TextDatasetCompiler(vault).compile(qa_recipe())

    assert second.source_snapshot == first.source_snapshot
    assert second.dataset_id == first.dataset_id


def test_persisted_chunk_profile_cannot_be_silently_mutated(tmp_path: Path) -> None:
    vault = KnowledgeVault(StorageConfig(tmp_path / "storage"))
    ingest(vault, locator="test://tamper", content=long_content())
    compiler = TextDatasetCompiler(vault)
    compiler.compile(qa_recipe())

    with sqlite3.connect(vault.config.database_path) as connection:
        connection.execute("UPDATE chunks SET content = 'tampered' WHERE rowid = 1")

    with pytest.raises(RuntimeError, match="immutable chunk profile"):
        compiler.compile(qa_recipe())


def test_chunking_invariants_hold_across_deterministic_random_documents() -> None:
    import random
    import string

    from chimera.compiler.chunking import make_chunks
    from chimera.parsers.text import normalize_text

    random.seed(20260802)
    for case in range(200):
        paragraphs: list[str] = []
        for _ in range(random.randint(1, 10)):
            words = [
                "".join(
                    random.choices(
                        string.ascii_letters,
                        k=random.randint(1, 12),
                    )
                )
                for _ in range(random.randint(3, 50))
            ]
            paragraphs.append(" ".join(words) + random.choice([".", "!", "?", ""]))
        content = "\n\n".join(paragraphs)
        normalized = normalize_text(content)
        max_chars = random.randint(200, 500)
        min_chars = random.randint(1, min(120, max_chars))
        spec = ChunkingSpec(
            max_chars=max_chars,
            min_chars=min_chars,
            overlap_chars=random.randint(0, max_chars - 1),
        )
        chunks = make_chunks(f"doc-random-{case}", content, spec)

        if len(normalized) < min_chars:
            assert chunks == []
            continue

        assert chunks
        assert chunks[-1].end_char == len(normalized)
        previous_start = -1
        previous_end = -1
        for chunk in chunks:
            assert chunk.content == normalized[chunk.start_char : chunk.end_char]
            assert min_chars <= len(chunk.content) <= max_chars
            assert chunk.start_char > previous_start
            assert chunk.end_char > previous_end
            previous_start = chunk.start_char
            previous_end = chunk.end_char
