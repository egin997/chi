from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from chimera.compiler import DatasetFactory
from chimera.compiler.recipes import recipe_from_mapping
from chimera.compiler.recipes.models import (
    ChunkingSpec,
    GenerationSpec,
    InputSpec,
    LanguageSpec,
    OutputSpec,
    PersonaSpec,
    Recipe,
    SplitSpec,
    ValidationSpec,
)
from chimera.core.config import StorageConfig
from chimera.core.models import Document, Source
from chimera.knowledge_library import build_projection
from chimera.vault.repository import KnowledgeVault

FIXED_TIME = "2026-08-08T00:00:00+00:00"


def make_vault(root: Path) -> KnowledgeVault:
    return KnowledgeVault(StorageConfig(root / "storage"))


def ingest(vault: KnowledgeVault, *, source_id: str, language: str, content: str) -> str:
    source = Source(
        id=source_id,
        kind="p3_2_fixture",
        locator=f"urn:p3.2:{source_id}",
        collected_at=FIXED_TIME,
    )
    outcome = vault.ingest_document(
        source=source,
        document=Document(
            id="",
            source_id=source_id,
            title=f"Topic {source_id}",
            content=content,
            media_type="text/plain",
            language=language,
            metadata={"suite": "p3.2"},
            provenance={"collector": "phase3-p3.2-test"},
            license={"spdx": "CC-BY-4.0"},
        ),
        raw_bytes=content.encode("utf-8"),
        raw_suffix=".txt",
    )
    return outcome.document_id


def personas() -> tuple[PersonaSpec, ...]:
    return (
        PersonaSpec(
            id="formal",
            system_prompt="Use a formal, precise register without adding facts.",
            assistant_prefix="Answer: ",
            tags=("formal", "precise"),
            localizations={
                "id": {
                    "system_prompt": "Gunakan gaya formal dan presisi tanpa menambah fakta.",
                    "assistant_prefix": "Jawaban: ",
                },
                "fr": {"assistant_prefix": "Réponse : "},
                "es": {"assistant_prefix": "Respuesta: "},
            },
        ),
        PersonaSpec(
            id="friendly",
            system_prompt="Use a friendly, concise register without adding facts.",
            assistant_prefix="Sure — ",
            tags=("friendly", "concise"),
            localizations={
                "id": {
                    "system_prompt": "Gunakan gaya ramah dan ringkas tanpa menambah fakta.",
                    "assistant_prefix": "Tentu — ",
                },
                "fr": {"assistant_prefix": "Bien sûr — "},
                "es": {"assistant_prefix": "Claro — "},
            },
        ),
    )


def recipe(*, split: bool = False) -> Recipe:
    return Recipe(
        name="p3.2-multilingual-persona",
        version="2.0.0a2",
        task="instruction_sft",
        input=InputSpec(metadata={"suite": "p3.2"}),
        chunking=ChunkingSpec(max_chars=700, overlap_chars=0, min_chars=20),
        generation=GenerationSpec(),
        language=LanguageSpec(
            mode="source", prompt_mode="localized_defaults", require_known=True
        ),
        personas=personas(),
        validation=ValidationSpec(
            min_user_chars=8,
            min_assistant_chars=12,
            max_user_chars=2000,
            max_assistant_chars=2000,
            require_grounding=True,
        ),
        split=SplitSpec(
            enabled=split,
            train_ratio=0.6,
            validation_ratio=0.2,
            test_ratio=0.2,
            seed="p3.2-split",
        ),
        output=OutputSpec(format="generic_messages"),
    )


LANGUAGE_FIXTURES = {
    "id_ID": "Katalog menyimpan deskripsi produk yang terverifikasi dan tidak boleh menambah klaim baru.",
    "en_US": "The catalog stores verified product descriptions and must not add new claims.",
    "fr_FR": "Le catalogue conserve les descriptions de produits vérifiées sans ajouter de nouvelles affirmations.",
    "es_ES": "El catálogo conserva descripciones de productos verificadas sin añadir afirmaciones nuevas.",
}


def _build(root: Path, *, count_per_language: int = 2, split: bool = False):
    vault = make_vault(root)
    for raw_language, content in LANGUAGE_FIXTURES.items():
        for index in range(count_per_language):
            ingest(
                vault,
                source_id=f"{raw_language}-{index}",
                language=raw_language,
                content=f"{content} Fixture {index}.",
            )
    snapshot = build_projection(vault)
    report = DatasetFactory(vault, clock=lambda: FIXED_TIME).compile(
        recipe(split=split), knowledge_snapshot=snapshot
    )
    dataset = vault.get_dataset(report.dataset_id)
    assert dataset is not None
    manifest = json.loads(Path(report.manifest_path).read_text(encoding="utf-8"))
    return vault, report, dataset, manifest


def test_multilingual_persona_matrix_and_content_separation(tmp_path: Path) -> None:
    _, report, dataset, manifest = _build(tmp_path, count_per_language=2)
    valid = [sample for sample in dataset["samples"] if sample["valid"]]

    assert report.sample_count == 16
    assert {sample["metadata"]["generation_language"] for sample in valid} == {
        "id-ID",
        "en-US",
        "fr-FR",
        "es-ES",
    }
    coverage = manifest["personas"]["coverage"]
    assert coverage["language_count"] == 4
    assert coverage["persona_count"] == 2
    assert coverage["content_invariance_passed"] is True
    assert coverage["persona_matrix_complete"] is True
    assert all(
        count == 2
        for language in coverage["language_persona_matrix"].values()
        for count in language.values()
    )

    groups: dict[tuple[str, str, int], list[dict]] = {}
    for sample in valid:
        key = (
            sample["document_id"],
            sample["chunk_id"],
            sample["metadata"]["sample_ordinal"],
        )
        groups.setdefault(key, []).append(sample)
    assert len(groups) == 8
    for group in groups.values():
        assert len(group) == 2
        assert len({item["metadata"]["content_fingerprint"] for item in group}) == 1
        assert len({item["fingerprint"] for item in group}) == 2
        assert {item["metadata"]["persona"]["id"] for item in group} == {
            "formal",
            "friendly",
        }
        # Knowledge lineage/policy is invariant across style variants.
        assert len({tuple(item["metadata"]["source_ids"]) for item in group}) == 1
        assert len({tuple(item["metadata"]["source_licenses"]) for item in group}) == 1
        assert len({item["metadata"]["lineage_group_id"] for item in group}) == 1


def test_localized_prompts_and_persona_envelopes_do_not_translate_factual_core(tmp_path: Path) -> None:
    _, _, dataset, _ = _build(tmp_path, count_per_language=1)
    by_language: dict[str, list[dict]] = {}
    for sample in dataset["samples"]:
        if sample["valid"]:
            by_language.setdefault(sample["metadata"]["generation_language"], []).append(sample)

    expected_prompt_fragments = {
        "id-ID": "Jelaskan bagian",
        "en-US": "Explain part",
        "fr-FR": "Expliquez précisément",
        "es-ES": "Explica con precisión",
    }
    expected_prefixes = {
        "id-ID": {"Jawaban: ", "Tentu — "},
        "en-US": {"Answer: ", "Sure — "},
        "fr-FR": {"Réponse : ", "Bien sûr — "},
        "es-ES": {"Respuesta: ", "Claro — "},
    }
    for language, samples in by_language.items():
        assert len(samples) == 2
        for sample in samples:
            messages = [*sample["input"]["messages"], *sample["output"]["messages"]]
            user = messages[-2]["content"]
            assistant = messages[-1]["content"]
            assert expected_prompt_fragments[language] in user
            assert any(assistant.startswith(prefix) for prefix in expected_prefixes[language])
            document_core = {
                "id-ID": LANGUAGE_FIXTURES["id_ID"],
                "en-US": LANGUAGE_FIXTURES["en_US"],
                "fr-FR": LANGUAGE_FIXTURES["fr_FR"],
                "es-ES": LANGUAGE_FIXTURES["es_ES"],
            }[language]
            assert document_core in assistant


def test_persona_variants_share_split_with_their_content_and_lineage(tmp_path: Path) -> None:
    _, _, dataset, manifest = _build(tmp_path, count_per_language=6, split=True)
    groups: dict[str, list[dict]] = {}
    for sample in dataset["samples"]:
        if sample["valid"]:
            groups.setdefault(sample["document_id"], []).append(sample)
    assert len(groups) == 24
    for group in groups.values():
        assert len({sample["metadata"]["split"] for sample in group}) == 1
        assert len({sample["metadata"]["lineage_group_id"] for sample in group}) == 1
    assert manifest["split"]["integrity"]["passed"] is True


def test_p3_2_release_is_byte_reproducible_across_roots(tmp_path: Path) -> None:
    left = _build(tmp_path / "left", count_per_language=3, split=True)
    right = _build(tmp_path / "right", count_per_language=3, split=True)
    left_report, right_report = left[1], right[1]
    assert left_report.dataset_id == right_report.dataset_id
    assert left_report.fingerprint == right_report.fingerprint
    assert Path(left_report.export_path).read_bytes() == Path(right_report.export_path).read_bytes()
    assert Path(left_report.manifest_path).read_bytes() == Path(right_report.manifest_path).read_bytes()


def test_unknown_language_fails_closed_when_required(tmp_path: Path) -> None:
    vault = make_vault(tmp_path)
    ingest(
        vault,
        source_id="unknown-language",
        language="",
        content="This fixture has enough grounded content for the dataset compiler.",
    )
    snapshot = build_projection(vault)
    with pytest.raises(ValueError, match="unknown language"):
        DatasetFactory(vault, clock=lambda: FIXED_TIME).compile(
            recipe(), knowledge_snapshot=snapshot
        )


def test_duplicate_persona_prompt_contract_is_rejected() -> None:
    duplicate = PersonaSpec(id="two", system_prompt="Same style instruction")
    bad = replace(
        recipe(),
        personas=(PersonaSpec(id="one", system_prompt="Same style instruction"), duplicate),
    )
    with pytest.raises(ValueError, match="system prompts must be distinct"):
        bad.validate()


def test_recipe_loader_supports_language_and_persona_localization() -> None:
    loaded = recipe_from_mapping(
        {
            "name": "loader-p3.2",
            "version": "1",
            "task": "instruction_sft",
            "language": {
                "mode": "source",
                "prompt_mode": "localized_defaults",
                "require_known": True,
            },
            "personas": [
                {
                    "id": "formal",
                    "system_prompt": "Formal only; add no facts.",
                    "assistant_prefix": "Answer: ",
                    "tags": ["formal"],
                    "localizations": {
                        "id_ID": {
                            "system_prompt": "Formal saja; jangan tambah fakta.",
                            "assistant_prefix": "Jawaban: ",
                        }
                    },
                }
            ],
        }
    )
    assert loaded.language.prompt_mode == "localized_defaults"
    assert loaded.language.require_known is True
    assert loaded.personas[0].id == "formal"
    assert loaded.personas[0].localizations["id_ID"]["assistant_prefix"] == "Jawaban: "


def test_persona_localization_rejects_canonical_language_collision() -> None:
    bad = PersonaSpec(
        id="collision",
        system_prompt="Unique persona prompt",
        localizations={
            "id_ID": {"assistant_prefix": "A: "},
            "id-ID": {"assistant_prefix": "B: "},
        },
    )
    with pytest.raises(ValueError, match="duplicate canonical localization"):
        bad.validate()


def test_input_language_filter_uses_canonical_bcp47_tags(tmp_path: Path) -> None:
    vault = make_vault(tmp_path)
    wanted = ingest(
        vault,
        source_id="indonesian",
        language="id_ID",
        content=LANGUAGE_FIXTURES["id_ID"],
    )
    ingest(
        vault,
        source_id="english",
        language="en_US",
        content=LANGUAGE_FIXTURES["en_US"],
    )
    snapshot = build_projection(vault)
    filtered = replace(
        recipe(),
        input=InputSpec(metadata={"suite": "p3.2"}, languages=("id-ID",)),
    )
    report = DatasetFactory(vault, clock=lambda: FIXED_TIME).compile(
        filtered, knowledge_snapshot=snapshot
    )
    dataset = vault.get_dataset(report.dataset_id)
    assert dataset is not None
    assert {sample["document_id"] for sample in dataset["samples"]} == {wanted}


def test_localized_personas_that_collapse_to_same_style_fail_closed(tmp_path: Path) -> None:
    vault = make_vault(tmp_path)
    ingest(
        vault,
        source_id="style-collision",
        language="id_ID",
        content=LANGUAGE_FIXTURES["id_ID"],
    )
    snapshot = build_projection(vault)
    collapsing = replace(
        recipe(),
        personas=(
            PersonaSpec(
                id="one",
                system_prompt="Top-level one",
                localizations={"id": {"system_prompt": "Sama", "assistant_prefix": "X: "}},
            ),
            PersonaSpec(
                id="two",
                system_prompt="Top-level two",
                localizations={"id": {"system_prompt": "Sama", "assistant_prefix": "X: "}},
            ),
        ),
    )
    with pytest.raises(RuntimeError, match="indistinguishable"):
        DatasetFactory(vault, clock=lambda: FIXED_TIME).compile(
            collapsing, knowledge_snapshot=snapshot
        )
