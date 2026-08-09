from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

from chimera import __version__
from chimera.compiler import DatasetFactory, DatasetRegistry
from chimera.compiler.recipes.models import (
    ChunkingSpec,
    GenerationSpec,
    GovernanceSpec,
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

LANGUAGES: dict[str, tuple[str, str]] = {
    "id_ID": (
        "id-ID",
        "Katalog menyimpan deskripsi produk terverifikasi dan tidak menambahkan klaim yang tidak didukung sumber.",
    ),
    "en_US": (
        "en-US",
        "The catalog stores verified product descriptions and does not add claims unsupported by the source.",
    ),
    "fr_FR": (
        "fr-FR",
        "Le catalogue conserve les descriptions de produits vérifiées et n'ajoute aucune affirmation non étayée par la source.",
    ),
    "es_ES": (
        "es-ES",
        "El catálogo conserva descripciones de productos verificadas y no añade afirmaciones sin respaldo de la fuente.",
    ),
}


def personas() -> tuple[PersonaSpec, ...]:
    return (
        PersonaSpec(
            id="formal",
            system_prompt="Use a formal and precise style without adding, removing, or changing facts.",
            assistant_prefix="Answer: ",
            tags=("formal", "precise"),
            localizations={
                "id": {
                    "system_prompt": "Gunakan gaya formal dan presisi tanpa menambah, menghapus, atau mengubah fakta.",
                    "assistant_prefix": "Jawaban: ",
                },
                "fr": {
                    "system_prompt": "Utilisez un style formel et précis sans ajouter, supprimer ni modifier les faits.",
                    "assistant_prefix": "Réponse : ",
                },
                "es": {
                    "system_prompt": "Usa un estilo formal y preciso sin añadir, eliminar ni cambiar hechos.",
                    "assistant_prefix": "Respuesta: ",
                },
            },
        ),
        PersonaSpec(
            id="friendly",
            system_prompt="Use a friendly and clear style without adding, removing, or changing facts.",
            assistant_prefix="Sure — ",
            tags=("friendly", "clear"),
            localizations={
                "id": {
                    "system_prompt": "Gunakan gaya ramah dan jelas tanpa menambah, menghapus, atau mengubah fakta.",
                    "assistant_prefix": "Tentu — ",
                },
                "fr": {
                    "system_prompt": "Utilisez un style chaleureux et clair sans ajouter, supprimer ni modifier les faits.",
                    "assistant_prefix": "Bien sûr — ",
                },
                "es": {
                    "system_prompt": "Usa un estilo amable y claro sin añadir, eliminar ni cambiar hechos.",
                    "assistant_prefix": "Claro — ",
                },
            },
        ),
        PersonaSpec(
            id="concise",
            system_prompt="Use a concise direct style without adding, removing, or changing facts.",
            assistant_prefix="Key point: ",
            tags=("concise", "direct"),
            localizations={
                "id": {
                    "system_prompt": "Gunakan gaya ringkas dan langsung tanpa menambah, menghapus, atau mengubah fakta.",
                    "assistant_prefix": "Intinya: ",
                },
                "fr": {
                    "system_prompt": "Utilisez un style concis et direct sans ajouter, supprimer ni modifier les faits.",
                    "assistant_prefix": "Point clé : ",
                },
                "es": {
                    "system_prompt": "Usa un estilo conciso y directo sin añadir, eliminar ni cambiar hechos.",
                    "assistant_prefix": "Punto clave: ",
                },
            },
        ),
    )


def recipe() -> Recipe:
    return Recipe(
        name="phase3-p3.2-multilingual-persona",
        version="2.0.0a2",
        task="instruction_sft",
        input=InputSpec(metadata={"suite": "phase3-p3.2"}),
        chunking=ChunkingSpec(max_chars=700, overlap_chars=0, min_chars=40),
        generation=GenerationSpec(),
        language=LanguageSpec(
            mode="source", prompt_mode="localized_defaults", require_known=True
        ),
        personas=personas(),
        validation=ValidationSpec(
            min_user_chars=12,
            min_assistant_chars=40,
            max_user_chars=2000,
            max_assistant_chars=2000,
            require_grounding=True,
        ),
        split=SplitSpec(
            enabled=True,
            train_ratio=0.8,
            validation_ratio=0.1,
            test_ratio=0.1,
            seed="chimera-phase3-p3.2-acceptance-v1",
        ),
        governance=GovernanceSpec(manual_review="preserve"),
        output=OutputSpec(format="generic_messages"),
    )


def ingest(
    vault: KnowledgeVault,
    *,
    source_id: str,
    raw_language: str,
    content: str,
    collected_at: str,
    license_info: dict[str, str] | None,
) -> str:
    result = vault.ingest_document(
        source=Source(
            id=source_id,
            kind="phase3_p3_2_acceptance",
            locator=f"urn:chimera:p3.2:{source_id}",
            collected_at=collected_at,
        ),
        document=Document(
            id="",
            source_id=source_id,
            title=f"P3.2 {source_id}",
            content=content,
            media_type="text/plain",
            language=raw_language,
            metadata={"suite": "phase3-p3.2", "topic": "catalog"},
            provenance={"collector": "phase3-p3.2-acceptance"},
            license=license_info if license_info is not None else {},
        ),
        raw_bytes=content.encode("utf-8"),
        raw_suffix=".txt",
    )
    return result.document_id


def build(root: Path) -> dict[str, Any]:
    if root.exists():
        shutil.rmtree(root)
    vault = KnowledgeVault(StorageConfig(root / "storage"))
    unknown_docs: set[str] = set()
    changing_pairs: list[tuple[str, str]] = []
    known_independent: list[tuple[str, str, str]] = []

    # 24 independent documents per language = 96 documents.
    for raw_language, (normalized, base) in LANGUAGES.items():
        for index in range(24):
            unknown = index < 2
            document_id = ingest(
                vault,
                source_id=f"{normalized}-independent-{index:02d}",
                raw_language=raw_language,
                content=f"{base} Acceptance fixture {index:02d}.",
                collected_at=FIXED_TIME,
                license_info=None if unknown else {"spdx": "CC-BY-4.0"},
            )
            if unknown:
                unknown_docs.add(document_id)
            else:
                known_independent.append((raw_language, normalized, document_id))

    # 3 changing sources per language, two versions each = 24 documents.
    for raw_language, (normalized, base) in LANGUAGES.items():
        for index in range(3):
            source_id = f"{normalized}-changing-{index:02d}"
            first = ingest(
                vault,
                source_id=source_id,
                raw_language=raw_language,
                content=f"{base} Historical version one {index:02d}.",
                collected_at="2026-08-01T00:00:00+00:00",
                license_info={"spdx": "CC-BY-4.0"},
            )
            second = ingest(
                vault,
                source_id=source_id,
                raw_language=raw_language,
                content=f"{base} Historical version two {index:02d}.",
                collected_at="2026-08-02T00:00:00+00:00",
                license_info={"spdx": "CC-BY-4.0"},
            )
            changing_pairs.append((first, second))

    # Eight duplicate source observations on known-license documents. This must not
    # accidentally neutralize the unknown-license negative fixtures.
    for index, (raw_language, normalized, original_doc) in enumerate(known_independent[:8]):
        # Recover original normalized content through the document record.
        document = vault.get_document(original_doc)
        if document is None:
            raise RuntimeError("duplicate fixture document missing")
        duplicate = ingest(
            vault,
            source_id=f"duplicate-observer-{index:02d}",
            raw_language=raw_language,
            content=str(document["content"]),
            collected_at=FIXED_TIME,
            license_info={"spdx": "CC-BY-4.0"},
        )
        if duplicate != original_doc:
            raise RuntimeError("exact duplicate fixture did not content-address to original")

    snapshot = build_projection(vault)
    if len(snapshot["documents"]) != 120:
        raise RuntimeError(f"expected 120 snapshot documents, got {len(snapshot['documents'])}")

    report = DatasetFactory(vault, clock=lambda: FIXED_TIME).compile(
        recipe(), knowledge_snapshot=snapshot
    )
    dataset = vault.get_dataset(report.dataset_id)
    if dataset is None:
        raise RuntimeError("compiled P3.2 dataset missing from registry")
    manifest = json.loads(Path(report.manifest_path).read_text(encoding="utf-8"))
    rows = [sample for sample in dataset["samples"] if sample["valid"]]
    coverage = manifest["personas"]["coverage"]

    groups: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for sample in rows:
        groups[
            (
                str(sample["document_id"]),
                str(sample["chunk_id"]),
                int(sample["metadata"]["sample_ordinal"]),
            )
        ].append(sample)

    group_invariance = all(
        len(group) == 3
        and len({item["metadata"]["content_fingerprint"] for item in group}) == 1
        and len({item["metadata"]["knowledge_snapshot_fingerprint"] for item in group}) == 1
        and len({tuple(item["metadata"]["source_ids"]) for item in group}) == 1
        and len({tuple(item["metadata"]["source_licenses"]) for item in group}) == 1
        and len({item["metadata"]["lineage_group_id"] for item in group}) == 1
        and {item["metadata"]["persona"]["id"] for item in group}
        == {"formal", "friendly", "concise"}
        for group in groups.values()
    )

    source_versions_same_split = all(
        len(
            {
                sample["metadata"]["split"]
                for sample in rows
                if sample["document_id"] in {first, second}
            }
        )
        == 1
        for first, second in changing_pairs
    )

    manual_review_variants = [
        sample
        for sample in rows
        if sample["document_id"] in unknown_docs
    ]
    governance_invariant = (
        len(manual_review_variants) == len(unknown_docs) * 3
        and all(
            sample["metadata"]["knowledge_governance"]["manual_review_required"] is True
            for sample in manual_review_variants
        )
    )

    expected_language_counts = {normalized: 90 for normalized, _ in LANGUAGES.values()}
    expected_persona_counts = {persona.id: 120 for persona in personas()}
    expected_matrix = {
        normalized: {persona.id: 30 for persona in personas()}
        for normalized, _ in LANGUAGES.values()
    }

    checks = {
        "realistic_volume": report.document_count == 120 and report.chunk_count == 120,
        "three_persona_variants_per_content": report.sample_count == 360 and len(groups) == 120,
        "four_language_coverage": coverage["language_counts"] == expected_language_counts,
        "persona_coverage": coverage["persona_counts"] == expected_persona_counts,
        "language_persona_matrix": coverage["language_persona_matrix"] == expected_matrix,
        "language_balance": coverage["language_balance_ratio"] == 1.0,
        "persona_balance": coverage["persona_balance_ratio"] == 1.0,
        "content_invariance": coverage["content_invariance_passed"] is True and group_invariance,
        "persona_matrix_complete": coverage["persona_matrix_complete"] is True,
        "style_distinguishable": coverage["style_distinguishability_passed"] is True,
        "fidelity_labels_present": all(
            sample["metadata"]["persona"]["style_only"] is True
            and sample["metadata"]["persona"]["fidelity_labels"]
            and sample["metadata"]["persona"]["style_fingerprint"]
            for sample in rows
        ),
        "manual_review_governance_invariant": governance_invariant,
        "source_versions_same_split": source_versions_same_split,
        "split_integrity": manifest["split"]["integrity"]["passed"] is True,
        "all_splits_nonempty": all(
            int(manifest["split"]["sample_counts"][name]) > 0
            for name in ("train", "validation", "test")
        ),
        "registry_verification": DatasetRegistry(vault).verify(report.dataset_id)["status"] == "pass",
        "snapshot_lineage": manifest["knowledge_snapshot_fingerprint"] == snapshot["fingerprint"],
    }

    return {
        "dataset_id": report.dataset_id,
        "dataset_fingerprint": report.fingerprint,
        "knowledge_snapshot_fingerprint": snapshot["fingerprint"],
        "vault_source_snapshot": report.source_snapshot,
        "documents": report.document_count,
        "chunks": report.chunk_count,
        "generated": report.generated_count,
        "valid_samples": report.sample_count,
        "rejected_samples": report.rejected_count,
        "source_observations": sum(len(item["source_ids"]) for item in snapshot["documents"]),
        "source_version_pairs": len(changing_pairs),
        "exact_duplicate_source_observations": 8,
        "manual_review_documents": len(unknown_docs),
        "language_persona_coverage": coverage,
        "split_counts": manifest["split"]["sample_counts"],
        "split_integrity": manifest["split"]["integrity"],
        "checks": checks,
        "scope_note": (
            "P3.2 proves deterministic source-language prompt localization, persona/content separation, "
            "style-envelope fidelity labels, balance/coverage measurement, lineage preservation, and reproducibility. "
            "It does not claim human-rated persona quality or translation/model quality."
        ),
        "export_bytes": Path(report.export_path).read_bytes(),
        "manifest_bytes": Path(report.manifest_path).read_bytes(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    left = build(args.work_root / "left")
    right = build(args.work_root / "right")
    reproducible = {
        "dataset_id": left["dataset_id"] == right["dataset_id"],
        "dataset_fingerprint": left["dataset_fingerprint"] == right["dataset_fingerprint"],
        "knowledge_snapshot_fingerprint": left["knowledge_snapshot_fingerprint"] == right["knowledge_snapshot_fingerprint"],
        "vault_source_snapshot": left["vault_source_snapshot"] == right["vault_source_snapshot"],
        "export_byte_identical": left.pop("export_bytes") == right.pop("export_bytes"),
        "manifest_byte_identical": left.pop("manifest_bytes") == right.pop("manifest_bytes"),
    }
    right.pop("export_bytes", None)
    right.pop("manifest_bytes", None)
    passed = all(left["checks"].values()) and all(reproducible.values())
    payload = {
        "contract": "chimera.dataset_factory_p3_2_acceptance.v1",
        "version": __version__,
        "roadmap_phase": "Phase 3 — Dataset Factory 2.0",
        "milestone": "P3.2 — Multilingual + persona compilation",
        "milestone_status": "passed" if passed else "failed",
        "phase_status": "active",
        "baseline": "chimera-v2-1.2.0",
        "acceptance": left,
        "reproducibility": reproducible,
        "next_milestone": "P3.3 — Cognitive + uncertainty/recovery",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
