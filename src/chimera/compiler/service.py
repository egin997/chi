from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Callable

from chimera import __version__
from chimera.compiler.exporters import export_payload, write_json, write_jsonl
from chimera.evaluation_vault.guard import assert_training_samples_allowed
from chimera.compiler.coverage import epistemic_coverage, language_persona_coverage, tool_trajectory_coverage
from chimera.compiler.generation import GeneratedSample, generate_samples
from chimera.compiler.lineage import bind_documents_to_snapshot, governance_errors
from chimera.compiler.materialization import materialize_chunks
from chimera.compiler.recipes import canonical_recipe, recipe_fingerprint
from chimera.compiler.recipes.models import Recipe
from chimera.compiler.source import (
    document_languages,
    document_licenses,
    load_documents,
    source_snapshot,
)
from chimera.compiler.splitting import assign_splits, lineage_groups, split_integrity
from chimera.compiler.validation import validate_sample
from chimera.core.models import utc_now_iso
from chimera.vault.deduplication import sha256_text, stable_id
from chimera.vault.repository import KnowledgeVault
from chimera.vault.sqlite import SQLiteVault


@dataclass(frozen=True, slots=True)
class CompilationReport:
    dataset_id: str
    status: str
    document_count: int
    chunk_count: int
    generated_count: int
    sample_count: int
    rejected_count: int
    quality_score: float
    source_snapshot: str
    fingerprint: str
    output_format: str
    export_path: str
    manifest_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _prompt_fingerprint(candidate: GeneratedSample) -> str:
    prompt = list(candidate.messages[:-1])
    return sha256_text(
        json.dumps(prompt, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )


def _effective_languages(document: dict[str, Any]) -> list[str]:
    frozen = document.get("knowledge_snapshot", {})
    if frozen:
        return [str(frozen.get("language") or "und")]
    return sorted(document_languages(document))


def _effective_licenses(document: dict[str, Any]) -> list[str]:
    frozen = document.get("knowledge_snapshot", {})
    if frozen:
        return sorted(str(item) for item in frozen.get("licenses", []))
    return sorted(document_licenses(document))


class TextDatasetCompiler:
    def __init__(
        self, vault: KnowledgeVault, *, clock: Callable[[], str] = utc_now_iso
    ) -> None:
        self.vault = vault
        self.clock = clock

    def compile(
        self, recipe: Recipe, *, knowledge_snapshot: dict[str, Any] | None = None
    ) -> CompilationReport:
        recipe.validate()
        canonical = canonical_recipe(recipe)
        recipe_hash = recipe_fingerprint(recipe)

        with SQLiteVault(self.vault.config.database_path) as database:
            documents = load_documents(database, recipe.input)
            if knowledge_snapshot is not None:
                documents = bind_documents_to_snapshot(documents, knowledge_snapshot)
            if not documents:
                raise ValueError("Recipe input filters selected zero documents")
            if recipe.task in {"cognitive_sft", "tool_sft"}:
                loaded_ids = {str(document["id"]) for document in documents}
                probes = recipe.cognitive.probes if recipe.task == "cognitive_sft" else recipe.tool_use.probes
                missing_anchors = sorted({
                    probe.anchor_document_id for probe in probes
                    if probe.anchor_document_id not in loaded_ids
                })
                if missing_anchors:
                    label = "cognitive" if recipe.task == "cognitive_sft" else "tool-use"
                    raise ValueError(
                        f"{label} probe anchor documents were excluded by recipe input filters: "
                        + ", ".join(missing_anchors)
                    )
            if recipe.language.require_known:
                unknown_language_documents = [
                    str(document["id"])
                    for document in documents
                    if _effective_languages(document) == ["und"]
                ]
                if unknown_language_documents:
                    raise ValueError(
                        "recipe.language.require_known=true but documents have unknown language: "
                        + ", ".join(sorted(unknown_language_documents))
                    )

            knowledge_snapshot_fingerprint = (
                str(knowledge_snapshot["fingerprint"]) if knowledge_snapshot is not None else None
            )
            snapshot = source_snapshot(documents)
            group_ids = lineage_groups(documents)
            assignments = (
                assign_splits(documents, recipe.split) if recipe.split.enabled else {}
            )
            profile_id, chunks = materialize_chunks(database, documents, recipe.chunking)
            document_by_id = {document["id"]: document for document in documents}

            generated_count = 0
            duplicate_count = 0
            seen_fingerprints: set[str] = set()
            pending: list[dict[str, Any]] = []

            for chunk in chunks:
                document = document_by_id[str(chunk["document_id"])]
                generated = generate_samples(
                    recipe=recipe,
                    recipe_fingerprint=recipe_hash,
                    chunk=chunk,
                    document=document,
                    knowledge_snapshot=knowledge_snapshot,
                )
                generated_count += len(generated)
                for candidate in generated:
                    if candidate.fingerprint in seen_fingerprints:
                        duplicate_count += 1
                        continue
                    seen_fingerprints.add(candidate.fingerprint)
                    validation = validate_sample(candidate, recipe.validation)
                    frozen = document.get("knowledge_snapshot", {})
                    source_languages = _effective_languages(document)
                    source_licenses = _effective_licenses(document)
                    split_assignment = assignments.get(str(document["id"]))
                    metadata = {
                        **candidate.sample.metadata,
                        "source_ids": list(document["source_ids"]),
                        "source_kinds": list(document["source_kinds"]),
                        "source_languages": source_languages,
                        "source_licenses": source_licenses,
                        "knowledge_snapshot_fingerprint": knowledge_snapshot_fingerprint,
                        "knowledge_governance": dict(frozen.get("governance", {})),
                        "knowledge_asset_ids": list(frozen.get("asset_ids", [])),
                        "lineage_group_id": group_ids[str(document["id"])],
                        "split": split_assignment.split if split_assignment else "unsplit",
                    }
                    policy_errors = governance_errors(document, recipe.governance)
                    pending.append(
                        {
                            "candidate": candidate,
                            "prompt_fingerprint": _prompt_fingerprint(candidate),
                            "assistant_fingerprint": sha256_text(
                                candidate.messages[-1]["content"]
                            ),
                            "errors": [*validation.errors, *policy_errors],
                            "metadata": metadata,
                        }
                    )

            if generated_count == 0:
                raise ValueError("Recipe generation produced zero samples")

            prompt_outputs: dict[str, set[str]] = {}
            for item in pending:
                prompt_outputs.setdefault(item["prompt_fingerprint"], set()).add(
                    item["assistant_fingerprint"]
                )
            conflicting_prompts = {
                prompt for prompt, outputs in prompt_outputs.items() if len(outputs) > 1
            }
            conflict_error = "identical prompt has conflicting assistant outputs"
            for item in pending:
                if item["prompt_fingerprint"] in conflicting_prompts:
                    item["errors"].append(conflict_error)

            unique_samples: list[dict[str, Any]] = []
            valid_exports: list[dict[str, Any]] = []
            rejection_reasons: dict[str, int] = {}
            for item in pending:
                candidate = item["candidate"]
                errors = list(dict.fromkeys(item["errors"]))
                for reason in errors:
                    rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1
                messages = [dict(message) for message in candidate.messages]
                stored = {
                    "id": candidate.sample.id,
                    "task": candidate.sample.task,
                    "chunk_id": candidate.sample.metadata["chunk_id"],
                    "document_id": candidate.sample.metadata["document_id"],
                    "input": candidate.sample.input,
                    "output": candidate.sample.output,
                    "messages": messages,
                    "metadata": item["metadata"],
                    "fingerprint": candidate.fingerprint,
                    "valid": not errors,
                    "validation": {"errors": errors},
                }
                unique_samples.append(stored)
                if stored["valid"]:
                    valid_exports.append(export_payload(stored, recipe.output.format))

            language_persona_report = language_persona_coverage(
                unique_samples,
                expected_personas=tuple(persona.id for persona in recipe.personas),
            )
            epistemic_report = epistemic_coverage(unique_samples)
            tool_report = tool_trajectory_coverage(unique_samples)
            if recipe.task == "cognitive_sft" and not epistemic_report["decision_invariance_passed"]:
                raise RuntimeError(
                    "Cognitive decision invariance failed; persona variants changed epistemic decisions"
                )
            if recipe.task == "tool_sft":
                if not tool_report["persona_decision_invariance_passed"]:
                    raise RuntimeError(
                        "Tool trajectory invariance failed; persona variants changed tool decisions"
                    )
                if not tool_report["grounding_passed"]:
                    raise RuntimeError("Tool trajectory grounding failed")
                if not tool_report["schema_validation_passed"]:
                    raise RuntimeError("Tool trajectory schema validation failed")
                if not tool_report["leakage_safe_trace_passed"]:
                    raise RuntimeError("Tool trajectory contains forbidden hidden-reasoning fields")
            if recipe.personas and not language_persona_report["content_invariance_passed"]:
                raise RuntimeError(
                    "Persona content invariance failed; style variants changed factual content identity"
                )
            if recipe.personas and not language_persona_report["style_distinguishability_passed"]:
                raise RuntimeError(
                    "Persona style profiles collapse to indistinguishable resolved surfaces"
                )

            split_report = split_integrity(unique_samples)
            if recipe.split.enabled and not split_report["passed"]:
                raise RuntimeError("Dataset split integrity failed; lineage leakage detected")

            sample_count = len(valid_exports)
            rejected_count = generated_count - sample_count
            uniqueness_ratio = len(unique_samples) / generated_count
            validity_ratio = sample_count / generated_count
            traceability_ratio = (
                sum(
                    1
                    for sample in unique_samples
                    if sample["valid"]
                    and sample["document_id"]
                    and sample["chunk_id"]
                    and sample["metadata"]["source_ids"]
                )
                / sample_count
                if sample_count
                else 0.0
            )
            quality_score = round(
                60 * validity_ratio + 20 * uniqueness_ratio + 20 * traceability_ratio,
                2,
            )

            fingerprint_payload = {
                "recipe_fingerprint": recipe_hash,
                "source_snapshot": snapshot,
                "knowledge_snapshot_fingerprint": knowledge_snapshot_fingerprint,
                "compiler_version": __version__,
                "output_format": recipe.output.format,
                "samples": [
                    {
                        "id": sample["id"],
                        "fingerprint": sample["fingerprint"],
                        "split": sample["metadata"]["split"],
                        "lineage_group_id": sample["metadata"]["lineage_group_id"],
                        "generation_language": sample["metadata"].get("generation_language"),
                        "content_fingerprint": sample["metadata"].get("content_fingerprint"),
                        "persona_id": sample["metadata"].get("persona", {}).get("id"),
                        "persona_style_fingerprint": sample["metadata"].get("persona", {}).get("style_fingerprint"),
                        "epistemic_fingerprint": sample["metadata"].get("epistemic", {}).get("fingerprint") if isinstance(sample["metadata"].get("epistemic"), dict) else None,
                        "tool_trajectory_fingerprint": sample["metadata"].get("tool_trajectory", {}).get("fingerprint") if isinstance(sample["metadata"].get("tool_trajectory"), dict) else None,
                    }
                    for sample in unique_samples
                    if sample["valid"]
                ],
            }
            dataset_fingerprint = sha256_text(
                json.dumps(
                    fingerprint_payload,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )
            dataset_id = stable_id(
                "ds",
                sha256_text(
                    f"{recipe_hash}\0{snapshot}\0{knowledge_snapshot_fingerprint or ''}\0"
                    f"{recipe.output.format}\0{__version__}"
                ),
            )
            existing_dataset = database.get_dataset(dataset_id)
            now = self.clock()
            created_at = (
                str(existing_dataset[0]["created_at"])
                if existing_dataset is not None
                else now
            )

            assert_training_samples_allowed(
                self.vault.config.root,
                unique_samples,
                boundary="text dataset artifact materialization",
            )
            derived_file = self.vault.config.derived_path / dataset_id / "samples.jsonl"
            export_file = (
                self.vault.config.exports_path
                / dataset_id
                / f"{recipe.output.format}.jsonl"
            )
            manifest_file = self.vault.config.exports_path / dataset_id / "manifest.json"
            _, derived_checksum = write_jsonl(
                derived_file,
                (
                    {
                        "id": sample["id"],
                        "task": sample["task"],
                        "input": sample["input"],
                        "output": sample["output"],
                        "metadata": sample["metadata"],
                        "fingerprint": sample["fingerprint"],
                        "valid": sample["valid"],
                        "validation": sample["validation"],
                    }
                    for sample in unique_samples
                ),
            )
            exported_lines, export_checksum = write_jsonl(export_file, valid_exports)
            if exported_lines != sample_count:
                raise RuntimeError("Exported line count does not match valid sample count")

            split_files: dict[str, dict[str, Any]] = {}
            if recipe.split.enabled:
                for split_name in ("train", "validation", "test"):
                    split_path = (
                        self.vault.config.exports_path
                        / dataset_id
                        / "splits"
                        / f"{split_name}.{recipe.output.format}.jsonl"
                    )
                    rows = [
                        export_payload(sample, recipe.output.format)
                        for sample in unique_samples
                        if sample["valid"] and sample["metadata"]["split"] == split_name
                    ]
                    count, checksum = write_jsonl(split_path, rows)
                    split_files[split_name] = {
                        "path": split_path.relative_to(self.vault.config.root).as_posix(),
                        "sha256": checksum,
                        "sample_count": count,
                    }

            languages = sorted(
                set().union(*(_effective_languages(document) for document in documents))
            )
            licenses = sorted(
                set().union(*(_effective_licenses(document) for document in documents))
            )
            source_kinds = sorted(
                {
                    observation["kind"]
                    for document in documents
                    for observation in document["source_observations"]
                }
            )
            source_count = len(
                {
                    observation["source_id"]
                    for document in documents
                    for observation in document["source_observations"]
                }
            )
            manifest = {
                "dataset_id": dataset_id,
                "name": recipe.name,
                "task": recipe.task,
                "version": recipe.version,
                "source_snapshot": snapshot,
                "knowledge_snapshot_fingerprint": knowledge_snapshot_fingerprint,
                "source_count": source_count,
                "source_kinds": source_kinds,
                "document_count": len(documents),
                "chunk_count": len(chunks),
                "generated_count": generated_count,
                "sample_count": sample_count,
                "rejected_count": rejected_count,
                "languages": languages,
                "licenses": licenses,
                "quality_score": quality_score,
                "quality_metrics": {
                    "scope": "technical_structure_only",
                    "validity_ratio": round(validity_ratio, 6),
                    "uniqueness_ratio": round(uniqueness_ratio, 6),
                    "traceability_ratio": round(traceability_ratio, 6),
                    "duplicate_rejections": duplicate_count,
                    "conflicting_prompt_groups": len(conflicting_prompts),
                    "rejection_reasons": rejection_reasons,
                    "split_integrity": split_report,
                    "language_persona": language_persona_report,
                    "epistemic": epistemic_report,
                    "tool_trajectory": tool_report,
                    "warning": (
                        "This score measures structural validity, uniqueness, and traceability; "
                        "it is not a human judgment of semantic quality."
                    ),
                },
                "split": {
                    **asdict(recipe.split),
                    "integrity": split_report,
                    "sample_counts": {
                        name: int(info["sample_count"]) for name, info in split_files.items()
                    },
                },
                "language": {
                    **asdict(recipe.language),
                    "observed": language_persona_report["language_counts"],
                },
                "cognitive": {
                    "configured": recipe.cognitive.enabled,
                    "probe_count": len(recipe.cognitive.probes),
                    "coverage": epistemic_report,
                    "decision_contract": "snapshot-evidence-epistemic-v1",
                    "scope_note": (
                        "Epistemic labels and recovery actions are deterministic evidence-policy decisions; "
                        "the compact reason codes are not hidden chain-of-thought."
                    ),
                },
                "tool_use": {
                    "configured": recipe.tool_use.enabled,
                    "probe_count": len(recipe.tool_use.probes),
                    "tool_count": len(recipe.tool_use.tools),
                    "retry_limit": recipe.tool_use.retry_limit,
                    "coverage": tool_report,
                    "trajectory_contract": "bounded-tool-events-v1",
                    "scope_note": (
                        "Tool trajectories contain structured schema/call/result/error/retry/fallback events only; "
                        "they do not contain hidden chain-of-thought or scratchpad text."
                    ),
                },
                "personas": {
                    "configured": [persona.id for persona in recipe.personas],
                    "coverage": language_persona_report,
                    "content_separation_contract": "persona-style-envelope-v1",
                },
                "governance": asdict(recipe.governance),
                "lineage": {
                    "parent_knowledge_snapshot": knowledge_snapshot_fingerprint,
                    "vault_source_snapshot": snapshot,
                    "grouping": "shared-source connected components",
                    "lineage_group_count": len(set(group_ids.values())),
                },
                "output_format": recipe.output.format,
                "chatml_profile": (
                    "chatml-messages-v1" if recipe.output.format == "chatml" else None
                ),
                "created_at": created_at,
                "updated_at": now,
                "compiler_version": __version__,
                "recipe_fingerprint": recipe_hash,
                "chunk_profile": {"id": profile_id, **asdict(recipe.chunking)},
                "recipe": canonical,
                "fingerprint": dataset_fingerprint,
                "files": {
                    "canonical_samples": {
                        "path": derived_file.relative_to(self.vault.config.root).as_posix(),
                        "sha256": derived_checksum,
                    },
                    "export": {
                        "path": export_file.relative_to(self.vault.config.root).as_posix(),
                        "sha256": export_checksum,
                    },
                    "splits": split_files,
                },
            }
            write_json(manifest_file, manifest)

            database.store_dataset(
                dataset={
                    "id": dataset_id,
                    "name": recipe.name,
                    "task": recipe.task,
                    "version": recipe.version,
                    "recipe": canonical,
                    "recipe_fingerprint": recipe_hash,
                    "source_snapshot": snapshot,
                    "output_format": recipe.output.format,
                    "status": "completed" if sample_count else "completed_empty",
                    "generated_count": generated_count,
                    "sample_count": sample_count,
                    "rejected_count": rejected_count,
                    "quality_score": quality_score,
                    "fingerprint": dataset_fingerprint,
                    "export_path": export_file.relative_to(self.vault.config.root).as_posix(),
                    "manifest_path": manifest_file.relative_to(self.vault.config.root).as_posix(),
                    "created_at": created_at,
                    "updated_at": now,
                },
                samples=unique_samples,
            )
            database.commit()

        return CompilationReport(
            dataset_id=dataset_id,
            status="completed" if sample_count else "completed_empty",
            document_count=len(documents),
            chunk_count=len(chunks),
            generated_count=generated_count,
            sample_count=sample_count,
            rejected_count=rejected_count,
            quality_score=quality_score,
            source_snapshot=snapshot,
            fingerprint=dataset_fingerprint,
            output_format=recipe.output.format,
            export_path=str(export_file),
            manifest_path=str(manifest_file),
        )
