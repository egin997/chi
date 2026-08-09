from __future__ import annotations

import json
from typing import Any

from chimera.compiler.multimodal.common import (
    finalize_dataset,
    license_errors,
    license_label,
    verify_asset,
)
from chimera.compiler.multimodal.recipes import (
    VisionRecipe,
    canonical_recipe,
    recipe_fingerprint,
)
from chimera.vault.deduplication import sha256_text, stable_id
from chimera.vault.repository import KnowledgeVault
from chimera.vault.sqlite import SQLiteVault


def _parse(row: Any) -> dict[str, Any]:
    payload = dict(row)
    payload["payload"] = json.loads(payload.pop("payload_json"))
    payload["license"] = json.loads(payload.pop("license_json"))
    payload["metadata"] = json.loads(payload.pop("metadata_json"))
    payload["asset_license"] = json.loads(payload.pop("asset_license_json"))
    payload["asset_metadata"] = json.loads(payload.pop("asset_metadata_json"))
    return payload


def _selected(item: dict[str, Any], recipe: VisionRecipe) -> bool:
    spec = recipe.input
    if spec.document_ids and item["document_id"] not in set(spec.document_ids):
        return False
    if spec.asset_ids and item["asset_id"] not in set(spec.asset_ids):
        return False
    if spec.annotation_ids and item["id"] not in set(spec.annotation_ids):
        return False
    language = item.get("language") or item.get("document_language") or "und"
    if spec.languages and language not in set(spec.languages):
        return False
    if spec.source_kinds and item["source_kind"] not in set(spec.source_kinds):
        return False
    return True


def _text_values(task: str, payload: dict[str, Any]) -> list[str]:
    if task == "image_captioning":
        return [payload["caption"]]
    if task == "visual_question_answering":
        return [payload["question"], payload["answer"]]
    if task == "image_text_matching":
        return [payload["text"]]
    if task == "region_description":
        return [payload["description"]]
    return [payload["instruction"], payload["response"]]


def _export(item: dict[str, Any], sample_id: str, metadata: dict[str, Any]) -> dict[str, Any]:
    base = {
        "id": sample_id,
        "task": item["task"],
        "image": {
            "asset_id": item["asset_id"],
            "path": item["asset_path"],
            "media_type": item["asset_media_type"],
            "checksum": item["asset_checksum"],
            "width": item["asset_metadata"].get("width"),
            "height": item["asset_metadata"].get("height"),
        },
        "metadata": metadata,
    }
    payload = item["payload"]
    if item["task"] == "image_captioning":
        base["caption"] = payload["caption"]
    elif item["task"] == "visual_question_answering":
        base["question"] = payload["question"]
        base["answer"] = payload["answer"]
    elif item["task"] == "image_text_matching":
        base["text"] = payload["text"]
        base["match"] = payload["match"]
    elif item["task"] == "region_description":
        base["bbox"] = payload["bbox"]
        base["description"] = payload["description"]
    else:
        base["instruction"] = payload["instruction"]
        base["response"] = payload["response"]
    return base


class VisionDatasetCompiler:
    def __init__(self, vault: KnowledgeVault) -> None:
        self.vault = vault

    def compile(self, recipe: VisionRecipe):
        recipe.validate()
        canonical = canonical_recipe(recipe)
        recipe_hash = recipe_fingerprint(recipe)
        with SQLiteVault(self.vault.config.database_path) as database:
            rows = database.vision_annotations_for_compiler(
                task=recipe.task, latest_only=recipe.input.latest_only
            )
        annotations = [item for row in rows if _selected((item := _parse(row)), recipe)]
        if not annotations:
            raise ValueError("Vision recipe input filters selected zero annotations")

        snapshot_payload = [
            {
                "annotation_id": item["id"],
                "fingerprint": item["fingerprint"],
                "asset_id": item["asset_id"],
                "asset_checksum": item["asset_checksum"],
                "source_id": item["source_id"],
            }
            for item in annotations
        ]
        snapshot = stable_id(
            "vault",
            sha256_text(
                json.dumps(
                    snapshot_payload,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
            ),
        )

        samples: list[dict[str, Any]] = []
        exports: list[dict[str, Any]] = []
        rejection_reasons: dict[str, int] = {}
        licenses: set[str] = set()
        document_ids: set[str] = set()
        asset_ids: set[str] = set()
        languages: set[str] = set()

        for item in annotations:
            errors: list[str] = []
            asset = {
                "path": item["asset_path"],
                "checksum": item["asset_checksum"],
                "size_bytes": item["asset_size_bytes"],
            }
            if recipe.validation.require_image_integrity:
                errors.extend(verify_asset(self.vault, asset))
            annotation_license = item["license"] or item["asset_license"]
            errors.extend(license_errors(annotation_license, recipe.license_policy))
            label = license_label(annotation_license)
            licenses.add(label)
            for value in _text_values(item["task"], item["payload"]):
                if len(value) < recipe.validation.min_text_chars:
                    errors.append("annotation text is shorter than validation.min_text_chars")
                if len(value) > recipe.validation.max_text_chars:
                    errors.append("annotation text exceeds validation.max_text_chars")
            if item["asset_origin"] != "raw":
                errors.append("vision training input must reference a raw image asset")
            errors = list(dict.fromkeys(errors))
            for reason in errors:
                rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1

            fingerprint = sha256_text(
                json.dumps(
                    {
                        "recipe": recipe_hash,
                        "annotation": item["fingerprint"],
                        "asset": item["asset_checksum"],
                        "errors": errors,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )
            sample_id = stable_id("sample", fingerprint)
            language = item.get("language") or item.get("document_language") or "und"
            metadata = {
                "annotation_id": item["id"],
                "document_id": item["document_id"],
                "source_id": item["source_id"],
                "source_kind": item["source_kind"],
                "source_locator": item["source_locator"],
                "language": language,
                "license": annotation_license,
                "schema_version": item["schema_version"],
            }
            stored = {
                "id": sample_id,
                "task": item["task"],
                "chunk_id": None,
                "document_id": item["document_id"],
                "asset_id": item["asset_id"],
                "annotation_id": item["id"],
                "input": {
                    "image_asset_id": item["asset_id"],
                    **(
                        {"question": item["payload"]["question"]}
                        if item["task"] == "visual_question_answering"
                        else {}
                    ),
                },
                "output": item["payload"],
                "metadata": metadata,
                "fingerprint": fingerprint,
                "valid": not errors,
                "validation": {"errors": errors},
            }
            samples.append(stored)
            if stored["valid"]:
                exports.append(_export(item, sample_id, metadata))
            document_ids.add(item["document_id"])
            asset_ids.add(item["asset_id"])
            languages.add(language)

        generated_count = len(annotations)
        valid_count = len(exports)
        validity_ratio = valid_count / generated_count
        integrity_ratio = (
            sum(1 for item in samples if item["valid"] and item["asset_id"] and item["annotation_id"])
            / valid_count
            if valid_count
            else 0.0
        )
        quality_score = round(80 * validity_ratio + 20 * integrity_ratio, 2)
        return finalize_dataset(
            vault=self.vault,
            name=recipe.name,
            task=recipe.task,
            version=recipe.version,
            recipe=canonical,
            recipe_fingerprint=recipe_hash,
            source_snapshot=snapshot,
            output_format=recipe.output.format,
            generated_count=generated_count,
            samples=samples,
            exports=exports,
            quality_score=quality_score,
            manifest_extra={
                "document_count": len(document_ids),
                "chunk_count": 0,
                "annotation_count": generated_count,
                "asset_count": len(asset_ids),
                "asset_origin": "raw",
                "languages": sorted(languages),
                "licenses": sorted(licenses),
                "quality_metrics": {
                    "validity_ratio": round(validity_ratio, 6),
                    "integrity_and_traceability_ratio": round(integrity_ratio, 6),
                    "rejection_reasons": rejection_reasons,
                    "warning": "Vision quality is not semantically or visually evaluated.",
                },
            },
        )
