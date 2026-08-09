from __future__ import annotations

import json
from typing import Any

from chimera import __version__
from chimera.compiler.exporters import write_json, write_jsonl
from chimera.compiler.multimodal.recipes import LicensePolicy
from chimera.compiler.service import CompilationReport
from chimera.core.models import utc_now_iso
from chimera.evaluation_vault.guard import assert_training_samples_allowed
from chimera.vault.deduplication import sha256_bytes, sha256_text, stable_id
from chimera.vault.repository import KnowledgeVault
from chimera.vault.sqlite import SQLiteVault


def license_label(value: dict[str, Any]) -> str:
    for key in ("spdx", "id", "name", "license"):
        item = value.get(key)
        if isinstance(item, str) and item.strip():
            return item.strip()
    return "unknown"


def license_errors(value: dict[str, Any], policy: LicensePolicy) -> list[str]:
    label = license_label(value)
    errors: list[str] = []
    if policy.require_known and label == "unknown":
        errors.append("license is unknown")
    if policy.allowed and label not in set(policy.allowed):
        errors.append(f"license {label!r} is not in the allowlist")
    if label in set(policy.denied):
        errors.append(f"license {label!r} is denied")
    return errors


def verify_asset(vault: KnowledgeVault, asset: dict[str, Any]) -> list[str]:
    root = vault.config.root.resolve()
    path = (root / str(asset["path"])).resolve()
    if not path.is_relative_to(root):
        return ["asset path escapes vault root"]
    if not path.is_file():
        return ["asset file is missing"]
    data = path.read_bytes()
    errors: list[str] = []
    if sha256_bytes(data) != str(asset["checksum"]):
        errors.append("asset checksum mismatch")
    if len(data) != int(asset["size_bytes"]):
        errors.append("asset size mismatch")
    return errors


def finalize_dataset(
    *,
    vault: KnowledgeVault,
    name: str,
    task: str,
    version: str,
    recipe: dict[str, Any],
    recipe_fingerprint: str,
    source_snapshot: str,
    output_format: str,
    generated_count: int,
    samples: list[dict[str, Any]],
    exports: list[dict[str, Any]],
    quality_score: float,
    manifest_extra: dict[str, Any],
) -> CompilationReport:
    valid_samples = [item for item in samples if item["valid"]]
    assert_training_samples_allowed(
        vault.config.root,
        samples,
        boundary="multimodal dataset artifact materialization",
    )
    if len(valid_samples) != len(exports):
        raise RuntimeError("Valid sample count does not match export count")
    dataset_fingerprint = sha256_text(
        json.dumps(
            {
                "recipe_fingerprint": recipe_fingerprint,
                "source_snapshot": source_snapshot,
                "compiler_version": __version__,
                "output_format": output_format,
                "samples": [
                    {
                        "id": item["id"],
                        "fingerprint": item["fingerprint"],
                        "asset_id": item.get("asset_id"),
                    }
                    for item in valid_samples
                ],
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    dataset_id = stable_id(
        "ds",
        sha256_text(
            f"{recipe_fingerprint}\0{source_snapshot}\0{output_format}\0{__version__}"
        ),
    )
    now = utc_now_iso()
    with SQLiteVault(vault.config.database_path) as database:
        existing = database.get_dataset(dataset_id)
        created_at = str(existing[0]["created_at"]) if existing else now

    derived_file = vault.config.derived_path / dataset_id / "samples.jsonl"
    export_file = vault.config.exports_path / dataset_id / f"{output_format}.jsonl"
    manifest_file = vault.config.exports_path / dataset_id / "manifest.json"
    _, derived_checksum = write_jsonl(
        derived_file,
        (
            {
                "id": item["id"],
                "task": item["task"],
                "input": item["input"],
                "output": item["output"],
                "metadata": item["metadata"],
                "fingerprint": item["fingerprint"],
                "valid": item["valid"],
                "validation": item["validation"],
            }
            for item in samples
        ),
    )
    exported_lines, export_checksum = write_jsonl(export_file, exports)
    if exported_lines != len(valid_samples):
        raise RuntimeError("Exported line count does not match valid sample count")

    rejected_count = generated_count - len(valid_samples)
    manifest = {
        "dataset_id": dataset_id,
        "name": name,
        "task": task,
        "version": version,
        "source_snapshot": source_snapshot,
        "generated_count": generated_count,
        "sample_count": len(valid_samples),
        "rejected_count": rejected_count,
        "quality_score": quality_score,
        "quality_scope": "technical_structure_integrity_and_traceability_only",
        "output_format": output_format,
        "recipe": recipe,
        "recipe_fingerprint": recipe_fingerprint,
        "compiler_version": __version__,
        "fingerprint": dataset_fingerprint,
        "created_at": created_at,
        "updated_at": now,
        "artifacts": {
            "canonical_samples": {
                "path": derived_file.relative_to(vault.config.root).as_posix(),
                "sha256": derived_checksum,
            },
            "export": {
                "path": export_file.relative_to(vault.config.root).as_posix(),
                "sha256": export_checksum,
            },
        },
        **manifest_extra,
    }
    write_json(manifest_file, manifest)

    dataset_payload = {
        "id": dataset_id,
        "name": name,
        "task": task,
        "version": version,
        "recipe": recipe,
        "recipe_fingerprint": recipe_fingerprint,
        "source_snapshot": source_snapshot,
        "output_format": output_format,
        "status": "completed" if valid_samples else "completed_empty",
        "generated_count": generated_count,
        "sample_count": len(valid_samples),
        "rejected_count": rejected_count,
        "quality_score": quality_score,
        "fingerprint": dataset_fingerprint,
        "export_path": export_file.relative_to(vault.config.root).as_posix(),
        "manifest_path": manifest_file.relative_to(vault.config.root).as_posix(),
        "created_at": created_at,
        "updated_at": now,
    }
    with SQLiteVault(vault.config.database_path) as database:
        database.store_dataset(dataset=dataset_payload, samples=samples)
        database.commit()

    return CompilationReport(
        dataset_id=dataset_id,
        status=dataset_payload["status"],
        document_count=int(manifest_extra.get("document_count", 0)),
        chunk_count=int(manifest_extra.get("chunk_count", 0)),
        generated_count=generated_count,
        sample_count=len(valid_samples),
        rejected_count=rejected_count,
        quality_score=quality_score,
        source_snapshot=source_snapshot,
        fingerprint=dataset_fingerprint,
        output_format=output_format,
        export_path=export_file.relative_to(vault.config.root).as_posix(),
        manifest_path=manifest_file.relative_to(vault.config.root).as_posix(),
    )
