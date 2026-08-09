from __future__ import annotations

import json
from typing import Any

from chimera.compiler.materialization import materialize_chunks
from chimera.compiler.multimodal.common import (
    finalize_dataset,
    license_errors,
    license_label,
    verify_asset,
)
from chimera.compiler.multimodal.recipes import (
    TTSRecipe,
    canonical_recipe,
    recipe_fingerprint,
)
from chimera.compiler.multimodal.tts_engine import (
    PiperTTSEngine,
    SidecarTTSEngine,
    TTSEngine,
)
from chimera.compiler.source import (
    document_languages,
    document_licenses,
    load_documents,
    source_snapshot,
)
from chimera.parsers.audio import probe_audio
from chimera.vault.deduplication import sha256_text, stable_id
from chimera.vault.repository import KnowledgeVault
from chimera.vault.sqlite import SQLiteVault


def _resolve(base_dir, value: str):
    from pathlib import Path

    path = Path(value)
    return path if path.is_absolute() else base_dir / path


def build_tts_engine(recipe: TTSRecipe) -> TTSEngine:
    generation = recipe.generation
    if generation.engine == "sidecar":
        assert generation.manifest is not None
        return SidecarTTSEngine(_resolve(recipe.base_dir, generation.manifest))
    assert generation.model is not None
    executable = generation.executable
    executable_path = _resolve(recipe.base_dir, executable)
    if executable_path.is_file():
        executable = str(executable_path)
    return PiperTTSEngine(
        model_path=_resolve(recipe.base_dir, generation.model),
        executable=executable,
        voice_id=generation.voice_id,
        speaker_id=generation.speaker_id,
        options=generation.options,
        output_license=generation.output_license,
    )


def _cached_asset(database: SQLiteVault, *, chunk_id: str, recipe_hash: str, generator_hash: str):
    row = database.find_derived_asset(
        parent_chunk_id=chunk_id,
        recipe_fingerprint=recipe_hash,
        generator_fingerprint=generator_hash,
    )
    if row is None:
        return None
    payload = dict(row)
    payload["metadata"] = json.loads(payload.pop("lineage_metadata_json"))
    payload["representation_metadata"] = json.loads(
        payload.pop("representation_metadata_json")
    )
    payload["license"] = json.loads(payload.pop("license_json"))
    payload["generator"] = json.loads(payload.pop("generator_json"))
    payload["lineage_license"] = json.loads(payload.pop("lineage_license_json"))
    return payload


def _audio_errors(metadata: dict[str, Any], recipe: TTSRecipe) -> list[str]:
    validation = recipe.validation
    errors: list[str] = []
    duration = metadata.get("duration_ms")
    sample_rate = metadata.get("sample_rate_hz")
    channels = metadata.get("channels")
    if not isinstance(duration, int):
        errors.append("audio duration is unavailable")
    elif duration < validation.min_duration_ms or duration > validation.max_duration_ms:
        errors.append("audio duration is outside the configured range")
    if not isinstance(sample_rate, int):
        errors.append("audio sample rate is unavailable")
    elif not validation.min_sample_rate_hz <= sample_rate <= validation.max_sample_rate_hz:
        errors.append("audio sample rate is outside the configured range")
    if not isinstance(channels, int):
        errors.append("audio channel count is unavailable")
    elif channels not in validation.allowed_channels:
        errors.append("audio channel count is not allowed")
    return errors


class TTSDatasetCompiler:
    def __init__(self, vault: KnowledgeVault) -> None:
        self.vault = vault

    def compile(self, recipe: TTSRecipe, engine: TTSEngine | None = None):
        recipe.validate()
        selected_engine = engine or build_tts_engine(recipe)
        canonical = canonical_recipe(recipe)
        base_recipe_hash = recipe_fingerprint(recipe)
        effective_recipe_hash = sha256_text(
            f"{base_recipe_hash}\0{selected_engine.fingerprint}"
        )

        with SQLiteVault(self.vault.config.database_path) as database:
            documents = load_documents(database, recipe.input)
            if not documents:
                raise ValueError("TTS recipe input filters selected zero documents")
            vault_snapshot = source_snapshot(documents)
            _, chunks = materialize_chunks(database, documents, recipe.chunking)
        chunks.sort(key=lambda item: (str(item["document_id"]), int(item["ordinal"])))
        if recipe.generation.max_samples is not None:
            chunks = chunks[: recipe.generation.max_samples]
        document_by_id = {document["id"]: document for document in documents}

        samples: list[dict[str, Any]] = []
        exports: list[dict[str, Any]] = []
        rejection_reasons: dict[str, int] = {}
        asset_ids: set[str] = set()
        output_licenses: set[str] = set()
        cache_hits = 0

        for chunk in chunks:
            document = document_by_id[str(chunk["document_id"])]
            errors: list[str] = []
            text = str(chunk["content"])
            if len(text) > recipe.validation.max_text_chars:
                errors.append("text exceeds validation.max_text_chars")
            source_licenses = sorted(document_licenses(document))
            for label in source_licenses:
                errors.extend(license_errors({"spdx": label} if label != "unknown" else {}, recipe.license_policy))

            generator_hash = sha256_text(
                f"{selected_engine.fingerprint}\0{chunk['checksum']}"
            )
            with SQLiteVault(self.vault.config.database_path) as database:
                asset = _cached_asset(
                    database,
                    chunk_id=str(chunk["id"]),
                    recipe_hash=effective_recipe_hash,
                    generator_hash=generator_hash,
                )
            voice: dict[str, Any] = {}
            engine_descriptor = selected_engine.descriptor
            if asset is not None:
                cache_hits += 1
                errors.extend(verify_asset(self.vault, asset))
                voice = dict(asset["metadata"].get("voice", {}))
                audio_metadata = dict(asset["metadata"].get("audio", {}))
            elif errors:
                audio_metadata = {}
            else:
                try:
                    result = selected_engine.synthesize(text)
                    from tempfile import NamedTemporaryFile
                    from pathlib import Path

                    with NamedTemporaryFile(suffix=result.suffix, delete=False) as temporary:
                        temporary.write(result.audio)
                        temporary_path = Path(temporary.name)
                    try:
                        probed = probe_audio(temporary_path)
                    finally:
                        temporary_path.unlink(missing_ok=True)
                    audio_metadata = {**result.metadata, **probed}
                    voice = dict(result.voice)
                    output_license = result.license or recipe.generation.output_license
                    errors.extend(license_errors(output_license, recipe.license_policy))
                    errors.extend(_audio_errors(audio_metadata, recipe))
                    if not errors:
                        asset = self.vault.persist_derived_asset(
                            data=result.audio,
                            suffix=result.suffix,
                            kind="audio",
                            media_type=result.media_type,
                            metadata={
                                "derivation": "tts",
                                "voice": voice,
                                "audio": audio_metadata,
                                "text_checksum": str(chunk["checksum"]),
                            },
                            license_info=output_license,
                            parent_document_id=str(chunk["document_id"]),
                            parent_chunk_id=str(chunk["id"]),
                            recipe_fingerprint=effective_recipe_hash,
                            generator_fingerprint=generator_hash,
                            generator=result.engine,
                        )
                    engine_descriptor = result.engine
                except Exception as exc:
                    audio_metadata = {}
                    errors.append(f"TTS generation failed: {exc}")
            if asset is not None:
                output_license = asset.get("license", {})
                output_licenses.add(license_label(output_license))
                errors.extend(license_errors(output_license, recipe.license_policy))
                errors.extend(_audio_errors(audio_metadata, recipe))
                asset_ids.add(str(asset["id"]))

            errors = list(dict.fromkeys(errors))
            for reason in errors:
                rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1
            sample_fingerprint = sha256_text(
                json.dumps(
                    {
                        "recipe": effective_recipe_hash,
                        "chunk": chunk["id"],
                        "asset": asset["checksum"] if asset else None,
                        "errors": errors,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )
            sample_id = stable_id("sample", sample_fingerprint)
            metadata = {
                "source_ids": list(document["source_ids"]),
                "source_kinds": list(document["source_kinds"]),
                "source_languages": sorted(document_languages(document)),
                "source_licenses": source_licenses,
                "voice": voice,
                "engine": engine_descriptor,
                "audio": audio_metadata,
            }
            stored = {
                "id": sample_id,
                "task": recipe.task,
                "chunk_id": str(chunk["id"]),
                "document_id": str(chunk["document_id"]),
                "asset_id": str(asset["id"]) if asset else None,
                "annotation_id": None,
                "input": {"text": text},
                "output": {
                    "audio_asset_id": str(asset["id"]) if asset else None,
                    "audio_path": str(asset["path"]) if asset else None,
                },
                "metadata": metadata,
                "fingerprint": sample_fingerprint,
                "valid": not errors and asset is not None,
                "validation": {"errors": errors},
            }
            samples.append(stored)
            if stored["valid"]:
                exports.append(
                    {
                        "id": sample_id,
                        "task": recipe.task,
                        "text": text,
                        "audio": {
                            "asset_id": asset["id"],
                            "path": asset["path"],
                            "media_type": asset["media_type"],
                            "checksum": asset["checksum"],
                            **audio_metadata,
                        },
                        "voice": voice,
                        "metadata": metadata,
                    }
                )

        generated_count = len(chunks)
        valid_count = len(exports)
        validity_ratio = valid_count / generated_count if generated_count else 0.0
        traceability_ratio = (
            sum(
                1
                for item in samples
                if item["valid"] and item["chunk_id"] and item["document_id"] and item["asset_id"]
            )
            / valid_count
            if valid_count
            else 0.0
        )
        quality_score = round(80 * validity_ratio + 20 * traceability_ratio, 2)
        runtime_recipe = {
            **canonical,
            "runtime": {
                "engine": selected_engine.descriptor,
                "engine_fingerprint": selected_engine.fingerprint,
                "effective_recipe_fingerprint": effective_recipe_hash,
            },
        }
        return finalize_dataset(
            vault=self.vault,
            name=recipe.name,
            task=recipe.task,
            version=recipe.version,
            recipe=runtime_recipe,
            recipe_fingerprint=effective_recipe_hash,
            source_snapshot=vault_snapshot,
            output_format=recipe.output.format,
            generated_count=generated_count,
            samples=samples,
            exports=exports,
            quality_score=quality_score,
            manifest_extra={
                "document_count": len(documents),
                "chunk_count": len(chunks),
                "asset_count": len(asset_ids),
                "asset_origin": "derived",
                "source_languages": sorted(
                    set().union(*(document_languages(item) for item in documents))
                ),
                "source_licenses": sorted(
                    set().union(*(document_licenses(item) for item in documents))
                ),
                "output_licenses": sorted(output_licenses),
                "engine": selected_engine.descriptor,
                "engine_fingerprint": selected_engine.fingerprint,
                "cache_hits": cache_hits,
                "quality_metrics": {
                    "validity_ratio": round(validity_ratio, 6),
                    "traceability_ratio": round(traceability_ratio, 6),
                    "rejection_reasons": rejection_reasons,
                    "warning": "TTS quality is not perceptually or linguistically evaluated.",
                },
            },
        )
