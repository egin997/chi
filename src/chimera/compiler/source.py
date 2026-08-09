from __future__ import annotations

import json
from typing import Any, Protocol

from chimera.core.language import normalize_language
from chimera.vault.deduplication import sha256_text, stable_id
from chimera.vault.sqlite import SQLiteVault


class InputContract(Protocol):
    latest_only: bool
    document_ids: tuple[str, ...]
    languages: tuple[str, ...]
    media_types: tuple[str, ...]
    source_kinds: tuple[str, ...]
    metadata: dict[str, Any]


def parse_document(row: Any) -> dict[str, Any]:
    payload = dict(row)
    payload["metadata"] = json.loads(payload.pop("metadata_json"))
    payload["license"] = json.loads(payload.pop("license_json"))
    payload["source_ids"] = tuple(
        sorted(item for item in str(payload.get("source_ids") or "").split(",") if item)
    )
    payload["source_kinds"] = tuple(
        sorted(item for item in str(payload.get("source_kinds") or "").split(",") if item)
    )
    return payload


def parse_observation(row: Any) -> dict[str, Any]:
    payload = dict(row)
    payload["provenance"] = json.loads(payload.pop("provenance_json"))
    payload["license"] = json.loads(payload.pop("license_json"))
    return payload


def metadata_matches(document: dict[str, Any], expected: dict[str, Any]) -> bool:
    metadata = document["metadata"]
    return all(metadata.get(key) == value for key, value in expected.items())


def document_languages(document: dict[str, Any]) -> set[str]:
    observed = {
        normalize_language(value)
        for observation in document.get("source_observations", [])
        if isinstance((value := observation["provenance"].get("source_language")), str)
        and value.strip()
    }
    if observed:
        return observed
    return {normalize_language(str(document["language"] or "und"))}


def document_media_types(document: dict[str, Any]) -> set[str]:
    observed = {
        value.strip()
        for observation in document.get("source_observations", [])
        if isinstance((value := observation["provenance"].get("source_media_type")), str)
        and value.strip()
    }
    return observed or {document["media_type"]}


def license_label(value: dict[str, Any]) -> str:
    for key in ("spdx", "id", "name", "license"):
        item = value.get(key)
        if isinstance(item, str) and item.strip():
            return item.strip()
    return "unknown"


def document_licenses(document: dict[str, Any]) -> set[str]:
    observed = {
        license_label(observation["license"])
        for observation in document.get("source_observations", [])
    }
    known = observed - {"unknown"}
    if known:
        return known
    canonical = license_label(document["license"])
    return {canonical} if canonical != "unknown" else {"unknown"}


def select_documents(
    documents: list[dict[str, Any]], input_spec: InputContract
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    document_ids = set(input_spec.document_ids)
    languages = {normalize_language(value) for value in input_spec.languages}
    media_types = set(input_spec.media_types)
    source_kinds = set(input_spec.source_kinds)
    for document in documents:
        if document_ids and document["id"] not in document_ids:
            continue
        if languages and not languages.intersection(document_languages(document)):
            continue
        if media_types and not media_types.intersection(document_media_types(document)):
            continue
        if source_kinds and not source_kinds.intersection(document["source_kinds"]):
            continue
        if input_spec.metadata and not metadata_matches(document, input_spec.metadata):
            continue
        selected.append(document)
    return selected


def stable_observation(observation: dict[str, Any]) -> dict[str, Any]:
    provenance = observation["provenance"]
    return {
        "source_id": observation["source_id"],
        "kind": observation["kind"],
        "locator": observation["locator"],
        "license": observation["license"],
        "source_title": provenance.get("source_title"),
        "source_media_type": provenance.get("source_media_type"),
        "source_language": provenance.get("source_language"),
    }


def source_snapshot(documents: list[dict[str, Any]]) -> str:
    payload = [
        {
            "id": document["id"],
            "normalized_checksum": document["normalized_checksum"],
            "sources": [stable_observation(item) for item in document["source_observations"]],
            "languages": sorted(document_languages(document)),
            "licenses": sorted(document_licenses(document)),
        }
        for document in documents
    ]
    digest = sha256_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )
    return stable_id("vault", digest)


def load_documents(database: SQLiteVault, input_spec: InputContract) -> list[dict[str, Any]]:
    documents = [
        parse_document(row)
        for row in database.documents_for_compiler(latest_only=input_spec.latest_only)
    ]
    for document in documents:
        document["source_observations"] = [
            parse_observation(row)
            for row in database.source_observations_for_document(
                document_id=document["id"], latest_only=input_spec.latest_only
            )
        ]
        document["source_ids"] = tuple(
            item["source_id"] for item in document["source_observations"]
        )
        document["source_kinds"] = tuple(
            sorted({item["kind"] for item in document["source_observations"]})
        )
    return select_documents(documents, input_spec)
