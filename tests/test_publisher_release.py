from __future__ import annotations

import json
from pathlib import Path

import pytest

from chimera.core.config import StorageConfig
from chimera.publisher import FakeProvider, PublicationPipeline
from chimera.publisher.models import GeneratedSection, OutlinePlan
from chimera.publisher.provider import OpenAICompatibleProvider, provider_from_environment
from chimera.publisher.retrieval import RetrievedEvidence
from chimera.publisher.verification import match_claim_to_evidence


def _response(content: str) -> dict[str, object]:
    return {"choices": [{"message": {"content": content}}]}


def test_openai_compatible_provider_retries_invalid_json_without_leaking_key() -> None:
    calls: list[dict[str, object]] = []

    def transport(url, headers, payload, timeout):
        calls.append({"url": url, "headers": headers, "payload": payload, "timeout": timeout})
        if len(calls) == 1:
            return _response("not-json")
        return _response(
            json.dumps(
                {
                    "chapters": [
                        {
                            "order": 1,
                            "title": "Bab 1",
                            "objective": "Menjelaskan dasar",
                            "section_titles": ["Dasar"],
                            "required_topics": ["dasar"],
                        }
                    ]
                }
            )
        )

    provider = OpenAICompatibleProvider(
        base_url="https://llm.example/v1",
        api_key="super-secret-key",
        model="example-model",
        max_retries=1,
        transport=transport,
    )
    result = provider.generate_structured(
        schema=OutlinePlan,
        system_prompt="Plan",
        user_prompt=json.dumps({"recipe_id": "r1"}),
        context=[],
        temperature=0.3,
    )
    assert result.chapters[0].title == "Bab 1"
    assert len(calls) == 2
    assert calls[0]["url"] == "https://llm.example/v1/chat/completions"
    assert "super-secret-key" not in json.dumps(provider.descriptor)
    assert "super-secret-key" not in provider.fingerprint


def test_provider_factory_requires_explicit_production_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("CHIMERA_LLM_BASE_URL", "CHIMERA_LLM_API_KEY", "CHIMERA_LLM_MODEL"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(ValueError, match="missing environment variables"):
        provider_from_environment("openai-compatible")


def test_numeric_claim_verification_rejects_number_not_present_in_evidence() -> None:
    from chimera.publisher.models import EvidenceReference

    evidence = (
        RetrievedEvidence(
            reference=EvidenceReference(
                source_id="s1",
                document_id="d1",
                chunk_id="c1",
                license_id="internal",
                relevance_score=1.0,
            ),
            content="Penjualan meningkat 12% dibanding periode sebelumnya.",
        ),
    )
    match = match_claim_to_evidence("Penjualan meningkat 99% dibanding periode sebelumnya.", evidence)
    assert match.numeric_claim is True
    assert match.numeric_evidence_match is False
    assert match.verification_status == "numeric_mismatch"
    assert match.chunk_ids == ()


def test_structured_section_schema_rejects_empty_claims() -> None:
    responses = iter([_response(json.dumps({"content": "Isi", "claims": []}))])

    provider = OpenAICompatibleProvider(
        base_url="https://llm.example/v1",
        api_key="secret",
        model="example-model",
        max_retries=0,
        transport=lambda *args: next(responses),
    )
    with pytest.raises(ValueError, match="GeneratedSection"):
        provider.generate_structured(
            schema=GeneratedSection,
            system_prompt="Write",
            user_prompt=json.dumps({"section_title": "A"}),
            context=["Evidence"],
        )


def test_publication_quality_default_is_commercially_stricter() -> None:
    from chimera.publisher.recipe import recipe_from_mapping

    recipe = recipe_from_mapping(
        {
            "kind": "publication",
            "id": "quality-default",
            "title": "Quality",
            "language": "id",
            "audience": "reader",
            "objective": "test",
        }
    )
    assert recipe.minimum_publication_quality_score == 85.0


def test_negated_claim_does_not_match_positive_evidence() -> None:
    from chimera.publisher.models import EvidenceReference

    evidence = (
        RetrievedEvidence(
            reference=EvidenceReference(
                source_id="s1",
                document_id="d1",
                chunk_id="c1",
                license_id="internal",
                relevance_score=1.0,
            ),
            content="Template balasan membantu seller menjaga konsistensi. Informasi harus diverifikasi sebelum dikirim.",
        ),
    )
    match = match_claim_to_evidence("Template balasan tidak membantu seller menjaga konsistensi.", evidence)
    assert match.chunk_ids == ()
    assert match.verification_status == "insufficient_evidence"


def test_commercial_publication_rejects_noncommercial_source_license() -> None:
    from chimera.publisher.licensing import license_allowed_for_output
    from chimera.publisher.recipe import recipe_from_mapping

    recipe = recipe_from_mapping(
        {
            "kind": "publication",
            "id": "commercial-license",
            "title": "License",
            "language": "id",
            "audience": "reader",
            "objective": "test",
            "policy": {
                "license": {
                    "allowed": ["CC-BY-NC-4.0"],
                    "commercial_use": True,
                }
            },
        }
    )
    allowed, reason = license_allowed_for_output("CC-BY-NC-4.0", recipe)
    assert allowed is False
    assert "commercial" in reason


def test_share_alike_requires_matching_output_license() -> None:
    from chimera.publisher.licensing import build_license_report
    from chimera.publisher.models import EvidenceReference
    from chimera.publisher.recipe import recipe_from_mapping

    recipe = recipe_from_mapping(
        {
            "kind": "publication",
            "id": "share-alike",
            "title": "Share alike",
            "language": "id",
            "audience": "reader",
            "objective": "test",
            "policy": {
                "license": {
                    "allowed": ["CC-BY-SA-4.0"],
                    "commercial_use": True,
                    "output_license": "all-rights-reserved",
                }
            },
        }
    )
    report = build_license_report(
        [
            EvidenceReference(
                source_id="s1",
                document_id="d1",
                chunk_id="c1",
                license_id="CC-BY-SA-4.0",
                relevance_score=1.0,
                source_title="Source",
                source_locator="https://example.com/source",
            )
        ],
        recipe,
    )
    assert report["status"] == "fail"
    assert any("share_alike_output_license_mismatch" in item for item in report["blocking_failures"])


def test_recorded_provider_is_request_bound(tmp_path: Path) -> None:
    from chimera.publisher.provider import RecordedProvider, structured_request_fingerprint

    user_prompt = json.dumps({"recipe_id": "r1"}, sort_keys=True)
    response = {
        "chapters": [
            {
                "order": 1,
                "title": "Bab 1",
                "objective": "Menjelaskan dasar",
                "section_titles": ["Dasar"],
                "required_topics": ["dasar"],
            }
        ]
    }
    fingerprint = structured_request_fingerprint(OutlinePlan, user_prompt, [])
    recording = tmp_path / "recording.json"
    recording.write_text(
        json.dumps(
            {
                "contract": "chimera.publisher_recording.v1",
                "origin": {"provider": "chatgpt", "model": "test-model"},
                "entries": [
                    {
                        "schema": "OutlinePlan",
                        "request_fingerprint": fingerprint,
                        "response": response,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    provider = RecordedProvider(recording)
    result = provider.generate_structured(
        schema=OutlinePlan,
        system_prompt="ignored",
        user_prompt=user_prompt,
        context=[],
    )
    assert result.chapters[0].title == "Bab 1"
    with pytest.raises(ValueError, match="no bound response"):
        provider.generate_structured(
            schema=OutlinePlan,
            system_prompt="ignored",
            user_prompt=json.dumps({"recipe_id": "other"}, sort_keys=True),
            context=[],
        )


def test_openai_compatible_provider_supports_explicit_no_auth() -> None:
    calls: list[dict[str, object]] = []

    def transport(url, headers, payload, timeout):
        calls.append({"headers": headers, "payload": payload})
        return _response(
            json.dumps(
                {
                    "chapters": [
                        {
                            "order": 1,
                            "title": "Bab 1",
                            "objective": "Menjelaskan dasar",
                            "section_titles": ["Dasar"],
                            "required_topics": ["dasar"],
                        }
                    ]
                }
            )
        )

    provider = OpenAICompatibleProvider(
        base_url="http://127.0.0.1:11434/v1",
        api_key=None,
        model="local-model",
        auth_mode="none",
        transport=transport,
    )
    provider.generate_structured(
        schema=OutlinePlan,
        system_prompt="Plan",
        user_prompt=json.dumps({"recipe_id": "r1"}),
        context=[],
    )
    assert "Authorization" not in calls[0]["headers"]
    assert provider.descriptor["auth_mode"] == "none"



def test_recorded_provider_recording_is_private_audit_artifact(tmp_path: Path) -> None:
    from dataclasses import asdict
    from zipfile import ZipFile

    from chimera.publisher.provider import RecordedProvider, structured_request_fingerprint
    from chimera.vault.repository import KnowledgeVault

    source = tmp_path / "knowledge"
    source.mkdir()
    (source / "source.md").write_text(
        "Brief yang jelas memisahkan fakta produk dari preferensi gaya. "
        "Output perlu diperiksa terhadap fakta produk sebelum dipublikasikan.",
        encoding="utf-8",
    )
    storage = StorageConfig(tmp_path / "storage")
    assert KnowledgeVault(storage).ingest_path(source).created == 1
    recipe_path = tmp_path / "recorded.yaml"
    recipe_path.write_text(
        """kind: publication
version: '1'
id: recorded-private
title: Recorded Private
author: Chimera
language: id
audience: seller
objective: Menguji paket audit recorded provider.
sources:
  source_kinds: [filesystem]
  topics: [brief, fakta produk]
  maximum_chunks_per_section: 1
structure:
  chapter_count: 1
  sections_per_chapter: 1
policy:
  license:
    allowed: [internal]
    reject_unknown: true
    assume_local_unknown_internal: true
quality:
  minimum_score: 50
generation:
  provider: fake
  temperature: 0.0
output:
  directory: exports/recorded-private
  formats: [markdown]
metadata:
  publication_modified: "2026-08-07T00:00:00+00:00"
""",
        encoding="utf-8",
    )

    class CapturingFake(FakeProvider):
        def __init__(self) -> None:
            self.entries: list[dict[str, object]] = []

        def generate_structured(self, *, schema, system_prompt, user_prompt, context, temperature=None):
            result = super().generate_structured(
                schema=schema,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                context=context,
                temperature=temperature,
            )
            self.entries.append(
                {
                    "schema": schema.__name__,
                    "request_fingerprint": structured_request_fingerprint(schema, user_prompt, context),
                    "response": asdict(result),
                }
            )
            return result

    capture = CapturingFake()
    PublicationPipeline(storage, capture).publish(recipe_path)
    recording = tmp_path / "recording.json"
    recording.write_text(
        json.dumps(
            {
                "contract": "chimera.publisher_recording.v1",
                "origin": {"provider": "test", "model": "capturing-fake"},
                "entries": capture.entries,
            }
        ),
        encoding="utf-8",
    )
    recipe_path.write_text(
        recipe_path.read_text(encoding="utf-8").replace("provider: fake", "provider: recorded"),
        encoding="utf-8",
    )
    run = PublicationPipeline(storage, RecordedProvider(recording)).publish(recipe_path)
    with ZipFile(run.product_bundle_path) as archive:
        assert "provider-recording.json" not in archive.namelist()
    with ZipFile(run.audit_bundle_path) as archive:
        assert "provider-recording.json" in archive.namelist()
        assert archive.read("provider-recording.json") == recording.read_bytes()
    private_manifest = json.loads((Path(run.output_directory) / "manifest-private.json").read_text())
    public_manifest = json.loads((Path(run.output_directory) / "manifest.json").read_text())
    assert "provider_recording" in private_manifest["artifacts"]
    assert "provider_recording" not in public_manifest["artifacts"]
