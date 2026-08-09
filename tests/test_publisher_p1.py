from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest

from chimera.core.config import StorageConfig
from chimera.publisher import FakeProvider, PublicationPipeline, load_publication_recipe
from chimera.publisher.recipe import recipe_from_mapping
from chimera.vault.repository import KnowledgeVault


DOCUMENTS = {
    "planning.md": """# Perencanaan Produk\n\nSeller online dapat menghemat waktu dengan membuat brief yang jelas sebelum memakai alat AI. Brief harus menyebutkan tujuan, audiens, fakta produk, dan batas klaim. Deskripsi yang baik tidak menjanjikan hasil yang tidak dapat dibuktikan.\n\nSetiap output perlu diperiksa kembali terhadap informasi produk asli sebelum dipublikasikan.""",
    "customer-service.md": """# Layanan Pelanggan\n\nTemplate balasan membantu seller menjaga konsistensi, tetapi jawaban tetap perlu disesuaikan dengan pertanyaan pembeli. Informasi harga, stok, pengiriman, dan kebijakan pengembalian harus berasal dari data toko yang aktual.\n\nAI dapat membantu menyusun bahasa, bukan menggantikan verifikasi operasional.""",
    "content.md": """# Perencanaan Konten\n\nKalender konten membantu seller membagi topik edukasi, demonstrasi produk, dan jawaban atas pertanyaan pelanggan. Satu ide dapat diolah menjadi beberapa format selama pesan intinya tetap akurat dan tidak menyalin sumber secara berlebihan.\n\nCatatan sumber memudahkan pemeriksaan ulang ketika informasi berubah.""",
}


def _prepare(tmp_path: Path) -> tuple[StorageConfig, Path]:
    source = tmp_path / "knowledge"
    source.mkdir()
    for name, content in DOCUMENTS.items():
        (source / name).write_text(content, encoding="utf-8")
    storage = StorageConfig(tmp_path / "storage")
    report = KnowledgeVault(storage).ingest_path(source)
    assert report.created == 3

    recipe = tmp_path / "demo.yaml"
    recipe.write_text(
        """kind: publication
version: '1'
id: demo
title: Panduan Seller
author: Chimera Publisher
publication_type: ebook
language: id
audience: seller pemula
objective: Menggunakan AI secara efisien dan bertanggung jawab.
sources:
  source_kinds: [filesystem]
  topics: [perencanaan produk, layanan pelanggan, perencanaan konten]
  snapshot: latest
  maximum_chunks_per_section: 2
structure:
  chapter_count: 2
  sections_per_chapter: 2
  target_words_per_chapter: 400
policy:
  license:
    allowed: [internal]
    reject_unknown: true
    assume_local_unknown_internal: true
quality:
  minimum_score: 70
generation:
  provider: fake
  temperature: 0.0
  citation_style: footnote
  require_evidence: true
chunking:
  max_chars: 700
  overlap_chars: 60
  min_chars: 80
  algorithm: paragraph-v1
output:
  directory: exports/publications
  formats: [markdown, html, docx, pdf, epub]
metadata:
  publication_modified: "2026-08-07T00:00:00+00:00"
""",
        encoding="utf-8",
    )
    return storage, recipe


def test_productized_publication_end_to_end(tmp_path: Path) -> None:
    storage, recipe = _prepare(tmp_path)
    pipeline = PublicationPipeline(storage, FakeProvider())
    first = pipeline.publish(recipe)
    second = pipeline.publish(recipe)

    assert first.run_id == second.run_id
    assert first.publication_id == second.publication_id
    output = Path(first.output_directory)
    publication = json.loads((output / "publication.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    private_manifest = json.loads((output / "manifest-private.json").read_text(encoding="utf-8"))
    quality = json.loads((output / "quality-report.json").read_text(encoding="utf-8"))
    claims = json.loads((output / "claims.json").read_text(encoding="utf-8"))

    assert publication["metadata"]["contract"] == "chimera.publication.v1"
    assert len(publication["chapters"]) == 2
    assert sum(len(item["sections"]) for item in publication["chapters"]) == 4
    assert manifest["contract"] == "chimera.publication_manifest.v1"
    assert manifest["visibility"] == "public"
    assert private_manifest["visibility"] == "private"
    assert "sources_private_jsonl" not in manifest["artifacts"]
    assert "publication_json" not in manifest["artifacts"]
    assert "claims_jsonl" not in manifest["artifacts"]
    assert "sources_private_jsonl" in private_manifest["artifacts"]
    assert 1 <= manifest["source_count"] <= 3
    assert manifest["chapter_count"] == 2
    assert manifest["section_count"] == 4
    assert manifest["claim_count"] == len(claims)
    assert manifest["supported_claim_count"] == len(claims)
    assert manifest["license_gate_status"] == "enforced"
    assert manifest["quality_gate_status"] == "pass"
    assert quality["status"] == "pass"
    assert all(item["supported_by_retrieved_evidence"] for item in claims)
    assert all(item["verification_status"].startswith("verified_") for item in claims)
    assert all(item["support_score"] >= 0.35 for item in claims)

    for name in ("book.md", "book.html", "book.docx", "book.pdf", "book.epub", "cover.png", "thumbnail.png", "listing-copy.md", "sources-private.jsonl", "sources-public.jsonl"):
        assert (output / name).is_file(), name
        assert (output / name).stat().st_size > 0

    bundle = Path(first.product_bundle_path)
    assert bundle.is_file()
    with ZipFile(bundle) as archive:
        names = set(archive.namelist())
        assert "ebook/book.pdf" in names
        assert "ebook/book.epub" in names
        assert "commercial/cover.png" in names
        assert "provenance/manifest.json" in names
        assert "provenance/quality-report.json" in names
        assert "legal/LICENSE-NOTICE.md" in names
        assert "provenance/sources.jsonl" in names
        assert "audit/publication.json" not in names
        public_sources = archive.read("provenance/sources.jsonl").decode("utf-8")
        public_manifest = archive.read("provenance/manifest.json").decode("utf-8")
        assert "file://" not in public_sources
        assert "sources_private_jsonl" not in public_manifest
        assert "manifest-private" not in public_manifest
        assert "file://" not in archive.read("ebook/book.md").decode("utf-8")
        with ZipFile(BytesIO(archive.read("ebook/book.epub"))) as epub:
            epub_text = "\n".join(
                epub.read(name).decode("utf-8", errors="ignore")
                for name in epub.namelist()
                if name.endswith((".xhtml", ".opf", ".xml"))
            )
            assert "file://" not in epub_text
            assert "Referensi" in epub_text

    audit_bundle = Path(first.audit_bundle_path)
    assert audit_bundle.is_file()
    with ZipFile(audit_bundle) as archive:
        assert "sources-private.jsonl" in archive.namelist()
        assert "file://" in archive.read("sources-private.jsonl").decode("utf-8")


def test_recipe_rejects_unknown_renderer() -> None:
    with pytest.raises(ValueError, match="Unsupported publication output formats"):
        recipe_from_mapping(
            {
                "kind": "publication",
                "id": "bad",
                "title": "Bad",
                "language": "id",
                "audience": "test",
                "objective": "test",
                "output": {"formats": ["mobi"]},
            }
        )


def test_recipe_rejects_unknown_fields() -> None:
    with pytest.raises(ValueError, match="Unknown publication recipe.structure fields"):
        recipe_from_mapping(
            {
                "kind": "publication",
                "id": "bad",
                "title": "Bad",
                "language": "id",
                "audience": "test",
                "objective": "test",
                "structure": {"chapters": 3},
            }
        )


def test_domain_filter_is_enforced(tmp_path: Path) -> None:
    storage, recipe_path = _prepare(tmp_path)
    payload = recipe_path.read_text(encoding="utf-8").replace(
        "  source_kinds: [filesystem]\n", "  source_kinds: [filesystem]\n  domains: [example.com]\n"
    )
    recipe_path.write_text(payload, encoding="utf-8")
    recipe = load_publication_recipe(recipe_path)
    assert recipe.source_query["domains"] == ("example.com",)
    with pytest.raises(ValueError, match="zero vault documents"):
        PublicationPipeline(storage, FakeProvider()).publish(recipe_path)


def test_unknown_local_license_requires_explicit_internal_opt_in(tmp_path: Path) -> None:
    storage, recipe_path = _prepare(tmp_path)
    payload = recipe_path.read_text(encoding="utf-8").replace(
        "    assume_local_unknown_internal: true\n", ""
    )
    recipe_path.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError, match="license/source policy rejected"):
        PublicationPipeline(storage, FakeProvider()).publish(recipe_path)


def test_license_gate_rejects_disallowed_sources(tmp_path: Path) -> None:
    storage, recipe_path = _prepare(tmp_path)
    payload = recipe_path.read_text(encoding="utf-8").replace("allowed: [internal]", "allowed: [cc-by]")
    recipe_path.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError, match="license/source policy rejected"):
        PublicationPipeline(storage, FakeProvider()).publish(recipe_path)


def test_generation_temperature_is_preserved_in_recipe(tmp_path: Path) -> None:
    _, recipe_path = _prepare(tmp_path)
    payload = recipe_path.read_text(encoding="utf-8").replace("temperature: 0.0", "temperature: 0.37")
    recipe_path.write_text(payload, encoding="utf-8")
    assert load_publication_recipe(recipe_path).generation_temperature == pytest.approx(0.37)
