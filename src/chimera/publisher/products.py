from __future__ import annotations

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from chimera.publisher.models import PublicationDocument


def listing_copy(document: PublicationDocument) -> str:
    chapters = "\n".join(f"- {item.title}" for item in sorted(document.chapters, key=lambda item: item.order))
    audience = str(document.metadata.get("audience", "pembaca"))
    objective = str(document.metadata.get("objective", ""))
    return (
        f"# {document.title}\n\n"
        + (f"**{document.subtitle}**\n\n" if document.subtitle else "")
        + f"Panduan ini disusun untuk **{audience}**. {objective}\n\n"
        + "## Isi utama\n\n"
        + chapters
        + "\n\n## Yang didapat\n\n- E-book PDF\n- EPUB\n- DOCX yang dapat diedit\n- Versi HTML/Markdown\n- Referensi sumber untuk audit\n"
    )


def product_metadata(document: PublicationDocument) -> dict[str, object]:
    return {
        "contract": "chimera.digital_product.v1",
        "publication_id": document.id,
        "title": document.title,
        "subtitle": document.subtitle,
        "author": document.author,
        "language": document.language,
        "publication_type": document.metadata.get("publication_type", "ebook"),
        "audience": document.metadata.get("audience"),
        "chapter_count": len(document.chapters),
        "commercial_use": document.metadata.get("commercial_use"),
        "output_license": document.metadata.get("output_license"),
    }


def build_product_zip(path: Path, files: dict[str, Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w", ZIP_DEFLATED) as archive:
        for archive_name, file_path in sorted(files.items()):
            archive.write(file_path, archive_name)
