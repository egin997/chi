from __future__ import annotations

from urllib.parse import urlparse

from chimera.publisher.models import EvidenceReference, PublicationDocument


def _reference_key(reference: EvidenceReference) -> tuple[str, str, str]:
    return reference.source_id, reference.document_id, reference.chunk_id


def render_markdown(document: PublicationDocument) -> str:
    references = {
        _reference_key(reference): reference for reference in document.references
    }
    ordered = sorted(references.values(), key=_reference_key)
    footnote_numbers = {
        _reference_key(reference): index
        for index, reference in enumerate(ordered, start=1)
    }

    lines = [f"# {document.title}"]
    if document.subtitle:
        lines.extend(["", f"_{document.subtitle}_"])
    lines.extend(
        [
            "",
            f"**Penulis:** {document.author}",
            f"**Lisensi keluaran:** {document.metadata.get('output_license', 'all-rights-reserved')}",
            "",
        ]
    )

    for chapter in sorted(document.chapters, key=lambda item: item.order):
        lines.extend([f"## {chapter.title}", "", chapter.objective, ""])
        for section in chapter.sections:
            markers = "".join(
                f"[^{footnote_numbers[_reference_key(reference)]}]"
                for reference in section.evidence
            )
            lines.extend(
                [
                    f"### {section.title}",
                    "",
                    f"{section.content}{markers}",
                    "",
                ]
            )

    lines.extend(["## Referensi", ""])
    for reference in ordered:
        number = footnote_numbers[_reference_key(reference)]
        title = reference.source_title or reference.document_id
        parsed = urlparse(reference.source_locator)
        locator = reference.source_locator if parsed.scheme in {"http", "https"} else ""
        locator_text = f" `{locator}`" if locator else ""
        lines.append(
            f"[^{number}]: {title}.{locator_text} — chunk `{reference.chunk_id}`; "
            f"license `{reference.license_id}`."
        )
    lines.append("")
    return "\n".join(lines)
