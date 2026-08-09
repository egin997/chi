from __future__ import annotations

from pathlib import Path

from chimera.publisher.models import PublicationDocument


def render_docx(document: PublicationDocument, path: Path) -> None:
    try:
        from docx import Document
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.shared import Inches, Pt
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("DOCX rendering requires python-docx>=1.1") from exc

    output = Document()
    section = output.sections[0]
    section.top_margin = Inches(0.8)
    section.bottom_margin = Inches(0.8)
    section.left_margin = Inches(0.85)
    section.right_margin = Inches(0.85)

    styles = output.styles
    styles["Normal"].font.name = "Aptos"
    styles["Normal"].font.size = Pt(11)
    styles["Title"].font.size = Pt(28)

    title = output.add_paragraph(style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.add_run(document.title)
    if document.subtitle:
        subtitle = output.add_paragraph()
        subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
        subtitle.add_run(document.subtitle).italic = True
    author = output.add_paragraph()
    author.alignment = WD_ALIGN_PARAGRAPH.CENTER
    author.add_run(document.author)
    output.add_page_break()

    output.add_heading("Hak & Lisensi", level=1)
    output.add_paragraph(
        f"Lisensi keluaran: {document.metadata.get('output_license', 'all-rights-reserved')}"
    )
    output.add_paragraph(
        "Atribusi sumber dan lisensi sumber dicantumkan pada bagian Referensi serta berkas LICENSE-NOTICE dalam paket produk."
    )
    output.add_page_break()

    output.add_heading("Daftar Isi", level=1)
    for chapter in sorted(document.chapters, key=lambda item: item.order):
        output.add_paragraph(chapter.title, style="List Number")
    output.add_page_break()

    ref_numbers = {
        (item.source_id, item.document_id, item.chunk_id): index
        for index, item in enumerate(document.references, 1)
    }
    for chapter in sorted(document.chapters, key=lambda item: item.order):
        output.add_heading(chapter.title, level=1)
        for item in chapter.sections:
            output.add_heading(item.title, level=2)
            for paragraph in item.content.split("\n\n"):
                if paragraph.strip():
                    output.add_paragraph(paragraph.strip().replace("**", ""))
            numbers = [str(ref_numbers[(ref.source_id, ref.document_id, ref.chunk_id)]) for ref in item.evidence]
            if numbers:
                citation = output.add_paragraph()
                citation.add_run("Sumber: " + ", ".join(f"[{number}]" for number in numbers)).italic = True
        output.add_page_break()

    output.add_heading("Referensi", level=1)
    for index, ref in enumerate(document.references, 1):
        label = ref.source_title or ref.source_locator or ref.source_id
        locator = ref.source_locator if ref.source_locator.startswith(("http://", "https://")) else ""
        suffix = f" - {locator}" if locator else ""
        output.add_paragraph(f"[{index}] {label}{suffix} - license: {ref.license_id}")

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run(document.title)
    path.parent.mkdir(parents=True, exist_ok=True)
    output.save(path)
