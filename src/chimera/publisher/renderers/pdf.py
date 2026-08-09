from __future__ import annotations

from html import escape
from pathlib import Path

from chimera.publisher.models import PublicationDocument


def render_pdf(document: PublicationDocument, path: Path) -> None:
    try:
        from reportlab.lib.enums import TA_CENTER
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("PDF rendering requires reportlab>=4.0") from exc

    path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(path), pagesize=A4, rightMargin=20 * mm, leftMargin=20 * mm,
        topMargin=18 * mm, bottomMargin=18 * mm,
        title=document.title, author=document.author,
    )
    styles = getSampleStyleSheet()
    cover_title = ParagraphStyle("CoverTitle", parent=styles["Title"], fontSize=28, leading=34, alignment=TA_CENTER, spaceAfter=18)
    cover_subtitle = ParagraphStyle("CoverSubtitle", parent=styles["Normal"], fontSize=14, leading=20, alignment=TA_CENTER, textColor="#555555")
    small = ParagraphStyle("Small", parent=styles["Normal"], fontSize=8.5, leading=11, textColor="#555555")
    story = [Spacer(1, 55 * mm), Paragraph(escape(document.title), cover_title)]
    if document.subtitle:
        story.append(Paragraph(escape(document.subtitle), cover_subtitle))
    story.extend([Spacer(1, 14 * mm), Paragraph(escape(document.author), cover_subtitle), PageBreak()])

    story.append(Paragraph("Hak &amp; Lisensi", styles["Heading1"]))
    story.append(
        Paragraph(
            escape(
                f"Lisensi keluaran: {document.metadata.get('output_license', 'all-rights-reserved')}"
            ),
            styles["BodyText"],
        )
    )
    story.append(
        Paragraph(
            "Atribusi sumber dan lisensi sumber dicantumkan pada bagian Referensi serta berkas LICENSE-NOTICE dalam paket produk.",
            styles["BodyText"],
        )
    )
    story.append(PageBreak())

    story.append(Paragraph("Daftar Isi", styles["Heading1"]))
    for chapter in sorted(document.chapters, key=lambda item: item.order):
        story.append(Paragraph(escape(chapter.title), styles["Normal"]))
    story.append(PageBreak())

    ref_numbers = {
        (item.source_id, item.document_id, item.chunk_id): index
        for index, item in enumerate(document.references, 1)
    }
    for chapter in sorted(document.chapters, key=lambda item: item.order):
        story.append(Paragraph(escape(chapter.title), styles["Heading1"]))
        for section in chapter.sections:
            story.append(Paragraph(escape(section.title), styles["Heading2"]))
            for paragraph in section.content.split("\n\n"):
                clean = paragraph.strip().replace("**", "")
                if clean:
                    story.append(Paragraph(escape(clean), styles["BodyText"]))
                    story.append(Spacer(1, 3 * mm))
            nums = [str(ref_numbers[(ref.source_id, ref.document_id, ref.chunk_id)]) for ref in section.evidence]
            if nums:
                story.append(Paragraph("Sumber: " + ", ".join(f"[{n}]" for n in nums), small))
        story.append(PageBreak())

    story.append(Paragraph("Referensi", styles["Heading1"]))
    for index, ref in enumerate(document.references, 1):
        label = ref.source_title or ref.source_locator or ref.source_id
        locator = ref.source_locator if ref.source_locator.startswith(("http://", "https://")) else ""
        suffix = f" - {locator}" if locator else ""
        story.append(Paragraph(escape(f"[{index}] {label}{suffix} - license: {ref.license_id}"), small))
        story.append(Spacer(1, 2 * mm))

    def footer(canvas, _doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.drawCentredString(A4[0] / 2, 8 * mm, f"{document.title}  |  {canvas.getPageNumber()}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
