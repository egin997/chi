from __future__ import annotations

from html import escape
from pathlib import Path
from urllib.parse import urlparse
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from chimera.publisher.models import PublicationDocument


def _xhtml(title: str, body: str, language: str) -> str:
    return f'''<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" lang="{escape(language)}"><head><title>{escape(title)}</title><meta charset="utf-8"/></head><body>{body}</body></html>'''


def render_epub(document: PublicationDocument, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ref_numbers = {
        (item.source_id, item.document_id, item.chunk_id): index
        for index, item in enumerate(document.references, 1)
    }
    chapters = []
    for chapter in sorted(document.chapters, key=lambda item: item.order):
        body = [f"<h1>{escape(chapter.title)}</h1>"]
        for section in chapter.sections:
            body.append(f"<h2>{escape(section.title)}</h2>")
            for paragraph in section.content.split("\n\n"):
                if paragraph.strip():
                    body.append(f"<p>{escape(paragraph.strip().replace('**', ''))}</p>")
            nums = [
                str(ref_numbers[(ref.source_id, ref.document_id, ref.chunk_id)])
                for ref in section.evidence
            ]
            if nums:
                body.append(f"<p><small>Sumber: {escape(', '.join(f'[{n}]' for n in nums))}</small></p>")
        chapters.append(
            (
                f"chapter-{chapter.order}.xhtml",
                chapter.title,
                _xhtml(chapter.title, "".join(body), document.language),
            )
        )

    reference_body = ["<h1>Referensi</h1><ol>"]
    for ref in document.references:
        label = escape(ref.source_title or ref.source_id)
        parsed = urlparse(ref.source_locator)
        if parsed.scheme in {"http", "https"}:
            source = f'<a href="{escape(ref.source_locator)}">{label}</a>'
        else:
            source = label
        reference_body.append(f"<li>{source} — license: {escape(ref.license_id)}</li>")
    reference_body.append("</ol>")
    references = _xhtml("Referensi", "".join(reference_body), document.language)
    rights = _xhtml(
        "Hak & Lisensi",
        "<h1>Hak &amp; Lisensi</h1>"
        f"<p>Lisensi keluaran: {escape(str(document.metadata.get('output_license', 'all-rights-reserved')))}</p>"
        "<p>Atribusi sumber dan lisensi sumber dicantumkan pada bagian Referensi.</p>",
        document.language,
    )

    nav_items = "".join(
        f'<li><a href="{name}">{escape(title)}</a></li>'
        for name, title, _ in chapters
    ) + '<li><a href="rights.xhtml">Hak &amp; Lisensi</a></li><li><a href="references.xhtml">Referensi</a></li>'
    nav = _xhtml(
        "Daftar Isi",
        f'<nav epub:type="toc" xmlns:epub="http://www.idpf.org/2007/ops"><h1>Daftar Isi</h1><ol>{nav_items}</ol></nav>',
        document.language,
    )
    manifest_items = "\n".join(
        f'<item id="c{i}" href="{name}" media-type="application/xhtml+xml"/>'
        for i, (name, _, _) in enumerate(chapters, 1)
    )
    manifest_items += '\n<item id="rights" href="rights.xhtml" media-type="application/xhtml+xml"/>'
    manifest_items += '\n<item id="references" href="references.xhtml" media-type="application/xhtml+xml"/>'
    spine = "\n".join(f'<itemref idref="c{i}"/>' for i in range(1, len(chapters) + 1))
    spine += '\n<itemref idref="rights"/>\n<itemref idref="references"/>'
    opf = f'''<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="pub-id"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:identifier id="pub-id">{escape(document.id)}</dc:identifier><dc:title>{escape(document.title)}</dc:title><dc:language>{escape(document.language)}</dc:language><dc:creator>{escape(document.author)}</dc:creator><dc:rights>{escape(str(document.metadata.get('output_license', 'all-rights-reserved')))}</dc:rights><meta property="dcterms:modified">{escape(str(document.metadata['publication_modified']))}</meta></metadata><manifest><item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>{manifest_items}</manifest><spine>{spine}</spine></package>'''
    container = '''<?xml version="1.0" encoding="UTF-8"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>'''

    with ZipFile(path, "w") as archive:
        archive.writestr("mimetype", "application/epub+zip", compress_type=ZIP_STORED)
        archive.writestr("META-INF/container.xml", container, compress_type=ZIP_DEFLATED)
        archive.writestr("OEBPS/content.opf", opf, compress_type=ZIP_DEFLATED)
        archive.writestr("OEBPS/nav.xhtml", nav, compress_type=ZIP_DEFLATED)
        archive.writestr("OEBPS/rights.xhtml", rights, compress_type=ZIP_DEFLATED)
        archive.writestr("OEBPS/references.xhtml", references, compress_type=ZIP_DEFLATED)
        for name, _, content in chapters:
            archive.writestr(f"OEBPS/{name}", content, compress_type=ZIP_DEFLATED)
