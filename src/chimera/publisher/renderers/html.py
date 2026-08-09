from __future__ import annotations

from html import escape

from chimera.publisher.models import PublicationDocument


def render_html(document: PublicationDocument) -> str:
    toc = []
    body = []
    footnotes = []
    reference_numbers = {
        (item.source_id, item.document_id, item.chunk_id): index
        for index, item in enumerate(document.references, 1)
    }
    for chapter in sorted(document.chapters, key=lambda item: item.order):
        chapter_anchor = f"chapter-{chapter.order}"
        toc.append(f'<li><a href="#{chapter_anchor}">{escape(chapter.title)}</a></li>')
        parts = [f'<section class="chapter" id="{chapter_anchor}"><h1>{escape(chapter.title)}</h1>']
        for section in chapter.sections:
            citations = []
            for ref in section.evidence:
                number = reference_numbers[(ref.source_id, ref.document_id, ref.chunk_id)]
                citations.append(f'<sup><a href="#ref-{number}">[{number}]</a></sup>')
            paragraphs = "".join(
                f"<p>{escape(paragraph.strip())}</p>"
                for paragraph in section.content.split("\n\n")
                if paragraph.strip()
            )
            parts.append(f"<h2>{escape(section.title)}</h2>{paragraphs}<p class=\"citations\">{''.join(citations)}</p>")
        parts.append("</section>")
        body.append("".join(parts))
    for index, ref in enumerate(document.references, 1):
        label = escape(ref.source_title or ref.source_locator or ref.source_id)
        locator = escape(ref.source_locator)
        source = f'<a href="{locator}">{label}</a>' if locator.startswith(("http://", "https://")) else label
        footnotes.append(f'<li id="ref-{index}">{source} - license: {escape(ref.license_id)}</li>')

    subtitle = f"<p class=\"subtitle\">{escape(document.subtitle)}</p>" if document.subtitle else ""
    return f"""<!doctype html>
<html lang="{escape(document.language)}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(document.title)}</title>
<style>
:root {{ color-scheme: light; }}
body {{ max-width: 760px; margin: 0 auto; padding: 48px 28px; font-family: Georgia, serif; line-height: 1.65; color: #1d1d1f; }}
.cover {{ min-height: 68vh; display:flex; flex-direction:column; justify-content:center; border-bottom:1px solid #ddd; }}
h1 {{ font-size: 2rem; line-height:1.2; margin-top: 2.2rem; }} h2 {{ font-size:1.25rem; margin-top:1.8rem; }}
.title {{ font-size: 3rem; margin:0; }} .subtitle {{ font-size:1.3rem; color:#555; }} .author {{ margin-top:2rem; }}
nav {{ margin: 3rem 0; padding: 1rem 1.5rem; background:#f6f6f6; border-radius:12px; }}
a {{ color:#2056a8; }} .citations {{ font-size:.85rem; }}
.references {{ margin-top:4rem; border-top:1px solid #ddd; padding-top:1rem; }}
@media print {{ body {{ max-width:none; }} .chapter {{ break-before:page; }} nav {{ break-after:page; }} }}
</style>
</head><body>
<header class="cover"><h1 class="title">{escape(document.title)}</h1>{subtitle}<p class="author">{escape(document.author)}</p></header>
<nav><h2>Daftar Isi</h2><ol>{''.join(toc)}</ol></nav>
{''.join(body)}
<section class="references"><h1>Referensi</h1><ol>{''.join(footnotes)}</ol></section>
</body></html>"""
