from __future__ import annotations

import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from chimera.publisher.models import PublicationDocument


def _font(size: int, bold: bool = False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_cover(document: PublicationDocument, path: Path, *, thumbnail_path: Path | None = None) -> None:
    width, height = 1600, 2400
    image = Image.new("RGB", (width, height), "#111827")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, width, 32), fill="#60a5fa")
    draw.rectangle((120, 220, 1480, 2240), outline="#334155", width=4)
    title_font = _font(104, bold=True)
    subtitle_font = _font(48)
    author_font = _font(36)
    eyebrow_font = _font(28, bold=True)
    draw.text((170, 350), "CHIMERA PUBLISHER", font=eyebrow_font, fill="#93c5fd")
    y = 520
    for line in textwrap.wrap(document.title, width=24):
        draw.text((170, y), line, font=title_font, fill="white")
        y += 130
    if document.subtitle:
        y += 45
        for line in textwrap.wrap(document.subtitle, width=45):
            draw.text((170, y), line, font=subtitle_font, fill="#cbd5e1")
            y += 68
    draw.text((170, 2080), document.author, font=author_font, fill="#e2e8f0")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", optimize=True)
    if thumbnail_path is not None:
        thumb = image.copy()
        thumb.thumbnail((600, 900))
        thumbnail_path.parent.mkdir(parents=True, exist_ok=True)
        thumb.save(thumbnail_path, format="PNG", optimize=True)
