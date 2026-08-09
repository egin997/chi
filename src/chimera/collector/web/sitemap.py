from __future__ import annotations

import gzip
from dataclasses import dataclass
from xml.etree import ElementTree


@dataclass(frozen=True, slots=True)
class ParsedSitemap:
    page_urls: tuple[str, ...]
    sitemap_urls: tuple[str, ...]


def parse_sitemap(data: bytes) -> ParsedSitemap:
    if data.startswith(b"\x1f\x8b"):
        data = gzip.decompress(data)
    root = ElementTree.fromstring(data)
    root_name = root.tag.rsplit("}", 1)[-1].lower()
    locations = [
        (element.text or "").strip()
        for element in root.iter()
        if element.tag.rsplit("}", 1)[-1].lower() == "loc" and (element.text or "").strip()
    ]
    if root_name == "sitemapindex":
        return ParsedSitemap((), tuple(dict.fromkeys(locations)))
    if root_name == "urlset":
        return ParsedSitemap(tuple(dict.fromkeys(locations)), ())
    raise ValueError(f"Unsupported sitemap root element: {root_name}")
