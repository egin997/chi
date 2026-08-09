from __future__ import annotations

from dataclasses import dataclass, field
from html.parser import HTMLParser
from urllib.parse import urljoin

from chimera.parsers.text import normalize_text

_BLOCK_TAGS = {
    "address",
    "article",
    "aside",
    "blockquote",
    "br",
    "div",
    "dl",
    "dt",
    "dd",
    "fieldset",
    "figcaption",
    "figure",
    "footer",
    "form",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "header",
    "hr",
    "li",
    "main",
    "nav",
    "ol",
    "p",
    "pre",
    "section",
    "table",
    "tbody",
    "td",
    "tfoot",
    "th",
    "thead",
    "tr",
    "ul",
}
_SKIP_TAGS = {"script", "style", "noscript", "svg", "canvas", "template"}


@dataclass(frozen=True, slots=True)
class ParsedHTML:
    title: str
    content: str
    links: tuple[str, ...]
    canonical_url: str | None
    language: str | None
    metadata: dict[str, str] = field(default_factory=dict)


class _Extractor(HTMLParser):
    def __init__(self, base_url: str) -> None:
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []
        self.links: list[str] = []
        self.canonical_url: str | None = None
        self.language: str | None = None
        self.description: str | None = None
        self._skip_depth = 0
        self._head_depth = 0
        self._title_depth = 0

    @staticmethod
    def _attrs(attrs: list[tuple[str, str | None]]) -> dict[str, str]:
        return {key.lower(): (value or "") for key, value in attrs}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        values = self._attrs(attrs)
        if tag == "html" and values.get("lang"):
            self.language = values["lang"].split("-")[0].lower()
        if tag == "head":
            self._head_depth += 1
        if tag == "title":
            self._title_depth += 1
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
        if tag == "a" and values.get("href"):
            self.links.append(urljoin(self.base_url, values["href"]))
        if tag == "link":
            rel = {part.strip().lower() for part in values.get("rel", "").split()}
            if "canonical" in rel and values.get("href"):
                self.canonical_url = urljoin(self.base_url, values["href"])
        if tag == "meta":
            name = values.get("name", "").lower()
            if name == "description" and values.get("content"):
                self.description = values["content"].strip()
        if tag in _BLOCK_TAGS and not self._head_depth and not self._skip_depth:
            self.text_parts.append("\n")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in _BLOCK_TAGS and not self._head_depth and not self._skip_depth:
            self.text_parts.append("\n")
        if tag in _SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
        if tag == "title" and self._title_depth:
            self._title_depth -= 1
        if tag == "head" and self._head_depth:
            self._head_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._title_depth:
            self.title_parts.append(data)
            return
        if self._head_depth or self._skip_depth:
            return
        if data.strip():
            self.text_parts.append(data)


def parse_html(data: bytes, *, base_url: str, encoding: str = "utf-8") -> ParsedHTML:
    try:
        text = data.decode(encoding, errors="replace")
    except LookupError:
        text = data.decode("utf-8", errors="replace")
    extractor = _Extractor(base_url)
    extractor.feed(text)
    extractor.close()
    title = normalize_text(" ".join(extractor.title_parts))
    content = normalize_text(" ".join(extractor.text_parts))
    metadata: dict[str, str] = {}
    if extractor.description:
        metadata["description"] = normalize_text(extractor.description)
    return ParsedHTML(
        title=title,
        content=content,
        links=tuple(dict.fromkeys(extractor.links)),
        canonical_url=extractor.canonical_url,
        language=extractor.language,
        metadata=metadata,
    )
