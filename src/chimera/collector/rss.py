from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from html import unescape
from pathlib import Path
from typing import Iterable
from urllib.parse import urljoin

from chimera.collector.models import CollectionReport
from chimera.collector.web.client import HTTPClient
from chimera.core.models import Document, Source, utc_now_iso
from chimera.parsers.html import parse_html
from chimera.parsers.text import normalize_text
from chimera.vault.deduplication import sha256_text, stable_id
from chimera.vault.repository import KnowledgeVault


@dataclass(frozen=True, slots=True)
class RSSCollectorOptions:
    requests_per_second: float = 1.0
    retries: int = 2
    timeout: float = 20.0
    max_bytes: int = 10 * 1024 * 1024
    max_entries: int = 1000
    user_agent: str = "ChimeraBot/1.0 (+local-knowledge-collector)"


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].casefold()


def _first_text(element: ET.Element, names: set[str]) -> str | None:
    for child in element.iter():
        if _local(child.tag) in names and child.text and child.text.strip():
            return child.text.strip()
    return None


def _entry_link(entry: ET.Element, base_url: str) -> str | None:
    for child in entry.iter():
        if _local(child.tag) != "link":
            continue
        href = child.attrib.get("href")
        rel = child.attrib.get("rel", "alternate")
        if href and rel in {"alternate", ""}:
            return urljoin(base_url, href)
        if child.text and child.text.strip():
            return urljoin(base_url, child.text.strip())
    return None


def _html_to_text(value: str, base_url: str) -> str:
    parsed = parse_html(value.encode("utf-8"), base_url=base_url)
    return parsed.content or normalize_text(unescape(value))


class RSSCollector:
    def __init__(self, vault: KnowledgeVault, options: RSSCollectorOptions | None = None) -> None:
        self.vault = vault
        self.options = options or RSSCollectorOptions()
        self.client = HTTPClient(
            user_agent=self.options.user_agent,
            requests_per_second=self.options.requests_per_second,
            retries=self.options.retries,
            timeout=self.options.timeout,
            max_bytes=self.options.max_bytes,
        )

    def collect(self, url: str) -> CollectionReport:
        response = self.client.fetch(url)
        if response.status != 200:
            raise RuntimeError(f"RSS fetch returned HTTP {response.status}")
        try:
            root = ET.fromstring(response.body)
        except ET.ParseError as exc:
            raise ValueError(f"Invalid RSS/Atom XML: {exc}") from exc
        entries = [item for item in root.iter() if _local(item.tag) in {"item", "entry"}]
        report = CollectionReport(
            collector="rss",
            discovered=min(len(entries), self.options.max_entries),
            metadata={"feed_url": response.final_url, "entry_count": len(entries)},
        )
        for ordinal, entry in enumerate(entries[: self.options.max_entries]):
            title = _first_text(entry, {"title"}) or f"Feed entry {ordinal + 1}"
            guid = _first_text(entry, {"id", "guid"})
            link = _entry_link(entry, response.final_url)
            published = _first_text(entry, {"published", "updated", "pubdate"})
            raw_content = _first_text(entry, {"encoded", "content", "summary", "description"}) or ""
            content = _html_to_text(raw_content, link or response.final_url)
            if not content:
                report.skipped += 1
                continue
            locator = link or f"{response.final_url}#entry-{guid or ordinal}"
            source_id = stable_id("src", sha256_text(f"rss\x1f{response.final_url}\x1f{guid or locator}"))
            source = Source(
                id=source_id,
                kind="rss",
                locator=locator,
                metadata={
                    "feed_url": response.final_url,
                    "guid": guid,
                    "published": published,
                    "ordinal": ordinal,
                },
                collected_at=utc_now_iso(),
            )
            document = Document(
                id="",
                source_id=source.id,
                title=normalize_text(title),
                content=content,
                media_type="application/rss+xml",
                language=None,
                metadata={"published": published, "feed_url": response.final_url},
                provenance={"collector": "rss", "entry_url": link, "guid": guid},
                license={},
            )
            raw = json.dumps(
                {"title": title, "guid": guid, "link": link, "published": published, "content": raw_content},
                ensure_ascii=False,
                sort_keys=True,
            ).encode("utf-8")
            try:
                outcome = self.vault.ingest_document(
                    source=source,
                    document=document,
                    raw_bytes=raw,
                    raw_suffix=".rss-entry.json",
                    observation_metadata={"feed_url": response.final_url, "guid": guid, "published": published},
                )
                report.record_outcome(outcome)
            except Exception as exc:
                report.record_error(locator, exc)
        return report
