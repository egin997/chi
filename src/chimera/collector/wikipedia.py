from __future__ import annotations

import bz2
import gzip
import hashlib
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from chimera.collector.models import CollectionReport
from chimera.core.models import Document, Source, utc_now_iso
from chimera.parsers.text import normalize_text
from chimera.vault.deduplication import sha256_text, stable_id
from chimera.vault.repository import KnowledgeVault


@dataclass(frozen=True, slots=True)
class WikipediaDumpOptions:
    namespace: int = 0
    max_pages: int | None = None
    start_after_title: str | None = None
    skip_redirects: bool = True
    language: str | None = None
    license_spdx: str = "CC-BY-SA-4.0"


def _open(path: Path) -> BinaryIO:
    if path.suffix.casefold() == ".bz2":
        return bz2.open(path, "rb")
    if path.suffix.casefold() == ".gz":
        return gzip.open(path, "rb")
    return path.open("rb")


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _child_text(element: ET.Element, name: str) -> str | None:
    for child in element.iter():
        if _local(child.tag) == name:
            return child.text
    return None


class WikipediaDumpCollector:
    def __init__(self, vault: KnowledgeVault, options: WikipediaDumpOptions | None = None) -> None:
        self.vault = vault
        self.options = options or WikipediaDumpOptions()

    def collect(self, path: Path) -> CollectionReport:
        resolved = path.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Wikipedia dump not found: {resolved}")
        digest = hashlib.sha256()
        with resolved.open("rb") as checksum_handle:
            for block in iter(lambda: checksum_handle.read(1024 * 1024), b""):
                digest.update(block)
        dump_checksum = digest.hexdigest()
        report = CollectionReport(
            collector="wikipedia",
            metadata={"dump": str(resolved), "dump_checksum": dump_checksum, "namespace": self.options.namespace},
        )
        started = self.options.start_after_title is None
        site_key = resolved.stem
        with _open(resolved) as handle:
            context = ET.iterparse(handle, events=("end",))
            for _, element in context:
                local_tag = _local(element.tag)
                if local_tag in {"dbname", "base"} and element.text and element.text.strip():
                    site_key = element.text.strip()
                    continue
                if local_tag != "page":
                    continue
                title = (_child_text(element, "title") or "").strip()
                namespace_text = (_child_text(element, "ns") or "0").strip()
                if not started:
                    if title == self.options.start_after_title:
                        started = True
                    element.clear()
                    continue
                try:
                    namespace = int(namespace_text)
                except ValueError:
                    namespace = -1
                if namespace != self.options.namespace:
                    element.clear()
                    continue
                page_id = None
                revision_id = None
                revision_timestamp = None
                text = None
                redirect = any(_local(child.tag) == "redirect" for child in element)
                for child in element:
                    local = _local(child.tag)
                    if local == "id" and page_id is None:
                        page_id = child.text
                    elif local == "revision":
                        for revision_child in child:
                            revision_local = _local(revision_child.tag)
                            if revision_local == "id" and revision_id is None:
                                revision_id = revision_child.text
                            elif revision_local == "timestamp":
                                revision_timestamp = revision_child.text
                            elif revision_local == "text":
                                text = revision_child.text
                if self.options.skip_redirects and redirect:
                    report.skipped += 1
                    element.clear()
                    continue
                normalized = normalize_text(text or "")
                if not title or not normalized:
                    report.skipped += 1
                    element.clear()
                    continue
                report.discovered += 1
                locator = f"wikipedia:{site_key}#page={page_id or title}@revision={revision_id or 'unknown'}"
                source_id = stable_id(
                    "src", sha256_text(f"wikipedia\x1f{site_key}\x1f{page_id or title}")
                )
                source = Source(
                    id=source_id,
                    kind="wikipedia",
                    locator=locator,
                    metadata={
                        "site": site_key,
                        "dump_path": str(resolved),
                        "dump_checksum": dump_checksum,
                        "page_id": page_id,
                        "revision_id": revision_id,
                        "revision_timestamp": revision_timestamp,
                        "namespace": namespace,
                    },
                    collected_at=utc_now_iso(),
                )
                document = Document(
                    id="",
                    source_id=source.id,
                    title=title,
                    content=normalized,
                    media_type="text/x-mediawiki",
                    language=self.options.language,
                    metadata={"page_id": page_id, "revision_id": revision_id, "namespace": namespace},
                    provenance={
                        "collector": "wikipedia_dump",
                        "site": site_key,
                        "dump_checksum": dump_checksum,
                        "page_id": page_id,
                        "revision_id": revision_id,
                        "revision_timestamp": revision_timestamp,
                    },
                    license={"spdx": self.options.license_spdx},
                )
                raw = json.dumps(
                    {"title": title, "page_id": page_id, "revision_id": revision_id, "timestamp": revision_timestamp, "text": text},
                    ensure_ascii=False,
                    sort_keys=True,
                ).encode("utf-8")
                try:
                    outcome = self.vault.ingest_document(
                        source=source,
                        document=document,
                        raw_bytes=raw,
                        raw_suffix=".wikipedia.json",
                        observation_metadata={
                            "dump_checksum": dump_checksum,
                            "page_id": page_id,
                            "revision_id": revision_id,
                            "revision_timestamp": revision_timestamp,
                        },
                    )
                    report.record_outcome(outcome)
                except Exception as exc:
                    report.record_error(locator, exc)
                element.clear()
                if self.options.max_pages is not None and report.discovered >= self.options.max_pages:
                    break
        return report
