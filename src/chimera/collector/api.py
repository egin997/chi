from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from urllib.parse import urljoin

from chimera.collector.models import CollectionReport
from chimera.collector.web.client import HTTPClient
from chimera.core.models import Document, Source, utc_now_iso
from chimera.parsers.text import normalize_text
from chimera.vault.deduplication import sha256_text, stable_id
from chimera.vault.repository import KnowledgeVault


@dataclass(frozen=True, slots=True)
class APICollectorOptions:
    records_path: str = ""
    content_field: str = "content"
    title_field: str = "title"
    id_field: str = "id"
    next_field: str = ""
    max_pages: int = 100
    max_records: int = 10000
    requests_per_second: float = 1.0
    retries: int = 2
    timeout: float = 20.0
    max_bytes: int = 20 * 1024 * 1024
    user_agent: str = "ChimeraBot/1.0 (+local-knowledge-collector)"
    headers: tuple[tuple[str, str], ...] = ()
    license_spdx: str | None = None


def _resolve(value: Any, path: str) -> Any:
    current = value
    if not path:
        return current
    for part in path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            raise ValueError(f"JSON path not found: {path}")
    return current


class APICollector:
    def __init__(self, vault: KnowledgeVault, options: APICollectorOptions | None = None) -> None:
        self.vault = vault
        self.options = options or APICollectorOptions()
        self.client = HTTPClient(
            user_agent=self.options.user_agent,
            requests_per_second=self.options.requests_per_second,
            retries=self.options.retries,
            timeout=self.options.timeout,
            max_bytes=self.options.max_bytes,
        )

    def collect(self, url: str) -> CollectionReport:
        report = CollectionReport(collector="api", metadata={"seed_url": url})
        next_url: str | None = url
        page = 0
        seen_urls: set[str] = set()
        while next_url and page < self.options.max_pages and report.discovered < self.options.max_records:
            if next_url in seen_urls:
                raise ValueError("API pagination loop detected")
            seen_urls.add(next_url)
            response = self.client.fetch(next_url, headers=dict(self.options.headers))
            if response.status != 200:
                raise RuntimeError(f"API fetch returned HTTP {response.status}")
            try:
                payload = json.loads(response.body.decode(response.charset, errors="strict"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"API response is not valid JSON: {exc}") from exc
            selected = _resolve(payload, self.options.records_path)
            if isinstance(selected, list):
                records = selected
            elif isinstance(selected, dict):
                records = [selected]
            else:
                raise ValueError("API records path must resolve to an object or list")
            for index, record in enumerate(records):
                if report.discovered >= self.options.max_records:
                    break
                report.discovered += 1
                if not isinstance(record, dict):
                    report.skipped += 1
                    continue
                identity = record.get(self.options.id_field, f"page-{page}-record-{index}")
                title_value = record.get(self.options.title_field, identity)
                content_value = record.get(self.options.content_field)
                content = (
                    normalize_text(content_value)
                    if isinstance(content_value, str)
                    else normalize_text(json.dumps(record, ensure_ascii=False, sort_keys=True, indent=2))
                )
                if not content:
                    report.skipped += 1
                    continue
                locator = f"{response.final_url}#record={identity}"
                source_id = stable_id("src", sha256_text(f"api\x1f{url}\x1f{identity}"))
                source = Source(
                    id=source_id,
                    kind="api",
                    locator=locator,
                    metadata={"endpoint": response.final_url, "record_id": identity, "page": page},
                    collected_at=utc_now_iso(),
                )
                license_info = {"spdx": self.options.license_spdx} if self.options.license_spdx else {}
                document = Document(
                    id="",
                    source_id=source.id,
                    title=normalize_text(str(title_value)),
                    content=content,
                    media_type="application/json",
                    language=None,
                    metadata={"record_id": identity, "endpoint": response.final_url},
                    provenance={"collector": "api", "endpoint": response.final_url, "page": page},
                    license=license_info,
                )
                raw = json.dumps(record, ensure_ascii=False, sort_keys=True).encode("utf-8")
                try:
                    outcome = self.vault.ingest_document(
                        source=source,
                        document=document,
                        raw_bytes=raw,
                        raw_suffix=".json",
                        observation_metadata={"endpoint": response.final_url, "record_id": identity, "page": page},
                    )
                    report.record_outcome(outcome)
                except Exception as exc:
                    report.record_error(locator, exc)
            page += 1
            if not self.options.next_field:
                next_url = None
            else:
                candidate = _resolve(payload, self.options.next_field)
                next_url = urljoin(response.final_url, candidate) if isinstance(candidate, str) and candidate else None
        report.metadata["pages"] = page
        return report
