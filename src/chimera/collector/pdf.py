from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from chimera.collector.models import CollectionReport
from chimera.core.models import Document, Source, utc_now_iso
from chimera.parsers.pdf import parse_pdf
from chimera.vault.deduplication import sha256_text, stable_id
from chimera.vault.repository import KnowledgeVault


@dataclass(frozen=True, slots=True)
class PDFCollectorOptions:
    recursive: bool = True
    password: str | None = None
    max_pages: int | None = None
    max_file_bytes: int = 100 * 1024 * 1024
    language: str | None = None
    license_spdx: str | None = None


def _pdf_files(path: Path, recursive: bool) -> Iterator[tuple[Path, Path]]:
    resolved = path.expanduser().resolve()
    if resolved.is_file():
        if resolved.suffix.casefold() != ".pdf":
            raise ValueError(f"Expected a PDF file: {resolved}")
        yield resolved, resolved.parent
        return
    if not resolved.is_dir():
        raise FileNotFoundError(f"PDF source path does not exist: {resolved}")
    iterator = resolved.rglob("*.pdf") if recursive else resolved.glob("*.pdf")
    for candidate in sorted(iterator):
        if candidate.is_file() and not candidate.is_symlink():
            yield candidate, resolved


class PDFCollector:
    def __init__(self, vault: KnowledgeVault, options: PDFCollectorOptions | None = None) -> None:
        self.vault = vault
        self.options = options or PDFCollectorOptions()

    def collect(self, path: Path) -> CollectionReport:
        files = list(_pdf_files(path, self.options.recursive))
        report = CollectionReport(collector="pdf", discovered=len(files))
        for candidate, root in files:
            locator = candidate.as_uri()
            try:
                size_bytes = candidate.stat().st_size
                if size_bytes > self.options.max_file_bytes:
                    report.skipped += 1
                    continue
                raw = candidate.read_bytes()
                parsed = parse_pdf(
                    raw,
                    password=self.options.password,
                    max_pages=self.options.max_pages,
                )
                if not parsed.content:
                    report.skipped += 1
                    continue
                relative = candidate.relative_to(root).as_posix()
                source_id = stable_id("src", sha256_text(locator))
                source = Source(
                    id=source_id,
                    kind="pdf",
                    locator=locator,
                    metadata={
                        "relative_path": relative,
                        "size_bytes": size_bytes,
                        "page_count": parsed.page_count,
                    },
                    collected_at=utc_now_iso(),
                )
                license_info = (
                    {"spdx": self.options.license_spdx}
                    if self.options.license_spdx
                    else {}
                )
                document = Document(
                    id="",
                    source_id=source.id,
                    title=str(parsed.metadata.get("Title") or candidate.stem),
                    content=parsed.content,
                    media_type="application/pdf",
                    language=self.options.language,
                    metadata={
                        "original_name": candidate.name,
                        "page_count": parsed.page_count,
                        "page_characters": list(parsed.page_characters),
                        "pdf_metadata": parsed.metadata,
                    },
                    provenance={
                        "collector": "pdf",
                        "relative_path": relative,
                        "extraction_engine": "pypdf",
                        "extracted_pages": parsed.metadata["extracted_pages"],
                    },
                    license=license_info,
                )
                outcome = self.vault.ingest_document(
                    source=source,
                    document=document,
                    raw_bytes=raw,
                    raw_suffix=".pdf",
                    observation_metadata={
                        "relative_path": relative,
                        "size_bytes": size_bytes,
                        "page_count": parsed.page_count,
                        "page_characters": list(parsed.page_characters),
                    },
                )
                report.record_outcome(outcome)
            except Exception as exc:
                report.record_error(locator, exc)
        return report
