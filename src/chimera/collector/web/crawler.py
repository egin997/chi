from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4
from urllib.parse import urlsplit

from chimera.collector.web.client import FetchError, HTTPClient
from chimera.collector.web.models import WebCollectionReport, WebCollectorOptions
from chimera.collector.web.robots import RobotsPolicy
from chimera.collector.web.sitemap import parse_sitemap
from chimera.collector.web.url import canonicalize_url, host_in_scope, path_matches
from chimera.core.models import Document, Source, utc_now_iso
from chimera.parsers.html import parse_html
from chimera.vault.deduplication import sha256_text, stable_id
from chimera.vault.repository import KnowledgeVault
from chimera.vault.sqlite import SQLiteVault


class WebCollector:
    def __init__(self, vault: KnowledgeVault, options: WebCollectorOptions | None = None) -> None:
        self.vault = vault
        self.options = options or WebCollectorOptions()
        self.client = HTTPClient(
            user_agent=self.options.user_agent,
            requests_per_second=self.options.requests_per_second,
            retries=self.options.retries,
            timeout=self.options.timeout,
            max_bytes=self.options.max_bytes,
        )
        self.robots = RobotsPolicy(
            self.client,
            user_agent=self.options.user_agent,
            respect=self.options.respect_robots,
        )

    @staticmethod
    def _make_run_id(mode: str, seed_url: str) -> str:
        timestamp = datetime.now(UTC).strftime("%Y%m%d%H%M%S%f")
        return f"crawl-{timestamp}-{uuid4().hex[:10]}"

    def collect_single(self, url: str) -> WebCollectionReport:
        return self._collect(mode="single", seed_url=canonicalize_url(url))

    def collect_domain(self, url: str) -> WebCollectionReport:
        return self._collect(mode="domain", seed_url=canonicalize_url(url))

    def collect_sitemap(self, url: str) -> WebCollectionReport:
        return self._collect(mode="sitemap", seed_url=canonicalize_url(url))

    def resume(self, run_id: str) -> WebCollectionReport:
        with SQLiteVault(self.vault.config.database_path) as database:
            run = database.get_crawl_run(run_id)
        if run is None:
            raise ValueError(f"Unknown crawl run: {run_id}")
        return self._collect(
            mode=str(run["mode"]),
            seed_url=str(run["seed_url"]),
            run_id=run_id,
            resume=True,
        )

    def _in_scope(self, url: str, seed_url: str, mode: str) -> bool:
        if mode == "single":
            return url == seed_url
        return host_in_scope(url, seed_url, include_subdomains=self.options.include_subdomains)

    def _eligible(self, url: str, seed_url: str, mode: str) -> bool:
        return self._in_scope(url, seed_url, mode) and path_matches(
            url, self.options.includes, self.options.excludes
        )

    def _enqueue(
        self,
        database: SQLiteVault,
        *,
        run_id: str,
        url: str,
        seed_url: str,
        mode: str,
        depth: int,
        discovered_from: str | None,
    ) -> bool:
        try:
            canonical = canonicalize_url(url)
        except ValueError:
            return False
        if not self._eligible(canonical, seed_url, mode):
            return False
        return database.enqueue_crawl_url(
            run_id=run_id,
            url=canonical,
            depth=depth,
            discovered_from=discovered_from,
        )

    def _discover_sitemap_urls(
        self,
        database: SQLiteVault,
        report: WebCollectionReport,
        *,
        run_id: str,
        seed_url: str,
        mode: str,
        sitemap_seeds: tuple[str, ...],
    ) -> None:
        pending = list(dict.fromkeys(sitemap_seeds))
        visited: set[str] = set()
        while pending and len(visited) < self.options.max_sitemaps:
            candidate = pending.pop(0)
            try:
                sitemap_url = canonicalize_url(candidate, base_url=seed_url)
            except ValueError:
                continue
            if sitemap_url in visited or not host_in_scope(
                sitemap_url, seed_url, include_subdomains=self.options.include_subdomains
            ):
                continue
            visited.add(sitemap_url)
            try:
                response = self.client.fetch(sitemap_url)
                parsed = parse_sitemap(response.body)
            except (FetchError, ValueError, OSError) as exc:
                report.errors.append({"url": sitemap_url, "error": f"sitemap: {exc}"})
                continue
            pending.extend(parsed.sitemap_urls)
            for page_url in parsed.page_urls:
                if self._enqueue(
                    database,
                    run_id=run_id,
                    url=page_url,
                    seed_url=seed_url,
                    mode=mode,
                    depth=0,
                    discovered_from=sitemap_url,
                ):
                    report.discovered += 1
        database.commit()

    def _seed_run(
        self,
        database: SQLiteVault,
        report: WebCollectionReport,
        *,
        run_id: str,
        seed_url: str,
        mode: str,
    ) -> None:
        if mode == "single":
            if self._enqueue(
                database,
                run_id=run_id,
                url=seed_url,
                seed_url=seed_url,
                mode=mode,
                depth=0,
                discovered_from=None,
            ):
                report.discovered += 1
        elif mode == "sitemap":
            self._discover_sitemap_urls(
                database,
                report,
                run_id=run_id,
                seed_url=seed_url,
                mode=mode,
                sitemap_seeds=(seed_url,),
            )
        else:
            if self._enqueue(
                database,
                run_id=run_id,
                url=seed_url,
                seed_url=seed_url,
                mode=mode,
                depth=0,
                discovered_from=None,
            ):
                report.discovered += 1
            if self.options.discover_sitemaps:
                parsed = urlsplit(seed_url)
                root = f"{parsed.scheme}://{parsed.netloc}"
                seeds = (*self.robots.sitemaps(seed_url), f"{root}/sitemap.xml")
                self._discover_sitemap_urls(
                    database,
                    report,
                    run_id=run_id,
                    seed_url=seed_url,
                    mode=mode,
                    sitemap_seeds=seeds,
                )
        database.commit()

    def _collect(
        self,
        *,
        mode: str,
        seed_url: str,
        run_id: str | None = None,
        resume: bool = False,
    ) -> WebCollectionReport:
        run_id = run_id or self._make_run_id(mode, seed_url)
        report = WebCollectionReport(run_id=run_id, mode=mode, seed_url=seed_url)
        with SQLiteVault(self.vault.config.database_path) as database:
            database.prepare_crawl_run(
                run_id=run_id,
                mode=mode,
                seed_url=seed_url,
                options=self.options.to_dict(),
            )
            if not resume:
                self._seed_run(
                    database,
                    report,
                    run_id=run_id,
                    seed_url=seed_url,
                    mode=mode,
                )
            while report.attempted < self.options.max_pages:
                queue_item = database.claim_next_crawl_url(run_id)
                if queue_item is None:
                    break
                queue_url = str(queue_item["url"])
                depth = int(queue_item["depth"])
                report.attempted += 1
                robots = self.robots.decision(queue_url)
                if not robots.allowed:
                    report.skipped += 1
                    database.finish_crawl_url(
                        run_id=run_id,
                        url=queue_url,
                        status="skipped",
                        error="blocked by robots.txt",
                    )
                    database.commit()
                    continue
                cache_state = self.vault.get_source_state(queue_url)
                request_headers: dict[str, str] = {}
                if cache_state:
                    metadata = cache_state.get("metadata", {})
                    if metadata.get("etag"):
                        request_headers["If-None-Match"] = str(metadata["etag"])
                    if metadata.get("last_modified"):
                        request_headers["If-Modified-Since"] = str(metadata["last_modified"])
                try:
                    response = self.client.fetch(queue_url, headers=request_headers)
                except FetchError as exc:
                    report.failed += 1
                    report.errors.append({"url": queue_url, "error": str(exc)})
                    database.finish_crawl_url(
                        run_id=run_id,
                        url=queue_url,
                        status="failed",
                        error=str(exc),
                    )
                    database.commit()
                    continue
                if response.status == 304:
                    report.succeeded += 1
                    report.unchanged_sources += 1
                    database.finish_crawl_url(
                        run_id=run_id,
                        url=queue_url,
                        status="done",
                        http_status=304,
                    )
                    database.commit()
                    continue
                try:
                    final_url = canonicalize_url(response.final_url)
                except ValueError as exc:
                    report.failed += 1
                    report.errors.append({"url": queue_url, "error": str(exc)})
                    database.finish_crawl_url(
                        run_id=run_id,
                        url=queue_url,
                        status="failed",
                        error=str(exc),
                        http_status=response.status,
                    )
                    database.commit()
                    continue
                if mode != "single" and not self._in_scope(final_url, seed_url, mode):
                    report.skipped += 1
                    database.finish_crawl_url(
                        run_id=run_id,
                        url=queue_url,
                        status="skipped",
                        error=f"redirect left crawl scope: {final_url}",
                        http_status=response.status,
                    )
                    database.commit()
                    continue
                if final_url != queue_url:
                    final_robots = self.robots.decision(final_url)
                    if not final_robots.allowed:
                        report.skipped += 1
                        database.finish_crawl_url(
                            run_id=run_id,
                            url=queue_url,
                            status="skipped",
                            error="redirect target blocked by robots.txt",
                            http_status=response.status,
                        )
                        database.commit()
                        continue
                    robots = final_robots
                content_type = response.content_type
                if content_type not in {"text/html", "application/xhtml+xml", ""}:
                    report.skipped += 1
                    database.finish_crawl_url(
                        run_id=run_id,
                        url=queue_url,
                        status="skipped",
                        error=f"unsupported content type: {content_type}",
                        http_status=response.status,
                    )
                    database.commit()
                    continue
                parsed = parse_html(response.body, base_url=final_url, encoding=response.charset)
                if not parsed.content:
                    report.skipped += 1
                    database.finish_crawl_url(
                        run_id=run_id,
                        url=queue_url,
                        status="skipped",
                        error="empty HTML document",
                        http_status=response.status,
                    )
                    database.commit()
                    continue
                canonical_url = final_url
                if parsed.canonical_url:
                    try:
                        proposed = canonicalize_url(parsed.canonical_url, base_url=final_url)
                    except ValueError:
                        proposed = final_url
                    canonical_allowed = (
                        host_in_scope(
                            proposed,
                            final_url,
                            include_subdomains=self.options.include_subdomains,
                        )
                        if mode == "single"
                        else self._in_scope(proposed, seed_url, mode)
                    )
                    if canonical_allowed:
                        canonical_url = proposed
                source_id = stable_id("src", sha256_text(canonical_url))
                collected_at = utc_now_iso()
                source = Source(
                    id=source_id,
                    kind="web",
                    locator=canonical_url,
                    metadata={
                        "requested_url": queue_url,
                        "final_url": final_url,
                        "http_status": response.status,
                        "content_type": content_type or "text/html",
                        "etag": response.headers.get("etag"),
                        "last_modified": response.headers.get("last-modified"),
                    },
                    collected_at=collected_at,
                )
                title = parsed.title or urlsplit(canonical_url).path.rstrip("/").rsplit("/", 1)[-1] or canonical_url
                document = Document(
                    id="",
                    source_id=source.id,
                    title=title,
                    content=parsed.content,
                    media_type="text/html",
                    language=parsed.language,
                    metadata={
                        **parsed.metadata,
                        "canonical_url": canonical_url,
                    },
                    provenance={
                        "collector": "web",
                        "requested_url": queue_url,
                        "final_url": final_url,
                        "robots_url": robots.robots_url,
                        "robots_status": robots.status,
                        "collected_at": collected_at,
                    },
                    license={},
                )
                outcome = self.vault.ingest_document(
                    source=source,
                    document=document,
                    raw_bytes=response.body,
                    raw_suffix=".html",
                    observation_metadata={
                        "etag": response.headers.get("etag"),
                        "last_modified": response.headers.get("last-modified"),
                        "http_status": response.status,
                    },
                )
                report.succeeded += 1
                if outcome.document_created:
                    report.created_documents += 1
                else:
                    report.duplicate_documents += 1
                if outcome.source_status == "new":
                    report.new_sources += 1
                elif outcome.source_status == "changed":
                    report.changed_sources += 1
                else:
                    report.unchanged_sources += 1
                database.finish_crawl_url(
                    run_id=run_id,
                    url=queue_url,
                    status="done",
                    http_status=response.status,
                    document_id=outcome.document_id,
                )
                if mode == "domain" and depth < self.options.max_depth:
                    for link in parsed.links:
                        if self._enqueue(
                            database,
                            run_id=run_id,
                            url=link,
                            seed_url=seed_url,
                            mode=mode,
                            depth=depth + 1,
                            discovered_from=canonical_url,
                        ):
                            report.discovered += 1
                database.commit()
            counts = database.crawl_queue_counts(run_id)
            report.discovered = sum(counts.values())
            remaining = counts.get("pending", 0) + counts.get("fetching", 0)
            if remaining:
                report.status = "paused"
            elif counts.get("failed", 0):
                report.status = "completed_with_errors"
            else:
                report.status = "completed"
            database.finish_crawl_run(run_id, report.status)
            database.commit()
        return report
