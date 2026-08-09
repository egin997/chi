from __future__ import annotations

import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterator

from chimera.collector.web import WebCollector, WebCollectorOptions
from chimera.core.config import StorageConfig
from chimera.vault.repository import KnowledgeVault


class SiteState:
    article_version = 1
    flaky_requests = 0


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return

    def _send(
        self,
        body: str,
        *,
        content_type: str = "text/html; charset=utf-8",
        status: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        data = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path == "/robots.txt":
            self._send(
                "User-agent: *\nDisallow: /private\nSitemap: /sitemap.xml\n",
                content_type="text/plain; charset=utf-8",
            )
            return
        if self.path == "/sitemap.xml":
            root = f"http://127.0.0.1:{self.server.server_port}"
            self._send(
                f"""<?xml version='1.0' encoding='UTF-8'?>
                <urlset xmlns='http://www.sitemaps.org/schemas/sitemap/0.9'>
                  <url><loc>{root}/</loc></url>
                  <url><loc>{root}/article</loc></url>
                  <url><loc>{root}/private</loc></url>
                </urlset>""",
                content_type="application/xml",
            )
            return
        if self.path == "/":
            self._send(
                """<html lang='id'><head><title>Beranda</title></head>
                <body><main><h1>Beranda</h1><p>Halaman utama.</p>
                <a href='/article'>Artikel</a><a href='/private'>Privat</a></main></body></html>"""
            )
            return
        if self.path == "/article":
            etag = f'"article-{SiteState.article_version}"'
            if self.headers.get("If-None-Match") == etag:
                self.send_response(304)
                self.send_header("ETag", etag)
                self.end_headers()
                return
            self._send(
                f"""<html lang='id'><head><title>Artikel</title>
                <link rel='canonical' href='/article'></head>
                <body><article><h1>Artikel</h1><p>Versi {SiteState.article_version}.</p></article></body></html>""",
                headers={"ETag": etag},
            )
            return
        if self.path == "/private":
            self._send("<html><body>Rahasia</body></html>")
            return
        if self.path == "/alias":
            self._send(
                """<html lang='id'><head><title>Alias</title>
                <link rel='canonical' href='/article'></head>
                <body><p>Konten alias.</p></body></html>"""
            )
            return
        if self.path == "/flaky":
            SiteState.flaky_requests += 1
            if SiteState.flaky_requests == 1:
                self._send("temporary", content_type="text/plain", status=503)
            else:
                self._send("<html><head><title>Pulih</title></head><body><p>Berhasil.</p></body></html>")
            return
        if self.path == "/duplicate":
            self._send("<html><head><title>Salinan</title></head><body><p>Versi 1.</p></body></html>")
            return
        self._send("not found", content_type="text/plain", status=404)


@contextmanager
def local_site() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def options(**overrides: object) -> WebCollectorOptions:
    values = {
        "requests_per_second": 1000.0,
        "retries": 0,
        "timeout": 2.0,
        "discover_sitemaps": True,
    }
    values.update(overrides)
    return WebCollectorOptions(**values)


def test_single_url_is_stored_as_html_document(tmp_path: Path) -> None:
    with local_site() as root:
        vault = KnowledgeVault(StorageConfig(tmp_path / "storage"))
        report = WebCollector(vault, options()).collect_single(f"{root}/article")

    assert report.succeeded == 1
    assert report.created_documents == 1
    document = vault.list_documents()[0]
    detail = vault.get_document(document["id"])
    assert detail is not None
    assert detail["title"] == "Artikel"
    assert detail["media_type"] == "text/html"
    assert "Versi 1." in detail["content"]
    assert detail["sources"][0]["locator"].endswith("/article")


def test_domain_crawl_uses_sitemap_and_respects_robots(tmp_path: Path) -> None:
    with local_site() as root:
        vault = KnowledgeVault(StorageConfig(tmp_path / "storage"))
        report = WebCollector(vault, options(max_pages=20)).collect_domain(root)

    assert report.succeeded == 2
    assert report.skipped == 1
    titles = {item["title"] for item in vault.list_documents()}
    assert titles == {"Beranda", "Artikel"}


def test_crawl_can_pause_and_resume(tmp_path: Path) -> None:
    with local_site() as root:
        vault = KnowledgeVault(StorageConfig(tmp_path / "storage"))
        first = WebCollector(vault, options(max_pages=1)).collect_domain(root)
        second = WebCollector(vault, options(max_pages=20)).resume(first.run_id)

    assert first.status == "paused"
    assert second.status == "completed"
    assert len(vault.list_documents()) == 2


def test_etag_and_source_change_detection(tmp_path: Path) -> None:
    SiteState.article_version = 1
    with local_site() as root:
        vault = KnowledgeVault(StorageConfig(tmp_path / "storage"))
        collector = WebCollector(vault, options())
        first = collector.collect_single(f"{root}/article")
        unchanged = collector.collect_single(f"{root}/article")
        SiteState.article_version = 2
        changed = collector.collect_single(f"{root}/article")

    assert first.new_sources == 1
    assert unchanged.unchanged_sources == 1
    assert unchanged.created_documents == 0
    assert changed.changed_sources == 1
    assert changed.created_documents == 1
    assert len(vault.list_documents()) == 2


def test_include_exclude_patterns_limit_domain_scope(tmp_path: Path) -> None:
    with local_site() as root:
        vault = KnowledgeVault(StorageConfig(tmp_path / "storage"))
        report = WebCollector(
            vault,
            options(includes=("/article",), excludes=("/private",), max_pages=20),
        ).collect_domain(root)

    assert report.succeeded == 1
    assert len(vault.list_documents()) == 1
    assert vault.list_documents()[0]["title"] == "Artikel"


def test_sitemap_mode_collects_listed_pages(tmp_path: Path) -> None:
    with local_site() as root:
        vault = KnowledgeVault(StorageConfig(tmp_path / "storage"))
        report = WebCollector(vault, options(max_pages=20)).collect_sitemap(
            f"{root}/sitemap.xml"
        )

    assert report.succeeded == 2
    assert report.skipped == 1
    assert {item["title"] for item in vault.list_documents()} == {"Beranda", "Artikel"}


def test_single_url_honors_same_host_canonical_link(tmp_path: Path) -> None:
    with local_site() as root:
        vault = KnowledgeVault(StorageConfig(tmp_path / "storage"))
        report = WebCollector(vault, options()).collect_single(f"{root}/alias")

    assert report.succeeded == 1
    detail = vault.get_document(vault.list_documents()[0]["id"])
    assert detail is not None
    assert detail["sources"][0]["locator"].endswith("/article")


def test_transient_http_failure_is_retried(tmp_path: Path) -> None:
    SiteState.flaky_requests = 0
    with local_site() as root:
        vault = KnowledgeVault(StorageConfig(tmp_path / "storage"))
        report = WebCollector(vault, options(retries=1)).collect_single(f"{root}/flaky")

    assert SiteState.flaky_requests == 2
    assert report.succeeded == 1
    assert report.failed == 0
