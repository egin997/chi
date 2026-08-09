from __future__ import annotations

import bz2
import json
import subprocess
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterator

from chimera.collector.api import APICollector, APICollectorOptions
from chimera.collector.github import GitRepositoryCollector, GitRepositoryOptions
from chimera.collector.rss import RSSCollector, RSSCollectorOptions
from chimera.collector.wikipedia import WikipediaDumpCollector, WikipediaDumpOptions
from chimera.core.config import StorageConfig
from chimera.vault.repository import KnowledgeVault


class SourceHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return

    def _send(self, body: str, content_type: str) -> None:
        data = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        root = f"http://127.0.0.1:{self.server.server_port}"
        if self.path == "/feed.xml":
            self._send(
                f"""<?xml version='1.0' encoding='UTF-8'?>
                <rss version='2.0'><channel><title>Chimera Feed</title>
                  <item><guid>a</guid><title>Entry A</title><link>{root}/a</link>
                    <description><![CDATA[<p>Knowledge entry alpha.</p>]]></description></item>
                  <item><guid>b</guid><title>Entry B</title><link>{root}/b</link>
                    <description><![CDATA[<p>Knowledge entry beta.</p>]]></description></item>
                </channel></rss>""",
                "application/rss+xml; charset=utf-8",
            )
            return
        if self.path == "/api/page1":
            self._send(
                json.dumps(
                    {
                        "data": {
                            "items": [
                                {"id": "1", "title": "API One", "body": "First API record."}
                            ],
                            "next": "/api/page2",
                        }
                    }
                ),
                "application/json; charset=utf-8",
            )
            return
        if self.path == "/api/page2":
            self._send(
                json.dumps(
                    {
                        "data": {
                            "items": [
                                {"id": "2", "title": "API Two", "body": "Second API record."}
                            ],
                            "next": None,
                        }
                    }
                ),
                "application/json; charset=utf-8",
            )
            return
        self.send_response(404)
        self.end_headers()


@contextmanager
def source_server() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), SourceHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _vault(tmp_path: Path) -> KnowledgeVault:
    return KnowledgeVault(StorageConfig(tmp_path / "storage"))


def test_rss_collector_ingests_entries_and_is_idempotent(tmp_path: Path) -> None:
    vault = _vault(tmp_path)
    with source_server() as root:
        collector = RSSCollector(
            vault,
            RSSCollectorOptions(requests_per_second=1000, retries=0, max_entries=10),
        )
        first = collector.collect(f"{root}/feed.xml")
        second = collector.collect(f"{root}/feed.xml")
    assert first.created == 2
    assert second.duplicates == 2
    assert second.unchanged_sources == 2
    assert {item["title"] for item in vault.list_documents()} == {"Entry A", "Entry B"}


def test_api_collector_supports_nested_records_and_next_url(tmp_path: Path) -> None:
    vault = _vault(tmp_path)
    with source_server() as root:
        report = APICollector(
            vault,
            APICollectorOptions(
                records_path="data.items",
                content_field="body",
                next_field="data.next",
                requests_per_second=1000,
                retries=0,
            ),
        ).collect(f"{root}/api/page1")
    assert report.created == 2
    assert report.metadata["pages"] == 2
    assert {item["title"] for item in vault.list_documents()} == {"API One", "API Two"}


def test_git_repository_collector_records_commit_and_code_files(tmp_path: Path) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    subprocess.run(["git", "init", "-q", str(repository)], check=True)
    subprocess.run(["git", "-C", str(repository), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(repository), "config", "user.name", "Test"], check=True)
    (repository / "README.md").write_text("# Project\nRepository knowledge.", encoding="utf-8")
    (repository / "app.py").write_text("def answer():\n    return 42\n", encoding="utf-8")
    (repository / "ignored.bin").write_bytes(b"\x00\x01")
    subprocess.run(["git", "-C", str(repository), "add", "README.md", "app.py"], check=True)
    subprocess.run(["git", "-C", str(repository), "commit", "-qm", "initial"], check=True)

    vault = _vault(tmp_path)
    report = GitRepositoryCollector(
        vault, GitRepositoryOptions(include=("*.md", "*.py"), max_files=10)
    ).collect(str(repository))
    assert report.created == 2
    assert len(vault.list_documents()) == 2
    details = [vault.get_document(item["id"]) for item in vault.list_documents()]
    assert all(detail is not None for detail in details)
    assert all(detail["sources"][0]["kind"] == "github" for detail in details if detail)
    assert all(report.metadata["commit"] in detail["sources"][0]["locator"] for detail in details if detail)

    (repository / "app.py").write_text("def answer():\n    return 43\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repository), "add", "app.py"], check=True)
    subprocess.run(["git", "-C", str(repository), "commit", "-qm", "update"], check=True)
    changed = GitRepositoryCollector(
        vault, GitRepositoryOptions(include=("*.md", "*.py"), max_files=10)
    ).collect(str(repository))
    assert changed.changed_sources == 1
    source_ids = {
        source["id"]
        for item in vault.list_documents()
        for source in (vault.get_document(item["id"]) or {})["sources"]
        if source["kind"] == "github"
    }
    assert len(source_ids) == 2


def test_wikipedia_bz2_dump_streams_main_namespace_and_skips_redirect(tmp_path: Path) -> None:
    xml = """<mediawiki xmlns='http://www.mediawiki.org/xml/export-0.11/'>
      <siteinfo><sitename>Wikipedia</sitename><dbname>enwiki</dbname><base>https://en.wikipedia.org/wiki/Main_Page</base></siteinfo>
      <page><title>Alpha</title><ns>0</ns><id>1</id><revision><id>11</id>
        <timestamp>2026-01-01T00:00:00Z</timestamp><text>Alpha article body.</text></revision></page>
      <page><title>Redirect</title><ns>0</ns><id>2</id><redirect title='Alpha'/><revision><id>12</id>
        <timestamp>2026-01-02T00:00:00Z</timestamp><text>#REDIRECT [[Alpha]]</text></revision></page>
      <page><title>Talk:Alpha</title><ns>1</ns><id>3</id><revision><id>13</id>
        <timestamp>2026-01-03T00:00:00Z</timestamp><text>Talk body.</text></revision></page>
    </mediawiki>"""
    dump = tmp_path / "wiki.xml.bz2"
    dump.write_bytes(bz2.compress(xml.encode("utf-8")))
    vault = _vault(tmp_path)
    report = WikipediaDumpCollector(
        vault, WikipediaDumpOptions(language="en", max_pages=10)
    ).collect(dump)
    assert report.created == 1
    assert report.skipped == 1
    detail = vault.get_document(vault.list_documents()[0]["id"])
    assert detail is not None
    assert detail["title"] == "Alpha"
    assert detail["language"] == "en"
    assert detail["sources"][0]["license"] == {"spdx": "CC-BY-SA-4.0"}


def test_pdf_collector_extracts_pages_without_overwriting_raw(tmp_path: Path) -> None:
    import base64

    from chimera.collector.pdf import PDFCollector, PDFCollectorOptions

    encoded = (
        "JVBERi0xLjMKJZOMi54gUmVwb3J0TGFiIEdlbmVyYXRlZCBQREYgZG9jdW1lbnQgKG9wZW5zb3VyY2UpCjEgMCBvYmoKPDwKL0YxIDIgMCBSCj4+CmVuZG9iagoyIDAgb2JqCjw8Ci9CYXNlRm9udCAvSGVsdmV0aWNhIC9FbmNvZGluZyAvV2luQW5zaUVuY29kaW5nIC9OYW1lIC9GMSAvU3VidHlwZSAvVHlwZTEgL1R5cGUgL0ZvbnQKPj4KZW5kb2JqCjMgMCBvYmoKPDwKL0NvbnRlbnRzIDggMCBSIC9NZWRpYUJveCBbIDAgMCA1OTUuMjc1NiA4NDEuODg5OCBdIC9QYXJlbnQgNyAwIFIgL1Jlc291cmNlcyA8PAovRm9udCAxIDAgUiAvUHJvY1NldCBbIC9QREYgL1RleHQgL0ltYWdlQiAvSW1hZ2VDIC9JbWFnZUkgXQo+PiAvUm90YXRlIDAgL1RyYW5zIDw8Cgo+PiAKICAvVHlwZSAvUGFnZQo+PgplbmRvYmoKNCAwIG9iago8PAovQ29udGVudHMgOSAwIFIgL01lZGlhQm94IFsgMCAwIDU5NS4yNzU2IDg0MS44ODk4IF0gL1BhcmVudCA3IDAgUiAvUmVzb3VyY2VzIDw8Ci9Gb250IDEgMCBSIC9Qcm9jU2V0IFsgL1BERiAvVGV4dCAvSW1hZ2VCIC9JbWFnZUMgL0ltYWdlSSBdCj4+IC9Sb3RhdGUgMCAvVHJhbnMgPDwKCj4+IAogIC9UeXBlIC9QYWdlCj4+CmVuZG9iago1IDAgb2JqCjw8Ci9QYWdlTW9kZSAvVXNlTm9uZSAvUGFnZXMgNyAwIFIgL1R5cGUgL0NhdGFsb2cKPj4KZW5kb2JqCjYgMCBvYmoKPDwKL0F1dGhvciAoYW5vbnltb3VzKSAvQ3JlYXRpb25EYXRlIChEOjIwMjYwODAyMTIxNzMxKzAwJzAwJykgL0NyZWF0b3IgKGFub255bW91cykgL0tleXdvcmRzICgpIC9Nb2REYXRlIChEOjIwMjYwODAyMTIxNzMxKzAwJzAwJykgL1Byb2R1Y2VyIChSZXBvcnRMYWIgUERGIExpYnJhcnkgLSBcKG9wZW5zb3VyY2VcKSkgCiAgL1N1YmplY3QgKHVuc3BlY2lmaWVkKSAvVGl0bGUgKHVudGl0bGVkKSAvVHJhcHBlZCAvRmFsc2UKPj4KZW5kb2JqCjcgMCBvYmoKPDwKL0NvdW50IDIgL0tpZHMgWyAzIDAgUiA0IDAgUiBdIC9UeXBlIC9QYWdlcwo+PgplbmRvYmoKOCAwIG9iago8PAovRmlsdGVyIFsgL0FTQ0lJODVEZWNvZGUgL0ZsYXRlRGVjb2RlIF0gL0xlbmd0aCAxMDkKPj4Kc3RyZWFtCkdhcFFoMEU9RiwwVVxIM1RccE5ZVF5RS2s/dGM+SVAsO1cjVTFeMjNpaFBFTV8/Q1c0S0lTaTwhWzdgI09CX3F1TzQ5XGlIai9cbGJoVV5CNyJrVVcyYmYhZi87NFdlTzpERkghL1JCYVoyfj5lbmRzdHJlYW0KZW5kb2JqCjkgMCBvYmoKPDwKL0ZpbHRlciBbIC9BU0NJSTg1RGVjb2RlIC9GbGF0ZURlY29kZSBdIC9MZW5ndGggMTE0Cj4+CnN0cmVhbQpHYXBRaDBFPUYsMFVcSDNUXHBOWVReUUtrP3RjPklQLDtXI1UxXjIzaWhQRU1fP0NXNEtJU2k8IVs3YCNPQl9zS2k3LWljXUctJ01gOlIiNG4lQVNoU0NFZXE8KSYoLi87NFdlTz1nXGghOlZjW1Vdfj5lbmRzdHJlYW0KZW5kb2JqCnhyZWYKMCAxMAowMDAwMDAwMDAwIDY1NTM1IGYgCjAwMDAwMDAwNjEgMDAwMDAgbiAKMDAwMDAwMDA5MiAwMDAwMCBuIAowMDAwMDAwMTk5IDAwMDAwIG4gCjAwMDAwMDA0MDIgMDAwMDAgbiAKMDAwMDAwMDYwNSAwMDAwMCBuIAowMDAwMDAwNjczIDAwMDAwIG4gCjAwMDAwMDA5MzQgMDAwMDAgbiAKMDAwMDAwMDk5OSAwMDAwMCBuIAowMDAwMDAxMTk4IDAwMDAwIG4gCnRyYWlsZXIKPDwKL0lEIApbPDhkOGMxNzhkMjExMzkwMGJmMTJjMDU4NmU0NDQwOTRjPjw4ZDhjMTc4ZDIxMTM5MDBiZjEyYzA1ODZlNDQ0MDk0Yz5dCiUgUmVwb3J0TGFiIGdlbmVyYXRlZCBQREYgZG9jdW1lbnQgLS0gZGlnZXN0IChvcGVuc291cmNlKQoKL0luZm8gNiAwIFIKL1Jvb3QgNSAwIFIKL1NpemUgMTAKPj4Kc3RhcnR4cmVmCjE0MDIKJSVFT0YK"
    )
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(base64.b64decode(encoded))
    original = pdf.read_bytes()
    vault = _vault(tmp_path)
    report = PDFCollector(vault, PDFCollectorOptions(language="en")).collect(pdf)
    assert report.created == 1
    detail = vault.get_document(vault.list_documents()[0]["id"])
    assert detail is not None
    assert detail["media_type"] == "application/pdf"
    assert "Hello Chimera PDF" in detail["content"]
    assert "Second Page Knowledge" in detail["content"]
    assert pdf.read_bytes() == original
