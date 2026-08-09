from __future__ import annotations

import fnmatch
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from chimera.collector.models import CollectionReport
from chimera.core.models import Document, Source, utc_now_iso
from chimera.parsers.text import decode_text, normalize_text
from chimera.vault.deduplication import sha256_text, stable_id
from chimera.vault.repository import KnowledgeVault

_CODE_MEDIA_TYPES = {
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".rst": "text/x-rst",
    ".py": "text/x-python",
    ".js": "text/javascript",
    ".jsx": "text/javascript",
    ".ts": "text/typescript",
    ".tsx": "text/typescript",
    ".java": "text/x-java-source",
    ".go": "text/x-go",
    ".rs": "text/x-rust",
    ".c": "text/x-c",
    ".h": "text/x-c",
    ".cpp": "text/x-c++",
    ".hpp": "text/x-c++",
    ".cs": "text/x-csharp",
    ".rb": "text/x-ruby",
    ".php": "text/x-php",
    ".sh": "text/x-shellscript",
    ".sql": "application/sql",
    ".json": "application/json",
    ".yaml": "application/yaml",
    ".yml": "application/yaml",
    ".toml": "application/toml",
    ".xml": "application/xml",
    ".html": "text/html",
    ".htm": "text/html",
    ".css": "text/css",
}
_SKIP_PARTS = {".git", ".venv", "venv", "node_modules", "vendor", "dist", "build", "target", "__pycache__"}


@dataclass(frozen=True, slots=True)
class GitRepositoryOptions:
    git_executable: str = "git"
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    max_files: int = 10000
    max_file_bytes: int = 2 * 1024 * 1024
    ref: str | None = None


def _run_git(executable: str, repository: Path, *arguments: str) -> str:
    try:
        result = subprocess.run(
            [executable, "-C", str(repository), *arguments],
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(f"Git executable not found: {executable}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Git command timed out after 120 seconds") from exc
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "git command failed")
    return result.stdout.strip()


class GitRepositoryCollector:
    def __init__(self, vault: KnowledgeVault, options: GitRepositoryOptions | None = None) -> None:
        self.vault = vault
        self.options = options or GitRepositoryOptions()

    def _matches(self, relative: str) -> bool:
        if self.options.include and not any(fnmatch.fnmatch(relative, pattern) for pattern in self.options.include):
            return False
        if any(fnmatch.fnmatch(relative, pattern) for pattern in self.options.exclude):
            return False
        return True

    def _files(self, root: Path) -> Iterator[Path]:
        count = 0
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            relative = path.relative_to(root)
            if any(part in _SKIP_PARTS for part in relative.parts):
                continue
            if path.suffix.casefold() not in _CODE_MEDIA_TYPES:
                continue
            if not self._matches(relative.as_posix()):
                continue
            if path.stat().st_size > self.options.max_file_bytes:
                continue
            yield path
            count += 1
            if count >= self.options.max_files:
                return

    def _prepare(self, source: str) -> tuple[Path, tempfile.TemporaryDirectory[str] | None]:
        local = Path(source).expanduser()
        if local.exists():
            root = Path(_run_git(self.options.git_executable, local.resolve(), "rev-parse", "--show-toplevel"))
            return root, None
        temporary = tempfile.TemporaryDirectory(prefix="chimera-git-")
        command = [self.options.git_executable, "clone", "--depth", "1"]
        if self.options.ref:
            command.extend(["--branch", self.options.ref])
        command.extend([source, temporary.name])
        try:
            result = subprocess.run(
                command, check=False, capture_output=True, text=True, timeout=600
            )
        except FileNotFoundError as exc:
            temporary.cleanup()
            raise RuntimeError(f"Git executable not found: {self.options.git_executable}") from exc
        except subprocess.TimeoutExpired as exc:
            temporary.cleanup()
            raise RuntimeError("Git clone timed out after 600 seconds") from exc
        if result.returncode != 0:
            temporary.cleanup()
            raise RuntimeError(result.stderr.strip() or "git clone failed")
        return Path(temporary.name), temporary

    def collect(self, source: str) -> CollectionReport:
        root, temporary = self._prepare(source)
        try:
            commit = _run_git(self.options.git_executable, root, "rev-parse", "HEAD")
            try:
                remote = _run_git(self.options.git_executable, root, "remote", "get-url", "origin")
            except RuntimeError:
                remote = root.as_uri()
            files = list(self._files(root))
            report = CollectionReport(
                collector="github",
                discovered=len(files),
                metadata={"repository": remote, "commit": commit, "ref": self.options.ref},
            )
            for path in files:
                relative = path.relative_to(root).as_posix()
                locator = f"git+{remote}@{commit}#{relative}"
                stable_source_identity = f"git\x1f{remote}\x1f{relative}"
                try:
                    raw = path.read_bytes()
                    text = normalize_text(decode_text(raw))
                    if not text:
                        report.skipped += 1
                        continue
                    source_id = stable_id("src", sha256_text(stable_source_identity))
                    source_model = Source(
                        id=source_id,
                        kind="github",
                        locator=locator,
                        metadata={"repository": remote, "commit": commit, "relative_path": relative},
                        collected_at=utc_now_iso(),
                    )
                    document = Document(
                        id="",
                        source_id=source_id,
                        title=relative,
                        content=text,
                        media_type=_CODE_MEDIA_TYPES[path.suffix.casefold()],
                        language=None,
                        metadata={"relative_path": relative, "repository": remote, "commit": commit},
                        provenance={"collector": "github", "repository": remote, "commit": commit, "path": relative},
                        license={},
                    )
                    outcome = self.vault.ingest_document(
                        source=source_model,
                        document=document,
                        raw_bytes=raw,
                        raw_suffix=path.suffix.casefold() or ".txt",
                        observation_metadata={"repository": remote, "relative_path": relative},
                    )
                    report.record_outcome(outcome)
                except UnicodeDecodeError:
                    report.skipped += 1
                except Exception as exc:
                    report.record_error(locator, exc)
            return report
        finally:
            if temporary is not None:
                temporary.cleanup()
