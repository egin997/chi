from __future__ import annotations

import fnmatch
import posixpath
from urllib.parse import SplitResult, urljoin, urlsplit, urlunsplit


def canonicalize_url(url: str, *, base_url: str | None = None) -> str:
    joined = urljoin(base_url, url) if base_url else url
    parsed = urlsplit(joined)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme or '<none>'}")
    hostname = (parsed.hostname or "").lower().rstrip(".")
    if not hostname:
        raise ValueError(f"URL has no hostname: {url}")
    try:
        hostname = hostname.encode("idna").decode("ascii")
    except UnicodeError as exc:
        raise ValueError(f"Invalid hostname: {hostname}") from exc
    port = parsed.port
    if port and not ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
        netloc = f"{hostname}:{port}"
    else:
        netloc = hostname
    path = parsed.path or "/"
    trailing_slash = path.endswith("/")
    normalized_path = posixpath.normpath(path)
    if not normalized_path.startswith("/"):
        normalized_path = f"/{normalized_path}"
    if trailing_slash and normalized_path != "/":
        normalized_path += "/"
    return urlunsplit(SplitResult(scheme, netloc, normalized_path, parsed.query, ""))


def host_in_scope(url: str, root_url: str, *, include_subdomains: bool = False) -> bool:
    host = (urlsplit(url).hostname or "").lower()
    root_host = (urlsplit(root_url).hostname or "").lower()
    if host == root_host:
        return True
    return include_subdomains and host.endswith(f".{root_host}")


def path_matches(url: str, includes: tuple[str, ...], excludes: tuple[str, ...]) -> bool:
    parsed = urlsplit(url)
    target = parsed.path or "/"
    if parsed.query:
        target_with_query = f"{target}?{parsed.query}"
    else:
        target_with_query = target
    if includes and not any(
        fnmatch.fnmatch(target, pattern) or fnmatch.fnmatch(target_with_query, pattern)
        for pattern in includes
    ):
        return False
    return not any(
        fnmatch.fnmatch(target, pattern) or fnmatch.fnmatch(target_with_query, pattern)
        for pattern in excludes
    )
