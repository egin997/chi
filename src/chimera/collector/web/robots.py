from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

from chimera.collector.web.client import FetchError, HTTPClient


@dataclass(frozen=True, slots=True)
class RobotsDecision:
    allowed: bool
    robots_url: str
    status: str


@dataclass(slots=True)
class _RobotsEntry:
    parser: RobotFileParser | None
    robots_url: str
    status: str
    deny_all: bool = False
    sitemaps: tuple[str, ...] = ()


class RobotsPolicy:
    def __init__(self, client: HTTPClient, *, user_agent: str, respect: bool = True) -> None:
        self.client = client
        self.user_agent = user_agent
        self.respect = respect
        self._cache: dict[str, _RobotsEntry] = {}

    @staticmethod
    def _root(url: str) -> tuple[str, str]:
        parsed = urlsplit(url)
        root = urlunsplit((parsed.scheme, parsed.netloc, "", "", ""))
        return root, f"{root}/robots.txt"

    def _load(self, url: str) -> _RobotsEntry:
        root, robots_url = self._root(url)
        if root in self._cache:
            return self._cache[root]
        try:
            response = self.client.fetch(robots_url)
        except FetchError:
            entry = _RobotsEntry(None, robots_url, "unavailable")
        else:
            if response.status in {401, 403}:
                entry = _RobotsEntry(None, robots_url, f"http-{response.status}", deny_all=True)
            elif response.status >= 400:
                entry = _RobotsEntry(None, robots_url, f"http-{response.status}")
            else:
                text = response.body.decode(response.charset, errors="replace")
                parser = RobotFileParser()
                parser.set_url(robots_url)
                parser.parse(text.splitlines())
                sitemaps = tuple(
                    line.split(":", 1)[1].strip()
                    for line in text.splitlines()
                    if line.lower().startswith("sitemap:") and line.split(":", 1)[1].strip()
                )
                entry = _RobotsEntry(parser, robots_url, "parsed", sitemaps=sitemaps)
        self._cache[root] = entry
        return entry

    def decision(self, url: str) -> RobotsDecision:
        if not self.respect:
            _, robots_url = self._root(url)
            return RobotsDecision(True, robots_url, "ignored-by-configuration")
        entry = self._load(url)
        if entry.deny_all:
            allowed = False
        elif entry.parser is None:
            allowed = True
        else:
            allowed = entry.parser.can_fetch(self.user_agent, url)
        return RobotsDecision(allowed, entry.robots_url, entry.status)

    def sitemaps(self, url: str) -> tuple[str, ...]:
        return self._load(url).sitemaps
