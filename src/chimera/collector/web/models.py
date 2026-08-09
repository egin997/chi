from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class WebCollectorOptions:
    includes: tuple[str, ...] = ()
    excludes: tuple[str, ...] = ()
    max_pages: int = 1000
    max_depth: int = 20
    requests_per_second: float = 1.0
    retries: int = 2
    timeout: float = 20.0
    max_bytes: int = 10 * 1024 * 1024
    user_agent: str = "ChimeraBot/0.2 (+local-knowledge-collector)"
    respect_robots: bool = True
    include_subdomains: bool = False
    discover_sitemaps: bool = True
    max_sitemaps: int = 100

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class WebCollectionReport:
    run_id: str
    mode: str
    seed_url: str
    discovered: int = 0
    attempted: int = 0
    succeeded: int = 0
    created_documents: int = 0
    duplicate_documents: int = 0
    new_sources: int = 0
    changed_sources: int = 0
    unchanged_sources: int = 0
    skipped: int = 0
    failed: int = 0
    status: str = "running"
    errors: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
