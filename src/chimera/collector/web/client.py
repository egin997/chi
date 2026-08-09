from __future__ import annotations

import email.message
import time
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener
from urllib.parse import urlsplit


class FetchError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class HTTPResponse:
    requested_url: str
    final_url: str
    status: int
    headers: dict[str, str]
    body: bytes

    @property
    def content_type(self) -> str:
        value = self.headers.get("content-type", "")
        return value.split(";", 1)[0].strip().lower()

    @property
    def charset(self) -> str:
        message = email.message.Message()
        message["content-type"] = self.headers.get("content-type", "")
        return message.get_content_charset() or "utf-8"


class RateLimiter:
    def __init__(self, requests_per_second: float) -> None:
        if requests_per_second <= 0:
            raise ValueError("requests_per_second must be greater than zero")
        self.minimum_interval = 1.0 / requests_per_second
        self._last_request: dict[str, float] = {}

    def wait(self, url: str) -> None:
        host = (urlsplit(url).hostname or "").lower()
        previous = self._last_request.get(host)
        if previous is not None:
            remaining = self.minimum_interval - (time.monotonic() - previous)
            if remaining > 0:
                time.sleep(remaining)
        self._last_request[host] = time.monotonic()


class HTTPClient:
    def __init__(
        self,
        *,
        user_agent: str,
        requests_per_second: float = 1.0,
        retries: int = 2,
        timeout: float = 20.0,
        max_bytes: int = 10 * 1024 * 1024,
    ) -> None:
        self.user_agent = user_agent
        self.retries = max(0, retries)
        self.timeout = timeout
        self.max_bytes = max_bytes
        self.rate_limiter = RateLimiter(requests_per_second)
        self.opener = build_opener()

    @staticmethod
    def _headers(headers: object) -> dict[str, str]:
        return {key.lower(): value for key, value in headers.items()}  # type: ignore[attr-defined]

    def _read_limited(self, response: object) -> bytes:
        body = response.read(self.max_bytes + 1)  # type: ignore[attr-defined]
        if len(body) > self.max_bytes:
            raise FetchError(f"Response exceeds max_bytes={self.max_bytes}")
        return body

    def fetch(self, url: str, *, headers: dict[str, str] | None = None) -> HTTPResponse:
        request_headers = {"User-Agent": self.user_agent, "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.5"}
        request_headers.update(headers or {})
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            self.rate_limiter.wait(url)
            request = Request(url, headers=request_headers)
            try:
                with self.opener.open(request, timeout=self.timeout) as response:
                    status = int(response.getcode())
                    response_headers = self._headers(response.headers)
                    if status >= 500 and attempt < self.retries:
                        time.sleep(min(2**attempt, 4))
                        continue
                    body = self._read_limited(response)
                    return HTTPResponse(
                        requested_url=url,
                        final_url=response.geturl(),
                        status=status,
                        headers=response_headers,
                        body=body,
                    )
            except HTTPError as exc:
                if exc.code == 304:
                    return HTTPResponse(
                        requested_url=url,
                        final_url=exc.geturl(),
                        status=304,
                        headers=self._headers(exc.headers),
                        body=b"",
                    )
                if exc.code in {408, 425, 429, 500, 502, 503, 504} and attempt < self.retries:
                    retry_after = exc.headers.get("Retry-After")
                    try:
                        delay = float(retry_after) if retry_after else min(2**attempt, 4)
                    except ValueError:
                        delay = min(2**attempt, 4)
                    time.sleep(min(delay, 30.0))
                    last_error = exc
                    continue
                raise FetchError(f"HTTP {exc.code} for {url}") from exc
            except (URLError, TimeoutError, OSError) as exc:
                last_error = exc
                if attempt < self.retries:
                    time.sleep(min(2**attempt, 4))
                    continue
                break
        raise FetchError(f"Failed to fetch {url}: {last_error}")
