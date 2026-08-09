from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse
from collections.abc import Callable
from typing import Any, Protocol, TypeVar

from chimera.publisher.models import ChapterSpec, GeneratedSection, OutlinePlan
from chimera.vault.deduplication import sha256_text, stable_id

T = TypeVar("T")
Transport = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]


class StructuredGenerationProvider(Protocol):
    @property
    def descriptor(self) -> dict[str, object]: ...

    @property
    def fingerprint(self) -> str: ...

    def generate_structured(
        self,
        *,
        schema: type[T],
        system_prompt: str,
        user_prompt: str,
        context: list[str],
        temperature: float | None = None,
    ) -> T: ...


_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_CODE_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _first_sentence(text: str) -> str:
    cleaned = " ".join(text.split())
    cleaned = re.sub(r"^(?:#{1,6}\s*)+", "", cleaned).strip()
    if not cleaned:
        return ""
    return _SENTENCE.split(cleaned, maxsplit=1)[0].strip()


def _json_fingerprint(value: dict[str, object]) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return stable_id("provider", sha256_text(encoded))


def structured_request_fingerprint(
    schema: type[Any], user_prompt: str, context: list[str]
) -> str:
    payload = {
        "schema": schema.__name__,
        "user_prompt": user_prompt,
        "context": context,
    }
    return stable_id(
        "request",
        sha256_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))),
    )


def _strip_json_wrapper(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = _CODE_FENCE.sub("", stripped).strip()
    first_object = stripped.find("{")
    last_object = stripped.rfind("}")
    if first_object >= 0 and last_object > first_object:
        return stripped[first_object : last_object + 1]
    return stripped


def _decode_schema(schema: type[T], raw: dict[str, Any], request: dict[str, Any]) -> T:
    if schema is OutlinePlan:
        chapters_raw = raw.get("chapters")
        if not isinstance(chapters_raw, list) or not chapters_raw:
            raise ValueError("OutlinePlan.chapters must be a non-empty list")
        chapters: list[ChapterSpec] = []
        recipe_id = str(request.get("recipe_id") or "publication")
        for index, item in enumerate(chapters_raw, start=1):
            if not isinstance(item, dict):
                raise ValueError("Each outline chapter must be an object")
            title = str(item.get("title") or "").strip()
            objective = str(item.get("objective") or "").strip()
            section_titles_raw = item.get("section_titles")
            required_topics_raw = item.get("required_topics", [])
            if not title or not objective:
                raise ValueError("Outline chapter title/objective must be non-empty")
            if not isinstance(section_titles_raw, list) or not section_titles_raw:
                raise ValueError("Outline chapter section_titles must be a non-empty list")
            if not isinstance(required_topics_raw, list):
                raise ValueError("Outline chapter required_topics must be a list")
            section_titles = tuple(str(value).strip() for value in section_titles_raw if str(value).strip())
            required_topics = tuple(str(value).strip() for value in required_topics_raw if str(value).strip())
            if len(section_titles) != len(section_titles_raw):
                raise ValueError("Outline section titles must not be empty")
            chapter_id = str(item.get("id") or "").strip() or stable_id(
                "chapter", sha256_text(f"{recipe_id}\0{index}\0{title}")
            )
            order_value = item.get("order", index)
            if isinstance(order_value, bool) or not isinstance(order_value, int) or order_value < 1:
                raise ValueError("Outline chapter order must be a positive integer")
            chapters.append(
                ChapterSpec(
                    id=chapter_id,
                    order=order_value,
                    title=title,
                    objective=objective,
                    section_titles=section_titles,
                    required_topics=required_topics,
                )
            )
        return OutlinePlan(chapters=tuple(chapters))  # type: ignore[return-value]

    if schema is GeneratedSection:
        content = raw.get("content")
        claims = raw.get("claims")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("GeneratedSection.content must be a non-empty string")
        if not isinstance(claims, list) or not claims:
            raise ValueError("GeneratedSection.claims must be a non-empty list")
        normalized_claims = tuple(str(item).strip() for item in claims if str(item).strip())
        if not normalized_claims:
            raise ValueError("GeneratedSection.claims must contain non-empty strings")
        return GeneratedSection(content=content.strip(), claims=normalized_claims)  # type: ignore[return-value]

    raise ValueError(f"Unsupported structured schema: {schema.__name__}")


def _schema_instruction(schema: type[Any]) -> str:
    if schema is OutlinePlan:
        return (
            'Return JSON with shape {"chapters":[{"order":1,"title":"...",'
            '"objective":"...","section_titles":["..."],"required_topics":["..."]}]}. '
            "Do not include prose outside JSON."
        )
    if schema is GeneratedSection:
        return (
            'Return JSON with shape {"content":"...","claims":["atomic factual claim", "..."]}. '
            "Claims must be atomic statements directly supported by the supplied evidence. "
            "Every factual assertion in content must be represented in claims; claims are not optional metadata. "
            "Do not include prose outside JSON."
        )
    raise ValueError(f"Unsupported structured schema: {schema.__name__}")


def _http_transport(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:1000]
        authorization = headers.get("Authorization", "")
        secret = authorization.removeprefix("Bearer ").strip()
        if secret:
            detail = detail.replace(secret, "[REDACTED]")
        raise RuntimeError(f"LLM provider HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"LLM provider request failed: {exc.reason}") from exc
    parsed = json.loads(body)
    if not isinstance(parsed, dict):
        raise RuntimeError("LLM provider returned a non-object response")
    return parsed


def _extract_chat_content(response: dict[str, Any]) -> str:
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("Provider response has no choices")
    first = choices[0]
    if not isinstance(first, dict):
        raise ValueError("Provider response choice is invalid")
    message = first.get("message")
    if not isinstance(message, dict):
        raise ValueError("Provider response has no message")
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        if parts:
            return "\n".join(parts)
    raise ValueError("Provider response message.content is not text")


class FakeProvider:
    """Deterministic offline provider for acceptance tests and pipeline development."""

    @property
    def descriptor(self) -> dict[str, object]:
        return {
            "provider": "fake",
            "model": "chimera-fake-structured-v2",
            "prompt_contract": "publisher-p4",
            "deterministic": True,
        }

    @property
    def fingerprint(self) -> str:
        return _json_fingerprint(self.descriptor)

    def generate_structured(
        self,
        *,
        schema: type[T],
        system_prompt: str,
        user_prompt: str,
        context: list[str],
        temperature: float | None = None,
    ) -> T:
        del system_prompt, temperature
        request = json.loads(user_prompt)
        if schema is OutlinePlan:
            chapters: list[ChapterSpec] = []
            topics = [str(item) for item in request.get("topics", []) if str(item).strip()]
            for chapter_index in range(1, int(request["chapter_count"]) + 1):
                title = f"Bab {chapter_index}: {request['title']}"
                section_titles_list: list[str] = []
                required_topics: list[str] = []
                for section_index in range(1, int(request["sections_per_chapter"]) + 1):
                    global_index = (chapter_index - 1) * int(request["sections_per_chapter"]) + section_index - 1
                    topic = topics[global_index % len(topics)] if topics else f"Fokus {chapter_index}.{section_index}"
                    section_titles_list.append(f"{chapter_index}.{section_index} {topic}")
                    required_topics.append(topic)
                title_hash = sha256_text(f"{request['recipe_id']}\0{chapter_index}\0{title}")
                chapters.append(
                    ChapterSpec(
                        id=stable_id("chapter", title_hash),
                        order=chapter_index,
                        title=title,
                        objective=f"Mendukung tujuan publikasi untuk {request['audience']} pada bagian {chapter_index}.",
                        section_titles=tuple(section_titles_list),
                        required_topics=tuple(required_topics) + (request["objective"],),
                    )
                )
            return OutlinePlan(chapters=tuple(chapters))  # type: ignore[return-value]

        if schema is GeneratedSection:
            evidence_sentences = tuple(sentence for item in context if (sentence := _first_sentence(item)))
            if not evidence_sentences:
                raise ValueError("FakeProvider requires at least one non-empty context item")
            selected = evidence_sentences[:3]
            introduction = (
                f"Bagian **{request['section_title']}** membahas {request['objective']} "
                f"untuk pembaca {request['audience']}."
            )
            body = " ".join(selected)
            closing = f"Bagian ini memakai evidence terpilih untuk fokus {request['section_title']}."
            return GeneratedSection(content=f"{introduction}\n\n{body}\n\n{closing}", claims=selected)  # type: ignore[return-value]

        raise ValueError(f"FakeProvider does not support schema {schema.__name__}")


class OpenAICompatibleProvider:
    """Structured provider for OpenAI-compatible chat-completions endpoints.

    The API key is never included in descriptors, fingerprints, manifests, or errors.
    Structured JSON is validated locally and retried on malformed/schema-invalid output.
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str | None,
        model: str,
        timeout_seconds: float = 60.0,
        max_retries: int = 2,
        json_mode: bool = False,
        auth_mode: str = "bearer",
        transport: Transport | None = None,
    ) -> None:
        if not base_url.strip():
            raise ValueError("base_url must be non-empty")
        normalized_auth = auth_mode.strip().casefold()
        if normalized_auth not in {"bearer", "none"}:
            raise ValueError("auth_mode must be 'bearer' or 'none'")
        if normalized_auth == "bearer" and not (api_key or "").strip():
            raise ValueError("api_key must be non-empty when auth_mode='bearer'")
        if not model.strip():
            raise ValueError("model must be non-empty")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if max_retries < 0 or max_retries > 8:
            raise ValueError("max_retries must be between 0 and 8")
        parsed_base = urlparse(base_url)
        if parsed_base.scheme not in {"http", "https"} or not parsed_base.netloc:
            raise ValueError("base_url must be an absolute http(s) URL")
        if parsed_base.username or parsed_base.password or parsed_base.query or parsed_base.fragment:
            raise ValueError("base_url must not contain credentials, query parameters, or fragments")
        self.base_url = base_url.rstrip("/")
        self.api_key = (api_key or "").strip()
        self.auth_mode = normalized_auth
        self.model = model
        self.timeout_seconds = float(timeout_seconds)
        self.max_retries = int(max_retries)
        self.json_mode = bool(json_mode)
        self.transport = transport or _http_transport

    @property
    def descriptor(self) -> dict[str, object]:
        return {
            "provider": "openai-compatible",
            "model": self.model,
            "base_url": self.base_url,
            "prompt_contract": "publisher-p4",
            "deterministic": False,
            "max_retries": self.max_retries,
            "json_mode": self.json_mode,
            "auth_mode": self.auth_mode,
        }

    @property
    def fingerprint(self) -> str:
        return _json_fingerprint(self.descriptor)

    def generate_structured(
        self,
        *,
        schema: type[T],
        system_prompt: str,
        user_prompt: str,
        context: list[str],
        temperature: float | None = None,
    ) -> T:
        try:
            request_payload = json.loads(user_prompt)
        except json.JSONDecodeError as exc:
            raise ValueError("Structured provider user_prompt must be JSON") from exc
        if not isinstance(request_payload, dict):
            raise ValueError("Structured provider user_prompt must decode to an object")

        schema_instruction = _schema_instruction(schema)
        correction = ""
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            system = f"{system_prompt.strip()}\n\n{schema_instruction}"
            if correction:
                system += "\n\nPrevious output failed validation. Correct it using this error: " + correction
            combined_user = json.dumps(
                {"request": request_payload, "evidence": context},
                ensure_ascii=False,
                sort_keys=True,
            )
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": combined_user},
                ],
                "temperature": 0.2 if temperature is None else float(temperature),
            }
            if self.json_mode:
                payload["response_format"] = {"type": "json_object"}
            headers = {
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "chimera-publisher/1",
            }
            if self.auth_mode == "bearer":
                headers["Authorization"] = f"Bearer {self.api_key}"
            response = self.transport(
                f"{self.base_url}/chat/completions",
                headers,
                payload,
                self.timeout_seconds,
            )
            try:
                content = _extract_chat_content(response)
                decoded = json.loads(_strip_json_wrapper(content))
                if not isinstance(decoded, dict):
                    raise ValueError("Structured output root must be a JSON object")
                return _decode_schema(schema, decoded, request_payload)
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                last_error = exc
                correction = f"{type(exc).__name__}: {exc}"
                if attempt >= self.max_retries:
                    break
        assert last_error is not None
        raise ValueError(
            f"Provider failed structured schema {schema.__name__} after {self.max_retries + 1} attempts: {last_error}"
        ) from last_error


class RecordedProvider:
    """Replay model-authored structured generations from an integrity-bound recording.

    This is useful for reproducible publication releases and offline audits. A
    recording is not a substitute for external endpoint admission; its
    descriptor says so explicitly.
    """

    def __init__(self, recording_path: Path) -> None:
        path = recording_path.resolve()
        if not path.is_file():
            raise ValueError(f"Publisher recording does not exist: {path}")
        raw = path.read_text(encoding="utf-8")
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError("Publisher recording must be valid JSON") from exc
        if not isinstance(payload, dict) or payload.get("contract") != "chimera.publisher_recording.v1":
            raise ValueError("Unsupported Publisher recording contract")
        entries = payload.get("entries")
        if not isinstance(entries, list) or not entries:
            raise ValueError("Publisher recording.entries must be a non-empty list")
        indexed: dict[tuple[str, str], dict[str, Any]] = {}
        for item in entries:
            if not isinstance(item, dict):
                raise ValueError("Publisher recording entry must be an object")
            schema_name = str(item.get("schema") or "").strip()
            request_fingerprint = str(item.get("request_fingerprint") or "").strip()
            response = item.get("response")
            if schema_name not in {"OutlinePlan", "GeneratedSection"}:
                raise ValueError(f"Unsupported Publisher recording schema: {schema_name!r}")
            if not request_fingerprint:
                raise ValueError("Publisher recording entry requires request_fingerprint")
            if not isinstance(response, dict):
                raise ValueError("Publisher recording entry.response must be an object")
            key = (schema_name, request_fingerprint)
            if key in indexed:
                raise ValueError("Publisher recording contains duplicate request bindings")
            indexed[key] = response
        origin = payload.get("origin", {})
        if not isinstance(origin, dict):
            raise ValueError("Publisher recording.origin must be an object")
        self.path = path
        self.recording_sha256 = sha256_text(raw)
        self.origin = {
            key: origin[key]
            for key in ("provider", "model", "created_at", "purpose")
            if key in origin and isinstance(origin[key], (str, int, float, bool))
        }
        self.entries = indexed

    @property
    def descriptor(self) -> dict[str, object]:
        return {
            "provider": "recorded",
            "recording_sha256": self.recording_sha256,
            "origin": self.origin,
            "prompt_contract": "publisher-p4",
            "deterministic": True,
            "external_endpoint_admitted": False,
        }

    @property
    def fingerprint(self) -> str:
        return _json_fingerprint(self.descriptor)

    def generate_structured(
        self,
        *,
        schema: type[T],
        system_prompt: str,
        user_prompt: str,
        context: list[str],
        temperature: float | None = None,
    ) -> T:
        del system_prompt, temperature
        try:
            request = json.loads(user_prompt)
        except json.JSONDecodeError as exc:
            raise ValueError("Recorded provider user_prompt must be JSON") from exc
        if not isinstance(request, dict):
            raise ValueError("Recorded provider user_prompt must decode to an object")
        fingerprint = structured_request_fingerprint(schema, user_prompt, context)
        response = self.entries.get((schema.__name__, fingerprint))
        if response is None:
            raise ValueError(
                f"Publisher recording has no bound response for {schema.__name__} request {fingerprint}"
            )
        return _decode_schema(schema, response, request)


def provider_from_environment(
    name: str, *, max_retries: int | None = None
) -> StructuredGenerationProvider:
    normalized = name.strip().casefold().replace("_", "-")
    if normalized == "fake":
        return FakeProvider()
    if normalized == "recorded":
        recording = os.environ.get("CHIMERA_LLM_RECORDING", "").strip()
        if not recording:
            raise ValueError(
                "Recorded Publisher provider is not configured; missing environment variable: "
                "CHIMERA_LLM_RECORDING"
            )
        return RecordedProvider(Path(recording))
    if normalized in {"openai-compatible", "production"}:
        base_url = os.environ.get("CHIMERA_LLM_BASE_URL", "").strip()
        api_key = os.environ.get("CHIMERA_LLM_API_KEY", "").strip()
        model = os.environ.get("CHIMERA_LLM_MODEL", "").strip()
        auth_mode = os.environ.get("CHIMERA_LLM_AUTH_MODE", "bearer").strip().casefold()
        missing = [
            variable
            for variable, value in (
                ("CHIMERA_LLM_BASE_URL", base_url),
                ("CHIMERA_LLM_MODEL", model),
            )
            if not value
        ]
        if auth_mode == "bearer" and not api_key:
            missing.append("CHIMERA_LLM_API_KEY")
        if missing:
            raise ValueError(
                "Production Publisher provider is not configured; missing environment variables: "
                + ", ".join(missing)
            )
        timeout = float(os.environ.get("CHIMERA_LLM_TIMEOUT_SECONDS", "60"))
        retries = (
            int(os.environ.get("CHIMERA_LLM_MAX_RETRIES", "2"))
            if max_retries is None
            else int(max_retries)
        )
        json_mode = os.environ.get("CHIMERA_LLM_JSON_MODE", "0").strip().casefold() in {"1", "true", "yes", "on"}
        return OpenAICompatibleProvider(
            base_url=base_url,
            api_key=api_key,
            model=model,
            timeout_seconds=timeout,
            max_retries=retries,
            json_mode=json_mode,
            auth_mode=auth_mode,
        )
    raise ValueError(f"Unsupported Publisher provider: {name!r}")
