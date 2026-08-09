from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from chimera.evaluation_vault.identity import (
    EVAL_ITEM_CONTRACT,
    canonical_fingerprint,
    protected_fingerprints,
)
from chimera.vault.deduplication import stable_id


def _required_text(name: str, value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"evaluation item {name} must be a non-empty string")
    return value.strip()


@dataclass(frozen=True, slots=True)
class EvalItem:
    external_id: str
    task: str
    language: str
    modality: str
    input: dict[str, Any]
    expected: dict[str, Any]
    provenance: dict[str, Any]
    license: dict[str, Any]
    governance: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)
    held_out: bool = True

    def canonical_payload(self) -> dict[str, Any]:
        external_id = _required_text("external_id", self.external_id)
        task = _required_text("task", self.task)
        language = _required_text("language", self.language)
        modality = _required_text("modality", self.modality)
        if self.held_out is not True:
            raise ValueError("evaluation items must declare held_out=true")
        for name, value in (
            ("input", self.input),
            ("expected", self.expected),
            ("provenance", self.provenance),
            ("license", self.license),
            ("governance", self.governance),
            ("metadata", self.metadata),
        ):
            if not isinstance(value, dict):
                raise ValueError(f"evaluation item {name} must be an object")
        if not self.input or not self.expected:
            raise ValueError("evaluation item input and expected must be non-empty")
        if not self.provenance.get("source_id"):
            raise ValueError("evaluation item provenance.source_id is required")
        if not self.provenance.get("collected_at"):
            raise ValueError("evaluation item provenance.collected_at is required")
        if not self.license.get("status"):
            raise ValueError("evaluation item license.status is required")
        if self.governance.get("training_allowed") is not False:
            raise ValueError("evaluation item governance.training_allowed must be false")
        allowed_uses = self.governance.get("allowed_uses")
        if allowed_uses != ["evaluation"]:
            raise ValueError(
                "evaluation item governance.allowed_uses must be exactly ['evaluation']"
            )
        if (
            self.license.get("status") == "unknown"
            and self.governance.get("manual_review_required") is not True
        ):
            raise ValueError("unknown evaluation licenses require manual review")
        return {
            "contract": EVAL_ITEM_CONTRACT,
            "external_id": external_id,
            "task": task,
            "language": language,
            "modality": modality,
            "input": self.input,
            "expected": self.expected,
            "provenance": self.provenance,
            "license": self.license,
            "governance": self.governance,
            "metadata": self.metadata,
            "held_out": True,
        }

    def to_record(self) -> dict[str, Any]:
        payload = self.canonical_payload()
        fingerprint = canonical_fingerprint(payload)
        return {
            **payload,
            "item_id": stable_id("eval", fingerprint),
            "fingerprint": fingerprint,
            "protected_content_fingerprints": list(
                protected_fingerprints(self.input, self.expected)
            ),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "EvalItem":
        if not isinstance(payload, dict):
            raise ValueError("evaluation item must be an object")
        allowed = {
            "external_id", "task", "language", "modality", "input", "expected",
            "provenance", "license", "governance", "metadata", "held_out",
            "contract", "item_id", "fingerprint", "protected_content_fingerprints",
        }
        unknown = sorted(set(payload) - allowed)
        if unknown:
            raise ValueError(f"unknown evaluation item fields: {', '.join(unknown)}")
        kwargs = {
            name: payload[name]
            for name in ("external_id", "task", "language", "modality", "input", "expected", "provenance", "license", "governance")
            if name in payload
        }
        kwargs["metadata"] = payload.get("metadata", {})
        kwargs["held_out"] = payload.get("held_out", False)
        try:
            item = cls(**kwargs)
        except TypeError as exc:
            raise ValueError(f"missing required evaluation item field: {exc}") from exc
        if any(
            name in payload
            for name in ("contract", "item_id", "fingerprint", "protected_content_fingerprints")
        ):
            record = item.to_record()
            for name in ("contract", "item_id", "fingerprint", "protected_content_fingerprints"):
                if name in payload and payload[name] != record[name]:
                    raise ValueError(f"evaluation item {name} does not match canonical identity")
        return item
