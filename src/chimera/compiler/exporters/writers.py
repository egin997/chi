from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from chimera.vault.deduplication import sha256_bytes


def _line(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def export_payload(sample: dict[str, Any], output_format: str) -> dict[str, Any]:
    messages = sample["messages"]
    metadata = sample["metadata"]
    if output_format == "generic_messages":
        payload = {
            "id": sample["id"],
            "task": sample["task"],
            "messages": messages,
            "metadata": metadata,
        }
        if sample.get("task") == "tool_sft":
            payload["tools"] = sample.get("input", {}).get("tools", [])
            payload["trajectory"] = sample.get("output", {}).get("trajectory", [])
        return payload
    if output_format == "sharegpt":
        role_map = {"system": "system", "user": "human", "assistant": "gpt"}
        return {
            "id": sample["id"],
            "conversations": [
                {"from": role_map[item["role"]], "value": item["content"]}
                for item in messages
            ],
            "metadata": metadata,
        }
    if output_format == "chatml":
        # Compatibility profile: messages JSONL with explicit ChatML format marker.
        # Model-specific control tokens are intentionally not embedded.
        return {
            "id": sample["id"],
            "format": "chatml-messages-v1",
            "messages": messages,
            "metadata": metadata,
        }
    raise ValueError(f"Unsupported output format: {output_format}")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> tuple[int, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(f"{_line(row)}\n" for row in rows).encode("utf-8")
    path.write_bytes(data)
    return data.count(b"\n"), sha256_bytes(data)


def write_json(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode(
        "utf-8"
    )
    path.write_bytes(data)
    return sha256_bytes(data)
