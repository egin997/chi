from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Iterable

from chimera.vault.deduplication import sha256_text, stable_id


@dataclass(frozen=True, slots=True)
class SplitAssignment:
    document_id: str
    lineage_group_id: str
    split: str


class _UnionFind:
    def __init__(self, values: Iterable[str]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        a, b = self.find(left), self.find(right)
        if a == b:
            return
        low, high = sorted((a, b))
        self.parent[high] = low


def _group_key(source_ids: list[str], document_ids: list[str]) -> str:
    payload = {"source_ids": sorted(source_ids), "document_ids": sorted(document_ids)}
    digest = sha256_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))
    return stable_id("lin", digest)


def lineage_groups(documents: list[dict[str, Any]]) -> dict[str, str]:
    """Return deterministic connected-component IDs over shared source lineage.

    Documents that share any source observation are kept in one component. This keeps
    historical versions of a source, as well as content-addressed documents shared by
    multiple sources, on the same dataset split.
    """
    document_ids = [str(document["id"]) for document in documents]
    union = _UnionFind(document_ids)
    first_by_source: dict[str, str] = {}
    sources_by_doc: dict[str, list[str]] = {}
    for document in documents:
        document_id = str(document["id"])
        source_ids = sorted({str(item) for item in document.get("source_ids", ()) if str(item)})
        sources_by_doc[document_id] = source_ids
        for source_id in source_ids:
            first = first_by_source.setdefault(source_id, document_id)
            union.union(document_id, first)

    members: dict[str, list[str]] = {}
    for document_id in document_ids:
        members.setdefault(union.find(document_id), []).append(document_id)

    group_ids: dict[str, str] = {}
    for component in members.values():
        source_ids = sorted({source for doc in component for source in sources_by_doc[doc]})
        group_id = _group_key(source_ids, component)
        for document_id in component:
            group_ids[document_id] = group_id
    return group_ids


def _unit_interval(seed: str, group_id: str) -> float:
    digest = hashlib.sha256(f"{seed}\0{group_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def assign_splits(documents: list[dict[str, Any]], split_spec: Any) -> dict[str, SplitAssignment]:
    groups = lineage_groups(documents)
    result: dict[str, SplitAssignment] = {}
    train_end = float(split_spec.train_ratio)
    validation_end = train_end + float(split_spec.validation_ratio)
    group_split: dict[str, str] = {}
    for group_id in sorted(set(groups.values())):
        value = _unit_interval(str(split_spec.seed), group_id)
        split = "train" if value < train_end else "validation" if value < validation_end else "test"
        group_split[group_id] = split
    for document_id, group_id in groups.items():
        result[document_id] = SplitAssignment(document_id, group_id, group_split[group_id])
    return result


def split_integrity(samples: list[dict[str, Any]]) -> dict[str, Any]:
    by_document: dict[str, set[str]] = {}
    by_source: dict[str, set[str]] = {}
    by_group: dict[str, set[str]] = {}
    for sample in samples:
        if not sample.get("valid"):
            continue
        metadata = sample["metadata"]
        split = str(metadata.get("split", "unsplit"))
        by_document.setdefault(str(sample["document_id"]), set()).add(split)
        group_id = str(metadata.get("lineage_group_id", ""))
        if group_id:
            by_group.setdefault(group_id, set()).add(split)
        for source_id in metadata.get("source_ids", []):
            by_source.setdefault(str(source_id), set()).add(split)
    document_leaks = sorted(key for key, value in by_document.items() if len(value) > 1)
    source_leaks = sorted(key for key, value in by_source.items() if len(value) > 1)
    lineage_leaks = sorted(key for key, value in by_group.items() if len(value) > 1)
    return {
        "passed": not (document_leaks or source_leaks or lineage_leaks),
        "document_leaks": document_leaks,
        "source_leaks": source_leaks,
        "lineage_group_leaks": lineage_leaks,
    }
