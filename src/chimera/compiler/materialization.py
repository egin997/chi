from __future__ import annotations

from dataclasses import asdict
from typing import Any, Protocol

from chimera.compiler.chunking import chunk_profile_id, make_chunks
from chimera.vault.sqlite import SQLiteVault


class ChunkingContract(Protocol):
    max_chars: int
    overlap_chars: int
    min_chars: int
    algorithm: str


def materialize_chunks(
    database: SQLiteVault,
    documents: list[dict[str, Any]],
    chunking: ChunkingContract,
) -> tuple[str, list[dict[str, Any]]]:
    profile_id = chunk_profile_id(chunking)
    database.upsert_chunk_profile(profile_id=profile_id, config=asdict(chunking))
    chunks: list[dict[str, Any]] = []
    for document in documents:
        expected = make_chunks(document["id"], document["content"], chunking)
        existing = database.list_chunks(
            document_id=document["id"], profile_id=profile_id
        )
        if not existing:
            for chunk in expected:
                database.insert_chunk(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    profile_id=chunk.profile_id,
                    ordinal=chunk.ordinal,
                    content=chunk.content,
                    start_char=chunk.start_char,
                    end_char=chunk.end_char,
                    checksum=chunk.checksum,
                )
            existing = database.list_chunks(
                document_id=document["id"], profile_id=profile_id
            )
        expected_signature = [
            (
                item.id,
                item.ordinal,
                item.start_char,
                item.end_char,
                item.checksum,
                item.content,
            )
            for item in expected
        ]
        existing_signature = [
            (
                str(item["id"]),
                int(item["ordinal"]),
                int(item["start_char"]),
                int(item["end_char"]),
                str(item["checksum"]),
                str(item["content"]),
            )
            for item in existing
        ]
        if existing_signature != expected_signature:
            raise RuntimeError(
                "Persisted chunks do not match their immutable chunk profile; "
                "use a new chunking.algorithm version instead of mutating old chunks"
            )
        chunks.extend(dict(row) for row in existing)
    database.commit()
    if not chunks:
        raise ValueError("Selected documents produced zero chunks")
    return profile_id, chunks
