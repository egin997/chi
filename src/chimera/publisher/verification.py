from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from chimera.publisher.models import PublicationClaim, PublicationDocument
from chimera.publisher.retrieval import RetrievedEvidence
from chimera.vault.deduplication import sha256_text, stable_id

_TOKEN = re.compile(r"\w+", re.UNICODE)
_NUMBER = re.compile(r"(?<!\w)[+-]?(?:\d+(?:[.,]\d+)?)(?:\s?%)?(?!\w)")
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
_NEGATION = {
    "tidak",
    "bukan",
    "tanpa",
    "jangan",
    "belum",
    "no",
    "not",
    "never",
    "without",
    "cannot",
    "can't",
    "dont",
    "don't",
    "doesnt",
    "doesn't",
}


def _tokens(text: str) -> set[str]:
    return {item.casefold() for item in _TOKEN.findall(text) if len(item) > 2}


def _normalize_number(value: str) -> str:
    return value.replace(" ", "").replace(",", ".").casefold()


def numeric_values(text: str) -> tuple[str, ...]:
    return tuple(_normalize_number(item) for item in _NUMBER.findall(text))


def _support_score(claim: str, evidence: str) -> float:
    claim_normalized = " ".join(claim.casefold().split())
    evidence_normalized = " ".join(evidence.casefold().split())
    if claim_normalized and claim_normalized in evidence_normalized:
        return 1.0
    claim_tokens = _tokens(claim)
    evidence_tokens = _tokens(evidence)
    if not claim_tokens:
        return 0.0
    return len(claim_tokens & evidence_tokens) / len(claim_tokens)


def _negation_signature(text: str) -> bool:
    return bool(_tokens(text) & _NEGATION)


def _best_evidence_sentence(claim: str, evidence: str) -> tuple[float, str]:
    sentences = [item.strip() for item in _SENTENCE.split(evidence) if item.strip()]
    if not sentences:
        return _support_score(claim, evidence), evidence
    ranked = [(_support_score(claim, sentence), sentence) for sentence in sentences]
    ranked.sort(key=lambda value: (-value[0], value[1]))
    return ranked[0]


@dataclass(frozen=True, slots=True)
class ClaimEvidenceMatch:
    chunk_ids: tuple[str, ...]
    support_score: float
    numeric_claim: bool
    numeric_values: tuple[str, ...]
    numeric_evidence_match: bool
    verification_status: str


def match_claim_to_evidence(
    claim: str,
    evidence: Iterable[RetrievedEvidence],
    *,
    minimum_support_score: float = 0.35,
) -> ClaimEvidenceMatch:
    claim_numbers = numeric_values(claim)
    candidates: list[tuple[float, RetrievedEvidence, bool, bool]] = []
    for item in evidence:
        score, supporting_sentence = _best_evidence_sentence(claim, item.content)
        evidence_numbers = set(numeric_values(supporting_sentence))
        numbers_match = all(value in evidence_numbers for value in claim_numbers)
        negation_match = _negation_signature(claim) == _negation_signature(supporting_sentence)
        candidates.append((score, item, numbers_match, negation_match))
    candidates.sort(key=lambda value: (-value[0], value[1].reference.chunk_id))
    if not candidates:
        return ClaimEvidenceMatch((), 0.0, bool(claim_numbers), claim_numbers, not claim_numbers, "unsupported")

    best_score = candidates[0][0]
    numeric_match = any(
        score >= minimum_support_score and numbers_match and negation_match
        for score, _, numbers_match, negation_match in candidates
    )
    eligible = [
        item.reference.chunk_id
        for score, item, numbers_match, negation_match in candidates
        if score >= minimum_support_score
        and (not claim_numbers or numbers_match)
        and negation_match
        and score >= max(minimum_support_score, best_score * 0.85)
    ]
    supported = bool(eligible) and (not claim_numbers or numeric_match)
    if supported:
        status = "verified_numeric" if claim_numbers else "verified_textual"
    elif claim_numbers and not numeric_match:
        status = "numeric_mismatch"
    else:
        status = "insufficient_evidence"
    return ClaimEvidenceMatch(
        chunk_ids=tuple(sorted(set(eligible))),
        support_score=round(best_score, 6),
        numeric_claim=bool(claim_numbers),
        numeric_values=claim_numbers,
        numeric_evidence_match=(not claim_numbers) or numeric_match,
        verification_status=status,
    )


def build_verified_claims(
    document: PublicationDocument,
    evidence_by_section_id: dict[str, tuple[RetrievedEvidence, ...]],
) -> list[PublicationClaim]:
    claims: list[PublicationClaim] = []
    for chapter in document.chapters:
        for section in chapter.sections:
            evidence = evidence_by_section_id.get(section.id, ())
            for index, text in enumerate(section.claims):
                match = match_claim_to_evidence(text, evidence)
                content_score = _support_score(text, section.content)
                claims.append(
                    PublicationClaim(
                        id=stable_id("claim", sha256_text(f"{section.id}\0{index}\0{text}")),
                        text=text,
                        section_id=section.id,
                        evidence_chunk_ids=match.chunk_ids,
                        supported_by_retrieved_evidence=bool(match.chunk_ids),
                        support_score=match.support_score,
                        verification_status=match.verification_status,
                        numeric_claim=match.numeric_claim,
                        numeric_values=match.numeric_values,
                        numeric_evidence_match=match.numeric_evidence_match,
                        content_support_score=round(content_score, 6),
                        claim_reflected_in_section=content_score >= 0.35,
                    )
                )
    return claims
