from __future__ import annotations

import re
from itertools import combinations
from typing import Any

from chimera.publisher.editorial import editorial_audit
from chimera.publisher.models import PublicationClaim, PublicationDocument, PublicationRecipe

_TOKEN = re.compile(r"\w+", re.UNICODE)
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def _tokens(text: str) -> set[str]:
    return {item.casefold() for item in _TOKEN.findall(text) if len(item) > 2}


def _jaccard(left: str, right: str) -> float:
    a = _tokens(left)
    b = _tokens(right)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _claim_coverage(section_content: str, claims: tuple[str, ...]) -> tuple[int, int, list[str]]:
    meta_prefixes = (
        "bagian ",
        "bagian ini ",
        "bab ini ",
        "section ",
        "this section ",
        "this chapter ",
    )
    candidates = [
        item.strip()
        for item in _SENTENCE.split(section_content)
        if len(_tokens(item)) >= 5
        and not item.strip().endswith("?")
        and not item.strip().casefold().startswith(meta_prefixes)
    ]
    uncovered: list[str] = []
    for sentence in candidates:
        sentence_tokens = _tokens(sentence)
        best = 0.0
        for claim in claims:
            claim_tokens = _tokens(claim)
            if not sentence_tokens or not claim_tokens:
                continue
            # Coverage is measured against the smaller statement so a concise
            # atomic claim can legitimately cover a longer prose sentence.
            overlap = len(sentence_tokens & claim_tokens) / min(
                len(sentence_tokens), len(claim_tokens)
            )
            best = max(best, overlap)
        if best < 0.65:
            uncovered.append(sentence[:240])
    return len(candidates) - len(uncovered), len(candidates), uncovered


def evaluate_publication(
    *,
    document: PublicationDocument,
    claims: list[PublicationClaim],
    recipe: PublicationRecipe,
) -> dict[str, Any]:
    sections = [section for chapter in document.chapters for section in chapter.sections]
    reference_chunk_ids = {reference.chunk_id for reference in document.references}
    supported = sum(item.supported_by_retrieved_evidence for item in claims)
    unsupported_claim_ids = [item.id for item in claims if not item.supported_by_retrieved_evidence]
    numeric_mismatch_claim_ids = [
        item.id for item in claims if item.numeric_claim and not item.numeric_evidence_match
    ]
    claim_not_reflected_ids = [
        item.id for item in claims if not item.claim_reflected_in_section
    ]
    low_support_claim_ids = [
        item.id
        for item in claims
        if item.supported_by_retrieved_evidence and item.support_score < 0.35
    ]
    orphan_claim_ids = [
        item.id
        for item in claims
        if any(chunk_id not in reference_chunk_ids for chunk_id in item.evidence_chunk_ids)
    ]
    sections_without_evidence = [section.id for section in sections if not section.evidence]
    claim_coverage_rows: list[dict[str, object]] = []
    factual_sentence_count = 0
    covered_sentence_count = 0
    for section in sections:
        covered, total, uncovered = _claim_coverage(section.content, section.claims)
        covered_sentence_count += covered
        factual_sentence_count += total
        claim_coverage_rows.append(
            {
                "section_id": section.id,
                "covered_statement_count": covered,
                "candidate_statement_count": total,
                "uncovered_statements": uncovered,
            }
        )

    exact_duplicates: list[tuple[str, str]] = []
    near_duplicates: list[dict[str, object]] = []
    for left, right in combinations(sections, 2):
        left_normalized = " ".join(left.content.casefold().split())
        right_normalized = " ".join(right.content.casefold().split())
        if left_normalized == right_normalized:
            exact_duplicates.append((left.id, right.id))
            continue
        similarity = _jaccard(left.content, right.content)
        if similarity >= 0.94:
            near_duplicates.append(
                {
                    "left_section_id": left.id,
                    "right_section_id": right.id,
                    "similarity": round(similarity, 6),
                }
            )

    word_counts = {
        chapter.id: sum(len(_TOKEN.findall(section.content)) for section in chapter.sections)
        for chapter in document.chapters
    }
    low_length_chapters = [
        chapter_id
        for chapter_id, count in word_counts.items()
        if count < max(80, int(recipe.target_words_per_chapter * 0.25))
    ]

    section_count = len(sections)
    claim_count = len(claims)
    evidence_coverage = 1.0 if not sections else (section_count - len(sections_without_evidence)) / section_count
    claim_support = 1.0 if not claims else supported / claim_count
    claim_coverage_ratio = (
        1.0 if factual_sentence_count == 0 else covered_sentence_count / factual_sentence_count
    )
    structure_ok = (
        len(document.chapters) == recipe.chapter_count
        and section_count == recipe.chapter_count * recipe.sections_per_chapter
    )
    editorial = editorial_audit(document)

    blocking: list[str] = []
    if not structure_ok:
        blocking.append("structure_mismatch")
    if unsupported_claim_ids:
        blocking.append("unsupported_claims")
    if numeric_mismatch_claim_ids:
        blocking.append("numeric_claim_mismatch")
    if claim_not_reflected_ids:
        blocking.append("claim_not_reflected_in_section")
    if orphan_claim_ids:
        blocking.append("orphan_claim_evidence")
    if sections_without_evidence:
        blocking.append("sections_without_evidence")
    if exact_duplicates:
        blocking.append("exact_duplicate_sections")
    if claim_coverage_ratio < recipe.minimum_claim_coverage_ratio:
        blocking.append("content_claim_coverage_below_minimum")
    blocking.extend(str(item) for item in editorial["blocking_failures"])
    blocking = list(dict.fromkeys(blocking))

    score = 100.0
    score -= len(unsupported_claim_ids) * 10
    score -= len(numeric_mismatch_claim_ids) * 12
    score -= len(claim_not_reflected_ids) * 8
    score -= len(orphan_claim_ids) * 10
    score -= len(sections_without_evidence) * 8
    score -= len(exact_duplicates) * 12
    if claim_coverage_ratio < recipe.minimum_claim_coverage_ratio:
        score -= min(20, round((recipe.minimum_claim_coverage_ratio - claim_coverage_ratio) * 50, 2))
    score -= len(near_duplicates) * 6
    score -= len(editorial["blocking_failures"]) * 12
    score -= min(6, int(editorial["metrics"]["repeated_boilerplate_sentences"]) * 2)
    if not structure_ok:
        score -= 20
    score -= min(8, len(low_length_chapters) * 2)
    score = round(max(0.0, score), 2)
    if score < recipe.minimum_publication_quality_score:
        blocking.append("quality_score_below_minimum")
    blocking = list(dict.fromkeys(blocking))

    warnings = (
        (["Some chapters are much shorter than the recipe target."] if low_length_chapters else [])
        + (["Near-duplicate sections were detected and should be reviewed."] if near_duplicates else [])
        + list(editorial["warnings"])
    )

    return {
        "contract": "chimera.publication_quality.v2",
        "status": "pass" if not blocking else "fail",
        "score": score,
        "blocking_failures": blocking,
        "metrics": {
            "structure_ok": structure_ok,
            "minimum_required_score": recipe.minimum_publication_quality_score,
            "chapter_count": len(document.chapters),
            "section_count": section_count,
            "claim_count": claim_count,
            "supported_claim_count": supported,
            "claim_support_ratio": round(claim_support, 6),
            "content_claim_coverage_ratio": round(claim_coverage_ratio, 6),
            "minimum_claim_coverage_ratio": recipe.minimum_claim_coverage_ratio,
            "evidence_coverage_ratio": round(evidence_coverage, 6),
            "numeric_claim_count": sum(item.numeric_claim for item in claims),
            "numeric_mismatch_claim_count": len(numeric_mismatch_claim_ids),
            "low_support_claim_count": len(low_support_claim_ids),
            "claim_not_reflected_count": len(claim_not_reflected_ids),
            "exact_duplicate_section_pairs": len(exact_duplicates),
            "near_duplicate_section_pairs": len(near_duplicates),
            "chapter_word_counts": word_counts,
            "editorial": editorial["metrics"],
        },
        "details": {
            "unsupported_claim_ids": unsupported_claim_ids,
            "numeric_mismatch_claim_ids": numeric_mismatch_claim_ids,
            "low_support_claim_ids": low_support_claim_ids,
            "claim_not_reflected_ids": claim_not_reflected_ids,
            "orphan_claim_ids": orphan_claim_ids,
            "sections_without_evidence": sections_without_evidence,
            "exact_duplicate_sections": exact_duplicates,
            "near_duplicate_sections": near_duplicates,
            "claim_coverage": claim_coverage_rows,
            "low_length_chapters": low_length_chapters,
            "editorial": editorial["details"],
        },
        "warnings": warnings,
        "scope_note": (
            "Deterministic structural, evidence-alignment, numeric-claim, duplication, and editorial gate. "
            "It verifies that claims are traceable to retrieved evidence; it does not independently prove "
            "that the upstream source itself is true."
        ),
    }
