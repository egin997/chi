from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import asdict, dataclass

from chimera.intelligence.profile import ScoringSpec

SCORER_VERSION = "lexical_ensemble_v1"

_TOKEN = re.compile(r"[^\W_]+", flags=re.UNICODE)


@dataclass(frozen=True, slots=True)
class SimilarityEvidence:
    vector_similarity: float
    token_jaccard: float
    char_ngram_cosine: float
    length_ratio: float
    score: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def _tokens(text: str) -> set[str]:
    return set(_TOKEN.findall(text.casefold()))


def token_jaccard(left: str, right: str) -> float:
    left_tokens = _tokens(left)
    right_tokens = _tokens(right)
    if not left_tokens and not right_tokens:
        return 1.0
    union = left_tokens | right_tokens
    return len(left_tokens & right_tokens) / len(union) if union else 0.0


def _char_ngrams(text: str, size: int = 3) -> Counter[str]:
    compact = " ".join(_TOKEN.findall(text.casefold()))
    if len(compact) < size:
        return Counter({compact: 1}) if compact else Counter()
    return Counter(compact[index : index + size] for index in range(len(compact) - size + 1))


def char_ngram_cosine(left: str, right: str) -> float:
    a = _char_ngrams(left)
    b = _char_ngrams(right)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    dot = sum(value * b.get(key, 0) for key, value in a.items())
    norm_a = math.sqrt(sum(value * value for value in a.values()))
    norm_b = math.sqrt(sum(value * value for value in b.values()))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def length_ratio(left: str, right: str) -> float:
    larger = max(len(left), len(right))
    return min(len(left), len(right)) / larger if larger else 1.0


def score_pair(
    left: str,
    right: str,
    *,
    vector_similarity: float,
    spec: ScoringSpec,
) -> SimilarityEvidence:
    vector_value = max(0.0, vector_similarity)
    token_value = token_jaccard(left, right)
    char_value = char_ngram_cosine(left, right)
    length_value = length_ratio(left, right)
    score = (
        vector_value * spec.vector_weight
        + token_value * spec.token_jaccard_weight
        + char_value * spec.char_ngram_weight
        + length_value * spec.length_ratio_weight
    )
    return SimilarityEvidence(
        vector_similarity=round(vector_value, 12),
        token_jaccard=round(token_value, 12),
        char_ngram_cosine=round(char_value, 12),
        length_ratio=round(length_value, 12),
        score=round(max(0.0, min(1.0, score)), 12),
    )
