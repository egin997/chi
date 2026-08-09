from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from chimera.intelligence.embeddings import cosine, make_embedding_provider
from chimera.intelligence.profile import SemanticDedupProfile
from chimera.intelligence.scoring import SCORER_VERSION, score_pair
from chimera.vault.deduplication import sha256_text, stable_id


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    benchmark_id: str
    corpus_checksum: str
    scorer_version: str
    report_path: str | None
    profile_fingerprint: str
    pair_count: int
    true_positive: int
    false_positive: int
    true_negative: int
    false_negative: int
    precision: float
    recall: float
    f1: float
    accuracy: float
    threshold: float
    passed: bool
    failures: tuple[str, ...]
    cases: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _load_cases(path: Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"Benchmark line {line_number} must be an object")
        left = value.get("left")
        right = value.get("right")
        label = value.get("label")
        if not isinstance(left, str) or not isinstance(right, str):
            raise ValueError(f"Benchmark line {line_number} requires string left/right")
        if isinstance(label, str):
            normalized = label.casefold().replace("-", "_")
            if normalized in {"duplicate", "near_duplicate", "positive", "true"}:
                expected = True
            elif normalized in {"different", "non_duplicate", "negative", "false"}:
                expected = False
            else:
                raise ValueError(f"Unknown benchmark label on line {line_number}: {label}")
        elif isinstance(label, bool):
            expected = label
        else:
            raise ValueError(f"Benchmark line {line_number} requires a boolean or named label")
        cases.append(
            {
                "id": str(value.get("id") or f"case-{line_number}"),
                "left": left,
                "right": right,
                "expected_duplicate": expected,
            }
        )
    if not cases:
        raise ValueError("Benchmark corpus is empty")
    return cases


def run_benchmark(profile: SemanticDedupProfile, path: Path) -> BenchmarkReport:
    cases = _load_cases(path)
    provider = make_embedding_provider(profile.embedding)
    tp = fp = tn = fn = 0
    details: list[dict[str, Any]] = []
    for case in cases:
        vector_similarity = cosine(provider.embed(case["left"]), provider.embed(case["right"]))
        evidence = score_pair(
            case["left"],
            case["right"],
            vector_similarity=vector_similarity,
            spec=profile.scoring,
        )
        predicted = evidence.score >= profile.thresholds.propose
        expected = bool(case["expected_duplicate"])
        if predicted and expected:
            tp += 1
        elif predicted and not expected:
            fp += 1
        elif not predicted and expected:
            fn += 1
        else:
            tn += 1
        details.append(
            {
                "id": case["id"],
                "expected_duplicate": expected,
                "predicted_duplicate": predicted,
                **evidence.to_dict(),
            }
        )
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / len(cases)
    failures: list[str] = []
    if precision < profile.benchmark.minimum_precision:
        failures.append("precision gate failed")
    if recall < profile.benchmark.minimum_recall:
        failures.append("recall gate failed")
    if f1 < profile.benchmark.minimum_f1:
        failures.append("f1 gate failed")
    corpus_checksum = sha256_text(path.read_text(encoding="utf-8"))
    fingerprint_payload = {
        "profile": profile.fingerprint,
        "corpus_checksum": corpus_checksum,
        "threshold": profile.thresholds.propose,
        "scorer_version": SCORER_VERSION,
    }
    benchmark_id = stable_id(
        "benchmark", sha256_text(json.dumps(fingerprint_payload, sort_keys=True))
    )
    return BenchmarkReport(
        benchmark_id=benchmark_id,
        corpus_checksum=corpus_checksum,
        scorer_version=SCORER_VERSION,
        report_path=None,
        profile_fingerprint=profile.fingerprint,
        pair_count=len(cases),
        true_positive=tp,
        false_positive=fp,
        true_negative=tn,
        false_negative=fn,
        precision=round(precision, 12),
        recall=round(recall, 12),
        f1=round(f1, 12),
        accuracy=round(accuracy, 12),
        threshold=profile.thresholds.propose,
        passed=not failures,
        failures=tuple(failures),
        cases=tuple(details),
    )
