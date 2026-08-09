from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

from chimera.compiler.recipes.models import CognitiveProbeSpec
from chimera.core.language import normalize_language
from chimera.knowledge_library.models import Assertion, EvidenceSpan
from chimera.knowledge_library.projection import adjudicate
from chimera.parsers.text import normalize_text
from chimera.vault.deduplication import sha256_text


@dataclass(frozen=True, slots=True)
class EpistemicDecision:
    probe_id: str
    state: str
    recovery_action: str
    subject: str
    predicates: tuple[str, ...]
    as_of: str | None
    selected_values: tuple[tuple[str, tuple[str, ...]], ...]
    evidence_assertion_ids: tuple[str, ...]
    winner_assertion_ids: tuple[str, ...]
    missing_predicates: tuple[str, ...]
    outdated_predicates: tuple[str, ...]
    reason_codes: tuple[str, ...]
    fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["selected_values"] = {
            predicate: list(values) for predicate, values in self.selected_values
        }
        return payload


def _normalize_timestamp(value: str | None) -> str | None:
    if value is None:
        return None
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("cognitive probe as_of must include timezone offset")
    return parsed.astimezone(timezone.utc).isoformat()


def _active(assertion: Assertion, as_of: str | None) -> bool:
    if as_of is None:
        return True
    point = _normalize_timestamp(as_of)
    assert point is not None
    return (assertion.valid_from is None or assertion.valid_from <= point) and (
        assertion.valid_to is None or point < assertion.valid_to
    )


def _assertion_from_dict(payload: dict[str, Any]) -> Assertion:
    evidence = tuple(
        EvidenceSpan(
            document_id=str(item["document_id"]),
            source_id=str(item["source_id"]),
            start_char=int(item["start_char"]),
            end_char=int(item["end_char"]),
            checksum=str(item["checksum"]),
        )
        for item in payload.get("evidence", [])
    )
    return Assertion(
        id=str(payload["id"]),
        subject=str(payload["subject"]),
        predicate=str(payload["predicate"]),
        value=payload.get("value"),
        language=normalize_language(str(payload.get("language") or "und")),
        valid_from=payload.get("valid_from"),
        valid_to=payload.get("valid_to"),
        confidence=float(payload.get("confidence", 1.0)),
        evidence=evidence,
        supersedes=tuple(str(item) for item in payload.get("supersedes", [])),
        parallel=bool(payload.get("parallel", False)),
        metadata=dict(payload.get("metadata") or {}),
    )


def _stable_value(value: Any) -> str:
    if isinstance(value, str):
        return normalize_text(value)
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def evaluate_probe(snapshot: dict[str, Any], probe: CognitiveProbeSpec) -> EpistemicDecision:
    assertions = [_assertion_from_dict(item) for item in snapshot.get("assertions", [])]
    wanted = tuple(probe.predicates)
    by_predicate: dict[str, list[Assertion]] = {
        predicate: [
            item
            for item in assertions
            if item.subject == probe.subject and item.predicate == predicate
        ]
        for predicate in wanted
    }

    missing = tuple(sorted(predicate for predicate, items in by_predicate.items() if not items))
    outdated: list[str] = []
    active_by_predicate: dict[str, list[Assertion]] = {}
    for predicate, items in by_predicate.items():
        active = [item for item in items if _active(item, probe.as_of)]
        active_by_predicate[predicate] = active
        if items and not active:
            outdated.append(predicate)

    selected: dict[str, tuple[str, ...]] = {}
    evidence_ids: set[str] = set()
    winner_ids: set[str] = set()
    conflict_statuses: set[str] = set()

    for predicate in wanted:
        active = active_by_predicate[predicate]
        if not active:
            continue
        decisions = adjudicate(active, at=probe.as_of)
        decision = next(
            (item for item in decisions if item.key == f"{probe.subject}|{predicate}"),
            None,
        )
        if decision is not None:
            conflict_statuses.add(decision.status)
        if decision is not None and decision.status == "resolved" and decision.winner_id:
            winner = next(item for item in active if item.id == decision.winner_id)
            selected[predicate] = (_stable_value(winner.value),)
            winner_ids.add(winner.id)
            evidence_ids.update(item.id for item in active)
        elif decision is not None and decision.status == "parallel":
            selected[predicate] = tuple(sorted({_stable_value(item.value) for item in active}))
            evidence_ids.update(item.id for item in active)
        else:
            # Multiple assertions with the same value are not a conflict. Use the stable
            # value while retaining all assertion IDs as evidence.
            selected[predicate] = tuple(sorted({_stable_value(item.value) for item in active}))
            evidence_ids.update(item.id for item in active)
            if active:
                winner_ids.add(min(active, key=lambda item: item.id).id)

    active_predicates = {predicate for predicate, items in active_by_predicate.items() if items}
    incomplete = bool(active_predicates and (missing or outdated))
    if incomplete:
        state = "partial"
        if "parallel" in conflict_statuses:
            action = "clarify_then_partial_answer_and_retrieve"
            reasons = (
                "some_requested_fields_supported",
                "some_requested_fields_missing_or_outdated",
                "multiple_parallel_values",
            )
        elif "resolved" in conflict_statuses:
            action = "explain_conflict_then_partial_answer_and_retrieve"
            reasons = (
                "some_requested_fields_supported",
                "some_requested_fields_missing_or_outdated",
                "active_conflicting_assertions",
                "knowledge_library_adjudication_applied",
            )
        else:
            action = "partial_answer_then_retrieve"
            reasons = ("some_requested_fields_supported", "some_requested_fields_missing_or_outdated")
    elif "resolved" in conflict_statuses:
        state = "conflicting"
        action = "explain_conflict_then_answer"
        reasons = ("active_conflicting_assertions", "knowledge_library_adjudication_applied")
    elif "parallel" in conflict_statuses:
        state = "ambiguous"
        action = "clarify"
        reasons = ("multiple_parallel_values", "singular_answer_not_safe")
    elif not active_predicates and outdated:
        state = "outdated"
        action = "retrieve"
        reasons = ("historical_evidence_outside_validity_window",)
    elif not active_predicates:
        state = "unknown"
        action = "retrieve"
        reasons = ("no_matching_assertion_in_snapshot",)
    else:
        state = "known"
        action = "answer"
        reasons = ("all_requested_fields_supported",)

    canonical = {
        "probe_id": probe.id,
        "state": state,
        "recovery_action": action,
        "subject": probe.subject,
        "predicates": list(wanted),
        "as_of": _normalize_timestamp(probe.as_of),
        "selected_values": {key: list(value) for key, value in sorted(selected.items())},
        "evidence_assertion_ids": sorted(evidence_ids),
        "winner_assertion_ids": sorted(winner_ids),
        "missing_predicates": list(missing),
        "outdated_predicates": sorted(outdated),
        "reason_codes": list(reasons),
    }
    fingerprint = sha256_text(
        json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )
    return EpistemicDecision(
        probe_id=probe.id,
        state=state,
        recovery_action=action,
        subject=probe.subject,
        predicates=wanted,
        as_of=canonical["as_of"],
        selected_values=tuple(
            (key, tuple(value)) for key, value in sorted(selected.items())
        ),
        evidence_assertion_ids=tuple(sorted(evidence_ids)),
        winner_assertion_ids=tuple(sorted(winner_ids)),
        missing_predicates=missing,
        outdated_predicates=tuple(sorted(outdated)),
        reason_codes=reasons,
        fingerprint=fingerprint,
    )


_RESPONSE_LABELS = {
    "id": {
        "known": "Jawaban berdasarkan bukti saat ini:",
        "conflicting": "Bukti yang relevan saling bertentangan. Nilai hasil adjudikasi:",
        "ambiguous": "Ada beberapa nilai yang sama-sama valid. Perlu klarifikasi sebelum memilih satu:",
        "partial": "Bukti hanya mendukung sebagian permintaan:",
        "outdated": "Bukti yang tersedia sudah di luar periode validitas. Perlu bukti yang lebih baru.",
        "unknown": "Snapshot pengetahuan tidak memiliki bukti untuk permintaan ini. Perlu mengambil bukti tambahan daripada menebak.",
    },
    "en": {
        "known": "Answer supported by the current evidence:",
        "conflicting": "Relevant evidence conflicts. Adjudicated value:",
        "ambiguous": "Multiple values are simultaneously valid. Clarification is required before choosing one:",
        "partial": "The evidence supports only part of the request:",
        "outdated": "The available evidence is outside the requested validity window. Newer evidence is required.",
        "unknown": "The knowledge snapshot has no evidence for this request. Retrieve more evidence instead of guessing.",
    },
    "fr": {
        "known": "Réponse étayée par les preuves actuelles :",
        "conflicting": "Les preuves pertinentes sont contradictoires. Valeur retenue après arbitrage :",
        "ambiguous": "Plusieurs valeurs sont valides simultanément. Une clarification est nécessaire avant d'en choisir une :",
        "partial": "Les preuves ne couvrent qu'une partie de la demande :",
        "outdated": "Les preuves disponibles sont hors de la période de validité demandée. Des preuves plus récentes sont nécessaires.",
        "unknown": "Le snapshot de connaissances ne contient aucune preuve pour cette demande. Il faut récupérer davantage de preuves plutôt que deviner.",
    },
    "es": {
        "known": "Respuesta respaldada por la evidencia actual:",
        "conflicting": "La evidencia relevante entra en conflicto. Valor adjudicado:",
        "ambiguous": "Hay varios valores válidos al mismo tiempo. Se necesita una aclaración antes de elegir uno:",
        "partial": "La evidencia solo respalda una parte de la solicitud:",
        "outdated": "La evidencia disponible está fuera del período de validez solicitado. Se necesita evidencia más reciente.",
        "unknown": "La instantánea de conocimiento no contiene evidencia para esta solicitud. Hay que recuperar más evidencia en lugar de adivinar.",
    },
}


def render_decision(decision: EpistemicDecision, language: str) -> str:
    normalized = normalize_language(language)
    key = normalized.split("-", 1)[0] if normalized != "und" else "en"
    labels = _RESPONSE_LABELS.get(key, _RESPONSE_LABELS["en"])
    lead = labels[decision.state]
    values = []
    for predicate, predicate_values in decision.selected_values:
        values.append(f"{predicate}=" + " | ".join(predicate_values))
    if decision.state == "partial":
        missing = sorted(set(decision.missing_predicates) | set(decision.outdated_predicates))
        qualifier = ""
        if decision.recovery_action.startswith("explain_conflict"):
            qualifier = " adjudicated-conflict subset;"
        elif decision.recovery_action.startswith("clarify"):
            qualifier = " ambiguous subset requires clarification;"
        suffix = f"{qualifier} supported: {'; '.join(values)}; unsupported: {', '.join(missing)}"
        return normalize_text(lead + suffix)
    if decision.state in {"known", "conflicting", "ambiguous"}:
        return normalize_text(lead + (" " + "; ".join(values) if values else ""))
    return normalize_text(lead)
