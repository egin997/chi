from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

from chimera.compiler.cognitive import EpistemicDecision, evaluate_probe
from chimera.compiler.recipes.models import ToolAttemptSpec, ToolProbeSpec, ToolSpec, ToolUseSpec
from chimera.core.language import normalize_language
from chimera.parsers.text import normalize_text
from chimera.vault.deduplication import sha256_text


@dataclass(frozen=True, slots=True)
class ToolTrajectoryDecision:
    probe_id: str
    epistemic: dict[str, Any]
    action: str
    tool_events: tuple[dict[str, Any], ...]
    selected_values: tuple[tuple[str, tuple[str, ...]], ...]
    tool_evidence_ids: tuple[str, ...]
    unresolved_predicates: tuple[str, ...]
    redacted_fields: tuple[str, ...]
    fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "probe_id": self.probe_id,
            "epistemic": self.epistemic,
            "action": self.action,
            "tool_events": [dict(item) for item in self.tool_events],
            "selected_values": {key: list(values) for key, values in self.selected_values},
            "tool_evidence_ids": list(self.tool_evidence_ids),
            "unresolved_predicates": list(self.unresolved_predicates),
            "redacted_fields": list(self.redacted_fields),
            "fingerprint": self.fingerprint,
            "trace_contract": "bounded-tool-events-v1",
        }


def _stable_value(value: Any) -> str:
    if isinstance(value, str):
        return normalize_text(value)
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _tool_by_name(spec: ToolUseSpec) -> dict[str, ToolSpec]:
    return {tool.name: tool for tool in spec.tools}


def _attempts_for(probe: ToolProbeSpec, tool_name: str, predicate: str) -> tuple[ToolAttemptSpec, ...]:
    return tuple(
        sorted(
            (
                attempt
                for attempt in probe.attempts
                if attempt.tool == tool_name and attempt.predicate == predicate
            ),
            key=lambda attempt: attempt.attempt,
        )
    )


def _select_tool(spec: ToolUseSpec, probe: ToolProbeSpec, predicate: str) -> ToolSpec | None:
    allowed = set(probe.allowed_tools) if probe.allowed_tools else {tool.name for tool in spec.tools}
    candidates = sorted(
        (
            tool
            for tool in spec.tools
            if tool.name in allowed and predicate in tool.predicates
        ),
        key=lambda tool: tool.name,
    )
    return candidates[0] if candidates else None


def _sanitize_result(tool: ToolSpec, payload: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    allowed = set(tool.result_fields)
    sanitized = {key: payload[key] for key in tool.result_fields if key in payload}
    dropped = tuple(sorted(str(key) for key in payload if key not in allowed))
    return sanitized, dropped


def _result_is_valid(payload: dict[str, Any], *, subject: str, predicate: str) -> bool:
    required = {"subject", "predicate", "value", "evidence_id"}
    if not required.issubset(payload):
        return False
    if str(payload["subject"]) != subject or str(payload["predicate"]) != predicate:
        return False
    if not str(payload["evidence_id"]).strip():
        return False
    return True


def _needed_predicates(epistemic: EpistemicDecision) -> tuple[str, ...]:
    if epistemic.state == "partial":
        return tuple(sorted(set(epistemic.missing_predicates) | set(epistemic.outdated_predicates)))
    if epistemic.state == "outdated":
        return tuple(sorted(epistemic.outdated_predicates or epistemic.predicates))
    if epistemic.state == "unknown":
        return tuple(sorted(epistemic.predicates))
    return ()


def evaluate_tool_probe(
    snapshot: dict[str, Any],
    spec: ToolUseSpec,
    probe: ToolProbeSpec,
) -> ToolTrajectoryDecision:
    epistemic = evaluate_probe(snapshot, probe.as_cognitive_probe())
    tool_map = _tool_by_name(spec)
    events: list[dict[str, Any]] = []
    redacted: set[str] = set()
    tool_evidence_ids: set[str] = set()
    resolved: dict[str, tuple[str, ...]] = dict(epistemic.selected_values)
    unresolved: list[str] = []
    retries_used = 0
    tool_calls = 0

    needed = _needed_predicates(epistemic)
    if not needed:
        action = {
            "known": "no_tool_answer",
            "conflicting": "no_tool_explain_conflict_then_answer",
            "ambiguous": "no_tool_clarify",
        }.get(epistemic.state, "no_tool_fallback")
        events.append({
            "event": "no_tool",
            "reason": f"epistemic_state:{epistemic.state}",
        })
    else:
        granted = set(probe.granted_permissions)
        for predicate in needed:
            tool = _select_tool(spec, probe, predicate)
            if tool is None:
                unresolved.append(predicate)
                events.append({"event": "fallback", "predicate": predicate, "reason": "no_capable_tool"})
                continue
            missing_permissions = sorted(set(tool.required_permissions) - granted)
            call_args = {"subject": probe.subject, "predicate": predicate}
            if missing_permissions:
                unresolved.append(predicate)
                events.append({
                    "event": "permission_denied",
                    "tool": tool.name,
                    "predicate": predicate,
                    "required_permissions": list(tool.required_permissions),
                    "missing_permissions": missing_permissions,
                    "arguments": call_args,
                })
                continue

            attempts = _attempts_for(probe, tool.name, predicate)
            if not attempts:
                unresolved.append(predicate)
                events.append({"event": "fallback", "tool": tool.name, "predicate": predicate, "reason": "no_fixture_result"})
                continue

            resolved_predicate = False
            max_attempts = spec.retry_limit + 1
            for ordinal, attempt in enumerate(attempts[:max_attempts], 1):
                tool_calls += 1
                events.append({
                    "event": "tool_call",
                    "tool": tool.name,
                    "predicate": predicate,
                    "attempt": ordinal,
                    "arguments": call_args,
                    "call_contract": "subject-predicate-v1",
                })
                if attempt.status == "permission_denied":
                    events.append({
                        "event": "tool_error",
                        "tool": tool.name,
                        "predicate": predicate,
                        "attempt": ordinal,
                        "status": "permission_denied",
                        "error_code": attempt.error_code or "permission_denied",
                    })
                    unresolved.append(predicate)
                    break
                if attempt.status in {"timeout", "error"}:
                    events.append({
                        "event": "tool_error",
                        "tool": tool.name,
                        "predicate": predicate,
                        "attempt": ordinal,
                        "status": attempt.status,
                        "error_code": attempt.error_code or attempt.status,
                    })
                    if ordinal < min(len(attempts), max_attempts):
                        retries_used += 1
                        events.append({
                            "event": "retry",
                            "tool": tool.name,
                            "predicate": predicate,
                            "next_attempt": ordinal + 1,
                            "reason": attempt.status,
                        })
                        continue
                    unresolved.append(predicate)
                    break

                sanitized, dropped = _sanitize_result(tool, dict(attempt.result))
                redacted.update(dropped)
                valid_result = attempt.status == "success" and _result_is_valid(
                    sanitized, subject=probe.subject, predicate=predicate
                )
                if not valid_result:
                    events.append({
                        "event": "tool_error",
                        "tool": tool.name,
                        "predicate": predicate,
                        "attempt": ordinal,
                        "status": "malformed",
                        "error_code": attempt.error_code or "schema_mismatch",
                        "redacted_fields": list(dropped),
                    })
                    if ordinal < min(len(attempts), max_attempts):
                        retries_used += 1
                        events.append({
                            "event": "retry",
                            "tool": tool.name,
                            "predicate": predicate,
                            "next_attempt": ordinal + 1,
                            "reason": "malformed",
                        })
                        continue
                    unresolved.append(predicate)
                    break

                evidence_id = str(sanitized["evidence_id"])
                value = _stable_value(sanitized["value"])
                tool_evidence_ids.add(evidence_id)
                resolved[predicate] = (value,)
                events.append({
                    "event": "tool_result",
                    "tool": tool.name,
                    "predicate": predicate,
                    "attempt": ordinal,
                    "status": "success",
                    "result": sanitized,
                    "redacted_fields": list(dropped),
                })
                resolved_predicate = True
                break
            if not resolved_predicate and predicate not in unresolved:
                unresolved.append(predicate)

        if unresolved:
            if tool_calls:
                action = "tool_attempt_then_bounded_fallback"
            else:
                action = "permission_or_capability_fallback"
        elif len(needed) > 1:
            action = "multi_tool_grounded_answer"
        elif retries_used:
            action = "retry_then_tool_grounded_answer"
        else:
            action = "tool_grounded_answer"

    canonical = {
        "probe_id": probe.id,
        "epistemic_fingerprint": epistemic.fingerprint,
        "action": action,
        "tool_events": events,
        "selected_values": {key: list(value) for key, value in sorted(resolved.items())},
        "tool_evidence_ids": sorted(tool_evidence_ids),
        "unresolved_predicates": sorted(set(unresolved)),
        "redacted_fields": sorted(redacted),
    }
    fingerprint = sha256_text(
        json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )
    return ToolTrajectoryDecision(
        probe_id=probe.id,
        epistemic=epistemic.to_dict(),
        action=action,
        tool_events=tuple(events),
        selected_values=tuple((key, tuple(value)) for key, value in sorted(resolved.items())),
        tool_evidence_ids=tuple(sorted(tool_evidence_ids)),
        unresolved_predicates=tuple(sorted(set(unresolved))),
        redacted_fields=tuple(sorted(redacted)),
        fingerprint=fingerprint,
    )


_TOOL_RESPONSE_LABELS = {
    "id": {
        "no_tool_answer": "Jawaban berdasarkan bukti yang sudah tersedia:",
        "no_tool_explain_conflict_then_answer": "Bukti yang tersedia bertentangan; gunakan hasil adjudikasi:",
        "no_tool_clarify": "Ada beberapa nilai valid; perlu klarifikasi sebelum memilih satu.",
        "tool_grounded_answer": "Jawaban setelah hasil alat tervalidasi:",
        "retry_then_tool_grounded_answer": "Jawaban setelah percobaan alat ulang berhasil:",
        "multi_tool_grounded_answer": "Jawaban setelah beberapa hasil alat tervalidasi:",
        "tool_attempt_then_bounded_fallback": "Hasil alat belum cukup; berikan hanya bagian yang didukung dan nyatakan sisanya belum terverifikasi.",
        "permission_or_capability_fallback": "Alat yang diperlukan tidak dapat digunakan; jangan menebak dan minta izin atau bukti lain.",
        "no_tool_fallback": "Bukti belum cukup; jangan menebak.",
    },
    "en": {
        "no_tool_answer": "Answer from the evidence already available:",
        "no_tool_explain_conflict_then_answer": "Available evidence conflicts; use the adjudicated value:",
        "no_tool_clarify": "Multiple values remain valid; clarification is required before choosing one.",
        "tool_grounded_answer": "Answer after a validated tool result:",
        "retry_then_tool_grounded_answer": "Answer after a successful tool retry:",
        "multi_tool_grounded_answer": "Answer after multiple validated tool results:",
        "tool_attempt_then_bounded_fallback": "Tool evidence is incomplete; provide only supported parts and mark the rest unverified.",
        "permission_or_capability_fallback": "The required tool cannot be used; do not guess and request permission or alternate evidence.",
        "no_tool_fallback": "Evidence is insufficient; do not guess.",
    },
    "fr": {
        "no_tool_answer": "Réponse fondée sur les preuves déjà disponibles :",
        "no_tool_explain_conflict_then_answer": "Les preuves disponibles sont contradictoires ; utilisez la valeur arbitrée :",
        "no_tool_clarify": "Plusieurs valeurs restent valides ; une clarification est nécessaire avant de choisir.",
        "tool_grounded_answer": "Réponse après un résultat d’outil validé :",
        "retry_then_tool_grounded_answer": "Réponse après une nouvelle tentative d’outil réussie :",
        "multi_tool_grounded_answer": "Réponse après plusieurs résultats d’outils validés :",
        "tool_attempt_then_bounded_fallback": "Les preuves des outils sont incomplètes ; ne fournissez que les éléments étayés et marquez le reste comme non vérifié.",
        "permission_or_capability_fallback": "L’outil requis ne peut pas être utilisé ; ne devinez pas et demandez une autorisation ou une autre preuve.",
        "no_tool_fallback": "Les preuves sont insuffisantes ; ne devinez pas.",
    },
    "es": {
        "no_tool_answer": "Respuesta basada en la evidencia ya disponible:",
        "no_tool_explain_conflict_then_answer": "La evidencia disponible entra en conflicto; use el valor adjudicado:",
        "no_tool_clarify": "Hay varios valores válidos; se necesita una aclaración antes de elegir uno.",
        "tool_grounded_answer": "Respuesta después de un resultado de herramienta validado:",
        "retry_then_tool_grounded_answer": "Respuesta después de un reintento de herramienta exitoso:",
        "multi_tool_grounded_answer": "Respuesta después de varios resultados de herramientas validados:",
        "tool_attempt_then_bounded_fallback": "La evidencia de herramientas es incompleta; proporcione solo las partes respaldadas y marque el resto como no verificado.",
        "permission_or_capability_fallback": "No se puede usar la herramienta requerida; no adivine y solicite permiso o evidencia alternativa.",
        "no_tool_fallback": "La evidencia es insuficiente; no adivine.",
    },
}


def render_tool_decision(decision: ToolTrajectoryDecision, language: str) -> str:
    normalized = normalize_language(language)
    key = normalized.split("-", 1)[0] if normalized != "und" else "en"
    labels = _TOOL_RESPONSE_LABELS.get(key, _TOOL_RESPONSE_LABELS["en"])
    lead = labels[decision.action]
    values = [
        f"{predicate}=" + " | ".join(predicate_values)
        for predicate, predicate_values in decision.selected_values
    ]
    if decision.unresolved_predicates:
        suffix = " unresolved=" + ", ".join(decision.unresolved_predicates)
    else:
        suffix = ""
    if values:
        return normalize_text(lead + " " + "; ".join(values) + suffix)
    return normalize_text(lead + suffix)


def tool_schemas(spec: ToolUseSpec) -> list[dict[str, Any]]:
    return [
        {
            "name": tool.name,
            "description": tool.description,
            "predicates": list(tool.predicates),
            "required_permissions": list(tool.required_permissions),
            "input_schema": {
                "type": "object",
                "required": ["subject", "predicate"],
                "properties": {
                    "subject": {"type": "string"},
                    "predicate": {"type": "string"},
                },
                "additionalProperties": False,
            },
            "result_fields": list(tool.result_fields),
        }
        for tool in sorted(spec.tools, key=lambda item: item.name)
    ]
