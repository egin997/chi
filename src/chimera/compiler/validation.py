from __future__ import annotations

from dataclasses import dataclass
import re

from chimera.compiler.generation import GeneratedSample
from chimera.compiler.recipes.models import ValidationSpec
from chimera.parsers.text import normalize_text


@dataclass(frozen=True, slots=True)
class ValidationResult:
    valid: bool
    errors: tuple[str, ...]


def validate_sample(sample: GeneratedSample, spec: ValidationSpec) -> ValidationResult:
    errors: list[str] = []
    messages = sample.messages
    roles = [message.get("role") for message in messages]
    expected = ["user", "assistant"]
    if roles and roles[0] == "system":
        expected = ["system", "user", "assistant"]
    if roles != expected:
        errors.append(f"invalid message role sequence: {roles}")

    for index, message in enumerate(messages):
        content = normalize_text(str(message.get("content", "")))
        if not content:
            errors.append(f"message {index} is empty")

    user = normalize_text(messages[-2]["content"]) if len(messages) >= 2 else ""
    assistant = normalize_text(messages[-1]["content"]) if messages else ""
    if len(user) < spec.min_user_chars:
        errors.append("user message is shorter than min_user_chars")
    if len(user) > spec.max_user_chars:
        errors.append("user message exceeds max_user_chars")
    if len(assistant) < spec.min_assistant_chars:
        errors.append("assistant message is shorter than min_assistant_chars")
    if len(assistant) > spec.max_assistant_chars:
        errors.append("assistant message exceeds max_assistant_chars")
    if user == assistant:
        errors.append("user and assistant messages are identical")

    # Persona may wrap the factual answer with a deterministic style envelope, but it
    # cannot modify the factual core. This is stricter than simply checking that some
    # source words appear in a stylistically rewritten answer.
    if assistant != normalize_text(sample.expected_assistant):
        errors.append("assistant surface does not match deterministic persona envelope")

    if spec.require_grounding:
        grounded = re.sub(r"\s+", " ", normalize_text(sample.grounded_text)).strip()
        factual = re.sub(r"\s+", " ", normalize_text(sample.factual_text)).strip()
        if sample.epistemic is None:
            if factual not in grounded:
                errors.append("assistant factual core is not extractively grounded in its source chunk")
        else:
            # Cognitive samples contain a bounded behavioral response in addition to
            # evidence values. Validate every asserted value against the evidence
            # selected by the deterministic epistemic engine instead of pretending
            # the recovery language itself is a source quote.
            missing_evidence = [
                value for value in sample.evidence_texts
                if re.sub(r"\s+", " ", normalize_text(value)).strip() not in grounded
            ]
            if missing_evidence:
                errors.append("cognitive evidence values are not grounded in selected assertions")
            state = str(sample.epistemic.get("state", ""))
            action = str(sample.epistemic.get("recovery_action", ""))
            allowed = {
                "known": {"answer"},
                "conflicting": {"explain_conflict_then_answer"},
                "ambiguous": {"clarify"},
                "partial": {
                    "partial_answer_then_retrieve",
                    "explain_conflict_then_partial_answer_and_retrieve",
                    "clarify_then_partial_answer_and_retrieve",
                },
                "outdated": {"retrieve"},
                "unknown": {"retrieve"},
            }
            if action not in allowed.get(state, set()):
                errors.append("cognitive epistemic state/recovery action contract mismatch")
            if state in {"known", "conflicting", "ambiguous", "partial"} and not sample.evidence_texts:
                errors.append("cognitive supported state has no selected evidence values")

    if sample.tool_trajectory is not None:
        trajectory = sample.tool_trajectory
        if trajectory.get("trace_contract") != "bounded-tool-events-v1":
            errors.append("tool trajectory contract is missing or unsupported")
        events = trajectory.get("tool_events", [])
        if not isinstance(events, list) or not events:
            errors.append("tool trajectory has no auditable events")
        forbidden_keys = {"chain_of_thought", "reasoning_trace", "hidden_reasoning", "scratchpad"}
        for event in events if isinstance(events, list) else []:
            if not isinstance(event, dict):
                errors.append("tool trajectory event must be a mapping")
                continue
            if forbidden_keys.intersection(event):
                errors.append("tool trajectory contains forbidden hidden-reasoning fields")
            if event.get("event") == "tool_result" and event.get("status") == "success":
                result = event.get("result", {})
                if not isinstance(result, dict):
                    errors.append("successful tool result must be a mapping")
                    continue
                required = {"subject", "predicate", "value", "evidence_id"}
                if not required.issubset(result):
                    errors.append("successful tool result is missing required grounded fields")
                value = normalize_text(str(result.get("value", "")))
                if value and value not in normalize_text(sample.grounded_text):
                    errors.append("tool result value is not grounded in final evidence set")
        known_tools = {str(item.get("name")) for item in sample.tool_schemas if isinstance(item, dict)}
        for event in events if isinstance(events, list) else []:
            tool_name = event.get("tool") if isinstance(event, dict) else None
            if tool_name and str(tool_name) not in known_tools:
                errors.append("tool trajectory references a tool outside supplied schemas")

    return ValidationResult(valid=not errors, errors=tuple(errors))
