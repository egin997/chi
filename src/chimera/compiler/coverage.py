from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any


def language_persona_coverage(
    samples: list[dict[str, Any]], *, expected_personas: tuple[str, ...]
) -> dict[str, Any]:
    valid = [sample for sample in samples if sample.get("valid")]
    language_counts: Counter[str] = Counter()
    persona_counts: Counter[str] = Counter()
    matrix: Counter[tuple[str, str]] = Counter()
    groups: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    styles_by_language: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))

    for sample in valid:
        metadata = sample["metadata"]
        language = str(metadata.get("generation_language") or "und")
        persona = str(metadata.get("persona", {}).get("id") or "default")
        language_counts[language] += 1
        persona_counts[persona] += 1
        matrix[(language, persona)] += 1
        style_fingerprint = str(metadata.get("persona", {}).get("style_fingerprint") or "default")
        styles_by_language[language][style_fingerprint].add(persona)
        groups[
            (
                str(sample["document_id"]),
                str(sample["chunk_id"]),
                int(metadata.get("sample_ordinal", 1)),
            )
        ].append(sample)

    invariance_failures: list[dict[str, Any]] = []
    missing_persona_variants: list[dict[str, Any]] = []
    expected = set(expected_personas or ("default",))
    for key, group in sorted(groups.items()):
        content_fingerprints = {
            str(item["metadata"].get("content_fingerprint") or "") for item in group
        }
        if len(content_fingerprints) != 1:
            invariance_failures.append(
                {
                    "document_id": key[0],
                    "chunk_id": key[1],
                    "sample_ordinal": key[2],
                    "content_fingerprints": sorted(content_fingerprints),
                }
            )
        personas = {
            str(item["metadata"].get("persona", {}).get("id") or "default")
            for item in group
        }
        missing = sorted(expected - personas)
        if missing:
            missing_persona_variants.append(
                {
                    "document_id": key[0],
                    "chunk_id": key[1],
                    "sample_ordinal": key[2],
                    "missing": missing,
                }
            )

    style_collisions = [
        {
            "language": language,
            "style_fingerprint": fingerprint,
            "persona_ids": sorted(persona_ids),
        }
        for language, fingerprints in sorted(styles_by_language.items())
        for fingerprint, persona_ids in sorted(fingerprints.items())
        if len(persona_ids) > 1
    ]

    languages = sorted(language_counts)
    persona_ids = sorted(persona_counts)
    language_values = list(language_counts.values())
    persona_values = list(persona_counts.values())
    language_balance_ratio = (
        min(language_values) / max(language_values) if language_values and max(language_values) else 0.0
    )
    persona_balance_ratio = (
        min(persona_values) / max(persona_values) if persona_values and max(persona_values) else 0.0
    )
    return {
        "language_counts": dict(sorted(language_counts.items())),
        "persona_counts": dict(sorted(persona_counts.items())),
        "language_persona_matrix": {
            language: {
                persona: matrix[(language, persona)] for persona in persona_ids
            }
            for language in languages
        },
        "language_count": len(languages),
        "persona_count": len(persona_ids),
        "language_balance_ratio": round(language_balance_ratio, 6),
        "persona_balance_ratio": round(persona_balance_ratio, 6),
        "paired_content_groups": len(groups),
        "content_invariance_passed": not invariance_failures,
        "content_invariance_failures": invariance_failures,
        "persona_matrix_complete": not missing_persona_variants,
        "missing_persona_variants": missing_persona_variants,
        "style_distinguishability_passed": not style_collisions,
        "style_collisions": style_collisions,
    }


def epistemic_coverage(samples: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [sample for sample in samples if sample.get("valid")]
    states: Counter[str] = Counter()
    actions: Counter[str] = Counter()
    decisions: dict[str, set[str]] = defaultdict(set)
    persona_invariance_failures: list[dict[str, Any]] = []
    reason_codes: Counter[str] = Counter()

    for sample in valid:
        epistemic = sample.get("metadata", {}).get("epistemic")
        if not isinstance(epistemic, dict):
            continue
        state = str(epistemic.get("state") or "")
        action = str(epistemic.get("recovery_action") or "")
        probe_id = str(epistemic.get("probe_id") or "")
        fingerprint = str(epistemic.get("fingerprint") or "")
        if state:
            states[state] += 1
        if action:
            actions[action] += 1
        for code in epistemic.get("reason_codes", []):
            reason_codes[str(code)] += 1
        if probe_id:
            decisions[probe_id].add(fingerprint)

    for probe_id, fingerprints in sorted(decisions.items()):
        if len(fingerprints) != 1:
            persona_invariance_failures.append(
                {"probe_id": probe_id, "decision_fingerprints": sorted(fingerprints)}
            )

    return {
        "sample_count": sum(states.values()),
        "state_counts": dict(sorted(states.items())),
        "action_counts": dict(sorted(actions.items())),
        "reason_code_counts": dict(sorted(reason_codes.items())),
        "probe_count": len(decisions),
        "decision_invariance_passed": not persona_invariance_failures,
        "decision_invariance_failures": persona_invariance_failures,
        "states_observed": sorted(states),
        "actions_observed": sorted(actions),
    }


def tool_trajectory_coverage(samples: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [sample for sample in samples if sample.get("valid")]
    actions: Counter[str] = Counter()
    event_counts: Counter[str] = Counter()
    tool_counts: Counter[str] = Counter()
    error_statuses: Counter[str] = Counter()
    probe_fingerprints: dict[str, set[str]] = defaultdict(set)
    grounding_failures: list[dict[str, Any]] = []
    schema_failures: list[dict[str, Any]] = []
    forbidden_trace_fields: list[dict[str, Any]] = []
    redacted_fields: Counter[str] = Counter()
    retry_samples = 0
    permission_denied_samples = 0
    multi_tool_samples = 0
    no_tool_samples = 0
    fallback_samples = 0

    forbidden = {"chain_of_thought", "reasoning_trace", "hidden_reasoning", "scratchpad"}
    for sample in valid:
        metadata = sample.get("metadata", {})
        trajectory = metadata.get("tool_trajectory")
        if not isinstance(trajectory, dict):
            continue
        action = str(trajectory.get("action") or "")
        probe_id = str(trajectory.get("probe_id") or "")
        fingerprint = str(trajectory.get("fingerprint") or "")
        if action:
            actions[action] += 1
        if probe_id:
            probe_fingerprints[probe_id].add(fingerprint)
        events = trajectory.get("tool_events", [])
        tools_seen: set[str] = set()
        has_retry = False
        has_permission_denied = False
        has_fallback = False
        has_no_tool = False
        expected_values = {
            str(value)
            for values in trajectory.get("selected_values", {}).values()
            for value in values
        }
        assistant = str(sample.get("messages", [{}])[-1].get("content", ""))
        for value in expected_values:
            if value and value not in assistant:
                grounding_failures.append({"sample_id": sample["id"], "value": value})
        schemas = {
            str(item.get("name")): item
            for item in sample.get("input", {}).get("tools", [])
            if isinstance(item, dict)
        }
        for event in events if isinstance(events, list) else []:
            if not isinstance(event, dict):
                schema_failures.append({"sample_id": sample["id"], "reason": "non_mapping_event"})
                continue
            if forbidden.intersection(event):
                forbidden_trace_fields.append({
                    "sample_id": sample["id"],
                    "fields": sorted(forbidden.intersection(event)),
                })
            event_name = str(event.get("event") or "")
            event_counts[event_name] += 1
            tool_name = str(event.get("tool") or "")
            if tool_name:
                tools_seen.add(tool_name)
                tool_counts[tool_name] += 1
                if tool_name not in schemas:
                    schema_failures.append({
                        "sample_id": sample["id"], "reason": "unknown_tool", "tool": tool_name,
                    })
            if event_name == "retry":
                has_retry = True
            if event_name == "permission_denied" or (
                event_name == "tool_error" and event.get("status") == "permission_denied"
            ):
                has_permission_denied = True
            if event_name == "fallback":
                has_fallback = True
            if event_name == "no_tool":
                has_no_tool = True
            if event_name == "tool_error":
                error_statuses[str(event.get("status") or "unknown")] += 1
            for field in event.get("redacted_fields", []) if isinstance(event.get("redacted_fields"), list) else []:
                redacted_fields[str(field)] += 1
            if event_name == "tool_result" and event.get("status") == "success":
                result = event.get("result", {})
                required = {"subject", "predicate", "value", "evidence_id"}
                if not isinstance(result, dict) or not required.issubset(result):
                    schema_failures.append({
                        "sample_id": sample["id"], "reason": "invalid_success_result_schema",
                    })
        if has_retry:
            retry_samples += 1
        if has_permission_denied:
            permission_denied_samples += 1
        if has_fallback or "fallback" in action:
            fallback_samples += 1
        if has_no_tool:
            no_tool_samples += 1
        if len(tools_seen) > 1 or action == "multi_tool_grounded_answer":
            multi_tool_samples += 1

    invariance_failures = [
        {"probe_id": probe_id, "trajectory_fingerprints": sorted(fingerprints)}
        for probe_id, fingerprints in sorted(probe_fingerprints.items())
        if len(fingerprints) != 1
    ]
    return {
        "sample_count": sum(actions.values()),
        "probe_count": len(probe_fingerprints),
        "action_counts": dict(sorted(actions.items())),
        "event_counts": dict(sorted(event_counts.items())),
        "tool_counts": dict(sorted(tool_counts.items())),
        "error_status_counts": dict(sorted(error_statuses.items())),
        "retry_samples": retry_samples,
        "permission_denied_samples": permission_denied_samples,
        "multi_tool_samples": multi_tool_samples,
        "no_tool_samples": no_tool_samples,
        "fallback_samples": fallback_samples,
        "persona_decision_invariance_passed": not invariance_failures,
        "persona_decision_invariance_failures": invariance_failures,
        "grounding_passed": not grounding_failures,
        "grounding_failures": grounding_failures,
        "schema_validation_passed": not schema_failures,
        "schema_failures": schema_failures,
        "leakage_safe_trace_passed": not forbidden_trace_fields,
        "forbidden_trace_fields": forbidden_trace_fields,
        "redacted_field_counts": dict(sorted(redacted_fields.items())),
        "actions_observed": sorted(actions),
        "events_observed": sorted(event_counts),
    }
