from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Iterable

from chimera.publisher.models import EvidenceReference, PublicationRecipe


_NORMALIZE = re.compile(r"[^a-z0-9]+")


def normalize_license_id(value: str) -> str:
    normalized = _NORMALIZE.sub("-", value.casefold()).strip("-")
    aliases = {
        "public-domain": "public-domain",
        "publicdomain": "public-domain",
        "pd": "public-domain",
        "cc0": "cc0-1.0",
        "cc0-1-0": "cc0-1.0",
        "internal": "internal",
        "proprietary": "proprietary",
        "all-rights-reserved": "all-rights-reserved",
        "unknown": "unknown",
    }
    return aliases.get(normalized, normalized or "unknown")


@dataclass(frozen=True, slots=True)
class LicenseSemantics:
    license_id: str
    commercial_allowed: bool
    attribution_required: bool
    share_alike: bool
    noncommercial_only: bool
    notice_required: bool
    manual_review_required: bool = False


def classify_license(value: str) -> LicenseSemantics:
    label = normalize_license_id(value)
    if label in {"internal", "proprietary", "all-rights-reserved"}:
        return LicenseSemantics(label, True, False, False, False, False)
    if label in {"public-domain", "cc0-1.0"}:
        return LicenseSemantics(label, True, False, False, False, False)

    # Creative Commons labels are normalized into forms such as cc-by-4-0,
    # cc-by-sa-4-0, and cc-by-nc-sa-4-0.
    if label.startswith("cc-by"):
        parts = set(label.split("-"))
        nc = "nc" in parts
        sa = "sa" in parts
        return LicenseSemantics(
            label,
            commercial_allowed=not nc,
            attribution_required=True,
            share_alike=sa,
            noncommercial_only=nc,
            notice_required=True,
        )

    # Common permissive software/documentation licenses still require a
    # copyright/license notice when redistributed. Chimera cannot determine
    # whether a software license was appropriate for the source content; the
    # explicit source metadata remains authoritative for that decision.
    if label.startswith("mit") or label.startswith("apache-2") or label.startswith("bsd"):
        return LicenseSemantics(label, True, True, False, False, True)

    if label == "unknown":
        return LicenseSemantics(label, False, False, False, False, False, True)

    # Unknown-but-explicit licenses fail conservatively for commercial output.
    return LicenseSemantics(label, False, True, False, False, True, True)


def policy_mapping(recipe: PublicationRecipe) -> dict[str, Any]:
    value = json.loads(recipe.license_policy)
    if not isinstance(value, dict):
        raise ValueError("publication recipe license policy must decode to an object")
    return value


def license_allowed_for_output(label: str, recipe: PublicationRecipe) -> tuple[bool, str]:
    policy = policy_mapping(recipe)
    semantics = classify_license(label)
    allowed = {normalize_license_id(str(item)) for item in policy.get("allowed", [])}
    if allowed and semantics.license_id not in allowed:
        return False, "license_not_in_allowed_set"
    if semantics.license_id == "unknown" and bool(policy.get("reject_unknown", True)):
        return False, "unknown_license"
    if bool(policy.get("commercial_use", True)) and not semantics.commercial_allowed:
        return False, "license_disallows_or_does_not_prove_commercial_use"
    return True, "allowed"


def _compatible_share_alike(output_license: str, source_license: str) -> bool:
    # Conservative phase-1 rule: exact normalized SA license match. Compatibility
    # tables differ across CC versions; a future governance layer may widen this
    # only with an explicit, tested compatibility table.
    return normalize_license_id(output_license) == normalize_license_id(source_license)


def build_license_report(
    references: Iterable[EvidenceReference], recipe: PublicationRecipe
) -> dict[str, Any]:
    policy = policy_mapping(recipe)
    commercial_use = bool(policy.get("commercial_use", True))
    output_license = normalize_license_id(str(policy.get("output_license") or "all-rights-reserved"))

    unique: dict[tuple[str, str, str], EvidenceReference] = {}
    for ref in references:
        unique[(ref.source_id, ref.document_id, ref.chunk_id)] = ref

    source_rows: list[dict[str, Any]] = []
    blocking: list[str] = []
    share_alike_licenses: set[str] = set()
    attribution_count = 0
    manual_review_count = 0
    for ref in sorted(unique.values(), key=lambda item: (item.source_id, item.document_id, item.chunk_id)):
        semantics = classify_license(ref.license_id)
        allowed, reason = license_allowed_for_output(ref.license_id, recipe)
        if not allowed:
            blocking.append(f"{reason}:{ref.source_id}:{semantics.license_id}")
        if semantics.share_alike:
            share_alike_licenses.add(semantics.license_id)
        if semantics.attribution_required:
            attribution_count += 1
        if semantics.manual_review_required:
            manual_review_count += 1
        source_rows.append(
            {
                "source_id": ref.source_id,
                "document_id": ref.document_id,
                "chunk_id": ref.chunk_id,
                "source_title": ref.source_title,
                "source_locator": ref.source_locator,
                "license": semantics.license_id,
                "commercial_allowed": semantics.commercial_allowed,
                "attribution_required": semantics.attribution_required,
                "share_alike": semantics.share_alike,
                "noncommercial_only": semantics.noncommercial_only,
                "manual_review_required": semantics.manual_review_required,
            }
        )

    if len(share_alike_licenses) > 1:
        blocking.append("multiple_share_alike_licenses_require_manual_compatibility_review")
    elif share_alike_licenses:
        required = next(iter(share_alike_licenses))
        if not _compatible_share_alike(output_license, required):
            blocking.append(f"share_alike_output_license_mismatch:{required}:{output_license}")

    # Explicitly allowing an unfamiliar license is not sufficient evidence for
    # commercial rights. For non-commercial builds we allow it but report the
    # manual-review requirement prominently.
    if commercial_use and manual_review_count:
        blocking.append("commercial_output_contains_license_requiring_manual_review")

    return {
        "contract": "chimera.publication_license_report.v1",
        "status": "pass" if not blocking else "fail",
        "commercial_use": commercial_use,
        "output_license": output_license,
        "source_license_count": len({row["license"] for row in source_rows}),
        "attribution_required_count": attribution_count,
        "manual_review_required_count": manual_review_count,
        "share_alike_licenses": sorted(share_alike_licenses),
        "blocking_failures": list(dict.fromkeys(blocking)),
        "sources": source_rows,
        "scope_note": (
            "Deterministic policy propagation from source license metadata. This is not a legal opinion; "
            "Chimera cannot prove that upstream license metadata was correctly assigned."
        ),
    }


def render_license_notice(report: dict[str, Any]) -> str:
    lines = [
        "# License & Attribution Notice",
        "",
        f"Output license: `{report['output_license']}`",
        f"Commercial use: `{'yes' if report['commercial_use'] else 'no'}`",
        "",
    ]
    attributed = [row for row in report["sources"] if row["attribution_required"]]
    if not attributed:
        lines.extend(["No source-level attribution notice is required by the recorded license metadata.", ""])
        return "\n".join(lines)
    lines.extend(["## Source attributions", ""])
    seen: set[tuple[str, str, str]] = set()
    for row in attributed:
        key = (row["source_id"], row["source_title"], row["license"])
        if key in seen:
            continue
        seen.add(key)
        locator = row["source_locator"]
        locator_text = f" — {locator}" if isinstance(locator, str) and locator.startswith(("http://", "https://")) else ""
        lines.append(f"- {row['source_title'] or row['source_id']} — license `{row['license']}`{locator_text}")
    lines.append("")
    return "\n".join(lines)
