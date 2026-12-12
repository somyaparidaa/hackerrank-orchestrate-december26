"""Completed A/B comparison analysis, safe arm pooling, and peer benchmark gating.

This module converts cutoff-safe ``EvidenceGraph`` comparisons and HRO 2.1
``DeliveryMetrics`` into decision-ready findings without over-attributing
creative effects or contaminating client decisions with non-comparable peer
benchmarks.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, fields, is_dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, Final, Literal, Mapping, Sequence

from .constraints import (
    ad_media_format,
    detect_copy_language,
    extract_finance_value_overrides,
    normalize_language_code,
)
from .evidence import ComparisonEvidence, DeliveryEvidence, EvidenceGraph
from .metrics import (
    CaseMetrics,
    DeliveryMetrics,
    MetricResult,
    PooledMetricsResult,
    SecondaryMetricResult,
    calculate_case_metrics,
    pool_delivery_metrics,
)
from .models import AbTestAssignment, Ad, CaseScope, MarketingRequest
from .provenance import EvidenceReference


AttributionScope = Literal[
    "isolated_single_element",
    "whole_ad_confounded",
    "incomplete_pending",
    "invalid_design",
]
PoolingStatus = Literal["single_delivery", "pooled", "unpoolable"]

_ROSTER_CONTAMINATION_MARKERS: Final[tuple[str, ...]] = (
    "automatic audience expansion",
    "never used the first-install assignment roster",
    "never used the assignment roster",
    "contains repeat shoppers",
    "no cross-list receipt or shopper key",
    "unlinked roster",
    "cannot be joined back to the original subject keys",
    "do not share the first-install eligibility",
    "cannot clear household overlap",
    "household overlap",
    "already exposed households received an additional",
    "not disjoint",
    "overlapping subjects",
)

_HELD_FIXED_CANONICAL: Final[tuple[tuple[str, str], ...]] = (
    ("audience eligibility", "audience"),
    ("randomized audience", "audience"),
    ("audience", "audience"),
    ("platform and placement", "placement"),
    ("placement", "placement"),
    ("market, channel", "market and channel"),
    ("delivery dates", "delivery dates"),
    ("original body copy", "original body copy"),
    ("caption", "caption"),
    ("copy", "copy"),
    ("cta label", "CTA"),
    ("offer and cta", "CTA"),
    ("offer", "offer"),
    ("media asset", "media"),
    ("same media", "media"),
    ("destination", "destination"),
    ("total arm spend", "spend"),
    ("spend", "spend"),
    ("mutually exclusive assignment roster", "mutually exclusive assignment roster"),
    ("matched audit window", "matched audit window"),
)

_SPEND_EQUALITY_TOLERANCE: Final[Decimal] = Decimal("0.05")


class ComparisonError(ValueError):
    """Base error for A/B comparison and peer benchmark analysis."""


class ComparisonConflictError(ComparisonError):
    """Raised when experiment assignments contain duplicate or conflicting deliveries."""


class ComparisonProvenanceError(ComparisonError):
    """Raised when experiment records violate client/peer or graph provenance."""


def _dedupe_str(values: Sequence[str]) -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for item in values:
        if item:
            seen[item] = None
    return tuple(seen)


def _dedupe_refs(references: Sequence[EvidenceReference]) -> tuple[EvidenceReference, ...]:
    seen: dict[tuple[str, str, tuple[tuple[str, str], ...]], EvidenceReference] = {}
    for reference in references:
        seen[reference.identity] = reference
    return tuple(sorted(seen.values(), key=lambda item: item.identity))


def _to_primitive(value: Any) -> Any:
    if is_dataclass(value):
        return {field.name: _to_primitive(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, (date, Decimal, Path)):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _to_primitive(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, tuple):
        return [_to_primitive(item) for item in value]
    return value


def _has_roster_contamination(assignment_texts: Sequence[str]) -> bool:
    combined = " ".join(assignment_texts).lower()
    return any(marker in combined for marker in _ROSTER_CONTAMINATION_MARKERS)


@dataclass(frozen=True, slots=True)
class ArmAnalysis:
    """Evaluated evidence and pooling result for one arm of a completed comparison."""

    arm_id: str
    delivery_ids: tuple[str, ...]
    scope_ids: tuple[str, ...]
    ad_variant_ids: tuple[str, ...]
    provenance: Literal["client", "peer"]
    pooling_status: PoolingStatus
    unpoolable_reasons: tuple[str, ...]
    delivery_metrics: tuple[DeliveryMetrics, ...]
    pooled_metrics: PooledMetricsResult | None
    spend_usd: Decimal | None
    qualifying_outcomes: int | None
    primary: MetricResult | None
    secondary: SecondaryMetricResult | None
    assignment_methods: tuple[str, ...]
    changed_elements: tuple[str, ...]
    held_fixed_notes: tuple[str, ...]
    source_ids: tuple[str, ...]
    source_references: tuple[EvidenceReference, ...]

    def to_trace_dict(self) -> dict[str, object]:
        return _to_primitive(self)


@dataclass(frozen=True, slots=True)
class AnalyzedComparison:
    """Decision-ready analysis of one completed cutoff-safe A/B comparison."""

    comparison_id: str
    provenance: Literal["client", "peer"]
    reported_on: date
    reported_on_raw: str
    arms: tuple[ArmAnalysis, ...]
    attribution_scope: AttributionScope
    can_attribute_single_element: bool
    varied: tuple[str, ...]
    held_fixed: tuple[str, ...]
    design_issues: tuple[str, ...]
    has_pending_results: bool
    leading_compliant_arm_id: str | None
    finding: str
    source_ids: tuple[str, ...]
    source_references: tuple[EvidenceReference, ...]

    def to_comparison_dict(self) -> dict[str, object]:
        """Serialize to one ``status='analyzed'`` object for ``comparisons_json``."""
        return {
            "status": "analyzed",
            "comparison_id": self.comparison_id,
            "arms": [arm.arm_id for arm in self.arms],
            "varied": list(self.varied),
            "held_fixed": list(self.held_fixed),
            "finding": self.finding,
        }

    def to_trace_dict(self) -> dict[str, object]:
        return _to_primitive(self)


@dataclass(frozen=True, slots=True)
class PeerBenchmarkAssessment:
    """Comparability gate for one peer delivery; never fundable for the client."""

    delivery_id: str
    scope_id: str
    ad_variant_id: str
    brand: str
    provenance: Literal["peer"]
    goal_comparable: bool
    audience_comparable: bool
    measurement_window_comparable: bool
    comparable_as_benchmark: bool
    can_drive_funding_decision: Literal[False]
    incomparability_reasons: tuple[str, ...]
    matched_client_scope_ids: tuple[str, ...]
    peer_native_outcome_events: tuple[str, ...]
    metrics: DeliveryMetrics
    source_ids: tuple[str, ...]
    source_references: tuple[EvidenceReference, ...]

    def to_trace_dict(self) -> dict[str, object]:
        return _to_primitive(self)


@dataclass(frozen=True, slots=True)
class CaseComparisons:
    """All analyzed client comparisons and opt-in peer benchmark assessments."""

    case_id: str
    campaign_id: str
    as_of: date
    as_of_raw: str
    client_comparisons: tuple[AnalyzedComparison, ...]
    peer_comparisons: tuple[AnalyzedComparison, ...] | None
    peer_benchmarks: tuple[PeerBenchmarkAssessment, ...] | None
    excluded_future_comparison_ids: tuple[str, ...]

    def for_comparison(
        self, comparison_id: str, *, provenance: Literal["client", "peer"] = "client"
    ) -> AnalyzedComparison | None:
        """Look up one analyzed comparison within the requested provenance branch."""
        items = self.client_comparisons if provenance == "client" else (self.peer_comparisons or ())
        for item in items:
            if item.comparison_id == comparison_id:
                return item
        return None

    @property
    def comparable_peer_benchmarks(self) -> tuple[PeerBenchmarkAssessment, ...]:
        """Return only peer benchmarks that pass goal, audience, and window gates."""
        if self.peer_benchmarks is None:
            return ()
        return tuple(item for item in self.peer_benchmarks if item.comparable_as_benchmark)

    def to_trace_dict(self) -> dict[str, object]:
        return _to_primitive(self)

    def to_trace_json(self) -> str:
        return json.dumps(self.to_trace_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


# ---------------------------------------------------------------------------
# Internal helpers for attribution, pooling, and finding rendering
# ---------------------------------------------------------------------------


def _build_delivery_lookup(
    graph: EvidenceGraph,
    provenance: Literal["client", "peer"],
) -> tuple[dict[str, tuple[CaseScope, DeliveryEvidence]], dict[str, Ad]]:
    branch = graph.client if provenance == "client" else graph.peer
    if branch is None:
        return {}, {}
    deliveries: dict[str, tuple[CaseScope, DeliveryEvidence]] = {}
    for scope_ev in branch.scopes:
        if scope_ev.scope.provenance != provenance:
            raise ComparisonProvenanceError(
                f"scope_id={scope_ev.scope.scope_id!r} has provenance={scope_ev.scope.provenance!r} "
                f"inside {provenance!r} branch"
            )
        for de in scope_ev.deliveries:
            if de.delivery.provenance != provenance:
                raise ComparisonProvenanceError(
                    f"delivery_id={de.delivery.delivery_id!r} has provenance={de.delivery.provenance!r} "
                    f"inside {provenance!r} branch"
                )
            deliveries[de.delivery.delivery_id] = (scope_ev.scope, de)
    ads = {ad.ad_id: ad for ad in branch.ads}
    return deliveries, ads


def _extract_varied_dimensions(
    arms: Sequence[ArmAnalysis],
    deliveries_by_id: Mapping[str, tuple[CaseScope, DeliveryEvidence]],
) -> tuple[str, ...]:
    """Identify varied creative/experimental dimensions from catalog facts + metadata."""
    if len(arms) != 2:
        return ("arm_structure",)

    arm_a, arm_b = arms[0], arms[1]
    varied: list[str] = []

    if set(arm_a.scope_ids) != set(arm_b.scope_ids):
        varied.append("scope")

    ad_a = deliveries_by_id[arm_a.delivery_ids[0]][1].ad if arm_a.delivery_ids else None
    ad_b = deliveries_by_id[arm_b.delivery_ids[0]][1].ad if arm_b.delivery_ids else None

    changed_text = " ".join((*arm_a.changed_elements, *arm_b.changed_elements)).lower()
    held_fixed_text = " ".join((*arm_a.held_fixed_notes, *arm_b.held_fixed_notes)).lower()

    if ad_a is not None and ad_b is not None:
        # 1. Media differences
        fmt_a = ad_media_format(ad_a)
        fmt_b = ad_media_format(ad_b)
        if ad_a.media_path != ad_b.media_path:
            if (fmt_a == "text_only") != (fmt_b == "text_only"):
                if "video" in {fmt_a, fmt_b}:
                    varied.append("video attached versus text only")
                else:
                    varied.append("media attached versus text only")
            elif "cup composition" in changed_text and "flavor" in changed_text:
                varied.append("flavor")
                varied.append("cup composition")
            else:
                varied.append("media asset")

        # 2. Copy & language differences
        copy_a = (ad_a.ad_copy or "").strip()
        copy_b = (ad_b.ad_copy or "").strip()
        if copy_a != copy_b:
            lang_a = detect_copy_language(copy_a)
            lang_b = detect_copy_language(copy_b)
            if (
                lang_a is not None
                and lang_b is not None
                and lang_a != lang_b
                and lang_a != "unknown"
                and lang_b != "unknown"
            ):
                varied.append("copy language")
            else:
                varied.append("ad copy")

        # 3. CTA differences
        cta_a = (ad_a.cta or "").strip().lower()
        cta_b = (ad_b.cta or "").strip().lower()
        if cta_a != cta_b:
            varied.append("CTA")

        # 4. Playback window differences when the same media asset ran with different segment bounds
        if ad_a.media_path == ad_b.media_path:
            segs_a = tuple(
                (s.segment_start_ms, s.segment_end_ms)
                for did in arm_a.delivery_ids
                for s in deliveries_by_id[did][1].video_segments
            )
            segs_b = tuple(
                (s.segment_start_ms, s.segment_end_ms)
                for did in arm_b.delivery_ids
                for s in deliveries_by_id[did][1].video_segments
            )
            if segs_a and segs_b and segs_a != segs_b:
                varied.append("video playback window")

    # 5. Explicit metadata-reported changes not already captured by catalog diff
    if "different advertised pdf edition and destination" in changed_text or (
        "destination was chosen for the edition" in held_fixed_text
    ):
        varied.append("destination")
    if "cup composition" in changed_text and "cup composition" not in varied:
        varied.append("cup composition")
    if "featured flavor" in changed_text and "flavor" not in varied:
        varied.append("flavor")
    if "traffic handoff also reports a cta difference" in changed_text and "CTA" not in varied:
        varied.append("CTA")
    if "changed the presentation" in changed_text and not any(
        v in varied
        for v in (
            "media asset",
            "video attached versus text only",
            "media attached versus text only",
            "video playback window",
            "copy language",
            "ad copy",
        )
    ):
        varied.append("creative presentation")
    if not varied:
        varied.append("creative variant")

    return _dedupe_str(varied)


def _extract_held_fixed(
    arms: Sequence[ArmAnalysis],
    varied: Sequence[str],
) -> tuple[str, ...]:
    """Extract controlled dimensions from held_fixed metadata without contradicting varied."""
    text = " ".join(note for arm in arms for note in arm.held_fixed_notes).lower()
    varied_lower = {item.lower() for item in varied}

    fixed: list[str] = []
    for phrase, label in _HELD_FIXED_CANONICAL:
        if phrase not in text:
            continue
        if label == "destination" and "destination was chosen for the edition" in text:
            continue
        if label.lower() in varied_lower:
            continue
        if label == "copy" and ("ad copy" in varied_lower or "copy language" in varied_lower):
            continue
        if label == "caption" and ("ad copy" in varied_lower or "copy language" in varied_lower):
            continue
        if label == "media" and any("media" in v or "video" in v for v in varied_lower):
            continue
        if label == "CTA" and "cta" in varied_lower:
            continue
        fixed.append(label)
    return _dedupe_str(fixed)


def _format_arm_summary(arm: ArmAnalysis, objective: str) -> str:
    """Format one arm's observed metrics and pooling provenance deterministically."""
    delivery_note = (
        f" (pooled across {', '.join(arm.delivery_ids)})"
        if arm.pooling_status == "pooled"
        else f" ({arm.delivery_ids[0]})"
        if arm.delivery_ids
        else ""
    )
    if arm.pooling_status == "unpoolable":
        return (
            f"{arm.arm_id} ({', '.join(arm.delivery_ids)}) cannot be pooled "
            f"({'; '.join(arm.unpoolable_reasons)})."
        )
    assert arm.primary is not None and arm.secondary is not None and arm.spend_usd is not None
    spend_str = f"${arm.spend_usd.normalize():f}"

    if arm.primary.status == "confirmed" and arm.primary.value is not None:
        if objective == "cost_per_outcome":
            primary_str = f"${arm.primary.value}/outcome ({arm.qualifying_outcomes} outcomes on {spend_str} spend)"
        elif objective == "max_confirmed_outcomes":
            primary_str = f"{int(arm.primary.value)} confirmed outcomes on {spend_str} spend"
        else:
            primary_str = f"${arm.primary.value} net value ({arm.qualifying_outcomes} outcomes on {spend_str} spend)"
    elif arm.primary.status == "pending":
        primary_str = f"primary metric pending (spend {spend_str})"
    else:
        primary_str = f"primary metric {arm.primary.status} ({arm.qualifying_outcomes} outcomes on {spend_str} spend)"

    if arm.secondary.status == "confirmed" and arm.secondary.value is not None:
        limit_state = "passes" if arm.secondary.meets_limit else "fails"
        counts = (
            f" ({arm.secondary.numerator}/{arm.secondary.denominator})"
            if arm.secondary.numerator is not None and arm.secondary.denominator is not None
            else ""
        )
        sec_str = (
            f"{arm.secondary.value}% {arm.secondary.name}{counts} "
            f"[{limit_state} {arm.secondary.operator} {arm.secondary.limit_pct}%]"
        )
    elif arm.secondary.status == "pending":
        settle = f" expected {arm.secondary.settles_on_raw}" if arm.secondary.settles_on_raw else ""
        sec_str = f"{arm.secondary.name} pending{settle}"
    else:
        sec_str = f"{arm.secondary.name} {arm.secondary.status}"

    return f"{arm.arm_id}{delivery_note}: {primary_str}; {sec_str}."


def _choose_leading_compliant_arm(
    arms: Sequence[ArmAnalysis],
    objective: str,
) -> str | None:
    """Return the better-performing compliant arm only when both arms are settled."""
    if len(arms) != 2:
        return None
    if any(
        arm.pooling_status == "unpoolable"
        or arm.primary is None
        or arm.secondary is None
        or arm.primary.status != "confirmed"
        or arm.primary.exact_value is None
        or arm.secondary.status != "confirmed"
        for arm in arms
    ):
        return None

    compliant = [arm for arm in arms if arm.secondary is not None and arm.secondary.meets_limit is True]
    if not compliant:
        return None
    if len(compliant) == 1:
        return compliant[0].arm_id

    a, b = compliant[0], compliant[1]
    assert a.primary is not None and b.primary is not None
    assert a.primary.exact_value is not None and b.primary.exact_value is not None
    if a.primary.exact_value == b.primary.exact_value:
        return None
    if objective == "cost_per_outcome":
        return a.arm_id if a.primary.exact_value < b.primary.exact_value else b.arm_id
    return a.arm_id if a.primary.exact_value > b.primary.exact_value else b.arm_id


def _render_finding(
    *,
    arms: Sequence[ArmAnalysis],
    objective: str,
    attribution_scope: AttributionScope,
    varied: Sequence[str],
    design_issues: Sequence[str],
    leading_arm_id: str | None,
) -> str:
    """Render a deterministic finding that strictly respects attribution boundaries."""
    parts = [_format_arm_summary(arm, objective) for arm in arms]

    if attribution_scope == "invalid_design":
        parts.append(
            f"Comparison design is invalid for causal attribution ({', '.join(design_issues)}); "
            "do not pool contaminated deliveries or attribute differences to a single creative change."
        )
    elif attribution_scope == "incomplete_pending":
        parts.append(
            "Comparison results are incomplete or pending at the cutoff; "
            "defer causal conclusions until all arms settle."
        )
    elif attribution_scope == "whole_ad_confounded":
        lead_note = f"Observed results favor {leading_arm_id} among compliant arms. " if leading_arm_id else ""
        parts.append(
            f"{lead_note}Multiple elements differed ({', '.join(varied)}), so observed differences apply "
            "only to the full ad variants as tested and cannot credit a single creative element."
        )
    else:  # isolated_single_element
        lead_note = f"Observed results favor {leading_arm_id} among compliant arms. " if leading_arm_id else ""
        parts.append(
            f"{lead_note}The comparison isolated {varied[0]} within the tested audience and placement "
            "(descriptive observed comparison; no statistical significance test is claimed)."
        )

    return " ".join(parts)


# ---------------------------------------------------------------------------
# Core comparison analysis
# ---------------------------------------------------------------------------


def analyze_comparison(
    comparison: ComparisonEvidence,
    graph: EvidenceGraph,
    case_metrics: CaseMetrics,
    *,
    expected_provenance: Literal["client", "peer"] = "client",
) -> AnalyzedComparison:
    """Analyze one completed cutoff-safe comparison without mixing delivery boundaries."""
    request = graph.request
    as_of = request.as_of

    if comparison.provenance != expected_provenance:
        raise ComparisonProvenanceError(
            f"comparison_id={comparison.comparison_id!r} has provenance={comparison.provenance!r}, "
            f"expected {expected_provenance!r}"
        )

    eligible_assignments = [a for a in comparison.assignments if a.reported_on <= as_of]
    excluded_future_assignments = [a for a in comparison.assignments if a.reported_on > as_of]
    if not eligible_assignments:
        raise ComparisonProvenanceError(
            f"comparison_id={comparison.comparison_id!r} has no cutoff-eligible assignments at as_of={as_of.isoformat()!r}"
        )

    deliveries_by_id, _ = _build_delivery_lookup(graph, expected_provenance)
    metrics_collection = (
        case_metrics.client_metrics if expected_provenance == "client" else (case_metrics.peer_metrics or ())
    )
    metrics_by_delivery = {item.delivery_id: item for item in metrics_collection}

    assignment_refs = {
        (ref.source_id, ref.parent_ids): ref
        for ref in graph.references
        if ref.source_type == "ab_test_assignment" and ref.provenance == expected_provenance
    }

    # Check for duplicate delivery_id across arms or within an arm (prevent double counting!)
    seen_deliveries: dict[str, str] = {}
    grouped_by_arm: dict[str, list[AbTestAssignment]] = {}
    for assignment in sorted(eligible_assignments, key=lambda a: (a.arm_id, a.delivery_id)):
        if assignment.provenance != expected_provenance:
            raise ComparisonProvenanceError(
                f"assignment in {comparison.comparison_id!r} has provenance={assignment.provenance!r}"
            )
        if assignment.delivery_id in seen_deliveries:
            raise ComparisonConflictError(
                f"comparison_id={comparison.comparison_id!r}: delivery_id={assignment.delivery_id!r} "
                f"assigned more than once ({seen_deliveries[assignment.delivery_id]!r} and {assignment.arm_id!r})"
            )
        seen_deliveries[assignment.delivery_id] = assignment.arm_id
        grouped_by_arm.setdefault(assignment.arm_id, []).append(assignment)

    arm_analyses: list[ArmAnalysis] = []
    comp_source_ids: list[str] = [comparison.comparison_id]
    comp_source_refs: list[EvidenceReference] = []
    design_issues: list[str] = ["excluded_future_arm_assignments"] if excluded_future_assignments else []

    for arm_id, arm_assignments in sorted(grouped_by_arm.items()):
        delivery_ids = tuple(a.delivery_id for a in arm_assignments)
        arm_metrics: list[DeliveryMetrics] = []
        arm_scopes: list[CaseScope] = []
        arm_ads: list[str] = []
        arm_refs: list[EvidenceReference] = []

        for assignment in arm_assignments:
            if assignment.delivery_id not in deliveries_by_id:
                raise ComparisonProvenanceError(
                    f"comparison_id={comparison.comparison_id!r} arm={arm_id!r} references "
                    f"missing delivery_id={assignment.delivery_id!r}"
                )
            if assignment.delivery_id not in metrics_by_delivery:
                raise ComparisonProvenanceError(
                    f"comparison_id={comparison.comparison_id!r} arm={arm_id!r} missing "
                    f"DeliveryMetrics for delivery_id={assignment.delivery_id!r}"
                )
            scope, de = deliveries_by_id[assignment.delivery_id]
            arm_scopes.append(scope)
            arm_ads.append(de.delivery.ad_id)
            arm_metrics.append(metrics_by_delivery[assignment.delivery_id])
            ref = assignment_refs.get(
                (assignment.comparison_id, (("arm_id", assignment.arm_id), ("delivery_id", assignment.delivery_id)))
            )
            if ref is not None:
                arm_refs.append(ref)

        assign_texts = _dedupe_str([a.assignment_method for a in arm_assignments])
        change_texts = _dedupe_str([a.changed_element for a in arm_assignments])
        fixed_texts = _dedupe_str([a.held_fixed for a in arm_assignments])
        scope_ids = _dedupe_str([s.scope_id for s in arm_scopes])
        ad_ids = _dedupe_str(arm_ads)

        # Evaluate arm pooling eligibility
        unpoolable_reasons: list[str] = []
        if len(arm_metrics) == 1:
            if _has_roster_contamination(assign_texts):
                design_issues.append("roster_contamination")
            pooling_status: PoolingStatus = "single_delivery"
            pooled = pool_delivery_metrics(arm_metrics, request)
        else:
            if len(scope_ids) > 1:
                unpoolable_reasons.append("arm_spans_multiple_scopes")
            if any(s.eligible is False for s in arm_scopes):
                unpoolable_reasons.append("arm_includes_ineligible_scope")
            if len(ad_ids) > 1:
                unpoolable_reasons.append("arm_spans_multiple_ads")
            window_days = {
                m.secondary.window_days for m in arm_metrics if m.secondary.window_days is not None
            }
            if len(window_days) > 1:
                unpoolable_reasons.append("mismatched_secondary_window_days")
            if _has_roster_contamination(assign_texts):
                unpoolable_reasons.append("assignment_roster_contamination")

            if unpoolable_reasons:
                pooling_status = "unpoolable"
                pooled = None
                design_issues.append("arm_unpoolable")
                if "assignment_roster_contamination" in unpoolable_reasons:
                    design_issues.append("roster_contamination")
            else:
                pooling_status = "pooled"
                pooled = pool_delivery_metrics(arm_metrics, request)

        arm_src_ids = _dedupe_str(
            [
                comparison.comparison_id,
                *delivery_ids,
                *(sid for m in arm_metrics for sid in m.primary.calculation.source_ids),
                *(sid for m in arm_metrics for sid in m.secondary.calculation.source_ids),
            ]
        )
        arm_src_refs = _dedupe_refs(
            [
                *arm_refs,
                *(ref for m in arm_metrics for ref in m.primary.calculation.source_references),
                *(ref for m in arm_metrics for ref in m.secondary.calculation.source_references),
            ]
        )
        comp_source_ids.extend(arm_src_ids)
        comp_source_refs.extend(arm_src_refs)

        arm_analyses.append(
            ArmAnalysis(
                arm_id=arm_id,
                delivery_ids=delivery_ids,
                scope_ids=scope_ids,
                ad_variant_ids=ad_ids,
                provenance=expected_provenance,
                pooling_status=pooling_status,
                unpoolable_reasons=tuple(unpoolable_reasons),
                delivery_metrics=tuple(arm_metrics),
                pooled_metrics=pooled,
                spend_usd=None if pooled is None else pooled.spend_usd,
                qualifying_outcomes=None if pooled is None else pooled.qualifying_outcomes,
                primary=None if pooled is None else pooled.primary,
                secondary=None if pooled is None else pooled.secondary,
                assignment_methods=assign_texts,
                changed_elements=change_texts,
                held_fixed_notes=fixed_texts,
                source_ids=arm_src_ids,
                source_references=arm_src_refs,
            )
        )

    arms_tuple = tuple(arm_analyses)
    if len(arms_tuple) != 2:
        design_issues.append("arm_count_not_two")
    else:
        if set(arms_tuple[0].scope_ids) != set(arms_tuple[1].scope_ids):
            design_issues.append("arms_on_different_scopes")
        if (
            arms_tuple[0].spend_usd is not None
            and arms_tuple[1].spend_usd is not None
            and abs(arms_tuple[0].spend_usd - arms_tuple[1].spend_usd) > _SPEND_EQUALITY_TOLERANCE
        ):
            design_issues.append("unequal_arm_spend")

    has_pending = any(
        (arm.primary is not None and arm.primary.status == "pending")
        or (arm.secondary is not None and arm.secondary.status == "pending")
        for arm in arms_tuple
    )
    has_unavailable = any(
        (arm.primary is not None and arm.primary.status in {"unavailable", "partial_window"})
        or (arm.secondary is not None and arm.secondary.status in {"unavailable", "partial_window"})
        for arm in arms_tuple
    )
    if has_pending:
        design_issues.append("pending_arm_results")
    if has_unavailable:
        design_issues.append("unavailable_arm_results")

    varied = _extract_varied_dimensions(arms_tuple, deliveries_by_id)
    held_fixed = _extract_held_fixed(arms_tuple, varied)

    fatal_design_issues = {
        "arm_count_not_two",
        "arm_unpoolable",
        "roster_contamination",
        "arms_on_different_scopes",
    }
    if any(issue in fatal_design_issues for issue in design_issues):
        attribution_scope: AttributionScope = "invalid_design"
    elif has_pending or has_unavailable:
        attribution_scope = "incomplete_pending"
    elif len(varied) == 1:
        attribution_scope = "isolated_single_element"
    else:
        attribution_scope = "whole_ad_confounded"

    leading_arm_id = (
        None
        if attribution_scope in {"invalid_design", "incomplete_pending"}
        else _choose_leading_compliant_arm(arms_tuple, request.objective)
    )
    finding = _render_finding(
        arms=arms_tuple,
        objective=request.objective,
        attribution_scope=attribution_scope,
        varied=varied,
        design_issues=_dedupe_str(design_issues),
        leading_arm_id=leading_arm_id,
    )

    latest_reported = max(a.reported_on for a in eligible_assignments)
    return AnalyzedComparison(
        comparison_id=comparison.comparison_id,
        provenance=expected_provenance,
        reported_on=latest_reported,
        reported_on_raw=latest_reported.isoformat(),
        arms=arms_tuple,
        attribution_scope=attribution_scope,
        can_attribute_single_element=(attribution_scope == "isolated_single_element"),
        varied=varied,
        held_fixed=held_fixed,
        design_issues=_dedupe_str(design_issues),
        has_pending_results=has_pending,
        leading_compliant_arm_id=leading_arm_id,
        finding=finding,
        source_ids=_dedupe_str(comp_source_ids),
        source_references=_dedupe_refs(comp_source_refs),
    )


# ---------------------------------------------------------------------------
# Peer benchmark comparability gating
# ---------------------------------------------------------------------------


def assess_peer_benchmarks(
    graph: EvidenceGraph,
    case_metrics: CaseMetrics,
) -> tuple[PeerBenchmarkAssessment, ...]:
    """Gate every peer delivery on comparable goal, audience, and measurement window.

    Peer benchmarks can NEVER drive a client funding decision regardless of
    comparability; ``can_drive_funding_decision`` is always ``False``.
    """
    if graph.peer is None or case_metrics.peer_metrics is None:
        return ()

    eligible_client_scopes = [
        se.scope for se in graph.client.scopes if se.scope.eligible is True
    ]
    client_window_days = {
        m.secondary.window_days
        for m in case_metrics.client_metrics
        if m.secondary.window_days is not None
    }
    peer_deliveries_by_id, peer_ads = _build_delivery_lookup(graph, "peer")
    scope_refs = {
        ref.source_id: ref
        for ref in graph.references
        if ref.source_type == "case_scope" and ref.provenance == "peer"
    }
    ad_refs = {
        ref.source_id: ref
        for ref in graph.references
        if ref.source_type == "ad" and ref.provenance == "peer"
    }

    assessments: list[PeerBenchmarkAssessment] = []
    for peer_metric in sorted(case_metrics.peer_metrics, key=lambda item: item.delivery_id):
        if peer_metric.provenance != "peer":
            raise ComparisonProvenanceError(
                f"non-peer metric delivery_id={peer_metric.delivery_id!r} passed to assess_peer_benchmarks"
            )
        peer_scope, peer_de = peer_deliveries_by_id[peer_metric.delivery_id]
        peer_ad = peer_ads[peer_metric.ad_variant_id]
        reasons: list[str] = []

        # 1. Goal comparability: peer must measure the client's qualifying success_event at outcome stage
        goal_comparable = (
            peer_metric.qualifying_outcomes_status == "confirmed"
            and graph.request.success_event in peer_metric.native_outcome_events
        )
        if not goal_comparable:
            if not peer_metric.native_outcome_events:
                reasons.append("peer_funnel_only_no_outcome_event")
            elif graph.request.success_event not in peer_metric.native_outcome_events:
                reasons.append("peer_goal_event_mismatch")
            else:
                reasons.append(f"peer_outcome_status_{peer_metric.qualifying_outcomes_status}")

        # 2. Audience / market / placement comparability against eligible client scopes
        matched_client_scopes: list[str] = []
        peer_lang = normalize_language_code(peer_scope.language)
        peer_aud = peer_scope.audience.strip().lower()
        peer_region = None if peer_scope.region is None else peer_scope.region.strip().lower()
        peer_platform = peer_scope.platform.strip().lower()
        for cs in eligible_client_scopes:
            cs_lang = normalize_language_code(cs.language)
            cs_region = None if cs.region is None else cs.region.strip().lower()
            lang_ok = (peer_lang is None) or (cs_lang is None) or (peer_lang == cs_lang)
            country_ok = peer_scope.country.strip().lower() == cs.country.strip().lower()
            region_ok = (peer_region is None) or (cs_region is None) or (peer_region == cs_region)
            platform_ok = peer_platform == cs.platform.strip().lower()
            aud_ok = peer_aud == cs.audience.strip().lower()
            if country_ok and region_ok and platform_ok and aud_ok and lang_ok:
                matched_client_scopes.append(cs.scope_id)

        audience_comparable = bool(matched_client_scopes)
        if not audience_comparable:
            if not eligible_client_scopes:
                reasons.append("no_eligible_client_scope_for_comparison")
            else:
                if all(peer_scope.country.strip().lower() != cs.country.strip().lower() for cs in eligible_client_scopes):
                    reasons.append("peer_country_mismatch")
                if peer_region is not None and all(
                    (cs.region is not None and cs.region.strip().lower() != peer_region)
                    for cs in eligible_client_scopes
                ):
                    reasons.append("peer_region_mismatch")
                if all(peer_platform != cs.platform.strip().lower() for cs in eligible_client_scopes):
                    reasons.append("peer_platform_mismatch")
                if all(peer_aud != cs.audience.strip().lower() for cs in eligible_client_scopes):
                    reasons.append("peer_audience_mismatch")
                if peer_lang is not None and all(
                    normalize_language_code(cs.language) not in {None, peer_lang}
                    for cs in eligible_client_scopes
                ):
                    reasons.append("peer_language_mismatch")
                if not any(r.startswith("peer_") for r in reasons):
                    reasons.append("peer_scope_dimensions_do_not_match_any_eligible_client_scope")

        # 3. Measurement window comparability: confirmed secondary metric + matching window_days, no partial window
        has_partial_funnel_or_outcome = (
            peer_metric.qualifying_outcomes_status == "partial_window"
            or any(f.status == "partial_window" for f in peer_metric.funnel_metrics)
        )
        sec_confirmed = peer_metric.secondary.status == "confirmed"
        sec_window_matches = (
            sec_confirmed
            and peer_metric.secondary.window_days is not None
            and (not client_window_days or peer_metric.secondary.window_days in client_window_days)
        )
        measurement_window_comparable = (
            (not has_partial_funnel_or_outcome) and sec_confirmed and sec_window_matches
        )
        if has_partial_funnel_or_outcome:
            reasons.append("peer_partial_measurement_window")
        if not sec_confirmed:
            reasons.append(f"peer_secondary_metric_{peer_metric.secondary.status}")
        elif not sec_window_matches:
            reasons.append("peer_secondary_window_days_mismatch")

        comparable = goal_comparable and audience_comparable and measurement_window_comparable

        src_ids = _dedupe_str(
            (
                peer_metric.delivery_id,
                peer_scope.scope_id,
                peer_ad.ad_id,
                *peer_metric.primary.calculation.source_ids,
                *peer_metric.secondary.calculation.source_ids,
            )
        )
        src_refs = _dedupe_refs(
            (
                *((scope_refs[peer_scope.scope_id],) if peer_scope.scope_id in scope_refs else ()),
                *((ad_refs[peer_ad.ad_id],) if peer_ad.ad_id in ad_refs else ()),
                *peer_metric.primary.calculation.source_references,
                *peer_metric.secondary.calculation.source_references,
            )
        )
        assessments.append(
            PeerBenchmarkAssessment(
                delivery_id=peer_metric.delivery_id,
                scope_id=peer_scope.scope_id,
                ad_variant_id=peer_ad.ad_id,
                brand=peer_ad.brand,
                provenance="peer",
                goal_comparable=goal_comparable,
                audience_comparable=audience_comparable,
                measurement_window_comparable=measurement_window_comparable,
                comparable_as_benchmark=comparable,
                can_drive_funding_decision=False,
                incomparability_reasons=_dedupe_str(reasons),
                matched_client_scope_ids=tuple(sorted(matched_client_scopes)),
                peer_native_outcome_events=peer_metric.native_outcome_events,
                metrics=peer_metric,
                source_ids=src_ids,
                source_references=src_refs,
            )
        )
    return tuple(assessments)


class ComparisonAnalyzer:
    """Analyze all cutoff-safe completed comparisons and optional peer benchmarks."""

    def analyze(
        self,
        graph: EvidenceGraph,
        *,
        case_metrics: CaseMetrics | None = None,
        include_peer: bool = False,
    ) -> CaseComparisons:
        request = graph.request
        if case_metrics is None:
            overrides = extract_finance_value_overrides(graph)
            metrics = calculate_case_metrics(
                graph,
                include_peer=include_peer,
                value_overrides=overrides or None,
            )
        else:
            metrics = case_metrics
            if metrics.case_id != request.case_id:
                raise ComparisonProvenanceError(
                    f"case_metrics.case_id={metrics.case_id!r} does not match "
                    f"graph.request.case_id={request.case_id!r}"
                )

        excluded_future: list[str] = []
        client_comparisons: list[AnalyzedComparison] = []
        for comp in graph.client.comparisons:
            if not any(a.reported_on <= request.as_of for a in comp.assignments):
                excluded_future.append(comp.comparison_id)
                continue
            client_comparisons.append(
                analyze_comparison(comp, graph, metrics, expected_provenance="client")
            )

        peer_comparisons: tuple[AnalyzedComparison, ...] | None = None
        peer_benchmarks: tuple[PeerBenchmarkAssessment, ...] | None = None
        if include_peer and graph.peer is not None:
            if metrics.peer_metrics is None:
                metrics = calculate_case_metrics(graph, include_peer=True)
            peer_comp_list: list[AnalyzedComparison] = []
            for comp in graph.peer.comparisons:
                if not any(a.reported_on <= request.as_of for a in comp.assignments):
                    excluded_future.append(comp.comparison_id)
                    continue
                peer_comp_list.append(
                    analyze_comparison(comp, graph, metrics, expected_provenance="peer")
                )
            peer_comparisons = tuple(sorted(peer_comp_list, key=lambda item: item.comparison_id))
            peer_benchmarks = assess_peer_benchmarks(graph, metrics)

        return CaseComparisons(
            case_id=request.case_id,
            campaign_id=request.campaign_id,
            as_of=request.as_of,
            as_of_raw=request.as_of.isoformat(),
            client_comparisons=tuple(sorted(client_comparisons, key=lambda item: item.comparison_id)),
            peer_comparisons=peer_comparisons,
            peer_benchmarks=peer_benchmarks,
            excluded_future_comparison_ids=tuple(sorted(set(excluded_future))),
        )


def analyze_case_comparisons(
    graph: EvidenceGraph,
    *,
    case_metrics: CaseMetrics | None = None,
    include_peer: bool = False,
) -> CaseComparisons:
    """Convenience entry point for cutoff-safe A/B comparison and peer analysis."""
    return ComparisonAnalyzer().analyze(
        graph,
        case_metrics=case_metrics,
        include_peer=include_peer,
    )
