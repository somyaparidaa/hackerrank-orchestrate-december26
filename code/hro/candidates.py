"""Supported funding candidate derivation for campaign budget decisions.

HRO 3.1 synthesizes normalized evidence graphs (HRO 1.4), cutoff-safe metrics
(HRO 2.1), eligibility and operational constraints (HRO 2.2), completed A/B
comparisons and peer benchmarks (HRO 2.3), and deterministic request directives
(HRO 2.4) into one immutable, provenance-complete ``CaseCandidateTable``.

This module intentionally performs **no** objective-specific scoring (HRO 3.2)
and **no** budget allocation (HRO 3.3).  All performance metrics attached to a
candidate are strictly observed (never projected); forecast permissions are
propagated explicitly from HRO 2.4 without inferring forecasts.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields, is_dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Mapping, Sequence

from .comparisons import (
    AnalyzedComparison,
    ArmAnalysis,
    AttributionScope,
    CaseComparisons,
    PeerBenchmarkAssessment,
    PoolingStatus,
    analyze_case_comparisons,
)
from .constraints import (
    ConstraintReason,
    RequestConstraints,
    ScopeConstraintSummary,
    extract_finance_value_overrides,
    normalize_language_code,
)
from .directives import (
    DirectiveConflict,
    DirectiveWarning,
    ForecastMethod,
    RequestDirectiveSpec,
    WorstCasePendingCohortDirective,
    _resolve_active_contribution_terms,
    build_question_value_overrides,
    merge_value_overrides,
    parse_request_directives,
)
from .eligibility import (
    CandidateEligibility,
    CaseEligibility,
    EligibilityStatus,
    evaluate_case_eligibility,
)
from .evidence import DeliveryEvidence, EvidenceGraph
from .metrics import (
    CaseMetrics,
    DeliveryMetrics,
    MetricResult,
    MetricValueOverride,
    PooledMetricsResult,
    SecondaryMetricResult,
    calculate_case_metrics,
    calculate_net_value_per_dollar,
    calculate_outcomes_per_spend,
)
from .models import CaseScope, MetricStatus, Objective, SecondaryOperator, SecondaryReport
from .provenance import EvidenceReference


CandidateDisposition = Literal["supported", "unsupported", "ineligible"]
EvidenceAggregationMode = Literal[
    "none",
    "single_delivery",
    "pooled_ab_arm",
    "multiple_unpooled_deliveries",
]

_DISPOSITION_ORDER: Mapping[CandidateDisposition, int] = {
    "supported": 0,
    "unsupported": 1,
    "ineligible": 2,
}
_HARD_REJECTION_CATEGORIES = frozenset(
    {"eligibility", "capacity", "conflict", "creative_rule", "request_term"}
)
_CASE_WIDE_BLOCKING_CONFLICTS = frozenset(
    {
        "conflicting_min_confirmed_outcomes",
        "conflicting_audited_rate_floor",
        "audited_rate_floor_conflicts_with_request",
    }
)
_METRIC_DERIVED_REJECTION_CODES = frozenset(
    {
        "no_historical_delivery_evidence",
        "secondary_limit_failed",
        "secondary_metric_pending",
        "secondary_metric_unavailable",
        "primary_metric_pending",
        "primary_metric_unavailable",
        "primary_metric_partial_window",
        "primary_metric_projected",
        "insufficient_confirmed_outcomes",
    }
)


class CandidateDerivationError(ValueError):
    """Base error for funding candidate derivation."""


class CandidateProvenanceError(CandidateDerivationError):
    """Raised when candidate inputs violate client/peer or case provenance."""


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


def _dedupe_reasons(reasons: Sequence[ConstraintReason]) -> tuple[ConstraintReason, ...]:
    seen: dict[tuple[str, str, str], ConstraintReason] = {}
    for reason in reasons:
        key = (reason.code, reason.category, reason.detail)
        if key not in seen:
            seen[key] = reason
    return tuple(seen.values())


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


class _ReferenceIndex:
    """One-pass index over ``graph.references`` to avoid repeated linear scans."""

    __slots__ = ("_by_key", "_ab_tests_by_comparison")

    def __init__(self, references: Sequence[EvidenceReference]) -> None:
        by_key: dict[tuple[str, str, str], list[EvidenceReference]] = {}
        ab_by_comp: dict[str, list[EvidenceReference]] = {}
        for ref in references:
            by_key.setdefault((ref.source_type, ref.source_id, ref.provenance), []).append(ref)
            if ref.source_type in {"ab_test_assignment", "ab_test"} and ref.provenance == "client":
                ab_by_comp.setdefault(ref.source_id, []).append(ref)
        self._by_key = {key: tuple(items) for key, items in by_key.items()}
        self._ab_tests_by_comparison = {key: _dedupe_refs(items) for key, items in ab_by_comp.items()}

    def request_refs(self, case_id: str) -> tuple[EvidenceReference, ...]:
        """Return ``marketing_request`` references (stored with ``provenance='request'``)."""
        return self._by_key.get(("marketing_request", case_id, "request"), ()) or self._by_key.get(
            ("marketing_request", case_id, "client"), ()
        )

    def secondary_refs(self, report_id: str) -> tuple[EvidenceReference, ...]:
        return self._by_key.get(("secondary_report", report_id, "client"), ())

    def ab_test_refs(self, comparison_ids: Sequence[str]) -> tuple[EvidenceReference, ...]:
        refs: list[EvidenceReference] = []
        for comp_id in comparison_ids:
            refs.extend(self._ab_tests_by_comparison.get(comp_id, ()))
        return _dedupe_refs(refs)


# ---------------------------------------------------------------------------
# Immutable candidate domain models
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CandidateComparisonLink:
    """Link from one completed client A/B comparison arm to a funding candidate."""

    comparison_id: str
    arm_id: str
    attribution_scope: AttributionScope
    pooling_status: PoolingStatus
    can_attribute_single_element: bool
    is_leading_compliant_arm: bool
    used_for_pooled_metrics: bool
    excluded_as_invalid: bool
    design_issues: tuple[str, ...]
    finding: str
    source_ids: tuple[str, ...]
    source_references: tuple[EvidenceReference, ...]

    def to_trace_dict(self) -> dict[str, object]:
        return _to_primitive(self)


@dataclass(frozen=True, slots=True)
class CandidateEvidenceQuality:
    """Evidence completeness, aggregation mode, and uncertainty indicators."""

    aggregation_mode: EvidenceAggregationMode
    delivery_count: int
    has_confirmed_primary: bool
    has_confirmed_secondary: bool
    secondary_satisfied_by_worst_case_bound: bool
    has_pending_evidence: bool
    has_partial_window_evidence: bool
    has_unavailable_evidence: bool
    has_unpoolable_comparison: bool
    requires_visual_verification: bool
    forecast_permitted: bool
    metrics_are_observed_only: Literal[True]
    uncertainty_flags: tuple[str, ...]

    def to_trace_dict(self) -> dict[str, object]:
        return _to_primitive(self)


@dataclass(frozen=True, slots=True)
class CandidateDirectiveContext:
    """Request-specific HRO 2.4 directives relevant to one funding candidate."""

    forecast_permitted: bool
    forecast_method: ForecastMethod
    round_outcomes_down: bool
    require_positive_net_value: bool
    subtract_request_incentive: bool
    min_confirmed_outcomes: int | None
    in_shared_cap_group: bool
    shared_cap_ad_ids: tuple[str, ...]
    active_shared_cap_usd: Decimal | None
    max_blocks_to_book: int | None
    max_allocations_per_option: int | None
    explicit_block_usd: Decimal | None
    placement_approval_requirement: str | None
    require_dual_safety_checks_pass: bool
    worst_case_pending_cohort: WorstCasePendingCohortDirective | None
    is_reference_extract: bool
    directive_warnings: tuple[DirectiveWarning, ...]
    directive_conflicts: tuple[DirectiveConflict, ...]

    def to_trace_dict(self) -> dict[str, object]:
        return _to_primitive(self)


@dataclass(frozen=True, slots=True)
class FundingCandidate:
    """One traceable client ``(scope_id, ad_variant_id)`` candidate for budget decisions."""

    case_id: str
    campaign_id: str
    scope_id: str
    ad_variant_id: str
    delivery_ids: tuple[str, ...]
    provenance: Literal["client"]
    scope_country: str | None
    scope_region: str | None
    scope_audience: str | None
    scope_platform: str | None
    scope_channel: str | None
    scope_language: str | None
    disposition: CandidateDisposition
    can_fund: bool
    eligibility_status: EligibilityStatus
    spend_usd: Decimal | None
    qualifying_outcomes: int | None
    qualifying_outcomes_status: MetricStatus
    primary_metric: MetricResult | None
    secondary_metric: SecondaryMetricResult | None
    secondary_limit_passed: bool | None
    outcomes_per_100_usd: MetricResult | None
    net_value_per_dollar: MetricResult | None
    delivery_metrics: tuple[DeliveryMetrics, ...]
    pooled_metrics: PooledMetricsResult | None
    feasible_max_spend_usd: Decimal
    operational_max_spend_usd: Decimal
    min_spend_usd: Decimal
    indivisible_block_usd: Decimal | None
    scope_max_spend_usd: Decimal | None
    ad_limit_max_spend_usd: Decimal | None
    remaining_capacity: int | None
    active_limit_id: str | None
    non_transferable: bool
    binding_constraints: tuple[str, ...]
    metric_value_override: MetricValueOverride | None
    comparisons: tuple[CandidateComparisonLink, ...]
    excluded_comparison_ids: tuple[str, ...]
    directives: CandidateDirectiveContext
    evidence_quality: CandidateEvidenceQuality
    rejection_reasons: tuple[ConstraintReason, ...]
    holdout_reasons: tuple[ConstraintReason, ...]
    warnings: tuple[ConstraintReason, ...]
    source_ids: tuple[str, ...]
    source_references: tuple[EvidenceReference, ...]

    def to_trace_dict(self) -> dict[str, object]:
        return _to_primitive(self)


@dataclass(frozen=True, slots=True)
class CaseCandidateTable:
    """Complete, deterministically ordered candidate table for one marketing request."""

    case_id: str
    campaign_id: str
    as_of: date
    as_of_raw: str
    objective: Objective
    budget_usd: Decimal
    secondary_metric: str
    secondary_operator: SecondaryOperator
    secondary_limit_pct: Decimal
    candidates: tuple[FundingCandidate, ...]
    directive_spec: RequestDirectiveSpec
    scope_summaries: tuple[ScopeConstraintSummary, ...]
    client_comparisons: tuple[AnalyzedComparison, ...]
    peer_benchmarks: tuple[PeerBenchmarkAssessment, ...]
    applied_value_overrides: Mapping[str, MetricValueOverride]
    zero_supported_candidates_reason: str | None

    @property
    def supported_candidates(self) -> tuple[FundingCandidate, ...]:
        """Candidates cleared for objective scoring (HRO 3.2) and funding (HRO 3.3)."""
        return tuple(item for item in self.candidates if item.can_fund)

    @property
    def unsupported_candidates(self) -> tuple[FundingCandidate, ...]:
        """Structurally eligible candidates held out for missing/pending evidence."""
        return tuple(item for item in self.candidates if item.disposition == "unsupported")

    @property
    def ineligible_candidates(self) -> tuple[FundingCandidate, ...]:
        """Candidates disqualified by hard structural, limit, or conflict rules."""
        return tuple(item for item in self.candidates if item.disposition == "ineligible")

    @property
    def comparable_peer_benchmarks(self) -> tuple[PeerBenchmarkAssessment, ...]:
        """Non-fundable peer benchmarks passing comparability gates (reference only)."""
        return tuple(item for item in self.peer_benchmarks if item.comparable_as_benchmark)

    def for_pair(self, scope_id: str, ad_variant_id: str) -> FundingCandidate | None:
        """Look up one candidate by ``(scope_id, ad_variant_id)``."""
        for candidate in self.candidates:
            if candidate.scope_id == scope_id and candidate.ad_variant_id == ad_variant_id:
                return candidate
        return None

    def for_scope(self, scope_id: str) -> tuple[FundingCandidate, ...]:
        """Return all candidates attached to one scope in table order."""
        return tuple(candidate for candidate in self.candidates if candidate.scope_id == scope_id)

    def to_trace_dict(self) -> dict[str, object]:
        return _to_primitive(self)

    def to_trace_json(self) -> str:
        return json.dumps(self.to_trace_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


# ---------------------------------------------------------------------------
# Internal helpers for temporal ties, dual safety, pooling, and consistency
# ---------------------------------------------------------------------------


def _latest_secondary_for_delivery(
    delivery_evidence: DeliveryEvidence,
    *,
    metric_name: str,
    as_of: date,
) -> tuple[SecondaryReport | None, bool, tuple[SecondaryReport, ...]]:
    """Select the latest cutoff-safe ``SecondaryReport`` with fail-closed tie checks.

    Follows the same tie discipline as HRO 1.3 (``repository.py``) and HRO 2.1
    (``metrics.py``):
    - Identical duplicate snapshots on the latest ``reported_on`` choose the
      lowest ``report_id`` stably.
    - Conflicting snapshots on the same latest ``reported_on`` (differing on
      ``numerator``, ``denominator``, ``window_days``, or ``settles_on``) fail
      closed with ``is_conflicted=True`` and return all tied reports.
    """
    matching = [
        report
        for report in delivery_evidence.secondary_reports
        if report.metric == metric_name and report.reported_on <= as_of
    ]
    if not matching:
        return None, False, ()
    latest_date = max(report.reported_on for report in matching)
    tied = tuple(
        sorted(
            (report for report in matching if report.reported_on == latest_date),
            key=lambda item: item.report_id,
        )
    )
    distinct_values = {
        (report.numerator, report.denominator, report.window_days, report.settles_on)
        for report in tied
    }
    if len(distinct_values) > 1:
        return None, True, tied
    return tied[0], False, tied


def _check_dual_safety_live_mode(
    *,
    deliveries: Sequence[DeliveryEvidence],
    ref_index: _ReferenceIndex,
    as_of: date,
    spec: RequestDirectiveSpec,
) -> tuple[list[ConstraintReason], list[ConstraintReason], list[str], list[EvidenceReference]]:
    """Enforce separate zero live-mode misroute check across every candidate delivery.

    Validates numeric bounds consistently with HRO 2.1 ``calculate_rate``:
    - Malformed numeric values (``denominator <= 0`` when settled, ``denominator < 0``
      even when pending, ``numerator < 0``, or ``numerator > denominator``) fail
      closed as hard ``conflict`` rejections (``dual_safety_live_mode_audit_invalid``).
    - Pending/unsettled or missing numerator/denominator reports hold out as
      ``dual_safety_live_mode_audit_unconfirmed``.
    - Settled valid reports with ``numerator > 0`` fail closed as
      ``dual_safety_live_mode_misroute_failed``; ``numerator == 0`` passes.
    """
    hard_rejections: list[ConstraintReason] = []
    holdouts: list[ConstraintReason] = []
    extra_sources: list[str] = []
    extra_refs: list[EvidenceReference] = []

    if not spec.capacity.require_dual_safety_checks_pass:
        return hard_rejections, holdouts, extra_sources, extra_refs

    req_refs = ref_index.request_refs(spec.case_id)
    if not deliveries:
        holdouts.append(
            ConstraintReason(
                code="dual_safety_live_mode_audit_unconfirmed",
                category="evidence_support",
                detail="Dual safety check requires a settled live-mode routing audit, but no delivery exists.",
                source_ids=(spec.source_id,),
                source_references=req_refs,
            )
        )
        return hard_rejections, holdouts, extra_sources, extra_refs

    for de in sorted(deliveries, key=lambda item: item.delivery.delivery_id):
        delivery_id = de.delivery.delivery_id
        report, is_conflicted, tied_reports = _latest_secondary_for_delivery(
            de,
            metric_name="live_mode_misrouting_rate",
            as_of=as_of,
        )
        if is_conflicted:
            tied_ids = tuple(r.report_id for r in tied_reports)
            tied_refs = _dedupe_refs(
                [*(ref for r in tied_reports for ref in ref_index.secondary_refs(r.report_id)), *req_refs]
            )
            extra_sources.extend((delivery_id, *tied_ids, spec.source_id))
            extra_refs.extend(tied_refs)
            hard_rejections.append(
                ConstraintReason(
                    code="dual_safety_conflicting_live_mode_audit",
                    category="conflict",
                    detail=(
                        f"Conflicting same-date live_mode_misrouting_rate audits on {delivery_id} "
                        f"({', '.join(f'{r.report_id}:{r.numerator}/{r.denominator}' for r in tied_reports)}); "
                        "failing closed rather than selecting a passing tie."
                    ),
                    source_ids=_dedupe_str((delivery_id, *tied_ids, spec.source_id)),
                    source_references=tied_refs,
                )
            )
            continue

        if report is None:
            holdouts.append(
                ConstraintReason(
                    code="dual_safety_live_mode_audit_unconfirmed",
                    category="evidence_support",
                    detail=(
                        f"Dual safety check requires a settled live_mode_misrouting_rate audit on "
                        f"{delivery_id} by cutoff, but none is available."
                    ),
                    source_ids=_dedupe_str((delivery_id, spec.source_id)),
                    source_references=req_refs,
                )
            )
            continue

        sec_refs = ref_index.secondary_refs(report.report_id)
        combined_refs = _dedupe_refs((*sec_refs, *req_refs))
        combined_sources = _dedupe_str((delivery_id, report.report_id, spec.source_id))
        extra_sources.extend(combined_sources)
        extra_refs.extend(combined_refs)

        num = report.numerator
        den = report.denominator
        is_pending = report.settles_on is not None

        # 1. Malformed numeric bounds fail closed (consistent with HRO 2.1 calculate_rate)
        if den is not None and den < 0:
            hard_rejections.append(
                ConstraintReason(
                    code="dual_safety_live_mode_audit_invalid",
                    category="conflict",
                    detail=(
                        f"Separate live_mode_misrouting_rate audit {report.report_id} on {delivery_id} "
                        f"has negative denominator ({den})."
                    ),
                    source_ids=combined_sources,
                    source_references=combined_refs,
                )
            )
        elif num is not None and num < 0:
            hard_rejections.append(
                ConstraintReason(
                    code="dual_safety_live_mode_audit_invalid",
                    category="conflict",
                    detail=(
                        f"Separate live_mode_misrouting_rate audit {report.report_id} on {delivery_id} "
                        f"has negative numerator ({num})."
                    ),
                    source_ids=combined_sources,
                    source_references=combined_refs,
                )
            )
        elif den == 0:
            hard_rejections.append(
                ConstraintReason(
                    code="dual_safety_live_mode_audit_invalid",
                    category="conflict",
                    detail=(
                        f"Separate live_mode_misrouting_rate audit {report.report_id} on {delivery_id} "
                        "has zero denominator."
                    ),
                    source_ids=combined_sources,
                    source_references=combined_refs,
                )
            )
        elif num is not None and den is not None and den > 0 and num > den:
            hard_rejections.append(
                ConstraintReason(
                    code="dual_safety_live_mode_audit_invalid",
                    category="conflict",
                    detail=(
                        f"Separate live_mode_misrouting_rate audit {report.report_id} on {delivery_id} "
                        f"has numerator ({num}) exceeding denominator ({den})."
                    ),
                    source_ids=combined_sources,
                    source_references=combined_refs,
                )
            )
        # 2. Pending or missing count -> holdout (unsupported)
        elif is_pending or num is None or den is None:
            holdouts.append(
                ConstraintReason(
                    code="dual_safety_live_mode_audit_unconfirmed",
                    category="evidence_support",
                    detail=(
                        f"Separate live_mode_misrouting_rate audit {report.report_id} on {delivery_id} "
                        f"is not settled (numerator={num}, denominator={den}, "
                        f"settles_on={report.settles_on_raw})."
                    ),
                    source_ids=combined_sources,
                    source_references=combined_refs,
                )
            )
        # 3. Valid settled audit: must record zero misroutes
        elif num > 0:
            hard_rejections.append(
                ConstraintReason(
                    code="dual_safety_live_mode_misroute_failed",
                    category="request_term",
                    detail=(
                        f"Separate live_mode_misrouting_rate audit {report.report_id} on {delivery_id} "
                        f"recorded {num}/{den} misroutes; request requires zero live-mode misroutes."
                    ),
                    source_ids=combined_sources,
                    source_references=combined_refs,
                )
            )
    return hard_rejections, holdouts, extra_sources, extra_refs


def _collect_candidate_comparisons(
    *,
    scope_id: str,
    ad_variant_id: str,
    delivery_ids: tuple[str, ...],
    client_comparisons: Sequence[AnalyzedComparison],
) -> tuple[
    tuple[CandidateComparisonLink, ...],
    tuple[str, ...],
    ArmAnalysis | None,
]:
    """Attach relevant client A/B comparisons without Cartesian joins or invalid pooling."""
    delivery_set = frozenset(delivery_ids)
    matched_entries: list[tuple[AnalyzedComparison, ArmAnalysis, bool, bool]] = []
    excluded_ids: list[str] = []
    matching_pooled_arms: list[tuple[str, str, ArmAnalysis]] = []

    for comp in client_comparisons:
        for arm in comp.arms:
            if arm.provenance != "client":
                raise CandidateProvenanceError(
                    f"comparison {comp.comparison_id!r} arm {arm.arm_id!r} has non-client provenance {arm.provenance!r}"
                )
            arm_delivery_set = frozenset(arm.delivery_ids)
            overlaps_delivery = bool(delivery_set and (delivery_set & arm_delivery_set))
            # Match only actual (scope_id, ad_variant_id) pairs present in arm deliveries
            # (never Cartesian product of arm.scope_ids x arm.ad_variant_ids).
            arm_actual_pairs = {
                (dm.scope_id, dm.ad_variant_id) for dm in arm.delivery_metrics
            }
            matches_actual_pair = (scope_id, ad_variant_id) in arm_actual_pairs
            if not (overlaps_delivery or matches_actual_pair):
                continue

            is_invalid = (
                comp.attribution_scope == "invalid_design"
                or arm.pooling_status == "unpoolable"
            )
            covers_all_pair_deliveries = (
                not is_invalid
                and arm.pooling_status == "pooled"
                and arm.pooled_metrics is not None
                and arm.scope_ids == (scope_id,)
                and arm.ad_variant_ids == (ad_variant_id,)
                and arm_delivery_set == delivery_set
                and len(delivery_set) > 1
            )
            if is_invalid:
                excluded_ids.append(comp.comparison_id)
            if covers_all_pair_deliveries:
                matching_pooled_arms.append((comp.comparison_id, arm.arm_id, arm))
            matched_entries.append((comp, arm, is_invalid, covers_all_pair_deliveries))

    selected_pooled_arm: ArmAnalysis | None = None
    selected_pooled_key: tuple[str, str] | None = None
    if matching_pooled_arms:
        matching_pooled_arms.sort(key=lambda item: (item[0], item[1]))
        selected_pooled_key = (matching_pooled_arms[0][0], matching_pooled_arms[0][1])
        selected_pooled_arm = matching_pooled_arms[0][2]

    links: list[CandidateComparisonLink] = []
    for comp, arm, is_invalid, _ in matched_entries:
        used_for_pool = (
            selected_pooled_key is not None
            and (comp.comparison_id, arm.arm_id) == selected_pooled_key
        )
        links.append(
            CandidateComparisonLink(
                comparison_id=comp.comparison_id,
                arm_id=arm.arm_id,
                attribution_scope=comp.attribution_scope,
                pooling_status=arm.pooling_status,
                can_attribute_single_element=comp.can_attribute_single_element,
                is_leading_compliant_arm=(comp.leading_compliant_arm_id == arm.arm_id),
                used_for_pooled_metrics=used_for_pool,
                excluded_as_invalid=is_invalid,
                design_issues=comp.design_issues,
                finding=comp.finding,
                source_ids=arm.source_ids,
                source_references=arm.source_references,
            )
        )

    return tuple(links), _dedupe_str(excluded_ids), selected_pooled_arm


def _compute_operational_headroom(
    *,
    budget_usd: Decimal,
    scope_max_spend_usd: Decimal | None,
    ad_limit_max_spend_usd: Decimal | None,
    remaining_capacity: int | None,
    indivisible_block_usd: Decimal | None,
    explicit_block_usd: Decimal | None = None,
    max_blocks_to_book: int | None = None,
) -> tuple[Decimal, tuple[str, ...]]:
    """Compute operational spend headroom and exact binding constraint labels."""
    if budget_usd <= 0:
        return Decimal("0"), ("budget_zero",)
    if remaining_capacity is not None and remaining_capacity <= 0:
        return Decimal("0"), ("remaining_capacity_zero",)

    cap_entries: list[tuple[str, Decimal]] = [("request_budget", budget_usd)]
    if scope_max_spend_usd is not None:
        cap_entries.append(("scope_max_spend", scope_max_spend_usd))
    if ad_limit_max_spend_usd is not None:
        cap_entries.append(("ad_limit_max_spend", ad_limit_max_spend_usd))

    ceiling = min(val for _, val in cap_entries)
    if ceiling <= 0:
        zero_labels = tuple(name for name, val in cap_entries if val <= 0)
        return Decimal("0"), zero_labels or ("cap_zero",)

    effective_block = indivisible_block_usd if indivisible_block_usd is not None else explicit_block_usd
    if effective_block is not None:
        if ceiling < effective_block:
            label = "indivisible_block" if indivisible_block_usd is not None else "explicit_block"
            return Decimal("0"), (label,)
        if indivisible_block_usd is not None:
            return indivisible_block_usd, ("indivisible_block",)
        if max_blocks_to_book == 1 and effective_block <= ceiling:
            binding = [name for name, val in cap_entries if val == effective_block]
            binding.append("explicit_block")
            return effective_block, _dedupe_str(binding)

    binding = [name for name, val in cap_entries if val == ceiling]
    return ceiling, _dedupe_str(binding)


def _validate_precomputed_metrics(
    *,
    graph: EvidenceGraph,
    case_metrics: CaseMetrics,
    merged_overrides: Mapping[str, MetricValueOverride],
) -> tuple[bool, Mapping[str, MetricValueOverride]]:
    """Validate whether precomputed ``case_metrics`` applied ``merged_overrides``.

    Returns ``(needs_recompute, verified_applied_overrides)``.
    - If ``as_of``, ``campaign_id``, or ``objective`` disagrees with ``graph.request``,
      raises ``CandidateProvenanceError``.
    - If a required ``net_value`` override was omitted (``outcome_value_usd is None``
      in the metric calculation), returns ``(True, {})`` so ``derive()`` safely
      recomputes authoritative metrics.
    - If a precomputed metric used a *different* non-null ``outcome_value_usd`` or
      ``effective_incentive_cost_usd`` than ``merged_overrides``, raises
      ``CandidateDerivationError`` (fails closed on numeric contradiction).
    """
    request = graph.request
    if (
        case_metrics.campaign_id != request.campaign_id
        or case_metrics.as_of != request.as_of
        or case_metrics.objective != request.objective
    ):
        raise CandidateProvenanceError(
            f"precomputed case_metrics metadata ({case_metrics.campaign_id!r}, "
            f"{case_metrics.as_of.isoformat()}, {case_metrics.objective!r}) does not match "
            f"request ({request.campaign_id!r}, {request.as_of.isoformat()}, {request.objective!r})"
        )

    if not merged_overrides or request.objective != "net_value":
        return False, MappingProxyType(dict(merged_overrides))

    by_delivery = {dm.delivery_id: dm for dm in case_metrics.client_metrics}
    verified: dict[str, MetricValueOverride] = {}
    for del_id, ov in merged_overrides.items():
        dm = by_delivery.get(del_id)
        if dm is None:
            continue
        inputs = dm.primary.calculation.inputs
        actual_val = inputs.get("outcome_value_usd")
        actual_eff_inc = inputs.get("effective_incentive_cost_usd")
        expected_val = str(ov.outcome_value_usd)
        expected_inc_dec = (
            ov.incentive_cost_usd
            if ov.incentive_cost_usd is not None
            else (request.incentive_cost_usd or Decimal("0"))
        )
        expected_eff_inc = str(expected_inc_dec)

        if actual_val == expected_val and actual_eff_inc == expected_eff_inc:
            verified[del_id] = ov
        elif actual_val is None:
            return True, {}
        else:
            raise CandidateDerivationError(
                f"precomputed case_metrics for delivery_id={del_id!r} used "
                f"(outcome_value_usd={actual_val!r}, effective_incentive={actual_eff_inc!r}) "
                f"which conflicts with authoritative override "
                f"({expected_val!r}, {expected_eff_inc!r})"
            )
    return False, MappingProxyType(verified)


def _expected_metric_rejection_codes(
    dms: Sequence[DeliveryMetrics],
    *,
    min_confirmed_outcomes: int | None,
) -> set[str]:
    """Return the exact metric-derived rejection codes HRO 2.2 emits for ``dms``."""
    codes: set[str] = set()
    if not dms:
        codes.add("no_historical_delivery_evidence")
        return codes

    for dm in dms:
        if dm.secondary.status == "confirmed" and dm.secondary.meets_limit is False:
            codes.add("secondary_limit_failed")
        elif dm.secondary.status == "pending":
            codes.add("secondary_metric_pending")
        elif dm.secondary.status != "confirmed" or dm.secondary.meets_limit is None:
            codes.add("secondary_metric_unavailable")

        if dm.primary.status == "pending":
            codes.add("primary_metric_pending")
        elif dm.primary.status != "confirmed":
            codes.add(f"primary_metric_{dm.primary.status}")

        if min_confirmed_outcomes is not None:
            if (
                dm.qualifying_outcomes_status != "confirmed"
                or dm.qualifying_outcomes is None
                or dm.qualifying_outcomes < min_confirmed_outcomes
            ):
                codes.add("insufficient_confirmed_outcomes")
    return codes


def _precomputed_eligibility_needs_recompute(
    *,
    graph: EvidenceGraph,
    eligibility: CaseEligibility,
    scopes_by_id: Mapping[str, CaseScope],
    metrics_by_pair: Mapping[tuple[str, str], Sequence[DeliveryMetrics]],
    req_constraints: RequestConstraints,
    include_undelivered_campaign_ads: bool,
) -> bool:
    """Return True if precomputed ``case_eligibility`` is stale vs metrics, constraints, or ad coverage."""
    request = graph.request
    if (
        eligibility.campaign_id != request.campaign_id
        or eligibility.as_of != request.as_of
        or eligibility.budget_usd != request.budget_usd
    ):
        raise CandidateProvenanceError(
            f"precomputed case_eligibility metadata ({eligibility.campaign_id!r}, "
            f"{eligibility.as_of.isoformat()}, {eligibility.budget_usd}) does not match "
            f"request ({request.campaign_id!r}, {request.as_of.isoformat()}, {request.budget_usd})"
        )

    # 1. Verify exact (scope_id, ad_id) pair coverage (catches include_undelivered_campaign_ads mismatch)
    all_client_ad_ids = {ad.ad_id for ad in graph.client.ads}
    expected_pairs: set[tuple[str, str]] = set()
    for scope_ev in graph.client.scopes:
        ad_ids = {de.delivery.ad_id for de in scope_ev.deliveries} | {
            limit.ad_id for limit in scope_ev.ad_limits
        }
        if include_undelivered_campaign_ads:
            ad_ids |= all_client_ad_ids
        for ad_id in ad_ids:
            expected_pairs.add((scope_ev.scope.scope_id, ad_id))

    actual_pairs = {(cand.scope_id, cand.ad_variant_id) for cand in eligibility.candidates}
    if actual_pairs != expected_pairs:
        return True

    excluded_norm = (
        frozenset(r.strip().lower() for r in req_constraints.excluded_regions if r.strip())
        if req_constraints.excluded_regions
        else None
    )
    min_outcomes = req_constraints.min_confirmed_outcomes
    req_indiv = req_constraints.require_indivisible_block

    for cand in eligibility.candidates:
        rej_codes = {r.code for r in cand.rejection_reasons}
        scope = scopes_by_id.get(cand.scope_id)

        # 2. Verify metric-derived rejection/holdout codes match the active CaseMetrics
        #    (catches overridden case_metrics paired with stale un-overridden case_eligibility!)
        dms = metrics_by_pair.get((cand.scope_id, cand.ad_variant_id), ())
        expected_metric_codes = _expected_metric_rejection_codes(
            dms,
            min_confirmed_outcomes=min_outcomes,
        )
        actual_metric_codes = rej_codes & _METRIC_DERIVED_REJECTION_CODES
        if actual_metric_codes != expected_metric_codes:
            return True

        # 3. Verify HRO 2.4 RequestConstraints were enforced
        if excluded_norm is not None and scope is not None and scope.region is not None:
            if scope.region.strip().lower() in excluded_norm and "scope_region_excluded" not in rej_codes:
                return True

        if req_indiv and cand.indivisible_block_usd is None:
            if "missing_signed_indivisible_block" not in rej_codes:
                return True

    return False


def _precomputed_comparisons_need_recompute(
    *,
    graph: EvidenceGraph,
    comparisons: CaseComparisons,
    metrics: CaseMetrics,
    want_peer: bool,
) -> bool:
    """Return True if precomputed ``case_comparisons`` is stale vs active ``metrics`` or peer setting."""
    request = graph.request
    if comparisons.campaign_id != request.campaign_id or comparisons.as_of != request.as_of:
        raise CandidateProvenanceError(
            f"precomputed case_comparisons metadata ({comparisons.campaign_id!r}, "
            f"{comparisons.as_of.isoformat()}) does not match request "
            f"({request.campaign_id!r}, {request.as_of.isoformat()})"
        )
    if want_peer and comparisons.peer_benchmarks is None:
        return True
    by_del = {dm.delivery_id: dm for dm in metrics.client_metrics}
    for comp in comparisons.client_comparisons:
        for arm in comp.arms:
            for arm_dm in arm.delivery_metrics:
                cur_dm = by_del.get(arm_dm.delivery_id)
                if cur_dm is None or arm_dm.primary != cur_dm.primary or arm_dm.secondary != cur_dm.secondary:
                    return True
    return False


def _candidate_matches_wc_cues(
    *,
    wc: WorstCasePendingCohortDirective,
    scope: CaseScope,
    elig: CandidateEligibility,
) -> bool:
    """Return True if candidate matches any explicit language/ad cues on ``wc``."""
    if wc.target_ad_id is not None and elig.ad_variant_id != wc.target_ad_id:
        return False
    if wc.target_language_code is not None:
        cand_lang = elig.copy_language or normalize_language_code(scope.language)
        if cand_lang is None or cand_lang != wc.target_language_code:
            return False
    return True


def _build_zero_supported_reason(
    candidates: Sequence[FundingCandidate],
    *,
    budget_usd: Decimal,
) -> str | None:
    if any(item.can_fund for item in candidates):
        return None
    if budget_usd <= 0:
        return "Remaining request budget is $0; no rollout funding is feasible."
    if not candidates:
        return "No client campaign scope/ad candidates exist for this request."
    ineligible_count = sum(1 for item in candidates if item.disposition == "ineligible")
    unsupported_count = sum(1 for item in candidates if item.disposition == "unsupported")
    codes = _dedupe_str(
        [
            *(r.code for item in candidates for r in item.rejection_reasons),
            *(r.code for item in candidates for r in item.holdout_reasons),
        ]
    )
    return (
        f"No supported funding candidates remain ({ineligible_count} ineligible, "
        f"{unsupported_count} unsupported; reasons: {', '.join(codes) or 'none'})."
    )


@dataclass(slots=True)
class _StagedCandidate:
    """Intermediate pre-worst-case candidate state ensuring zero-drift ambiguity checks."""

    scope: CaseScope
    elig: CandidateEligibility
    pair_metrics: tuple[DeliveryMetrics, ...]
    comp_links: tuple[CandidateComparisonLink, ...]
    excluded_comp_ids: tuple[str, ...]
    pooled_metrics: PooledMetricsResult | None
    aggregation_mode: EvidenceAggregationMode
    spend_usd: Decimal | None
    qualifying_outcomes: int | None
    qualifying_outcomes_status: MetricStatus
    primary_metric: MetricResult | None
    secondary_metric: SecondaryMetricResult | None
    outcomes_per_100: MetricResult | None
    net_value_per_dollar: MetricResult | None
    effective_indivisible_block: Decimal | None
    effective_min_spend: Decimal
    operational_max: Decimal
    binding_constraints: tuple[str, ...]
    candidate_override: MetricValueOverride | None
    in_shared_cap: bool
    hard_rejections: list[ConstraintReason]
    holdouts: list[ConstraintReason]
    warnings: list[ConstraintReason]
    uncertainty_flags: list[str]
    source_ids: list[str]
    source_refs: list[EvidenceReference]


# ---------------------------------------------------------------------------
# Candidate deriver
# ---------------------------------------------------------------------------


class CandidateDeriver:
    """Derive a deterministic, evidence-grounded ``CaseCandidateTable`` for one case."""

    def derive(
        self,
        graph: EvidenceGraph,
        *,
        directive_spec: RequestDirectiveSpec | None = None,
        case_metrics: CaseMetrics | None = None,
        case_eligibility: CaseEligibility | None = None,
        case_comparisons: CaseComparisons | None = None,
        include_peer_benchmarks: bool = True,
        include_undelivered_campaign_ads: bool = False,
    ) -> CaseCandidateTable:
        """Synthesize all Epic 2 intelligence into supported, unsupported, and ineligible candidates."""
        request = graph.request
        ref_index = _ReferenceIndex(graph.references)

        # 1. Request directives (HRO 2.4)
        spec = directive_spec if directive_spec is not None else parse_request_directives(request)
        if spec.case_id != request.case_id:
            raise CandidateProvenanceError(
                f"directive_spec.case_id={spec.case_id!r} does not match request.case_id={request.case_id!r}"
            )
        req_constraints = spec.to_request_constraints()
        _, conflicted_contrib_ads, _ = _resolve_active_contribution_terms(
            spec.contribution_terms.ad_terms,
            source_id=spec.source_id,
        )

        # 2. Client-only value overrides merged cleanly from HRO 2.2 ad_limits + HRO 2.4 question terms
        ad_limit_overrides = extract_finance_value_overrides(graph)
        question_overrides = build_question_value_overrides(spec, graph)
        merged_overrides = merge_value_overrides(
            ad_limit_overrides=ad_limit_overrides,
            question_overrides=question_overrides,
        )

        # 3. Cutoff-safe metrics (HRO 2.1), validating precomputed inputs against merged_overrides
        want_peer = include_peer_benchmarks and graph.peer is not None
        metrics_recomputed = False
        if case_metrics is not None:
            if case_metrics.case_id != request.case_id:
                raise CandidateProvenanceError(
                    f"case_metrics.case_id={case_metrics.case_id!r} does not match request.case_id={request.case_id!r}"
                )
            needs_recompute, verified_overrides = _validate_precomputed_metrics(
                graph=graph,
                case_metrics=case_metrics,
                merged_overrides=merged_overrides,
            )
            if needs_recompute:
                metrics = calculate_case_metrics(
                    graph,
                    include_peer=want_peer,
                    value_overrides=merged_overrides or None,
                )
                applied_overrides: Mapping[str, MetricValueOverride] = merged_overrides
                metrics_recomputed = True
            else:
                metrics = case_metrics
                applied_overrides = verified_overrides
        else:
            metrics = calculate_case_metrics(
                graph,
                include_peer=want_peer,
                value_overrides=merged_overrides or None,
            )
            applied_overrides = merged_overrides

        # Index client scopes, deliveries, and delivery metrics
        scopes_by_id: dict[str, CaseScope] = {}
        deliveries_by_pair: dict[tuple[str, str], list[DeliveryEvidence]] = {}
        for scope_ev in graph.client.scopes:
            if scope_ev.scope.provenance != "client":
                raise CandidateProvenanceError(
                    f"scope_id={scope_ev.scope.scope_id!r} has non-client provenance inside client branch"
                )
            scopes_by_id[scope_ev.scope.scope_id] = scope_ev.scope
            for de in scope_ev.deliveries:
                if de.delivery.provenance != "client":
                    raise CandidateProvenanceError(
                        f"delivery_id={de.delivery.delivery_id!r} has non-client provenance inside client branch"
                    )
                deliveries_by_pair.setdefault(
                    (scope_ev.scope.scope_id, de.delivery.ad_id), []
                ).append(de)

        metrics_by_pair: dict[tuple[str, str], list[DeliveryMetrics]] = {}
        for dm in metrics.client_metrics:
            if dm.provenance != "client":
                raise CandidateProvenanceError(
                    f"delivery_id={dm.delivery_id!r} metric has non-client provenance inside client_metrics"
                )
            metrics_by_pair.setdefault((dm.scope_id, dm.ad_variant_id), []).append(dm)

        # 4. Eligibility & operational constraints (HRO 2.2) validated against active metrics & HRO 2.4 constraints
        if case_eligibility is not None and not metrics_recomputed:
            if case_eligibility.case_id != request.case_id:
                raise CandidateProvenanceError(
                    f"case_eligibility.case_id={case_eligibility.case_id!r} does not match request.case_id={request.case_id!r}"
                )
            if _precomputed_eligibility_needs_recompute(
                graph=graph,
                eligibility=case_eligibility,
                scopes_by_id=scopes_by_id,
                metrics_by_pair=metrics_by_pair,
                req_constraints=req_constraints,
                include_undelivered_campaign_ads=include_undelivered_campaign_ads,
            ):
                eligibility = evaluate_case_eligibility(
                    graph,
                    case_metrics=metrics,
                    request_constraints=req_constraints,
                    include_undelivered_campaign_ads=include_undelivered_campaign_ads,
                )
            else:
                eligibility = case_eligibility
        else:
            eligibility = evaluate_case_eligibility(
                graph,
                case_metrics=metrics,
                request_constraints=req_constraints,
                include_undelivered_campaign_ads=include_undelivered_campaign_ads,
            )

        # 5. Completed A/B comparisons & non-fundable peer benchmarks (HRO 2.3)
        if case_comparisons is not None and not metrics_recomputed:
            if case_comparisons.case_id != request.case_id:
                raise CandidateProvenanceError(
                    f"case_comparisons.case_id={case_comparisons.case_id!r} does not match request.case_id={request.case_id!r}"
                )
            if _precomputed_comparisons_need_recompute(
                graph=graph,
                comparisons=case_comparisons,
                metrics=metrics,
                want_peer=want_peer,
            ):
                comparisons = analyze_case_comparisons(
                    graph,
                    case_metrics=metrics,
                    include_peer=want_peer,
                )
            else:
                comparisons = case_comparisons
        else:
            comparisons = analyze_case_comparisons(
                graph,
                case_metrics=metrics,
                include_peer=want_peer,
            )

        # 6a. Stage all candidates (pooled reconciliation, dual safety, explicit blocks, directive conflicts)
        staged_list: list[_StagedCandidate] = []
        for elig_cand in eligibility.candidates:
            if elig_cand.provenance != "client":
                raise CandidateProvenanceError(
                    f"eligibility candidate ({elig_cand.scope_id!r}, {elig_cand.ad_variant_id!r}) "
                    f"has non-client provenance {elig_cand.provenance!r}"
                )
            scope = scopes_by_id.get(elig_cand.scope_id)
            if scope is None:
                raise CandidateProvenanceError(
                    f"eligibility candidate references unknown client scope_id={elig_cand.scope_id!r}"
                )
            pair_key = (elig_cand.scope_id, elig_cand.ad_variant_id)
            pair_deliveries = tuple(deliveries_by_pair.get(pair_key, ()))
            pair_metrics = tuple(
                sorted(metrics_by_pair.get(pair_key, ()), key=lambda item: item.delivery_id)
            )
            comp_links, excluded_comp_ids, pooled_arm = _collect_candidate_comparisons(
                scope_id=elig_cand.scope_id,
                ad_variant_id=elig_cand.ad_variant_id,
                delivery_ids=elig_cand.delivery_ids,
                client_comparisons=comparisons.client_comparisons,
            )
            staged_list.append(
                self._stage_one_candidate(
                    graph=graph,
                    ref_index=ref_index,
                    scope=scope,
                    elig=elig_cand,
                    pair_deliveries=pair_deliveries,
                    pair_metrics=pair_metrics,
                    spec=spec,
                    comp_links=comp_links,
                    excluded_comp_ids=excluded_comp_ids,
                    pooled_arm=pooled_arm,
                    applied_overrides=applied_overrides,
                    conflicted_contrib_ads=conflicted_contrib_ads,
                )
            )

        # 6b. Evaluate worst-case pending cohort ambiguity across ONLY candidates that pass all hard
        #     checks (including dual-safety, explicit-block headroom, and pooled-arm reconciliation).
        wc = spec.capacity.worst_case_pending_cohort
        wc_matching_pairs: set[tuple[str, str]] = set()
        if (
            wc is not None
            and request.secondary_operator == "<="
            and request.secondary_limit_pct == wc.limit_pct
        ):
            for st in staged_list:
                if st.hard_rejections or st.operational_max <= 0:
                    continue
                if (
                    st.secondary_metric is not None
                    and st.secondary_metric.status == "pending"
                    and st.secondary_metric.denominator == wc.cohort_size
                    and _candidate_matches_wc_cues(wc=wc, scope=st.scope, elig=st.elig)
                ):
                    wc_matching_pairs.add((st.elig.scope_id, st.elig.ad_variant_id))
        wc_target_ambiguous = len(wc_matching_pairs) > 1

        # 6c. Finalize FundingCandidate objects
        derived: list[FundingCandidate] = [
            self._finalize_one_candidate(
                staged=st,
                graph=graph,
                ref_index=ref_index,
                spec=spec,
                wc_target_ambiguous=wc_target_ambiguous,
            )
            for st in staged_list
        ]

        # Deterministic structural ordering (objective scoring belongs to HRO 3.2)
        ordered_candidates = tuple(
            sorted(
                derived,
                key=lambda item: (
                    _DISPOSITION_ORDER[item.disposition],
                    item.scope_id,
                    item.ad_variant_id,
                ),
            )
        )

        # Peer benchmarks are strictly isolated and non-fundable
        peer_benchmarks: tuple[PeerBenchmarkAssessment, ...] = ()
        if include_peer_benchmarks and comparisons.peer_benchmarks is not None:
            for pb in comparisons.peer_benchmarks:
                if pb.provenance != "peer" or pb.can_drive_funding_decision is not False:
                    raise CandidateProvenanceError(
                        f"peer benchmark {pb.delivery_id!r} violated non-fundable peer invariant"
                    )
            peer_benchmarks = tuple(
                sorted(comparisons.peer_benchmarks, key=lambda item: item.delivery_id)
            )

        zero_reason = _build_zero_supported_reason(
            ordered_candidates,
            budget_usd=request.budget_usd,
        )

        return CaseCandidateTable(
            case_id=request.case_id,
            campaign_id=request.campaign_id,
            as_of=request.as_of,
            as_of_raw=request.as_of.isoformat(),
            objective=request.objective,
            budget_usd=request.budget_usd,
            secondary_metric=request.secondary_metric,
            secondary_operator=request.secondary_operator,
            secondary_limit_pct=request.secondary_limit_pct,
            candidates=ordered_candidates,
            directive_spec=spec,
            scope_summaries=eligibility.scope_summaries,
            client_comparisons=comparisons.client_comparisons,
            peer_benchmarks=peer_benchmarks,
            applied_value_overrides=MappingProxyType(dict(applied_overrides)),
            zero_supported_candidates_reason=zero_reason,
        )

    def _stage_one_candidate(
        self,
        *,
        graph: EvidenceGraph,
        ref_index: _ReferenceIndex,
        scope: CaseScope,
        elig: CandidateEligibility,
        pair_deliveries: tuple[DeliveryEvidence, ...],
        pair_metrics: tuple[DeliveryMetrics, ...],
        spec: RequestDirectiveSpec,
        comp_links: tuple[CandidateComparisonLink, ...],
        excluded_comp_ids: tuple[str, ...],
        pooled_arm: ArmAnalysis | None,
        applied_overrides: Mapping[str, MetricValueOverride],
        conflicted_contrib_ads: set[str | None],
    ) -> _StagedCandidate:
        request = graph.request
        req_refs = ref_index.request_refs(request.case_id)

        # Partition HRO 2.2 reasons into hard rejections vs evidence-support holdouts
        hard_rejections: list[ConstraintReason] = []
        holdouts: list[ConstraintReason] = []
        warnings: list[ConstraintReason] = list(elig.warnings)
        uncertainty_flags: list[str] = []

        for reason in elig.rejection_reasons:
            if reason.category in _HARD_REJECTION_CATEGORIES:
                hard_rejections.append(reason)
            else:
                holdouts.append(reason)

        source_ids: list[str] = list(elig.source_ids)
        source_refs: list[EvidenceReference] = list(elig.source_references)

        # Determine canonical observed metrics and aggregation mode (no double counting!)
        pooled_metrics: PooledMetricsResult | None = None
        cleared_pre_pooled_secondary_fail = False
        spend_usd: Decimal | None = None
        qualifying_outcomes: int | None = None
        qualifying_outcomes_status: MetricStatus = "unavailable"
        primary_metric: MetricResult | None = None
        secondary_metric: SecondaryMetricResult | None = None
        outcomes_per_100: MetricResult | None = None
        net_value_per_dollar: MetricResult | None = None

        if len(pair_metrics) == 0:
            aggregation_mode: EvidenceAggregationMode = "none"
        elif len(pair_metrics) == 1:
            aggregation_mode = "single_delivery"
            dm = pair_metrics[0]
            spend_usd = dm.spend_usd
            qualifying_outcomes = dm.qualifying_outcomes
            qualifying_outcomes_status = dm.qualifying_outcomes_status
            primary_metric = dm.primary
            secondary_metric = dm.secondary
            outcomes_per_100 = dm.outcomes_per_100_usd
            net_value_per_dollar = dm.net_value_per_dollar
        elif pooled_arm is not None and pooled_arm.pooled_metrics is not None:
            aggregation_mode = "pooled_ab_arm"
            # Strip HRO 2.2's pre-pooling advisory warning once pooling succeeds
            warnings = [w for w in warnings if w.code != "multi_delivery_pair_unpooled"]
            pooled_metrics = pooled_arm.pooled_metrics
            spend_usd = pooled_metrics.spend_usd
            qualifying_outcomes = pooled_metrics.qualifying_outcomes
            qualifying_outcomes_status = pooled_metrics.qualifying_outcomes_status
            primary_metric = pooled_metrics.primary
            secondary_metric = pooled_metrics.secondary
            outcomes_per_100 = calculate_outcomes_per_spend(
                qualifying_outcomes=pooled_metrics.qualifying_outcomes,
                spend_usd=pooled_metrics.spend_usd,
                outcome_status=pooled_metrics.qualifying_outcomes_status,
                source_ids=pooled_arm.source_ids,
                source_references=pooled_arm.source_references,
                as_of_raw=request.as_of.isoformat(),
                diagnostics=pooled_metrics.diagnostics,
            )
            if request.objective == "net_value":
                net_value_per_dollar = calculate_net_value_per_dollar(
                    net_value_result=pooled_metrics.primary,
                    spend_usd=pooled_metrics.spend_usd,
                    source_ids=pooled_arm.source_ids,
                    source_references=pooled_arm.source_references,
                    as_of_raw=request.as_of.isoformat(),
                )
            source_ids.extend(pooled_arm.source_ids)
            source_refs.extend(pooled_arm.source_references)

            # Reconcile secondary limit & min_confirmed_outcomes on the EXACT pooled arm
            # rather than individual pre-pooled split flights.
            cleared_pre_pooled_secondary_fail = any(
                r.code == "secondary_limit_failed" for r in hard_rejections
            )
            hard_rejections = [r for r in hard_rejections if r.code != "secondary_limit_failed"]
            holdouts = [
                r
                for r in holdouts
                if r.code
                not in {
                    "secondary_metric_pending",
                    "secondary_metric_unavailable",
                    "primary_metric_pending",
                    "primary_metric_unavailable",
                    "primary_metric_partial_window",
                    "insufficient_confirmed_outcomes",
                }
            ]
            if secondary_metric.status == "confirmed":
                if secondary_metric.meets_limit is False:
                    hard_rejections.append(
                        ConstraintReason(
                            code="secondary_limit_failed",
                            category="request_term",
                            detail=(
                                f"Pooled arm {pooled_arm.arm_id} ({', '.join(pooled_arm.delivery_ids)}) "
                                f"{secondary_metric.name}={secondary_metric.value}% fails "
                                f"{request.secondary_operator} {request.secondary_limit_pct}%."
                            ),
                            source_ids=pooled_arm.source_ids,
                            source_references=pooled_arm.source_references,
                        )
                    )
            elif secondary_metric.status == "pending":
                holdouts.append(
                    ConstraintReason(
                        code="secondary_metric_pending",
                        category="evidence_support",
                        detail=f"Pooled arm {pooled_arm.arm_id} {secondary_metric.name} is pending.",
                        source_ids=pooled_arm.source_ids,
                        source_references=pooled_arm.source_references,
                    )
                )
            else:
                holdouts.append(
                    ConstraintReason(
                        code="secondary_metric_unavailable",
                        category="evidence_support",
                        detail=(
                            f"Pooled arm {pooled_arm.arm_id} {secondary_metric.name} is "
                            f"{secondary_metric.status}."
                        ),
                        source_ids=pooled_arm.source_ids,
                        source_references=pooled_arm.source_references,
                    )
                )

            if primary_metric.status == "pending":
                holdouts.append(
                    ConstraintReason(
                        code="primary_metric_pending",
                        category="evidence_support",
                        detail=f"Pooled arm {pooled_arm.arm_id} {primary_metric.name} is pending.",
                        source_ids=pooled_arm.source_ids,
                        source_references=pooled_arm.source_references,
                    )
                )
            elif primary_metric.status != "confirmed":
                holdouts.append(
                    ConstraintReason(
                        code=f"primary_metric_{primary_metric.status}",
                        category="evidence_support",
                        detail=(
                            f"Pooled arm {pooled_arm.arm_id} {primary_metric.name} has status "
                            f"{primary_metric.status!r}."
                        ),
                        source_ids=pooled_arm.source_ids,
                        source_references=pooled_arm.source_references,
                    )
                )

            min_req = spec.capacity.min_confirmed_outcomes
            if min_req is not None:
                if (
                    qualifying_outcomes_status != "confirmed"
                    or qualifying_outcomes is None
                    or qualifying_outcomes < min_req
                ):
                    holdouts.append(
                        ConstraintReason(
                            code="insufficient_confirmed_outcomes",
                            category="evidence_support",
                            detail=(
                                f"Pooled arm {pooled_arm.arm_id} has {qualifying_outcomes} "
                                f"({qualifying_outcomes_status}) outcomes, below minimum {min_req}."
                            ),
                            source_ids=_dedupe_str((*pooled_arm.source_ids, spec.source_id)),
                            source_references=_dedupe_refs((*pooled_arm.source_references, *req_refs)),
                        )
                    )
        else:
            # Multiple deliveries on the same (scope, ad) WITHOUT a compatible pooled arm:
            # preserve multi_delivery_pair_unpooled warning and hold out explicitly.
            aggregation_mode = "multiple_unpooled_deliveries"
            uncertainty_flags.append("multiple_unpooled_deliveries")
            holdouts.append(
                ConstraintReason(
                    code="multiple_unpooled_deliveries_ambiguous",
                    category="evidence_support",
                    detail=(
                        f"Pair ({elig.scope_id}, {elig.ad_variant_id}) has {len(pair_metrics)} "
                        f"deliveries ({', '.join(elig.delivery_ids)}) without a compatible pooled "
                        "A/B arm; cannot safely pool or aggregate without double-counting risk."
                    ),
                    source_ids=_dedupe_str(elig.delivery_ids),
                    source_references=elig.source_references,
                )
            )

        # Record advisory warning for excluded invalid/unpoolable comparisons with ab_test refs ONLY
        # (never attach foreign deliveries/reports from excluded invalid arms!).
        if excluded_comp_ids:
            uncertainty_flags.append("unpoolable_comparison_excluded")
            excluded_ab_refs = ref_index.ab_test_refs(excluded_comp_ids)
            warnings.append(
                ConstraintReason(
                    code="unpoolable_comparison_excluded",
                    category="advisory",
                    detail=(
                        f"Excluded invalid or unpoolable comparison(s) {', '.join(excluded_comp_ids)} "
                        f"from influencing ({elig.scope_id}, {elig.ad_variant_id})."
                    ),
                    source_ids=excluded_comp_ids,
                    source_references=excluded_ab_refs,
                )
            )

        # Fail closed on blocking request-directive conflicts from HRO 2.4
        in_shared_cap = elig.ad_variant_id in spec.booking_increment.shared_cap_ad_ids
        for conflict in spec.conflicts:
            if conflict.code in _CASE_WIDE_BLOCKING_CONFLICTS:
                hard_rejections.append(
                    ConstraintReason(
                        code=f"directive_conflict_{conflict.code}",
                        category="conflict",
                        detail=conflict.detail,
                        source_ids=(conflict.source_id,),
                        source_references=req_refs,
                    )
                )
            elif conflict.code == "conflicting_dated_shared_caps" and in_shared_cap:
                hard_rejections.append(
                    ConstraintReason(
                        code="directive_conflict_conflicting_dated_shared_caps",
                        category="conflict",
                        detail=conflict.detail,
                        source_ids=(conflict.source_id,),
                        source_references=req_refs,
                    )
                )
            elif conflict.code == "inconsistent_pending_cohort_counts" and (
                secondary_metric is not None and secondary_metric.status == "pending"
            ):
                hard_rejections.append(
                    ConstraintReason(
                        code="directive_conflict_inconsistent_pending_cohort_counts",
                        category="conflict",
                        detail=conflict.detail,
                        source_ids=(conflict.source_id,),
                        source_references=req_refs,
                    )
                )

        if request.objective == "net_value" and (
            elig.ad_variant_id in conflicted_contrib_ads or None in conflicted_contrib_ads
        ):
            ad_key = f"ad_id={elig.ad_variant_id!r}"
            unscoped_key = "ad_id=None"
            matching_detail = next(
                (
                    c.detail
                    for c in spec.conflicts
                    if c.code == "conflicting_ad_contribution_terms"
                    and (
                        (elig.ad_variant_id in conflicted_contrib_ads and ad_key in c.detail)
                        or (
                            elig.ad_variant_id not in conflicted_contrib_ads
                            and None in conflicted_contrib_ads
                            and unscoped_key in c.detail
                        )
                    )
                ),
                f"Conflicting active contribution terms for ad_id={elig.ad_variant_id!r}.",
            )
            hard_rejections.append(
                ConstraintReason(
                    code="directive_conflict_conflicting_ad_contribution_terms",
                    category="conflict",
                    detail=matching_detail,
                    source_ids=(spec.source_id,),
                    source_references=req_refs,
                )
            )

        # Check separate per-delivery dual-safety live-mode audit if required by HRO 2.4
        dual_hard, dual_hold, dual_sources, dual_refs = _check_dual_safety_live_mode(
            deliveries=pair_deliveries,
            ref_index=ref_index,
            as_of=request.as_of,
            spec=spec,
        )
        hard_rejections.extend(dual_hard)
        holdouts.extend(dual_hold)
        source_ids.extend(dual_sources)
        source_refs.extend(dual_refs)

        # Attach comparison link provenance ONLY for valid (non-excluded) comparisons!
        for link in comp_links:
            if link.excluded_as_invalid:
                continue
            source_ids.extend(link.source_ids)
            source_refs.extend(link.source_references)

        # Resolve applied MetricValueOverride for this candidate's deliveries (client-only)
        candidate_override: MetricValueOverride | None = None
        if elig.metric_value_override is not None and any(
            del_id in applied_overrides for del_id in elig.delivery_ids
        ):
            candidate_override = elig.metric_value_override
        for del_id in elig.delivery_ids:
            ov = applied_overrides.get(del_id)
            if ov is not None:
                if candidate_override is not None and (
                    candidate_override.outcome_value_usd != ov.outcome_value_usd
                    or candidate_override.incentive_cost_usd != ov.incentive_cost_usd
                ):
                    hard_rejections.append(
                        ConstraintReason(
                            code="conflicting_delivery_value_overrides",
                            category="conflict",
                            detail=(
                                f"Candidate ({elig.scope_id}, {elig.ad_variant_id}) has conflicting "
                                f"value overrides across deliveries ({candidate_override.outcome_value_usd} vs "
                                f"{ov.outcome_value_usd})."
                            ),
                            source_ids=_dedupe_str((*candidate_override.source_ids, *ov.source_ids)),
                            source_references=_dedupe_refs(
                                (*candidate_override.source_references, *ov.source_references)
                            ),
                        )
                    )
                    candidate_override = None
                    break
                candidate_override = ov
                source_ids.extend(ov.source_ids)
                source_refs.extend(ov.source_references)

        # Enforce explicit question-stated booking block size (e.g. "one more $125 block")
        explicit_blk = spec.booking_increment.explicit_block_usd
        effective_indivisible_block = elig.indivisible_block_usd
        effective_min_spend = elig.min_spend_usd
        operational_max = elig.operational_max_spend_usd
        binding_constraints = elig.binding_constraints

        if cleared_pre_pooled_secondary_fail and not hard_rejections and operational_max <= 0:
            operational_max, binding_constraints = _compute_operational_headroom(
                budget_usd=request.budget_usd,
                scope_max_spend_usd=elig.scope_max_spend_usd,
                ad_limit_max_spend_usd=elig.ad_limit_max_spend_usd,
                remaining_capacity=elig.remaining_capacity,
                indivisible_block_usd=elig.indivisible_block_usd,
                explicit_block_usd=explicit_blk,
                max_blocks_to_book=spec.booking_increment.max_blocks_to_book,
            )

        if explicit_blk is not None:
            source_ids.append(spec.source_id)
            source_refs.extend(req_refs)
            if elig.indivisible_block_usd is not None and elig.indivisible_block_usd != explicit_blk:
                hard_rejections.append(
                    ConstraintReason(
                        code="conflicting_indivisible_block_size",
                        category="conflict",
                        detail=(
                            f"Question explicit block ${explicit_blk} conflicts with ad_limit "
                            f"indivisible block ${elig.indivisible_block_usd}."
                        ),
                        source_ids=_dedupe_str((spec.source_id, elig.active_limit_id or "")),
                        source_references=req_refs,
                    )
                )
            else:
                effective_indivisible_block = explicit_blk
                effective_min_spend = max(effective_min_spend, explicit_blk)
                if not hard_rejections:
                    headroom_before_block, _ = _compute_operational_headroom(
                        budget_usd=request.budget_usd,
                        scope_max_spend_usd=elig.scope_max_spend_usd,
                        ad_limit_max_spend_usd=elig.ad_limit_max_spend_usd,
                        remaining_capacity=elig.remaining_capacity,
                        indivisible_block_usd=None,
                    )
                    if headroom_before_block < explicit_blk:
                        operational_max = Decimal("0")
                        binding_constraints = ("explicit_block",)
                        hard_rejections.append(
                            ConstraintReason(
                                code="explicit_block_exceeds_headroom",
                                category="capacity",
                                detail=(
                                    f"Required explicit block ${explicit_blk} exceeds available "
                                    f"headroom ${headroom_before_block} for ({elig.scope_id}, {elig.ad_variant_id})."
                                ),
                                source_ids=_dedupe_str((spec.source_id, elig.scope_id)),
                                source_references=req_refs,
                            )
                        )
                    else:
                        operational_max, binding_constraints = _compute_operational_headroom(
                            budget_usd=request.budget_usd,
                            scope_max_spend_usd=elig.scope_max_spend_usd,
                            ad_limit_max_spend_usd=elig.ad_limit_max_spend_usd,
                            remaining_capacity=elig.remaining_capacity,
                            indivisible_block_usd=None,
                            explicit_block_usd=explicit_blk,
                            max_blocks_to_book=spec.booking_increment.max_blocks_to_book,
                        )

        return _StagedCandidate(
            scope=scope,
            elig=elig,
            pair_metrics=pair_metrics,
            comp_links=comp_links,
            excluded_comp_ids=excluded_comp_ids,
            pooled_metrics=pooled_metrics,
            aggregation_mode=aggregation_mode,
            spend_usd=spend_usd,
            qualifying_outcomes=qualifying_outcomes,
            qualifying_outcomes_status=qualifying_outcomes_status,
            primary_metric=primary_metric,
            secondary_metric=secondary_metric,
            outcomes_per_100=outcomes_per_100,
            net_value_per_dollar=net_value_per_dollar,
            effective_indivisible_block=effective_indivisible_block,
            effective_min_spend=effective_min_spend,
            operational_max=operational_max,
            binding_constraints=binding_constraints,
            candidate_override=candidate_override,
            in_shared_cap=in_shared_cap,
            hard_rejections=hard_rejections,
            holdouts=holdouts,
            warnings=warnings,
            uncertainty_flags=uncertainty_flags,
            source_ids=source_ids,
            source_refs=source_refs,
        )

    def _finalize_one_candidate(
        self,
        *,
        staged: _StagedCandidate,
        graph: EvidenceGraph,
        ref_index: _ReferenceIndex,
        spec: RequestDirectiveSpec,
        wc_target_ambiguous: bool,
    ) -> FundingCandidate:
        request = graph.request
        req_refs = ref_index.request_refs(request.case_id)
        elig = staged.elig
        scope = staged.scope
        primary_metric = staged.primary_metric
        secondary_metric = staged.secondary_metric
        hard_rejections = list(staged.hard_rejections)
        holdouts = list(staged.holdouts)
        warnings = list(staged.warnings)
        uncertainty_flags = list(staged.uncertainty_flags)
        source_ids = list(staged.source_ids)
        source_refs = list(staged.source_refs)

        # Evaluate explicit worst-case pending cohort bound directive
        applicable_wc: WorstCasePendingCohortDirective | None = None
        secondary_satisfied_by_wc = False
        secondary_limit_passed: bool | None = (
            secondary_metric.meets_limit if secondary_metric is not None else None
        )
        wc = spec.capacity.worst_case_pending_cohort
        if (
            wc is not None
            and not hard_rejections
            and staged.operational_max > 0
            and secondary_metric is not None
            and secondary_metric.status == "pending"
            and secondary_metric.denominator == wc.cohort_size
            and request.secondary_operator == "<="
            and request.secondary_limit_pct == wc.limit_pct
            and _candidate_matches_wc_cues(wc=wc, scope=scope, elig=elig)
        ):
            applicable_wc = wc
            source_ids.append(spec.source_id)
            source_refs.extend(req_refs)
            if wc_target_ambiguous:
                uncertainty_flags.append("ambiguous_worst_case_cohort_target")
                holdouts.append(
                    ConstraintReason(
                        code="ambiguous_worst_case_cohort_target",
                        category="evidence_support",
                        detail=(
                            f"Multiple eligible pending candidates match cohort size {wc.cohort_size}; "
                            "cannot unambiguously apply worst-case cohort bound without guessing."
                        ),
                        source_ids=_dedupe_str((spec.source_id, *secondary_metric.calculation.source_ids)),
                        source_references=_dedupe_refs(
                            (*req_refs, *secondary_metric.calculation.source_references)
                        ),
                    )
                )
            elif wc.worst_case_meets_limit:
                secondary_satisfied_by_wc = True
                secondary_limit_passed = True
                uncertainty_flags.append("pending_secondary_bounded_by_worst_case")
                holdouts = [r for r in holdouts if r.code != "secondary_metric_pending"]
                warnings.append(
                    ConstraintReason(
                        code="secondary_bound_satisfied_by_worst_case",
                        category="advisory",
                        detail=(
                            f"Pending secondary cohort ({wc.adjudicated_count}/{wc.cohort_size} adjudicated, "
                            f"{wc.unresolved_count} unresolved) has best-case {wc.best_case_rate_pct}% and "
                            f"worst-case {wc.worst_case_rate_pct}% <= {wc.limit_pct}% limit "
                            f"(tolerates up to {wc.max_additional_tolerated} additional events)."
                        ),
                        source_ids=_dedupe_str((spec.source_id, *secondary_metric.calculation.source_ids)),
                        source_references=_dedupe_refs(
                            (*req_refs, *secondary_metric.calculation.source_references)
                        ),
                    )
                )
            else:
                secondary_limit_passed = False
                uncertainty_flags.append("worst_case_secondary_exceeds_limit")
                holdouts.append(
                    ConstraintReason(
                        code="worst_case_secondary_exceeds_limit",
                        category="evidence_support",
                        detail=(
                            f"Pending secondary cohort ({wc.adjudicated_count}/{wc.cohort_size} adjudicated, "
                            f"{wc.unresolved_count} unresolved) has best-case {wc.best_case_rate_pct}% and "
                            f"worst-case {wc.worst_case_rate_pct}% > {wc.limit_pct}% limit "
                            f"(tolerates at most {wc.max_additional_tolerated} additional events)."
                        ),
                        source_ids=_dedupe_str((spec.source_id, *secondary_metric.calculation.source_ids)),
                        source_references=_dedupe_refs(
                            (*req_refs, *secondary_metric.calculation.source_references)
                        ),
                    )
                )

        # Evidence quality flags
        has_confirmed_primary = primary_metric is not None and primary_metric.status == "confirmed"
        has_confirmed_secondary = secondary_metric is not None and secondary_metric.status == "confirmed"
        has_pending = (
            (primary_metric is not None and primary_metric.status == "pending")
            or (secondary_metric is not None and secondary_metric.status == "pending")
            or any(
                dm.primary.status == "pending" or dm.secondary.status == "pending"
                for dm in staged.pair_metrics
            )
        )
        has_partial_window = (
            (primary_metric is not None and primary_metric.status == "partial_window")
            or (secondary_metric is not None and secondary_metric.status == "partial_window")
            or any(
                dm.primary.status == "partial_window" or dm.secondary.status == "partial_window"
                for dm in staged.pair_metrics
            )
        )
        has_unavailable = (
            primary_metric is None
            or primary_metric.status == "unavailable"
            or secondary_metric is None
            or secondary_metric.status == "unavailable"
        )
        if has_pending and not secondary_satisfied_by_wc:
            uncertainty_flags.append("pending_reports")
        if has_partial_window:
            uncertainty_flags.append("partial_window")
        if has_unavailable:
            uncertainty_flags.append("unavailable_metrics")
        if elig.requires_visual_verification:
            uncertainty_flags.append("requires_visual_verification")

        deduped_hard = _dedupe_reasons(hard_rejections)
        deduped_holdouts = _dedupe_reasons(holdouts)
        deduped_warnings = _dedupe_reasons(warnings)

        # Final candidate disposition, reconciled eligibility_status, and headroom
        operational_max = staged.operational_max
        if deduped_hard or operational_max <= 0:
            disposition: CandidateDisposition = "ineligible"
            reconciled_eligibility_status: EligibilityStatus = "ineligible"
            can_fund = False
            feasible_max = Decimal("0")
            if deduped_hard:
                operational_max = Decimal("0")
        elif (
            deduped_holdouts
            or not has_confirmed_primary
            or not (has_confirmed_secondary or secondary_satisfied_by_wc)
        ):
            disposition = "unsupported"
            reconciled_eligibility_status = "eligible_but_unsupported"
            can_fund = False
            feasible_max = Decimal("0")
        else:
            disposition = "supported"
            reconciled_eligibility_status = "eligible_supported"
            can_fund = True
            feasible_max = operational_max

        is_ref_extract = bool(
            set(elig.delivery_ids) & set(spec.market_audience.reference_delivery_ids)
        )
        directive_ctx = CandidateDirectiveContext(
            forecast_permitted=spec.forecast.forecast_permitted,
            forecast_method=spec.forecast.forecast_method,
            round_outcomes_down=spec.forecast.round_outcomes_down,
            require_positive_net_value=spec.contribution_terms.require_positive_net_value,
            subtract_request_incentive=spec.contribution_terms.subtract_request_incentive,
            min_confirmed_outcomes=spec.capacity.min_confirmed_outcomes,
            in_shared_cap_group=staged.in_shared_cap,
            shared_cap_ad_ids=spec.booking_increment.shared_cap_ad_ids if staged.in_shared_cap else (),
            active_shared_cap_usd=(
                spec.booking_increment.active_shared_cap_usd if staged.in_shared_cap else None
            ),
            max_blocks_to_book=spec.booking_increment.max_blocks_to_book,
            max_allocations_per_option=spec.booking_increment.max_allocations_per_option,
            explicit_block_usd=spec.booking_increment.explicit_block_usd,
            placement_approval_requirement=spec.market_audience.placement_approval_requirement,
            require_dual_safety_checks_pass=spec.capacity.require_dual_safety_checks_pass,
            worst_case_pending_cohort=applicable_wc,
            is_reference_extract=is_ref_extract,
            directive_warnings=spec.warnings,
            directive_conflicts=spec.conflicts,
        )

        quality = CandidateEvidenceQuality(
            aggregation_mode=staged.aggregation_mode,
            delivery_count=len(staged.pair_metrics),
            has_confirmed_primary=has_confirmed_primary,
            has_confirmed_secondary=has_confirmed_secondary,
            secondary_satisfied_by_worst_case_bound=secondary_satisfied_by_wc,
            has_pending_evidence=has_pending,
            has_partial_window_evidence=has_partial_window,
            has_unavailable_evidence=has_unavailable,
            has_unpoolable_comparison=bool(staged.excluded_comp_ids),
            requires_visual_verification=elig.requires_visual_verification,
            forecast_permitted=spec.forecast.forecast_permitted,
            metrics_are_observed_only=True,
            uncertainty_flags=_dedupe_str(uncertainty_flags),
        )

        return FundingCandidate(
            case_id=request.case_id,
            campaign_id=request.campaign_id,
            scope_id=elig.scope_id,
            ad_variant_id=elig.ad_variant_id,
            delivery_ids=elig.delivery_ids,
            provenance="client",
            scope_country=scope.country,
            scope_region=scope.region,
            scope_audience=scope.audience,
            scope_platform=scope.platform,
            scope_channel=scope.channel,
            scope_language=scope.language,
            disposition=disposition,
            can_fund=can_fund,
            eligibility_status=reconciled_eligibility_status,
            spend_usd=staged.spend_usd,
            qualifying_outcomes=staged.qualifying_outcomes,
            qualifying_outcomes_status=staged.qualifying_outcomes_status,
            primary_metric=primary_metric,
            secondary_metric=secondary_metric,
            secondary_limit_passed=secondary_limit_passed,
            outcomes_per_100_usd=staged.outcomes_per_100,
            net_value_per_dollar=staged.net_value_per_dollar,
            delivery_metrics=staged.pair_metrics,
            pooled_metrics=staged.pooled_metrics,
            feasible_max_spend_usd=feasible_max,
            operational_max_spend_usd=operational_max,
            min_spend_usd=staged.effective_min_spend,
            indivisible_block_usd=staged.effective_indivisible_block,
            scope_max_spend_usd=elig.scope_max_spend_usd,
            ad_limit_max_spend_usd=elig.ad_limit_max_spend_usd,
            remaining_capacity=elig.remaining_capacity,
            active_limit_id=elig.active_limit_id,
            non_transferable=elig.non_transferable,
            binding_constraints=staged.binding_constraints,
            metric_value_override=staged.candidate_override,
            comparisons=staged.comp_links,
            excluded_comparison_ids=staged.excluded_comp_ids,
            directives=directive_ctx,
            evidence_quality=quality,
            rejection_reasons=deduped_hard,
            holdout_reasons=deduped_holdouts,
            warnings=deduped_warnings,
            source_ids=_dedupe_str(source_ids),
            source_references=_dedupe_refs(source_refs),
        )


def derive_funding_candidates(
    graph: EvidenceGraph,
    *,
    directive_spec: RequestDirectiveSpec | None = None,
    case_metrics: CaseMetrics | None = None,
    case_eligibility: CaseEligibility | None = None,
    case_comparisons: CaseComparisons | None = None,
    include_peer_benchmarks: bool = True,
    include_undelivered_campaign_ads: bool = False,
) -> CaseCandidateTable:
    """Convenience entry point to derive supported funding candidates for one case."""
    return CandidateDeriver().derive(
        graph,
        directive_spec=directive_spec,
        case_metrics=case_metrics,
        case_eligibility=case_eligibility,
        case_comparisons=case_comparisons,
        include_peer_benchmarks=include_peer_benchmarks,
        include_undelivered_campaign_ads=include_undelivered_campaign_ads,
    )
