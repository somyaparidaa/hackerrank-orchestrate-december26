"""Evidence-grounded campaign plan assembly and deterministic rendering.

HRO 3.4 converts completed HRO 2.3 comparison analyses, HRO 3.1/3.2 scored
candidates, and HRO 3.3 constrained budget allocations into an immutable,
citation-complete ``CampaignPlan`` that renders directly to the official
eight-column submission contract (``dataset/output_json.md``).

Design guarantees:
- Every funded allocation is verified against a fundable HRO 3.2 candidate and
  exact HRO 3.3 ``BudgetAllocation`` amount, with a complete non-peer evidence
  chain back to ``EvidenceGraph.references``.
- Observed metrics and permitted forecast projections (``status="projected"``)
  remain explicitly separated; pending and unavailable values serialize as
  JSON ``null`` rather than ``0``.
- Peer benchmarks and peer comparisons are strictly isolated and can never
  enter client allocations, decision metrics, comparisons, or funding citations.
- Unfinished HRO 4.2 (creative recommendations) and HRO 4.3 (proposed follow-up
  experiments) dependencies are handled honestly: no creative recommendations
  or new A/B tests are fabricated, empty arrays (``[]``) are emitted where the
  contract permits them, dependency status is recorded explicitly, and typed
  injection hooks validate and render HRO 4.2/4.3 entries once supplied.
- ``unallocated_budget_usd`` always equals ``budget_usd - sum(allocations)``
  and is never altered by proposed experiment costs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields, is_dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from .allocator import (
    AllocationMode,
    BudgetAllocation,
    BudgetAllocator,
    CaseAllocationPlan,
    FixedBookingPlan,
    allocate_budget,
)
from .candidates import CandidateDisposition, CaseCandidateTable, derive_funding_candidates
from .comparisons import (
    AnalyzedComparison,
    CaseComparisons,
    PeerBenchmarkAssessment,
    analyze_case_comparisons,
)
from .creative import CreativeCatalog
from .evidence import EvidenceGraph
from .models import MetricStatus, MetricUnit, Objective, SecondaryOperator
from .provenance import EvidenceReference
from .scoring import CaseScoreTable, ScoreBasis, ScoredCandidate, score_candidates


DependencyIntegrationStatus = Literal["supplied", "deferred_to_hro_4_2", "deferred_to_hro_4_3"]
CreativeEvidenceStatus = Literal["comparison_supported", "evidence_grounded_hypothesis"]
ComparisonEntryStatus = Literal["analyzed", "proposed"]

_SOURCE_TYPE_ORDER: Mapping[str, int] = {
    "marketing_request": 0,
    "campaign_brief": 1,
    "ab_test_assignment": 2,
    "outcome_report": 3,
    "secondary_report": 4,
    "ad_limit": 5,
    "case_scope": 6,
    "delivery": 7,
    "ad": 8,
    "video_segment_metric": 9,
}

_NON_PEER_PROVENANCES = frozenset({"client", "campaign", "request", "brief"})


class PlanAssemblyError(ValueError):
    """Raised when campaign plan assembly inputs or invariants are invalid."""


class PlanProvenanceError(PlanAssemblyError):
    """Raised when peer, cross-case, or unresolvable evidence enters a client plan."""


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


def _serialize_number(value: Decimal) -> int | float:
    if value == value.to_integral_value():
        return int(value)
    return float(value)


def _serialize_optional_number(value: Decimal | None) -> int | float | None:
    if value is None:
        return None
    return _serialize_number(value)


def _format_usd(amount: Decimal) -> str:
    if amount == amount.to_integral_value():
        return f"${int(amount)}"
    return f"${amount.normalize()}"


def _format_metric_brief(metric: "PlanMetricValue") -> str:
    if metric.value is None:
        return f"{metric.name}={metric.status}"
    if metric.unit == "USD":
        return f"{metric.name}={_format_usd(metric.value)} ({metric.status})"
    if metric.unit == "percent":
        return f"{metric.name}={_serialize_number(metric.value)}% ({metric.status})"
    return f"{metric.name}={_serialize_number(metric.value)} ({metric.status})"


def _format_secondary_brief(secondary: "PlanSecondaryMetricValue") -> str:
    if secondary.value is None:
        if secondary.meets_limit is True:
            return (
                f"{secondary.name}={secondary.status} "
                f"(limit {secondary.operator} {_serialize_number(secondary.limit)}%, pass via worst-case bound)"
            )
        return f"{secondary.name}={secondary.status} (limit {secondary.operator} {_serialize_number(secondary.limit)}%)"
    verdict = (
        "pass"
        if secondary.meets_limit is True
        else ("fail" if secondary.meets_limit is False else "undetermined")
    )
    return (
        f"{secondary.name}={_serialize_number(secondary.value)}% "
        f"({secondary.operator} {_serialize_number(secondary.limit)}%, {verdict})"
    )


def _unit_for_objective(objective: Objective) -> MetricUnit:
    if objective == "max_confirmed_outcomes":
        return "count"
    return "USD"


# ---------------------------------------------------------------------------
# Immutable campaign plan domain models
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PlanAllocationEntry:
    """One verified funded placement entry for ``allocations_json``."""

    ad_variant_id: str
    scope_id: str
    allocation_usd: Decimal
    rank: int | None
    score_basis: ScoreBasis
    score_value: Decimal | None
    binding_constraints: tuple[str, ...]
    bundle_option_id: str | None
    reason: str
    source_ids: tuple[str, ...]
    source_references: tuple[EvidenceReference, ...]

    def __post_init__(self) -> None:
        if not self.ad_variant_id or not self.scope_id:
            raise PlanAssemblyError("allocation entry requires non-empty ad_variant_id and scope_id")
        if not self.allocation_usd.is_finite() or self.allocation_usd <= 0:
            raise PlanAssemblyError(
                f"allocation entry ({self.scope_id!r}, {self.ad_variant_id!r}) must have positive finite "
                f"allocation_usd, got {self.allocation_usd!r}"
            )
        if not self.source_references:
            raise PlanAssemblyError(
                f"allocation entry ({self.scope_id!r}, {self.ad_variant_id!r}) is missing source_references"
            )

    def to_output_dict(self) -> dict[str, object]:
        """Serialize to one element of ``allocations_json``."""
        return {
            "ad_variant_id": self.ad_variant_id,
            "scope": {"scope_id": self.scope_id},
            "allocation_usd": _serialize_number(self.allocation_usd),
        }

    def to_trace_dict(self) -> dict[str, object]:
        return _to_primitive(self)


@dataclass(frozen=True, slots=True)
class PlanMetricValue:
    """Primary metric entry inside ``decision_metrics_json``."""

    name: str
    value: Decimal | None
    unit: MetricUnit
    status: MetricStatus
    is_projected: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise PlanAssemblyError("primary metric name must be non-empty")
        if self.value is not None and not self.value.is_finite():
            raise PlanAssemblyError(f"primary metric {self.name!r} has non-finite value {self.value!r}")
        if self.is_projected and self.status != "projected":
            raise PlanAssemblyError(
                f"projected primary metric {self.name!r} must have status='projected', got {self.status!r}"
            )
        if self.status in ("pending", "unavailable") and self.value is not None:
            raise PlanAssemblyError(
                f"primary metric {self.name!r} with status={self.status!r} must have value=None"
            )

    def to_output_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "value": _serialize_optional_number(self.value),
            "unit": self.unit,
            "status": self.status,
        }

    def to_trace_dict(self) -> dict[str, object]:
        return _to_primitive(self)


@dataclass(frozen=True, slots=True)
class PlanSecondaryMetricValue:
    """Secondary metric and limit check inside ``decision_metrics_json``."""

    name: str
    value: Decimal | None
    unit: MetricUnit
    status: MetricStatus
    operator: SecondaryOperator
    limit: Decimal
    meets_limit: bool | None
    numerator: int | None = None
    denominator: int | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise PlanAssemblyError("secondary metric name must be non-empty")
        if self.value is not None and not self.value.is_finite():
            raise PlanAssemblyError(f"secondary metric {self.name!r} has non-finite value {self.value!r}")
        if not self.limit.is_finite():
            raise PlanAssemblyError(f"secondary metric {self.name!r} has non-finite limit {self.limit!r}")
        if self.status in ("pending", "unavailable") and self.value is not None:
            raise PlanAssemblyError(
                f"secondary metric {self.name!r} with status={self.status!r} must have value=None"
            )

    def to_output_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "name": self.name,
            "value": _serialize_optional_number(self.value),
            "unit": self.unit,
            "status": self.status,
            "operator": self.operator,
            "limit": _serialize_number(self.limit),
            "meets_limit": self.meets_limit,
        }
        if self.numerator is not None:
            payload["numerator"] = self.numerator
        if self.denominator is not None:
            payload["denominator"] = self.denominator
        return payload

    def to_trace_dict(self) -> dict[str, object]:
        return _to_primitive(self)


@dataclass(frozen=True, slots=True)
class PlanDecisionMetricEntry:
    """One placement's primary and secondary metrics for ``decision_metrics_json``."""

    ad_variant_id: str
    scope_id: str
    funded: bool
    disposition: CandidateDisposition
    spend_usd: Decimal | None
    qualifying_outcomes: int | None
    primary: PlanMetricValue
    secondary: PlanSecondaryMetricValue
    observed_primary: PlanMetricValue | None
    source_ids: tuple[str, ...]
    source_references: tuple[EvidenceReference, ...]

    def to_output_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "ad_variant_id": self.ad_variant_id,
            "scope": {"scope_id": self.scope_id},
        }
        if self.spend_usd is not None:
            payload["spend_usd"] = _serialize_number(self.spend_usd)
        if self.qualifying_outcomes is not None:
            payload["qualifying_outcomes"] = self.qualifying_outcomes
        payload["primary"] = self.primary.to_output_dict()
        payload["secondary"] = self.secondary.to_output_dict()
        return payload

    def to_trace_dict(self) -> dict[str, object]:
        return _to_primitive(self)


@dataclass(frozen=True, slots=True)
class PlanCreativeRecommendation:
    """HRO 4.2-ready grounded creative recommendation for ``creative_recommendations_json``."""

    ad_variant_id: str | None
    element: str
    proposed_change: str
    reference: str | None = None
    evidence_status: CreativeEvidenceStatus = "evidence_grounded_hypothesis"
    source_ids: tuple[str, ...] = ()
    source_references: tuple[EvidenceReference, ...] = ()

    def __post_init__(self) -> None:
        if not self.element or not self.element.strip():
            raise PlanAssemblyError("creative recommendation element must be non-empty")
        if not self.proposed_change or not self.proposed_change.strip():
            raise PlanAssemblyError("creative recommendation proposed_change must be non-empty")
        if not self.source_references:
            raise PlanAssemblyError(
                f"creative recommendation for {self.ad_variant_id!r} ({self.element!r}) "
                "must cite at least one EvidenceReference"
            )

    def to_output_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "ad_variant_id": self.ad_variant_id,
            "element": self.element,
            "proposed_change": self.proposed_change,
        }
        if self.reference is not None:
            payload["reference"] = self.reference
        return payload

    def to_trace_dict(self) -> dict[str, object]:
        return _to_primitive(self)


@dataclass(frozen=True, slots=True)
class PlanComparisonEntry:
    """Completed HRO 2.3 comparison or HRO 4.3 proposed test for ``comparisons_json``."""

    status: ComparisonEntryStatus
    comparison_id: str | None
    arms: tuple[str, ...]
    varied: tuple[str, ...]
    held_fixed: tuple[str, ...]
    finding: str | None = None
    decision_rule: str | None = None
    estimated_cost_usd: Decimal | None = None
    available_for_test_usd: Decimal | None = None
    fits_budget: bool | None = None
    fits_deadline: bool | None = None
    source_ids: tuple[str, ...] = ()
    source_references: tuple[EvidenceReference, ...] = ()

    def __post_init__(self) -> None:
        if not self.arms:
            raise PlanAssemblyError("comparison entry requires at least one arm")
        if not self.source_references:
            raise PlanAssemblyError(
                f"comparison entry ({self.status!r}, {self.comparison_id!r}) requires supporting source_references"
            )
        if self.status == "analyzed":
            if not self.comparison_id:
                raise PlanAssemblyError("analyzed comparison entry requires non-empty comparison_id")
            if not self.finding or not self.finding.strip():
                raise PlanAssemblyError(
                    f"analyzed comparison {self.comparison_id!r} requires non-empty finding"
                )
        elif self.status == "proposed":
            if self.comparison_id is not None:
                raise PlanAssemblyError(
                    f"proposed comparison entry must have comparison_id=None, got {self.comparison_id!r}"
                )
            if len(self.arms) < 2:
                raise PlanAssemblyError("proposed comparison entry requires at least two arms")
            if not self.decision_rule or not self.decision_rule.strip():
                raise PlanAssemblyError("proposed comparison entry requires non-empty decision_rule")
        for label, amount in (
            ("estimated_cost_usd", self.estimated_cost_usd),
            ("available_for_test_usd", self.available_for_test_usd),
        ):
            if amount is not None and (not amount.is_finite() or amount < 0):
                raise PlanAssemblyError(f"comparison {label} must be non-negative finite, got {amount!r}")

    def to_output_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "status": self.status,
            "comparison_id": self.comparison_id,
            "arms": list(self.arms),
            "varied": list(self.varied),
            "held_fixed": list(self.held_fixed),
        }
        if self.status == "analyzed":
            payload["finding"] = self.finding
        else:
            payload["decision_rule"] = self.decision_rule
            if self.estimated_cost_usd is not None:
                payload["estimated_cost_usd"] = _serialize_number(self.estimated_cost_usd)
            if self.available_for_test_usd is not None:
                payload["available_for_test_usd"] = _serialize_number(self.available_for_test_usd)
            if self.fits_budget is not None:
                payload["fits_budget"] = self.fits_budget
            if self.fits_deadline is not None:
                payload["fits_deadline"] = self.fits_deadline
        return payload

    def to_trace_dict(self) -> dict[str, object]:
        return _to_primitive(self)


@dataclass(frozen=True, slots=True)
class PlanEvidenceRefEntry:
    """One consolidated, duplicate-free citation entry for ``evidence_refs_json``."""

    source_id: str
    source_type: str
    provenance: Literal["client", "campaign", "request", "brief"]
    detail: str
    evidence_reference: EvidenceReference

    def __post_init__(self) -> None:
        if not self.source_id or not self.detail:
            raise PlanAssemblyError("evidence reference entry requires non-empty source_id and detail")
        if self.provenance not in _NON_PEER_PROVENANCES:
            raise PlanProvenanceError(
                f"evidence reference {self.source_id!r} has disallowed provenance {self.provenance!r}"
            )
        if self.evidence_reference.provenance == "peer":
            raise PlanProvenanceError(
                f"peer evidence reference {self.source_id!r} cannot be cited as client plan evidence"
            )

    def to_output_dict(self) -> dict[str, object]:
        return {
            "source_id": self.source_id,
            "detail": self.detail,
        }

    def to_trace_dict(self) -> dict[str, object]:
        return _to_primitive(self)


@dataclass(frozen=True, slots=True)
class PendingAlternativeSummary:
    """Pending or held-out candidate surfaced explicitly in plan rationale inputs."""

    scope_id: str
    ad_variant_id: str
    disposition: CandidateDisposition
    primary_status: MetricStatus
    secondary_status: MetricStatus
    reasons: tuple[str, ...]
    source_ids: tuple[str, ...]

    def to_trace_dict(self) -> dict[str, object]:
        return _to_primitive(self)


@dataclass(frozen=True, slots=True)
class PlanRationaleInputs:
    """Structured deterministic inputs used to render the concise plan rationale."""

    objective: Objective
    budget_usd: Decimal
    total_allocated_usd: Decimal
    unallocated_budget_usd: Decimal
    allocation_mode: AllocationMode
    funded_summaries: tuple[str, ...]
    unallocated_reason: str | None
    pending_alternatives: tuple[PendingAlternativeSummary, ...]
    excluded_or_gated_summaries: tuple[str, ...]
    analyzed_comparison_ids: tuple[str, ...]
    binding_constraints: tuple[str, ...]
    creative_recommendations_status: Literal["supplied", "deferred_to_hro_4_2"]
    proposed_experiments_status: Literal["supplied", "deferred_to_hro_4_3"]

    def to_trace_dict(self) -> dict[str, object]:
        return _to_primitive(self)


@dataclass(frozen=True, slots=True)
class CampaignPlan:
    """Complete, immutable, citation-verified internal campaign plan for one case."""

    case_id: str
    campaign_id: str
    as_of: date
    as_of_raw: str
    objective: Objective
    allocation_mode: AllocationMode
    budget_usd: Decimal
    total_allocated_usd: Decimal
    unallocated_budget_usd: Decimal
    allocations: tuple[PlanAllocationEntry, ...]
    decision_metrics: tuple[PlanDecisionMetricEntry, ...]
    creative_recommendations: tuple[PlanCreativeRecommendation, ...]
    comparisons: tuple[PlanComparisonEntry, ...]
    evidence_refs: tuple[PlanEvidenceRefEntry, ...]
    rationale_inputs: PlanRationaleInputs
    rationale: str
    creative_recommendations_status: Literal["supplied", "deferred_to_hro_4_2"]
    proposed_experiments_status: Literal["supplied", "deferred_to_hro_4_3"]
    peer_benchmarks: tuple[PeerBenchmarkAssessment, ...] = ()
    creative_catalog: CreativeCatalog | None = None

    def __post_init__(self) -> None:
        alloc_sum = sum((item.allocation_usd for item in self.allocations), Decimal("0"))
        if alloc_sum != self.total_allocated_usd:
            raise PlanAssemblyError(
                f"total_allocated_usd={self.total_allocated_usd} != sum(allocations)={alloc_sum}"
            )
        if self.total_allocated_usd + self.unallocated_budget_usd != self.budget_usd:
            raise PlanAssemblyError(
                f"budget reconciliation failed: {self.total_allocated_usd} + "
                f"{self.unallocated_budget_usd} != {self.budget_usd}"
            )
        if self.total_allocated_usd < 0 or self.unallocated_budget_usd < 0 or self.budget_usd < 0:
            raise PlanAssemblyError(
                f"negative budget/allocation values in plan for {self.case_id!r}"
            )
        alloc_pairs = [(a.scope_id, a.ad_variant_id) for a in self.allocations]
        if len(alloc_pairs) != len(set(alloc_pairs)):
            raise PlanAssemblyError(f"duplicate (scope_id, ad_variant_id) in plan allocations for {self.case_id!r}")
        metric_pairs = [(m.scope_id, m.ad_variant_id) for m in self.decision_metrics]
        if len(metric_pairs) != len(set(metric_pairs)):
            raise PlanAssemblyError(f"duplicate (scope_id, ad_variant_id) in decision_metrics for {self.case_id!r}")
        metric_pair_set = set(metric_pairs)
        for pair in alloc_pairs:
            if pair not in metric_pair_set:
                raise PlanAssemblyError(
                    f"funded allocation {pair!r} is missing a corresponding decision_metrics entry"
                )
        ref_ids = [ref.source_id for ref in self.evidence_refs]
        if len(ref_ids) != len(set(ref_ids)):
            raise PlanAssemblyError(f"duplicate source_id in evidence_refs for {self.case_id!r}")
        for pb in self.peer_benchmarks:
            if pb.provenance != "peer" or pb.can_drive_funding_decision is not False:
                raise PlanProvenanceError(
                    f"peer benchmark {pb.delivery_id!r} violated non-fundable peer invariant"
                )
        if not self.rationale or not self.rationale.strip():
            raise PlanAssemblyError(f"plan rationale must be non-empty for {self.case_id!r}")

    def render_output_row(self) -> dict[str, object]:
        """Render to the exact 8-column output-contract Python structure."""
        return {
            "case_id": self.case_id,
            "allocations_json": [item.to_output_dict() for item in self.allocations],
            "unallocated_budget_usd": _serialize_number(self.unallocated_budget_usd),
            "decision_metrics_json": [item.to_output_dict() for item in self.decision_metrics],
            "creative_recommendations_json": [
                item.to_output_dict() for item in self.creative_recommendations
            ],
            "comparisons_json": [item.to_output_dict() for item in self.comparisons],
            "evidence_refs_json": [item.to_output_dict() for item in self.evidence_refs],
            "rationale": self.rationale,
        }

    def render_output_csv_fields(self) -> dict[str, str]:
        """Render to compact deterministic CSV cell strings matching ``output_json.md``."""
        row = self.render_output_row()
        return {
            "case_id": self.case_id,
            "allocations_json": json.dumps(
                row["allocations_json"], separators=(",", ":"), ensure_ascii=False
            ),
            "unallocated_budget_usd": str(row["unallocated_budget_usd"]),
            "decision_metrics_json": json.dumps(
                row["decision_metrics_json"], separators=(",", ":"), ensure_ascii=False
            ),
            "creative_recommendations_json": json.dumps(
                row["creative_recommendations_json"], separators=(",", ":"), ensure_ascii=False
            ),
            "comparisons_json": json.dumps(
                row["comparisons_json"], separators=(",", ":"), ensure_ascii=False
            ),
            "evidence_refs_json": json.dumps(
                row["evidence_refs_json"], separators=(",", ":"), ensure_ascii=False
            ),
            "rationale": self.rationale,
        }

    def to_trace_dict(self) -> dict[str, object]:
        return _to_primitive(self)

    def to_trace_json(self) -> str:
        return json.dumps(self.to_trace_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


# ---------------------------------------------------------------------------
# Evidence-reference verification and consolidation
# ---------------------------------------------------------------------------


def _build_allowed_reference_index(
    graph: EvidenceGraph,
) -> tuple[dict[tuple[str, str, tuple[tuple[str, str], ...]], EvidenceReference], set[tuple[str, str, tuple[tuple[str, str], ...]]]]:
    allowed: dict[tuple[str, str, tuple[tuple[str, str], ...]], EvidenceReference] = {}
    peer_identities: set[tuple[str, str, tuple[tuple[str, str], ...]]] = set()
    for ref in graph.references:
        if ref.provenance == "peer":
            peer_identities.add(ref.identity)
        elif ref.provenance in _NON_PEER_PROVENANCES:
            allowed[ref.identity] = ref
        else:
            raise PlanProvenanceError(
                f"unexpected provenance {ref.provenance!r} on graph reference {ref.source_id!r}"
            )
    return allowed, peer_identities


def _validate_non_peer_references(
    references: Sequence[EvidenceReference],
    *,
    allowed_by_identity: Mapping[tuple[str, str, tuple[tuple[str, str], ...]], EvidenceReference],
    peer_identities: set[tuple[str, str, tuple[tuple[str, str], ...]]],
    context: str,
) -> tuple[EvidenceReference, ...]:
    verified: list[EvidenceReference] = []
    for ref in references:
        if ref.provenance == "peer" or ref.identity in peer_identities:
            raise PlanProvenanceError(
                f"{context} attempted to cite peer reference {ref.source_id!r} ({ref.source_type!r})"
            )
        canonical = allowed_by_identity.get(ref.identity)
        if canonical is None:
            raise PlanProvenanceError(
                f"{context} referenced unknown or cross-case evidence {ref.source_id!r} "
                f"({ref.source_type!r}, parents={ref.parent_ids!r}) not found in graph.references"
            )
        verified.append(canonical)
    return _dedupe_refs(verified)


def consolidate_evidence_references(
    graph: EvidenceGraph,
    references: Sequence[EvidenceReference],
    *,
    detail_overrides: Mapping[str, Sequence[str]] | None = None,
) -> tuple[PlanEvidenceRefEntry, ...]:
    """Verify, deduplicate, and canonically order non-peer evidence references.

    Every reference must resolve to a non-peer record in ``graph.references``.
    Multiple ``EvidenceReference`` records sharing a ``source_id`` (for example,
    multiple arms of one A/B comparison) are consolidated into one deterministic
    ``PlanEvidenceRefEntry`` with merged factual details.
    """
    allowed_by_identity, peer_identities = _build_allowed_reference_index(graph)
    verified = _validate_non_peer_references(
        references,
        allowed_by_identity=allowed_by_identity,
        peer_identities=peer_identities,
        context=f"evidence consolidation for case {graph.request.case_id!r}",
    )

    grouped: dict[str, list[EvidenceReference]] = {}
    for ref in verified:
        grouped.setdefault(ref.source_id, []).append(ref)

    entries: list[PlanEvidenceRefEntry] = []
    for source_id, ref_group in grouped.items():
        sorted_group = sorted(
            ref_group,
            key=lambda r: (_SOURCE_TYPE_ORDER.get(r.source_type, 99), r.identity),
        )
        primary_ref = sorted_group[0]
        raw_details: list[str] = []
        if detail_overrides and source_id in detail_overrides:
            raw_details.extend(d.strip() for d in detail_overrides[source_id] if d and d.strip())
        for ref in sorted_group:
            if ref.description and ref.description.strip():
                raw_details.append(ref.description.strip())
        deduped_details = _dedupe_str(raw_details)
        detail = "; ".join(deduped_details) if deduped_details else f"{primary_ref.source_type} {source_id}"
        assert primary_ref.provenance in _NON_PEER_PROVENANCES
        entries.append(
            PlanEvidenceRefEntry(
                source_id=source_id,
                source_type=primary_ref.source_type,
                provenance=primary_ref.provenance,  # type: ignore[arg-type]
                detail=detail,
                evidence_reference=primary_ref,
            )
        )

    entries.sort(
        key=lambda item: (_SOURCE_TYPE_ORDER.get(item.source_type, 99), item.source_id)
    )
    return tuple(entries)


# ---------------------------------------------------------------------------
# Deterministic campaign plan builder and renderer
# ---------------------------------------------------------------------------


class CampaignPlanner:
    """Assemble and deterministically render evidence-grounded campaign plans."""

    def build_plan(
        self,
        graph: EvidenceGraph,
        *,
        candidate_table: CaseCandidateTable | None = None,
        score_table: CaseScoreTable | None = None,
        allocation_plan: CaseAllocationPlan | None = None,
        comparisons: CaseComparisons | None = None,
        creative_recommendations: Sequence[PlanCreativeRecommendation] = (),
        proposed_comparisons: Sequence[PlanComparisonEntry] = (),
        creative_catalog: CreativeCatalog | None = None,
        include_peer_benchmarks: bool = True,
        include_undelivered_campaign_ads: bool = False,
        fixed_booking_plan: FixedBookingPlan | None = None,
    ) -> CampaignPlan:
        """Build a verified, immutable ``CampaignPlan`` from graph, scores, and allocations."""
        req = graph.request
        allowed_by_identity, peer_identities = _build_allowed_reference_index(graph)

        # 1. Derive missing upstream stages deterministically when not supplied
        resolved_candidate_table = candidate_table
        resolved_score_table = score_table
        resolved_allocation_plan = allocation_plan

        if resolved_score_table is None:
            if resolved_candidate_table is None:
                resolved_candidate_table = derive_funding_candidates(
                    graph,
                    include_peer_benchmarks=include_peer_benchmarks,
                    include_undelivered_campaign_ads=include_undelivered_campaign_ads,
                )
            resolved_score_table = score_candidates(resolved_candidate_table)

        if resolved_allocation_plan is None:
            if resolved_candidate_table is not None:
                resolved_allocation_plan = BudgetAllocator().allocate_from_table(
                    resolved_candidate_table,
                    fixed_booking_plan=fixed_booking_plan,
                )
            else:
                resolved_allocation_plan = allocate_budget(
                    resolved_score_table,
                    fixed_booking_plan=fixed_booking_plan,
                )

        resolved_comparisons = (
            comparisons
            if comparisons is not None
            else analyze_case_comparisons(graph, include_peer=False)
        )

        # 2. Validate case/campaign/cutoff/budget alignment across all upstream inputs
        self._validate_stage_alignment(
            graph=graph,
            score_table=resolved_score_table,
            allocation_plan=resolved_allocation_plan,
            comparisons=resolved_comparisons,
        )

        # 3. Verify every allocation entry links to a fundable candidate and valid non-peer references
        scored_by_pair: dict[tuple[str, str], ScoredCandidate] = {
            (sc.scope_id, sc.ad_variant_id): sc for sc in resolved_score_table.scored_candidates
        }
        client_scope_ids = {se.scope.scope_id for se in graph.client.scopes}
        client_ad_ids = {ad.ad_id for ad in graph.client.ads}
        for se in graph.client.scopes:
            for de in se.deliveries:
                client_ad_ids.add(de.ad.ad_id)

        plan_allocations: list[PlanAllocationEntry] = []
        funded_pairs: set[tuple[str, str]] = set()
        collected_refs: list[EvidenceReference] = []
        scope_spend_totals: dict[str, Decimal] = {}
        auth_shared_ads: tuple[str, ...] = ()
        auth_shared_cap: Decimal | None = None
        for sc in resolved_score_table.scored_candidates:
            d = sc.candidate.directives
            if d.in_shared_cap_group and d.shared_cap_ad_ids:
                if auth_shared_ads and (
                    d.shared_cap_ad_ids != auth_shared_ads
                    or d.active_shared_cap_usd != auth_shared_cap
                ):
                    raise PlanAssemblyError(
                        f"case {req.case_id!r} declares conflicting shared spend cap directive groups "
                        f"({auth_shared_ads!r}/{auth_shared_cap} vs "
                        f"{d.shared_cap_ad_ids!r}/{d.active_shared_cap_usd})"
                    )
                auth_shared_ads = d.shared_cap_ad_ids
                auth_shared_cap = d.active_shared_cap_usd

        plan_shared_ads = resolved_allocation_plan.shared_cap_ad_ids
        plan_shared_cap = resolved_allocation_plan.active_shared_cap_usd
        if auth_shared_ads:
            if plan_shared_ads and frozenset(plan_shared_ads) != frozenset(auth_shared_ads):
                raise PlanAssemblyError(
                    f"allocation_plan shared_cap_ad_ids={plan_shared_ads!r} contradicts authoritative "
                    f"score_table shared_cap_ad_ids={auth_shared_ads!r}"
                )
            if (
                auth_shared_cap is not None
                and plan_shared_cap is not None
                and plan_shared_cap > auth_shared_cap
            ):
                raise PlanAssemblyError(
                    f"allocation_plan active_shared_cap_usd=${plan_shared_cap} loosens authoritative "
                    f"score_table active_shared_cap_usd=${auth_shared_cap}"
                )
            shared_ad_set = frozenset(auth_shared_ads)
            if auth_shared_cap is not None and plan_shared_cap is not None:
                active_shared_cap = min(auth_shared_cap, plan_shared_cap)
            else:
                active_shared_cap = auth_shared_cap if auth_shared_cap is not None else plan_shared_cap
        else:
            shared_ad_set = frozenset(plan_shared_ads)
            active_shared_cap = plan_shared_cap
        shared_spend_total = Decimal("0")

        # Always include the request and campaign brief references when present in graph.references
        for ref in graph.references:
            if (
                (ref.source_type == "marketing_request" and ref.source_id == req.case_id and ref.provenance == "request")
                or (ref.source_type == "campaign_brief" and ref.source_id == graph.campaign_brief.campaign_id and ref.provenance == "brief")
            ):
                collected_refs.append(ref)

        for alloc in resolved_allocation_plan.allocations:
            pair = (alloc.scope_id, alloc.ad_variant_id)
            if alloc.scope_id not in client_scope_ids or alloc.ad_variant_id not in client_ad_ids:
                raise PlanProvenanceError(
                    f"allocation {pair!r} does not reference a client scope/ad in graph for {req.case_id!r}"
                )
            sc = scored_by_pair.get(pair)
            if sc is None:
                raise PlanAssemblyError(
                    f"allocation {pair!r} has no matching ScoredCandidate in score_table for {req.case_id!r}"
                )
            if not sc.can_recommend_funding or sc.provenance != "client":
                raise PlanAssemblyError(
                    f"allocation {pair!r} references non-fundable candidate "
                    f"(can_recommend_funding={sc.can_recommend_funding}, provenance={sc.provenance!r})"
                )
            if alloc.allocation_usd > sc.candidate.feasible_max_spend_usd:
                raise PlanAssemblyError(
                    f"allocation {pair!r} amount ${alloc.allocation_usd} exceeds candidate "
                    f"feasible_max_spend_usd=${sc.candidate.feasible_max_spend_usd}"
                )
            if (
                sc.candidate.ad_limit_max_spend_usd is not None
                and alloc.allocation_usd > sc.candidate.ad_limit_max_spend_usd
            ):
                raise PlanAssemblyError(
                    f"allocation {pair!r} amount ${alloc.allocation_usd} exceeds ad_limit_max_spend_usd="
                    f"${sc.candidate.ad_limit_max_spend_usd}"
                )
            new_scope_total = scope_spend_totals.get(alloc.scope_id, Decimal("0")) + alloc.allocation_usd
            scope_spend_totals[alloc.scope_id] = new_scope_total
            if (
                sc.candidate.scope_max_spend_usd is not None
                and new_scope_total > sc.candidate.scope_max_spend_usd
            ):
                raise PlanAssemblyError(
                    f"cumulative allocations in scope {alloc.scope_id!r} (${new_scope_total}) exceed "
                    f"scope_max_spend_usd=${sc.candidate.scope_max_spend_usd}"
                )
            if alloc.ad_variant_id in shared_ad_set and active_shared_cap is not None:
                shared_spend_total += alloc.allocation_usd
                if shared_spend_total > active_shared_cap:
                    raise PlanAssemblyError(
                        f"cumulative allocations across active shared-cap group {sorted(shared_ad_set)!r} "
                        f"(${shared_spend_total}) exceed active_shared_cap_usd=${active_shared_cap}"
                    )
            verified_alloc_refs = _validate_non_peer_references(
                (*alloc.source_references, *sc.source_references),
                allowed_by_identity=allowed_by_identity,
                peer_identities=peer_identities,
                context=f"funded allocation {pair!r}",
            )
            if not verified_alloc_refs:
                raise PlanAssemblyError(
                    f"funded allocation {pair!r} has no verifiable source_references"
                )
            funded_pairs.add(pair)
            collected_refs.extend(verified_alloc_refs)
            plan_allocations.append(
                PlanAllocationEntry(
                    ad_variant_id=alloc.ad_variant_id,
                    scope_id=alloc.scope_id,
                    allocation_usd=alloc.allocation_usd,
                    rank=alloc.rank,
                    score_basis=alloc.score_basis,
                    score_value=alloc.score_value,
                    binding_constraints=alloc.binding_constraints,
                    bundle_option_id=alloc.bundle_option_id,
                    reason=alloc.reason,
                    source_ids=_dedupe_str([r.source_id for r in verified_alloc_refs]),
                    source_references=verified_alloc_refs,
                )
            )

        # 4. Build decision_metrics entries for every decision-relevant client placement
        selected_candidates = self._select_decision_metric_candidates(
            score_table=resolved_score_table,
            funded_pairs=funded_pairs,
        )
        decision_metrics: list[PlanDecisionMetricEntry] = []
        for sc in selected_candidates:
            pair = (sc.scope_id, sc.ad_variant_id)
            verified_metric_refs = _validate_non_peer_references(
                sc.source_references,
                allowed_by_identity=allowed_by_identity,
                peer_identities=peer_identities,
                context=f"decision metric {pair!r}",
            )
            collected_refs.extend(verified_metric_refs)
            entry = self._build_decision_metric_entry(
                sc=sc,
                funded=(pair in funded_pairs),
                request_secondary_name=req.secondary_metric,
                request_secondary_op=req.secondary_operator,
                request_secondary_limit=req.secondary_limit_pct,
                verified_refs=verified_metric_refs,
            )
            decision_metrics.append(entry)

        # 5. Build comparisons entries: completed HRO 2.3 client comparisons + optional HRO 4.3 proposals
        plan_comparisons: list[PlanComparisonEntry] = []
        analyzed_ids: list[str] = []
        for comp in sorted(resolved_comparisons.client_comparisons, key=lambda c: c.comparison_id):
            if comp.provenance != "client":
                raise PlanProvenanceError(
                    f"non-client comparison {comp.comparison_id!r} ({comp.provenance!r}) cannot enter client plan"
                )
            verified_comp_refs = _validate_non_peer_references(
                comp.source_references,
                allowed_by_identity=allowed_by_identity,
                peer_identities=peer_identities,
                context=f"analyzed comparison {comp.comparison_id!r}",
            )
            collected_refs.extend(verified_comp_refs)
            analyzed_ids.append(comp.comparison_id)
            plan_comparisons.append(
                PlanComparisonEntry(
                    status="analyzed",
                    comparison_id=comp.comparison_id,
                    arms=tuple(arm.arm_id for arm in comp.arms),
                    varied=comp.varied,
                    held_fixed=comp.held_fixed,
                    finding=comp.finding,
                    source_ids=_dedupe_str([r.source_id for r in verified_comp_refs]),
                    source_references=verified_comp_refs,
                )
            )

        for prop in proposed_comparisons:
            if prop.status != "proposed":
                raise PlanAssemblyError(
                    f"proposed_comparisons entry must have status='proposed', got {prop.status!r}"
                )
            verified_prop_refs = _validate_non_peer_references(
                prop.source_references,
                allowed_by_identity=allowed_by_identity,
                peer_identities=peer_identities,
                context="proposed comparison",
            )
            collected_refs.extend(verified_prop_refs)
            plan_comparisons.append(
                PlanComparisonEntry(
                    status="proposed",
                    comparison_id=None,
                    arms=prop.arms,
                    varied=prop.varied,
                    held_fixed=prop.held_fixed,
                    decision_rule=prop.decision_rule,
                    estimated_cost_usd=prop.estimated_cost_usd,
                    available_for_test_usd=prop.available_for_test_usd,
                    fits_budget=prop.fits_budget,
                    fits_deadline=prop.fits_deadline,
                    source_ids=_dedupe_str([r.source_id for r in verified_prop_refs]),
                    source_references=verified_prop_refs,
                )
            )

        # 6. Validate any caller-supplied HRO 4.2 creative recommendations (default empty: never fabricate)
        validated_creative_recs: list[PlanCreativeRecommendation] = []
        for rec in creative_recommendations:
            if rec.ad_variant_id is not None and rec.ad_variant_id not in client_ad_ids:
                raise PlanProvenanceError(
                    f"creative recommendation references unknown or non-client ad_variant_id={rec.ad_variant_id!r}"
                )
            verified_rec_refs = _validate_non_peer_references(
                rec.source_references,
                allowed_by_identity=allowed_by_identity,
                peer_identities=peer_identities,
                context=f"creative recommendation ({rec.ad_variant_id!r}, {rec.element!r})",
            )
            collected_refs.extend(verified_rec_refs)
            validated_creative_recs.append(
                PlanCreativeRecommendation(
                    ad_variant_id=rec.ad_variant_id,
                    element=rec.element,
                    proposed_change=rec.proposed_change,
                    reference=rec.reference,
                    evidence_status=rec.evidence_status,
                    source_ids=_dedupe_str([r.source_id for r in verified_rec_refs]),
                    source_references=verified_rec_refs,
                )
            )

        # 7. Consolidate and deduplicate all verified non-peer evidence references
        evidence_refs = consolidate_evidence_references(graph, collected_refs)

        # 8. Surface pending alternatives, excluded/gated summaries, and deterministic rationale
        creative_status: Literal["supplied", "deferred_to_hro_4_2"] = (
            "supplied" if validated_creative_recs else "deferred_to_hro_4_2"
        )
        experiments_status: Literal["supplied", "deferred_to_hro_4_3"] = (
            "supplied" if proposed_comparisons else "deferred_to_hro_4_3"
        )
        rationale_inputs, rationale_text = self._build_rationale(
            graph=graph,
            score_table=resolved_score_table,
            allocation_plan=resolved_allocation_plan,
            allocations=plan_allocations,
            decision_metrics=decision_metrics,
            analyzed_comparison_ids=tuple(analyzed_ids),
            creative_status=creative_status,
            experiments_status=experiments_status,
        )

        return CampaignPlan(
            case_id=req.case_id,
            campaign_id=req.campaign_id,
            as_of=req.as_of,
            as_of_raw=resolved_allocation_plan.as_of_raw,
            objective=req.objective,
            allocation_mode=resolved_allocation_plan.allocation_mode,
            budget_usd=resolved_allocation_plan.budget_usd,
            total_allocated_usd=resolved_allocation_plan.total_allocated_usd,
            unallocated_budget_usd=resolved_allocation_plan.unallocated_budget_usd,
            allocations=tuple(plan_allocations),
            decision_metrics=tuple(decision_metrics),
            creative_recommendations=tuple(validated_creative_recs),
            comparisons=tuple(plan_comparisons),
            evidence_refs=evidence_refs,
            rationale_inputs=rationale_inputs,
            rationale=rationale_text,
            creative_recommendations_status=creative_status,
            proposed_experiments_status=experiments_status,
            peer_benchmarks=resolved_allocation_plan.peer_benchmarks,
            creative_catalog=creative_catalog,
        )

    def render_plan(self, plan: CampaignPlan) -> dict[str, object]:
        """Render an immutable ``CampaignPlan`` to the official 8-column output dictionary."""
        return plan.render_output_row()

    # ------------------------------------------------------------------
    # Internal validation & construction helpers
    # ------------------------------------------------------------------

    def _validate_stage_alignment(
        self,
        *,
        graph: EvidenceGraph,
        score_table: CaseScoreTable,
        allocation_plan: CaseAllocationPlan,
        comparisons: CaseComparisons,
    ) -> None:
        req = graph.request
        for stage_name, stage_case_id, stage_campaign_id, stage_as_of in (
            ("score_table", score_table.case_id, score_table.campaign_id, score_table.as_of),
            ("allocation_plan", allocation_plan.case_id, allocation_plan.campaign_id, allocation_plan.as_of),
            ("comparisons", comparisons.case_id, comparisons.campaign_id, comparisons.as_of),
        ):
            if stage_case_id != req.case_id or stage_campaign_id != req.campaign_id:
                raise PlanProvenanceError(
                    f"{stage_name} ({stage_case_id!r}, {stage_campaign_id!r}) does not match "
                    f"graph ({req.case_id!r}, {req.campaign_id!r})"
                )
            if stage_as_of != req.as_of:
                raise PlanAssemblyError(
                    f"{stage_name} as_of={stage_as_of} does not match graph as_of={req.as_of}"
                )
        if score_table.budget_usd != req.budget_usd or allocation_plan.budget_usd != req.budget_usd:
            raise PlanAssemblyError(
                f"budget mismatch for {req.case_id!r}: request={req.budget_usd}, "
                f"score_table={score_table.budget_usd}, allocation_plan={allocation_plan.budget_usd}"
            )
        if score_table.objective != req.objective or allocation_plan.objective != req.objective:
            raise PlanAssemblyError(
                f"objective mismatch for {req.case_id!r}: request={req.objective!r}, "
                f"score_table={score_table.objective!r}, allocation_plan={allocation_plan.objective!r}"
            )

    def _select_decision_metric_candidates(
        self,
        *,
        score_table: CaseScoreTable,
        funded_pairs: set[tuple[str, str]],
    ) -> tuple[ScoredCandidate, ...]:
        """Select every client placement that affects the decision in canonical order."""
        selected: list[ScoredCandidate] = []
        for sc in score_table.scored_candidates:
            pair = (sc.scope_id, sc.ad_variant_id)
            cand = sc.candidate
            is_funded = pair in funded_pairs
            has_evidence = bool(cand.delivery_ids) or cand.primary_metric is not None or cand.secondary_metric is not None
            is_decision_relevant = (
                is_funded
                or sc.can_recommend_funding
                or cand.disposition in ("supported", "unsupported")
                or has_evidence
                or bool(sc.objective_gate_reasons)
                or bool(cand.comparisons)
            )
            if is_decision_relevant:
                selected.append(sc)

        if not selected and score_table.scored_candidates:
            selected = list(score_table.scored_candidates)

        def _order_key(sc: ScoredCandidate) -> tuple[int, int, int, str, str]:
            pair = (sc.scope_id, sc.ad_variant_id)
            if pair in funded_pairs:
                tier = 0
            elif sc.can_recommend_funding:
                tier = 1
            elif sc.disposition == "unsupported":
                tier = 2
            else:
                tier = 3
            rank_key = sc.rank if sc.rank is not None else 10**9
            return (tier, rank_key, 0 if sc.candidate.delivery_ids else 1, sc.scope_id, sc.ad_variant_id)

        selected.sort(key=_order_key)
        return tuple(selected)

    def _build_decision_metric_entry(
        self,
        *,
        sc: ScoredCandidate,
        funded: bool,
        request_secondary_name: str,
        request_secondary_op: SecondaryOperator,
        request_secondary_limit: Decimal,
        verified_refs: tuple[EvidenceReference, ...],
    ) -> PlanDecisionMetricEntry:
        cand = sc.candidate

        # Observed primary metric (always derived from HRO 2.1/3.1 observed evidence)
        if cand.primary_metric is not None:
            observed_primary = PlanMetricValue(
                name=cand.primary_metric.name,
                value=cand.primary_metric.value,
                unit=cand.primary_metric.unit,
                status=cand.primary_metric.status,
                is_projected=False,
            )
        else:
            observed_primary = PlanMetricValue(
                name=sc.objective,
                value=None,
                unit=_unit_for_objective(sc.objective),
                status="unavailable",
                is_projected=False,
            )

        # Active decision primary metric: preserve projected status explicitly when HRO 3.2 scored by permitted forecast
        if sc.score_basis == "projected":
            proj_result = sc.projected_metric or sc.projected_outcomes
            if proj_result is not None and proj_result.status == "projected":
                active_primary = PlanMetricValue(
                    name=sc.objective,
                    value=proj_result.value,
                    unit=proj_result.unit,
                    status="projected",
                    is_projected=True,
                )
            else:
                active_primary = observed_primary
        else:
            active_primary = observed_primary

        # Secondary metric and limit check
        if cand.secondary_metric is not None:
            sm = cand.secondary_metric
            if sm.meets_limit is not None:
                effective_meets_limit: bool | None = sm.meets_limit
            elif sc.secondary_limit_passed is True and sc.secondary_satisfied_by_worst_case_bound is True:
                effective_meets_limit = True
            else:
                effective_meets_limit = None
            secondary = PlanSecondaryMetricValue(
                name=sm.name,
                value=sm.value,
                unit=sm.unit,
                status=sm.status,
                operator=sm.operator,
                limit=sm.limit_pct,
                meets_limit=effective_meets_limit,
                numerator=sm.numerator,
                denominator=sm.denominator,
            )
        else:
            secondary = PlanSecondaryMetricValue(
                name=request_secondary_name,
                value=None,
                unit="percent",
                status="unavailable",
                operator=request_secondary_op,
                limit=request_secondary_limit,
                meets_limit=None,
                numerator=None,
                denominator=None,
            )

        return PlanDecisionMetricEntry(
            ad_variant_id=sc.ad_variant_id,
            scope_id=sc.scope_id,
            funded=funded,
            disposition=cand.disposition,
            spend_usd=cand.spend_usd,
            qualifying_outcomes=cand.qualifying_outcomes,
            primary=active_primary,
            secondary=secondary,
            observed_primary=observed_primary if active_primary.is_projected else None,
            source_ids=_dedupe_str([r.source_id for r in verified_refs]),
            source_references=verified_refs,
        )

    def _build_rationale(
        self,
        *,
        graph: EvidenceGraph,
        score_table: CaseScoreTable,
        allocation_plan: CaseAllocationPlan,
        allocations: Sequence[PlanAllocationEntry],
        decision_metrics: Sequence[PlanDecisionMetricEntry],
        analyzed_comparison_ids: tuple[str, ...],
        creative_status: Literal["supplied", "deferred_to_hro_4_2"],
        experiments_status: Literal["supplied", "deferred_to_hro_4_3"],
    ) -> tuple[PlanRationaleInputs, str]:
        req = graph.request
        metrics_by_pair = {(m.scope_id, m.ad_variant_id): m for m in decision_metrics}

        funded_summaries: list[str] = []
        for alloc in allocations:
            dm = metrics_by_pair[(alloc.scope_id, alloc.ad_variant_id)]
            funded_summaries.append(
                f"{alloc.ad_variant_id} in {alloc.scope_id} ({_format_usd(alloc.allocation_usd)}; "
                f"{_format_metric_brief(dm.primary)}; {_format_secondary_brief(dm.secondary)})"
            )

        pending_alternatives: list[PendingAlternativeSummary] = []
        excluded_summaries: list[str] = []
        funded_pairs = {(a.scope_id, a.ad_variant_id) for a in allocations}

        for sc in score_table.scored_candidates:
            pair = (sc.scope_id, sc.ad_variant_id)
            if pair in funded_pairs:
                continue
            cand = sc.candidate
            p_status: MetricStatus = cand.primary_metric.status if cand.primary_metric else "unavailable"
            s_status: MetricStatus = cand.secondary_metric.status if cand.secondary_metric else "unavailable"
            reason_codes = _dedupe_str(
                [
                    *(r.code for r in sc.objective_gate_reasons),
                    *(r.code for r in cand.holdout_reasons),
                    *(r.code for r in cand.rejection_reasons),
                ]
            )
            if p_status == "pending" or s_status == "pending" or cand.evidence_quality.has_pending_evidence:
                pending_alternatives.append(
                    PendingAlternativeSummary(
                        scope_id=sc.scope_id,
                        ad_variant_id=sc.ad_variant_id,
                        disposition=cand.disposition,
                        primary_status=p_status,
                        secondary_status=s_status,
                        reasons=reason_codes or ("pending_evidence",),
                        source_ids=metrics_by_pair[pair].source_ids if pair in metrics_by_pair else (),
                    )
                )
            elif not sc.can_recommend_funding and reason_codes:
                excluded_summaries.append(
                    f"{sc.ad_variant_id} in {sc.scope_id} excluded ({', '.join(reason_codes)})"
                )

        pending_alternatives.sort(key=lambda item: (item.scope_id, item.ad_variant_id))

        rationale_inputs = PlanRationaleInputs(
            objective=req.objective,
            budget_usd=allocation_plan.budget_usd,
            total_allocated_usd=allocation_plan.total_allocated_usd,
            unallocated_budget_usd=allocation_plan.unallocated_budget_usd,
            allocation_mode=allocation_plan.allocation_mode,
            funded_summaries=tuple(funded_summaries),
            unallocated_reason=allocation_plan.unallocated_reason,
            pending_alternatives=tuple(pending_alternatives),
            excluded_or_gated_summaries=tuple(excluded_summaries),
            analyzed_comparison_ids=analyzed_comparison_ids,
            binding_constraints=allocation_plan.binding_constraints,
            creative_recommendations_status=creative_status,
            proposed_experiments_status=experiments_status,
        )

        # Render concise, strictly evidence-grounded rationale string
        sentences: list[str] = []
        if allocations:
            sentences.append(
                f"To optimize {req.objective} while keeping {req.secondary_metric} "
                f"{req.secondary_operator} {_serialize_number(req.secondary_limit_pct)}%, "
                f"allocate {_format_usd(allocation_plan.total_allocated_usd)} of "
                f"{_format_usd(allocation_plan.budget_usd)} across: "
                + "; ".join(funded_summaries)
                + "."
            )
            if allocation_plan.allocation_mode == "fixed_bundle_exact" and allocation_plan.rollout_projected_outcomes is not None:
                sentences.append(
                    f"Selected fixed non-proratable option(s) project "
                    f"{allocation_plan.rollout_projected_outcomes} qualifying outcomes with a combined "
                    f"{req.secondary_metric} of {allocation_plan.rollout_combined_secondary_rate_pct}%."
                )
        else:
            zero_reason = (
                allocation_plan.unallocated_reason
                or score_table.zero_fundable_candidates_reason
                or "No eligible candidate satisfied the objective and secondary limit with usable evidence."
            )
            sentences.append(
                f"Hold the full {_format_usd(allocation_plan.budget_usd)} budget unallocated for "
                f"{req.objective} ({req.secondary_metric} {req.secondary_operator} "
                f"{_serialize_number(req.secondary_limit_pct)}%): {zero_reason}"
            )

        if allocations and allocation_plan.unallocated_budget_usd > 0:
            sentences.append(
                allocation_plan.unallocated_reason
                or f"Leave {_format_usd(allocation_plan.unallocated_budget_usd)} unallocated due to active spend caps."
            )

        if pending_alternatives:
            pending_labels = ", ".join(
                f"{item.ad_variant_id} in {item.scope_id} "
                f"(primary={item.primary_status}, secondary={item.secondary_status})"
                for item in pending_alternatives[:4]
            )
            if len(pending_alternatives) > 4:
                pending_labels += f", and {len(pending_alternatives) - 4} more"
            sentences.append(f"Pending alternatives held out as of {allocation_plan.as_of_raw}: {pending_labels}.")

        if analyzed_comparison_ids:
            sentences.append(
                f"Completed client comparison(s) incorporated: {', '.join(analyzed_comparison_ids)}."
            )

        return rationale_inputs, " ".join(sentences)


def build_campaign_plan(
    graph: EvidenceGraph,
    *,
    candidate_table: CaseCandidateTable | None = None,
    score_table: CaseScoreTable | None = None,
    allocation_plan: CaseAllocationPlan | None = None,
    comparisons: CaseComparisons | None = None,
    creative_recommendations: Sequence[PlanCreativeRecommendation] = (),
    proposed_comparisons: Sequence[PlanComparisonEntry] = (),
    creative_catalog: CreativeCatalog | None = None,
    include_peer_benchmarks: bool = True,
    include_undelivered_campaign_ads: bool = False,
    fixed_booking_plan: FixedBookingPlan | None = None,
) -> CampaignPlan:
    """Convenience entry point to assemble a verified ``CampaignPlan``."""
    return CampaignPlanner().build_plan(
        graph,
        candidate_table=candidate_table,
        score_table=score_table,
        allocation_plan=allocation_plan,
        comparisons=comparisons,
        creative_recommendations=creative_recommendations,
        proposed_comparisons=proposed_comparisons,
        creative_catalog=creative_catalog,
        include_peer_benchmarks=include_peer_benchmarks,
        include_undelivered_campaign_ads=include_undelivered_campaign_ads,
        fixed_booking_plan=fixed_booking_plan,
    )


def render_campaign_plan(plan: CampaignPlan) -> dict[str, object]:
    """Render an immutable ``CampaignPlan`` to the 8-column output-contract dictionary."""
    return plan.render_output_row()


def render_campaign_plan_csv_fields(plan: CampaignPlan) -> dict[str, str]:
    """Render an immutable ``CampaignPlan`` to compact deterministic CSV field strings."""
    return plan.render_output_csv_fields()


def validate_and_render_campaign_plan(
    plan: CampaignPlan,
    graph: EvidenceGraph,
    *,
    allocation_plan: CaseAllocationPlan | None = None,
    fixed_booking_plan: FixedBookingPlan | None = None,
    include_peer_benchmarks: bool = True,
    include_undelivered_campaign_ads: bool = False,
    allow_mechanical_repairs: bool = True,
) -> tuple[Any, dict[str, object]]:
    """Run HRO 3.5 semantic validation before rendering the 8-column output dict.

    Raises ``PlanValidationError`` if any semantic violation is detected so
    invalid plans can never proceed to output serialization.
    """
    from .validate import validate_campaign_plan

    result = validate_campaign_plan(
        plan,
        graph,
        allocation_plan=allocation_plan,
        fixed_booking_plan=fixed_booking_plan,
        include_peer_benchmarks=include_peer_benchmarks,
        include_undelivered_campaign_ads=include_undelivered_campaign_ads,
        allow_mechanical_repairs=allow_mechanical_repairs,
        raise_on_error=True,
    )
    assert result.validated_plan is not None
    return result, result.validated_plan.render_output_row()


def validate_and_render_campaign_plan_csv_fields(
    plan: CampaignPlan,
    graph: EvidenceGraph,
    *,
    allocation_plan: CaseAllocationPlan | None = None,
    fixed_booking_plan: FixedBookingPlan | None = None,
    include_peer_benchmarks: bool = True,
    include_undelivered_campaign_ads: bool = False,
    allow_mechanical_repairs: bool = True,
) -> tuple[Any, dict[str, str]]:
    """Run HRO 3.5 semantic validation before rendering compact CSV cells for HRO 6.1.

    Raises ``PlanValidationError`` on any semantic violation; returns both the
    ``PlanValidationResult`` (with diagnostics/repairs) and the validated CSV
    field dictionary.
    """
    from .validate import validate_campaign_plan

    result = validate_campaign_plan(
        plan,
        graph,
        allocation_plan=allocation_plan,
        fixed_booking_plan=fixed_booking_plan,
        include_peer_benchmarks=include_peer_benchmarks,
        include_undelivered_campaign_ads=include_undelivered_campaign_ads,
        allow_mechanical_repairs=allow_mechanical_repairs,
        raise_on_error=True,
    )
    assert result.validated_plan is not None
    return result, result.validated_plan.render_output_csv_fields()
