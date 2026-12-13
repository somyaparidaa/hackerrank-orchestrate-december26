"""Deterministic constrained budget allocator for campaign rollout decisions.

HRO 3.3 converts HRO 3.1 candidate tables and HRO 3.2 objective-scored tables
into valid rollout budget allocations while intentionally retaining unsupported
or infeasible funds as unallocated.

Financial invariants enforced on every plan:
- ``sum(allocation.allocation_usd for allocation in plan.allocations)
  + plan.unallocated_budget_usd == plan.budget_usd`` (exact ``Decimal``).
- Experiment/test costs are never subtracted from ``unallocated_budget_usd``.
- No allocation may violate total budget, scope caps, ad caps, remaining
  capacities, active dated shared caps, indivisible booking blocks, fixed
  bundle atomicity/overlap/secondary rules, or non-fundable exclusions.
- Peer benchmarks are never fundable.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, fields, is_dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Mapping, Sequence

from .candidates import CaseCandidateTable, derive_funding_candidates
from .comparisons import PeerBenchmarkAssessment
from .evidence import EvidenceGraph
from .metrics import round_metric
from .models import Objective, SecondaryOperator
from .provenance import EvidenceReference
from .scoring import CaseScoreTable, ScoreBasis, ScoredCandidate, score_candidates


AllocationMode = Literal[
    "zero_allocation",
    "continuous_ranked",
    "single_indivisible_block",
    "multi_block_exact",
    "fixed_bundle_exact",
]
CandidateAllocationOutcome = Literal[
    "funded",
    "partially_funded",
    "unfunded_constraint",
    "unfunded_not_selected",
    "excluded_non_fundable",
]


class AllocationError(ValueError):
    """Base error raised when allocation inputs or invariants are invalid."""


class AllocationProvenanceError(AllocationError):
    """Raised when peer or cross-case records attempt to enter rollout funding."""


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


def _serialize_usd(amount: Decimal) -> int | float:
    if amount == amount.to_integral_value():
        return int(amount)
    return float(amount)


# ---------------------------------------------------------------------------
# Immutable fixed-bundle & allocation domain models
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FixedBundleLeg:
    """One atomic placement leg inside a fixed non-proratable booking option."""

    scope_id: str
    ad_variant_id: str
    spend_usd: Decimal
    projected_outcomes: int
    secondary_numerator: int
    secondary_denominator: int
    market_label: str | None = None

    def __post_init__(self) -> None:
        if not self.spend_usd.is_finite() or self.spend_usd <= 0:
            raise AllocationError(f"bundle leg spend_usd must be positive finite, got {self.spend_usd!r}")
        if self.projected_outcomes < 0:
            raise AllocationError(f"bundle leg projected_outcomes must be >= 0, got {self.projected_outcomes!r}")
        if self.secondary_numerator < 0 or self.secondary_denominator <= 0:
            raise AllocationError(
                f"bundle leg secondary counts invalid: {self.secondary_numerator}/{self.secondary_denominator}"
            )
        if self.secondary_numerator > self.secondary_denominator:
            raise AllocationError(
                f"bundle leg secondary numerator exceeds denominator: {self.secondary_numerator}/{self.secondary_denominator}"
            )


@dataclass(frozen=True, slots=True)
class FixedBookingOption:
    """One non-proratable standalone or multi-leg bundle booking option."""

    option_id: str
    label: str
    legs: tuple[FixedBundleLeg, ...]
    overlaps_option_ids: tuple[str, ...] = ()
    max_selections: int = 1

    def __post_init__(self) -> None:
        if not self.legs:
            raise AllocationError(f"fixed booking option {self.option_id!r} must have at least one leg")
        if self.max_selections < 1:
            raise AllocationError(f"max_selections must be >= 1, got {self.max_selections!r}")

    @property
    def total_spend_usd(self) -> Decimal:
        return sum((leg.spend_usd for leg in self.legs), Decimal("0"))

    @property
    def total_projected_outcomes(self) -> int:
        return sum(leg.projected_outcomes for leg in self.legs)

    @property
    def total_secondary_numerator(self) -> int:
        return sum(leg.secondary_numerator for leg in self.legs)

    @property
    def total_secondary_denominator(self) -> int:
        return sum(leg.secondary_denominator for leg in self.legs)


@dataclass(frozen=True, slots=True)
class FixedBookingPlan:
    """Parsed or caller-supplied combinatorial fixed-booking specification."""

    options: tuple[FixedBookingOption, ...]
    combined_secondary_operator: SecondaryOperator
    combined_secondary_limit_pct: Decimal
    per_market_secondary_operator: SecondaryOperator | None = None
    per_market_secondary_limit_pct: Decimal | None = None
    source_id: str = ""
    raw_text: str = ""


@dataclass(frozen=True, slots=True)
class BudgetAllocation:
    """One recommended rollout placement allocation with provenance and constraints."""

    scope_id: str
    ad_variant_id: str
    allocation_usd: Decimal
    rank: int | None
    score_basis: ScoreBasis
    score_value: Decimal | None
    indivisible_block_applied: bool
    bundle_option_id: str | None
    binding_constraints: tuple[str, ...]
    reason: str
    source_ids: tuple[str, ...]
    source_references: tuple[EvidenceReference, ...]

    def to_output_dict(self) -> dict[str, object]:
        """Serialize to one element of ``allocations_json``."""
        return {
            "ad_variant_id": self.ad_variant_id,
            "scope": {"scope_id": self.scope_id},
            "allocation_usd": _serialize_usd(self.allocation_usd),
        }

    def to_trace_dict(self) -> dict[str, object]:
        return _to_primitive(self)


@dataclass(frozen=True, slots=True)
class CandidateAllocationDecision:
    """Audit explanation of why every candidate was funded, partial, or unfunded."""

    scope_id: str
    ad_variant_id: str
    rank: int | None
    outcome: CandidateAllocationOutcome
    allocated_usd: Decimal
    feasible_max_spend_usd: Decimal
    binding_constraints: tuple[str, ...]
    reason: str
    source_ids: tuple[str, ...]
    source_references: tuple[EvidenceReference, ...]

    def to_trace_dict(self) -> dict[str, object]:
        return _to_primitive(self)


@dataclass(frozen=True, slots=True)
class CaseAllocationPlan:
    """Complete, invariant-checked rollout budget allocation plan for one case."""

    case_id: str
    campaign_id: str
    as_of: date
    as_of_raw: str
    objective: Objective
    allocation_mode: AllocationMode
    budget_usd: Decimal
    total_allocated_usd: Decimal
    unallocated_budget_usd: Decimal
    allocations: tuple[BudgetAllocation, ...]
    decisions: tuple[CandidateAllocationDecision, ...]
    binding_constraints: tuple[str, ...]
    selected_bundle_option_ids: tuple[str, ...]
    shared_cap_ad_ids: tuple[str, ...]
    active_shared_cap_usd: Decimal | None
    shared_cap_used_usd: Decimal
    rollout_projected_outcomes: int | None
    rollout_combined_secondary_numerator: int | None
    rollout_combined_secondary_denominator: int | None
    rollout_combined_secondary_rate_pct: Decimal | None
    unallocated_reason: str | None
    peer_benchmarks: tuple[PeerBenchmarkAssessment, ...]
    source_ids: tuple[str, ...]
    source_references: tuple[EvidenceReference, ...]

    def __post_init__(self) -> None:
        alloc_sum = sum((a.allocation_usd for a in self.allocations), Decimal("0"))
        if alloc_sum != self.total_allocated_usd:
            raise AllocationError(
                f"total_allocated_usd={self.total_allocated_usd} != sum(allocations)={alloc_sum}"
            )
        if self.total_allocated_usd + self.unallocated_budget_usd != self.budget_usd:
            raise AllocationError(
                f"budget invariant violated: {self.total_allocated_usd} + "
                f"{self.unallocated_budget_usd} != {self.budget_usd}"
            )
        if self.total_allocated_usd < 0 or self.unallocated_budget_usd < 0:
            raise AllocationError(
                f"negative allocation/unallocated budget: allocated={self.total_allocated_usd}, "
                f"unallocated={self.unallocated_budget_usd}"
            )

    def to_allocations_json_list(self) -> list[dict[str, object]]:
        """Return the ``allocations_json`` array of objects."""
        return [item.to_output_dict() for item in self.allocations]

    def for_pair(self, scope_id: str, ad_variant_id: str) -> BudgetAllocation | None:
        for item in self.allocations:
            if item.scope_id == scope_id and item.ad_variant_id == ad_variant_id:
                return item
        return None

    def to_trace_dict(self) -> dict[str, object]:
        return _to_primitive(self)

    def to_trace_json(self) -> str:
        return json.dumps(self.to_trace_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


# ---------------------------------------------------------------------------
# Deterministic parser for fixed combinatorial booking plans (e.g. case_293, case_442)
# ---------------------------------------------------------------------------

_STANDALONE_OPT_RE = re.compile(
    r"([A-Z][A-Za-z0-9\s\-]+?):\s*spend\s+\$([0-9]+(?:\.[0-9]+)?)\s+on\s+(ad_\d+)\s+in\s+"
    r"([A-Z][A-Za-z\s\-]+?)\s+for\s+(\d+)\s+qualifying\s+\w+\s+from\s+(\d+)\s+\w+\s+with\s+"
    r"(\d+)\s+expected\s+\w+\.",
    re.IGNORECASE,
)
_BUNDLE_HEADER_RE = re.compile(
    r"([A-Z][A-Za-z0-9\s\-]*bundle):\s*spend\s+\$([0-9]+(?:\.[0-9]+)?)\s+on\s+([A-Z][A-Za-z\s\-]+?)\s+"
    r"(ad_\d+)\s+for\s+(\d+)\s+qualifying\s+\w+\s+and\s+\$([0-9]+(?:\.[0-9]+)?)\s+on\s+"
    r"([A-Z][A-Za-z\s\-]+?)\s+(ad_\d+)\s+for\s+(\d+)\.",
    re.IGNORECASE,
)
_BUNDLE_SEC_RE = re.compile(
    r"bundle\s+projects\s+(\d+)\s+\w+\s+from\s+(\d+)\s+([A-Z][A-Za-z\s\-]+?)\s+\w+\s+and\s+"
    r"(\d+)\s+from\s+(\d+)\s+([A-Z][A-Za-z\s\-]+?)\s+\w+\.",
    re.IGNORECASE,
)
_PER_MARKET_CAP_RE = re.compile(
    r"(\d+(?:\.\d+)?)%\s+[a-z\-]+\s+cap\s+in\s+every\s+funded\s+market",
    re.IGNORECASE,
)


def _find_fundable_scope_for_region_ad(
    score_table: CaseScoreTable,
    *,
    region: str,
    ad_id: str,
) -> ScoredCandidate | None:
    target = region.strip().lower()
    matches = [
        sc
        for sc in score_table.fundable_candidates
        if sc.ad_variant_id == ad_id
        and sc.candidate.scope_region is not None
        and sc.candidate.scope_region.strip().lower() == target
    ]
    if len(matches) == 1:
        return matches[0]
    return None


def parse_fixed_booking_plan(
    score_table: CaseScoreTable,
    raw_question: str,
) -> FixedBookingPlan | None:
    """Deterministically parse fixed non-proratable combinatorial booking options."""
    lowered = raw_question.lower()
    if "fixed booking options" not in lowered and "cannot be prorated" not in lowered:
        return None

    standalone_matches = list(_STANDALONE_OPT_RE.finditer(raw_question))
    bundle_match = _BUNDLE_HEADER_RE.search(raw_question)
    bundle_sec_match = _BUNDLE_SEC_RE.search(raw_question)
    if not standalone_matches and bundle_match is None:
        return None
    if bundle_match is not None and bundle_sec_match is None:
        return None

    options: list[FixedBookingOption] = []
    standalone_ids: list[str] = []

    for idx, m in enumerate(standalone_matches, start=1):
        label = m.group(1).strip()
        spend = Decimal(m.group(2))
        ad_id = m.group(3)
        region = m.group(4).strip()
        outcomes = int(m.group(5))
        denom = int(m.group(6))
        numer = int(m.group(7))
        cand = _find_fundable_scope_for_region_ad(score_table, region=region, ad_id=ad_id)
        if cand is None:
            # Exclude option whose leg is non-fundable/unavailable while preserving valid options.
            continue
        opt_id = f"option_{idx}_{re.sub(r'[^a-z0-9]+', '_', label.lower()).strip('_')}"
        standalone_ids.append(opt_id)
        options.append(
            FixedBookingOption(
                option_id=opt_id,
                label=label,
                legs=(
                    FixedBundleLeg(
                        scope_id=cand.scope_id,
                        ad_variant_id=ad_id,
                        spend_usd=spend,
                        projected_outcomes=outcomes,
                        secondary_numerator=numer,
                        secondary_denominator=denom,
                        market_label=region,
                    ),
                ),
            )
        )

    bundle_overlaps_standalone = "bundle overlaps both standalone buys" in lowered or (
        "bundle overlaps" in lowered and "standalone" in lowered
    )

    if bundle_match is not None and bundle_sec_match is not None:
        b_label = bundle_match.group(1).strip()
        s1, reg1, ad1, out1 = (
            Decimal(bundle_match.group(2)),
            bundle_match.group(3).strip(),
            bundle_match.group(4),
            int(bundle_match.group(5)),
        )
        s2, reg2, ad2, out2 = (
            Decimal(bundle_match.group(6)),
            bundle_match.group(7).strip(),
            bundle_match.group(8),
            int(bundle_match.group(9)),
        )
        n1, d1, sreg1 = int(bundle_sec_match.group(1)), int(bundle_sec_match.group(2)), bundle_sec_match.group(3).strip().lower()
        n2, d2, sreg2 = int(bundle_sec_match.group(4)), int(bundle_sec_match.group(5)), bundle_sec_match.group(6).strip().lower()
        sec_by_reg = {sreg1: (n1, d1), sreg2: (n2, d2)}

        if reg1.lower() not in sec_by_reg or reg2.lower() not in sec_by_reg:
            return None

        c1 = _find_fundable_scope_for_region_ad(score_table, region=reg1, ad_id=ad1)
        c2 = _find_fundable_scope_for_region_ad(score_table, region=reg2, ad_id=ad2)
        if c1 is not None and c2 is not None:
            b_id = f"option_{len(options) + 1}_{re.sub(r'[^a-z0-9]+', '_', b_label.lower()).strip('_')}"
            overlaps = tuple(standalone_ids) if bundle_overlaps_standalone else ()
            if bundle_overlaps_standalone:
                # Make overlap symmetric on standalone options as well
                options = [
                    FixedBookingOption(
                        option_id=o.option_id,
                        label=o.label,
                        legs=o.legs,
                        overlaps_option_ids=_dedupe_str((*o.overlaps_option_ids, b_id)),
                        max_selections=o.max_selections,
                    )
                    for o in options
                ]
            options.append(
                FixedBookingOption(
                    option_id=b_id,
                    label=b_label,
                    legs=(
                        FixedBundleLeg(
                            scope_id=c1.scope_id,
                            ad_variant_id=ad1,
                            spend_usd=s1,
                            projected_outcomes=out1,
                            secondary_numerator=sec_by_reg[reg1.lower()][0],
                            secondary_denominator=sec_by_reg[reg1.lower()][1],
                            market_label=reg1,
                        ),
                        FixedBundleLeg(
                            scope_id=c2.scope_id,
                            ad_variant_id=ad2,
                            spend_usd=s2,
                            projected_outcomes=out2,
                            secondary_numerator=sec_by_reg[reg2.lower()][0],
                            secondary_denominator=sec_by_reg[reg2.lower()][1],
                            market_label=reg2,
                        ),
                    ),
                    overlaps_option_ids=overlaps,
                )
            )

    m_pm = _PER_MARKET_CAP_RE.search(raw_question)
    pm_limit = Decimal(m_pm.group(1)) if m_pm is not None else None
    pm_op: SecondaryOperator | None = "<=" if pm_limit is not None else None

    return FixedBookingPlan(
        options=tuple(options),
        combined_secondary_operator=score_table.secondary_operator,
        combined_secondary_limit_pct=score_table.secondary_limit_pct,
        per_market_secondary_operator=pm_op,
        per_market_secondary_limit_pct=pm_limit,
        source_id=score_table.case_id,
        raw_text=raw_question,
    )


# ---------------------------------------------------------------------------
# Exact secondary-rate helper
# ---------------------------------------------------------------------------


def _rate_meets_limit(
    numerator: int,
    denominator: int,
    operator: SecondaryOperator,
    limit_pct: Decimal,
) -> tuple[bool, Decimal, Decimal]:
    """Return ``(passes, exact_rate_pct, headroom_pct)`` using exact Decimal math."""
    exact_rate = (Decimal(numerator) * Decimal("100")) / Decimal(denominator)
    if operator == "<=":
        return (exact_rate <= limit_pct), exact_rate, (limit_pct - exact_rate)
    return (exact_rate >= limit_pct), exact_rate, (exact_rate - limit_pct)


# ---------------------------------------------------------------------------
# Budget allocator
# ---------------------------------------------------------------------------


class BudgetAllocator:
    """Deterministic constrained rollout budget allocator."""

    def allocate(
        self,
        score_table: CaseScoreTable,
        *,
        fixed_booking_plan: FixedBookingPlan | None = None,
    ) -> CaseAllocationPlan:
        """Allocate rollout budget across fundable candidates under all constraints."""
        # Validate peer isolation
        for pb in score_table.peer_benchmarks:
            if pb.provenance != "peer" or pb.can_drive_funding_decision is not False:
                raise AllocationProvenanceError(
                    f"peer benchmark {pb.delivery_id!r} violated non-fundable peer invariant"
                )
        for item in score_table.scored_candidates:
            if item.provenance != "client":
                raise AllocationProvenanceError(
                    f"scored candidate ({item.scope_id!r}, {item.ad_variant_id!r}) has non-client provenance"
                )
            if item.case_id != score_table.case_id or item.campaign_id != score_table.campaign_id:
                raise AllocationProvenanceError(
                    f"scored candidate ({item.case_id!r}, {item.campaign_id!r}) does not match "
                    f"score_table ({score_table.case_id!r}, {score_table.campaign_id!r})"
                )

        budget = score_table.budget_usd
        if not budget.is_finite() or budget < 0:
            raise AllocationError(f"budget_usd must be non-negative finite, got {budget!r}")

        # Fail closed if the request declares custom fixed booking options but no FixedBookingPlan was supplied.
        effective_bundle_plan = fixed_booking_plan
        if effective_bundle_plan is None and self._has_custom_fixed_booking_warning(score_table):
            raise AllocationError(
                f"case {score_table.case_id!r} specifies custom_fixed_booking_options, "
                "which requires a parsed FixedBookingPlan (pass fixed_booking_plan to "
                "allocate_budget() or use allocate_from_table() / allocate_case_graph()); "
                "refusing to fall back to continuous_ranked allocation."
            )

        fundable = score_table.fundable_candidates
        if budget == 0 or not fundable:
            return self._build_zero_plan(
                score_table=score_table,
                reason=(
                    "Remaining request budget is $0; no rollout funding is feasible."
                    if budget == 0
                    else (
                        score_table.zero_fundable_candidates_reason
                        or "No fundable candidates remain after eligibility and objective scoring."
                    )
                ),
            )

        # Extract shared-cap group & max_blocks_to_book from fundable candidate directives
        shared_cap_ads, active_shared_cap, max_blocks_to_book = self._extract_case_constraints(
            score_table
        )

        if effective_bundle_plan is not None:
            return self._allocate_fixed_bundles(
                score_table=score_table,
                bundle_plan=effective_bundle_plan,
                shared_cap_ads=shared_cap_ads,
                active_shared_cap=active_shared_cap,
            )

        # Check indivisible block regime
        has_indivisible = any(
            sc.candidate.indivisible_block_usd is not None for sc in fundable
        )
        if max_blocks_to_book == 1 and has_indivisible:
            return self._allocate_single_indivisible_block(
                score_table=score_table,
                shared_cap_ads=shared_cap_ads,
                active_shared_cap=active_shared_cap,
            )
        if has_indivisible and all(sc.candidate.indivisible_block_usd is not None for sc in fundable):
            return self._allocate_multi_block_exact(
                score_table=score_table,
                shared_cap_ads=shared_cap_ads,
                active_shared_cap=active_shared_cap,
                max_blocks_to_book=max_blocks_to_book,
            )

        return self._allocate_continuous_ranked(
            score_table=score_table,
            shared_cap_ads=shared_cap_ads,
            active_shared_cap=active_shared_cap,
        )

    def allocate_from_table(
        self,
        candidate_table: CaseCandidateTable,
        *,
        fixed_booking_plan: FixedBookingPlan | None = None,
    ) -> CaseAllocationPlan:
        """Score a ``CaseCandidateTable`` and allocate rollout budget."""
        score_table = score_candidates(candidate_table)
        has_custom_bundles = any(
            w.code == "custom_fixed_booking_options" for w in candidate_table.directive_spec.warnings
        )
        plan = fixed_booking_plan
        if plan is None and has_custom_bundles:
            plan = parse_fixed_booking_plan(score_table, candidate_table.directive_spec.raw_question)
            if plan is None:
                raise AllocationError(
                    f"case {candidate_table.case_id!r} specifies custom_fixed_booking_options "
                    "but fixed booking options could not be parsed from the request question; "
                    "refusing to fall back to continuous_ranked allocation."
                )
        return self.allocate(score_table, fixed_booking_plan=plan)

    def allocate_graph(
        self,
        graph: EvidenceGraph,
        *,
        include_peer_benchmarks: bool = True,
        include_undelivered_campaign_ads: bool = False,
        fixed_booking_plan: FixedBookingPlan | None = None,
    ) -> CaseAllocationPlan:
        """End-to-end deterministic candidate derivation -> scoring -> allocation."""
        candidate_table = derive_funding_candidates(
            graph,
            include_peer_benchmarks=include_peer_benchmarks,
            include_undelivered_campaign_ads=include_undelivered_campaign_ads,
        )
        return self.allocate_from_table(candidate_table, fixed_booking_plan=fixed_booking_plan)

    def _extract_case_constraints(
        self,
        score_table: CaseScoreTable,
    ) -> tuple[tuple[str, ...], Decimal | None, int | None]:
        shared_ads: tuple[str, ...] = ()
        active_shared_cap: Decimal | None = None
        max_blocks: int | None = None
        for sc in score_table.scored_candidates:
            d = sc.candidate.directives
            if d.in_shared_cap_group and d.shared_cap_ad_ids:
                if shared_ads and (d.shared_cap_ad_ids != shared_ads or d.active_shared_cap_usd != active_shared_cap):
                    raise AllocationError(
                        f"case {score_table.case_id!r} declares multiple distinct shared spend cap groups "
                        f"({shared_ads!r} vs {d.shared_cap_ad_ids!r}); unsupported constraint structure."
                    )
                shared_ads = d.shared_cap_ad_ids
                active_shared_cap = d.active_shared_cap_usd
            if d.max_blocks_to_book is not None:
                max_blocks = (
                    d.max_blocks_to_book
                    if max_blocks is None
                    else min(max_blocks, d.max_blocks_to_book)
                )
        return shared_ads, active_shared_cap, max_blocks

    def _has_custom_fixed_booking_warning(self, score_table: CaseScoreTable) -> bool:
        for sc in score_table.scored_candidates:
            for w in sc.candidate.directives.directive_warnings:
                if w.code == "custom_fixed_booking_options":
                    return True
        return False

    def _validate_laminar_shared_cap(
        self,
        *,
        score_table: CaseScoreTable,
        shared_cap_ads: tuple[str, ...],
        active_shared_cap: Decimal | None,
    ) -> None:
        """Verify {scope_caps, shared_cap, budget} is laminar before running greedy LP.

        Greedy ranked allocation is provably LP-optimal when every capped scope S_k
        and the shared-cap group G satisfy S_k ∩ G = ∅, S_k ⊆ G, or G ⊆ S_k.
        When a shared-cap group partially overlaps a capped scope (crossing sets),
        greedy can be strictly suboptimal, so fail closed with AllocationError.
        """
        if not shared_cap_ads or active_shared_cap is None:
            return
        shared_ad_set = frozenset(shared_cap_ads)
        shared_pairs = {
            (sc.scope_id, sc.ad_variant_id)
            for sc in score_table.fundable_candidates
            if sc.ad_variant_id in shared_ad_set
        }
        if not shared_pairs:
            return
        capped_scope_pairs: dict[str, set[tuple[str, str]]] = {}
        for sc in score_table.fundable_candidates:
            if sc.candidate.scope_max_spend_usd is not None:
                capped_scope_pairs.setdefault(sc.scope_id, set()).add(
                    (sc.scope_id, sc.ad_variant_id)
                )
        for scope_id in sorted(capped_scope_pairs):
            scope_pairs = capped_scope_pairs[scope_id]
            overlap = scope_pairs & shared_pairs
            if overlap and overlap != scope_pairs and overlap != shared_pairs:
                raise AllocationError(
                    f"case {score_table.case_id!r} has a non-laminar shared spend cap: "
                    f"shared cap group {shared_cap_ads!r} partially overlaps capped scope "
                    f"{scope_id!r} (overlap={sorted(overlap)!r}); continuous_ranked refuses "
                    "to return a potentially suboptimal greedy allocation."
                )

    # ------------------------------------------------------------------
    # Regime 1: Zero allocation
    # ------------------------------------------------------------------

    def _build_zero_plan(
        self,
        *,
        score_table: CaseScoreTable,
        reason: str,
        binding_constraints: tuple[str, ...] = (),
        shared_cap_ads: tuple[str, ...] = (),
        active_shared_cap: Decimal | None = None,
    ) -> CaseAllocationPlan:
        decisions: list[CandidateAllocationDecision] = []
        all_sources: list[str] = [score_table.case_id]
        all_refs: list[EvidenceReference] = []

        for sc in score_table.scored_candidates:
            if sc.can_recommend_funding:
                outcome: CandidateAllocationOutcome = "unfunded_constraint"
                detail = reason
            else:
                outcome = "excluded_non_fundable"
                codes = _dedupe_str(
                    [
                        *(r.code for r in sc.objective_gate_reasons),
                        *(r.code for r in sc.candidate.rejection_reasons),
                        *(r.code for r in sc.candidate.holdout_reasons),
                    ]
                )
                detail = f"Not fundable ({', '.join(codes) or sc.disposition})."
            decisions.append(
                CandidateAllocationDecision(
                    scope_id=sc.scope_id,
                    ad_variant_id=sc.ad_variant_id,
                    rank=sc.rank,
                    outcome=outcome,
                    allocated_usd=Decimal("0"),
                    feasible_max_spend_usd=sc.candidate.feasible_max_spend_usd,
                    binding_constraints=sc.candidate.binding_constraints,
                    reason=detail,
                    source_ids=sc.source_ids,
                    source_references=sc.source_references,
                )
            )
            all_sources.extend(sc.source_ids)
            all_refs.extend(sc.source_references)

        return CaseAllocationPlan(
            case_id=score_table.case_id,
            campaign_id=score_table.campaign_id,
            as_of=score_table.as_of,
            as_of_raw=score_table.as_of_raw,
            objective=score_table.objective,
            allocation_mode="zero_allocation",
            budget_usd=score_table.budget_usd,
            total_allocated_usd=Decimal("0"),
            unallocated_budget_usd=score_table.budget_usd,
            allocations=(),
            decisions=tuple(decisions),
            binding_constraints=binding_constraints or (("budget_zero",) if score_table.budget_usd == 0 else ("no_fundable_candidates",)),
            selected_bundle_option_ids=(),
            shared_cap_ad_ids=shared_cap_ads,
            active_shared_cap_usd=active_shared_cap,
            shared_cap_used_usd=Decimal("0"),
            rollout_projected_outcomes=None,
            rollout_combined_secondary_numerator=None,
            rollout_combined_secondary_denominator=None,
            rollout_combined_secondary_rate_pct=None,
            unallocated_reason=reason,
            peer_benchmarks=score_table.peer_benchmarks,
            source_ids=_dedupe_str(all_sources),
            source_references=_dedupe_refs(all_refs),
        )

    # ------------------------------------------------------------------
    # Regime 2: Continuous ranked allocation (provably LP-optimal under
    #           laminar scope caps + global budget + shared cap; fails
    #           closed on non-laminar shared-cap/scope partial overlap)
    # ------------------------------------------------------------------

    def _allocate_continuous_ranked(
        self,
        *,
        score_table: CaseScoreTable,
        shared_cap_ads: tuple[str, ...],
        active_shared_cap: Decimal | None,
    ) -> CaseAllocationPlan:
        self._validate_laminar_shared_cap(
            score_table=score_table,
            shared_cap_ads=shared_cap_ads,
            active_shared_cap=active_shared_cap,
        )
        remaining_budget = score_table.budget_usd
        shared_ad_set = frozenset(shared_cap_ads)
        remaining_shared = active_shared_cap if (shared_ad_set and active_shared_cap is not None) else None
        shared_used = Decimal("0")

        # Track remaining per-scope spend cap across multiple ads in the same scope
        remaining_scope_cap: dict[str, Decimal | None] = {}
        for sc in score_table.fundable_candidates:
            if sc.scope_id not in remaining_scope_cap:
                remaining_scope_cap[sc.scope_id] = sc.candidate.scope_max_spend_usd

        allocations: list[BudgetAllocation] = []
        decisions: list[CandidateAllocationDecision] = []
        plan_binding: list[str] = []
        all_sources: list[str] = [score_table.case_id]
        all_refs: list[EvidenceReference] = []

        for sc in score_table.fundable_candidates:
            cand = sc.candidate
            in_shared = sc.ad_variant_id in shared_ad_set and remaining_shared is not None

            # If this single candidate happens to require an indivisible block in a mixed table
            req_block = cand.indivisible_block_usd

            ceilings: list[tuple[str, Decimal]] = [
                ("request_budget", remaining_budget),
                ("candidate_feasible_max", cand.feasible_max_spend_usd),
            ]
            sc_rem = remaining_scope_cap.get(sc.scope_id)
            if sc_rem is not None:
                ceilings.append(("scope_cap", sc_rem))
            if cand.ad_limit_max_spend_usd is not None:
                ceilings.append(("ad_limit_cap", cand.ad_limit_max_spend_usd))
            if in_shared:
                assert remaining_shared is not None
                ceilings.append(("shared_cap", remaining_shared))

            available = min(val for _, val in ceilings)
            if available <= 0 or (req_block is not None and available < req_block):
                bind_codes = _dedupe_str(
                    [name for name, val in ceilings if val <= 0]
                    or (["indivisible_block"] if req_block is not None else [name for name, val in ceilings if val == available])
                )
                decisions.append(
                    CandidateAllocationDecision(
                        scope_id=sc.scope_id,
                        ad_variant_id=sc.ad_variant_id,
                        rank=sc.rank,
                        outcome="unfunded_constraint",
                        allocated_usd=Decimal("0"),
                        feasible_max_spend_usd=cand.feasible_max_spend_usd,
                        binding_constraints=bind_codes,
                        reason=f"Unfunded because {', '.join(bind_codes)} left ${available} available.",
                        source_ids=sc.source_ids,
                        source_references=sc.source_references,
                    )
                )
                continue

            alloc_amt = req_block if req_block is not None else available
            binding = _dedupe_str(
                [name for name, val in ceilings if val == alloc_amt]
                + (["indivisible_block"] if req_block is not None else [])
            )
            remaining_budget -= alloc_amt
            if sc_rem is not None:
                remaining_scope_cap[sc.scope_id] = sc_rem - alloc_amt
            if in_shared:
                assert remaining_shared is not None
                remaining_shared -= alloc_amt
                shared_used += alloc_amt

            plan_binding.extend(binding)
            allocations.append(
                BudgetAllocation(
                    scope_id=sc.scope_id,
                    ad_variant_id=sc.ad_variant_id,
                    allocation_usd=alloc_amt,
                    rank=sc.rank,
                    score_basis=sc.score_basis,
                    score_value=sc.score_value,
                    indivisible_block_applied=(req_block is not None),
                    bundle_option_id=None,
                    binding_constraints=binding,
                    reason=(
                        f"Rank #{sc.rank} ({sc.ranking_metric_name}={sc.score_value}); "
                        f"allocated ${alloc_amt} (binding: {', '.join(binding)})."
                    ),
                    source_ids=sc.source_ids,
                    source_references=sc.source_references,
                )
            )
            outcome: CandidateAllocationOutcome = (
                "funded" if alloc_amt == cand.feasible_max_spend_usd else "partially_funded"
            )
            decisions.append(
                CandidateAllocationDecision(
                    scope_id=sc.scope_id,
                    ad_variant_id=sc.ad_variant_id,
                    rank=sc.rank,
                    outcome=outcome,
                    allocated_usd=alloc_amt,
                    feasible_max_spend_usd=cand.feasible_max_spend_usd,
                    binding_constraints=binding,
                    reason=f"Allocated ${alloc_amt} of ${cand.feasible_max_spend_usd} feasible room.",
                    source_ids=sc.source_ids,
                    source_references=sc.source_references,
                )
            )
            all_sources.extend(sc.source_ids)
            all_refs.extend(sc.source_references)

        # Append audit decisions for non-fundable candidates
        for sc in score_table.scored_candidates:
            if not sc.can_recommend_funding:
                decisions.append(self._non_fundable_decision(sc))

        total_alloc = sum((a.allocation_usd for a in allocations), Decimal("0"))
        unallocated = score_table.budget_usd - total_alloc
        unalloc_reason = self._build_unallocated_reason(
            unallocated=unallocated,
            plan_binding=plan_binding,
            shared_cap_hit=(remaining_shared == Decimal("0")),
        )

        return CaseAllocationPlan(
            case_id=score_table.case_id,
            campaign_id=score_table.campaign_id,
            as_of=score_table.as_of,
            as_of_raw=score_table.as_of_raw,
            objective=score_table.objective,
            allocation_mode="continuous_ranked" if allocations else "zero_allocation",
            budget_usd=score_table.budget_usd,
            total_allocated_usd=total_alloc,
            unallocated_budget_usd=unallocated,
            allocations=tuple(allocations),
            decisions=tuple(decisions),
            binding_constraints=_dedupe_str(plan_binding),
            selected_bundle_option_ids=(),
            shared_cap_ad_ids=shared_cap_ads,
            active_shared_cap_usd=active_shared_cap,
            shared_cap_used_usd=shared_used,
            rollout_projected_outcomes=None,
            rollout_combined_secondary_numerator=None,
            rollout_combined_secondary_denominator=None,
            rollout_combined_secondary_rate_pct=None,
            unallocated_reason=unalloc_reason,
            peer_benchmarks=score_table.peer_benchmarks,
            source_ids=_dedupe_str(all_sources),
            source_references=_dedupe_refs(all_refs),
        )

    # ------------------------------------------------------------------
    # Regime 3: Single indivisible booking block (max_blocks_to_book == 1)
    # ------------------------------------------------------------------

    def _allocate_single_indivisible_block(
        self,
        *,
        score_table: CaseScoreTable,
        shared_cap_ads: tuple[str, ...],
        active_shared_cap: Decimal | None,
    ) -> CaseAllocationPlan:
        shared_ad_set = frozenset(shared_cap_ads)
        selected: ScoredCandidate | None = None
        selected_amt = Decimal("0")

        for sc in score_table.fundable_candidates:
            blk = sc.candidate.indivisible_block_usd
            if blk is None:
                continue
            if blk > score_table.budget_usd or blk > sc.candidate.feasible_max_spend_usd:
                continue
            if sc.candidate.scope_max_spend_usd is not None and blk > sc.candidate.scope_max_spend_usd:
                continue
            if sc.candidate.ad_limit_max_spend_usd is not None and blk > sc.candidate.ad_limit_max_spend_usd:
                continue
            if sc.ad_variant_id in shared_ad_set and active_shared_cap is not None and blk > active_shared_cap:
                continue
            selected = sc
            selected_amt = blk
            break

        if selected is None:
            return self._build_zero_plan(
                score_table=score_table,
                reason="No fundable candidate's required indivisible booking block fits within budget and caps.",
                binding_constraints=("indivisible_block",),
                shared_cap_ads=shared_cap_ads,
                active_shared_cap=active_shared_cap,
            )

        binding = _dedupe_str(("indivisible_block", "max_blocks_to_book", *selected.candidate.binding_constraints))
        alloc = BudgetAllocation(
            scope_id=selected.scope_id,
            ad_variant_id=selected.ad_variant_id,
            allocation_usd=selected_amt,
            rank=selected.rank,
            score_basis=selected.score_basis,
            score_value=selected.score_value,
            indivisible_block_applied=True,
            bundle_option_id=None,
            binding_constraints=binding,
            reason=(
                f"Selected rank #{selected.rank} single indivisible block "
                f"(${selected_amt}; {selected.ranking_metric_name}={selected.score_value})."
            ),
            source_ids=selected.source_ids,
            source_references=selected.source_references,
        )

        decisions: list[CandidateAllocationDecision] = []
        for sc in score_table.scored_candidates:
            if sc is selected:
                decisions.append(
                    CandidateAllocationDecision(
                        scope_id=sc.scope_id,
                        ad_variant_id=sc.ad_variant_id,
                        rank=sc.rank,
                        outcome="funded",
                        allocated_usd=selected_amt,
                        feasible_max_spend_usd=sc.candidate.feasible_max_spend_usd,
                        binding_constraints=binding,
                        reason=f"Booked complete indivisible block (${selected_amt}).",
                        source_ids=sc.source_ids,
                        source_references=sc.source_references,
                    )
                )
            elif sc.can_recommend_funding:
                decisions.append(
                    CandidateAllocationDecision(
                        scope_id=sc.scope_id,
                        ad_variant_id=sc.ad_variant_id,
                        rank=sc.rank,
                        outcome="unfunded_not_selected",
                        allocated_usd=Decimal("0"),
                        feasible_max_spend_usd=sc.candidate.feasible_max_spend_usd,
                        binding_constraints=("max_blocks_to_book",),
                        reason="Not selected because request permits booking at most one complete block.",
                        source_ids=sc.source_ids,
                        source_references=sc.source_references,
                    )
                )
            else:
                decisions.append(self._non_fundable_decision(sc))

        unallocated = score_table.budget_usd - selected_amt
        shared_used = selected_amt if (selected.ad_variant_id in shared_ad_set and active_shared_cap is not None) else Decimal("0")
        proj_out = (
            int(selected.projected_outcomes.value)
            if selected.projected_outcomes is not None and selected.projected_outcomes.value is not None
            else None
        )
        unalloc_reason = (
            f"Remaining ${unallocated} unallocated because at most one complete indivisible block (${selected_amt}) may be booked."
            if unallocated > 0
            else None
        )
        return CaseAllocationPlan(
            case_id=score_table.case_id,
            campaign_id=score_table.campaign_id,
            as_of=score_table.as_of,
            as_of_raw=score_table.as_of_raw,
            objective=score_table.objective,
            allocation_mode="single_indivisible_block",
            budget_usd=score_table.budget_usd,
            total_allocated_usd=selected_amt,
            unallocated_budget_usd=unallocated,
            allocations=(alloc,),
            decisions=tuple(decisions),
            binding_constraints=binding,
            selected_bundle_option_ids=(),
            shared_cap_ad_ids=shared_cap_ads,
            active_shared_cap_usd=active_shared_cap,
            shared_cap_used_usd=shared_used,
            rollout_projected_outcomes=proj_out,
            rollout_combined_secondary_numerator=None,
            rollout_combined_secondary_denominator=None,
            rollout_combined_secondary_rate_pct=None,
            unallocated_reason=unalloc_reason,
            peer_benchmarks=score_table.peer_benchmarks,
            source_ids=selected.source_ids,
            source_references=selected.source_references,
        )

    # ------------------------------------------------------------------
    # Regime 4: Exact 0-1 multi-block knapsack (multiple whole blocks)
    # ------------------------------------------------------------------

    def _allocate_multi_block_exact(
        self,
        *,
        score_table: CaseScoreTable,
        shared_cap_ads: tuple[str, ...],
        active_shared_cap: Decimal | None,
        max_blocks_to_book: int | None,
    ) -> CaseAllocationPlan:
        """Exact deterministic 0-1 subset optimization over whole indivisible blocks."""
        candidates = list(score_table.fundable_candidates)
        shared_ad_set = frozenset(shared_cap_ads)
        budget = score_table.budget_usd

        # Exact utility per block:
        # - net_value / max_confirmed_outcomes: exact_score_value (or score_value for projected_outcomes)
        # - cost_per_outcome: expected outcomes bought by the block = block_spend / exact_cpo
        def _block_utility(sc: ScoredCandidate, blk: Decimal) -> Decimal:
            assert sc.exact_score_value is not None
            if score_table.objective == "cost_per_outcome":
                return blk / sc.exact_score_value
            if sc.ranking_metric_name == "projected_outcomes" and sc.score_value is not None:
                return sc.score_value
            return sc.exact_score_value

        best_key: tuple[object, ...] | None = None
        best_subset: tuple[ScoredCandidate, ...] = ()

        n = len(candidates)
        scope_caps: dict[str, Decimal | None] = {
            sc.scope_id: sc.candidate.scope_max_spend_usd for sc in candidates
        }

        def _search(
            idx: int,
            chosen: list[ScoredCandidate],
            spent: Decimal,
            shared_spent: Decimal,
            scope_spent: dict[str, Decimal],
            utility: Decimal,
        ) -> None:
            nonlocal best_key, best_subset
            if chosen:
                rank_sig = tuple(sc.rank or 0 for sc in chosen)
                id_sig = tuple((sc.scope_id, sc.ad_variant_id) for sc in chosen)
                # Minimize (-utility, spent, rank_sig, id_sig) so higher utility, lower spend,
                # lower rank numbers, and lexicographically smaller (scope_id, ad_variant_id) win ties.
                key: tuple[object, ...] = (-utility, spent, rank_sig, id_sig)
                if best_key is None or key < best_key:
                    best_key = key
                    best_subset = tuple(chosen)
            if idx >= n:
                return
            if max_blocks_to_book is not None and len(chosen) >= max_blocks_to_book:
                return

            sc = candidates[idx]
            blk = sc.candidate.indivisible_block_usd
            assert blk is not None
            # Branch 1: include sc if all hard caps allow
            can_inc = (
                spent + blk <= budget
                and blk <= sc.candidate.feasible_max_spend_usd
                and (sc.candidate.ad_limit_max_spend_usd is None or blk <= sc.candidate.ad_limit_max_spend_usd)
                and (scope_caps[sc.scope_id] is None or scope_spent.get(sc.scope_id, Decimal("0")) + blk <= scope_caps[sc.scope_id])  # type: ignore[operator]
                and (
                    sc.ad_variant_id not in shared_ad_set
                    or active_shared_cap is None
                    or shared_spent + blk <= active_shared_cap
                )
            )
            if can_inc:
                new_scope_spent = dict(scope_spent)
                new_scope_spent[sc.scope_id] = new_scope_spent.get(sc.scope_id, Decimal("0")) + blk
                new_shared = shared_spent + (blk if sc.ad_variant_id in shared_ad_set else Decimal("0"))
                chosen.append(sc)
                _search(
                    idx + 1,
                    chosen,
                    spent + blk,
                    new_shared,
                    new_scope_spent,
                    utility + _block_utility(sc, blk),
                )
                chosen.pop()
            # Branch 2: exclude sc
            _search(idx + 1, chosen, spent, shared_spent, scope_spent, utility)

        _search(0, [], Decimal("0"), Decimal("0"), {}, Decimal("0"))

        if not best_subset:
            return self._build_zero_plan(
                score_table=score_table,
                reason="No combination of indivisible booking blocks fits within budget and caps.",
                binding_constraints=("indivisible_block",),
                shared_cap_ads=shared_cap_ads,
                active_shared_cap=active_shared_cap,
            )

        selected_pairs = {(sc.scope_id, sc.ad_variant_id) for sc in best_subset}
        allocations: list[BudgetAllocation] = []
        decisions: list[CandidateAllocationDecision] = []
        all_sources: list[str] = [score_table.case_id]
        all_refs: list[EvidenceReference] = []
        shared_used = Decimal("0")

        for sc in best_subset:
            blk = sc.candidate.indivisible_block_usd
            assert blk is not None
            if sc.ad_variant_id in shared_ad_set and active_shared_cap is not None:
                shared_used += blk
            allocations.append(
                BudgetAllocation(
                    scope_id=sc.scope_id,
                    ad_variant_id=sc.ad_variant_id,
                    allocation_usd=blk,
                    rank=sc.rank,
                    score_basis=sc.score_basis,
                    score_value=sc.score_value,
                    indivisible_block_applied=True,
                    bundle_option_id=None,
                    binding_constraints=("indivisible_block",),
                    reason=f"Selected by exact 0-1 multi-block optimization (${blk}).",
                    source_ids=sc.source_ids,
                    source_references=sc.source_references,
                )
            )
            all_sources.extend(sc.source_ids)
            all_refs.extend(sc.source_references)

        for sc in score_table.scored_candidates:
            if (sc.scope_id, sc.ad_variant_id) in selected_pairs:
                blk = sc.candidate.indivisible_block_usd or Decimal("0")
                decisions.append(
                    CandidateAllocationDecision(
                        scope_id=sc.scope_id,
                        ad_variant_id=sc.ad_variant_id,
                        rank=sc.rank,
                        outcome="funded",
                        allocated_usd=blk,
                        feasible_max_spend_usd=sc.candidate.feasible_max_spend_usd,
                        binding_constraints=("indivisible_block",),
                        reason=f"Funded full indivisible block (${blk}).",
                        source_ids=sc.source_ids,
                        source_references=sc.source_references,
                    )
                )
            elif sc.can_recommend_funding:
                decisions.append(
                    CandidateAllocationDecision(
                        scope_id=sc.scope_id,
                        ad_variant_id=sc.ad_variant_id,
                        rank=sc.rank,
                        outcome="unfunded_not_selected",
                        allocated_usd=Decimal("0"),
                        feasible_max_spend_usd=sc.candidate.feasible_max_spend_usd,
                        binding_constraints=("indivisible_block",),
                        reason="Excluded by exact 0-1 multi-block optimization under budget/cap constraints.",
                        source_ids=sc.source_ids,
                        source_references=sc.source_references,
                    )
                )
            else:
                decisions.append(self._non_fundable_decision(sc))

        total_alloc = sum((a.allocation_usd for a in allocations), Decimal("0"))
        unallocated = budget - total_alloc
        unalloc_reason = (
            f"Remaining ${unallocated} unallocated because no additional complete indivisible block fits."
            if unallocated > 0
            else None
        )
        return CaseAllocationPlan(
            case_id=score_table.case_id,
            campaign_id=score_table.campaign_id,
            as_of=score_table.as_of,
            as_of_raw=score_table.as_of_raw,
            objective=score_table.objective,
            allocation_mode="multi_block_exact",
            budget_usd=budget,
            total_allocated_usd=total_alloc,
            unallocated_budget_usd=unallocated,
            allocations=tuple(allocations),
            decisions=tuple(decisions),
            binding_constraints=("indivisible_block",),
            selected_bundle_option_ids=(),
            shared_cap_ad_ids=shared_cap_ads,
            active_shared_cap_usd=active_shared_cap,
            shared_cap_used_usd=shared_used,
            rollout_projected_outcomes=None,
            rollout_combined_secondary_numerator=None,
            rollout_combined_secondary_denominator=None,
            rollout_combined_secondary_rate_pct=None,
            unallocated_reason=unalloc_reason,
            peer_benchmarks=score_table.peer_benchmarks,
            source_ids=_dedupe_str(all_sources),
            source_references=_dedupe_refs(all_refs),
        )

    # ------------------------------------------------------------------
    # Regime 5: Exact 0-1 combinatorial fixed bundles (case_293, case_442)
    # ------------------------------------------------------------------

    def _allocate_fixed_bundles(
        self,
        *,
        score_table: CaseScoreTable,
        bundle_plan: FixedBookingPlan,
        shared_cap_ads: tuple[str, ...],
        active_shared_cap: Decimal | None,
    ) -> CaseAllocationPlan:
        fundable_by_pair = {
            (sc.scope_id, sc.ad_variant_id): sc for sc in score_table.fundable_candidates
        }
        budget = score_table.budget_usd
        shared_ad_set = frozenset(shared_cap_ads)
        options = bundle_plan.options
        n = len(options)

        best_key: tuple[object, ...] | None = None
        best_subset: tuple[FixedBookingOption, ...] = ()
        best_metrics: tuple[int, int, int, Decimal] | None = None  # (outcomes, num, den, exact_rate)

        def _evaluate_subset(chosen: Sequence[FixedBookingOption]) -> None:
            nonlocal best_key, best_subset, best_metrics
            if not chosen:
                return
            chosen_ids = {opt.option_id for opt in chosen}
            # 1. Mutual exclusion / overlap check
            for opt in chosen:
                if any(ov in chosen_ids for ov in opt.overlaps_option_ids):
                    return

            # 2. Aggregate leg spends, outcomes, and secondary counts; check fundability & caps
            total_spend = Decimal("0")
            shared_spend = Decimal("0")
            scope_spend: dict[str, Decimal] = {}
            pair_spend: dict[tuple[str, str], Decimal] = {}
            market_sec: dict[str, list[int]] = {}
            total_outcomes = 0
            total_sec_num = 0
            total_sec_den = 0

            for opt in chosen:
                for leg in opt.legs:
                    pair = (leg.scope_id, leg.ad_variant_id)
                    sc = fundable_by_pair.get(pair)
                    if sc is None:
                        return  # Non-fundable / peer / unsupported leg makes bundle infeasible!
                    total_spend += leg.spend_usd
                    if total_spend > budget:
                        return
                    scope_spend[leg.scope_id] = scope_spend.get(leg.scope_id, Decimal("0")) + leg.spend_usd
                    if (
                        sc.candidate.scope_max_spend_usd is not None
                        and scope_spend[leg.scope_id] > sc.candidate.scope_max_spend_usd
                    ):
                        return
                    pair_spend[pair] = pair_spend.get(pair, Decimal("0")) + leg.spend_usd
                    if pair_spend[pair] > sc.candidate.feasible_max_spend_usd:
                        return
                    if (
                        sc.candidate.ad_limit_max_spend_usd is not None
                        and pair_spend[pair] > sc.candidate.ad_limit_max_spend_usd
                    ):
                        return
                    if leg.ad_variant_id in shared_ad_set and active_shared_cap is not None:
                        shared_spend += leg.spend_usd
                        if shared_spend > active_shared_cap:
                            return
                    total_outcomes += leg.projected_outcomes
                    total_sec_num += leg.secondary_numerator
                    total_sec_den += leg.secondary_denominator
                    m_key = leg.scope_id
                    if m_key not in market_sec:
                        market_sec[m_key] = [0, 0]
                    market_sec[m_key][0] += leg.secondary_numerator
                    market_sec[m_key][1] += leg.secondary_denominator

            # 3. Account-wide combined projected secondary limit
            if total_sec_den <= 0:
                return
            comb_ok, comb_rate, comb_headroom = _rate_meets_limit(
                total_sec_num,
                total_sec_den,
                bundle_plan.combined_secondary_operator,
                bundle_plan.combined_secondary_limit_pct,
            )
            if not comb_ok:
                return

            # 4. Per-market secondary cap (e.g. 12% uninstall cap in every funded market on case_442)
            if (
                bundle_plan.per_market_secondary_operator is not None
                and bundle_plan.per_market_secondary_limit_pct is not None
            ):
                for m_num, m_den in market_sec.values():
                    if m_den <= 0:
                        return
                    m_ok, _, _ = _rate_meets_limit(
                        m_num,
                        m_den,
                        bundle_plan.per_market_secondary_operator,
                        bundle_plan.per_market_secondary_limit_pct,
                    )
                    if not m_ok:
                        return

            # 5. Deterministic objective & tie-break key (higher outcomes -> higher safety headroom -> lower spend -> canonical IDs)
            opt_ids = tuple(sorted(opt.option_id for opt in chosen))
            key: tuple[object, ...] = (
                total_outcomes,
                comb_headroom,
                -total_spend,
                tuple((-ord(ch) for ch in "|".join(opt_ids))),
            )
            if best_key is None or key > best_key:
                best_key = key
                best_subset = tuple(chosen)
                best_metrics = (total_outcomes, total_sec_num, total_sec_den, comb_rate)

        # Enumerate all 2^n - 1 non-empty subsets deterministically
        for mask in range(1, 1 << n):
            subset = [options[i] for i in range(n) if (mask & (1 << i))]
            _evaluate_subset(subset)

        if not best_subset or best_metrics is None:
            return self._build_zero_plan(
                score_table=score_table,
                reason="No feasible fixed booking option or bundle satisfies budget, cap, and secondary-limit rules.",
                binding_constraints=("fixed_bundle_infeasible",),
                shared_cap_ads=shared_cap_ads,
                active_shared_cap=active_shared_cap,
            )

        best_outcomes, best_num, best_den, best_rate = best_metrics
        allocations: list[BudgetAllocation] = []
        allocated_by_pair: dict[tuple[str, str], Decimal] = {}
        all_sources: list[str] = [score_table.case_id]
        all_refs: list[EvidenceReference] = []
        shared_used = Decimal("0")

        binding_list = ["fixed_booking_option", "combined_secondary_limit"]
        if bundle_plan.per_market_secondary_limit_pct is not None:
            binding_list.append("per_market_secondary_limit")

        legs_by_pair: dict[tuple[str, str], list[tuple[FixedBookingOption, FixedBundleLeg]]] = {}
        for opt in best_subset:
            for leg in opt.legs:
                pair = (leg.scope_id, leg.ad_variant_id)
                legs_by_pair.setdefault(pair, []).append((opt, leg))

        # Aggregate any duplicate (scope_id, ad_variant_id) legs across selected options
        # and emit one deterministically ordered BudgetAllocation per unique pair.
        for pair in sorted(legs_by_pair):
            pair_legs = legs_by_pair[pair]
            sc = fundable_by_pair[pair]
            pair_spend = sum((leg.spend_usd for _, leg in pair_legs), Decimal("0"))
            pair_outcomes = sum(leg.projected_outcomes for _, leg in pair_legs)
            opt_ids = _dedupe_str([opt.option_id for opt, _ in pair_legs])
            bundle_option_id = opt_ids[0] if len(opt_ids) == 1 else "+".join(opt_ids)
            leg_reasons = [
                (
                    f"Selected fixed booking option '{opt.label}' (${leg.spend_usd}, "
                    f"{leg.projected_outcomes} projected outcomes, "
                    f"{leg.secondary_numerator}/{leg.secondary_denominator} secondary)."
                )
                for opt, leg in pair_legs
            ]
            allocated_by_pair[pair] = pair_spend
            if pair[1] in shared_ad_set and active_shared_cap is not None:
                shared_used += pair_spend
            allocations.append(
                BudgetAllocation(
                    scope_id=pair[0],
                    ad_variant_id=pair[1],
                    allocation_usd=pair_spend,
                    rank=sc.rank,
                    score_basis="projected",
                    score_value=Decimal(pair_outcomes),
                    indivisible_block_applied=True,
                    bundle_option_id=bundle_option_id,
                    binding_constraints=_dedupe_str(binding_list),
                    reason=" ".join(leg_reasons),
                    source_ids=sc.source_ids,
                    source_references=sc.source_references,
                )
            )
            all_sources.extend(sc.source_ids)
            all_refs.extend(sc.source_references)

        decisions: list[CandidateAllocationDecision] = []
        for sc in score_table.scored_candidates:
            pair = (sc.scope_id, sc.ad_variant_id)
            if pair in allocated_by_pair:
                amt = allocated_by_pair[pair]
                decisions.append(
                    CandidateAllocationDecision(
                        scope_id=sc.scope_id,
                        ad_variant_id=sc.ad_variant_id,
                        rank=sc.rank,
                        outcome="funded",
                        allocated_usd=amt,
                        feasible_max_spend_usd=sc.candidate.feasible_max_spend_usd,
                        binding_constraints=_dedupe_str(binding_list),
                        reason=f"Funded ${amt} via selected fixed booking option(s).",
                        source_ids=sc.source_ids,
                        source_references=sc.source_references,
                    )
                )
            elif sc.can_recommend_funding:
                decisions.append(
                    CandidateAllocationDecision(
                        scope_id=sc.scope_id,
                        ad_variant_id=sc.ad_variant_id,
                        rank=sc.rank,
                        outcome="unfunded_not_selected",
                        allocated_usd=Decimal("0"),
                        feasible_max_spend_usd=sc.candidate.feasible_max_spend_usd,
                        binding_constraints=_dedupe_str(binding_list),
                        reason="Not included in the optimal feasible fixed booking selection.",
                        source_ids=sc.source_ids,
                        source_references=sc.source_references,
                    )
                )
            else:
                decisions.append(self._non_fundable_decision(sc))

        total_alloc = sum((a.allocation_usd for a in allocations), Decimal("0"))
        unallocated = budget - total_alloc
        unalloc_reason = (
            f"Remaining ${unallocated} unallocated because fixed booking options cannot be prorated."
            if unallocated > 0
            else None
        )
        return CaseAllocationPlan(
            case_id=score_table.case_id,
            campaign_id=score_table.campaign_id,
            as_of=score_table.as_of,
            as_of_raw=score_table.as_of_raw,
            objective=score_table.objective,
            allocation_mode="fixed_bundle_exact",
            budget_usd=budget,
            total_allocated_usd=total_alloc,
            unallocated_budget_usd=unallocated,
            allocations=tuple(allocations),
            decisions=tuple(decisions),
            binding_constraints=_dedupe_str(binding_list),
            selected_bundle_option_ids=tuple(opt.option_id for opt in best_subset),
            shared_cap_ad_ids=shared_cap_ads,
            active_shared_cap_usd=active_shared_cap,
            shared_cap_used_usd=shared_used,
            rollout_projected_outcomes=best_outcomes,
            rollout_combined_secondary_numerator=best_num,
            rollout_combined_secondary_denominator=best_den,
            rollout_combined_secondary_rate_pct=round_metric(best_rate, 2),
            unallocated_reason=unalloc_reason,
            peer_benchmarks=score_table.peer_benchmarks,
            source_ids=_dedupe_str(all_sources),
            source_references=_dedupe_refs(all_refs),
        )

    def _non_fundable_decision(self, sc: ScoredCandidate) -> CandidateAllocationDecision:
        codes = _dedupe_str(
            [
                *(r.code for r in sc.objective_gate_reasons),
                *(r.code for r in sc.candidate.rejection_reasons),
                *(r.code for r in sc.candidate.holdout_reasons),
            ]
        )
        return CandidateAllocationDecision(
            scope_id=sc.scope_id,
            ad_variant_id=sc.ad_variant_id,
            rank=None,
            outcome="excluded_non_fundable",
            allocated_usd=Decimal("0"),
            feasible_max_spend_usd=sc.candidate.feasible_max_spend_usd,
            binding_constraints=sc.candidate.binding_constraints,
            reason=f"Excluded from rollout allocation ({', '.join(codes) or sc.disposition}).",
            source_ids=sc.source_ids,
            source_references=sc.source_references,
        )

    def _build_unallocated_reason(
        self,
        *,
        unallocated: Decimal,
        plan_binding: Sequence[str],
        shared_cap_hit: bool,
    ) -> str | None:
        if unallocated <= 0:
            return None
        if shared_cap_hit:
            return f"Remaining ${unallocated} unallocated because the active shared spend cap binds."
        binds = _dedupe_str([b for b in plan_binding if b != "request_budget"])
        if binds:
            return f"Remaining ${unallocated} unallocated because {', '.join(binds)} cap(s) bind across all fundable candidates."
        return f"Remaining ${unallocated} unallocated after funding all feasible candidates."


def allocate_budget(
    score_table: CaseScoreTable,
    *,
    fixed_booking_plan: FixedBookingPlan | None = None,
) -> CaseAllocationPlan:
    """Convenience entry point to allocate rollout budget from a ``CaseScoreTable``."""
    return BudgetAllocator().allocate(score_table, fixed_booking_plan=fixed_booking_plan)


def allocate_case_graph(
    graph: EvidenceGraph,
    *,
    include_peer_benchmarks: bool = True,
    include_undelivered_campaign_ads: bool = False,
    fixed_booking_plan: FixedBookingPlan | None = None,
) -> CaseAllocationPlan:
    """Convenience entry point from ``EvidenceGraph`` to ``CaseAllocationPlan``."""
    return BudgetAllocator().allocate_graph(
        graph,
        include_peer_benchmarks=include_peer_benchmarks,
        include_undelivered_campaign_ads=include_undelivered_campaign_ads,
        fixed_booking_plan=fixed_booking_plan,
    )
