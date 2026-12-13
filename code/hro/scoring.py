"""Objective-aware deterministic candidate scoring for campaign budget decisions.

HRO 3.2 scores the immutable ``CaseCandidateTable`` produced by HRO 3.1 under
the client's stated objective (``cost_per_outcome``, ``max_confirmed_outcomes``,
or ``net_value``) while:

- Treating the secondary-metric limit as a hard constraint (never ranking
  ineligible or unsupported candidates as fundable).
- Strictly separating observed metrics from permitted spend-scaling forecasts
  (never inferring projections when ``forecast_permitted`` is ``False``).
- Enforcing objective-level request directives such as
  ``require_positive_net_value`` and explicit per-dollar net contribution
  ranking.
- Preserving exact ``Decimal`` arithmetic, complete source provenance, and
  stable deterministic tie-breaking.

This module intentionally performs **no** budget allocation (HRO 3.3).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields, is_dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Mapping, Sequence

from .candidates import (
    CandidateDisposition,
    CaseCandidateTable,
    FundingCandidate,
    derive_funding_candidates,
)
from .comparisons import PeerBenchmarkAssessment
from .constraints import ConstraintReason
from .directives import ForecastMethod
from .evidence import EvidenceGraph
from .metrics import (
    MetricResult,
    calculate_projected_net_value,
    calculate_projected_outcomes,
)
from .models import (
    MetricUnit,
    Objective,
    SUPPORTED_OBJECTIVES,
    SecondaryOperator,
)
from .provenance import EvidenceReference


ScoreDirection = Literal["minimize", "maximize"]
ScoreBasis = Literal["observed", "projected", "none"]
ObjectiveRankingMetric = Literal[
    "cost_per_outcome",
    "max_confirmed_outcomes",
    "net_value",
    "net_value_per_dollar",
    "projected_outcomes",
    "projected_net_value",
]

_PER_DOLLAR_NV_CUES: tuple[str, ...] = (
    "net contribution per dollar",
    "net value per dollar",
    "contribution per dollar of observed ad spend",
)
_DISPOSITION_ORDER: Mapping[CandidateDisposition, int] = {
    "supported": 0,
    "unsupported": 1,
    "ineligible": 2,
}


class ScoringError(ValueError):
    """Base error raised when candidate scoring inputs are malformed or invalid."""


class ScoringProvenanceError(ScoringError):
    """Raised when candidate or peer inputs violate provenance invariants."""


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


def _direction_for_objective(objective: Objective) -> ScoreDirection:
    if objective not in SUPPORTED_OBJECTIVES:
        raise ScoringError(f"unsupported objective {objective!r}")
    return "minimize" if objective == "cost_per_outcome" else "maximize"


def _requests_per_dollar_net_value(raw_question: str) -> bool:
    lowered = raw_question.lower()
    return any(cue in lowered for cue in _PER_DOLLAR_NV_CUES)


def _parse_optional_decimal(raw: str | int | None, field_name: str) -> Decimal | None:
    if raw is None:
        return None
    try:
        value = Decimal(str(raw))
    except (InvalidOperation, ValueError) as error:
        raise ScoringError(f"malformed Decimal in {field_name}: {raw!r}") from error
    if not value.is_finite():
        raise ScoringError(f"non-finite Decimal in {field_name}: {raw!r}")
    return value


def _request_refs_from_candidate(candidate: FundingCandidate) -> tuple[EvidenceReference, ...]:
    return tuple(
        ref
        for ref in candidate.source_references
        if ref.source_type == "marketing_request" and ref.source_id == candidate.case_id
    )


# ---------------------------------------------------------------------------
# Immutable scoring domain models
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ScoreCalculation:
    """Reproducible audit record for one candidate's objective score."""

    formula: str
    inputs: Mapping[str, str | int | None]
    exact_score: Decimal | None
    display_score: Decimal | None
    unit: MetricUnit | None
    rounding_mode: str
    decimal_places: int | None
    source_ids: tuple[str, ...]
    source_references: tuple[EvidenceReference, ...]

    @classmethod
    def create(
        cls,
        *,
        formula: str,
        inputs: Mapping[str, str | int | None],
        exact_score: Decimal | None,
        display_score: Decimal | None,
        unit: MetricUnit | None,
        rounding_mode: str,
        decimal_places: int | None,
        source_ids: Sequence[str],
        source_references: Sequence[EvidenceReference],
    ) -> "ScoreCalculation":
        return cls(
            formula=formula,
            inputs=MappingProxyType(dict(inputs)),
            exact_score=exact_score,
            display_score=display_score,
            unit=unit,
            rounding_mode=rounding_mode,
            decimal_places=decimal_places,
            source_ids=_dedupe_str(source_ids),
            source_references=_dedupe_refs(source_references),
        )

    def to_trace_dict(self) -> dict[str, object]:
        return _to_primitive(self)


@dataclass(frozen=True, slots=True)
class ScoredCandidate:
    """One client candidate scored and deterministically ranked under the objective."""

    case_id: str
    campaign_id: str
    scope_id: str
    ad_variant_id: str
    delivery_ids: tuple[str, ...]
    provenance: Literal["client"]
    candidate: FundingCandidate
    disposition: CandidateDisposition
    objective: Objective
    direction: ScoreDirection
    score_basis: ScoreBasis
    ranking_metric_name: ObjectiveRankingMetric | None
    score_value: Decimal | None
    exact_score_value: Decimal | None
    score_unit: MetricUnit | None
    observed_metric: MetricResult | None
    projected_metric: MetricResult | None
    projected_outcomes: MetricResult | None
    proposed_spend_usd: Decimal | None
    outcomes_per_100_usd: MetricResult | None
    net_value_per_dollar: MetricResult | None
    per_dollar_ranking_requested: bool
    is_positive_net_value: bool | None
    secondary_limit_passed: bool | None
    secondary_satisfied_by_worst_case_bound: bool
    passes_objective_gate: bool
    can_recommend_funding: bool
    objective_gate_reasons: tuple[ConstraintReason, ...]
    rank: int | None
    scope_rank: int | None
    tie_break_basis: tuple[str, ...]
    calculation: ScoreCalculation
    uncertainty_flags: tuple[str, ...]
    source_ids: tuple[str, ...]
    source_references: tuple[EvidenceReference, ...]

    def to_trace_dict(self) -> dict[str, object]:
        return _to_primitive(self)


@dataclass(frozen=True, slots=True)
class CaseScoreTable:
    """Complete, deterministically ranked objective-scoring table for one case."""

    case_id: str
    campaign_id: str
    as_of: date
    as_of_raw: str
    objective: Objective
    direction: ScoreDirection
    budget_usd: Decimal
    secondary_metric: str
    secondary_operator: SecondaryOperator
    secondary_limit_pct: Decimal
    forecast_permitted: bool
    forecast_method: ForecastMethod
    require_positive_net_value: bool
    per_dollar_ranking_requested: bool
    scored_candidates: tuple[ScoredCandidate, ...]
    peer_benchmarks: tuple[PeerBenchmarkAssessment, ...]
    zero_fundable_candidates_reason: str | None

    @property
    def fundable_candidates(self) -> tuple[ScoredCandidate, ...]:
        """Candidates cleared by HRO 3.1 and HRO 3.2 objective gates in rank order."""
        return tuple(item for item in self.scored_candidates if item.can_recommend_funding)

    @property
    def objective_gated_candidates(self) -> tuple[ScoredCandidate, ...]:
        """Supported candidates blocked by an objective gate (e.g. non-positive net value)."""
        return tuple(
            item
            for item in self.scored_candidates
            if item.disposition == "supported" and not item.passes_objective_gate
        )

    @property
    def unsupported_candidates(self) -> tuple[ScoredCandidate, ...]:
        """Structurally eligible candidates lacking confirmed/sufficient evidence."""
        return tuple(item for item in self.scored_candidates if item.disposition == "unsupported")

    @property
    def ineligible_candidates(self) -> tuple[ScoredCandidate, ...]:
        """Candidates disqualified by hard eligibility, limit, or secondary rules."""
        return tuple(item for item in self.scored_candidates if item.disposition == "ineligible")

    @property
    def top_candidate(self) -> ScoredCandidate | None:
        """Return rank-1 fundable candidate, or ``None`` if none are fundable."""
        fundable = self.fundable_candidates
        return fundable[0] if fundable else None

    def for_pair(self, scope_id: str, ad_variant_id: str) -> ScoredCandidate | None:
        """Look up one scored candidate by ``(scope_id, ad_variant_id)``."""
        for item in self.scored_candidates:
            if item.scope_id == scope_id and item.ad_variant_id == ad_variant_id:
                return item
        return None

    def for_scope(self, scope_id: str) -> tuple[ScoredCandidate, ...]:
        """Return all scored candidates for one scope in table order."""
        return tuple(item for item in self.scored_candidates if item.scope_id == scope_id)

    def to_trace_dict(self) -> dict[str, object]:
        return _to_primitive(self)

    def to_trace_json(self) -> str:
        return json.dumps(self.to_trace_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


# ---------------------------------------------------------------------------
# Internal scoring & ranking helpers
# ---------------------------------------------------------------------------


def _secondary_headroom_sort_key(candidate: FundingCandidate) -> tuple[int, Decimal]:
    """Higher confirmed secondary-limit safety headroom sorts first; pending/None last."""
    sec = candidate.secondary_metric
    if (
        sec is not None
        and sec.status == "confirmed"
        and sec.headroom_pct is not None
        and sec.headroom_pct.is_finite()
    ):
        return (0, -sec.headroom_pct)
    return (1, Decimal("0"))


def _metric_tie_breaker_key(
    item: ScoredCandidate,
) -> tuple[int, Decimal]:
    """Objective-aligned secondary efficiency/sample tie-breaker."""
    cand = item.candidate
    if item.objective == "cost_per_outcome":
        if cand.qualifying_outcomes is not None and cand.qualifying_outcomes_status == "confirmed":
            return (0, Decimal(-cand.qualifying_outcomes))
        return (1, Decimal("0"))
    if item.objective == "max_confirmed_outcomes":
        if (
            item.score_basis == "projected"
            and item.projected_outcomes is not None
            and item.projected_outcomes.exact_value is not None
        ):
            return (0, -item.projected_outcomes.exact_value)
        if (
            cand.outcomes_per_100_usd is not None
            and cand.outcomes_per_100_usd.status == "confirmed"
            and cand.outcomes_per_100_usd.exact_value is not None
        ):
            return (0, -cand.outcomes_per_100_usd.exact_value)
        return (1, Decimal("0"))
    # net_value
    if item.ranking_metric_name == "net_value_per_dollar":
        if (
            cand.primary_metric is not None
            and cand.primary_metric.status == "confirmed"
            and cand.primary_metric.exact_value is not None
        ):
            return (0, -cand.primary_metric.exact_value)
        return (1, Decimal("0"))
    if (
        cand.net_value_per_dollar is not None
        and cand.net_value_per_dollar.status == "confirmed"
        and cand.net_value_per_dollar.exact_value is not None
    ):
        return (0, -cand.net_value_per_dollar.exact_value)
    return (1, Decimal("0"))


def _primary_score_sort_key(item: ScoredCandidate) -> tuple[int, Decimal]:
    if item.exact_score_value is None:
        return (1, Decimal("0"))
    if item.ranking_metric_name == "projected_outcomes" and item.score_value is not None:
        # Whole rounded projected outcomes lead; exact unrounded value breaks ties in _metric_tie_breaker_key.
        return (0, -item.score_value)
    if item.direction == "minimize":
        return (0, item.exact_score_value)
    return (0, -item.exact_score_value)


def _rank_sort_key(item: ScoredCandidate) -> tuple[object, ...]:
    """Deterministic total ordering over all candidates in a case."""
    if item.can_recommend_funding:
        tier = 0
    elif item.disposition == "supported" and not item.passes_objective_gate:
        tier = 1
    else:
        tier = 2 + _DISPOSITION_ORDER[item.disposition]

    if tier in (0, 1):
        return (
            tier,
            _primary_score_sort_key(item),
            _metric_tie_breaker_key(item),
            _secondary_headroom_sort_key(item.candidate),
            item.scope_id,
            item.ad_variant_id,
        )
    return (tier, item.scope_id, item.ad_variant_id)


def _tie_break_basis_for(
    objective: Objective,
    ranking_metric_name: ObjectiveRankingMetric | None,
) -> tuple[str, ...]:
    if ranking_metric_name is None:
        return ("disposition", "scope_id", "ad_variant_id")
    if objective == "cost_per_outcome":
        return (
            "cost_per_outcome_exact_asc",
            "qualifying_outcomes_desc",
            "secondary_headroom_pct_desc",
            "scope_id_asc",
            "ad_variant_id_asc",
        )
    if objective == "max_confirmed_outcomes":
        if ranking_metric_name == "projected_outcomes":
            return (
                "projected_outcomes_rounded_desc",
                "projected_outcomes_exact_desc",
                "secondary_headroom_pct_desc",
                "scope_id_asc",
                "ad_variant_id_asc",
            )
        return (
            "max_confirmed_outcomes_exact_desc",
            "outcomes_per_100_usd_exact_desc",
            "secondary_headroom_pct_desc",
            "scope_id_asc",
            "ad_variant_id_asc",
        )
    if ranking_metric_name == "net_value_per_dollar":
        return (
            "net_value_per_dollar_exact_desc",
            "net_value_exact_desc",
            "secondary_headroom_pct_desc",
            "scope_id_asc",
            "ad_variant_id_asc",
        )
    return (
        f"{ranking_metric_name}_exact_desc",
        "net_value_per_dollar_exact_desc",
        "secondary_headroom_pct_desc",
        "scope_id_asc",
        "ad_variant_id_asc",
    )


def _build_zero_fundable_reason(
    table: CaseCandidateTable,
    scored_candidates: Sequence[ScoredCandidate],
) -> str | None:
    if any(item.can_recommend_funding for item in scored_candidates):
        return None
    if table.zero_supported_candidates_reason is not None:
        return table.zero_supported_candidates_reason
    gated = [
        item
        for item in scored_candidates
        if item.disposition == "supported" and not item.passes_objective_gate
    ]
    if gated:
        codes = _dedupe_str(
            [reason.code for item in gated for reason in item.objective_gate_reasons]
        )
        return (
            f"All {len(gated)} supported candidate(s) failed objective-level gating "
            f"({', '.join(codes) or 'objective_gate_failed'}); no rollout funding recommended."
        )
    return "No fundable candidates remain after objective scoring."


# ---------------------------------------------------------------------------
# Candidate scorer
# ---------------------------------------------------------------------------


class CandidateScorer:
    """Deterministically score and rank candidates from a ``CaseCandidateTable``."""

    def score_table(self, table: CaseCandidateTable) -> CaseScoreTable:
        """Score every candidate in ``table`` without mutating HRO 3.1 evidence."""
        objective = table.objective
        direction = _direction_for_objective(objective)
        forecast_spec = table.directive_spec.forecast
        require_pos_nv = table.directive_spec.contribution_terms.require_positive_net_value
        per_dollar_nv = (
            objective == "net_value"
            and not forecast_spec.forecast_permitted
            and _requests_per_dollar_net_value(table.directive_spec.raw_question)
        )

        # Validate directive_spec case alignment, peer isolation, and unique candidate identities
        if table.directive_spec.case_id != table.case_id:
            raise ScoringProvenanceError(
                f"directive_spec.case_id={table.directive_spec.case_id!r} does not match "
                f"table.case_id={table.case_id!r}"
            )
        for pb in table.peer_benchmarks:
            if pb.provenance != "peer" or pb.can_drive_funding_decision is not False:
                raise ScoringProvenanceError(
                    f"peer benchmark {pb.delivery_id!r} violated non-fundable peer invariant"
                )
        seen_pairs: set[tuple[str, str]] = set()
        for cand in table.candidates:
            pair = (cand.scope_id, cand.ad_variant_id)
            if pair in seen_pairs:
                raise ScoringError(
                    f"duplicate candidate identity ({cand.scope_id!r}, {cand.ad_variant_id!r}) "
                    f"in CaseCandidateTable for case_id={table.case_id!r}"
                )
            seen_pairs.add(pair)

        # Score each client candidate independently
        provisional: list[ScoredCandidate] = [
            self._score_one_candidate(
                candidate=cand,
                table=table,
                direction=direction,
                per_dollar_nv=per_dollar_nv,
            )
            for cand in table.candidates
        ]

        # Deterministic total ordering
        ordered = sorted(provisional, key=_rank_sort_key)

        # Assign 1-based global and per-scope ranks strictly to fundable candidates
        finalized: list[ScoredCandidate] = []
        global_rank = 0
        scope_ranks: dict[str, int] = {}
        for item in ordered:
            if item.can_recommend_funding:
                global_rank += 1
                sc_rank = scope_ranks.get(item.scope_id, 0) + 1
                scope_ranks[item.scope_id] = sc_rank
                finalized.append(
                    ScoredCandidate(
                        case_id=item.case_id,
                        campaign_id=item.campaign_id,
                        scope_id=item.scope_id,
                        ad_variant_id=item.ad_variant_id,
                        delivery_ids=item.delivery_ids,
                        provenance=item.provenance,
                        candidate=item.candidate,
                        disposition=item.disposition,
                        objective=item.objective,
                        direction=item.direction,
                        score_basis=item.score_basis,
                        ranking_metric_name=item.ranking_metric_name,
                        score_value=item.score_value,
                        exact_score_value=item.exact_score_value,
                        score_unit=item.score_unit,
                        observed_metric=item.observed_metric,
                        projected_metric=item.projected_metric,
                        projected_outcomes=item.projected_outcomes,
                        proposed_spend_usd=item.proposed_spend_usd,
                        outcomes_per_100_usd=item.outcomes_per_100_usd,
                        net_value_per_dollar=item.net_value_per_dollar,
                        per_dollar_ranking_requested=item.per_dollar_ranking_requested,
                        is_positive_net_value=item.is_positive_net_value,
                        secondary_limit_passed=item.secondary_limit_passed,
                        secondary_satisfied_by_worst_case_bound=item.secondary_satisfied_by_worst_case_bound,
                        passes_objective_gate=item.passes_objective_gate,
                        can_recommend_funding=item.can_recommend_funding,
                        objective_gate_reasons=item.objective_gate_reasons,
                        rank=global_rank,
                        scope_rank=sc_rank,
                        tie_break_basis=item.tie_break_basis,
                        calculation=item.calculation,
                        uncertainty_flags=item.uncertainty_flags,
                        source_ids=item.source_ids,
                        source_references=item.source_references,
                    )
                )
            else:
                finalized.append(item)

        finalized_tuple = tuple(finalized)
        zero_reason = _build_zero_fundable_reason(table, finalized_tuple)

        return CaseScoreTable(
            case_id=table.case_id,
            campaign_id=table.campaign_id,
            as_of=table.as_of,
            as_of_raw=table.as_of_raw,
            objective=objective,
            direction=direction,
            budget_usd=table.budget_usd,
            secondary_metric=table.secondary_metric,
            secondary_operator=table.secondary_operator,
            secondary_limit_pct=table.secondary_limit_pct,
            forecast_permitted=forecast_spec.forecast_permitted,
            forecast_method=forecast_spec.forecast_method,
            require_positive_net_value=require_pos_nv,
            per_dollar_ranking_requested=per_dollar_nv,
            scored_candidates=finalized_tuple,
            peer_benchmarks=table.peer_benchmarks,
            zero_fundable_candidates_reason=zero_reason,
        )

    def score_graph(
        self,
        graph: EvidenceGraph,
        *,
        include_peer_benchmarks: bool = True,
        include_undelivered_campaign_ads: bool = False,
    ) -> CaseScoreTable:
        """Convenience helper to derive HRO 3.1 candidates and score them in one step."""
        candidate_table = derive_funding_candidates(
            graph,
            include_peer_benchmarks=include_peer_benchmarks,
            include_undelivered_campaign_ads=include_undelivered_campaign_ads,
        )
        return self.score_table(candidate_table)

    def _score_one_candidate(
        self,
        *,
        candidate: FundingCandidate,
        table: CaseCandidateTable,
        direction: ScoreDirection,
        per_dollar_nv: bool,
    ) -> ScoredCandidate:
        if candidate.provenance != "client":
            raise ScoringProvenanceError(
                f"candidate ({candidate.scope_id!r}, {candidate.ad_variant_id!r}) "
                f"has non-client provenance {candidate.provenance!r}"
            )
        if candidate.case_id != table.case_id or candidate.campaign_id != table.campaign_id:
            raise ScoringProvenanceError(
                f"candidate ({candidate.case_id!r}, {candidate.campaign_id!r}) does not match "
                f"table ({table.case_id!r}, {table.campaign_id!r})"
            )

        objective = table.objective
        req_refs = _request_refs_from_candidate(candidate)
        uncertainty_flags = list(candidate.evidence_quality.uncertainty_flags)
        gate_reasons: list[ConstraintReason] = []
        source_ids = list(candidate.source_ids)
        source_refs = list(candidate.source_references)

        # 1. Candidates that are unsupported or ineligible NEVER receive a funding score
        sec = candidate.secondary_metric
        wc_bound_ok = (
            candidate.evidence_quality.secondary_satisfied_by_worst_case_bound
            and (sec is None or sec.status == "pending")
        )
        sec_confirmed_ok = (
            candidate.secondary_limit_passed is True
            and sec is not None
            and sec.status == "confirmed"
            and sec.meets_limit is True
        )
        secondary_ok = sec_confirmed_ok or wc_bound_ok
        primary = candidate.primary_metric
        primary_confirmed = (
            primary is not None
            and primary.status == "confirmed"
            and primary.exact_value is not None
            and primary.exact_value.is_finite()
            and primary.value is not None
            and primary.value.is_finite()
        )

        if not candidate.can_fund or candidate.disposition != "supported":
            gate_reasons.append(
                ConstraintReason(
                    code=f"candidate_{candidate.disposition}",
                    category="evidence_support" if candidate.disposition == "unsupported" else "eligibility",
                    detail=(
                        f"Candidate ({candidate.scope_id}, {candidate.ad_variant_id}) has disposition="
                        f"{candidate.disposition!r}; no funding score assigned."
                    ),
                    source_ids=candidate.source_ids,
                    source_references=candidate.source_references,
                )
            )
            return self._build_unscored(
                candidate=candidate,
                objective=objective,
                direction=direction,
                per_dollar_nv=per_dollar_nv,
                gate_reasons=gate_reasons,
                uncertainty_flags=uncertainty_flags,
                source_ids=source_ids,
                source_refs=source_refs,
            )

        # Defensive hard-constraint and contract validation on supported candidates
        if primary is not None and primary.name != objective:
            raise ScoringError(
                f"candidate ({candidate.scope_id!r}, {candidate.ad_variant_id!r}) "
                f"primary_metric.name={primary.name!r} does not match table objective={objective!r}"
            )

        if (
            not candidate.feasible_max_spend_usd.is_finite()
            or candidate.feasible_max_spend_usd <= Decimal("0")
        ):
            gate_reasons.append(
                ConstraintReason(
                    code="non_positive_feasible_spend",
                    category="capacity",
                    detail=(
                        f"Candidate ({candidate.scope_id}, {candidate.ad_variant_id}) has "
                        f"non-positive feasible_max_spend_usd={candidate.feasible_max_spend_usd}."
                    ),
                    source_ids=candidate.source_ids,
                    source_references=candidate.source_references,
                )
            )
            return self._build_unscored(
                candidate=candidate,
                objective=objective,
                direction=direction,
                per_dollar_nv=per_dollar_nv,
                gate_reasons=gate_reasons,
                uncertainty_flags=uncertainty_flags,
                source_ids=source_ids,
                source_refs=source_refs,
            )

        if not secondary_ok:
            gate_reasons.append(
                ConstraintReason(
                    code="secondary_limit_not_satisfied",
                    category="eligibility",
                    detail=(
                        f"Candidate ({candidate.scope_id}, {candidate.ad_variant_id}) did not pass "
                        f"secondary limit {table.secondary_metric} {table.secondary_operator} "
                        f"{table.secondary_limit_pct}%."
                    ),
                    source_ids=candidate.source_ids,
                    source_references=candidate.source_references,
                )
            )
            return self._build_unscored(
                candidate=candidate,
                objective=objective,
                direction=direction,
                per_dollar_nv=per_dollar_nv,
                gate_reasons=gate_reasons,
                uncertainty_flags=uncertainty_flags,
                source_ids=source_ids,
                source_refs=source_refs,
            )

        if not primary_confirmed:
            gate_reasons.append(
                ConstraintReason(
                    code="primary_metric_not_confirmed",
                    category="evidence_support",
                    detail=(
                        f"Candidate ({candidate.scope_id}, {candidate.ad_variant_id}) lacks a "
                        "confirmed finite primary metric."
                    ),
                    source_ids=candidate.source_ids,
                    source_references=candidate.source_references,
                )
            )
            return self._build_unscored(
                candidate=candidate,
                objective=objective,
                direction=direction,
                per_dollar_nv=per_dollar_nv,
                gate_reasons=gate_reasons,
                uncertainty_flags=uncertainty_flags,
                source_ids=source_ids,
                source_refs=source_refs,
            )

        table_require_pos_nv = table.directive_spec.contribution_terms.require_positive_net_value
        if table_require_pos_nv != candidate.directives.require_positive_net_value:
            gate_reasons.append(
                ConstraintReason(
                    code="conflicting_require_positive_net_value_directive",
                    category="conflict",
                    detail=(
                        f"Table require_positive_net_value={table_require_pos_nv} conflicts with "
                        f"candidate ({candidate.scope_id}, {candidate.ad_variant_id}) "
                        f"require_positive_net_value={candidate.directives.require_positive_net_value}."
                    ),
                    source_ids=_dedupe_str((*candidate.source_ids, table.case_id)),
                    source_references=_dedupe_refs((*candidate.source_references, *req_refs)),
                )
            )
            return self._build_unscored(
                candidate=candidate,
                objective=objective,
                direction=direction,
                per_dollar_nv=per_dollar_nv,
                gate_reasons=gate_reasons,
                uncertainty_flags=uncertainty_flags,
                source_ids=source_ids,
                source_refs=source_refs,
            )

        assert primary is not None and primary.exact_value is not None

        # 2. Compute permitted linear spend-scaling forecast ONLY when explicitly permitted;
        #    fail closed to unscored (score_basis="none", score_value=None) if required forecast fails.
        forecast_spec = table.directive_spec.forecast
        projected_outcomes: MetricResult | None = None
        projected_metric: MetricResult | None = None
        proposed_spend: Decimal | None = None

        if forecast_spec.forecast_permitted:
            if forecast_spec.forecast_method != "linear_spend_scaling":
                gate_reasons.append(
                    ConstraintReason(
                        code="unsupported_forecast_method",
                        category="request_term",
                        detail=(
                            f"Forecast is permitted/required for ({candidate.scope_id}, "
                            f"{candidate.ad_variant_id}), but forecast_method="
                            f"{forecast_spec.forecast_method!r} is unsupported."
                        ),
                        source_ids=_dedupe_str((*candidate.source_ids, table.case_id)),
                        source_references=_dedupe_refs((*candidate.source_references, *req_refs)),
                    )
                )
                return self._build_unscored(
                    candidate=candidate,
                    objective=objective,
                    direction=direction,
                    per_dollar_nv=per_dollar_nv,
                    gate_reasons=gate_reasons,
                    uncertainty_flags=uncertainty_flags,
                    source_ids=source_ids,
                    source_refs=source_refs,
                )
            if (
                forecast_spec.require_settled_secondary_for_forecast
                and not candidate.evidence_quality.has_confirmed_secondary
                and not wc_bound_ok
            ):
                gate_reasons.append(
                    ConstraintReason(
                        code="forecast_requires_settled_secondary",
                        category="evidence_support",
                        detail=(
                            f"Forecast requires a settled secondary rate for "
                            f"({candidate.scope_id}, {candidate.ad_variant_id})."
                        ),
                        source_ids=_dedupe_str((*candidate.source_ids, table.case_id)),
                        source_references=_dedupe_refs((*candidate.source_references, *req_refs)),
                    )
                )
                return self._build_unscored(
                    candidate=candidate,
                    objective=objective,
                    direction=direction,
                    per_dollar_nv=per_dollar_nv,
                    gate_reasons=gate_reasons,
                    uncertainty_flags=uncertainty_flags,
                    source_ids=source_ids,
                    source_refs=source_refs,
                )

            proposed_spend = (
                candidate.indivisible_block_usd
                if candidate.indivisible_block_usd is not None
                else candidate.feasible_max_spend_usd
            )
            if (
                candidate.spend_usd is None
                or not candidate.spend_usd.is_finite()
                or candidate.spend_usd <= 0
                or not proposed_spend.is_finite()
                or proposed_spend <= 0
                or proposed_spend > candidate.feasible_max_spend_usd
            ):
                gate_reasons.append(
                    ConstraintReason(
                        code="forecast_inputs_unavailable",
                        category="evidence_support",
                        detail=(
                            f"Cannot project linear spend scaling for ({candidate.scope_id}, "
                            f"{candidate.ad_variant_id}) with historical_spend={candidate.spend_usd}, "
                            f"proposed_spend={proposed_spend}, feasible_max={candidate.feasible_max_spend_usd}."
                        ),
                        source_ids=_dedupe_str((*candidate.source_ids, table.case_id)),
                        source_references=_dedupe_refs((*candidate.source_references, *req_refs)),
                    )
                )
                return self._build_unscored(
                    candidate=candidate,
                    objective=objective,
                    direction=direction,
                    per_dollar_nv=per_dollar_nv,
                    gate_reasons=gate_reasons,
                    uncertainty_flags=uncertainty_flags,
                    source_ids=source_ids,
                    source_refs=source_refs,
                )

            proj_src_ids = _dedupe_str((*primary.calculation.source_ids, table.case_id))
            proj_src_refs = _dedupe_refs((*primary.calculation.source_references, *req_refs))
            projected_outcomes = calculate_projected_outcomes(
                proposed_spend_usd=proposed_spend,
                historical_spend_usd=candidate.spend_usd,
                historical_outcomes=candidate.qualifying_outcomes,
                historical_status=candidate.qualifying_outcomes_status,
                round_down=forecast_spec.round_outcomes_down,
                source_ids=proj_src_ids,
                source_references=proj_src_refs,
                as_of_raw=table.as_of_raw,
            )
            if objective == "max_confirmed_outcomes":
                projected_metric = projected_outcomes
            elif objective == "net_value":
                eff_val = _parse_optional_decimal(
                    primary.calculation.inputs.get("outcome_value_usd"),
                    "outcome_value_usd",
                )
                eff_inc = _parse_optional_decimal(
                    primary.calculation.inputs.get("effective_incentive_cost_usd"),
                    "effective_incentive_cost_usd",
                )
                projected_metric = calculate_projected_net_value(
                    proposed_spend_usd=proposed_spend,
                    historical_spend_usd=candidate.spend_usd,
                    historical_outcomes=candidate.qualifying_outcomes,
                    outcome_value_usd=eff_val,
                    incentive_cost_usd=eff_inc,
                    historical_status=candidate.qualifying_outcomes_status,
                    round_down_outcomes=forecast_spec.round_outcomes_down,
                    source_ids=proj_src_ids,
                    source_references=proj_src_refs,
                    as_of_raw=table.as_of_raw,
                )

            if objective in {"max_confirmed_outcomes", "net_value"}:
                if (
                    projected_metric is None
                    or projected_metric.status != "projected"
                    or projected_metric.exact_value is None
                    or not projected_metric.exact_value.is_finite()
                ):
                    gate_reasons.append(
                        ConstraintReason(
                            code="forecast_unavailable",
                            category="evidence_support",
                            detail=(
                                f"Permitted forecast could not be computed for "
                                f"({candidate.scope_id}, {candidate.ad_variant_id})."
                            ),
                            source_ids=proj_src_ids,
                            source_references=proj_src_refs,
                        )
                    )
                    return self._build_unscored(
                        candidate=candidate,
                        objective=objective,
                        direction=direction,
                        per_dollar_nv=per_dollar_nv,
                        gate_reasons=gate_reasons,
                        uncertainty_flags=uncertainty_flags,
                        source_ids=source_ids,
                        source_refs=source_refs,
                    )
                uncertainty_flags.append("uses_permitted_linear_forecast")
            elif projected_outcomes.status != "projected":
                gate_reasons.append(
                    ConstraintReason(
                        code="forecast_unavailable",
                        category="evidence_support",
                        detail=(
                            f"Permitted forecast could not be computed for "
                            f"({candidate.scope_id}, {candidate.ad_variant_id})."
                        ),
                        source_ids=proj_src_ids,
                        source_references=proj_src_refs,
                    )
                )
                return self._build_unscored(
                    candidate=candidate,
                    objective=objective,
                    direction=direction,
                    per_dollar_nv=per_dollar_nv,
                    gate_reasons=gate_reasons,
                    uncertainty_flags=uncertainty_flags,
                    source_ids=source_ids,
                    source_refs=source_refs,
                )

        # 3. Select active decision score basis & calculation audit record
        score_basis: ScoreBasis
        ranking_metric_name: ObjectiveRankingMetric
        score_value: Decimal | None
        exact_score_value: Decimal | None
        score_unit: MetricUnit | None
        calc: ScoreCalculation

        if (
            objective in {"max_confirmed_outcomes", "net_value"}
            and projected_metric is not None
            and projected_metric.status == "projected"
            and projected_metric.exact_value is not None
        ):
            score_basis = "projected"
            ranking_metric_name = (
                "projected_outcomes" if objective == "max_confirmed_outcomes" else "projected_net_value"
            )
            score_value = projected_metric.value
            exact_score_value = projected_metric.exact_value
            score_unit = projected_metric.unit
            calc = ScoreCalculation.create(
                formula=projected_metric.calculation.formula,
                inputs=projected_metric.calculation.inputs,
                exact_score=exact_score_value,
                display_score=score_value,
                unit=score_unit,
                rounding_mode=projected_metric.calculation.rounding_mode,
                decimal_places=projected_metric.calculation.decimal_places,
                source_ids=projected_metric.calculation.source_ids,
                source_references=projected_metric.calculation.source_references,
            )
            source_ids.extend(projected_metric.calculation.source_ids)
            source_refs.extend(projected_metric.calculation.source_references)
        elif per_dollar_nv:
            nv_pd = candidate.net_value_per_dollar
            if (
                nv_pd is None
                or nv_pd.status != "confirmed"
                or nv_pd.exact_value is None
                or not nv_pd.exact_value.is_finite()
                or nv_pd.value is None
                or not nv_pd.value.is_finite()
            ):
                gate_reasons.append(
                    ConstraintReason(
                        code="per_dollar_metric_unavailable",
                        category="evidence_support",
                        detail=(
                            f"Per-dollar net contribution ranking was requested, but "
                            f"({candidate.scope_id}, {candidate.ad_variant_id}) lacks a confirmed "
                            "finite net_value_per_dollar metric; failing closed rather than mixing units."
                        ),
                        source_ids=_dedupe_str((*candidate.source_ids, table.case_id)),
                        source_references=_dedupe_refs((*candidate.source_references, *req_refs)),
                    )
                )
                return self._build_unscored(
                    candidate=candidate,
                    objective=objective,
                    direction=direction,
                    per_dollar_nv=per_dollar_nv,
                    gate_reasons=gate_reasons,
                    uncertainty_flags=uncertainty_flags,
                    source_ids=source_ids,
                    source_refs=source_refs,
                )
            score_basis = "observed"
            ranking_metric_name = "net_value_per_dollar"
            score_value = nv_pd.value
            exact_score_value = nv_pd.exact_value
            score_unit = nv_pd.unit
            calc = ScoreCalculation.create(
                formula=nv_pd.calculation.formula,
                inputs=nv_pd.calculation.inputs,
                exact_score=exact_score_value,
                display_score=score_value,
                unit=score_unit,
                rounding_mode=nv_pd.calculation.rounding_mode,
                decimal_places=nv_pd.calculation.decimal_places,
                source_ids=_dedupe_str((*nv_pd.calculation.source_ids, table.case_id)),
                source_references=_dedupe_refs((*nv_pd.calculation.source_references, *req_refs)),
            )
        else:
            score_basis = "observed"
            ranking_metric_name = objective
            score_value = primary.value
            exact_score_value = primary.exact_value
            score_unit = primary.unit
            calc = ScoreCalculation.create(
                formula=primary.calculation.formula,
                inputs=primary.calculation.inputs,
                exact_score=exact_score_value,
                display_score=score_value,
                unit=score_unit,
                rounding_mode=primary.calculation.rounding_mode,
                decimal_places=primary.calculation.decimal_places,
                source_ids=primary.calculation.source_ids,
                source_references=primary.calculation.source_references,
            )

        # 4. Enforce signed net-value positivity gate when directed by request
        is_positive_nv: bool | None = None
        if objective == "net_value":
            active_nv_exact = (
                projected_metric.exact_value
                if score_basis == "projected" and projected_metric is not None
                else primary.exact_value
            )
            if active_nv_exact is not None:
                is_positive_nv = active_nv_exact > Decimal("0")
                if not is_positive_nv:
                    uncertainty_flags.append("non_positive_net_value")
                if table_require_pos_nv and not is_positive_nv:
                    active_nv_display = (
                        projected_metric.value
                        if score_basis == "projected" and projected_metric is not None
                        else primary.value
                    )
                    gate_reasons.append(
                        ConstraintReason(
                            code="non_positive_net_value",
                            category="request_term",
                            detail=(
                                f"Candidate ({candidate.scope_id}, {candidate.ad_variant_id}) has "
                                f"{score_basis} net value ${active_nv_display} <= $0; request "
                                "requires positive net value."
                            ),
                            source_ids=_dedupe_str((*calc.source_ids, table.case_id)),
                            source_references=_dedupe_refs((*calc.source_references, *req_refs)),
                        )
                    )

        deduped_gate_reasons = _dedupe_reasons(gate_reasons)
        passes_objective_gate = len(deduped_gate_reasons) == 0
        can_recommend = candidate.can_fund and passes_objective_gate

        return ScoredCandidate(
            case_id=candidate.case_id,
            campaign_id=candidate.campaign_id,
            scope_id=candidate.scope_id,
            ad_variant_id=candidate.ad_variant_id,
            delivery_ids=candidate.delivery_ids,
            provenance="client",
            candidate=candidate,
            disposition=candidate.disposition,
            objective=objective,
            direction=direction,
            score_basis=score_basis,
            ranking_metric_name=ranking_metric_name,
            score_value=score_value,
            exact_score_value=exact_score_value,
            score_unit=score_unit,
            observed_metric=primary,
            projected_metric=projected_metric,
            projected_outcomes=projected_outcomes,
            proposed_spend_usd=proposed_spend,
            outcomes_per_100_usd=candidate.outcomes_per_100_usd,
            net_value_per_dollar=candidate.net_value_per_dollar,
            per_dollar_ranking_requested=per_dollar_nv,
            is_positive_net_value=is_positive_nv,
            secondary_limit_passed=candidate.secondary_limit_passed,
            secondary_satisfied_by_worst_case_bound=(
                candidate.evidence_quality.secondary_satisfied_by_worst_case_bound
            ),
            passes_objective_gate=passes_objective_gate,
            can_recommend_funding=can_recommend,
            objective_gate_reasons=deduped_gate_reasons,
            rank=None,
            scope_rank=None,
            tie_break_basis=_tie_break_basis_for(objective, ranking_metric_name),
            calculation=calc,
            uncertainty_flags=_dedupe_str(uncertainty_flags),
            source_ids=_dedupe_str(source_ids),
            source_references=_dedupe_refs(source_refs),
        )

    def _build_unscored(
        self,
        *,
        candidate: FundingCandidate,
        objective: Objective,
        direction: ScoreDirection,
        per_dollar_nv: bool,
        gate_reasons: Sequence[ConstraintReason],
        uncertainty_flags: Sequence[str],
        source_ids: Sequence[str],
        source_refs: Sequence[EvidenceReference],
    ) -> ScoredCandidate:
        calc = ScoreCalculation.create(
            formula="unscored_not_fundable",
            inputs={
                "disposition": candidate.disposition,
                "can_fund": int(candidate.can_fund),
                "primary_status": (
                    candidate.primary_metric.status if candidate.primary_metric is not None else None
                ),
                "secondary_status": (
                    candidate.secondary_metric.status if candidate.secondary_metric is not None else None
                ),
                "secondary_limit_passed": (
                    None if candidate.secondary_limit_passed is None else int(candidate.secondary_limit_passed)
                ),
            },
            exact_score=None,
            display_score=None,
            unit=None,
            rounding_mode="NONE",
            decimal_places=None,
            source_ids=source_ids,
            source_references=source_refs,
        )
        return ScoredCandidate(
            case_id=candidate.case_id,
            campaign_id=candidate.campaign_id,
            scope_id=candidate.scope_id,
            ad_variant_id=candidate.ad_variant_id,
            delivery_ids=candidate.delivery_ids,
            provenance="client",
            candidate=candidate,
            disposition=candidate.disposition,
            objective=objective,
            direction=direction,
            score_basis="none",
            ranking_metric_name=None,
            score_value=None,
            exact_score_value=None,
            score_unit=None,
            observed_metric=candidate.primary_metric,
            projected_metric=None,
            projected_outcomes=None,
            proposed_spend_usd=None,
            outcomes_per_100_usd=candidate.outcomes_per_100_usd,
            net_value_per_dollar=candidate.net_value_per_dollar,
            per_dollar_ranking_requested=per_dollar_nv,
            is_positive_net_value=None,
            secondary_limit_passed=candidate.secondary_limit_passed,
            secondary_satisfied_by_worst_case_bound=(
                candidate.evidence_quality.secondary_satisfied_by_worst_case_bound
            ),
            passes_objective_gate=False,
            can_recommend_funding=False,
            objective_gate_reasons=_dedupe_reasons(gate_reasons),
            rank=None,
            scope_rank=None,
            tie_break_basis=_tie_break_basis_for(objective, None),
            calculation=calc,
            uncertainty_flags=_dedupe_str(uncertainty_flags),
            source_ids=_dedupe_str(source_ids),
            source_references=_dedupe_refs(source_refs),
        )


def score_candidates(table: CaseCandidateTable) -> CaseScoreTable:
    """Convenience entry point to score a derived ``CaseCandidateTable``."""
    return CandidateScorer().score_table(table)


def score_case_graph(
    graph: EvidenceGraph,
    *,
    include_peer_benchmarks: bool = True,
    include_undelivered_campaign_ads: bool = False,
) -> CaseScoreTable:
    """Convenience entry point to derive and score candidates directly from a graph."""
    return CandidateScorer().score_graph(
        graph,
        include_peer_benchmarks=include_peer_benchmarks,
        include_undelivered_campaign_ads=include_undelivered_campaign_ads,
    )
