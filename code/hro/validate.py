"""Independent semantic validation and bounded mechanical repair for campaign plans.

HRO 3.5 blocks invalid ``CampaignPlan`` instances before CSV serialization and
permits only safe, deterministic mechanical repairs (canonical ordering and
verified-reference deduplication) that never alter semantic meaning.

Non-negotiable boundaries:
- Never invent evidence, metrics, creative recommendations, or experiments.
- Never alter allocation amounts, eligibility, metric values/statuses, or
  secondary-limit verdicts to make an invalid plan pass.
- Never silently drop peer, unknown, cross-case, or fabricated references.
- Always fail closed with ``PlanValidationError`` carrying exact ``case_id``,
  ``field``, ``code``, and diagnostic message on every semantic violation.
- Valid plans produced by HRO 3.4 pass idempotently with zero repairs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields, is_dataclass, replace
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from .allocator import (
    CaseAllocationPlan,
    FixedBookingOption,
    FixedBookingPlan,
    parse_fixed_booking_plan,
)
from .candidates import CaseCandidateTable, derive_funding_candidates
from .comparisons import AnalyzedComparison, CaseComparisons, analyze_case_comparisons
from .evidence import EvidenceGraph
from .planner import (
    CampaignPlan,
    PendingAlternativeSummary,
    PlanAllocationEntry,
    PlanComparisonEntry,
    PlanCreativeRecommendation,
    PlanDecisionMetricEntry,
    PlanEvidenceRefEntry,
    _NON_PEER_PROVENANCES,
    _SOURCE_TYPE_ORDER,
    _build_allowed_reference_index,
    _dedupe_refs,
    _dedupe_str,
)
from .provenance import EvidenceReference
from .scoring import CaseScoreTable, ScoredCandidate, score_candidates


ValidationSeverity = Literal["error", "warning"]
RepairCode = Literal[
    "canonical_metric_order",
    "canonical_comparison_order",
    "canonical_evidence_ref_order",
    "canonical_pending_order",
    "deduplicate_source_refs",
]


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


def _parse_optional_iso_date(raw: str | None) -> date | None:
    if not raw or not raw.strip():
        return None
    try:
        return date.fromisoformat(raw.strip()[:10])
    except ValueError:
        return None


def _exact_rate_meets_limit(
    numerator: int,
    denominator: int,
    operator: str,
    limit_pct: Decimal,
) -> bool:
    if denominator <= 0:
        return False
    rate_pct = (Decimal(numerator) * Decimal("100")) / Decimal(denominator)
    if operator == "<=":
        return rate_pct <= limit_pct
    if operator == "<":
        return rate_pct < limit_pct
    if operator == ">=":
        return rate_pct >= limit_pct
    if operator == ">":
        return rate_pct > limit_pct
    return False


# ---------------------------------------------------------------------------
# Immutable validation diagnostics, repair records, and exception
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ValidationDiagnostic:
    """One structured semantic violation or advisory warning."""

    case_id: str
    field: str
    code: str
    severity: ValidationSeverity
    message: str

    def to_trace_dict(self) -> dict[str, object]:
        return _to_primitive(self)


@dataclass(frozen=True, slots=True)
class RepairAction:
    """Audit record of one safe, deterministic mechanical repair."""

    case_id: str
    field: str
    code: RepairCode
    detail: str

    def to_trace_dict(self) -> dict[str, object]:
        return _to_primitive(self)


class PlanValidationError(ValueError):
    """Raised when a ``CampaignPlan`` fails one or more semantic validation checks."""

    def __init__(
        self,
        case_id: str,
        diagnostics: Sequence[ValidationDiagnostic],
        repairs: Sequence[RepairAction] = (),
    ) -> None:
        self.case_id = case_id
        self.diagnostics = tuple(diagnostics)
        self.repairs = tuple(repairs)
        errors = [d for d in self.diagnostics if d.severity == "error"]
        summary_lines = [
            f"[{d.field}] ({d.code}): {d.message}" for d in errors[:10]
        ]
        if len(errors) > 10:
            summary_lines.append(f"... and {len(errors) - 10} additional error(s)")
        super().__init__(
            f"CampaignPlan semantic validation failed for {case_id!r} with {len(errors)} error(s): "
            + "; ".join(summary_lines)
        )


@dataclass(frozen=True, slots=True)
class PlanValidationResult:
    """Complete deterministic validation outcome, diagnostics, and mechanical repairs."""

    case_id: str
    is_valid: bool
    validated_plan: CampaignPlan | None
    diagnostics: tuple[ValidationDiagnostic, ...]
    repairs: tuple[RepairAction, ...]

    @property
    def errors(self) -> tuple[ValidationDiagnostic, ...]:
        return tuple(d for d in self.diagnostics if d.severity == "error")

    @property
    def warnings(self) -> tuple[ValidationDiagnostic, ...]:
        return tuple(d for d in self.diagnostics if d.severity == "warning")

    @property
    def repaired(self) -> bool:
        return bool(self.repairs)

    def to_trace_dict(self) -> dict[str, object]:
        return _to_primitive(self)

    def to_trace_json(self) -> str:
        return json.dumps(self.to_trace_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


# ---------------------------------------------------------------------------
# Independent semantic validator & bounded mechanical repairer
# ---------------------------------------------------------------------------


class CampaignPlanValidator:
    """Independently validate a ``CampaignPlan`` against its ``EvidenceGraph``."""

    def validate(
        self,
        plan: CampaignPlan,
        graph: EvidenceGraph,
        *,
        candidate_table: CaseCandidateTable | None = None,
        score_table: CaseScoreTable | None = None,
        allocation_plan: CaseAllocationPlan | None = None,
        comparisons: CaseComparisons | None = None,
        fixed_booking_plan: FixedBookingPlan | None = None,
        include_peer_benchmarks: bool = True,
        include_undelivered_campaign_ads: bool = False,
        allow_mechanical_repairs: bool = True,
        raise_on_error: bool = False,
    ) -> PlanValidationResult:
        """Validate ``plan`` independently against ``graph`` and upstream truth.

        Always derives authoritative client truth from ``graph`` (rather than
        blindly trusting caller-supplied ``score_table`` or ``allocation_plan``
        when they contradict ``graph``) and applies only safe mechanical
        repairs when ``allow_mechanical_repairs=True`` and zero semantic errors
        exist.
        """
        case_id = graph.request.case_id
        diagnostics: list[ValidationDiagnostic] = []
        repairs: list[RepairAction] = []

        def _err(field: str, code: str, message: str) -> None:
            diagnostics.append(
                ValidationDiagnostic(
                    case_id=case_id,
                    field=field,
                    code=code,
                    severity="error",
                    message=message,
                )
            )

        req = graph.request
        allowed_refs_by_id, peer_identities = _build_allowed_reference_index(graph)

        # Independently derive authoritative upstream truth directly from graph
        auth_candidate_table = derive_funding_candidates(
            graph,
            include_peer_benchmarks=include_peer_benchmarks,
            include_undelivered_campaign_ads=include_undelivered_campaign_ads,
        )
        auth_score_table = score_candidates(auth_candidate_table)
        auth_comparisons = analyze_case_comparisons(graph, include_peer=False)

        # If caller also passed candidate_table / score_table / allocation_plan / comparisons, cross-check case identity
        if candidate_table is not None:
            if candidate_table.case_id != req.case_id or candidate_table.campaign_id != req.campaign_id:
                _err(
                    "candidate_table",
                    "cross_case_candidate_table",
                    f"supplied candidate_table ({candidate_table.case_id!r}, {candidate_table.campaign_id!r}) "
                    f"does not match graph ({req.case_id!r}, {req.campaign_id!r})",
                )
        if score_table is not None:
            if score_table.case_id != req.case_id or score_table.campaign_id != req.campaign_id:
                _err(
                    "score_table",
                    "cross_case_score_table",
                    f"supplied score_table ({score_table.case_id!r}, {score_table.campaign_id!r}) "
                    f"does not match graph ({req.case_id!r}, {req.campaign_id!r})",
                )
        if allocation_plan is not None:
            if allocation_plan.case_id != req.case_id or allocation_plan.campaign_id != req.campaign_id:
                _err(
                    "allocation_plan",
                    "cross_case_allocation_plan",
                    f"supplied allocation_plan ({allocation_plan.case_id!r}, {allocation_plan.campaign_id!r}) "
                    f"does not match graph ({req.case_id!r}, {req.campaign_id!r})",
                )
        if comparisons is not None:
            if comparisons.case_id != req.case_id or comparisons.campaign_id != req.campaign_id:
                _err(
                    "comparisons",
                    "cross_case_comparisons",
                    f"supplied comparisons ({comparisons.case_id!r}, {comparisons.campaign_id!r}) "
                    f"does not match graph ({req.case_id!r}, {req.campaign_id!r})",
                )

        # ------------------------------------------------------------------
        # 1. Top-level plan identity, cutoff, objective, budget, peer isolation
        # ------------------------------------------------------------------
        if plan.case_id != req.case_id:
            _err("case_id", "case_id_mismatch", f"plan.case_id={plan.case_id!r} != request.case_id={req.case_id!r}")
        if plan.campaign_id != req.campaign_id:
            _err(
                "campaign_id",
                "campaign_id_mismatch",
                f"plan.campaign_id={plan.campaign_id!r} != request.campaign_id={req.campaign_id!r}",
            )
        if plan.as_of != req.as_of:
            _err("as_of", "cutoff_mismatch", f"plan.as_of={plan.as_of} != request.as_of={req.as_of}")
        if plan.objective != req.objective:
            _err(
                "objective",
                "objective_mismatch",
                f"plan.objective={plan.objective!r} != request.objective={req.objective!r}",
            )
        if plan.budget_usd != req.budget_usd:
            _err(
                "budget_usd",
                "budget_mismatch",
                f"plan.budget_usd=${plan.budget_usd} != request.budget_usd=${req.budget_usd}",
            )

        alloc_sum = sum((a.allocation_usd for a in plan.allocations), Decimal("0"))
        if alloc_sum != plan.total_allocated_usd:
            _err(
                "total_allocated_usd",
                "budget_reconciliation_failed",
                f"plan.total_allocated_usd=${plan.total_allocated_usd} != sum(allocations)=${alloc_sum}",
            )
        if plan.total_allocated_usd + plan.unallocated_budget_usd != req.budget_usd:
            _err(
                "unallocated_budget_usd",
                "budget_reconciliation_failed",
                f"total_allocated (${plan.total_allocated_usd}) + unallocated (${plan.unallocated_budget_usd}) "
                f"!= request budget (${req.budget_usd})",
            )
        if plan.total_allocated_usd < 0 or plan.unallocated_budget_usd < 0:
            _err(
                "unallocated_budget_usd",
                "negative_budget",
                f"negative allocation/unallocated budget: allocated=${plan.total_allocated_usd}, "
                f"unallocated=${plan.unallocated_budget_usd}",
            )
        if allocation_plan is not None and allocation_plan.case_id == req.case_id:
            plan_alloc_map = {(a.scope_id, a.ad_variant_id): a.allocation_usd for a in plan.allocations}
            ap_alloc_map = {(a.scope_id, a.ad_variant_id): a.allocation_usd for a in allocation_plan.allocations}
            if plan_alloc_map != ap_alloc_map:
                _err(
                    "allocations",
                    "allocation_plan_mismatch",
                    f"plan allocations {plan_alloc_map!r} disagree with supplied allocation_plan {ap_alloc_map!r}",
                )

        for idx, pb in enumerate(plan.peer_benchmarks):
            if pb.provenance != "peer" or pb.can_drive_funding_decision is not False:
                _err(
                    f"peer_benchmarks[{idx}]",
                    "peer_isolation_violation",
                    f"peer benchmark {pb.delivery_id!r} violated non-fundable peer invariant",
                )

        # Build authoritative client lookups from graph and auth_score_table
        client_scopes_by_id = {se.scope.scope_id: se.scope for se in graph.client.scopes}
        client_ad_ids = {ad.ad_id for ad in graph.client.ads}
        for se in graph.client.scopes:
            for de in se.deliveries:
                client_ad_ids.add(de.ad.ad_id)
        peer_ad_ids: set[str] = set()
        peer_scope_ids: set[str] = set()
        if graph.peer is not None:
            peer_ad_ids.update(ad.ad_id for ad in graph.peer.ads)
            for se in graph.peer.scopes:
                peer_scope_ids.add(se.scope.scope_id)
                for de in se.deliveries:
                    peer_ad_ids.add(de.ad.ad_id)

        auth_scored_by_pair: dict[tuple[str, str], ScoredCandidate] = {
            (sc.scope_id, sc.ad_variant_id): sc for sc in auth_score_table.scored_candidates
        }

        # Extract authoritative shared-cap group, max_blocks_to_book, and fixed-bundle directive
        auth_shared_ads: tuple[str, ...] = ()
        auth_shared_cap: Decimal | None = None
        auth_max_blocks: int | None = None
        for sc in auth_score_table.scored_candidates:
            d = sc.candidate.directives
            if d.in_shared_cap_group and d.shared_cap_ad_ids:
                auth_shared_ads = d.shared_cap_ad_ids
                auth_shared_cap = d.active_shared_cap_usd
            if d.max_blocks_to_book is not None:
                auth_max_blocks = (
                    d.max_blocks_to_book
                    if auth_max_blocks is None
                    else min(auth_max_blocks, d.max_blocks_to_book)
                )
        auth_shared_set = frozenset(auth_shared_ads)
        has_custom_fixed_bundles = any(
            w.code == "custom_fixed_booking_options"
            for w in auth_candidate_table.directive_spec.warnings
        )

        # Helper to validate any EvidenceReference sequence strictly against graph.references + cutoff
        def _validate_ref_chain(
            refs: Sequence[EvidenceReference],
            claimed_source_ids: Sequence[str],
            field: str,
            *,
            require_non_empty: bool,
        ) -> tuple[EvidenceReference, ...]:
            if require_non_empty and not refs:
                _err(field, "missing_evidence_refs", f"{field} has no supporting EvidenceReference records")
                return ()
            valid_refs: list[EvidenceReference] = []
            valid_ids: set[str] = set()
            for r_idx, ref in enumerate(refs):
                if ref.provenance == "peer" or ref.identity in peer_identities:
                    _err(
                        f"{field}.source_references[{r_idx}]",
                        "peer_evidence_leak",
                        f"peer reference {ref.source_id!r} ({ref.source_type!r}) cannot support client field {field}",
                    )
                    continue
                canonical = allowed_refs_by_id.get(ref.identity)
                if canonical is None:
                    _err(
                        f"{field}.source_references[{r_idx}]",
                        "dangling_evidence_ref",
                        f"reference {ref.source_id!r} ({ref.source_type!r}) does not exist in graph.references",
                    )
                    continue
                pub_date = _parse_optional_iso_date(canonical.published_on_raw)
                if pub_date is not None and pub_date > req.as_of:
                    _err(
                        f"{field}.source_references[{r_idx}]",
                        "cutoff_violation",
                        f"reference {canonical.source_id!r} published_on={canonical.published_on_raw!r} "
                        f"exceeds as_of={req.as_of}",
                    )
                    continue
                eff_date = _parse_optional_iso_date(canonical.effective_on_raw)
                if eff_date is not None and eff_date > req.as_of:
                    _err(
                        f"{field}.source_references[{r_idx}]",
                        "cutoff_violation",
                        f"reference {canonical.source_id!r} effective_on={canonical.effective_on_raw!r} "
                        f"exceeds as_of={req.as_of}",
                    )
                    continue
                valid_refs.append(canonical)
                valid_ids.add(canonical.source_id)
            for sid in claimed_source_ids:
                if sid not in valid_ids:
                    _err(
                        f"{field}.source_ids",
                        "fabricated_source_id",
                        f"claimed source_id {sid!r} is not backed by verified source_references",
                    )
            return tuple(valid_refs)

        # ------------------------------------------------------------------
        # 2. Allocation integrity
        # ------------------------------------------------------------------
        seen_alloc_pairs: set[tuple[str, str]] = set()
        scope_totals: dict[str, Decimal] = {}
        shared_total = Decimal("0")
        required_cited_ids: set[str] = set()
        repaired_allocs: list[PlanAllocationEntry] = []

        for idx, alloc in enumerate(plan.allocations):
            field = f"allocations[{idx}]"
            pair = (alloc.scope_id, alloc.ad_variant_id)
            if pair in seen_alloc_pairs:
                _err(field, "duplicate_allocation", f"duplicate allocation for {pair!r}")
                continue
            seen_alloc_pairs.add(pair)

            if alloc.scope_id in peer_scope_ids or (
                alloc.ad_variant_id in peer_ad_ids and alloc.ad_variant_id not in client_ad_ids
            ):
                _err(field, "peer_allocation", f"allocation {pair!r} targets peer evidence")
                continue
            if alloc.scope_id not in client_scopes_by_id or alloc.ad_variant_id not in client_ad_ids:
                _err(field, "unknown_client_placement", f"allocation {pair!r} does not exist in client graph")
                continue

            sc = auth_scored_by_pair.get(pair)
            if sc is None:
                _err(field, "missing_scored_candidate", f"allocation {pair!r} has no authoritative ScoredCandidate")
                continue
            if not sc.can_recommend_funding or sc.provenance != "client":
                _err(
                    field,
                    "allocation_non_fundable",
                    f"allocation {pair!r} funds non-fundable candidate "
                    f"(disposition={sc.disposition!r}, passes_objective_gate={sc.passes_objective_gate})",
                )
            if alloc.allocation_usd <= 0:
                _err(field, "non_positive_allocation", f"allocation {pair!r} must be positive, got ${alloc.allocation_usd}")
            if alloc.allocation_usd > sc.candidate.feasible_max_spend_usd:
                _err(
                    field,
                    "feasible_max_exceeded",
                    f"allocation {pair!r} (${alloc.allocation_usd}) exceeds candidate feasible_max_spend_usd "
                    f"(${sc.candidate.feasible_max_spend_usd})",
                )
            if (
                sc.candidate.ad_limit_max_spend_usd is not None
                and alloc.allocation_usd > sc.candidate.ad_limit_max_spend_usd
            ):
                _err(
                    field,
                    "ad_limit_exceeded",
                    f"allocation {pair!r} (${alloc.allocation_usd}) exceeds ad_limit_max_spend_usd "
                    f"(${sc.candidate.ad_limit_max_spend_usd})",
                )
            if (
                sc.candidate.indivisible_block_usd is not None
                and plan.allocation_mode != "fixed_bundle_exact"
                and alloc.allocation_usd != sc.candidate.indivisible_block_usd
            ):
                _err(
                    field,
                    "indivisible_block_violated",
                    f"allocation {pair!r} (${alloc.allocation_usd}) violates required indivisible block "
                    f"(${sc.candidate.indivisible_block_usd})",
                )

            # Cumulative scope cap check directly against graph.client.scopes
            scope_totals[alloc.scope_id] = scope_totals.get(alloc.scope_id, Decimal("0")) + alloc.allocation_usd
            scope_cap = client_scopes_by_id[alloc.scope_id].max_spend_usd
            if scope_cap is not None and scope_totals[alloc.scope_id] > scope_cap:
                _err(
                    field,
                    "scope_cap_exceeded",
                    f"cumulative spend in scope {alloc.scope_id!r} (${scope_totals[alloc.scope_id]}) "
                    f"exceeds scope.max_spend_usd (${scope_cap})",
                )

            # Cumulative authoritative shared cap check
            if alloc.ad_variant_id in auth_shared_set and auth_shared_cap is not None:
                shared_total += alloc.allocation_usd
                if shared_total > auth_shared_cap:
                    _err(
                        field,
                        "shared_cap_exceeded",
                        f"cumulative spend across shared-cap group {sorted(auth_shared_set)!r} "
                        f"(${shared_total}) exceeds active_shared_cap_usd (${auth_shared_cap})",
                    )

            verified_refs = _validate_ref_chain(
                alloc.source_references,
                alloc.source_ids,
                field,
                require_non_empty=True,
            )
            verified_alloc_identities = {r.identity for r in verified_refs}
            required_sc_identities = {r.identity for r in sc.source_references}
            if required_sc_identities and not required_sc_identities.issubset(verified_alloc_identities):
                missing_ids = sorted(
                    {r.source_id for r in sc.source_references if r.identity not in verified_alloc_identities}
                )
                _err(
                    f"{field}.source_references",
                    "allocation_missing_candidate_evidence",
                    f"allocation {pair!r} is missing required candidate evidence reference(s): {missing_ids!r}",
                )
            required_cited_ids.update(r.source_id for r in verified_refs)

            deduped_refs = _dedupe_refs(verified_refs)
            if allow_mechanical_repairs and len(deduped_refs) < len(alloc.source_references) and not diagnostics:
                repairs.append(
                    RepairAction(
                        case_id=case_id,
                        field=f"{field}.source_references",
                        code="deduplicate_source_refs",
                        detail=f"Removed {len(alloc.source_references) - len(deduped_refs)} duplicate verified reference(s).",
                    )
                )
                repaired_allocs.append(
                    replace(
                        alloc,
                        source_references=deduped_refs,
                        source_ids=_dedupe_str([r.source_id for r in deduped_refs]),
                    )
                )
            else:
                repaired_allocs.append(alloc)

        # Check max_blocks_to_book independently of allocation_mode
        if auth_max_blocks is not None and len(plan.allocations) > auth_max_blocks:
            _err(
                "allocations",
                "max_blocks_exceeded",
                f"plan booked {len(plan.allocations)} placement(s), exceeding max_blocks_to_book={auth_max_blocks}",
            )

        # Check fixed combinatorial booking bundle integrity (e.g. case_293, case_442)
        if has_custom_fixed_bundles or fixed_booking_plan is not None:
            if plan.allocation_mode not in ("fixed_bundle_exact", "zero_allocation"):
                _err(
                    "allocation_mode",
                    "fixed_bundle_mode_violated",
                    f"custom fixed booking case cannot use allocation_mode={plan.allocation_mode!r}",
                )
            elif plan.allocations:
                eff_bundle_plan = fixed_booking_plan or parse_fixed_booking_plan(
                    auth_score_table, auth_candidate_table.directive_spec.raw_question
                )
                if eff_bundle_plan is None:
                    _err(
                        "allocations",
                        "fixed_bundle_unverifiable",
                        "cannot verify fixed-bundle allocations because FixedBookingPlan could not be parsed",
                    )
                elif not self._allocations_match_feasible_bundle_subset(
                    allocations=plan.allocations,
                    bundle_plan=eff_bundle_plan,
                    budget=req.budget_usd,
                ):
                    _err(
                        "allocations",
                        "fixed_bundle_violated",
                        "allocations do not match any valid non-overlapping feasible subset of fixed booking options",
                    )

        # ------------------------------------------------------------------
        # 3. Decision metric integrity
        # ------------------------------------------------------------------
        seen_metric_pairs: set[tuple[str, str]] = set()
        dm_by_pair: dict[tuple[str, str], PlanDecisionMetricEntry] = {}
        repaired_metrics: list[PlanDecisionMetricEntry] = []

        for idx, dm in enumerate(plan.decision_metrics):
            field = f"decision_metrics[{idx}]"
            pair = (dm.scope_id, dm.ad_variant_id)
            if pair in seen_metric_pairs:
                _err(field, "duplicate_decision_metric", f"duplicate decision_metrics entry for {pair!r}")
                continue
            seen_metric_pairs.add(pair)
            dm_by_pair[pair] = dm

            sc = auth_scored_by_pair.get(pair)
            if sc is None:
                _err(
                    field,
                    "unknown_metric_candidate",
                    f"decision_metrics entry {pair!r} has no authoritative client ScoredCandidate",
                )
                continue

            expected_funded = pair in seen_alloc_pairs
            if dm.funded != expected_funded:
                _err(
                    f"{field}.funded",
                    "funded_flag_mismatch",
                    f"decision_metrics entry {pair!r} has funded={dm.funded} but allocation presence is {expected_funded}",
                )
            if dm.disposition != sc.disposition:
                _err(
                    f"{field}.disposition",
                    "disposition_mismatch",
                    f"disposition={dm.disposition!r} != authoritative {sc.disposition!r}",
                )
            if dm.spend_usd != sc.candidate.spend_usd:
                _err(
                    f"{field}.spend_usd",
                    "decision_metric_spend_mismatch",
                    f"decision_metrics spend_usd={dm.spend_usd!r} != authoritative {sc.candidate.spend_usd!r}",
                )
            if dm.qualifying_outcomes != sc.candidate.qualifying_outcomes:
                _err(
                    f"{field}.qualifying_outcomes",
                    "decision_metric_outcomes_mismatch",
                    f"decision_metrics qualifying_outcomes={dm.qualifying_outcomes!r} != "
                    f"authoritative {sc.candidate.qualifying_outcomes!r}",
                )

            # Primary metric checks
            self._validate_primary_metric(dm=dm, sc=sc, field=field, err=_err)

            # Secondary metric checks
            self._validate_secondary_metric(
                dm=dm,
                sc=sc,
                funded=expected_funded,
                req_name=req.secondary_metric,
                req_op=req.secondary_operator,
                req_limit=req.secondary_limit_pct,
                field=field,
                err=_err,
            )

            verified_refs = _validate_ref_chain(
                dm.source_references,
                dm.source_ids,
                field,
                require_non_empty=expected_funded,
            )
            verified_dm_identities = {r.identity for r in verified_refs}
            required_sc_identities = {r.identity for r in sc.source_references}
            if required_sc_identities and not required_sc_identities.issubset(verified_dm_identities):
                missing_ids = sorted(
                    {r.source_id for r in sc.source_references if r.identity not in verified_dm_identities}
                )
                _err(
                    f"{field}.source_references",
                    "metric_missing_candidate_evidence",
                    f"decision metric {pair!r} is missing required candidate evidence reference(s): {missing_ids!r}",
                )
            required_cited_ids.update(r.source_id for r in verified_refs)

            deduped_refs = _dedupe_refs(verified_refs)
            if allow_mechanical_repairs and len(deduped_refs) < len(dm.source_references) and not diagnostics:
                repairs.append(
                    RepairAction(
                        case_id=case_id,
                        field=f"{field}.source_references",
                        code="deduplicate_source_refs",
                        detail=f"Removed {len(dm.source_references) - len(deduped_refs)} duplicate verified reference(s).",
                    )
                )
                repaired_metrics.append(
                    replace(
                        dm,
                        source_references=deduped_refs,
                        source_ids=_dedupe_str([r.source_id for r in deduped_refs]),
                    )
                )
            else:
                repaired_metrics.append(dm)

        for pair in seen_alloc_pairs:
            if pair not in dm_by_pair:
                _err(
                    "decision_metrics",
                    "funded_metric_missing",
                    f"funded allocation {pair!r} is missing a corresponding decision_metrics entry",
                )

        # ------------------------------------------------------------------
        # 4. Comparisons integrity (HRO 2.3 analyzed + HRO 4.3 proposed)
        # ------------------------------------------------------------------
        auth_comp_by_id: dict[str, AnalyzedComparison] = {
            c.comparison_id: c for c in auth_comparisons.client_comparisons
        }
        valid_comp_ids = {
            cid for cid, comp in auth_comp_by_id.items() if comp.attribution_scope != "invalid_design"
        }
        seen_analyzed_ids: set[str] = set()
        proposed_count = 0
        repaired_comparisons: list[PlanComparisonEntry] = []

        for idx, cmp_entry in enumerate(plan.comparisons):
            field = f"comparisons[{idx}]"
            auth_cmp: AnalyzedComparison | None = None
            if cmp_entry.status == "analyzed":
                if not cmp_entry.comparison_id:
                    _err(field, "missing_comparison_id", "analyzed comparison missing comparison_id")
                    continue
                if cmp_entry.comparison_id in seen_analyzed_ids:
                    _err(field, "duplicate_comparison", f"duplicate analyzed comparison {cmp_entry.comparison_id!r}")
                    continue
                seen_analyzed_ids.add(cmp_entry.comparison_id)
                auth_cmp = auth_comp_by_id.get(cmp_entry.comparison_id)
                if auth_cmp is None:
                    _err(
                        field,
                        "unknown_or_peer_comparison",
                        f"analyzed comparison {cmp_entry.comparison_id!r} is not a valid client HRO 2.3 comparison",
                    )
                    continue
                auth_arms = tuple(arm.arm_id for arm in auth_cmp.arms)
                if cmp_entry.arms != auth_arms:
                    _err(
                        f"{field}.arms",
                        "comparison_arms_mismatch",
                        f"arms={cmp_entry.arms!r} != authoritative {auth_arms!r}",
                    )
                if cmp_entry.varied != auth_cmp.varied:
                    _err(
                        f"{field}.varied",
                        "comparison_varied_mismatch",
                        f"varied={cmp_entry.varied!r} != authoritative {auth_cmp.varied!r}",
                    )
                if cmp_entry.held_fixed != auth_cmp.held_fixed:
                    _err(
                        f"{field}.held_fixed",
                        "comparison_held_fixed_mismatch",
                        f"held_fixed={cmp_entry.held_fixed!r} != authoritative {auth_cmp.held_fixed!r}",
                    )
                if cmp_entry.finding != auth_cmp.finding:
                    _err(
                        f"{field}.finding",
                        "comparison_finding_mismatch",
                        f"finding for {cmp_entry.comparison_id!r} disagrees with authoritative HRO 2.3 finding",
                    )
                if cmp_entry.decision_rule is not None:
                    _err(
                        f"{field}.decision_rule",
                        "analyzed_has_decision_rule",
                        "analyzed comparison must not carry a proposed-test decision_rule",
                    )
            else:
                proposed_count += 1
                if cmp_entry.comparison_id is not None:
                    _err(
                        f"{field}.comparison_id",
                        "proposed_has_comparison_id",
                        f"proposed comparison must have comparison_id=None, got {cmp_entry.comparison_id!r}",
                    )
                if cmp_entry.finding is not None:
                    _err(
                        f"{field}.finding",
                        "proposed_has_finding",
                        "proposed comparison must not masquerade as a completed finding",
                    )
                if not cmp_entry.varied or not cmp_entry.held_fixed:
                    _err(
                        field,
                        "proposed_missing_controls",
                        "proposed comparison must specify both varied and held_fixed controls",
                    )
                if (
                    cmp_entry.available_for_test_usd is not None
                    and cmp_entry.available_for_test_usd != plan.unallocated_budget_usd
                ):
                    _err(
                        f"{field}.available_for_test_usd",
                        "test_budget_mismatch",
                        f"available_for_test_usd=${cmp_entry.available_for_test_usd} != "
                        f"plan.unallocated_budget_usd=${plan.unallocated_budget_usd}",
                    )
                if (
                    cmp_entry.estimated_cost_usd is not None
                    and cmp_entry.available_for_test_usd is not None
                    and cmp_entry.fits_budget is not None
                ):
                    expected_fits = cmp_entry.estimated_cost_usd <= cmp_entry.available_for_test_usd
                    if cmp_entry.fits_budget != expected_fits:
                        _err(
                            f"{field}.fits_budget",
                            "test_fits_budget_mismatch",
                            f"fits_budget={cmp_entry.fits_budget} contradicts "
                            f"${cmp_entry.estimated_cost_usd} <= ${cmp_entry.available_for_test_usd}",
                        )

            verified_refs = _validate_ref_chain(
                cmp_entry.source_references,
                cmp_entry.source_ids,
                field,
                require_non_empty=True,
            )
            if cmp_entry.status == "analyzed" and auth_cmp is not None:
                verified_cmp_identities = {r.identity for r in verified_refs}
                required_cmp_identities = {r.identity for r in auth_cmp.source_references}
                if required_cmp_identities and not required_cmp_identities.issubset(verified_cmp_identities):
                    missing_ids = sorted(
                        {r.source_id for r in auth_cmp.source_references if r.identity not in verified_cmp_identities}
                    )
                    _err(
                        f"{field}.source_references",
                        "comparison_missing_authoritative_evidence",
                        f"analyzed comparison {cmp_entry.comparison_id!r} is missing required comparison "
                        f"evidence reference(s): {missing_ids!r}",
                    )
                if not any(
                    r.source_type == "ab_test_assignment" and r.source_id == cmp_entry.comparison_id
                    for r in verified_refs
                ):
                    _err(
                        f"{field}.source_references",
                        "comparison_missing_ab_assignment_ref",
                        f"analyzed comparison {cmp_entry.comparison_id!r} must cite its ab_test_assignment reference",
                    )
            required_cited_ids.update(r.source_id for r in verified_refs)

            deduped_refs = _dedupe_refs(verified_refs)
            if allow_mechanical_repairs and len(deduped_refs) < len(cmp_entry.source_references) and not diagnostics:
                repairs.append(
                    RepairAction(
                        case_id=case_id,
                        field=f"{field}.source_references",
                        code="deduplicate_source_refs",
                        detail=f"Removed {len(cmp_entry.source_references) - len(deduped_refs)} duplicate verified reference(s).",
                    )
                )
                repaired_comparisons.append(
                    replace(
                        cmp_entry,
                        source_references=deduped_refs,
                        source_ids=_dedupe_str([r.source_id for r in deduped_refs]),
                    )
                )
            else:
                repaired_comparisons.append(cmp_entry)

        # ------------------------------------------------------------------
        # 5. Creative recommendations & HRO 4.2/4.3 deferred status honesty
        # ------------------------------------------------------------------
        repaired_creative: list[PlanCreativeRecommendation] = []
        for idx, rec in enumerate(plan.creative_recommendations):
            field = f"creative_recommendations[{idx}]"
            if rec.ad_variant_id is not None and rec.ad_variant_id not in client_ad_ids:
                _err(
                    f"{field}.ad_variant_id",
                    "unknown_or_peer_creative_ad",
                    f"creative recommendation references non-client ad_variant_id={rec.ad_variant_id!r}",
                )
            verified_refs = _validate_ref_chain(
                rec.source_references,
                rec.source_ids,
                field,
                require_non_empty=True,
            )
            required_cited_ids.update(r.source_id for r in verified_refs)
            if rec.evidence_status == "comparison_supported":
                has_valid_comp_ref = any(
                    r.source_type == "ab_test_assignment" and r.source_id in valid_comp_ids
                    for r in verified_refs
                )
                if not has_valid_comp_ref:
                    _err(
                        f"{field}.evidence_status",
                        "unsupported_comparison_claim",
                        "creative recommendation claiming 'comparison_supported' must directly cite a valid "
                        "(non-invalid_design) client ab_test_assignment reference",
                    )
            deduped_refs = _dedupe_refs(verified_refs)
            if allow_mechanical_repairs and len(deduped_refs) < len(rec.source_references) and not diagnostics:
                repairs.append(
                    RepairAction(
                        case_id=case_id,
                        field=f"{field}.source_references",
                        code="deduplicate_source_refs",
                        detail=f"Removed {len(rec.source_references) - len(deduped_refs)} duplicate verified reference(s).",
                    )
                )
                repaired_creative.append(
                    replace(
                        rec,
                        source_references=deduped_refs,
                        source_ids=_dedupe_str([r.source_id for r in deduped_refs]),
                    )
                )
            else:
                repaired_creative.append(rec)

        if not plan.creative_recommendations and plan.creative_recommendations_status != "deferred_to_hro_4_2":
            _err(
                "creative_recommendations_status",
                "dishonest_deferred_status",
                f"empty creative_recommendations must use status='deferred_to_hro_4_2', "
                f"got {plan.creative_recommendations_status!r}",
            )
        if plan.creative_recommendations and plan.creative_recommendations_status != "supplied":
            _err(
                "creative_recommendations_status",
                "deferred_status_mismatch",
                f"non-empty creative_recommendations must use status='supplied', "
                f"got {plan.creative_recommendations_status!r}",
            )
        if proposed_count == 0 and plan.proposed_experiments_status != "deferred_to_hro_4_3":
            _err(
                "proposed_experiments_status",
                "dishonest_deferred_status",
                f"plan with no proposed experiments must use status='deferred_to_hro_4_3', "
                f"got {plan.proposed_experiments_status!r}",
            )
        if proposed_count > 0 and plan.proposed_experiments_status != "supplied":
            _err(
                "proposed_experiments_status",
                "deferred_status_mismatch",
                f"plan with proposed experiments must use status='supplied', "
                f"got {plan.proposed_experiments_status!r}",
            )

        # ------------------------------------------------------------------
        # 6. Consolidated evidence_refs_json integrity and citation coverage
        # ------------------------------------------------------------------
        present_ref_ids: set[str] = set()
        for idx, eref in enumerate(plan.evidence_refs):
            field = f"evidence_refs[{idx}]"
            if eref.provenance not in _NON_PEER_PROVENANCES or eref.evidence_reference.provenance == "peer":
                _err(field, "peer_evidence_leak", f"peer evidence {eref.source_id!r} present in evidence_refs")
                continue
            if eref.evidence_reference.identity in peer_identities:
                _err(field, "peer_evidence_leak", f"peer identity {eref.source_id!r} present in evidence_refs")
                continue
            canonical = allowed_refs_by_id.get(eref.evidence_reference.identity)
            if canonical is None:
                _err(
                    field,
                    "dangling_evidence_ref",
                    f"evidence_refs entry {eref.source_id!r} does not exist in graph.references",
                )
                continue
            if eref.source_id != canonical.source_id or eref.source_type != canonical.source_type:
                _err(
                    field,
                    "evidence_ref_identity_mismatch",
                    f"evidence_refs entry ({eref.source_type!r}, {eref.source_id!r}) disagrees with "
                    f"canonical ({canonical.source_type!r}, {canonical.source_id!r})",
                )
                continue
            pub_date = _parse_optional_iso_date(canonical.published_on_raw)
            if pub_date is not None and pub_date > req.as_of:
                _err(
                    field,
                    "cutoff_violation",
                    f"evidence_refs entry {canonical.source_id!r} published_on={canonical.published_on_raw!r} > as_of={req.as_of}",
                )
                continue
            eff_date = _parse_optional_iso_date(canonical.effective_on_raw)
            if eff_date is not None and eff_date > req.as_of:
                _err(
                    field,
                    "cutoff_violation",
                    f"evidence_refs entry {canonical.source_id!r} effective_on={canonical.effective_on_raw!r} > as_of={req.as_of}",
                )
                continue
            present_ref_ids.add(eref.source_id)

        missing_from_consolidated = sorted(required_cited_ids - present_ref_ids)
        if missing_from_consolidated:
            _err(
                "evidence_refs",
                "incomplete_evidence_chain",
                f"evidence_refs is missing source_id(s) cited by plan fields: {missing_from_consolidated!r}",
            )

        # ------------------------------------------------------------------
        # 7. Rationale, pending alternatives, and unallocated-budget honesty
        # ------------------------------------------------------------------
        ri = plan.rationale_inputs
        if (
            ri.objective != plan.objective
            or ri.budget_usd != plan.budget_usd
            or ri.total_allocated_usd != plan.total_allocated_usd
            or ri.unallocated_budget_usd != plan.unallocated_budget_usd
            or ri.allocation_mode != plan.allocation_mode
        ):
            _err(
                "rationale_inputs",
                "rationale_inputs_mismatch",
                "rationale_inputs financial/objective/mode fields disagree with top-level CampaignPlan",
            )
        if (
            ri.creative_recommendations_status != plan.creative_recommendations_status
            or ri.proposed_experiments_status != plan.proposed_experiments_status
        ):
            _err(
                "rationale_inputs",
                "rationale_dependency_status_mismatch",
                "rationale_inputs dependency statuses disagree with CampaignPlan",
            )

        lowered_rationale = plan.rationale.lower()
        if not plan.allocations:
            if "allocate $" in lowered_rationale and "hold the full" not in lowered_rationale and "unallocated" not in lowered_rationale:
                _err(
                    "rationale",
                    "rationale_contradicts_zero_allocation",
                    "zero-allocation plan rationale claims rollout spend without stating budget is held unallocated",
                )
        else:
            if "hold the full" in lowered_rationale and "budget unallocated" in lowered_rationale:
                _err(
                    "rationale",
                    "rationale_contradicts_funded_allocations",
                    "funded plan rationale falsely claims the full budget is held unallocated",
                )
            for alloc in plan.allocations:
                if alloc.ad_variant_id not in plan.rationale:
                    _err(
                        "rationale",
                        "rationale_missing_funded_ad",
                        f"funded placement {alloc.ad_variant_id!r} is not explained in plan rationale",
                    )

        if plan.unallocated_budget_usd > 0 and not ri.unallocated_reason and "unallocated" not in lowered_rationale:
            _err(
                "rationale",
                "missing_unallocated_explanation",
                f"plan leaves ${plan.unallocated_budget_usd} unallocated without an explanation",
            )

        # Verify every PendingAlternativeSummary matches authoritative pending candidate & verified source_ids
        for idx, pending in enumerate(ri.pending_alternatives):
            field = f"rationale_inputs.pending_alternatives[{idx}]"
            pair = (pending.scope_id, pending.ad_variant_id)
            if pair in seen_alloc_pairs:
                _err(field, "funded_listed_as_pending", f"funded placement {pair!r} listed as pending alternative")
                continue
            sc = auth_scored_by_pair.get(pair)
            if sc is None:
                _err(field, "unknown_pending_alternative", f"pending alternative {pair!r} not in authoritative score table")
                continue
            auth_p_status = sc.candidate.primary_metric.status if sc.candidate.primary_metric else "unavailable"
            auth_s_status = sc.candidate.secondary_metric.status if sc.candidate.secondary_metric else "unavailable"
            if not (auth_p_status == "pending" or auth_s_status == "pending" or sc.candidate.evidence_quality.has_pending_evidence):
                _err(
                    field,
                    "non_pending_listed_as_pending",
                    f"candidate {pair!r} has no pending evidence (primary={auth_p_status!r}, secondary={auth_s_status!r})",
                )
            if pending.primary_status != auth_p_status or pending.secondary_status != auth_s_status:
                _err(
                    field,
                    "pending_status_mismatch",
                    f"pending alternative {pair!r} statuses ({pending.primary_status!r}, {pending.secondary_status!r}) "
                    f"!= authoritative ({auth_p_status!r}, {auth_s_status!r})",
                )
            allowed_pair_ids = set(dm_by_pair[pair].source_ids) if pair in dm_by_pair else set()
            for sid in pending.source_ids:
                if sid not in allowed_pair_ids and sid not in present_ref_ids:
                    _err(
                        f"{field}.source_ids",
                        "fabricated_pending_source_id",
                        f"pending alternative {pair!r} cites unverified source_id {sid!r}",
                    )

        # ------------------------------------------------------------------
        # 8. If any semantic errors exist, fail closed (NEVER repair over errors)
        # ------------------------------------------------------------------
        errors = [d for d in diagnostics if d.severity == "error"]
        if errors:
            if raise_on_error:
                raise PlanValidationError(case_id=case_id, diagnostics=diagnostics, repairs=())
            return PlanValidationResult(
                case_id=case_id,
                is_valid=False,
                validated_plan=None,
                diagnostics=tuple(diagnostics),
                repairs=(),
            )

        # ------------------------------------------------------------------
        # 9. Apply safe, deterministic mechanical ordering repairs if needed
        # ------------------------------------------------------------------
        validated_plan = plan
        if allow_mechanical_repairs:
            # Canonical ordering of decision_metrics
            def _metric_order_key(dm: PlanDecisionMetricEntry) -> tuple[int, int, int, str, str]:
                pair = (dm.scope_id, dm.ad_variant_id)
                sc = auth_scored_by_pair[pair]
                if dm.funded:
                    tier = 0
                elif sc.can_recommend_funding:
                    tier = 1
                elif dm.disposition == "unsupported":
                    tier = 2
                else:
                    tier = 3
                rank_key = sc.rank if sc.rank is not None else 10**9
                return (tier, rank_key, 0 if sc.candidate.delivery_ids else 1, dm.scope_id, dm.ad_variant_id)

            sorted_metrics = tuple(sorted(repaired_metrics, key=_metric_order_key))
            if sorted_metrics != tuple(repaired_metrics):
                repairs.append(
                    RepairAction(
                        case_id=case_id,
                        field="decision_metrics",
                        code="canonical_metric_order",
                        detail="Reordered decision_metrics into canonical deterministic order.",
                    )
                )

            # Canonical ordering of comparisons (analyzed by comparison_id, then proposed by arms)
            def _cmp_order_key(item: PlanComparisonEntry) -> tuple[int, str, tuple[str, ...]]:
                if item.status == "analyzed":
                    return (0, item.comparison_id or "", item.arms)
                return (1, "", item.arms)

            sorted_comparisons = tuple(sorted(repaired_comparisons, key=_cmp_order_key))
            if sorted_comparisons != tuple(repaired_comparisons):
                repairs.append(
                    RepairAction(
                        case_id=case_id,
                        field="comparisons",
                        code="canonical_comparison_order",
                        detail="Reordered comparisons into canonical deterministic order.",
                    )
                )

            # Canonical ordering of evidence_refs
            sorted_refs = tuple(
                sorted(
                    plan.evidence_refs,
                    key=lambda item: (_SOURCE_TYPE_ORDER.get(item.source_type, 99), item.source_id),
                )
            )
            if sorted_refs != plan.evidence_refs:
                repairs.append(
                    RepairAction(
                        case_id=case_id,
                        field="evidence_refs",
                        code="canonical_evidence_ref_order",
                        detail="Reordered evidence_refs into canonical deterministic order.",
                    )
                )

            # Canonical ordering of pending_alternatives
            sorted_pending = tuple(
                sorted(ri.pending_alternatives, key=lambda item: (item.scope_id, item.ad_variant_id))
            )
            repaired_ri = ri
            if sorted_pending != ri.pending_alternatives:
                repairs.append(
                    RepairAction(
                        case_id=case_id,
                        field="rationale_inputs.pending_alternatives",
                        code="canonical_pending_order",
                        detail="Reordered pending_alternatives into canonical deterministic order.",
                    )
                )
                repaired_ri = replace(ri, pending_alternatives=sorted_pending)

            if repairs:
                validated_plan = replace(
                    plan,
                    allocations=tuple(repaired_allocs),
                    decision_metrics=sorted_metrics,
                    creative_recommendations=tuple(repaired_creative),
                    comparisons=sorted_comparisons,
                    evidence_refs=sorted_refs,
                    rationale_inputs=repaired_ri,
                )

        return PlanValidationResult(
            case_id=case_id,
            is_valid=True,
            validated_plan=validated_plan,
            diagnostics=tuple(diagnostics),
            repairs=tuple(repairs),
        )

    # ------------------------------------------------------------------
    # Focused internal verification helpers
    # ------------------------------------------------------------------

    def _validate_primary_metric(
        self,
        *,
        dm: PlanDecisionMetricEntry,
        sc: ScoredCandidate,
        field: str,
        err,
    ) -> None:
        cand = sc.candidate
        p = dm.primary
        if p.status in ("pending", "unavailable"):
            if p.value is not None:
                err(
                    f"{field}.primary",
                    "null_coerced_to_value",
                    f"primary metric with status={p.status!r} must have value=None, got {p.value!r}",
                )
        else:
            if p.value is None:
                err(
                    f"{field}.primary",
                    "missing_confirmed_value",
                    f"primary metric with status={p.status!r} must have a non-null value",
                )

        if p.status == "projected" or p.is_projected:
            if not (p.status == "projected" and p.is_projected):
                err(
                    f"{field}.primary",
                    "projected_flag_mismatch",
                    f"projected metric requires both status='projected' and is_projected=True",
                )
                return
            if sc.score_basis != "projected" or not cand.directives.forecast_permitted:
                err(
                    f"{field}.primary",
                    "unpermitted_projection",
                    f"projected primary metric reported when forecast_permitted={cand.directives.forecast_permitted}, "
                    f"score_basis={sc.score_basis!r}",
                )
                return
            proj_auth = sc.projected_metric or sc.projected_outcomes
            if proj_auth is None or proj_auth.status != "projected":
                err(f"{field}.primary", "projected_metric_unavailable", "no authoritative projected metric exists")
                return
            if p.value != proj_auth.value or p.unit != proj_auth.unit:
                err(
                    f"{field}.primary",
                    "projected_value_mismatch",
                    f"projected primary ({p.value}, {p.unit!r}) != authoritative ({proj_auth.value}, {proj_auth.unit!r})",
                )
            if dm.observed_primary is None or dm.observed_primary.is_projected:
                err(
                    f"{field}.observed_primary",
                    "projected_missing_observed_counterpart",
                    "projected decision metric must retain non-projected observed_primary separately",
                )
            elif cand.primary_metric is not None and (
                dm.observed_primary.status != cand.primary_metric.status
                or dm.observed_primary.value != cand.primary_metric.value
            ):
                err(
                    f"{field}.observed_primary",
                    "observed_primary_mismatch",
                    f"observed_primary ({dm.observed_primary.status!r}, {dm.observed_primary.value}) != "
                    f"authoritative ({cand.primary_metric.status!r}, {cand.primary_metric.value})",
                )
        else:
            # Must not disguise a forecast-scored projected metric as observed
            if sc.score_basis == "projected":
                proj_auth = sc.projected_metric or sc.projected_outcomes
                if proj_auth is not None and proj_auth.value == p.value and (
                    cand.primary_metric is None or cand.primary_metric.value != p.value
                ):
                    err(
                        f"{field}.primary",
                        "projected_disguised_as_observed",
                        f"projected value {p.value} was reported with non-projected status={p.status!r}",
                    )
                    return
            if cand.primary_metric is not None:
                auth_p = cand.primary_metric
                if p.name != auth_p.name or p.unit != auth_p.unit or p.status != auth_p.status or p.value != auth_p.value:
                    err(
                        f"{field}.primary",
                        "primary_metric_mismatch",
                        f"primary ({p.name!r}, {p.value}, {p.unit!r}, {p.status!r}) != "
                        f"authoritative ({auth_p.name!r}, {auth_p.value}, {auth_p.unit!r}, {auth_p.status!r})",
                    )
            else:
                if p.status != "unavailable" or p.value is not None:
                    err(
                        f"{field}.primary",
                        "fabricated_primary_metric",
                        f"candidate has no observed primary metric, expected status='unavailable'/value=None, "
                        f"got ({p.status!r}, {p.value!r})",
                    )

    def _validate_secondary_metric(
        self,
        *,
        dm: PlanDecisionMetricEntry,
        sc: ScoredCandidate,
        funded: bool,
        req_name: str,
        req_op: str,
        req_limit: Decimal,
        field: str,
        err,
    ) -> None:
        s = dm.secondary
        if s.name != req_name or s.operator != req_op or s.limit != req_limit:
            err(
                f"{field}.secondary",
                "secondary_contract_mismatch",
                f"secondary ({s.name!r} {s.operator} {s.limit}) != request ({req_name!r} {req_op} {req_limit})",
            )
        if s.status in ("pending", "unavailable"):
            if s.value is not None:
                err(
                    f"{field}.secondary",
                    "null_coerced_to_value",
                    f"secondary metric with status={s.status!r} must have value=None, got {s.value!r}",
                )
        else:
            if s.value is None:
                err(
                    f"{field}.secondary",
                    "missing_confirmed_value",
                    f"secondary metric with status={s.status!r} must have a non-null value",
                )

        sm = sc.candidate.secondary_metric
        if sm is not None:
            if sm.meets_limit is not None:
                expected_meets: bool | None = sm.meets_limit
            elif sc.secondary_limit_passed is True and sc.secondary_satisfied_by_worst_case_bound is True:
                expected_meets = True
            else:
                expected_meets = None

            if (
                s.unit != sm.unit
                or s.status != sm.status
                or s.value != sm.value
                or s.numerator != sm.numerator
                or s.denominator != sm.denominator
            ):
                err(
                    f"{field}.secondary",
                    "secondary_metric_mismatch",
                    f"secondary ({s.value}, {s.status!r}, {s.numerator}/{s.denominator}) != "
                    f"authoritative ({sm.value}, {sm.status!r}, {sm.numerator}/{sm.denominator})",
                )
            if s.meets_limit != expected_meets:
                err(
                    f"{field}.secondary.meets_limit",
                    "secondary_limit_verdict_mismatch",
                    f"secondary.meets_limit={s.meets_limit!r} != authoritative {expected_meets!r}",
                )
        else:
            if s.status != "unavailable" or s.value is not None or s.meets_limit is not None:
                err(
                    f"{field}.secondary",
                    "fabricated_secondary_metric",
                    f"candidate has no secondary metric, expected unavailable/None/None, got "
                    f"({s.status!r}, {s.value!r}, {s.meets_limit!r})",
                )

        if funded and s.meets_limit is not True:
            err(
                f"{field}.secondary.meets_limit",
                "funded_secondary_not_passing",
                f"funded placement ({dm.scope_id!r}, {dm.ad_variant_id!r}) must have meets_limit=True, "
                f"got {s.meets_limit!r}",
            )

    def _allocations_match_feasible_bundle_subset(
        self,
        *,
        allocations: Sequence[PlanAllocationEntry],
        bundle_plan: FixedBookingPlan,
        budget: Decimal,
    ) -> bool:
        target_map = {(a.scope_id, a.ad_variant_id): a.allocation_usd for a in allocations}
        options = bundle_plan.options
        n = len(options)
        for mask in range(1, 1 << n):
            chosen: list[FixedBookingOption] = [options[i] for i in range(n) if (mask & (1 << i))]
            chosen_ids = {opt.option_id for opt in chosen}
            if any(any(ov in chosen_ids for ov in opt.overlaps_option_ids) for opt in chosen):
                continue
            pair_spend: dict[tuple[str, str], Decimal] = {}
            total_spend = Decimal("0")
            tot_num = 0
            tot_den = 0
            market_sec: dict[str, list[int]] = {}
            for opt in chosen:
                for leg in opt.legs:
                    pair = (leg.scope_id, leg.ad_variant_id)
                    pair_spend[pair] = pair_spend.get(pair, Decimal("0")) + leg.spend_usd
                    total_spend += leg.spend_usd
                    tot_num += leg.secondary_numerator
                    tot_den += leg.secondary_denominator
                    if leg.scope_id not in market_sec:
                        market_sec[leg.scope_id] = [0, 0]
                    market_sec[leg.scope_id][0] += leg.secondary_numerator
                    market_sec[leg.scope_id][1] += leg.secondary_denominator
            if pair_spend != target_map or total_spend > budget:
                continue
            if not _exact_rate_meets_limit(
                tot_num,
                tot_den,
                bundle_plan.combined_secondary_operator,
                bundle_plan.combined_secondary_limit_pct,
            ):
                continue
            if (
                bundle_plan.per_market_secondary_operator is not None
                and bundle_plan.per_market_secondary_limit_pct is not None
            ):
                if any(
                    not _exact_rate_meets_limit(
                        m_num,
                        m_den,
                        bundle_plan.per_market_secondary_operator,
                        bundle_plan.per_market_secondary_limit_pct,
                    )
                    for m_num, m_den in market_sec.values()
                ):
                    continue
            return True
        return False


def validate_campaign_plan(
    plan: CampaignPlan,
    graph: EvidenceGraph,
    *,
    candidate_table: CaseCandidateTable | None = None,
    score_table: CaseScoreTable | None = None,
    allocation_plan: CaseAllocationPlan | None = None,
    comparisons: CaseComparisons | None = None,
    fixed_booking_plan: FixedBookingPlan | None = None,
    include_peer_benchmarks: bool = True,
    include_undelivered_campaign_ads: bool = False,
    allow_mechanical_repairs: bool = True,
    raise_on_error: bool = False,
) -> PlanValidationResult:
    """Convenience entry point to validate a ``CampaignPlan`` against its ``EvidenceGraph``."""
    return CampaignPlanValidator().validate(
        plan,
        graph,
        candidate_table=candidate_table,
        score_table=score_table,
        allocation_plan=allocation_plan,
        comparisons=comparisons,
        fixed_booking_plan=fixed_booking_plan,
        include_peer_benchmarks=include_peer_benchmarks,
        include_undelivered_campaign_ads=include_undelivered_campaign_ads,
        allow_mechanical_repairs=allow_mechanical_repairs,
        raise_on_error=raise_on_error,
    )
