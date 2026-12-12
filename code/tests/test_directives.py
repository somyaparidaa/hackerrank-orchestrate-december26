"""Unit, parameterized sample, and real-data tests for HRO 2.4 request directives."""

from __future__ import annotations

import csv
import json
import sys
import unittest
from dataclasses import FrozenInstanceError
from datetime import date
from decimal import Decimal
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from hro.briefs import load_campaign_briefs  # noqa: E402
from hro.comparisons import analyze_case_comparisons  # noqa: E402
from hro.config import create_config  # noqa: E402
from hro.constraints import (  # noqa: E402
    extract_finance_value_overrides,
    resolve_ad_limit,
)
from hro.directives import (  # noqa: E402
    DirectiveConflictError,
    DirectiveError,
    build_question_value_overrides,
    merge_value_overrides,
    parse_request_directives,
)
from hro.eligibility import evaluate_case_eligibility  # noqa: E402
from hro.evidence import (  # noqa: E402
    ClientEvidence,
    DeliveryEvidence,
    EvidenceGraph,
    PeerEvidence,
    ScopeEvidence,
    _references_for_graph,
    build_evidence_graph,
)
from hro.io import load_marketing_requests  # noqa: E402
from hro.metrics import MetricValueOverride, calculate_case_metrics  # noqa: E402
from hro.repository import EvidenceRepository  # noqa: E402
from test_evidence import fixture_brief  # noqa: E402
from test_metrics import (  # noqa: E402
    _make_ad,
    _make_delivery,
    _make_outcome,
    _make_request,
    _make_scope,
    _make_secondary,
)


def _build_graph(
    request,
    *,
    client_scopes: tuple[ScopeEvidence, ...],
    peer_scopes: tuple[ScopeEvidence, ...] = (),
) -> EvidenceGraph:
    client_ads = tuple(
        de.ad for sc in client_scopes for de in sc.deliveries if de.ad is not None
    )
    peer_ads = tuple(
        de.ad for sc in peer_scopes for de in sc.deliveries if de.ad is not None
    )
    client = ClientEvidence(scopes=client_scopes, ads=client_ads, comparisons=())
    peer = PeerEvidence(scopes=peer_scopes, ads=peer_ads, comparisons=()) if peer_scopes else None
    brief = fixture_brief(request.campaign_id)
    raw_graph = EvidenceGraph(request, brief, client, peer, ())
    return EvidenceGraph(
        request=raw_graph.request,
        campaign_brief=raw_graph.campaign_brief,
        client=raw_graph.client,
        peer=raw_graph.peer,
        references=_references_for_graph(raw_graph),
    )


def _make_scope_evidence(
    *,
    case_id: str,
    scope_id: str,
    ad_id: str,
    delivery_id: str,
    region: str = "California",
    provenance: str = "client",
    spend_usd: Decimal = Decimal("100"),
    outcome_count: int = 20,
    as_of: date = date(2026, 12, 16),
    secondary_num: int = 1,
    secondary_den: int = 100,
) -> ScopeEvidence:
    scope = _make_scope(
        scope_id=scope_id,
        case_id=case_id,
        region=region,
        provenance=provenance,
    )
    ad = _make_ad(ad_id=ad_id, ad_source="campaign" if provenance == "client" else "peer")
    delivery = _make_delivery(
        delivery_id=delivery_id,
        scope_id=scope_id,
        ad_id=ad_id,
        spend_usd=spend_usd,
        delivery_date=date(2026, 12, 10),
        provenance=provenance,
    )
    outcome = _make_outcome(
        report_id=f"out_{delivery_id}",
        delivery_id=delivery_id,
        count=outcome_count,
        reported_on=date(2026, 12, 12),
        settles_on=None,
    )
    secondary = _make_secondary(
        report_id=f"sec_{delivery_id}",
        delivery_id=delivery_id,
        numerator=secondary_num,
        denominator=secondary_den,
        reported_on=date(2026, 12, 12),
        settles_on=None,
    )
    de = DeliveryEvidence(
        delivery=delivery,
        ad=ad,
        outcome_reports=(outcome,),
        secondary_reports=(secondary,),
        ab_assignments=(),
        video_segments=(),
    )
    return ScopeEvidence(scope=scope, deliveries=(de,), ad_limits=())


class RequestDirectiveUnitTests(unittest.TestCase):
    """Deterministic unit tests covering all 10 directive families and adversarial cases."""

    def test_minimal_question_defaults_without_inventing_values(self) -> None:
        req = _make_request(
            case_id="case_min",
            as_of=date(2026, 10, 1),
            decision_deadline=date(2026, 10, 15),
            question="Which ad should receive the remaining budget?",
        )
        spec = parse_request_directives(req)

        self.assertEqual(spec.case_id, "case_min")
        self.assertEqual(spec.source_id, "case_min")
        self.assertEqual(spec.raw_question, req.question)
        self.assertEqual(spec.objective.request_objective, req.objective)
        self.assertIsNone(spec.objective.question_inferred_objective)
        self.assertTrue(spec.objective.matches_request_objective)
        self.assertEqual(spec.outcome_stage.required_stage, "outcome")
        self.assertFalse(spec.forecast.forecast_permitted)
        self.assertEqual(spec.forecast.forecast_method, "none")
        self.assertEqual(spec.contribution_terms.ad_terms, ())
        self.assertFalse(spec.contribution_terms.expects_external_signed_finance_terms)
        self.assertIsNone(spec.capacity.min_confirmed_outcomes)
        self.assertIsNone(spec.capacity.worst_case_pending_cohort)
        self.assertIsNone(spec.test_cost.per_arm_media_usd)
        self.assertIsNone(spec.test_cost.estimated_total_test_cost_usd)
        self.assertIsNone(spec.deadlines.result_deadline)
        self.assertEqual(spec.deadlines.decision_deadline, date(2026, 10, 15))
        self.assertEqual(spec.warnings, ())
        self.assertEqual(spec.conflicts, ())

        # Immutable & deterministic JSON trace
        with self.assertRaises(FrozenInstanceError):
            spec.case_id = "other"  # type: ignore[misc]
        self.assertEqual(spec.to_trace_json(), parse_request_directives(req).to_trace_json())

    def test_objective_reconciliation_and_conflict(self) -> None:
        req_conflict = _make_request(
            case_id="case_obj_conflict",
            objective="max_confirmed_outcomes",
            question="Where would spend back the most efficient qualified delivery?",
        )
        spec_conflict = parse_request_directives(req_conflict)
        self.assertEqual(spec_conflict.objective.request_objective, "max_confirmed_outcomes")
        self.assertEqual(spec_conflict.objective.question_inferred_objective, "cost_per_outcome")
        self.assertFalse(spec_conflict.objective.matches_request_objective)
        self.assertIn("objective_cue_differs_from_request", {c.code for c in spec_conflict.conflicts})

        # "net contribution per dollar" on a net_value request is not a contradiction
        req_nv = _make_request(
            case_id="case_obj_nv",
            objective="net_value",
            question="Which option gives stronger net contribution per dollar of spend?",
        )
        spec_nv = parse_request_directives(req_nv)
        self.assertEqual(spec_nv.objective.question_inferred_objective, "net_value")
        self.assertTrue(spec_nv.objective.matches_request_objective)
        self.assertEqual(spec_nv.conflicts, ())

    def test_outcome_stage_pending_snapshot_and_funnel_distractors(self) -> None:
        req = _make_request(
            case_id="case_stage",
            question=(
                "The dashboard ranks ads by installs and highlights raw booking volume, "
                "order starts, and form-submission totals. "
                "Use the latest published snapshot even if reconciliation is pending. "
                "If the latest audit is pending, defer rollout."
            ),
        )
        spec = parse_request_directives(req)
        self.assertEqual(spec.outcome_stage.required_stage, "outcome")
        self.assertTrue(spec.outcome_stage.use_latest_published_snapshot_even_if_pending)
        self.assertTrue(spec.outcome_stage.defer_if_latest_audit_pending)
        self.assertEqual(
            set(spec.outcome_stage.funnel_distractors_mentioned),
            {"installs", "booking_volume", "order_starts", "form_submissions"},
        )

    def test_positive_and_negative_signed_contribution_terms_flow_into_hro_2_1(self) -> None:
        as_of = date(2026, 12, 16)
        req = _make_request(
            case_id="case_signed_contrib",
            objective="net_value",
            as_of=as_of,
            outcome_value_usd=None,
            incentive_cost_usd=Decimal("3"),
            question=(
                "Calculate value using the signed contribution per qualifying unit for each product. "
                "The signed contribution terms published and effective on 2026-12-15 are "
                "$22.50 per qualifying unit for ad_10, -$4.50 for ad_11, and negative $2 for ad_12. "
                "These amounts already reflect returns and offer credits."
            ),
        )
        spec = parse_request_directives(req)
        self.assertEqual(spec.warnings, ())
        self.assertEqual(spec.conflicts, ())
        self.assertFalse(spec.contribution_terms.expects_external_signed_finance_terms)
        self.assertFalse(spec.contribution_terms.subtract_request_incentive)

        by_ad = {t.ad_id: t for t in spec.contribution_terms.ad_terms}
        self.assertEqual(by_ad["ad_10"].contribution_per_outcome_usd, Decimal("22.50"))
        self.assertEqual(by_ad["ad_11"].contribution_per_outcome_usd, Decimal("-4.50"))
        self.assertEqual(by_ad["ad_12"].contribution_per_outcome_usd, Decimal("-2"))
        self.assertTrue(all(t.is_active for t in by_ad.values()))
        self.assertTrue(all(t.already_reflects_returns_and_credits for t in by_ad.values()))

        # Build graph with client deliveries + a peer delivery sharing ad_10
        sc_pos = _make_scope_evidence(
            case_id=req.case_id, scope_id="sc_1", ad_id="ad_10", delivery_id="del_pos",
            spend_usd=Decimal("100"), outcome_count=20, as_of=as_of,
        )
        sc_neg = _make_scope_evidence(
            case_id=req.case_id, scope_id="sc_2", ad_id="ad_11", delivery_id="del_neg",
            spend_usd=Decimal("100"), outcome_count=20, as_of=as_of,
        )
        sc_peer = _make_scope_evidence(
            case_id="case_peer", scope_id="sc_peer", ad_id="ad_peer_10", delivery_id="del_peer",
            spend_usd=Decimal("100"), outcome_count=20, as_of=as_of, provenance="peer",
        )
        graph = _build_graph(req, client_scopes=(sc_pos, sc_neg), peer_scopes=(sc_peer,))

        overrides = build_question_value_overrides(spec, graph)
        self.assertEqual(set(overrides), {"del_pos", "del_neg"})
        self.assertNotIn("del_peer", overrides)  # strict client/peer isolation
        self.assertEqual(overrides["del_pos"].outcome_value_usd, Decimal("22.50"))
        self.assertEqual(overrides["del_pos"].incentive_cost_usd, Decimal("0"))
        self.assertEqual(overrides["del_pos"].source_ids, ("case_signed_contrib",))
        self.assertEqual(overrides["del_neg"].outcome_value_usd, Decimal("-4.50"))

        # HRO 2.1 consumes both positive and negative overrides cleanly without duplicating math
        metrics = calculate_case_metrics(graph, value_overrides=overrides)
        by_del = {dm.delivery_id: dm for dm in metrics.client_metrics}
        # 20 * 22.50 - 100 = 350.00
        self.assertEqual(by_del["del_pos"].primary.status, "confirmed")
        self.assertEqual(by_del["del_pos"].primary.value, Decimal("350.00"))
        self.assertIn("case_signed_contrib", by_del["del_pos"].primary.calculation.source_ids)
        # 20 * (-4.50) - 100 = -190.00
        self.assertEqual(by_del["del_neg"].primary.status, "confirmed")
        self.assertEqual(by_del["del_neg"].primary.value, Decimal("-190.00"))

        # Even an unscoped campaign-wide contribution term must never attach to peer deliveries
        req_unscoped = _make_request(
            case_id="case_signed_contrib",
            objective="net_value",
            as_of=as_of,
            outcome_value_usd=None,
            question="Contribution is $11 per qualifying unit.",
        )
        ov_unscoped = build_question_value_overrides(parse_request_directives(req_unscoped), graph)
        self.assertEqual(set(ov_unscoped), {"del_pos", "del_neg"})
        self.assertNotIn("del_peer", ov_unscoped)

    def test_future_superseding_ambiguous_and_conflicting_contribution_terms(self) -> None:
        as_of = date(2026, 12, 16)

        # Future-effective term -> warning, NOT active, NO override
        req_future = _make_request(
            case_id="case_fut",
            objective="net_value",
            as_of=as_of,
            outcome_value_usd=None,
            question="The signed contribution terms published and effective on 2026-12-20 are $30 per qualifying unit for ad_10.",
        )
        spec_fut = parse_request_directives(req_future)
        self.assertIn("future_effective_contribution_term", {w.code for w in spec_fut.warnings})
        self.assertFalse(spec_fut.contribution_terms.ad_terms[0].is_active)
        sc = _make_scope_evidence(case_id="case_fut", scope_id="sc_1", ad_id="ad_10", delivery_id="del_1", as_of=as_of)
        self.assertEqual(build_question_value_overrides(spec_fut, _build_graph(req_future, client_scopes=(sc,))), {})

        # Superseding dated term (earlier active date superseded by later active date <= as_of)
        req_sup = _make_request(
            case_id="case_sup",
            objective="net_value",
            as_of=as_of,
            outcome_value_usd=None,
            question=(
                "The signed contribution terms published and effective on 2026-12-01 were $15 per qualifying unit for ad_10. "
                "The signed contribution terms published and effective on 2026-12-15 are $22 per qualifying unit for ad_10."
            ),
        )
        spec_sup = parse_request_directives(req_sup)
        self.assertEqual(spec_sup.conflicts, ())
        sc_sup = _make_scope_evidence(case_id="case_sup", scope_id="sc_1", ad_id="ad_10", delivery_id="del_1", as_of=as_of)
        ov_sup = build_question_value_overrides(spec_sup, _build_graph(req_sup, client_scopes=(sc_sup,)))
        self.assertEqual(ov_sup["del_1"].outcome_value_usd, Decimal("22"))

        # Conflicting active terms for ad_10 + unscoped fallback must NOT leak fallback into ad_10
        req_conf = _make_request(
            case_id="case_conf",
            objective="net_value",
            as_of=as_of,
            outcome_value_usd=None,
            question=(
                "Contribution is $10 per qualifying unit. "
                "Contribution is $20 per qualifying unit for ad_10. "
                "Contribution is $25 per qualifying unit for ad_10."
            ),
        )
        spec_conf = parse_request_directives(req_conf)
        self.assertIn("conflicting_ad_contribution_terms", {c.code for c in spec_conf.conflicts})
        sc_c1 = _make_scope_evidence(case_id="case_conf", scope_id="sc_1", ad_id="ad_10", delivery_id="del_10", as_of=as_of)
        sc_c2 = _make_scope_evidence(case_id="case_conf", scope_id="sc_2", ad_id="ad_11", delivery_id="del_11", as_of=as_of)
        ov_conf = build_question_value_overrides(spec_conf, _build_graph(req_conf, client_scopes=(sc_c1, sc_c2)))
        self.assertNotIn("del_10", ov_conf)  # conflicted ad_10 fails closed without unscoped fallback
        self.assertEqual(ov_conf["del_11"].outcome_value_usd, Decimal("10"))

        # Ambiguous dated contribution without ad binding -> warning, NO override
        req_amb = _make_request(
            case_id="case_amb",
            objective="net_value",
            as_of=as_of,
            outcome_value_usd=None,
            question="The signed contribution terms published and effective on 2026-12-15 are $22 and $25.",
        )
        spec_amb = parse_request_directives(req_amb)
        self.assertIn("ambiguous_contribution_terms", {w.code for w in spec_amb.warnings})
        self.assertEqual(spec_amb.contribution_terms.ad_terms, ())

        # Case ID mismatch raises DirectiveError
        with self.assertRaises(DirectiveError):
            build_question_value_overrides(spec_sup, _build_graph(req_future, client_scopes=(sc,)))

    def test_merge_value_overrides_distinct_agree_and_fail_closed_on_conflict(self) -> None:
        lim_ov = MetricValueOverride(
            outcome_value_usd=Decimal("9.20"),
            incentive_cost_usd=None,
            source_ids=("lim_1",),
            source_references=(),
        )
        q_agree = MetricValueOverride(
            outcome_value_usd=Decimal("9.20"),
            incentive_cost_usd=None,
            source_ids=("case_1",),
            source_references=(),
        )
        q_other_del = MetricValueOverride(
            outcome_value_usd=Decimal("12.00"),
            incentive_cost_usd=Decimal("0"),
            source_ids=("case_1",),
            source_references=(),
        )
        merged = merge_value_overrides(
            ad_limit_overrides={"del_1": lim_ov},
            question_overrides={"del_1": q_agree, "del_2": q_other_del},
        )
        self.assertEqual(merged["del_1"].source_ids, ("lim_1", "case_1"))
        self.assertEqual(merged["del_2"].source_ids, ("case_1",))

        # Value mismatch fails closed
        q_conflict = MetricValueOverride(
            outcome_value_usd=Decimal("10.00"),
            incentive_cost_usd=None,
            source_ids=("case_1",),
            source_references=(),
        )
        with self.assertRaises(DirectiveConflictError):
            merge_value_overrides(
                ad_limit_overrides={"del_1": lim_ov},
                question_overrides={"del_1": q_conflict},
            )

        # Incentive-treatment mismatch (None vs 0) also fails closed
        q_inc_conflict = MetricValueOverride(
            outcome_value_usd=Decimal("9.20"),
            incentive_cost_usd=Decimal("0"),
            source_ids=("case_1",),
            source_references=(),
        )
        with self.assertRaises(DirectiveConflictError):
            merge_value_overrides(
                ad_limit_overrides={"del_1": lim_ov},
                question_overrides={"del_1": q_inc_conflict},
            )

    def test_counting_rules_and_market_audience_restrictions_with_hro_2_2(self) -> None:
        as_of = date(2026, 12, 16)
        req = _make_request(
            case_id="case_mkt",
            as_of=as_of,
            secondary_operator=">=",
            secondary_limit_pct=Decimal("70"),
            question=(
                "Boston is closed for this buy. "
                "The store has run out of Seattle pickup slots. "
                "Placement approval requires the shipped creative to use verified local copy. "
                "The audited rate must be at least 70%. "
                "Use delivery_901 as the reference extract. "
                "Count one paid and fulfilled order per eligible household, with canceled or returned units deducted."
            ),
        )
        spec = parse_request_directives(req)
        self.assertEqual(spec.warnings, ())
        self.assertEqual(spec.conflicts, ())
        self.assertEqual(spec.market_audience.closed_regions, ("Boston", "Seattle"))
        self.assertEqual(spec.market_audience.placement_approval_requirement, "verified local copy")
        self.assertEqual(spec.market_audience.audited_rate_floor_pct, Decimal("70"))
        self.assertEqual(spec.market_audience.reference_delivery_ids, ("delivery_901",))
        self.assertEqual(spec.counting_rules.deduplicate_per_entity, "household")
        self.assertTrue(spec.counting_rules.deduct_canceled_or_returned)
        self.assertTrue(spec.counting_rules.require_fulfilled_or_verified)

        # Enforce excluded_regions through HRO 2.2 evaluate_case_eligibility
        sc_closed = _make_scope_evidence(
            case_id=req.case_id, scope_id="sc_bos", ad_id="ad_1", delivery_id="del_bos",
            region="Boston", as_of=as_of, secondary_num=80, secondary_den=100,
        )
        sc_open = _make_scope_evidence(
            case_id=req.case_id, scope_id="sc_ca", ad_id="ad_2", delivery_id="del_ca",
            region="California", as_of=as_of, secondary_num=80, secondary_den=100,
        )
        graph = _build_graph(req, client_scopes=(sc_closed, sc_open))
        elig = evaluate_case_eligibility(graph, request_constraints=spec.to_request_constraints())
        by_scope = {c.scope_id: c for c in elig.candidates}
        self.assertEqual(by_scope["sc_bos"].status, "ineligible")
        self.assertIn("scope_region_excluded", {r.code for r in by_scope["sc_bos"].rejection_reasons})
        self.assertEqual(by_scope["sc_ca"].status, "eligible_supported")

        # Audited floor disagreeing with request.secondary_limit_pct flags conflict
        req_floor_conf = _make_request(
            case_id="case_floor_conf",
            secondary_operator="<=",
            secondary_limit_pct=Decimal("5"),
            question="The audited rate must be at least 70%.",
        )
        spec_fc = parse_request_directives(req_floor_conf)
        self.assertIn("audited_rate_floor_conflicts_with_request", {c.code for c in spec_fc.conflicts})

    def test_forecast_booking_increments_and_dated_shared_caps(self) -> None:
        as_of = date(2026, 12, 10)
        req = _make_request(
            case_id="case_bk",
            as_of=as_of,
            question=(
                "The shared cap covers ad_10, ad_11, and ad_12 together. "
                "The shared cap published and effective on 2026-12-01 was $90. "
                "The shared cap published and effective on 2026-12-08 is $110. "
                "The shared cap published and effective on 2026-12-20 is $150. "
                "Book at most one complete block at its signed amount. No partial blocks. "
                "Buy each option at most once. "
                "For each block, divide its quoted budget by the historical spend on that ad. "
                "Round the projected count down to a whole outcome. "
                "Use the settled historical secondary rate to check eligibility."
            ),
        )
        spec = parse_request_directives(req)
        self.assertEqual(spec.conflicts, ())
        self.assertIn("future_effective_shared_cap", {w.code for w in spec.warnings})
        self.assertTrue(spec.forecast.forecast_permitted)
        self.assertEqual(spec.forecast.forecast_method, "linear_spend_scaling")
        self.assertTrue(spec.forecast.round_outcomes_down)
        self.assertTrue(spec.forecast.require_settled_secondary_for_forecast)
        self.assertTrue(spec.booking_increment.require_indivisible_block)
        self.assertEqual(spec.booking_increment.max_blocks_to_book, 1)
        self.assertEqual(spec.booking_increment.max_allocations_per_option, 1)
        self.assertEqual(spec.booking_increment.shared_cap_ad_ids, ("ad_10", "ad_11", "ad_12"))
        self.assertEqual(spec.booking_increment.active_shared_cap_usd, Decimal("110"))
        self.assertTrue(spec.to_request_constraints().require_indivisible_block)

        # Same-date conflicting shared caps fail closed to active_shared_cap_usd=None
        req_cap_conf = _make_request(
            case_id="case_cap_conf",
            as_of=as_of,
            question=(
                "The shared cap published and effective on 2026-12-08 is $110. "
                "The shared cap published and effective on 2026-12-08 is $130."
            ),
        )
        spec_cc = parse_request_directives(req_cap_conf)
        self.assertIn("conflicting_dated_shared_caps", {c.code for c in spec_cc.conflicts})
        self.assertIsNone(spec_cc.booking_increment.active_shared_cap_usd)

    def test_capacity_min_outcomes_and_worst_case_pending_cohort(self) -> None:
        as_of = date(2026, 12, 16)
        req_pass = _make_request(
            case_id="case_wc_pass",
            as_of=as_of,
            question=(
                "Require at least 15 confirmed outcomes. "
                "Recommend a follow-up creative test for ad_55 only if the current cohort has a settled count of zero. "
                "Spend only if both safety checks pass. "
                "Use the available room in each approved market. "
                "This flight has a fixed 100-order cohort: 98 have been adjudicated and two are unresolved. "
                "Each unresolved order can add at most one claim. "
                "The audit records 0 claims among the 98 adjudicated orders. "
                "Require the worst-case rate to be at or below the 2% limit. "
                "Report the best- and worst-case rates."
            ),
        )
        spec_p = parse_request_directives(req_pass)
        self.assertEqual(spec_p.warnings, ())
        self.assertEqual(spec_p.conflicts, ())
        self.assertEqual(spec_p.capacity.min_confirmed_outcomes, 15)
        self.assertEqual(spec_p.capacity.zero_settled_count_test_gate_ad_id, "ad_55")
        self.assertTrue(spec_p.capacity.require_dual_safety_checks_pass)
        self.assertTrue(spec_p.capacity.use_available_room_each_approved_market)
        wc = spec_p.capacity.worst_case_pending_cohort
        assert wc is not None
        self.assertEqual(wc.cohort_size, 100)
        self.assertEqual(wc.adjudicated_count, 98)
        self.assertEqual(wc.unresolved_count, 2)
        self.assertEqual(wc.best_case_rate_pct, Decimal("0.00"))
        self.assertEqual(wc.worst_case_rate_pct, Decimal("2.00"))
        self.assertEqual(wc.max_additional_tolerated, 2)
        self.assertTrue(wc.worst_case_meets_limit)

        # Inconsistent pending cohort counts emit conflict and do not fabricate bounds
        req_bad_wc = _make_request(
            case_id="case_wc_bad",
            as_of=as_of,
            question=(
                "This flight has a fixed 100-order cohort: 95 have been adjudicated and two are unresolved. "
                "The audit records 0 claims among the 95 adjudicated orders. "
                "Require the worst-case rate to be at or below the 2% limit."
            ),
        )
        spec_bad = parse_request_directives(req_bad_wc)
        self.assertIn("inconsistent_pending_cohort_counts", {c.code for c in spec_bad.conflicts})
        self.assertIsNone(spec_bad.capacity.worst_case_pending_cohort)

        # Conflicting min_confirmed_outcomes fails closed to None
        req_min_conf = _make_request(
            case_id="case_min_conf",
            as_of=as_of,
            question="Require at least 10 confirmed outcomes. Require at least 20 confirmed outcomes.",
        )
        spec_mc = parse_request_directives(req_min_conf)
        self.assertIn("conflicting_min_confirmed_outcomes", {c.code for c in spec_mc.conflicts})
        self.assertIsNone(spec_mc.capacity.min_confirmed_outcomes)

    def test_test_costs_fees_arm_counts_and_deadlines(self) -> None:
        # Three-arm test with setup fee and Dec->Jan deadline rollover
        req = _make_request(
            case_id="case_test_3arm",
            as_of=date(2026, 12, 20),
            decision_deadline=date(2026, 12, 28),
            question=(
                "Draft a controlled test for a three-arm opening comparison. "
                "The draft creative question is 'Does the badge improve conversion?' "
                "A useful comparison requires at least $30 of media per arm plus a one-time $15 setup fee. "
                "The test must settle by Jan 10. "
                "Assume no new reports after the request cutoff."
            ),
        )
        spec = parse_request_directives(req)
        self.assertEqual(spec.warnings, ())
        self.assertEqual(spec.conflicts, ())
        self.assertTrue(spec.test_cost.test_requested)
        self.assertEqual(spec.test_cost.draft_creative_question, "Does the badge improve conversion?")
        self.assertEqual(spec.test_cost.arm_count, 3)
        self.assertEqual(spec.test_cost.per_arm_media_usd, Decimal("30"))
        self.assertEqual(spec.test_cost.one_time_setup_fee_usd, Decimal("15"))
        self.assertEqual(spec.test_cost.estimated_total_test_cost_usd, Decimal("105"))
        self.assertEqual(spec.deadlines.result_deadline, date(2027, 1, 10))
        self.assertTrue(spec.deadlines.assume_no_new_reports_after_cutoff)

        # Past deadline warning, unparseable date warning, and conflicting costs fail closed
        req_bad = _make_request(
            case_id="case_test_conf",
            as_of=date(2026, 10, 15),
            question=(
                "A useful comparison requires at least $25 of media per arm. "
                "Actually budget at least $40 of media per arm. "
                "The test must settle by 2026-10-01. "
                "Review is on 2026-10-20."
            ),
        )
        spec_bad = parse_request_directives(req_bad)
        self.assertIn("conflicting_per_arm_test_cost", {c.code for c in spec_bad.conflicts})
        self.assertIn("conflicting_result_deadlines", {c.code for c in spec_bad.conflicts})
        self.assertIn("result_deadline_precedes_as_of", {w.code for w in spec_bad.warnings})
        self.assertIsNone(spec_bad.test_cost.per_arm_media_usd)
        self.assertIsNone(spec_bad.test_cost.estimated_total_test_cost_usd)
        self.assertIsNone(spec_bad.deadlines.result_deadline)

        req_bad_date = _make_request(
            case_id="case_bad_date",
            as_of=date(2026, 2, 1),
            question="The test must settle by Feb 30.",
        )
        spec_bd = parse_request_directives(req_bad_date)
        self.assertIn("unparseable_result_deadline", {w.code for w in spec_bd.warnings})
        self.assertIsNone(spec_bd.deadlines.result_deadline)

    def test_unknown_directive_emits_explicit_warning_and_preserves_raw_question(self) -> None:
        # "leave the budget open if neither qualifies" must NOT set require_positive_net_value
        req_qual = _make_request(
            case_id="case_qual_open",
            objective="cost_per_outcome",
            question="Pick the lowest-cost eligible cut, or leave the budget open if neither qualifies.",
        )
        spec_qual = parse_request_directives(req_qual)
        self.assertFalse(spec_qual.contribution_terms.require_positive_net_value)

        # Custom fixed non-proratable booking options emit explicit warning rather than failing silently
        req_fixed = _make_request(
            case_id="case_fixed_opts",
            question="The signed media plan offers three fixed booking options. The booking options cannot be prorated.",
        )
        spec_fixed = parse_request_directives(req_fixed)
        self.assertIn("custom_fixed_booking_options", {w.code for w in spec_fixed.warnings})
        self.assertFalse(spec_fixed.to_request_constraints().require_indivisible_block)

        # "report by" and "settled result by" calendar deadlines
        req_rep = _make_request(
            case_id="case_rep_dl",
            as_of=date(2026, 1, 27),
            question="Use the signed placement quote to price the test and decide whether both arms can report by January 31.",
        )
        spec_rep = parse_request_directives(req_rep)
        self.assertEqual(spec_rep.deadlines.result_deadline, date(2026, 1, 31))
        self.assertTrue(spec_rep.test_cost.pricing_source_in_signed_note)

        req_res = _make_request(
            case_id="case_res_dl",
            as_of=date(2026, 2, 22),
            question="Use the signed test inventory and choose the largest slot with a settled result by February 25.",
        )
        spec_res = parse_request_directives(req_res)
        self.assertEqual(spec_res.deadlines.result_deadline, date(2026, 2, 25))
        self.assertTrue(spec_res.test_cost.pricing_source_in_signed_note)

        # Missing/unknown directive wording emits explicit warning
        raw = "Require regional legal signoff from the franchise board before spending any funds."
        req = _make_request(case_id="case_unknown", question=raw)
        spec = parse_request_directives(req)
        self.assertEqual(spec.raw_question, raw)
        self.assertEqual(len(spec.warnings), 1)
        self.assertEqual(spec.warnings[0].code, "unrecognized_directive")
        self.assertEqual(spec.warnings[0].matched_text, raw)
        self.assertEqual(spec.warnings[0].source_id, "case_unknown")


class ParameterizedSampleDirectiveTests(unittest.TestCase):
    """Parameterized tests over all 37 published sample marketing requests."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = create_config()
        cls.repository = EvidenceRepository(cls.config.paths)
        cls.briefs = load_campaign_briefs(cls.config.paths.dataset_dir / "campaign_briefs")
        cls.sample_requests = load_marketing_requests(
            cls.config.paths.dataset_dir / "sample_marketing_requests.csv"
        )
        cls.sample_by_id = {req.case_id: req for req in cls.sample_requests}
        with (cls.config.paths.dataset_dir / "sample_output.csv").open(
            "r", encoding="utf-8", newline=""
        ) as handle:
            cls.expected_allocations = {
                row["case_id"]: json.loads(row["allocations_json"])
                for row in csv.DictReader(handle)
            }

    def test_all_37_samples_parse_deterministically_with_clean_integration(self) -> None:
        self.assertEqual(len(self.sample_requests), 37)
        funded_checked = 0
        for request in self.sample_requests:
            with self.subTest(case_id=request.case_id):
                spec = parse_request_directives(request)
                self.assertEqual(spec.case_id, request.case_id)
                self.assertEqual(spec.source_id, request.case_id)
                self.assertEqual(spec.raw_question, request.question)
                self.assertEqual(spec.objective.request_objective, request.objective)
                self.assertEqual(spec.warnings, ())
                self.assertEqual(spec.conflicts, ())
                self.assertEqual(spec.to_trace_json(), parse_request_directives(request).to_trace_json())

                # Verify HRO 2.1 + HRO 2.2 + HRO 2.3 integration stays clean on every sample
                graph = build_evidence_graph(request, self.repository, self.briefs, include_peer=True)
                ad_limit_overrides = extract_finance_value_overrides(graph)
                q_overrides = build_question_value_overrides(spec, graph)
                merged = merge_value_overrides(
                    ad_limit_overrides=ad_limit_overrides,
                    question_overrides=q_overrides,
                )
                case_metrics = calculate_case_metrics(graph, value_overrides=merged)
                eligibility = evaluate_case_eligibility(
                    graph,
                    case_metrics=case_metrics,
                    request_constraints=spec.to_request_constraints(),
                )
                by_key = {(c.scope_id, c.ad_variant_id): c for c in eligibility.candidates}
                for alloc in self.expected_allocations[request.case_id]:
                    cand = by_key[(alloc["scope"]["scope_id"], alloc["ad_variant_id"])]
                    self.assertEqual(cand.status, "eligible_supported")
                    funded_checked += 1

        self.assertEqual(funded_checked, 59)

    def test_representative_sample_directive_extractions(self) -> None:
        # Closed markets
        for cid, expected_region in (
            ("case_04", "Boston"),
            ("case_19", "Chicago"),
            ("case_23", "Los Angeles"),
        ):
            with self.subTest(closed_market=cid):
                spec = parse_request_directives(self.sample_by_id[cid])
                self.assertIn(expected_region, spec.market_audience.closed_regions)
                self.assertIn(expected_region, spec.to_request_constraints().excluded_regions or ())

        # Experiment per-arm cost ($25 per arm -> $50 two-arm total)
        for cid in ("case_636", "case_637"):
            with self.subTest(test_cost=cid):
                spec = parse_request_directives(self.sample_by_id[cid])
                self.assertTrue(spec.test_cost.test_requested)
                self.assertEqual(spec.test_cost.per_arm_media_usd, Decimal("25"))
                self.assertEqual(spec.test_cost.arm_count, 2)
                self.assertEqual(spec.test_cost.estimated_total_test_cost_usd, Decimal("50"))

        # Test-requested samples
        for cid in ("case_01", "case_32", "case_33", "case_34"):
            with self.subTest(test_requested=cid):
                self.assertTrue(parse_request_directives(self.sample_by_id[cid]).test_cost.test_requested)

        # Counting rules present on 36/37 samples (only case_637 is a pure test-budget request)
        with_counting = sum(
            1 for r in self.sample_requests if parse_request_directives(r).counting_rules.matched_texts
        )
        self.assertEqual(with_counting, 36)


class RealDataScoredAuditTests(unittest.TestCase):
    """Real-data audits across key scored cases and all 500 scored requests."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = create_config()
        cls.repository = EvidenceRepository(cls.config.paths)
        cls.briefs = load_campaign_briefs(cls.config.paths.dataset_dir / "campaign_briefs")
        cls.scored_requests = load_marketing_requests(
            cls.config.paths.dataset_dir / "marketing_requests.csv"
        )
        cls.scored_by_id = {req.case_id: req for req in cls.scored_requests}

    def test_case_36_and_case_44_question_only_contribution_terms(self) -> None:
        expected = {
            "case_36": {
                "ad_09": (Decimal("22"), Decimal("4819.36")),
                "ad_11": (Decimal("25"), Decimal("4259.36")),
            },
            "case_44": {
                "ad_50": (Decimal("22"), Decimal("3624.90")),
                "ad_51": (Decimal("25"), Decimal("3224.90")),
            },
        }
        for cid, ad_expectations in expected.items():
            with self.subTest(case_id=cid):
                req = self.scored_by_id[cid]
                spec = parse_request_directives(req)
                self.assertEqual(spec.warnings, ())
                self.assertEqual(spec.conflicts, ())
                self.assertFalse(spec.contribution_terms.expects_external_signed_finance_terms)
                self.assertFalse(spec.contribution_terms.subtract_request_incentive)
                self.assertEqual(spec.booking_increment.explicit_block_usd, Decimal("125"))
                self.assertFalse(spec.to_request_constraints().require_indivisible_block)

                graph = build_evidence_graph(req, self.repository, self.briefs, include_peer=True)
                self.assertEqual(extract_finance_value_overrides(graph), {})
                q_ov = build_question_value_overrides(spec, graph)
                self.assertEqual(len(q_ov), 2)

                metrics = calculate_case_metrics(graph, value_overrides=q_ov)
                elig = evaluate_case_eligibility(
                    graph,
                    case_metrics=metrics,
                    request_constraints=spec.to_request_constraints(),
                )
                for dm in metrics.client_metrics:
                    exp_unit, exp_nv = ad_expectations[dm.ad_variant_id]
                    self.assertEqual(q_ov[dm.delivery_id].outcome_value_usd, exp_unit)
                    self.assertEqual(q_ov[dm.delivery_id].source_ids, (cid,))
                    self.assertEqual(dm.primary.status, "confirmed")
                    self.assertEqual(dm.primary.value, exp_nv)
                    self.assertIn(cid, dm.primary.calculation.source_ids)
                self.assertTrue(all(c.status == "eligible_supported" for c in elig.candidates))

    def test_case_642_and_case_643_worst_case_pending_cohort_bounds(self) -> None:
        s642 = parse_request_directives(self.scored_by_id["case_642"])
        self.assertEqual(s642.warnings, ())
        self.assertEqual(s642.conflicts, ())
        wc642 = s642.capacity.worst_case_pending_cohort
        assert wc642 is not None
        self.assertEqual(wc642.best_case_rate_pct, Decimal("0.00"))
        self.assertEqual(wc642.worst_case_rate_pct, Decimal("2.00"))
        self.assertEqual(wc642.max_additional_tolerated, 2)
        self.assertTrue(wc642.worst_case_meets_limit)

        s643 = parse_request_directives(self.scored_by_id["case_643"])
        self.assertEqual(s643.warnings, ())
        self.assertEqual(s643.conflicts, ())
        wc643 = s643.capacity.worst_case_pending_cohort
        assert wc643 is not None
        self.assertEqual(wc643.best_case_rate_pct, Decimal("1.00"))
        self.assertEqual(wc643.worst_case_rate_pct, Decimal("3.00"))
        self.assertEqual(wc643.max_additional_tolerated, 1)
        self.assertFalse(wc643.worst_case_meets_limit)

    def test_case_54_case_59_case_82_case_121_and_case_138_directives(self) -> None:
        # case_54: indivisible signed block + linear forecast
        s54 = parse_request_directives(self.scored_by_id["case_54"])
        self.assertTrue(s54.booking_increment.require_indivisible_block)
        self.assertTrue(s54.to_request_constraints().require_indivisible_block)
        self.assertTrue(s54.forecast.forecast_permitted)
        self.assertTrue(s54.forecast.round_outcomes_down)

        # case_59: HRO 2.2 ad_limit finance override stays distinct from HRO 2.4
        req59 = self.scored_by_id["case_59"]
        s59 = parse_request_directives(req59)
        self.assertTrue(s59.contribution_terms.expects_external_signed_finance_terms)
        self.assertTrue(s59.contribution_terms.subtract_request_incentive)
        self.assertTrue(s59.contribution_terms.require_positive_net_value)
        g59 = build_evidence_graph(req59, self.repository, self.briefs, include_peer=True)
        lim_ov = extract_finance_value_overrides(g59)
        q_ov = build_question_value_overrides(s59, g59)
        self.assertEqual(len(lim_ov), 2)
        self.assertEqual(q_ov, {})
        merged59 = merge_value_overrides(ad_limit_overrides=lim_ov, question_overrides=q_ov)
        self.assertEqual(set(merged59), set(lim_ov))

        # case_82: dated shared cap resolved against as_of
        s82 = parse_request_directives(self.scored_by_id["case_82"])
        self.assertEqual(s82.booking_increment.shared_cap_ad_ids, ("ad_135", "ad_136"))
        self.assertEqual(s82.booking_increment.active_shared_cap_usd, Decimal("110"))

        # case_121: $27/arm + $6 setup fee = $60 total
        s121 = parse_request_directives(self.scored_by_id["case_121"])
        self.assertEqual(s121.test_cost.per_arm_media_usd, Decimal("27"))
        self.assertEqual(s121.test_cost.one_time_setup_fee_usd, Decimal("6"))
        self.assertEqual(s121.test_cost.estimated_total_test_cost_usd, Decimal("60"))

        # All 6 calendar result-deadline scored cases parse accurately
        for cid, exp_dl in (
            ("case_50", date(2026, 1, 31)),
            ("case_88", date(2026, 1, 31)),
            ("case_138", date(2026, 12, 13)),
            ("case_426", date(2026, 12, 13)),
            ("case_433", date(2026, 2, 25)),
            ("case_459", date(2026, 2, 25)),
        ):
            with self.subTest(result_deadline=cid):
                self.assertEqual(parse_request_directives(self.scored_by_id[cid]).deadlines.result_deadline, exp_dl)

        # case_380 must NOT misclassify "leave the budget open if neither qualifies" as positive net value
        self.assertFalse(
            parse_request_directives(self.scored_by_id["case_380"]).contribution_terms.require_positive_net_value
        )

        # case_293 and case_442 surface explicit custom_fixed_booking_options warnings
        for cid in ("case_293", "case_442"):
            with self.subTest(custom_bundle=cid):
                s_bundle = parse_request_directives(self.scored_by_id[cid])
                self.assertIn("custom_fixed_booking_options", {w.code for w in s_bundle.warnings})

    def test_all_500_scored_requests_audit_and_client_peer_isolation(self) -> None:
        self.assertEqual(len(self.scored_requests), 500)
        question_override_cases = 0
        shared_cap_cases = 0
        worst_case_cases = 0
        indivisible_cases = 0
        comparisons_checked = 0

        for req in self.scored_requests:
            spec = parse_request_directives(req)
            self.assertEqual(spec.case_id, req.case_id)
            self.assertEqual(spec.raw_question, req.question)

            if spec.booking_increment.active_shared_cap_usd is not None:
                shared_cap_cases += 1
            if spec.capacity.worst_case_pending_cohort is not None:
                worst_case_cases += 1
            if spec.to_request_constraints().require_indivisible_block:
                indivisible_cases += 1

            # Verify client/peer isolation & HRO 2.1/2.2/2.3 compatibility whenever question overrides exist
            if spec.contribution_terms.ad_terms:
                graph = build_evidence_graph(req, self.repository, self.briefs, include_peer=True)
                q_ov = build_question_value_overrides(spec, graph)
                peer_delivery_ids = {
                    de.delivery.delivery_id
                    for sc in graph.peer.scopes
                    for de in sc.deliveries
                }
                self.assertTrue(peer_delivery_ids.isdisjoint(q_ov))
                merged = merge_value_overrides(
                    ad_limit_overrides=extract_finance_value_overrides(graph),
                    question_overrides=q_ov,
                )
                metrics = calculate_case_metrics(graph, value_overrides=merged)
                evaluate_case_eligibility(
                    graph,
                    case_metrics=metrics,
                    request_constraints=spec.to_request_constraints(),
                )
                comp = analyze_case_comparisons(graph)
                comparisons_checked += len(comp.client_comparisons)
                question_override_cases += 1

        self.assertEqual(question_override_cases, 6)
        self.assertEqual(shared_cap_cases, 18)
        self.assertEqual(worst_case_cases, 2)
        self.assertEqual(indivisible_cases, 20)
        self.assertGreaterEqual(comparisons_checked, 0)


if __name__ == "__main__":
    unittest.main()
