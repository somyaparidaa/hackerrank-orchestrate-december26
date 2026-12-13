"""Unit, property-style, 37-sample regression, and 500-case audit tests for HRO 3.3."""

from __future__ import annotations

import csv
import json
import random
import sys
import unittest
from dataclasses import FrozenInstanceError, replace
from datetime import date
from decimal import Decimal
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from hro.allocator import (  # noqa: E402
    AllocationError,
    AllocationProvenanceError,
    BudgetAllocator,
    FixedBookingOption,
    FixedBookingPlan,
    FixedBundleLeg,
    allocate_budget,
    allocate_case_graph,
    parse_fixed_booking_plan,
)
from hro.briefs import load_campaign_briefs  # noqa: E402
from hro.config import create_config  # noqa: E402
from hro.evidence import ScopeEvidence, build_evidence_graph  # noqa: E402
from hro.io import load_marketing_requests  # noqa: E402
from hro.repository import EvidenceRepository  # noqa: E402
from hro.scoring import score_case_graph  # noqa: E402
from test_candidates import _build_graph, _make_de  # noqa: E402
from test_metrics import _make_request, _make_scope  # noqa: E402
from test_scoring import _make_limit  # noqa: E402


class BudgetAllocatorUnitTests(unittest.TestCase):
    """Focused unit tests across all HRO 3.3 allocation constraints and regimes."""

    def test_single_candidate_multi_candidate_scope_ad_caps_and_one_ad_multi_scope(self) -> None:
        as_of = date(2026, 12, 16)

        # 1. Basic single-candidate allocation with binding scope cap and unallocated remainder
        req1 = _make_request(case_id="alloc_1", as_of=as_of, budget_usd=Decimal("150"))
        sc1 = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id="alloc_1", max_spend_usd=Decimal("90")),
            deliveries=(_make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="del_1"),),
            ad_limits=(),
        )
        p1 = allocate_case_graph(_build_graph(req1, client_scopes=(sc1,)))
        self.assertEqual(p1.allocation_mode, "continuous_ranked")
        self.assertEqual(p1.total_allocated_usd, Decimal("90"))
        self.assertEqual(p1.unallocated_budget_usd, Decimal("60"))
        self.assertEqual(p1.to_allocations_json_list(), [{"ad_variant_id": "ad_1", "scope": {"scope_id": "sc_1"}, "allocation_usd": 90}])
        self.assertIsNotNone(p1.unallocated_reason)

        # 2. Multiple ads competing within one scope cap + same ad across two scopes (like case_26)
        req2 = _make_request(case_id="alloc_2", as_of=as_of, budget_usd=Decimal("162"))
        sc_a = ScopeEvidence(
            scope=_make_scope(scope_id="sc_a", case_id="alloc_2", max_spend_usd=Decimal("105")),
            deliveries=(
                _make_de(scope_id="sc_a", ad_id="ad_1", delivery_id="del_a1", spend_usd=Decimal("72"), outcome_count=16),  # $4.50, ad cap $25
                _make_de(scope_id="sc_a", ad_id="ad_2", delivery_id="del_a2", spend_usd=Decimal("64"), outcome_count=9),   # $7.11
            ),
            ad_limits=(_make_limit(limit_id="lim_a1", scope_id="sc_a", ad_id="ad_1", max_spend_usd=Decimal("25")),),
        )
        sc_b = ScopeEvidence(
            scope=_make_scope(scope_id="sc_b", case_id="alloc_2", max_spend_usd=Decimal("87")),
            deliveries=(
                _make_de(scope_id="sc_b", ad_id="ad_1", delivery_id="del_b1", spend_usd=Decimal("82"), outcome_count=17),  # $4.82
            ),
            ad_limits=(),
        )
        p2 = allocate_case_graph(_build_graph(req2, client_scopes=(sc_a, sc_b)))
        self.assertEqual(
            [(a.scope_id, a.ad_variant_id, a.allocation_usd) for a in p2.allocations],
            [("sc_a", "ad_1", Decimal("25")), ("sc_b", "ad_1", Decimal("87")), ("sc_a", "ad_2", Decimal("50"))],
        )
        self.assertEqual(p2.total_allocated_usd, Decimal("162"))
        self.assertEqual(p2.unallocated_budget_usd, Decimal("0"))
        self.assertIsNone(p2.unallocated_reason)

    def test_capacity_zero_shared_dated_caps_and_test_budget_separation(self) -> None:
        as_of = date(2026, 12, 16)

        # Dated shared cap (active $110 supersedes $90; future $200 ignored) + test cost ($25/arm + $10 fee) NOT subtracted from unallocated!
        req = _make_request(
            case_id="alloc_shared",
            as_of=as_of,
            budget_usd=Decimal("125"),
            question=(
                "The shared cap covers ad_1 and ad_2 together. "
                "The shared cap published and effective on 2026-12-01 was $90. "
                "The shared cap published and effective on 2026-12-10 is $110. "
                "The shared cap published and effective on 2026-12-25 is $200. "
                "Propose a two-arm follow-up test at $25 of media for each arm with a $10 setup fee."
            ),
        )
        sc_1 = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req.case_id, max_spend_usd=Decimal("125")),
            deliveries=(
                _make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="del_1", spend_usd=Decimal("100"), outcome_count=20),  # $5.00
                _make_de(scope_id="sc_1", ad_id="ad_3", delivery_id="del_3", spend_usd=Decimal("100"), outcome_count=50),  # $2.00 but 0 remaining_capacity!
            ),
            ad_limits=(
                _make_limit(limit_id="lim_1", scope_id="sc_1", ad_id="ad_1", max_spend_usd=Decimal("72")),
                _make_limit(limit_id="lim_3", scope_id="sc_1", ad_id="ad_3", remaining_capacity=0, reason="Sold out."),
            ),
        )
        sc_2 = ScopeEvidence(
            scope=_make_scope(scope_id="sc_2", case_id=req.case_id, max_spend_usd=Decimal("125")),
            deliveries=(_make_de(scope_id="sc_2", ad_id="ad_2", delivery_id="del_2", spend_usd=Decimal("100"), outcome_count=12),),  # $8.33
            ad_limits=(_make_limit(limit_id="lim_2", scope_id="sc_2", ad_id="ad_2", max_spend_usd=Decimal("53")),),
        )
        plan = allocate_case_graph(_build_graph(req, client_scopes=(sc_1, sc_2)))
        self.assertEqual(
            [(a.scope_id, a.ad_variant_id, a.allocation_usd) for a in plan.allocations],
            [("sc_1", "ad_1", Decimal("72")), ("sc_2", "ad_2", Decimal("38"))],
        )
        self.assertEqual(plan.active_shared_cap_usd, Decimal("110"))
        self.assertEqual(plan.shared_cap_used_usd, Decimal("110"))
        self.assertEqual(plan.total_allocated_usd, Decimal("110"))
        # Unallocated is strictly 125 - 110 = 15 (test cost $60 is NEVER subtracted!)
        self.assertEqual(plan.unallocated_budget_usd, Decimal("15"))
        self.assertNotIn("ad_3", {a.ad_variant_id for a in plan.allocations})

    def test_indivisible_blocks_single_residual_budget_and_exact_multi_block_knapsack(self) -> None:
        as_of = date(2026, 12, 16)

        # 1. Single indivisible block with unusable residual budget ($160 - $150 = $10 unallocated)
        req_sb = _make_request(
            case_id="alloc_sb",
            as_of=as_of,
            objective="max_confirmed_outcomes",
            budget_usd=Decimal("160"),
            question="Book at most one complete block at its signed amount. No partial blocks.",
        )
        sc_sb = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_sb.case_id, max_spend_usd=Decimal("160")),
            deliveries=(
                _make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="del_1", outcome_count=20),
                _make_de(scope_id="sc_1", ad_id="ad_2", delivery_id="del_2", outcome_count=10),
            ),
            ad_limits=(
                _make_limit(limit_id="l1", scope_id="sc_1", ad_id="ad_1", max_spend_usd=Decimal("150"), reason="Signed indivisible booking of $150 total."),
                _make_limit(limit_id="l2", scope_id="sc_1", ad_id="ad_2", max_spend_usd=Decimal("70"), reason="Signed indivisible booking of $70 total."),
            ),
        )
        p_sb = allocate_case_graph(_build_graph(req_sb, client_scopes=(sc_sb,)))
        self.assertEqual(p_sb.allocation_mode, "single_indivisible_block")
        self.assertEqual([(a.ad_variant_id, a.allocation_usd) for a in p_sb.allocations], [("ad_1", Decimal("150"))])
        self.assertEqual(p_sb.unallocated_budget_usd, Decimal("10"))

        # 2. Multi-block 0-1 knapsack: budget=$100; ad_1 ($60, 100 outcomes), ad_2 ($50, 80 outcomes), ad_3 ($50, 80 outcomes).
        # Greedy picks ad_1 (100 outcomes, $40 wasted); exact 0-1 picks ad_2 + ad_3 (160 outcomes, $100 spent)!
        req_mb = _make_request(
            case_id="alloc_mb",
            as_of=as_of,
            objective="max_confirmed_outcomes",
            budget_usd=Decimal("100"),
            question="No partial blocks.",
        )
        sc_mb = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_mb.case_id, max_spend_usd=Decimal("100")),
            deliveries=(
                _make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="del_1", outcome_count=100),
                _make_de(scope_id="sc_1", ad_id="ad_2", delivery_id="del_2", outcome_count=80),
                _make_de(scope_id="sc_1", ad_id="ad_3", delivery_id="del_3", outcome_count=80),
            ),
            ad_limits=(
                _make_limit(limit_id="mb1", scope_id="sc_1", ad_id="ad_1", max_spend_usd=Decimal("60"), reason="Signed indivisible booking of $60 total."),
                _make_limit(limit_id="mb2", scope_id="sc_1", ad_id="ad_2", max_spend_usd=Decimal("50"), reason="Signed indivisible booking of $50 total."),
                _make_limit(limit_id="mb3", scope_id="sc_1", ad_id="ad_3", max_spend_usd=Decimal("50"), reason="Signed indivisible booking of $50 total."),
            ),
        )
        p_mb = allocate_case_graph(_build_graph(req_mb, client_scopes=(sc_mb,)))
        self.assertEqual(p_mb.allocation_mode, "multi_block_exact")
        self.assertEqual(
            [(a.ad_variant_id, a.allocation_usd) for a in p_mb.allocations],
            [("ad_2", Decimal("50")), ("ad_3", Decimal("50"))],
        )
        self.assertEqual(p_mb.total_allocated_usd, Decimal("100"))
        self.assertEqual(p_mb.unallocated_budget_usd, Decimal("0"))

        # 3. Budget smaller than every indivisible block -> valid zero allocation
        req_small = replace(req_sb, case_id="alloc_small", budget_usd=Decimal("50"))
        sc_small = replace(sc_sb, scope=replace(sc_sb.scope, case_id="alloc_small"))
        p_small = allocate_case_graph(_build_graph(req_small, client_scopes=(sc_small,)))
        self.assertEqual(p_small.allocation_mode, "zero_allocation")
        self.assertEqual(p_small.allocations, ())
        self.assertEqual(p_small.unallocated_budget_usd, Decimal("50"))

    def test_fixed_bundles_overlaps_per_market_caps_and_infeasible_bundles(self) -> None:
        as_of = date(2026, 12, 16)
        req = _make_request(
            case_id="alloc_bundle",
            as_of=as_of,
            objective="max_confirmed_outcomes",
            budget_usd=Decimal("120"),
            secondary_operator="<=",
            secondary_limit_pct=Decimal("10"),
        )
        sc_sea = ScopeEvidence(
            scope=_make_scope(scope_id="sc_sea", case_id=req.case_id, region="Seattle", max_spend_usd=Decimal("62")),
            deliveries=(_make_de(scope_id="sc_sea", ad_id="ad_13", delivery_id="del_sea", secondary_num=1, secondary_den=20),),
            ad_limits=(),
        )
        sc_bos = ScopeEvidence(
            scope=_make_scope(scope_id="sc_bos", case_id=req.case_id, region="Boston", max_spend_usd=Decimal("64")),
            deliveries=(_make_de(scope_id="sc_bos", ad_id="ad_12", delivery_id="del_bos", secondary_num=1, secondary_den=20),),
            ad_limits=(),
        )
        st = score_case_graph(_build_graph(req, client_scopes=(sc_sea, sc_bos)))

        opt_sea = FixedBookingOption(
            option_id="opt_sea", label="Seattle video",
            legs=(FixedBundleLeg("sc_sea", "ad_13", Decimal("60"), 12, 3, 20, "Seattle"),),
            overlaps_option_ids=("opt_bundle",),
        )
        opt_bos = FixedBookingOption(
            option_id="opt_bos", label="Boston text",
            legs=(FixedBundleLeg("sc_bos", "ad_12", Decimal("60"), 8, 1, 20, "Boston"),),
            overlaps_option_ids=("opt_bundle",),
        )
        opt_bundle = FixedBookingOption(
            option_id="opt_bundle", label="Two-market bundle",
            legs=(
                FixedBundleLeg("sc_sea", "ad_13", Decimal("42"), 10, 1, 12, "Seattle"),
                FixedBundleLeg("sc_bos", "ad_12", Decimal("58"), 7, 1, 18, "Boston"),
            ),
            overlaps_option_ids=("opt_sea", "opt_bos"),
        )

        # Account-wide 10% only -> opt_sea + opt_bos (20 orders, 4/40 = 10%, $120)
        plan_acct = allocate_budget(
            st,
            fixed_booking_plan=FixedBookingPlan(
                options=(opt_sea, opt_bos, opt_bundle),
                combined_secondary_operator="<=",
                combined_secondary_limit_pct=Decimal("10"),
            ),
        )
        self.assertEqual(plan_acct.allocation_mode, "fixed_bundle_exact")
        self.assertEqual(plan_acct.selected_bundle_option_ids, ("opt_sea", "opt_bos"))
        self.assertEqual(plan_acct.rollout_projected_outcomes, 20)
        self.assertEqual(plan_acct.unallocated_budget_usd, Decimal("0"))

        # Account-wide 10% + per-market 12% cap -> opt_sea fails 15% > 12%, so opt_bundle wins (17 orders, 2/30 = 6.67%, $100)!
        plan_mkt = allocate_budget(
            st,
            fixed_booking_plan=FixedBookingPlan(
                options=(opt_sea, opt_bos, opt_bundle),
                combined_secondary_operator="<=",
                combined_secondary_limit_pct=Decimal("10"),
                per_market_secondary_operator="<=",
                per_market_secondary_limit_pct=Decimal("12"),
            ),
        )
        self.assertEqual(plan_mkt.selected_bundle_option_ids, ("opt_bundle",))
        self.assertEqual(plan_mkt.rollout_projected_outcomes, 17)
        self.assertEqual(plan_mkt.total_allocated_usd, Decimal("100"))
        self.assertEqual(plan_mkt.unallocated_budget_usd, Decimal("20"))

        # Infeasible bundle (exceeds budget or fails secondary cap) -> valid zero allocation, never partial!
        plan_inf = allocate_budget(
            st,
            fixed_booking_plan=FixedBookingPlan(
                options=(
                    FixedBookingOption(
                        option_id="opt_fail", label="Over-budget bundle",
                        legs=(
                            FixedBundleLeg("sc_sea", "ad_13", Decimal("60"), 20, 1, 20, "Seattle"),
                            FixedBundleLeg("sc_bos", "ad_12", Decimal("70"), 20, 1, 20, "Boston"),
                        ),
                    ),
                ),
                combined_secondary_operator="<=",
                combined_secondary_limit_pct=Decimal("10"),
            ),
        )
        self.assertEqual(plan_inf.allocation_mode, "zero_allocation")
        self.assertEqual(plan_inf.allocations, ())
        self.assertEqual(plan_inf.unallocated_budget_usd, Decimal("120"))

    def test_zero_allocation_unsupported_peer_exclusion_tie_breaking_and_immutability(self) -> None:
        as_of = date(2026, 12, 16)
        req = _make_request(case_id="alloc_excl", as_of=as_of, budget_usd=Decimal("100"), secondary_operator="<=", secondary_limit_pct=Decimal("5"))
        sc = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req.case_id, max_spend_usd=Decimal("100")),
            deliveries=(
                _make_de(scope_id="sc_1", ad_id="ad_pend", delivery_id="del_1", outcome_count=None, outcome_settles=date(2026, 12, 20)),
                _make_de(scope_id="sc_1", ad_id="ad_fail", delivery_id="del_2", secondary_num=10, secondary_den=100),
            ),
            ad_limits=(),
        )
        sc_peer = ScopeEvidence(
            scope=_make_scope(scope_id="sc_p", case_id=None, provenance="peer", max_spend_usd=Decimal("100")),
            deliveries=(_make_de(scope_id="sc_p", ad_id="ad_peer", delivery_id="del_p", provenance="peer"),),
            ad_limits=(),
        )
        graph = _build_graph(req, client_scopes=(sc,), peer_scopes=(sc_peer,))
        plan = allocate_case_graph(graph, include_peer_benchmarks=True)
        self.assertEqual(plan.allocation_mode, "zero_allocation")
        self.assertEqual(plan.allocations, ())
        self.assertEqual(plan.unallocated_budget_usd, Decimal("100"))
        self.assertEqual(len(plan.peer_benchmarks), 1)
        self.assertFalse(plan.peer_benchmarks[0].can_drive_funding_decision)

        # Immutability & determinism
        with self.assertRaises(FrozenInstanceError):
            plan.budget_usd = Decimal("0")  # type: ignore[misc]
        self.assertEqual(plan.to_trace_json(), allocate_case_graph(graph, include_peer_benchmarks=True).to_trace_json())

        # Tampered peer provenance raises AllocationProvenanceError
        st = score_case_graph(graph, include_peer_benchmarks=True)
        bad_peer = replace(st.peer_benchmarks[0], can_drive_funding_decision=True)  # type: ignore[arg-type]
        with self.assertRaises(AllocationProvenanceError):
            allocate_budget(replace(st, peer_benchmarks=(bad_peer,)))

    def test_remediation_fixed_bundle_fail_closed_partial_legs_and_duplicate_leg_aggregation(self) -> None:
        as_of = date(2026, 12, 16)
        bundle_question = (
            "Allocate $120 across these fixed booking options that cannot be prorated "
            "(bundle overlaps both standalone buys): "
            "Seattle video: spend $60 on ad_13 in Seattle for 12 qualifying orders from 20 buyers with 3 expected returns. "
            "Boston text: spend $60 on ad_12 in Boston for 8 qualifying orders from 20 buyers with 1 expected return. "
            "Two-market bundle: spend $42 on Seattle ad_13 for 10 qualifying orders and $58 on Boston ad_12 for 7. "
            "The two-market bundle projects 1 return from 12 Seattle buyers and 1 from 18 Boston buyers."
        )

        # 1. Partial leg non-fundability: Seattle is ineligible, Boston is fundable ->
        #    Seattle standalone & two-market bundle are excluded, Boston standalone is preserved (never continuous_ranked!)
        req_partial = _make_request(
            case_id="rem_partial_bundle",
            as_of=as_of,
            objective="max_confirmed_outcomes",
            budget_usd=Decimal("120"),
            secondary_operator="<=",
            secondary_limit_pct=Decimal("10"),
            question=bundle_question,
        )
        sc_sea_inelig = ScopeEvidence(
            scope=_make_scope(scope_id="sc_sea", case_id=req_partial.case_id, region="Seattle", eligible=False, max_spend_usd=Decimal("62")),
            deliveries=(_make_de(scope_id="sc_sea", ad_id="ad_13", delivery_id="del_sea", secondary_num=1, secondary_den=20),),
            ad_limits=(),
        )
        sc_bos_ok = ScopeEvidence(
            scope=_make_scope(scope_id="sc_bos", case_id=req_partial.case_id, region="Boston", max_spend_usd=Decimal("64")),
            deliveries=(_make_de(scope_id="sc_bos", ad_id="ad_12", delivery_id="del_bos", secondary_num=1, secondary_den=20),),
            ad_limits=(),
        )
        g_partial = _build_graph(req_partial, client_scopes=(sc_sea_inelig, sc_bos_ok))
        p_partial = allocate_case_graph(g_partial)
        self.assertEqual(p_partial.allocation_mode, "fixed_bundle_exact")
        self.assertEqual(
            [(a.scope_id, a.ad_variant_id, a.allocation_usd) for a in p_partial.allocations],
            [("sc_bos", "ad_12", Decimal("60"))],
        )
        self.assertEqual(p_partial.unallocated_budget_usd, Decimal("60"))
        # Direct allocate_budget without FixedBookingPlan must fail closed with AllocationError
        st_partial = score_case_graph(g_partial)
        with self.assertRaises(AllocationError):
            allocate_budget(st_partial)

        # 2. All parsed fixed-bundle options have non-fundable legs while an unrelated scope IS fundable ->
        #    must return safe zero_allocation (fixed_bundle_infeasible), never fall back to continuous_ranked!
        sc_other_ok = ScopeEvidence(
            scope=_make_scope(scope_id="sc_chi", case_id=req_partial.case_id, region="Chicago", max_spend_usd=Decimal("100")),
            deliveries=(_make_de(scope_id="sc_chi", ad_id="ad_99", delivery_id="del_chi", secondary_num=1, secondary_den=20),),
            ad_limits=(),
        )
        sc_bos_inelig = replace(sc_bos_ok, scope=replace(sc_bos_ok.scope, eligible=False))
        p_none_valid = allocate_case_graph(_build_graph(req_partial, client_scopes=(sc_sea_inelig, sc_bos_inelig, sc_other_ok)))
        self.assertEqual(p_none_valid.allocation_mode, "zero_allocation")
        self.assertEqual(p_none_valid.allocations, ())
        self.assertEqual(p_none_valid.unallocated_budget_usd, Decimal("120"))
        self.assertIn("fixed_bundle_infeasible", p_none_valid.binding_constraints)

        # 3. Unparseable custom_fixed_booking_options wording -> fail closed with AllocationError
        req_unparseable = _make_request(
            case_id="rem_unparseable_bundle",
            as_of=as_of,
            objective="max_confirmed_outcomes",
            budget_usd=Decimal("100"),
            question="Use only the custom fixed booking options that cannot be prorated: bespoke tier X.",
        )
        sc_u = ScopeEvidence(
            scope=_make_scope(scope_id="sc_u", case_id=req_unparseable.case_id, region="Boston", max_spend_usd=Decimal("100")),
            deliveries=(_make_de(scope_id="sc_u", ad_id="ad_12", delivery_id="del_u"),),
            ad_limits=(),
        )
        with self.assertRaises(AllocationError):
            allocate_case_graph(_build_graph(req_unparseable, client_scopes=(sc_u,)))

        # 4. Duplicate (scope_id, ad_variant_id) legs across two non-overlapping fixed options ->
        #    aggregated into one BudgetAllocation row with summed spend and projected outcomes
        req_dup = _make_request(
            case_id="rem_dup_legs",
            as_of=as_of,
            objective="max_confirmed_outcomes",
            budget_usd=Decimal("120"),
            secondary_operator="<=",
            secondary_limit_pct=Decimal("10"),
        )
        sc_dup = ScopeEvidence(
            scope=_make_scope(scope_id="sc_bos", case_id=req_dup.case_id, region="Boston", max_spend_usd=Decimal("100")),
            deliveries=(_make_de(scope_id="sc_bos", ad_id="ad_12", delivery_id="del_dup", secondary_num=1, secondary_den=20),),
            ad_limits=(),
        )
        st_dup = score_case_graph(_build_graph(req_dup, client_scopes=(sc_dup,)))
        dup_plan = FixedBookingPlan(
            options=(
                FixedBookingOption(
                    option_id="opt_a",
                    label="Morning flight",
                    legs=(FixedBundleLeg("sc_bos", "ad_12", Decimal("40"), 10, 1, 20, "Boston"),),
                ),
                FixedBookingOption(
                    option_id="opt_b",
                    label="Evening flight",
                    legs=(FixedBundleLeg("sc_bos", "ad_12", Decimal("50"), 12, 1, 20, "Boston"),),
                ),
            ),
            combined_secondary_operator="<=",
            combined_secondary_limit_pct=Decimal("10"),
        )
        p_dup = allocate_budget(st_dup, fixed_booking_plan=dup_plan)
        self.assertEqual(p_dup.allocation_mode, "fixed_bundle_exact")
        self.assertEqual(len(p_dup.allocations), 1)
        agg = p_dup.for_pair("sc_bos", "ad_12")
        self.assertIsNotNone(agg)
        assert agg is not None
        self.assertEqual(agg.allocation_usd, Decimal("90"))
        self.assertEqual(agg.score_value, Decimal("22"))
        self.assertEqual(agg.bundle_option_id, "opt_a+opt_b")
        self.assertEqual(p_dup.total_allocated_usd, Decimal("90"))
        self.assertEqual(p_dup.unallocated_budget_usd, Decimal("30"))

    def test_remediation_non_laminar_shared_cap_fails_closed_and_laminar_remains_supported(self) -> None:
        as_of = date(2026, 12, 16)

        # 1. Non-laminar counterexample from independent review:
        #    B=$100; sc_1 cap $60 has ad_1 (in G, w=10) & ad_2 (not in G, w=9);
        #    sc_2 cap $60 has ad_3 (in G, w=8); shared cap G={ad_1, ad_3} <= $60.
        #    Greedy would return $60 on ad_1 (NV=600) instead of LP opt (ad_1=$20, ad_2=$40, ad_3=$40 -> NV=880).
        #    Allocator must fail closed with AllocationError rather than returning the suboptimal greedy result.
        req_nl = _make_request(
            case_id="rem_non_laminar",
            as_of=as_of,
            objective="net_value",
            budget_usd=Decimal("100"),
            outcome_value_usd=Decimal("10"),
            question=(
                "Allocate the remaining budget to maximize net value per dollar. "
                "The shared cap covers ad_1 and ad_3 together. "
                "The shared cap published and effective on 2026-12-10 is $60."
            ),
        )
        sc1 = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_nl.case_id, max_spend_usd=Decimal("60")),
            deliveries=(
                _make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="d1", spend_usd=Decimal("10"), outcome_count=11),
                _make_de(scope_id="sc_1", ad_id="ad_2", delivery_id="d2", spend_usd=Decimal("10"), outcome_count=10),
            ),
            ad_limits=(),
        )
        sc2 = ScopeEvidence(
            scope=_make_scope(scope_id="sc_2", case_id=req_nl.case_id, max_spend_usd=Decimal("60")),
            deliveries=(
                _make_de(scope_id="sc_2", ad_id="ad_3", delivery_id="d3", spend_usd=Decimal("10"), outcome_count=9),
            ),
            ad_limits=(),
        )
        with self.assertRaises(AllocationError) as ctx:
            allocate_case_graph(_build_graph(req_nl, client_scopes=(sc1, sc2)))
        self.assertIn("non-laminar", str(ctx.exception).lower())

        # 2. Nested laminar shared cap (G fully contained inside sc_1, sc_2 disjoint) remains supported & optimal
        req_lam = _make_request(
            case_id="rem_laminar_nested",
            as_of=as_of,
            objective="net_value",
            budget_usd=Decimal("100"),
            outcome_value_usd=Decimal("10"),
            question=(
                "Allocate the remaining budget to maximize net value per dollar. "
                "The shared cap covers ad_1 and ad_2 together. "
                "The shared cap published and effective on 2026-12-10 is $40."
            ),
        )
        sc1_lam = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_lam.case_id, max_spend_usd=Decimal("60")),
            deliveries=(
                _make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="d1", spend_usd=Decimal("10"), outcome_count=11),
                _make_de(scope_id="sc_1", ad_id="ad_2", delivery_id="d2", spend_usd=Decimal("10"), outcome_count=10),
                _make_de(scope_id="sc_1", ad_id="ad_4", delivery_id="d4", spend_usd=Decimal("10"), outcome_count=8),
            ),
            ad_limits=(),
        )
        sc2_lam = ScopeEvidence(
            scope=_make_scope(scope_id="sc_2", case_id=req_lam.case_id, max_spend_usd=Decimal("60")),
            deliveries=(
                _make_de(scope_id="sc_2", ad_id="ad_3", delivery_id="d3", spend_usd=Decimal("10"), outcome_count=9),
            ),
            ad_limits=(),
        )
        p_lam = allocate_case_graph(_build_graph(req_lam, client_scopes=(sc1_lam, sc2_lam)))
        self.assertEqual(p_lam.allocation_mode, "continuous_ranked")
        # Optimal: ad_1=$40 (hits shared cap $40), ad_3=$60 (hits budget $100)
        self.assertEqual(
            [(a.scope_id, a.ad_variant_id, a.allocation_usd) for a in p_lam.allocations],
            [("sc_1", "ad_1", Decimal("40")), ("sc_2", "ad_3", Decimal("60"))],
        )
        self.assertEqual(p_lam.shared_cap_used_usd, Decimal("40"))
        self.assertEqual(p_lam.unallocated_budget_usd, Decimal("0"))

    def test_remediation_multi_block_exact_lexicographic_tie_break(self) -> None:
        as_of = date(2026, 12, 16)
        req = _make_request(
            case_id="rem_mb_tie",
            as_of=as_of,
            objective="max_confirmed_outcomes",
            budget_usd=Decimal("50"),
            question="Each ad requires its signed indivisible block; no partial blocks.",
        )
        sc_a = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req.case_id, max_spend_usd=Decimal("50")),
            deliveries=(_make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="d_a", outcome_count=20),),
            ad_limits=(_make_limit(limit_id="la", scope_id="sc_1", ad_id="ad_1", max_spend_usd=Decimal("50"), reason="Signed indivisible booking of $50 total."),),
        )
        sc_b = ScopeEvidence(
            scope=_make_scope(scope_id="sc_2", case_id=req.case_id, max_spend_usd=Decimal("50")),
            deliveries=(_make_de(scope_id="sc_2", ad_id="ad_2", delivery_id="d_b", outcome_count=20),),
            ad_limits=(_make_limit(limit_id="lb", scope_id="sc_2", ad_id="ad_2", max_spend_usd=Decimal("50"), reason="Signed indivisible booking of $50 total."),),
        )
        st = score_case_graph(_build_graph(req, client_scopes=(sc_a, sc_b)))
        # Force equal ranks and reversed input order so id_sig tie-breaker alone decides
        equal_ranked = tuple(replace(sc, rank=1) for sc in reversed(st.scored_candidates))
        st_tied = replace(st, scored_candidates=equal_ranked)
        plan = allocate_budget(st_tied)
        self.assertEqual(plan.allocation_mode, "multi_block_exact")
        self.assertEqual(
            [(a.scope_id, a.ad_variant_id, a.allocation_usd) for a in plan.allocations],
            [("sc_1", "ad_1", Decimal("50"))],
        )

    def test_property_style_budget_and_cap_invariants_across_random_instances(self) -> None:
        rng = random.Random(202612)
        as_of = date(2026, 12, 16)

        for trial in range(25):
            budget = Decimal(rng.choice([0, 40, 75, 120, 180, 250]))
            n_scopes = rng.randint(1, 3)
            scopes = []
            for s_idx in range(n_scopes):
                sc_cap = Decimal(rng.randint(20, 120))
                dels = []
                lims = []
                n_ads = rng.randint(1, 3)
                for a_idx in range(n_ads):
                    ad_id = f"ad_{s_idx}_{a_idx}"
                    del_id = f"del_{trial}_{s_idx}_{a_idx}"
                    dels.append(
                        _make_de(
                            scope_id=f"sc_{s_idx}",
                            ad_id=ad_id,
                            delivery_id=del_id,
                            spend_usd=Decimal(rng.randint(30, 100)),
                            outcome_count=rng.randint(5, 30),
                            secondary_num=rng.randint(0, 4),
                            secondary_den=100,
                        )
                    )
                    if rng.random() < 0.5:
                        lims.append(
                            _make_limit(
                                limit_id=f"lim_{trial}_{s_idx}_{a_idx}",
                                scope_id=f"sc_{s_idx}",
                                ad_id=ad_id,
                                max_spend_usd=Decimal(rng.randint(15, 90)),
                            )
                        )
                scopes.append(
                    ScopeEvidence(
                        scope=_make_scope(scope_id=f"sc_{s_idx}", case_id=f"prop_{trial}", max_spend_usd=sc_cap),
                        deliveries=tuple(dels),
                        ad_limits=tuple(lims),
                    )
                )
            req = _make_request(case_id=f"prop_{trial}", as_of=as_of, budget_usd=budget)
            graph = _build_graph(req, client_scopes=tuple(scopes))
            plan = allocate_case_graph(graph)
            self.assertEqual(plan.total_allocated_usd + plan.unallocated_budget_usd, budget)
            self.assertGreaterEqual(plan.total_allocated_usd, Decimal("0"))
            self.assertGreaterEqual(plan.unallocated_budget_usd, Decimal("0"))
            # Check per-scope cap invariant
            by_scope: dict[str, Decimal] = {}
            for alloc in plan.allocations:
                by_scope[alloc.scope_id] = by_scope.get(alloc.scope_id, Decimal("0")) + alloc.allocation_usd
            for sc_ev in scopes:
                cap = sc_ev.scope.max_spend_usd
                assert cap is not None
                self.assertLessEqual(by_scope.get(sc_ev.scope.scope_id, Decimal("0")), cap)
            # Determinism
            self.assertEqual(plan.to_trace_json(), allocate_case_graph(graph).to_trace_json())


class RealDataSampleAllocationTests(unittest.TestCase):
    """Exact 37/37 worked-sample regression against dataset/sample_output.csv."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = create_config()
        cls.repository = EvidenceRepository(cls.config.paths)
        cls.briefs = load_campaign_briefs(cls.config.paths.dataset_dir / "campaign_briefs")
        cls.sample_requests = load_marketing_requests(
            cls.config.paths.dataset_dir / "sample_marketing_requests.csv"
        )
        with (cls.config.paths.dataset_dir / "sample_output.csv").open(
            "r", encoding="utf-8", newline=""
        ) as handle:
            cls.expected_rows = {row["case_id"]: row for row in csv.DictReader(handle)}

    def test_all_37_worked_samples_match_sample_output_allocations_exactly(self) -> None:
        self.assertEqual(len(self.sample_requests), 37)
        for req in self.sample_requests:
            with self.subTest(case_id=req.case_id):
                graph = build_evidence_graph(req, self.repository, self.briefs, include_peer=True)
                plan = allocate_case_graph(graph, include_peer_benchmarks=True)
                self.assertEqual(
                    plan.to_trace_json(),
                    allocate_case_graph(graph, include_peer_benchmarks=True).to_trace_json(),
                )
                self.assertEqual(plan.total_allocated_usd + plan.unallocated_budget_usd, req.budget_usd)

                exp_row = self.expected_rows[req.case_id]
                exp_allocs = json.loads(exp_row["allocations_json"])
                exp_unalloc = Decimal(str(exp_row["unallocated_budget_usd"]))

                got_map = {
                    (a["scope"]["scope_id"], a["ad_variant_id"]): Decimal(str(a["allocation_usd"]))
                    for a in plan.to_allocations_json_list()
                }
                exp_map = {
                    (a["scope"]["scope_id"], a["ad_variant_id"]): Decimal(str(a["allocation_usd"]))
                    for a in exp_allocs
                }
                self.assertEqual(got_map, exp_map)
                self.assertEqual(plan.unallocated_budget_usd, exp_unalloc)


class RealDataScoredAllocationAuditTests(unittest.TestCase):
    """Targeted scored cases (case_82, case_293, case_442, etc.) and full 500-case audit."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = create_config()
        cls.repository = EvidenceRepository(cls.config.paths)
        cls.briefs = load_campaign_briefs(cls.config.paths.dataset_dir / "campaign_briefs")
        cls.scored_requests = load_marketing_requests(
            cls.config.paths.dataset_dir / "marketing_requests.csv"
        )
        cls.scored_by_id = {req.case_id: req for req in cls.scored_requests}

    def test_special_scored_cases_shared_cap_fixed_bundles_blocks_and_zero_cases(self) -> None:
        # case_82: dated shared cap $110 across ad_135 ($72) + ad_136 ($38), unallocated $15
        p82 = allocate_case_graph(build_evidence_graph(self.scored_by_id["case_82"], self.repository, self.briefs, include_peer=True))
        self.assertEqual(
            [(a.scope_id, a.ad_variant_id, a.allocation_usd) for a in p82.allocations],
            [("scope_1381", "ad_135", Decimal("72")), ("scope_1382", "ad_136", Decimal("38"))],
        )
        self.assertEqual(p82.shared_cap_used_usd, Decimal("110"))
        self.assertEqual(p82.unallocated_budget_usd, Decimal("15"))

        # case_293: fixed bundle account-wide 10% -> Seattle $60 + Boston $60 (20 orders, 4/40 = 10%, unalloc $0)
        g293 = build_evidence_graph(self.scored_by_id["case_293"], self.repository, self.briefs, include_peer=True)
        p293 = allocate_case_graph(g293)
        self.assertEqual(p293.allocation_mode, "fixed_bundle_exact")
        self.assertEqual(
            [(a.scope_id, a.ad_variant_id, a.allocation_usd) for a in p293.allocations],
            [("scope_291", "ad_13", Decimal("60")), ("scope_292", "ad_12", Decimal("60"))],
        )
        self.assertEqual(p293.rollout_projected_outcomes, 20)
        self.assertEqual(p293.rollout_combined_secondary_rate_pct, Decimal("10.00"))
        self.assertEqual(p293.unallocated_budget_usd, Decimal("0"))
        # Direct allocate_budget without fixed_booking_plan must raise AllocationError (never silently prorate!)
        st293 = score_case_graph(g293)
        with self.assertRaises(AllocationError):
            allocate_budget(st293)
        parsed293 = parse_fixed_booking_plan(st293, self.scored_by_id["case_293"].question)
        self.assertIsNotNone(parsed293)
        self.assertEqual(
            allocate_budget(st293, fixed_booking_plan=parsed293).to_trace_json(),
            p293.to_trace_json(),
        )

        # case_442: fixed bundle with 12% per-market cap -> Two-market bundle Seattle $42 + Boston $58 (17 orders, 2/30 = 6.67%, unalloc $20)
        g442 = build_evidence_graph(self.scored_by_id["case_442"], self.repository, self.briefs, include_peer=True)
        p442 = allocate_case_graph(g442)
        self.assertEqual(p442.allocation_mode, "fixed_bundle_exact")
        self.assertEqual(
            [(a.scope_id, a.ad_variant_id, a.allocation_usd) for a in p442.allocations],
            [("scope_293", "ad_13", Decimal("42")), ("scope_294", "ad_12", Decimal("58"))],
        )
        self.assertEqual(p442.rollout_projected_outcomes, 17)
        self.assertEqual(p442.rollout_combined_secondary_rate_pct, Decimal("6.67"))
        self.assertEqual(p442.unallocated_budget_usd, Decimal("20"))
        # Direct allocate_budget without fixed_booking_plan must raise AllocationError (never violate 12% per-market cap!)
        st442 = score_case_graph(g442)
        with self.assertRaises(AllocationError):
            allocate_budget(st442)
        parsed442 = parse_fixed_booking_plan(st442, self.scored_by_id["case_442"].question)
        self.assertIsNotNone(parsed442)
        self.assertEqual(
            allocate_budget(st442, fixed_booking_plan=parsed442).to_trace_json(),
            p442.to_trace_json(),
        )

        # case_470 & case_429: zero allocation
        for cid, exp_bud in (("case_470", Decimal("135")), ("case_429", Decimal("140"))):
            pz = allocate_case_graph(build_evidence_graph(self.scored_by_id[cid], self.repository, self.briefs, include_peer=True))
            self.assertEqual(pz.allocation_mode, "zero_allocation")
            self.assertEqual(pz.allocations, ())
            self.assertEqual(pz.unallocated_budget_usd, exp_bud)

    def test_all_500_scored_requests_invariants_and_isolation(self) -> None:
        self.assertEqual(len(self.scored_requests), 500)
        mode_counts: dict[str, int] = {}
        total_alloc_rows = 0

        for req in self.scored_requests:
            graph = build_evidence_graph(req, self.repository, self.briefs, include_peer=True)
            plan = allocate_case_graph(graph, include_peer_benchmarks=True)
            mode_counts[plan.allocation_mode] = mode_counts.get(plan.allocation_mode, 0) + 1

            # Budget reconciliation invariant
            self.assertEqual(plan.total_allocated_usd + plan.unallocated_budget_usd, req.budget_usd)

            # Peer isolation
            for pb in plan.peer_benchmarks:
                self.assertEqual(pb.provenance, "peer")
                self.assertFalse(pb.can_drive_funding_decision)

            # Verify every allocation is backed by a fundable candidate and respects all caps
            st = score_case_graph(graph, include_peer_benchmarks=True)
            fundable_by_pair = {(c.scope_id, c.ad_variant_id): c for c in st.fundable_candidates}
            scope_totals: dict[str, Decimal] = {}
            shared_total = Decimal("0")
            shared_set = set(plan.shared_cap_ad_ids)

            for alloc in plan.allocations:
                total_alloc_rows += 1
                self.assertGreater(alloc.allocation_usd, Decimal("0"))
                sc = fundable_by_pair.get((alloc.scope_id, alloc.ad_variant_id))
                self.assertIsNotNone(sc)
                assert sc is not None
                self.assertLessEqual(alloc.allocation_usd, sc.candidate.feasible_max_spend_usd)
                if sc.candidate.ad_limit_max_spend_usd is not None:
                    self.assertLessEqual(alloc.allocation_usd, sc.candidate.ad_limit_max_spend_usd)
                if sc.candidate.indivisible_block_usd is not None and not alloc.bundle_option_id:
                    self.assertEqual(alloc.allocation_usd, sc.candidate.indivisible_block_usd)
                scope_totals[alloc.scope_id] = scope_totals.get(alloc.scope_id, Decimal("0")) + alloc.allocation_usd
                if alloc.ad_variant_id in shared_set:
                    shared_total += alloc.allocation_usd

            for sc_id, sc_amt in scope_totals.items():
                scope_cap = next(
                    (c.candidate.scope_max_spend_usd for c in st.fundable_candidates if c.scope_id == sc_id),
                    None,
                )
                if scope_cap is not None:
                    self.assertLessEqual(sc_amt, scope_cap)
            if plan.active_shared_cap_usd is not None:
                self.assertLessEqual(shared_total, plan.active_shared_cap_usd)

        self.assertEqual(mode_counts.get("fixed_bundle_exact"), 2)
        self.assertEqual(mode_counts.get("zero_allocation"), 2)
        self.assertGreater(total_alloc_rows, 500)


if __name__ == "__main__":
    unittest.main()
