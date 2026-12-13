"""Unit, contract-serialization, 37-sample, and 500-scored-case tests for HRO 3.4."""

from __future__ import annotations

import json
import sys
import unittest
from dataclasses import FrozenInstanceError, replace
from datetime import date
from decimal import Decimal
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from hro.allocator import BudgetAllocation, allocate_case_graph  # noqa: E402
from hro.briefs import load_campaign_briefs  # noqa: E402
from hro.comparisons import analyze_case_comparisons  # noqa: E402
from hro.config import create_config  # noqa: E402
from hro.creative import build_creative_catalog  # noqa: E402
from hro.evidence import ScopeEvidence, build_evidence_graph  # noqa: E402
from hro.io import load_marketing_requests  # noqa: E402
from hro.planner import (  # noqa: E402
    CampaignPlan,
    PlanAssemblyError,
    PlanComparisonEntry,
    PlanCreativeRecommendation,
    PlanProvenanceError,
    build_campaign_plan,
    consolidate_evidence_references,
    render_campaign_plan,
    render_campaign_plan_csv_fields,
)
from hro.provenance import EvidenceReference  # noqa: E402
from hro.repository import EvidenceRepository  # noqa: E402
from hro.scoring import score_case_graph  # noqa: E402
from test_candidates import _build_graph, _make_de  # noqa: E402
from test_metrics import _make_request, _make_scope  # noqa: E402
from test_scoring import _make_limit  # noqa: E402

EXPECTED_OUTPUT_COLUMNS = (
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
)


class CampaignPlannerUnitTests(unittest.TestCase):
    """Focused unit tests for HRO 3.4 plan construction, citations, and safety guards."""

    def test_zero_allocation_pending_unavailable_and_measured_zero_semantics(self) -> None:
        as_of = date(2026, 12, 16)

        # 1. Pending & unavailable metrics serialize as JSON null, never 0; zero-allocation holds full budget
        req_zero = _make_request(
            case_id="plan_zero",
            as_of=as_of,
            budget_usd=Decimal("140"),
            secondary_operator="<=",
            secondary_limit_pct=Decimal("10"),
        )
        sc_zero = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_zero.case_id, max_spend_usd=Decimal("140")),
            deliveries=(
                _make_de(
                    scope_id="sc_1",
                    ad_id="ad_pend",
                    delivery_id="del_p",
                    outcome_count=None,
                    outcome_settles=date(2026, 12, 20),
                    secondary_num=None,
                    secondary_den=None,
                    secondary_settles=date(2026, 12, 20),
                ),
                _make_de(
                    scope_id="sc_1",
                    ad_id="ad_unavail",
                    delivery_id="del_u",
                    outcome_count=0,
                    secondary_num=0,
                    secondary_den=0,
                ),
            ),
            ad_limits=(),
        )
        graph_zero = _build_graph(req_zero, client_scopes=(sc_zero,))
        plan_zero = build_campaign_plan(graph_zero)

        self.assertEqual(plan_zero.allocation_mode, "zero_allocation")
        self.assertEqual(plan_zero.allocations, ())
        self.assertEqual(plan_zero.total_allocated_usd, Decimal("0"))
        self.assertEqual(plan_zero.unallocated_budget_usd, Decimal("140"))
        self.assertEqual(plan_zero.creative_recommendations, ())
        self.assertEqual(plan_zero.creative_recommendations_status, "deferred_to_hro_4_2")
        self.assertEqual(plan_zero.proposed_experiments_status, "deferred_to_hro_4_3")
        self.assertEqual(plan_zero.comparisons, ())
        self.assertEqual(len(plan_zero.rationale_inputs.pending_alternatives), 1)
        self.assertEqual(plan_zero.rationale_inputs.pending_alternatives[0].ad_variant_id, "ad_pend")

        rendered = render_campaign_plan(plan_zero)
        self.assertEqual(tuple(rendered.keys()), EXPECTED_OUTPUT_COLUMNS)
        self.assertEqual(rendered["allocations_json"], [])
        self.assertEqual(rendered["unallocated_budget_usd"], 140)
        self.assertEqual(rendered["creative_recommendations_json"], [])
        self.assertEqual(rendered["comparisons_json"], [])

        dm_by_ad = {item["ad_variant_id"]: item for item in rendered["decision_metrics_json"]}  # type: ignore[index]
        self.assertEqual(dm_by_ad["ad_pend"]["primary"]["status"], "pending")
        self.assertIsNone(dm_by_ad["ad_pend"]["primary"]["value"])
        self.assertEqual(dm_by_ad["ad_pend"]["secondary"]["status"], "pending")
        self.assertIsNone(dm_by_ad["ad_pend"]["secondary"]["value"])
        self.assertIsNone(dm_by_ad["ad_pend"]["secondary"]["meets_limit"])

        self.assertEqual(dm_by_ad["ad_unavail"]["primary"]["status"], "unavailable")
        self.assertIsNone(dm_by_ad["ad_unavail"]["primary"]["value"])
        self.assertEqual(dm_by_ad["ad_unavail"]["secondary"]["status"], "unavailable")
        self.assertIsNone(dm_by_ad["ad_unavail"]["secondary"]["value"])
        self.assertIsNone(dm_by_ad["ad_unavail"]["secondary"]["meets_limit"])

        # CSV compact JSON preserves JSON null (never coerces to 0)
        csv_fields = render_campaign_plan_csv_fields(plan_zero)
        self.assertEqual(csv_fields["allocations_json"], "[]")
        self.assertEqual(csv_fields["creative_recommendations_json"], "[]")
        self.assertEqual(csv_fields["comparisons_json"], "[]")
        self.assertIn('"value":null', csv_fields["decision_metrics_json"])
        self.assertIn('"meets_limit":null', csv_fields["decision_metrics_json"])

        # 2. Measured zero secondary rate (0/100 = 0%) MUST stay 0, not null
        req_m0 = _make_request(
            case_id="plan_measured_zero",
            as_of=as_of,
            budget_usd=Decimal("80"),
            secondary_operator="<=",
            secondary_limit_pct=Decimal("10"),
        )
        sc_m0 = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_m0.case_id, max_spend_usd=Decimal("80")),
            deliveries=(_make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="del_1", secondary_num=0, secondary_den=100),),
            ad_limits=(),
        )
        plan_m0 = build_campaign_plan(_build_graph(req_m0, client_scopes=(sc_m0,)))
        row_m0 = render_campaign_plan(plan_m0)
        sec_m0 = row_m0["decision_metrics_json"][0]["secondary"]  # type: ignore[index]
        self.assertEqual(sec_m0["status"], "confirmed")
        self.assertEqual(sec_m0["value"], 0)
        self.assertIs(sec_m0["meets_limit"], True)

        # Immutability & repeated-run determinism
        with self.assertRaises(FrozenInstanceError):
            plan_m0.budget_usd = Decimal("0")  # type: ignore[misc]
        self.assertEqual(
            plan_m0.to_trace_json(),
            build_campaign_plan(_build_graph(req_m0, client_scopes=(sc_m0,))).to_trace_json(),
        )

    def test_observed_vs_projected_metrics_and_hro_4_2_4_3_injection_hooks(self) -> None:
        as_of = date(2026, 12, 16)
        req = _make_request(
            case_id="plan_proj",
            as_of=as_of,
            objective="max_confirmed_outcomes",
            budget_usd=Decimal("100"),
            secondary_operator="<=",
            secondary_limit_pct=Decimal("10"),
            question=(
                "Book at most one complete block at its signed amount. No partial blocks. "
                "For each block, divide its quoted budget by the historical spend on that ad and multiply by "
                "the qualifying outcomes from that same delivery. Round the projected count down to a whole outcome. "
                "Use the settled historical secondary rate to check eligibility."
            ),
        )
        sc_1 = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req.case_id, max_spend_usd=Decimal("100")),
            deliveries=(
                _make_de(
                    scope_id="sc_1",
                    ad_id="ad_1",
                    delivery_id="del_1",
                    spend_usd=Decimal("40"),
                    outcome_count=10,
                    secondary_num=1,
                    secondary_den=50,
                ),
            ),
            ad_limits=(
                _make_limit(
                    limit_id="lim_1",
                    scope_id="sc_1",
                    ad_id="ad_1",
                    max_spend_usd=Decimal("80"),
                    reason="Signed indivisible booking of $80 total.",
                ),
            ),
        )
        graph = _build_graph(req, client_scopes=(sc_1,))
        req_ref = next(r for r in graph.references if r.source_type == "marketing_request")
        ad_ref = next(r for r in graph.references if r.source_type == "ad" and r.source_id == "ad_1")

        # Supply grounded HRO 4.2 creative recommendation (including null ad_variant_id new idea)
        # and HRO 4.3 proposed test (with test cost that MUST NOT alter rollout allocations or unallocated budget!)
        rec_existing = PlanCreativeRecommendation(
            ad_variant_id="ad_1",
            element="CTA",
            proposed_change="Keep the tested Shop Now CTA.",
            reference="CTA: Shop Now",
            evidence_status="evidence_grounded_hypothesis",
            source_ids=(ad_ref.source_id,),
            source_references=(ad_ref,),
        )
        rec_new = PlanCreativeRecommendation(
            ad_variant_id=None,
            element="new variant concept",
            proposed_change="Draft a fresh variant reusing the confirmed offer.",
            reference=None,
            evidence_status="evidence_grounded_hypothesis",
            source_ids=(req_ref.source_id,),
            source_references=(req_ref,),
        )
        prop_test = PlanComparisonEntry(
            status="proposed",
            comparison_id=None,
            arms=("current CTA", "shortened CTA"),
            varied=("CTA copy",),
            held_fixed=("audience", "placement", "spend"),
            decision_rule="Switch if outcomes rise while secondary rate stays <= 10%.",
            estimated_cost_usd=Decimal("20"),
            available_for_test_usd=Decimal("20"),
            fits_budget=True,
            fits_deadline=True,
            source_ids=(req_ref.source_id,),
            source_references=(req_ref,),
        )

        plan = build_campaign_plan(
            graph,
            creative_recommendations=(rec_existing, rec_new),
            proposed_comparisons=(prop_test,),
        )

        # Rollout allocation ($80) and unallocated ($20) are NOT reduced by the $20 proposed test cost
        self.assertEqual(plan.total_allocated_usd, Decimal("80"))
        self.assertEqual(plan.unallocated_budget_usd, Decimal("20"))
        self.assertEqual(plan.creative_recommendations_status, "supplied")
        self.assertEqual(plan.proposed_experiments_status, "supplied")

        # Observed vs projected separation preserved explicitly
        dm = plan.decision_metrics[0]
        self.assertEqual(dm.primary.status, "projected")
        self.assertTrue(dm.primary.is_projected)
        self.assertEqual(dm.primary.value, Decimal("20"))
        self.assertIsNotNone(dm.observed_primary)
        assert dm.observed_primary is not None
        self.assertEqual(dm.observed_primary.status, "confirmed")
        self.assertFalse(dm.observed_primary.is_projected)
        self.assertEqual(dm.observed_primary.value, Decimal("10"))

        # Serialized output contract shapes
        row = render_campaign_plan(plan)
        self.assertEqual(row["creative_recommendations_json"][0]["ad_variant_id"], "ad_1")  # type: ignore[index]
        self.assertEqual(row["creative_recommendations_json"][0]["reference"], "CTA: Shop Now")  # type: ignore[index]
        self.assertIsNone(row["creative_recommendations_json"][1]["ad_variant_id"])  # type: ignore[index]
        self.assertNotIn("reference", row["creative_recommendations_json"][1])  # type: ignore[index]

        cmp_out = row["comparisons_json"][0]  # type: ignore[index]
        self.assertEqual(cmp_out["status"], "proposed")
        self.assertIsNone(cmp_out["comparison_id"])
        self.assertEqual(cmp_out["estimated_cost_usd"], 20)
        self.assertEqual(cmp_out["available_for_test_usd"], 20)
        self.assertIs(cmp_out["fits_budget"], True)
        self.assertIs(cmp_out["fits_deadline"], True)

    def test_evidence_deduplication_peer_isolation_and_invalid_linkage_rejection(self) -> None:
        as_of = date(2026, 12, 16)
        req = _make_request(case_id="plan_guard", as_of=as_of, budget_usd=Decimal("100"))
        sc_client = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req.case_id, max_spend_usd=Decimal("100")),
            deliveries=(
                _make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="del_1"),
                _make_de(scope_id="sc_1", ad_id="ad_bad", delivery_id="del_bad", secondary_num=25, secondary_den=100),
            ),
            ad_limits=(),
        )
        sc_peer = ScopeEvidence(
            scope=_make_scope(scope_id="sc_peer", case_id=None, provenance="peer", max_spend_usd=Decimal("100")),
            deliveries=(_make_de(scope_id="sc_peer", ad_id="ad_peer", delivery_id="del_peer", provenance="peer"),),
            ad_limits=(),
        )
        graph = _build_graph(req, client_scopes=(sc_client,), peer_scopes=(sc_peer,))
        st = score_case_graph(graph, include_peer_benchmarks=True)
        alloc_plan = allocate_case_graph(graph, include_peer_benchmarks=True)

        # 1. Valid plan keeps peer benchmarks isolated and never cites peer references
        plan = build_campaign_plan(graph, score_table=st, allocation_plan=alloc_plan)
        self.assertEqual(len(plan.peer_benchmarks), 1)
        self.assertFalse(plan.peer_benchmarks[0].can_drive_funding_decision)
        peer_ref_ids = {r.source_id for r in graph.references if r.provenance == "peer"}
        cited_ids = {r.source_id for r in plan.evidence_refs}
        self.assertTrue(peer_ref_ids.isdisjoint(cited_ids))

        # 2. Evidence consolidation deduplicates repeated references and orders canonically
        client_refs = [r for r in graph.references if r.provenance != "peer"]
        consolidated = consolidate_evidence_references(graph, list(reversed(client_refs)) + client_refs)
        self.assertEqual(len(consolidated), len({r.source_id for r in client_refs}))
        self.assertEqual(consolidated[0].source_type, "marketing_request")

        # 3. Attempting to consolidate a peer reference raises PlanProvenanceError
        peer_ref = next(r for r in graph.references if r.provenance == "peer")
        with self.assertRaises(PlanProvenanceError):
            consolidate_evidence_references(graph, [peer_ref])

        # 4. Attempting to cite a cross-case / fabricated EvidenceReference raises PlanProvenanceError
        foreign_ref = EvidenceReference(
            source_id="outcome-report_9999",
            source_type="outcome_report",
            provenance="client",
            parent_ids=(("delivery", "del_foreign"),),
            published_on_raw="2026-12-10",
            effective_on_raw=None,
            description="Foreign report from another case",
        )
        with self.assertRaises(PlanProvenanceError):
            consolidate_evidence_references(graph, [foreign_ref])

        # 5. Creative recommendation citing peer reference or unknown ad fails closed
        with self.assertRaises(PlanProvenanceError):
            build_campaign_plan(
                graph,
                creative_recommendations=(
                    PlanCreativeRecommendation(
                        ad_variant_id="ad_1",
                        element="copy",
                        proposed_change="Use peer copy.",
                        source_references=(peer_ref,),
                    ),
                ),
            )
        with self.assertRaises(PlanProvenanceError):
            build_campaign_plan(
                graph,
                creative_recommendations=(
                    PlanCreativeRecommendation(
                        ad_variant_id="ad_peer",
                        element="copy",
                        proposed_change="Fund peer ad.",
                        source_references=(client_refs[0],),
                    ),
                ),
            )

        # 6. Allocation targeting a non-fundable candidate (ad_bad failed secondary limit) fails closed
        bad_alloc = BudgetAllocation(
            scope_id="sc_1",
            ad_variant_id="ad_bad",
            allocation_usd=Decimal("50"),
            rank=None,
            score_basis="none",
            score_value=None,
            indivisible_block_applied=False,
            bundle_option_id=None,
            binding_constraints=(),
            reason="tampered",
            source_ids=("del_bad",),
            source_references=(client_refs[0],),
        )
        tampered_plan = replace(
            alloc_plan,
            allocations=(bad_alloc,),
            total_allocated_usd=Decimal("50"),
            unallocated_budget_usd=Decimal("50"),
        )
        with self.assertRaises(PlanAssemblyError):
            build_campaign_plan(graph, score_table=st, allocation_plan=tampered_plan)

        # 7. Allocation targeting an unknown/cross-case scope fails closed
        ghost_alloc = replace(alloc_plan.allocations[0], scope_id="sc_ghost")
        ghost_plan = replace(alloc_plan, allocations=(ghost_alloc,))
        with self.assertRaises(PlanProvenanceError):
            build_campaign_plan(graph, score_table=st, allocation_plan=ghost_plan)

        # 8. Allocation exceeding candidate feasible_max_spend_usd fails closed
        #    Give sc_1 cap $60 so feasible_max is $60, then tamper allocation to $80
        sc_cap = replace(sc_client, scope=replace(sc_client.scope, max_spend_usd=Decimal("60")))
        graph_cap = _build_graph(req, client_scopes=(sc_cap,))
        st_cap = score_case_graph(graph_cap)
        ap_cap = allocate_case_graph(graph_cap)
        over_alloc = replace(ap_cap.allocations[0], allocation_usd=Decimal("80"))
        over_plan = replace(
            ap_cap,
            allocations=(over_alloc,),
            total_allocated_usd=Decimal("80"),
            unallocated_budget_usd=Decimal("20"),
        )
        with self.assertRaises(PlanAssemblyError):
            build_campaign_plan(graph_cap, score_table=st_cap, allocation_plan=over_plan)

        # 9. Cross-case score_table mismatch fails closed
        wrong_st = replace(st, case_id="other_case")
        with self.assertRaises(PlanProvenanceError):
            build_campaign_plan(graph, score_table=wrong_st, allocation_plan=alloc_plan)

    def test_remediation_cumulative_caps_boundary_allocations_and_unverified_source_ids(self) -> None:
        as_of = date(2026, 12, 16)

        # 1. Cumulative per-scope cap violation ($60 + $60 = $120 > $80 scope cap) raises PlanAssemblyError;
        #    exact boundary ($40 + $40 = $80 == $80 scope cap) succeeds cleanly!
        req_sc = _make_request(case_id="rem_scope_cap", as_of=as_of, budget_usd=Decimal("120"))
        sc1 = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_sc.case_id, max_spend_usd=Decimal("80")),
            deliveries=(
                _make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="d1"),
                _make_de(scope_id="sc_1", ad_id="ad_2", delivery_id="d2"),
            ),
            ad_limits=(),
        )
        g_sc = _build_graph(req_sc, client_scopes=(sc1,))
        st_sc = score_case_graph(g_sc)
        ap_sc = allocate_case_graph(g_sc)
        c0, c1 = st_sc.fundable_candidates[0], st_sc.fundable_candidates[1]

        over_scope_plan = replace(
            ap_sc,
            allocations=(
                BudgetAllocation(
                    scope_id="sc_1", ad_variant_id=c0.ad_variant_id, allocation_usd=Decimal("60"),
                    rank=1, score_basis="observed", score_value=c0.score_value,
                    indivisible_block_applied=False, bundle_option_id=None, binding_constraints=(),
                    reason="tampered", source_ids=c0.source_ids, source_references=c0.source_references,
                ),
                BudgetAllocation(
                    scope_id="sc_1", ad_variant_id=c1.ad_variant_id, allocation_usd=Decimal("60"),
                    rank=2, score_basis="observed", score_value=c1.score_value,
                    indivisible_block_applied=False, bundle_option_id=None, binding_constraints=(),
                    reason="tampered", source_ids=c1.source_ids, source_references=c1.source_references,
                ),
            ),
            total_allocated_usd=Decimal("120"),
            unallocated_budget_usd=Decimal("0"),
        )
        with self.assertRaises(PlanAssemblyError) as ctx_sc:
            build_campaign_plan(g_sc, score_table=st_sc, allocation_plan=over_scope_plan)
        self.assertIn("scope_max_spend_usd", str(ctx_sc.exception))

        exact_scope_plan = replace(
            ap_sc,
            allocations=(
                BudgetAllocation(
                    scope_id="sc_1", ad_variant_id=c0.ad_variant_id, allocation_usd=Decimal("40"),
                    rank=1, score_basis="observed", score_value=c0.score_value,
                    indivisible_block_applied=False, bundle_option_id=None, binding_constraints=("scope_cap",),
                    reason="boundary", source_ids=("fabricated_alloc_src", *c0.source_ids), source_references=c0.source_references,
                ),
                BudgetAllocation(
                    scope_id="sc_1", ad_variant_id=c1.ad_variant_id, allocation_usd=Decimal("40"),
                    rank=2, score_basis="observed", score_value=c1.score_value,
                    indivisible_block_applied=False, bundle_option_id=None, binding_constraints=("scope_cap",),
                    reason="boundary", source_ids=c1.source_ids, source_references=c1.source_references,
                ),
            ),
            total_allocated_usd=Decimal("80"),
            unallocated_budget_usd=Decimal("40"),
        )
        p_exact_sc = build_campaign_plan(g_sc, score_table=st_sc, allocation_plan=exact_scope_plan)
        self.assertEqual(p_exact_sc.total_allocated_usd, Decimal("80"))
        self.assertEqual(p_exact_sc.unallocated_budget_usd, Decimal("40"))
        # Fabricated allocation source_id must NOT be retained
        self.assertNotIn("fabricated_alloc_src", p_exact_sc.allocations[0].source_ids)

        # 2. Cumulative active shared-cap violation ($72 + $50 = $122 > $110 shared cap) raises PlanAssemblyError;
        #    exact shared-cap boundary ($72 + $38 = $110 == $110) succeeds cleanly!
        req_sh = _make_request(
            case_id="rem_shared_cap",
            as_of=as_of,
            budget_usd=Decimal("125"),
            question=(
                "The shared cap covers ad_1 and ad_2 together. "
                "The shared cap published and effective on 2026-12-10 is $110."
            ),
        )
        sc_sh1 = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_sh.case_id, max_spend_usd=Decimal("125")),
            deliveries=(_make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="ds1", spend_usd=Decimal("100"), outcome_count=20),),
            ad_limits=(_make_limit(limit_id="l1", scope_id="sc_1", ad_id="ad_1", max_spend_usd=Decimal("72")),),
        )
        sc_sh2 = ScopeEvidence(
            scope=_make_scope(scope_id="sc_2", case_id=req_sh.case_id, max_spend_usd=Decimal("125")),
            deliveries=(_make_de(scope_id="sc_2", ad_id="ad_2", delivery_id="ds2", spend_usd=Decimal("100"), outcome_count=12),),
            ad_limits=(_make_limit(limit_id="l2", scope_id="sc_2", ad_id="ad_2", max_spend_usd=Decimal("53")),),
        )
        g_sh = _build_graph(req_sh, client_scopes=(sc_sh1, sc_sh2))
        st_sh = score_case_graph(g_sh)
        ap_sh = allocate_case_graph(g_sh)  # Exact boundary: $72 + $38 = $110
        p_sh_ok = build_campaign_plan(g_sh, score_table=st_sh, allocation_plan=ap_sh)
        self.assertEqual(p_sh_ok.total_allocated_usd, Decimal("110"))
        self.assertEqual(p_sh_ok.unallocated_budget_usd, Decimal("15"))

        s0, s1 = st_sh.fundable_candidates[0], st_sh.fundable_candidates[1]
        over_shared_plan = replace(
            ap_sh,
            allocations=(
                replace(ap_sh.allocations[0], allocation_usd=Decimal("72")),
                replace(ap_sh.allocations[1], allocation_usd=Decimal("50")),
            ),
            total_allocated_usd=Decimal("122"),
            unallocated_budget_usd=Decimal("3"),
        )
        with self.assertRaises(PlanAssemblyError) as ctx_sh:
            build_campaign_plan(g_sh, score_table=st_sh, allocation_plan=over_shared_plan)
        self.assertIn("active_shared_cap_usd", str(ctx_sh.exception))

        # 3. Fabricated caller-supplied source_ids on creative recommendations & proposed comparisons are dropped
        req_ref = next(r for r in g_sh.references if r.source_type == "marketing_request")
        ad_ref = next(r for r in g_sh.references if r.source_type == "ad" and r.source_id == "ad_1")
        p_clean_ids = build_campaign_plan(
            g_sh,
            score_table=st_sh,
            allocation_plan=ap_sh,
            creative_recommendations=(
                PlanCreativeRecommendation(
                    ad_variant_id="ad_1",
                    element="CTA",
                    proposed_change="Keep existing CTA.",
                    source_ids=("fake_creative_src_999", ad_ref.source_id),
                    source_references=(ad_ref,),
                ),
            ),
            proposed_comparisons=(
                PlanComparisonEntry(
                    status="proposed",
                    comparison_id=None,
                    arms=("control", "variant"),
                    varied=("headline",),
                    held_fixed=("audience", "spend"),
                    decision_rule="Switch if CPA drops while secondary <= 10%.",
                    source_ids=("fake_prop_src_888", req_ref.source_id),
                    source_references=(req_ref,),
                ),
            ),
        )
        self.assertEqual(p_clean_ids.creative_recommendations[0].source_ids, (ad_ref.source_id,))
        self.assertNotIn("fake_creative_src_999", p_clean_ids.creative_recommendations[0].source_ids)
        self.assertEqual(p_clean_ids.comparisons[0].source_ids, (req_ref.source_id,))
        self.assertNotIn("fake_prop_src_888", p_clean_ids.comparisons[0].source_ids)

        # 4. Probe A: Tampered allocation_plan raising shared cap ($110 -> $500) or swapping group membership
        #    while spending $122 MUST fail closed against authoritative score_table directives
        tampered_raised_cap = replace(over_shared_plan, active_shared_cap_usd=Decimal("500"))
        with self.assertRaises(PlanAssemblyError):
            build_campaign_plan(g_sh, score_table=st_sh, allocation_plan=tampered_raised_cap)

        tampered_swapped_group = replace(over_shared_plan, shared_cap_ad_ids=("ad_999",))
        with self.assertRaises(PlanAssemblyError):
            build_campaign_plan(g_sh, score_table=st_sh, allocation_plan=tampered_swapped_group)

        # 5. Probe B: Pending secondary with secondary_limit_passed=True but worst_case=False
        #    must render meets_limit=None and must NOT claim "pass via worst-case bound"
        req_wc = _make_request(case_id="rem_wc_guard", as_of=as_of, budget_usd=Decimal("100"))
        sc_wc = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_wc.case_id, max_spend_usd=Decimal("100")),
            deliveries=(
                _make_de(
                    scope_id="sc_1", ad_id="ad_1", delivery_id="dw1",
                    secondary_num=None, secondary_den=100, secondary_settles=date(2026, 12, 20),
                ),
            ),
            ad_limits=(),
        )
        g_wc = _build_graph(req_wc, client_scopes=(sc_wc,))
        st_wc = score_case_graph(g_wc)
        ap_wc = allocate_case_graph(g_wc)
        tampered_wc_cand = replace(
            st_wc.scored_candidates[0],
            secondary_limit_passed=True,
            secondary_satisfied_by_worst_case_bound=False,
            source_ids=("fake_pending_src_777", *st_wc.scored_candidates[0].source_ids),
        )
        st_wc_tampered = replace(st_wc, scored_candidates=(tampered_wc_cand,))
        p_wc = build_campaign_plan(g_wc, score_table=st_wc_tampered, allocation_plan=ap_wc)
        self.assertEqual(p_wc.decision_metrics[0].secondary.status, "pending")
        self.assertIsNone(p_wc.decision_metrics[0].secondary.value)
        self.assertIsNone(p_wc.decision_metrics[0].secondary.meets_limit)
        self.assertNotIn("pass via worst-case bound", p_wc.rationale)
        # 6. Probe C: Fabricated source_id on pending candidate must NOT leak into PendingAlternativeSummary
        self.assertEqual(len(p_wc.rationale_inputs.pending_alternatives), 1)
        self.assertNotIn("fake_pending_src_777", p_wc.rationale_inputs.pending_alternatives[0].source_ids)


class RealDataPlannerIntegrationTests(unittest.TestCase):
    """Real-data verification across case_01, 37 worked samples, and all 500 scored requests."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = create_config()
        cls.repository = EvidenceRepository(cls.config.paths)
        cls.briefs = load_campaign_briefs(cls.config.paths.dataset_dir / "campaign_briefs")
        cls.sample_requests = load_marketing_requests(
            cls.config.paths.dataset_dir / "sample_marketing_requests.csv"
        )
        cls.sample_by_id = {req.case_id: req for req in cls.sample_requests}
        cls.scored_requests = load_marketing_requests(
            cls.config.paths.dataset_dir / "marketing_requests.csv"
        )
        cls.scored_by_id = {req.case_id: req for req in cls.scored_requests}

    def test_real_sample_case_01_complete_chain_comparison_and_creative_catalog_trace(self) -> None:
        req = self.sample_by_id["case_01"]
        graph = build_evidence_graph(req, self.repository, self.briefs, include_peer=True)
        catalog = build_creative_catalog(graph, self.config.paths.dataset_dir)
        plan = build_campaign_plan(graph, creative_catalog=catalog, include_peer_benchmarks=True)

        # Exact budget reconciliation ($55 + $110 = $165 allocated, $15 unallocated = $180)
        self.assertEqual(plan.total_allocated_usd, Decimal("165"))
        self.assertEqual(plan.unallocated_budget_usd, Decimal("15"))
        self.assertEqual(plan.total_allocated_usd + plan.unallocated_budget_usd, req.budget_usd)

        # Completed HRO 2.3 comparison (ab-test_01) serialized accurately; no fabricated proposed test
        self.assertEqual(len(plan.comparisons), 1)
        self.assertEqual(plan.comparisons[0].status, "analyzed")
        self.assertEqual(plan.comparisons[0].comparison_id, "ab-test_01")
        self.assertEqual(plan.comparisons[0].arms, ("arm_01", "arm_02"))
        self.assertEqual(plan.creative_recommendations, ())
        self.assertEqual(plan.creative_recommendations_status, "deferred_to_hro_4_2")
        self.assertEqual(plan.proposed_experiments_status, "deferred_to_hro_4_3")
        self.assertIs(plan.creative_catalog, catalog)

        # Pending Seattle text (ad_12 in scope_29) surfaced in decision_metrics & pending_alternatives
        row = render_campaign_plan(plan)
        dm_by_pair = {
            (item["scope"]["scope_id"], item["ad_variant_id"]): item
            for item in row["decision_metrics_json"]  # type: ignore[index]
        }
        self.assertIn(("scope_29", "ad_12"), dm_by_pair)
        self.assertEqual(dm_by_pair[("scope_29", "ad_12")]["secondary"]["status"], "pending")
        self.assertIsNone(dm_by_pair[("scope_29", "ad_12")]["secondary"]["value"])
        self.assertIsNone(dm_by_pair[("scope_29", "ad_12")]["secondary"]["meets_limit"])
        self.assertTrue(
            any(
                p.scope_id == "scope_29" and p.ad_variant_id == "ad_12"
                for p in plan.rationale_inputs.pending_alternatives
            )
        )

        # Every evidence_ref resolves in graph.references and has non-peer provenance
        graph_ref_identities = {r.identity for r in graph.references if r.provenance != "peer"}
        for eref in plan.evidence_refs:
            self.assertIn(eref.evidence_reference.identity, graph_ref_identities)
            self.assertNotEqual(eref.provenance, "peer")

        # Repeated-run determinism
        plan2 = build_campaign_plan(graph, creative_catalog=catalog, include_peer_benchmarks=True)
        self.assertEqual(plan.to_trace_json(), plan2.to_trace_json())
        self.assertEqual(render_campaign_plan_csv_fields(plan), render_campaign_plan_csv_fields(plan2))

    def test_all_37_worked_samples_plan_integrity_and_determinism(self) -> None:
        self.assertEqual(len(self.sample_requests), 37)
        for req in self.sample_requests:
            with self.subTest(case_id=req.case_id):
                graph = build_evidence_graph(req, self.repository, self.briefs, include_peer=True)
                plan = build_campaign_plan(graph, include_peer_benchmarks=True)
                self._assert_plan_contract(graph, plan)
                # Determinism
                self.assertEqual(
                    render_campaign_plan_csv_fields(plan),
                    render_campaign_plan_csv_fields(build_campaign_plan(graph, include_peer_benchmarks=True)),
                )

    def test_all_500_scored_requests_plan_integrity_and_special_cases(self) -> None:
        self.assertEqual(len(self.scored_requests), 500)
        projected_cases = 0
        analyzed_cmp_cases = 0
        zero_alloc_cases = 0

        for req in self.scored_requests:
            graph = build_evidence_graph(req, self.repository, self.briefs, include_peer=True)
            plan = build_campaign_plan(graph, include_peer_benchmarks=True)
            self._assert_plan_contract(graph, plan)
            if any(dm.primary.status == "projected" for dm in plan.decision_metrics):
                projected_cases += 1
            if any(c.status == "analyzed" for c in plan.comparisons):
                analyzed_cmp_cases += 1
            if plan.allocation_mode == "zero_allocation":
                zero_alloc_cases += 1

        self.assertEqual(zero_alloc_cases, 2)
        self.assertGreaterEqual(projected_cases, 19)
        self.assertGreater(analyzed_cmp_cases, 0)

        # Spot-check key scored cases: case_54 (projected), case_82 (shared cap), case_293 & case_442 (fixed bundle), case_470 (zero)
        p54 = build_campaign_plan(build_evidence_graph(self.scored_by_id["case_54"], self.repository, self.briefs, include_peer=True))
        self.assertTrue(any(dm.primary.status == "projected" and dm.observed_primary is not None for dm in p54.decision_metrics))

        p82 = build_campaign_plan(build_evidence_graph(self.scored_by_id["case_82"], self.repository, self.briefs, include_peer=True))
        self.assertEqual(p82.total_allocated_usd, Decimal("110"))
        self.assertEqual(p82.unallocated_budget_usd, Decimal("15"))

        p293 = build_campaign_plan(build_evidence_graph(self.scored_by_id["case_293"], self.repository, self.briefs, include_peer=True))
        self.assertEqual(p293.allocation_mode, "fixed_bundle_exact")
        self.assertEqual(p293.unallocated_budget_usd, Decimal("0"))

        p442 = build_campaign_plan(build_evidence_graph(self.scored_by_id["case_442"], self.repository, self.briefs, include_peer=True))
        self.assertEqual(p442.allocation_mode, "fixed_bundle_exact")
        self.assertEqual(p442.unallocated_budget_usd, Decimal("20"))

        p470 = build_campaign_plan(build_evidence_graph(self.scored_by_id["case_470"], self.repository, self.briefs, include_peer=True))
        self.assertEqual(p470.allocation_mode, "zero_allocation")
        self.assertEqual(p470.allocations, ())
        self.assertEqual(p470.unallocated_budget_usd, Decimal("135"))

        # case_642: funded ad_191 / scope_1462 has pending secondary value (null), meets_limit=True via worst-case bound, and truthful rationale
        p642 = build_campaign_plan(build_evidence_graph(self.scored_by_id["case_642"], self.repository, self.briefs, include_peer=True))
        self.assertEqual(
            [(a.scope_id, a.ad_variant_id, a.allocation_usd) for a in p642.allocations],
            [("scope_1462", "ad_191", Decimal("140"))],
        )
        dm642 = next(m for m in p642.decision_metrics if m.scope_id == "scope_1462" and m.ad_variant_id == "ad_191")
        self.assertEqual(dm642.secondary.status, "pending")
        self.assertIsNone(dm642.secondary.value)
        self.assertIs(dm642.secondary.meets_limit, True)
        row642 = render_campaign_plan(p642)
        sec642_out = next(
            m["secondary"]
            for m in row642["decision_metrics_json"]  # type: ignore[index]
            if m["scope"]["scope_id"] == "scope_1462" and m["ad_variant_id"] == "ad_191"
        )
        self.assertEqual(sec642_out["status"], "pending")
        self.assertIsNone(sec642_out["value"])
        self.assertIs(sec642_out["meets_limit"], True)
        self.assertIn("pass via worst-case bound", p642.rationale)

    def _assert_plan_contract(self, graph, plan: CampaignPlan) -> None:
        self.assertEqual(plan.case_id, graph.request.case_id)
        self.assertEqual(plan.total_allocated_usd + plan.unallocated_budget_usd, graph.request.budget_usd)
        self.assertEqual(plan.creative_recommendations, ())
        self.assertEqual(plan.creative_recommendations_status, "deferred_to_hro_4_2")
        self.assertEqual(plan.proposed_experiments_status, "deferred_to_hro_4_3")

        # Verify output row and CSV fields parse cleanly and match exact 8-column contract
        row = render_campaign_plan(plan)
        self.assertEqual(tuple(row.keys()), EXPECTED_OUTPUT_COLUMNS)
        csv_fields = render_campaign_plan_csv_fields(plan)
        self.assertEqual(tuple(csv_fields.keys()), EXPECTED_OUTPUT_COLUMNS)
        for col in (
            "allocations_json",
            "decision_metrics_json",
            "creative_recommendations_json",
            "comparisons_json",
            "evidence_refs_json",
        ):
            parsed = json.loads(csv_fields[col])
            self.assertIsInstance(parsed, list)
            self.assertEqual(parsed, row[col])

        # Every evidence reference resolves to a non-peer record in graph.references
        non_peer_identities = {r.identity for r in graph.references if r.provenance != "peer"}
        self.assertGreater(len(plan.evidence_refs), 0)
        for eref in plan.evidence_refs:
            self.assertIn(eref.evidence_reference.identity, non_peer_identities)
            self.assertNotEqual(eref.provenance, "peer")

        # Peer isolation
        for pb in plan.peer_benchmarks:
            self.assertEqual(pb.provenance, "peer")
            self.assertFalse(pb.can_drive_funding_decision)


if __name__ == "__main__":
    unittest.main()
