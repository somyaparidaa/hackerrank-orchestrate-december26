"""Adversarial, mechanical-repair, idempotence, property, and real-data tests for HRO 3.5."""

from __future__ import annotations

import random
import sys
import unittest
from dataclasses import replace
from datetime import date
from decimal import Decimal
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from hro.briefs import load_campaign_briefs  # noqa: E402
from hro.config import create_config  # noqa: E402
from hro.evidence import ScopeEvidence, build_evidence_graph  # noqa: E402
from hro.io import load_marketing_requests  # noqa: E402
from hro.planner import (  # noqa: E402
    PendingAlternativeSummary,
    PlanAllocationEntry,
    PlanComparisonEntry,
    PlanCreativeRecommendation,
    PlanEvidenceRefEntry,
    PlanMetricValue,
    PlanSecondaryMetricValue,
    build_campaign_plan,
    validate_and_render_campaign_plan,
    validate_and_render_campaign_plan_csv_fields,
)
from hro.provenance import EvidenceReference  # noqa: E402
from hro.repository import EvidenceRepository  # noqa: E402
from hro.validate import (  # noqa: E402
    PlanValidationError,
    validate_campaign_plan,
)
from test_candidates import _build_graph, _make_de  # noqa: E402
from test_metrics import _make_request, _make_scope  # noqa: E402
from test_scoring import _make_limit  # noqa: E402


class CampaignPlanValidationAdversarialTests(unittest.TestCase):
    """Negative tests for every semantic invariant plus safe mechanical-repair & idempotence tests."""

    def test_allocation_integrity_violations_fail_closed_and_block_rendering(self) -> None:
        as_of = date(2026, 12, 16)
        req = _make_request(
            case_id="val_alloc",
            as_of=as_of,
            budget_usd=Decimal("120"),
            secondary_operator="<=",
            secondary_limit_pct=Decimal("10"),
        )
        sc1 = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req.case_id, max_spend_usd=Decimal("80")),
            deliveries=(
                _make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="d1", spend_usd=Decimal("50"), outcome_count=10),
                _make_de(scope_id="sc_1", ad_id="ad_2", delivery_id="d2", spend_usd=Decimal("50"), outcome_count=8),
                _make_de(scope_id="sc_1", ad_id="ad_fail", delivery_id="d_fail", secondary_num=25, secondary_den=100),
            ),
            ad_limits=(
                _make_limit(limit_id="l1", scope_id="sc_1", ad_id="ad_1", max_spend_usd=Decimal("60")),
            ),
        )
        sc_peer = ScopeEvidence(
            scope=_make_scope(scope_id="sc_peer", case_id=None, provenance="peer", max_spend_usd=Decimal("100")),
            deliveries=(_make_de(scope_id="sc_peer", ad_id="ad_peer", delivery_id="d_peer", provenance="peer"),),
            ad_limits=(),
        )
        graph = _build_graph(req, client_scopes=(sc1,), peer_scopes=(sc_peer,))
        valid_plan = build_campaign_plan(graph, include_peer_benchmarks=True)

        # Baseline valid plan passes with zero repairs and is idempotent
        res_ok = validate_campaign_plan(valid_plan, graph, raise_on_error=True)
        self.assertTrue(res_ok.is_valid)
        self.assertEqual(res_ok.repairs, ())
        self.assertEqual(res_ok.validated_plan.to_trace_json(), valid_plan.to_trace_json())  # type: ignore[union-attr]

        # 1. Cross-case plan identity mismatch
        cross_case = replace(valid_plan, case_id="other_case")
        res_cc = validate_campaign_plan(cross_case, graph)
        self.assertFalse(res_cc.is_valid)
        self.assertIn("case_id_mismatch", {d.code for d in res_cc.errors})

        # 2. Peer allocation injected directly into CampaignPlan
        peer_alloc = replace(valid_plan.allocations[0], scope_id="sc_peer", ad_variant_id="ad_peer")
        peer_dm = replace(valid_plan.decision_metrics[0], scope_id="sc_peer", ad_variant_id="ad_peer", funded=True)
        bad_peer_plan = replace(
            valid_plan,
            allocations=(peer_alloc,),
            decision_metrics=(peer_dm, *valid_plan.decision_metrics[1:]),
            total_allocated_usd=peer_alloc.allocation_usd,
            unallocated_budget_usd=req.budget_usd - peer_alloc.allocation_usd,
        )
        res_peer = validate_campaign_plan(bad_peer_plan, graph)
        self.assertFalse(res_peer.is_valid)
        self.assertIn("peer_allocation", {d.code for d in res_peer.errors})

        # 3. Unknown placement allocation
        unk_alloc = replace(valid_plan.allocations[0], scope_id="sc_unknown")
        unk_dm = replace(valid_plan.decision_metrics[0], scope_id="sc_unknown", funded=True)
        bad_unk_plan = replace(
            valid_plan,
            allocations=(unk_alloc,),
            decision_metrics=(unk_dm, *valid_plan.decision_metrics[1:]),
            total_allocated_usd=unk_alloc.allocation_usd,
            unallocated_budget_usd=req.budget_usd - unk_alloc.allocation_usd,
        )
        res_unk = validate_campaign_plan(bad_unk_plan, graph)
        self.assertFalse(res_unk.is_valid)
        self.assertIn("unknown_client_placement", {d.code for d in res_unk.errors})

        # 4. Non-fundable candidate (ad_fail failed secondary limit) funded
        fail_alloc = replace(valid_plan.allocations[0], ad_variant_id="ad_fail", allocation_usd=Decimal("40"))
        bad_nf_plan = replace(
            valid_plan,
            allocations=(fail_alloc,),
            total_allocated_usd=Decimal("40"),
            unallocated_budget_usd=Decimal("80"),
        )
        res_nf = validate_campaign_plan(bad_nf_plan, graph)
        self.assertFalse(res_nf.is_valid)
        self.assertIn("allocation_non_fundable", {d.code for d in res_nf.errors})
        # Pre-output rendering boundary MUST fail closed with PlanValidationError
        with self.assertRaises(PlanValidationError):
            validate_and_render_campaign_plan_csv_fields(bad_nf_plan, graph)

        # 5. Per-ad limit violation ($70 > $60 ad_limit_max_spend_usd) & cumulative scope cap violation ($60+$50=$110 > $80)
        ad_over = replace(valid_plan.allocations[0], allocation_usd=Decimal("70"))
        bad_ad_cap = replace(
            valid_plan,
            allocations=(ad_over,),
            total_allocated_usd=Decimal("70"),
            unallocated_budget_usd=Decimal("50"),
        )
        res_ad_cap = validate_campaign_plan(bad_ad_cap, graph)
        self.assertFalse(res_ad_cap.is_valid)
        self.assertIn("ad_limit_exceeded", {d.code for d in res_ad_cap.errors})

        scope_over_a1 = replace(valid_plan.allocations[0], allocation_usd=Decimal("60"))
        scope_over_a2 = replace(valid_plan.allocations[1], allocation_usd=Decimal("50"))
        bad_scope_cap = replace(
            valid_plan,
            allocations=(scope_over_a1, scope_over_a2),
            total_allocated_usd=Decimal("110"),
            unallocated_budget_usd=Decimal("10"),
        )
        res_sc_cap = validate_campaign_plan(bad_scope_cap, graph)
        self.assertFalse(res_sc_cap.is_valid)
        self.assertIn("scope_cap_exceeded", {d.code for d in res_sc_cap.errors})

    def test_indivisible_block_shared_cap_provenance_cutoff_and_metric_violations(self) -> None:
        as_of = date(2026, 12, 16)

        # 1. Indivisible block violation (partial $40 vs required $60 block)
        req_blk = _make_request(
            case_id="val_blk",
            as_of=as_of,
            objective="max_confirmed_outcomes",
            budget_usd=Decimal("100"),
            question="Book at most one complete block at its signed amount. No partial blocks.",
        )
        sc_blk = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_blk.case_id, max_spend_usd=Decimal("100")),
            deliveries=(_make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="db1", outcome_count=15),),
            ad_limits=(_make_limit(limit_id="lb1", scope_id="sc_1", ad_id="ad_1", max_spend_usd=Decimal("60"), reason="Signed indivisible booking of $60 total."),),
        )
        g_blk = _build_graph(req_blk, client_scopes=(sc_blk,))
        p_blk = build_campaign_plan(g_blk)
        partial_blk = replace(
            p_blk,
            allocations=(replace(p_blk.allocations[0], allocation_usd=Decimal("40")),),
            total_allocated_usd=Decimal("40"),
            unallocated_budget_usd=Decimal("60"),
        )
        res_blk = validate_campaign_plan(partial_blk, g_blk)
        self.assertFalse(res_blk.is_valid)
        self.assertIn("indivisible_block_violated", {d.code for d in res_blk.errors})

        # 2. Shared-cap violation ($72 + $45 = $117 > $110)
        req_sh = _make_request(
            case_id="val_sh",
            as_of=as_of,
            budget_usd=Decimal("125"),
            question="The shared cap covers ad_1 and ad_2 together. The shared cap published and effective on 2026-12-10 is $110.",
        )
        sc_s1 = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_sh.case_id, max_spend_usd=Decimal("125")),
            deliveries=(_make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="ds1", spend_usd=Decimal("100"), outcome_count=20),),
            ad_limits=(_make_limit(limit_id="ls1", scope_id="sc_1", ad_id="ad_1", max_spend_usd=Decimal("72")),),
        )
        sc_s2 = ScopeEvidence(
            scope=_make_scope(scope_id="sc_2", case_id=req_sh.case_id, max_spend_usd=Decimal("125")),
            deliveries=(_make_de(scope_id="sc_2", ad_id="ad_2", delivery_id="ds2", spend_usd=Decimal("100"), outcome_count=12),),
            ad_limits=(_make_limit(limit_id="ls2", scope_id="sc_2", ad_id="ad_2", max_spend_usd=Decimal("53")),),
        )
        g_sh = _build_graph(req_sh, client_scopes=(sc_s1, sc_s2))
        p_sh = build_campaign_plan(g_sh)
        over_sh = replace(
            p_sh,
            allocations=(
                p_sh.allocations[0],
                replace(p_sh.allocations[1], allocation_usd=Decimal("45")),
            ),
            total_allocated_usd=Decimal("117"),
            unallocated_budget_usd=Decimal("8"),
        )
        res_sh = validate_campaign_plan(over_sh, g_sh)
        self.assertFalse(res_sh.is_valid)
        self.assertIn("shared_cap_exceeded", {d.code for d in res_sh.errors})

        # 3. Fabricated evidence reference & fabricated source_id & incomplete evidence chain
        fake_ref = EvidenceReference(
            source_id="outcome-report_fake",
            source_type="outcome_report",
            provenance="client",
            parent_ids=(("delivery", "d_fake"),),
            published_on_raw="2026-12-10",
            effective_on_raw=None,
            description="Fabricated report",
        )
        bad_ref_plan = replace(
            p_blk,
            evidence_refs=(
                *p_blk.evidence_refs,
                PlanEvidenceRefEntry("outcome-report_fake", "outcome_report", "client", "Fake", fake_ref),
            ),
        )
        res_fake_ref = validate_campaign_plan(bad_ref_plan, g_blk)
        self.assertFalse(res_fake_ref.is_valid)
        self.assertIn("dangling_evidence_ref", {d.code for d in res_fake_ref.errors})

        bad_sid_plan = replace(
            p_blk,
            allocations=(replace(p_blk.allocations[0], source_ids=("fabricated_id_000", *p_blk.allocations[0].source_ids)),),
        )
        res_fake_sid = validate_campaign_plan(bad_sid_plan, g_blk)
        self.assertFalse(res_fake_sid.is_valid)
        self.assertIn("fabricated_source_id", {d.code for d in res_fake_sid.errors})

        # Missing required citation from consolidated evidence_refs
        dropped_refs_plan = replace(p_blk, evidence_refs=p_blk.evidence_refs[:1])
        res_drop = validate_campaign_plan(dropped_refs_plan, g_blk)
        self.assertFalse(res_drop.is_valid)
        self.assertIn("incomplete_evidence_chain", {d.code for d in res_drop.errors})

        # 4. Unpermitted projection & pending secondary invalid pass claim
        unperm_proj = replace(
            p_blk.decision_metrics[0],
            primary=PlanMetricValue(name="max_confirmed_outcomes", value=Decimal("15"), unit="count", status="projected", is_projected=True),
            observed_primary=p_blk.decision_metrics[0].primary,
        )
        res_unperm = validate_campaign_plan(replace(p_blk, decision_metrics=(unperm_proj,)), g_blk)
        self.assertFalse(res_unperm.is_valid)
        self.assertIn("unpermitted_projection", {d.code for d in res_unperm.errors})

        # Pending secondary with fabricated meets_limit=True (without worst-case bound)
        req_pend = _make_request(case_id="val_pend", as_of=as_of, budget_usd=Decimal("100"))
        sc_pend = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_pend.case_id, max_spend_usd=Decimal("100")),
            deliveries=(_make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="dp1", secondary_num=None, secondary_den=100, secondary_settles=date(2026, 12, 20)),),
            ad_limits=(),
        )
        g_pend = _build_graph(req_pend, client_scopes=(sc_pend,))
        p_pend = build_campaign_plan(g_pend)
        bad_pend_dm = replace(
            p_pend.decision_metrics[0],
            secondary=replace(p_pend.decision_metrics[0].secondary, meets_limit=True),
        )
        res_bad_pend = validate_campaign_plan(replace(p_pend, decision_metrics=(bad_pend_dm,)), g_pend)
        self.assertFalse(res_bad_pend.is_valid)
        self.assertIn("secondary_limit_verdict_mismatch", {d.code for d in res_bad_pend.errors})

    def test_comparisons_creative_deferred_status_rationale_and_mechanical_repairs(self) -> None:
        as_of = date(2026, 12, 16)
        req = _make_request(case_id="val_rep", as_of=as_of, budget_usd=Decimal("100"))
        sc1 = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req.case_id, max_spend_usd=Decimal("100")),
            deliveries=(
                _make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="dr1", spend_usd=Decimal("40"), outcome_count=10),
                _make_de(scope_id="sc_1", ad_id="ad_2", delivery_id="dr2", spend_usd=Decimal("40"), outcome_count=5, secondary_num=None, secondary_den=100, secondary_settles=date(2026, 12, 20)),
            ),
            ad_limits=(),
        )
        graph = _build_graph(req, client_scopes=(sc1,))
        plan = build_campaign_plan(graph)
        req_ref = next(r for r in graph.references if r.source_type == "marketing_request")

        # 1. Dishonest deferred status (claiming "supplied" when creative_recommendations is empty)
        dishonest_cr = replace(plan, creative_recommendations_status="supplied")
        res_dcr = validate_campaign_plan(dishonest_cr, graph)
        self.assertFalse(res_dcr.is_valid)
        self.assertIn("dishonest_deferred_status", {d.code for d in res_dcr.errors})

        # 2. Creative recommendation claiming "comparison_supported" with zero comparison evidence
        unsupported_rec = PlanCreativeRecommendation(
            ad_variant_id="ad_1",
            element="CTA",
            proposed_change="Claim A/B proof.",
            evidence_status="comparison_supported",
            source_ids=(req_ref.source_id,),
            source_references=(req_ref,),
        )
        bad_cr_plan = replace(
            plan,
            creative_recommendations=(unsupported_rec,),
            creative_recommendations_status="supplied",
            rationale_inputs=replace(plan.rationale_inputs, creative_recommendations_status="supplied"),
        )
        res_ucr = validate_campaign_plan(bad_cr_plan, graph)
        self.assertFalse(res_ucr.is_valid)
        self.assertIn("unsupported_comparison_claim", {d.code for d in res_ucr.errors})

        # 3. Proposed comparison with wrong available_for_test_usd or completed finding
        bad_prop = PlanComparisonEntry(
            status="proposed",
            comparison_id=None,
            arms=("a", "b"),
            varied=("copy",),
            held_fixed=("audience",),
            finding="Pretending test already ran",
            decision_rule="Switch if CPA drops.",
            estimated_cost_usd=Decimal("20"),
            available_for_test_usd=Decimal("50"),  # plan has $0 unallocated!
            fits_budget=True,
            source_ids=(req_ref.source_id,),
            source_references=(req_ref,),
        )
        bad_prop_plan = replace(
            plan,
            comparisons=(bad_prop,),
            proposed_experiments_status="supplied",
            rationale_inputs=replace(plan.rationale_inputs, proposed_experiments_status="supplied"),
        )
        res_prop = validate_campaign_plan(bad_prop_plan, graph)
        self.assertFalse(res_prop.is_valid)
        codes = {d.code for d in res_prop.errors}
        self.assertIn("proposed_has_finding", codes)
        self.assertIn("test_budget_mismatch", codes)

        # 4. Contradictory rationale (claims full budget held unallocated on a funded plan)
        bad_rat = replace(plan, rationale="Hold the full $100 budget unallocated.")
        res_rat = validate_campaign_plan(bad_rat, graph)
        self.assertFalse(res_rat.is_valid)
        self.assertIn("rationale_contradicts_funded_allocations", {d.code for d in res_rat.errors})

        # 5. Safe mechanical repairs ONLY: reversed decision_metrics + reversed evidence_refs + duplicate verified refs
        scrambled_plan = replace(
            plan,
            allocations=(
                replace(
                    plan.allocations[0],
                    source_references=plan.allocations[0].source_references + plan.allocations[0].source_references[:1],
                ),
            ),
            decision_metrics=tuple(reversed(plan.decision_metrics)),
            evidence_refs=tuple(reversed(plan.evidence_refs)),
        )
        res_rep, rendered_csv = validate_and_render_campaign_plan_csv_fields(
            scrambled_plan, graph, allow_mechanical_repairs=True
        )
        self.assertTrue(res_rep.is_valid)
        self.assertTrue(res_rep.repaired)
        repair_codes = {r.code for r in res_rep.repairs}
        self.assertIn("deduplicate_source_refs", repair_codes)
        self.assertIn("canonical_metric_order", repair_codes)
        self.assertIn("canonical_evidence_ref_order", repair_codes)
        # Mechanical repair MUST restore exact canonical output without changing any semantic value!
        assert res_rep.validated_plan is not None
        self.assertEqual(rendered_csv, plan.render_output_csv_fields())
        self.assertEqual(res_rep.validated_plan.to_trace_json(), plan.to_trace_json())
        # Idempotence: second validation pass makes ZERO repairs!
        res_second = validate_campaign_plan(res_rep.validated_plan, graph, allow_mechanical_repairs=True)
        self.assertTrue(res_second.is_valid)
        self.assertEqual(res_second.repairs, ())

    def test_property_based_allocation_validation_invariants(self) -> None:
        rng = random.Random(202635)
        as_of = date(2026, 12, 16)

        for trial in range(20):
            budget = Decimal(rng.choice([40, 80, 120, 180]))
            sc_cap = Decimal(rng.randint(30, 100))
            dels = tuple(
                _make_de(
                    scope_id="sc_0",
                    ad_id=f"ad_{idx}",
                    delivery_id=f"del_{trial}_{idx}",
                    spend_usd=Decimal(rng.randint(30, 90)),
                    outcome_count=rng.randint(5, 25),
                    secondary_num=rng.randint(0, 4),
                    secondary_den=100,
                )
                for idx in range(rng.randint(1, 3))
            )
            req = _make_request(case_id=f"val_prop_{trial}", as_of=as_of, budget_usd=budget)
            graph = _build_graph(
                req,
                client_scopes=(ScopeEvidence(scope=_make_scope(scope_id="sc_0", case_id=req.case_id, max_spend_usd=sc_cap), deliveries=dels, ad_limits=()),),
            )
            plan = build_campaign_plan(graph)
            res = validate_campaign_plan(plan, graph, raise_on_error=True)
            self.assertTrue(res.is_valid)
            self.assertEqual(res.repairs, ())
            # Perturbing first allocation upward beyond min(sc_cap, budget) MUST fail validation
            if plan.allocations and budget > sc_cap:
                over_amt = sc_cap + Decimal("1")
                perturbed = replace(
                    plan,
                    allocations=(replace(plan.allocations[0], allocation_usd=over_amt),),
                    total_allocated_usd=over_amt,
                    unallocated_budget_usd=budget - over_amt,
                )
                res_bad = validate_campaign_plan(perturbed, graph)
                self.assertFalse(res_bad.is_valid)


class RealDataPlanValidationTests(unittest.TestCase):
    """Real-data validation across edge cases, all 37 worked samples, and all 500 scored requests."""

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

    def test_real_edge_cases_and_targeted_tampering_probes(self) -> None:
        # 1. case_642 (worst-case pending bound), case_82 (shared cap), case_293 & case_442 (fixed bundles),
        #    case_54 (projected forecast), case_470 (zero allocation) all pass with zero repairs!
        for cid in ("case_642", "case_82", "case_293", "case_442", "case_54", "case_470"):
            graph = build_evidence_graph(self.scored_by_id[cid], self.repository, self.briefs, include_peer=True)
            plan = build_campaign_plan(graph, include_peer_benchmarks=True)
            res, row = validate_and_render_campaign_plan(plan, graph)
            self.assertTrue(res.is_valid, msg=f"{cid}: {res.errors}")
            self.assertEqual(res.repairs, ())
            self.assertEqual(row["case_id"], cid)

        # 2. Tamper case_442 fixed bundle to violate 12% per-market cap ($60/$60 instead of $42/$58) -> MUST reject!
        g442 = build_evidence_graph(self.scored_by_id["case_442"], self.repository, self.briefs, include_peer=True)
        p442 = build_campaign_plan(g442, include_peer_benchmarks=True)
        bad_442 = replace(
            p442,
            allocations=(
                replace(p442.allocations[0], allocation_usd=Decimal("60")),
                replace(p442.allocations[1], allocation_usd=Decimal("60")),
            ),
            total_allocated_usd=Decimal("120"),
            unallocated_budget_usd=Decimal("0"),
        )
        res_442 = validate_campaign_plan(bad_442, g442)
        self.assertFalse(res_442.is_valid)
        self.assertIn("fixed_bundle_violated", {d.code for d in res_442.errors})

        # 3. Tamper case_54 projected metric to disguise projected value (11) as status="confirmed" -> MUST reject!
        g54 = build_evidence_graph(self.scored_by_id["case_54"], self.repository, self.briefs, include_peer=True)
        p54 = build_campaign_plan(g54, include_peer_benchmarks=True)
        disguised_dm = replace(
            p54.decision_metrics[0],
            primary=PlanMetricValue(name="max_confirmed_outcomes", value=Decimal("11"), unit="count", status="confirmed", is_projected=False),
            observed_primary=None,
        )
        res_54 = validate_campaign_plan(
            replace(p54, decision_metrics=(disguised_dm, *p54.decision_metrics[1:])), g54
        )
        self.assertFalse(res_54.is_valid)
        self.assertIn("projected_disguised_as_observed", {d.code for d in res_54.errors})

        # 4. Tamper case_82 shared cap ($72 + $45 = $117 > $110) -> MUST reject!
        g82 = build_evidence_graph(self.scored_by_id["case_82"], self.repository, self.briefs, include_peer=True)
        p82 = build_campaign_plan(g82, include_peer_benchmarks=True)
        bad_82 = replace(
            p82,
            allocations=(
                p82.allocations[0],
                replace(p82.allocations[1], allocation_usd=Decimal("45")),
            ),
            total_allocated_usd=Decimal("117"),
            unallocated_budget_usd=Decimal("8"),
        )
        res_82 = validate_campaign_plan(bad_82, g82)
        self.assertFalse(res_82.is_valid)
        self.assertIn("shared_cap_exceeded", {d.code for d in res_82.errors})

    def test_remediation_metric_fields_claim_evidence_support_and_mode_independent_max_blocks(self) -> None:
        # 1. Finding 1: Separate regression tests for tampered spend_usd and qualifying_outcomes on real case_01
        g01 = build_evidence_graph(self.sample_by_id["case_01"], self.repository, self.briefs, include_peer=True)
        p01 = build_campaign_plan(g01, include_peer_benchmarks=True)

        bad_spend_dm = replace(p01.decision_metrics[0], spend_usd=Decimal("99999"))
        res_spend = validate_campaign_plan(
            replace(p01, decision_metrics=(bad_spend_dm, *p01.decision_metrics[1:])), g01
        )
        self.assertFalse(res_spend.is_valid)
        self.assertIn("decision_metric_spend_mismatch", {d.code for d in res_spend.errors})

        bad_out_dm = replace(p01.decision_metrics[0], qualifying_outcomes=9999)
        res_out = validate_campaign_plan(
            replace(p01, decision_metrics=(bad_out_dm, *p01.decision_metrics[1:])), g01
        )
        self.assertFalse(res_out.is_valid)
        self.assertIn("decision_metric_outcomes_mismatch", {d.code for d in res_out.errors})

        # 2. Finding 2a: case_01 funded allocation & decision metric with ONLY campaign brief ref -> rejected!
        brief_ref = next(r for r in g01.references if r.source_type == "campaign_brief")
        weak_alloc = replace(p01.allocations[0], source_references=(brief_ref,), source_ids=(brief_ref.source_id,))
        res_weak_alloc = validate_campaign_plan(
            replace(p01, allocations=(weak_alloc, *p01.allocations[1:])), g01
        )
        self.assertFalse(res_weak_alloc.is_valid)
        self.assertIn("allocation_missing_candidate_evidence", {d.code for d in res_weak_alloc.errors})

        weak_dm = replace(p01.decision_metrics[0], source_references=(brief_ref,), source_ids=(brief_ref.source_id,))
        res_weak_dm = validate_campaign_plan(
            replace(p01, decision_metrics=(weak_dm, *p01.decision_metrics[1:])), g01
        )
        self.assertFalse(res_weak_dm.is_valid)
        self.assertIn("metric_missing_candidate_evidence", {d.code for d in res_weak_dm.errors})

        # 3. Finding 2b: case_01 analyzed comparison with ONLY campaign brief ref -> rejected!
        weak_cmp = replace(p01.comparisons[0], source_references=(brief_ref,), source_ids=(brief_ref.source_id,))
        res_weak_cmp = validate_campaign_plan(replace(p01, comparisons=(weak_cmp,)), g01)
        self.assertFalse(res_weak_cmp.is_valid)
        cmp_codes = {d.code for d in res_weak_cmp.errors}
        self.assertIn("comparison_missing_authoritative_evidence", cmp_codes)
        self.assertIn("comparison_missing_ab_assignment_ref", cmp_codes)

        # 4. Finding 2c: case_52 creative recommendation claiming comparison_supported on invalid_design case_52
        #    (both with only marketing_request ref AND even if citing invalid_design ab-test_52 directly!) -> rejected!
        g52 = build_evidence_graph(self.scored_by_id["case_52"], self.repository, self.briefs, include_peer=True)
        p52 = build_campaign_plan(g52, include_peer_benchmarks=True)
        self.assertTrue(validate_campaign_plan(p52, g52).is_valid)

        req52_ref = next(r for r in g52.references if r.source_type == "marketing_request")
        ab52_ref = next(r for r in g52.references if r.source_type == "ab_test_assignment" and r.source_id == "ab-test_52")
        for ref_used in (req52_ref, ab52_ref):
            bad_rec = PlanCreativeRecommendation(
                ad_variant_id="ad_71",
                element="headline",
                proposed_change="Claim isolated lift from invalid_design test.",
                evidence_status="comparison_supported",
                source_ids=(ref_used.source_id,),
                source_references=(ref_used,),
            )
            p52_bad = replace(
                p52,
                creative_recommendations=(bad_rec,),
                creative_recommendations_status="supplied",
                rationale_inputs=replace(p52.rationale_inputs, creative_recommendations_status="supplied"),
            )
            res_52_bad = validate_campaign_plan(p52_bad, g52)
            self.assertFalse(res_52_bad.is_valid)
            self.assertIn("unsupported_comparison_claim", {d.code for d in res_52_bad.errors})

        # Meanwhile, a genuinely supported creative rec citing case_01's valid ab-test_01 passes cleanly!
        ab01_ref = next(r for r in g01.references if r.source_type == "ab_test_assignment" and r.source_id == "ab-test_01")
        good_rec = PlanCreativeRecommendation(
            ad_variant_id="ad_12",
            element="format",
            proposed_change="Keep Boston text-only format from completed ab-test_01.",
            evidence_status="comparison_supported",
            source_ids=(ab01_ref.source_id,),
            source_references=(ab01_ref,),
        )
        p01_with_rec = build_campaign_plan(g01, creative_recommendations=(good_rec,), include_peer_benchmarks=True)
        self.assertTrue(validate_campaign_plan(p01_with_rec, g01).is_valid)

        # 5. Finding 3: max_blocks_to_book=1 enforced even when allocation_mode is tampered to 'continuous_ranked'
        as_of = date(2026, 12, 16)
        req_mb = _make_request(
            case_id="rem_max_blocks_mode",
            as_of=as_of,
            objective="max_confirmed_outcomes",
            budget_usd=Decimal("200"),
            question="Book at most one complete block at its signed amount. No partial blocks.",
        )
        sc_mb = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_mb.case_id, max_spend_usd=Decimal("200")),
            deliveries=(
                _make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="d1", outcome_count=20),
                _make_de(scope_id="sc_1", ad_id="ad_2", delivery_id="d2", outcome_count=15),
            ),
            ad_limits=(
                _make_limit(limit_id="l1", scope_id="sc_1", ad_id="ad_1", max_spend_usd=Decimal("80"), reason="Signed indivisible booking of $80 total."),
                _make_limit(limit_id="l2", scope_id="sc_1", ad_id="ad_2", max_spend_usd=Decimal("80"), reason="Signed indivisible booking of $80 total."),
            ),
        )
        g_mb = _build_graph(req_mb, client_scopes=(sc_mb,))
        p_mb = build_campaign_plan(g_mb)
        self.assertTrue(validate_campaign_plan(p_mb, g_mb).is_valid)
        dm1, dm2 = p_mb.decision_metrics[0], p_mb.decision_metrics[1]
        a1 = p_mb.allocations[0]
        a2 = replace(a1, ad_variant_id="ad_2", allocation_usd=Decimal("80"), source_references=dm2.source_references, source_ids=dm2.source_ids)
        p_mb_bypass = replace(
            p_mb,
            allocation_mode="continuous_ranked",
            allocations=(a1, a2),
            decision_metrics=(dm1, replace(dm2, funded=True)),
            total_allocated_usd=Decimal("160"),
            unallocated_budget_usd=Decimal("40"),
            rationale_inputs=replace(
                p_mb.rationale_inputs,
                allocation_mode="continuous_ranked",
                total_allocated_usd=Decimal("160"),
                unallocated_budget_usd=Decimal("40"),
            ),
            rationale="Allocate $160 across ad_1 and ad_2; $40 unallocated.",
        )
        res_mb = validate_campaign_plan(p_mb_bypass, g_mb)
        self.assertFalse(res_mb.is_valid)
        self.assertIn("max_blocks_exceeded", {d.code for d in res_mb.errors})

    def test_all_37_worked_samples_validate_idempotently_with_zero_repairs(self) -> None:
        self.assertEqual(len(self.sample_requests), 37)
        for req in self.sample_requests:
            with self.subTest(case_id=req.case_id):
                graph = build_evidence_graph(req, self.repository, self.briefs, include_peer=True)
                plan = build_campaign_plan(graph, include_peer_benchmarks=True)
                res1, csv1 = validate_and_render_campaign_plan_csv_fields(plan, graph)
                self.assertTrue(res1.is_valid, msg=f"{req.case_id}: {res1.errors}")
                self.assertEqual(res1.repairs, ())
                assert res1.validated_plan is not None
                self.assertEqual(res1.validated_plan.to_trace_json(), plan.to_trace_json())
                # Repeated validation determinism
                res2, csv2 = validate_and_render_campaign_plan_csv_fields(res1.validated_plan, graph)
                self.assertEqual(res1.to_trace_json(), res2.to_trace_json())
                self.assertEqual(csv1, csv2)

    def test_all_500_scored_requests_validate_idempotently_with_zero_repairs(self) -> None:
        self.assertEqual(len(self.scored_requests), 500)
        for req in self.scored_requests:
            graph = build_evidence_graph(req, self.repository, self.briefs, include_peer=True)
            plan = build_campaign_plan(graph, include_peer_benchmarks=True)
            res = validate_campaign_plan(plan, graph, raise_on_error=True)
            self.assertTrue(res.is_valid, msg=f"{req.case_id}: {res.errors}")
            self.assertEqual(res.repairs, ())
            assert res.validated_plan is not None
            self.assertEqual(res.validated_plan.to_trace_json(), plan.to_trace_json())


if __name__ == "__main__":
    unittest.main()
