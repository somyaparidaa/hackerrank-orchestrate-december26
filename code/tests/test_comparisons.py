"""Unit and real-data tests for completed A/B comparisons, arm pooling, and peer benchmarks."""

from __future__ import annotations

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
from hro.comparisons import (  # noqa: E402
    ComparisonConflictError,
    ComparisonProvenanceError,
    analyze_case_comparisons,
    assess_peer_benchmarks,
)
from hro.config import create_config  # noqa: E402
from hro.evidence import (  # noqa: E402
    ClientEvidence,
    ComparisonEvidence,
    DeliveryEvidence,
    EvidenceGraph,
    PeerEvidence,
    ScopeEvidence,
    _references_for_graph,
    build_evidence_graph,
)
from hro.io import load_marketing_requests  # noqa: E402
from hro.metrics import (  # noqa: E402
    MetricConflictError,
    MetricProvenanceError,
    calculate_case_metrics,
    pool_delivery_metrics,
)
from hro.models import AbTestAssignment  # noqa: E402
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


def _finalize_graph(raw: EvidenceGraph) -> EvidenceGraph:
    return EvidenceGraph(
        request=raw.request,
        campaign_brief=raw.campaign_brief,
        client=raw.client,
        peer=raw.peer,
        references=_references_for_graph(raw),
    )


def _make_assignment(
    *,
    comparison_id: str = "ab_u1",
    arm_id: str = "arm_01",
    delivery_id: str = "del_1",
    assignment_method: str = "Arm drew a randomized share of eligible shoppers.",
    changed_element: str = "The attachment changed from video to text only.",
    held_fixed: str = "Both arms shared copy, CTA label, offer, audience, placement, delivery dates, and total arm spend.",
    reported_on: date = date(2026, 6, 9),
    provenance: str = "client",
) -> AbTestAssignment:
    return AbTestAssignment(
        comparison_id=comparison_id,
        arm_id=arm_id,
        delivery_id=delivery_id,
        assignment_method=assignment_method,
        changed_element=changed_element,
        held_fixed=held_fixed,
        reported_on=reported_on,
        reported_on_raw=reported_on.isoformat(),
        provenance=provenance,  # type: ignore[arg-type]
    )


class ComparisonUnitTests(unittest.TestCase):
    def test_single_delivery_isolated_vs_confounded_comparisons(self) -> None:
        req = _make_request(as_of=date(2026, 6, 10), secondary_limit_pct=Decimal("10"))
        sc = _make_scope()

        # Isolated single-element test: video vs text only (same copy & CTA)
        ad_vid = _make_ad(ad_id="ad_vid", ad_copy="Order ahead.", cta="Install Now", media_path="media/a/clip.mp4")
        ad_txt = _make_ad(ad_id="ad_txt", ad_copy="Order ahead.", cta="Install Now", media_path="")
        a1 = _make_assignment(arm_id="arm_01", delivery_id="d1")
        a2 = _make_assignment(arm_id="arm_02", delivery_id="d2")
        graph_iso = _finalize_graph(
            EvidenceGraph(
                request=req,
                campaign_brief=fixture_brief("campaign_unit"),
                client=ClientEvidence(
                    ads=(ad_vid, ad_txt),
                    scopes=(
                        ScopeEvidence(
                            scope=sc,
                            ad_limits=(),
                            deliveries=(
                                DeliveryEvidence(
                                    _make_delivery(delivery_id="d1", ad_id="ad_vid", spend_usd=Decimal("72")),
                                    ad_vid,
                                    (_make_outcome(report_id="o1", delivery_id="d1", count=12),),
                                    (_make_secondary(report_id="s1", delivery_id="d1", numerator=3, denominator=25),),
                                    (a1,),
                                    (),
                                ),
                                DeliveryEvidence(
                                    _make_delivery(delivery_id="d2", ad_id="ad_txt", spend_usd=Decimal("72")),
                                    ad_txt,
                                    (_make_outcome(report_id="o2", delivery_id="d2", count=8),),
                                    (_make_secondary(report_id="s2", delivery_id="d2", numerator=1, denominator=25),),
                                    (a2,),
                                    (),
                                ),
                            ),
                        ),
                    ),
                    comparisons=(ComparisonEvidence("ab_u1", "client", (a1, a2)),),
                ),
                peer=None,
                references=(),
            )
        )
        res_iso = analyze_case_comparisons(graph_iso)
        comp = res_iso.for_comparison("ab_u1")
        assert comp is not None
        self.assertEqual(comp.attribution_scope, "isolated_single_element")
        self.assertTrue(comp.can_attribute_single_element)
        self.assertEqual(comp.varied, ("video attached versus text only",))
        self.assertEqual(comp.leading_compliant_arm_id, "arm_02")  # arm_01 fails 12% > 10%
        self.assertIn("no statistical significance", comp.finding.lower())
        out_dict = comp.to_comparison_dict()
        self.assertEqual(out_dict["status"], "analyzed")
        self.assertEqual(out_dict["arms"], ["arm_01", "arm_02"])
        self.assertTrue(comp.source_ids and comp.source_references)

        # Immutability and deterministic serialization
        with self.assertRaises(FrozenInstanceError):
            res_iso.client_comparisons = ()  # type: ignore[misc]
        self.assertEqual(res_iso.to_trace_json(), analyze_case_comparisons(graph_iso).to_trace_json())

        # Confounded multi-element test: BOTH copy and CTA changed
        ad_c1 = _make_ad(ad_id="ad_c1", ad_copy="Original copy.", cta="Shop Now", media_path="media/a/1.jpg")
        ad_c2 = _make_ad(ad_id="ad_c2", ad_copy="New copy.", cta="Learn More", media_path="media/a/1.jpg")
        c1 = _make_assignment(comparison_id="ab_conf", arm_id="arm_01", delivery_id="dc1", changed_element="Copy and CTA changed.")
        c2 = _make_assignment(comparison_id="ab_conf", arm_id="arm_02", delivery_id="dc2", changed_element="Copy and CTA changed.")
        graph_conf = _finalize_graph(
            EvidenceGraph(
                request=req,
                campaign_brief=fixture_brief("campaign_unit"),
                client=ClientEvidence(
                    ads=(ad_c1, ad_c2),
                    scopes=(
                        ScopeEvidence(
                            scope=sc,
                            ad_limits=(),
                            deliveries=(
                                DeliveryEvidence(
                                    _make_delivery(delivery_id="dc1", ad_id="ad_c1", spend_usd=Decimal("60")),
                                    ad_c1,
                                    (_make_outcome(report_id="oc1", delivery_id="dc1", count=10),),
                                    (_make_secondary(report_id="sc1", delivery_id="dc1", numerator=1, denominator=25),),
                                    (c1,),
                                    (),
                                ),
                                DeliveryEvidence(
                                    _make_delivery(delivery_id="dc2", ad_id="ad_c2", spend_usd=Decimal("60")),
                                    ad_c2,
                                    (_make_outcome(report_id="oc2", delivery_id="dc2", count=15),),
                                    (_make_secondary(report_id="sc2", delivery_id="dc2", numerator=1, denominator=25),),
                                    (c2,),
                                    (),
                                ),
                            ),
                        ),
                    ),
                    comparisons=(ComparisonEvidence("ab_conf", "client", (c1, c2)),),
                ),
                peer=None,
                references=(),
            )
        )
        comp_conf = analyze_case_comparisons(graph_conf).for_comparison("ab_conf")
        assert comp_conf is not None
        self.assertEqual(comp_conf.attribution_scope, "whole_ad_confounded")
        self.assertFalse(comp_conf.can_attribute_single_element)
        self.assertEqual(set(comp_conf.varied), {"ad copy", "CTA"})
        self.assertIn("cannot credit a single creative element", comp_conf.finding.lower())

    def test_multi_delivery_compatible_arm_pooling_uses_raw_counts_not_rate_averages(self) -> None:
        req = _make_request(as_of=date(2026, 6, 10), secondary_limit_pct=Decimal("10"))
        sc = _make_scope()
        ad_ctrl = _make_ad(ad_id="ad_ctrl", ad_copy="Original sentence.", cta="Shop Now", media_path="media/a/1.jpg")
        ad_trt = _make_ad(ad_id="ad_trt", ad_copy="Added lead. Original sentence.", cta="Shop Now", media_path="media/a/1.jpg")

        assign_ok = "Post-flight roster reconciliation confirmed disjoint subjects and one eligible assignment per subject."
        a_ctrl = _make_assignment(comparison_id="ab_pool", arm_id="arm_01", delivery_id="d_ctrl", assignment_method=assign_ok)
        a_t1 = _make_assignment(comparison_id="ab_pool", arm_id="arm_02", delivery_id="d_t1", assignment_method=assign_ok)
        a_t2 = _make_assignment(comparison_id="ab_pool", arm_id="arm_02", delivery_id="d_t2", assignment_method=assign_ok)

        # Batch 1: 1/10 = 10%, Batch 2: 9/90 = 10% vs uneven denominators:
        # Let's make Batch 1 = 0/10 (0%), Batch 2 = 12/90 (13.33%) -> naive avg = 6.67%, TRUE pooled = 12/100 = 12.00% (>10% FAIL!)
        graph = _finalize_graph(
            EvidenceGraph(
                request=req,
                campaign_brief=fixture_brief("campaign_unit"),
                client=ClientEvidence(
                    ads=(ad_ctrl, ad_trt),
                    scopes=(
                        ScopeEvidence(
                            scope=sc,
                            ad_limits=(),
                            deliveries=(
                                DeliveryEvidence(
                                    _make_delivery(delivery_id="d_ctrl", ad_id="ad_ctrl", spend_usd=Decimal("100")),
                                    ad_ctrl,
                                    (_make_outcome(report_id="o_ctrl", delivery_id="d_ctrl", count=20),),
                                    (_make_secondary(report_id="s_ctrl", delivery_id="d_ctrl", numerator=5, denominator=100),),
                                    (a_ctrl,),
                                    (),
                                ),
                                DeliveryEvidence(
                                    _make_delivery(delivery_id="d_t1", ad_id="ad_trt", spend_usd=Decimal("40")),
                                    ad_trt,
                                    (_make_outcome(report_id="o_t1", delivery_id="d_t1", count=10),),
                                    (_make_secondary(report_id="s_t1", delivery_id="d_t1", numerator=0, denominator=10),),
                                    (a_t1,),
                                    (),
                                ),
                                DeliveryEvidence(
                                    _make_delivery(delivery_id="d_t2", ad_id="ad_trt", spend_usd=Decimal("60")),
                                    ad_trt,
                                    (_make_outcome(report_id="o_t2", delivery_id="d_t2", count=15),),
                                    (_make_secondary(report_id="s_t2", delivery_id="d_t2", numerator=12, denominator=90),),
                                    (a_t2,),
                                    (),
                                ),
                            ),
                        ),
                    ),
                    comparisons=(ComparisonEvidence("ab_pool", "client", (a_ctrl, a_t1, a_t2)),),
                ),
                peer=None,
                references=(),
            )
        )
        comp = analyze_case_comparisons(graph).for_comparison("ab_pool")
        assert comp is not None
        self.assertEqual(comp.attribution_scope, "isolated_single_element")
        arm2 = comp.arms[1]
        self.assertEqual(arm2.pooling_status, "pooled")
        self.assertEqual(arm2.delivery_ids, ("d_t1", "d_t2"))
        self.assertEqual(arm2.spend_usd, Decimal("100"))
        self.assertEqual(arm2.qualifying_outcomes, 25)
        assert arm2.primary is not None and arm2.secondary is not None
        self.assertEqual(arm2.primary.value, Decimal("4.00"))
        # True pooled rate is (0+12)/(10+90) = 12.00%, NOT naive average 6.67%!
        self.assertEqual(arm2.secondary.value, Decimal("12.00"))
        self.assertEqual(arm2.secondary.numerator, 12)
        self.assertEqual(arm2.secondary.denominator, 100)
        self.assertIs(arm2.secondary.meets_limit, False)
        self.assertEqual(comp.leading_compliant_arm_id, "arm_01")
        self.assertTrue({"d_t1", "d_t2", "o_t1", "o_t2", "s_t1", "s_t2"}.issubset(set(arm2.source_ids)))

    def test_unpoolable_contaminated_and_duplicate_arms_and_pooling_guards(self) -> None:
        req = _make_request(as_of=date(2026, 6, 10))
        sc1 = _make_scope(scope_id="sc1", eligible=True)
        sc2 = _make_scope(scope_id="sc2", eligible=False, max_spend_usd=None)
        ad1 = _make_ad(ad_id="ad1", ad_copy="A", cta="Shop Now")
        ad2 = _make_ad(ad_id="ad2", ad_copy="B", cta="Shop Now")

        bad_assign = "Automatic audience expansion replenished the edit and cannot clear household overlap."
        a1 = _make_assignment(comparison_id="ab_bad", arm_id="arm_01", delivery_id="d1", assignment_method=bad_assign)
        a2a = _make_assignment(comparison_id="ab_bad", arm_id="arm_02", delivery_id="d2a", assignment_method=bad_assign)
        a2b = _make_assignment(comparison_id="ab_bad", arm_id="arm_02", delivery_id="d2b", assignment_method=bad_assign)

        graph = _finalize_graph(
            EvidenceGraph(
                request=req,
                campaign_brief=fixture_brief("campaign_unit"),
                client=ClientEvidence(
                    ads=(ad1, ad2),
                    scopes=(
                        ScopeEvidence(
                            sc1,
                            (),
                            (
                                DeliveryEvidence(_make_delivery(delivery_id="d1", scope_id="sc1", ad_id="ad1"), ad1, (_make_outcome(report_id="o1", delivery_id="d1"),), (_make_secondary(report_id="s1", delivery_id="d1"),), (a1,), ()),
                                DeliveryEvidence(_make_delivery(delivery_id="d2a", scope_id="sc1", ad_id="ad2"), ad2, (_make_outcome(report_id="o2a", delivery_id="d2a"),), (_make_secondary(report_id="s2a", delivery_id="d2a"),), (a2a,), ()),
                            ),
                        ),
                        ScopeEvidence(
                            sc2,
                            (),
                            (
                                DeliveryEvidence(_make_delivery(delivery_id="d2b", scope_id="sc2", ad_id="ad2"), ad2, (_make_outcome(report_id="o2b", delivery_id="d2b"),), (_make_secondary(report_id="s2b", delivery_id="d2b"),), (a2b,), ()),
                            ),
                        ),
                    ),
                    comparisons=(ComparisonEvidence("ab_bad", "client", (a1, a2a, a2b)),),
                ),
                peer=None,
                references=(),
            )
        )
        comp = analyze_case_comparisons(graph).for_comparison("ab_bad")
        assert comp is not None
        self.assertEqual(comp.attribution_scope, "invalid_design")
        self.assertFalse(comp.can_attribute_single_element)
        self.assertIsNone(comp.leading_compliant_arm_id)
        arm2 = comp.arms[1]
        self.assertEqual(arm2.pooling_status, "unpoolable")
        self.assertIsNone(arm2.pooled_metrics)
        self.assertTrue(
            {"arm_spans_multiple_scopes", "arm_includes_ineligible_scope", "assignment_roster_contamination"}.issubset(
                set(arm2.unpoolable_reasons)
            )
        )

        # Duplicate delivery_id across arms fails closed (prevents double counting)
        dup_graph = _finalize_graph(
            EvidenceGraph(
                request=req,
                campaign_brief=fixture_brief("campaign_unit"),
                client=ClientEvidence(
                    ads=(ad1,),
                    scopes=(
                        ScopeEvidence(
                            sc1,
                            (),
                            (DeliveryEvidence(_make_delivery(delivery_id="d1", scope_id="sc1", ad_id="ad1"), ad1, (_make_outcome(report_id="o1", delivery_id="d1"),), (_make_secondary(report_id="s1", delivery_id="d1"),), (), ()),),
                        ),
                    ),
                    comparisons=(
                        ComparisonEvidence(
                            "ab_dup",
                            "client",
                            (
                                _make_assignment(comparison_id="ab_dup", arm_id="arm_01", delivery_id="d1"),
                                _make_assignment(comparison_id="ab_dup", arm_id="arm_02", delivery_id="d1"),
                            ),
                        ),
                    ),
                ),
                peer=None,
                references=(),
            )
        )
        with self.assertRaises(ComparisonConflictError):
            analyze_case_comparisons(dup_graph)

        # Direct pool_delivery_metrics rejects duplicate deliveries and mixed scopes
        cm = calculate_case_metrics(graph)
        d1_m = cm.for_delivery("d1")
        d2a_m = cm.for_delivery("d2a")
        d2b_m = cm.for_delivery("d2b")
        assert d1_m is not None and d2a_m is not None and d2b_m is not None
        with self.assertRaises(MetricConflictError):
            pool_delivery_metrics((d1_m, d1_m), req)
        with self.assertRaises(MetricProvenanceError):
            pool_delivery_metrics((d2a_m, d2b_m), req)

    def test_pending_incomplete_and_future_comparison_exclusion(self) -> None:
        req = _make_request(as_of=date(2026, 6, 10))
        sc = _make_scope()
        ad1 = _make_ad(ad_id="ad1", ad_copy="A")
        ad2 = _make_ad(ad_id="ad2", ad_copy="B")

        a1 = _make_assignment(comparison_id="ab_pend", arm_id="arm_01", delivery_id="d1", reported_on=date(2026, 6, 9))
        a2 = _make_assignment(comparison_id="ab_pend", arm_id="arm_02", delivery_id="d2", reported_on=date(2026, 6, 9))
        fut1 = _make_assignment(comparison_id="ab_future", arm_id="arm_01", delivery_id="d1", reported_on=date(2026, 6, 15))
        fut2 = _make_assignment(comparison_id="ab_future", arm_id="arm_02", delivery_id="d2", reported_on=date(2026, 6, 15))

        graph = _finalize_graph(
            EvidenceGraph(
                request=req,
                campaign_brief=fixture_brief("campaign_unit"),
                client=ClientEvidence(
                    ads=(ad1, ad2),
                    scopes=(
                        ScopeEvidence(
                            sc,
                            (),
                            (
                                DeliveryEvidence(
                                    _make_delivery(delivery_id="d1", ad_id="ad1"),
                                    ad1,
                                    (_make_outcome(report_id="o1", delivery_id="d1", count=15),),
                                    (_make_secondary(report_id="s1", delivery_id="d1", numerator=1, denominator=25),),
                                    (a1,),
                                    (),
                                ),
                                DeliveryEvidence(
                                    _make_delivery(delivery_id="d2", ad_id="ad2"),
                                    ad2,
                                    (_make_outcome(report_id="o2", delivery_id="d2", count=None, settles_on=date(2026, 6, 14)),),
                                    (_make_secondary(report_id="s2", delivery_id="d2", numerator=1, denominator=25),),
                                    (a2,),
                                    (),
                                ),
                            ),
                        ),
                    ),
                    comparisons=(
                        ComparisonEvidence("ab_pend", "client", (a1, a2)),
                        ComparisonEvidence("ab_future", "client", (fut1, fut2)),
                    ),
                ),
                peer=None,
                references=(),
            )
        )
        res = analyze_case_comparisons(graph)
        self.assertEqual(res.excluded_future_comparison_ids, ("ab_future",))
        self.assertIsNone(res.for_comparison("ab_future"))
        comp = res.for_comparison("ab_pend")
        assert comp is not None
        self.assertEqual(comp.attribution_scope, "incomplete_pending")
        self.assertTrue(comp.has_pending_results)
        self.assertIsNone(comp.leading_compliant_arm_id)
        self.assertFalse(comp.can_attribute_single_element)

        # Comparison with one on-cutoff arm and one future arm -> invalid_design + diagnostic
        partial_fut_graph = _finalize_graph(
            EvidenceGraph(
                request=req,
                campaign_brief=fixture_brief("campaign_unit"),
                client=ClientEvidence(
                    ads=(ad1, ad2),
                    scopes=graph.client.scopes,
                    comparisons=(
                        ComparisonEvidence(
                            "ab_half_fut",
                            "client",
                            (
                                _make_assignment(comparison_id="ab_half_fut", arm_id="arm_01", delivery_id="d1", reported_on=date(2026, 6, 9)),
                                _make_assignment(comparison_id="ab_half_fut", arm_id="arm_02", delivery_id="d2", reported_on=date(2026, 6, 15)),
                            ),
                        ),
                    ),
                ),
                peer=None,
                references=(),
            )
        )
        half_comp = analyze_case_comparisons(partial_fut_graph).for_comparison("ab_half_fut")
        assert half_comp is not None
        self.assertEqual(half_comp.attribution_scope, "invalid_design")
        self.assertTrue({"excluded_future_arm_assignments", "arm_count_not_two"}.issubset(set(half_comp.design_issues)))

    def test_peer_benchmark_comparability_matrix_and_isolation(self) -> None:
        req = _make_request(
            as_of=date(2026, 6, 10),
            success_event="fulfilled_order",
            secondary_metric="return_rate",
        )
        client_scope = _make_scope(scope_id="sc_client", country="US", audience="iPhone shoppers", language="en-US", eligible=True)
        ad_client = _make_ad(ad_id="ad_client")

        # Peer 1: fully comparable (same goal, same country/audience/lang, confirmed secondary window=7)
        ps1 = _make_scope(scope_id="ps1", case_id=None, country="US", audience="iPhone shoppers", language="en-US", eligible=None, max_spend_usd=None, provenance="peer")
        # Peer 2: goal mismatch (different outcome event)
        ps2 = _make_scope(scope_id="ps2", case_id=None, country="US", audience="iPhone shoppers", language="en-US", eligible=None, max_spend_usd=None, provenance="peer")
        # Peer 3: audience & country mismatch (GB / different audience)
        ps3 = _make_scope(scope_id="ps3", case_id=None, country="GB", audience="other shoppers", language="en-GB", eligible=None, max_spend_usd=None, provenance="peer")
        # Peer 4: measurement window mismatch (window_days=3 vs client 7)
        ps4 = _make_scope(scope_id="ps4", case_id=None, country="US", audience="iPhone shoppers", language="en-US", eligible=None, max_spend_usd=None, provenance="peer")

        ad_p = _make_ad(ad_id="ad_peer", ad_source="peer", brand="PeerBrand")
        graph = _finalize_graph(
            EvidenceGraph(
                request=req,
                campaign_brief=fixture_brief("campaign_unit"),
                client=ClientEvidence(
                    ads=(ad_client,),
                    scopes=(
                        ScopeEvidence(
                            client_scope,
                            (),
                            (
                                DeliveryEvidence(
                                    _make_delivery(delivery_id="d_c", scope_id="sc_client", ad_id="ad_client"),
                                    ad_client,
                                    (_make_outcome(report_id="o_c", delivery_id="d_c", event="fulfilled_order"),),
                                    (_make_secondary(report_id="s_c", delivery_id="d_c", metric="return_rate", window_days=7),),
                                    (),
                                    (),
                                ),
                            ),
                        ),
                    ),
                    comparisons=(),
                ),
                peer=PeerEvidence(
                    ads=(ad_p,),
                    scopes=(
                        ScopeEvidence(ps1, (), (DeliveryEvidence(_make_delivery(delivery_id="dp1", scope_id="ps1", ad_id="ad_peer", provenance="peer"), ad_p, (_make_outcome(report_id="op1", delivery_id="dp1", event="fulfilled_order", provenance="peer"),), (_make_secondary(report_id="sp1", delivery_id="dp1", metric="return_rate", window_days=7, provenance="peer"),), (), ()),)),
                        ScopeEvidence(ps2, (), (DeliveryEvidence(_make_delivery(delivery_id="dp2", scope_id="ps2", ad_id="ad_peer", provenance="peer"), ad_p, (_make_outcome(report_id="op2", delivery_id="dp2", event="different_peer_event", provenance="peer"),), (_make_secondary(report_id="sp2", delivery_id="dp2", metric="return_rate", window_days=7, provenance="peer"),), (), ()),)),
                        ScopeEvidence(ps3, (), (DeliveryEvidence(_make_delivery(delivery_id="dp3", scope_id="ps3", ad_id="ad_peer", provenance="peer"), ad_p, (_make_outcome(report_id="op3", delivery_id="dp3", event="fulfilled_order", provenance="peer"),), (_make_secondary(report_id="sp3", delivery_id="dp3", metric="return_rate", window_days=7, provenance="peer"),), (), ()),)),
                        ScopeEvidence(ps4, (), (DeliveryEvidence(_make_delivery(delivery_id="dp4", scope_id="ps4", ad_id="ad_peer", provenance="peer"), ad_p, (_make_outcome(report_id="op4", delivery_id="dp4", event="fulfilled_order", provenance="peer"),), (_make_secondary(report_id="sp4", delivery_id="dp4", metric="return_rate", window_days=3, provenance="peer"),), (), ()),)),
                    ),
                    comparisons=(),
                ),
                references=(),
            )
        )
        res = analyze_case_comparisons(graph, include_peer=True)
        assert res.peer_benchmarks is not None
        by_did = {b.delivery_id: b for b in res.peer_benchmarks}

        # Peer 1 comparable as benchmark, yet STILL can_drive_funding_decision=False
        self.assertTrue(by_did["dp1"].comparable_as_benchmark)
        self.assertFalse(by_did["dp1"].can_drive_funding_decision)
        self.assertEqual(by_did["dp1"].matched_client_scope_ids, ("sc_client",))

        # Peer 2 fails goal gate
        self.assertFalse(by_did["dp2"].goal_comparable)
        self.assertFalse(by_did["dp2"].comparable_as_benchmark)
        self.assertIn("peer_goal_event_mismatch", by_did["dp2"].incomparability_reasons)

        # Peer 3 fails audience/country gate
        self.assertFalse(by_did["dp3"].audience_comparable)
        self.assertFalse(by_did["dp3"].comparable_as_benchmark)
        self.assertIn("peer_country_mismatch", by_did["dp3"].incomparability_reasons)

        # Peer 4 fails measurement window gate
        self.assertFalse(by_did["dp4"].measurement_window_comparable)
        self.assertFalse(by_did["dp4"].comparable_as_benchmark)
        self.assertIn("peer_secondary_window_days_mismatch", by_did["dp4"].incomparability_reasons)

        self.assertEqual([b.delivery_id for b in res.comparable_peer_benchmarks], ["dp1"])

        # Peer comparison leaked into client branch fails closed
        leaked = EvidenceGraph(
            request=req,
            campaign_brief=fixture_brief("campaign_unit"),
            client=ClientEvidence(
                ads=(ad_client,),
                scopes=graph.client.scopes,
                comparisons=(ComparisonEvidence("ab_leak", "peer", (_make_assignment(comparison_id="ab_leak", delivery_id="dp1", provenance="peer"),)),),
            ),
            peer=None,
            references=graph.references,
        )
        with self.assertRaises(ComparisonProvenanceError):
            analyze_case_comparisons(leaked)


class RealDataComparisonIntegrationTests(unittest.TestCase):
    def test_worked_samples_and_real_multi_delivery_comparisons(self) -> None:
        config = create_config()
        repository = EvidenceRepository(config.paths)
        briefs = load_campaign_briefs(config.paths.dataset_dir / "campaign_briefs")
        samples = {
            r.case_id: r
            for r in load_marketing_requests(config.paths.dataset_dir / "sample_marketing_requests.csv")
        }
        scored = {
            r.case_id: r
            for r in load_marketing_requests(config.paths.dataset_dir / "marketing_requests.csv")
        }

        # 1. Worked sample case_01 (ab-test_01): isolated video vs text, arm_02 compliant winner
        g01 = build_evidence_graph(samples["case_01"], repository, briefs, include_peer=True)
        c01 = analyze_case_comparisons(g01, include_peer=True)
        ab01 = c01.for_comparison("ab-test_01")
        assert ab01 is not None
        self.assertEqual(ab01.attribution_scope, "isolated_single_element")
        self.assertEqual(ab01.varied, ("video attached versus text only",))
        self.assertEqual(ab01.leading_compliant_arm_id, "arm_02")
        self.assertEqual(c01.to_trace_json(), analyze_case_comparisons(g01, include_peer=True).to_trace_json())
        # Dunkin' peer delivery_724 (Boston/Facebook) matches scope_110; delivery_725 (Providence/Instagram) does not
        assert c01.peer_benchmarks is not None
        self.assertTrue(all(not b.can_drive_funding_decision for b in c01.peer_benchmarks))
        pb01 = {b.delivery_id: b for b in c01.peer_benchmarks}
        self.assertTrue(pb01["delivery_724"].comparable_as_benchmark)
        self.assertFalse(pb01["delivery_725"].comparable_as_benchmark)
        self.assertTrue({"peer_region_mismatch", "peer_platform_mismatch"}.issubset(set(pb01["delivery_725"].incomparability_reasons)))

        # 7. Playback window + CTA confounded comparison (case_127 / ab-test_127)
        g127 = build_evidence_graph(scored["case_127"], repository, briefs)
        ab127 = analyze_case_comparisons(g127).for_comparison("ab-test_127")
        assert ab127 is not None
        self.assertEqual(ab127.attribution_scope, "whole_ad_confounded")
        self.assertEqual(set(ab127.varied), {"video playback window", "CTA"})

        # 2. Worked sample case_32 (ab-test_32): confounded flavor + cup composition
        g32 = build_evidence_graph(samples["case_32"], repository, briefs)
        ab32 = analyze_case_comparisons(g32).for_comparison("ab-test_32")
        assert ab32 is not None
        self.assertEqual(ab32.attribution_scope, "whole_ad_confounded")
        self.assertFalse(ab32.can_attribute_single_element)
        self.assertEqual(set(ab32.varied), {"flavor", "cup composition"})
        self.assertEqual(ab32.leading_compliant_arm_id, "arm_01")

        # 3. Compatible pooled arm that fails limit after pooling: case_161 (ab-test_161)
        g161 = build_evidence_graph(scored["case_161"], repository, briefs)
        ab161 = analyze_case_comparisons(g161).for_comparison("ab-test_161")
        assert ab161 is not None
        self.assertEqual(ab161.attribution_scope, "isolated_single_element")
        arm2_161 = ab161.arms[1]
        self.assertEqual(arm2_161.pooling_status, "pooled")
        self.assertEqual(arm2_161.qualifying_outcomes, 113)  # 30 + 83
        assert arm2_161.secondary is not None
        self.assertEqual(arm2_161.secondary.numerator, 57)  # 30 + 27 (latest 2026-09-25 snapshot)
        self.assertEqual(arm2_161.secondary.denominator, 545)  # 330 + 215
        self.assertEqual(arm2_161.secondary.value, Decimal("10.46"))
        self.assertIs(arm2_161.secondary.meets_limit, False)
        self.assertEqual(ab161.leading_compliant_arm_id, "arm_01")

        # 4. Compatible pooled arm with pending outcomes: case_58 (ab-test_58)
        g58 = build_evidence_graph(scored["case_58"], repository, briefs)
        ab58 = analyze_case_comparisons(g58).for_comparison("ab-test_58")
        assert ab58 is not None
        self.assertEqual(ab58.attribution_scope, "incomplete_pending")
        self.assertTrue(ab58.has_pending_results)
        self.assertIsNone(ab58.leading_compliant_arm_id)
        self.assertEqual(ab58.arms[1].pooling_status, "pooled")

        # 5. Four unpoolable contaminated/cross-scope multi-delivery arms -> invalid_design
        for cid, ab_id in (
            ("case_219", "ab-test_219"),
            ("case_52", "ab-test_52"),
            ("case_541", "ab-test_541"),
            ("case_596", "ab-test_596"),
        ):
            g = build_evidence_graph(scored[cid], repository, briefs)
            ab = analyze_case_comparisons(g).for_comparison(ab_id)
            assert ab is not None
            self.assertEqual(ab.attribution_scope, "invalid_design", cid)
            self.assertEqual(ab.arms[1].pooling_status, "unpoolable", cid)
            self.assertIsNone(ab.leading_compliant_arm_id, cid)

        # 6. Marathi multi-delivery pooled isolated language test (case_638) vs confounded Telugu+CTA (case_641)
        g638 = build_evidence_graph(scored["case_638"], repository, briefs)
        ab638 = analyze_case_comparisons(g638).for_comparison("ab-test_638")
        assert ab638 is not None
        self.assertEqual(ab638.attribution_scope, "isolated_single_element")
        self.assertEqual(ab638.varied, ("copy language",))
        self.assertEqual(ab638.arms[1].pooling_status, "pooled")

        g641 = build_evidence_graph(scored["case_641"], repository, briefs)
        ab641 = analyze_case_comparisons(g641).for_comparison("ab-test_641")
        assert ab641 is not None
        self.assertEqual(ab641.attribution_scope, "whole_ad_confounded")
        self.assertEqual(set(ab641.varied), {"copy language", "CTA"})


if __name__ == "__main__":
    unittest.main()
