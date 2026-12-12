"""Unit, 37-sample regression, and 500-case audit tests for HRO 3.1 funding candidates."""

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
from hro.candidates import (  # noqa: E402
    CandidateDerivationError,
    CandidateProvenanceError,
    derive_funding_candidates,
)
from hro.config import create_config  # noqa: E402
from hro.directives import build_question_value_overrides, parse_request_directives  # noqa: E402
from hro.eligibility import evaluate_case_eligibility  # noqa: E402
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
from hro.metrics import MetricValueOverride, calculate_case_metrics  # noqa: E402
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


def _make_ab(
    *,
    comparison_id: str,
    arm_id: str,
    delivery_id: str,
    assignment_method: str = "randomized_50_50_disjoint_roster",
    changed_element: str = "opening_copy",
    held_fixed: str = "audience, placement, CTA, offer, spend",
    reported_on: date = date(2026, 12, 12),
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


def _make_de(
    *,
    scope_id: str,
    ad_id: str,
    delivery_id: str,
    spend_usd: Decimal = Decimal("100"),
    outcome_count: int | None = 20,
    outcome_settles: date | None = None,
    secondary_metric: str = "return_rate",
    secondary_num: int | None = 1,
    secondary_den: int | None = 100,
    secondary_settles: date | None = None,
    extra_secondary: tuple = (),
    ab_assignments: tuple[AbTestAssignment, ...] = (),
    provenance: str = "client",
    reported_on: date = date(2026, 12, 12),
) -> DeliveryEvidence:
    ad = _make_ad(ad_id=ad_id, ad_source="campaign" if provenance == "client" else "peer")
    delivery = _make_delivery(
        delivery_id=delivery_id,
        scope_id=scope_id,
        ad_id=ad_id,
        spend_usd=spend_usd,
        delivery_date=date(2026, 12, 10),
        provenance=provenance,
    )
    outcomes = (
        (
            _make_outcome(
                report_id=f"out_{delivery_id}",
                delivery_id=delivery_id,
                count=outcome_count,
                reported_on=reported_on,
                settles_on=outcome_settles,
                provenance=provenance,
            ),
        )
        if outcome_count is not None or outcome_settles is not None
        else ()
    )
    secondaries = []
    if secondary_num is not None or secondary_settles is not None:
        secondaries.append(
            _make_secondary(
                report_id=f"sec_{delivery_id}",
                delivery_id=delivery_id,
                metric=secondary_metric,
                numerator=secondary_num,
                denominator=secondary_den,
                reported_on=reported_on,
                settles_on=secondary_settles,
                provenance=provenance,
            )
        )
    secondaries.extend(extra_secondary)
    return DeliveryEvidence(
        delivery=delivery,
        ad=ad,
        outcome_reports=outcomes,
        secondary_reports=tuple(secondaries),
        ab_assignments=ab_assignments,
        video_segments=(),
    )


def _build_graph(
    request,
    *,
    client_scopes: tuple[ScopeEvidence, ...],
    peer_scopes: tuple[ScopeEvidence, ...] = (),
    client_comparisons: tuple[ComparisonEvidence, ...] = (),
) -> EvidenceGraph:
    client_ads_by_id = {}
    for sc in client_scopes:
        for de in sc.deliveries:
            if de.ad is not None:
                client_ads_by_id[de.ad.ad_id] = de.ad
    peer_ads_by_id = {}
    for sc in peer_scopes:
        for de in sc.deliveries:
            if de.ad is not None:
                peer_ads_by_id[de.ad.ad_id] = de.ad

    client = ClientEvidence(
        scopes=client_scopes,
        ads=tuple(client_ads_by_id.values()),
        comparisons=client_comparisons,
    )
    peer = (
        PeerEvidence(scopes=peer_scopes, ads=tuple(peer_ads_by_id.values()), comparisons=())
        if peer_scopes
        else None
    )
    brief = fixture_brief(request.campaign_id)
    raw_graph = EvidenceGraph(request, brief, client, peer, ())
    return EvidenceGraph(
        request=raw_graph.request,
        campaign_brief=raw_graph.campaign_brief,
        client=raw_graph.client,
        peer=raw_graph.peer,
        references=_references_for_graph(raw_graph),
    )


class CandidateDerivationUnitTests(unittest.TestCase):
    """Focused unit tests for candidate inclusion, exclusion, pooling, directives, and isolation."""

    def test_supported_unsupported_ineligible_ordering_and_determinism(self) -> None:
        as_of = date(2026, 12, 16)
        req = _make_request(
            case_id="case_order",
            as_of=as_of,
            budget_usd=Decimal("200"),
            secondary_operator="<=",
            secondary_limit_pct=Decimal("5"),
            question="Choose the best supported option.",
        )
        # Supported (scope_b, ad_2) and (scope_a, ad_1)
        sc_b = ScopeEvidence(
            scope=_make_scope(scope_id="scope_b", case_id=req.case_id, max_spend_usd=Decimal("120")),
            deliveries=(
                _make_de(scope_id="scope_b", ad_id="ad_2", delivery_id="del_b2", secondary_num=2, secondary_den=100),
            ),
            ad_limits=(),
        )
        # Unsupported (pending secondary) on scope_a, ad_3 + supported on scope_a, ad_1 + failed secondary on scope_a, ad_4
        sc_a = ScopeEvidence(
            scope=_make_scope(scope_id="scope_a", case_id=req.case_id, max_spend_usd=Decimal("150")),
            deliveries=(
                _make_de(scope_id="scope_a", ad_id="ad_3", delivery_id="del_a3", secondary_num=None, secondary_den=100, secondary_settles=date(2026, 12, 20)),
                _make_de(scope_id="scope_a", ad_id="ad_1", delivery_id="del_a1", secondary_num=3, secondary_den=100),
                _make_de(scope_id="scope_a", ad_id="ad_4", delivery_id="del_a4", secondary_num=8, secondary_den=100),
            ),
            ad_limits=(),
        )
        # Ineligible scope
        sc_c = ScopeEvidence(
            scope=_make_scope(scope_id="scope_c", case_id=req.case_id, eligible=False, max_spend_usd=Decimal("100")),
            deliveries=(
                _make_de(scope_id="scope_c", ad_id="ad_5", delivery_id="del_c5", secondary_num=1, secondary_den=100),
            ),
            ad_limits=(),
        )
        graph = _build_graph(req, client_scopes=(sc_b, sc_a, sc_c))
        table = derive_funding_candidates(graph)

        # Deterministic ordering: supported (scope_a/ad_1, scope_b/ad_2) -> unsupported (scope_a/ad_3) -> ineligible (scope_a/ad_4, scope_c/ad_5)
        ordered_keys = [(c.disposition, c.scope_id, c.ad_variant_id) for c in table.candidates]
        self.assertEqual(
            ordered_keys,
            [
                ("supported", "scope_a", "ad_1"),
                ("supported", "scope_b", "ad_2"),
                ("unsupported", "scope_a", "ad_3"),
                ("ineligible", "scope_a", "ad_4"),
                ("ineligible", "scope_c", "ad_5"),
            ],
        )
        self.assertEqual(len(table.supported_candidates), 2)
        self.assertEqual(len(table.unsupported_candidates), 1)
        self.assertEqual(len(table.ineligible_candidates), 2)
        self.assertIsNone(table.zero_supported_candidates_reason)

        # Headroom, observed-only invariant, and non-forecast default
        cand_a1 = table.for_pair("scope_a", "ad_1")
        assert cand_a1 is not None
        self.assertTrue(cand_a1.can_fund)
        self.assertEqual(cand_a1.feasible_max_spend_usd, Decimal("150"))
        self.assertTrue(cand_a1.evidence_quality.metrics_are_observed_only)
        self.assertFalse(cand_a1.evidence_quality.forecast_permitted)
        self.assertTrue(cand_a1.secondary_limit_passed)
        self.assertGreater(len(cand_a1.source_ids), 0)
        self.assertGreater(len(cand_a1.source_references), 0)

        # Unsupported candidate has 0 feasible spend, positive operational room, explicit holdout
        cand_a3 = table.for_pair("scope_a", "ad_3")
        assert cand_a3 is not None
        self.assertFalse(cand_a3.can_fund)
        self.assertEqual(cand_a3.feasible_max_spend_usd, Decimal("0"))
        self.assertEqual(cand_a3.operational_max_spend_usd, Decimal("150"))
        self.assertIn("secondary_metric_pending", {r.code for r in cand_a3.holdout_reasons})
        self.assertTrue(cand_a3.evidence_quality.has_pending_evidence)

        # Secondary-limit failure is a hard rejection (ineligible)
        cand_a4 = table.for_pair("scope_a", "ad_4")
        assert cand_a4 is not None
        self.assertEqual(cand_a4.disposition, "ineligible")
        self.assertFalse(cand_a4.secondary_limit_passed)
        self.assertIn("secondary_limit_failed", {r.code for r in cand_a4.rejection_reasons})

        # Immutability and deterministic trace serialization
        with self.assertRaises(FrozenInstanceError):
            table.case_id = "other"  # type: ignore[misc]
        self.assertEqual(table.to_trace_json(), derive_funding_candidates(graph).to_trace_json())

    def test_compatible_pooled_ab_arm_integration_and_secondary_reconciliation(self) -> None:
        as_of = date(2026, 12, 16)
        req = _make_request(
            case_id="case_pool",
            as_of=as_of,
            objective="cost_per_outcome",
            secondary_operator="<=",
            secondary_limit_pct=Decimal("10"),
            question="Use the completed comparison to choose the best ad.",
        )
        ab_1 = _make_ab(comparison_id="ab_1", arm_id="arm_01", delivery_id="del_1")
        ab_2a = _make_ab(comparison_id="ab_1", arm_id="arm_02", delivery_id="del_2a")
        ab_2b = _make_ab(comparison_id="ab_1", arm_id="arm_02", delivery_id="del_2b")

        # arm_02 has two compatible split flights:
        # del_2a: spend=60, out=10, sec=2/25 (8.00%)
        # del_2b: spend=40, out=15, sec=1/9 (11.11% individually > 10%, but pooled raw = 3/34 = 8.82% <= 10%!)
        de_1 = _make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="del_1", spend_usd=Decimal("100"), outcome_count=10, secondary_num=2, secondary_den=25, ab_assignments=(ab_1,))
        de_2a = _make_de(scope_id="sc_1", ad_id="ad_2", delivery_id="del_2a", spend_usd=Decimal("60"), outcome_count=10, secondary_num=2, secondary_den=25, ab_assignments=(ab_2a,))
        de_2b = _make_de(scope_id="sc_1", ad_id="ad_2", delivery_id="del_2b", spend_usd=Decimal("40"), outcome_count=15, secondary_num=1, secondary_den=9, ab_assignments=(ab_2b,))

        sc = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req.case_id, max_spend_usd=Decimal("120")),
            deliveries=(de_1, de_2a, de_2b),
            ad_limits=(),
        )
        comp = ComparisonEvidence(comparison_id="ab_1", provenance="client", assignments=(ab_1, ab_2a, ab_2b))
        graph = _build_graph(req, client_scopes=(sc,), client_comparisons=(comp,))
        table = derive_funding_candidates(graph)

        cand2 = table.for_pair("sc_1", "ad_2")
        assert cand2 is not None
        self.assertEqual(cand2.disposition, "supported")
        self.assertEqual(cand2.eligibility_status, "eligible_supported")
        self.assertTrue(cand2.can_fund)
        self.assertEqual(cand2.feasible_max_spend_usd, Decimal("100"))
        self.assertIn("request_budget", cand2.binding_constraints)
        self.assertEqual(cand2.evidence_quality.aggregation_mode, "pooled_ab_arm")
        # Exact pooled spend = 100 (NOT double-counted), pooled outcomes = 25, pooled CPO = 4.00, pooled sec = 3/34 = 8.82%
        self.assertEqual(cand2.spend_usd, Decimal("100"))
        self.assertEqual(cand2.qualifying_outcomes, 25)
        self.assertIsNotNone(cand2.primary_metric)
        self.assertEqual(cand2.primary_metric.value, Decimal("4.00"))
        self.assertIsNotNone(cand2.secondary_metric)
        self.assertEqual(cand2.secondary_metric.value, Decimal("8.82"))
        self.assertTrue(cand2.secondary_limit_passed)
        self.assertEqual(len(cand2.comparisons), 1)
        self.assertTrue(cand2.comparisons[0].used_for_pooled_metrics)
        self.assertFalse(cand2.comparisons[0].excluded_as_invalid)

    def test_unpoolable_comparison_excluded_and_multiple_unpooled_deliveries_held_out(self) -> None:
        as_of = date(2026, 12, 16)
        req = _make_request(
            case_id="case_unpool",
            as_of=as_of,
            objective="cost_per_outcome",
            secondary_operator="<=",
            secondary_limit_pct=Decimal("10"),
        )
        # Contaminated cross-scope arm: del_ok (eligible sc_1) + del_bad (ineligible sc_2)
        ab_c = _make_ab(comparison_id="ab_bad", arm_id="arm_01", delivery_id="del_ctrl")
        ab_t1 = _make_ab(comparison_id="ab_bad", arm_id="arm_02", delivery_id="del_ok", assignment_method="automatic audience expansion")
        ab_t2 = _make_ab(comparison_id="ab_bad", arm_id="arm_02", delivery_id="del_bad", assignment_method="automatic audience expansion")

        sc_1 = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req.case_id, max_spend_usd=Decimal("120")),
            deliveries=(
                _make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="del_ctrl", spend_usd=Decimal("100"), outcome_count=20, ab_assignments=(ab_c,)),
                _make_de(scope_id="sc_1", ad_id="ad_2", delivery_id="del_ok", spend_usd=Decimal("100"), outcome_count=10, ab_assignments=(ab_t1,)),
                # ad_3 has two deliveries with NO A/B arm at all -> must NOT silently sum or average!
                _make_de(scope_id="sc_1", ad_id="ad_3", delivery_id="del_u1", spend_usd=Decimal("50"), outcome_count=10),
                _make_de(scope_id="sc_1", ad_id="ad_3", delivery_id="del_u2", spend_usd=Decimal("50"), outcome_count=15),
            ),
            ad_limits=(),
        )
        sc_2 = ScopeEvidence(
            scope=_make_scope(scope_id="sc_2", case_id=req.case_id, eligible=False, max_spend_usd=Decimal("120")),
            deliveries=(
                _make_de(scope_id="sc_2", ad_id="ad_2", delivery_id="del_bad", spend_usd=Decimal("100"), outcome_count=50, ab_assignments=(ab_t2,)),
            ),
            ad_limits=(),
        )
        comp = ComparisonEvidence(comparison_id="ab_bad", provenance="client", assignments=(ab_c, ab_t1, ab_t2))
        graph = _build_graph(req, client_scopes=(sc_1, sc_2), client_comparisons=(comp,))
        table = derive_funding_candidates(graph)

        # ad_2 keeps its clean single-delivery CPO (10.00), excludes ab_bad without pooling del_bad!
        cand_ad2 = table.for_pair("sc_1", "ad_2")
        assert cand_ad2 is not None
        self.assertEqual(cand_ad2.disposition, "supported")
        self.assertEqual(cand_ad2.evidence_quality.aggregation_mode, "single_delivery")
        self.assertEqual(cand_ad2.primary_metric.value, Decimal("10.00"))
        self.assertEqual(cand_ad2.excluded_comparison_ids, ("ab_bad",))
        self.assertTrue(cand_ad2.evidence_quality.has_unpoolable_comparison)
        self.assertIn("unpoolable_comparison_excluded", {w.code for w in cand_ad2.warnings})

        # ad_3 with 2 unpooled deliveries fails closed as unsupported (no silent pooling)
        cand_ad3 = table.for_pair("sc_1", "ad_3")
        assert cand_ad3 is not None
        self.assertEqual(cand_ad3.disposition, "unsupported")
        self.assertFalse(cand_ad3.can_fund)
        self.assertEqual(cand_ad3.evidence_quality.aggregation_mode, "multiple_unpooled_deliveries")
        self.assertIn("multiple_unpooled_deliveries_ambiguous", {r.code for r in cand_ad3.holdout_reasons})

    def test_directives_worst_case_cohort_dual_safety_closed_region_and_signed_overrides(self) -> None:
        as_of = date(2026, 12, 16)

        # 1. Worst-case pending cohort passes (2.00% <= 2%) vs fails (3.00% > 2%)
        for observed, expect_supported in ((0, True), (1, False)):
            req_wc = _make_request(
                case_id=f"case_wc_{observed}",
                as_of=as_of,
                budget_usd=Decimal("140"),
                secondary_operator="<=",
                secondary_limit_pct=Decimal("2"),
                question=(
                    f"This flight has a fixed 100-checkout cohort: 98 have been adjudicated and two are unresolved. "
                    f"Each unresolved checkout can add at most one misroute. "
                    f"The audit records {observed} misroutes among the 98 adjudicated checkouts. "
                    f"Require the worst-case rate to be at or below the 2% limit."
                ),
            )
            sc = ScopeEvidence(
                scope=_make_scope(scope_id="sc_1", case_id=req_wc.case_id, max_spend_usd=Decimal("140")),
                deliveries=(
                    _make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="del_1", secondary_num=None, secondary_den=100, secondary_settles=date(2026, 12, 20)),
                ),
                ad_limits=(),
            )
            table_wc = derive_funding_candidates(_build_graph(req_wc, client_scopes=(sc,)))
            cand = table_wc.for_pair("sc_1", "ad_1")
            assert cand is not None
            if expect_supported:
                self.assertEqual(cand.disposition, "supported")
                self.assertTrue(cand.can_fund)
                self.assertEqual(cand.feasible_max_spend_usd, Decimal("140"))
                self.assertTrue(cand.secondary_limit_passed)
                self.assertTrue(cand.evidence_quality.secondary_satisfied_by_worst_case_bound)
                self.assertIn("pending_secondary_bounded_by_worst_case", cand.evidence_quality.uncertainty_flags)
            else:
                self.assertEqual(cand.disposition, "unsupported")
                self.assertFalse(cand.can_fund)
                self.assertEqual(cand.feasible_max_spend_usd, Decimal("0"))
                self.assertFalse(cand.secondary_limit_passed)
                self.assertIn("worst_case_secondary_exceeds_limit", {r.code for r in cand.holdout_reasons})

        # 2. Dual safety check: 0 misroutes passes, 1 misroute fails hard, missing/pending holds out
        req_dual = _make_request(
            case_id="case_dual",
            as_of=as_of,
            secondary_metric="first_attempt_share",
            secondary_operator=">=",
            secondary_limit_pct=Decimal("95"),
            question="Spend only if both safety checks pass. Require zero live-mode misroutes.",
        )
        sc_dual = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_dual.case_id, max_spend_usd=Decimal("100")),
            deliveries=(
                _make_de(
                    scope_id="sc_1", ad_id="ad_pass", delivery_id="del_pass",
                    secondary_metric="first_attempt_share", secondary_num=96, secondary_den=100,
                    extra_secondary=(_make_secondary(report_id="sec_lm_pass", delivery_id="del_pass", metric="live_mode_misrouting_rate", numerator=0, denominator=200, reported_on=date(2026, 12, 12), settles_on=None),),
                ),
                _make_de(
                    scope_id="sc_1", ad_id="ad_fail", delivery_id="del_fail",
                    secondary_metric="first_attempt_share", secondary_num=96, secondary_den=100,
                    extra_secondary=(_make_secondary(report_id="sec_lm_fail", delivery_id="del_fail", metric="live_mode_misrouting_rate", numerator=1, denominator=200, reported_on=date(2026, 12, 12), settles_on=None),),
                ),
                _make_de(
                    scope_id="sc_1", ad_id="ad_pend", delivery_id="del_pend",
                    secondary_metric="first_attempt_share", secondary_num=96, secondary_den=100,
                ),
            ),
            ad_limits=(),
        )
        table_dual = derive_funding_candidates(_build_graph(req_dual, client_scopes=(sc_dual,)))
        self.assertEqual(table_dual.for_pair("sc_1", "ad_pass").disposition, "supported")  # type: ignore[union-attr]
        self.assertEqual(table_dual.for_pair("sc_1", "ad_fail").disposition, "ineligible")  # type: ignore[union-attr]
        self.assertIn("dual_safety_live_mode_misroute_failed", {r.code for r in table_dual.for_pair("sc_1", "ad_fail").rejection_reasons})  # type: ignore[union-attr]
        self.assertEqual(table_dual.for_pair("sc_1", "ad_pend").disposition, "unsupported")  # type: ignore[union-attr]
        self.assertIn("dual_safety_live_mode_audit_unconfirmed", {r.code for r in table_dual.for_pair("sc_1", "ad_pend").holdout_reasons})  # type: ignore[union-attr]

        # 3. Question-only signed contribution + closed region + shared cap context
        req_q = _make_request(
            case_id="case_q_dir",
            as_of=as_of,
            objective="net_value",
            outcome_value_usd=None,
            question=(
                "Boston is closed for this buy. "
                "The shared cap covers ad_1 and ad_2 together. "
                "The shared cap published and effective on 2026-12-10 is $110. "
                "The signed contribution terms published and effective on 2026-12-15 are $20 per qualifying unit for ad_1 and -$5 for ad_2. "
                "These amounts already reflect returns and offer credits."
            ),
        )
        sc_bos = ScopeEvidence(
            scope=_make_scope(scope_id="sc_bos", case_id=req_q.case_id, region="Boston", max_spend_usd=Decimal("100")),
            deliveries=(_make_de(scope_id="sc_bos", ad_id="ad_1", delivery_id="del_bos"),),
            ad_limits=(),
        )
        sc_ca = ScopeEvidence(
            scope=_make_scope(scope_id="sc_ca", case_id=req_q.case_id, region="California", max_spend_usd=Decimal("100")),
            deliveries=(
                _make_de(scope_id="sc_ca", ad_id="ad_1", delivery_id="del_ca1", spend_usd=Decimal("100"), outcome_count=20),
                _make_de(scope_id="sc_ca", ad_id="ad_2", delivery_id="del_ca2", spend_usd=Decimal("100"), outcome_count=20),
            ),
            ad_limits=(),
        )
        table_q = derive_funding_candidates(_build_graph(req_q, client_scopes=(sc_bos, sc_ca)))
        self.assertEqual(table_q.for_pair("sc_bos", "ad_1").disposition, "ineligible")  # type: ignore[union-attr]
        self.assertIn("scope_region_excluded", {r.code for r in table_q.for_pair("sc_bos", "ad_1").rejection_reasons})  # type: ignore[union-attr]
        c_ca1 = table_q.for_pair("sc_ca", "ad_1")
        c_ca2 = table_q.for_pair("sc_ca", "ad_2")
        assert c_ca1 is not None and c_ca2 is not None
        self.assertEqual(c_ca1.primary_metric.value, Decimal("300.00"))
        self.assertEqual(c_ca2.primary_metric.value, Decimal("-200.00"))
        self.assertTrue(c_ca1.directives.in_shared_cap_group)
        self.assertEqual(c_ca1.directives.active_shared_cap_usd, Decimal("110"))
        self.assertIn("case_q_dir", c_ca1.source_ids)

    def test_peer_isolation_zero_candidates_and_provenance_guards(self) -> None:
        as_of = date(2026, 12, 16)
        req = _make_request(case_id="case_zero", as_of=as_of, budget_usd=Decimal("150"), secondary_operator="<=", secondary_limit_pct=Decimal("2"))
        sc_client = ScopeEvidence(
            scope=_make_scope(scope_id="sc_c", case_id=req.case_id, max_spend_usd=Decimal("150")),
            deliveries=(_make_de(scope_id="sc_c", ad_id="ad_1", delivery_id="del_c1", secondary_num=5, secondary_den=100),),
            ad_limits=(),
        )
        sc_peer = ScopeEvidence(
            scope=_make_scope(scope_id="sc_p", case_id=None, provenance="peer", max_spend_usd=Decimal("150")),
            deliveries=(_make_de(scope_id="sc_p", ad_id="ad_peer", delivery_id="del_p1", secondary_num=1, secondary_den=100, provenance="peer"),),
            ad_limits=(),
        )
        graph = _build_graph(req, client_scopes=(sc_client,), peer_scopes=(sc_peer,))
        table = derive_funding_candidates(graph, include_peer_benchmarks=True)

        # Zero supported client candidates; peer never enters candidates!
        self.assertEqual(table.supported_candidates, ())
        self.assertIsNotNone(table.zero_supported_candidates_reason)
        self.assertEqual({c.scope_id for c in table.candidates}, {"sc_c"})
        self.assertEqual(len(table.peer_benchmarks), 1)
        self.assertFalse(table.peer_benchmarks[0].can_drive_funding_decision)

        # Case ID mismatch in precomputed directive_spec fails closed
        other_spec = parse_request_directives(_make_request(case_id="case_other", as_of=as_of))
        with self.assertRaises(CandidateProvenanceError):
            derive_funding_candidates(graph, directive_spec=other_spec)

    def test_adversarial_ambiguous_worst_case_target_and_multi_delivery_dual_safety(self) -> None:
        as_of = date(2026, 12, 16)

        # Two pending candidates both matching cohort size 100 -> must fail closed (never guess!)
        req_amb = _make_request(
            case_id="case_wc_amb",
            as_of=as_of,
            budget_usd=Decimal("140"),
            secondary_operator="<=",
            secondary_limit_pct=Decimal("2"),
            question=(
                "This flight has a fixed 100-checkout cohort: 98 have been adjudicated and two are unresolved. "
                "Each unresolved checkout can add at most one misroute. "
                "The audit records 0 misroutes among the 98 adjudicated checkouts. "
                "Require the worst-case rate to be at or below the 2% limit."
            ),
        )
        sc_amb = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_amb.case_id, max_spend_usd=Decimal("140")),
            deliveries=(
                _make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="del_1", secondary_num=None, secondary_den=100, secondary_settles=date(2026, 12, 20)),
                _make_de(scope_id="sc_1", ad_id="ad_2", delivery_id="del_2", secondary_num=None, secondary_den=100, secondary_settles=date(2026, 12, 20)),
            ),
            ad_limits=(),
        )
        t_amb = derive_funding_candidates(_build_graph(req_amb, client_scopes=(sc_amb,)))
        self.assertEqual(t_amb.supported_candidates, ())
        for ad_id in ("ad_1", "ad_2"):
            c = t_amb.for_pair("sc_1", ad_id)
            assert c is not None
            self.assertEqual(c.disposition, "unsupported")
            self.assertIn("ambiguous_worst_case_cohort_target", {r.code for r in c.holdout_reasons})

        # Pooled multi-delivery candidate with dual safety: delivery 1 has 0 misroutes, delivery 2 has 1 -> ineligible!
        req_dual_pool = _make_request(
            case_id="case_dual_pool",
            as_of=as_of,
            secondary_metric="first_attempt_share",
            secondary_operator=">=",
            secondary_limit_pct=Decimal("95"),
            question="Spend only if both safety checks pass. Require zero live-mode misroutes.",
        )
        ab_c = _make_ab(comparison_id="ab_dp", arm_id="arm_01", delivery_id="del_c")
        ab_t1 = _make_ab(comparison_id="ab_dp", arm_id="arm_02", delivery_id="del_t1")
        ab_t2 = _make_ab(comparison_id="ab_dp", arm_id="arm_02", delivery_id="del_t2")
        sc_dp = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_dual_pool.case_id, max_spend_usd=Decimal("100")),
            deliveries=(
                _make_de(
                    scope_id="sc_1", ad_id="ad_c", delivery_id="del_c",
                    secondary_metric="first_attempt_share", secondary_num=96, secondary_den=100,
                    extra_secondary=(_make_secondary(report_id="sec_lm_c", delivery_id="del_c", metric="live_mode_misrouting_rate", numerator=0, denominator=200, reported_on=date(2026, 12, 12), settles_on=None),),
                    ab_assignments=(ab_c,),
                ),
                _make_de(
                    scope_id="sc_1", ad_id="ad_t", delivery_id="del_t1",
                    secondary_metric="first_attempt_share", secondary_num=97, secondary_den=100,
                    extra_secondary=(_make_secondary(report_id="sec_lm_t1", delivery_id="del_t1", metric="live_mode_misrouting_rate", numerator=0, denominator=200, reported_on=date(2026, 12, 12), settles_on=None),),
                    ab_assignments=(ab_t1,),
                ),
                _make_de(
                    scope_id="sc_1", ad_id="ad_t", delivery_id="del_t2",
                    secondary_metric="first_attempt_share", secondary_num=97, secondary_den=100,
                    extra_secondary=(_make_secondary(report_id="sec_lm_t2", delivery_id="del_t2", metric="live_mode_misrouting_rate", numerator=1, denominator=200, reported_on=date(2026, 12, 12), settles_on=None),),
                    ab_assignments=(ab_t2,),
                ),
            ),
            ad_limits=(),
        )
        comp_dp = ComparisonEvidence(comparison_id="ab_dp", provenance="client", assignments=(ab_c, ab_t1, ab_t2))
        t_dp = derive_funding_candidates(_build_graph(req_dual_pool, client_scopes=(sc_dp,), client_comparisons=(comp_dp,)))
        c_t = t_dp.for_pair("sc_1", "ad_t")
        assert c_t is not None
        self.assertEqual(c_t.disposition, "ineligible")
        self.assertIn("dual_safety_live_mode_misroute_failed", {r.code for r in c_t.rejection_reasons})

    def test_same_date_conflicting_live_mode_tie_fails_closed(self) -> None:
        as_of = date(2026, 12, 16)
        req = _make_request(
            case_id="case_tie_conflict",
            as_of=as_of,
            secondary_metric="first_attempt_share",
            secondary_operator=">=",
            secondary_limit_pct=Decimal("95"),
            question="Spend only if both safety checks pass. Require zero live-mode misroutes.",
        )
        # Same-date conflicting live-mode audits: sec_1 fails (1/200), sec_2 passes (0/200) -> MUST fail closed!
        sc = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req.case_id, max_spend_usd=Decimal("100")),
            deliveries=(
                _make_de(
                    scope_id="sc_1", ad_id="ad_conflict", delivery_id="del_conflict",
                    secondary_metric="first_attempt_share", secondary_num=96, secondary_den=100,
                    extra_secondary=(
                        _make_secondary(report_id="sec_1", delivery_id="del_conflict", metric="live_mode_misrouting_rate", numerator=1, denominator=200, reported_on=date(2026, 12, 12), settles_on=None),
                        _make_secondary(report_id="sec_2", delivery_id="del_conflict", metric="live_mode_misrouting_rate", numerator=0, denominator=200, reported_on=date(2026, 12, 12), settles_on=None),
                    ),
                ),
                # Identical same-date duplicates both 0/200 -> should pass stably picking lowest report_id
                _make_de(
                    scope_id="sc_1", ad_id="ad_dup_ok", delivery_id="del_dup_ok",
                    secondary_metric="first_attempt_share", secondary_num=96, secondary_den=100,
                    extra_secondary=(
                        _make_secondary(report_id="sec_b", delivery_id="del_dup_ok", metric="live_mode_misrouting_rate", numerator=0, denominator=200, reported_on=date(2026, 12, 12), settles_on=None),
                        _make_secondary(report_id="sec_a", delivery_id="del_dup_ok", metric="live_mode_misrouting_rate", numerator=0, denominator=200, reported_on=date(2026, 12, 12), settles_on=None),
                    ),
                ),
            ),
            ad_limits=(),
        )
        table = derive_funding_candidates(_build_graph(req, client_scopes=(sc,)))
        c_conf = table.for_pair("sc_1", "ad_conflict")
        assert c_conf is not None
        self.assertEqual(c_conf.disposition, "ineligible")
        self.assertFalse(c_conf.can_fund)
        self.assertIn("dual_safety_conflicting_live_mode_audit", {r.code for r in c_conf.rejection_reasons})
        self.assertIn("sec_1", c_conf.source_ids)
        self.assertIn("sec_2", c_conf.source_ids)

        c_ok = table.for_pair("sc_1", "ad_dup_ok")
        assert c_ok is not None
        self.assertEqual(c_ok.disposition, "supported")
        self.assertIn("sec_a", c_ok.source_ids)

    def test_precomputed_eligibility_and_metrics_cannot_bypass_directives_or_overrides(self) -> None:
        as_of = date(2026, 12, 16)

        # 1. Precomputed case_eligibility without excluded_regions cannot fund Boston
        req_reg = _make_request(
            case_id="case_pre_reg",
            as_of=as_of,
            question="Boston is closed for this buy.",
        )
        sc_bos = ScopeEvidence(
            scope=_make_scope(scope_id="sc_bos", case_id=req_reg.case_id, region="Boston", max_spend_usd=Decimal("100")),
            deliveries=(_make_de(scope_id="sc_bos", ad_id="ad_1", delivery_id="del_bos"),),
            ad_limits=(),
        )
        g_reg = _build_graph(req_reg, client_scopes=(sc_bos,))
        stale_elig_reg = evaluate_case_eligibility(g_reg)  # without RequestConstraints!
        self.assertEqual(stale_elig_reg.for_pair("sc_bos", "ad_1").status, "eligible_supported")  # type: ignore[union-attr]
        t_reg = derive_funding_candidates(g_reg, case_eligibility=stale_elig_reg)
        self.assertEqual(t_reg.supported_candidates, ())
        self.assertIn("scope_region_excluded", {r.code for r in t_reg.for_pair("sc_bos", "ad_1").rejection_reasons})  # type: ignore[union-attr]

        # 2. Precomputed case_eligibility without min_confirmed_outcomes cannot fund under-threshold candidate
        req_min = _make_request(
            case_id="case_pre_min",
            as_of=as_of,
            question="Require at least 25 confirmed outcomes.",
        )
        sc_min = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_min.case_id, max_spend_usd=Decimal("100")),
            deliveries=(_make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="del_1", outcome_count=10),),
            ad_limits=(),
        )
        g_min = _build_graph(req_min, client_scopes=(sc_min,))
        stale_elig_min = evaluate_case_eligibility(g_min)
        t_min = derive_funding_candidates(g_min, case_eligibility=stale_elig_min)
        self.assertEqual(t_min.supported_candidates, ())
        self.assertIn("insufficient_confirmed_outcomes", {r.code for r in t_min.for_pair("sc_1", "ad_1").holdout_reasons})  # type: ignore[union-attr]

        # 3. Precomputed case_eligibility without require_indivisible_block cannot fund ad lacking signed block
        req_blk = _make_request(
            case_id="case_pre_blk",
            as_of=as_of,
            question="Book at most one complete block at its signed amount. No partial blocks.",
        )
        sc_blk = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_blk.case_id, max_spend_usd=Decimal("100")),
            deliveries=(_make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="del_1"),),
            ad_limits=(),
        )
        g_blk = _build_graph(req_blk, client_scopes=(sc_blk,))
        stale_elig_blk = evaluate_case_eligibility(g_blk)
        t_blk = derive_funding_candidates(g_blk, case_eligibility=stale_elig_blk)
        self.assertEqual(t_blk.supported_candidates, ())
        self.assertIn("missing_signed_indivisible_block", {r.code for r in t_blk.for_pair("sc_1", "ad_1").rejection_reasons})  # type: ignore[union-attr]

        # 4. Contradictory numeric precomputed case_metrics raises CandidateDerivationError
        req_ov = _make_request(
            case_id="case_pre_ov",
            as_of=as_of,
            objective="net_value",
            outcome_value_usd=None,
            question="The signed contribution terms published and effective on 2026-12-15 are $20 per qualifying unit for ad_1. These amounts already reflect returns and offer credits.",
        )
        sc_ov = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_ov.case_id, max_spend_usd=Decimal("100")),
            deliveries=(_make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="del_1"),),
            ad_limits=(),
        )
        g_ov = _build_graph(req_ov, client_scopes=(sc_ov,))
        bad_metrics = calculate_case_metrics(
            g_ov,
            value_overrides={
                "del_1": MetricValueOverride(
                    outcome_value_usd=Decimal("99"),
                    incentive_cost_usd=Decimal("0"),
                    source_ids=("bogus",),
                    source_references=(),
                )
            },
        )
        with self.assertRaises(CandidateDerivationError):
            derive_funding_candidates(g_ov, case_metrics=bad_metrics)

    def test_worst_case_cohort_ineligible_scope_pooled_arm_and_language_disambiguation(self) -> None:
        as_of = date(2026, 12, 16)
        wc_q_generic = (
            "This flight has a fixed 100-checkout cohort: 98 have been adjudicated and two are unresolved. "
            "Each unresolved checkout can add at most one misroute. "
            "The audit records 0 misroutes among the 98 adjudicated checkouts. "
            "Require the worst-case rate to be at or below the 2% limit."
        )

        # False-positive regression: ineligible scope with pending 100-cohort MUST NOT block sole eligible candidate
        req_fp = _make_request(
            case_id="case_wc_fp",
            as_of=as_of,
            budget_usd=Decimal("140"),
            secondary_operator="<=",
            secondary_limit_pct=Decimal("2"),
            question=wc_q_generic,
        )
        sc_el = ScopeEvidence(
            scope=_make_scope(scope_id="sc_el", case_id=req_fp.case_id, eligible=True, max_spend_usd=Decimal("140")),
            deliveries=(_make_de(scope_id="sc_el", ad_id="ad_1", delivery_id="del_1", secondary_num=None, secondary_den=100, secondary_settles=date(2026, 12, 20)),),
            ad_limits=(),
        )
        sc_in = ScopeEvidence(
            scope=_make_scope(scope_id="sc_in", case_id=req_fp.case_id, eligible=False, max_spend_usd=Decimal("140")),
            deliveries=(_make_de(scope_id="sc_in", ad_id="ad_2", delivery_id="del_2", secondary_num=None, secondary_den=100, secondary_settles=date(2026, 12, 20)),),
            ad_limits=(),
        )
        t_fp = derive_funding_candidates(_build_graph(req_fp, client_scopes=(sc_el, sc_in)))
        c_el = t_fp.for_pair("sc_el", "ad_1")
        assert c_el is not None
        self.assertEqual(c_el.disposition, "supported")
        self.assertEqual(c_el.eligibility_status, "eligible_supported")
        self.assertTrue(c_el.evidence_quality.secondary_satisfied_by_worst_case_bound)

        # False-negative regression: single-delivery + compatible pooled arm both eligible & pending 100-cohort -> ambiguous!
        req_fn = _make_request(
            case_id="case_wc_fn",
            as_of=as_of,
            budget_usd=Decimal("140"),
            secondary_operator="<=",
            secondary_limit_pct=Decimal("2"),
            question=wc_q_generic,
        )
        ab_1 = _make_ab(comparison_id="ab_wc", arm_id="arm_01", delivery_id="del_s")
        ab_2a = _make_ab(comparison_id="ab_wc", arm_id="arm_02", delivery_id="del_p1")
        ab_2b = _make_ab(comparison_id="ab_wc", arm_id="arm_02", delivery_id="del_p2")
        sc_fn = ScopeEvidence(
            scope=_make_scope(scope_id="sc_fn", case_id=req_fn.case_id, max_spend_usd=Decimal("140")),
            deliveries=(
                _make_de(scope_id="sc_fn", ad_id="ad_s", delivery_id="del_s", secondary_num=None, secondary_den=100, secondary_settles=date(2026, 12, 20), ab_assignments=(ab_1,)),
                _make_de(scope_id="sc_fn", ad_id="ad_p", delivery_id="del_p1", secondary_num=None, secondary_den=50, secondary_settles=date(2026, 12, 20), ab_assignments=(ab_2a,)),
                _make_de(scope_id="sc_fn", ad_id="ad_p", delivery_id="del_p2", secondary_num=None, secondary_den=50, secondary_settles=date(2026, 12, 20), ab_assignments=(ab_2b,)),
            ),
            ad_limits=(),
        )
        comp_fn = ComparisonEvidence(comparison_id="ab_wc", provenance="client", assignments=(ab_1, ab_2a, ab_2b))
        t_fn = derive_funding_candidates(_build_graph(req_fn, client_scopes=(sc_fn,), client_comparisons=(comp_fn,)))
        self.assertEqual(t_fn.supported_candidates, ())
        self.assertIn("ambiguous_worst_case_cohort_target", {r.code for r in t_fn.for_pair("sc_fn", "ad_s").holdout_reasons})  # type: ignore[union-attr]
        self.assertIn("ambiguous_worst_case_cohort_target", {r.code for r in t_fn.for_pair("sc_fn", "ad_p").holdout_reasons})  # type: ignore[union-attr]

        # Language-cue disambiguation: English vs Spanish pending 100-cohorts with "Spanish variant's worst-case rate"
        req_lang = _make_request(
            case_id="case_wc_lang",
            as_of=as_of,
            budget_usd=Decimal("140"),
            secondary_operator="<=",
            secondary_limit_pct=Decimal("2"),
            question=(
                "Find the latest routing audit for the Spanish delivery. "
                "It covers a fixed 100-checkout cohort: 98 have been adjudicated and two are unresolved. "
                "Each unresolved checkout can add at most one misroute. "
                "The audit records 0 misroutes among the 98 adjudicated checkouts. "
                "Require the Spanish variant's worst-case rate to be at or below the 2% limit."
            ),
        )
        sc_en = ScopeEvidence(
            scope=_make_scope(scope_id="sc_en", case_id=req_lang.case_id, language="en-US", max_spend_usd=Decimal("140")),
            deliveries=(_make_de(scope_id="sc_en", ad_id="ad_en", delivery_id="del_en", secondary_num=None, secondary_den=100, secondary_settles=date(2026, 12, 20)),),
            ad_limits=(),
        )
        de_es = DeliveryEvidence(
            delivery=_make_delivery(delivery_id="del_es", scope_id="sc_es", ad_id="ad_es", delivery_date=date(2026, 12, 10)),
            ad=_make_ad(ad_id="ad_es", ad_copy="Prueba el enlace de pago en modo de prueba para el equipo."),
            outcome_reports=(_make_outcome(report_id="out_del_es", delivery_id="del_es", count=20, reported_on=date(2026, 12, 12), settles_on=None),),
            secondary_reports=(_make_secondary(report_id="sec_del_es", delivery_id="del_es", metric="return_rate", numerator=None, denominator=100, reported_on=date(2026, 12, 12), settles_on=date(2026, 12, 20)),),
            ab_assignments=(),
            video_segments=(),
        )
        sc_es = ScopeEvidence(
            scope=_make_scope(scope_id="sc_es", case_id=req_lang.case_id, language="es-US", max_spend_usd=Decimal("140")),
            deliveries=(de_es,),
            ad_limits=(),
        )
        t_lang = derive_funding_candidates(_build_graph(req_lang, client_scopes=(sc_en, sc_es)))
        self.assertEqual([(c.scope_id, c.ad_variant_id) for c in t_lang.supported_candidates], [("sc_es", "ad_es")])
        self.assertEqual(t_lang.for_pair("sc_en", "ad_en").disposition, "unsupported")  # type: ignore[union-attr]

    def test_blocking_directive_conflicts_fail_closed(self) -> None:
        as_of = date(2026, 12, 16)

        # 1. conflicting_min_confirmed_outcomes
        req_m = _make_request(
            case_id="case_c_min",
            as_of=as_of,
            question="Require at least 10 confirmed outcomes. Require at least 20 confirmed outcomes.",
        )
        sc_m = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_m.case_id, max_spend_usd=Decimal("100")),
            deliveries=(_make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="del_1", outcome_count=50),),
            ad_limits=(),
        )
        t_m = derive_funding_candidates(_build_graph(req_m, client_scopes=(sc_m,)))
        self.assertEqual(t_m.supported_candidates, ())
        self.assertIn("directive_conflict_conflicting_min_confirmed_outcomes", {r.code for r in t_m.for_pair("sc_1", "ad_1").rejection_reasons})  # type: ignore[union-attr]

        # 2. conflicting_audited_rate_floor
        req_f = _make_request(
            case_id="case_c_floor",
            as_of=as_of,
            secondary_operator=">=",
            secondary_limit_pct=Decimal("80"),
            question="The audited rate must be at least 80%. The audited rate must be at least 90%.",
        )
        sc_f = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_f.case_id, max_spend_usd=Decimal("100")),
            deliveries=(_make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="del_1", secondary_num=95, secondary_den=100),),
            ad_limits=(),
        )
        t_f = derive_funding_candidates(_build_graph(req_f, client_scopes=(sc_f,)))
        self.assertEqual(t_f.supported_candidates, ())
        self.assertIn("directive_conflict_conflicting_audited_rate_floor", {r.code for r in t_f.for_pair("sc_1", "ad_1").rejection_reasons})  # type: ignore[union-attr]

        # 3. conflicting_ad_contribution_terms MUST NOT silently fall back to request.outcome_value_usd!
        req_c = _make_request(
            case_id="case_c_contrib",
            as_of=as_of,
            objective="net_value",
            outcome_value_usd=Decimal("15"),
            question="Contribution is $20 per qualifying unit for ad_1. Contribution is $25 per qualifying unit for ad_1.",
        )
        sc_c = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_c.case_id, max_spend_usd=Decimal("100")),
            deliveries=(
                _make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="del_1"),
                _make_de(scope_id="sc_1", ad_id="ad_2", delivery_id="del_2"),
            ),
            ad_limits=(),
        )
        t_c = derive_funding_candidates(_build_graph(req_c, client_scopes=(sc_c,)))
        self.assertEqual(t_c.for_pair("sc_1", "ad_1").disposition, "ineligible")  # type: ignore[union-attr]
        self.assertIn("directive_conflict_conflicting_ad_contribution_terms", {r.code for r in t_c.for_pair("sc_1", "ad_1").rejection_reasons})  # type: ignore[union-attr]
        self.assertEqual(t_c.for_pair("sc_1", "ad_2").disposition, "supported")  # type: ignore[union-attr]

    def test_explicit_booking_block_enforcement_and_headroom_failures(self) -> None:
        as_of = date(2026, 12, 16)

        # Block exceeds budget -> ineligible
        req_b = _make_request(
            case_id="case_eb_bud",
            as_of=as_of,
            budget_usd=Decimal("100"),
            question="We can run one more $125 block for Target.",
        )
        sc_b = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_b.case_id, max_spend_usd=Decimal("150")),
            deliveries=(_make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="del_1"),),
            ad_limits=(),
        )
        t_b = derive_funding_candidates(_build_graph(req_b, client_scopes=(sc_b,)))
        c_b = t_b.for_pair("sc_1", "ad_1")
        assert c_b is not None
        self.assertEqual(c_b.disposition, "ineligible")
        self.assertEqual(c_b.indivisible_block_usd, Decimal("125"))
        self.assertEqual(c_b.min_spend_usd, Decimal("125"))
        self.assertIn("explicit_block_exceeds_headroom", {r.code for r in c_b.rejection_reasons})

        # Block exceeds scope cap -> ineligible
        req_s = _make_request(
            case_id="case_eb_sc",
            as_of=as_of,
            budget_usd=Decimal("200"),
            question="We can run one more $125 block for Target.",
        )
        sc_s = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_s.case_id, max_spend_usd=Decimal("100")),
            deliveries=(_make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="del_1"),),
            ad_limits=(),
        )
        t_s = derive_funding_candidates(_build_graph(req_s, client_scopes=(sc_s,)))
        self.assertEqual(t_s.for_pair("sc_1", "ad_1").disposition, "ineligible")  # type: ignore[union-attr]
        self.assertIn("explicit_block_exceeds_headroom", {r.code for r in t_s.for_pair("sc_1", "ad_1").rejection_reasons})  # type: ignore[union-attr]

        # Affordable explicit block clamps max_blocks_to_book=1 headroom cleanly and sets min_spend_usd & indivisible_block_usd
        sc_ok = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_s.case_id, max_spend_usd=Decimal("200")),
            deliveries=(_make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="del_1"),),
            ad_limits=(),
        )
        t_ok = derive_funding_candidates(_build_graph(req_s, client_scopes=(sc_ok,)))
        c_ok = t_ok.for_pair("sc_1", "ad_1")
        assert c_ok is not None
        self.assertEqual(c_ok.disposition, "supported")
        self.assertEqual(c_ok.feasible_max_spend_usd, Decimal("125"))
        self.assertEqual(c_ok.min_spend_usd, Decimal("125"))
        self.assertEqual(c_ok.indivisible_block_usd, Decimal("125"))
        self.assertIn("explicit_block", c_ok.binding_constraints)

    def test_ab_cartesian_false_join_duplicate_pooled_links_zero_budget_and_undelivered_ads(self) -> None:
        as_of = date(2026, 12, 16)

        # 1. Cartesian product false-join prevention: arm spans (sc_1, ad_1) + (sc_2, ad_2); (sc_1, ad_2) must NOT match!
        req_cart = _make_request(case_id="case_cart", as_of=as_of, budget_usd=Decimal("100"))
        ab_a = _make_ab(comparison_id="ab_cart", arm_id="arm_01", delivery_id="del_c")
        ab_b1 = _make_ab(comparison_id="ab_cart", arm_id="arm_02", delivery_id="del_s1a1")
        ab_b2 = _make_ab(comparison_id="ab_cart", arm_id="arm_02", delivery_id="del_s2a2")
        sc_1 = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_cart.case_id, max_spend_usd=Decimal("100")),
            deliveries=(
                _make_de(scope_id="sc_1", ad_id="ad_c", delivery_id="del_c", ab_assignments=(ab_a,)),
                _make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="del_s1a1", ab_assignments=(ab_b1,)),
                _make_de(scope_id="sc_1", ad_id="ad_2", delivery_id="del_s1a2"),
            ),
            ad_limits=(),
        )
        sc_2 = ScopeEvidence(
            scope=_make_scope(scope_id="sc_2", case_id=req_cart.case_id, max_spend_usd=Decimal("100")),
            deliveries=(
                _make_de(scope_id="sc_2", ad_id="ad_2", delivery_id="del_s2a2", ab_assignments=(ab_b2,)),
            ),
            ad_limits=(),
        )
        comp_cart = ComparisonEvidence(comparison_id="ab_cart", provenance="client", assignments=(ab_a, ab_b1, ab_b2))
        t_cart = derive_funding_candidates(_build_graph(req_cart, client_scopes=(sc_1, sc_2), client_comparisons=(comp_cart,)))
        c_s1a2 = t_cart.for_pair("sc_1", "ad_2")
        assert c_s1a2 is not None
        self.assertEqual(c_s1a2.comparisons, ())
        self.assertEqual(c_s1a2.excluded_comparison_ids, ())

        # 2. Duplicate matching pooled comparisons: ONLY the selected comparison sets used_for_pooled_metrics=True
        req_dup = _make_request(case_id="case_dup_pool", as_of=as_of, budget_usd=Decimal("100"))
        ab1_c = _make_ab(comparison_id="ab_1", arm_id="arm_01", delivery_id="del_c")
        ab1_t1 = _make_ab(comparison_id="ab_1", arm_id="arm_02", delivery_id="del_t1")
        ab1_t2 = _make_ab(comparison_id="ab_1", arm_id="arm_02", delivery_id="del_t2")
        ab2_c = _make_ab(comparison_id="ab_2", arm_id="arm_01", delivery_id="del_c")
        ab2_t1 = _make_ab(comparison_id="ab_2", arm_id="arm_02", delivery_id="del_t1")
        ab2_t2 = _make_ab(comparison_id="ab_2", arm_id="arm_02", delivery_id="del_t2")
        sc_dup = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_dup.case_id, max_spend_usd=Decimal("100")),
            deliveries=(
                _make_de(scope_id="sc_1", ad_id="ad_c", delivery_id="del_c", ab_assignments=(ab1_c, ab2_c)),
                _make_de(scope_id="sc_1", ad_id="ad_t", delivery_id="del_t1", ab_assignments=(ab1_t1, ab2_t1)),
                _make_de(scope_id="sc_1", ad_id="ad_t", delivery_id="del_t2", ab_assignments=(ab1_t2, ab2_t2)),
            ),
            ad_limits=(),
        )
        c1 = ComparisonEvidence(comparison_id="ab_1", provenance="client", assignments=(ab1_c, ab1_t1, ab1_t2))
        c2 = ComparisonEvidence(comparison_id="ab_2", provenance="client", assignments=(ab2_c, ab2_t1, ab2_t2))
        t_dup = derive_funding_candidates(_build_graph(req_dup, client_scopes=(sc_dup,), client_comparisons=(c1, c2)))
        c_t = t_dup.for_pair("sc_1", "ad_t")
        assert c_t is not None
        used_links = [lnk.comparison_id for lnk in c_t.comparisons if lnk.used_for_pooled_metrics]
        self.assertEqual(used_links, ["ab_1"])

        # 3. Zero budget and include_undelivered_campaign_ads=True (aggregation_mode="none")
        req_z = _make_request(case_id="case_zero_bud", as_of=as_of, budget_usd=Decimal("0"))
        sc_z = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_z.case_id, max_spend_usd=Decimal("100")),
            deliveries=(_make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="del_1"),),
            ad_limits=(),
        )
        sc_z2 = ScopeEvidence(
            scope=_make_scope(scope_id="sc_2", case_id=req_z.case_id, max_spend_usd=Decimal("100")),
            deliveries=(),
            ad_limits=(),
        )
        t_z = derive_funding_candidates(
            _build_graph(req_z, client_scopes=(sc_z, sc_z2)),
            include_undelivered_campaign_ads=True,
        )
        self.assertEqual(t_z.supported_candidates, ())
        self.assertIn("$0", t_z.zero_supported_candidates_reason or "")
        c_undel = t_z.for_pair("sc_2", "ad_1")
        assert c_undel is not None
        self.assertEqual(c_undel.evidence_quality.aggregation_mode, "none")
        self.assertEqual(c_undel.disposition, "ineligible")

    def test_conflicting_delivery_value_overrides_fails_closed(self) -> None:
        from hro.candidates import CandidateDeriver, _ReferenceIndex

        as_of = date(2026, 12, 16)
        req = _make_request(case_id="case_ov_conf", as_of=as_of, objective="net_value", outcome_value_usd=Decimal("10"))
        sc_ev = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req.case_id, max_spend_usd=Decimal("100")),
            deliveries=(
                _make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="del_1"),
                _make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="del_2"),
            ),
            ad_limits=(),
        )
        graph = _build_graph(req, client_scopes=(sc_ev,))
        spec = parse_request_directives(req)
        metrics = calculate_case_metrics(graph)
        elig = evaluate_case_eligibility(graph, case_metrics=metrics)
        cand_elig = elig.for_pair("sc_1", "ad_1")
        assert cand_elig is not None
        ov1 = MetricValueOverride(outcome_value_usd=Decimal("10"), incentive_cost_usd=None, source_ids=("s1",), source_references=())
        ov2 = MetricValueOverride(outcome_value_usd=Decimal("20"), incentive_cost_usd=None, source_ids=("s2",), source_references=())
        deriver = CandidateDeriver()
        ref_idx = _ReferenceIndex(graph.references)
        staged = deriver._stage_one_candidate(
            graph=graph,
            ref_index=ref_idx,
            scope=sc_ev.scope,
            elig=cand_elig,
            pair_deliveries=sc_ev.deliveries,
            pair_metrics=tuple(metrics.client_metrics),
            spec=spec,
            comp_links=(),
            excluded_comp_ids=(),
            pooled_arm=None,
            applied_overrides={"del_1": ov1, "del_2": ov2},
            conflicted_contrib_ads=set(),
        )
        cand = deriver._finalize_one_candidate(
            staged=staged,
            graph=graph,
            ref_index=ref_idx,
            spec=spec,
            wc_target_ambiguous=False,
        )
        self.assertEqual(cand.disposition, "ineligible")
        self.assertFalse(cand.can_fund)
        self.assertIsNone(cand.metric_value_override)
        self.assertIn("conflicting_delivery_value_overrides", {r.code for r in cand.rejection_reasons})

    def test_reference_index_request_refs_attached_to_conflicts_blocks_holdouts_and_wc(self) -> None:
        from hro.candidates import _ReferenceIndex

        as_of = date(2026, 12, 16)
        req = _make_request(
            case_id="case_req_refs",
            as_of=as_of,
            budget_usd=Decimal("100"),
            question=(
                "We can run one more $125 block for Target. "
                "Spend only if both safety checks pass. "
                "Require at least 10 confirmed outcomes. Require at least 20 confirmed outcomes."
            ),
        )
        sc = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req.case_id, max_spend_usd=Decimal("100")),
            deliveries=(_make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="del_1"),),
            ad_limits=(),
        )
        graph = _build_graph(req, client_scopes=(sc,))
        idx = _ReferenceIndex(graph.references)
        req_refs = idx.request_refs("case_req_refs")
        self.assertEqual(len(req_refs), 1)
        self.assertEqual(req_refs[0].source_type, "marketing_request")
        self.assertEqual(req_refs[0].provenance, "request")

        table = derive_funding_candidates(graph)
        cand = table.for_pair("sc_1", "ad_1")
        assert cand is not None
        # Directive conflict rejection and missing live-mode holdout carry marketing_request EvidenceReference
        conf_rej = next(r for r in cand.rejection_reasons if r.code == "directive_conflict_conflicting_min_confirmed_outcomes")
        self.assertTrue(any(ref.source_type == "marketing_request" for ref in conf_rej.source_references))
        hold_dual = next(r for r in cand.holdout_reasons if r.code == "dual_safety_live_mode_audit_unconfirmed")
        self.assertTrue(any(ref.source_type == "marketing_request" for ref in hold_dual.source_references))

        # Explicit block failure carries marketing_request ref AND binding_constraints == ("explicit_block",)
        req_blk = _make_request(
            case_id="case_blk_ref",
            as_of=as_of,
            budget_usd=Decimal("100"),
            question="We can run one more $125 block for Target.",
        )
        sc_blk = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_blk.case_id, max_spend_usd=Decimal("150")),
            deliveries=(_make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="del_1"),),
            ad_limits=(),
        )
        t_blk = derive_funding_candidates(_build_graph(req_blk, client_scopes=(sc_blk,)))
        c_blk = t_blk.for_pair("sc_1", "ad_1")
        assert c_blk is not None
        self.assertEqual(c_blk.binding_constraints, ("explicit_block",))
        blk_rej = next(r for r in c_blk.rejection_reasons if r.code == "explicit_block_exceeds_headroom")
        self.assertTrue(any(ref.source_type == "marketing_request" for ref in blk_rej.source_references))

        # Worst-case cohort warning carries BOTH marketing_request and secondary_report refs
        req_wc = _make_request(
            case_id="case_wc_ref",
            as_of=as_of,
            budget_usd=Decimal("140"),
            secondary_operator="<=",
            secondary_limit_pct=Decimal("2"),
            question=(
                "This flight has a fixed 100-checkout cohort: 98 have been adjudicated and two are unresolved. "
                "Each unresolved checkout can add at most one misroute. "
                "The audit records 0 misroutes among the 98 adjudicated checkouts. "
                "Require the worst-case rate to be at or below the 2% limit."
            ),
        )
        sc_wc = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_wc.case_id, max_spend_usd=Decimal("140")),
            deliveries=(
                _make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="del_1", secondary_num=None, secondary_den=100, secondary_settles=date(2026, 12, 20)),
            ),
            ad_limits=(),
        )
        t_wc = derive_funding_candidates(_build_graph(req_wc, client_scopes=(sc_wc,)))
        c_wc = t_wc.for_pair("sc_1", "ad_1")
        assert c_wc is not None
        wc_warn = next(w for w in c_wc.warnings if w.code == "secondary_bound_satisfied_by_worst_case")
        self.assertEqual({ref.source_type for ref in wc_warn.source_references}, {"marketing_request", "secondary_report"})

    def test_malformed_live_mode_secondary_reports_fail_closed(self) -> None:
        as_of = date(2026, 12, 16)
        req = _make_request(
            case_id="case_malformed_lm",
            as_of=as_of,
            secondary_metric="first_attempt_share",
            secondary_operator=">=",
            secondary_limit_pct=Decimal("95"),
            question="Spend only if both safety checks pass. Require zero live-mode misroutes.",
        )
        sc = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req.case_id, max_spend_usd=Decimal("100")),
            deliveries=(
                # -1 / 200 (negative numerator) -> invalid, ineligible
                _make_de(
                    scope_id="sc_1", ad_id="ad_neg_num", delivery_id="del_neg_num",
                    secondary_metric="first_attempt_share", secondary_num=96, secondary_den=100,
                    extra_secondary=(_make_secondary(report_id="sec_neg", delivery_id="del_neg_num", metric="live_mode_misrouting_rate", numerator=-1, denominator=200, reported_on=date(2026, 12, 12), settles_on=None),),
                ),
                # 201 / 200 (numerator > denominator) -> invalid, ineligible
                _make_de(
                    scope_id="sc_1", ad_id="ad_gt_den", delivery_id="del_gt_den",
                    secondary_metric="first_attempt_share", secondary_num=96, secondary_den=100,
                    extra_secondary=(_make_secondary(report_id="sec_gt", delivery_id="del_gt_den", metric="live_mode_misrouting_rate", numerator=201, denominator=200, reported_on=date(2026, 12, 12), settles_on=None),),
                ),
                # 0 / 0 (zero denominator) -> invalid, ineligible
                _make_de(
                    scope_id="sc_1", ad_id="ad_zero_den", delivery_id="del_zero_den",
                    secondary_metric="first_attempt_share", secondary_num=96, secondary_den=100,
                    extra_secondary=(_make_secondary(report_id="sec_zero", delivery_id="del_zero_den", metric="live_mode_misrouting_rate", numerator=0, denominator=0, reported_on=date(2026, 12, 12), settles_on=None),),
                ),
                # 0 / -10 (negative denominator) -> invalid, ineligible
                _make_de(
                    scope_id="sc_1", ad_id="ad_neg_den", delivery_id="del_neg_den",
                    secondary_metric="first_attempt_share", secondary_num=96, secondary_den=100,
                    extra_secondary=(_make_secondary(report_id="sec_neg_d", delivery_id="del_neg_den", metric="live_mode_misrouting_rate", numerator=0, denominator=-10, reported_on=date(2026, 12, 12), settles_on=None),),
                ),
                # 0 / 200 (valid settled zero) -> supported!
                _make_de(
                    scope_id="sc_1", ad_id="ad_valid_zero", delivery_id="del_valid_zero",
                    secondary_metric="first_attempt_share", secondary_num=96, secondary_den=100,
                    extra_secondary=(_make_secondary(report_id="sec_ok", delivery_id="del_valid_zero", metric="live_mode_misrouting_rate", numerator=0, denominator=200, reported_on=date(2026, 12, 12), settles_on=None),),
                ),
            ),
            ad_limits=(),
        )
        table = derive_funding_candidates(_build_graph(req, client_scopes=(sc,)))
        for bad_ad in ("ad_neg_num", "ad_gt_den", "ad_zero_den", "ad_neg_den"):
            with self.subTest(malformed_ad=bad_ad):
                c = table.for_pair("sc_1", bad_ad)
                assert c is not None
                self.assertEqual(c.disposition, "ineligible")
                self.assertFalse(c.can_fund)
                self.assertIn("dual_safety_live_mode_audit_invalid", {r.code for r in c.rejection_reasons})

        c_valid = table.for_pair("sc_1", "ad_valid_zero")
        assert c_valid is not None
        self.assertEqual(c_valid.disposition, "supported")
        self.assertTrue(c_valid.can_fund)

    def test_mismatched_precomputed_eligibility_warnings_and_tightened_wc_ambiguity(self) -> None:
        as_of = date(2026, 12, 16)

        # 1. Overridden case_metrics + stale un-overridden case_eligibility recomputes cleanly (no stale primary_metric_unavailable)
        req_ov = _make_request(
            case_id="case_stale_elig",
            as_of=as_of,
            objective="net_value",
            outcome_value_usd=None,
            question="The signed contribution terms published and effective on 2026-12-15 are $20 per qualifying unit for ad_1. These amounts already reflect returns and offer credits.",
        )
        sc_ov = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_ov.case_id, max_spend_usd=Decimal("100")),
            deliveries=(_make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="del_1"),),
            ad_limits=(),
        )
        g_ov = _build_graph(req_ov, client_scopes=(sc_ov,))
        spec_ov = parse_request_directives(req_ov)
        q_ov = build_question_value_overrides(spec_ov, g_ov)
        m_with_ov = calculate_case_metrics(g_ov, value_overrides=q_ov)
        stale_elig = evaluate_case_eligibility(g_ov)  # computed WITHOUT overrides!
        self.assertIn("primary_metric_unavailable", {r.code for r in stale_elig.for_pair("sc_1", "ad_1").rejection_reasons})  # type: ignore[union-attr]
        t_recomp = derive_funding_candidates(g_ov, case_metrics=m_with_ov, case_eligibility=stale_elig)
        c_ov = t_recomp.for_pair("sc_1", "ad_1")
        assert c_ov is not None
        self.assertEqual(c_ov.disposition, "supported")
        self.assertEqual(c_ov.holdout_reasons, ())

        # 2. Precomputed eligibility with include_undelivered_campaign_ads=False recomputes when derive asks True
        sc_empty = ScopeEvidence(
            scope=_make_scope(scope_id="sc_2", case_id=req_ov.case_id, max_spend_usd=Decimal("100")),
            deliveries=(),
            ad_limits=(),
        )
        g_undel = _build_graph(req_ov, client_scopes=(sc_ov, sc_empty))
        elig_no_undel = evaluate_case_eligibility(g_undel, include_undelivered_campaign_ads=False)
        t_undel = derive_funding_candidates(g_undel, case_eligibility=elig_no_undel, include_undelivered_campaign_ads=True)
        self.assertIsNotNone(t_undel.for_pair("sc_2", "ad_1"))

        # 3. Stale multi_delivery_pair_unpooled warning stripped on pooled arm, preserved when unpooled
        req_pool = _make_request(case_id="case_warn_strip", as_of=as_of)
        ab_c = _make_ab(comparison_id="ab_w", arm_id="arm_01", delivery_id="del_c")
        ab_p1 = _make_ab(comparison_id="ab_w", arm_id="arm_02", delivery_id="del_p1")
        ab_p2 = _make_ab(comparison_id="ab_w", arm_id="arm_02", delivery_id="del_p2")
        sc_w = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_pool.case_id, max_spend_usd=Decimal("100")),
            deliveries=(
                _make_de(scope_id="sc_1", ad_id="ad_c", delivery_id="del_c", ab_assignments=(ab_c,)),
                _make_de(scope_id="sc_1", ad_id="ad_pooled", delivery_id="del_p1", ab_assignments=(ab_p1,)),
                _make_de(scope_id="sc_1", ad_id="ad_pooled", delivery_id="del_p2", ab_assignments=(ab_p2,)),
                _make_de(scope_id="sc_1", ad_id="ad_unpooled", delivery_id="del_u1"),
                _make_de(scope_id="sc_1", ad_id="ad_unpooled", delivery_id="del_u2"),
            ),
            ad_limits=(),
        )
        comp_w = ComparisonEvidence(comparison_id="ab_w", provenance="client", assignments=(ab_c, ab_p1, ab_p2))
        t_w = derive_funding_candidates(_build_graph(req_pool, client_scopes=(sc_w,), client_comparisons=(comp_w,)))
        c_pooled = t_w.for_pair("sc_1", "ad_pooled")
        c_unpooled = t_w.for_pair("sc_1", "ad_unpooled")
        assert c_pooled is not None and c_unpooled is not None
        self.assertNotIn("multi_delivery_pair_unpooled", {w.code for w in c_pooled.warnings})
        self.assertIn("multi_delivery_pair_unpooled", {w.code for w in c_unpooled.warnings})

        # 4. Tightened WC ambiguity: sibling failing dual-safety does NOT block clean pending candidate
        req_wc_ds = _make_request(
            case_id="case_wc_ds",
            as_of=as_of,
            budget_usd=Decimal("140"),
            secondary_operator="<=",
            secondary_limit_pct=Decimal("2"),
            question=(
                "Spend only if both safety checks pass. Require zero live-mode misroutes. "
                "This flight has a fixed 100-checkout cohort: 98 have been adjudicated and two are unresolved. "
                "Each unresolved checkout can add at most one misroute. "
                "The audit records 0 misroutes among the 98 adjudicated checkouts. "
                "Require the worst-case rate to be at or below the 2% limit."
            ),
        )
        sc_wc_ds = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_wc_ds.case_id, max_spend_usd=Decimal("140")),
            deliveries=(
                _make_de(
                    scope_id="sc_1", ad_id="ad_clean", delivery_id="del_clean",
                    secondary_num=None, secondary_den=100, secondary_settles=date(2026, 12, 20),
                    extra_secondary=(_make_secondary(report_id="sec_lm_ok", delivery_id="del_clean", metric="live_mode_misrouting_rate", numerator=0, denominator=200, reported_on=date(2026, 12, 12), settles_on=None),),
                ),
                _make_de(
                    scope_id="sc_1", ad_id="ad_bad_ds", delivery_id="del_bad_ds",
                    secondary_num=None, secondary_den=100, secondary_settles=date(2026, 12, 20),
                    extra_secondary=(_make_secondary(report_id="sec_lm_bad", delivery_id="del_bad_ds", metric="live_mode_misrouting_rate", numerator=2, denominator=200, reported_on=date(2026, 12, 12), settles_on=None),),
                ),
            ),
            ad_limits=(),
        )
        t_wc_ds = derive_funding_candidates(_build_graph(req_wc_ds, client_scopes=(sc_wc_ds,)))
        self.assertEqual([c.ad_variant_id for c in t_wc_ds.supported_candidates], ["ad_clean"])
        self.assertEqual(t_wc_ds.for_pair("sc_1", "ad_bad_ds").disposition, "ineligible")  # type: ignore[union-attr]

        # 5. Tightened WC ambiguity: pooled arm whose HRO 2.2 operational_max was zeroed by pre-pooled secondary_limit_failed
        #    (split 1 confirmed 3/50=6% > 2%, split 2 pending None/50 -> pooled pending denom=100) IS counted as ambiguous!
        req_wc_p = _make_request(
            case_id="case_wc_pool_zero",
            as_of=as_of,
            budget_usd=Decimal("140"),
            secondary_operator="<=",
            secondary_limit_pct=Decimal("2"),
            question=(
                "This flight has a fixed 100-checkout cohort: 98 have been adjudicated and two are unresolved. "
                "Each unresolved checkout can add at most one misroute. "
                "The audit records 0 misroutes among the 98 adjudicated checkouts. "
                "Require the worst-case rate to be at or below the 2% limit."
            ),
        )
        ab_1 = _make_ab(comparison_id="ab_wcp", arm_id="arm_01", delivery_id="del_single")
        ab_2a = _make_ab(comparison_id="ab_wcp", arm_id="arm_02", delivery_id="del_pa")
        ab_2b = _make_ab(comparison_id="ab_wcp", arm_id="arm_02", delivery_id="del_pb")
        sc_wcp = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_wc_p.case_id, max_spend_usd=Decimal("140")),
            deliveries=(
                _make_de(scope_id="sc_1", ad_id="ad_single", delivery_id="del_single", secondary_num=None, secondary_den=100, secondary_settles=date(2026, 12, 20), ab_assignments=(ab_1,)),
                _make_de(scope_id="sc_1", ad_id="ad_pool", delivery_id="del_pa", secondary_num=3, secondary_den=50, secondary_settles=None, ab_assignments=(ab_2a,)),
                _make_de(scope_id="sc_1", ad_id="ad_pool", delivery_id="del_pb", secondary_num=None, secondary_den=50, secondary_settles=date(2026, 12, 20), ab_assignments=(ab_2b,)),
            ),
            ad_limits=(),
        )
        comp_wcp = ComparisonEvidence(comparison_id="ab_wcp", provenance="client", assignments=(ab_1, ab_2a, ab_2b))
        t_wcp = derive_funding_candidates(_build_graph(req_wc_p, client_scopes=(sc_wcp,), client_comparisons=(comp_wcp,)))
        self.assertEqual(t_wcp.supported_candidates, ())
        self.assertIn("ambiguous_worst_case_cohort_target", {r.code for r in t_wcp.for_pair("sc_1", "ad_single").holdout_reasons})  # type: ignore[union-attr]
        self.assertIn("ambiguous_worst_case_cohort_target", {r.code for r in t_wcp.for_pair("sc_1", "ad_pool").holdout_reasons})  # type: ignore[union-attr]

        # 6. Ad-scoped conflict detail when multiple ads have conflicting contribution terms
        req_multi_c = _make_request(
            case_id="case_multi_c",
            as_of=as_of,
            objective="net_value",
            outcome_value_usd=None,
            question=(
                "Contribution is $10 per qualifying unit for ad_1. Contribution is $12 per qualifying unit for ad_1. "
                "Contribution is $30 per qualifying unit for ad_2. Contribution is $35 per qualifying unit for ad_2."
            ),
        )
        sc_mc = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_multi_c.case_id, max_spend_usd=Decimal("100")),
            deliveries=(
                _make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="del_1"),
                _make_de(scope_id="sc_1", ad_id="ad_2", delivery_id="del_2"),
            ),
            ad_limits=(),
        )
        t_mc = derive_funding_candidates(_build_graph(req_multi_c, client_scopes=(sc_mc,)))
        d1 = t_mc.for_pair("sc_1", "ad_1").rejection_reasons[0].detail  # type: ignore[union-attr]
        d2 = t_mc.for_pair("sc_1", "ad_2").rejection_reasons[0].detail  # type: ignore[union-attr]
        self.assertIn("ad_id='ad_1'", d1)
        self.assertIn("ad_id='ad_2'", d2)


class RealDataSampleCandidateTests(unittest.TestCase):
    """Regression suite across all 37 published sample requests and sample_output.csv."""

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
            cls.expected_allocations = {
                row["case_id"]: json.loads(row["allocations_json"])
                for row in csv.DictReader(handle)
            }

    def test_all_37_samples_reproduce_expected_supported_inputs_and_zero_cases(self) -> None:
        self.assertEqual(len(self.sample_requests), 37)
        funded_checked = 0
        for request in self.sample_requests:
            with self.subTest(case_id=request.case_id):
                graph = build_evidence_graph(request, self.repository, self.briefs, include_peer=True)
                table = derive_funding_candidates(graph, include_peer_benchmarks=True)
                self.assertEqual(table.to_trace_json(), derive_funding_candidates(graph, include_peer_benchmarks=True).to_trace_json())

                for cand in table.candidates:
                    self.assertEqual(cand.provenance, "client")
                    self.assertTrue(cand.evidence_quality.metrics_are_observed_only)
                    self.assertGreater(len(cand.source_ids), 0)
                    self.assertGreater(len(cand.source_references), 0)

                expected = self.expected_allocations[request.case_id]
                for alloc in expected:
                    cand = table.for_pair(alloc["scope"]["scope_id"], alloc["ad_variant_id"])
                    self.assertIsNotNone(cand)
                    assert cand is not None
                    self.assertEqual(cand.disposition, "supported")
                    self.assertTrue(cand.can_fund)
                    self.assertGreaterEqual(cand.feasible_max_spend_usd, Decimal(str(alloc["allocation_usd"])))
                    funded_checked += 1

                if request.case_id in ("case_13", "case_34"):
                    self.assertEqual(table.supported_candidates, ())
                    self.assertIsNotNone(table.zero_supported_candidates_reason)

                if request.case_id == "case_01":
                    self.assertEqual(len(table.comparable_peer_benchmarks), 1)
                    self.assertEqual(table.comparable_peer_benchmarks[0].delivery_id, "delivery_724")
                    self.assertFalse(table.comparable_peer_benchmarks[0].can_drive_funding_decision)

        self.assertEqual(funded_checked, 59)


class RealDataScoredCandidateAuditTests(unittest.TestCase):
    """Targeted real-data checks and full 500-case invariant audit."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = create_config()
        cls.repository = EvidenceRepository(cls.config.paths)
        cls.briefs = load_campaign_briefs(cls.config.paths.dataset_dir / "campaign_briefs")
        cls.scored_requests = load_marketing_requests(
            cls.config.paths.dataset_dir / "marketing_requests.csv"
        )
        cls.scored_by_id = {req.case_id: req for req in cls.scored_requests}

    def test_key_pooled_unpoolable_cohort_dual_safety_and_override_scored_cases(self) -> None:
        # case_449: compatible pooled arm supported (CPO 5.32, sec 9.17%)
        t449 = derive_funding_candidates(build_evidence_graph(self.scored_by_id["case_449"], self.repository, self.briefs, include_peer=True))
        c449 = t449.for_pair("scope_206", "ad_173")
        assert c449 is not None
        self.assertEqual(c449.disposition, "supported")
        self.assertEqual(c449.evidence_quality.aggregation_mode, "pooled_ab_arm")
        self.assertEqual(c449.primary_metric.value, Decimal("5.32"))
        self.assertEqual(c449.secondary_metric.value, Decimal("9.17"))
        self.assertNotIn("multi_delivery_pair_unpooled", {w.code for w in c449.warnings})

        # case_161: compatible pooled arm fails secondary limit (10.46% > 10%)
        t161 = derive_funding_candidates(build_evidence_graph(self.scored_by_id["case_161"], self.repository, self.briefs, include_peer=True))
        c161 = t161.for_pair("scope_208", "ad_173")
        assert c161 is not None
        self.assertEqual(c161.disposition, "ineligible")
        self.assertEqual(c161.evidence_quality.aggregation_mode, "pooled_ab_arm")
        self.assertFalse(c161.secondary_limit_passed)
        self.assertIn("secondary_limit_failed", {r.code for r in c161.rejection_reasons})

        # case_52, case_219, case_541, case_596: excluded invalid comparisons must NEVER leak foreign delivery/report provenance
        for cid, scope_id, ad_id, comp_id, foreign_del in (
            ("case_52", "scope_191", "ad_167", "ab-test_52", "delivery_623"),
            ("case_219", "scope_137", "ad_146", "ab-test_219", "delivery_541"),
            ("case_541", "scope_250", "ad_187", "ab-test_541", "delivery_713"),
            ("case_596", "scope_162", "ad_156", "ab-test_596", "delivery_579"),
        ):
            with self.subTest(contaminated_case=cid):
                g_c = build_evidence_graph(self.scored_by_id[cid], self.repository, self.briefs, include_peer=True)
                t_c = derive_funding_candidates(g_c, include_peer_benchmarks=True)
                cand = t_c.for_pair(scope_id, ad_id)
                assert cand is not None
                self.assertEqual(cand.disposition, "supported")
                self.assertEqual(cand.evidence_quality.aggregation_mode, "single_delivery")
                self.assertEqual(cand.excluded_comparison_ids, (comp_id,))
                self.assertNotIn(foreign_del, cand.source_ids)
                self.assertFalse(any(ref.source_id == foreign_del for ref in cand.source_references))
                excl_warns = [w for w in cand.warnings if w.code == "unpoolable_comparison_excluded"]
                self.assertEqual(len(excl_warns), 1)
                self.assertGreater(len(excl_warns[0].source_references), 0)
                self.assertTrue(
                    all(ref.source_type == "ab_test_assignment" for ref in excl_warns[0].source_references)
                )
                if cid == "case_52":
                    self.assertEqual(cand.primary_metric.value, Decimal("8.80"))

        # case_642 vs case_643: worst-case pending cohort bound pass vs holdout + reconciled eligibility_status
        t642 = derive_funding_candidates(build_evidence_graph(self.scored_by_id["case_642"], self.repository, self.briefs, include_peer=True))
        c642 = t642.for_pair("scope_1462", "ad_191")
        assert c642 is not None
        self.assertEqual(c642.disposition, "supported")
        self.assertEqual(c642.eligibility_status, "eligible_supported")
        self.assertTrue(c642.can_fund)
        self.assertTrue(c642.evidence_quality.secondary_satisfied_by_worst_case_bound)
        assert c642.directives.worst_case_pending_cohort is not None
        self.assertEqual(c642.directives.worst_case_pending_cohort.target_language_code, "es")
        wc642_warn = next(w for w in c642.warnings if w.code == "secondary_bound_satisfied_by_worst_case")
        self.assertEqual({ref.source_type for ref in wc642_warn.source_references}, {"marketing_request", "secondary_report"})

        t643 = derive_funding_candidates(build_evidence_graph(self.scored_by_id["case_643"], self.repository, self.briefs, include_peer=True))
        c643 = t643.for_pair("scope_1464", "ad_191")
        assert c643 is not None
        self.assertEqual(c643.disposition, "unsupported")
        self.assertEqual(c643.eligibility_status, "eligible_but_unsupported")
        self.assertFalse(c643.can_fund)
        self.assertIn("worst_case_secondary_exceeds_limit", {r.code for r in c643.holdout_reasons})

        # case_382 vs case_429: dual safety checks
        t382 = derive_funding_candidates(build_evidence_graph(self.scored_by_id["case_382"], self.repository, self.briefs, include_peer=True))
        self.assertEqual(len(t382.supported_candidates), 1)
        self.assertEqual(t382.supported_candidates[0].ad_variant_id, "ad_107")

        t429 = derive_funding_candidates(build_evidence_graph(self.scored_by_id["case_429"], self.repository, self.briefs, include_peer=True))
        self.assertEqual(t429.supported_candidates, ())
        self.assertIsNotNone(t429.zero_supported_candidates_reason)

        # case_36: question-only contribution overrides + explicit $125 block + precomputed metrics consistency
        g36 = build_evidence_graph(self.scored_by_id["case_36"], self.repository, self.briefs, include_peer=True)
        t36 = derive_funding_candidates(g36)
        self.assertEqual(len(t36.supported_candidates), 2)
        self.assertTrue(all(c.primary_metric.status == "confirmed" for c in t36.supported_candidates))
        self.assertTrue(all(c.indivisible_block_usd == Decimal("125") for c in t36.supported_candidates))
        self.assertTrue(all(c.min_spend_usd == Decimal("125") for c in t36.supported_candidates))
        # Passing precomputed metrics WITHOUT overrides safely recomputes authoritative metrics
        t36_pre = derive_funding_candidates(g36, case_metrics=calculate_case_metrics(g36))
        self.assertEqual(len(t36_pre.supported_candidates), 2)
        self.assertEqual(len(t36_pre.applied_value_overrides), 2)
        self.assertTrue(all(c.primary_metric.status == "confirmed" for c in t36_pre.supported_candidates))
        # Exact reproduction from second review: valid overridden case_metrics + stale un-overridden case_eligibility
        ov36 = build_question_value_overrides(parse_request_directives(self.scored_by_id["case_36"]), g36)
        m36_with_ov = calculate_case_metrics(g36, include_peer=True, value_overrides=ov36)
        stale_elig36 = evaluate_case_eligibility(g36)
        t36_mixed = derive_funding_candidates(g36, case_metrics=m36_with_ov, case_eligibility=stale_elig36)
        self.assertEqual(len(t36_mixed.supported_candidates), 2)
        self.assertTrue(all(c.holdout_reasons == () for c in t36_mixed.supported_candidates))

        # case_293 & case_442: deduplicated custom_fixed_booking_options warning (1 per case, not 2)
        for cid in ("case_293", "case_442"):
            t_b = derive_funding_candidates(build_evidence_graph(self.scored_by_id[cid], self.repository, self.briefs))
            cf_warns = [w for w in t_b.directive_spec.warnings if w.code == "custom_fixed_booking_options"]
            self.assertEqual(len(cf_warns), 1)

        # case_59: HRO 2.2 finance override + forecast_permitted=True + observed-only invariant
        t59 = derive_funding_candidates(build_evidence_graph(self.scored_by_id["case_59"], self.repository, self.briefs, include_peer=True))
        self.assertEqual(len(t59.supported_candidates), 2)
        self.assertTrue(all(c.directives.forecast_permitted for c in t59.supported_candidates))
        self.assertTrue(all(c.evidence_quality.metrics_are_observed_only for c in t59.supported_candidates))

        # case_189: pending latest audit defers ad_140, leaving settled ad_139 supported
        t189 = derive_funding_candidates(build_evidence_graph(self.scored_by_id["case_189"], self.repository, self.briefs, include_peer=True))
        self.assertEqual([c.ad_variant_id for c in t189.supported_candidates], ["ad_139"])
        self.assertEqual(t189.for_pair("scope_415", "ad_140").disposition, "unsupported")  # type: ignore[union-attr]

    def test_all_500_scored_requests_invariants_and_isolation(self) -> None:
        self.assertEqual(len(self.scored_requests), 500)
        total_candidates = 0
        supported_total = 0
        unsupported_total = 0
        ineligible_total = 0
        pooled_candidates = 0
        excluded_unpoolable_links = 0
        zero_supported_cases = 0

        for req in self.scored_requests:
            graph = build_evidence_graph(req, self.repository, self.briefs, include_peer=True)
            table = derive_funding_candidates(graph, include_peer_benchmarks=True)
            peer_delivery_ids = {
                de.delivery.delivery_id
                for sc in (graph.peer.scopes if graph.peer is not None else ())
                for de in sc.deliveries
            }

            if not table.supported_candidates:
                zero_supported_cases += 1
                self.assertIsNotNone(table.zero_supported_candidates_reason)
            else:
                self.assertIsNone(table.zero_supported_candidates_reason)

            # Verify strict peer isolation
            for pb in table.peer_benchmarks:
                self.assertEqual(pb.provenance, "peer")
                self.assertFalse(pb.can_drive_funding_decision)

            all_client_delivery_ids = {
                de.delivery.delivery_id
                for sc in graph.client.scopes
                for de in sc.deliveries
            }

            valid_ref_identities = {ref.identity for ref in graph.references}

            # Verify ordering and every per-candidate invariant
            prev_sort_key = None
            for cand in table.candidates:
                total_candidates += 1
                self.assertEqual(cand.provenance, "client")
                self.assertTrue(peer_delivery_ids.isdisjoint(cand.delivery_ids))
                # Zero provenance leakage from foreign deliveries into candidate source_ids/source_references
                foreign_deliveries = all_client_delivery_ids - set(cand.delivery_ids)
                self.assertTrue(foreign_deliveries.isdisjoint(cand.source_ids))
                self.assertTrue(
                    all(ref.source_id not in foreign_deliveries for ref in cand.source_references)
                )
                # Every emitted EvidenceReference resolves in graph.references and is never peer-provenance;
                # every warning carries non-empty source_references (no stale multi_delivery_pair_unpooled on pooled arms)
                if cand.evidence_quality.aggregation_mode == "pooled_ab_arm":
                    self.assertNotIn("multi_delivery_pair_unpooled", {w.code for w in cand.warnings})
                for refs in (
                    cand.source_references,
                    *(r.source_references for r in cand.rejection_reasons),
                    *(r.source_references for r in cand.holdout_reasons),
                    *(w.source_references for w in cand.warnings),
                ):
                    for ref in refs:
                        self.assertIn(ref.identity, valid_ref_identities)
                        self.assertNotEqual(ref.provenance, "peer")
                for w in cand.warnings:
                    self.assertGreater(len(w.source_references), 0)
                self.assertTrue(cand.evidence_quality.metrics_are_observed_only)
                self.assertGreater(len(cand.source_ids), 0)
                self.assertGreater(len(cand.source_references), 0)
                # Reconciled eligibility_status always aligns with disposition
                expected_elig_status = {
                    "supported": "eligible_supported",
                    "unsupported": "eligible_but_unsupported",
                    "ineligible": "ineligible",
                }[cand.disposition]
                self.assertEqual(cand.eligibility_status, expected_elig_status)

                sort_key = (
                    {"supported": 0, "unsupported": 1, "ineligible": 2}[cand.disposition],
                    cand.scope_id,
                    cand.ad_variant_id,
                )
                if prev_sort_key is not None:
                    self.assertLessEqual(prev_sort_key, sort_key)
                prev_sort_key = sort_key

                if cand.disposition == "supported":
                    supported_total += 1
                    self.assertTrue(cand.can_fund)
                    self.assertGreater(cand.feasible_max_spend_usd, Decimal("0"))
                    self.assertIsNotNone(cand.primary_metric)
                    self.assertEqual(cand.primary_metric.status, "confirmed")
                    self.assertTrue(
                        (cand.secondary_metric is not None and cand.secondary_metric.status == "confirmed" and cand.secondary_limit_passed is True)
                        or cand.evidence_quality.secondary_satisfied_by_worst_case_bound
                    )
                elif cand.disposition == "unsupported":
                    unsupported_total += 1
                    self.assertFalse(cand.can_fund)
                    self.assertEqual(cand.feasible_max_spend_usd, Decimal("0"))
                else:
                    ineligible_total += 1
                    self.assertFalse(cand.can_fund)
                    self.assertEqual(cand.feasible_max_spend_usd, Decimal("0"))

                if cand.evidence_quality.aggregation_mode == "pooled_ab_arm":
                    pooled_candidates += 1
                if cand.excluded_comparison_ids:
                    excluded_unpoolable_links += 1

        self.assertGreater(total_candidates, 1500)
        self.assertGreater(supported_total, 900)
        self.assertGreater(unsupported_total, 50)
        self.assertGreater(ineligible_total, 500)
        self.assertEqual(pooled_candidates, 10)
        self.assertEqual(excluded_unpoolable_links, 12)  # 4 cases x 3 candidates (control + 2 treatment scopes) linked to invalid_design
        self.assertEqual(zero_supported_cases, 1)


if __name__ == "__main__":
    unittest.main()
