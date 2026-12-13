"""Unit, 37-sample regression, and 500-case audit tests for HRO 3.2 objective scoring."""

from __future__ import annotations

import csv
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

from hro.briefs import load_campaign_briefs  # noqa: E402
from hro.candidates import derive_funding_candidates  # noqa: E402
from hro.config import create_config  # noqa: E402
from hro.evidence import DeliveryEvidence, ScopeEvidence, build_evidence_graph  # noqa: E402
from hro.io import load_marketing_requests  # noqa: E402
from hro.models import AdLimit  # noqa: E402
from hro.repository import EvidenceRepository  # noqa: E402
from hro.scoring import (  # noqa: E402
    ScoringError,
    ScoringProvenanceError,
    score_candidates,
    score_case_graph,
)
from test_candidates import _build_graph, _make_de  # noqa: E402
from test_metrics import (  # noqa: E402
    _make_ad,
    _make_delivery,
    _make_outcome,
    _make_request,
    _make_scope,
    _make_secondary,
)


def _make_limit(
    *,
    limit_id: str,
    scope_id: str,
    ad_id: str,
    max_spend_usd: Decimal | None = None,
    remaining_capacity: int | None = None,
    effective_on: date = date(2026, 12, 10),
    reported_on: date = date(2026, 12, 10),
    reason: str = "",
) -> AdLimit:
    return AdLimit(
        limit_id=limit_id,
        scope_id=scope_id,
        ad_id=ad_id,
        max_spend_usd=max_spend_usd,
        remaining_capacity=remaining_capacity,
        effective_on=effective_on,
        effective_on_raw=effective_on.isoformat(),
        reported_on=reported_on,
        reported_on_raw=reported_on.isoformat(),
        reason=reason,
    )


class CandidateScoringUnitTests(unittest.TestCase):
    """Focused unit tests across all objectives, signed values, forecasts, ties, and guards."""

    def test_objective_matrix_cost_outcomes_and_net_value_plus_per_dollar_directive(self) -> None:
        as_of = date(2026, 12, 16)

        # 1. cost_per_outcome (minimize)
        req_cpo = _make_request(
            case_id="case_obj_cpo",
            as_of=as_of,
            objective="cost_per_outcome",
            budget_usd=Decimal("150"),
        )
        sc_cpo = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_cpo.case_id, max_spend_usd=Decimal("150")),
            deliveries=(
                _make_de(scope_id="sc_1", ad_id="ad_expensive", delivery_id="del_1", spend_usd=Decimal("100"), outcome_count=10),  # $10.00
                _make_de(scope_id="sc_1", ad_id="ad_cheap", delivery_id="del_2", spend_usd=Decimal("100"), outcome_count=25),  # $4.00
            ),
            ad_limits=(),
        )
        st_cpo = score_case_graph(_build_graph(req_cpo, client_scopes=(sc_cpo,)))
        self.assertEqual(st_cpo.direction, "minimize")
        self.assertEqual([c.ad_variant_id for c in st_cpo.fundable_candidates], ["ad_cheap", "ad_expensive"])
        self.assertEqual(st_cpo.top_candidate.score_value, Decimal("4.00"))  # type: ignore[union-attr]
        self.assertEqual(st_cpo.top_candidate.rank, 1)  # type: ignore[union-attr]
        self.assertEqual(st_cpo.top_candidate.score_basis, "observed")  # type: ignore[union-attr]
        self.assertIsNone(st_cpo.top_candidate.projected_metric)  # type: ignore[union-attr]

        # 2. max_confirmed_outcomes (maximize, non-forecast)
        req_mco = _make_request(
            case_id="case_obj_mco",
            as_of=as_of,
            objective="max_confirmed_outcomes",
            budget_usd=Decimal("150"),
        )
        sc_mco = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_mco.case_id, max_spend_usd=Decimal("150")),
            deliveries=(
                _make_de(scope_id="sc_1", ad_id="ad_low", delivery_id="del_1", spend_usd=Decimal("100"), outcome_count=12),
                _make_de(scope_id="sc_1", ad_id="ad_high", delivery_id="del_2", spend_usd=Decimal("100"), outcome_count=28),
            ),
            ad_limits=(),
        )
        st_mco = score_case_graph(_build_graph(req_mco, client_scopes=(sc_mco,)))
        self.assertEqual(st_mco.direction, "maximize")
        self.assertEqual([c.ad_variant_id for c in st_mco.fundable_candidates], ["ad_high", "ad_low"])
        self.assertEqual(st_mco.top_candidate.score_value, Decimal("28"))  # type: ignore[union-attr]
        self.assertEqual(st_mco.top_candidate.ranking_metric_name, "max_confirmed_outcomes")  # type: ignore[union-attr]

        # 3. net_value (maximize total net_value by default)
        req_nv = _make_request(
            case_id="case_obj_nv",
            as_of=as_of,
            objective="net_value",
            outcome_value_usd=Decimal("25"),
            budget_usd=Decimal("150"),
            question="Choose the best variant for net contribution.",
        )
        sc_nv = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_nv.case_id, max_spend_usd=Decimal("150")),
            deliveries=(
                _make_de(scope_id="sc_1", ad_id="ad_higher_per_dollar", delivery_id="del_1", spend_usd=Decimal("50"), outcome_count=10),   # NV=$200, NV/$=$4.00
                _make_de(scope_id="sc_1", ad_id="ad_higher_total", delivery_id="del_2", spend_usd=Decimal("100"), outcome_count=15),      # NV=$275, NV/$=$2.75
            ),
            ad_limits=(),
        )
        st_nv = score_case_graph(_build_graph(req_nv, client_scopes=(sc_nv,)))
        self.assertFalse(st_nv.per_dollar_ranking_requested)
        self.assertEqual([c.ad_variant_id for c in st_nv.fundable_candidates], ["ad_higher_total", "ad_higher_per_dollar"])
        self.assertEqual(st_nv.top_candidate.ranking_metric_name, "net_value")  # type: ignore[union-attr]
        self.assertEqual(st_nv.top_candidate.score_value, Decimal("275.00"))  # type: ignore[union-attr]

        # 4. net_value with explicit per-dollar directive (like sample case_12)
        req_nv_pd = replace(
            req_nv,
            case_id="case_obj_nv_pd",
            question="Show net contribution per dollar of observed ad spend and order the inventory.",
        )
        sc_nv_pd = replace(sc_nv, scope=replace(sc_nv.scope, case_id=req_nv_pd.case_id))
        st_nv_pd = score_case_graph(_build_graph(req_nv_pd, client_scopes=(sc_nv_pd,)))
        self.assertTrue(st_nv_pd.per_dollar_ranking_requested)
        self.assertEqual([c.ad_variant_id for c in st_nv_pd.fundable_candidates], ["ad_higher_per_dollar", "ad_higher_total"])
        self.assertEqual(st_nv_pd.top_candidate.ranking_metric_name, "net_value_per_dollar")  # type: ignore[union-attr]
        self.assertEqual(st_nv_pd.top_candidate.score_value, Decimal("4.00"))  # type: ignore[union-attr]

    def test_signed_positive_zero_negative_net_value_and_require_positive_gate(self) -> None:
        as_of = date(2026, 12, 16)

        # Without require_positive_net_value: positive, zero, and negative are scored algebraically
        req_signed = _make_request(
            case_id="case_signed_nv",
            as_of=as_of,
            objective="net_value",
            outcome_value_usd=None,
            budget_usd=Decimal("150"),
            question=(
                "The signed contribution terms published and effective on 2026-12-15 are "
                "$15 per qualifying unit for ad_1, $5 for ad_2, and -$2 for ad_3. "
                "These amounts already reflect returns and offer credits."
            ),
        )
        sc = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_signed.case_id, max_spend_usd=Decimal("150")),
            deliveries=(
                _make_de(scope_id="sc_1", ad_id="ad_3", delivery_id="del_neg", spend_usd=Decimal("100"), outcome_count=20),   # 20*(-2)-100 = -140
                _make_de(scope_id="sc_1", ad_id="ad_2", delivery_id="del_zero", spend_usd=Decimal("100"), outcome_count=20),  # 20*(5)-100 = 0
                _make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="del_pos", spend_usd=Decimal("100"), outcome_count=20),   # 20*(15)-100 = +200
            ),
            ad_limits=(),
        )
        st_signed = score_case_graph(_build_graph(req_signed, client_scopes=(sc,)))
        self.assertFalse(st_signed.require_positive_net_value)
        self.assertEqual([c.ad_variant_id for c in st_signed.fundable_candidates], ["ad_1", "ad_2", "ad_3"])
        self.assertEqual(st_signed.for_pair("sc_1", "ad_1").score_value, Decimal("200.00"))  # type: ignore[union-attr]
        self.assertTrue(st_signed.for_pair("sc_1", "ad_1").is_positive_net_value)  # type: ignore[union-attr]
        self.assertEqual(st_signed.for_pair("sc_1", "ad_2").score_value, Decimal("0.00"))  # type: ignore[union-attr]
        self.assertFalse(st_signed.for_pair("sc_1", "ad_2").is_positive_net_value)  # type: ignore[union-attr]
        self.assertEqual(st_signed.for_pair("sc_1", "ad_3").score_value, Decimal("-140.00"))  # type: ignore[union-attr]
        self.assertFalse(st_signed.for_pair("sc_1", "ad_3").is_positive_net_value)  # type: ignore[union-attr]

        # With require_positive_net_value: zero and negative fail objective gate (can_recommend_funding=False, rank=None)
        req_pos = replace(
            req_signed,
            case_id="case_req_pos_nv",
            question=req_signed.question + " Leave the budget unallocated if neither offers positive net value.",
        )
        sc_pos = replace(sc, scope=replace(sc.scope, case_id=req_pos.case_id))
        st_pos = score_case_graph(_build_graph(req_pos, client_scopes=(sc_pos,)))
        self.assertTrue(st_pos.require_positive_net_value)
        self.assertEqual([c.ad_variant_id for c in st_pos.fundable_candidates], ["ad_1"])
        self.assertEqual([c.ad_variant_id for c in st_pos.objective_gated_candidates], ["ad_2", "ad_3"])
        for gated_ad in ("ad_2", "ad_3"):
            item = st_pos.for_pair("sc_1", gated_ad)
            assert item is not None
            self.assertFalse(item.passes_objective_gate)
            self.assertFalse(item.can_recommend_funding)
            self.assertIsNone(item.rank)
            self.assertIn("non_positive_net_value", {r.code for r in item.objective_gate_reasons})
            # Signed score value is still preserved for transparent explanation
            self.assertIsNotNone(item.score_value)

        # When ALL supported candidates are <= 0 under require_positive_net_value -> zero fundable + explicit reason
        sc_all_neg = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_pos.case_id, max_spend_usd=Decimal("150")),
            deliveries=(
                _make_de(scope_id="sc_1", ad_id="ad_2", delivery_id="del_zero", spend_usd=Decimal("100"), outcome_count=20),
                _make_de(scope_id="sc_1", ad_id="ad_3", delivery_id="del_neg", spend_usd=Decimal("100"), outcome_count=20),
            ),
            ad_limits=(),
        )
        st_all_neg = score_case_graph(_build_graph(req_pos, client_scopes=(sc_all_neg,)))
        self.assertEqual(st_all_neg.fundable_candidates, ())
        self.assertIsNone(st_all_neg.top_candidate)
        self.assertIsNotNone(st_all_neg.zero_fundable_candidates_reason)
        self.assertIn("non_positive_net_value", st_all_neg.zero_fundable_candidates_reason or "")

    def test_forecast_permitted_vs_prohibited_and_observed_vs_projected_separation(self) -> None:
        as_of = date(2026, 12, 16)

        # 1. Forecast permitted on max_confirmed_outcomes with unequal indivisible blocks (like case_54)
        # ad_1: hist $1000 -> 100 outcomes; block $150 -> floor(15.0) = 15 projected outcomes
        # ad_2: hist $1000 -> 150 outcomes; block $70  -> floor(10.5) = 10 projected outcomes
        # Observed favors ad_2 (150 > 100), but permitted block forecast favors ad_1 (15 > 10)!
        req_fc_mco = _make_request(
            case_id="case_fc_mco",
            as_of=as_of,
            objective="max_confirmed_outcomes",
            budget_usd=Decimal("160"),
            question=(
                "Book at most one complete block at its signed amount. No partial blocks. "
                "For each block, divide its quoted budget by the historical spend on that ad and multiply by "
                "the qualifying outcomes from that same delivery. Round the projected count down to a whole outcome. "
                "Use the settled historical secondary rate to check eligibility."
            ),
        )
        sc_fc = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_fc_mco.case_id, max_spend_usd=Decimal("160")),
            deliveries=(
                _make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="del_1", spend_usd=Decimal("1000"), outcome_count=100),
                _make_de(scope_id="sc_1", ad_id="ad_2", delivery_id="del_2", spend_usd=Decimal("1000"), outcome_count=150),
            ),
            ad_limits=(
                _make_limit(limit_id="lim_1", scope_id="sc_1", ad_id="ad_1", max_spend_usd=Decimal("150"), reason="Signed indivisible booking of $150 total."),
                _make_limit(limit_id="lim_2", scope_id="sc_1", ad_id="ad_2", max_spend_usd=Decimal("70"), reason="Signed indivisible booking of $70 total."),
            ),
        )
        st_fc = score_case_graph(_build_graph(req_fc_mco, client_scopes=(sc_fc,)))
        self.assertTrue(st_fc.forecast_permitted)
        self.assertEqual([c.ad_variant_id for c in st_fc.fundable_candidates], ["ad_1", "ad_2"])
        c1 = st_fc.for_pair("sc_1", "ad_1")
        c2 = st_fc.for_pair("sc_1", "ad_2")
        assert c1 is not None and c2 is not None
        self.assertEqual(c1.score_basis, "projected")
        self.assertEqual(c1.observed_metric.status, "confirmed")  # type: ignore[union-attr]
        self.assertEqual(c1.observed_metric.value, Decimal("100"))  # type: ignore[union-attr]
        self.assertEqual(c1.projected_metric.status, "projected")  # type: ignore[union-attr]
        self.assertEqual(c1.projected_metric.value, Decimal("15"))  # type: ignore[union-attr]
        self.assertEqual(c2.projected_metric.value, Decimal("10"))  # type: ignore[union-attr]
        self.assertIn("uses_permitted_linear_forecast", c1.uncertainty_flags)

        # 2. Same blocks with forecast PROHIBITED -> observed ranking (ad_2 150 > ad_1 100) and NO projections invented
        req_nofc = replace(
            req_fc_mco,
            case_id="case_nofc_mco",
            question="Book at most one complete block at its signed amount. No partial blocks.",
        )
        sc_nofc = replace(sc_fc, scope=replace(sc_fc.scope, case_id=req_nofc.case_id))
        st_nofc = score_case_graph(_build_graph(req_nofc, client_scopes=(sc_nofc,)))
        self.assertFalse(st_nofc.forecast_permitted)
        self.assertEqual([c.ad_variant_id for c in st_nofc.fundable_candidates], ["ad_2", "ad_1"])
        for item in st_nofc.scored_candidates:
            self.assertIsNone(item.projected_metric)
            self.assertIsNone(item.projected_outcomes)
            self.assertIsNone(item.proposed_spend_usd)

        # 3. Forecast permitted on cost_per_outcome keeps observed CPO as ranking metric while exposing projected_outcomes
        req_fc_cpo = replace(req_fc_mco, case_id="case_fc_cpo", objective="cost_per_outcome")
        sc_fc_cpo = replace(sc_fc, scope=replace(sc_fc.scope, case_id=req_fc_cpo.case_id))
        st_fc_cpo = score_case_graph(_build_graph(req_fc_cpo, client_scopes=(sc_fc_cpo,)))
        self.assertEqual([c.ad_variant_id for c in st_fc_cpo.fundable_candidates], ["ad_2", "ad_1"])
        self.assertEqual(st_fc_cpo.top_candidate.ranking_metric_name, "cost_per_outcome")  # type: ignore[union-attr]
        self.assertIsNotNone(st_fc_cpo.top_candidate.projected_outcomes)  # type: ignore[union-attr]

    def test_secondary_limit_hard_constraint_and_missing_pending_partial_evidence(self) -> None:
        as_of = date(2026, 12, 16)
        req = _make_request(
            case_id="case_sec_ev",
            as_of=as_of,
            objective="cost_per_outcome",
            budget_usd=Decimal("150"),
            secondary_operator="<=",
            secondary_limit_pct=Decimal("5"),
        )
        de_partial = DeliveryEvidence(
            delivery=_make_delivery(delivery_id="del_partial", scope_id="sc_1", ad_id="ad_partial", spend_usd=Decimal("50"), delivery_date=date(2026, 12, 10)),
            ad=_make_ad(ad_id="ad_partial"),
            outcome_reports=(_make_outcome(report_id="out_part", delivery_id="del_partial", count=25, reported_on=date(2026, 12, 12), settles_on=None, measurement_definition="Partial window export; final day is incomplete."),),
            secondary_reports=(_make_secondary(report_id="sec_part", delivery_id="del_partial", metric="return_rate", numerator=1, denominator=100, reported_on=date(2026, 12, 12), settles_on=None),),
            ab_assignments=(),
            video_segments=(),
        )
        sc = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req.case_id, max_spend_usd=Decimal("150")),
            deliveries=(
                # Cheapest CPO ($2.00) but FAILS secondary limit (10% > 5%) -> ineligible, unranked!
                _make_de(scope_id="sc_1", ad_id="ad_cheapest_fails_sec", delivery_id="del_1", spend_usd=Decimal("100"), outcome_count=50, secondary_num=10, secondary_den=100),
                # Pending outcome -> unsupported, unranked!
                _make_de(scope_id="sc_1", ad_id="ad_pending", delivery_id="del_2", spend_usd=Decimal("100"), outcome_count=None, outcome_settles=date(2026, 12, 20), secondary_num=1, secondary_den=100),
                # Unavailable (zero outcomes -> CPO undefined) -> unsupported, unranked!
                _make_de(scope_id="sc_1", ad_id="ad_zero_out", delivery_id="del_3", spend_usd=Decimal("100"), outcome_count=0, secondary_num=1, secondary_den=100),
                # Partial window -> unsupported, unranked!
                de_partial,
                # Slower CPO ($5.00) but PASSES secondary limit (2% <= 5%) -> rank #1!
                _make_de(scope_id="sc_1", ad_id="ad_compliant", delivery_id="del_5", spend_usd=Decimal("100"), outcome_count=20, secondary_num=2, secondary_den=100),
            ),
            ad_limits=(),
        )
        st = score_case_graph(_build_graph(req, client_scopes=(sc,)))
        self.assertEqual([c.ad_variant_id for c in st.fundable_candidates], ["ad_compliant"])
        self.assertEqual(st.top_candidate.rank, 1)  # type: ignore[union-attr]

        for bad_ad in ("ad_cheapest_fails_sec", "ad_pending", "ad_zero_out", "ad_partial"):
            item = st.for_pair("sc_1", bad_ad)
            assert item is not None
            self.assertFalse(item.can_recommend_funding)
            self.assertIsNone(item.rank)
            self.assertEqual(item.score_basis, "none")
            self.assertIsNone(item.score_value)

    def test_exact_precision_multi_level_tie_breaking_determinism_and_peer_isolation(self) -> None:
        as_of = date(2026, 12, 16)
        req = _make_request(
            case_id="case_ties",
            as_of=as_of,
            objective="cost_per_outcome",
            budget_usd=Decimal("200"),
            secondary_operator="<=",
            secondary_limit_pct=Decimal("10"),
        )
        # Precision tie: ad_p1 ($100/35 = 2.85714... -> $2.86) vs ad_p2 ($100/35.0 -> exact $2.85714...)
        # Compare $57/20 = 2.85 exact vs $85.60/30 = 2.85333... (both round to $2.85!) -> $57/20 wins on exact_score!
        # Full exact tie: ad_t1 vs ad_t2 both $4.00 exact, same 25 outcomes -> ad_t2 wins on better secondary headroom (2% vs 6%)!
        # Complete tie (same CPO, same outcomes, same headroom): ad_z1 vs ad_a1 -> ad_a1 wins on stable ID tie-break!
        sc = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req.case_id, max_spend_usd=Decimal("200")),
            deliveries=(
                _make_de(scope_id="sc_1", ad_id="ad_round_lose", delivery_id="del_1", spend_usd=Decimal("85.60"), outcome_count=30, secondary_num=2, secondary_den=100),  # 2.8533...
                _make_de(scope_id="sc_1", ad_id="ad_round_win", delivery_id="del_2", spend_usd=Decimal("57.00"), outcome_count=20, secondary_num=2, secondary_den=100),   # 2.8500
                _make_de(scope_id="sc_1", ad_id="ad_tie_worse_hr", delivery_id="del_3", spend_usd=Decimal("100"), outcome_count=25, secondary_num=6, secondary_den=100),  # 4.00, 6%
                _make_de(scope_id="sc_1", ad_id="ad_tie_better_hr", delivery_id="del_4", spend_usd=Decimal("100"), outcome_count=25, secondary_num=2, secondary_den=100), # 4.00, 2%
                _make_de(scope_id="sc_1", ad_id="ad_z1", delivery_id="del_5", spend_usd=Decimal("80"), outcome_count=16, secondary_num=3, secondary_den=100),             # 5.00, 3%
                _make_de(scope_id="sc_1", ad_id="ad_a1", delivery_id="del_6", spend_usd=Decimal("80"), outcome_count=16, secondary_num=3, secondary_den=100),             # 5.00, 3%
            ),
            ad_limits=(),
        )
        sc_peer = ScopeEvidence(
            scope=_make_scope(scope_id="sc_peer", case_id=None, provenance="peer", max_spend_usd=Decimal("200")),
            deliveries=(_make_de(scope_id="sc_peer", ad_id="ad_peer_best", delivery_id="del_p1", spend_usd=Decimal("10"), outcome_count=100, provenance="peer"),),
            ad_limits=(),
        )
        graph = _build_graph(req, client_scopes=(sc,), peer_scopes=(sc_peer,))
        st = score_case_graph(graph, include_peer_benchmarks=True)

        self.assertEqual(
            [c.ad_variant_id for c in st.fundable_candidates],
            ["ad_round_win", "ad_round_lose", "ad_tie_better_hr", "ad_tie_worse_hr", "ad_a1", "ad_z1"],
        )
        self.assertEqual([c.rank for c in st.fundable_candidates], [1, 2, 3, 4, 5, 6])
        self.assertEqual([c.scope_rank for c in st.fundable_candidates], [1, 2, 3, 4, 5, 6])

        # Peer benchmark never enters scored_candidates
        self.assertNotIn("ad_peer_best", {c.ad_variant_id for c in st.scored_candidates})
        self.assertEqual(len(st.peer_benchmarks), 1)
        self.assertFalse(st.peer_benchmarks[0].can_drive_funding_decision)

        # Immutability and deterministic trace JSON
        with self.assertRaises(FrozenInstanceError):
            st.case_id = "mutated"  # type: ignore[misc]
        self.assertEqual(st.to_trace_json(), score_case_graph(graph, include_peer_benchmarks=True).to_trace_json())

    def test_malformed_inputs_and_defensive_provenance_guards(self) -> None:
        as_of = date(2026, 12, 16)
        req = _make_request(case_id="case_guard", as_of=as_of, objective="cost_per_outcome")
        sc = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req.case_id, max_spend_usd=Decimal("100")),
            deliveries=(_make_de(scope_id="sc_1", ad_id="ad_1", delivery_id="del_1"),),
            ad_limits=(),
        )
        sc_peer = ScopeEvidence(
            scope=_make_scope(scope_id="sc_p", case_id=None, provenance="peer", max_spend_usd=Decimal("100")),
            deliveries=(_make_de(scope_id="sc_p", ad_id="ad_p", delivery_id="del_p", provenance="peer"),),
            ad_limits=(),
        )
        table = derive_funding_candidates(_build_graph(req, client_scopes=(sc,), peer_scopes=(sc_peer,)))

        # Unsupported objective raises ScoringError
        with self.assertRaises(ScoringError):
            score_candidates(replace(table, objective="bogus_objective"))  # type: ignore[arg-type]

        # Non-client candidate provenance raises ScoringProvenanceError
        bad_cand = replace(table.candidates[0], provenance="peer")  # type: ignore[arg-type]
        with self.assertRaises(ScoringProvenanceError):
            score_candidates(replace(table, candidates=(bad_cand,)))

        # Tampered peer benchmark with can_drive_funding_decision=True raises ScoringProvenanceError
        bad_peer = replace(table.peer_benchmarks[0], can_drive_funding_decision=True)  # type: ignore[arg-type]
        with self.assertRaises(ScoringProvenanceError):
            score_candidates(replace(table, peer_benchmarks=(bad_peer,)))

        # Candidate claiming can_fund=True despite secondary_limit_passed=False fails closed!
        bad_sec_cand = replace(table.candidates[0], secondary_limit_passed=False)
        st_bad_sec = score_candidates(replace(table, candidates=(bad_sec_cand,)))
        self.assertEqual(st_bad_sec.fundable_candidates, ())
        self.assertIn("secondary_limit_not_satisfied", {r.code for r in st_bad_sec.scored_candidates[0].objective_gate_reasons})

    def test_remediation_probes_unit_mixing_contract_validation_and_forecast_failures(self) -> None:
        as_of = date(2026, 12, 16)
        req_nv = _make_request(
            case_id="case_rem_nv",
            as_of=as_of,
            objective="net_value",
            outcome_value_usd=Decimal("25"),
            budget_usd=Decimal("100"),
            question="Show net contribution per dollar of observed ad spend.",
        )
        sc = ScopeEvidence(
            scope=_make_scope(scope_id="sc_1", case_id=req_nv.case_id, max_spend_usd=Decimal("100")),
            deliveries=(
                _make_de(scope_id="sc_1", ad_id="ad_low_nv", delivery_id="del_1", spend_usd=Decimal("100"), outcome_count=5),   # NV=$25, $0.25/$
                _make_de(scope_id="sc_1", ad_id="ad_high_nv", delivery_id="del_2", spend_usd=Decimal("100"), outcome_count=20), # NV=$400, $4.00/$
            ),
            ad_limits=(),
        )
        t_pd = derive_funding_candidates(_build_graph(req_nv, client_scopes=(sc,)))
        c_high = t_pd.for_pair("sc_1", "ad_high_nv")
        c_low = t_pd.for_pair("sc_1", "ad_low_nv")
        assert c_high is not None and c_low is not None

        # Probe 1: primary_metric.name mismatch vs table.objective raises ScoringError
        with self.assertRaises(ScoringError):
            score_candidates(replace(t_pd, objective="cost_per_outcome"))

        # Probe 2: mixed valid & unavailable net_value_per_dollar fails closed (never compares USD vs ratio)
        st_mix = score_candidates(replace(t_pd, candidates=(c_high, replace(c_low, net_value_per_dollar=None))))
        self.assertEqual([c.ad_variant_id for c in st_mix.fundable_candidates], ["ad_high_nv"])
        self.assertEqual(st_mix.top_candidate.ranking_metric_name, "net_value_per_dollar")  # type: ignore[union-attr]
        self.assertEqual(st_mix.top_candidate.score_value, Decimal("4.00"))  # type: ignore[union-attr]
        gated_low = st_mix.for_pair("sc_1", "ad_low_nv")
        assert gated_low is not None
        self.assertFalse(gated_low.can_recommend_funding)
        self.assertEqual(gated_low.score_basis, "none")
        self.assertIsNone(gated_low.score_value)
        self.assertIsNone(gated_low.rank)
        self.assertIn("per_dollar_metric_unavailable", {r.code for r in gated_low.objective_gate_reasons})

        # Probe 3: conflicting table vs candidate require_positive_net_value fails closed
        req_pos = replace(
            req_nv,
            case_id="case_rem_pos",
            outcome_value_usd=Decimal("2"),
            question="Leave the budget unallocated if neither offers positive net value.",
        )
        sc_pos = replace(sc, scope=replace(sc.scope, case_id=req_pos.case_id))
        t_pos = derive_funding_candidates(_build_graph(req_pos, client_scopes=(sc_pos,)))
        c_tampered = replace(
            t_pos.candidates[0],
            directives=replace(t_pos.candidates[0].directives, require_positive_net_value=False),
        )
        st_pos_conf = score_candidates(replace(t_pos, candidates=(c_tampered,)))
        self.assertEqual(st_pos_conf.fundable_candidates, ())
        item_conf = st_pos_conf.scored_candidates[0]
        self.assertEqual(item_conf.score_basis, "none")
        self.assertIsNone(item_conf.score_value)
        self.assertIsNone(item_conf.rank)
        self.assertIn(
            "conflicting_require_positive_net_value_directive",
            {r.code for r in item_conf.objective_gate_reasons},
        )

        # Probe 4: can_fund=True with feasible_max_spend_usd=0 fails closed
        st_zero_feas = score_candidates(replace(t_pd, candidates=(replace(c_high, feasible_max_spend_usd=Decimal("0")),)))
        self.assertEqual(st_zero_feas.fundable_candidates, ())
        self.assertEqual(st_zero_feas.scored_candidates[0].score_basis, "none")
        self.assertIsNone(st_zero_feas.scored_candidates[0].score_value)
        self.assertIn("non_positive_feasible_spend", {r.code for r in st_zero_feas.scored_candidates[0].objective_gate_reasons})

        # Probe 5: secondary_limit_passed=True with secondary_metric.meets_limit=False fails closed
        assert c_high.secondary_metric is not None
        c_bad_sec = replace(c_high, secondary_metric=replace(c_high.secondary_metric, meets_limit=False))
        st_bad_sec = score_candidates(replace(t_pd, candidates=(c_bad_sec,)))
        self.assertEqual(st_bad_sec.fundable_candidates, ())
        self.assertEqual(st_bad_sec.scored_candidates[0].score_basis, "none")
        self.assertIn("secondary_limit_not_satisfied", {r.code for r in st_bad_sec.scored_candidates[0].objective_gate_reasons})

        # Probe 6: duplicate (scope_id, ad_variant_id) raises ScoringError
        with self.assertRaises(ScoringError):
            score_candidates(replace(t_pd, candidates=(c_high, c_high)))

        # Probe 7a: forecast_permitted=True with forecast_method="none" fails closed (no observed fallback)
        t_fc_none = replace(
            t_pd,
            directive_spec=replace(
                t_pd.directive_spec,
                forecast=replace(t_pd.directive_spec.forecast, forecast_permitted=True, forecast_method="none"),
            ),
        )
        st_fc_none = score_candidates(t_fc_none)
        self.assertEqual(st_fc_none.fundable_candidates, ())
        for item in st_fc_none.scored_candidates:
            self.assertEqual(item.score_basis, "none")
            self.assertIsNone(item.score_value)
            self.assertIsNone(item.rank)
            self.assertIn("unsupported_forecast_method", {r.code for r in item.objective_gate_reasons})

        # Probe 7b: forecast_permitted=True with forecast_inputs_unavailable (spend_usd=0) fails closed (score_basis="none")
        t_fc_lin = replace(
            t_pd,
            directive_spec=replace(
                t_pd.directive_spec,
                forecast=replace(t_pd.directive_spec.forecast, forecast_permitted=True, forecast_method="linear_spend_scaling"),
            ),
            candidates=(replace(c_high, spend_usd=Decimal("0")),),
        )
        st_fc_bad = score_candidates(t_fc_lin)
        self.assertEqual(st_fc_bad.fundable_candidates, ())
        item_fc_bad = st_fc_bad.scored_candidates[0]
        self.assertEqual(item_fc_bad.score_basis, "none")
        self.assertIsNone(item_fc_bad.score_value)
        self.assertIsNone(item_fc_bad.rank)
        self.assertIn("forecast_inputs_unavailable", {r.code for r in item_fc_bad.objective_gate_reasons})


class RealDataSampleScoringTests(unittest.TestCase):
    """Regression suite across all 37 worked sample requests and sample_output.csv."""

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

    def test_all_37_worked_samples_score_and_rank_expected_winners(self) -> None:
        self.assertEqual(len(self.sample_requests), 37)
        funded_checked = 0
        for req in self.sample_requests:
            with self.subTest(case_id=req.case_id):
                graph = build_evidence_graph(req, self.repository, self.briefs, include_peer=True)
                score_table = score_case_graph(graph, include_peer_benchmarks=True)
                self.assertEqual(
                    score_table.to_trace_json(),
                    score_case_graph(graph, include_peer_benchmarks=True).to_trace_json(),
                )

                expected = self.expected_allocations[req.case_id]
                if not expected:
                    self.assertEqual(score_table.fundable_candidates, ())
                    self.assertIsNotNone(score_table.zero_fundable_candidates_reason)
                else:
                    # Top-ranked fundable candidate must be funded in sample_output.csv
                    top = score_table.top_candidate
                    assert top is not None
                    expected_pairs = {(a["scope"]["scope_id"], a["ad_variant_id"]) for a in expected}
                    self.assertIn((top.scope_id, top.ad_variant_id), expected_pairs)
                    for alloc in expected:
                        item = score_table.for_pair(alloc["scope"]["scope_id"], alloc["ad_variant_id"])
                        assert item is not None
                        self.assertTrue(item.can_recommend_funding)
                        self.assertIsNotNone(item.rank)
                        self.assertGreater(len(item.calculation.source_ids), 0)
                        self.assertGreater(len(item.calculation.source_references), 0)
                        funded_checked += 1

                # Verify case_12 per-dollar ranking places Midwest (scope_101, ad_53, $5.39/$) #1 over Northeast ($4.70/$)
                if req.case_id == "case_12":
                    self.assertTrue(score_table.per_dollar_ranking_requested)
                    self.assertEqual(score_table.top_candidate.scope_id, "scope_101")  # type: ignore[union-attr]
                    self.assertEqual(score_table.top_candidate.ad_variant_id, "ad_53")  # type: ignore[union-attr]
                    self.assertEqual(score_table.top_candidate.score_value, Decimal("5.39"))  # type: ignore[union-attr]

        self.assertEqual(funded_checked, 59)


class RealDataScoredScoringAuditTests(unittest.TestCase):
    """Targeted scored cases (case_470, case_54, case_59, etc.) and full 500-case audit."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = create_config()
        cls.repository = EvidenceRepository(cls.config.paths)
        cls.briefs = load_campaign_briefs(cls.config.paths.dataset_dir / "campaign_briefs")
        cls.scored_requests = load_marketing_requests(
            cls.config.paths.dataset_dir / "marketing_requests.csv"
        )
        cls.scored_by_id = {req.case_id: req for req in cls.scored_requests}

    def test_key_scored_cases_positive_net_value_and_forecast_projections(self) -> None:
        # case_470: require_positive_net_value gates both negative projected bookings to 0 fundable
        st470 = score_case_graph(build_evidence_graph(self.scored_by_id["case_470"], self.repository, self.briefs, include_peer=True))
        self.assertTrue(st470.forecast_permitted)
        self.assertTrue(st470.require_positive_net_value)
        self.assertEqual(st470.fundable_candidates, ())
        self.assertEqual(len(st470.objective_gated_candidates), 2)
        self.assertIsNotNone(st470.zero_fundable_candidates_reason)
        c101 = st470.for_pair("scope_564", "ad_101")
        c102 = st470.for_pair("scope_564", "ad_102")
        assert c101 is not None and c102 is not None
        self.assertEqual(c101.projected_outcomes.value, Decimal("19"))  # type: ignore[union-attr]
        self.assertEqual(c101.projected_metric.value, Decimal("-35.25"))  # type: ignore[union-attr]
        self.assertEqual(c102.projected_outcomes.value, Decimal("14"))  # type: ignore[union-attr]
        self.assertEqual(c102.projected_metric.value, Decimal("-44.00"))  # type: ignore[union-attr]
        self.assertIn("non_positive_net_value", {r.code for r in c101.objective_gate_reasons})
        self.assertIn("non_positive_net_value", {r.code for r in c102.objective_gate_reasons})

        # case_54: forecast permitted on max_confirmed_outcomes ranks larger block ad_41 (11 proj) > ad_42 (7 proj)
        st54 = score_case_graph(build_evidence_graph(self.scored_by_id["case_54"], self.repository, self.briefs, include_peer=True))
        self.assertTrue(st54.forecast_permitted)
        self.assertEqual([c.ad_variant_id for c in st54.fundable_candidates], ["ad_41", "ad_42"])
        self.assertEqual(st54.top_candidate.score_basis, "projected")  # type: ignore[union-attr]
        self.assertEqual(st54.top_candidate.score_value, Decimal("11"))  # type: ignore[union-attr]
        self.assertEqual(st54.top_candidate.observed_metric.value, Decimal("108"))  # type: ignore[union-attr]

        # case_59: forecast permitted on net_value ranks ad_101 (+$46.65) > ad_102 (+$26.00)
        st59 = score_case_graph(build_evidence_graph(self.scored_by_id["case_59"], self.repository, self.briefs, include_peer=True))
        self.assertTrue(st59.forecast_permitted)
        self.assertTrue(st59.require_positive_net_value)
        self.assertEqual([c.ad_variant_id for c in st59.fundable_candidates], ["ad_101", "ad_102"])
        self.assertEqual(st59.top_candidate.score_value, Decimal("46.65"))  # type: ignore[union-attr]
        self.assertEqual(st59.fundable_candidates[1].score_value, Decimal("26.00"))

        # case_36: question-only signed contribution overrides ($22 ad_09 vs $25 ad_11 -> ad_09 leads $4819.36 vs $4259.36)
        st36 = score_case_graph(build_evidence_graph(self.scored_by_id["case_36"], self.repository, self.briefs, include_peer=True))
        self.assertFalse(st36.forecast_permitted)
        self.assertEqual([c.ad_variant_id for c in st36.fundable_candidates], ["ad_09", "ad_11"])
        self.assertEqual(st36.top_candidate.score_value, Decimal("4819.36"))  # type: ignore[union-attr]

    def test_all_500_scored_requests_invariants_and_isolation(self) -> None:
        self.assertEqual(len(self.scored_requests), 500)
        total_scored = 0
        fundable_total = 0
        gated_total = 0
        projected_total = 0
        zero_fundable_cases = 0

        for req in self.scored_requests:
            graph = build_evidence_graph(req, self.repository, self.briefs, include_peer=True)
            table = derive_funding_candidates(graph, include_peer_benchmarks=True)
            st = score_candidates(table)

            valid_ref_identities = {ref.identity for ref in graph.references}

            if not st.fundable_candidates:
                zero_fundable_cases += 1
                self.assertIsNotNone(st.zero_fundable_candidates_reason)
            else:
                self.assertIsNone(st.zero_fundable_candidates_reason)
                self.assertEqual(
                    [c.rank for c in st.fundable_candidates],
                    list(range(1, len(st.fundable_candidates) + 1)),
                )

            # Peer isolation
            for pb in st.peer_benchmarks:
                self.assertEqual(pb.provenance, "peer")
                self.assertFalse(pb.can_drive_funding_decision)

            for item in st.scored_candidates:
                total_scored += 1
                self.assertEqual(item.provenance, "client")
                if not st.forecast_permitted:
                    self.assertIsNone(item.projected_metric)
                    self.assertIsNone(item.projected_outcomes)
                if item.score_basis == "projected":
                    projected_total += 1
                    self.assertTrue(st.forecast_permitted)
                if item.can_recommend_funding:
                    fundable_total += 1
                    self.assertEqual(item.disposition, "supported")
                    self.assertIsNotNone(item.rank)
                    self.assertIsNotNone(item.scope_rank)
                    self.assertIsNotNone(item.score_value)
                    self.assertTrue(
                        item.secondary_limit_passed is True
                        or item.secondary_satisfied_by_worst_case_bound
                    )
                else:
                    self.assertIsNone(item.rank)
                    self.assertIsNone(item.scope_rank)
                    if item.disposition == "supported":
                        gated_total += 1
                    else:
                        self.assertEqual(item.score_basis, "none")
                        self.assertIsNone(item.score_value)

                # Every emitted EvidenceReference resolves in graph.references and is never peer
                for refs in (
                    item.source_references,
                    item.calculation.source_references,
                    *(r.source_references for r in item.objective_gate_reasons),
                ):
                    for ref in refs:
                        self.assertIn(ref.identity, valid_ref_identities)
                        self.assertNotEqual(ref.provenance, "peer")

        self.assertEqual(total_scored, 1574)
        self.assertEqual(fundable_total, 921)  # 923 supported - 2 gated on case_470
        self.assertEqual(gated_total, 2)       # case_470 ad_101 & ad_102
        self.assertEqual(projected_total, 40)  # 20 forecast cases x 2 supported candidates
        self.assertEqual(zero_fundable_cases, 2)  # case_429 + case_470


if __name__ == "__main__":
    unittest.main()
