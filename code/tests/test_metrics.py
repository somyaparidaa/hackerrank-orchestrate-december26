"""Unit and real-data tests for cutoff-safe marketing metric calculations."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from dataclasses import FrozenInstanceError, replace
from datetime import date
from decimal import Decimal
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from hro.briefs import load_campaign_briefs  # noqa: E402
from hro.config import RepositoryPaths, create_config  # noqa: E402
from hro.evidence import (  # noqa: E402
    ClientEvidence,
    DeliveryEvidence,
    EvidenceGraph,
    PeerEvidence,
    ScopeEvidence,
    build_evidence_graph,
)
from hro.io import load_marketing_requests  # noqa: E402
from hro.metrics import (  # noqa: E402
    MetricCalculationError,
    MetricConflictError,
    MetricProvenanceError,
    MetricValueOverride,
    calculate_case_metrics,
    calculate_cost_per_outcome,
    calculate_delivery_metrics,
    calculate_net_value,
    calculate_net_value_per_dollar,
    calculate_outcome_count,
    calculate_outcomes_per_spend,
    calculate_projected_net_value,
    calculate_projected_outcomes,
    calculate_rate,
    calculate_video_segment_cta_rate,
    evaluate_secondary_limit,
    round_metric,
)
from hro.models import (  # noqa: E402
    Ad,
    CaseScope,
    Delivery,
    MarketingRequest,
    OutcomeReport,
    SecondaryReport,
    VideoSegmentMetric,
)
from hro.provenance import EvidenceReference  # noqa: E402
from hro.repository import EvidenceRepository  # noqa: E402
from test_evidence import fixture_brief  # noqa: E402
from test_repository import create_fixture_databases, fixture_request  # noqa: E402


def _make_request(**overrides: object) -> MarketingRequest:
    base = dict(
        case_id="case_unit",
        campaign_id="campaign_unit",
        question="Unit test question.",
        as_of=date(2026, 6, 10),
        decision_deadline=date(2026, 6, 12),
        budget_usd=Decimal("100"),
        objective="cost_per_outcome",
        success_event="fulfilled_order",
        outcome_value_usd=None,
        incentive_cost_usd=None,
        secondary_metric="return_rate",
        secondary_operator="<=",
        secondary_limit_pct=Decimal("10"),
        source_path=Path("fixture.csv"),
        row_number=2,
    )
    base.update(overrides)
    return MarketingRequest(**base)  # type: ignore[arg-type]


def _make_scope(**overrides: object) -> CaseScope:
    base = dict(
        scope_id="scope_u1",
        case_id="case_unit",
        country="US",
        region="Northeast",
        audience="shoppers",
        platform="Facebook",
        channel="facebook_feed",
        device="mobile",
        os="iOS",
        language="en-US",
        age_band="18+",
        eligible=True,
        max_spend_usd=Decimal("100"),
        provenance="client",
    )
    base.update(overrides)
    return CaseScope(**base)  # type: ignore[arg-type]


def _make_ad(**overrides: object) -> Ad:
    base = dict(
        ad_id="ad_u1",
        campaign_id="campaign_unit",
        ad_copy="Copy",
        cta="Shop Now",
        media_path="",
        ad_source="campaign",
        brand="Brand",
    )
    base.update(overrides)
    return Ad(**base)  # type: ignore[arg-type]


def _make_delivery(**overrides: object) -> Delivery:
    base = dict(
        delivery_id="delivery_u1",
        scope_id="scope_u1",
        delivery_date=date(2026, 6, 5),
        delivery_date_raw="2026-06-05",
        impressions=1000,
        clicks=100,
        interactions=120,
        video_starts=None,
        spend_usd=Decimal("90"),
        ad_id="ad_u1",
        provenance="client",
    )
    base.update(overrides)
    return Delivery(**base)  # type: ignore[arg-type]


def _make_outcome(**overrides: object) -> OutcomeReport:
    reported = overrides.get("reported_on", date(2026, 6, 8))
    assert isinstance(reported, date)
    settles = overrides.get("settles_on", None)
    base = dict(
        report_id="out_u1",
        delivery_id="delivery_u1",
        event="fulfilled_order",
        stage="outcome",
        count=15,
        reported_on=reported,
        reported_on_raw=reported.isoformat(),
        settles_on=settles,
        settles_on_raw=None if settles is None else settles.isoformat(),  # type: ignore[union-attr]
        measurement_definition=None,
        provenance="client",
    )
    base.update(overrides)
    return OutcomeReport(**base)  # type: ignore[arg-type]


def _make_secondary(**overrides: object) -> SecondaryReport:
    reported = overrides.get("reported_on", date(2026, 6, 9))
    assert isinstance(reported, date)
    settles = overrides.get("settles_on", None)
    base = dict(
        report_id="sec_u1",
        delivery_id="delivery_u1",
        metric="return_rate",
        numerator=1,
        denominator=25,
        window_days=7,
        reported_on=reported,
        reported_on_raw=reported.isoformat(),
        settles_on=settles,
        settles_on_raw=None if settles is None else settles.isoformat(),  # type: ignore[union-attr]
        provenance="client",
    )
    base.update(overrides)
    return SecondaryReport(**base)  # type: ignore[arg-type]


class MetricFormulaTests(unittest.TestCase):
    def test_formula_table_normal_cases(self) -> None:
        cpo = calculate_cost_per_outcome(
            spend_usd=Decimal("72"),
            qualifying_outcomes=8,
            outcome_status="confirmed",
            source_ids=("delivery_02", "outcome-report_04"),
            as_of_raw="2026-06-05",
        )
        self.assertEqual(cpo.status, "confirmed")
        self.assertEqual(cpo.unit, "USD")
        self.assertEqual(cpo.value, Decimal("9.00"))
        self.assertEqual(cpo.exact_value, Decimal("9"))
        self.assertEqual(cpo.calculation.source_ids, ("delivery_02", "outcome-report_04"))

        count_metric = calculate_outcome_count(
            qualifying_outcomes=17,
            outcome_status="confirmed",
            source_ids=("outcome-report_25",),
        )
        self.assertEqual(count_metric.status, "confirmed")
        self.assertEqual(count_metric.unit, "count")
        self.assertEqual(count_metric.value, Decimal("17"))
        self.assertEqual(count_metric.to_output_dict()["value"], 17)
        self.assertIsInstance(count_metric.to_output_dict()["value"], int)

        nv = calculate_net_value(
            spend_usd=Decimal("58"),
            qualifying_outcomes=19,
            outcome_status="confirmed",
            outcome_value_usd=Decimal("26"),
            incentive_cost_usd=None,
            source_ids=("delivery_1", "out_1", "case_12"),
        )
        self.assertEqual(nv.status, "confirmed")
        self.assertEqual(nv.unit, "USD")
        self.assertEqual(nv.value, Decimal("436.00"))

        nv_with_incentive = calculate_net_value(
            spend_usd=Decimal("135"),
            qualifying_outcomes=20,
            outcome_status="confirmed",
            outcome_value_usd=Decimal("9.20"),
            incentive_cost_usd=Decimal("0.55"),
        )
        # 20 * (9.20 - 0.55) - 135 = 20 * 8.65 - 135 = 173.00 - 135 = 38.00
        self.assertEqual(nv_with_incentive.value, Decimal("38.00"))
        self.assertEqual(nv_with_incentive.exact_value, Decimal("38.00"))

        nv_per_dollar = calculate_net_value_per_dollar(
            net_value_result=nv,
            spend_usd=Decimal("58"),
        )
        # 436 / 58 = 7.51724... -> 7.52
        self.assertEqual(nv_per_dollar.value, Decimal("7.52"))

        per_100 = calculate_outcomes_per_spend(
            qualifying_outcomes=22,
            spend_usd=Decimal("53"),
            outcome_status="confirmed",
            per_usd=Decimal("100"),
        )
        # 2200 / 53 = 41.5094... -> 41.51
        self.assertEqual(per_100.value, Decimal("41.51"))

        rate = calculate_rate(name="return_rate", numerator=1, denominator=30)
        self.assertEqual(rate.status, "confirmed")
        self.assertEqual(rate.unit, "percent")
        self.assertEqual(rate.value, Decimal("3.33"))

    def test_rounding_half_even_and_exact_limit_boundaries(self) -> None:
        # Matches Python round() and sample_output.csv banker's rounding
        self.assertEqual(round_metric(Decimal("5.125")), Decimal("5.12"))
        self.assertEqual(round_metric(Decimal("5.135")), Decimal("5.14"))
        self.assertEqual(round_metric(Decimal("3.125")), Decimal("3.12"))
        self.assertEqual(round_metric(Decimal("-0.001")), Decimal("0.00"))

        # Exact limit comparison must NOT falsely pass a value that rounds down to limit
        exact_above = Decimal("6004") / Decimal("1000")  # 6.004%, rounds to 6.00%
        self.assertEqual(round_metric(exact_above), Decimal("6.00"))
        meets, headroom = evaluate_secondary_limit(
            exact_rate_pct=exact_above,
            status="confirmed",
            operator="<=",
            limit_pct=Decimal("6"),
        )
        self.assertIs(meets, False)
        self.assertEqual(headroom, Decimal("-0.004"))

        # Exact equality at both <= and >= boundaries passes with zero headroom
        meets_le, headroom_le = evaluate_secondary_limit(
            exact_rate_pct=Decimal("10"), status="confirmed", operator="<=", limit_pct=Decimal("10")
        )
        self.assertIs(meets_le, True)
        self.assertEqual(headroom_le, Decimal("0"))

        meets_ge, headroom_ge = evaluate_secondary_limit(
            exact_rate_pct=Decimal("94"), status="confirmed", operator=">=", limit_pct=Decimal("94")
        )
        self.assertIs(meets_ge, True)
        self.assertEqual(headroom_ge, Decimal("0"))

        # Non-confirmed statuses never return True or False for meets_limit
        for non_confirmed in ("pending", "unavailable", "partial_window", "projected"):
            meets_nc, headroom_nc = evaluate_secondary_limit(
                exact_rate_pct=Decimal("5"),
                status=non_confirmed,  # type: ignore[arg-type]
                operator="<=",
                limit_pct=Decimal("10"),
            )
            self.assertIsNone(meets_nc)
            self.assertIsNone(headroom_nc)

    def test_null_versus_measured_zero_distinction(self) -> None:
        # Confirmed zero outcomes: count is 0 (confirmed), CPO is None (unavailable), net_value is -spend (confirmed)
        cpo_zero = calculate_cost_per_outcome(
            spend_usd=Decimal("50"), qualifying_outcomes=0, outcome_status="confirmed"
        )
        self.assertIsNone(cpo_zero.value)
        self.assertEqual(cpo_zero.status, "unavailable")
        self.assertIn("zero_qualifying_outcomes_for_cost_per_outcome", cpo_zero.calculation.diagnostics)

        count_zero = calculate_outcome_count(qualifying_outcomes=0, outcome_status="confirmed")
        self.assertEqual(count_zero.value, Decimal("0"))
        self.assertEqual(count_zero.status, "confirmed")
        self.assertEqual(count_zero.to_output_dict()["value"], 0)

        nv_zero = calculate_net_value(
            spend_usd=Decimal("50"),
            qualifying_outcomes=0,
            outcome_status="confirmed",
            outcome_value_usd=Decimal("20"),
        )
        self.assertEqual(nv_zero.value, Decimal("-50.00"))
        self.assertEqual(nv_zero.status, "confirmed")

        # Pending null outcomes: never coerced to 0
        count_pending = calculate_outcome_count(qualifying_outcomes=None, outcome_status="pending")
        self.assertIsNone(count_pending.value)
        self.assertEqual(count_pending.status, "pending")
        self.assertIsNone(count_pending.to_output_dict()["value"])

        # Confirmed zero secondary rate: 0.00% (confirmed) vs pending None
        rate_zero = calculate_rate(name="misrouting_rate", numerator=0, denominator=28)
        self.assertEqual(rate_zero.value, Decimal("0.00"))
        self.assertEqual(rate_zero.status, "confirmed")

        rate_pending = calculate_rate(
            name="misrouting_rate", numerator=None, denominator=28, status_hint="pending"
        )
        self.assertIsNone(rate_pending.value)
        self.assertEqual(rate_pending.status, "pending")

    def test_projected_outcomes_and_projected_net_value(self) -> None:
        # 135 * 19 / 80 = 32.0625 -> floor = 32
        proj = calculate_projected_outcomes(
            proposed_spend_usd=Decimal("135"),
            historical_spend_usd=Decimal("80"),
            historical_outcomes=19,
            historical_status="confirmed",
            round_down=True,
            source_ids=("delivery_1", "out_1"),
        )
        self.assertEqual(proj.status, "projected")
        self.assertEqual(proj.unit, "count")
        self.assertEqual(proj.value, Decimal("32"))

        proj_nv = calculate_projected_net_value(
            proposed_spend_usd=Decimal("135"),
            historical_spend_usd=Decimal("80"),
            historical_outcomes=19,
            outcome_value_usd=Decimal("9.20"),
            incentive_cost_usd=Decimal("0.55"),
            source_ids=("delivery_1", "out_1", "ad-limit_737"),
        )
        # 32 * (9.20 - 0.55) - 135 = 32 * 8.65 - 135 = 276.80 - 135 = 141.80
        self.assertEqual(proj_nv.status, "projected")
        self.assertEqual(proj_nv.unit, "USD")
        self.assertEqual(proj_nv.value, Decimal("141.80"))

        # Unconfirmed historical outcomes cannot produce a projected number
        proj_pending = calculate_projected_outcomes(
            proposed_spend_usd=Decimal("135"),
            historical_spend_usd=Decimal("80"),
            historical_outcomes=None,
            historical_status="pending",
        )
        self.assertEqual(proj_pending.status, "pending")
        self.assertIsNone(proj_pending.value)

    def test_missing_outcome_value_for_net_value_is_unavailable_not_zero(self) -> None:
        nv_missing = calculate_net_value(
            spend_usd=Decimal("58"),
            qualifying_outcomes=19,
            outcome_status="confirmed",
            outcome_value_usd=None,
        )
        self.assertEqual(nv_missing.status, "unavailable")
        self.assertIsNone(nv_missing.value)
        self.assertIn("missing_outcome_value_usd", nv_missing.calculation.diagnostics)

    def test_video_segment_cta_rate(self) -> None:
        seg = VideoSegmentMetric(
            segment_report_id="video-segment_02",
            delivery_id="delivery_03",
            segment_start_ms=3000,
            segment_end_ms=4000,
            playbacks_at_start=690,
            playbacks_at_end=580,
            cta_clicks=36,
            reported_on=date(2026, 5, 28),
            reported_on_raw="2026-05-28",
            provenance="client",
        )
        result = calculate_video_segment_cta_rate(seg, as_of=date(2026, 6, 5))
        # 36 / 690 * 100 = 5.21739... -> 5.22
        self.assertEqual(result.status, "confirmed")
        self.assertEqual(result.cta_rate_per_100_playbacks, Decimal("5.22"))
        self.assertEqual(result.calculation.source_ids, ("video-segment_02", "delivery_03"))

        with self.assertRaises(MetricProvenanceError):
            calculate_video_segment_cta_rate(seg, as_of=date(2026, 5, 27))


class DeliveryAndSnapshotBehaviorTests(unittest.TestCase):
    def test_cutoff_excludes_future_snapshots_and_selects_latest_eligible(self) -> None:
        request = _make_request(as_of=date(2026, 6, 10))
        scope = _make_scope()
        de = DeliveryEvidence(
            delivery=_make_delivery(spend_usd=Decimal("100")),
            ad=_make_ad(),
            outcome_reports=(
                _make_outcome(report_id="out_old", count=25, reported_on=date(2026, 6, 7)),
                _make_outcome(report_id="out_signed", count=20, reported_on=date(2026, 6, 9)),
                _make_outcome(report_id="out_future", count=50, reported_on=date(2026, 6, 11)),
            ),
            secondary_reports=(
                _make_secondary(report_id="sec_old", numerator=4, denominator=25, reported_on=date(2026, 6, 7)),
                _make_secondary(report_id="sec_cur", numerator=2, denominator=25, reported_on=date(2026, 6, 10)),
                _make_secondary(report_id="sec_fut", numerator=0, denominator=25, reported_on=date(2026, 6, 12)),
            ),
            ab_assignments=(),
            video_segments=(),
        )
        metrics = calculate_delivery_metrics(de, request, scope)
        self.assertEqual(metrics.qualifying_outcomes, 20)
        self.assertEqual(metrics.qualifying_outcomes_report_id, "out_signed")
        self.assertEqual(metrics.primary.value, Decimal("5.00"))
        self.assertEqual(metrics.primary.calculation.superseded_source_ids, ("out_old",))
        self.assertEqual(metrics.primary.calculation.excluded_source_ids, ("out_future",))
        self.assertEqual(metrics.secondary.value, Decimal("8.00"))
        self.assertIs(metrics.secondary.meets_limit, True)
        self.assertEqual(metrics.secondary.calculation.superseded_source_ids, ("sec_old",))
        self.assertEqual(metrics.secondary.calculation.excluded_source_ids, ("sec_fut",))

    def test_latest_pending_snapshot_does_not_fall_back_to_earlier_confirmed(self) -> None:
        request = _make_request(as_of=date(2026, 6, 10))
        scope = _make_scope()
        de = DeliveryEvidence(
            delivery=_make_delivery(),
            ad=_make_ad(),
            outcome_reports=(_make_outcome(count=15, reported_on=date(2026, 6, 8)),),
            secondary_reports=(
                _make_secondary(report_id="sec_earlier", numerator=1, denominator=25, reported_on=date(2026, 6, 7)),
                _make_secondary(
                    report_id="sec_latest_pending",
                    numerator=None,
                    denominator=25,
                    reported_on=date(2026, 6, 9),
                    settles_on=date(2026, 6, 14),
                ),
            ),
            ab_assignments=(),
            video_segments=(),
        )
        metrics = calculate_delivery_metrics(de, request, scope)
        self.assertEqual(metrics.secondary.status, "pending")
        self.assertIsNone(metrics.secondary.value)
        self.assertIsNone(metrics.secondary.meets_limit)
        self.assertEqual(metrics.secondary.settles_on, date(2026, 6, 14))
        self.assertIn("sec_latest_pending", metrics.secondary.calculation.source_ids)
        self.assertEqual(metrics.secondary.calculation.superseded_source_ids, ("sec_earlier",))

    def test_operational_dashboard_export_excluded_in_favor_of_signed_reconciliation(self) -> None:
        request = _make_request(as_of=date(2026, 1, 29))
        scope = _make_scope()
        de = DeliveryEvidence(
            delivery=_make_delivery(delivery_date=date(2026, 1, 18), delivery_date_raw="2026-01-18", spend_usd=Decimal("130")),
            ad=_make_ad(),
            outcome_reports=(
                _make_outcome(
                    report_id="out_signed_1",
                    count=23,
                    reported_on=date(2026, 1, 26),
                    measurement_definition="Signed seven-day reconciliation.",
                ),
                _make_outcome(
                    report_id="out_signed_2",
                    count=13,
                    reported_on=date(2026, 1, 28),
                    measurement_definition="Signed review replacing the cumulative snapshot.",
                ),
                _make_outcome(
                    report_id="out_operational",
                    count=27,
                    reported_on=date(2026, 1, 29),
                    measurement_definition="Operational dashboard export. Rolling 14-day request submissions.",
                ),
            ),
            secondary_reports=(_make_secondary(reported_on=date(2026, 1, 26)),),
            ab_assignments=(),
            video_segments=(),
        )
        metrics = calculate_delivery_metrics(de, request, scope)
        self.assertEqual(metrics.qualifying_outcomes, 13)
        self.assertEqual(metrics.qualifying_outcomes_report_id, "out_signed_2")
        self.assertEqual(metrics.primary.value, Decimal("10.00"))
        self.assertEqual(metrics.primary.calculation.excluded_source_ids, ("out_operational",))
        self.assertEqual(metrics.primary.calculation.superseded_source_ids, ("out_signed_1",))
        self.assertIn("excluded_operational_dashboard_export", metrics.diagnostics)

    def test_funnel_only_and_partial_window_never_promote_to_qualifying_outcomes(self) -> None:
        request = _make_request(as_of=date(2026, 6, 10))
        scope = _make_scope()
        de = DeliveryEvidence(
            delivery=_make_delivery(),
            ad=_make_ad(),
            outcome_reports=(
                _make_outcome(
                    report_id="funnel_partial",
                    event="landing_engaged_session",
                    stage="funnel",
                    count=322,
                    reported_on=date(2026, 6, 9),
                    measurement_definition="Engaged sessions. The final day is a partial export.",
                ),
                _make_outcome(
                    report_id="funnel_same_event_wrong_stage",
                    event="fulfilled_order",
                    stage="funnel",
                    count=999,
                    reported_on=date(2026, 6, 9),
                ),
            ),
            secondary_reports=(),
            ab_assignments=(),
            video_segments=(),
        )
        metrics = calculate_delivery_metrics(de, request, scope)
        self.assertIsNone(metrics.qualifying_outcomes)
        self.assertEqual(metrics.qualifying_outcomes_status, "unavailable")
        self.assertEqual(metrics.primary.status, "unavailable")
        self.assertIsNone(metrics.primary.value)
        self.assertEqual(metrics.secondary.status, "unavailable")
        self.assertIsNone(metrics.secondary.meets_limit)
        self.assertIn("funnel_only_no_outcome_report", metrics.diagnostics)

        partial_funnel = next(f for f in metrics.funnel_metrics if f.event == "landing_engaged_session")
        self.assertEqual(partial_funnel.status, "partial_window")
        self.assertEqual(partial_funnel.count, 322)

    def test_invalid_and_conflicting_evidence_handled_explicitly(self) -> None:
        request = _make_request(as_of=date(2026, 6, 10))
        scope = _make_scope()

        # 1. Conflicting same-date outcome snapshots fail closed
        conflict_out = DeliveryEvidence(
            delivery=_make_delivery(),
            ad=_make_ad(),
            outcome_reports=(
                _make_outcome(report_id="out_a", count=10, reported_on=date(2026, 6, 8)),
                _make_outcome(report_id="out_b", count=12, reported_on=date(2026, 6, 8)),
            ),
            secondary_reports=(_make_secondary(),),
            ab_assignments=(),
            video_segments=(),
        )
        with self.assertRaises(MetricConflictError):
            calculate_delivery_metrics(conflict_out, request, scope)

        # 2. Contradictory count + settles_on fails closed
        contradictory = DeliveryEvidence(
            delivery=_make_delivery(),
            ad=_make_ad(),
            outcome_reports=(
                _make_outcome(count=10, reported_on=date(2026, 6, 8), settles_on=date(2026, 6, 12)),
            ),
            secondary_reports=(_make_secondary(),),
            ab_assignments=(),
            video_segments=(),
        )
        with self.assertRaises(MetricConflictError):
            calculate_delivery_metrics(contradictory, request, scope)

        # 3. Cross-delivery report attachment fails closed
        cross_delivery = DeliveryEvidence(
            delivery=_make_delivery(delivery_id="delivery_u1"),
            ad=_make_ad(),
            outcome_reports=(_make_outcome(delivery_id="delivery_OTHER"),),
            secondary_reports=(),
            ab_assignments=(),
            video_segments=(),
        )
        with self.assertRaises(MetricProvenanceError):
            calculate_delivery_metrics(cross_delivery, request, scope)

        # 4. Future delivery fails closed
        future_delivery = DeliveryEvidence(
            delivery=_make_delivery(delivery_date=date(2026, 6, 15), delivery_date_raw="2026-06-15"),
            ad=_make_ad(),
            outcome_reports=(),
            secondary_reports=(),
            ab_assignments=(),
            video_segments=(),
        )
        with self.assertRaises(MetricProvenanceError):
            calculate_delivery_metrics(future_delivery, request, scope)

        # 5. Invalid secondary numerator > denominator and denominator == 0 become explicit unavailable
        bad_sec = DeliveryEvidence(
            delivery=_make_delivery(),
            ad=_make_ad(),
            outcome_reports=(_make_outcome(),),
            secondary_reports=(_make_secondary(numerator=30, denominator=20),),
            ab_assignments=(),
            video_segments=(),
        )
        bad_metrics = calculate_delivery_metrics(bad_sec, request, scope)
        self.assertEqual(bad_metrics.secondary.status, "unavailable")
        self.assertIsNone(bad_metrics.secondary.value)
        self.assertIsNone(bad_metrics.secondary.meets_limit)
        self.assertIn("numerator_exceeds_denominator", bad_metrics.secondary.calculation.diagnostics)

        zero_denom = DeliveryEvidence(
            delivery=_make_delivery(),
            ad=_make_ad(),
            outcome_reports=(_make_outcome(),),
            secondary_reports=(_make_secondary(numerator=0, denominator=0),),
            ab_assignments=(),
            video_segments=(),
        )
        zero_denom_metrics = calculate_delivery_metrics(zero_denom, request, scope)
        self.assertEqual(zero_denom_metrics.secondary.status, "unavailable")
        self.assertIsNone(zero_denom_metrics.secondary.meets_limit)
        self.assertIn("zero_or_missing_denominator", zero_denom_metrics.secondary.calculation.diagnostics)

    def test_client_peer_isolation_and_override_confinement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_fixture_databases(root)
            repository = EvidenceRepository(RepositoryPaths.from_repository_root(root))
            request = replace(
                fixture_request(),
                objective="net_value",
                outcome_value_usd=None,
                incentive_cost_usd=Decimal("1"),
            )
            graph = build_evidence_graph(
                request, repository, {"campaign_one": fixture_brief()}, include_peer=True
            )
            # Supply a per-delivery override for client delivery_one only
            override = MetricValueOverride(
                outcome_value_usd=Decimal("20"),
                source_ids=("limit_a_new",),
            )
            case_metrics = calculate_case_metrics(
                graph,
                include_peer=True,
                value_overrides={"delivery_one": override},
            )
            self.assertEqual(len(case_metrics.client_metrics), 1)
            self.assertIsNotNone(case_metrics.peer_metrics)
            assert case_metrics.peer_metrics is not None
            self.assertEqual(len(case_metrics.peer_metrics), 1)

            client_m = case_metrics.for_delivery("delivery_one", provenance="client")
            peer_m = case_metrics.for_delivery("delivery_peer", provenance="peer")
            assert client_m is not None and peer_m is not None
            self.assertIsNone(case_metrics.for_delivery("delivery_peer", provenance="client"))
            self.assertIsNone(case_metrics.for_delivery("delivery_one", provenance="peer"))

            # Client gets override (2 outcomes * (20 - 1) - 10 spend = 28)
            self.assertEqual(client_m.primary.status, "confirmed")
            self.assertEqual(client_m.primary.value, Decimal("28.00"))
            self.assertIn("limit_a_new", client_m.primary.calculation.source_ids)

            # Peer does NOT receive client override and stays unavailable without outcome_value_usd
            self.assertEqual(peer_m.primary.status, "unavailable")
            self.assertIsNone(peer_m.primary.value)
            self.assertEqual(peer_m.provenance, "peer")

            # Immutability and deterministic trace serialization
            with self.assertRaises(FrozenInstanceError):
                case_metrics.peer_metrics = None  # type: ignore[misc]
            self.assertEqual(
                case_metrics.to_trace_json(),
                calculate_case_metrics(
                    graph, include_peer=True, value_overrides={"delivery_one": override}
                ).to_trace_json(),
            )

    def test_contaminated_peer_record_in_client_branch_fails_closed(self) -> None:
        request = _make_request()
        peer_scope = _make_scope(scope_id="scope_peer", case_id=None, eligible=None, max_spend_usd=None, provenance="peer")
        peer_ad = _make_ad(ad_id="ad_peer", ad_source="peer")
        peer_delivery = _make_delivery(delivery_id="delivery_peer", scope_id="scope_peer", ad_id="ad_peer", provenance="peer")
        contaminated_graph = EvidenceGraph(
            request=request,
            campaign_brief=fixture_brief("campaign_unit"),
            client=ClientEvidence(
                ads=(peer_ad,),
                scopes=(ScopeEvidence(scope=peer_scope, ad_limits=(), deliveries=(
                    DeliveryEvidence(peer_delivery, peer_ad, (), (), (), ()),
                )),),
                comparisons=(),
            ),
            peer=None,
            references=(),
        )
        with self.assertRaises(MetricProvenanceError):
            calculate_case_metrics(contaminated_graph)

    def test_adversarial_edge_cases_overrides_operational_ties_and_overdue_settlement(self) -> None:
        request = _make_request(as_of=date(2026, 6, 10))
        scope = _make_scope()

        # Operational export on the SAME date as signed reconciliation is cleanly excluded
        same_date_op = DeliveryEvidence(
            delivery=_make_delivery(spend_usd=Decimal("100")),
            ad=_make_ad(),
            outcome_reports=(
                _make_outcome(
                    report_id="out_signed",
                    count=20,
                    reported_on=date(2026, 6, 9),
                    measurement_definition="Signed seven-day reconciliation.",
                ),
                _make_outcome(
                    report_id="out_op_same_day",
                    count=30,
                    reported_on=date(2026, 6, 9),
                    measurement_definition="Operational dashboard export.",
                ),
                _make_outcome(
                    report_id="funnel_future_only",
                    event="cart_started",
                    stage="funnel",
                    count=50,
                    reported_on=date(2026, 6, 12),
                ),
            ),
            secondary_reports=(
                _make_secondary(
                    report_id="sec_overdue",
                    numerator=None,
                    denominator=25,
                    reported_on=date(2026, 6, 8),
                    settles_on=date(2026, 6, 10),
                ),
            ),
            ab_assignments=(),
            video_segments=(),
        )
        m = calculate_delivery_metrics(same_date_op, request, scope)
        self.assertEqual(m.qualifying_outcomes, 20)
        self.assertEqual(m.primary.value, Decimal("5.00"))
        self.assertIn("excluded_operational_dashboard_export", m.diagnostics)
        self.assertIn("excluded_future_outcome_snapshots", m.diagnostics)
        self.assertEqual(m.secondary.status, "pending")
        self.assertIn("settlement_overdue", m.secondary.calculation.diagnostics)
        self.assertEqual(m.secondary.calculation.inputs["operator"], "<=")
        self.assertEqual(m.secondary.calculation.inputs["limit_pct"], "10")
        self.assertEqual(m.secondary.calculation.inputs["window_days"], 7)

        # Operational dashboard ONLY -> unavailable (never silently confirmed)
        op_only = DeliveryEvidence(
            delivery=_make_delivery(),
            ad=_make_ad(),
            outcome_reports=(
                _make_outcome(
                    report_id="out_op_only",
                    count=30,
                    reported_on=date(2026, 6, 9),
                    measurement_definition="Operational dashboard export.",
                ),
            ),
            secondary_reports=(
                _make_secondary(numerator=None, denominator=-5, reported_on=date(2026, 6, 9), settles_on=date(2026, 6, 12)),
            ),
            ab_assignments=(),
            video_segments=(),
        )
        m_op = calculate_delivery_metrics(op_only, request, scope)
        self.assertEqual(m_op.primary.status, "unavailable")
        self.assertIsNone(m_op.qualifying_outcomes)
        self.assertIn("operational_dashboard_only", m_op.diagnostics)
        self.assertEqual(m_op.secondary.status, "unavailable")
        self.assertIn("negative_denominator", m_op.secondary.calculation.diagnostics)

        # Peer or unknown delivery_id in value_overrides fails closed
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_fixture_databases(root)
            repository = EvidenceRepository(RepositoryPaths.from_repository_root(root))
            graph = build_evidence_graph(
                fixture_request(), repository, {"campaign_one": fixture_brief()}, include_peer=True
            )
            with self.assertRaises(MetricProvenanceError):
                calculate_case_metrics(
                    graph,
                    include_peer=True,
                    value_overrides={"delivery_peer": MetricValueOverride(outcome_value_usd=Decimal("10"))},
                )
            with self.assertRaises(MetricProvenanceError):
                calculate_case_metrics(
                    graph,
                    include_peer=True,
                    value_overrides={"delivery_nonexistent": MetricValueOverride(outcome_value_usd=Decimal("10"))},
                )


class RealDataMetricsIntegrationTests(unittest.TestCase):
    def test_all_37_worked_samples_match_sample_output_decision_metrics(self) -> None:
        config = create_config()
        repository = EvidenceRepository(config.paths)
        briefs = load_campaign_briefs(config.paths.dataset_dir / "campaign_briefs")
        requests = load_marketing_requests(config.paths.dataset_dir / "sample_marketing_requests.csv")
        with (config.paths.dataset_dir / "sample_output.csv").open("r", encoding="utf-8", newline="") as handle:
            expected_by_case = {row["case_id"]: json.loads(row["decision_metrics_json"]) for row in csv.DictReader(handle)}

        checked_rows = 0
        for request in requests:
            graph = build_evidence_graph(request, repository, briefs, include_peer=True)
            case_metrics = calculate_case_metrics(graph, include_peer=True)
            self.assertEqual(
                case_metrics.to_trace_json(),
                calculate_case_metrics(graph, include_peer=True).to_trace_json(),
            )
            by_pair = {
                (item.scope_id, item.ad_variant_id): item for item in case_metrics.client_metrics
            }
            for expected in expected_by_case[request.case_id]:
                scope_id = expected["scope"]["scope_id"]
                ad_id = expected["ad_variant_id"]
                actual = by_pair[(scope_id, ad_id)]
                actual_dict = actual.to_decision_metric_dict()

                if "spend_usd" in expected:
                    self.assertEqual(actual_dict["spend_usd"], expected["spend_usd"], f"{request.case_id} {scope_id} {ad_id}")
                if "qualifying_outcomes" in expected:
                    self.assertEqual(
                        actual_dict["qualifying_outcomes"],
                        expected["qualifying_outcomes"],
                        f"{request.case_id} {scope_id} {ad_id}",
                    )
                self.assertEqual(actual_dict["primary"], expected["primary"], f"{request.case_id} {scope_id} {ad_id} primary")

                exp_sec = {k: v for k, v in expected["secondary"].items() if k not in {"numerator", "denominator"}}
                self.assertEqual(actual_dict["secondary"], exp_sec, f"{request.case_id} {scope_id} {ad_id} secondary")
                if "numerator" in expected["secondary"]:
                    self.assertEqual(actual.secondary.numerator, expected["secondary"]["numerator"])
                if "denominator" in expected["secondary"]:
                    self.assertEqual(actual.secondary.denominator, expected["secondary"]["denominator"])

                # Provenance check: every primary and secondary calculation has source_ids and source_references
                self.assertTrue(actual.primary.calculation.source_ids)
                self.assertTrue(actual.primary.calculation.source_references)
                self.assertTrue(actual.secondary.calculation.source_ids)
                self.assertTrue(actual.secondary.calculation.source_references)
                checked_rows += 1

            # Client/peer isolation check on real data
            if case_metrics.peer_metrics is not None:
                client_ids = {item.delivery_id for item in case_metrics.client_metrics}
                peer_ids = {item.delivery_id for item in case_metrics.peer_metrics}
                self.assertTrue(client_ids.isdisjoint(peer_ids))
                self.assertTrue(all(item.provenance == "peer" for item in case_metrics.peer_metrics))

        self.assertEqual(checked_rows, 270)


if __name__ == "__main__":
    unittest.main()
