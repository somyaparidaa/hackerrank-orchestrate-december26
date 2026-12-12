"""Synthetic and real-input tests for the cutoff-safe evidence repository."""

from __future__ import annotations

import sqlite3
import sys
import tempfile
import unittest
from dataclasses import replace
from datetime import date
from decimal import Decimal
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from hro.config import RepositoryPaths, create_config  # noqa: E402
from hro.io import load_marketing_requests  # noqa: E402
from hro.models import MarketingRequest  # noqa: E402
from hro.repository import (  # noqa: E402
    EvidenceRepository,
    RepositoryConnectionError,
    RepositoryIntegrityError,
    RepositorySchemaError,
    RepositoryTemporalConflictError,
)


SCHEMAS = {
    "case_scopes.sqlite": """
        CREATE TABLE case_scopes (
            scope_id TEXT, case_id TEXT, country TEXT, region TEXT, audience TEXT,
            platform TEXT, channel TEXT, device TEXT, os TEXT, language TEXT,
            age_band TEXT, eligible INTEGER, max_spend_usd REAL
        )
    """,
    "delivery_report.sqlite": """
        CREATE TABLE delivery_report (
            delivery_id TEXT, scope_id TEXT, delivery_date TEXT, impressions INTEGER,
            clicks INTEGER, interactions INTEGER, video_starts INTEGER, spend_usd REAL, ad_id TEXT
        )
    """,
    "ads.sqlite": """
        CREATE TABLE ads (
            ad_id TEXT, campaign_id TEXT, ad_copy TEXT, cta TEXT, media_path TEXT,
            ad_source TEXT, brand TEXT
        )
    """,
    "outcome_reports.sqlite": """
        CREATE TABLE outcome_reports (
            report_id TEXT, delivery_id TEXT, event TEXT, stage TEXT, count INTEGER,
            reported_on TEXT, settles_on TEXT, measurement_definition TEXT
        )
    """,
    "secondary_reports.sqlite": """
        CREATE TABLE secondary_reports (
            report_id TEXT, delivery_id TEXT, metric TEXT, numerator INTEGER, denominator INTEGER,
            window_days INTEGER, reported_on TEXT, settles_on TEXT
        )
    """,
    "ad_limits.sqlite": """
        CREATE TABLE ad_limits (
            limit_id TEXT, scope_id TEXT, ad_id TEXT, max_spend_usd REAL,
            remaining_capacity INTEGER, effective_on TEXT, reported_on TEXT, reason TEXT
        )
    """,
    "ab_tests.sqlite": """
        CREATE TABLE ab_tests (
            comparison_id TEXT, arm_id TEXT, delivery_id TEXT, assignment_method TEXT,
            changed_element TEXT, held_fixed TEXT, reported_on TEXT
        )
    """,
    "video_segment_metrics.sqlite": """
        CREATE TABLE video_segment_metrics (
            segment_report_id TEXT, delivery_id TEXT, segment_start_ms INTEGER, segment_end_ms INTEGER,
            playbacks_at_start INTEGER, playbacks_at_end INTEGER, cta_clicks INTEGER, reported_on TEXT
        )
    """,
}


def create_fixture_databases(root: Path) -> None:
    dataset = root / "dataset"
    dataset.mkdir()
    for filename, schema in SCHEMAS.items():
        with sqlite3.connect(dataset / filename) as connection:
            connection.execute(schema)

    with sqlite3.connect(dataset / "case_scopes.sqlite") as connection:
        connection.executemany(
            "INSERT INTO case_scopes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("scope_one", "case_one", "US", None, "audience", "web", "search", None, None, "en", None, 1, 100),
                ("scope_two", "case_two", "CA", None, "audience", "web", "search", None, None, "en", None, 1, 100),
                ("scope_peer", None, "US", None, "audience", "web", "search", None, None, "en", None, None, None),
            ],
        )
    with sqlite3.connect(dataset / "delivery_report.sqlite") as connection:
        connection.executemany(
            "INSERT INTO delivery_report VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("delivery_one", "scope_one", "2026-01-02", 100, 10, None, None, 10, "ad_client"),
                ("delivery_future", "scope_one", "2026-01-04", 100, 10, None, None, 10, "ad_future"),
                ("delivery_two", "scope_two", "2026-01-02", 100, 10, None, None, 10, "ad_other"),
                ("delivery_peer", "scope_peer", "2026-01-02", 100, 10, None, None, 10, "ad_peer"),
            ],
        )
    with sqlite3.connect(dataset / "ads.sqlite") as connection:
        connection.executemany(
            "INSERT INTO ads VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                ("ad_client", "campaign_one", "copy", "CTA", "", "campaign", "Client"),
                ("ad_future", "campaign_one", "future", "CTA", "", "campaign", "Client"),
                ("ad_peer", "campaign_one", "peer", "CTA", "", "peer", "Peer"),
                ("ad_other", "campaign_two", "other", "CTA", "", "campaign", "Other"),
            ],
        )
    with sqlite3.connect(dataset / "outcome_reports.sqlite") as connection:
        connection.executemany(
            "INSERT INTO outcome_reports VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("report_z_old", "delivery_one", "outcome", "outcome", 1, "2026-01-01", None, "definition"),
                ("report_a_new", "delivery_one", "outcome", "outcome", 2, "2026-01-03", None, "definition"),
                ("report_pending", "delivery_one", "pending_event", "outcome", None, "2026-01-03", "2026-01-04", "definition"),
                ("report_future", "delivery_one", "outcome", "outcome", 3, "2026-01-04", None, "definition"),
                ("report_two", "delivery_two", "outcome", "outcome", 9, "2026-01-02", None, "definition"),
                ("report_peer", "delivery_peer", "outcome", "outcome", 7, "2026-01-03", None, "definition"),
                ("report_peer_future", "delivery_peer", "outcome", "outcome", 8, "2026-01-04", None, "definition"),
            ],
        )
    with sqlite3.connect(dataset / "secondary_reports.sqlite") as connection:
        connection.executemany(
            "INSERT INTO secondary_reports VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("secondary_z_old", "delivery_one", "rate", 1, 10, 7, "2026-01-01", None),
                ("secondary_a_new", "delivery_one", "rate", 2, 10, 7, "2026-01-03", None),
                ("secondary_pending", "delivery_one", "pending_rate", None, None, 7, "2026-01-03", "2026-01-04"),
                ("secondary_future", "delivery_one", "rate", 3, 10, 7, "2026-01-04", None),
                ("secondary_two", "delivery_two", "rate", 9, 10, 7, "2026-01-02", None),
                ("secondary_peer", "delivery_peer", "rate", 1, 10, 7, "2026-01-03", None),
                ("secondary_peer_future", "delivery_peer", "rate", 2, 10, 7, "2026-01-04", None),
            ],
        )
    with sqlite3.connect(dataset / "ad_limits.sqlite") as connection:
        connection.executemany(
            "INSERT INTO ad_limits VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("limit_z_old", "scope_one", "ad_client", 10, None, "2026-01-01", "2026-01-01", "old"),
                ("limit_a_new", "scope_one", "ad_client", 20, None, "2026-01-02", "2026-01-03", "new"),
                ("limit_future_report", "scope_one", "ad_client", 30, None, "2026-01-01", "2026-01-04", "future report"),
                ("limit_future_effective", "scope_one", "ad_client", 40, None, "2026-01-04", "2026-01-03", "future effect"),
                ("limit_two", "scope_two", "ad_other", 90, None, "2026-01-01", "2026-01-01", "other case"),
            ],
        )
    with sqlite3.connect(dataset / "ab_tests.sqlite") as connection:
        connection.executemany(
            "INSERT INTO ab_tests VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                ("comparison_one", "arm_a", "delivery_one", "random", "headline", "audience", "2026-01-03"),
                ("comparison_future", "arm_a", "delivery_one", "random", "headline", "audience", "2026-01-04"),
                ("comparison_two", "arm_a", "delivery_two", "random", "headline", "audience", "2026-01-02"),
                ("comparison_peer", "arm_a", "delivery_peer", "random", "headline", "audience", "2026-01-03"),
                ("comparison_peer_future", "arm_a", "delivery_peer", "random", "headline", "audience", "2026-01-04"),
            ],
        )
    with sqlite3.connect(dataset / "video_segment_metrics.sqlite") as connection:
        connection.executemany(
            "INSERT INTO video_segment_metrics VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("segment_one", "delivery_one", 0, 1000, 100, 70, 4, "2026-01-03"),
                ("segment_future", "delivery_one", 1000, 2000, 70, 50, 2, "2026-01-04"),
                ("segment_two", "delivery_two", 0, 1000, 100, 80, 5, "2026-01-02"),
                ("segment_peer", "delivery_peer", 0, 1000, 100, 70, 4, "2026-01-03"),
                ("segment_peer_future", "delivery_peer", 1000, 2000, 70, 50, 2, "2026-01-04"),
            ],
        )


def fixture_request(case_id: str = "case_one", campaign_id: str = "campaign_one") -> MarketingRequest:
    return MarketingRequest(
        case_id=case_id,
        campaign_id=campaign_id,
        question="question",
        as_of=date(2026, 1, 3),
        decision_deadline=date(2026, 1, 4),
        budget_usd=Decimal("100"),
        objective="cost_per_outcome",
        success_event="outcome",
        outcome_value_usd=None,
        incentive_cost_usd=None,
        secondary_metric="rate",
        secondary_operator="<=",
        secondary_limit_pct=Decimal("10"),
        source_path=Path("requests.csv"),
        row_number=2,
    )


class EvidenceRepositoryFixtureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        create_fixture_databases(self.root)
        self.repository = EvidenceRepository(RepositoryPaths.from_repository_root(self.root))
        self.request = fixture_request()

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_all_evidence_schemas_and_read_only_connections(self) -> None:
        self.repository.validate_schemas()
        with self.assertRaises(RepositoryConnectionError):
            with self.repository.read_connection("ads") as connection:
                connection.execute("INSERT INTO ads VALUES (?, ?, ?, ?, ?, ?, ?)", ("write",) * 7)

    def test_case_scoping_and_identifier_joins(self) -> None:
        scopes = self.repository.case_scopes(self.request)
        deliveries = self.repository.deliveries(self.request)
        campaign_ads = self.repository.campaign_ads(self.request)
        delivered_ads = self.repository.delivered_campaign_ads(self.request)

        self.assertEqual([scope.scope_id for scope in scopes], ["scope_one"])
        self.assertEqual([delivery.delivery_id for delivery in deliveries], ["delivery_one"])
        self.assertEqual([ad.ad_id for ad in campaign_ads], ["ad_client", "ad_future"])
        self.assertEqual([ad.ad_id for ad in delivered_ads], ["ad_client"])
        self.assertEqual([ad.ad_id for ad in self.repository.peer_ads(self.request)], ["ad_peer"])

        other_request = fixture_request("case_two", "campaign_two")
        self.assertEqual([delivery.delivery_id for delivery in self.repository.deliveries(other_request)], ["delivery_two"])
        self.assertEqual([report.report_id for report in self.repository.outcome_reports(other_request)], ["report_two"])

    def test_peer_evidence_is_retrieved_separately_and_is_cutoff_safe(self) -> None:
        client_delivery_ids = {delivery.delivery_id for delivery in self.repository.deliveries(self.request)}
        peer_deliveries = self.repository.peer_deliveries(self.request)
        peer_scopes = self.repository.peer_scopes(self.request)
        peer_outcomes = self.repository.peer_outcome_reports(self.request)
        peer_secondary = self.repository.peer_secondary_reports(self.request)
        peer_tests = self.repository.peer_ab_tests(self.request)
        peer_video = self.repository.peer_video_segment_metrics(self.request)

        self.assertEqual([scope.scope_id for scope in peer_scopes], ["scope_peer"])
        self.assertEqual([delivery.delivery_id for delivery in peer_deliveries], ["delivery_peer"])
        self.assertTrue(client_delivery_ids.isdisjoint({delivery.delivery_id for delivery in peer_deliveries}))
        self.assertTrue(all(record.provenance == "peer" for record in (*peer_scopes, *peer_deliveries)))
        self.assertEqual([record.report_id for record in peer_outcomes], ["report_peer"])
        self.assertEqual([record.report_id for record in peer_secondary], ["secondary_peer"])
        self.assertEqual([record.comparison_id for record in peer_tests], ["comparison_peer"])
        self.assertEqual([record.segment_report_id for record in peer_video], ["segment_peer"])
        self.assertTrue(all(record.provenance == "peer" for record in (*peer_outcomes, *peer_secondary, *peer_tests, *peer_video)))

    def test_parameterized_case_lookup_cannot_escape_case_scope(self) -> None:
        injected = replace(self.request, case_id="case_one' OR 1=1 --")
        self.assertEqual(self.repository.case_scopes(injected), ())
        self.assertEqual(self.repository.deliveries(injected), ())

    def test_reports_exclude_future_and_latest_selection_uses_timestamps(self) -> None:
        outcomes = self.repository.outcome_reports(self.request)
        secondary = self.repository.secondary_reports(self.request)

        self.assertEqual({report.report_id for report in outcomes}, {"report_z_old", "report_a_new", "report_pending"})
        self.assertEqual({report.report_id for report in secondary}, {"secondary_z_old", "secondary_a_new", "secondary_pending"})
        self.assertNotIn("report_future", {report.report_id for report in outcomes})
        self.assertNotIn("secondary_future", {report.report_id for report in secondary})
        self.assertEqual(
            {report.report_id for report in self.repository.latest_outcome_reports(self.request)},
            {"report_a_new", "report_pending"},
        )
        self.assertEqual(
            {report.report_id for report in self.repository.latest_secondary_reports(self.request)},
            {"secondary_a_new", "secondary_pending"},
        )

    def test_pending_settling_and_other_temporal_records_are_preserved(self) -> None:
        pending = next(report for report in self.repository.outcome_reports(self.request) if report.report_id == "report_pending")
        self.assertIsNone(pending.count)
        self.assertEqual(pending.settles_on, date(2026, 1, 4))
        self.assertEqual(pending.reported_on_raw, "2026-01-03")
        self.assertEqual(pending.settles_on_raw, "2026-01-04")
        self.assertEqual([test.comparison_id for test in self.repository.ab_tests(self.request)], ["comparison_one"])
        self.assertEqual(
            [segment.segment_report_id for segment in self.repository.video_segment_metrics(self.request)], ["segment_one"]
        )

    def test_effective_limits_exclude_future_and_choose_latest_dates(self) -> None:
        limits = self.repository.ad_limits(self.request)
        self.assertEqual({limit.limit_id for limit in limits}, {"limit_z_old", "limit_a_new"})
        (effective_limit,) = self.repository.effective_ad_limits(self.request)
        self.assertEqual(effective_limit.limit_id, "limit_a_new")
        self.assertEqual(effective_limit.max_spend_usd, Decimal("20.0"))
        self.assertEqual(effective_limit.effective_on_raw, "2026-01-02")
        self.assertEqual(effective_limit.reported_on_raw, "2026-01-03")

    def test_conflicting_temporal_ties_fail_closed(self) -> None:
        dataset = self.root / "dataset"
        with sqlite3.connect(dataset / "outcome_reports.sqlite") as connection:
            connection.execute(
                "INSERT INTO outcome_reports VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ("report_conflict", "delivery_one", "outcome", "outcome", 99, "2026-01-03", None, "definition"),
            )
        with self.assertRaisesRegex(RepositoryTemporalConflictError, "conflicting outcome snapshots"):
            self.repository.outcome_reports(self.request)

        with sqlite3.connect(dataset / "secondary_reports.sqlite") as connection:
            connection.execute(
                "INSERT INTO secondary_reports VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ("secondary_conflict", "delivery_one", "rate", 9, 10, 7, "2026-01-03", None),
            )
        with self.assertRaisesRegex(RepositoryTemporalConflictError, "conflicting secondary snapshots"):
            self.repository.secondary_reports(self.request)

        with sqlite3.connect(dataset / "ad_limits.sqlite") as connection:
            connection.execute(
                "INSERT INTO ad_limits VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ("limit_conflict", "scope_one", "ad_client", 99, None, "2026-01-02", "2026-01-03", "conflict"),
            )
        with self.assertRaisesRegex(RepositoryTemporalConflictError, "conflicting ad limits"):
            self.repository.ad_limits(self.request)

    def test_identical_temporal_ties_keep_all_raw_records_and_choose_stably(self) -> None:
        dataset = self.root / "dataset"
        with sqlite3.connect(dataset / "outcome_reports.sqlite") as connection:
            connection.execute(
                "INSERT INTO outcome_reports VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ("report_z_identical", "delivery_one", "outcome", "outcome", 2, "2026-01-03", None, "definition"),
            )
        with sqlite3.connect(dataset / "secondary_reports.sqlite") as connection:
            connection.execute(
                "INSERT INTO secondary_reports VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ("secondary_z_identical", "delivery_one", "rate", 2, 10, 7, "2026-01-03", None),
            )
        with sqlite3.connect(dataset / "ad_limits.sqlite") as connection:
            connection.execute(
                "INSERT INTO ad_limits VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ("limit_z_identical", "scope_one", "ad_client", 20, None, "2026-01-02", "2026-01-03", "new"),
            )
        raw_reports = self.repository.outcome_reports(self.request)
        latest_reports = self.repository.latest_outcome_reports(self.request)
        self.assertIn("report_a_new", {report.report_id for report in raw_reports})
        self.assertIn("report_z_identical", {report.report_id for report in raw_reports})
        selected = next(report for report in latest_reports if report.event == "outcome")
        self.assertEqual(selected.report_id, "report_z_identical")
        selected_secondary = next(
            report for report in self.repository.latest_secondary_reports(self.request) if report.metric == "rate"
        )
        self.assertEqual(selected_secondary.report_id, "secondary_z_identical")
        (selected_limit,) = self.repository.effective_ad_limits(self.request)
        self.assertEqual(selected_limit.limit_id, "limit_z_identical")

    def test_integrity_audit_and_client_fail_closed_behavior(self) -> None:
        dataset = self.root / "dataset"
        with sqlite3.connect(dataset / "delivery_report.sqlite") as connection:
            connection.execute(
                "INSERT INTO delivery_report VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("delivery_bad_ad", "scope_one", "2026-01-02", 1, 1, None, None, 1, "ad_missing"),
            )
            connection.execute(
                "INSERT INTO delivery_report VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("delivery_bad_scope", "scope_missing", "2026-01-02", 1, 1, None, None, 1, "ad_client"),
            )
        with sqlite3.connect(dataset / "outcome_reports.sqlite") as connection:
            connection.execute(
                "INSERT INTO outcome_reports VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ("report_bad_delivery", "delivery_missing", "outcome", "outcome", 1, "2026-01-02", None, "definition"),
            )
        with sqlite3.connect(dataset / "secondary_reports.sqlite") as connection:
            connection.execute(
                "INSERT INTO secondary_reports VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ("secondary_bad_delivery", "delivery_missing", "rate", 1, 1, 7, "2026-01-02", None),
            )
        with sqlite3.connect(dataset / "ad_limits.sqlite") as connection:
            connection.execute(
                "INSERT INTO ad_limits VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ("limit_bad_ad", "scope_one", "ad_missing", 1, None, "2026-01-01", "2026-01-01", "bad"),
                )
        with sqlite3.connect(dataset / "ab_tests.sqlite") as connection:
            connection.execute(
                "INSERT INTO ab_tests VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("comparison_bad", "arm_a", "delivery_missing", "random", "headline", "audience", "2026-01-02"),
            )
        with sqlite3.connect(dataset / "video_segment_metrics.sqlite") as connection:
            connection.execute(
                "INSERT INTO video_segment_metrics VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ("segment_bad", "delivery_missing", 0, 1, 1, 1, 0, "2026-01-02"),
            )

        diagnostics = self.repository.integrity_diagnostics()
        self.assertEqual(
            {(item.source_database, item.source_id, item.relationship) for item in diagnostics},
            {
                ("delivery_report", "delivery_bad_ad", "ad_id"),
                ("delivery_report", "delivery_bad_scope", "scope_id"),
                ("outcome_reports", "report_bad_delivery", "delivery_id"),
                ("secondary_reports", "secondary_bad_delivery", "delivery_id"),
                ("ad_limits", "limit_bad_ad", "ad_id"),
                ("ab_tests", "comparison_bad", "delivery_id"),
                ("video_segment_metrics", "segment_bad", "delivery_id"),
            },
        )
        with self.assertRaisesRegex(RepositoryIntegrityError, "case_id='case_one'.*invalid client evidence"):
            self.repository.deliveries(self.request)

    def test_missing_records_and_malformed_schemas_are_explicit(self) -> None:
        missing_case = replace(self.request, case_id="case_missing")
        self.assertEqual(self.repository.case_scopes(missing_case), ())
        self.assertEqual(self.repository.outcome_reports(missing_case), ())

        malformed_root = self.root / "malformed"
        (malformed_root / "dataset").mkdir(parents=True)
        with sqlite3.connect(malformed_root / "dataset" / "case_scopes.sqlite") as connection:
            connection.execute("CREATE TABLE case_scopes (scope_id TEXT)")
        malformed_repository = EvidenceRepository(RepositoryPaths.from_repository_root(malformed_root))
        with self.assertRaisesRegex(RepositorySchemaError, "missing required columns"):
            malformed_repository.case_scopes(self.request)

        missing_repository = EvidenceRepository(RepositoryPaths.from_repository_root(self.root / "missing"))
        with self.assertRaisesRegex(RepositoryConnectionError, "evidence database is missing"):
            missing_repository.case_scopes(self.request)


class EvidenceRepositoryIntegrationTests(unittest.TestCase):
    def test_real_databases_match_schema_and_respect_cutoffs(self) -> None:
        config = create_config()
        repository = EvidenceRepository(config.paths)
        repository.validate_schemas()
        requests = load_marketing_requests(config.paths.dataset_dir / "sample_marketing_requests.csv")

        for request in requests[:5]:
            self.assertTrue(all(delivery.delivery_date <= request.as_of for delivery in repository.deliveries(request)))
            self.assertTrue(all(report.reported_on <= request.as_of for report in repository.outcome_reports(request)))
            self.assertTrue(all(report.reported_on <= request.as_of for report in repository.secondary_reports(request)))
            self.assertTrue(all(limit.reported_on <= request.as_of and limit.effective_on <= request.as_of for limit in repository.ad_limits(request)))
            self.assertTrue(all(test.reported_on <= request.as_of for test in repository.ab_tests(request)))
            self.assertTrue(all(segment.reported_on <= request.as_of for segment in repository.video_segment_metrics(request)))

        peer_request = next(request for request in requests if repository.peer_ads(request))
        peer_deliveries = repository.peer_deliveries(peer_request)
        peer_scopes = repository.peer_scopes(peer_request)
        self.assertTrue(peer_deliveries)
        self.assertTrue(all(scope.case_id is None and scope.provenance == "peer" for scope in peer_scopes))
        self.assertTrue(all(delivery.provenance == "peer" and delivery.delivery_date <= peer_request.as_of for delivery in peer_deliveries))
        self.assertTrue({delivery.delivery_id for delivery in peer_deliveries}.isdisjoint({delivery.delivery_id for delivery in repository.deliveries(peer_request)}))
        self.assertTrue(all(report.provenance == "peer" and report.reported_on <= peer_request.as_of for report in repository.peer_outcome_reports(peer_request)))
        self.assertTrue(all(report.provenance == "peer" and report.reported_on <= peer_request.as_of for report in repository.peer_secondary_reports(peer_request)))
