"""Tests for immutable, provenance-preserving evidence graph construction."""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from dataclasses import FrozenInstanceError, replace
from decimal import Decimal
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from hro.briefs import load_campaign_briefs  # noqa: E402
from hro.config import RepositoryPaths, create_config  # noqa: E402
from hro.evidence import EvidenceGraphError, build_evidence_graph  # noqa: E402
from hro.io import load_marketing_requests  # noqa: E402
from hro.models import CampaignBrief  # noqa: E402
from hro.repository import EvidenceRepository, RepositoryIntegrityError  # noqa: E402
from test_repository import create_fixture_databases, fixture_request  # noqa: E402


def fixture_brief(campaign_id: str = "campaign_one") -> CampaignBrief:
    return CampaignBrief.create(
        campaign_id=campaign_id,
        title="Fixture campaign",
        campaign_description="Fixture description.",
        primary_metric="Cost per fixture outcome.",
        qualifying_outcome="One fixture outcome.",
        total_budget_usd=Decimal("100"),
        testing_allowance_usd=Decimal("50"),
        decision_deadline="Within one day.",
        sections={"What the campaign is about": "Fixture description."},
        raw_content="# Fixture\n",
        source_path=Path("fixture.md"),
    )


class EvidenceGraphFixtureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        root = Path(self.temporary_directory.name)
        create_fixture_databases(root)
        self.repository = EvidenceRepository(RepositoryPaths.from_repository_root(root))
        self.request = fixture_request()
        self.briefs = {"campaign_one": fixture_brief()}

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_client_graph_attaches_all_relationships(self) -> None:
        graph = build_evidence_graph(self.request, self.repository, self.briefs)

        self.assertEqual(graph.peer, None)
        self.assertEqual([ad.ad_id for ad in graph.client.ads], ["ad_client", "ad_future"])
        (scope_evidence,) = graph.client.scopes
        self.assertEqual(scope_evidence.scope.scope_id, "scope_one")
        self.assertEqual([limit.limit_id for limit in scope_evidence.ad_limits], ["limit_z_old", "limit_a_new"])
        (delivery_evidence,) = scope_evidence.deliveries
        self.assertEqual(delivery_evidence.delivery.delivery_id, "delivery_one")
        self.assertEqual(delivery_evidence.ad.ad_id, "ad_client")
        self.assertEqual(
            [report.report_id for report in delivery_evidence.outcome_reports],
            ["report_z_old", "report_a_new", "report_pending"],
        )
        self.assertEqual(
            [report.report_id for report in delivery_evidence.secondary_reports],
            ["secondary_pending", "secondary_z_old", "secondary_a_new"],
        )
        self.assertEqual([test.comparison_id for test in delivery_evidence.ab_assignments], ["comparison_one"])
        self.assertEqual([segment.segment_report_id for segment in delivery_evidence.video_segments], ["segment_one"])
        self.assertEqual([comparison.comparison_id for comparison in graph.client.comparisons], ["comparison_one"])

    def test_peer_graph_is_opt_in_and_isolated(self) -> None:
        graph = build_evidence_graph(self.request, self.repository, self.briefs, include_peer=True)

        self.assertIsNotNone(graph.peer)
        assert graph.peer is not None
        self.assertEqual([ad.ad_id for ad in graph.peer.ads], ["ad_peer"])
        self.assertEqual([scope.scope.provenance for scope in graph.peer.scopes], ["peer"])
        peer_delivery_ids = {item.delivery.delivery_id for scope in graph.peer.scopes for item in scope.deliveries}
        client_delivery_ids = {item.delivery.delivery_id for scope in graph.client.scopes for item in scope.deliveries}
        self.assertEqual(peer_delivery_ids, {"delivery_peer"})
        self.assertTrue(peer_delivery_ids.isdisjoint(client_delivery_ids))
        self.assertTrue(
            all(
                delivery.ad.ad_source == "peer"
                for scope in graph.peer.scopes
                for delivery in scope.deliveries
            )
        )

    def test_references_are_unique_and_preserve_original_source_ids(self) -> None:
        graph = build_evidence_graph(self.request, self.repository, self.briefs, include_peer=True)
        identities = [reference.identity for reference in graph.references]
        source_ids = {reference.source_id for reference in graph.references}

        self.assertEqual(len(identities), len(set(identities)))
        self.assertTrue(
            {
                "case_one", "campaign_one", "scope_one", "delivery_one", "ad_client",
                "report_a_new", "secondary_a_new", "limit_a_new", "comparison_one", "segment_one",
                "scope_peer", "delivery_peer", "report_peer",
            }.issubset(source_ids)
        )
        report_reference = next(reference for reference in graph.references if reference.source_id == "report_pending")
        self.assertEqual(report_reference.published_on_raw, "2026-01-03")
        self.assertEqual(report_reference.provenance, "client")

    def test_graph_is_immutable_and_serialization_is_deterministic(self) -> None:
        first = build_evidence_graph(self.request, self.repository, self.briefs, include_peer=True)
        second = build_evidence_graph(self.request, self.repository, self.briefs, include_peer=True)

        with self.assertRaises(FrozenInstanceError):
            first.peer = None  # type: ignore[misc]
        with self.assertRaises(AttributeError):
            first.references.append(first.references[0])  # type: ignore[attr-defined]
        self.assertEqual(first.to_trace_json(), second.to_trace_json())
        trace = json.loads(first.to_trace_json())
        self.assertEqual(trace["request"]["case_id"], "case_one")
        self.assertIsNone(trace["client"]["scopes"][0]["deliveries"][0]["outcome_reports"][2]["count"])

    def test_empty_sets_and_missing_or_cross_campaign_relationships_fail_explicitly(self) -> None:
        empty_request = replace(self.request, case_id="case_empty", campaign_id="campaign_empty")
        empty_graph = build_evidence_graph(empty_request, self.repository, {"campaign_empty": fixture_brief("campaign_empty")})
        self.assertEqual(empty_graph.client.ads, ())
        self.assertEqual(empty_graph.client.scopes, ())
        self.assertEqual(empty_graph.client.comparisons, ())

        with self.assertRaisesRegex(EvidenceGraphError, "no campaign brief"):
            build_evidence_graph(self.request, self.repository, {})
        with self.assertRaisesRegex(EvidenceGraphError, "does not match request campaign_id"):
            build_evidence_graph(self.request, self.repository, {"campaign_one": fixture_brief("campaign_other")})

        with sqlite3.connect(self.repository.database_path("delivery_report")) as connection:
            connection.execute(
                "INSERT INTO delivery_report VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("delivery_orphan", "scope_one", "2026-01-02", 1, 1, None, None, 1, "ad_missing"),
            )
        with self.assertRaises(RepositoryIntegrityError):
            build_evidence_graph(self.request, self.repository, self.briefs)


class EvidenceGraphIntegrationTests(unittest.TestCase):
    def test_real_graphs_are_deterministic_and_keep_peer_client_branches_separate(self) -> None:
        config = create_config()
        repository = EvidenceRepository(config.paths)
        briefs = load_campaign_briefs(config.paths.dataset_dir / "campaign_briefs")
        requests = load_marketing_requests(config.paths.dataset_dir / "sample_marketing_requests.csv")

        for request in requests[:3]:
            graph = build_evidence_graph(request, repository, briefs, include_peer=True)
            self.assertEqual(graph.request.case_id, request.case_id)
            self.assertEqual(graph.to_trace_json(), build_evidence_graph(request, repository, briefs, include_peer=True).to_trace_json())
            self.assertTrue(all(reference.source_id for reference in graph.references))
            if graph.peer is not None:
                client_ids = {delivery.delivery.delivery_id for scope in graph.client.scopes for delivery in scope.deliveries}
                peer_ids = {delivery.delivery.delivery_id for scope in graph.peer.scopes for delivery in scope.deliveries}
                self.assertTrue(client_ids.isdisjoint(peer_ids))
                self.assertTrue(all(scope.scope.provenance == "peer" for scope in graph.peer.scopes))
