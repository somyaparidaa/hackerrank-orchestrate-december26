"""Tests for safe, provenance-preserving creative asset indexing."""

from __future__ import annotations

import sqlite3
import sys
import tempfile
import unittest
from dataclasses import fields
from datetime import datetime, timezone
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from hro.briefs import load_campaign_briefs  # noqa: E402
from hro.config import RepositoryPaths, create_config  # noqa: E402
from hro.creative import (  # noqa: E402
    CreativeCatalogBuilder,
    InMemoryInspectionCache,
    InspectionCacheEntry,
    build_creative_catalog,
    format_milliseconds,
)
from hro.evidence import build_evidence_graph  # noqa: E402
from hro.io import load_marketing_requests  # noqa: E402
from hro.repository import EvidenceRepository  # noqa: E402
from test_evidence import fixture_brief  # noqa: E402
from test_repository import create_fixture_databases, fixture_request  # noqa: E402


class CreativeCatalogFixtureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        create_fixture_databases(self.root)
        self.dataset = self.root / "dataset"
        self.media_root = self.dataset / "media"
        (self.media_root / "brand").mkdir(parents=True)
        (self.media_root / "brand" / "still.jpg").write_bytes(b"fixture-image")
        (self.media_root / "brand" / "first.jpg").write_bytes(b"first-image")
        (self.media_root / "brand" / "second.jpg").write_bytes(b"second-image")
        (self.media_root / "brand" / "clip.mp4").write_bytes(b"fixture-video")
        with sqlite3.connect(self.dataset / "ads.sqlite") as connection:
            connection.execute(
                "UPDATE ads SET ad_copy = ?, cta = ?, media_path = ? WHERE ad_id = ?",
                ("Exact supplied copy", "Exact CTA", "media/brand/still.jpg", "ad_client"),
            )
            connection.execute(
                "UPDATE ads SET media_path = ? WHERE ad_id = ?",
                ("media/brand/clip.mp4", "ad_peer"),
            )
        self.repository = EvidenceRepository(RepositoryPaths.from_repository_root(self.root))
        self.graph = build_evidence_graph(
            fixture_request(), self.repository, {"campaign_one": fixture_brief()}, include_peer=True
        )

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def _catalog(self):
        return build_creative_catalog(self.graph, self.media_root)

    def test_preserves_exact_copy_cta_and_indexes_single_image(self) -> None:
        record = self._catalog().find("ad_client", provenance="client")
        assert record is not None
        self.assertEqual(record.ad_copy, "Exact supplied copy")
        self.assertEqual(record.cta, "Exact CTA")
        self.assertEqual(record.original_media_path, "media/brand/still.jpg")
        self.assertEqual(record.provenance, "client")
        self.assertEqual(record.ad_source, "campaign")
        self.assertEqual(record.media_availability, "available")
        (asset,) = record.media_assets
        self.assertEqual(asset.media_type, "image")
        self.assertEqual(asset.size_bytes, len(b"fixture-image"))
        self.assertEqual(record.resolved_media_paths, ((self.media_root / "brand" / "still.jpg").resolve(),))
        self.assertEqual(record.source_reference.source_id, "ad_client")

    def test_carousel_paths_are_independent_and_hashes_are_stable(self) -> None:
        with sqlite3.connect(self.dataset / "ads.sqlite") as connection:
            connection.execute(
                "UPDATE ads SET media_path = ? WHERE ad_id = ?",
                ("media/brand/first.jpg\nmedia/brand/second.jpg", "ad_client"),
            )
        graph = build_evidence_graph(fixture_request(), self.repository, {"campaign_one": fixture_brief()})
        first = build_creative_catalog(graph, self.media_root).find("ad_client", provenance="client")
        second = build_creative_catalog(graph, self.media_root).find("ad_client", provenance="client")
        assert first is not None and second is not None
        self.assertEqual([asset.original_path for asset in first.media_assets], ["media/brand/first.jpg", "media/brand/second.jpg"])
        self.assertTrue(all(asset.availability == "available" for asset in first.media_assets))
        first_hashes = [asset.sha256_hex for asset in first.media_assets]
        self.assertNotEqual(first_hashes[0], first_hashes[1])
        self.assertEqual(first_hashes, [asset.sha256_hex for asset in second.media_assets])

    def test_video_segments_have_readable_offsets_and_source_references(self) -> None:
        peer = self._catalog().find("ad_peer", provenance="peer")
        assert peer is not None
        self.assertEqual(peer.media_assets[0].media_type, "video")
        (segment,) = peer.video_segments
        self.assertEqual((segment.start_timestamp, segment.end_timestamp), ("00:00.000", "00:01.000"))
        self.assertEqual(segment.source_reference.source_id, "segment_peer")
        self.assertEqual(segment.source_reference.parent_ids, (("delivery_id", "delivery_peer"),))
        self.assertEqual(segment.provenance, "peer")
        self.assertEqual(format_milliseconds(3_661_007), "1:01:01.007")
        with self.assertRaises(ValueError):
            format_milliseconds(-1)

    def test_missing_unsupported_and_traversal_paths_are_explicit(self) -> None:
        builder = CreativeCatalogBuilder(self.media_root)
        missing = builder._index_path("media/brand/missing.jpg")
        unsupported = builder._index_path("media/brand/document.txt")
        traversal = builder._index_path("media/../outside.jpg")
        absolute = builder._index_path("/private/outside.jpg")
        self.assertEqual((missing.availability, missing.media_type), ("missing", "image"))
        self.assertEqual((unsupported.availability, unsupported.media_type), ("unsupported", "unsupported"))
        self.assertEqual((traversal.availability, traversal.resolved_path), ("unsafe", None))
        self.assertEqual((absolute.availability, absolute.resolved_path), ("unsafe", None))

    def test_client_peer_provenance_and_no_visual_description_are_preserved(self) -> None:
        catalog = self._catalog()
        self.assertEqual([(item.ad_id, item.provenance) for item in catalog.records], [
            ("ad_client", "client"), ("ad_future", "client"), ("ad_peer", "peer"),
        ])
        self.assertNotIn("visual_description", {field.name for field in fields(catalog.records[0])})
        trace = catalog.to_trace_dict()
        self.assertNotIn("visual_description", str(trace))
        empty_media = catalog.find("ad_future", provenance="client")
        assert empty_media is not None
        self.assertEqual(empty_media.media_availability, "not_provided")

    def test_optional_cache_is_explicitly_provenanced_and_immutable(self) -> None:
        creative = self._catalog().find("ad_client", provenance="client")
        assert creative is not None
        media_hash = creative.media_assets[0].sha256_hex
        assert media_hash is not None
        entry = InspectionCacheEntry.create(
            media_hash=media_hash,
            inspection_result={"labels": ["caller-supplied"]},
            inspector="future-local-inspector",
            model_version="v1",
            inspected_at=datetime(2026, 1, 3, tzinfo=timezone.utc),
            provenance=creative.source_reference,
        )
        cache = InMemoryInspectionCache()
        self.assertIsNone(cache.get(media_hash))
        cache.put(entry)
        self.assertIs(cache.get(media_hash), entry)
        self.assertEqual(cache.get(media_hash).provenance.source_id, "ad_client")  # type: ignore[union-attr]
        with self.assertRaises(TypeError):
            entry.inspection_result["new"] = "not allowed"  # type: ignore[index]


class CreativeCatalogIntegrationTests(unittest.TestCase):
    def test_real_media_and_video_segments_are_indexed_without_inspection(self) -> None:
        config = create_config()
        repository = EvidenceRepository(config.paths)
        briefs = load_campaign_briefs(config.paths.dataset_dir / "campaign_briefs")
        requests = load_marketing_requests(config.paths.dataset_dir / "sample_marketing_requests.csv")
        found_segment = False
        found_media = False

        for request in requests:
            graph = build_evidence_graph(request, repository, briefs, include_peer=True)
            catalog = build_creative_catalog(graph, config.paths.dataset_dir / "media")
            for record in catalog.records:
                for asset in record.media_assets:
                    self.assertFalse(asset.resolved_path is not None and not asset.resolved_path.is_relative_to(config.paths.dataset_dir / "media"))
                    if asset.availability == "available":
                        found_media = True
                        self.assertIsNotNone(asset.sha256_hex)
                        self.assertIn(asset.media_type, {"image", "video"})
                for segment in record.video_segments:
                    found_segment = True
                    self.assertEqual(segment.source_reference.source_id, segment.segment_report_id)
                    self.assertEqual(segment.start_timestamp, format_milliseconds(segment.start_ms))
                    self.assertEqual(segment.end_timestamp, format_milliseconds(segment.end_ms))
            if found_media and found_segment:
                break
        self.assertTrue(found_media)
        self.assertTrue(found_segment)

