"""Safe, read-only creative asset indexing for normalized evidence graphs.

This module deliberately exposes only supplied copy, CTA, file metadata, and
video measurement windows.  It does not inspect media pixels/audio or generate
creative descriptions.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Mapping, Protocol, Sequence

from .evidence import ClientEvidence, EvidenceGraph, PeerEvidence
from .models import VideoSegmentMetric
from .provenance import EvidenceReference


MediaAvailability = Literal[
    "available", "missing", "unsupported", "unsafe", "unreadable", "not_provided"
]
MediaType = Literal["image", "video", "unsupported"]

_IMAGE_SUFFIXES = frozenset({".gif", ".jpeg", ".jpg", ".png", ".webp"})
_VIDEO_SUFFIXES = frozenset({".mov", ".mp4", ".webm"})


class CreativeCatalogError(ValueError):
    """A graph does not contain enough internally consistent creative evidence."""


@dataclass(frozen=True, slots=True)
class MediaAsset:
    """One original media path and its safe, local indexing result."""

    original_path: str
    resolved_path: Path | None
    availability: MediaAvailability
    media_type: MediaType
    size_bytes: int | None
    sha256_hex: str | None
    diagnostic: str | None


@dataclass(frozen=True, slots=True)
class VideoSegmentReference:
    """A source-cited engagement window on the original linked video."""

    segment_report_id: str
    delivery_id: str
    start_ms: int
    end_ms: int
    start_timestamp: str
    end_timestamp: str
    reported_on_raw: str
    provenance: Literal["client", "peer"]
    source_reference: EvidenceReference


@dataclass(frozen=True, slots=True)
class CreativeAssetRecord:
    """Copy, CTA, media pointers, and video evidence for one catalog ad."""

    ad_id: str
    campaign_id: str
    ad_source: Literal["campaign", "peer"]
    provenance: Literal["client", "peer"]
    ad_copy: str | None
    cta: str | None
    original_media_path: str
    media_assets: tuple[MediaAsset, ...]
    video_segments: tuple[VideoSegmentReference, ...]
    source_reference: EvidenceReference

    @property
    def resolved_media_paths(self) -> tuple[Path, ...]:
        """Safe resolved paths, including a missing file's expected location."""
        return tuple(asset.resolved_path for asset in self.media_assets if asset.resolved_path is not None)

    @property
    def media_availability(self) -> MediaAvailability:
        """A conservative summary that makes absent or unsafe media explicit."""
        if not self.media_assets:
            return "not_provided"
        statuses = {asset.availability for asset in self.media_assets}
        for status in ("unsafe", "unreadable", "missing", "unsupported"):
            if status in statuses:
                return status  # type: ignore[return-value]
        return "available"


@dataclass(frozen=True, slots=True)
class CreativeCatalog:
    """Immutable, deterministically ordered creative records for one evidence graph."""

    media_root: Path
    records: tuple[CreativeAssetRecord, ...]

    def find(
        self, ad_id: str, *, provenance: Literal["client", "peer"]
    ) -> CreativeAssetRecord | None:
        """Look up an ad without collapsing otherwise ambiguous client/peer IDs."""
        for record in self.records:
            if record.ad_id == ad_id and record.provenance == provenance:
                return record
        return None

    def to_trace_dict(self) -> dict[str, object]:
        """Return deterministic metadata only; binary media is never serialized."""
        return _to_primitive(self)


@dataclass(frozen=True, slots=True)
class InspectionCacheEntry:
    """A future inspector's cache result, explicitly tied to supplied evidence."""

    media_hash: str
    inspection_result: Mapping[str, Any]
    inspector: str
    model_version: str | None
    inspected_at: datetime
    provenance: EvidenceReference

    @classmethod
    def create(
        cls,
        *,
        media_hash: str,
        inspection_result: Mapping[str, Any],
        inspector: str,
        model_version: str | None,
        inspected_at: datetime,
        provenance: EvidenceReference,
    ) -> "InspectionCacheEntry":
        """Freeze cache payload metadata before a caller stores it."""
        return cls(
            media_hash=media_hash,
            inspection_result=MappingProxyType(dict(inspection_result)),
            inspector=inspector,
            model_version=model_version,
            inspected_at=inspected_at,
            provenance=provenance,
        )


class InspectionCache(Protocol):
    """Optional storage boundary for a later, explicitly configured inspector."""

    def get(self, media_hash: str) -> InspectionCacheEntry | None: ...

    def put(self, entry: InspectionCacheEntry) -> None: ...


class InMemoryInspectionCache:
    """A no-network, caller-controlled cache implementation for future use."""

    def __init__(self) -> None:
        self._entries: dict[str, InspectionCacheEntry] = {}

    def get(self, media_hash: str) -> InspectionCacheEntry | None:
        return self._entries.get(media_hash)

    def put(self, entry: InspectionCacheEntry) -> None:
        self._entries[entry.media_hash] = entry


def format_milliseconds(milliseconds: int) -> str:
    """Format a non-negative source offset as ``MM:SS.mmm`` (or hours if needed)."""
    if milliseconds < 0:
        raise ValueError("video timestamp milliseconds must be non-negative")
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, millis = divmod(remainder, 1_000)
    if hours:
        return f"{hours:d}:{minutes:02d}:{seconds:02d}.{millis:03d}"
    return f"{minutes:02d}:{seconds:02d}.{millis:03d}"


def _to_primitive(value: Any) -> Any:
    if is_dataclass(value):
        return {field.name: _to_primitive(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, (Path, datetime)):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _to_primitive(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, tuple):
        return [_to_primitive(item) for item in value]
    return value


class CreativeCatalogBuilder:
    """Index supplied media under one trusted ``dataset/media`` directory."""

    def __init__(self, media_root: Path) -> None:
        self._media_root = media_root.resolve()

    def build(self, graph: EvidenceGraph) -> CreativeCatalog:
        """Index all catalog ads while preserving client and peer provenance."""
        records: list[CreativeAssetRecord] = []
        records.extend(self._records_for_branch(graph, graph.client, "client"))
        if graph.peer is not None:
            records.extend(self._records_for_branch(graph, graph.peer, "peer"))
        return CreativeCatalog(
            media_root=self._media_root,
            records=tuple(sorted(records, key=lambda record: (record.provenance, record.ad_id))),
        )

    def _records_for_branch(
        self,
        graph: EvidenceGraph,
        branch: ClientEvidence | PeerEvidence,
        provenance: Literal["client", "peer"],
    ) -> Sequence[CreativeAssetRecord]:
        ad_references = {
            (reference.source_id, reference.provenance): reference
            for reference in graph.references
            if reference.source_type == "ad"
        }
        segments_by_ad: dict[str, list[VideoSegmentMetric]] = {}
        for scope in branch.scopes:
            if scope.scope.provenance != provenance:
                raise CreativeCatalogError("creative branch provenance does not match its scope")
            for delivery in scope.deliveries:
                if delivery.delivery.provenance != provenance:
                    raise CreativeCatalogError("creative branch provenance does not match its delivery")
                segments_by_ad.setdefault(delivery.ad.ad_id, []).extend(delivery.video_segments)

        records: list[CreativeAssetRecord] = []
        for ad in branch.ads:
            expected_ad_source = "peer" if provenance == "peer" else "campaign"
            if ad.ad_source != expected_ad_source:
                raise CreativeCatalogError(
                    f"ad_id={ad.ad_id!r}: {provenance} creative has ad_source={ad.ad_source!r}"
                )
            reference = ad_references.get((ad.ad_id, ad.ad_source))
            if reference is None:
                raise CreativeCatalogError(f"ad_id={ad.ad_id!r}: missing source evidence reference")
            records.append(
                CreativeAssetRecord(
                    ad_id=ad.ad_id,
                    campaign_id=ad.campaign_id,
                    ad_source=ad.ad_source,
                    provenance=provenance,
                    ad_copy=ad.ad_copy,
                    cta=ad.cta,
                    original_media_path=ad.media_path,
                    media_assets=tuple(self._index_paths(ad.media_path)),
                    video_segments=tuple(
                        self._segment_reference(graph, segment)
                        for segment in sorted(
                            segments_by_ad.get(ad.ad_id, ()),
                            key=lambda item: (
                                item.segment_start_ms,
                                item.segment_end_ms,
                                item.segment_report_id,
                                item.delivery_id,
                            ),
                        )
                    ),
                    source_reference=reference,
                )
            )
        return records

    def _index_paths(self, original_media_path: str) -> Sequence[MediaAsset]:
        # Empty paths are represented by the record-level ``not_provided`` state.
        return [self._index_path(path) for path in original_media_path.splitlines() if path.strip()]

    def _index_path(self, original_path: str) -> MediaAsset:
        candidate_text = original_path.strip()
        candidate = Path(candidate_text)
        if candidate.is_absolute():
            return self._unavailable(original_path, "unsafe", "absolute media paths are not permitted")

        # Catalog values use ``media/...`` relative to dataset. Accept a path
        # relative to media root too, but never accept an escape after resolution.
        relative = Path(*candidate.parts[1:]) if candidate.parts[:1] == ("media",) else candidate
        try:
            resolved = (self._media_root / relative).resolve()
            resolved.relative_to(self._media_root)
        except (OSError, ValueError):
            return self._unavailable(original_path, "unsafe", "media path escapes the permitted media directory")

        media_type = self._media_type(resolved)
        if media_type == "unsupported":
            return self._unavailable(
                original_path, "unsupported", f"unsupported media suffix {resolved.suffix or '<none>'}"
            )
        if not resolved.is_file():
            return MediaAsset(original_path, resolved, "missing", media_type, None, None, "media file is missing")
        try:
            return MediaAsset(
                original_path=original_path,
                resolved_path=resolved,
                availability="available",
                media_type=media_type,
                size_bytes=resolved.stat().st_size,
                sha256_hex=self._sha256(resolved),
                diagnostic=None,
            )
        except OSError as error:
            return MediaAsset(original_path, resolved, "unreadable", media_type, None, None, str(error))

    @staticmethod
    def _media_type(path: Path) -> MediaType:
        suffix = path.suffix.lower()
        if suffix in _IMAGE_SUFFIXES:
            return "image"
        if suffix in _VIDEO_SUFFIXES:
            return "video"
        return "unsupported"

    @staticmethod
    def _unavailable(original_path: str, availability: MediaAvailability, diagnostic: str) -> MediaAsset:
        return MediaAsset(original_path, None, availability, "unsupported", None, None, diagnostic)

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = sha256()
        with path.open("rb") as media_file:
            for chunk in iter(lambda: media_file.read(131_072), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _segment_reference(graph: EvidenceGraph, segment: VideoSegmentMetric) -> VideoSegmentReference:
        reference = next(
            (
                item
                for item in graph.references
                if item.source_type == "video_segment_metric"
                and item.source_id == segment.segment_report_id
                and item.provenance == segment.provenance
            ),
            None,
        )
        if reference is None:
            raise CreativeCatalogError(
                f"segment_report_id={segment.segment_report_id!r}: missing source evidence reference"
            )
        return VideoSegmentReference(
            segment_report_id=segment.segment_report_id,
            delivery_id=segment.delivery_id,
            start_ms=segment.segment_start_ms,
            end_ms=segment.segment_end_ms,
            start_timestamp=format_milliseconds(segment.segment_start_ms),
            end_timestamp=format_milliseconds(segment.segment_end_ms),
            reported_on_raw=segment.reported_on_raw,
            provenance=segment.provenance,
            source_reference=reference,
        )


def build_creative_catalog(graph: EvidenceGraph, media_root: Path) -> CreativeCatalog:
    """Convenience entry point for safe creative indexing without any provider."""
    return CreativeCatalogBuilder(media_root).build(graph)
