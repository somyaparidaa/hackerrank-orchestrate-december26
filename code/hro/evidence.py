"""Immutable, provenance-preserving evidence graph construction."""

from __future__ import annotations

import json
from dataclasses import dataclass, fields, is_dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping, Sequence

from .models import (
    AbTestAssignment,
    Ad,
    AdLimit,
    CampaignBrief,
    CaseScope,
    Delivery,
    MarketingRequest,
    OutcomeReport,
    SecondaryReport,
    VideoSegmentMetric,
)
from .provenance import EvidenceReference
from .repository import EvidenceRepository


class EvidenceGraphError(ValueError):
    """The supplied request, brief, or repository records cannot form a graph."""


@dataclass(frozen=True, slots=True)
class DeliveryEvidence:
    """All evidence linked to one concrete delivery and its catalog ad."""

    delivery: Delivery
    ad: Ad
    outcome_reports: tuple[OutcomeReport, ...]
    secondary_reports: tuple[SecondaryReport, ...]
    ab_assignments: tuple[AbTestAssignment, ...]
    video_segments: tuple[VideoSegmentMetric, ...]


@dataclass(frozen=True, slots=True)
class ScopeEvidence:
    """A scope, its dated limits, and its delivery paths."""

    scope: CaseScope
    ad_limits: tuple[AdLimit, ...]
    deliveries: tuple[DeliveryEvidence, ...]


@dataclass(frozen=True, slots=True)
class ComparisonEvidence:
    """All eligible assignments belonging to one completed comparison."""

    comparison_id: str
    provenance: str
    assignments: tuple[AbTestAssignment, ...]


@dataclass(frozen=True, slots=True)
class ClientEvidence:
    """Client-only catalog, scope, delivery, and comparison evidence."""

    ads: tuple[Ad, ...]
    scopes: tuple[ScopeEvidence, ...]
    comparisons: tuple[ComparisonEvidence, ...]


@dataclass(frozen=True, slots=True)
class PeerEvidence:
    """Opt-in peer-only evidence kept outside the client evidence branch."""

    ads: tuple[Ad, ...]
    scopes: tuple[ScopeEvidence, ...]
    comparisons: tuple[ComparisonEvidence, ...]


@dataclass(frozen=True, slots=True)
class EvidenceGraph:
    """Canonical immutable evidence for one request at its reporting cutoff."""

    request: MarketingRequest
    campaign_brief: CampaignBrief
    client: ClientEvidence
    peer: PeerEvidence | None
    references: tuple[EvidenceReference, ...]

    def to_trace_dict(self) -> dict[str, object]:
        """Return a deterministic, JSON-ready trace without media contents or secrets."""
        return _to_primitive(self)

    def to_trace_json(self) -> str:
        """Serialize this graph in stable compact JSON for traces/evaluation."""
        return json.dumps(self.to_trace_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _to_primitive(value: Any) -> Any:
    if is_dataclass(value):
        return {field.name: _to_primitive(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, (date, Decimal, Path)):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _to_primitive(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, tuple):
        return [_to_primitive(item) for item in value]
    return value


def _group_by_delivery(records: Sequence[Any]) -> dict[str, tuple[Any, ...]]:
    grouped: dict[str, list[Any]] = {}
    for record in records:
        grouped.setdefault(record.delivery_id, []).append(record)
    return {key: tuple(value) for key, value in grouped.items()}


def _comparisons(assignments: Sequence[AbTestAssignment]) -> tuple[ComparisonEvidence, ...]:
    grouped: dict[tuple[str, str], list[AbTestAssignment]] = {}
    for assignment in assignments:
        grouped.setdefault((assignment.comparison_id, assignment.provenance), []).append(assignment)
    return tuple(
        ComparisonEvidence(comparison_id, provenance, tuple(records))
        for (comparison_id, provenance), records in sorted(grouped.items())
    )


def _scope_evidence(
    scopes: Sequence[CaseScope],
    deliveries: Sequence[Delivery],
    ads: Sequence[Ad],
    outcomes: Sequence[OutcomeReport],
    secondary: Sequence[SecondaryReport],
    limits: Sequence[AdLimit],
    assignments: Sequence[AbTestAssignment],
    segments: Sequence[VideoSegmentMetric],
) -> tuple[ScopeEvidence, ...]:
    ads_by_id = {ad.ad_id: ad for ad in ads}
    outcomes_by_delivery = _group_by_delivery(outcomes)
    secondary_by_delivery = _group_by_delivery(secondary)
    assignments_by_delivery = _group_by_delivery(assignments)
    segments_by_delivery = _group_by_delivery(segments)
    deliveries_by_scope: dict[str, list[Delivery]] = {}
    for delivery in deliveries:
        deliveries_by_scope.setdefault(delivery.scope_id, []).append(delivery)
    limits_by_scope: dict[str, list[AdLimit]] = {}
    for limit in limits:
        limits_by_scope.setdefault(limit.scope_id, []).append(limit)

    evidence_scopes: list[ScopeEvidence] = []
    for scope in scopes:
        delivery_evidence: list[DeliveryEvidence] = []
        for delivery in deliveries_by_scope.get(scope.scope_id, []):
            ad = ads_by_id.get(delivery.ad_id)
            if ad is None:
                raise EvidenceGraphError(
                    f"scope_id={scope.scope_id!r}: delivery_id={delivery.delivery_id!r} "
                    f"references unavailable ad_id={delivery.ad_id!r}"
                )
            delivery_evidence.append(
                DeliveryEvidence(
                    delivery=delivery,
                    ad=ad,
                    outcome_reports=outcomes_by_delivery.get(delivery.delivery_id, ()),
                    secondary_reports=secondary_by_delivery.get(delivery.delivery_id, ()),
                    ab_assignments=assignments_by_delivery.get(delivery.delivery_id, ()),
                    video_segments=segments_by_delivery.get(delivery.delivery_id, ()),
                )
            )
        evidence_scopes.append(
            ScopeEvidence(
                scope=scope,
                ad_limits=tuple(limits_by_scope.get(scope.scope_id, ())),
                deliveries=tuple(delivery_evidence),
            )
        )
    return tuple(evidence_scopes)


def _references_for_graph(graph: EvidenceGraph) -> tuple[EvidenceReference, ...]:
    references: list[EvidenceReference] = [
        EvidenceReference(
            source_id=graph.request.case_id,
            source_type="marketing_request",
            provenance="request",
            parent_ids=(("campaign_id", graph.request.campaign_id),),
            published_on_raw=graph.request.as_of.isoformat(),
            effective_on_raw=None,
            description="Request cutoff and decision constraints.",
        ),
        EvidenceReference(
            source_id=graph.campaign_brief.campaign_id,
            source_type="campaign_brief",
            provenance="brief",
            parent_ids=(("campaign_id", graph.campaign_brief.campaign_id),),
            published_on_raw=None,
            effective_on_raw=None,
            description="Campaign objective, audience, and budget brief.",
        ),
    ]
    for branch in (graph.client, graph.peer):
        if branch is None:
            continue
        for ad in branch.ads:
            references.append(
                EvidenceReference(
                    ad.ad_id, "ad", ad.ad_source, (("campaign_id", ad.campaign_id),), None, None,
                    "Creative catalog record.",
                )
            )
        for scope_evidence in branch.scopes:
            scope = scope_evidence.scope
            scope_parents = (("case_id", scope.case_id),) if scope.case_id else (("campaign_id", graph.request.campaign_id),)
            references.append(
                EvidenceReference(
                    scope.scope_id, "case_scope", scope.provenance, scope_parents, None, None,
                    "Audience, market, channel, and eligibility scope.",
                )
            )
            for limit in scope_evidence.ad_limits:
                references.append(
                    EvidenceReference(
                        limit.limit_id, "ad_limit", "client",
                        (("scope_id", limit.scope_id), ("ad_id", limit.ad_id)),
                        limit.reported_on_raw, limit.effective_on_raw,
                        "Dated spend or capacity constraint.",
                    )
                )
            for delivery_evidence in scope_evidence.deliveries:
                delivery = delivery_evidence.delivery
                references.append(
                    EvidenceReference(
                        delivery.delivery_id, "delivery", delivery.provenance,
                        (("scope_id", delivery.scope_id), ("ad_id", delivery.ad_id)),
                        delivery.delivery_date_raw, None, "Delivered ad evidence.",
                    )
                )
                for report in delivery_evidence.outcome_reports:
                    references.append(
                        EvidenceReference(
                            report.report_id, "outcome_report", report.provenance,
                            (("delivery_id", report.delivery_id),), report.reported_on_raw, None,
                            f"{report.stage} report for event {report.event}.",
                        )
                    )
                for report in delivery_evidence.secondary_reports:
                    references.append(
                        EvidenceReference(
                            report.report_id, "secondary_report", report.provenance,
                            (("delivery_id", report.delivery_id),), report.reported_on_raw, None,
                            f"Secondary metric report for {report.metric}.",
                        )
                    )
                for segment in delivery_evidence.video_segments:
                    references.append(
                        EvidenceReference(
                            segment.segment_report_id, "video_segment_metric", segment.provenance,
                            (("delivery_id", segment.delivery_id),), segment.reported_on_raw, None,
                            "Video segment engagement measurement.",
                        )
                    )
        for comparison in branch.comparisons:
            for assignment in comparison.assignments:
                references.append(
                    EvidenceReference(
                        assignment.comparison_id, "ab_test_assignment", assignment.provenance,
                        (("arm_id", assignment.arm_id), ("delivery_id", assignment.delivery_id)),
                        assignment.reported_on_raw, None, "Completed comparison assignment.",
                    )
                )
    ordered = tuple(sorted(references, key=lambda reference: reference.identity))
    identities = [reference.identity for reference in ordered]
    if len(identities) != len(set(identities)):
        raise EvidenceGraphError("duplicate evidence-reference identity in normalized graph")
    return ordered


class EvidenceGraphBuilder:
    """Compose loader/repository results into one immutable request graph."""

    def __init__(self, repository: EvidenceRepository, briefs: Mapping[str, CampaignBrief]) -> None:
        self._repository = repository
        self._briefs = briefs

    def build(self, request: MarketingRequest, *, include_peer: bool = False) -> EvidenceGraph:
        brief = self._briefs.get(request.campaign_id)
        if brief is None:
            raise EvidenceGraphError(
                f"case_id={request.case_id!r}: no campaign brief for campaign_id={request.campaign_id!r}"
            )
        if brief.campaign_id != request.campaign_id:
            raise EvidenceGraphError(
                f"case_id={request.case_id!r}: brief campaign_id={brief.campaign_id!r} "
                f"does not match request campaign_id={request.campaign_id!r}"
            )

        client_ads = self._repository.campaign_ads(request)
        client_scopes = self._repository.case_scopes(request)
        client_assignments = self._repository.ab_tests(request)
        client = ClientEvidence(
            ads=client_ads,
            scopes=_scope_evidence(
                client_scopes,
                self._repository.deliveries(request),
                client_ads,
                self._repository.outcome_reports(request),
                self._repository.secondary_reports(request),
                self._repository.ad_limits(request),
                client_assignments,
                self._repository.video_segment_metrics(request),
            ),
            comparisons=_comparisons(client_assignments),
        )

        peer: PeerEvidence | None = None
        if include_peer:
            peer_ads = self._repository.peer_ads(request)
            peer_assignments = self._repository.peer_ab_tests(request)
            peer = PeerEvidence(
                ads=peer_ads,
                scopes=_scope_evidence(
                    self._repository.peer_scopes(request),
                    self._repository.peer_deliveries(request),
                    peer_ads,
                    self._repository.peer_outcome_reports(request),
                    self._repository.peer_secondary_reports(request),
                    (),
                    peer_assignments,
                    self._repository.peer_video_segment_metrics(request),
                ),
                comparisons=_comparisons(peer_assignments),
            )

        graph_without_references = EvidenceGraph(request, brief, client, peer, ())
        return EvidenceGraph(
            request=graph_without_references.request,
            campaign_brief=graph_without_references.campaign_brief,
            client=graph_without_references.client,
            peer=graph_without_references.peer,
            references=_references_for_graph(graph_without_references),
        )


def build_evidence_graph(
    request: MarketingRequest,
    repository: EvidenceRepository,
    briefs: Mapping[str, CampaignBrief],
    *,
    include_peer: bool = False,
) -> EvidenceGraph:
    """Convenience entry point for an immutable, cutoff-safe evidence graph."""
    return EvidenceGraphBuilder(repository, briefs).build(request, include_peer=include_peer)
