"""Typed input-domain models with no decision or retrieval behavior."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal, Mapping


Objective = Literal["cost_per_outcome", "max_confirmed_outcomes", "net_value"]
SecondaryOperator = Literal["<=", ">="]
MetricStatus = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]
MetricUnit = Literal["USD", "count", "percent", "ratio"]

SUPPORTED_OBJECTIVES: Final[frozenset[str]] = frozenset(
    {"cost_per_outcome", "max_confirmed_outcomes", "net_value"}
)
SUPPORTED_SECONDARY_OPERATORS: Final[frozenset[str]] = frozenset({"<=", ">="})
SUPPORTED_METRIC_STATUSES: Final[frozenset[str]] = frozenset(
    {"confirmed", "pending", "unavailable", "partial_window", "projected"}
)
SUPPORTED_METRIC_UNITS: Final[frozenset[str]] = frozenset({"USD", "count", "percent", "ratio"})


@dataclass(frozen=True, slots=True)
class MarketingRequest:
    """One unchanged request row plus its validated, typed fields."""

    case_id: str
    campaign_id: str
    question: str
    as_of: date
    decision_deadline: date
    budget_usd: Decimal
    objective: Objective
    success_event: str
    outcome_value_usd: Decimal | None
    incentive_cost_usd: Decimal | None
    secondary_metric: str
    secondary_operator: SecondaryOperator
    secondary_limit_pct: Decimal
    source_path: Path
    row_number: int


@dataclass(frozen=True, slots=True)
class CampaignBrief:
    """A validated campaign brief with its original Markdown retained exactly."""

    campaign_id: str
    title: str
    campaign_description: str
    primary_metric: str
    qualifying_outcome: str
    total_budget_usd: Decimal
    testing_allowance_usd: Decimal
    decision_deadline: str
    sections: Mapping[str, str]
    raw_content: str
    source_path: Path

    @classmethod
    def create(
        cls,
        *,
        campaign_id: str,
        title: str,
        campaign_description: str,
        primary_metric: str,
        qualifying_outcome: str,
        total_budget_usd: Decimal,
        testing_allowance_usd: Decimal,
        decision_deadline: str,
        sections: Mapping[str, str],
        raw_content: str,
        source_path: Path,
    ) -> "CampaignBrief":
        """Freeze parsed section metadata before exposing the brief."""
        return cls(
            campaign_id=campaign_id,
            title=title,
            campaign_description=campaign_description,
            primary_metric=primary_metric,
            qualifying_outcome=qualifying_outcome,
            total_budget_usd=total_budget_usd,
            testing_allowance_usd=testing_allowance_usd,
            decision_deadline=decision_deadline,
            sections=MappingProxyType(dict(sections)),
            raw_content=raw_content,
            source_path=source_path,
        )


@dataclass(frozen=True, slots=True)
class CaseScope:
    """One scope record supplied for a request case."""

    scope_id: str
    case_id: str | None
    country: str
    region: str | None
    audience: str
    platform: str
    channel: str
    device: str | None
    os: str | None
    language: str | None
    age_band: str | None
    eligible: bool | None
    max_spend_usd: Decimal | None
    provenance: Literal["client", "peer"]


@dataclass(frozen=True, slots=True)
class Delivery:
    """One historical delivery record."""

    delivery_id: str
    scope_id: str
    delivery_date: date
    delivery_date_raw: str
    impressions: int
    clicks: int
    interactions: int | None
    video_starts: int | None
    spend_usd: Decimal
    ad_id: str
    provenance: Literal["client", "peer"]


@dataclass(frozen=True, slots=True)
class Ad:
    """One campaign or peer creative catalog record."""

    ad_id: str
    campaign_id: str
    ad_copy: str | None
    cta: str | None
    media_path: str
    ad_source: Literal["campaign", "peer"]
    brand: str


@dataclass(frozen=True, slots=True)
class OutcomeReport:
    """One untouched outcome/funnel reporting snapshot."""

    report_id: str
    delivery_id: str
    event: str
    stage: str
    count: int | None
    reported_on: date
    reported_on_raw: str
    settles_on: date | None
    settles_on_raw: str | None
    measurement_definition: str | None
    provenance: Literal["client", "peer"]


@dataclass(frozen=True, slots=True)
class SecondaryReport:
    """One untouched secondary-metric reporting snapshot."""

    report_id: str
    delivery_id: str
    metric: str
    numerator: int | None
    denominator: int | None
    window_days: int
    reported_on: date
    reported_on_raw: str
    settles_on: date | None
    settles_on_raw: str | None
    provenance: Literal["client", "peer"]


@dataclass(frozen=True, slots=True)
class AdLimit:
    """One dated spend/capacity constraint record."""

    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: Decimal | None
    remaining_capacity: int | None
    effective_on: date
    effective_on_raw: str
    reported_on: date
    reported_on_raw: str
    reason: str


@dataclass(frozen=True, slots=True)
class AbTestAssignment:
    """One delivered test-arm assignment record."""

    comparison_id: str
    arm_id: str
    delivery_id: str
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: date
    reported_on_raw: str
    provenance: Literal["client", "peer"]


@dataclass(frozen=True, slots=True)
class VideoSegmentMetric:
    """One video engagement measurement window."""

    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: int | None
    reported_on: date
    reported_on_raw: str
    provenance: Literal["client", "peer"]


@dataclass(frozen=True, slots=True)
class IntegrityDiagnostic:
    """A cross-database reference that cannot be resolved safely."""

    source_database: str
    source_id: str
    relationship: str
    referenced_id: str
