"""Cutoff-safe, provenance-preserving marketing metric calculations.

Every calculation in this module is deterministic, uses exact ``Decimal``
arithmetic internally, preserves source IDs and ``EvidenceReference`` links,
and keeps client and peer evidence strictly separate.  Pending, missing,
partial-window, projected, and unavailable states are represented explicitly
and are never coerced to zero.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields, is_dataclass
from datetime import date
from decimal import Decimal, ROUND_FLOOR, ROUND_HALF_EVEN
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal, Mapping, Sequence

from .config import METRIC_STATUS_VOCABULARY
from .evidence import ClientEvidence, DeliveryEvidence, EvidenceGraph, PeerEvidence
from .models import (
    CaseScope,
    MarketingRequest,
    MetricStatus,
    MetricUnit,
    OutcomeReport,
    SUPPORTED_OBJECTIVES,
    SUPPORTED_SECONDARY_OPERATORS,
    SecondaryOperator,
    SecondaryReport,
    VideoSegmentMetric,
)
from .provenance import EvidenceReference


ROUNDING_MODE: Final[str] = ROUND_HALF_EVEN
DEFAULT_DECIMAL_PLACES: Final[int] = 2

_OPERATIONAL_EXPORT_MARKERS: Final[tuple[str, ...]] = (
    "operational dashboard export",
    "dashboard placeholder",
)
_PARTIAL_WINDOW_MARKERS: Final[tuple[str, ...]] = (
    "partial export",
    "partial window",
    "final day is incomplete",
    "incomplete window",
    "incomplete day",
)


class MetricCalculationError(ValueError):
    """Raised when metric inputs cannot be evaluated safely."""


class MetricConflictError(MetricCalculationError):
    """Raised when cutoff-eligible snapshots contradict one another."""


class MetricProvenanceError(MetricCalculationError):
    """Raised when records violate delivery, cutoff, or client/peer provenance."""


def round_metric(value: Decimal, decimal_places: int = DEFAULT_DECIMAL_PLACES) -> Decimal:
    """Round a ``Decimal`` metric deterministically using ``ROUND_HALF_EVEN``."""
    if not value.is_finite():
        raise MetricCalculationError(f"cannot round non-finite metric value {value!r}")
    if decimal_places < 0:
        raise MetricCalculationError(f"decimal_places must be non-negative, got {decimal_places}")
    quantum = Decimal("1") if decimal_places == 0 else Decimal("1").scaleb(-decimal_places)
    rounded = value.quantize(quantum, rounding=ROUND_HALF_EVEN)
    return Decimal("0").quantize(quantum) if rounded == 0 else rounded


def _validate_status(status: MetricStatus) -> MetricStatus:
    if status not in METRIC_STATUS_VOCABULARY:
        raise MetricCalculationError(f"unsupported metric status {status!r}")
    return status


def _validate_finite(value: Decimal, field_name: str) -> Decimal:
    if not value.is_finite():
        raise MetricCalculationError(f"{field_name} must be finite, got {value!r}")
    return value


def _is_operational_dashboard_export(measurement_definition: str | None) -> bool:
    if not measurement_definition:
        return False
    lowered = measurement_definition.lower()
    return any(marker in lowered for marker in _OPERATIONAL_EXPORT_MARKERS)


def _is_partial_window(measurement_definition: str | None) -> bool:
    if not measurement_definition:
        return False
    lowered = measurement_definition.lower()
    return any(marker in lowered for marker in _PARTIAL_WINDOW_MARKERS)


def _dedupe_str(values: Sequence[str]) -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for item in values:
        if item:
            seen[item] = None
    return tuple(seen)


def _dedupe_refs(references: Sequence[EvidenceReference]) -> tuple[EvidenceReference, ...]:
    seen: dict[tuple[str, str, tuple[tuple[str, str], ...]], EvidenceReference] = {}
    for reference in references:
        seen[reference.identity] = reference
    return tuple(sorted(seen.values(), key=lambda item: item.identity))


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


@dataclass(frozen=True, slots=True)
class MetricValueOverride:
    """Optional caller-supplied per-delivery value terms with explicit provenance."""

    outcome_value_usd: Decimal | None = None
    incentive_cost_usd: Decimal | None = None
    source_ids: tuple[str, ...] = ()
    source_references: tuple[EvidenceReference, ...] = ()


@dataclass(frozen=True, slots=True)
class CalculationRecord:
    """Reproducible audit record for one derived metric."""

    formula: str
    inputs: Mapping[str, str | int | None]
    exact_result: Decimal | None
    rounded_result: Decimal | None
    rounding_mode: str
    decimal_places: int | None
    source_ids: tuple[str, ...]
    source_references: tuple[EvidenceReference, ...]
    as_of_raw: str | None
    superseded_source_ids: tuple[str, ...] = ()
    excluded_source_ids: tuple[str, ...] = ()
    diagnostics: tuple[str, ...] = ()

    @classmethod
    def create(
        cls,
        *,
        formula: str,
        inputs: Mapping[str, str | int | None],
        exact_result: Decimal | None,
        rounded_result: Decimal | None,
        rounding_mode: str,
        decimal_places: int | None,
        source_ids: Sequence[str],
        source_references: Sequence[EvidenceReference] = (),
        as_of_raw: str | None = None,
        superseded_source_ids: Sequence[str] = (),
        excluded_source_ids: Sequence[str] = (),
        diagnostics: Sequence[str] = (),
    ) -> "CalculationRecord":
        """Construct an immutable calculation record with frozen inputs."""
        return cls(
            formula=formula,
            inputs=MappingProxyType(dict(inputs)),
            exact_result=exact_result,
            rounded_result=rounded_result,
            rounding_mode=rounding_mode,
            decimal_places=decimal_places,
            source_ids=_dedupe_str(source_ids),
            source_references=_dedupe_refs(source_references),
            as_of_raw=as_of_raw,
            superseded_source_ids=_dedupe_str(superseded_source_ids),
            excluded_source_ids=_dedupe_str(excluded_source_ids),
            diagnostics=_dedupe_str(diagnostics),
        )


@dataclass(frozen=True, slots=True)
class MetricResult:
    """One derived primary or auxiliary metric with status and provenance."""

    name: str
    value: Decimal | None
    exact_value: Decimal | None
    unit: MetricUnit
    status: MetricStatus
    calculation: CalculationRecord

    def __post_init__(self) -> None:
        _validate_status(self.status)

    def to_output_dict(self) -> dict[str, object]:
        """Serialize to the ``primary`` object shape in ``decision_metrics_json``."""
        serialized_value: int | float | None
        if self.value is None:
            serialized_value = None
        elif self.unit == "count":
            serialized_value = int(self.value)
        else:
            serialized_value = float(self.value)
        return {
            "name": self.name,
            "unit": self.unit,
            "value": serialized_value,
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class SecondaryMetricResult:
    """One derived secondary metric with exact limit check and provenance."""

    name: str
    value: Decimal | None
    exact_value: Decimal | None
    unit: MetricUnit
    status: MetricStatus
    operator: SecondaryOperator
    limit_pct: Decimal
    meets_limit: bool | None
    headroom_pct: Decimal | None
    numerator: int | None
    denominator: int | None
    window_days: int | None
    settles_on: date | None
    settles_on_raw: str | None
    calculation: CalculationRecord

    def __post_init__(self) -> None:
        _validate_status(self.status)
        if self.operator not in SUPPORTED_SECONDARY_OPERATORS:
            raise MetricCalculationError(f"unsupported secondary operator {self.operator!r}")

    def to_output_dict(self, *, include_counts: bool = False) -> dict[str, object]:
        """Serialize to the ``secondary`` object shape in ``decision_metrics_json``."""
        payload: dict[str, object] = {
            "name": self.name,
            "unit": self.unit,
            "value": None if self.value is None else float(self.value),
            "status": self.status,
            "limit": float(self.limit_pct),
            "operator": self.operator,
            "meets_limit": self.meets_limit,
        }
        if include_counts:
            payload["numerator"] = self.numerator
            payload["denominator"] = self.denominator
        return payload


@dataclass(frozen=True, slots=True)
class FunnelMetricResult:
    """One cutoff-safe funnel-stage snapshot kept separate from qualifying outcomes."""

    event: str
    stage: str
    count: int | None
    status: MetricStatus
    reported_on: date
    reported_on_raw: str
    settles_on: date | None
    settles_on_raw: str | None
    measurement_definition: str | None
    calculation: CalculationRecord


@dataclass(frozen=True, slots=True)
class VideoSegmentRateResult:
    """CTA engagement rate per 100 playbacks for one video segment window."""

    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: int | None
    cta_rate_per_100_playbacks: Decimal | None
    exact_cta_rate_per_100_playbacks: Decimal | None
    status: MetricStatus
    calculation: CalculationRecord


@dataclass(frozen=True, slots=True)
class DeliveryMetrics:
    """All derived metrics for one concrete delivery without cross-delivery mixing."""

    delivery_id: str
    scope_id: str
    ad_variant_id: str
    provenance: Literal["client", "peer"]
    delivery_date: date
    delivery_date_raw: str
    spend_usd: Decimal
    qualifying_outcomes: int | None
    qualifying_outcomes_status: MetricStatus
    qualifying_outcomes_report_id: str | None
    qualifying_outcomes_settles_on: date | None
    qualifying_outcomes_settles_on_raw: str | None
    primary: MetricResult
    secondary: SecondaryMetricResult
    outcomes_per_100_usd: MetricResult
    net_value_per_dollar: MetricResult | None
    funnel_metrics: tuple[FunnelMetricResult, ...]
    video_segment_rates: tuple[VideoSegmentRateResult, ...]
    native_outcome_events: tuple[str, ...]
    diagnostics: tuple[str, ...]

    def to_decision_metric_dict(self, *, include_secondary_counts: bool = False) -> dict[str, object]:
        """Serialize to one element of ``decision_metrics_json``."""
        return {
            "ad_variant_id": self.ad_variant_id,
            "scope": {"scope_id": self.scope_id},
            "spend_usd": float(self.spend_usd),
            "qualifying_outcomes": self.qualifying_outcomes,
            "primary": self.primary.to_output_dict(),
            "secondary": self.secondary.to_output_dict(include_counts=include_secondary_counts),
        }

    def to_trace_dict(self) -> dict[str, object]:
        """Return a deterministic, JSON-ready dictionary for trace and evaluation."""
        return _to_primitive(self)


@dataclass(frozen=True, slots=True)
class CaseMetrics:
    """Complete, client/peer-isolated metric evaluation for one evidence graph."""

    case_id: str
    campaign_id: str
    as_of: date
    as_of_raw: str
    objective: str
    success_event: str
    secondary_metric: str
    secondary_operator: SecondaryOperator
    secondary_limit_pct: Decimal
    client_metrics: tuple[DeliveryMetrics, ...]
    peer_metrics: tuple[DeliveryMetrics, ...] | None

    def for_delivery(
        self, delivery_id: str, *, provenance: Literal["client", "peer"] = "client"
    ) -> DeliveryMetrics | None:
        """Look up one delivery's metrics within the specified provenance branch."""
        collection = self.client_metrics if provenance == "client" else (self.peer_metrics or ())
        for item in collection:
            if item.delivery_id == delivery_id:
                return item
        return None

    def for_scope(
        self, scope_id: str, *, provenance: Literal["client", "peer"] = "client"
    ) -> tuple[DeliveryMetrics, ...]:
        """Return all delivery metrics attached to a scope in deterministic order."""
        collection = self.client_metrics if provenance == "client" else (self.peer_metrics or ())
        return tuple(item for item in collection if item.scope_id == scope_id)

    def to_trace_dict(self) -> dict[str, object]:
        """Return a deterministic JSON-ready trace dictionary."""
        return _to_primitive(self)

    def to_trace_json(self) -> str:
        """Serialize to deterministic compact JSON."""
        return json.dumps(self.to_trace_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


# ---------------------------------------------------------------------------
# Pure deterministic formula primitives
# ---------------------------------------------------------------------------


def calculate_cost_per_outcome(
    *,
    spend_usd: Decimal,
    qualifying_outcomes: int | None,
    outcome_status: MetricStatus,
    source_ids: Sequence[str] = (),
    source_references: Sequence[EvidenceReference] = (),
    as_of_raw: str | None = None,
    superseded_source_ids: Sequence[str] = (),
    excluded_source_ids: Sequence[str] = (),
    diagnostics: Sequence[str] = (),
) -> MetricResult:
    """Calculate ``spend_usd / qualifying_outcomes`` without dividing by zero."""
    _validate_finite(spend_usd, "spend_usd")
    _validate_status(outcome_status)
    extra_diagnostics = list(diagnostics)
    inputs: dict[str, str | int | None] = {
        "spend_usd": str(spend_usd),
        "qualifying_outcomes": qualifying_outcomes,
        "outcome_status": outcome_status,
    }
    formula = "spend_usd / qualifying_outcomes"

    if spend_usd < 0:
        extra_diagnostics.append("negative_spend")
        status: MetricStatus = "unavailable"
        exact = None
        rounded = None
    elif outcome_status == "pending":
        status = "pending"
        exact = None
        rounded = None
    elif outcome_status == "unavailable" or qualifying_outcomes is None:
        status = "unavailable"
        exact = None
        rounded = None
    elif qualifying_outcomes < 0:
        extra_diagnostics.append("negative_qualifying_outcomes")
        status = "unavailable"
        exact = None
        rounded = None
    elif qualifying_outcomes == 0:
        extra_diagnostics.append("zero_qualifying_outcomes_for_cost_per_outcome")
        status = "unavailable"
        exact = None
        rounded = None
    else:
        exact = spend_usd / Decimal(qualifying_outcomes)
        rounded = round_metric(exact, DEFAULT_DECIMAL_PLACES)
        status = outcome_status

    record = CalculationRecord.create(
        formula=formula,
        inputs=inputs,
        exact_result=exact,
        rounded_result=rounded,
        rounding_mode=ROUNDING_MODE,
        decimal_places=DEFAULT_DECIMAL_PLACES,
        source_ids=source_ids,
        source_references=source_references,
        as_of_raw=as_of_raw,
        superseded_source_ids=superseded_source_ids,
        excluded_source_ids=excluded_source_ids,
        diagnostics=extra_diagnostics,
    )
    return MetricResult(
        name="cost_per_outcome",
        value=rounded,
        exact_value=exact,
        unit="USD",
        status=status,
        calculation=record,
    )


def calculate_outcome_count(
    *,
    qualifying_outcomes: int | None,
    outcome_status: MetricStatus,
    name: str = "max_confirmed_outcomes",
    source_ids: Sequence[str] = (),
    source_references: Sequence[EvidenceReference] = (),
    as_of_raw: str | None = None,
    superseded_source_ids: Sequence[str] = (),
    excluded_source_ids: Sequence[str] = (),
    diagnostics: Sequence[str] = (),
) -> MetricResult:
    """Represent qualifying outcome count while preserving measured zero vs null."""
    _validate_status(outcome_status)
    extra_diagnostics = list(diagnostics)
    inputs: dict[str, str | int | None] = {
        "qualifying_outcomes": qualifying_outcomes,
        "outcome_status": outcome_status,
    }
    formula = "qualifying_outcomes"

    if outcome_status == "pending":
        status: MetricStatus = "pending"
        exact = None
        rounded = None
    elif outcome_status == "unavailable" or qualifying_outcomes is None:
        status = "unavailable"
        exact = None
        rounded = None
    elif qualifying_outcomes < 0:
        extra_diagnostics.append("negative_qualifying_outcomes")
        status = "unavailable"
        exact = None
        rounded = None
    else:
        exact = Decimal(qualifying_outcomes)
        rounded = exact
        status = outcome_status

    record = CalculationRecord.create(
        formula=formula,
        inputs=inputs,
        exact_result=exact,
        rounded_result=rounded,
        rounding_mode="EXACT",
        decimal_places=0,
        source_ids=source_ids,
        source_references=source_references,
        as_of_raw=as_of_raw,
        superseded_source_ids=superseded_source_ids,
        excluded_source_ids=excluded_source_ids,
        diagnostics=extra_diagnostics,
    )
    return MetricResult(
        name=name,
        value=rounded,
        exact_value=exact,
        unit="count",
        status=status,
        calculation=record,
    )


def calculate_net_value(
    *,
    spend_usd: Decimal,
    qualifying_outcomes: int | None,
    outcome_status: MetricStatus,
    outcome_value_usd: Decimal | None,
    incentive_cost_usd: Decimal | None = None,
    source_ids: Sequence[str] = (),
    source_references: Sequence[EvidenceReference] = (),
    as_of_raw: str | None = None,
    superseded_source_ids: Sequence[str] = (),
    excluded_source_ids: Sequence[str] = (),
    diagnostics: Sequence[str] = (),
) -> MetricResult:
    """Calculate ``qualifying_outcomes * (outcome_value_usd - incentive_cost_usd) - spend_usd``."""
    _validate_finite(spend_usd, "spend_usd")
    if outcome_value_usd is not None:
        _validate_finite(outcome_value_usd, "outcome_value_usd")
    if incentive_cost_usd is not None:
        _validate_finite(incentive_cost_usd, "incentive_cost_usd")
    _validate_status(outcome_status)

    effective_incentive = Decimal("0") if incentive_cost_usd is None else incentive_cost_usd
    extra_diagnostics = list(diagnostics)
    inputs: dict[str, str | int | None] = {
        "spend_usd": str(spend_usd),
        "qualifying_outcomes": qualifying_outcomes,
        "outcome_status": outcome_status,
        "outcome_value_usd": None if outcome_value_usd is None else str(outcome_value_usd),
        "incentive_cost_usd": None if incentive_cost_usd is None else str(incentive_cost_usd),
        "effective_incentive_cost_usd": str(effective_incentive),
    }
    formula = "qualifying_outcomes * (outcome_value_usd - incentive_cost_usd) - spend_usd"

    if spend_usd < 0:
        extra_diagnostics.append("negative_spend")
        status: MetricStatus = "unavailable"
        exact = None
        rounded = None
    elif outcome_value_usd is None:
        extra_diagnostics.append("missing_outcome_value_usd")
        status = "unavailable"
        exact = None
        rounded = None
    elif outcome_value_usd < 0:
        extra_diagnostics.append("negative_outcome_value_usd")
        status = "unavailable"
        exact = None
        rounded = None
    elif effective_incentive < 0:
        extra_diagnostics.append("negative_incentive_cost_usd")
        status = "unavailable"
        exact = None
        rounded = None
    elif outcome_status == "pending":
        status = "pending"
        exact = None
        rounded = None
    elif outcome_status == "unavailable" or qualifying_outcomes is None:
        status = "unavailable"
        exact = None
        rounded = None
    elif qualifying_outcomes < 0:
        extra_diagnostics.append("negative_qualifying_outcomes")
        status = "unavailable"
        exact = None
        rounded = None
    else:
        net_unit_value = outcome_value_usd - effective_incentive
        exact = Decimal(qualifying_outcomes) * net_unit_value - spend_usd
        rounded = round_metric(exact, DEFAULT_DECIMAL_PLACES)
        status = outcome_status

    record = CalculationRecord.create(
        formula=formula,
        inputs=inputs,
        exact_result=exact,
        rounded_result=rounded,
        rounding_mode=ROUNDING_MODE,
        decimal_places=DEFAULT_DECIMAL_PLACES,
        source_ids=source_ids,
        source_references=source_references,
        as_of_raw=as_of_raw,
        superseded_source_ids=superseded_source_ids,
        excluded_source_ids=excluded_source_ids,
        diagnostics=extra_diagnostics,
    )
    return MetricResult(
        name="net_value",
        value=rounded,
        exact_value=exact,
        unit="USD",
        status=status,
        calculation=record,
    )


def calculate_rate(
    *,
    name: str,
    numerator: int | None,
    denominator: int | None,
    status_hint: MetricStatus = "confirmed",
    allow_numerator_gt_denominator: bool = False,
    source_ids: Sequence[str] = (),
    source_references: Sequence[EvidenceReference] = (),
    as_of_raw: str | None = None,
    superseded_source_ids: Sequence[str] = (),
    excluded_source_ids: Sequence[str] = (),
    diagnostics: Sequence[str] = (),
) -> MetricResult:
    """Calculate a percentage rate ``(numerator / denominator) * 100``."""
    _validate_status(status_hint)
    extra_diagnostics = list(diagnostics)
    inputs: dict[str, str | int | None] = {
        "numerator": numerator,
        "denominator": denominator,
        "status_hint": status_hint,
    }
    formula = "(numerator / denominator) * 100"

    if denominator is not None and denominator < 0:
        extra_diagnostics.append("negative_denominator")
        status: MetricStatus = "unavailable"
        exact = None
        rounded = None
    elif status_hint == "pending":
        status = "pending"
        exact = None
        rounded = None
    elif status_hint == "unavailable":
        status = "unavailable"
        exact = None
        rounded = None
    elif numerator is None:
        extra_diagnostics.append("missing_numerator")
        status = "unavailable"
        exact = None
        rounded = None
    elif denominator is None or denominator <= 0:
        extra_diagnostics.append("zero_or_missing_denominator")
        status = "unavailable"
        exact = None
        rounded = None
    elif numerator < 0:
        extra_diagnostics.append("negative_numerator")
        status = "unavailable"
        exact = None
        rounded = None
    elif not allow_numerator_gt_denominator and numerator > denominator:
        extra_diagnostics.append("numerator_exceeds_denominator")
        status = "unavailable"
        exact = None
        rounded = None
    else:
        exact = (Decimal(numerator) * Decimal("100")) / Decimal(denominator)
        rounded = round_metric(exact, DEFAULT_DECIMAL_PLACES)
        status = status_hint

    record = CalculationRecord.create(
        formula=formula,
        inputs=inputs,
        exact_result=exact,
        rounded_result=rounded,
        rounding_mode=ROUNDING_MODE,
        decimal_places=DEFAULT_DECIMAL_PLACES,
        source_ids=source_ids,
        source_references=source_references,
        as_of_raw=as_of_raw,
        superseded_source_ids=superseded_source_ids,
        excluded_source_ids=excluded_source_ids,
        diagnostics=extra_diagnostics,
    )
    return MetricResult(
        name=name,
        value=rounded,
        exact_value=exact,
        unit="percent",
        status=status,
        calculation=record,
    )


def evaluate_secondary_limit(
    *,
    exact_rate_pct: Decimal | None,
    status: MetricStatus,
    operator: SecondaryOperator,
    limit_pct: Decimal,
) -> tuple[bool | None, Decimal | None]:
    """Check a secondary rate against its limit using exact unrounded ``Decimal`` math."""
    _validate_status(status)
    _validate_finite(limit_pct, "limit_pct")
    if operator not in SUPPORTED_SECONDARY_OPERATORS:
        raise MetricCalculationError(f"unsupported secondary operator {operator!r}")
    if status != "confirmed" or exact_rate_pct is None:
        return None, None
    _validate_finite(exact_rate_pct, "exact_rate_pct")
    if operator == "<=":
        return (exact_rate_pct <= limit_pct), (limit_pct - exact_rate_pct)
    return (exact_rate_pct >= limit_pct), (exact_rate_pct - limit_pct)


def calculate_outcomes_per_spend(
    *,
    qualifying_outcomes: int | None,
    spend_usd: Decimal,
    outcome_status: MetricStatus,
    per_usd: Decimal = Decimal("100"),
    source_ids: Sequence[str] = (),
    source_references: Sequence[EvidenceReference] = (),
    as_of_raw: str | None = None,
    diagnostics: Sequence[str] = (),
) -> MetricResult:
    """Calculate qualifying outcomes per ``per_usd`` of observed ad spend."""
    _validate_finite(spend_usd, "spend_usd")
    _validate_finite(per_usd, "per_usd")
    _validate_status(outcome_status)
    extra_diagnostics = list(diagnostics)
    inputs: dict[str, str | int | None] = {
        "qualifying_outcomes": qualifying_outcomes,
        "spend_usd": str(spend_usd),
        "per_usd": str(per_usd),
        "outcome_status": outcome_status,
    }
    formula = "(qualifying_outcomes / spend_usd) * per_usd"

    if per_usd <= 0:
        raise MetricCalculationError(f"per_usd must be positive, got {per_usd!r}")
    if spend_usd <= 0:
        extra_diagnostics.append("zero_or_negative_spend")
        status: MetricStatus = "unavailable"
        exact = None
        rounded = None
    elif outcome_status == "pending":
        status = "pending"
        exact = None
        rounded = None
    elif outcome_status == "unavailable" or qualifying_outcomes is None:
        status = "unavailable"
        exact = None
        rounded = None
    elif qualifying_outcomes < 0:
        extra_diagnostics.append("negative_qualifying_outcomes")
        status = "unavailable"
        exact = None
        rounded = None
    else:
        exact = (Decimal(qualifying_outcomes) * per_usd) / spend_usd
        rounded = round_metric(exact, DEFAULT_DECIMAL_PLACES)
        status = outcome_status

    record = CalculationRecord.create(
        formula=formula,
        inputs=inputs,
        exact_result=exact,
        rounded_result=rounded,
        rounding_mode=ROUNDING_MODE,
        decimal_places=DEFAULT_DECIMAL_PLACES,
        source_ids=source_ids,
        source_references=source_references,
        as_of_raw=as_of_raw,
        diagnostics=extra_diagnostics,
    )
    return MetricResult(
        name=f"outcomes_per_{per_usd}_usd",
        value=rounded,
        exact_value=exact,
        unit="ratio",
        status=status,
        calculation=record,
    )


def calculate_net_value_per_dollar(
    *,
    net_value_result: MetricResult,
    spend_usd: Decimal,
    source_ids: Sequence[str] = (),
    source_references: Sequence[EvidenceReference] = (),
    as_of_raw: str | None = None,
) -> MetricResult:
    """Calculate net contribution per dollar of observed ad spend."""
    _validate_finite(spend_usd, "spend_usd")
    extra_diagnostics = list(net_value_result.calculation.diagnostics)
    inputs: dict[str, str | int | None] = {
        "net_value_usd": None if net_value_result.exact_value is None else str(net_value_result.exact_value),
        "spend_usd": str(spend_usd),
        "net_value_status": net_value_result.status,
    }
    formula = "net_value_usd / spend_usd"

    if spend_usd <= 0:
        extra_diagnostics.append("zero_or_negative_spend")
        status: MetricStatus = "unavailable"
        exact = None
        rounded = None
    elif net_value_result.status in {"pending", "unavailable"} or net_value_result.exact_value is None:
        status = net_value_result.status
        exact = None
        rounded = None
    else:
        exact = net_value_result.exact_value / spend_usd
        rounded = round_metric(exact, DEFAULT_DECIMAL_PLACES)
        status = net_value_result.status

    record = CalculationRecord.create(
        formula=formula,
        inputs=inputs,
        exact_result=exact,
        rounded_result=rounded,
        rounding_mode=ROUNDING_MODE,
        decimal_places=DEFAULT_DECIMAL_PLACES,
        source_ids=(*net_value_result.calculation.source_ids, *source_ids),
        source_references=(*net_value_result.calculation.source_references, *source_references),
        as_of_raw=as_of_raw or net_value_result.calculation.as_of_raw,
        diagnostics=extra_diagnostics,
    )
    return MetricResult(
        name="net_value_per_dollar",
        value=rounded,
        exact_value=exact,
        unit="ratio",
        status=status,
        calculation=record,
    )


def calculate_projected_outcomes(
    *,
    proposed_spend_usd: Decimal,
    historical_spend_usd: Decimal,
    historical_outcomes: int | None,
    historical_status: MetricStatus = "confirmed",
    round_down: bool = True,
    source_ids: Sequence[str] = (),
    source_references: Sequence[EvidenceReference] = (),
    as_of_raw: str | None = None,
    diagnostics: Sequence[str] = (),
) -> MetricResult:
    """Project whole qualifying outcomes for a proposed spend block.

    Returns ``status="projected"`` when historical inputs are confirmed and
    valid, or ``pending`` / ``unavailable`` when inputs cannot support a
    projection.
    """
    _validate_finite(proposed_spend_usd, "proposed_spend_usd")
    _validate_finite(historical_spend_usd, "historical_spend_usd")
    _validate_status(historical_status)
    extra_diagnostics = list(diagnostics)
    inputs: dict[str, str | int | None] = {
        "proposed_spend_usd": str(proposed_spend_usd),
        "historical_spend_usd": str(historical_spend_usd),
        "historical_outcomes": historical_outcomes,
        "historical_status": historical_status,
        "round_down": int(round_down),
    }
    formula = (
        "floor((proposed_spend_usd / historical_spend_usd) * historical_outcomes)"
        if round_down
        else "(proposed_spend_usd / historical_spend_usd) * historical_outcomes"
    )

    if proposed_spend_usd < 0:
        extra_diagnostics.append("negative_proposed_spend")
        status: MetricStatus = "unavailable"
        exact = None
        rounded = None
    elif historical_spend_usd <= 0:
        extra_diagnostics.append("zero_or_negative_historical_spend")
        status = "unavailable"
        exact = None
        rounded = None
    elif historical_status == "pending":
        status = "pending"
        exact = None
        rounded = None
    elif historical_status != "confirmed" or historical_outcomes is None:
        extra_diagnostics.append("unconfirmed_historical_outcomes_for_projection")
        status = "unavailable"
        exact = None
        rounded = None
    elif historical_outcomes < 0:
        extra_diagnostics.append("negative_qualifying_outcomes")
        status = "unavailable"
        exact = None
        rounded = None
    else:
        exact = (proposed_spend_usd * Decimal(historical_outcomes)) / historical_spend_usd
        if round_down:
            rounded = exact.quantize(Decimal("1"), rounding=ROUND_FLOOR)
        else:
            rounded = round_metric(exact, 0)
        status = "projected"

    record = CalculationRecord.create(
        formula=formula,
        inputs=inputs,
        exact_result=exact,
        rounded_result=rounded,
        rounding_mode=ROUND_FLOOR if round_down else ROUNDING_MODE,
        decimal_places=0,
        source_ids=source_ids,
        source_references=source_references,
        as_of_raw=as_of_raw,
        diagnostics=extra_diagnostics,
    )
    return MetricResult(
        name="projected_outcomes",
        value=rounded,
        exact_value=exact,
        unit="count",
        status=status,
        calculation=record,
    )


def calculate_projected_net_value(
    *,
    proposed_spend_usd: Decimal,
    historical_spend_usd: Decimal,
    historical_outcomes: int | None,
    outcome_value_usd: Decimal | None,
    incentive_cost_usd: Decimal | None = None,
    historical_status: MetricStatus = "confirmed",
    round_down_outcomes: bool = True,
    source_ids: Sequence[str] = (),
    source_references: Sequence[EvidenceReference] = (),
    as_of_raw: str | None = None,
    diagnostics: Sequence[str] = (),
) -> MetricResult:
    """Project net value for a proposed reservation block using projected outcomes."""
    projected = calculate_projected_outcomes(
        proposed_spend_usd=proposed_spend_usd,
        historical_spend_usd=historical_spend_usd,
        historical_outcomes=historical_outcomes,
        historical_status=historical_status,
        round_down=round_down_outcomes,
        source_ids=source_ids,
        source_references=source_references,
        as_of_raw=as_of_raw,
        diagnostics=diagnostics,
    )
    projected_count = None if projected.value is None else int(projected.value)
    return calculate_net_value(
        spend_usd=proposed_spend_usd,
        qualifying_outcomes=projected_count,
        outcome_status=projected.status,
        outcome_value_usd=outcome_value_usd,
        incentive_cost_usd=incentive_cost_usd,
        source_ids=projected.calculation.source_ids,
        source_references=projected.calculation.source_references,
        as_of_raw=as_of_raw,
        diagnostics=projected.calculation.diagnostics,
    )


def calculate_video_segment_cta_rate(
    segment: VideoSegmentMetric,
    *,
    as_of: date | None = None,
    source_references: Sequence[EvidenceReference] = (),
) -> VideoSegmentRateResult:
    """Calculate CTA clicks per 100 playbacks at segment start for one segment."""
    if as_of is not None and segment.reported_on > as_of:
        raise MetricProvenanceError(
            f"segment_report_id={segment.segment_report_id!r}: reported_on={segment.reported_on_raw!r} "
            f"exceeds as_of={as_of.isoformat()!r}"
        )
    rate_result = calculate_rate(
        name="cta_clicks_per_100_playbacks",
        numerator=segment.cta_clicks,
        denominator=segment.playbacks_at_start,
        status_hint="confirmed",
        allow_numerator_gt_denominator=True,
        source_ids=(segment.segment_report_id, segment.delivery_id),
        source_references=source_references,
        as_of_raw=None if as_of is None else as_of.isoformat(),
    )
    return VideoSegmentRateResult(
        segment_report_id=segment.segment_report_id,
        delivery_id=segment.delivery_id,
        segment_start_ms=segment.segment_start_ms,
        segment_end_ms=segment.segment_end_ms,
        playbacks_at_start=segment.playbacks_at_start,
        playbacks_at_end=segment.playbacks_at_end,
        cta_clicks=segment.cta_clicks,
        cta_rate_per_100_playbacks=rate_result.value,
        exact_cta_rate_per_100_playbacks=rate_result.exact_value,
        status=rate_result.status,
        calculation=rate_result.calculation,
    )


# ---------------------------------------------------------------------------
# Snapshot selection and graph-driven metric calculation
# ---------------------------------------------------------------------------


def _select_latest_outcome_snapshot(
    reports: Sequence[OutcomeReport],
    *,
    delivery_id: str,
    provenance: Literal["client", "peer"],
    event: str,
    stage: str,
    as_of: date,
    exclude_operational_dashboard_exports: bool,
) -> tuple[OutcomeReport | None, tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Select the authoritative cutoff-safe snapshot for one delivery/event/stage."""
    matching: list[OutcomeReport] = []
    excluded_future: list[str] = []
    excluded_operational: list[str] = []

    for report in reports:
        if report.delivery_id != delivery_id:
            raise MetricProvenanceError(
                f"outcome report {report.report_id!r} belongs to delivery_id={report.delivery_id!r}, "
                f"cannot attach to delivery_id={delivery_id!r}"
            )
        if report.provenance != provenance:
            raise MetricProvenanceError(
                f"outcome report {report.report_id!r} has provenance={report.provenance!r}, "
                f"expected {provenance!r}"
            )
        if report.event != event or report.stage != stage:
            continue
        if report.reported_on > as_of:
            excluded_future.append(report.report_id)
            continue
        matching.append(report)

    diagnostics: list[str] = []
    if excluded_future:
        diagnostics.append("excluded_future_outcome_snapshots")

    authoritative: list[OutcomeReport] = []
    for report in matching:
        if (
            stage == "outcome"
            and exclude_operational_dashboard_exports
            and _is_operational_dashboard_export(report.measurement_definition)
        ):
            excluded_operational.append(report.report_id)
            continue
        authoritative.append(report)

    if excluded_operational:
        diagnostics.append("excluded_operational_dashboard_export")

    # Detect conflicting authoritative snapshots published on the exact same date.
    seen_by_date: dict[date, tuple[object, ...]] = {}
    for report in authoritative:
        payload = (report.stage, report.count, report.settles_on_raw, report.measurement_definition)
        previous = seen_by_date.get(report.reported_on)
        if previous is not None and previous != payload:
            raise MetricConflictError(
                f"conflicting outcome snapshots at delivery_id={delivery_id!r}, "
                f"event={event!r}, reported_on={report.reported_on_raw!r}"
            )
        seen_by_date[report.reported_on] = payload

    if not authoritative:
        if excluded_operational:
            diagnostics.append("operational_dashboard_only")
        return None, (), tuple(sorted(excluded_future + excluded_operational)), tuple(diagnostics)

    latest = max(authoritative, key=lambda item: (item.reported_on, item.report_id))
    superseded = tuple(
        sorted(item.report_id for item in authoritative if item.report_id != latest.report_id)
    )
    excluded = tuple(sorted(excluded_future + excluded_operational))
    return latest, superseded, excluded, tuple(diagnostics)


def _select_latest_secondary_snapshot(
    reports: Sequence[SecondaryReport],
    *,
    delivery_id: str,
    provenance: Literal["client", "peer"],
    metric: str,
    as_of: date,
) -> tuple[SecondaryReport | None, tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Select the authoritative cutoff-safe secondary snapshot for one delivery/metric."""
    matching: list[SecondaryReport] = []
    excluded_future: list[str] = []

    for report in reports:
        if report.delivery_id != delivery_id:
            raise MetricProvenanceError(
                f"secondary report {report.report_id!r} belongs to delivery_id={report.delivery_id!r}, "
                f"cannot attach to delivery_id={delivery_id!r}"
            )
        if report.provenance != provenance:
            raise MetricProvenanceError(
                f"secondary report {report.report_id!r} has provenance={report.provenance!r}, "
                f"expected {provenance!r}"
            )
        if report.metric != metric:
            continue
        if report.reported_on > as_of:
            excluded_future.append(report.report_id)
            continue
        matching.append(report)

    seen_by_date: dict[date, tuple[object, ...]] = {}
    for report in matching:
        payload = (report.numerator, report.denominator, report.window_days, report.settles_on_raw)
        previous = seen_by_date.get(report.reported_on)
        if previous is not None and previous != payload:
            raise MetricConflictError(
                f"conflicting secondary snapshots at delivery_id={delivery_id!r}, "
                f"metric={metric!r}, reported_on={report.reported_on_raw!r}"
            )
        seen_by_date[report.reported_on] = payload

    diagnostics: list[str] = []
    if excluded_future:
        diagnostics.append("excluded_future_secondary_snapshots")

    if not matching:
        return None, (), tuple(sorted(excluded_future)), tuple(diagnostics)

    latest = max(matching, key=lambda item: (item.reported_on, item.report_id))
    superseded = tuple(sorted(item.report_id for item in matching if item.report_id != latest.report_id))
    return latest, superseded, tuple(sorted(excluded_future)), tuple(diagnostics)


def _classify_outcome_report(
    report: OutcomeReport, *, as_of: date
) -> tuple[int | None, MetricStatus, tuple[str, ...]]:
    """Classify one selected outcome/funnel snapshot without coercing null to zero."""
    diagnostics: list[str] = []
    if report.count is not None and report.settles_on is not None:
        raise MetricConflictError(
            f"outcome report {report.report_id!r} has both count={report.count!r} "
            f"and pending settles_on={report.settles_on_raw!r}"
        )
    if report.count is None:
        if report.settles_on is not None:
            if report.settles_on <= as_of:
                diagnostics.append("settlement_overdue")
            return None, "pending", tuple(diagnostics)
        diagnostics.append("null_outcome_without_settlement_date")
        return None, "unavailable", tuple(diagnostics)
    if report.count < 0:
        diagnostics.append("negative_qualifying_outcomes")
        return None, "unavailable", tuple(diagnostics)
    if _is_partial_window(report.measurement_definition):
        diagnostics.append("partial_measurement_window")
        return report.count, "partial_window", tuple(diagnostics)
    return report.count, "confirmed", tuple(diagnostics)


def _index_references(
    references: Sequence[EvidenceReference] | None,
) -> Mapping[tuple[str, str, str], EvidenceReference] | None:
    if references is None:
        return None
    index: dict[tuple[str, str, str], EvidenceReference] = {}
    for reference in references:
        index[(reference.source_type, reference.source_id, reference.provenance)] = reference
    return index


def _lookup_ref(
    index: Mapping[tuple[str, str, str], EvidenceReference] | None,
    source_type: str,
    source_id: str,
    provenance: str,
) -> tuple[EvidenceReference, ...]:
    if index is None:
        return ()
    reference = index.get((source_type, source_id, provenance))
    if reference is None:
        raise MetricProvenanceError(
            f"missing evidence reference for source_type={source_type!r}, "
            f"source_id={source_id!r}, provenance={provenance!r}"
        )
    return (reference,)


def calculate_delivery_metrics(
    delivery_evidence: DeliveryEvidence,
    request: MarketingRequest,
    scope: CaseScope,
    *,
    references: Sequence[EvidenceReference] | None = None,
    value_override: MetricValueOverride | None = None,
    exclude_operational_dashboard_exports: bool = True,
) -> DeliveryMetrics:
    """Calculate cutoff-safe primary, secondary, funnel, and video metrics for one delivery."""
    if request.objective not in SUPPORTED_OBJECTIVES:
        raise MetricCalculationError(f"unsupported objective {request.objective!r}")
    if request.secondary_operator not in SUPPORTED_SECONDARY_OPERATORS:
        raise MetricCalculationError(f"unsupported secondary_operator {request.secondary_operator!r}")

    delivery = delivery_evidence.delivery
    ad = delivery_evidence.ad
    provenance = delivery.provenance
    expected_ad_source = "peer" if provenance == "peer" else "campaign"

    if delivery.scope_id != scope.scope_id:
        raise MetricProvenanceError(
            f"delivery_id={delivery.delivery_id!r} belongs to scope_id={delivery.scope_id!r}, "
            f"not scope_id={scope.scope_id!r}"
        )
    if scope.provenance != provenance:
        raise MetricProvenanceError(
            f"delivery_id={delivery.delivery_id!r} provenance={provenance!r} "
            f"conflicts with scope_id={scope.scope_id!r} provenance={scope.provenance!r}"
        )
    if ad.ad_id != delivery.ad_id:
        raise MetricProvenanceError(
            f"delivery_id={delivery.delivery_id!r} ad_id={delivery.ad_id!r} "
            f"conflicts with attached ad_id={ad.ad_id!r}"
        )
    if ad.ad_source != expected_ad_source:
        raise MetricProvenanceError(
            f"delivery_id={delivery.delivery_id!r} provenance={provenance!r} "
            f"conflicts with ad_source={ad.ad_source!r}"
        )
    if delivery.delivery_date > request.as_of:
        raise MetricProvenanceError(
            f"delivery_id={delivery.delivery_id!r} delivery_date={delivery.delivery_date_raw!r} "
            f"exceeds as_of={request.as_of.isoformat()!r}"
        )

    ref_index = _index_references(references)
    as_of = request.as_of
    as_of_raw = as_of.isoformat()
    delivery_refs = _lookup_ref(ref_index, "delivery", delivery.delivery_id, provenance)
    request_refs = _lookup_ref(ref_index, "marketing_request", request.case_id, "request")

    # Validate all attached reports even if they are for other events/metrics.
    native_outcome_events = tuple(
        sorted(
            {
                report.event
                for report in delivery_evidence.outcome_reports
                if report.stage == "outcome" and report.reported_on <= as_of
            }
        )
    )

    # 1. Resolve authoritative outcome-stage snapshot for request.success_event
    outcome_report, outcome_superseded, outcome_excluded, outcome_sel_diags = _select_latest_outcome_snapshot(
        delivery_evidence.outcome_reports,
        delivery_id=delivery.delivery_id,
        provenance=provenance,
        event=request.success_event,
        stage="outcome",
        as_of=as_of,
        exclude_operational_dashboard_exports=exclude_operational_dashboard_exports,
    )

    delivery_diagnostics: list[str] = list(outcome_sel_diags)
    primary_source_ids: list[str] = [delivery.delivery_id]
    primary_source_refs: list[EvidenceReference] = [*delivery_refs]

    if outcome_report is None:
        qualifying_outcomes: int | None = None
        outcome_status: MetricStatus = "unavailable"
        outcome_report_id: str | None = None
        outcome_settles_on: date | None = None
        outcome_settles_on_raw: str | None = None
        if provenance == "peer" and native_outcome_events:
            delivery_diagnostics.append("peer_event_mismatch")
        elif any(r.stage == "funnel" and r.reported_on <= as_of for r in delivery_evidence.outcome_reports):
            delivery_diagnostics.append("funnel_only_no_outcome_report")
        else:
            delivery_diagnostics.append("missing_outcome_report")
    else:
        qualifying_outcomes, outcome_status, class_diags = _classify_outcome_report(
            outcome_report, as_of=as_of
        )
        delivery_diagnostics.extend(class_diags)
        outcome_report_id = outcome_report.report_id
        outcome_settles_on = outcome_report.settles_on
        outcome_settles_on_raw = outcome_report.settles_on_raw
        primary_source_ids.append(outcome_report.report_id)
        primary_source_refs.extend(
            _lookup_ref(ref_index, "outcome_report", outcome_report.report_id, provenance)
        )

    # 2. Compute primary metric according to request.objective
    if request.objective == "cost_per_outcome":
        primary = calculate_cost_per_outcome(
            spend_usd=delivery.spend_usd,
            qualifying_outcomes=qualifying_outcomes,
            outcome_status=outcome_status,
            source_ids=primary_source_ids,
            source_references=primary_source_refs,
            as_of_raw=as_of_raw,
            superseded_source_ids=outcome_superseded,
            excluded_source_ids=outcome_excluded,
            diagnostics=delivery_diagnostics,
        )
    elif request.objective == "max_confirmed_outcomes":
        primary = calculate_outcome_count(
            qualifying_outcomes=qualifying_outcomes,
            outcome_status=outcome_status,
            name="max_confirmed_outcomes",
            source_ids=primary_source_ids,
            source_references=primary_source_refs,
            as_of_raw=as_of_raw,
            superseded_source_ids=outcome_superseded,
            excluded_source_ids=outcome_excluded,
            diagnostics=delivery_diagnostics,
        )
    else:  # net_value
        effective_outcome_value = (
            value_override.outcome_value_usd
            if value_override is not None and value_override.outcome_value_usd is not None
            else request.outcome_value_usd
        )
        effective_incentive_cost = (
            value_override.incentive_cost_usd
            if value_override is not None and value_override.incentive_cost_usd is not None
            else request.incentive_cost_usd
        )
        nv_source_ids = [*primary_source_ids, request.case_id]
        nv_source_refs = [*primary_source_refs, *request_refs]
        if value_override is not None:
            nv_source_ids.extend(value_override.source_ids)
            nv_source_refs.extend(value_override.source_references)
        primary = calculate_net_value(
            spend_usd=delivery.spend_usd,
            qualifying_outcomes=qualifying_outcomes,
            outcome_status=outcome_status,
            outcome_value_usd=effective_outcome_value,
            incentive_cost_usd=effective_incentive_cost,
            source_ids=nv_source_ids,
            source_references=nv_source_refs,
            as_of_raw=as_of_raw,
            superseded_source_ids=outcome_superseded,
            excluded_source_ids=outcome_excluded,
            diagnostics=delivery_diagnostics,
        )

    # 3. Compute auxiliary ratio metrics (never mutating primary)
    outcomes_per_100 = calculate_outcomes_per_spend(
        qualifying_outcomes=qualifying_outcomes,
        spend_usd=delivery.spend_usd,
        outcome_status=outcome_status,
        per_usd=Decimal("100"),
        source_ids=primary_source_ids,
        source_references=primary_source_refs,
        as_of_raw=as_of_raw,
    )
    net_value_per_dollar = (
        calculate_net_value_per_dollar(
            net_value_result=primary,
            spend_usd=delivery.spend_usd,
            as_of_raw=as_of_raw,
        )
        if request.objective == "net_value"
        else None
    )

    # 4. Resolve and calculate secondary metric
    secondary_report, sec_superseded, sec_excluded, sec_sel_diags = _select_latest_secondary_snapshot(
        delivery_evidence.secondary_reports,
        delivery_id=delivery.delivery_id,
        provenance=provenance,
        metric=request.secondary_metric,
        as_of=as_of,
    )
    sec_diagnostics: list[str] = list(sec_sel_diags)
    sec_source_ids: list[str] = [request.case_id]
    sec_source_refs: list[EvidenceReference] = [*request_refs]

    if secondary_report is None:
        other_metrics = sorted(
            {
                report.metric
                for report in delivery_evidence.secondary_reports
                if report.reported_on <= as_of and report.metric != request.secondary_metric
            }
        )
        sec_diagnostics.append(
            "secondary_metric_mismatch_only_other_metrics" if other_metrics else "missing_secondary_report"
        )
        sec_calc = CalculationRecord.create(
            formula="(numerator / denominator) * 100",
            inputs={
                "numerator": None,
                "denominator": None,
                "window_days": None,
                "operator": request.secondary_operator,
                "limit_pct": str(request.secondary_limit_pct),
                "status_hint": "unavailable",
            },
            exact_result=None,
            rounded_result=None,
            rounding_mode=ROUNDING_MODE,
            decimal_places=DEFAULT_DECIMAL_PLACES,
            source_ids=sec_source_ids,
            source_references=sec_source_refs,
            as_of_raw=as_of_raw,
            superseded_source_ids=sec_superseded,
            excluded_source_ids=sec_excluded,
            diagnostics=sec_diagnostics,
        )
        secondary = SecondaryMetricResult(
            name=request.secondary_metric,
            value=None,
            exact_value=None,
            unit="percent",
            status="unavailable",
            operator=request.secondary_operator,
            limit_pct=request.secondary_limit_pct,
            meets_limit=None,
            headroom_pct=None,
            numerator=None,
            denominator=None,
            window_days=None,
            settles_on=None,
            settles_on_raw=None,
            calculation=sec_calc,
        )
    else:
        sec_source_ids.insert(0, secondary_report.report_id)
        sec_source_refs.extend(
            _lookup_ref(ref_index, "secondary_report", secondary_report.report_id, provenance)
        )
        if secondary_report.numerator is not None and secondary_report.settles_on is not None:
            raise MetricConflictError(
                f"secondary report {secondary_report.report_id!r} has both "
                f"numerator={secondary_report.numerator!r} and settles_on={secondary_report.settles_on_raw!r}"
            )
        if secondary_report.numerator is None:
            if secondary_report.settles_on is not None:
                sec_status_hint: MetricStatus = "pending"
                if secondary_report.settles_on <= as_of:
                    sec_diagnostics.append("settlement_overdue")
            else:
                sec_status_hint = "unavailable"
                sec_diagnostics.append("null_secondary_without_settlement_date")
        else:
            sec_status_hint = "confirmed"

        sec_rate = calculate_rate(
            name=request.secondary_metric,
            numerator=secondary_report.numerator,
            denominator=secondary_report.denominator,
            status_hint=sec_status_hint,
            allow_numerator_gt_denominator=False,
            source_ids=sec_source_ids,
            source_references=sec_source_refs,
            as_of_raw=as_of_raw,
            superseded_source_ids=sec_superseded,
            excluded_source_ids=sec_excluded,
            diagnostics=sec_diagnostics,
        )
        meets_limit, headroom_pct = evaluate_secondary_limit(
            exact_rate_pct=sec_rate.exact_value,
            status=sec_rate.status,
            operator=request.secondary_operator,
            limit_pct=request.secondary_limit_pct,
        )
        sec_calc = CalculationRecord.create(
            formula=sec_rate.calculation.formula,
            inputs={
                **sec_rate.calculation.inputs,
                "window_days": secondary_report.window_days,
                "operator": request.secondary_operator,
                "limit_pct": str(request.secondary_limit_pct),
            },
            exact_result=sec_rate.calculation.exact_result,
            rounded_result=sec_rate.calculation.rounded_result,
            rounding_mode=sec_rate.calculation.rounding_mode,
            decimal_places=sec_rate.calculation.decimal_places,
            source_ids=sec_rate.calculation.source_ids,
            source_references=sec_rate.calculation.source_references,
            as_of_raw=sec_rate.calculation.as_of_raw,
            superseded_source_ids=sec_rate.calculation.superseded_source_ids,
            excluded_source_ids=sec_rate.calculation.excluded_source_ids,
            diagnostics=sec_rate.calculation.diagnostics,
        )
        secondary = SecondaryMetricResult(
            name=request.secondary_metric,
            value=sec_rate.value,
            exact_value=sec_rate.exact_value,
            unit="percent",
            status=sec_rate.status,
            operator=request.secondary_operator,
            limit_pct=request.secondary_limit_pct,
            meets_limit=meets_limit,
            headroom_pct=headroom_pct,
            numerator=secondary_report.numerator,
            denominator=secondary_report.denominator,
            window_days=secondary_report.window_days,
            settles_on=secondary_report.settles_on,
            settles_on_raw=secondary_report.settles_on_raw,
            calculation=sec_calc,
        )

    # 5. Separately resolve funnel-stage snapshots (never promoted to qualifying outcomes)
    funnel_events = sorted(
        {report.event for report in delivery_evidence.outcome_reports if report.stage == "funnel"}
    )
    funnel_results: list[FunnelMetricResult] = []
    for funnel_event in funnel_events:
        funnel_report, f_superseded, f_excluded, f_diags = _select_latest_outcome_snapshot(
            delivery_evidence.outcome_reports,
            delivery_id=delivery.delivery_id,
            provenance=provenance,
            event=funnel_event,
            stage="funnel",
            as_of=as_of,
            exclude_operational_dashboard_exports=False,
        )
        if funnel_report is None:
            delivery_diagnostics.extend(f_diags)
            continue
        f_count, f_status, f_class_diags = _classify_outcome_report(funnel_report, as_of=as_of)
        f_refs = _lookup_ref(ref_index, "outcome_report", funnel_report.report_id, provenance)
        f_calc = CalculationRecord.create(
            formula="funnel_event_count",
            inputs={
                "event": funnel_report.event,
                "stage": funnel_report.stage,
                "count": funnel_report.count,
            },
            exact_result=None if f_count is None else Decimal(f_count),
            rounded_result=None if f_count is None else Decimal(f_count),
            rounding_mode="EXACT",
            decimal_places=0,
            source_ids=(funnel_report.report_id, delivery.delivery_id),
            source_references=(*f_refs, *delivery_refs),
            as_of_raw=as_of_raw,
            superseded_source_ids=f_superseded,
            excluded_source_ids=f_excluded,
            diagnostics=(*f_diags, *f_class_diags),
        )
        funnel_results.append(
            FunnelMetricResult(
                event=funnel_report.event,
                stage=funnel_report.stage,
                count=f_count,
                status=f_status,
                reported_on=funnel_report.reported_on,
                reported_on_raw=funnel_report.reported_on_raw,
                settles_on=funnel_report.settles_on,
                settles_on_raw=funnel_report.settles_on_raw,
                measurement_definition=funnel_report.measurement_definition,
                calculation=f_calc,
            )
        )

    # 6. Video segment CTA rates (cutoff-safe, delivery-scoped)
    segment_rates: list[VideoSegmentRateResult] = []
    for segment in sorted(
        delivery_evidence.video_segments,
        key=lambda item: (item.segment_start_ms, item.segment_end_ms, item.segment_report_id),
    ):
        if segment.delivery_id != delivery.delivery_id:
            raise MetricProvenanceError(
                f"video segment {segment.segment_report_id!r} belongs to "
                f"delivery_id={segment.delivery_id!r}, not delivery_id={delivery.delivery_id!r}"
            )
        if segment.provenance != provenance:
            raise MetricProvenanceError(
                f"video segment {segment.segment_report_id!r} provenance={segment.provenance!r} "
                f"conflicts with delivery provenance={provenance!r}"
            )
        if segment.reported_on > as_of:
            delivery_diagnostics.append("excluded_future_video_segments")
            continue
        seg_refs = _lookup_ref(ref_index, "video_segment_metric", segment.segment_report_id, provenance)
        segment_rates.append(
            calculate_video_segment_cta_rate(
                segment,
                as_of=as_of,
                source_references=(*seg_refs, *delivery_refs),
            )
        )

    combined_diagnostics = _dedupe_str(
        (*delivery_diagnostics, *primary.calculation.diagnostics, *secondary.calculation.diagnostics)
    )
    return DeliveryMetrics(
        delivery_id=delivery.delivery_id,
        scope_id=scope.scope_id,
        ad_variant_id=delivery.ad_id,
        provenance=provenance,
        delivery_date=delivery.delivery_date,
        delivery_date_raw=delivery.delivery_date_raw,
        spend_usd=delivery.spend_usd,
        qualifying_outcomes=qualifying_outcomes,
        qualifying_outcomes_status=outcome_status,
        qualifying_outcomes_report_id=outcome_report_id,
        qualifying_outcomes_settles_on=outcome_settles_on,
        qualifying_outcomes_settles_on_raw=outcome_settles_on_raw,
        primary=primary,
        secondary=secondary,
        outcomes_per_100_usd=outcomes_per_100,
        net_value_per_dollar=net_value_per_dollar,
        funnel_metrics=tuple(funnel_results),
        video_segment_rates=tuple(segment_rates),
        native_outcome_events=native_outcome_events,
        diagnostics=combined_diagnostics,
    )


class MetricsCalculator:
    """Compute immutable, cutoff-safe delivery metrics from an ``EvidenceGraph``."""

    def __init__(self, *, exclude_operational_dashboard_exports: bool = True) -> None:
        self._exclude_operational_dashboard_exports = exclude_operational_dashboard_exports

    def calculate(
        self,
        graph: EvidenceGraph,
        *,
        include_peer: bool = False,
        value_overrides: Mapping[str, MetricValueOverride] | None = None,
    ) -> CaseMetrics:
        """Evaluate client metrics and optional isolated peer metrics for one graph."""
        overrides = value_overrides or {}
        if overrides:
            client_delivery_ids = {
                delivery.delivery.delivery_id
                for scope in graph.client.scopes
                for delivery in scope.deliveries
            }
            peer_delivery_ids = (
                {
                    delivery.delivery.delivery_id
                    for scope in graph.peer.scopes
                    for delivery in scope.deliveries
                }
                if graph.peer is not None
                else set()
            )
            for delivery_id in sorted(overrides):
                if delivery_id in peer_delivery_ids:
                    raise MetricProvenanceError(
                        f"value_overrides cannot target peer delivery_id={delivery_id!r}"
                    )
                if delivery_id not in client_delivery_ids:
                    raise MetricProvenanceError(
                        f"value_overrides references unknown client delivery_id={delivery_id!r}"
                    )
        client_metrics = self._calculate_branch(
            graph.client,
            expected_provenance="client",
            request=graph.request,
            references=graph.references,
            value_overrides=overrides,
        )

        peer_metrics: tuple[DeliveryMetrics, ...] | None = None
        if include_peer and graph.peer is not None:
            peer_metrics = self._calculate_branch(
                graph.peer,
                expected_provenance="peer",
                request=graph.request,
                references=graph.references,
                value_overrides={},  # Client value overrides never bleed into peer metrics.
            )

        return CaseMetrics(
            case_id=graph.request.case_id,
            campaign_id=graph.request.campaign_id,
            as_of=graph.request.as_of,
            as_of_raw=graph.request.as_of.isoformat(),
            objective=graph.request.objective,
            success_event=graph.request.success_event,
            secondary_metric=graph.request.secondary_metric,
            secondary_operator=graph.request.secondary_operator,
            secondary_limit_pct=graph.request.secondary_limit_pct,
            client_metrics=client_metrics,
            peer_metrics=peer_metrics,
        )

    def _calculate_branch(
        self,
        branch: ClientEvidence | PeerEvidence,
        *,
        expected_provenance: Literal["client", "peer"],
        request: MarketingRequest,
        references: Sequence[EvidenceReference],
        value_overrides: Mapping[str, MetricValueOverride],
    ) -> tuple[DeliveryMetrics, ...]:
        results: list[DeliveryMetrics] = []
        seen_delivery_ids: set[str] = set()
        for scope_evidence in branch.scopes:
            scope = scope_evidence.scope
            if scope.provenance != expected_provenance:
                raise MetricProvenanceError(
                    f"scope_id={scope.scope_id!r} has provenance={scope.provenance!r} "
                    f"inside {expected_provenance!r} branch"
                )
            for delivery_evidence in scope_evidence.deliveries:
                delivery_id = delivery_evidence.delivery.delivery_id
                if delivery_id in seen_delivery_ids:
                    raise MetricConflictError(
                        f"duplicate delivery_id={delivery_id!r} in {expected_provenance!r} branch"
                    )
                seen_delivery_ids.add(delivery_id)
                if delivery_evidence.delivery.provenance != expected_provenance:
                    raise MetricProvenanceError(
                        f"delivery_id={delivery_id!r} has provenance={delivery_evidence.delivery.provenance!r} "
                        f"inside {expected_provenance!r} branch"
                    )
                results.append(
                    calculate_delivery_metrics(
                        delivery_evidence,
                        request,
                        scope,
                        references=references,
                        value_override=value_overrides.get(delivery_id),
                        exclude_operational_dashboard_exports=self._exclude_operational_dashboard_exports,
                    )
                )
        return tuple(sorted(results, key=lambda item: (item.scope_id, item.delivery_id)))


def calculate_case_metrics(
    graph: EvidenceGraph,
    *,
    include_peer: bool = False,
    value_overrides: Mapping[str, MetricValueOverride] | None = None,
    exclude_operational_dashboard_exports: bool = True,
) -> CaseMetrics:
    """Convenience entry point for cutoff-safe, provenance-preserving case metrics."""
    return MetricsCalculator(
        exclude_operational_dashboard_exports=exclude_operational_dashboard_exports
    ).calculate(graph, include_peer=include_peer, value_overrides=value_overrides)


@dataclass(frozen=True, slots=True)
class PooledMetricsResult:
    """Combined primary and secondary metrics pooled across compatible deliveries."""

    delivery_ids: tuple[str, ...]
    scope_id: str
    ad_variant_id: str
    provenance: Literal["client", "peer"]
    spend_usd: Decimal
    qualifying_outcomes: int | None
    qualifying_outcomes_status: MetricStatus
    qualifying_outcomes_settles_on: date | None
    qualifying_outcomes_settles_on_raw: str | None
    primary: MetricResult
    secondary: SecondaryMetricResult
    diagnostics: tuple[str, ...]

    def to_trace_dict(self) -> dict[str, object]:
        """Return a deterministic JSON-ready trace dictionary."""
        return _to_primitive(self)


def pool_delivery_metrics(
    delivery_metrics: Sequence[DeliveryMetrics],
    request: MarketingRequest,
    *,
    value_override: MetricValueOverride | None = None,
) -> PooledMetricsResult:
    """Pool metrics across multiple compatible deliveries of one experiment arm.

    Sums raw spend, raw qualifying outcomes, and raw secondary numerators and
    denominators (never averaging ratios).  Rejects duplicate deliveries, mixed
    provenance, mixed scopes, mixed ads, and conflicting value terms.
    """
    if not delivery_metrics:
        raise MetricCalculationError("cannot pool an empty sequence of delivery metrics")

    ordered = tuple(sorted(delivery_metrics, key=lambda item: item.delivery_id))
    delivery_ids = tuple(item.delivery_id for item in ordered)
    if len(delivery_ids) != len(set(delivery_ids)):
        raise MetricConflictError(f"cannot pool duplicate delivery_ids: {delivery_ids!r}")

    provenances = {item.provenance for item in ordered}
    if len(provenances) != 1:
        raise MetricProvenanceError(f"cannot pool mixed client/peer provenances: {sorted(provenances)!r}")
    provenance = ordered[0].provenance

    scopes = {item.scope_id for item in ordered}
    if len(scopes) != 1:
        raise MetricProvenanceError(
            f"cannot pool deliveries across multiple scopes: {sorted(scopes)!r}"
        )
    scope_id = ordered[0].scope_id

    ads = {item.ad_variant_id for item in ordered}
    if len(ads) != 1:
        raise MetricProvenanceError(
            f"cannot pool deliveries across multiple ad variants: {sorted(ads)!r}"
        )
    ad_variant_id = ordered[0].ad_variant_id

    if any(item.secondary.name != request.secondary_metric for item in ordered):
        raise MetricProvenanceError(
            f"cannot pool deliveries with mismatched secondary metric names (expected {request.secondary_metric!r})"
        )

    as_of_raw = request.as_of.isoformat()
    total_spend = sum((item.spend_usd for item in ordered), Decimal("0"))
    primary_source_ids = _dedupe_str(
        [sid for item in ordered for sid in (item.delivery_id, *item.primary.calculation.source_ids)]
    )
    primary_source_refs = _dedupe_refs(
        [ref for item in ordered for ref in item.primary.calculation.source_references]
    )
    diagnostics: list[str] = ["pooled_multi_delivery_arm"] if len(ordered) > 1 else []

    # 1. Pool qualifying outcomes without coercing pending/unavailable to zero
    outcome_statuses = [item.qualifying_outcomes_status for item in ordered]
    pending_outcome_dates = [
        item.qualifying_outcomes_settles_on
        for item in ordered
        if item.qualifying_outcomes_status == "pending" and item.qualifying_outcomes_settles_on is not None
    ]
    if "pending" in outcome_statuses:
        pooled_outcomes: int | None = None
        pooled_outcome_status: MetricStatus = "pending"
        pooled_outcome_settles = max(pending_outcome_dates) if pending_outcome_dates else None
    elif "unavailable" in outcome_statuses or any(item.qualifying_outcomes is None for item in ordered):
        pooled_outcomes = None
        pooled_outcome_status = "unavailable"
        pooled_outcome_settles = None
    elif "partial_window" in outcome_statuses:
        pooled_outcomes = sum(item.qualifying_outcomes for item in ordered if item.qualifying_outcomes is not None)
        pooled_outcome_status = "partial_window"
        pooled_outcome_settles = None
    else:
        pooled_outcomes = sum(item.qualifying_outcomes for item in ordered if item.qualifying_outcomes is not None)
        pooled_outcome_status = "confirmed"
        pooled_outcome_settles = None

    if request.objective == "cost_per_outcome":
        pooled_primary = calculate_cost_per_outcome(
            spend_usd=total_spend,
            qualifying_outcomes=pooled_outcomes,
            outcome_status=pooled_outcome_status,
            source_ids=primary_source_ids,
            source_references=primary_source_refs,
            as_of_raw=as_of_raw,
            diagnostics=diagnostics,
        )
    elif request.objective == "max_confirmed_outcomes":
        pooled_primary = calculate_outcome_count(
            qualifying_outcomes=pooled_outcomes,
            outcome_status=pooled_outcome_status,
            name="max_confirmed_outcomes",
            source_ids=primary_source_ids,
            source_references=primary_source_refs,
            as_of_raw=as_of_raw,
            diagnostics=diagnostics,
        )
    else:  # net_value
        if value_override is not None:
            eff_val = (
                value_override.outcome_value_usd
                if value_override.outcome_value_usd is not None
                else request.outcome_value_usd
            )
            eff_inc = (
                value_override.incentive_cost_usd
                if value_override.incentive_cost_usd is not None
                else request.incentive_cost_usd
            )
            nv_source_ids = _dedupe_str((*primary_source_ids, request.case_id, *value_override.source_ids))
            nv_source_refs = _dedupe_refs((*primary_source_refs, *value_override.source_references))
        else:
            raw_vals = {item.primary.calculation.inputs.get("outcome_value_usd") for item in ordered}
            raw_incs = {item.primary.calculation.inputs.get("incentive_cost_usd") for item in ordered}
            if len(raw_vals) > 1 or len(raw_incs) > 1:
                raise MetricConflictError(
                    f"cannot pool net_value deliveries with conflicting unit value terms: "
                    f"outcome_values={sorted(str(v) for v in raw_vals)!r}"
                )
            only_val = next(iter(raw_vals))
            only_inc = next(iter(raw_incs))
            eff_val = None if only_val is None else Decimal(str(only_val))
            eff_inc = None if only_inc is None else Decimal(str(only_inc))
            nv_source_ids = _dedupe_str((*primary_source_ids, request.case_id))
            nv_source_refs = primary_source_refs
        pooled_primary = calculate_net_value(
            spend_usd=total_spend,
            qualifying_outcomes=pooled_outcomes,
            outcome_status=pooled_outcome_status,
            outcome_value_usd=eff_val,
            incentive_cost_usd=eff_inc,
            source_ids=nv_source_ids,
            source_references=nv_source_refs,
            as_of_raw=as_of_raw,
            diagnostics=diagnostics,
        )

    # 2. Pool secondary metric from raw numerators and denominators (never average rates)
    sec_source_ids = _dedupe_str(
        [sid for item in ordered for sid in item.secondary.calculation.source_ids]
    )
    sec_source_refs = _dedupe_refs(
        [ref for item in ordered for ref in item.secondary.calculation.source_references]
    )
    sec_statuses = [item.secondary.status for item in ordered]
    sec_diags = list(diagnostics)
    pending_sec_dates = [
        item.secondary.settles_on
        for item in ordered
        if item.secondary.status == "pending" and item.secondary.settles_on is not None
    ]
    window_days_set = {
        item.secondary.window_days for item in ordered if item.secondary.window_days is not None
    }

    if "pending" in sec_statuses:
        pooled_sec_status: MetricStatus = "pending"
        pooled_num: int | None = None
        pooled_den: int | None = (
            sum(item.secondary.denominator for item in ordered if item.secondary.denominator is not None)
            if all(item.secondary.denominator is not None for item in ordered)
            else None
        )
        pooled_window = next(iter(window_days_set)) if len(window_days_set) == 1 else None
        pooled_sec_settles = max(pending_sec_dates) if pending_sec_dates else None
    elif any(status != "confirmed" for status in sec_statuses):
        pooled_sec_status = "unavailable"
        pooled_num = None
        pooled_den = None
        pooled_window = next(iter(window_days_set)) if len(window_days_set) == 1 else None
        pooled_sec_settles = None
    elif len(window_days_set) > 1:
        pooled_sec_status = "unavailable"
        pooled_num = None
        pooled_den = None
        pooled_window = None
        pooled_sec_settles = None
        sec_diags.append("mismatched_secondary_window_days")
    else:
        pooled_sec_status = "confirmed"
        pooled_num = sum(item.secondary.numerator for item in ordered if item.secondary.numerator is not None)
        pooled_den = sum(item.secondary.denominator for item in ordered if item.secondary.denominator is not None)
        pooled_window = next(iter(window_days_set)) if window_days_set else None
        pooled_sec_settles = None

    sec_rate = calculate_rate(
        name=request.secondary_metric,
        numerator=pooled_num,
        denominator=pooled_den,
        status_hint=pooled_sec_status,
        allow_numerator_gt_denominator=False,
        source_ids=sec_source_ids,
        source_references=sec_source_refs,
        as_of_raw=as_of_raw,
        diagnostics=sec_diags,
    )
    meets_limit, headroom_pct = evaluate_secondary_limit(
        exact_rate_pct=sec_rate.exact_value,
        status=sec_rate.status,
        operator=request.secondary_operator,
        limit_pct=request.secondary_limit_pct,
    )
    sec_calc = CalculationRecord.create(
        formula=sec_rate.calculation.formula,
        inputs={
            **sec_rate.calculation.inputs,
            "window_days": pooled_window,
            "operator": request.secondary_operator,
            "limit_pct": str(request.secondary_limit_pct),
            "delivery_count": len(ordered),
        },
        exact_result=sec_rate.calculation.exact_result,
        rounded_result=sec_rate.calculation.rounded_result,
        rounding_mode=sec_rate.calculation.rounding_mode,
        decimal_places=sec_rate.calculation.decimal_places,
        source_ids=sec_rate.calculation.source_ids,
        source_references=sec_rate.calculation.source_references,
        as_of_raw=sec_rate.calculation.as_of_raw,
        diagnostics=sec_rate.calculation.diagnostics,
    )
    pooled_secondary = SecondaryMetricResult(
        name=request.secondary_metric,
        value=sec_rate.value,
        exact_value=sec_rate.exact_value,
        unit="percent",
        status=sec_rate.status,
        operator=request.secondary_operator,
        limit_pct=request.secondary_limit_pct,
        meets_limit=meets_limit,
        headroom_pct=headroom_pct,
        numerator=pooled_num,
        denominator=pooled_den,
        window_days=pooled_window,
        settles_on=pooled_sec_settles,
        settles_on_raw=None if pooled_sec_settles is None else pooled_sec_settles.isoformat(),
        calculation=sec_calc,
    )

    combined_diags = _dedupe_str(
        (*diagnostics, *pooled_primary.calculation.diagnostics, *pooled_secondary.calculation.diagnostics)
    )
    return PooledMetricsResult(
        delivery_ids=delivery_ids,
        scope_id=scope_id,
        ad_variant_id=ad_variant_id,
        provenance=provenance,
        spend_usd=total_spend,
        qualifying_outcomes=pooled_outcomes,
        qualifying_outcomes_status=pooled_outcome_status,
        qualifying_outcomes_settles_on=pooled_outcome_settles,
        qualifying_outcomes_settles_on_raw=(
            None if pooled_outcome_settles is None else pooled_outcome_settles.isoformat()
        ),
        primary=pooled_primary,
        secondary=pooled_secondary,
        diagnostics=combined_diags,
    )
