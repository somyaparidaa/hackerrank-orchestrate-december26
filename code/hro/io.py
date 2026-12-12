"""CSV parsing and validation for marketing requests only."""

from __future__ import annotations

import csv
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Final, Iterable

from .models import (
    MarketingRequest,
    SUPPORTED_OBJECTIVES,
    SUPPORTED_SECONDARY_OPERATORS,
)


REQUEST_COLUMNS: Final[tuple[str, ...]] = (
    "case_id",
    "campaign_id",
    "question",
    "as_of",
    "decision_deadline",
    "budget_usd",
    "objective",
    "success_event",
    "outcome_value_usd",
    "incentive_cost_usd",
    "secondary_metric",
    "secondary_operator",
    "secondary_limit_pct",
)

NULLABLE_NUMERIC_COLUMNS: Final[frozenset[str]] = frozenset(
    {"outcome_value_usd", "incentive_cost_usd"}
)


class RequestLoadError(ValueError):
    """A request CSV cannot be interpreted according to the challenge schema."""


def _error(path: Path, row_number: int | None, case_id: str | None, message: str) -> RequestLoadError:
    location = str(path)
    if row_number is not None:
        location += f" row {row_number}"
    if case_id:
        location += f" case_id={case_id!r}"
    return RequestLoadError(f"{location}: {message}")


def _required_text(row: dict[str, str | None], column: str, path: Path, row_number: int) -> str:
    value = row.get(column)
    if value is None or value == "":
        raise _error(path, row_number, row.get("case_id"), f"missing required {column!r}")
    return value


def _parse_date(value: str, column: str, path: Path, row_number: int, case_id: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise _error(path, row_number, case_id, f"invalid {column!r} date {value!r}") from error


def _parse_decimal(
    value: str,
    column: str,
    path: Path,
    row_number: int,
    case_id: str,
    *,
    nullable: bool = False,
) -> Decimal | None:
    if value == "" and nullable:
        return None
    try:
        parsed = Decimal(value)
    except (InvalidOperation, ValueError) as error:
        raise _error(path, row_number, case_id, f"invalid {column!r} numeric value {value!r}") from error
    if not parsed.is_finite():
        raise _error(path, row_number, case_id, f"invalid {column!r} numeric value {value!r}")
    if parsed < 0:
        raise _error(path, row_number, case_id, f"{column!r} must not be negative")
    return parsed


def _validate_columns(fieldnames: Iterable[str] | None, path: Path) -> None:
    actual = set(fieldnames or ())
    missing = [column for column in REQUEST_COLUMNS if column not in actual]
    if missing:
        raise _error(path, None, None, f"missing required columns: {', '.join(missing)}")


def _parse_row(row: dict[str, str | None], path: Path, row_number: int) -> MarketingRequest:
    case_id = _required_text(row, "case_id", path, row_number)
    campaign_id = _required_text(row, "campaign_id", path, row_number)
    question = _required_text(row, "question", path, row_number)
    as_of = _parse_date(_required_text(row, "as_of", path, row_number), "as_of", path, row_number, case_id)
    decision_deadline = _parse_date(
        _required_text(row, "decision_deadline", path, row_number),
        "decision_deadline",
        path,
        row_number,
        case_id,
    )
    if decision_deadline < as_of:
        raise _error(path, row_number, case_id, "decision_deadline precedes as_of")

    budget_usd = _parse_decimal(
        _required_text(row, "budget_usd", path, row_number),
        "budget_usd",
        path,
        row_number,
        case_id,
    )
    assert budget_usd is not None

    objective = _required_text(row, "objective", path, row_number)
    if objective not in SUPPORTED_OBJECTIVES:
        raise _error(path, row_number, case_id, f"unsupported objective {objective!r}")
    success_event = _required_text(row, "success_event", path, row_number)

    outcome_value_usd = _parse_decimal(
        row.get("outcome_value_usd") or "",
        "outcome_value_usd",
        path,
        row_number,
        case_id,
        nullable=True,
    )
    incentive_cost_usd = _parse_decimal(
        row.get("incentive_cost_usd") or "",
        "incentive_cost_usd",
        path,
        row_number,
        case_id,
        nullable=True,
    )
    secondary_metric = _required_text(row, "secondary_metric", path, row_number)
    secondary_operator = _required_text(row, "secondary_operator", path, row_number)
    if secondary_operator not in SUPPORTED_SECONDARY_OPERATORS:
        raise _error(path, row_number, case_id, f"unsupported secondary_operator {secondary_operator!r}")
    secondary_limit_pct = _parse_decimal(
        _required_text(row, "secondary_limit_pct", path, row_number),
        "secondary_limit_pct",
        path,
        row_number,
        case_id,
    )
    assert secondary_limit_pct is not None

    return MarketingRequest(
        case_id=case_id,
        campaign_id=campaign_id,
        question=question,
        as_of=as_of,
        decision_deadline=decision_deadline,
        budget_usd=budget_usd,
        objective=objective,  # type: ignore[arg-type]
        success_event=success_event,
        outcome_value_usd=outcome_value_usd,
        incentive_cost_usd=incentive_cost_usd,
        secondary_metric=secondary_metric,
        secondary_operator=secondary_operator,  # type: ignore[arg-type]
        secondary_limit_pct=secondary_limit_pct,
        source_path=path,
        row_number=row_number,
    )


def load_marketing_requests(path: Path) -> tuple[MarketingRequest, ...]:
    """Load one challenge request CSV, preserving question text verbatim."""
    source_path = path.expanduser().resolve()
    try:
        handle = source_path.open("r", encoding="utf-8", newline="")
    except OSError as error:
        raise RequestLoadError(f"{source_path}: unable to read request CSV: {error}") from error

    with handle:
        reader = csv.DictReader(handle)
        _validate_columns(reader.fieldnames, source_path)
        requests: list[MarketingRequest] = []
        seen_case_ids: set[str] = set()
        for row_number, row in enumerate(reader, start=2):
            request = _parse_row(row, source_path, row_number)
            if request.case_id in seen_case_ids:
                raise _error(source_path, row_number, request.case_id, "duplicate case_id")
            seen_case_ids.add(request.case_id)
            requests.append(request)
    return tuple(requests)
