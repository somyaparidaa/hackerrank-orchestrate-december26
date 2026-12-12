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

SUPPORTED_OBJECTIVES: Final[frozenset[str]] = frozenset(
    {"cost_per_outcome", "max_confirmed_outcomes", "net_value"}
)
SUPPORTED_SECONDARY_OPERATORS: Final[frozenset[str]] = frozenset({"<=", ">="})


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
