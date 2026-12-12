"""Request and brief loader tests for HRO 1.2."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from datetime import date
from decimal import Decimal
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from hro.briefs import (  # noqa: E402
    BriefLoadError,
    BriefLookupError,
    load_campaign_brief,
    load_campaign_briefs,
    resolve_briefs_for_requests,
)
from hro.io import REQUEST_COLUMNS, RequestLoadError, load_marketing_requests  # noqa: E402
from hro.models import MarketingRequest  # noqa: E402


def request_row(**overrides: str) -> dict[str, str]:
    row = {
        "case_id": "case_test",
        "campaign_id": "campaign_test",
        "question": "Keep this question exactly, including punctuation!",
        "as_of": "2026-01-01",
        "decision_deadline": "2026-01-02",
        "budget_usd": "100.50",
        "objective": "cost_per_outcome",
        "success_event": "confirmed_test_event",
        "outcome_value_usd": "",
        "incentive_cost_usd": "",
        "secondary_metric": "test_rate",
        "secondary_operator": "<=",
        "secondary_limit_pct": "8",
    }
    row.update(overrides)
    return row


def write_request_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str] | None = None) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames or list(REQUEST_COLUMNS),
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def brief_content(campaign_id: str = "campaign_test") -> str:
    return f"""# Test Brand · Test campaign

- **Campaign ID** `{campaign_id}`

## What the campaign is about

Test campaign description.

## Success criteria

- **Primary metric** Cost per test outcome.
- **Qualifying outcome** One verified test outcome.

## Budget

- **Total budget** USD 125.
- **Testing allowance** Up to USD 60 of the total.
- **Decision deadline** Within two days of the reporting cutoff.
"""


class RequestLoaderTests(unittest.TestCase):
    def test_valid_request_is_typed_and_preserves_question(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "requests.csv"
            row = request_row(outcome_value_usd="42.0", incentive_cost_usd="0.75")
            write_request_csv(path, [row])

            (request,) = load_marketing_requests(path)

        self.assertEqual(request.case_id, "case_test")
        self.assertEqual(request.as_of, date(2026, 1, 1))
        self.assertEqual(request.budget_usd, Decimal("100.50"))
        self.assertEqual(request.outcome_value_usd, Decimal("42.0"))
        self.assertEqual(request.incentive_cost_usd, Decimal("0.75"))
        self.assertEqual(request.question, row["question"])

    def test_nullable_numeric_values_are_none(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "requests.csv"
            write_request_csv(path, [request_row()])
            (request,) = load_marketing_requests(path)

        self.assertIsNone(request.outcome_value_usd)
        self.assertIsNone(request.incentive_cost_usd)

    def test_duplicate_case_id_is_rejected_with_case_context(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "requests.csv"
            write_request_csv(path, [request_row(), request_row(campaign_id="campaign_other")])
            with self.assertRaisesRegex(RequestLoadError, "case_id='case_test'.*duplicate case_id"):
                load_marketing_requests(path)

    def test_missing_required_column_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "requests.csv"
            columns = [column for column in REQUEST_COLUMNS if column != "budget_usd"]
            write_request_csv(path, [request_row()], fieldnames=columns)
            with self.assertRaisesRegex(RequestLoadError, "missing required columns: budget_usd"):
                load_marketing_requests(path)

    def test_invalid_date_and_numeric_value_are_case_specific(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            date_path = Path(directory) / "invalid-date.csv"
            write_request_csv(date_path, [request_row(as_of="2026-13-01")])
            with self.assertRaisesRegex(RequestLoadError, "case_id='case_test'.*invalid 'as_of' date"):
                load_marketing_requests(date_path)

            numeric_path = Path(directory) / "invalid-number.csv"
            write_request_csv(numeric_path, [request_row(budget_usd="not-a-number")])
            with self.assertRaisesRegex(RequestLoadError, "case_id='case_test'.*invalid 'budget_usd' numeric"):
                load_marketing_requests(numeric_path)

    def test_all_scored_and_sample_requests_load(self) -> None:
        scored = load_marketing_requests(REPOSITORY_ROOT / "dataset" / "marketing_requests.csv")
        sample = load_marketing_requests(REPOSITORY_ROOT / "dataset" / "sample_marketing_requests.csv")

        self.assertEqual(len(scored), 500)
        self.assertEqual(len(sample), 37)


class CampaignBriefLoaderTests(unittest.TestCase):
    def test_campaign_brief_lookup_and_raw_content_preservation(self) -> None:
        path = REPOSITORY_ROOT / "dataset" / "campaign_briefs" / "starbucks.md"
        raw_content = path.read_text(encoding="utf-8")

        brief = load_campaign_brief(path)
        briefs = load_campaign_briefs(REPOSITORY_ROOT / "dataset" / "campaign_briefs")

        self.assertEqual(brief.campaign_id, "campaign_03")
        self.assertEqual(brief.raw_content, raw_content)
        self.assertEqual(briefs["campaign_03"].title, "Starbucks · From ad click to first app order")
        self.assertEqual(len(briefs), 30)

    def test_missing_brief_is_reported_with_request_context(self) -> None:
        request = MarketingRequest(
            case_id="case_missing",
            campaign_id="campaign_missing",
            question="question",
            as_of=date(2026, 1, 1),
            decision_deadline=date(2026, 1, 2),
            budget_usd=Decimal("1"),
            objective="cost_per_outcome",
            success_event="event",
            outcome_value_usd=None,
            incentive_cost_usd=None,
            secondary_metric="rate",
            secondary_operator="<=",
            secondary_limit_pct=Decimal("1"),
            source_path=Path("requests.csv"),
            row_number=2,
        )
        with self.assertRaisesRegex(BriefLookupError, "case_id='case_missing'.*campaign_missing"):
            resolve_briefs_for_requests([request], {})

    def test_request_campaign_mismatch_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            brief_path = Path(directory) / "brief.md"
            brief_path.write_text(brief_content("campaign_other"), encoding="utf-8")
            briefs = load_campaign_briefs(Path(directory))
            request = MarketingRequest(
                case_id="case_mismatch",
                campaign_id="campaign_test",
                question="question",
                as_of=date(2026, 1, 1),
                decision_deadline=date(2026, 1, 2),
                budget_usd=Decimal("1"),
                objective="cost_per_outcome",
                success_event="event",
                outcome_value_usd=None,
                incentive_cost_usd=None,
                secondary_metric="rate",
                secondary_operator="<=",
                secondary_limit_pct=Decimal("1"),
                source_path=Path("requests.csv"),
                row_number=2,
            )
            with self.assertRaisesRegex(BriefLookupError, "case_id='case_mismatch'.*does not match"):
                resolve_briefs_for_requests([request], briefs)

    def test_malformed_brief_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "brief.md"
            path.write_text("# Missing campaign metadata\n", encoding="utf-8")
            with self.assertRaisesRegex(BriefLoadError, "missing or malformed Campaign ID"):
                load_campaign_brief(path)
