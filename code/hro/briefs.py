"""Markdown parsing and lookup for campaign briefs only."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Final, Iterable, Mapping, Sequence

from .models import CampaignBrief, MarketingRequest


REQUIRED_SECTIONS: Final[tuple[str, ...]] = (
    "What the campaign is about",
    "Success criteria",
    "Budget",
)

_TITLE_PATTERN: Final = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)
_CAMPAIGN_ID_PATTERN: Final = re.compile(
    r"^- \*\*Campaign ID\*\* `([^`]+)`\s*$", re.MULTILINE
)
_SECTION_PATTERN: Final = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)


class BriefLoadError(ValueError):
    """A campaign brief cannot be parsed according to the supplied format."""


class BriefLookupError(ValueError):
    """A request cannot be matched to a parsed campaign brief."""


def _required_match(content: str, pattern: re.Pattern[str], label: str, path: Path) -> str:
    match = pattern.search(content)
    if match is None or not match.group(1).strip():
        raise BriefLoadError(f"{path}: missing or malformed {label}")
    return match.group(1).strip()


def _parse_sections(content: str, path: Path) -> dict[str, str]:
    matches = list(_SECTION_PATTERN.finditer(content))
    sections: dict[str, str] = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(content)
        name = match.group(1).strip()
        sections[name] = content[match.end() : end].strip()
    missing = [name for name in REQUIRED_SECTIONS if not sections.get(name)]
    if missing:
        raise BriefLoadError(f"{path}: missing or empty required sections: {', '.join(missing)}")
    return sections


def _bullet_value(section: str, label: str, path: Path) -> str:
    pattern = re.compile(rf"^- \*\*{re.escape(label)}\*\*\s+(.+)$", re.MULTILINE)
    match = pattern.search(section)
    if match is None or not match.group(1).strip():
        raise BriefLoadError(f"{path}: missing or malformed {label}")
    return match.group(1).strip()


def _parse_usd(value: str, label: str, path: Path) -> Decimal:
    match = re.search(r"USD\s+([0-9]+(?:\.[0-9]+)?)", value)
    if match is None:
        raise BriefLoadError(f"{path}: malformed {label}: {value!r}")
    try:
        return Decimal(match.group(1))
    except InvalidOperation as error:
        raise BriefLoadError(f"{path}: malformed {label}: {value!r}") from error


def load_campaign_brief(path: Path) -> CampaignBrief:
    """Load and validate one brief while preserving its raw Markdown exactly."""
    source_path = path.expanduser().resolve()
    try:
        raw_content = source_path.read_text(encoding="utf-8")
    except OSError as error:
        raise BriefLoadError(f"{source_path}: unable to read campaign brief: {error}") from error

    title = _required_match(raw_content, _TITLE_PATTERN, "brief title", source_path)
    campaign_id = _required_match(raw_content, _CAMPAIGN_ID_PATTERN, "Campaign ID", source_path)
    sections = _parse_sections(raw_content, source_path)
    success_criteria = sections["Success criteria"]
    budget = sections["Budget"]
    return CampaignBrief.create(
        campaign_id=campaign_id,
        title=title,
        campaign_description=sections["What the campaign is about"],
        primary_metric=_bullet_value(success_criteria, "Primary metric", source_path),
        qualifying_outcome=_bullet_value(success_criteria, "Qualifying outcome", source_path),
        total_budget_usd=_parse_usd(
            _bullet_value(budget, "Total budget", source_path), "Total budget", source_path
        ),
        testing_allowance_usd=_parse_usd(
            _bullet_value(budget, "Testing allowance", source_path), "Testing allowance", source_path
        ),
        decision_deadline=_bullet_value(budget, "Decision deadline", source_path),
        sections=sections,
        raw_content=raw_content,
        source_path=source_path,
    )


def load_campaign_briefs(directory: Path) -> dict[str, CampaignBrief]:
    """Load all Markdown briefs and validate campaign IDs are unique."""
    brief_directory = directory.expanduser().resolve()
    if not brief_directory.is_dir():
        raise BriefLoadError(f"{brief_directory}: campaign brief directory is missing or not a directory")
    briefs: dict[str, CampaignBrief] = {}
    for path in sorted(brief_directory.glob("*.md")):
        brief = load_campaign_brief(path)
        if brief.campaign_id in briefs:
            raise BriefLoadError(
                f"{path}: duplicate Campaign ID {brief.campaign_id!r}; "
                f"already declared by {briefs[brief.campaign_id].source_path}"
            )
        briefs[brief.campaign_id] = brief
    return briefs


def resolve_briefs_for_requests(
    requests: Sequence[MarketingRequest], briefs: Mapping[str, CampaignBrief]
) -> dict[str, CampaignBrief]:
    """Return the brief for each requested campaign or fail with its case ID."""
    resolved: dict[str, CampaignBrief] = {}
    for request in requests:
        brief = briefs.get(request.campaign_id)
        if brief is None:
            raise BriefLookupError(
                f"case_id={request.case_id!r}: request campaign_id={request.campaign_id!r} "
                "does not match any loaded campaign brief"
            )
        if brief.campaign_id != request.campaign_id:
            raise BriefLookupError(
                f"case_id={request.case_id!r}: request campaign_id={request.campaign_id!r} "
                f"does not match brief campaign_id={brief.campaign_id!r}"
            )
        resolved[request.case_id] = brief
    return resolved
