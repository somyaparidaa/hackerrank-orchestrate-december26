"""Deterministic, auditable request-directive parsing for ``request.question``.

This module translates recurring natural-language instructions in
``MarketingRequest.question`` into typed, immutable, provenance-backed
specifications without using any LLM or mutating the raw request.  Structured
database facts and ``ad_limits.reason`` clauses remain owned by HRO 2.2
(``constraints.py``); this module never duplicates that logic.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, fields, is_dataclass
from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_FLOOR
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal, Mapping, Sequence

from .constraints import RequestConstraints
from .evidence import EvidenceGraph
from .metrics import MetricValueOverride, round_metric
from .models import MarketingRequest, Objective
from .provenance import EvidenceReference


ForecastMethod = Literal["linear_spend_scaling", "none"]
OutcomeStageRule = Literal["outcome", "funnel_diagnostic_only"]

_WORD_NUMBERS: Final[Mapping[str, int]] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}

_MONTH_NUMBERS: Final[Mapping[str, int]] = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}

_SIGNED_USD_TOKEN: Final[str] = r"(?:negative\s+\$|\$-|-\$|\+\$|\$)\s*[0-9]+(?:\.[0-9]+)?"
_AD_ID_RE: Final = re.compile(r"\b(ad_\d+)\b")
_DELIVERY_ID_RE: Final = re.compile(r"\b(delivery_\d+)\b")
_ISO_DATE_RE: Final = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")

# Signed contribution patterns
_DATED_CONTRIBUTION_HEADER_RE: Final = re.compile(
    r"signed contribution terms published and effective on\s+(20\d{2}-\d{2}-\d{2})\s+(?:are|were)\s+(.+)",
    re.IGNORECASE,
)
_PER_AD_AMOUNT_RE: Final = re.compile(
    rf"({_SIGNED_USD_TOKEN})(?:\s+per\s+qualifying\s+(?:unit|order|outcome))?\s+for\s+(ad_\d+)\b",
    re.IGNORECASE,
)
_STANDALONE_AD_CONTRIB_RE: Final = re.compile(
    rf"(?:signed\s+)?contribution(?:\s+is|\s+of)?\s+({_SIGNED_USD_TOKEN})\s+per\s+qualifying\s+(?:unit|order|outcome)\s+for\s+(ad_\d+)\b",
    re.IGNORECASE,
)
_UNSCOPED_CONTRIB_RE: Final = re.compile(
    rf"(?:signed\s+)?contribution(?:\s+is|\s+of)?\s+({_SIGNED_USD_TOKEN})\s+per\s+qualifying\s+(?:unit|order|outcome)\b",
    re.IGNORECASE,
)

# Shared cap patterns
_SHARED_CAP_COVERS_RE: Final = re.compile(
    r"shared cap covers\s+(ad_\d+(?:,\s*ad_\d+)*(?:,?\s+and\s+ad_\d+)+)\s+together",
    re.IGNORECASE,
)
_DATED_SHARED_CAP_RE: Final = re.compile(
    r"shared cap published and effective on\s+(20\d{2}-\d{2}-\d{2})\s+(?:was|is)\s+\$([0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE,
)

# Minimum confirmed outcomes & block patterns
_MIN_OUTCOMES_RE: Final = re.compile(
    r"require at least\s+(\d+)\s+confirmed outcomes",
    re.IGNORECASE,
)
_EXPLICIT_BLOCK_USD_RE: Final = re.compile(
    r"(?:one more|a|one)\s+\$([0-9]+(?:\.[0-9]+)?)\s+(?:media\s+)?block\b",
    re.IGNORECASE,
)

# Test cost, setup fee, arm count, and deadline patterns
_ARM_COUNT_RE: Final = re.compile(
    r"\b(\d+|two|three|four|five|six)[-\s]+arm\b",
    re.IGNORECASE,
)
_PER_ARM_COST_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"(?:at|at least)\s+\$([0-9]+(?:\.[0-9]+)?)\s+of media (?:for each|per)\s+arm", re.IGNORECASE),
    re.compile(r"\$([0-9]+(?:\.[0-9]+)?)-per-arm\s+(?:minimum|floor|media)", re.IGNORECASE),
    re.compile(r"\$([0-9]+(?:\.[0-9]+)?)\s+per\s+arm", re.IGNORECASE),
)
_SETUP_FEE_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"one-time\s+\$([0-9]+(?:\.[0-9]+)?)\s+(?:setup|readout)\s+fee", re.IGNORECASE),
    re.compile(r"\$([0-9]+(?:\.[0-9]+)?)\s+(?:one-time\s+)?(?:setup|readout)\s+fee", re.IGNORECASE),
)
_RESULT_DEADLINE_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"settle by\s+([A-Za-z]+\s+\d{1,2}|20\d{2}-\d{2}-\d{2})", re.IGNORECASE),
    re.compile(r"report by\s+([A-Za-z]+\s+\d{1,2}|20\d{2}-\d{2}-\d{2})", re.IGNORECASE),
    re.compile(r"(?:settled\s+)?result by\s+([A-Za-z]+\s+\d{1,2}|20\d{2}-\d{2}-\d{2})", re.IGNORECASE),
    re.compile(r"([A-Za-z]+\s+\d{1,2}|20\d{2}-\d{2}-\d{2})\s+result deadline", re.IGNORECASE),
    re.compile(r"review is on\s+([A-Za-z]+\s+\d{1,2}|20\d{2}-\d{2}-\d{2})", re.IGNORECASE),
    re.compile(r"by the\s+([A-Za-z]+\s+\d{1,2}|20\d{2}-\d{2}-\d{2})\s+readout", re.IGNORECASE),
)

# Audited floor, placement approval, reference extract, zero-count test gate
_AUDITED_FLOOR_RE: Final = re.compile(
    r"audited rate must be at least\s+([0-9]+(?:\.[0-9]+)?)%",
    re.IGNORECASE,
)
_PLACEMENT_APPROVAL_RE: Final = re.compile(
    r"placement approval requires the shipped creative to use\s+(.+?)\.?$",
    re.IGNORECASE,
)
_REFERENCE_EXTRACT_RE: Final = re.compile(
    r"use\s+(delivery_\d+)\s+as the reference extract",
    re.IGNORECASE,
)
_ZERO_COUNT_GATE_RE: Final = re.compile(
    r"recommend a follow-up creative test for\s+(ad_\d+)\s+only if the current cohort has a settled count of zero",
    re.IGNORECASE,
)
_DRAFT_CREATIVE_Q_RE: Final = re.compile(
    r"draft creative question is\s+[‘'\"](.+?)[’'\"]",
    re.IGNORECASE,
)

# Closed market patterns
_CLOSED_MARKET_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"(?:^|:\s+)([A-Z][A-Za-z\s–-]+?)\s+is closed for this buy\b"),
    re.compile(r"is out of\s+([A-Z][A-Za-z\s–-]+?)\s+(?:delivery|pickup)\s+slots\b"),
    re.compile(r"has run out of\s+([A-Z][A-Za-z\s–-]+?)\s+(?:delivery|pickup)\s+slots\b"),
)

_LANGUAGE_CUE_CODES: Final[Mapping[str, str]] = {
    "spanish": "es",
    "english": "en",
    "french": "fr",
    "german": "de",
    "japanese": "ja",
    "hindi": "hi",
    "chinese": "zh",
    "korean": "ko",
    "portuguese": "pt",
    "italian": "it",
}
_WC_LANGUAGE_TARGET_RE: Final = re.compile(
    r"\b(?:for the\s+|require the\s+)?(spanish|english|french|german|japanese|hindi|chinese|korean|portuguese|italian)\s+(?:variant|delivery|ad|arm|cohort)\b",
    re.IGNORECASE,
)

# Worst-case pending cohort adjudication patterns (e.g. case_642 / case_643)
_FIXED_COHORT_RE: Final = re.compile(
    r"fixed\s+(\d+)-[a-z-]+\s+cohort:\s*(\d+)\s+have been adjudicated and\s+(\d+|[a-z]+)\s+are unresolved",
    re.IGNORECASE,
)
_MAX_ADD_PER_UNRESOLVED_RE: Final = re.compile(
    r"each unresolved\s+[a-z-]+\s+can add at most\s+(\d+|[a-z]+)\s+[a-z-]+",
    re.IGNORECASE,
)
_ADJUDICATED_COUNT_RE: Final = re.compile(
    r"records\s+(\d+)\s+[a-z-]+\s+among the\s+(\d+)\s+adjudicated",
    re.IGNORECASE,
)
_WORST_CASE_LIMIT_RE: Final = re.compile(
    r"worst-case rate to be at or below(?:\s+the)?\s+([0-9]+(?:\.[0-9]+)?)%\s+limit",
    re.IGNORECASE,
)

# Imperative trigger words used to flag unrecognized directives rather than silently ignoring them
_UNRECOGNIZED_TRIGGER_RE: Final = re.compile(
    r"\b(?:must|require[sd]?|at least|at most|no more than|shared cap|setup fee|per arm|per-arm|"
    r"per qualifying|signed contribution|only if|settle by|result deadline|account note:|"
    r"placement approval|no partial|book at most|worst-case)\b",
    re.IGNORECASE,
)


class DirectiveError(ValueError):
    """Base error for deterministic directive parsing."""


class DirectiveConflictError(DirectiveError):
    """Raised when merging conflicting directive/limit overrides fails closed."""


def _dedupe_str(values: Sequence[str]) -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for item in values:
        if item:
            seen[item] = None
    return tuple(seen)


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


def _split_sentences(text: str) -> tuple[str, ...]:
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return ()
    return tuple(part.strip() for part in re.split(r"(?<=[.?!])\s+", cleaned) if part.strip())


def _parse_int_or_word(token: str) -> int | None:
    cleaned = token.strip().lower()
    if cleaned.isdigit():
        return int(cleaned)
    return _WORD_NUMBERS.get(cleaned)


def _parse_signed_usd(token: str) -> Decimal:
    cleaned = token.strip().lower()
    negative = False
    if cleaned.startswith("negative"):
        negative = True
        cleaned = cleaned.removeprefix("negative").strip()
    cleaned = cleaned.replace("$", "").strip()
    if cleaned.startswith("-"):
        negative = True
        cleaned = cleaned[1:].strip()
    elif cleaned.startswith("+"):
        cleaned = cleaned[1:].strip()
    try:
        amount = Decimal(cleaned)
    except (InvalidOperation, ValueError) as error:
        raise DirectiveError(f"malformed signed USD amount {token!r}") from error
    if not amount.is_finite():
        raise DirectiveError(f"non-finite signed USD amount {token!r}")
    return -amount if negative and amount != 0 else amount


def _parse_calendar_date(token: str, as_of: date) -> date | None:
    cleaned = token.strip()
    if _ISO_DATE_RE.fullmatch(cleaned):
        try:
            return date.fromisoformat(cleaned)
        except ValueError:
            return None
    parts = cleaned.split()
    if len(parts) != 2:
        return None
    month = _MONTH_NUMBERS.get(parts[0].lower().rstrip("."))
    if month is None or not parts[1].isdigit():
        return None
    day = int(parts[1])
    year = as_of.year
    if month < as_of.month and (as_of.month - month) >= 6:
        year += 1
    try:
        return date(year, month, day)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Immutable directive domain models
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DirectiveWarning:
    """Explicit warning for ambiguous, future-dated, or unrecognized wording."""

    code: str
    detail: str
    matched_text: str
    source_id: str


@dataclass(frozen=True, slots=True)
class DirectiveConflict:
    """Explicit conflict between question directives or structured request fields."""

    code: str
    detail: str
    matched_text: str
    source_id: str


@dataclass(frozen=True, slots=True)
class AdContributionTerm:
    """One signed per-outcome contribution term parsed from ``request.question``."""

    ad_id: str | None
    contribution_per_outcome_usd: Decimal
    effective_on: date | None
    effective_on_raw: str | None
    is_active: bool
    already_reflects_returns_and_credits: bool
    matched_text: str
    source_id: str


@dataclass(frozen=True, slots=True)
class QuestionContributionTerms:
    """All signed contribution / net-value directives parsed from ``request.question``."""

    ad_terms: tuple[AdContributionTerm, ...]
    expects_external_signed_finance_terms: bool
    subtract_request_incentive: bool
    require_positive_net_value: bool
    matched_texts: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DatedSharedCap:
    """One dated shared spend cap parsed from ``request.question``."""

    effective_on: date
    effective_on_raw: str
    max_spend_usd: Decimal
    is_active: bool
    matched_text: str


@dataclass(frozen=True, slots=True)
class BookingIncrementDirective:
    """Booking-block and shared-cap instructions parsed from ``request.question``."""

    require_indivisible_block: bool
    max_blocks_to_book: int | None
    max_allocations_per_option: int | None
    explicit_block_usd: Decimal | None
    shared_cap_ad_ids: tuple[str, ...]
    dated_shared_caps: tuple[DatedSharedCap, ...]
    active_shared_cap_usd: Decimal | None
    matched_texts: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class WorstCasePendingCohortDirective:
    """Deterministic best/worst-case adjudication rate bounds for a pending cohort."""

    cohort_size: int
    adjudicated_count: int
    unresolved_count: int
    max_increment_per_unresolved: int
    observed_adjudicated_events: int
    limit_pct: Decimal
    best_case_rate_pct: Decimal
    worst_case_rate_pct: Decimal
    max_additional_tolerated: int
    worst_case_meets_limit: bool
    matched_text: str
    target_language_code: str | None = None
    target_ad_id: str | None = None


@dataclass(frozen=True, slots=True)
class CapacityDirective:
    """Minimum-outcome, pending-cohort, dual-safety, and room-utilization directives."""

    min_confirmed_outcomes: int | None
    worst_case_pending_cohort: WorstCasePendingCohortDirective | None
    zero_settled_count_test_gate_ad_id: str | None
    require_dual_safety_checks_pass: bool
    use_available_room_each_approved_market: bool
    matched_texts: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ForecastDirective:
    """Explicit forecast permission and projection-rounding rules."""

    forecast_permitted: bool
    forecast_method: ForecastMethod
    round_outcomes_down: bool
    require_settled_secondary_for_forecast: bool
    matched_texts: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CountingRuleDirective:
    """Qualifying outcome counting and deduplication instructions."""

    deduplicate_per_entity: str | None
    deduct_canceled_or_returned: bool
    require_fulfilled_or_verified: bool
    matched_texts: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MarketAudienceDirective:
    """Market closures, placement-approval creative notes, and referenced IDs."""

    closed_regions: tuple[str, ...]
    placement_approval_requirement: str | None
    audited_rate_floor_pct: Decimal | None
    reference_delivery_ids: tuple[str, ...]
    referenced_ad_ids: tuple[str, ...]
    matched_texts: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class OutcomeStageDirective:
    """Required outcome stage and snapshot-handling directives."""

    required_stage: OutcomeStageRule
    use_latest_published_snapshot_even_if_pending: bool
    defer_if_latest_audit_pending: bool
    funnel_distractors_mentioned: tuple[str, ...]
    matched_texts: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TestCostDirective:
    """Proposed-experiment pricing, fees, and approval-status directives."""

    test_requested: bool
    test_awaiting_approval_no_rollout_impact: bool
    draft_creative_question: str | None
    per_arm_media_usd: Decimal | None
    arm_count: int | None
    one_time_setup_fee_usd: Decimal | None
    pricing_source_in_signed_note: bool
    estimated_total_test_cost_usd: Decimal | None
    matched_texts: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DeadlineDirective:
    """Request decision deadline and explicit result/settlement cutoff dates."""

    decision_deadline: date
    decision_deadline_raw: str
    result_deadline: date | None
    result_deadline_raw: str | None
    assume_no_new_reports_after_cutoff: bool
    matched_texts: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ObjectiveDirective:
    """Stated objective reconciled against ``MarketingRequest.objective``."""

    request_objective: Objective
    question_inferred_objective: Objective | None
    matches_request_objective: bool
    matched_texts: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RequestDirectiveSpec:
    """Complete, auditable deterministic directive specification for one request."""

    case_id: str
    campaign_id: str
    as_of: date
    as_of_raw: str
    raw_question: str
    objective: ObjectiveDirective
    outcome_stage: OutcomeStageDirective
    contribution_terms: QuestionContributionTerms
    counting_rules: CountingRuleDirective
    market_audience: MarketAudienceDirective
    forecast: ForecastDirective
    booking_increment: BookingIncrementDirective
    capacity: CapacityDirective
    test_cost: TestCostDirective
    deadlines: DeadlineDirective
    warnings: tuple[DirectiveWarning, ...]
    conflicts: tuple[DirectiveConflict, ...]
    source_id: str

    def to_request_constraints(self) -> RequestConstraints:
        """Compile enforceable eligibility constraints for HRO 2.2."""
        return RequestConstraints(
            excluded_regions=self.market_audience.closed_regions or None,
            min_confirmed_outcomes=self.capacity.min_confirmed_outcomes,
            require_indivisible_block=(
                self.booking_increment.require_indivisible_block
                and self.booking_increment.explicit_block_usd is None
            ),
            source_ids=(self.case_id,),
        )

    def to_trace_dict(self) -> dict[str, object]:
        """Return deterministic JSON-ready trace content."""
        return _to_primitive(self)

    def to_trace_json(self) -> str:
        """Serialize to deterministic compact JSON."""
        return json.dumps(self.to_trace_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


# ---------------------------------------------------------------------------
# Deterministic directive parser
# ---------------------------------------------------------------------------


def _infer_objective(question_lower: str) -> tuple[Objective | None, tuple[str, ...]]:
    matched: list[str] = []
    if any(
        phrase in question_lower
        for phrase in (
            "maximize the contribution",
            "net contribution",
            "improve contribution",
            "positive net value",
            "positive value",
            "net value",
        )
    ):
        matched.append("net_value_cue")
        return "net_value", tuple(matched)
    if any(
        phrase in question_lower
        for phrase in (
            "cost per ",
            "cost-per-",
            "cheapest ",
            "lowest cost",
            "most efficient",
            "per dollar of observed ad spend",
        )
    ):
        matched.append("cost_per_outcome_cue")
        return "cost_per_outcome", tuple(matched)
    if any(
        phrase in question_lower
        for phrase in (
            "supports more retained orders",
            "more fulfilled",
            "most eligible fulfilled",
            "maximize expected first fulfilled",
            "estimate the number of kept orders",
        )
    ):
        matched.append("max_confirmed_outcomes_cue")
        return "max_confirmed_outcomes", tuple(matched)
    return None, ()


def _detect_dedup_entity(sentence_lower: str) -> str | None:
    patterns = (
        ("new_customer", ("per new customer", "new customer counts once")),
        ("household", ("per household", "per eligible household", "credit a household", "one eligible household")),
        ("person", ("per eligible person",)),
        ("company", ("per qualifying company", "per eligible company")),
        ("business", ("per eligible business",)),
        ("builder", ("per builder",)),
        ("workspace", ("a workspace counts once", "per workspace")),
        ("organization", ("each eligible organization once", "per eligible organization")),
        ("marketer", ("per eligible marketer",)),
        ("developer", ("per eligible developer",)),
        ("participant", ("eligible participant",)),
        ("order_id", ("each order id once", "each paid pickup counted once")),
        ("campaign_code", ("per campaign code",)),
        ("unit", ("individual featured", "per qualifying unit")),
    )
    for entity, markers in patterns:
        if any(marker in sentence_lower for marker in markers):
            return entity
    return None


def parse_request_directives(request: MarketingRequest) -> RequestDirectiveSpec:
    """Deterministically parse all recurring directives from ``request.question``."""
    raw = request.question
    sentences = _split_sentences(raw)
    as_of = request.as_of
    case_id = request.case_id

    warnings: list[DirectiveWarning] = []
    conflicts: list[DirectiveConflict] = []
    matched_sentence_indices: set[int] = set()

    # 1. Objective reconciliation
    inferred_obj, obj_cues = _infer_objective(raw.lower())
    obj_matches = (inferred_obj is None) or (inferred_obj == request.objective)
    if inferred_obj is not None and inferred_obj != request.objective:
        # Note: requests like case_05/case_12 mention "per $100" / "net contribution per dollar";
        # only flag an explicit conflict when the wording directly contradicts the request objective.
        if not (
            request.objective == "net_value"
            and "net contribution per dollar" in raw.lower()
        ):
            conflicts.append(
                DirectiveConflict(
                    code="objective_cue_differs_from_request",
                    detail=(
                        f"Question phrasing suggests {inferred_obj!r} while request.objective "
                        f"is {request.objective!r}; request.objective remains authoritative."
                    ),
                    matched_text=raw,
                    source_id=case_id,
                )
            )
    objective_dir = ObjectiveDirective(
        request_objective=request.objective,
        question_inferred_objective=inferred_obj,
        matches_request_objective=obj_matches,
        matched_texts=obj_cues,
    )

    # 2. Outcome stage & snapshot rules
    use_latest_pending = False
    defer_pending = False
    distractors: list[str] = []
    stage_texts: list[str] = []

    # 3. Signed contribution terms
    ad_terms: list[AdContributionTerm] = []
    saw_external_finance_cue = False
    subtract_incentive = False
    require_pos_nv = False
    contrib_texts: list[str] = []
    already_reflects = "already reflect returns and offer credits" in raw.lower()

    # 4. Counting & deduplication
    dedup_entity: str | None = None
    deduct_returns = False
    require_fulfilled = False
    counting_texts: list[str] = []

    # 5. Market / audience / placement / references
    closed_regions: list[str] = []
    placement_req: str | None = None
    audited_floor_pct: Decimal | None = None
    audited_floor_conflicted = False
    ref_deliveries: list[str] = []
    ref_ads: list[str] = list(_AD_ID_RE.findall(raw))
    market_texts: list[str] = []

    # 6. Forecast rules
    forecast_permitted = False
    forecast_method: ForecastMethod = "none"
    round_down = False
    require_settled_sec_forecast = False
    forecast_texts: list[str] = []

    # 7. Booking increments & shared caps
    req_indivisible = False
    max_blocks: int | None = None
    max_per_option: int | None = None
    explicit_block_usd: Decimal | None = None
    shared_cap_ads: list[str] = []
    dated_shared_caps: list[DatedSharedCap] = []
    booking_texts: list[str] = []

    # 8. Capacity & worst-case cohort rules
    min_outcomes: int | None = None
    min_outcomes_conflicted = False
    zero_gate_ad: str | None = None
    require_dual_safety = False
    use_avail_room = False
    cap_texts: list[str] = []

    # 9. Test costs & fees
    test_requested = False
    test_awaiting = False
    draft_q: str | None = None
    per_arm_usd: Decimal | None = None
    per_arm_conflicted = False
    arm_count: int | None = None
    explicit_arm_count: int | None = None
    arm_count_conflicted = False
    setup_fee_usd: Decimal | None = None
    setup_fee_conflicted = False
    pricing_in_note = False
    test_texts: list[str] = []

    # 10. Deadlines
    result_deadline: date | None = None
    result_deadline_raw: str | None = None
    result_deadline_conflicted = False
    no_new_reports = False
    deadline_texts: list[str] = []

    # Worst-case cohort accumulators across sentences
    wc_cohort_size: int | None = None
    wc_adj: int | None = None
    wc_unres: int | None = None
    wc_max_inc: int | None = None
    wc_obs_events: int | None = None
    wc_obs_adj: int | None = None
    wc_limit_pct: Decimal | None = None
    wc_texts: list[str] = []

    for idx, sent in enumerate(sentences):
        low = sent.lower()
        handled = False

        # --- Outcome stage & snapshot directives ---
        if "latest published snapshot even if reconciliation is pending" in low:
            use_latest_pending = True
            stage_texts.append(sent)
            handled = True
        if "if the latest audit is pending, defer" in low:
            defer_pending = True
            stage_texts.append(sent)
            handled = True
        for distractor_label, phrase in (
            ("form_submissions", "form-submission"),
            ("installs", "install chart"),
            ("installs", "ranks ads by installs"),
            ("scheduled_announcements", "scheduled announcements"),
            ("order_starts", "order starts"),
            ("booking_volume", "raw booking volume"),
            ("phone_activity", "individual phone activity"),
        ):
            if phrase in low:
                distractors.append(distractor_label)
                stage_texts.append(sent)
                handled = True

        # --- Signed contribution terms ---
        dated_contrib = _DATED_CONTRIBUTION_HEADER_RE.search(sent)
        if dated_contrib is not None:
            eff_raw = dated_contrib.group(1)
            eff_date = date.fromisoformat(eff_raw)
            is_active = eff_date <= as_of
            tail = dated_contrib.group(2)
            pairs = _PER_AD_AMOUNT_RE.findall(tail)
            if pairs:
                for raw_amt, ad_id in pairs:
                    amt = _parse_signed_usd(raw_amt)
                    ad_terms.append(
                        AdContributionTerm(
                            ad_id=ad_id,
                            contribution_per_outcome_usd=amt,
                            effective_on=eff_date,
                            effective_on_raw=eff_raw,
                            is_active=is_active,
                            already_reflects_returns_and_credits=already_reflects,
                            matched_text=sent,
                            source_id=case_id,
                        )
                    )
                if not is_active:
                    warnings.append(
                        DirectiveWarning(
                            code="future_effective_contribution_term",
                            detail=f"Contribution terms effective {eff_raw} exceed as_of={as_of.isoformat()}.",
                            matched_text=sent,
                            source_id=case_id,
                        )
                    )
            else:
                warnings.append(
                    DirectiveWarning(
                        code="ambiguous_contribution_terms",
                        detail="Dated signed contribution sentence could not bind amounts to specific ad IDs.",
                        matched_text=sent,
                        source_id=case_id,
                    )
                )
            contrib_texts.append(sent)
            handled = True
        else:
            standalone_pairs = _STANDALONE_AD_CONTRIB_RE.findall(sent)
            if standalone_pairs:
                for raw_amt, ad_id in standalone_pairs:
                    ad_terms.append(
                        AdContributionTerm(
                            ad_id=ad_id,
                            contribution_per_outcome_usd=_parse_signed_usd(raw_amt),
                            effective_on=None,
                            effective_on_raw=None,
                            is_active=True,
                            already_reflects_returns_and_credits=already_reflects,
                            matched_text=sent,
                            source_id=case_id,
                        )
                    )
                contrib_texts.append(sent)
                handled = True
            else:
                unscoped = _UNSCOPED_CONTRIB_RE.findall(sent)
                if len(unscoped) == 1 and not _AD_ID_RE.search(sent):
                    ad_terms.append(
                        AdContributionTerm(
                            ad_id=None,
                            contribution_per_outcome_usd=_parse_signed_usd(unscoped[0]),
                            effective_on=None,
                            effective_on_raw=None,
                            is_active=True,
                            already_reflects_returns_and_credits=already_reflects,
                            matched_text=sent,
                            source_id=case_id,
                        )
                    )
                    contrib_texts.append(sent)
                    handled = True
                elif len(unscoped) > 1:
                    warnings.append(
                        DirectiveWarning(
                            code="ambiguous_contribution_terms",
                            detail="Multiple contribution dollar amounts found without unambiguous ad binding.",
                            matched_text=sent,
                            source_id=case_id,
                        )
                    )
                    contrib_texts.append(sent)
                    handled = True

        if "calculate value using the signed contribution per qualifying" in low:
            contrib_texts.append(sent)
            handled = True
        if "signed contribution" in low and "published and effective" not in low:
            if any(p in low for p in ("use the signed contribution", "signed per-order contribution", "before incentives")):
                saw_external_finance_cue = True
                contrib_texts.append(sent)
                handled = True
        if (
            "subtract the per-order incentive" in low
            or ("offer credit" in low and "already reflect" not in low)
        ):
            subtract_incentive = True
            contrib_texts.append(sent)
            handled = True
        if any(
            p in low
            for p in (
                "leave the budget unallocated if neither offers positive net value",
                "leave the money open if neither has positive value",
                "leave the budget open if neither offers positive",
                "leave the budget open if neither has positive",
            )
        ):
            require_pos_nv = True
            contrib_texts.append(sent)
            handled = True
        if "already reflect returns and offer credits" in low:
            contrib_texts.append(sent)
            handled = True

        # --- Counting & deduplication rules ---
        if any(
            low.startswith(prefix)
            for prefix in (
                "count ",
                "credit ",
                "treat an attended ",
                "only confirmed ",
                "use paid, fulfilled ",
                "use fulfilled orders ",
                "for this buy,",
                "for the booked ad,",
                "a rollout success is",
                "a gift claim counts",
                "a workspace counts",
                "a first app order counts",
                "an air monarch iv order counts",
                "each eligible company counts",
                "give the ad credit only",
                "judge the edit on fulfilled",
            )
        ):
            counting_texts.append(sent)
            entity = _detect_dedup_entity(low)
            if entity is not None and dedup_entity is None:
                dedup_entity = entity
            if any(k in low for k in ("deducted", "kept through the return window", "kept after the return window", "after accounting for returns", "after returns")):
                deduct_returns = True
            if any(k in low for k in ("fulfilled", "verified", "confirmed", "delivered", "attended")):
                require_fulfilled = True
            handled = True

        # --- Market / audience / placement / reference directives ---
        for pat in _CLOSED_MARKET_PATTERNS:
            m = pat.search(sent)
            if m is not None:
                closed_regions.append(m.group(1).strip())
                market_texts.append(sent)
                handled = True
        m_place = _PLACEMENT_APPROVAL_RE.search(sent)
        if m_place is not None:
            placement_req = m_place.group(1).strip()
            market_texts.append(sent)
            handled = True
        m_audit = _AUDITED_FLOOR_RE.search(sent)
        if m_audit is not None:
            parsed_floor = Decimal(m_audit.group(1))
            if audited_floor_pct is not None and audited_floor_pct != parsed_floor:
                audited_floor_conflicted = True
                conflicts.append(
                    DirectiveConflict(
                        code="conflicting_audited_rate_floor",
                        detail=f"Question specifies conflicting audited rate floors: {audited_floor_pct}% vs {parsed_floor}%.",
                        matched_text=sent,
                        source_id=case_id,
                    )
                )
            else:
                audited_floor_pct = parsed_floor
            market_texts.append(sent)
            handled = True
            if request.secondary_operator != ">=" or parsed_floor != request.secondary_limit_pct:
                conflicts.append(
                    DirectiveConflict(
                        code="audited_rate_floor_conflicts_with_request",
                        detail=(
                            f"Question states audited rate >= {parsed_floor}%, while request has "
                            f"{request.secondary_operator} {request.secondary_limit_pct}%."
                        ),
                        matched_text=sent,
                        source_id=case_id,
                    )
                )
        m_ref = _REFERENCE_EXTRACT_RE.search(sent)
        if m_ref is not None:
            ref_deliveries.append(m_ref.group(1))
            market_texts.append(sent)
            handled = True

        # --- Forecast directives ---
        if any(
            p in low
            for p in (
                "project whole qualifying outcomes",
                "divide its quoted budget by the historical spend",
                "estimate the number of kept orders it can deliver",
            )
        ):
            forecast_permitted = True
            forecast_method = "linear_spend_scaling"
            forecast_texts.append(sent)
            handled = True
        if any(p in low for p in ("rounding down", "round the projected count down", "round down")):
            round_down = True
            forecast_texts.append(sent)
            handled = True
        if "use the settled historical secondary rate to check eligibility" in low:
            require_settled_sec_forecast = True
            forecast_texts.append(sent)
            handled = True

        # --- Booking increments & dated shared caps ---
        if any(
            p in low
            for p in (
                "no partial blocks",
                "no partial placement",
                "book at most one complete block",
                "full-budget alternatives",
                "complete block at its signed amount",
            )
        ):
            req_indivisible = True
            booking_texts.append(sent)
            handled = True
        if "fixed booking options" in low or "cannot be prorated" in low:
            if not any(w.code == "custom_fixed_booking_options" for w in warnings):
                warnings.append(
                    DirectiveWarning(
                        code="custom_fixed_booking_options",
                        detail="Question defines custom fixed non-proratable booking options requiring bespoke option evaluation.",
                        matched_text=sent,
                        source_id=case_id,
                    )
                )
            booking_texts.append(sent)
            handled = True
        if "buy each option at most once" in low:
            max_per_option = 1
            booking_texts.append(sent)
            handled = True
        if any(
            p in low
            for p in (
                "book at most one complete block",
                "use at most one",
                "choose one of the two current fixed media bookings",
                "one more $",
            )
        ):
            max_blocks = 1
            booking_texts.append(sent)
            handled = True
        m_blk = _EXPLICIT_BLOCK_USD_RE.search(sent)
        if m_blk is not None:
            explicit_block_usd = Decimal(m_blk.group(1))
            req_indivisible = True
            booking_texts.append(sent)
            handled = True
        if _SHARED_CAP_COVERS_RE.search(sent):
            shared_cap_ads.extend(_AD_ID_RE.findall(sent))
            booking_texts.append(sent)
            handled = True
        m_scap = _DATED_SHARED_CAP_RE.search(sent)
        if m_scap is not None:
            eff_raw = m_scap.group(1)
            eff_date = date.fromisoformat(eff_raw)
            cap_amt = Decimal(m_scap.group(2))
            is_act = eff_date <= as_of
            dated_shared_caps.append(
                DatedSharedCap(
                    effective_on=eff_date,
                    effective_on_raw=eff_raw,
                    max_spend_usd=cap_amt,
                    is_active=is_act,
                    matched_text=sent,
                )
            )
            if not is_act:
                warnings.append(
                    DirectiveWarning(
                        code="future_effective_shared_cap",
                        detail=f"Shared cap effective {eff_raw} exceeds as_of={as_of.isoformat()}.",
                        matched_text=sent,
                        source_id=case_id,
                    )
                )
            booking_texts.append(sent)
            handled = True

        # --- Capacity & minimum confirmed outcomes & worst-case cohort ---
        m_min = _MIN_OUTCOMES_RE.search(sent)
        if m_min is not None:
            parsed_min = int(m_min.group(1))
            if min_outcomes is not None and min_outcomes != parsed_min:
                min_outcomes_conflicted = True
                conflicts.append(
                    DirectiveConflict(
                        code="conflicting_min_confirmed_outcomes",
                        detail=f"Question specifies conflicting minimum outcomes: {min_outcomes} vs {parsed_min}.",
                        matched_text=sent,
                        source_id=case_id,
                    )
                )
            else:
                min_outcomes = parsed_min
            cap_texts.append(sent)
            handled = True
        m_zero = _ZERO_COUNT_GATE_RE.search(sent)
        if m_zero is not None:
            zero_gate_ad = m_zero.group(1)
            cap_texts.append(sent)
            handled = True
        if "use the available room in each approved market" in low:
            use_avail_room = True
            cap_texts.append(sent)
            handled = True
        if any(
            p in low
            for p in (
                "spend only if both safety checks pass",
                "require a clean live-mode audit",
                "require zero live-mode misroutes",
            )
        ):
            require_dual_safety = True
            cap_texts.append(sent)
            handled = True

        m_fc = _FIXED_COHORT_RE.search(sent)
        if m_fc is not None:
            wc_cohort_size = int(m_fc.group(1))
            wc_adj = int(m_fc.group(2))
            wc_unres = _parse_int_or_word(m_fc.group(3))
            wc_texts.append(sent)
            handled = True
        m_inc = _MAX_ADD_PER_UNRESOLVED_RE.search(sent)
        if m_inc is not None:
            wc_max_inc = _parse_int_or_word(m_inc.group(1))
            wc_texts.append(sent)
            handled = True
        m_obs = _ADJUDICATED_COUNT_RE.search(sent)
        if m_obs is not None:
            wc_obs_events = int(m_obs.group(1))
            wc_obs_adj = int(m_obs.group(2))
            wc_texts.append(sent)
            handled = True
        m_wcl = _WORST_CASE_LIMIT_RE.search(sent)
        if m_wcl is not None:
            wc_limit_pct = Decimal(m_wcl.group(1))
            wc_texts.append(sent)
            handled = True
        if "report the best- and worst-case rates" in low:
            wc_texts.append(sent)
            handled = True

        # --- Experiment / test costs & fees ---
        if any(
            p in low
            for p in (
                "propose a ",
                "propose one ",
                "propose an ",
                "recommend a ",
                "draft a controlled test",
                "sketch the two-arm",
                "specify a follow-up",
                "follow-up test",
                "opening-copy test",
                "opening-shot test",
                "separate test slot",
                "model-check opening test",
                "test is awaiting approval",
            )
        ):
            test_requested = True
            test_texts.append(sent)
            handled = True
        if "test is awaiting approval" in low or "should affect today’s spend" in low or "should affect today's spend" in low:
            test_awaiting = True
            test_texts.append(sent)
            handled = True
        m_dq = _DRAFT_CREATIVE_Q_RE.search(sent)
        if m_dq is not None:
            draft_q = m_dq.group(1).strip()
            test_texts.append(sent)
            handled = True
        for m_arm in _ARM_COUNT_RE.finditer(sent):
            parsed_arms = _parse_int_or_word(m_arm.group(1))
            if parsed_arms is not None and parsed_arms > 0:
                if explicit_arm_count is not None and explicit_arm_count != parsed_arms:
                    arm_count_conflicted = True
                    conflicts.append(
                        DirectiveConflict(
                            code="conflicting_test_arm_count",
                            detail=f"Question specifies conflicting test arm counts: {explicit_arm_count} vs {parsed_arms}.",
                            matched_text=sent,
                            source_id=case_id,
                        )
                    )
                else:
                    explicit_arm_count = parsed_arms
                test_requested = True
                test_texts.append(sent)
                handled = True
        for pat in _PER_ARM_COST_PATTERNS:
            m_pa = pat.search(sent)
            if m_pa is not None:
                val = Decimal(m_pa.group(1))
                if per_arm_usd is not None and per_arm_usd != val:
                    per_arm_conflicted = True
                    conflicts.append(
                        DirectiveConflict(
                            code="conflicting_per_arm_test_cost",
                            detail=f"Question specifies conflicting per-arm costs: ${per_arm_usd} vs ${val}.",
                            matched_text=sent,
                            source_id=case_id,
                        )
                    )
                else:
                    per_arm_usd = val
                test_requested = True
                test_texts.append(sent)
                handled = True
                break
        for pat in _SETUP_FEE_PATTERNS:
            m_sf = pat.search(sent)
            if m_sf is not None:
                val = Decimal(m_sf.group(1))
                if setup_fee_usd is not None and setup_fee_usd != val:
                    setup_fee_conflicted = True
                    conflicts.append(
                        DirectiveConflict(
                            code="conflicting_setup_fee",
                            detail=f"Question specifies conflicting setup fees: ${setup_fee_usd} vs ${val}.",
                            matched_text=sent,
                            source_id=case_id,
                        )
                    )
                else:
                    setup_fee_usd = val
                test_texts.append(sent)
                handled = True
                break
        if any(
            p in low
            for p in (
                "from the signed production note",
                "use the current signed quote, with the setup and settlement included",
                "placement quote to price the test",
                "use the signed test inventory",
            )
        ):
            pricing_in_note = True
            test_requested = True
            test_texts.append(sent)
            handled = True

        # --- Deadlines ---
        for pat in _RESULT_DEADLINE_PATTERNS:
            m_dl = pat.search(sent)
            if m_dl is not None:
                token = m_dl.group(1)
                parsed_dl = _parse_calendar_date(token, as_of)
                if parsed_dl is not None:
                    if result_deadline is not None and result_deadline != parsed_dl:
                        result_deadline_conflicted = True
                        conflicts.append(
                            DirectiveConflict(
                                code="conflicting_result_deadlines",
                                detail=f"Question specifies conflicting result deadlines: {result_deadline} vs {parsed_dl}.",
                                matched_text=sent,
                                source_id=case_id,
                            )
                        )
                    else:
                        result_deadline = parsed_dl
                        result_deadline_raw = parsed_dl.isoformat()
                    if parsed_dl < as_of:
                        warnings.append(
                            DirectiveWarning(
                                code="result_deadline_precedes_as_of",
                                detail=f"Parsed result deadline {parsed_dl.isoformat()} precedes as_of={as_of.isoformat()}.",
                                matched_text=sent,
                                source_id=case_id,
                            )
                        )
                else:
                    warnings.append(
                        DirectiveWarning(
                            code="unparseable_result_deadline",
                            detail=f"Could not parse calendar date {token!r}.",
                            matched_text=sent,
                            source_id=case_id,
                        )
                    )
                deadline_texts.append(sent)
                handled = True
                break
        if "assume no new reports after the request cutoff" in low or "using only today's evidence" in low or "using only today’s evidence" in low:
            no_new_reports = True
            deadline_texts.append(sent)
            handled = True

        if handled:
            matched_sentence_indices.add(idx)
        elif _UNRECOGNIZED_TRIGGER_RE.search(sent):
            # Ignore purely descriptive references to existing request-level limits or questions
            is_benign_narrative = any(
                p in low
                for p in (
                    "what visual cue must survive",
                    "caps the ",
                    "has a hard stop",
                    "leaving room where a booking cap binds",
                    "leave room where a booking cap binds",
                    "up to their applicable caps",
                    "up to the signed cap",
                    "up to the northeast rollout cap",
                    "signed ad limits",
                    "must reserve one workspace creative",
                    "must commit today",
                    "what it would need to clear",
                    "required transfers are complete",
                    "required ports are complete",
                    "whether the budget and any stated review date support it",
                    "divide audited ",
                    "this booking audit includes",
                    "the audit includes starts",
                )
            )
            if not is_benign_narrative:
                warnings.append(
                    DirectiveWarning(
                        code="unrecognized_directive",
                        detail="Sentence contains a constraint or rule cue not matched by any deterministic directive rule.",
                        matched_text=sent,
                        source_id=case_id,
                    )
                )

    # Reconcile active per-ad contribution terms (supersede by latest effective_on <= as_of;
    # flag conflicts on same effective date or when undated terms disagree).
    _, _, contrib_conflicts = _resolve_active_contribution_terms(ad_terms, source_id=case_id)
    conflicts.extend(contrib_conflicts)

    # Order-independent external finance flag: only true when no explicit ad terms were parsed.
    expects_ext_finance = saw_external_finance_cue and not ad_terms

    # Fail closed on conflicting scalar directives
    if audited_floor_conflicted:
        audited_floor_pct = None
    if min_outcomes_conflicted:
        min_outcomes = None
    if per_arm_conflicted:
        per_arm_usd = None
    if setup_fee_conflicted:
        setup_fee_usd = None
    if result_deadline_conflicted:
        result_deadline = None
        result_deadline_raw = None

    if arm_count_conflicted:
        arm_count = None
    elif explicit_arm_count is not None:
        arm_count = explicit_arm_count
    elif per_arm_usd is not None:
        arm_count = 2

    # Resolve latest active dated shared cap and fail closed if the latest active date conflicts
    active_shared_cap: Decimal | None = None
    active_caps = [cap for cap in dated_shared_caps if cap.is_active]
    caps_by_date: dict[date, Decimal] = {}
    conflicted_cap_dates: set[date] = set()
    for cap in active_caps:
        prev_cap = caps_by_date.get(cap.effective_on)
        if prev_cap is not None and prev_cap != cap.max_spend_usd:
            conflicted_cap_dates.add(cap.effective_on)
            conflicts.append(
                DirectiveConflict(
                    code="conflicting_dated_shared_caps",
                    detail=f"Conflicting shared caps on {cap.effective_on_raw}: ${prev_cap} vs ${cap.max_spend_usd}.",
                    matched_text=cap.matched_text,
                    source_id=case_id,
                )
            )
        else:
            caps_by_date[cap.effective_on] = cap.max_spend_usd
    if active_caps:
        latest_cap = max(active_caps, key=lambda item: item.effective_on)
        if latest_cap.effective_on not in conflicted_cap_dates:
            active_shared_cap = latest_cap.max_spend_usd

    # Assemble WorstCasePendingCohortDirective if cohort bounds were specified
    worst_case_dir: WorstCasePendingCohortDirective | None = None
    if (
        wc_cohort_size is not None
        and wc_adj is not None
        and wc_unres is not None
        and wc_obs_events is not None
        and wc_limit_pct is not None
    ):
        max_inc = 1 if wc_max_inc is None else wc_max_inc
        if wc_adj + wc_unres != wc_cohort_size or (wc_obs_adj is not None and wc_obs_adj != wc_adj):
            conflicts.append(
                DirectiveConflict(
                    code="inconsistent_pending_cohort_counts",
                    detail=(
                        f"Pending cohort counts do not reconcile: cohort={wc_cohort_size}, "
                        f"adjudicated={wc_adj}, unresolved={wc_unres}, observed_denom={wc_obs_adj}."
                    ),
                    matched_text=" ".join(wc_texts),
                    source_id=case_id,
                )
            )
        elif wc_cohort_size > 0:
            best_exact = (Decimal(wc_obs_events) * Decimal("100")) / Decimal(wc_cohort_size)
            worst_num = wc_obs_events + (wc_unres * max_inc)
            worst_exact = (Decimal(worst_num) * Decimal("100")) / Decimal(wc_cohort_size)
            max_total_allowed = int(
                ((wc_limit_pct * Decimal(wc_cohort_size)) / Decimal("100")).quantize(
                    Decimal("1"), rounding=ROUND_FLOOR
                )
            )
            max_additional = max(0, max_total_allowed - wc_obs_events)
            wc_joined = " ".join(wc_texts)
            wc_lang_matches = {
                _LANGUAGE_CUE_CODES[m.group(1).lower()]
                for m in _WC_LANGUAGE_TARGET_RE.finditer(wc_joined)
            }
            if not wc_lang_matches:
                # Also check the immediate preceding audit-target sentence (e.g. "Find the latest routing audit for the Spanish delivery.")
                wc_lang_matches = {
                    _LANGUAGE_CUE_CODES[m.group(1).lower()]
                    for m in _WC_LANGUAGE_TARGET_RE.finditer(raw)
                }
            target_lang = next(iter(wc_lang_matches)) if len(wc_lang_matches) == 1 else None
            wc_ad_matches = set(_AD_ID_RE.findall(wc_joined))
            target_ad = next(iter(wc_ad_matches)) if len(wc_ad_matches) == 1 else None
            worst_case_dir = WorstCasePendingCohortDirective(
                cohort_size=wc_cohort_size,
                adjudicated_count=wc_adj,
                unresolved_count=wc_unres,
                max_increment_per_unresolved=max_inc,
                observed_adjudicated_events=wc_obs_events,
                limit_pct=wc_limit_pct,
                best_case_rate_pct=round_metric(best_exact, 2),
                worst_case_rate_pct=round_metric(worst_exact, 2),
                max_additional_tolerated=max_additional,
                worst_case_meets_limit=(worst_exact <= wc_limit_pct),
                matched_text=wc_joined,
                target_language_code=target_lang,
                target_ad_id=target_ad,
            )

    # Compute total test cost ONLY when per-arm cost, arm count, and setup fee are unambiguous
    est_test_cost: Decimal | None = None
    if per_arm_usd is not None and arm_count is not None and not setup_fee_conflicted:
        est_test_cost = (Decimal(arm_count) * per_arm_usd) + (setup_fee_usd or Decimal("0"))

    return RequestDirectiveSpec(
        case_id=case_id,
        campaign_id=request.campaign_id,
        as_of=as_of,
        as_of_raw=as_of.isoformat(),
        raw_question=raw,
        objective=objective_dir,
        outcome_stage=OutcomeStageDirective(
            required_stage="outcome",
            use_latest_published_snapshot_even_if_pending=use_latest_pending,
            defer_if_latest_audit_pending=defer_pending,
            funnel_distractors_mentioned=_dedupe_str(distractors),
            matched_texts=_dedupe_str(stage_texts),
        ),
        contribution_terms=QuestionContributionTerms(
            ad_terms=tuple(ad_terms),
            expects_external_signed_finance_terms=expects_ext_finance,
            subtract_request_incentive=subtract_incentive,
            require_positive_net_value=require_pos_nv,
            matched_texts=_dedupe_str(contrib_texts),
        ),
        counting_rules=CountingRuleDirective(
            deduplicate_per_entity=dedup_entity,
            deduct_canceled_or_returned=deduct_returns,
            require_fulfilled_or_verified=require_fulfilled,
            matched_texts=_dedupe_str(counting_texts),
        ),
        market_audience=MarketAudienceDirective(
            closed_regions=_dedupe_str(closed_regions),
            placement_approval_requirement=placement_req,
            audited_rate_floor_pct=audited_floor_pct,
            reference_delivery_ids=_dedupe_str(ref_deliveries),
            referenced_ad_ids=_dedupe_str(ref_ads),
            matched_texts=_dedupe_str(market_texts),
        ),
        forecast=ForecastDirective(
            forecast_permitted=forecast_permitted,
            forecast_method=forecast_method,
            round_outcomes_down=round_down,
            require_settled_secondary_for_forecast=require_settled_sec_forecast,
            matched_texts=_dedupe_str(forecast_texts),
        ),
        booking_increment=BookingIncrementDirective(
            require_indivisible_block=req_indivisible,
            max_blocks_to_book=max_blocks,
            max_allocations_per_option=max_per_option,
            explicit_block_usd=explicit_block_usd,
            shared_cap_ad_ids=_dedupe_str(shared_cap_ads),
            dated_shared_caps=tuple(dated_shared_caps),
            active_shared_cap_usd=active_shared_cap,
            matched_texts=_dedupe_str(booking_texts),
        ),
        capacity=CapacityDirective(
            min_confirmed_outcomes=min_outcomes,
            worst_case_pending_cohort=worst_case_dir,
            zero_settled_count_test_gate_ad_id=zero_gate_ad,
            require_dual_safety_checks_pass=require_dual_safety,
            use_available_room_each_approved_market=use_avail_room,
            matched_texts=_dedupe_str((*cap_texts, *wc_texts)),
        ),
        test_cost=TestCostDirective(
            test_requested=test_requested,
            test_awaiting_approval_no_rollout_impact=test_awaiting,
            draft_creative_question=draft_q,
            per_arm_media_usd=per_arm_usd,
            arm_count=arm_count,
            one_time_setup_fee_usd=setup_fee_usd,
            pricing_source_in_signed_note=pricing_in_note,
            estimated_total_test_cost_usd=est_test_cost,
            matched_texts=_dedupe_str(test_texts),
        ),
        deadlines=DeadlineDirective(
            decision_deadline=request.decision_deadline,
            decision_deadline_raw=request.decision_deadline.isoformat(),
            result_deadline=result_deadline,
            result_deadline_raw=result_deadline_raw,
            assume_no_new_reports_after_cutoff=no_new_reports,
            matched_texts=_dedupe_str(deadline_texts),
        ),
        warnings=tuple(warnings),
        conflicts=tuple(conflicts),
        source_id=case_id,
    )


def _resolve_active_contribution_terms(
    ad_terms: Sequence[AdContributionTerm],
    *,
    source_id: str,
) -> tuple[dict[str | None, AdContributionTerm], set[str | None], tuple[DirectiveConflict, ...]]:
    """Resolve active contribution terms per ``ad_id`` with superseding-date support.

    - If all active terms for an ``ad_id`` have ``effective_on``, the latest
      ``effective_on <= as_of`` supersedes earlier dates; disagreements on the
      same date emit a conflict, and a conflict on the latest date fails closed.
    - If any active term for an ``ad_id`` is undated and values disagree, the
      ``ad_id`` conflicts and fails closed.
    """
    by_ad: dict[str | None, list[AdContributionTerm]] = {}
    for term in ad_terms:
        if term.is_active:
            by_ad.setdefault(term.ad_id, []).append(term)

    resolved: dict[str | None, AdContributionTerm] = {}
    conflicted_ads: set[str | None] = set()
    conflicts: list[DirectiveConflict] = []

    for ad_id, terms in by_ad.items():
        if all(t.effective_on is not None for t in terms):
            by_date: dict[date, list[AdContributionTerm]] = {}
            for t in terms:
                assert t.effective_on is not None
                by_date.setdefault(t.effective_on, []).append(t)
            conflicted_dates: set[date] = set()
            for eff_date in sorted(by_date):
                group = by_date[eff_date]
                first_amt = group[0].contribution_per_outcome_usd
                for other in group[1:]:
                    if other.contribution_per_outcome_usd != first_amt:
                        conflicted_dates.add(eff_date)
                        conflicts.append(
                            DirectiveConflict(
                                code="conflicting_ad_contribution_terms",
                                detail=(
                                    f"Conflicting active contribution terms for ad_id={ad_id!r} "
                                    f"on {eff_date.isoformat()}: ${first_amt} vs ${other.contribution_per_outcome_usd}."
                                ),
                                matched_text=other.matched_text,
                                source_id=source_id,
                            )
                        )
            latest_date = max(by_date)
            if latest_date in conflicted_dates:
                conflicted_ads.add(ad_id)
            else:
                resolved[ad_id] = by_date[latest_date][0]
        else:
            first = terms[0]
            has_conflict = False
            for other in terms[1:]:
                if other.contribution_per_outcome_usd != first.contribution_per_outcome_usd:
                    has_conflict = True
                    conflicts.append(
                        DirectiveConflict(
                            code="conflicting_ad_contribution_terms",
                            detail=(
                                f"Conflicting active contribution terms for ad_id={ad_id!r}: "
                                f"${first.contribution_per_outcome_usd} vs ${other.contribution_per_outcome_usd}."
                            ),
                            matched_text=other.matched_text,
                            source_id=source_id,
                        )
                    )
            if has_conflict:
                conflicted_ads.add(ad_id)
            else:
                resolved[ad_id] = first

    return resolved, conflicted_ads, tuple(conflicts)


def build_question_value_overrides(
    spec: RequestDirectiveSpec,
    graph: EvidenceGraph,
) -> dict[str, MetricValueOverride]:
    """Emit validated client-only ``MetricValueOverride`` entries from question terms.

    - Strictly scoped to ``graph.client`` deliveries (never peer deliveries).
    - Excludes future-effective, ambiguous, or conflicting contribution terms.
    - Preserves ``request.case_id`` provenance distinct from HRO 2.2 ``ad_limit`` overrides.
    """
    if spec.case_id != graph.request.case_id:
        raise DirectiveError(
            f"directive spec case_id={spec.case_id!r} does not match graph case_id={graph.request.case_id!r}"
        )

    active_by_ad, conflicting_ads, _ = _resolve_active_contribution_terms(
        spec.contribution_terms.ad_terms,
        source_id=spec.case_id,
    )

    if not active_by_ad:
        return {}

    request_refs = tuple(
        ref
        for ref in graph.references
        if ref.source_type == "marketing_request" and ref.source_id == spec.case_id
    )
    overrides: dict[str, MetricValueOverride] = {}
    for scope_ev in graph.client.scopes:
        if scope_ev.scope.provenance != "client":
            continue
        for de in scope_ev.deliveries:
            if de.delivery.provenance != "client":
                continue
            if de.delivery.ad_id in conflicting_ads:
                continue
            term = active_by_ad.get(de.delivery.ad_id)
            if term is None and None not in conflicting_ads:
                term = active_by_ad.get(None)
            if term is None:
                continue
            overrides[de.delivery.delivery_id] = MetricValueOverride(
                outcome_value_usd=term.contribution_per_outcome_usd,
                incentive_cost_usd=(
                    Decimal("0") if term.already_reflects_returns_and_credits else None
                ),
                source_ids=(spec.case_id,),
                source_references=request_refs,
            )
    return overrides


def _dedupe_refs(refs: Sequence[EvidenceReference]) -> tuple[EvidenceReference, ...]:
    seen: dict[EvidenceReference, None] = {}
    for ref in refs:
        seen[ref] = None
    return tuple(seen)


def merge_value_overrides(
    *,
    ad_limit_overrides: Mapping[str, MetricValueOverride],
    question_overrides: Mapping[str, MetricValueOverride],
) -> Mapping[str, MetricValueOverride]:
    """Merge HRO 2.2 ``ad_limit`` overrides and HRO 2.4 question overrides safely.

    Fails closed with ``DirectiveConflictError`` if both sources specify
    different numeric terms for the same client delivery.  When both agree,
    combined source provenance from both HRO 2.2 and HRO 2.4 is preserved.
    """
    merged: dict[str, MetricValueOverride] = dict(ad_limit_overrides)
    for delivery_id, q_override in question_overrides.items():
        existing = merged.get(delivery_id)
        if existing is not None:
            if (
                existing.outcome_value_usd != q_override.outcome_value_usd
                or existing.incentive_cost_usd != q_override.incentive_cost_usd
            ):
                raise DirectiveConflictError(
                    f"delivery_id={delivery_id!r}: ad_limit override "
                    f"({existing.outcome_value_usd}, {existing.incentive_cost_usd}) conflicts with "
                    f"question override ({q_override.outcome_value_usd}, {q_override.incentive_cost_usd})"
                )
            merged[delivery_id] = MetricValueOverride(
                outcome_value_usd=existing.outcome_value_usd,
                incentive_cost_usd=existing.incentive_cost_usd,
                source_ids=_dedupe_str((*existing.source_ids, *q_override.source_ids)),
                source_references=_dedupe_refs((*existing.source_references, *q_override.source_references)),
            )
            continue
        merged[delivery_id] = q_override
    return MappingProxyType(merged)
