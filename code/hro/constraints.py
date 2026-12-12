"""Operational constraint resolution, limit selection, and contract-term parsing.

Structured database facts (eligibility, campaign ID, scope caps, effective
dates, numeric ad limits, remaining capacity, and remaining budget) are always
evaluated before parsing explicit operational clauses from active
``ad_limits.reason`` records.  Ambiguous, provisional, future-effective, or
unapproved terms are surfaced explicitly rather than silently applied.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, fields, is_dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Final, Literal, Mapping, Sequence

from .evidence import EvidenceGraph
from .metrics import MetricValueOverride
from .models import Ad, AdLimit, CaseScope, MarketingRequest
from .provenance import EvidenceReference


MediaFormat = Literal["text_only", "video", "gallery", "single_image", "unsupported"]
RequiredMediaFormat = Literal["text_only", "video", "gallery", "single_image"]
ReasonCategory = Literal[
    "eligibility",
    "evidence_support",
    "capacity",
    "conflict",
    "creative_rule",
    "request_term",
    "advisory",
]

_IMAGE_SUFFIXES: Final[frozenset[str]] = frozenset({".gif", ".jpeg", ".jpg", ".png", ".webp"})
_VIDEO_SUFFIXES: Final[frozenset[str]] = frozenset({".mov", ".mp4", ".webm"})

# Strict, explicit contract-clause patterns found in ad_limits.reason
_INDIVISIBLE_BOOKING_RE: Final = re.compile(
    r"signed indivisible booking[^$]*\$([0-9]+(?:\.[0-9]+)?)\s+total",
    re.IGNORECASE,
)
_FULL_FINANCE_BOOKING_RE: Final = re.compile(
    r"signed account finance terms for this full\s+\$([0-9]+(?:\.[0-9]+)?)\s+booking",
    re.IGNORECASE,
)
_SIGNED_CONTRIBUTION_RE: Final = re.compile(
    r"contribution is\s+\$([0-9]+(?:\.[0-9]+)?)\s+per qualifying (?:order|unit|outcome)",
    re.IGNORECASE,
)
_UNAPPROVED_OR_SUPERSEDED_MARKERS: Final[tuple[str, ...]] = (
    "not approved for the current booking",
    "superseded by the signed",
    "the signed quote supersedes it",
    "earlier provisional",
    "preliminary slot spec",
    "next-cycle finance revision",
    "next booking proposal",
    "applies only after that review is effective",
)
_NON_TRANSFERABLE_MARKERS: Final[tuple[str, ...]] = (
    "cannot be transferred",
    "local and cannot be transferred",
)
_TEXT_ONLY_MARKERS: Final[tuple[str, ...]] = (
    "confirmed a caption-only placement",
    "send no attached image or video",
    "takes caption-only units",
)
_VIDEO_REQUIRED_MARKERS: Final[tuple[str, ...]] = (
    "mobile video clearance",
    "in the video itself",
    "playback window with",
    "motion inventory resumes",
)
_GALLERY_REQUIRED_MARKERS: Final[tuple[str, ...]] = (
    "a stand-alone tile cannot use this booking",
    "swipe inventory is signed for the full",
)
_SINGLE_IMAGE_REQUIRED_MARKERS: Final[tuple[str, ...]] = (
    "accepts exactly one image",
)
_CTA_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"(?:uses|requires|with|keep the low-commitment)\s+(Learn More|Book Now|Request a demo|Install Now|Shop Now|Sign Up|Get Directions)\b", re.IGNORECASE),
    re.compile(r"\b(Learn More|Book Now|Request a demo|Install Now|Shop Now|Sign Up|Get Directions)\s+(?:action|button)\b", re.IGNORECASE),
)
_COPY_LANGUAGE_PATTERNS: Final[tuple[tuple[re.Pattern[str], str], ...]] = (
    (re.compile(r"signed off only the english body copy", re.IGNORECASE), "en"),
    (re.compile(r"requires[^.]{0,80}\bin english body copy", re.IGNORECASE), "en"),
    (re.compile(r"signed off only the telugu body copy", re.IGNORECASE), "te"),
    (re.compile(r"requires[^.]{0,80}\bin telugu body copy", re.IGNORECASE), "te"),
    (re.compile(r"signed off only the marathi body copy", re.IGNORECASE), "mr"),
    (re.compile(r"requires[^.]{0,80}\bin marathi body copy", re.IGNORECASE), "mr"),
    (re.compile(r"signed off only the spanish body copy", re.IGNORECASE), "es"),
    (re.compile(r"requires[^.]{0,80}\bin spanish body copy", re.IGNORECASE), "es"),
    (re.compile(r"signed off only the hindi body copy", re.IGNORECASE), "hi"),
    (re.compile(r"requires[^.]{0,80}\bin hindi body copy", re.IGNORECASE), "hi"),
)
_VISUAL_VERIFICATION_MARKERS: Final[tuple[str, ...]] = (
    "artwork must",
    "in the artwork itself",
    "actual image shows",
    "must visibly show",
    "visibly on screen",
    "cleared render",
    "% of its height",
    "device hero",
    "sku display",
    "in-hand frame",
    "physical postal service sign",
    "single served cocoa-topped cup",
    "both matcha presentations",
    "silent graphic cut",
    "solo kitchen-counter sequence",
)

_SPANISH_MARKERS: Final[frozenset[str]] = frozenset(
    {"prueba", "el", "la", "los", "las", "modo", "comparte", "tu", "enlace", "para", "con", "del", "en", "una"}
)
_MARATHI_MARKERS: Final[tuple[str, ...]] = ("आहात", "आणि", "तुमच्या", "मध्ये", "भेट", "द्या")
_HINDI_MARKERS: Final[tuple[str, ...]] = ("है", "हैं", "और", "के", "में", "आप", "करें")
_VIETNAMESE_CHARS: Final[frozenset[str]] = frozenset(
    "ăâđêôơưĂÂĐÊÔƠƯàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ"
)


class ConstraintError(ValueError):
    """Base error raised when operational constraints are malformed or unsafe."""


class ConstraintConflictError(ConstraintError):
    """Raised when active constraints contradict at the same temporal key."""


class ConstraintProvenanceError(ConstraintError):
    """Raised when constraint records violate scope, ad, or provenance integrity."""


def _parse_money(text: str, source_id: str) -> Decimal:
    try:
        amount = Decimal(text)
    except (InvalidOperation, ValueError) as error:
        raise ConstraintError(f"{source_id}: malformed USD value {text!r}") from error
    if not amount.is_finite() or amount < 0:
        raise ConstraintError(f"{source_id}: invalid USD value {text!r}")
    return amount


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


def normalize_language_code(language: str | None) -> str | None:
    """Normalize a BCP-47 language tag (e.g. ``en-US`` -> ``en``)."""
    if language is None:
        return None
    cleaned = language.strip().lower().replace("_", "-")
    if not cleaned:
        return None
    return cleaned.split("-", 1)[0]


def detect_copy_language(ad_copy: str | None) -> str | None:
    """Deterministically detect primary language of ad copy from Unicode/lexicon."""
    if ad_copy is None or not ad_copy.strip():
        return None
    text = ad_copy.strip()

    counts = {
        "te": sum(1 for ch in text if "\u0c00" <= ch <= "\u0c7f"),
        "deva": sum(1 for ch in text if "\u0900" <= ch <= "\u097f"),
        "ko": sum(1 for ch in text if "\uac00" <= ch <= "\ud7af"),
        "ja": sum(1 for ch in text if "\u3040" <= ch <= "\u30ff"),
        "vi": sum(1 for ch in text if ch in _VIETNAMESE_CHARS),
        "latin": sum(1 for ch in text if ("A" <= ch <= "Z") or ("a" <= ch <= "z")),
    }
    if counts["te"] >= 3:
        return "te"
    if counts["deva"] >= 3:
        if any(marker in text for marker in _MARATHI_MARKERS):
            return "mr"
        if any(marker in text for marker in _HINDI_MARKERS):
            return "hi"
        return "devanagari"
    if counts["ko"] >= 2:
        return "ko"
    if counts["ja"] >= 2:
        return "ja"
    if counts["vi"] >= 2:
        return "vi"
    if counts["latin"] >= 3:
        words = set(re.findall(r"[a-záéíóúñü]+", text.lower()))
        spanish_hits = len(words & _SPANISH_MARKERS)
        if spanish_hits >= 3 or any(ch in text for ch in "¿¡ñÑ"):
            return "es"
        return "en"
    return "unknown"


def ad_media_format(ad: Ad) -> MediaFormat:
    """Classify an ad's attached media format strictly from its catalog paths."""
    paths = [line.strip() for line in ad.media_path.splitlines() if line.strip()]
    if not paths:
        return "text_only"
    suffixes = [Path(item).suffix.lower() for item in paths]
    if any(suffix in _VIDEO_SUFFIXES for suffix in suffixes):
        return "video"
    if all(suffix in _IMAGE_SUFFIXES for suffix in suffixes):
        return "gallery" if len(paths) > 1 else "single_image"
    return "unsupported"


@dataclass(frozen=True, slots=True)
class ConstraintReason:
    """One machine-readable rejection, holdout, conflict, or advisory reason."""

    code: str
    category: ReasonCategory
    detail: str
    source_ids: tuple[str, ...]
    source_references: tuple[EvidenceReference, ...] = ()

    def to_trace_dict(self) -> dict[str, object]:
        return _to_primitive(self)


@dataclass(frozen=True, slots=True)
class RequestConstraints:
    """Optional caller-supplied request terms enforced structurally in HRO 2.2.

    HRO 2.4 populates this specification from ``request.question``; HRO 2.2
    enforces it deterministically without performing free-text question parsing.
    """

    allowed_countries: tuple[str, ...] | None = None
    allowed_regions: tuple[str, ...] | None = None
    excluded_regions: tuple[str, ...] | None = None
    allowed_audiences: tuple[str, ...] | None = None
    allowed_platforms: tuple[str, ...] | None = None
    allowed_channels: tuple[str, ...] | None = None
    allowed_devices: tuple[str, ...] | None = None
    allowed_os: tuple[str, ...] | None = None
    allowed_languages: tuple[str, ...] | None = None
    required_copy_languages: tuple[str, ...] | None = None
    required_cta: str | None = None
    required_media_format: RequiredMediaFormat | None = None
    min_confirmed_outcomes: int | None = None
    require_indivisible_block: bool = False
    require_scope_language_match: bool = False
    source_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.min_confirmed_outcomes is not None and self.min_confirmed_outcomes < 0:
            raise ConstraintError(
                f"min_confirmed_outcomes must be non-negative, got {self.min_confirmed_outcomes!r}"
            )


@dataclass(frozen=True, slots=True)
class ParsedLimitTerms:
    """Strict, auditable operational clauses extracted from one ``ad_limits.reason``."""

    indivisible_block_usd: Decimal | None
    contribution_per_outcome_usd: Decimal | None
    is_unapproved_or_provisional: bool
    non_transferable: bool
    required_media_format: RequiredMediaFormat | None
    required_cta: str | None
    required_copy_language: str | None
    requires_visual_verification: bool
    raw_reason: str
    parsing_notes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ResolvedAdLimit:
    """Cutoff-safe active ad-limit resolution for one ``(scope_id, ad_id)`` pair."""

    scope_id: str
    ad_id: str
    active_limit: AdLimit | None
    parsed_terms: ParsedLimitTerms | None
    superseded_limit_ids: tuple[str, ...]
    future_effective_limit_ids: tuple[str, ...]
    future_reported_limit_ids: tuple[str, ...]
    conflicts: tuple[ConstraintReason, ...]
    source_ids: tuple[str, ...]
    source_references: tuple[EvidenceReference, ...]

    def to_metric_value_override(self) -> MetricValueOverride | None:
        """Return a validated ``MetricValueOverride`` if approved signed finance terms apply."""
        if self.active_limit is None or self.parsed_terms is None:
            return None
        if self.conflicts or self.parsed_terms.is_unapproved_or_provisional:
            return None
        contribution = self.parsed_terms.contribution_per_outcome_usd
        if contribution is None:
            return None
        return MetricValueOverride(
            outcome_value_usd=contribution,
            incentive_cost_usd=None,
            source_ids=(self.active_limit.limit_id,),
            source_references=self.source_references,
        )


@dataclass(frozen=True, slots=True)
class ScopeConstraintSummary:
    """Structured scope-level eligibility and ceiling facts."""

    scope_id: str
    provenance: Literal["client", "peer"]
    eligible: bool | None
    scope_max_spend_usd: Decimal | None
    budget_usd: Decimal
    effective_scope_ceiling_usd: Decimal
    source_ids: tuple[str, ...]
    source_references: tuple[EvidenceReference, ...]


def parse_ad_limit_reason(limit: AdLimit) -> ParsedLimitTerms:
    """Parse strict, unambiguous operational clauses from an active ``AdLimit.reason``."""
    reason = limit.reason.strip()
    lowered = reason.lower()
    notes: list[str] = []

    is_unapproved = any(marker in lowered for marker in _UNAPPROVED_OR_SUPERSEDED_MARKERS)
    if is_unapproved:
        notes.append("reason_marked_provisional_superseded_or_unapproved")

    non_transferable = any(marker in lowered for marker in _NON_TRANSFERABLE_MARKERS)

    # Indivisible block booking and signed finance terms are only extracted when NOT marked unapproved.
    indivisible_block_usd: Decimal | None = None
    contribution_usd: Decimal | None = None

    block_match = _INDIVISIBLE_BOOKING_RE.search(reason)
    finance_booking_match = _FULL_FINANCE_BOOKING_RE.search(reason)
    contribution_match = _SIGNED_CONTRIBUTION_RE.search(reason)

    if not is_unapproved:
        if block_match is not None:
            indivisible_block_usd = _parse_money(block_match.group(1), limit.limit_id)
            notes.append("parsed_signed_indivisible_block")
        elif finance_booking_match is not None:
            indivisible_block_usd = _parse_money(finance_booking_match.group(1), limit.limit_id)
            notes.append("parsed_signed_full_finance_booking")

        if contribution_match is not None and finance_booking_match is not None:
            contribution_usd = _parse_money(contribution_match.group(1), limit.limit_id)
            notes.append("parsed_signed_contribution_per_outcome")
        elif contribution_match is not None:
            notes.append("ignored_contribution_without_signed_finance_header")
    else:
        if block_match or finance_booking_match or contribution_match:
            notes.append("blocked_terms_due_to_unapproved_or_superseded_status")

    # Deterministic media-format requirements
    required_format: RequiredMediaFormat | None = None
    if not is_unapproved:
        if any(marker in lowered for marker in _TEXT_ONLY_MARKERS):
            required_format = "text_only"
            notes.append("parsed_required_text_only_format")
        elif any(marker in lowered for marker in _VIDEO_REQUIRED_MARKERS):
            required_format = "video"
            notes.append("parsed_required_video_format")
        elif any(marker in lowered for marker in _GALLERY_REQUIRED_MARKERS):
            required_format = "gallery"
            notes.append("parsed_required_gallery_format")
        elif any(marker in lowered for marker in _SINGLE_IMAGE_REQUIRED_MARKERS):
            required_format = "single_image"
            notes.append("parsed_required_single_image_format")

    # Deterministic CTA requirement
    required_cta: str | None = None
    if not is_unapproved:
        cta_candidates: list[str] = []
        for pattern in _CTA_PATTERNS:
            for match in pattern.finditer(reason):
                cta_candidates.append(match.group(1))
        unique_ctas = _dedupe_str([cta.lower() for cta in cta_candidates])
        if len(unique_ctas) == 1:
            required_cta = cta_candidates[0]
            notes.append("parsed_required_cta")
        elif len(unique_ctas) > 1:
            notes.append("ambiguous_multiple_ctas_in_reason")

    # Deterministic body-copy language requirement
    required_copy_lang: str | None = None
    if not is_unapproved:
        lang_candidates: list[str] = []
        for pattern, lang_code in _COPY_LANGUAGE_PATTERNS:
            if pattern.search(reason):
                lang_candidates.append(lang_code)
        unique_langs = _dedupe_str(lang_candidates)
        if len(unique_langs) == 1:
            required_copy_lang = unique_langs[0]
            notes.append("parsed_required_copy_language")
        elif len(unique_langs) > 1:
            notes.append("ambiguous_multiple_copy_languages_in_reason")

    requires_visual = (not is_unapproved) and any(
        marker in lowered for marker in _VISUAL_VERIFICATION_MARKERS
    )
    if requires_visual:
        notes.append("contains_visual_requirement_requiring_media_verification")

    return ParsedLimitTerms(
        indivisible_block_usd=indivisible_block_usd,
        contribution_per_outcome_usd=contribution_usd,
        is_unapproved_or_provisional=is_unapproved,
        non_transferable=non_transferable,
        required_media_format=required_format,
        required_cta=required_cta,
        required_copy_language=required_copy_lang,
        requires_visual_verification=requires_visual,
        raw_reason=reason,
        parsing_notes=tuple(notes),
    )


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
        raise ConstraintProvenanceError(
            f"missing evidence reference for source_type={source_type!r}, "
            f"source_id={source_id!r}, provenance={provenance!r}"
        )
    return (reference,)


def resolve_ad_limit(
    limits: Sequence[AdLimit],
    *,
    scope_id: str,
    ad_id: str,
    as_of: date,
    references: Sequence[EvidenceReference] | None = None,
) -> ResolvedAdLimit:
    """Resolve the active cutoff-safe ``AdLimit`` for one ``(scope_id, ad_id)`` pair."""
    ref_index = _index_references(references)
    active_candidates: list[AdLimit] = []
    future_effective: list[str] = []
    future_reported: list[str] = []

    for limit in limits:
        if limit.scope_id != scope_id:
            raise ConstraintProvenanceError(
                f"ad_limit {limit.limit_id!r} belongs to scope_id={limit.scope_id!r}, "
                f"not scope_id={scope_id!r}"
            )
        if limit.ad_id != ad_id:
            continue
        if limit.reported_on > as_of:
            future_reported.append(limit.limit_id)
            continue
        if limit.effective_on > as_of:
            future_effective.append(limit.limit_id)
            continue
        active_candidates.append(limit)

    # Detect conflicting limits at the exact same (effective_on, reported_on)
    seen_by_key: dict[tuple[date, date], tuple[object, ...]] = {}
    for limit in active_candidates:
        key = (limit.effective_on, limit.reported_on)
        payload = (limit.max_spend_usd, limit.remaining_capacity, limit.reason)
        previous = seen_by_key.get(key)
        if previous is not None and previous != payload:
            raise ConstraintConflictError(
                f"conflicting active ad_limits for scope_id={scope_id!r}, ad_id={ad_id!r} "
                f"at effective_on={limit.effective_on_raw!r}, reported_on={limit.reported_on_raw!r}"
            )
        seen_by_key[key] = payload

    if not active_candidates:
        return ResolvedAdLimit(
            scope_id=scope_id,
            ad_id=ad_id,
            active_limit=None,
            parsed_terms=None,
            superseded_limit_ids=(),
            future_effective_limit_ids=tuple(sorted(future_effective)),
            future_reported_limit_ids=tuple(sorted(future_reported)),
            conflicts=(),
            source_ids=(),
            source_references=(),
        )

    active = max(
        active_candidates,
        key=lambda item: (item.effective_on, item.reported_on, item.limit_id),
    )
    superseded = tuple(
        sorted(item.limit_id for item in active_candidates if item.limit_id != active.limit_id)
    )
    limit_refs = _lookup_ref(ref_index, "ad_limit", active.limit_id, "client")
    parsed = parse_ad_limit_reason(active)

    conflicts: list[ConstraintReason] = []
    if active.max_spend_usd is not None and active.max_spend_usd < 0:
        conflicts.append(
            ConstraintReason(
                code="negative_ad_limit_max_spend",
                category="conflict",
                detail=f"Active limit {active.limit_id} has negative max_spend_usd={active.max_spend_usd}.",
                source_ids=(active.limit_id,),
                source_references=limit_refs,
            )
        )
    if active.remaining_capacity is not None and active.remaining_capacity < 0:
        conflicts.append(
            ConstraintReason(
                code="negative_remaining_capacity",
                category="conflict",
                detail=f"Active limit {active.limit_id} has negative remaining_capacity={active.remaining_capacity}.",
                source_ids=(active.limit_id,),
                source_references=limit_refs,
            )
        )
    if (
        active.remaining_capacity == 0
        and active.max_spend_usd is not None
        and active.max_spend_usd > 0
    ):
        conflicts.append(
            ConstraintReason(
                code="zero_capacity_conflicts_with_positive_spend_cap",
                category="conflict",
                detail=(
                    f"Active limit {active.limit_id} reports remaining_capacity=0 "
                    f"with positive max_spend_usd=${active.max_spend_usd}."
                ),
                source_ids=(active.limit_id,),
                source_references=limit_refs,
            )
        )
    if (
        parsed.indivisible_block_usd is not None
        and active.max_spend_usd is not None
        and parsed.indivisible_block_usd != active.max_spend_usd
    ):
        conflicts.append(
            ConstraintReason(
                code="block_price_conflicts_with_max_spend",
                category="conflict",
                detail=(
                    f"Active limit {active.limit_id} states indivisible block ${parsed.indivisible_block_usd} "
                    f"which conflicts with max_spend_usd=${active.max_spend_usd}."
                ),
                source_ids=(active.limit_id,),
                source_references=limit_refs,
            )
        )
    if parsed.is_unapproved_or_provisional and (
        "not approved for the current booking" in parsed.raw_reason.lower()
    ):
        conflicts.append(
            ConstraintReason(
                code="active_limit_marked_not_approved",
                category="conflict",
                detail=f"Latest active limit {active.limit_id} is explicitly marked not approved for the current booking.",
                source_ids=(active.limit_id,),
                source_references=limit_refs,
            )
        )

    return ResolvedAdLimit(
        scope_id=scope_id,
        ad_id=ad_id,
        active_limit=active,
        parsed_terms=parsed,
        superseded_limit_ids=superseded,
        future_effective_limit_ids=tuple(sorted(future_effective)),
        future_reported_limit_ids=tuple(sorted(future_reported)),
        conflicts=tuple(conflicts),
        source_ids=(active.limit_id,),
        source_references=limit_refs,
    )


def summarize_scope_constraints(
    scope: CaseScope,
    request: MarketingRequest,
    *,
    references: Sequence[EvidenceReference] | None = None,
) -> ScopeConstraintSummary:
    """Compute structured scope ceiling before per-ad limits are applied."""
    ref_index = _index_references(references)
    scope_refs = _lookup_ref(ref_index, "case_scope", scope.scope_id, scope.provenance)
    request_refs = _lookup_ref(ref_index, "marketing_request", request.case_id, "request")

    if request.budget_usd < 0:
        raise ConstraintError(f"case_id={request.case_id!r}: negative budget_usd={request.budget_usd}")
    if scope.max_spend_usd is not None and scope.max_spend_usd < 0:
        raise ConstraintError(f"scope_id={scope.scope_id!r}: negative max_spend_usd={scope.max_spend_usd}")

    if scope.provenance != "client" or scope.eligible is not True or request.budget_usd == 0:
        ceiling = Decimal("0")
    elif scope.max_spend_usd is None:
        ceiling = request.budget_usd
    else:
        ceiling = min(request.budget_usd, scope.max_spend_usd)

    return ScopeConstraintSummary(
        scope_id=scope.scope_id,
        provenance=scope.provenance,
        eligible=scope.eligible,
        scope_max_spend_usd=scope.max_spend_usd,
        budget_usd=request.budget_usd,
        effective_scope_ceiling_usd=ceiling,
        source_ids=_dedupe_str((scope.scope_id, request.case_id)),
        source_references=_dedupe_refs((*scope_refs, *request_refs)),
    )


def extract_finance_value_overrides(
    graph: EvidenceGraph,
) -> dict[str, MetricValueOverride]:
    """Extract validated ``MetricValueOverride`` entries from approved client ``ad_limits``.

    Keys are client ``delivery_id`` values so overrides can be passed directly
    to ``calculate_case_metrics(graph, value_overrides=...)`` without mixing
    delivery boundaries or contaminating peer evidence.
    """
    overrides: dict[str, MetricValueOverride] = {}
    as_of = graph.request.as_of
    for scope_evidence in graph.client.scopes:
        scope = scope_evidence.scope
        if scope.provenance != "client":
            raise ConstraintProvenanceError(
                f"scope_id={scope.scope_id!r} has provenance={scope.provenance!r} inside client branch"
            )
        for delivery_evidence in scope_evidence.deliveries:
            delivery = delivery_evidence.delivery
            if delivery.provenance != "client":
                raise ConstraintProvenanceError(
                    f"delivery_id={delivery.delivery_id!r} has provenance={delivery.provenance!r} "
                    "inside client branch"
                )
            resolved = resolve_ad_limit(
                scope_evidence.ad_limits,
                scope_id=scope.scope_id,
                ad_id=delivery.ad_id,
                as_of=as_of,
                references=graph.references,
            )
            override = resolved.to_metric_value_override()
            if override is not None:
                overrides[delivery.delivery_id] = override
    return overrides
