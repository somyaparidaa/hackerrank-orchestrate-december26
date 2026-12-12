"""Funding eligibility and operational constraint evaluation for campaign pairs.

Combines normalized evidence graphs (HRO 1.4), cutoff-safe delivery metrics
(HRO 2.1), and operational constraints (``constraints.py``) to classify every
campaign ``(scope_id, ad_id)`` pair as:

- ``eligible_supported``: passes all hard structural, operational, creative,
  request-term, and confirmed secondary-limit checks with positive spend room.
- ``eligible_but_unsupported``: structurally eligible with operational room,
  but lacks settled/confirmed primary, secondary, or minimum-outcome support.
- ``ineligible``: blocked by scope/campaign/peer provenance, zero budget/cap/
  capacity, indivisible-block infeasibility, constraint conflict, confirmed
  secondary-limit failure, or explicit format/CTA/language/request mismatch.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields, is_dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Mapping, Sequence

from .constraints import (
    ConstraintProvenanceError,
    ConstraintReason,
    MediaFormat,
    RequestConstraints,
    ResolvedAdLimit,
    ScopeConstraintSummary,
    ad_media_format,
    detect_copy_language,
    extract_finance_value_overrides,
    normalize_language_code,
    resolve_ad_limit,
    summarize_scope_constraints,
)
from .evidence import EvidenceGraph
from .metrics import CaseMetrics, DeliveryMetrics, MetricValueOverride, calculate_case_metrics
from .models import Ad, CaseScope, MarketingRequest
from .provenance import EvidenceReference


EligibilityStatus = Literal["eligible_supported", "eligible_but_unsupported", "ineligible"]

_HARD_REJECTION_CATEGORIES = frozenset(
    {"eligibility", "capacity", "conflict", "creative_rule", "request_term"}
)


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


def _norm_set(values: Sequence[str] | None) -> frozenset[str] | None:
    if values is None:
        return None
    return frozenset(item.strip().lower() for item in values if item.strip())


@dataclass(frozen=True, slots=True)
class CandidateEligibility:
    """Traceable funding eligibility and spend bounds for one ``(scope_id, ad_id)``."""

    scope_id: str
    ad_variant_id: str
    delivery_ids: tuple[str, ...]
    provenance: Literal["client", "peer"]
    status: EligibilityStatus
    can_allocate: bool
    feasible_max_spend_usd: Decimal
    operational_max_spend_usd: Decimal
    min_spend_usd: Decimal
    indivisible_block_usd: Decimal | None
    scope_max_spend_usd: Decimal | None
    ad_limit_max_spend_usd: Decimal | None
    remaining_capacity: int | None
    active_limit_id: str | None
    non_transferable: bool
    binding_constraints: tuple[str, ...]
    copy_language: str | None
    scope_language: str | None
    matches_scope_language: bool | None
    media_format: MediaFormat
    requires_visual_verification: bool
    metric_value_override: MetricValueOverride | None
    rejection_reasons: tuple[ConstraintReason, ...]
    warnings: tuple[ConstraintReason, ...]
    source_ids: tuple[str, ...]
    source_references: tuple[EvidenceReference, ...]

    def to_trace_dict(self) -> dict[str, object]:
        """Return a deterministic JSON-ready eligibility trace."""
        return _to_primitive(self)


@dataclass(frozen=True, slots=True)
class CaseEligibility:
    """Complete, client-isolated funding eligibility evaluation for one case."""

    case_id: str
    campaign_id: str
    as_of: date
    as_of_raw: str
    budget_usd: Decimal
    scope_summaries: tuple[ScopeConstraintSummary, ...]
    candidates: tuple[CandidateEligibility, ...]
    extracted_value_overrides: Mapping[str, MetricValueOverride]

    @property
    def allocatable_candidates(self) -> tuple[CandidateEligibility, ...]:
        """Candidates that may receive funding under all current constraints."""
        return tuple(item for item in self.candidates if item.can_allocate)

    @property
    def eligible_but_unsupported(self) -> tuple[CandidateEligibility, ...]:
        """Structurally eligible candidates lacking settled metric support."""
        return tuple(item for item in self.candidates if item.status == "eligible_but_unsupported")

    @property
    def ineligible_candidates(self) -> tuple[CandidateEligibility, ...]:
        """Candidates disqualified by hard structural, limit, or conflict rules."""
        return tuple(item for item in self.candidates if item.status == "ineligible")

    def for_pair(self, scope_id: str, ad_variant_id: str) -> CandidateEligibility | None:
        """Look up eligibility for one ``(scope_id, ad_variant_id)`` pair."""
        for candidate in self.candidates:
            if candidate.scope_id == scope_id and candidate.ad_variant_id == ad_variant_id:
                return candidate
        return None

    def for_scope(self, scope_id: str) -> tuple[CandidateEligibility, ...]:
        """Return all evaluated candidates attached to one scope."""
        return tuple(candidate for candidate in self.candidates if candidate.scope_id == scope_id)

    def to_trace_dict(self) -> dict[str, object]:
        """Return deterministic JSON-ready trace content."""
        return _to_primitive(self)

    def to_trace_json(self) -> str:
        """Serialize to deterministic compact JSON."""
        return json.dumps(self.to_trace_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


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
        return ()
    return (reference,)


def _check_scope_dimensions(
    scope: CaseScope,
    request_constraints: RequestConstraints,
    scope_refs: tuple[EvidenceReference, ...],
    request_sources: tuple[str, ...],
) -> list[ConstraintReason]:
    reasons: list[ConstraintReason] = []
    checks = (
        ("country", scope.country, _norm_set(request_constraints.allowed_countries)),
        ("region", scope.region, _norm_set(request_constraints.allowed_regions)),
        ("audience", scope.audience, _norm_set(request_constraints.allowed_audiences)),
        ("platform", scope.platform, _norm_set(request_constraints.allowed_platforms)),
        ("channel", scope.channel, _norm_set(request_constraints.allowed_channels)),
        ("device", scope.device, _norm_set(request_constraints.allowed_devices)),
        ("os", scope.os, _norm_set(request_constraints.allowed_os)),
    )
    for field_name, actual, allowed in checks:
        if allowed is None:
            continue
        actual_norm = None if actual is None else actual.strip().lower()
        if actual_norm is None or actual_norm not in allowed:
            reasons.append(
                ConstraintReason(
                    code=f"scope_{field_name}_not_allowed",
                    category="request_term",
                    detail=(
                        f"Scope {scope.scope_id} {field_name}={actual!r} is outside "
                        f"allowed values {sorted(allowed)}."
                    ),
                    source_ids=_dedupe_str((scope.scope_id, *request_sources)),
                    source_references=scope_refs,
                )
            )
    excluded_regions = _norm_set(request_constraints.excluded_regions)
    if excluded_regions is not None and scope.region is not None:
        if scope.region.strip().lower() in excluded_regions:
            reasons.append(
                ConstraintReason(
                    code="scope_region_excluded",
                    category="request_term",
                    detail=(
                        f"Scope {scope.scope_id} region={scope.region!r} is explicitly "
                        f"excluded by request terms {sorted(excluded_regions)}."
                    ),
                    source_ids=_dedupe_str((scope.scope_id, *request_sources)),
                    source_references=scope_refs,
                )
            )
    if request_constraints.allowed_languages is not None:
        allowed_raw = _norm_set(request_constraints.allowed_languages)
        allowed_base = {
            normalize_language_code(item)
            for item in request_constraints.allowed_languages
            if normalize_language_code(item)
        }
        scope_lang_raw = None if scope.language is None else scope.language.strip().lower()
        scope_lang_base = normalize_language_code(scope.language)
        assert allowed_raw is not None
        if scope_lang_raw is None or (
            scope_lang_raw not in allowed_raw and scope_lang_base not in allowed_base
        ):
            reasons.append(
                ConstraintReason(
                    code="scope_language_not_allowed",
                    category="request_term",
                    detail=(
                        f"Scope {scope.scope_id} language={scope.language!r} is outside "
                        f"allowed languages {list(request_constraints.allowed_languages)}."
                    ),
                    source_ids=_dedupe_str((scope.scope_id, *request_sources)),
                    source_references=scope_refs,
                )
            )
    return reasons


def evaluate_candidate_eligibility(
    *,
    request: MarketingRequest,
    scope: CaseScope,
    ad: Ad,
    delivery_metrics: Sequence[DeliveryMetrics],
    resolved_limit: ResolvedAdLimit | None = None,
    request_constraints: RequestConstraints | None = None,
    references: Sequence[EvidenceReference] | None = None,
) -> CandidateEligibility:
    """Evaluate funding eligibility and spend room for one ``(scope, ad)`` pair."""
    ref_index = _index_references(references)
    scope_refs = _lookup_ref(ref_index, "case_scope", scope.scope_id, scope.provenance)
    ad_refs = _lookup_ref(ref_index, "ad", ad.ad_id, ad.ad_source)
    request_refs = _lookup_ref(ref_index, "marketing_request", request.case_id, "request")

    scope_summary = summarize_scope_constraints(scope, request, references=references)
    req_terms = request_constraints or RequestConstraints()
    req_term_sources = _dedupe_str((request.case_id, *req_terms.source_ids))

    rejections: list[ConstraintReason] = []
    warnings: list[ConstraintReason] = []
    source_ids: list[str] = [request.case_id, scope.scope_id, ad.ad_id]
    source_refs: list[EvidenceReference] = [*request_refs, *scope_refs, *ad_refs]

    # 1. Structured provenance, campaign, and scope eligibility checks (FIRST)
    if scope.provenance != "client" or ad.ad_source != "campaign":
        rejections.append(
            ConstraintReason(
                code="peer_evidence_not_fundable",
                category="eligibility",
                detail=(
                    f"Peer records (scope provenance={scope.provenance!r}, "
                    f"ad_source={ad.ad_source!r}) cannot receive client funding."
                ),
                source_ids=_dedupe_str((scope.scope_id, ad.ad_id)),
                source_references=_dedupe_refs((*scope_refs, *ad_refs)),
            )
        )
    if ad.campaign_id != request.campaign_id:
        rejections.append(
            ConstraintReason(
                code="campaign_id_mismatch",
                category="eligibility",
                detail=(
                    f"Ad {ad.ad_id} belongs to campaign_id={ad.campaign_id!r}, "
                    f"not request campaign_id={request.campaign_id!r}."
                ),
                source_ids=_dedupe_str((ad.ad_id, request.case_id)),
                source_references=_dedupe_refs((*ad_refs, *request_refs)),
            )
        )
    if scope.case_id is not None and scope.case_id != request.case_id:
        rejections.append(
            ConstraintReason(
                code="scope_case_id_mismatch",
                category="eligibility",
                detail=(
                    f"Scope {scope.scope_id} belongs to case_id={scope.case_id!r}, "
                    f"not request case_id={request.case_id!r}."
                ),
                source_ids=_dedupe_str((scope.scope_id, request.case_id)),
                source_references=_dedupe_refs((*scope_refs, *request_refs)),
            )
        )
    if scope.eligible is not True:
        code = "scope_ineligible" if scope.eligible is False else "scope_eligibility_unknown"
        rejections.append(
            ConstraintReason(
                code=code,
                category="eligibility",
                detail=f"Scope {scope.scope_id} has eligible={scope.eligible!r}.",
                source_ids=(scope.scope_id,),
                source_references=scope_refs,
            )
        )

    # 2. Structured budget, scope cap, active ad-limit, capacity, and block checks
    if request.budget_usd == 0:
        rejections.append(
            ConstraintReason(
                code="budget_zero",
                category="capacity",
                detail=f"Request {request.case_id} has $0 remaining budget.",
                source_ids=(request.case_id,),
                source_references=request_refs,
            )
        )
    if scope.max_spend_usd is not None and scope.max_spend_usd == 0:
        rejections.append(
            ConstraintReason(
                code="scope_cap_zero",
                category="capacity",
                detail=f"Scope {scope.scope_id} is closed with max_spend_usd=$0.",
                source_ids=(scope.scope_id,),
                source_references=scope_refs,
            )
        )

    active_limit = resolved_limit.active_limit if resolved_limit is not None else None
    parsed_terms = resolved_limit.parsed_terms if resolved_limit is not None else None
    limit_refs = resolved_limit.source_references if resolved_limit is not None else ()
    if resolved_limit is not None:
        source_ids.extend(resolved_limit.source_ids)
        source_refs.extend(resolved_limit.source_references)
        if resolved_limit.future_effective_limit_ids:
            warnings.append(
                ConstraintReason(
                    code="future_effective_limit_present",
                    category="advisory",
                    detail=(
                        f"Future-effective limits {list(resolved_limit.future_effective_limit_ids)} "
                        f"are not active at as_of={request.as_of.isoformat()}."
                    ),
                    source_ids=resolved_limit.future_effective_limit_ids,
                )
            )
        if resolved_limit.future_reported_limit_ids:
            warnings.append(
                ConstraintReason(
                    code="future_reported_limit_excluded",
                    category="advisory",
                    detail=(
                        f"Future-reported limits {list(resolved_limit.future_reported_limit_ids)} "
                        f"were excluded by as_of={request.as_of.isoformat()}."
                    ),
                    source_ids=resolved_limit.future_reported_limit_ids,
                )
            )
        rejections.extend(resolved_limit.conflicts)

    ad_limit_cap: Decimal | None = active_limit.max_spend_usd if active_limit is not None else None
    remaining_capacity: int | None = (
        active_limit.remaining_capacity if active_limit is not None else None
    )
    if active_limit is not None:
        if active_limit.remaining_capacity == 0:
            rejections.append(
                ConstraintReason(
                    code="remaining_capacity_zero",
                    category="capacity",
                    detail=f"Active limit {active_limit.limit_id} reports 0 remaining capacity: {active_limit.reason}",
                    source_ids=(active_limit.limit_id,),
                    source_references=limit_refs,
                )
            )
        if active_limit.max_spend_usd is not None and active_limit.max_spend_usd == 0:
            rejections.append(
                ConstraintReason(
                    code="ad_limit_cap_zero",
                    category="capacity",
                    detail=f"Active limit {active_limit.limit_id} caps spend at $0: {active_limit.reason}",
                    source_ids=(active_limit.limit_id,),
                    source_references=limit_refs,
                )
            )

    # Compute operational cap room from structured numeric ceilings
    caps: list[tuple[str, Decimal]] = [("request_budget", request.budget_usd)]
    if scope.max_spend_usd is not None:
        caps.append(("scope_cap", scope.max_spend_usd))
    if ad_limit_cap is not None and ad_limit_cap >= 0:
        caps.append(("ad_limit_cap", ad_limit_cap))

    has_operational_hard_block = any(
        reason.category in {"eligibility", "capacity", "conflict"} for reason in rejections
    )
    if has_operational_hard_block:
        operational_max = Decimal("0")
        binding_constraints = tuple(
            sorted({reason.code for reason in rejections if reason.category in {"eligibility", "capacity", "conflict"}})
        )
    else:
        operational_max = min(amount for _, amount in caps)
        binding_constraints = tuple(
            sorted(name for name, amount in caps if amount == operational_max)
        )

    # Indivisible block booking check
    indivisible_block_usd = parsed_terms.indivisible_block_usd if parsed_terms is not None else None
    min_spend_usd = Decimal("0")
    if indivisible_block_usd is not None:
        if indivisible_block_usd == 0:
            rejections.append(
                ConstraintReason(
                    code="indivisible_block_zero",
                    category="conflict",
                    detail=f"Active limit {active_limit.limit_id if active_limit else ''} declares a $0 indivisible block.",
                    source_ids=(active_limit.limit_id,) if active_limit else (),
                    source_references=limit_refs,
                )
            )
            operational_max = Decimal("0")
        elif operational_max < indivisible_block_usd:
            rejections.append(
                ConstraintReason(
                    code="indivisible_block_exceeds_available_room",
                    category="capacity",
                    detail=(
                        f"Indivisible booking block ${indivisible_block_usd} exceeds "
                        f"available operational room ${operational_max}."
                    ),
                    source_ids=_dedupe_str(
                        (
                            active_limit.limit_id if active_limit else "",
                            scope.scope_id,
                            request.case_id,
                        )
                    ),
                    source_references=_dedupe_refs((*limit_refs, *scope_refs, *request_refs)),
                )
            )
            operational_max = Decimal("0")
            binding_constraints = ("indivisible_block_infeasible",)
        else:
            min_spend_usd = indivisible_block_usd
            operational_max = min(operational_max, indivisible_block_usd)
            binding_constraints = _dedupe_str((*binding_constraints, "indivisible_block"))
    elif req_terms.require_indivisible_block:
        rejections.append(
            ConstraintReason(
                code="missing_signed_indivisible_block",
                category="request_term",
                detail="Request requires an indivisible signed booking block, but none is active for this candidate.",
                source_ids=_dedupe_str((scope.scope_id, ad.ad_id, *req_term_sources)),
                source_references=_dedupe_refs((*scope_refs, *ad_refs, *request_refs)),
            )
        )
        operational_max = Decimal("0")

    # 3. Scope dimensions, language, media format, CTA, and visual flags
    rejections.extend(_check_scope_dimensions(scope, req_terms, scope_refs, req_term_sources))

    copy_lang = detect_copy_language(ad.ad_copy)
    scope_lang = normalize_language_code(scope.language)
    matches_scope_lang: bool | None
    if copy_lang is None or copy_lang == "unknown" or scope_lang is None:
        matches_scope_lang = None
    else:
        matches_scope_lang = copy_lang == scope_lang

    if matches_scope_lang is False:
        if req_terms.require_scope_language_match:
            rejections.append(
                ConstraintReason(
                    code="copy_language_mismatch_with_scope",
                    category="request_term",
                    detail=(
                        f"Ad {ad.ad_id} copy language ({copy_lang!r}) does not match "
                        f"scope {scope.scope_id} language ({scope.language!r})."
                    ),
                    source_ids=_dedupe_str((ad.ad_id, scope.scope_id, *req_term_sources)),
                    source_references=_dedupe_refs((*ad_refs, *scope_refs)),
                )
            )
        else:
            warnings.append(
                ConstraintReason(
                    code="copy_language_differs_from_scope_language",
                    category="advisory",
                    detail=(
                        f"Ad {ad.ad_id} copy language ({copy_lang!r}) differs from "
                        f"scope {scope.scope_id} language ({scope.language!r}); "
                        "check whether a language test or copy-language restriction applies."
                    ),
                    source_ids=_dedupe_str((ad.ad_id, scope.scope_id)),
                    source_references=_dedupe_refs((*ad_refs, *scope_refs)),
                )
            )

    limit_req_lang = parsed_terms.required_copy_language if parsed_terms is not None else None
    req_copy_langs = (
        tuple(normalize_language_code(item) or item.lower() for item in req_terms.required_copy_languages)
        if req_terms.required_copy_languages is not None
        else None
    )
    if limit_req_lang is not None and req_copy_langs is not None and limit_req_lang not in req_copy_langs:
        rejections.append(
            ConstraintReason(
                code="conflicting_required_copy_language",
                category="conflict",
                detail=(
                    f"Active limit requires copy language {limit_req_lang!r} while request terms "
                    f"require one of {list(req_copy_langs)}."
                ),
                source_ids=_dedupe_str(
                    (active_limit.limit_id if active_limit else "", *req_term_sources)
                ),
                source_references=_dedupe_refs((*limit_refs, *request_refs)),
            )
        )
    if limit_req_lang is not None and copy_lang != limit_req_lang:
        rejections.append(
            ConstraintReason(
                code="ad_copy_language_violates_limit_term",
                category="creative_rule",
                detail=(
                    f"Active limit {active_limit.limit_id if active_limit else ''} requires "
                    f"copy language {limit_req_lang!r}, but ad {ad.ad_id} copy is {copy_lang!r}."
                ),
                source_ids=_dedupe_str((active_limit.limit_id if active_limit else "", ad.ad_id)),
                source_references=_dedupe_refs((*limit_refs, *ad_refs)),
            )
        )
    if req_copy_langs is not None and copy_lang not in req_copy_langs:
        rejections.append(
            ConstraintReason(
                code="ad_copy_language_violates_request_term",
                category="request_term",
                detail=(
                    f"Request terms require copy language in {list(req_copy_langs)}, "
                    f"but ad {ad.ad_id} copy is {copy_lang!r}."
                ),
                source_ids=_dedupe_str((ad.ad_id, *req_term_sources)),
                source_references=_dedupe_refs((*ad_refs, *request_refs)),
            )
        )

    media_fmt = ad_media_format(ad)
    limit_req_fmt = parsed_terms.required_media_format if parsed_terms is not None else None
    req_fmt = req_terms.required_media_format
    if limit_req_fmt is not None and req_fmt is not None and limit_req_fmt != req_fmt:
        rejections.append(
            ConstraintReason(
                code="conflicting_required_media_format",
                category="conflict",
                detail=f"Active limit requires {limit_req_fmt!r} while request terms require {req_fmt!r}.",
                source_ids=_dedupe_str((active_limit.limit_id if active_limit else "", *req_term_sources)),
                source_references=_dedupe_refs((*limit_refs, *request_refs)),
            )
        )
    effective_req_fmt = limit_req_fmt or req_fmt
    if effective_req_fmt is not None and media_fmt != effective_req_fmt:
        src = (
            _dedupe_str((active_limit.limit_id if active_limit else "", ad.ad_id))
            if limit_req_fmt is not None
            else _dedupe_str((ad.ad_id, *req_term_sources))
        )
        rejections.append(
            ConstraintReason(
                code="media_format_mismatch",
                category="creative_rule" if limit_req_fmt is not None else "request_term",
                detail=(
                    f"Placement requires media format {effective_req_fmt!r}, "
                    f"but ad {ad.ad_id} has format {media_fmt!r}."
                ),
                source_ids=src,
                source_references=_dedupe_refs((*limit_refs, *ad_refs)),
            )
        )

    limit_req_cta = parsed_terms.required_cta if parsed_terms is not None else None
    req_cta = req_terms.required_cta
    if (
        limit_req_cta is not None
        and req_cta is not None
        and limit_req_cta.strip().lower() != req_cta.strip().lower()
    ):
        rejections.append(
            ConstraintReason(
                code="conflicting_required_cta",
                category="conflict",
                detail=f"Active limit requires CTA {limit_req_cta!r} while request terms require {req_cta!r}.",
                source_ids=_dedupe_str((active_limit.limit_id if active_limit else "", *req_term_sources)),
                source_references=_dedupe_refs((*limit_refs, *request_refs)),
            )
        )
    effective_req_cta = limit_req_cta or req_cta
    if effective_req_cta is not None:
        actual_cta = (ad.cta or "").strip()
        if actual_cta.lower() != effective_req_cta.strip().lower():
            src = (
                _dedupe_str((active_limit.limit_id if active_limit else "", ad.ad_id))
                if limit_req_cta is not None
                else _dedupe_str((ad.ad_id, *req_term_sources))
            )
            rejections.append(
                ConstraintReason(
                    code="cta_mismatch",
                    category="creative_rule" if limit_req_cta is not None else "request_term",
                    detail=(
                        f"Placement requires CTA {effective_req_cta!r}, "
                        f"but ad {ad.ad_id} has CTA {ad.cta!r}."
                    ),
                    source_ids=src,
                    source_references=_dedupe_refs((*limit_refs, *ad_refs)),
                )
            )

    requires_visual = bool(parsed_terms is not None and parsed_terms.requires_visual_verification)
    if requires_visual and active_limit is not None:
        warnings.append(
            ConstraintReason(
                code="unverified_visual_requirement",
                category="advisory",
                detail=(
                    f"Active limit {active_limit.limit_id} includes a visual/media condition "
                    f"that cannot be verified from structured metadata alone: {active_limit.reason}"
                ),
                source_ids=(active_limit.limit_id, ad.ad_id),
                source_references=_dedupe_refs((*limit_refs, *ad_refs)),
            )
        )

    # 4. Evidence & metric support checks (from HRO 2.1 DeliveryMetrics)
    sorted_metrics = tuple(sorted(delivery_metrics, key=lambda item: item.delivery_id))
    delivery_ids = tuple(item.delivery_id for item in sorted_metrics)

    for item in sorted_metrics:
        if item.scope_id != scope.scope_id or item.ad_variant_id != ad.ad_id:
            raise ConstraintProvenanceError(
                f"delivery_metrics {item.delivery_id!r} for ({item.scope_id!r}, {item.ad_variant_id!r}) "
                f"does not match candidate ({scope.scope_id!r}, {ad.ad_id!r})"
            )
        source_ids.append(item.delivery_id)
        source_ids.extend(item.primary.calculation.source_ids)
        source_ids.extend(item.secondary.calculation.source_ids)
        source_refs.extend(item.primary.calculation.source_references)
        source_refs.extend(item.secondary.calculation.source_references)

    if not sorted_metrics:
        rejections.append(
            ConstraintReason(
                code="no_historical_delivery_evidence",
                category="evidence_support",
                detail=f"No cutoff-eligible historical deliveries exist for ({scope.scope_id}, {ad.ad_id}).",
                source_ids=(scope.scope_id, ad.ad_id),
                source_references=_dedupe_refs((*scope_refs, *ad_refs)),
            )
        )
    else:
        if len(sorted_metrics) > 1:
            warnings.append(
                ConstraintReason(
                    code="multi_delivery_pair_unpooled",
                    category="advisory",
                    detail=(
                        f"Pair ({scope.scope_id}, {ad.ad_id}) spans multiple deliveries "
                        f"{list(delivery_ids)}; arm pooling is evaluated in HRO 2.3."
                    ),
                    source_ids=delivery_ids,
                )
            )
        for item in sorted_metrics:
            # Secondary metric check: confirmed failure -> ineligible; pending/unavailable -> unsupported
            if item.secondary.status == "confirmed" and item.secondary.meets_limit is False:
                rejections.append(
                    ConstraintReason(
                        code="secondary_limit_failed",
                        category="eligibility",
                        detail=(
                            f"Delivery {item.delivery_id} failed {item.secondary.name}: "
                            f"{item.secondary.value}% does not satisfy "
                            f"{item.secondary.operator} {item.secondary.limit_pct}%."
                        ),
                        source_ids=_dedupe_str((item.delivery_id, *item.secondary.calculation.source_ids)),
                        source_references=item.secondary.calculation.source_references,
                    )
                )
            elif item.secondary.status == "pending":
                rejections.append(
                    ConstraintReason(
                        code="secondary_metric_pending",
                        category="evidence_support",
                        detail=(
                            f"Delivery {item.delivery_id} {item.secondary.name} is pending"
                            + (
                                f" (expected {item.secondary.settles_on_raw})."
                                if item.secondary.settles_on_raw
                                else "."
                            )
                        ),
                        source_ids=_dedupe_str((item.delivery_id, *item.secondary.calculation.source_ids)),
                        source_references=item.secondary.calculation.source_references,
                    )
                )
            elif item.secondary.status != "confirmed" or item.secondary.meets_limit is None:
                rejections.append(
                    ConstraintReason(
                        code="secondary_metric_unavailable",
                        category="evidence_support",
                        detail=f"Delivery {item.delivery_id} {item.secondary.name} is {item.secondary.status}.",
                        source_ids=_dedupe_str((item.delivery_id, *item.secondary.calculation.source_ids)),
                        source_references=item.secondary.calculation.source_references,
                    )
                )

            # Primary metric check: pending/unavailable/partial -> eligible_but_unsupported
            if item.primary.status == "pending":
                rejections.append(
                    ConstraintReason(
                        code="primary_metric_pending",
                        category="evidence_support",
                        detail=(
                            f"Delivery {item.delivery_id} {item.primary.name} is pending"
                            + (
                                f" (expected {item.qualifying_outcomes_settles_on_raw})."
                                if item.qualifying_outcomes_settles_on_raw
                                else "."
                            )
                        ),
                        source_ids=_dedupe_str((item.delivery_id, *item.primary.calculation.source_ids)),
                        source_references=item.primary.calculation.source_references,
                    )
                )
            elif item.primary.status != "confirmed":
                if (
                    "missing_outcome_value_usd" in item.primary.calculation.diagnostics
                    and resolved_limit is not None
                    and resolved_limit.to_metric_value_override() is not None
                ):
                    warnings.append(
                        ConstraintReason(
                            code="unused_finance_override_available",
                            category="advisory",
                            detail=(
                                f"Approved finance limit {resolved_limit.active_limit.limit_id if resolved_limit.active_limit else ''} "
                                f"provides contribution terms not applied to supplied metrics for {item.delivery_id}."
                            ),
                            source_ids=_dedupe_str((item.delivery_id, *resolved_limit.source_ids)),
                            source_references=resolved_limit.source_references,
                        )
                    )
                rejections.append(
                    ConstraintReason(
                        code=f"primary_metric_{item.primary.status}",
                        category="evidence_support",
                        detail=(
                            f"Delivery {item.delivery_id} {item.primary.name} has status "
                            f"{item.primary.status!r} ({', '.join(item.primary.calculation.diagnostics) or 'no value'})."
                        ),
                        source_ids=_dedupe_str((item.delivery_id, *item.primary.calculation.source_ids)),
                        source_references=item.primary.calculation.source_references,
                    )
                )

            # Minimum confirmed outcomes check (if requested)
            if req_terms.min_confirmed_outcomes is not None:
                if (
                    item.qualifying_outcomes_status != "confirmed"
                    or item.qualifying_outcomes is None
                    or item.qualifying_outcomes < req_terms.min_confirmed_outcomes
                ):
                    rejections.append(
                        ConstraintReason(
                            code="insufficient_confirmed_outcomes",
                            category="evidence_support",
                            detail=(
                                f"Delivery {item.delivery_id} has {item.qualifying_outcomes} "
                                f"({item.qualifying_outcomes_status}) outcomes, below minimum "
                                f"{req_terms.min_confirmed_outcomes}."
                            ),
                            source_ids=_dedupe_str(
                                (item.delivery_id, *item.primary.calculation.source_ids, *req_term_sources)
                            ),
                            source_references=item.primary.calculation.source_references,
                        )
                    )

    # 5. Classify status cleanly: ineligible vs eligible_but_unsupported vs eligible_supported
    has_hard_rejection = any(reason.category in _HARD_REJECTION_CATEGORIES for reason in rejections)
    has_support_gap = any(reason.category == "evidence_support" for reason in rejections)

    if has_hard_rejection or operational_max <= 0:
        status: EligibilityStatus = "ineligible"
        can_allocate = False
        feasible_max = Decimal("0")
        if has_hard_rejection:
            operational_max = Decimal("0")
    elif has_support_gap:
        status = "eligible_but_unsupported"
        can_allocate = False
        feasible_max = Decimal("0")
    else:
        status = "eligible_supported"
        can_allocate = True
        feasible_max = operational_max

    return CandidateEligibility(
        scope_id=scope.scope_id,
        ad_variant_id=ad.ad_id,
        delivery_ids=delivery_ids,
        provenance=scope.provenance,
        status=status,
        can_allocate=can_allocate,
        feasible_max_spend_usd=feasible_max,
        operational_max_spend_usd=operational_max,
        min_spend_usd=min_spend_usd,
        indivisible_block_usd=indivisible_block_usd,
        scope_max_spend_usd=scope_summary.scope_max_spend_usd,
        ad_limit_max_spend_usd=ad_limit_cap,
        remaining_capacity=remaining_capacity,
        active_limit_id=active_limit.limit_id if active_limit is not None else None,
        non_transferable=bool(parsed_terms.non_transferable) if parsed_terms is not None else False,
        binding_constraints=binding_constraints,
        copy_language=copy_lang,
        scope_language=scope_lang,
        matches_scope_language=matches_scope_lang,
        media_format=media_fmt,
        requires_visual_verification=requires_visual,
        metric_value_override=resolved_limit.to_metric_value_override() if resolved_limit else None,
        rejection_reasons=tuple(rejections),
        warnings=tuple(warnings),
        source_ids=_dedupe_str(source_ids),
        source_references=_dedupe_refs(source_refs),
    )


class EligibilityEvaluator:
    """Evaluate funding eligibility for all client ``(scope, ad)`` pairs in a graph."""

    def evaluate(
        self,
        graph: EvidenceGraph,
        *,
        case_metrics: CaseMetrics | None = None,
        request_constraints: RequestConstraints | None = None,
        include_undelivered_campaign_ads: bool = False,
    ) -> CaseEligibility:
        """Return immutable, client-only eligibility decisions with full provenance.

        If ``case_metrics`` is omitted, validated ``MetricValueOverride`` entries
        extracted from approved active ``ad_limits`` are passed directly into
        HRO 2.1's ``calculate_case_metrics`` without duplicating metric math.
        """
        request = graph.request
        extracted_overrides = extract_finance_value_overrides(graph)
        metrics = (
            case_metrics
            if case_metrics is not None
            else calculate_case_metrics(
                graph,
                include_peer=False,
                value_overrides=extracted_overrides or None,
            )
        )
        if metrics.case_id != request.case_id:
            raise ConstraintProvenanceError(
                f"case_metrics.case_id={metrics.case_id!r} does not match "
                f"graph.request.case_id={request.case_id!r}"
            )

        metrics_by_pair: dict[tuple[str, str], list[DeliveryMetrics]] = {}
        for item in metrics.client_metrics:
            metrics_by_pair.setdefault((item.scope_id, item.ad_variant_id), []).append(item)

        ads_by_id = {ad.ad_id: ad for ad in graph.client.ads}
        for ad in graph.client.ads:
            if ad.ad_source != "campaign" or ad.campaign_id != request.campaign_id:
                raise ConstraintProvenanceError(
                    f"client branch ad {ad.ad_id!r} has ad_source={ad.ad_source!r}, "
                    f"campaign_id={ad.campaign_id!r} (expected campaign / {request.campaign_id!r})"
                )

        scope_summaries: list[ScopeConstraintSummary] = []
        candidates: list[CandidateEligibility] = []

        for scope_evidence in graph.client.scopes:
            scope = scope_evidence.scope
            if scope.provenance != "client":
                raise ConstraintProvenanceError(
                    f"scope_id={scope.scope_id!r} has provenance={scope.provenance!r} inside client branch"
                )
            scope_summaries.append(
                summarize_scope_constraints(scope, request, references=graph.references)
            )

            delivered_ad_ids = {de.delivery.ad_id for de in scope_evidence.deliveries}
            limited_ad_ids = {limit.ad_id for limit in scope_evidence.ad_limits}
            ad_ids_for_scope = delivered_ad_ids | limited_ad_ids
            if include_undelivered_campaign_ads:
                ad_ids_for_scope |= set(ads_by_id)

            for ad_id in sorted(ad_ids_for_scope):
                ad = ads_by_id.get(ad_id)
                if ad is None:
                    raise ConstraintProvenanceError(
                        f"scope_id={scope.scope_id!r} references unknown client ad_id={ad_id!r}"
                    )
                resolved_limit = resolve_ad_limit(
                    scope_evidence.ad_limits,
                    scope_id=scope.scope_id,
                    ad_id=ad_id,
                    as_of=request.as_of,
                    references=graph.references,
                )
                candidates.append(
                    evaluate_candidate_eligibility(
                        request=request,
                        scope=scope,
                        ad=ad,
                        delivery_metrics=metrics_by_pair.get((scope.scope_id, ad_id), ()),
                        resolved_limit=resolved_limit,
                        request_constraints=request_constraints,
                        references=graph.references,
                    )
                )

        ordered_candidates = tuple(
            sorted(candidates, key=lambda item: (item.scope_id, item.ad_variant_id))
        )
        ordered_summaries = tuple(sorted(scope_summaries, key=lambda item: item.scope_id))
        return CaseEligibility(
            case_id=request.case_id,
            campaign_id=request.campaign_id,
            as_of=request.as_of,
            as_of_raw=request.as_of.isoformat(),
            budget_usd=request.budget_usd,
            scope_summaries=ordered_summaries,
            candidates=ordered_candidates,
            extracted_value_overrides=MappingProxyType(dict(extracted_overrides)),
        )


def evaluate_case_eligibility(
    graph: EvidenceGraph,
    *,
    case_metrics: CaseMetrics | None = None,
    request_constraints: RequestConstraints | None = None,
    include_undelivered_campaign_ads: bool = False,
) -> CaseEligibility:
    """Convenience entry point for cutoff-safe client funding eligibility."""
    return EligibilityEvaluator().evaluate(
        graph,
        case_metrics=case_metrics,
        request_constraints=request_constraints,
        include_undelivered_campaign_ads=include_undelivered_campaign_ads,
    )
