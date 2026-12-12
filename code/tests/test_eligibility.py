"""Unit and real-data tests for funding eligibility and operational constraints."""

from __future__ import annotations

import csv
import json
import sys
import unittest
from dataclasses import FrozenInstanceError
from datetime import date
from decimal import Decimal
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from hro.briefs import load_campaign_briefs  # noqa: E402
from hro.config import create_config  # noqa: E402
from hro.constraints import (  # noqa: E402
    ConstraintConflictError,
    ConstraintProvenanceError,
    RequestConstraints,
    ad_media_format,
    detect_copy_language,
    extract_finance_value_overrides,
    normalize_language_code,
    parse_ad_limit_reason,
    resolve_ad_limit,
)
from hro.eligibility import (  # noqa: E402
    evaluate_candidate_eligibility,
    evaluate_case_eligibility,
)
from hro.evidence import (  # noqa: E402
    ClientEvidence,
    DeliveryEvidence,
    EvidenceGraph,
    ScopeEvidence,
    _references_for_graph,
    build_evidence_graph,
)
from hro.io import load_marketing_requests  # noqa: E402
from hro.metrics import calculate_case_metrics, calculate_delivery_metrics  # noqa: E402
from hro.models import AdLimit  # noqa: E402
from hro.repository import EvidenceRepository  # noqa: E402
from test_evidence import fixture_brief  # noqa: E402
from test_metrics import (  # noqa: E402
    _make_ad,
    _make_delivery,
    _make_outcome,
    _make_request,
    _make_scope,
    _make_secondary,
)


def _make_limit(**overrides: object) -> AdLimit:
    eff = overrides.get("effective_on", date(2026, 6, 8))
    rep = overrides.get("reported_on", date(2026, 6, 8))
    assert isinstance(eff, date) and isinstance(rep, date)
    base = dict(
        limit_id="lim_u1",
        scope_id="scope_u1",
        ad_id="ad_u1",
        max_spend_usd=Decimal("55"),
        remaining_capacity=None,
        effective_on=eff,
        effective_on_raw=eff.isoformat(),
        reported_on=rep,
        reported_on_raw=rep.isoformat(),
        reason="Current signed spend clearance for this placement.",
    )
    base.update(overrides)
    return AdLimit(**base)  # type: ignore[arg-type]


def _confirmed_metrics(request=None, scope=None, ad=None, **delivery_kw):
    req = request or _make_request()
    sc = scope or _make_scope()
    ad_rec = ad or _make_ad()
    de = DeliveryEvidence(
        delivery=_make_delivery(scope_id=sc.scope_id, ad_id=ad_rec.ad_id, **delivery_kw),
        ad=ad_rec,
        outcome_reports=(_make_outcome(count=15),),
        secondary_reports=(_make_secondary(numerator=1, denominator=25),),  # 4% <= 10%
        ab_assignments=(),
        video_segments=(),
    )
    return calculate_delivery_metrics(de, req, sc)


class ConstraintsAndLimitsUnitTests(unittest.TestCase):
    def test_scope_ad_and_budget_caps_and_zero_blocks(self) -> None:
        req = _make_request(budget_usd=Decimal("180"))
        sc = _make_scope(max_spend_usd=Decimal("70"))
        ad = _make_ad()
        dm = _confirmed_metrics(req, sc, ad)

        # Ad limit binds below scope cap
        lim = resolve_ad_limit((_make_limit(max_spend_usd=Decimal("55")),), scope_id=sc.scope_id, ad_id=ad.ad_id, as_of=req.as_of)
        cand = evaluate_candidate_eligibility(
            request=req, scope=sc, ad=ad, delivery_metrics=(dm,), resolved_limit=lim
        )
        self.assertEqual(cand.status, "eligible_supported")
        self.assertTrue(cand.can_allocate)
        self.assertEqual(cand.feasible_max_spend_usd, Decimal("55"))
        self.assertEqual(cand.binding_constraints, ("ad_limit_cap",))

        # Scope cap binds when no ad limit
        cand_scope = evaluate_candidate_eligibility(
            request=req, scope=sc, ad=ad, delivery_metrics=(dm,), resolved_limit=None
        )
        self.assertEqual(cand_scope.feasible_max_spend_usd, Decimal("70"))
        self.assertEqual(cand_scope.binding_constraints, ("scope_cap",))

        # Uncapped scope (max_spend_usd=None) is bounded by request budget
        sc_uncapped = _make_scope(max_spend_usd=None)
        dm_uncapped = _confirmed_metrics(req, sc_uncapped, ad)
        cand_uncapped = evaluate_candidate_eligibility(
            request=req, scope=sc_uncapped, ad=ad, delivery_metrics=(dm_uncapped,)
        )
        self.assertEqual(cand_uncapped.feasible_max_spend_usd, Decimal("180"))
        self.assertEqual(cand_uncapped.binding_constraints, ("request_budget",))

        # Closed scope (max_spend_usd=0), $0 ad limit, and $0 budget are ineligible
        sc_closed = _make_scope(max_spend_usd=Decimal("0"))
        cand_closed = evaluate_candidate_eligibility(
            request=req, scope=sc_closed, ad=ad, delivery_metrics=(_confirmed_metrics(req, sc_closed, ad),)
        )
        self.assertEqual(cand_closed.status, "ineligible")
        self.assertFalse(cand_closed.can_allocate)
        self.assertEqual(cand_closed.feasible_max_spend_usd, Decimal("0"))
        self.assertIn("scope_cap_zero", {r.code for r in cand_closed.rejection_reasons})

        lim_zero = resolve_ad_limit(
            (_make_limit(max_spend_usd=Decimal("0"), remaining_capacity=0, reason="Dealer closed."),),
            scope_id=sc.scope_id,
            ad_id=ad.ad_id,
            as_of=req.as_of,
        )
        cand_lim_zero = evaluate_candidate_eligibility(
            request=req, scope=sc, ad=ad, delivery_metrics=(dm,), resolved_limit=lim_zero
        )
        self.assertEqual(cand_lim_zero.status, "ineligible")
        self.assertEqual(cand_lim_zero.feasible_max_spend_usd, Decimal("0"))
        self.assertTrue({"ad_limit_cap_zero", "remaining_capacity_zero"}.issubset({r.code for r in cand_lim_zero.rejection_reasons}))

        req_zero = _make_request(budget_usd=Decimal("0"))
        cand_budget_zero = evaluate_candidate_eligibility(
            request=req_zero, scope=sc, ad=ad, delivery_metrics=(_confirmed_metrics(req_zero, sc, ad),)
        )
        self.assertEqual(cand_budget_zero.status, "ineligible")
        self.assertIn("budget_zero", {r.code for r in cand_budget_zero.rejection_reasons})

    def test_expired_superseded_and_future_ad_limits(self) -> None:
        req = _make_request(as_of=date(2026, 6, 10), budget_usd=Decimal("200"))
        sc = _make_scope(max_spend_usd=Decimal("150"))
        ad = _make_ad()
        limits = (
            _make_limit(limit_id="lim_prov", max_spend_usd=Decimal("120"), effective_on=date(2026, 6, 1), reported_on=date(2026, 6, 1), reason="Earlier provisional allocation limit."),
            _make_limit(limit_id="lim_active", max_spend_usd=Decimal("60"), effective_on=date(2026, 6, 9), reported_on=date(2026, 6, 9), reason="Signed placement clearance for the current rollout."),
            _make_limit(limit_id="lim_future_eff", max_spend_usd=Decimal("140"), effective_on=date(2026, 6, 12), reported_on=date(2026, 6, 10), reason="Next allocation window after the current booking closes."),
            _make_limit(limit_id="lim_future_rep", max_spend_usd=Decimal("150"), effective_on=date(2026, 6, 9), reported_on=date(2026, 6, 11), reason="Future report."),
        )
        resolved = resolve_ad_limit(limits, scope_id=sc.scope_id, ad_id=ad.ad_id, as_of=req.as_of)
        assert resolved.active_limit is not None
        self.assertEqual(resolved.active_limit.limit_id, "lim_active")
        self.assertEqual(resolved.superseded_limit_ids, ("lim_prov",))
        self.assertEqual(resolved.future_effective_limit_ids, ("lim_future_eff",))
        self.assertEqual(resolved.future_reported_limit_ids, ("lim_future_rep",))

        cand = evaluate_candidate_eligibility(
            request=req, scope=sc, ad=ad, delivery_metrics=(_confirmed_metrics(req, sc, ad),), resolved_limit=resolved
        )
        self.assertEqual(cand.feasible_max_spend_usd, Decimal("60"))
        self.assertEqual(cand.active_limit_id, "lim_active")
        self.assertTrue({"future_effective_limit_present", "future_reported_limit_excluded"}.issubset({w.code for w in cand.warnings}))

    def test_distinguishes_ineligible_from_eligible_but_unsupported(self) -> None:
        req = _make_request(budget_usd=Decimal("150"))
        sc = _make_scope(max_spend_usd=Decimal("110"))
        ad = _make_ad()

        # Pending secondary -> eligible_but_unsupported, operational_max=110, feasible_max=0
        de_pending = DeliveryEvidence(
            delivery=_make_delivery(),
            ad=ad,
            outcome_reports=(_make_outcome(count=15),),
            secondary_reports=(_make_secondary(numerator=None, denominator=28, settles_on=date(2026, 6, 12)),),
            ab_assignments=(),
            video_segments=(),
        )
        dm_pending = calculate_delivery_metrics(de_pending, req, sc)
        cand_pending = evaluate_candidate_eligibility(
            request=req, scope=sc, ad=ad, delivery_metrics=(dm_pending,)
        )
        self.assertEqual(cand_pending.status, "eligible_but_unsupported")
        self.assertFalse(cand_pending.can_allocate)
        self.assertEqual(cand_pending.feasible_max_spend_usd, Decimal("0"))
        self.assertEqual(cand_pending.operational_max_spend_usd, Decimal("110"))
        self.assertIn("secondary_metric_pending", {r.code for r in cand_pending.rejection_reasons})

        # Confirmed secondary failure -> ineligible, operational_max=0, feasible_max=0
        de_failed = DeliveryEvidence(
            delivery=_make_delivery(),
            ad=ad,
            outcome_reports=(_make_outcome(count=15),),
            secondary_reports=(_make_secondary(numerator=5, denominator=25),),  # 20% > 10%
            ab_assignments=(),
            video_segments=(),
        )
        dm_failed = calculate_delivery_metrics(de_failed, req, sc)
        cand_failed = evaluate_candidate_eligibility(
            request=req, scope=sc, ad=ad, delivery_metrics=(dm_failed,)
        )
        self.assertEqual(cand_failed.status, "ineligible")
        self.assertFalse(cand_failed.can_allocate)
        self.assertEqual(cand_failed.feasible_max_spend_usd, Decimal("0"))
        self.assertEqual(cand_failed.operational_max_spend_usd, Decimal("0"))
        self.assertIn("secondary_limit_failed", {r.code for r in cand_failed.rejection_reasons})

        # Min confirmed outcomes not met -> eligible_but_unsupported
        cand_low_n = evaluate_candidate_eligibility(
            request=req,
            scope=sc,
            ad=ad,
            delivery_metrics=(_confirmed_metrics(req, sc, ad),),  # 15 outcomes
            request_constraints=RequestConstraints(min_confirmed_outcomes=20),
        )
        self.assertEqual(cand_low_n.status, "eligible_but_unsupported")
        self.assertEqual(cand_low_n.operational_max_spend_usd, Decimal("110"))
        self.assertIn("insufficient_confirmed_outcomes", {r.code for r in cand_low_n.rejection_reasons})

        # Ineligible scope -> ineligible
        sc_inelig = _make_scope(eligible=False, max_spend_usd=None)
        cand_inelig = evaluate_candidate_eligibility(
            request=req, scope=sc_inelig, ad=ad, delivery_metrics=(_confirmed_metrics(req, sc_inelig, ad),)
        )
        self.assertEqual(cand_inelig.status, "ineligible")
        self.assertIn("scope_ineligible", {r.code for r in cand_inelig.rejection_reasons})

    def test_language_audience_format_cta_and_visual_advisories(self) -> None:
        self.assertEqual(normalize_language_code("en-US"), "en")
        self.assertEqual(normalize_language_code("te-IN"), "te")
        self.assertEqual(detect_copy_language("New to Flipkart? Check the offer."), "en")
        self.assertEqual(detect_copy_language("ఫ్లిప్‌కార్ట్‌లో కొత్తవారా? యాప్‌లో మొదటి ఆర్డర్ ఆఫర్ చూసి"), "te")
        self.assertEqual(detect_copy_language("पंचवटी, नाशिकमध्ये आहात? अमूल स्कूपिंग पार्लरला भेट द्या आणि"), "mr")
        self.assertEqual(detect_copy_language("Prueba el proceso de Payment Link en modo de prueba. Comparte tu enlace."), "es")
        self.assertEqual(detect_copy_language(""), None)

        req = _make_request(budget_usd=Decimal("150"))
        sc = _make_scope(region="Hyderabad", language="en-IN", device="mobile", os="iOS", max_spend_usd=Decimal("120"))
        ad_en = _make_ad(ad_id="ad_en", ad_copy="New to Flipkart? Shop styles today.", cta="Shop Now", media_path="media/a/x.jpg")
        ad_te = _make_ad(ad_id="ad_te", ad_copy="ఫ్లిప్‌కార్ట్‌లో కొత్తవారా? యాప్‌లో మొదటి ఆర్డర్ ఆఫర్ చూసి", cta="Shop Now", media_path="media/a/x.jpg")

        # Active signed handoff requires English body copy -> ad_en passes, ad_te rejected
        handoff = _make_limit(
            ad_id="ad_te",
            max_spend_usd=Decimal("120"),
            reason="Signed trafficking handoff for both trial variants in this placement. The placement partner has signed off only the English body copy for this booking.",
        )
        res_te = resolve_ad_limit((handoff,), scope_id=sc.scope_id, ad_id="ad_te", as_of=req.as_of)
        cand_te = evaluate_candidate_eligibility(
            request=req, scope=sc, ad=ad_te, delivery_metrics=(_confirmed_metrics(req, sc, ad_te),), resolved_limit=res_te
        )
        self.assertEqual(cand_te.status, "ineligible")
        self.assertIn("ad_copy_language_violates_limit_term", {r.code for r in cand_te.rejection_reasons})

        res_en = resolve_ad_limit((_make_limit(ad_id="ad_en", max_spend_usd=Decimal("120"), reason=handoff.reason),), scope_id=sc.scope_id, ad_id="ad_en", as_of=req.as_of)
        cand_en = evaluate_candidate_eligibility(
            request=req, scope=sc, ad=ad_en, delivery_metrics=(_confirmed_metrics(req, sc, ad_en),), resolved_limit=res_en
        )
        self.assertEqual(cand_en.status, "eligible_supported")
        self.assertTrue(cand_en.matches_scope_language)

        # Without a copy-language restriction, English ad on te-IN scope gets advisory warning only (valid language A/B!)
        sc_te = _make_scope(language="te-IN", max_spend_usd=Decimal("120"))
        cand_lang_ab = evaluate_candidate_eligibility(
            request=req, scope=sc_te, ad=ad_en, delivery_metrics=(_confirmed_metrics(req, sc_te, ad_en),)
        )
        self.assertEqual(cand_lang_ab.status, "eligible_supported")
        self.assertIs(cand_lang_ab.matches_scope_language, False)
        self.assertIn("copy_language_differs_from_scope_language", {w.code for w in cand_lang_ab.warnings})

        # With require_scope_language_match=True or device/region filter -> ineligible
        cand_strict = evaluate_candidate_eligibility(
            request=req,
            scope=sc_te,
            ad=ad_en,
            delivery_metrics=(_confirmed_metrics(req, sc_te, ad_en),),
            request_constraints=RequestConstraints(require_scope_language_match=True, allowed_devices=("desktop",)),
        )
        self.assertEqual(cand_strict.status, "ineligible")
        self.assertTrue({"copy_language_mismatch_with_scope", "scope_device_not_allowed"}.issubset({r.code for r in cand_strict.rejection_reasons}))

        # Media format (text_only vs video) and CTA check + visual advisory
        ad_video = _make_ad(ad_id="ad_vid", cta="Install Now", media_path="media/a/clip.mp4")
        self.assertEqual(ad_media_format(ad_video), "video")
        lim_text_only = resolve_ad_limit(
            (_make_limit(ad_id="ad_vid", max_spend_usd=Decimal("120"), reason="Inventory confirmed a caption-only placement. Show the pickup-time promise in copy with Install Now and send no attached image or video."),),
            scope_id=sc.scope_id,
            ad_id="ad_vid",
            as_of=req.as_of,
        )
        cand_vid_blocked = evaluate_candidate_eligibility(
            request=req, scope=sc, ad=ad_video, delivery_metrics=(_confirmed_metrics(req, sc, ad_video),), resolved_limit=lim_text_only
        )
        self.assertEqual(cand_vid_blocked.status, "ineligible")
        self.assertIn("media_format_mismatch", {r.code for r in cand_vid_blocked.rejection_reasons})

        lim_visual = resolve_ad_limit(
            (_make_limit(ad_id="ad_en", max_spend_usd=Decimal("120"), reason="This awareness placement is for cost ownership. Artwork must show a team breakdown. Keep the low-commitment Learn More action."),),
            scope_id=sc.scope_id,
            ad_id="ad_en",
            as_of=req.as_of,
        )
        cand_cta_mismatch = evaluate_candidate_eligibility(
            request=req, scope=sc, ad=ad_en, delivery_metrics=(_confirmed_metrics(req, sc, ad_en),), resolved_limit=lim_visual
        )
        self.assertEqual(cand_cta_mismatch.status, "ineligible")
        self.assertIn("cta_mismatch", {r.code for r in cand_cta_mismatch.rejection_reasons})
        self.assertTrue(cand_cta_mismatch.requires_visual_verification)
        self.assertIn("unverified_visual_requirement", {w.code for w in cand_cta_mismatch.warnings})

    def test_block_bookings_and_signed_finance_value_overrides(self) -> None:
        req = _make_request(
            budget_usd=Decimal("140"),
            objective="net_value",
            outcome_value_usd=None,
            incentive_cost_usd=Decimal("0.55"),
        )
        sc = _make_scope(max_spend_usd=Decimal("135"))
        ad = _make_ad()

        # Approved signed finance terms + future unapproved next-cycle revision
        lim_approved = _make_limit(
            limit_id="lim_fin_ok",
            max_spend_usd=Decimal("135"),
            effective_on=date(2026, 6, 8),
            reported_on=date(2026, 6, 8),
            reason="Signed account finance terms for this full $135 booking. Contribution is $9.20 per qualifying order, after merchandise and fulfillment costs and before the per-order incentive. Use these terms for this reservation only.",
        )
        lim_future_rev = _make_limit(
            limit_id="lim_fin_next",
            max_spend_usd=Decimal("135"),
            effective_on=date(2026, 6, 12),
            reported_on=date(2026, 6, 10),
            reason="Next-cycle finance revision: contribution $11.45 before incentive. Not approved for the current booking.",
        )
        raw_graph = EvidenceGraph(
            request=req,
            campaign_brief=fixture_brief("campaign_unit"),
            client=ClientEvidence(
                ads=(ad,),
                scopes=(
                    ScopeEvidence(
                        scope=sc,
                        ad_limits=(lim_approved, lim_future_rev),
                        deliveries=(
                            DeliveryEvidence(
                                delivery=_make_delivery(spend_usd=Decimal("90")),
                                ad=ad,
                                outcome_reports=(_make_outcome(count=20),),
                                secondary_reports=(_make_secondary(numerator=1, denominator=25),),
                                ab_assignments=(),
                                video_segments=(),
                            ),
                        ),
                    ),
                ),
                comparisons=(),
            ),
            peer=None,
            references=(),
        )
        graph = EvidenceGraph(
            request=raw_graph.request,
            campaign_brief=raw_graph.campaign_brief,
            client=raw_graph.client,
            peer=raw_graph.peer,
            references=_references_for_graph(raw_graph),
        )
        # Verify extract_finance_value_overrides extracts $9.20 from lim_fin_ok (NOT $11.45!)
        overrides = extract_finance_value_overrides(graph)
        self.assertEqual(set(overrides), {"delivery_u1"})
        self.assertEqual(overrides["delivery_u1"].outcome_value_usd, Decimal("9.20"))
        self.assertEqual(overrides["delivery_u1"].source_ids, ("lim_fin_ok",))

        # Evaluating case eligibility computes HRO 2.1 net_value using the approved override!
        elig = evaluate_case_eligibility(graph)
        cand = elig.for_pair("scope_u1", "ad_u1")
        assert cand is not None
        self.assertEqual(cand.status, "eligible_supported")
        self.assertTrue(cand.can_allocate)
        self.assertEqual(cand.indivisible_block_usd, Decimal("135"))
        self.assertEqual(cand.min_spend_usd, Decimal("135"))
        self.assertEqual(cand.feasible_max_spend_usd, Decimal("135"))

        # If budget is smaller than the $135 indivisible block -> ineligible!
        req_small = _make_request(budget_usd=Decimal("120"))
        res_block = resolve_ad_limit((lim_approved,), scope_id=sc.scope_id, ad_id=ad.ad_id, as_of=req_small.as_of)
        cand_infeasible = evaluate_candidate_eligibility(
            request=req_small,
            scope=sc,
            ad=ad,
            delivery_metrics=(_confirmed_metrics(req_small, sc, ad),),
            resolved_limit=res_block,
        )
        self.assertEqual(cand_infeasible.status, "ineligible")
        self.assertEqual(cand_infeasible.feasible_max_spend_usd, Decimal("0"))
        self.assertIn("indivisible_block_exceeds_available_room", {r.code for r in cand_infeasible.rejection_reasons})

        # Unapproved finance reason must NEVER produce a contribution override
        unapproved_terms = parse_ad_limit_reason(lim_future_rev)
        self.assertTrue(unapproved_terms.is_unapproved_or_provisional)
        self.assertIsNone(unapproved_terms.contribution_per_outcome_usd)

    def test_constraint_conflicts_and_client_peer_isolation(self) -> None:
        req = _make_request(budget_usd=Decimal("150"))
        sc = _make_scope(max_spend_usd=Decimal("150"))
        ad = _make_ad()

        # 1. Conflicting active limits on same (effective_on, reported_on) fail closed
        with self.assertRaises(ConstraintConflictError):
            resolve_ad_limit(
                (
                    _make_limit(limit_id="l1", max_spend_usd=Decimal("50")),
                    _make_limit(limit_id="l2", max_spend_usd=Decimal("70")),
                ),
                scope_id=sc.scope_id,
                ad_id=ad.ad_id,
                as_of=req.as_of,
            )

        # 2. remaining_capacity=0 with positive max_spend_usd -> conflict, cannot allocate
        res_cap_conflict = resolve_ad_limit(
            (_make_limit(max_spend_usd=Decimal("50"), remaining_capacity=0),),
            scope_id=sc.scope_id,
            ad_id=ad.ad_id,
            as_of=req.as_of,
        )
        cand_cap_conflict = evaluate_candidate_eligibility(
            request=req, scope=sc, ad=ad, delivery_metrics=(_confirmed_metrics(req, sc, ad),), resolved_limit=res_cap_conflict
        )
        self.assertEqual(cand_cap_conflict.status, "ineligible")
        self.assertIn("zero_capacity_conflicts_with_positive_spend_cap", {r.code for r in cand_cap_conflict.rejection_reasons})

        # 3. Indivisible block price != max_spend_usd -> conflict, cannot allocate
        res_block_conflict = resolve_ad_limit(
            (_make_limit(max_spend_usd=Decimal("100"), reason="Signed indivisible booking for the next flight: $131 total, one market and ad. No partial placement."),),
            scope_id=sc.scope_id,
            ad_id=ad.ad_id,
            as_of=req.as_of,
        )
        cand_block_conflict = evaluate_candidate_eligibility(
            request=req, scope=sc, ad=ad, delivery_metrics=(_confirmed_metrics(req, sc, ad),), resolved_limit=res_block_conflict
        )
        self.assertEqual(cand_block_conflict.status, "ineligible")
        self.assertIn("block_price_conflicts_with_max_spend", {r.code for r in cand_block_conflict.rejection_reasons})

        # 4. Peer candidate evaluated standalone -> ineligible
        peer_sc = _make_scope(scope_id="scope_peer", case_id=None, eligible=None, max_spend_usd=None, provenance="peer")
        peer_ad = _make_ad(ad_id="ad_peer", ad_source="peer")
        cand_peer = evaluate_candidate_eligibility(
            request=req, scope=peer_sc, ad=peer_ad, delivery_metrics=()
        )
        self.assertEqual(cand_peer.status, "ineligible")
        self.assertIn("peer_evidence_not_fundable", {r.code for r in cand_peer.rejection_reasons})

        # 5. Peer record leaked into graph.client fails closed
        bad_graph = EvidenceGraph(
            request=req,
            campaign_brief=fixture_brief("campaign_unit"),
            client=ClientEvidence(ads=(peer_ad,), scopes=(ScopeEvidence(peer_sc, (), ()),), comparisons=()),
            peer=None,
            references=(),
        )
        with self.assertRaises(ConstraintProvenanceError):
            evaluate_case_eligibility(bad_graph)

    def test_adversarial_parsing_single_image_negated_caption_only_and_cta_conflict(self) -> None:
        # "replaces the caption-only placement" must NOT parse as text_only; it resumes motion/video!
        replaces_text = parse_ad_limit_reason(
            _make_limit(reason="Motion inventory resumes at the next release. This later assignment replaces the caption-only placement.")
        )
        self.assertEqual(replaces_text.required_media_format, "video")

        # "accepts exactly one image" parses as single_image and rejects a multi-image gallery
        req = _make_request(budget_usd=Decimal("150"))
        sc = _make_scope(max_spend_usd=Decimal("150"))
        ad_gallery = _make_ad(ad_id="ad_gal", media_path="media/a/1.jpg\nmedia/a/2.jpg")
        ad_single = _make_ad(ad_id="ad_one", media_path="media/a/1.jpg")
        lim_single = resolve_ad_limit(
            (_make_limit(ad_id="ad_gal", max_spend_usd=Decimal("118"), reason="The paid unit accepts exactly one image. Show a real hand holding the case."),),
            scope_id=sc.scope_id,
            ad_id="ad_gal",
            as_of=req.as_of,
        )
        cand_gal = evaluate_candidate_eligibility(
            request=req, scope=sc, ad=ad_gallery, delivery_metrics=(_confirmed_metrics(req, sc, ad_gallery),), resolved_limit=lim_single
        )
        self.assertEqual(cand_gal.status, "ineligible")
        self.assertIn("media_format_mismatch", {r.code for r in cand_gal.rejection_reasons})

        lim_single_ok = resolve_ad_limit(
            (_make_limit(ad_id="ad_one", max_spend_usd=Decimal("118"), reason="The paid unit accepts exactly one image."),),
            scope_id=sc.scope_id,
            ad_id="ad_one",
            as_of=req.as_of,
        )
        cand_one = evaluate_candidate_eligibility(
            request=req, scope=sc, ad=ad_single, delivery_metrics=(_confirmed_metrics(req, sc, ad_single),), resolved_limit=lim_single_ok
        )
        self.assertEqual(cand_one.status, "eligible_supported")
        self.assertEqual(cand_one.feasible_max_spend_usd, Decimal("118"))

        # Active limit CTA conflicting with RequestConstraints CTA fails with conflict
        lim_cta = resolve_ad_limit(
            (_make_limit(ad_id="ad_one", max_spend_usd=Decimal("120"), reason="This awareness placement uses Learn More."),),
            scope_id=sc.scope_id,
            ad_id="ad_one",
            as_of=req.as_of,
        )
        cand_cta_conflict = evaluate_candidate_eligibility(
            request=req,
            scope=sc,
            ad=ad_single,
            delivery_metrics=(_confirmed_metrics(req, sc, ad_single),),
            resolved_limit=lim_cta,
            request_constraints=RequestConstraints(required_cta="Book Now"),
        )
        self.assertEqual(cand_cta_conflict.status, "ineligible")
        self.assertIn("conflicting_required_cta", {r.code for r in cand_cta_conflict.rejection_reasons})

        # Passing precomputed metrics without applying available finance override emits advisory warning
        req_nv = _make_request(objective="net_value", outcome_value_usd=None, budget_usd=Decimal("140"))
        lim_fin = resolve_ad_limit(
            (_make_limit(ad_id="ad_one", max_spend_usd=Decimal("135"), reason="Signed account finance terms for this full $135 booking. Contribution is $9.20 per qualifying order, after merchandise and fulfillment costs and before the per-order incentive."),),
            scope_id=sc.scope_id,
            ad_id="ad_one",
            as_of=req_nv.as_of,
        )
        dm_no_override = _confirmed_metrics(req_nv, sc, ad_single)
        cand_warn = evaluate_candidate_eligibility(
            request=req_nv, scope=sc, ad=ad_single, delivery_metrics=(dm_no_override,), resolved_limit=lim_fin
        )
        self.assertEqual(cand_warn.status, "eligible_but_unsupported")
        self.assertIn("unused_finance_override_available", {w.code for w in cand_warn.warnings})


class RealDataEligibilityIntegrationTests(unittest.TestCase):
    def test_all_37_worked_samples_align_with_sample_output_allocations(self) -> None:
        config = create_config()
        repository = EvidenceRepository(config.paths)
        briefs = load_campaign_briefs(config.paths.dataset_dir / "campaign_briefs")
        requests = load_marketing_requests(config.paths.dataset_dir / "sample_marketing_requests.csv")
        with (config.paths.dataset_dir / "sample_output.csv").open("r", encoding="utf-8", newline="") as handle:
            expected_by_case = {
                row["case_id"]: json.loads(row["allocations_json"]) for row in csv.DictReader(handle)
            }

        funded_checked = 0
        for request in requests:
            graph = build_evidence_graph(request, repository, briefs, include_peer=True)
            elig = evaluate_case_eligibility(graph)

            # Immutability & determinism
            self.assertEqual(elig.to_trace_json(), evaluate_case_eligibility(graph).to_trace_json())
            with self.assertRaises(FrozenInstanceError):
                elig.candidates = ()  # type: ignore[misc]

            # Peer records never enter eligibility candidates
            self.assertTrue(all(c.provenance == "client" for c in elig.candidates))

            expected_allocs = expected_by_case[request.case_id]
            if not expected_allocs:
                self.assertEqual(
                    elig.allocatable_candidates,
                    (),
                    f"{request.case_id} has empty sample allocations but found allocatable candidates",
                )
            for alloc in expected_allocs:
                cand = elig.for_pair(alloc["scope"]["scope_id"], alloc["ad_variant_id"])
                self.assertIsNotNone(cand, f"{request.case_id} missing candidate for {alloc}")
                assert cand is not None
                self.assertEqual(cand.status, "eligible_supported", f"{request.case_id} {alloc}: {cand.rejection_reasons}")
                self.assertTrue(cand.can_allocate)
                self.assertGreaterEqual(
                    cand.feasible_max_spend_usd,
                    Decimal(str(alloc["allocation_usd"])),
                    f"{request.case_id} {alloc}: feasible_max={cand.feasible_max_spend_usd}",
                )
                self.assertTrue(cand.source_ids)
                self.assertTrue(cand.source_references)
                funded_checked += 1

        self.assertEqual(funded_checked, 59)

    def test_real_scored_cases_finance_overrides_language_and_blocks(self) -> None:
        config = create_config()
        repository = EvidenceRepository(config.paths)
        briefs = load_campaign_briefs(config.paths.dataset_dir / "campaign_briefs")
        scored = {
            r.case_id: r
            for r in load_marketing_requests(config.paths.dataset_dir / "marketing_requests.csv")
        }

        # case_59: signed finance terms ($9.20 and $6.30) produce MetricValueOverrides and indivisible $135 blocks
        g59 = build_evidence_graph(scored["case_59"], repository, briefs)
        e59 = evaluate_case_eligibility(g59)
        self.assertEqual(len(e59.extracted_value_overrides), 2)
        c59_101 = e59.for_pair("scope_340", "ad_101")
        assert c59_101 is not None
        self.assertEqual(c59_101.status, "eligible_supported")
        self.assertEqual(c59_101.indivisible_block_usd, Decimal("135"))
        self.assertEqual(c59_101.metric_value_override.outcome_value_usd, Decimal("9.20"))  # type: ignore[union-attr]

        # case_388: signed handoff requires English body copy -> ad_216 eligible, Telugu ad_217 ineligible
        g388 = build_evidence_graph(scored["case_388"], repository, briefs)
        e388 = evaluate_case_eligibility(g388)
        c388_en = e388.for_pair("scope_1273", "ad_216")
        c388_te = e388.for_pair("scope_1273", "ad_217")
        assert c388_en is not None and c388_te is not None
        self.assertEqual(c388_en.status, "eligible_supported")
        self.assertEqual(c388_te.status, "ineligible")
        self.assertIn("ad_copy_language_violates_limit_term", {r.code for r in c388_te.rejection_reasons})

        # case_36: net_value with contribution only in question text (no ad_limits finance terms) stays eligible_but_unsupported
        g36 = build_evidence_graph(scored["case_36"], repository, briefs)
        e36 = evaluate_case_eligibility(g36)
        self.assertEqual(len(e36.extracted_value_overrides), 0)
        self.assertTrue(all(c.status == "eligible_but_unsupported" for c in e36.for_scope("scope_1379")))


if __name__ == "__main__":
    unittest.main()
