# HRO solution

## HRO 1.1 scaffold

This is the initial Python 3.11+ scaffold for the HackerRank Orchestrate
December 2026 solution. It has no runtime dependencies and makes no network
calls. The default provider is explicitly `disabled`; no API key is read or
required.

From the repository root, use Python 3.11 or newer:

```bash
python3 code/main.py --help
python3 code/main.py --show-config
python3 -m unittest discover -s code/tests -v
```

`--show-config` reports repository-rooted `dataset/` and `output.csv` paths
without reading the dataset or creating output. Request loading, SQLite access,
metrics, allocations, and AI providers are intentionally deferred to later
HRO stories.

## HRO 1.2 loaders

The request and brief loaders are read-only and have no network dependencies.
They validate the published request CSV schema, preserve question/Markdown text,
and resolve each request to its campaign brief:

```python
from hro.briefs import load_campaign_briefs, resolve_briefs_for_requests
from hro.config import create_config
from hro.io import load_marketing_requests

config = create_config()
requests = load_marketing_requests(config.paths.dataset_dir / "marketing_requests.csv")
briefs = load_campaign_briefs(config.paths.dataset_dir / "campaign_briefs")
resolved_briefs = resolve_briefs_for_requests(requests, briefs)
```

This story does not query SQLite databases or calculate marketing decisions.

## HRO 1.3 evidence repository

`EvidenceRepository` opens the eight supplied SQLite files with SQLite
`mode=ro`, validates the published table columns, and closes every connection
after a query. Its client-evidence methods require a `MarketingRequest`, which
keeps scopes, deliveries, reports, tests, and video metrics case-scoped.
Time-sensitive records are filtered at `request.as_of`; use the explicit
`latest_outcome_reports`, `latest_secondary_reports`, and
`effective_ad_limits` methods when a dated snapshot is needed. These loaders
preserve raw source IDs and nullable/pending fields and do not calculate
metrics or decisions.

Peer evidence is retrieved only through the dedicated `peer_*` methods, which
require matching peer ads, peer scopes (`case_id` is `NULL`), and cutoff-safe
peer deliveries. Repository records retain both parsed date values and the
original `*_raw` date strings. The supplied challenge data uses date-only
`YYYY-MM-DD` values; no timezone conversion is performed.

Conflicting same-temporal-key outcome, secondary, or limit records fail closed
with a repository diagnostic. Identical duplicate snapshots are retained by
raw retrieval and use a stable source-ID citation choice only for a latest
snapshot. Use `integrity_diagnostics()` to audit all cross-database references;
client retrieval fails closed when a relevant delivery or limit references the
wrong or unknown campaign ad.

## HRO 1.4 evidence graphs

Build one immutable, citation-ready graph from a validated request, its loaded
briefs, and the repository. Peer evidence is intentionally opt-in and remains
in a separate graph branch:

```python
from hro.evidence import build_evidence_graph

graph = build_evidence_graph(
    requests[0],
    EvidenceRepository(config.paths),
    briefs,
    include_peer=True,
)
trace_json = graph.to_trace_json()
```

The graph preserves source IDs, parent relationships, parsed/raw dates, null
values, and stable evidence references. It only normalizes already cutoff-safe
repository records; it performs no metric or allocation calculation.

## HRO 1.5 creative catalog

Index the supplied creative pointers from a graph with no provider, network
call, or visual interpretation. The catalog preserves exact copy/CTA text and
original path strings; it only resolves files confined to `dataset/media` and
records metadata/hashes when they are available.

```python
from hro.creative import build_creative_catalog

catalog = build_creative_catalog(graph, config.paths.dataset_dir / "media")
creative = catalog.find("ad_123", provenance="client")
```

Newline-separated carousel paths become separate `media_assets`. Video segment
references retain their source IDs and readable offsets such as `00:15.000`.
Missing, unsupported, unreadable, and unsafe paths remain explicit statuses;
this module never opens a model or fabricates a visual description. An optional
in-memory cache schema is available for a future, explicitly configured
inspector, but this story does not perform inspection calls.

## HRO 2.1 decision metrics

Compute deterministic, cutoff-safe primary, secondary, funnel, and video-segment
metrics directly from an immutable `EvidenceGraph`:

```python
from hro.metrics import calculate_case_metrics

case_metrics = calculate_case_metrics(graph, include_peer=True)
client_delivery_metric = case_metrics.for_delivery("delivery_01", provenance="client")
```

All calculations use exact `Decimal` arithmetic internally (`ROUND_HALF_EVEN`
for display rounding, exact unrounded comparison for secondary limits), require
outcome-stage records matching `request.success_event`, exclude non-reconciled
operational dashboard exports from authoritative qualifying outcomes, keep
client and peer metrics in separate branches, and preserve `confirmed`,
`pending`, `unavailable`, `partial_window`, and `projected` statuses without
coercing unknown values to zero. Every derived metric includes a reproducible
`CalculationRecord` with exact inputs, formula, source IDs, and
`EvidenceReference` links. Eligibility, constraint parsing, A/B analysis, and
allocation remain deferred to HRO 2.2+.

## HRO 2.2 eligibility and operational constraints

Evaluate client funding eligibility, spend ceilings, and operational constraints
directly from an immutable `EvidenceGraph` and HRO 2.1 metrics:

```python
from hro.eligibility import evaluate_case_eligibility

eligibility = evaluate_case_eligibility(graph)
allocatable = eligibility.allocatable_candidates
```

Structured facts (`scope.eligible`, campaign ownership, scope caps, active
cutoff-safe `ad_limits`, remaining capacity, and remaining budget) are enforced
before parsing strict operational clauses from active `ad_limits.reason`
records (indivisible booking blocks, approved signed finance contribution terms
emitted as validated `MetricValueOverride` objects, and explicit media-format,
CTA, and body-copy language rules). Every candidate distinguishes
`eligible_supported`, `eligible_but_unsupported`, and `ineligible`, exposes
numeric `feasible_max_spend_usd` and `operational_max_spend_usd`, preserves
categorized rejection reasons and source provenance, and surfaces unverified
visual requirements as explicit advisories without fabricating visual claims.
A/B comparison pooling, natural-language question directive parsing, and
allocation remain deferred to HRO 2.3+.

## HRO 2.3 completed comparisons and peer benchmarks

Analyze cutoff-safe completed A/B comparisons, pool compatible multi-delivery
arms from raw counts, and gate peer benchmarks on comparable goal, audience,
market/platform, and measurement window:

```python
from hro.comparisons import analyze_case_comparisons

comparisons = analyze_case_comparisons(graph, include_peer=True)
analyzed = comparisons.for_comparison("ab-test_01")
comparable_peers = comparisons.comparable_peer_benchmarks
```

Multi-delivery arms are pooled via `pool_delivery_metrics` (summing raw spend,
qualifying outcomes, and secondary numerators/denominators rather than averaging
rates) only when all deliveries in the arm share the same eligible scope, ad
variant, secondary measurement window, and disjoint assignment roster.
Contaminated or cross-scope arms remain unpoolable (`invalid_design`). Every
analyzed comparison separates `isolated_single_element`, `whole_ad_confounded`,
`incomplete_pending`, and `invalid_design` attribution boundaries, reports both
arms and exact counts without claiming statistical significance, and keeps peer
benchmarks strictly non-fundable (`can_drive_funding_decision=False`).
Natural-language request directive parsing is implemented in HRO 2.4; budget
allocation remains deferred to Epic 3+.

## HRO 2.4 request directives

Deterministically parse natural-language instructions from
`MarketingRequest.question` into an immutable, provenance-backed
`RequestDirectiveSpec` without using any LLM or mutating raw request text:

```python
from hro.constraints import extract_finance_value_overrides
from hro.directives import (
    build_question_value_overrides,
    merge_value_overrides,
    parse_request_directives,
)
from hro.eligibility import evaluate_case_eligibility
from hro.metrics import calculate_case_metrics

spec = parse_request_directives(request)
overrides = merge_value_overrides(
    ad_limit_overrides=extract_finance_value_overrides(graph),
    question_overrides=build_question_value_overrides(spec, graph),
)
case_metrics = calculate_case_metrics(graph, value_overrides=overrides)
eligibility = evaluate_case_eligibility(
    graph,
    case_metrics=case_metrics,
    request_constraints=spec.to_request_constraints(),
)
```

`parse_request_directives` covers objective reconciliation, outcome stage and
snapshot rules, positive and negative signed contribution terms (kept distinct
from HRO 2.2 `ad_limits` finance terms and strictly client-only), counting and
deduplication rules, closed markets and placement approvals, opt-in linear
forecast permissions, indivisible booking blocks and dated shared spend caps,
minimum confirmed outcomes and worst-case pending cohort adjudication bounds,
per-arm test media costs and setup fees, and calendar result deadlines.
Ambiguous, future-dated, conflicting, custom fixed-bundle, or unrecognized
wording emits explicit `DirectiveWarning` / `DirectiveConflict` records and
fails closed rather than guessing defaults. Candidate derivation is
implemented in HRO 3.1; objective scoring and budget allocation remain deferred
to HRO 3.2+.

## HRO 3.1 supported funding candidates

Synthesize normalized evidence graphs (HRO 1.4), cutoff-safe metrics (HRO 2.1),
eligibility and constraints (HRO 2.2), completed comparisons and peer
benchmarks (HRO 2.3), and request directives (HRO 2.4) into one immutable,
deterministically ordered `CaseCandidateTable`:

```python
from hro.candidates import derive_funding_candidates

table = derive_funding_candidates(graph, include_peer_benchmarks=True)
supported = table.supported_candidates
trace_json = table.to_trace_json()
```

Every `FundingCandidate` is strictly client-scoped (`provenance="client"`),
carries observed-only metrics (`metrics_are_observed_only=True`, mirroring
`forecast_permitted` without inferring projections), integrates compatible
multi-delivery pooled A/B arms from HRO 2.3 without double counting while
excluding invalid/unpoolable experiments (without leaking excluded foreign
deliveries or reports into candidate provenance), enforces secondary limits,
explicit booking blocks, blocking directive conflicts, and fail-closed
same-date and malformed-count live-mode safety audits as hard gates, validates
or safely recomputes precomputed `case_metrics`, `case_eligibility`, and
`case_comparisons` against active metrics, ad coverage, and HRO 2.4 overrides
and constraints, strips stale pre-pooling advisories once compatible arms are
pooled, reconciles `eligibility_status` and `binding_constraints`, and
records explicit rejection, holdout, and zero-supported-candidate reasons with
verified `EvidenceReference` links.
Peer benchmarks remain isolated in `table.peer_benchmarks` with
`can_drive_funding_decision=False`. Objective-specific scoring is implemented
in HRO 3.2; constrained budget allocation remains deferred to HRO 3.3.

## HRO 3.2 objective-aware candidate scoring

Deterministically score and rank every candidate in an immutable
`CaseCandidateTable` under the client's stated objective
(`cost_per_outcome`, `max_confirmed_outcomes`, or `net_value`) without
performing budget allocation or making LLM/network calls:

```python
from hro.scoring import score_candidates, score_case_graph

score_table = score_candidates(candidate_table)
top = score_table.top_candidate
trace_json = score_table.to_trace_json()
```

Scoring treats the secondary-metric limit as a hard constraint (unsupported and
ineligible candidates receive `score_basis="none"`, `score_value=None`, and
`rank=None`), strictly separates observed metrics from permitted linear
spend-scaling forecasts (never inferring projections when `forecast_permitted`
is `False`, failing closed to `score_basis="none"` if a required forecast
method is unsupported or its inputs are unavailable, and using HRO 2.1's
`calculate_projected_outcomes` and `calculate_projected_net_value` with
`ROUND_FLOOR` when permitted), validates direct `CaseCandidateTable` input
contracts (objective/metric-name alignment, positive feasible spend, confirmed
secondary pass or pending worst-case bound, unique `(scope_id, ad_variant_id)`
pairs, and table/candidate `require_positive_net_value` agreement), enforces
objective-level directives (`require_positive_net_value` gating non-positive
net value candidates out of `fundable_candidates`, and failing closed with
`per_dollar_metric_unavailable` rather than mixing `USD` and `ratio` units when
per-dollar net contribution ranking is requested), preserves exact `Decimal`
audit records (`ScoreCalculation`) and `EvidenceReference` links, breaks ties
deterministically by exact score, objective-aligned efficiency/sample size,
secondary-limit safety headroom, and `(scope_id, ad_variant_id)`, and keeps
peer benchmarks strictly isolated and non-fundable. Constrained budget
allocation is implemented in HRO 3.3.

## HRO 3.3 constrained budget allocation

Deterministically allocate rollout budgets from HRO 3.1 candidate tables and
HRO 3.2 objective-scored tables using exact `Decimal` arithmetic with zero
external dependencies:

```python
from hro.allocator import allocate_budget, allocate_case_graph

plan = allocate_case_graph(graph, include_peer_benchmarks=True)
allocations_json = plan.to_allocations_json_list()
unallocated = plan.unallocated_budget_usd
```

The allocator enforces total request budget, per-scope caps, per-ad caps,
remaining capacities, active cutoff-safe dated shared spend caps (e.g.
`case_82`; verifying that `{scope_caps, shared_cap, budget}` is laminar before
running `continuous_ranked` and failing closed with `AllocationError` on
non-laminar partial overlap or multiple distinct shared-cap groups),
indivisible booking blocks (both `max_blocks_to_book=1` and exact 0-1
multi-block knapsack optimization with lexicographically smaller ID
tie-breaking), and custom fixed combinatorial booking bundles
(`FixedBookingPlan` / `parse_fixed_booking_plan`, enforcing atomic multi-leg
selection, mutual-exclusion overlaps, account-wide combined secondary rates,
optional per-market secondary caps as in `case_293` and `case_442`, per-option
non-fundable leg exclusion, duplicate `(scope_id, ad_variant_id)` leg
aggregation, and fail-closed `AllocationError` whenever
`custom_fixed_booking_options` lacks a parsed `FixedBookingPlan` rather than
falling back to `continuous_ranked`). Unsupported, ineligible, objective-gated,
and peer candidates never receive funding. `unallocated_budget_usd` is strictly
computed as `budget_usd - sum(rollout allocations)` without subtracting
proposed test budgets. Cited campaign plan assembly is implemented in HRO 3.4;
semantic validation and repair boundaries remain deferred to HRO 3.5.

## HRO 3.4 evidence-grounded campaign plans

Assemble completed HRO 2.3 comparisons, HRO 3.1/3.2 scored candidates, and
HRO 3.3 constrained budget allocations into an immutable, citation-verified
`CampaignPlan` and render it directly to the official eight-column submission
contract (`dataset/output_json.md`) with zero LLM/network calls:

```python
from hro.planner import (
    build_campaign_plan,
    render_campaign_plan,
    render_campaign_plan_csv_fields,
)

plan = build_campaign_plan(graph, include_peer_benchmarks=True)
row = render_campaign_plan(plan)
csv_fields = render_campaign_plan_csv_fields(plan)
```

Every funded allocation is verified against its HRO 3.3 allocation amount,
fundable HRO 3.2 candidate, cumulative per-scope and authoritative active shared
spend caps (extracted from `score_table` directives and rejecting contradictory
or loosened caps on `allocation_plan`), and non-peer `EvidenceReference` chain
back to `graph.references` (raising `PlanAssemblyError` or `PlanProvenanceError`
on mismatched, cap-violating, cross-case, peer, or unresolvable inputs, and
deriving all internal `source_ids` including pending alternatives strictly from
verified references). `decision_metrics_json` preserves observed versus
permitted `projected` status separation, sets `meets_limit=true` on pending
secondary metrics only when both `secondary_limit_passed` and
`secondary_satisfied_by_worst_case_bound` are verified (keeping
`status="pending"`, `value=null`, and `"pass via worst-case bound"` rationale
as in `case_642`), and serializes pending/unavailable values as JSON `null`
(while preserving measured `0`).
`evidence_refs_json` is deduplicated and canonically ordered via
`consolidate_evidence_references`. Unfinished HRO 4.2 (creative
recommendations) and HRO 4.3 (proposed follow-up experiments) dependencies are
handled honestly: no recommendations or new tests are fabricated, `[]` is
emitted where no supported entries exist, explicit dependency status flags
(`deferred_to_hro_4_2` / `deferred_to_hro_4_3`) are recorded, and typed
injection hooks validate and render HRO 4.2/4.3 entries once supplied without
altering rollout allocations or `unallocated_budget_usd`. Semantic validation
and repair boundaries are implemented in HRO 3.5.

## HRO 3.5 semantic validation and repair boundaries

Independently validate every `CampaignPlan` against its underlying
`EvidenceGraph` (re-deriving authoritative candidate, scoring, and HRO 2.3
comparison truth directly from the graph) before any plan can reach CSV
serialization:

```python
from hro.planner import validate_and_render_campaign_plan_csv_fields
from hro.validate import validate_campaign_plan

result = validate_campaign_plan(plan, graph, raise_on_error=True)
result, csv_fields = validate_and_render_campaign_plan_csv_fields(plan, graph)
```

`CampaignPlanValidator` verifies allocation/budget/cap/block (including
mode-independent `max_blocks_to_book`)/fixed-bundle integrity, decision-metric
`spend_usd`, `qualifying_outcomes`, metric status, and observed-versus-projected
separation, measured `0` versus `null` semantics, verified worst-case pending
secondary bounds (e.g. `case_642`), cutoff-safe non-peer provenance and
claim-level evidence support (requiring authoritative candidate references on
allocations/metrics, authoritative comparison and `ab_test_assignment`
references on analyzed comparisons, and direct citation of a valid
non-`invalid_design` `ab_test_assignment` for `comparison_supported` creative
recommendations), HRO 2.3 comparison fidelity, honest HRO 4.2/4.3 deferred
statuses, and rationale/pending-alternative consistency. Only safe,
deterministic mechanical repairs (canonical ordering and deduplication of
already-verified references) are permitted when zero semantic errors exist;
every semantic conflict fails closed with `PlanValidationError` carrying
`case_id`, `field`, `code`, and diagnostic details. Valid HRO 3.4 plans pass
idempotently with zero repairs. Creative evidence extraction, creative
recommendations, experiment design, and CSV serialization remain deferred to
Epics 4–6.
