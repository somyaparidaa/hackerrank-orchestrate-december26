"""Core package for the HackerRank Orchestrate solution.

This scaffold deliberately contains no data retrieval, decision logic, or AI
provider integration. Those capabilities are introduced in later stories.
"""

from .config import AppConfig, RepositoryPaths, create_config
from .constraints import (
    ConstraintConflictError,
    ConstraintError,
    ConstraintProvenanceError,
    ConstraintReason,
    ParsedLimitTerms,
    RequestConstraints,
    ResolvedAdLimit,
    ScopeConstraintSummary,
    extract_finance_value_overrides,
    parse_ad_limit_reason,
    resolve_ad_limit,
)
from .creative import CreativeCatalog, CreativeCatalogBuilder, build_creative_catalog
from .eligibility import (
    CandidateEligibility,
    CaseEligibility,
    EligibilityEvaluator,
    EligibilityStatus,
    evaluate_candidate_eligibility,
    evaluate_case_eligibility,
)
from .evidence import EvidenceGraph, EvidenceGraphBuilder, build_evidence_graph
from .metrics import (
    CalculationRecord,
    CaseMetrics,
    DeliveryMetrics,
    MetricCalculationError,
    MetricConflictError,
    MetricProvenanceError,
    MetricResult,
    MetricValueOverride,
    MetricsCalculator,
    SecondaryMetricResult,
    calculate_case_metrics,
    calculate_delivery_metrics,
)
from .models import CampaignBrief, IntegrityDiagnostic, MarketingRequest, MetricStatus, MetricUnit
from .repository import EvidenceRepository

__all__ = [
    "AppConfig",
    "CalculationRecord",
    "CampaignBrief",
    "CandidateEligibility",
    "CaseEligibility",
    "CaseMetrics",
    "ConstraintConflictError",
    "ConstraintError",
    "ConstraintProvenanceError",
    "ConstraintReason",
    "CreativeCatalog",
    "CreativeCatalogBuilder",
    "DeliveryMetrics",
    "EligibilityEvaluator",
    "EligibilityStatus",
    "IntegrityDiagnostic",
    "MarketingRequest",
    "MetricCalculationError",
    "MetricConflictError",
    "MetricProvenanceError",
    "MetricResult",
    "MetricStatus",
    "MetricUnit",
    "MetricValueOverride",
    "MetricsCalculator",
    "ParsedLimitTerms",
    "RequestConstraints",
    "ResolvedAdLimit",
    "ScopeConstraintSummary",
    "SecondaryMetricResult",
    "EvidenceRepository",
    "EvidenceGraph",
    "EvidenceGraphBuilder",
    "RepositoryPaths",
    "create_config",
    "build_evidence_graph",
    "build_creative_catalog",
    "calculate_case_metrics",
    "calculate_delivery_metrics",
    "evaluate_candidate_eligibility",
    "evaluate_case_eligibility",
    "extract_finance_value_overrides",
    "parse_ad_limit_reason",
    "resolve_ad_limit",
]
