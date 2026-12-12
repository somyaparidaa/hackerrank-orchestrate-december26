"""Core package for the HackerRank Orchestrate solution.

This scaffold deliberately contains no data retrieval, decision logic, or AI
provider integration. Those capabilities are introduced in later stories.
"""

from .config import AppConfig, RepositoryPaths, create_config
from .creative import CreativeCatalog, CreativeCatalogBuilder, build_creative_catalog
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
    "CaseMetrics",
    "CreativeCatalog",
    "CreativeCatalogBuilder",
    "DeliveryMetrics",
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
]
