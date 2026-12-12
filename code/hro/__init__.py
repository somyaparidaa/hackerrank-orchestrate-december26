"""Core package for the HackerRank Orchestrate solution.

This scaffold deliberately contains no data retrieval, decision logic, or AI
provider integration. Those capabilities are introduced in later stories.
"""

from .config import AppConfig, RepositoryPaths, create_config
from .creative import CreativeCatalog, CreativeCatalogBuilder, build_creative_catalog
from .evidence import EvidenceGraph, EvidenceGraphBuilder, build_evidence_graph
from .models import CampaignBrief, IntegrityDiagnostic, MarketingRequest
from .repository import EvidenceRepository

__all__ = [
    "AppConfig",
    "CampaignBrief",
    "CreativeCatalog",
    "CreativeCatalogBuilder",
    "IntegrityDiagnostic",
    "MarketingRequest",
    "EvidenceRepository",
    "EvidenceGraph",
    "EvidenceGraphBuilder",
    "RepositoryPaths",
    "create_config",
    "build_evidence_graph",
    "build_creative_catalog",
]
