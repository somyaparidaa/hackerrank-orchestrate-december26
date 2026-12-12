"""Core package for the HackerRank Orchestrate solution.

This scaffold deliberately contains no data retrieval, decision logic, or AI
provider integration. Those capabilities are introduced in later stories.
"""

from .config import AppConfig, RepositoryPaths, create_config

__all__ = ["AppConfig", "RepositoryPaths", "create_config"]
