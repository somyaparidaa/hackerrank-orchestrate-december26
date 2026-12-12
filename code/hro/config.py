"""Typed, side-effect-free configuration for the solution scaffold."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final, Literal


ProviderMode = Literal["disabled"]

DATASET_RELATIVE_PATH: Final = Path("dataset")
OUTPUT_CSV_RELATIVE_PATH: Final = Path("output.csv")

REQUIRED_OUTPUT_CSV_HEADER: Final[tuple[str, ...]] = (
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
)

METRIC_STATUS_VOCABULARY: Final[frozenset[str]] = frozenset(
    {
        "confirmed",
        "pending",
        "unavailable",
        "partial_window",
        "projected",
    }
)


class ConfigurationError(ValueError):
    """Raised when a requested scaffold configuration is unsupported."""


@dataclass(frozen=True, slots=True)
class RepositoryPaths:
    """Repository-rooted locations used by the application.

    Paths are derived from ``repository_root`` rather than the process working
    directory. Constructing this object does not create, read, or write files.
    """

    repository_root: Path
    dataset_dir: Path
    output_csv: Path

    @classmethod
    def from_repository_root(cls, repository_root: Path) -> "RepositoryPaths":
        root = repository_root.expanduser().resolve()
        return cls(
            repository_root=root,
            dataset_dir=root / DATASET_RELATIVE_PATH,
            output_csv=root / OUTPUT_CSV_RELATIVE_PATH,
        )


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Runtime configuration available before implementation of later stories."""

    paths: RepositoryPaths
    provider: ProviderMode = "disabled"

    def __post_init__(self) -> None:
        if self.provider != "disabled":
            raise ConfigurationError(
                "Only provider='disabled' is available in HRO 1.1; "
                "optional providers are planned for HRO 5."
            )

    def summary(self) -> dict[str, object]:
        """Return non-sensitive configuration suitable for the CLI."""
        paths = asdict(self.paths)
        return {
            "provider": self.provider,
            "repository_root": str(paths["repository_root"]),
            "dataset_dir": str(paths["dataset_dir"]),
            "output_csv": str(paths["output_csv"]),
            "network_calls_enabled": False,
            "api_key_required": False,
        }


def repository_root_from_source() -> Path:
    """Locate the checkout root from this module, independent of ``cwd``."""
    return Path(__file__).resolve().parents[2]


def create_config(
    *, repository_root: Path | None = None, provider: ProviderMode = "disabled"
) -> AppConfig:
    """Build the default no-network configuration.

    The function intentionally reads no environment variables so credentials
    cannot influence the default execution path.
    """
    root = repository_root if repository_root is not None else repository_root_from_source()
    return AppConfig(
        paths=RepositoryPaths.from_repository_root(root),
        provider=provider,
    )
