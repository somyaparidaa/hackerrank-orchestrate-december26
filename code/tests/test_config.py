"""Tests for the HRO 1.1 side-effect-free configuration."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from hro.config import (  # noqa: E402
    METRIC_STATUS_VOCABULARY,
    OUTPUT_CSV_RELATIVE_PATH,
    REQUIRED_OUTPUT_CSV_HEADER,
    RepositoryPaths,
    create_config,
)


class RepositoryPathsTests(unittest.TestCase):
    def test_paths_are_derived_from_supplied_repository_root(self) -> None:
        root = Path("/tmp/hro-sandbox")

        paths = RepositoryPaths.from_repository_root(root)

        self.assertEqual(paths.dataset_dir, root.resolve() / "dataset")
        self.assertEqual(paths.output_csv, root.resolve() / OUTPUT_CSV_RELATIVE_PATH)

    def test_output_contract_constants_are_immutable_collections(self) -> None:
        self.assertIsInstance(REQUIRED_OUTPUT_CSV_HEADER, tuple)
        self.assertEqual(
            REQUIRED_OUTPUT_CSV_HEADER,
            (
                "case_id",
                "allocations_json",
                "unallocated_budget_usd",
                "decision_metrics_json",
                "creative_recommendations_json",
                "comparisons_json",
                "evidence_refs_json",
                "rationale",
            ),
        )
        self.assertIsInstance(METRIC_STATUS_VOCABULARY, frozenset)
        self.assertEqual(
            METRIC_STATUS_VOCABULARY,
            {"confirmed", "pending", "unavailable", "partial_window", "projected"},
        )


class AppConfigTests(unittest.TestCase):
    def test_default_provider_is_disabled_without_credentials(self) -> None:
        credential_names = ("OPENAI_API_KEY", "GEMINI_API_KEY", "XAI_API_KEY")
        original_values = {name: os.environ.pop(name, None) for name in credential_names}
        try:
            config = create_config(repository_root=Path("/tmp/hro-config"))
        finally:
            for name, value in original_values.items():
                if value is not None:
                    os.environ[name] = value

        self.assertEqual(config.provider, "disabled")
        self.assertFalse(config.summary()["network_calls_enabled"])
        self.assertFalse(config.summary()["api_key_required"])
