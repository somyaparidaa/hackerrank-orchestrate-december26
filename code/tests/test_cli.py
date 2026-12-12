"""Black-box tests for the HRO 1.1 command-line entry point."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
MAIN_PATH = REPOSITORY_ROOT / "code" / "main.py"


class CliTests(unittest.TestCase):
    def run_cli(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(MAIN_PATH), *arguments],
            cwd=REPOSITORY_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )

    def test_help_is_harmless_and_documents_disabled_default(self) -> None:
        result = self.run_cli("--help")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--provider {disabled}", result.stdout)
        self.assertIn("HRO 1.1 performs no dataset", result.stdout)
        self.assertIn("network calls", result.stdout)

    def test_show_config_requires_no_api_key_or_network(self) -> None:
        result = self.run_cli("--show-config")

        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads(result.stdout)
        self.assertEqual(summary["provider"], "disabled")
        self.assertFalse(summary["network_calls_enabled"])
        self.assertFalse(summary["api_key_required"])
        self.assertEqual(summary["dataset_dir"], str(REPOSITORY_ROOT / "dataset"))
        self.assertEqual(summary["output_csv"], str(REPOSITORY_ROOT / "output.csv"))
