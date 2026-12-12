"""Narrow, side-effect-free command-line entry point for HRO 1.1."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from hro.config import create_config


def build_parser() -> argparse.ArgumentParser:
    """Create the scaffold CLI parser without loading data or providers."""
    parser = argparse.ArgumentParser(
        description=(
            "HackerRank Orchestrate solution scaffold. "
            "HRO 1.1 performs no dataset processing or network calls."
        )
    )
    parser.add_argument(
        "--provider",
        choices=("disabled",),
        default="disabled",
        help="Provider mode. Only the no-network disabled mode exists in HRO 1.1.",
    )
    parser.add_argument(
        "--show-config",
        action="store_true",
        help="Print the non-sensitive resolved configuration as JSON and exit.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the harmless scaffold command.

    Generation is intentionally not available until the data and decision
    stories are implemented.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    config = create_config(provider=args.provider)

    if args.show_config:
        print(json.dumps(config.summary(), sort_keys=True))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
