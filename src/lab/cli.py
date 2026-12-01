"""Command-line entry point: `lab <command>`.

Commands are added module by module (docs/DESIGN.md §11). Only `info` exists in the skeleton.
"""

from __future__ import annotations

import argparse
import platform
import sys

from lab import __version__

SUBPACKAGES = ("core", "runtimes", "benchmarking", "evaluation", "experiments", "analysis", "api")


def _info(_: argparse.Namespace) -> int:
    print(f"open-llm-systems-lab {__version__}")
    print(f"python {platform.python_version()} on {platform.platform()}")
    print("subpackages: " + ", ".join(SUBPACKAGES))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lab", description="Open LLM Systems Lab")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info", help="show version and environment").set_defaults(func=_info)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
