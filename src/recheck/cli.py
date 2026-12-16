"""Command-line interface for Recheck."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from recheck import __version__
from recheck.doctor import format_doctor_human, run_doctor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="recheck",
        description="Recheck CLI for diagnostics, protocol validation, and benchmark workflows.",
    )
    parser.add_argument("--version", action="version", version=f"recheck {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    doc_parser = subparsers.add_parser(
        "doctor",
        help="Check pinned repository SHAs, local tool versions, containers, and model capabilities (offline only).",
    )
    doc_parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    doc_parser.add_argument(
        "--format",
        choices=("human", "json"),
        default=None,
        help="Output format (human or json).",
    )
    doc_parser.add_argument(
        "--workspace-root",
        type=Path,
        default=None,
        help="Parent directory containing optional sibling repos (verifiers, SURE, dagmem).",
    )
    doc_parser.add_argument("--verifiers-dir", type=Path, default=None, help="Override path to verifiers repository.")
    doc_parser.add_argument("--sure-dir", type=Path, default=None, help="Override path to SURE repository.")
    doc_parser.add_argument("--dagmem-dir", type=Path, default=None, help="Override path to dagmem repository.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "doctor":
        overrides: dict[str, Path] = {}
        if args.verifiers_dir is not None:
            overrides["verifiers"] = args.verifiers_dir
        if args.sure_dir is not None:
            overrides["SURE"] = args.sure_dir
        if args.dagmem_dir is not None:
            overrides["dagmem"] = args.dagmem_dir

        report = run_doctor(workspace_root=args.workspace_root, repo_overrides=overrides)
        emit_json = args.as_json or args.format == "json"
        if emit_json:
            print(report.to_json())
        else:
            print(format_doctor_human(report))
        return report.exit_code

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
