"""Command-line interface for Recheck."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from recheck import __version__
from recheck.doctor import format_doctor_human, run_doctor
from recheck.protocol.compat import parse_core_model
from recheck.protocol.errors import ProtocolError
from recheck.protocol.models import CORE_MODEL_MAP
from recheck.protocol.schemas import export_schemas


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

    schema_parser = subparsers.add_parser(
        "schema",
        help="Export frozen protocol JSON Schemas (Draft 2020-12).",
    )
    schema_sub = schema_parser.add_subparsers(dest="schema_command", required=True)
    export_parser = schema_sub.add_parser("export", help="Write frozen JSON Schema files.")
    export_parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Destination directory (defaults to package schemas directory).",
    )

    val_parser = subparsers.add_parser(
        "validate",
        help="Validate a JSON file against a frozen v1.0.0 core protocol model.",
    )
    val_parser.add_argument("model", choices=sorted(CORE_MODEL_MAP), help="Core model name.")
    val_parser.add_argument("file", type=Path, help="Path to JSON file to validate.")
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

    if args.command == "schema" and args.schema_command == "export":
        digests = export_schemas(args.out_dir)
        print(json.dumps(digests, indent=2, sort_keys=True, ensure_ascii=False))
        return 0

    if args.command == "validate":
        try:
            raw = json.loads(args.file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
            return 1
        try:
            parsed = parse_core_model(args.model, raw)
        except ProtocolError as exc:
            print(json.dumps({"ok": False, **exc.to_dict()}, ensure_ascii=False))
            return 1
        print(parsed.to_canonical_json())
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
