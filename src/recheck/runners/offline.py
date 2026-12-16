"""Cold-start offline rescoring CLI.

Usage::

    python -m recheck.runners.offline \
        --export-dir /path/to/export \
        --private-store /path/to/private/scenarios \
        --output /path/to/rescore.json

Only the exported Trace JSONL, saved receipt manifests/ledger copies and the
private scenario library are read.  No verifiers runtime, MCP server or network
endpoint is needed or imported.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from recheck.runners.materials_runtime import rescore_export


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="recheck.runners.offline")
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument("--private-store", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    results = rescore_export(args.export_dir, args.private_store)
    payload = {
        "schema_version": "recheck.offline_rescore.v1",
        "results": results,
        "summary": {
            "total": len(results),
            "scorable": sum(1 for item in results if item["scorable"]),
            "unscorable": sum(1 for item in results if item["status"] == "unscorable"),
            "rescoring_errors": sum(1 for item in results if item["status"] == "rescoring_error"),
        },
        "verifiers_imported": any(
            name == "verifiers" or name.startswith("verifiers.")
            for name in sys.modules
        ),
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(json.dumps({"summary": payload["summary"], "verifiers_imported": payload["verifiers_imported"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
