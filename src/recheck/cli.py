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
from recheck.control import ControlController, DeterministicHarnessRegistry, RunIdentity
from recheck.protocol.canonical import canonical_json_str, format_utc_rfc3339
import datetime as _dt


def _add_control_scope_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", type=Path, required=True, help="Ledger/control root directory.")
    parser.add_argument("--experiment", required=True, help="Experiment id.")
    parser.add_argument("--branch", required=True, help="Branch id.")
    parser.add_argument("--episode", required=True, help="Episode id.")
    parser.add_argument(
        "--no-realtime-inject",
        action="store_true",
        help="Configure deterministic simulated harnesses without realtime inject capability.",
    )


def _build_control_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    ctrl_parser = subparsers.add_parser(
        "control",
        help="P3.1 takeover control commands (pause/inspect/inject/review/takeover/resume/fork).",
    )
    ctrl_sub = ctrl_parser.add_subparsers(dest="control_command", required=True)

    init_p = ctrl_sub.add_parser("init", help="Initialize a controlled scope.")
    _add_control_scope_args(init_p)
    init_p.add_argument("--actor", required=True)
    init_p.add_argument("--harness", choices=("claude", "codex", "pi"), required=True)
    init_p.add_argument("--goal", required=True)
    init_p.add_argument("--budget", type=int, required=True)
    init_p.add_argument("--files-json", default=None, help="JSON object mapping relative paths to string contents.")
    init_p.add_argument("--identity-json", default=None, help="JSON object for RunIdentity preconditions.")

    pause_p = ctrl_sub.add_parser("pause", help="Pause execution, increment epoch, revoke lease.")
    _add_control_scope_args(pause_p)
    pause_p.add_argument("--actor", required=True)
    pause_p.add_argument("--idempotency-key", required=True)
    pause_p.add_argument("--reason", default="")

    inspect_p = ctrl_sub.add_parser("inspect", help="Read-only authoritative state view.")
    _add_control_scope_args(inspect_p)
    inspect_p.add_argument("--actor", default="control:inspect")
    inspect_p.add_argument("--idempotency-key", default=None)

    inject_p = ctrl_sub.add_parser("inject", help="Inject a message (realtime or degraded restart).")
    _add_control_scope_args(inject_p)
    inject_p.add_argument("--actor", required=True)
    inject_p.add_argument("--idempotency-key", required=True)
    inject_p.add_argument("--message-id", required=True)
    inject_p.add_argument("--message", required=True)
    inject_p.add_argument("--target-actor", default=None)

    review_p = ctrl_sub.add_parser("review", help="Start a read-only review session.")
    _add_control_scope_args(review_p)
    review_p.add_argument("--actor", required=True)
    review_p.add_argument("--idempotency-key", required=True)
    review_p.add_argument("--reviewer", default=None)
    review_p.add_argument("--cursor", type=int, default=None)

    takeover_p = ctrl_sub.add_parser("takeover", help="Hand off active execution to another actor/harness.")
    _add_control_scope_args(takeover_p)
    takeover_p.add_argument("--actor", required=True)
    takeover_p.add_argument("--target-actor", required=True)
    takeover_p.add_argument("--target-harness", choices=("claude", "codex", "pi"), required=True)
    takeover_p.add_argument("--idempotency-key", required=True)
    takeover_p.add_argument("--reason", default="")

    resume_p = ctrl_sub.add_parser("resume", help="Resume paused scope after strict identity preflight.")
    _add_control_scope_args(resume_p)
    resume_p.add_argument("--actor", required=True)
    resume_p.add_argument("--harness", choices=("claude", "codex", "pi"), required=True)
    resume_p.add_argument("--idempotency-key", required=True)
    resume_p.add_argument("--identity-json", default=None)
    resume_p.add_argument("--task-data-hash", default=None)
    resume_p.add_argument("--task-config-hash", default=None)
    resume_p.add_argument("--grading-policy-version", default=None)
    resume_p.add_argument("--tool-versions-json", default=None)
    resume_p.add_argument("--run-identity", default=None)

    fork_p = ctrl_sub.add_parser("fork", help="Fork a new isolated branch from an event cursor.")
    _add_control_scope_args(fork_p)
    fork_p.add_argument("--actor", required=True)
    fork_p.add_argument("--new-branch", required=True)
    fork_p.add_argument("--cursor", type=int, required=True)
    fork_p.add_argument("--idempotency-key", required=True)
    fork_p.add_argument("--new-actor", default=None)
    fork_p.add_argument("--harness", choices=("claude", "codex", "pi"), default=None)


def _run_control_command(args: argparse.Namespace) -> int:
    registry = DeterministicHarnessRegistry(realtime_inject=not getattr(args, "no_realtime_inject", False))
    scope = (args.experiment, args.branch, args.episode)
    try:
        with ControlController(args.root, registry=registry) as controller:
            cmd = args.control_command
            if cmd == "init":
                files: dict[str, bytes | str] | None = None
                if args.files_json:
                    files = json.loads(args.files_json)
                identity = json.loads(args.identity_json) if args.identity_json else None
                session = controller.initialize_scope(
                    args.experiment,
                    args.branch,
                    args.episode,
                    actor=args.actor,
                    harness=args.harness,
                    goal=args.goal,
                    budget=args.budget,
                    workspace_files=files,
                    identity=identity,
                )
                view = controller.inspect(scope)
                payload = {
                    "ok": True,
                    "command": "init",
                    "scope": list(scope),
                    "epoch": view["epoch"],
                    "budget": view["budget"],
                    "workspace_dir": view["workspace_dir"],
                    "harness": args.harness,
                    "actor": args.actor,
                }
                print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))
                return 0
            if cmd == "pause":
                receipt = controller.pause(
                    scope, actor=args.actor, idempotency_key=args.idempotency_key, reason=args.reason
                )
                print(receipt.to_canonical_json())
                return 0 if receipt.status == "applied" else 1
            if cmd == "inspect":
                view = controller.inspect(
                    scope, actor=args.actor, idempotency_key=args.idempotency_key
                )
                print(json.dumps(view, indent=2, sort_keys=True, ensure_ascii=False))
                return 0
            if cmd == "inject":
                receipt = controller.inject(
                    scope,
                    actor=args.actor,
                    idempotency_key=args.idempotency_key,
                    message_id=args.message_id,
                    message=args.message,
                    target_actor=args.target_actor,
                )
                print(receipt.to_canonical_json())
                return 0 if receipt.status == "applied" else 1
            if cmd == "review":
                session = controller.review(
                    scope,
                    actor=args.actor,
                    idempotency_key=args.idempotency_key,
                    reviewer=args.reviewer,
                    cursor=args.cursor,
                )
                payload = session.receipt.to_canonical_dict()
                payload["session_id"] = session.session_id
                payload["event_cursor"] = session.event_cursor
                payload["read_only"] = True
                print(canonical_json_str(payload))
                return 0 if session.receipt.status == "applied" else 1
            if cmd == "takeover":
                receipt = controller.takeover(
                    scope,
                    actor=args.actor,
                    target_actor=args.target_actor,
                    target_harness=args.target_harness,
                    idempotency_key=args.idempotency_key,
                    reason=args.reason,
                )
                print(receipt.to_canonical_json())
                return 0 if receipt.status == "applied" else 1
            if cmd == "resume":
                identity = None
                if args.identity_json:
                    identity = json.loads(args.identity_json)
                tool_versions = json.loads(args.tool_versions_json) if args.tool_versions_json else None
                receipt = controller.resume(
                    scope,
                    actor=args.actor,
                    harness=args.harness,
                    idempotency_key=args.idempotency_key,
                    identity=identity,
                    task_data_hash=args.task_data_hash,
                    task_config_hash=args.task_config_hash,
                    grading_policy_version=args.grading_policy_version,
                    tool_versions=tool_versions,
                    run_identity=args.run_identity,
                )
                print(receipt.to_canonical_json())
                return 0 if receipt.status == "applied" else 1
            if cmd == "fork":
                receipt = controller.fork(
                    scope,
                    actor=args.actor,
                    new_branch_id=args.new_branch,
                    cursor=args.cursor,
                    idempotency_key=args.idempotency_key,
                    new_actor=args.new_actor,
                    harness=args.harness,
                )
                print(receipt.to_canonical_json())
                return 0 if receipt.status == "applied" else 1
    except ProtocolError as exc:
        print(json.dumps({"ok": False, **exc.to_dict()}, ensure_ascii=False, sort_keys=True))
        return 2
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 2
    return 2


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

    demo_parser = subparsers.add_parser(
        "demo",
        help="Run the P7.1 clean-directory offline reproduction demo (4 core flows).",
    )
    demo_parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Directory where sanitized_example.json and repro_summary.json are written.",
    )

    viz_parser = subparsers.add_parser(
        "viz",
        help="Generate a self-contained offline interactive HTML experiment report.",
    )
    viz_parser.add_argument("--out", type=Path, required=True, help="Output path for the standalone HTML report.")
    viz_parser.add_argument(
        "--evidence-dir",
        type=Path,
        default=None,
        help="Root evidence directory (auto-discovers P7.1/02, P5.2/02, P4.1/02, P6.2/01 and ablation_qwen7b_4arm).",
    )
    viz_parser.add_argument(
        "--demo-json",
        type=Path,
        default=None,
        help="Explicit sanitized_example.json path (runs the offline demo if absent).",
    )
    viz_parser.add_argument("--p41-dir", type=Path, default=None, help="Override P4.1 results.json directory.")
    viz_parser.add_argument("--p52-dir", type=Path, default=None, help="Override P5.2 output directory.")
    viz_parser.add_argument("--p62-dir", type=Path, default=None, help="Override P6.2 output directory.")
    viz_parser.add_argument(
        "--ablation-dir",
        type=Path,
        default=None,
        help="Explicit open-model 4-arm ablation directory containing summary.json and episodes.jsonl.",
    )
    viz_parser.add_argument("--lang", choices=("en", "zh"), default="en", help="Initial display language.")
    viz_parser.add_argument("--title", default=None, help="Custom HTML title and header title.")

    _build_control_parser(subparsers)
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

    if args.command == "control":
        return _run_control_command(args)

    if args.command == "demo":
        from recheck.delivery.repro_demo import run_repro_demo
        from recheck.delivery.sanitize import canonical_json_text

        result = run_repro_demo(args.out_dir)
        public = {key: value for key, value in result.items() if key != "out_dir"}
        print(canonical_json_text(public))
        return 0 if result["ok"] else 1

    if args.command == "viz":
        from recheck.delivery.sanitize import sanitize_text
        from recheck.delivery.viz import generate_viz

        try:
            summary = generate_viz(
                args.out,
                evidence_dir=args.evidence_dir,
                demo_json=args.demo_json,
                p41_dir=args.p41_dir,
                p52_dir=args.p52_dir,
                p62_dir=args.p62_dir,
                ablation_dir=args.ablation_dir,
                lang=args.lang,
                title=args.title,
            )
        except Exception as exc:  # fail closed with a sanitized error payload
            print(
                json.dumps(
                    {"ok": False, "error": sanitize_text(str(exc)), "error_type": type(exc).__name__},
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
            return 1
        print(json.dumps(summary, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
        return 0 if summary.get("ok") else 1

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
