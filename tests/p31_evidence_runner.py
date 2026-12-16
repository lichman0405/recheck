"""Generate deterministic, desensitized P3.1 evidence artifacts (core-only, offline)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any

from recheck.control import (
    ControlController,
    DeterministicHarnessRegistry,
    verify_snapshot_ref,
)
from recheck.control.simulation import run_full_matrix
from recheck.control.workspace import resolve_object_ref
from recheck.protocol import ProtocolError, ProtocolErrorCode, validate_against_schema
from recheck.protocol.canonical import canonical_hash
from recheck.protocol.compat import parse_core_model

HASH_A = "sha256:" + "a" * 64


def _sanitize(obj: Any, replacements: list[tuple[str, str]]) -> Any:
    if isinstance(obj, dict):
        return {k: _sanitize(v, replacements) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v, replacements) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize(v, replacements) for v in obj]
    if isinstance(obj, str):
        out = obj
        for old, new in replacements:
            if old:
                out = out.replace(old, new)
        out = re.sub(r"/home/[^/\s\"']+", "[HOME]", out)
        out = re.sub(r"/Users/[^/\s\"']+", "[HOME]", out)
        return out
    return obj


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def build_sample_artifacts(work_dir: Path) -> dict[str, Any]:
    root = work_dir / "sample_store"
    registry = DeterministicHarnessRegistry(realtime_inject=True)
    receipts_by_command: dict[str, list[dict[str, Any]]] = {}
    transitions: dict[str, list[dict[str, Any]]] = {}
    handoffs: dict[str, dict[str, Any]] = {}
    handoff_validation: dict[str, Any] = {}
    with ControlController(root, registry=registry) as controller:
        identity = {
            "task_data_hash": "sha256:task-data-sample",
            "task_config_hash": "sha256:task-config-sample",
            "grading_policy_version": "grading-v3",
            "tool_versions": {"sure": "1.2.3", "dagmem": "0.4.0", "verifiers": "dev29"},
            "run_identity": "sample-run-identity",
        }
        scope = ("exp-sample", "main", "ep-1")
        session = controller.initialize_scope(
            *scope,
            actor="executor-claude",
            harness="claude",
            goal="P3.1 desensitized sample goal",
            budget=10,
            workspace_files={"docs/说明.txt": "基线文件\n", "src/app.py": "print('v1')\n"},
            identity=identity,
        )
        session.write_file("src/app.py", "print('v2')\n")
        session.write_file("src/新增.py", "# 中文路径样例\n")
        session.commit_workspace("sample commit")

        # pause command
        pause_rcpt = controller.pause(scope, actor="operator", idempotency_key="sample-pause", reason="sample")
        # resume precondition failure + success
        bad_identity = dict(identity)
        bad_identity["task_data_hash"] = "sha256:wrong-task-data"
        bad_resume = controller.resume(
            scope, actor="executor-claude", harness="claude",
            idempotency_key="sample-resume-fail", identity=bad_identity,
        )
        ok_resume = controller.resume(
            scope, actor="executor-claude", harness="claude",
            idempotency_key="sample-resume-ok", identity=identity,
        )
        # pending op before takeover
        session2 = controller.actor_session(scope, "executor-claude")
        session2.dispatch_tool("op-sample-pending", "search_tool", 2, payload={"q": "sample"})
        session2.increment_retry_count(1)
        session2.update_task_state(
            active_evidence_ids=["ev-1"], pending_recheck_ids=["cl-1"], sealed_decision_ids=["dec-1"]
        )
        takeover_rcpt = controller.takeover(
            scope, actor="operator", target_actor="executor-codex",
            target_harness="codex", idempotency_key="sample-takeover", reason="sample handoff",
        )
        normal_handoff = controller.load_handoff(takeover_rcpt.detail["handoff_id"])
        # realtime inject
        inject_rcpt = controller.inject(
            scope, actor="operator", idempotency_key="sample-inject-rt",
            message_id="sample-msg-1", message="please continue with evidence revision",
        )
        # review read-only
        review_session = controller.review(scope, actor="reviewer-sample", idempotency_key="sample-review")
        try:
            review_session.submit_decision({"claim_id": "A", "verdict": "accept"})
            review_rejected = None
        except ProtocolError as exc:
            review_rejected = exc.code.value
        # fork
        fork_rcpt = controller.fork(
            scope, actor="operator", new_branch_id="fork-sample",
            cursor=controller.inspect(scope)["event_cursor"],
            idempotency_key="sample-fork", new_actor="executor-fork", harness="pi",
        )
        # inspect command (persisted receipt)
        controller.inspect(scope, actor="operator", idempotency_key="sample-inspect")
        all_rows = controller.store.list_commands(scope)
        for row in all_rows:
            command = row["command"]
            receipts_by_command.setdefault(command, []).append(row["receipt"])
            transitions[command] = transitions.get(command, []) + controller.receipt_transitions(row["command_id"])
        handoffs["normal_takeover"] = normal_handoff.to_canonical_dict()
        handoff_validation["normal_takeover"] = {
            "schema_errors": validate_against_schema("Handoff", normal_handoff.to_canonical_dict()),
            "strict_model_ok": isinstance(parse_core_model("Handoff", normal_handoff.to_canonical_dict()), object),
            "workspace_snapshot_verified": bool(
                verify_snapshot_ref(normal_handoff.workspace_snapshot_ref, controller.ledger.objects)[0].entries
            ),
            "workspace_diff_verified": controller.verify_diff(normal_handoff.workspace_diff_ref).diff_id,
        }
        sample_summary = {
            "pause_receipt": pause_rcpt.command_id,
            "resume_failed_receipt": bad_resume.command_id,
            "resume_failed_error_code": bad_resume.error_code,
            "resume_ok_receipt": ok_resume.command_id,
            "takeover_receipt": takeover_rcpt.command_id,
            "inject_receipt": inject_rcpt.command_id,
            "review_receipt": review_session.receipt.command_id,
            "review_write_rejected_error": review_rejected,
            "fork_receipt": fork_rcpt.command_id,
            "receipt_commands": sorted(receipts_by_command),
            "handoff_schema_errors": handoff_validation["normal_takeover"]["schema_errors"],
        }

    # Degraded no-realtime sample
    degraded_root = work_dir / "sample_degraded_store"
    degraded_registry = DeterministicHarnessRegistry(realtime_inject=False)
    with ControlController(degraded_root, registry=degraded_registry) as controller:
        scope = ("exp-sample-degraded", "main", "ep-1")
        session = controller.initialize_scope(
            *scope, actor="executor-pi", harness="pi", goal="degraded inject sample", budget=8,
            workspace_files={"base.txt": "base\n"},
        )
        session.write_file("committed.txt", "committed\n")
        session.commit_workspace("sample c1")
        session.record_receipt(idempotency_key="sample-paid", tool_name="paid_tool", input_hash=HASH_A, cost=2)
        session.dispatch_tool("op-sample-degraded", "search_tool", 2)
        session.increment_retry_count(2)
        session.write_file("draft.txt", "uncommitted draft content\n")
        degraded_rcpt = controller.inject(
            scope, actor="operator", idempotency_key="sample-inject-degraded",
            message_id="sample-msg-degraded", message="switch session",
        )
        degraded_handoff = controller.load_handoff(degraded_rcpt.detail["handoff_id"])
        handoffs["degraded_inject"] = degraded_handoff.to_canonical_dict()
        handoff_validation["degraded_inject"] = {
            "schema_errors": validate_against_schema("Handoff", degraded_handoff.to_canonical_dict()),
            "strict_model_ok": isinstance(
                parse_core_model("Handoff", degraded_handoff.to_canonical_dict()), object
            ),
            "degraded_mode": degraded_handoff.degraded_mode,
            "lost_uncommitted_note_present": bool(degraded_handoff.lost_uncommitted_note),
        }
        transitions[degraded_rcpt.command_id] = controller.receipt_transitions(degraded_rcpt.command_id)
        degraded_payload = {
            "receipt": degraded_rcpt.to_canonical_dict(),
            "handoff": degraded_handoff.to_canonical_dict(),
            "transitions": transitions[degraded_rcpt.command_id],
        }
        sample_summary["degraded_receipt"] = degraded_rcpt.command_id
        sample_summary["degraded_handoff_schema_errors"] = handoff_validation["degraded_inject"]["schema_errors"]

    replacements = [(str(work_dir), "[WORKDIR]"), (str(root), "[WORKDIR]"), (str(degraded_root), "[WORKDIR]")]
    return {
        "capability_matrix_realtime": _sanitize(registry.capability_matrix(), replacements),
        "capability_matrix_no_realtime": _sanitize(degraded_registry.capability_matrix(), replacements),
        "sample_summary": _sanitize(sample_summary, replacements),
        "handoffs": _sanitize(handoffs, replacements),
        "handoff_validation": _sanitize(handoff_validation, replacements),
        "receipts": _sanitize(receipts_by_command, replacements),
        "transitions": _sanitize(transitions, replacements),
        "degraded_sample": _sanitize(degraded_payload, replacements),
    }


def run_cross_process_check(work_dir: Path) -> dict[str, Any]:
    root = work_dir / "cross_process_store"
    with ControlController(root, registry=DeterministicHarnessRegistry(realtime_inject=True)) as controller:
        scope = ("exp-xproc", "main", "ep")
        session = controller.initialize_scope(
            *scope, actor="executor-a", harness="claude", goal="cross-process sample", budget=12,
            workspace_files={"base.txt": "base\n"},
        )
        session.write_file("committed.txt", "c1\n")
        session.commit_workspace("c1")
        session.record_receipt(idempotency_key="xp-paid", tool_name="paid", input_hash=HASH_A, cost=2)
        session.dispatch_tool("op-xp", "search", 3)
        session.increment_retry_count(2)
        pause_rcpt = controller.pause(scope, actor="operator", idempotency_key="xp-pause")
        resume_rcpt = controller.resume(scope, actor="executor-a", harness="claude", idempotency_key="xp-resume")
        takeover = controller.takeover(
            scope, actor="operator", target_actor="executor-b", target_harness="codex",
            idempotency_key="xp-takeover",
        )
        before = controller.inspect(scope, idempotency_key="xp-inspect-before")
        receipts_before = {r["command_id"]: r for r in before["control_receipts"]}
        handoff_id = takeover.detail["handoff_id"]
    script = r"""
import json, sys
from recheck.control import ControlController
root, exp, branch, ep, actor = sys.argv[1:6]
with ControlController(root) as c:
    scope = (exp, branch, ep)
    view = c.inspect(scope)
    out = {
        "epoch": view["epoch"],
        "active_writer": view["active_writer"],
        "paused": view["paused"],
        "budget": view["budget"],
        "retry_count": view["retry_count"],
        "event_cursor": view["event_cursor"],
        "pending_operations": view["pending_operations"],
        "latest_handoff_id": view["latest_handoff"]["handoff_id"],
        "receipts": {r["command_id"]: r for r in view["control_receipts"]},
        "transitions_takeover": view["control_receipt_transitions"],
        "view_digest": c.ledger.assert_view_consistent().digest,
    }
    s = c.actor_session(scope, actor)
    s.write_file("restart.txt", "after restart\n")
    commit = s.commit_workspace("restart commit")
    verified = s.verify_operation("op-xp", executed=True)
    out["restart_commit_seq"] = commit.event_seq
    out["verified_status"] = verified.operation.status
    out["after_budget"] = c.inspect(scope)["budget"]
    out["after_retry"] = c.inspect(scope)["retry_count"]
    out["after_pending"] = c.inspect(scope)["pending_operations"]
    print(json.dumps(out, sort_keys=True))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script, str(root), "exp-xproc", "main", "ep", "executor-b"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"cross-process worker failed: {proc.stdout!r} {proc.stderr!r}")
    sub = json.loads(proc.stdout.strip().splitlines()[-1])
    receipts_preserved = all(
        sub["receipts"].get(cid) == receipt for cid, receipt in receipts_before.items()
    )
    result = {
        "before_epoch": before["epoch"],
        "after_epoch": sub["epoch"],
        "resume_epoch_after": resume_rcpt.epoch_after,
        "takeover_epoch_after": takeover.epoch_after,
        "before_budget": before["budget"],
        "after_budget_before_worker_actions": sub["budget"],
        "before_retry_count": before["retry_count"],
        "after_retry_count": sub["retry_count"],
        "before_event_cursor": before["event_cursor"],
        "after_event_cursor": sub["event_cursor"],
        "pending_before": [o["operation_id"] for o in before["pending_operations"]],
        "pending_after": [o["operation_id"] for o in sub["pending_operations"]],
        "latest_handoff_id": handoff_id,
        "persisted_handoff_id": sub["latest_handoff_id"],
        "receipts_persisted_count": len(receipts_before),
        "receipts_identical_after_restart": receipts_preserved,
        "transitions_takeover": sub["transitions_takeover"].get(takeover.command_id),
        "restart_verified_status": sub["verified_status"],
        "final_budget": sub["after_budget"],
        "final_retry_count": sub["after_retry"],
        "final_pending_operations": sub["after_pending"],
    }
    result["all_persisted_and_consistent"] = bool(
        result["before_epoch"] == result["after_epoch"] == result["takeover_epoch_after"]
        and result["resume_epoch_after"] + 1 == result["after_epoch"]
        and result["before_budget"] == result["after_budget_before_worker_actions"]
        and result["before_retry_count"] == result["after_retry_count"] == 2
        and result["before_event_cursor"] == result["after_event_cursor"]
        and result["pending_before"] == result["pending_after"] == ["op-xp"]
        and result["latest_handoff_id"] == result["persisted_handoff_id"]
        and result["receipts_identical_after_restart"]
        and result["restart_verified_status"] == "applied"
    )
    return result


def run_safety_checks(work_dir: Path) -> dict[str, Any]:
    root = work_dir / "safety_store"
    result: dict[str, Any] = {}
    with ControlController(root) as controller:
        scope = ("exp-safety", "main", "ep")
        session = controller.initialize_scope(
            *scope, actor="w", harness="claude", goal="safety checks", budget=10,
            workspace_files={"base.txt": "base\n"},
        )
        session.write_file("a.txt", "A1\n")
        c1 = session.commit_workspace("c1")
        session.dispatch_tool("op-safety", "search", 2)
        session.increment_retry_count(2)
        session.write_file("a.txt", "A2\n")
        c2 = session.commit_workspace("c2")
        takeover = controller.takeover(
            scope, actor="op", target_actor="w2", target_harness="codex", idempotency_key="safety-takeover"
        )
        handoff = controller.load_handoff(takeover.detail["handoff_id"])
        ref = handoff.workspace_snapshot_ref
        digest_hex = resolve_object_ref(ref).split(":", 1)[1]
        (root / "objects" / digest_hex[:2] / digest_hex[2:]).write_bytes(b'{"corrupt":')
        verify_error = None
        try:
            verify_snapshot_ref(ref, controller.ledger.objects)
        except ProtocolError as exc:
            verify_error = exc.code.value
        recovery = controller.recover_handoff(scope, handoff.handoff_id, actor="w3", harness="pi")
        result = {
            "corrupt_snapshot_error_code": verify_error,
            "corruption_detected": recovery.corruption_detected,
            "corruption_kind": recovery.corruption_kind,
            "fallback_checkpoint_matches_prior_commit": recovery.fallback_checkpoint_id == c1.checkpoint_id,
            "fallback_cursor": recovery.fallback_cursor,
            "corrupt_snapshot_not_applied_files": recovery.session.list_files(),
            "preserved_budget": recovery.preserved_budget,
            "preserved_retry_count": recovery.preserved_retry_count,
            "preserved_pending_operations": recovery.preserved_pending_operations,
            "new_epoch": recovery.new_epoch,
            "audit_event_id": recovery.audit_event_id,
            "corruption_audit_persisted": len(controller.inspect(scope)["corruption_audit"]) == 1,
        }
        # Path escape and case collision checks via Workspace API
        from recheck.control import Workspace
        from recheck.control.models import WorkspaceFileEntry, WorkspaceSnapshot
        import datetime as dt
        from recheck.core.objects import ObjectStore

        store = controller.ledger.objects
        sha = "sha256:" + "a" * 64
        obj_ref = store.ref_for_bytes(b"x").rel_path
        target = work_dir / "safety_target"
        ws = Workspace(target)
        ws.write_bytes("sentinel.txt", "keep")
        now = dt.datetime.now(dt.timezone.utc)
        escape_snap = WorkspaceSnapshot(
            snapshot_id="escape",
            entries=(WorkspaceFileEntry(path="../escape.txt", size_bytes=1, sha256=sha, object_ref=obj_ref),),
            created_at=now,
        )
        case_snap = WorkspaceSnapshot(
            snapshot_id="case",
            entries=(
                WorkspaceFileEntry(path="Dir/a.txt", size_bytes=1, sha256=sha, object_ref=obj_ref),
                WorkspaceFileEntry(path="dir/b.txt", size_bytes=1, sha256=sha, object_ref=obj_ref),
            ),
            created_at=now,
        )
        for label, snap in (("path_escape", escape_snap), ("case_conflict", case_snap)):
            code = None
            try:
                ws.apply_snapshot(snap, store)
            except ProtocolError as exc:
                code = exc.code.value
            result[f"{label}_error_code"] = code
            result[f"{label}_target_untouched"] = ws.list_files() == ["sentinel.txt"]
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    sample = build_sample_artifacts(args.work_dir)
    _write_json(args.out_dir / "capability_matrix.json", {
        "realtime_inject_profile": sample["capability_matrix_realtime"],
        "no_realtime_inject_profile": sample["capability_matrix_no_realtime"],
    })
    _write_json(args.out_dir / "sample_handoff.json", sample["handoffs"]["normal_takeover"])
    _write_json(args.out_dir / "sample_degraded_handoff.json", sample["handoffs"]["degraded_inject"])
    _write_json(
        args.out_dir / "sample_control_receipts.json",
        {
            "schema_version": "recheck.p31.sample_receipts.v1",
            "receipts_by_command": sample["receipts"],
            "transitions": sample["transitions"],
            "degraded_inject_sample": sample["degraded_sample"],
            "summary": sample["sample_summary"],
            "handoff_validation": sample["handoff_validation"],
        },
    )

    matrix = run_full_matrix(args.work_dir / "matrix")
    sanitized_matrix = _sanitize(matrix, [(str(args.work_dir), "[WORKDIR]")])
    _write_json(args.out_dir / "handoff_matrix_36.json", sanitized_matrix)

    xproc = run_cross_process_check(args.work_dir)
    _write_json(args.out_dir / "cross_process_persistence.json", _sanitize(xproc, [(str(args.work_dir), "[WORKDIR]")]))

    safety = run_safety_checks(args.work_dir)
    _write_json(args.out_dir / "safety_checks.json", _sanitize(safety, [(str(args.work_dir), "[WORKDIR]")]))

    summary = {
        "schema_version": "recheck.p31.evidence_runner.v1",
        "matrix_total": matrix["total"],
        "matrix_passed": matrix["passed"],
        "matrix_failed": matrix["failed"],
        "cross_process_all_persisted": xproc["all_persisted_and_consistent"],
        "safety_corruption_detected": safety["corruption_detected"],
        "safety_path_escape_error": safety.get("path_escape_error_code"),
        "safety_case_conflict_error": safety.get("case_conflict_error_code"),
        "sample_receipt_commands": sample["sample_summary"]["receipt_commands"],
        "degraded_mode": sample["handoffs"]["degraded_inject"]["degraded_mode"],
        "handoff_schema_errors": sample["sample_summary"]["handoff_schema_errors"],
    }
    _write_json(args.out_dir / "evidence_runner_summary.json", summary)
    print(json.dumps(summary, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
