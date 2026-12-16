"""Deterministic P3.1 simulation matrix: 9 directed handoffs x 4 fault classes = 36 cases."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from recheck.control.controller import ControlController
from recheck.control.harness import DeterministicHarnessRegistry
from recheck.control.models import HARNESS_NAMES
from recheck.control.workspace import resolve_object_ref, verify_snapshot_ref
from recheck.protocol.canonical import canonical_hash
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode
from recheck.protocol.schemas import validate_against_schema

FAULT_CLASSES = (
    "pre_dispatch",
    "post_dispatch_lost_receipt",
    "stale_writer_late_arrival",
    "corrupt_snapshot",
)
HASH_A = "sha256:" + "3" * 64


def _handoff_schema_ok(handoff: dict[str, Any]) -> bool:
    return validate_against_schema("Handoff", handoff) == []


def _corrupt_object(root: Path, ref_or_digest: str, replacement: bytes = b'{"corrupt":') -> None:
    digest = resolve_object_ref(ref_or_digest)
    digest_hex = digest.split(":", 1)[1]
    path = root / "objects" / digest_hex[:2] / digest_hex[2:]
    path.write_bytes(replacement)


def _harness_label(name: str) -> str:
    return f"p3.1-sim-{name}"


def run_handoff_fault_scenario(
    root: Path | str,
    from_harness: str,
    to_harness: str,
    fault: str,
    *,
    budget: int = 12,
) -> dict[str, Any]:
    """Execute one directed handoff + fault scenario and return machine-readable details."""
    if from_harness not in HARNESS_NAMES:
        raise ValueError(f"unknown harness {from_harness!r}")
    if to_harness not in HARNESS_NAMES:
        raise ValueError(f"unknown harness {to_harness!r}")
    if fault not in FAULT_CLASSES:
        raise ValueError(f"unknown fault {fault!r}")
    root_path = Path(root)
    registry = DeterministicHarnessRegistry(realtime_inject=True)
    label = f"{from_harness}->{to_harness}/{fault}"
    exp_id = f"matrix-{from_harness}-{to_harness}-{fault}"
    scope = (exp_id, "main", "ep-1")
    actor_from = f"executor-{from_harness}"
    actor_to = f"executor-{to_harness}"
    result: dict[str, Any] = {
        "case_id": f"{from_harness}->{to_harness}:{fault}",
        "label": label,
        "from_harness": from_harness,
        "to_harness": to_harness,
        "fault": fault,
        "checks": {},
        "passed": False,
    }
    with ControlController(root_path, registry=registry) as controller:
        session = controller.initialize_scope(
            exp_id,
            "main",
            "ep-1",
            actor=actor_from,
            harness=from_harness,
            goal=f"matrix scenario {label}",
            budget=budget,
            workspace_files={"base.txt": f"baseline from {from_harness}\n"},
        )
        caps_matrix = registry.capability_matrix()
        result["capability_declarations"] = {
            name: {
                "cli_version": caps_matrix[name]["cli_version"],
                "auth_status": caps_matrix[name]["auth_status"],
                "endpoint": caps_matrix[name]["endpoint"],
                "mcp_support": caps_matrix[name]["mcp_support"],
                "container_support": caps_matrix[name]["container_support"],
                "supports_realtime_inject": caps_matrix[name]["supports_realtime_inject"],
                "supports_process_snapshot": caps_matrix[name]["supports_process_snapshot"],
            }
            for name in HARNESS_NAMES
        }

        if fault == "pre_dispatch":
            session.write_file("committed.txt", f"committed work by {from_harness}\n")
            commit = session.commit_workspace("baseline committed")
            prepared = session.prepare_tool_call("op-prepared", "paid_tool", 4, payload={"stage": "pre-dispatch"})
            session.write_file("draft.txt", "uncommitted draft before dispatch\n")
            ins_before = controller.inspect(scope, idempotency_key=f"inspect-before-{exp_id}")
            receipt = controller.takeover(
                scope,
                actor="operator",
                target_actor=actor_to,
                target_harness=to_harness,
                idempotency_key=f"takeover-{exp_id}",
                reason=f"pre-dispatch takeover {from_harness}->{to_harness}",
            )
            handoff_row = controller.store.get_handoff(receipt.detail["handoff_id"])
            handoff = controller.load_handoff(receipt.detail["handoff_id"])
            snap, contents = verify_snapshot_ref(handoff.workspace_snapshot_ref, controller.ledger.objects)
            snap_paths = [e.path for e in snap.entries]
            snap_content = {
                e.path: contents[e.sha256].decode("utf-8") for e in snap.entries if e.sha256 in contents
            }
            draft_canceled_error = None
            try:
                session.dispatch_prepared(prepared)
            except ProtocolError as exc:
                draft_canceled_error = exc.code.value
            draft_write_error = None
            try:
                session.write_file("late-draft.txt", "must be rejected")
            except ProtocolError as exc:
                draft_write_error = exc.code.value
            ins_after = controller.inspect(scope, idempotency_key=f"inspect-after-{exp_id}")
            successor = controller.actor_session(scope, actor_to)
            successor_files_before = successor.list_files()
            dispatch = successor.dispatch_tool("op-after", "follow_tool", 2, payload={"stage": "after"})
            resolved = successor.resolve_operation("op-after", "applied")
            successor.write_file("successor.txt", f"completed by {to_harness}\n")
            successor_commit = successor.commit_workspace("successor completion")
            ins_final = controller.inspect(scope, idempotency_key=f"inspect-final-{exp_id}")
            op_prepared = controller.ledger.get_operation_in_scope(scope, "op-prepared")
            checks = {
                "takeover_applied": receipt.status == "applied",
                "epoch_incremented": receipt.epoch_after == receipt.epoch_before + 1,
                "prepared_draft_canceled_stale": draft_canceled_error == ProtocolErrorCode.EPOCH_STALE.value,
                "old_writer_write_rejected": draft_write_error == ProtocolErrorCode.EPOCH_STALE.value,
                "budget_unchanged_before_successor": (
                    ins_after["spent_budget"] == 0 and ins_after["reserved_budget"] == 0
                ),
                "no_prepared_operation_dispatched": op_prepared is None,
                "handoff_schema_valid": _handoff_schema_ok(handoff.to_canonical_dict()),
                "handoff_workspace_excludes_draft": (
                    "draft.txt" not in snap_paths and "committed.txt" in snap_paths
                ),
                "handoff_snapshot_matches_commit": (
                    handoff.workspace_snapshot_ref == commit.snapshot_ref
                    and snap_content.get("committed.txt", "").startswith("committed work")
                ),
                "successor_workspace_clean": (
                    "draft.txt" not in successor_files_before
                    and "committed.txt" in successor_files_before
                ),
                "cancelled_draft_recorded": any(
                    e.get("path") == "draft.txt" for e in receipt.detail.get("cancelled_drafts", [])
                ),
                "successor_completed_followup": (
                    dispatch.operation is not None
                    and resolved.operation is not None
                    and resolved.operation.status == "applied"
                    and ins_final["spent_budget"] == 2
                    and ins_final["remaining_budget"] == budget - 2
                ),
                "successor_committed": successor_commit.snapshot_ref is not None,
                "handoff_remaining_budget": handoff.remaining_budget == budget,
                "handoff_validated_schema_again": _handoff_schema_ok(handoff_row["handoff"]),
            }
            result.update(
                {
                    "epoch_before": receipt.epoch_before,
                    "epoch_after": receipt.epoch_after,
                    "handoff_id": handoff.handoff_id,
                    "handoff_event_cursor": handoff.event_cursor,
                    "cancelled_drafts": [e.get("path") for e in receipt.detail.get("cancelled_drafts", [])],
                    "remaining_budget": ins_final["remaining_budget"],
                    "spent_budget": ins_final["spent_budget"],
                }
            )
            result["checks"] = checks

        elif fault == "post_dispatch_lost_receipt":
            begin = session.dispatch_tool("op-lost", "search_tool", 4, payload={"query": "lost-receipt"})
            budget_after_dispatch = controller.inspect(scope, idempotency_key=f"inspect-dispatch-{exp_id}")["budget"]
            receipt = controller.takeover(
                scope,
                actor="operator",
                target_actor=actor_to,
                target_harness=to_harness,
                idempotency_key=f"takeover-{exp_id}",
                reason="post-dispatch lost receipt takeover",
            )
            handoff = controller.load_handoff(receipt.detail["handoff_id"])
            pending_in_handoff = [op.model_dump(mode="json") for op in handoff.pending_operations]
            successor = controller.actor_session(scope, actor_to)
            blocked_error = None
            try:
                successor.dispatch_tool("op-dependent", "follow_tool", 1, depends_on=["op-lost"])
            except ProtocolError as exc:
                blocked_error = exc.code.value
            dep_op = controller.ledger.get_operation_in_scope(scope, "op-dependent")
            ins_blocked = controller.inspect(scope, idempotency_key=f"inspect-blocked-{exp_id}")
            verified = successor.verify_operation("op-lost", executed=True, executor_evidence={"query": "confirmed"})
            successor.dispatch_tool("op-dependent", "follow_tool", 1)
            dep_resolved = successor.resolve_operation("op-dependent", "applied")
            successor.write_file("done.txt", "post-dispatch recovered\n")
            successor_commit = successor.commit_workspace("post-dispatch completion")
            ins_final = controller.inspect(scope, idempotency_key=f"inspect-final-{exp_id}")
            checks = {
                "operation_dispatched_before_takeover": (
                    begin.operation is not None and begin.operation.status == "dispatched"
                ),
                "budget_reserved_on_dispatch": (
                    budget_after_dispatch["reserved"] == 4 and budget_after_dispatch["remaining"] == budget - 4
                ),
                "takeover_applied": receipt.status == "applied",
                "epoch_incremented": receipt.epoch_after == receipt.epoch_before + 1,
                "operation_marked_outcome_unknown": any(
                    op["operation_id"] == "op-lost" and op["status"] == "outcome_unknown"
                    for op in pending_in_handoff
                ),
                "reservation_preserved": (
                    any(op["reserved_cost"] == 4 for op in pending_in_handoff)
                    and handoff.remaining_budget == budget - 4
                ),
                "handoff_schema_valid": _handoff_schema_ok(handoff.to_canonical_dict()),
                "dependent_action_blocked": blocked_error == ProtocolErrorCode.DEPENDENCY_BLOCKED.value,
                "blocked_action_not_dispatched": dep_op is None,
                "budget_unchanged_while_blocked": (
                    ins_blocked["reserved_budget"] == 4 and ins_blocked["spent_budget"] == 0
                ),
                "verified_by_operation_id": (
                    verified.operation is not None and verified.operation.status == "applied"
                ),
                "dependent_completed_after_verification": (
                    dep_resolved.operation is not None and dep_resolved.operation.status == "applied"
                ),
                "budget_final_accounting": (
                    ins_final["spent_budget"] == 5
                    and ins_final["reserved_budget"] == 0
                    and ins_final["remaining_budget"] == budget - 5
                ),
                "successor_committed": successor_commit.snapshot_ref is not None,
            }
            result.update(
                {
                    "epoch_before": receipt.epoch_before,
                    "epoch_after": receipt.epoch_after,
                    "handoff_id": handoff.handoff_id,
                    "handoff_pending_operations": pending_in_handoff,
                    "blocked_error": blocked_error,
                    "remaining_budget": ins_final["remaining_budget"],
                    "spent_budget": ins_final["spent_budget"],
                    "reserved_budget": ins_final["reserved_budget"],
                }
            )
            result["checks"] = checks

        elif fault == "stale_writer_late_arrival":
            session.write_file("committed.txt", f"v1 by {from_harness}\n")
            session.commit_workspace("pre-takeover committed")
            session.dispatch_tool("op-inflight", "long_tool", 2, payload={"stage": "inflight"})
            old_token = session.token
            receipt = controller.takeover(
                scope,
                actor="operator",
                target_actor=actor_to,
                target_harness=to_harness,
                idempotency_key=f"takeover-{exp_id}",
                reason="stale writer takeover",
            )
            ins_before = controller.inspect(scope, idempotency_key=f"inspect-before-{exp_id}")
            events_before = len(controller.ledger.get_events(scope))
            stale_attempts: list[dict[str, Any]] = []

            def _attempt(name: str, func: Any) -> None:
                try:
                    func()
                    stale_attempts.append({"attempt": name, "rejected": False, "error_code": None})
                except ProtocolError as exc:
                    stale_attempts.append({"attempt": name, "rejected": True, "error_code": exc.code.value})

            _attempt(
                "ledger_record_receipt",
                lambda: controller.ledger.record_receipt(
                    old_token,
                    idempotency_key="stale-receipt",
                    tool_name="paid_tool",
                    input_hash=HASH_A,
                    cost=1,
                    expected_version=controller.ledger.get_scope_version(scope),
                ),
            )
            _attempt(
                "ledger_begin_operation",
                lambda: controller.ledger.begin_operation(
                    old_token,
                    operation_id="op-stale",
                    idempotency_key="stale-begin",
                    tool_name="paid_tool",
                    input_hash=HASH_A,
                    cost=1,
                    expected_version=controller.ledger.get_scope_version(scope),
                ),
            )
            _attempt(
                "session_dispatch_tool",
                lambda: session.dispatch_tool("op-stale-2", "paid_tool", 1),
            )
            _attempt(
                "session_resolve_operation",
                lambda: session.resolve_operation("op-inflight", "applied"),
            )
            _attempt(
                "session_write_file",
                lambda: session.write_file("late.txt", "late arrival\n"),
            )
            _attempt(
                "session_commit_workspace",
                lambda: session.commit_workspace("stale commit"),
            )
            _attempt(
                "session_merge_workspace",
                lambda: session.merge_workspace("stale merge"),
            )
            ins_after = controller.inspect(scope, idempotency_key=f"inspect-after-{exp_id}")
            events_after = len(controller.ledger.get_events(scope))
            stale_successes = sum(1 for a in stale_attempts if not a["rejected"])
            successor = controller.actor_session(scope, actor_to)
            successor.write_file("new-epoch.txt", f"written by {to_harness}\n")
            successor_commit = successor.commit_workspace("post-takeover commit")
            ins_final = controller.inspect(scope, idempotency_key=f"inspect-final-{exp_id}")
            checks = {
                "takeover_applied": receipt.status == "applied",
                "epoch_incremented": receipt.epoch_after == receipt.epoch_before + 1,
                "all_stale_attempts_rejected": all(a["rejected"] for a in stale_attempts),
                "stale_attempts_count": len(stale_attempts),
                "stale_successes_zero": stale_successes == 0,
                "all_stale_errors_epoch_stale": all(
                    a["error_code"] == ProtocolErrorCode.EPOCH_STALE.value for a in stale_attempts
                ),
                "ledger_unchanged_after_stale_attempts": events_after == events_before,
                "budget_unchanged_after_stale_attempts": (
                    ins_after["budget"] == ins_before["budget"]
                    and ins_after["epoch"] == ins_before["epoch"]
                ),
                "pending_inflight_preserved": any(
                    op["operation_id"] == "op-inflight" for op in ins_after["pending_operations"]
                ),
                "new_writer_workspace_isolated": (
                    "late.txt" not in successor.list_files()
                    and "new-epoch.txt" in successor.list_files()
                ),
                "new_writer_commit_succeeded": (
                    successor_commit.snapshot_ref is not None and ins_final["event_cursor"] > ins_after["event_cursor"]
                ),
            }
            result.update(
                {
                    "epoch_before": receipt.epoch_before,
                    "epoch_after": receipt.epoch_after,
                    "stale_attempts": stale_attempts,
                    "stale_successes": stale_successes,
                    "remaining_budget": ins_final["remaining_budget"],
                    "reserved_budget": ins_final["reserved_budget"],
                }
            )
            result["checks"] = checks

        elif fault == "corrupt_snapshot":
            session.write_file("a.txt", "A1\n")
            commit1 = session.commit_workspace("commit 1")
            session.record_receipt(
                idempotency_key=f"paid-{exp_id}",
                tool_name="paid_tool",
                input_hash=canonical_hash({"case": label}),
                cost=2,
            )
            session.dispatch_tool("op-pending", "search_tool", 3, payload={"stage": "pending"})
            session.increment_retry_count(2)
            session.write_file("a.txt", "A2\n")
            session.write_file("b.txt", "B2\n")
            commit2 = session.commit_workspace("commit 2")
            receipt = controller.takeover(
                scope,
                actor="operator",
                target_actor=actor_to,
                target_harness=to_harness,
                idempotency_key=f"takeover-{exp_id}",
                reason="corrupt snapshot takeover",
            )
            handoff = controller.load_handoff(receipt.detail["handoff_id"])
            corrupt_ref = handoff.workspace_snapshot_ref
            _corrupt_object(root_path, corrupt_ref)
            verify_rejected = None
            try:
                verify_snapshot_ref(corrupt_ref, controller.ledger.objects)
            except ProtocolError as exc:
                verify_rejected = exc.code.value
            recovery = controller.recover_handoff(
                scope,
                handoff.handoff_id,
                actor=f"recovery-{to_harness}",
                harness=to_harness,
            )
            recovered_files = recovery.session.list_files() if recovery.session is not None else []
            recovered_a = ""
            if recovery.session is not None and "a.txt" in recovered_files:
                recovered_a = recovery.session.read_file("a.txt").decode("utf-8")
            ins_after = controller.inspect(scope, idempotency_key=f"inspect-after-{exp_id}")
            audit_payload = None
            for ev in controller.ledger.get_events(scope):
                payload = ev.payload or {}
                if isinstance(payload, dict) and payload.get("control_action") == "corruption_detected":
                    audit_payload = payload
            if recovery.session is not None:
                recovery.session.verify_operation("op-pending", executed=False)
                recovery.session.write_file("c.txt", "C-after-fallback\n")
                recovery.session.commit_workspace("post-fallback commit")
            ins_final = controller.inspect(scope, idempotency_key=f"inspect-final-{exp_id}")
            checks = {
                "takeover_applied": receipt.status == "applied",
                "corruption_detected": recovery.corruption_detected,
                "corruption_kind_workspace_snapshot": recovery.corruption_kind == "workspace_snapshot",
                "corrupt_snapshot_verification_raises": (
                    verify_rejected == ProtocolErrorCode.WORKSPACE_SNAPSHOT_CORRUPT.value
                ),
                "corrupt_snapshot_not_applied": (
                    "b.txt" not in recovered_files and recovered_a.strip() == "A1"
                ),
                "fallback_to_consistent_checkpoint": (
                    recovery.fallback_checkpoint_id == commit1.checkpoint_id
                    and recovery.fallback_cursor == commit1.event_seq
                ),
                "audit_event_recorded": (
                    recovery.audit_event_id is not None
                    and audit_payload is not None
                    and audit_payload.get("corruption_kind") == "workspace_snapshot"
                ),
                "corruption_audit_persisted": len(ins_after["corruption_audit"]) >= 1,
                "budget_spent_preserved": ins_after["spent_budget"] == 2,
                "budget_reserved_preserved": ins_after["reserved_budget"] == 3,
                "budget_remaining_preserved": ins_after["remaining_budget"] == budget - 5,
                "retry_count_preserved": ins_after["retry_count"] == 2,
                "pending_operation_preserved": (
                    len(ins_after["pending_operations"]) == 1
                    and ins_after["pending_operations"][0]["operation_id"] == "op-pending"
                    and ins_after["pending_operations"][0]["status"] == "outcome_unknown"
                    and ins_after["pending_operations"][0]["reserved_cost"] == 3
                ),
                "fallback_new_epoch": recovery.new_epoch == receipt.epoch_after + 1,
                "post_fallback_continue_allowed": (
                    ins_final["reserved_budget"] == 0
                    and ins_final["spent_budget"] == 2
                    and ins_final["event_cursor"] > ins_after["event_cursor"]
                ),
                "corrupt_snapshot_not_reused_on_commit": commit2.snapshot_ref == corrupt_ref,
            }
            result.update(
                {
                    "epoch_before": receipt.epoch_before,
                    "epoch_after": receipt.epoch_after,
                    "recovery_epoch": recovery.new_epoch,
                    "handoff_id": handoff.handoff_id,
                    "corrupted_snapshot_ref": corrupt_ref,
                    "fallback_checkpoint_id": recovery.fallback_checkpoint_id,
                    "fallback_cursor": recovery.fallback_cursor,
                    "audit_event_id": recovery.audit_event_id,
                    "recovered_files": recovered_files,
                    "preserved_budget": recovery.preserved_budget,
                    "preserved_retry_count": recovery.preserved_retry_count,
                    "preserved_pending_operations": recovery.preserved_pending_operations,
                    "remaining_budget": ins_final["remaining_budget"],
                    "spent_budget": ins_final["spent_budget"],
                    "retry_count": ins_final["retry_count"],
                }
            )
            result["checks"] = checks

        result["passed"] = bool(result["checks"]) and all(result["checks"].values())
        if not result["passed"]:
            failed = sorted(k for k, v in result["checks"].items() if not v)
            result["failed_checks"] = failed
        controller.ledger.assert_view_consistent()
    return result


def run_full_matrix(
    workspace_root: Path | str,
    *,
    output_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run all 3x3 harness handoffs x 4 faults = 36 deterministic scenarios."""
    base = Path(workspace_root)
    base.mkdir(parents=True, exist_ok=True)
    cases: list[dict[str, Any]] = []
    for from_harness in HARNESS_NAMES:
        for to_harness in HARNESS_NAMES:
            for fault in FAULT_CLASSES:
                root = base / f"{from_harness}__to__{to_harness}__{fault}"
                cases.append(run_handoff_fault_scenario(root, from_harness, to_harness, fault))
    summary = {
        "schema_version": "recheck.p31.handoff_matrix.v1",
        "handoffs": list(HARNESS_NAMES),
        "faults": list(FAULT_CLASSES),
        "total": len(cases),
        "passed": sum(1 for c in cases if c["passed"]),
        "failed": sum(1 for c in cases if not c["passed"]),
        "cases": cases,
    }
    if output_path is not None:
        Path(output_path).write_text(
            json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return summary
