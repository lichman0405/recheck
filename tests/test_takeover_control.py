"""P3.1 takeover control, strict lease/epoch, read-only review, fork, and portable snapshot tests."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from typing import Any

import pytest

from recheck.control import (
    ControlController,
    DeterministicHarnessRegistry,
    HarnessCapabilities,
    RunIdentity,
    Workspace,
    WorkspaceFileEntry,
    WorkspaceSnapshot,
    compute_diff,
    detect_case_conflicts,
    verify_diff_ref,
    verify_snapshot_ref,
)
from recheck.core.objects import ObjectStore
from recheck.protocol import ProtocolError, ProtocolErrorCode, validate_against_schema
from recheck.protocol.canonical import canonical_hash, canonical_json_str

HASH_A = "sha256:" + "a" * 64


def _controller(tmp_path: Path, *, realtime: bool = True, overrides: dict[str, dict[str, Any]] | None = None) -> ControlController:
    registry = DeterministicHarnessRegistry(realtime_inject=realtime, overrides=overrides)
    return ControlController(tmp_path / "store", registry=registry)


def _identity(**overrides: Any) -> dict[str, Any]:
    base = {
        "task_data_hash": "sha256:task-data-v1",
        "task_config_hash": "sha256:task-config-v1",
        "grading_policy_version": "grading-v3",
        "tool_versions": {"sure": "1.2.3", "dagmem": "0.4.0", "verifiers": "dev29"},
        "run_identity": "run-identity-alpha",
    }
    base.update(overrides)
    return base


def test_capability_matrix_declarations_and_preflight_branches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    realtime = DeterministicHarnessRegistry(realtime_inject=True)
    degraded = DeterministicHarnessRegistry(realtime_inject=False)
    matrix = realtime.capability_matrix()
    assert set(matrix) == {"claude", "codex", "pi"}
    for name in ("claude", "codex", "pi"):
        caps = realtime.capabilities(name)
        assert isinstance(caps, HarnessCapabilities)
        assert caps.cli_version and caps.endpoint.startswith("local://simulated/")
        assert caps.auth_status == "authenticated"
        assert caps.mcp_support is True and caps.container_support is True
        assert caps.supports_realtime_inject is True
        assert caps.supports_process_snapshot is True
        report = caps.preflight_report()
        assert all(report.values())
        assert degraded.capabilities(name).supports_realtime_inject is False
        assert degraded.capabilities(name).preflight_report()["supports_realtime_inject"] is False
    custom = DeterministicHarnessRegistry(
        overrides={
            "claude": {"supports_process_snapshot": False, "container_support": False},
            "codex": {"mcp_support": False},
        }
    )
    assert custom.capabilities("claude").supports_process_snapshot is False
    assert custom.capabilities("claude").container_support is False
    assert custom.capabilities("codex").mcp_support is False

    unauth_registry = DeterministicHarnessRegistry(overrides={"codex": {"auth_status": "unauthenticated"}})
    controller = ControlController(tmp_path / "store", registry=unauth_registry)
    try:
        with pytest.raises(ProtocolError) as exc_init:
            controller.initialize_scope(
                "exp-pre", "main", "ep", actor="w", harness="codex", goal="g", budget=3
            )
        assert exc_init.value.code == ProtocolErrorCode.HARNESS_UNAUTHENTICATED

        session = controller.initialize_scope(
            "exp-pre", "main", "ep", actor="w", harness="claude", goal="g", budget=5
        )
        epoch_before = controller.inspect(session.scope)["epoch"]
        receipt = controller.takeover(
            session.scope,
            actor="op",
            target_actor="w2",
            target_harness="codex",
            idempotency_key="tk-unauth",
        )
        assert receipt.status == "failed"
        assert receipt.error_code == ProtocolErrorCode.HARNESS_UNAUTHENTICATED.value
        assert receipt.epoch_before == epoch_before and receipt.epoch_after == epoch_before
        view = controller.inspect(session.scope)
        assert view["epoch"] == epoch_before
        assert view["active_writer"] == "w"
        assert any(r["command_id"] == receipt.command_id and r["status"] == "failed" for r in view["control_receipts"])
    finally:
        controller.close()


def test_control_receipt_idempotency_replay_and_conflict_across_restart(tmp_path: Path) -> None:
    root = tmp_path / "store"
    controller = ControlController(root)
    try:
        session = controller.initialize_scope(
            "exp-idem", "main", "ep", actor="w", harness="claude", goal="idempotency", budget=6
        )
        receipt1 = controller.pause(session.scope, actor="user", idempotency_key="pause-key-1", reason="first")
        assert receipt1.status == "applied"
        receipt1_replay = controller.pause(
            session.scope, actor="user", idempotency_key="pause-key-1", reason="first"
        )
        assert receipt1_replay.to_canonical_dict() == receipt1.to_canonical_dict()
        assert receipt1_replay.command_id == receipt1.command_id
        with pytest.raises(ProtocolError) as exc_conflict:
            controller.pause(session.scope, actor="user", idempotency_key="pause-key-1", reason="different")
        assert exc_conflict.value.code == ProtocolErrorCode.IDEMPOTENCY_KEY_CONFLICT
        view = controller.inspect(session.scope)
        assert sum(1 for r in view["control_receipts"] if r["idempotency_key"] == "pause-key-1") == 1
    finally:
        controller.close()

    reopened = ControlController(root)
    try:
        receipt_after = reopened.pause(
            ("exp-idem", "main", "ep"), actor="user", idempotency_key="pause-key-1", reason="first"
        )
        assert receipt_after.to_canonical_dict() == receipt1.to_canonical_dict()
        view2 = reopened.inspect(("exp-idem", "main", "ep"))
        persisted = [r for r in view2["control_receipts"] if r["idempotency_key"] == "pause-key-1"]
        assert len(persisted) == 1
        assert persisted[0]["command_id"] == receipt1.command_id
        assert view2["paused"] is True
    finally:
        reopened.close()


def test_inspect_readonly_view_and_persisted_receipt(tmp_path: Path) -> None:
    controller = _controller(tmp_path)
    try:
        session = controller.initialize_scope(
            "exp-ins", "main", "ep", actor="w", harness="pi", goal="inspect me", budget=9,
            workspace_files={"a.txt": "A"},
        )
        session.update_task_state(
            active_evidence_ids=["ev-1", "ev-2"],
            pending_recheck_ids=["cl-9"],
            sealed_decision_ids=["dec-3"],
        )
        session.increment_retry_count(2)
        session.dispatch_tool("op-ins", "search", 2)
        db = controller.ledger.db_path

        def _db_state() -> dict[str, Any]:
            conn = sqlite3.connect(str(db))
            try:
                version = conn.execute(
                    "SELECT version FROM scopes WHERE experiment_id=? AND branch_id=? AND episode_id=?",
                    ("exp-ins", "main", "ep"),
                ).fetchone()[0]
                event_count = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
                lease = conn.execute(
                    "SELECT owner, token, epoch, revoked FROM leases WHERE experiment_id=? AND branch_id=? AND episode_id=?",
                    ("exp-ins", "main", "ep"),
                ).fetchone()
                budget = conn.execute(
                    "SELECT initial_budget, spent, reserved FROM budgets WHERE experiment_id=? AND branch_id=? AND episode_id=?",
                    ("exp-ins", "main", "ep"),
                ).fetchone()
            finally:
                conn.close()
            return {
                "version": int(version),
                "event_count": int(event_count),
                "lease": tuple(lease),
                "budget": tuple(budget),
            }

        before = _db_state()
        view = controller.inspect(session.scope, idempotency_key="inspect-key-1")
        after = _db_state()
        assert before == after  # ledger version, events, lease and budget untouched
        assert view["epoch"] == 1
        assert view["active_writer"] == "w"
        assert view["paused"] is False
        assert view["budget"] == {"initial": 9, "spent": 0, "reserved": 2, "remaining": 7, "available": 7}
        assert view["remaining_budget"] == 7
        assert view["spent_budget"] == 0
        assert view["reserved_budget"] == 2
        assert view["retry_count"] == 2
        assert view["active_evidence_ids"] == ["ev-1", "ev-2"]
        assert view["active_evidence"] == ["ev-1", "ev-2"]
        assert view["pending_recheck_ids"] == ["cl-9"]
        assert view["sealed_decision_ids"] == ["dec-3"]
        assert [op["operation_id"] for op in view["pending_operations"]] == ["op-ins"]
        assert view["pending_operations"][0]["status"] == "dispatched"
        assert view["event_cursor"] == before["version"]
        assert view["latest_handoff"] is None
        assert view["inspect_receipt"]["command"] == "inspect"
        assert view["inspect_receipt"]["status"] == "applied"
        assert view["inspect_receipt"]["effective_seq"] == before["version"]
        assert any(r["command_id"] == view["inspect_receipt"]["command_id"] for r in view["control_receipts"])
        replay = controller.inspect(session.scope, idempotency_key="inspect-key-1")
        assert replay["inspect_receipt"]["command_id"] == view["inspect_receipt"]["command_id"]
        assert _db_state() == before
    finally:
        controller.close()


def test_pause_revokes_lease_blocks_paid_actions_archives_snapshot_and_reconciles(tmp_path: Path) -> None:
    controller = _controller(tmp_path)
    try:
        session = controller.initialize_scope(
            "exp-pause", "main", "ep", actor="w", harness="claude", goal="pause test", budget=8,
            workspace_files={"base.txt": "base"},
        )
        session.write_file("committed.txt", "committed")
        session.commit_workspace("before pause")
        session.dispatch_tool("op-unknown", "paid_tool", 3)
        session.increment_retry_count(2)
        session.write_file("draft.txt", "uncommitted draft")
        receipt = controller.pause(session.scope, actor="user", idempotency_key="pause-1", reason="operator pause")
        assert receipt.status == "applied"
        assert receipt.epoch_before == 1 and receipt.epoch_after == 2
        assert receipt.effective_seq is not None and receipt.effective_seq > 0
        assert receipt.lost_uncommitted_note is not None and "draft.txt" in receipt.lost_uncommitted_note
        assert any(e["path"] == "draft.txt" for e in receipt.lost_uncommitted)
        snap = controller.verify_snapshot(receipt.detail["workspace_snapshot_ref"])
        assert "draft.txt" not in [e.path for e in snap.entries]
        assert "committed.txt" in [e.path for e in snap.entries]
        view = controller.inspect(session.scope)
        assert view["paused"] is True
        assert view["active_writer"] is None
        assert view["epoch"] == 2
        assert view["budget"]["spent"] == 0 and view["budget"]["reserved"] == 3
        assert view["budget"]["remaining"] == 5
        assert view["retry_count"] == 2
        assert len(view["pending_operations"]) == 1
        assert view["pending_operations"][0]["status"] == "outcome_unknown"
        assert view["pending_operations"][0]["reserved_cost"] == 3

        # Old writer is blocked from paid actions, ledger writes, workspace writes and commits.
        old_token = session.token
        version = controller.ledger.get_scope_version(session.scope)
        with pytest.raises(ProtocolError) as exc_ledger:
            controller.ledger.record_receipt(
                old_token,
                idempotency_key="old-paid",
                tool_name="paid_tool",
                input_hash=HASH_A,
                cost=1,
                expected_version=version,
            )
        assert exc_ledger.value.code == ProtocolErrorCode.EPOCH_STALE
        for action in (
            lambda: session.dispatch_tool("op-new", "paid_tool", 1),
            lambda: session.record_receipt(idempotency_key="old-paid-2", tool_name="t", input_hash=HASH_A, cost=1),
            lambda: session.write_file("late.txt", "late"),
            lambda: session.commit_workspace("late"),
            lambda: session.merge_workspace("late"),
        ):
            with pytest.raises(ProtocolError) as exc_action:
                action()
            assert exc_action.value.code == ProtocolErrorCode.EPOCH_STALE
        assert controller.ledger.get_budget(session.scope).reserved == 3

        # Repeat pause with a new key fails persistently; same key replays.
        failed = controller.pause(session.scope, actor="user", idempotency_key="pause-2", reason="again")
        assert failed.status == "failed"
        assert failed.error_code == ProtocolErrorCode.CONTROL_INVALID_STATE.value
        replay = controller.pause(session.scope, actor="user", idempotency_key="pause-1", reason="operator pause")
        assert replay.to_canonical_dict() == receipt.to_canonical_dict()
        controller.ledger.assert_view_consistent()
    finally:
        controller.close()


def test_resume_identity_preconditions_and_budget_retry_preservation(tmp_path: Path) -> None:
    root = tmp_path / "store"
    controller = ControlController(root)
    try:
        session = controller.initialize_scope(
            "exp-res", "main", "ep", actor="w", harness="codex", goal="resume test", budget=10,
            identity=_identity(),
        )
        session.record_receipt(
            idempotency_key="paid-res", tool_name="paid", input_hash=HASH_A, cost=2
        )
        session.dispatch_tool("op-res", "search", 2)
        session.increment_retry_count(3)
        pause_receipt = controller.pause(session.scope, actor="user", idempotency_key="pause-res")
        assert pause_receipt.status == "applied"
        paused_epoch = pause_receipt.epoch_after
        before = controller.inspect(session.scope)
        assert before["budget"] == {"initial": 10, "spent": 2, "reserved": 2, "remaining": 6, "available": 6}
        assert before["retry_count"] == 3

        mismatch_cases = [
            ("task_data_hash", {"task_data_hash": "sha256:other-data"}),
            ("task_config_hash", {"task_config_hash": "sha256:other-config"}),
            ("grading_policy_version", {"grading_policy_version": "grading-v4"}),
            ("tool_versions", {"tool_versions": {"sure": "9.9.9"}}),
            ("run_identity", {"run_identity": "run-identity-beta"}),
        ]
        for idx, (field, patch) in enumerate(mismatch_cases):
            mismatched = _identity(**patch)
            receipt = controller.resume(
                session.scope,
                actor="w",
                harness="codex",
                idempotency_key=f"resume-bad-{idx}",
                identity=mismatched,
            )
            assert receipt.status == "failed"
            assert receipt.error_code == ProtocolErrorCode.RESUME_PRECONDITION_MISMATCH.value
            assert field in receipt.detail["mismatches"]
            assert receipt.epoch_before == paused_epoch and receipt.epoch_after == paused_epoch
            view = controller.inspect(session.scope)
            assert view["paused"] is True
            assert view["epoch"] == paused_epoch
            assert view["budget"] == before["budget"]
            assert view["retry_count"] == 3
            stored = [r for r in view["control_receipts"] if r["idempotency_key"] == f"resume-bad-{idx}"]
            assert stored and stored[0]["status"] == "failed"

        # Partial keyword mismatch also rejected.
        partial = controller.resume(
            session.scope,
            actor="w",
            harness="codex",
            idempotency_key="resume-bad-partial",
            run_identity="run-identity-wrong",
        )
        assert partial.status == "failed"
        assert partial.error_code == ProtocolErrorCode.RESUME_PRECONDITION_MISMATCH.value
        assert "run_identity" in partial.detail["mismatches"]

        ok = controller.resume(
            session.scope,
            actor="w",
            harness="codex",
            idempotency_key="resume-ok",
            identity=_identity(),
        )
        assert ok.status == "applied"
        assert ok.epoch_before == paused_epoch and ok.epoch_after == paused_epoch + 1
        assert ok.detail["identity_verified"] is True
        view = controller.inspect(session.scope)
        assert view["paused"] is False
        assert view["active_writer"] == "w"
        assert view["budget"] == before["budget"]
        assert view["retry_count"] == 3
        assert [op["operation_id"] for op in view["pending_operations"]] == ["op-res"]
    finally:
        controller.close()

    # Fresh controller process/object retains budget, retry count, epoch and pending operations.
    reopened = ControlController(root)
    try:
        view = reopened.inspect(("exp-res", "main", "ep"))
        assert view["budget"] == {"initial": 10, "spent": 2, "reserved": 2, "remaining": 6, "available": 6}
        assert view["retry_count"] == 3
        assert view["epoch"] == ok.epoch_after
        assert view["active_writer"] == "w"
        assert [op["operation_id"] for op in view["pending_operations"]] == ["op-res"]
    finally:
        reopened.close()


@pytest.mark.parametrize("harness", ["claude", "codex", "pi"])
def test_inject_realtime_received_applied_epoch_and_dedupe(
    tmp_path: Path, harness: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    controller = _controller(tmp_path, realtime=True)
    try:
        session = controller.initialize_scope(
            "exp-inj-rt", "main", "ep", actor="w", harness=harness, goal="realtime inject", budget=6,
            workspace_files={"base.txt": "base"},
        )
        session.write_file("committed.txt", "c1")
        session.commit_workspace("c1")
        before = controller.inspect(session.scope, idempotency_key="pre-inj-inspect")
        epoch_before = before["epoch"]
        cursor_before = before["event_cursor"]
        observed: dict[str, Any] = {}
        original_deliver = controller.adapter.deliver_inject

        def spy_deliver(session_id: str, **kwargs: Any) -> dict[str, Any]:
            conn = sqlite3.connect(str(controller.ledger.db_path))
            try:
                row = conn.execute(
                    "SELECT status FROM control_commands WHERE command_id=?",
                    (kwargs["command_id"],),
                ).fetchone()
                trans = [
                    r[0]
                    for r in conn.execute(
                        "SELECT status FROM control_command_transitions WHERE command_id=? ORDER BY transition_id",
                        (kwargs["command_id"],),
                    ).fetchall()
                ]
            finally:
                conn.close()
            observed["command_status_during_delivery"] = row[0] if row else None
            observed["transitions_during_delivery"] = trans
            return original_deliver(session_id, **kwargs)

        monkeypatch.setattr(controller.adapter, "deliver_inject", spy_deliver)
        receipt = controller.inject(
            session.scope,
            actor="operator",
            idempotency_key=f"inject-rt-{harness}-1",
            message_id="msg-1",
            message="please adjust plan",
        )
        assert observed["command_status_during_delivery"] == "received"
        assert observed["transitions_during_delivery"] == ["received"]
        assert receipt.status == "applied"
        assert receipt.degraded_mode is False
        assert receipt.epoch_before == epoch_before and receipt.epoch_after == epoch_before
        assert receipt.effective_seq is not None and receipt.effective_seq > cursor_before
        transitions = controller.receipt_transitions(receipt.command_id)
        assert [t["status"] for t in transitions] == ["received", "applied"]
        assert transitions[1]["effective_seq"] == receipt.effective_seq
        view = controller.inspect(session.scope, idempotency_key=f"post-inj-{harness}")
        assert view["epoch"] == epoch_before
        assert view["active_writer"] == "w"
        assert len(view["inject_messages"]) == 1
        session_messages = controller.adapter.session_messages(view["session_id"])
        assert len(session_messages) == 1
        assert session_messages[0]["message_id"] == "msg-1"
        assert session_messages[0]["effective_seq"] == receipt.effective_seq

        # Same idempotency key replays exact receipt; same key different message conflicts.
        replay = controller.inject(
            session.scope,
            actor="operator",
            idempotency_key=f"inject-rt-{harness}-1",
            message_id="msg-1",
            message="please adjust plan",
        )
        assert replay.to_canonical_dict() == receipt.to_canonical_dict()
        with pytest.raises(ProtocolError) as exc_conflict:
            controller.inject(
                session.scope,
                actor="operator",
                idempotency_key=f"inject-rt-{harness}-1",
                message_id="msg-1",
                message="different message",
            )
        assert exc_conflict.value.code == ProtocolErrorCode.IDEMPOTENCY_KEY_CONFLICT

        # Different idempotency key with the same message_id is deduplicated (no duplicate delivery).
        cursor_before_dedupe = controller.inspect(session.scope)["event_cursor"]
        dedupe = controller.inject(
            session.scope,
            actor="operator",
            idempotency_key=f"inject-rt-{harness}-2",
            message_id="msg-1",
            message="please adjust plan",
        )
        assert dedupe.status == "applied"
        assert dedupe.detail["deduplicated_by_message_id"] is True
        assert dedupe.effective_seq == receipt.effective_seq
        view2 = controller.inspect(session.scope)
        assert view2["event_cursor"] == cursor_before_dedupe
        assert view2["epoch"] == epoch_before
        assert len(view2["inject_messages"]) == 1
        assert len(controller.adapter.session_messages(view2["session_id"])) == 1

        # Original main actor keeps working normally (lease untouched, epoch unchanged).
        session.write_file("after-inject.txt", "ok")
        commit = session.commit_workspace("after inject")
        assert commit.snapshot_ref is not None
    finally:
        controller.close()

    # Dedupe persists across a fresh controller object.
    reopened = ControlController(tmp_path / "store")
    try:
        dedupe2 = reopened.inject(
            ("exp-inj-rt", "main", "ep"),
            actor="operator",
            idempotency_key=f"inject-rt-{harness}-3",
            message_id="msg-1",
            message="please adjust plan",
        )
        assert dedupe2.status == "applied"
        assert dedupe2.detail["deduplicated_by_message_id"] is True
        assert dedupe2.effective_seq == receipt.effective_seq
        assert len(reopened.inspect(("exp-inj-rt", "main", "ep"))["inject_messages"]) == 1
    finally:
        reopened.close()


@pytest.mark.parametrize("harness", ["claude", "codex", "pi"])
def test_inject_degraded_without_realtime_records_loss_and_preserves_state(
    tmp_path: Path, harness: str
) -> None:
    controller = _controller(tmp_path, realtime=False)
    try:
        session = controller.initialize_scope(
            "exp-inj-deg", "main", "ep", actor="w", harness=harness, goal="degraded inject", budget=10,
            workspace_files={"base.txt": "base"},
        )
        session.write_file("committed.txt", "committed v1")
        commit = session.commit_workspace("c1")
        session.record_receipt(idempotency_key="paid-deg", tool_name="paid", input_hash=HASH_A, cost=2)
        session.dispatch_tool("op-pending", "search", 3)
        session.increment_retry_count(2)
        session.write_file("draft.txt", "lost uncommitted content")
        old_token = session.token
        before = controller.inspect(session.scope, idempotency_key="pre-deg-inspect")
        assert before["budget"] == {"initial": 10, "spent": 2, "reserved": 3, "remaining": 5, "available": 5}

        receipt = controller.inject(
            session.scope,
            actor="operator",
            idempotency_key=f"inject-deg-{harness}",
            message_id="msg-deg-1",
            message="fallback instruction",
        )
        assert receipt.status == "applied"
        assert receipt.degraded_mode is True
        assert receipt.epoch_before == 1 and receipt.epoch_after == 2
        assert receipt.effective_seq is not None
        assert receipt.lost_uncommitted_note is not None
        assert "draft.txt" in receipt.lost_uncommitted_note
        assert "realtime" in receipt.lost_uncommitted_note
        assert any(e["path"] == "draft.txt" and e["change"] == "added" for e in receipt.lost_uncommitted)
        assert receipt.detail["degraded_reason"] == "harness_lacks_realtime_inject"
        transitions = controller.receipt_transitions(receipt.command_id)
        assert [t["status"] for t in transitions] == ["received", "applied"]

        view = controller.inspect(session.scope)
        assert view["epoch"] == 2
        assert view["active_writer"] == "w"
        assert view["paused"] is False
        assert view["budget"] == before["budget"]
        assert view["retry_count"] == 2
        assert view["session_id"] != before["session_id"]
        assert [op["operation_id"] for op in view["pending_operations"]] == ["op-pending"]
        assert view["pending_operations"][0]["status"] == "outcome_unknown"
        handoff = controller.load_handoff(receipt.detail["handoff_id"])
        assert handoff.degraded_mode is True
        assert handoff.lost_uncommitted_note is not None and "draft.txt" in handoff.lost_uncommitted_note
        assert handoff.epoch == 2
        assert handoff.remaining_budget == 5
        assert handoff.retry_count == 2
        assert [op.operation_id for op in handoff.pending_operations] == ["op-pending"]
        assert handoff.pending_operations[0].status == "outcome_unknown"
        assert handoff.workspace_snapshot_ref == commit.snapshot_ref
        snap = controller.verify_snapshot(handoff.workspace_snapshot_ref)
        assert "draft.txt" not in [e.path for e in snap.entries]
        assert "committed.txt" in [e.path for e in snap.entries]

        # Old session lost epoch; new session segment starts from committed snapshot only.
        with pytest.raises(ProtocolError) as exc_old:
            session.dispatch_tool("op-old", "paid", 1)
        assert exc_old.value.code == ProtocolErrorCode.EPOCH_STALE
        with pytest.raises(ProtocolError) as exc_old_write:
            session.write_file("late.txt", "late")
        assert exc_old_write.value.code == ProtocolErrorCode.EPOCH_STALE
        new_session = controller.actor_session(session.scope)
        assert new_session.token.epoch == 2
        assert new_session.token.token != old_token.token
        assert "draft.txt" not in new_session.list_files()
        assert "committed.txt" in new_session.list_files()
        new_session.verify_operation("op-pending", executed=False)
        new_session.write_file("resumed.txt", "after degraded restart")
        new_session.commit_workspace("resume commit")
        final = controller.inspect(session.scope)
        assert final["retry_count"] == 2
        assert final["budget"]["spent"] == 2 and final["budget"]["reserved"] == 0
        assert final["budget"]["remaining"] == 8
    finally:
        controller.close()


def test_review_readonly_never_steals_lease_and_rejects_writes(tmp_path: Path) -> None:
    controller = _controller(tmp_path)
    try:
        session = controller.initialize_scope(
            "exp-rev", "main", "ep", actor="w", harness="claude", goal="review test", budget=7,
            workspace_files={"base.txt": "base-v1"},
        )
        session.record_receipt(idempotency_key="rev-paid-1", tool_name="paid", input_hash=HASH_A, cost=1)
        session.write_file("committed.txt", "v1")
        session.commit_workspace("c1")
        db = controller.ledger.db_path

        def _lease_and_version() -> dict[str, Any]:
            conn = sqlite3.connect(str(db))
            try:
                lease = conn.execute(
                    "SELECT owner, token, epoch, revoked FROM leases WHERE experiment_id=? AND branch_id=? AND episode_id=?",
                    ("exp-rev", "main", "ep"),
                ).fetchone()
                version = conn.execute(
                    "SELECT version FROM scopes WHERE experiment_id=? AND branch_id=? AND episode_id=?",
                    ("exp-rev", "main", "ep"),
                ).fetchone()[0]
                events = conn.execute(
                    "SELECT COUNT(*) FROM events WHERE experiment_id=? AND branch_id=? AND episode_id=?",
                    ("exp-rev", "main", "ep"),
                ).fetchone()[0]
                budget = conn.execute(
                    "SELECT initial_budget, spent, reserved FROM budgets WHERE experiment_id=? AND branch_id=? AND episode_id=?",
                    ("exp-rev", "main", "ep"),
                ).fetchone()
            finally:
                conn.close()
            return {"lease": tuple(lease), "version": int(version), "events": int(events), "budget": tuple(budget)}

        before = _lease_and_version()
        review = controller.review(session.scope, actor="reviewer-1", idempotency_key="review-1")
        assert review.receipt.status == "applied"
        assert review.receipt.command == "review"
        assert review.receipt.epoch_before == review.receipt.epoch_after == 1
        assert review.receipt.effective_seq == before["version"]
        assert _lease_and_version() == before  # lease, epoch, version, events and budget untouched
        assert review.list_committed_files() == ["base.txt", "committed.txt"]
        assert review.read_committed_file("committed.txt") == b"v1"
        assert [e.seq for e in review.read_events()] == list(range(1, before["version"] + 1))

        reviewer_writes = [
            lambda: review.submit_decision({"claim_id": "A", "verdict": "accept"}),
            lambda: review.deduct_budget(1),
            lambda: review.record_receipt(),
            lambda: review.begin_operation(),
            lambda: review.reserve_budget(),
            lambda: review.dispatch_tool("op-r", "tool", 1),
            lambda: review.resolve_operation("op", "applied"),
            lambda: review.verify_operation("op", executed=True),
            lambda: review.merge_workspace("merge"),
            lambda: review.commit_workspace("commit"),
            lambda: review.write_file("x.txt", "x"),
            lambda: review.delete_file("x.txt"),
            lambda: review.update_task_state(sealed_decision_ids=["d"]),
            lambda: review.increment_retry_count(1),
            lambda: review.prepare_tool_call("op", "t", 1),
        ]
        for action in reviewer_writes:
            with pytest.raises(ProtocolError) as exc_write:
                action()
            assert exc_write.value.code == ProtocolErrorCode.CONTROL_READ_ONLY
        assert len(review.rejected_attempts) == len(reviewer_writes)
        assert _lease_and_version() == before

        # Main executor continues unaffected: same token, epoch and ledger version still writable.
        dispatched = session.dispatch_tool("op-main", "tool", 2)
        assert dispatched.operation is not None
        resolved = session.resolve_operation("op-main", "applied")
        assert resolved.operation is not None and resolved.operation.status == "applied"
        session.write_file("after-review.txt", "ok")
        commit = session.commit_workspace("after review")
        assert commit.snapshot_ref is not None
        after = _lease_and_version()
        assert after["lease"] == before["lease"]
        assert after["version"] > before["version"]
        assert after["budget"][1] == 3  # spent 1 + 2

        # Review replay is idempotent and historical cursor review still read-only.
        replay = controller.review(session.scope, actor="reviewer-1", idempotency_key="review-1")
        assert replay.receipt.to_canonical_dict() == review.receipt.to_canonical_dict()
        historical = controller.review(
            session.scope, actor="reviewer-2", idempotency_key="review-2", cursor=before["version"]
        )
        assert historical.event_cursor == before["version"]
        assert len(historical.read_events()) == before["version"]
        assert historical.receipt.status == "applied"
    finally:
        controller.close()


def test_fork_inherits_cursor_state_budget_retry_pending_and_isolates(tmp_path: Path) -> None:
    controller = _controller(tmp_path)
    try:
        session = controller.initialize_scope(
            "exp-fork", "main", "ep", actor="w", harness="claude", goal="fork test", budget=10,
            workspace_files={"base.txt": "base"},
        )
        session.write_file("a.txt", "A")
        commit1 = session.commit_workspace("c1")
        session.record_receipt(idempotency_key="paid-f", tool_name="paid", input_hash=HASH_A, cost=2)
        session.dispatch_tool("op-pending", "search", 3)
        session.increment_retry_count(2)
        session.update_task_state(
            active_evidence_ids=["ev-1"], pending_recheck_ids=["cl-1"], sealed_decision_ids=["dec-1"]
        )
        parent_before = controller.inspect(session.scope)
        cursor_current = parent_before["event_cursor"]
        fork_receipt = controller.fork(
            session.scope,
            actor="user",
            new_branch_id="fork-branch",
            cursor=cursor_current,
            idempotency_key="fork-1",
            new_actor="fork-actor",
            harness="codex",
        )
        assert fork_receipt.status == "applied"
        assert fork_receipt.epoch_before == fork_receipt.epoch_after == parent_before["epoch"]
        detail = fork_receipt.detail
        assert detail["new_branch_id"] == "fork-branch"
        assert detail["inherited_budget"]["remaining"] == 5
        assert detail["inherited_retry_count"] == 2
        assert detail["inherited_pending_operations"][0]["operation_id"] == "op-pending"
        new_scope = ("exp-fork", "fork-branch", "ep")
        fork_view = controller.inspect(new_scope)
        assert fork_view["epoch"] == 1
        assert fork_view["active_writer"] == "fork-actor"
        assert fork_view["harness"] == "codex"
        assert fork_view["budget"] == {"initial": 8, "spent": 0, "reserved": 3, "remaining": 5, "available": 5}
        assert fork_view["retry_count"] == 2
        assert fork_view["active_evidence_ids"] == ["ev-1"]
        assert fork_view["pending_recheck_ids"] == ["cl-1"]
        assert fork_view["sealed_decision_ids"] == ["dec-1"]
        assert [(o["operation_id"], o["status"], o["reserved_cost"]) for o in fork_view["pending_operations"]] == [
            ("op-pending", "dispatched", 3)
        ]
        fork_session = controller.actor_session(new_scope, "fork-actor")
        assert fork_session.list_files() == ["a.txt", "base.txt"]

        # Isolation: fork commits do not affect parent workspace/budget and vice versa.
        fork_session.write_file("fork-only.txt", "fork")
        fork_session.commit_workspace("fork commit")
        assert "fork-only.txt" in fork_session.list_files()
        assert "fork-only.txt" not in session.list_files()
        resolved_fork = fork_session.verify_operation("op-pending", executed=True)
        assert resolved_fork.operation is not None and resolved_fork.operation.status == "applied"
        assert controller.inspect(new_scope)["budget"]["remaining"] == 5
        assert controller.inspect(session.scope)["budget"] == parent_before["budget"]
        assert controller.inspect(session.scope)["pending_operations"][0]["status"] == "dispatched"
        resolved_parent = session.verify_operation("op-pending", executed=False)
        assert resolved_parent.operation is not None and resolved_parent.operation.status == "failed"
        assert controller.inspect(session.scope)["budget"]["remaining"] == 8
        assert controller.inspect(new_scope)["budget"]["remaining"] == 5

        # Fork from an earlier committed cursor inherits only state committed up to that cursor.
        hist = controller.fork(
            session.scope,
            actor="user",
            new_branch_id="fork-hist",
            cursor=commit1.event_seq,
            idempotency_key="fork-2",
            new_actor="hist-actor",
        )
        assert hist.status == "applied"
        hist_view = controller.inspect(("exp-fork", "fork-hist", "ep"))
        assert hist_view["budget"]["remaining"] == 10
        assert hist_view["retry_count"] == 0
        assert hist_view["pending_operations"] == []
        hist_session = controller.actor_session(("exp-fork", "fork-hist", "ep"), "hist-actor")
        assert hist_session.list_files() == ["a.txt", "base.txt"]

        # Idempotent replay, parameter conflict and existing branch failure.
        replay = controller.fork(
            session.scope,
            actor="user",
            new_branch_id="fork-branch",
            cursor=cursor_current,
            idempotency_key="fork-1",
            new_actor="fork-actor",
            harness="codex",
        )
        assert replay.to_canonical_dict() == fork_receipt.to_canonical_dict()
        with pytest.raises(ProtocolError) as exc_conflict:
            controller.fork(
                session.scope,
                actor="user",
                new_branch_id="fork-branch",
                cursor=cursor_current,
                idempotency_key="fork-1",
                new_actor="fork-actor",
                harness="claude",
            )
        assert exc_conflict.value.code == ProtocolErrorCode.IDEMPOTENCY_KEY_CONFLICT
        exists = controller.fork(
            session.scope,
            actor="user",
            new_branch_id="fork-branch",
            cursor=cursor_current,
            idempotency_key="fork-3",
        )
        assert exists.status == "failed"
        assert exists.error_code == ProtocolErrorCode.CONTROL_INVALID_STATE.value
    finally:
        controller.close()


def test_workspace_manifest_diff_path_escape_and_case_conflict(tmp_path: Path) -> None:
    store_root = tmp_path / "store"
    store = ObjectStore(store_root / "objects")
    ws = Workspace(tmp_path / "ws")
    ws.write_bytes("a.txt", "A1")
    ws.write_bytes("dir/中文路径.txt", "unicode")
    snap1, contents1 = ws.snapshot(store)
    entries = {e.path: e for e in snap1.entries}
    assert set(entries) == {"a.txt", "dir/中文路径.txt"}
    # Archive snapshot file contents through the P1.1 ObjectStore explicitly.
    for data in contents1.values():
        store.put_bytes(data)
    for entry in snap1.entries:
        data = ws.read_bytes(entry.path)
        assert entry.size_bytes == len(data)
        assert entry.sha256 == "sha256:" + hashlib.sha256(data).hexdigest()
        assert entry.object_ref.startswith("objects/")
        stored = store.get_bytes(entry.sha256)
        assert stored == data
        assert store.get_bytes(entry.sha256) == contents1[entry.sha256]

    ws.write_bytes("a.txt", "A2-longer")
    ws.write_bytes("b.txt", "B")
    ws.delete_file("dir/中文路径.txt")
    snap2, contents2 = ws.snapshot(store)
    diff = compute_diff(snap1, snap2, from_digest="sha256:" + "1" * 64, to_digest="sha256:" + "2" * 64)
    changes = {e.path: e.change for e in diff.entries}
    assert changes == {"a.txt": "modified", "b.txt": "added", "dir/中文路径.txt": "deleted"}
    assert diff.entries[0].sha256 is not None

    # Handoff embeds verified snapshot/diff refs and passes frozen P0.2 schema.
    controller = _controller(tmp_path)
    try:
        session = controller.initialize_scope(
            "exp-ws", "main", "ep", actor="w", harness="claude", goal="workspace", budget=4,
            workspace_files={"base.txt": "base"},
        )
        session.write_file("a.txt", "A1")
        c1 = session.commit_workspace("c1")
        session.write_file("a.txt", "A2")
        session.write_file("b.txt", "B")
        c2 = session.commit_workspace("c2")
        diff_manifest = controller.verify_diff(c2.diff_ref)
        # Handoff diff is relative to the scope's initial baseline snapshot.
        assert {e.path: e.change for e in diff_manifest.entries} == {
            "a.txt": "added",
            "b.txt": "added",
        }
        verified_diff = verify_diff_ref(c2.diff_ref, controller.ledger.objects)
        assert verified_diff.diff_id == diff_manifest.diff_id
        takeover = controller.takeover(
            session.scope, actor="op", target_actor="w2", target_harness="codex", idempotency_key="tk-ws"
        )
        handoff = controller.load_handoff(takeover.detail["handoff_id"])
        raw = handoff.to_canonical_dict()
        assert validate_against_schema("Handoff", raw) == []
        assert handoff.workspace_snapshot_ref == c2.snapshot_ref
        assert handoff.workspace_diff_ref == c2.diff_ref
        assert verify_snapshot_ref(handoff.workspace_snapshot_ref, controller.ledger.objects)[0].snapshot_id != ""
        assert "objects/" + c2.snapshot_digest.split(":")[1][:2] + "/" + c2.snapshot_digest.split(":")[1][2:] == c2.snapshot_ref
        recovered = controller.recover_handoff(session.scope, handoff.handoff_id, actor="w2", harness="codex")
        assert recovered.corruption_detected is False
        assert sorted(recovered.session.list_files()) == ["a.txt", "b.txt", "base.txt"]
        assert recovered.session.read_file("a.txt") == b"A2"

        # Path escape and case-only directory collisions stop apply without touching target.
        target_dir = tmp_path / "target"
        target = Workspace(target_dir)
        target.write_bytes("sentinel.txt", "keep")
        sha = "sha256:" + hashlib.sha256(b"x").hexdigest()
        ref = store.ref_for_bytes(b"x").rel_path
        escape_snap = WorkspaceSnapshot(
            snapshot_id="escape",
            entries=(
                WorkspaceFileEntry(path="../escape.txt", size_bytes=1, sha256=sha, object_ref=ref),
                WorkspaceFileEntry(path="/abs.txt", size_bytes=1, sha256=sha, object_ref=ref),
            ),
            created_at=dt.datetime.now(dt.timezone.utc),
        )
        with pytest.raises(ProtocolError) as exc_escape:
            target.apply_snapshot(escape_snap, store)
        assert exc_escape.value.code == ProtocolErrorCode.WORKSPACE_PATH_ESCAPE
        assert target.list_files() == ["sentinel.txt"]

        case_snap = WorkspaceSnapshot(
            snapshot_id="case-conflict",
            entries=(
                WorkspaceFileEntry(path="Dir/file.txt", size_bytes=1, sha256=sha, object_ref=ref),
                WorkspaceFileEntry(path="dir/other.txt", size_bytes=1, sha256=sha, object_ref=ref),
            ),
            created_at=dt.datetime.now(dt.timezone.utc),
        )
        conflicts = detect_case_conflicts(["Dir/file.txt", "dir/other.txt"])
        assert conflicts and {conflicts[0][0], conflicts[0][1]} == {"Dir", "dir"}
        with pytest.raises(ProtocolError) as exc_case:
            target.apply_snapshot(case_snap, store)
        assert exc_case.value.code == ProtocolErrorCode.WORKSPACE_CASE_CONFLICT
        assert target.list_files() == ["sentinel.txt"]
    finally:
        controller.close()


def _setup_two_commits_handoff(tmp_path: Path, *, budget: int = 12) -> tuple[ControlController, tuple[str, str, str], dict[str, Any], Any, Any]:
    controller = ControlController(tmp_path / "store")
    session = controller.initialize_scope(
        "exp-corrupt", "main", "ep", actor="w", harness="claude", goal="corruption", budget=budget,
        workspace_files={"base.txt": "base"},
    )
    session.write_file("a.txt", "A1")
    c1 = session.commit_workspace("c1")
    session.record_receipt(idempotency_key="paid-c", tool_name="paid", input_hash=HASH_A, cost=2)
    session.dispatch_tool("op-pending", "search", 3)
    session.increment_retry_count(2)
    session.write_file("a.txt", "A2")
    session.write_file("b.txt", "B2")
    c2 = session.commit_workspace("c2")
    takeover = controller.takeover(
        session.scope, actor="op", target_actor="w2", target_harness="codex", idempotency_key="tk-corrupt"
    )
    assert takeover.status == "applied"
    return controller, session.scope, {
        "handoff_id": takeover.detail["handoff_id"],
        "c1": c1,
        "c2": c2,
        "takeover": takeover,
    }, c1, c2


def test_snapshot_corruption_variants_fallback_preserves_budget_retry_pending(tmp_path: Path) -> None:
    # Variant 1: snapshot manifest bytes tampered.
    controller, scope, info, c1, c2 = _setup_two_commits_handoff(tmp_path / "tamper")
    try:
        handoff = controller.load_handoff(info["handoff_id"])
        ref = handoff.workspace_snapshot_ref
        hexd = ref.split("/")[1] + ref.split("/")[2]
        (tmp_path / "tamper" / "store" / "objects" / hexd[:2] / hexd[2:]).write_bytes(b'{"tampered":')
        with pytest.raises(ProtocolError) as exc_verify:
            controller.verify_snapshot(ref)
        assert exc_verify.value.code == ProtocolErrorCode.WORKSPACE_SNAPSHOT_CORRUPT
        recovery = controller.recover_handoff(scope, info["handoff_id"], actor="w3", harness="pi")
        assert recovery.corruption_detected is True
        assert recovery.corruption_kind == "workspace_snapshot"
        assert recovery.rejected_ref == ref
        assert recovery.fallback_checkpoint_id == c1.checkpoint_id
        assert recovery.fallback_cursor == c1.event_seq
        assert recovery.new_epoch == info["takeover"].epoch_after + 1
        assert recovery.preserved_budget["spent"] == 2
        assert recovery.preserved_budget["reserved"] == 3
        assert recovery.preserved_budget["remaining"] == 7
        assert recovery.preserved_retry_count == 2
        assert [p["operation_id"] for p in recovery.preserved_pending_operations] == ["op-pending"]
        assert recovery.audit_event_id is not None
        files = recovery.session.list_files()
        assert "b.txt" not in files
        assert recovery.session.read_file("a.txt") == b"A1"
        view = controller.inspect(scope)
        assert view["budget"]["spent"] == 2
        assert view["budget"]["reserved"] == 3
        assert view["retry_count"] == 2
        assert [o["operation_id"] for o in view["pending_operations"]] == ["op-pending"]
        assert len(view["corruption_audit"]) == 1
        audit = view["corruption_audit"][0]
        assert audit["corruption_kind"] == "workspace_snapshot"
        assert audit["audit_event_id"] == recovery.audit_event_id
        assert any(
            (ev.payload or {}).get("control_action") == "corruption_detected"
            for ev in controller.ledger.get_events(scope)
        )
        # Post-fallback continuation still works and preserves pending op until verified.
        recovery.session.verify_operation("op-pending", executed=False)
        recovery.session.write_file("c.txt", "C")
        recovery.session.commit_workspace("after fallback")
        assert controller.inspect(scope)["budget"]["remaining"] == 10
        controller.ledger.assert_view_consistent()
    finally:
        controller.close()

    # Variant 2: snapshot manifest file missing.
    controller, scope, info, c1, _c2 = _setup_two_commits_handoff(tmp_path / "missing")
    try:
        handoff = controller.load_handoff(info["handoff_id"])
        ref = handoff.workspace_snapshot_ref
        hexd = ref.split("/")[1] + ref.split("/")[2]
        (tmp_path / "missing" / "store" / "objects" / hexd[:2] / hexd[2:]).unlink()
        recovery = controller.recover_handoff(scope, info["handoff_id"], actor="w3", harness="codex")
        assert recovery.corruption_detected is True
        assert recovery.corruption_kind == "workspace_snapshot"
        assert recovery.fallback_checkpoint_id == c1.checkpoint_id
        assert recovery.preserved_budget["remaining"] == 7
        assert recovery.preserved_retry_count == 2
        assert [p["operation_id"] for p in recovery.preserved_pending_operations] == ["op-pending"]
    finally:
        controller.close()

    # Variant 3: snapshot file content object missing.
    controller, scope, info, c1, c2 = _setup_two_commits_handoff(tmp_path / "content-missing")
    try:
        handoff = controller.load_handoff(info["handoff_id"])
        snap = controller.verify_snapshot(handoff.workspace_snapshot_ref)
        entry = next(e for e in snap.entries if e.path == "b.txt")
        hexd = entry.sha256.split(":")[1]
        (tmp_path / "content-missing" / "store" / "objects" / hexd[:2] / hexd[2:]).unlink()
        with pytest.raises(ProtocolError) as exc_content:
            controller.verify_snapshot(handoff.workspace_snapshot_ref)
        assert exc_content.value.code == ProtocolErrorCode.WORKSPACE_SNAPSHOT_CORRUPT
        recovery = controller.recover_handoff(scope, info["handoff_id"], actor="w3", harness="codex")
        assert recovery.corruption_detected is True
        assert recovery.fallback_checkpoint_id == c1.checkpoint_id
        assert recovery.preserved_budget["spent"] == 2
        assert recovery.preserved_retry_count == 2
    finally:
        controller.close()

    # Variant 4: handoff object bytes corrupt (hash mismatch) and missing.
    for variant in ("tamper", "delete", "bad_json_valid_hash"):
        controller, scope, info, c1, _c2 = _setup_two_commits_handoff(tmp_path / f"handoff-{variant}")
        try:
            row = controller.store.get_handoff(info["handoff_id"])
            digest = row["object_digest"]
            hexd = digest.split(":")[1]
            obj_path = tmp_path / f"handoff-{variant}" / "store" / "objects" / hexd[:2] / hexd[2:]
            if variant == "tamper":
                obj_path.write_bytes(b"corrupted handoff bytes")
            elif variant == "delete":
                obj_path.unlink()
            else:
                bad_bytes = b"{not valid json"
                bad_ref = controller.ledger.objects.put_bytes(bad_bytes)
                with controller.ledger._write_tx() as conn:
                    conn.execute(
                        "UPDATE control_handoffs SET object_digest=?, object_ref=? WHERE handoff_id=?",
                        (bad_ref.digest, bad_ref.rel_path, info["handoff_id"]),
                    )
            with pytest.raises(ProtocolError) as exc_load:
                controller.load_handoff(info["handoff_id"])
            assert exc_load.value.code == ProtocolErrorCode.HANDOFF_CORRUPT
            recovery = controller.recover_handoff(scope, info["handoff_id"], actor="w3", harness="codex")
            assert recovery.corruption_detected is True
            assert recovery.corruption_kind == "handoff_object"
            # The latest committed checkpoint (c2) is still consistent when only the handoff object is corrupt.
            assert recovery.fallback_checkpoint_id == _c2.checkpoint_id
            assert recovery.fallback_cursor == _c2.event_seq
            assert recovery.preserved_budget["remaining"] == 7
            assert recovery.preserved_retry_count == 2
            assert [p["operation_id"] for p in recovery.preserved_pending_operations] == ["op-pending"]
            assert recovery.session.read_file("a.txt") == b"A2"
            assert "b.txt" in recovery.session.list_files()
            view = controller.inspect(scope)
            assert view["corruption_audit"][0]["corruption_kind"] == "handoff_object"
            controller.ledger.assert_view_consistent()
        finally:
            controller.close()


def test_cross_process_persistence_recovery_of_state_receipts_epoch_budget_retry_pending(tmp_path: Path) -> None:
    root = tmp_path / "store"
    controller = ControlController(root)
    session = controller.initialize_scope(
        "exp-proc", "main", "ep", actor="w", harness="claude", goal="cross process", budget=12,
        workspace_files={"base.txt": "base"},
    )
    session.write_file("committed.txt", "c1")
    session.commit_workspace("c1")
    session.record_receipt(idempotency_key="paid-proc", tool_name="paid", input_hash=HASH_A, cost=2)
    session.dispatch_tool("op-pending", "search", 3)
    session.increment_retry_count(2)
    pause = controller.pause(session.scope, actor="user", idempotency_key="pause-proc")
    resume = controller.resume(
        session.scope, actor="w", harness="claude", idempotency_key="resume-proc"
    )
    assert pause.status == "applied" and resume.status == "applied"
    takeover = controller.takeover(
        session.scope, actor="user", target_actor="w2", target_harness="codex", idempotency_key="tk-proc"
    )
    assert takeover.status == "applied"
    before = controller.inspect(session.scope, idempotency_key="before-close-inspect")
    receipts_before = {r["command_id"]: r for r in before["control_receipts"]}
    handoff_id = takeover.detail["handoff_id"]
    controller.close()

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
        "transitions": view["control_receipt_transitions"],
        "view_digest": c.ledger.assert_view_consistent().digest,
    }
    s = c.actor_session(scope, actor)
    s.write_file("subprocess.txt", "written after restart")
    commit = s.commit_workspace("subprocess commit")
    verified = s.verify_operation("op-pending", executed=True)
    out["subprocess_commit_seq"] = commit.event_seq
    out["subprocess_verified_status"] = verified.operation.status
    out["subprocess_token_epoch"] = s.token.epoch
    out["after_budget"] = c.inspect(scope)["budget"]
    out["after_retry"] = c.inspect(scope)["retry_count"]
    out["after_pending"] = c.inspect(scope)["pending_operations"]
    print(json.dumps(out, sort_keys=True))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script, str(root), "exp-proc", "main", "ep", "w2"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
    sub = json.loads(proc.stdout.strip().splitlines()[-1])
    assert sub["epoch"] == before["epoch"] == takeover.epoch_after == resume.epoch_after + 1
    assert sub["active_writer"] == "w2"
    assert sub["paused"] is False
    assert sub["budget"] == before["budget"]
    assert sub["budget"] == {"initial": 12, "spent": 2, "reserved": 3, "remaining": 7, "available": 7}
    assert sub["retry_count"] == before["retry_count"] == 2
    assert sub["event_cursor"] == before["event_cursor"]
    assert [o["operation_id"] for o in sub["pending_operations"]] == ["op-pending"]
    assert sub["pending_operations"][0]["status"] == "outcome_unknown"
    assert sub["latest_handoff_id"] == handoff_id
    for cid, receipt in receipts_before.items():
        assert cid in sub["receipts"]
        assert sub["receipts"][cid] == receipt
    received_applied = [
        t["status"]
        for t in sub["transitions"].get(takeover.command_id, [])
    ]
    assert received_applied == ["received", "applied"]
    assert sub["subprocess_verified_status"] == "applied"
    assert sub["subprocess_token_epoch"] == before["epoch"]
    assert sub["after_budget"] == {"initial": 12, "spent": 5, "reserved": 0, "remaining": 7, "available": 7}
    assert sub["after_retry"] == 2
    assert sub["after_pending"] == []

    reopened = ControlController(root)
    try:
        view = reopened.inspect(("exp-proc", "main", "ep"))
        assert view["budget"] == {"initial": 12, "spent": 5, "reserved": 0, "remaining": 7, "available": 7}
        assert view["retry_count"] == 2
        assert view["epoch"] == before["epoch"]
        assert view["pending_operations"] == []
        session_after = reopened.actor_session(("exp-proc", "main", "ep"), "w2")
        assert "subprocess.txt" in session_after.list_files()
        assert session_after.read_file("subprocess.txt") == b"written after restart"
        for cid, receipt in receipts_before.items():
            stored = next(r for r in view["control_receipts"] if r["command_id"] == cid)
            assert stored == receipt
    finally:
        reopened.close()


def test_control_cli_subcommands_offline_and_persistent(tmp_path: Path) -> None:
    root = tmp_path / "cli-store"
    identity = json.dumps(_identity())
    files = json.dumps({"base.txt": "hello"})
    base_cmd = [sys.executable, "-m", "recheck.cli", "control"]

    def run_cli(*args: str, expect_rc: int = 0) -> dict[str, Any]:
        proc = subprocess.run(
            [*base_cmd, *args],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == expect_rc, (
            f"args={args} rc={proc.returncode} stdout={proc.stdout!r} stderr={proc.stderr!r}"
        )
        return json.loads(proc.stdout)

    scope_args = ["--root", str(root), "--experiment", "e-cli", "--branch", "main", "--episode", "ep"]
    init_out = run_cli(
        "init", *scope_args, "--actor", "w", "--harness", "claude", "--goal", "cli goal",
        "--budget", "5", "--files-json", files, "--identity-json", identity,
    )
    assert init_out["ok"] is True and init_out["epoch"] == 1

    pause_out = run_cli(
        "pause", *scope_args, "--actor", "user", "--idempotency-key", "cli-pause-1", "--reason", "cli"
    )
    assert pause_out["command"] == "pause" and pause_out["status"] == "applied"

    inspect_out = run_cli("inspect", *scope_args, "--actor", "cli-inspect", "--idempotency-key", "cli-ins-1")
    assert inspect_out["paused"] is True
    assert inspect_out["epoch"] == 2
    assert inspect_out["inspect_receipt"]["command"] == "inspect"
    cursor = inspect_out["event_cursor"]

    review_out = run_cli("review", *scope_args, "--actor", "rev", "--idempotency-key", "cli-rev-1")
    assert review_out["status"] == "applied" and review_out["read_only"] is True
    assert review_out["event_cursor"] == cursor

    bad_resume = run_cli(
        "resume", *scope_args, "--actor", "w", "--harness", "claude", "--idempotency-key", "cli-res-bad",
        "--task-data-hash", "sha256:wrong", expect_rc=1,
    )
    assert bad_resume["status"] == "failed"
    assert bad_resume["error_code"] == ProtocolErrorCode.RESUME_PRECONDITION_MISMATCH.value

    good_resume = run_cli(
        "resume", *scope_args, "--actor", "w", "--harness", "claude", "--idempotency-key", "cli-res-ok",
        "--identity-json", identity,
    )
    assert good_resume["status"] == "applied" and good_resume["epoch_after"] == 3

    takeover_out = run_cli(
        "takeover", *scope_args, "--actor", "user", "--target-actor", "w2", "--target-harness", "codex",
        "--idempotency-key", "cli-tk-1",
    )
    assert takeover_out["status"] == "applied" and takeover_out["epoch_after"] == 4
    assert takeover_out["detail"]["handoff_id"].startswith("handoff_")

    inject_out = run_cli(
        "inject", *scope_args, "--actor", "user", "--idempotency-key", "cli-inj-1",
        "--message-id", "cli-msg", "--message", "hello", "--no-realtime-inject",
    )
    assert inject_out["status"] == "applied"
    assert inject_out["degraded_mode"] is True
    assert inject_out["epoch_before"] == 4 and inject_out["epoch_after"] == 5

    fork_out = run_cli(
        "fork", *scope_args, "--actor", "user", "--new-branch", "cli-fork", "--cursor", str(cursor + 1),
        "--idempotency-key", "cli-fork-1",
    )
    assert fork_out["status"] == "applied"
    assert fork_out["detail"]["new_branch_id"] == "cli-fork"

    with ControlController(root) as reopened:
        view = reopened.inspect(("e-cli", "main", "ep"))
        assert view["epoch"] == 5
        commands = {r["command"] for r in view["control_receipts"]}
        assert {"pause", "inspect", "review", "resume", "takeover", "inject", "fork"} <= commands
        fork_view = reopened.inspect(("e-cli", "cli-fork", "ep"))
        assert fork_view["active_writer"] == "user"
        assert fork_view["budget"]["remaining"] == 5


# ---------------------------------------------------------------------------
# P3.1 review 01 regression tests (4 blocking defects)
# ---------------------------------------------------------------------------


def test_recover_handoff_rejects_cross_scope_handoff_injection(tmp_path: Path) -> None:
    controller = _controller(tmp_path)
    try:
        scope_a = ("exp-cross-a", "main", "ep")
        scope_b = ("exp-cross-b", "main", "ep")
        session_a = controller.initialize_scope(
            *scope_a, actor="wa", harness="claude", goal="a", budget=5,
            workspace_files={"base.txt": "base-a"},
        )
        session_a.write_file("secret_a.txt", "TOP-SECRET-A")
        session_a.commit_workspace("commit-a")
        takeover_a = controller.takeover(
            scope_a, actor="op", target_actor="wa2", target_harness="codex", idempotency_key="tk-a"
        )
        assert takeover_a.status == "applied"
        handoff_a_id = takeover_a.detail["handoff_id"]

        session_b = controller.initialize_scope(
            *scope_b, actor="wb", harness="claude", goal="b", budget=5,
            workspace_files={"base.txt": "base-b"},
        )
        session_b.write_file("own_b.txt", "own-b-content")
        session_b.commit_workspace("commit-b")
        before_b = controller.inspect(scope_b, idempotency_key="cross-b-before")

        # Row-scope mismatch: reject immediately, never fall back or inject cross-branch state.
        with pytest.raises(ProtocolError) as exc_cross:
            controller.recover_handoff(scope_b, handoff_a_id, actor="wb2", harness="codex")
        assert exc_cross.value.code == ProtocolErrorCode.HANDOFF_CORRUPT
        with pytest.raises(ProtocolError) as exc_load_scope:
            controller.load_handoff(handoff_a_id, scope=scope_b)
        assert exc_load_scope.value.code == ProtocolErrorCode.HANDOFF_CORRUPT

        after_b = controller.inspect(scope_b, idempotency_key="cross-b-after")
        assert after_b["epoch"] == before_b["epoch"]
        assert after_b["active_writer"] == "wb"
        assert after_b["event_cursor"] == before_b["event_cursor"]
        assert controller.inspect(scope_b)["corruption_audit"] == []
        ws_b = Workspace(Path(after_b["workspace_dir"]))
        assert sorted(ws_b.list_files()) == ["base.txt", "own_b.txt"]
        assert ws_b.read_bytes("own_b.txt") == b"own-b-content"
        assert "secret_a.txt" not in ws_b.list_files()

        # Deserialized Handoff scope mismatch with a matching stored row must also be rejected.
        takeover_b = controller.takeover(
            scope_b, actor="op", target_actor="wb2", target_harness="codex", idempotency_key="tk-b"
        )
        handoff_b_id = takeover_b.detail["handoff_id"]
        row_b = controller.store.get_handoff(handoff_b_id)
        assert row_b is not None
        raw_b = controller.load_handoff(handoff_b_id).to_canonical_dict()
        raw_b["branch_id"] = "other-branch"
        mismatched_bytes = canonical_json_str(raw_b).encode("utf-8")
        mismatched_ref = controller.ledger.objects.put_bytes(mismatched_bytes)
        with controller.ledger._write_tx() as conn:
            conn.execute(
                "UPDATE control_handoffs SET object_ref=?, object_digest=?, handoff_json=? "
                "WHERE handoff_id=?",
                (
                    mismatched_ref.rel_path,
                    mismatched_ref.digest,
                    canonical_json_str(raw_b),
                    handoff_b_id,
                ),
            )
        before_mismatch = controller.inspect(scope_b, idempotency_key="cross-b-mismatch-before")
        with pytest.raises(ProtocolError) as exc_obj_scope:
            controller.recover_handoff(scope_b, handoff_b_id, actor="wb3", harness="pi")
        assert exc_obj_scope.value.code == ProtocolErrorCode.HANDOFF_CORRUPT
        after_mismatch = controller.inspect(scope_b, idempotency_key="cross-b-mismatch-after")
        assert after_mismatch["epoch"] == before_mismatch["epoch"]
        assert after_mismatch["event_cursor"] == before_mismatch["event_cursor"]
        assert after_mismatch["corruption_audit"] == []
        controller.ledger.assert_view_consistent()
    finally:
        controller.close()


def test_corruption_fallback_repairs_committed_refs_and_allows_continuation(tmp_path: Path) -> None:
    controller, scope, info, c1, _c2 = _setup_two_commits_handoff(tmp_path / "repair")
    try:
        handoff = controller.load_handoff(info["handoff_id"])
        ref = handoff.workspace_snapshot_ref
        hexd = ref.split("/")[1] + ref.split("/")[2]
        (tmp_path / "repair" / "store" / "objects" / hexd[:2] / hexd[2:]).write_bytes(b'{"tampered":')
        recovery = controller.recover_handoff(scope, info["handoff_id"], actor="w3", harness="pi")
        assert recovery.corruption_detected is True
        assert recovery.corruption_kind == "workspace_snapshot"
        assert recovery.applied_snapshot_ref == c1.snapshot_ref

        view = controller.inspect(scope, idempotency_key="after-repair-inspect")
        assert view["workspace_snapshot_ref"] == recovery.applied_snapshot_ref
        assert view["workspace_snapshot_digest"] == recovery.applied_snapshot_digest
        assert view["workspace_snapshot_ref"] == c1.snapshot_ref
        assert view["workspace_diff_ref"] is not None
        repaired_diff = verify_diff_ref(view["workspace_diff_ref"], controller.ledger.objects)
        assert {e.path: e.change for e in repaired_diff.entries} == {"a.txt": "added"}
        # A recovery checkpoint was registered for the applied consistent snapshot.
        checkpoints = controller.store.list_checkpoints(scope)
        assert checkpoints[0]["workspace_snapshot_ref"] == recovery.applied_snapshot_ref
        assert checkpoints[0]["workspace_snapshot_digest"] == recovery.applied_snapshot_digest
        assert checkpoints[0]["note"].startswith("recover_handoff_fallback")
        audit = view["corruption_audit"][0]
        assert audit["detail"]["recovery_checkpoint_id"] == checkpoints[0]["checkpoint_id"]
        assert audit["detail"]["applied_diff_ref"] == view["workspace_diff_ref"]

        # The recovered segment can immediately continue with every control operation.
        recovery.session.write_file("after-repair.txt", "ok")
        commit = recovery.session.commit_workspace("after repair commit")
        verify_snapshot_ref(commit.snapshot_ref, controller.ledger.objects)
        verify_diff_ref(commit.diff_ref, controller.ledger.objects)
        inject = controller.inject(
            scope, actor="operator", idempotency_key="repair-inject",
            message_id="repair-msg", message="continue",
        )
        assert inject.status == "applied"
        pause = controller.pause(scope, actor="user", idempotency_key="repair-pause")
        assert pause.status == "applied"
        resume = controller.resume(
            scope, actor="w3", harness="pi", idempotency_key="repair-resume"
        )
        assert resume.status == "applied"
        takeover = controller.takeover(
            scope, actor="user", target_actor="w4", target_harness="codex",
            idempotency_key="repair-takeover",
        )
        assert takeover.status == "applied"
        next_handoff = controller.load_handoff(takeover.detail["handoff_id"])
        verify_snapshot_ref(next_handoff.workspace_snapshot_ref, controller.ledger.objects)
        verify_diff_ref(next_handoff.workspace_diff_ref, controller.ledger.objects)
        controller.ledger.assert_view_consistent()
    finally:
        controller.close()


def test_recover_handoff_detects_corrupt_workspace_diff_variants(tmp_path: Path) -> None:
    for variant in ("tamper", "delete", "bad_json_valid_hash"):
        root = tmp_path / f"diff-{variant}"
        controller, scope, info, _c1, c2 = _setup_two_commits_handoff(root)
        try:
            handoff = controller.load_handoff(info["handoff_id"])
            diff_ref = handoff.workspace_diff_ref
            assert diff_ref is not None
            row = controller.store.get_handoff(info["handoff_id"])
            assert row is not None
            if variant == "tamper":
                hexd = diff_ref.split("/")[1] + diff_ref.split("/")[2]
                (root / "store" / "objects" / hexd[:2] / hexd[2:]).write_bytes(b"CORRUPT_DIFF")
            elif variant == "delete":
                hexd = diff_ref.split("/")[1] + diff_ref.split("/")[2]
                (root / "store" / "objects" / hexd[:2] / hexd[2:]).unlink()
            else:
                bad_diff_ref = controller.ledger.objects.put_bytes(b"{not valid json")
                raw = handoff.to_canonical_dict()
                raw["workspace_diff_ref"] = bad_diff_ref.rel_path
                new_handoff_bytes = canonical_json_str(raw).encode("utf-8")
                new_handoff_ref = controller.ledger.objects.put_bytes(new_handoff_bytes)
                with controller.ledger._write_tx() as conn:
                    conn.execute(
                        "UPDATE control_handoffs SET object_ref=?, object_digest=?, handoff_json=? "
                        "WHERE handoff_id=?",
                        (
                            new_handoff_ref.rel_path,
                            new_handoff_ref.digest,
                            canonical_json_str(raw),
                            info["handoff_id"],
                        ),
                    )
                diff_ref = bad_diff_ref.rel_path
            with pytest.raises(ProtocolError):
                controller.verify_diff(diff_ref)
            recovery = controller.recover_handoff(scope, info["handoff_id"], actor="w3", harness="codex")
            assert recovery.corruption_detected is True
            assert recovery.corruption_kind == "workspace_diff"
            assert recovery.rejected_ref == diff_ref
            assert recovery.audit_event_id is not None
            view = controller.inspect(scope)
            assert len(view["corruption_audit"]) == 1
            assert view["corruption_audit"][0]["corruption_kind"] == "workspace_diff"
            assert view["corruption_audit"][0]["rejected_ref"] == diff_ref
            assert any(
                (ev.payload or {}).get("control_action") == "corruption_detected"
                and (ev.payload or {}).get("corruption_kind") == "workspace_diff"
                for ev in controller.ledger.get_events(scope)
            )
            # Repaired committed diff is valid even though the handoff diff was corrupt.
            verify_diff_ref(view["workspace_diff_ref"], controller.ledger.objects)
            assert view["workspace_snapshot_ref"] == c2.snapshot_ref
            controller.ledger.assert_view_consistent()
        finally:
            controller.close()


@pytest.mark.parametrize("realtime", [True, False])
@pytest.mark.parametrize("harness", ["claude", "codex", "pi"])
def test_inject_same_message_id_different_content_conflict_both_paths(
    tmp_path: Path, realtime: bool, harness: str
) -> None:
    controller = _controller(tmp_path, realtime=realtime)
    try:
        scope = ("exp-msg-conflict", "main", "ep")
        session = controller.initialize_scope(
            *scope, actor="w", harness=harness, goal="msg conflict", budget=6,
            workspace_files={"base.txt": "base"},
        )
        session.write_file("committed.txt", "c1")
        session.commit_workspace("c1")
        first = controller.inject(
            scope, actor="operator", idempotency_key="ik-1",
            message_id="msg-1", message="hello",
        )
        assert first.status == "applied"
        original_hash = canonical_hash({"message": "hello"})
        before = controller.inspect(scope, idempotency_key="conflict-before")
        assert before["epoch"] == first.epoch_after
        messages_before = controller.adapter.session_messages(before["session_id"])

        conflict = controller.inject(
            scope, actor="operator", idempotency_key="ik-2",
            message_id="msg-1", message="DIFFERENT",
        )
        assert conflict.status == "failed"
        assert conflict.error_code == ProtocolErrorCode.IDEMPOTENCY_KEY_CONFLICT.value
        assert conflict.effective_seq is None
        assert conflict.detail["reason"] == "message_id_content_conflict"
        persisted = controller.store.get_command_by_id(conflict.command_id)
        assert persisted is not None
        assert persisted["status"] == "failed"
        assert persisted["error_code"] == ProtocolErrorCode.IDEMPOTENCY_KEY_CONFLICT.value

        after = controller.inspect(scope, idempotency_key="conflict-after")
        assert after["epoch"] == before["epoch"]
        assert after["active_writer"] == before["active_writer"]
        assert after["session_id"] == before["session_id"]
        assert after["event_cursor"] == before["event_cursor"]
        assert after["budget"] == before["budget"]
        assert len(after["inject_messages"]) == 1
        assert after["inject_messages"][0]["content_hash"] == original_hash
        messages_after = controller.adapter.session_messages(after["session_id"])
        assert len(messages_after) == len(messages_before)
        assert all(m["content_hash"] != canonical_hash({"message": "DIFFERENT"}) for m in messages_after)
        if realtime:
            assert len(messages_after) == 1
            assert messages_after[0]["content_hash"] == original_hash
            assert messages_after[0]["message_id"] == "msg-1"

        # Same message_id + same content still deduplicates to applied.
        dedupe = controller.inject(
            scope, actor="operator", idempotency_key="ik-3",
            message_id="msg-1", message="hello",
        )
        assert dedupe.status == "applied"
        assert dedupe.detail["deduplicated_by_message_id"] is True
        assert dedupe.effective_seq == first.effective_seq
        final = controller.inspect(scope, idempotency_key="conflict-final")
        assert final["epoch"] == before["epoch"]
        assert final["event_cursor"] == before["event_cursor"]
        assert len(final["inject_messages"]) == 1
        controller.ledger.assert_view_consistent()
    finally:
        controller.close()
