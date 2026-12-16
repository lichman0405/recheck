"""Real subprocess os._exit(137) crash-injection and recovery tests for all four fault points."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from recheck.core import BudgetState, ExternalOutcome, Ledger, ObjectStore
from recheck.protocol import ProtocolError, ProtocolErrorCode

WORKER = Path(__file__).resolve().parent / "helpers" / "ledger_worker.py"
HASH_A = "sha256:" + "a" * 64
HASH_B = "sha256:" + "b" * 64
HASH_C = "sha256:" + "c" * 64


def _setup_ledger(root: Path, *, budget: int = 5):
    led = Ledger(root)
    lease = led.acquire_lease("exp-crash", "main", "ep-1", "crash-owner", ttl_seconds=600.0)
    token = lease.to_token()
    led.initialize_budget(token, amount=budget, idempotency_key="budget-init", expected_version=0)
    return led, token


def _run_crash_worker(tmp_path: Path, spec: dict[str, Any]) -> None:
    label = spec.get("idempotency_key") or spec.get("operation_id") or spec.get("projector") or "crash"
    spec_path = tmp_path / f"crash_spec_{label}.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(WORKER), str(spec_path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 137, (
        f"Expected real forced exit code 137 from os._exit, got {proc.returncode}; "
        f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
    )


def _assert_views_equal(ledger: Ledger, token: Any) -> None:
    online = ledger.online_state_view()
    rebuilt = ledger.rebuild_state_view()
    assert online.canonical_json == rebuilt.canonical_json
    assert online.digest == rebuilt.digest
    assert ledger.assert_view_consistent().digest == rebuilt.digest


def test_crash_a_object_archived_before_sqlite_commit_then_recover(tmp_path: Path) -> None:
    root = tmp_path / "store"
    led, token = _setup_ledger(root, budget=5)
    token_dict = token.to_dict()
    led.close()

    payload_bytes = "材料原始测量数据：批次甲，Δ=7 MPa".encode("utf-8")
    expected_hex = hashlib.sha256(payload_bytes).hexdigest()
    expected_rel = f"objects/{expected_hex[:2]}/{expected_hex[2:]}"
    _run_crash_worker(
        tmp_path,
        {
            "mode": "crash_object_archive",
            "root": str(root),
            "token": token_dict,
            "idempotency_key": "obj-crash-key",
            "expected_version": 1,
            "cost": 1,
            "input_hash": HASH_A,
            "tool_name": "object_tool",
            "payload": {"kind": "raw-measurement"},
            "payload_bytes_hex": payload_bytes.hex(),
        },
    )

    ledger = Ledger(root)
    try:
        # (a) Object is durably archived, but no ledger event/receipt/object row references it.
        archived = root / "objects" / expected_hex[:2] / expected_hex[2:]
        assert archived.is_file()
        assert archived.read_bytes() == payload_bytes
        assert ledger.get_events(token)[-1].seq == 1
        assert len(ledger.get_events(token)) == 1  # only budget init
        assert len(ledger.list_receipts(token)) == 1
        assert ledger.get_receipt(token, "obj-crash-key") is None
        assert ledger.get_budget(token) == BudgetState(initial=5, spent=0, reserved=0)

        report = ledger.recover()
        assert f"sha256:{expected_hex}" in report.orphan_objects
        assert report.missing_objects == ()
        assert report.corrupted_objects == ()
        assert ledger.get_receipt(token, "obj-crash-key") is None
        _assert_views_equal(ledger, token)

        # Re-submitting the same request adopts the archived object and commits a single event.
        committed = ledger.record_receipt(
            token,
            idempotency_key="obj-crash-key",
            tool_name="object_tool",
            input_hash=HASH_A,
            cost=1,
            expected_version=1,
            payload={"kind": "raw-measurement"},
            payload_bytes=payload_bytes,
        )
        assert committed.event.payload_ref == expected_rel
        assert ledger.get_budget(token) == BudgetState(initial=5, spent=1, reserved=0)
        assert ledger.objects.get_bytes(f"sha256:{expected_hex}") == payload_bytes
        report2 = ledger.recover()
        assert f"sha256:{expected_hex}" not in report2.orphan_objects
        _assert_views_equal(ledger, token)
    finally:
        ledger.close()


def test_crash_b_after_sqlite_commit_before_return_replays_without_duplicate(tmp_path: Path) -> None:
    root = tmp_path / "store"
    led, token = _setup_ledger(root, budget=5)
    token_dict = token.to_dict()
    led.close()

    params = dict(
        idempotency_key="commit-crash-key",
        tool_name="commit_tool",
        input_hash=HASH_A,
        cost=2,
        payload={"note": "committed then crashed"},
    )
    _run_crash_worker(
        tmp_path,
        {
            "mode": "crash_after_commit",
            "root": str(root),
            "token": token_dict,
            "expected_point": "after_commit_before_return",
            "expected_version": 1,
            **params,
        },
    )

    ledger = Ledger(root)
    try:
        receipt = ledger.get_receipt(token, "commit-crash-key")
        assert receipt is not None
        assert receipt.status == "applied"
        assert receipt.cost == 2
        assert ledger.get_budget(token) == BudgetState(initial=5, spent=2, reserved=0)
        assert len(ledger.get_events(token)) == 2
        assert len([r for r in ledger.list_receipts(token) if r.idempotency_key == "commit-crash-key"]) == 1
        assert len(ledger.fetch_outbox(0)) == 2
        report = ledger.recover()
        assert report.operations_marked_unknown == ()
        assert report.orphan_objects == ()
        _assert_views_equal(ledger, token)

        replay = ledger.record_receipt(
            token,
            expected_version=1,
            **params,
        )
        assert replay.replayed is True
        assert replay.receipt.receipt_id == receipt.receipt_id
        assert replay.event.event_id == ledger.get_events(token)[1].event_id
        assert ledger.get_budget(token) == BudgetState(initial=5, spent=2, reserved=0)
        assert len(ledger.get_events(token)) == 2
        assert len([r for r in ledger.list_receipts(token) if r.idempotency_key == "commit-crash-key"]) == 1
        assert len(ledger.fetch_outbox(0)) == 2
        _assert_views_equal(ledger, token)
    finally:
        ledger.close()


def test_crash_c_external_call_dispatched_without_response_verify_executed_no_double_charge(
    tmp_path: Path,
) -> None:
    root = tmp_path / "store"
    side_log = tmp_path / "external_side_effects.log"
    led, token = _setup_ledger(root, budget=5)
    token_dict = token.to_dict()
    led.close()

    _run_crash_worker(
        tmp_path,
        {
            "mode": "crash_external",
            "root": str(root),
            "token": token_dict,
            "operation_id": "op-ext-1",
            "idempotency_key": "op-ext-1-begin",
            "result_idempotency_key": "op-ext-1-result",
            "expected_version": 1,
            "cost": 2,
            "input_hash": HASH_A,
            "tool_name": "external_tool",
            "payload": {"args": ["read", "instrument-1"]},
            "side_effect_log": str(side_log),
            "expected_point": "after_external_dispatch_before_response",
            "outcome_status": "applied",
            "output_hash": HASH_C,
            "output_ref": "objects/output/v1",
        },
    )
    assert side_log.read_text(encoding="utf-8").splitlines() == ["executed:op-ext-1"]

    ledger = Ledger(root)
    try:
        op = ledger.get_operation("op-ext-1")
        assert op is not None and op.status == "dispatched"
        assert op.reserved_cost == 2
        receipt = ledger.get_receipt(token, "op-ext-1-begin")
        assert receipt is not None and receipt.status == "received"
        assert receipt.budget_remaining == 3
        assert ledger.get_budget(token) == BudgetState(initial=5, spent=0, reserved=2)
        assert len(ledger.get_events(token)) == 2

        report = ledger.recover()
        assert report.operations_marked_unknown == ("op-ext-1",)
        op_unknown = ledger.get_operation("op-ext-1")
        assert op_unknown is not None and op_unknown.status == "outcome_unknown"
        assert op_unknown.reserved_cost == 2
        receipt_unknown = ledger.get_receipt(token, "op-ext-1-begin")
        assert receipt_unknown is not None and receipt_unknown.status == "outcome_unknown"
        assert receipt_unknown.budget_remaining == 3
        # Reservation retained: cannot release or retry before executor verification.
        assert ledger.get_budget(token) == BudgetState(initial=5, spent=0, reserved=2)
        assert len(ledger.get_events(token)) == 3
        _assert_views_equal(ledger, token)

        # Recovery is idempotent.
        report_again = ledger.recover()
        assert report_again.operations_marked_unknown == ()
        assert len(ledger.get_events(token)) == 3

        # Plain release / failed resolution forbidden while outcome unknown.
        with pytest.raises(ProtocolError) as exc_release:
            ledger.release_budget(
                token,
                reservation_id="op-ext-1",
                idempotency_key="op-ext-1-release-without-verify",
                expected_version=3,
            )
        assert exc_release.value.code == ProtocolErrorCode.VERIFICATION_REQUIRED
        with pytest.raises(ProtocolError) as exc_resolve:
            ledger.resolve_operation(
                token,
                operation_id="op-ext-1",
                status="failed",
                idempotency_key="op-ext-1-resolve-without-verify",
                expected_version=3,
            )
        assert exc_resolve.value.code == ProtocolErrorCode.VERIFICATION_REQUIRED
        assert ledger.get_budget(token) == BudgetState(initial=5, spent=0, reserved=2)
        assert ledger.get_scope_version(token) == 3

        # Confirmed executed -> converge to applied with no second charge and no duplicate side effect.
        verified = ledger.verify_operation(
            token,
            operation_id="op-ext-1",
            executed=True,
            idempotency_key="op-ext-1-verify",
            expected_version=3,
            executor_evidence={"executor": "external_service", "operation_id": "op-ext-1", "executed": True},
            output_hash=HASH_C,
            output_ref="objects/output/v1",
        )
        assert verified.operation is not None
        assert verified.operation.status == "applied"
        assert verified.operation.reserved_cost == 0
        assert verified.receipt.status == "applied"
        assert verified.receipt.cost == 2
        assert verified.receipt.budget_remaining == 3
        assert ledger.get_budget(token) == BudgetState(initial=5, spent=2, reserved=0)
        assert side_log.read_text(encoding="utf-8").splitlines() == ["executed:op-ext-1"]
        assert len(ledger.get_events(token)) == 4
        _assert_views_equal(ledger, token)

        # No double charge on later resolution attempts.
        with pytest.raises(ProtocolError) as exc_again:
            ledger.resolve_operation(
                token,
                operation_id="op-ext-1",
                status="applied",
                idempotency_key="op-ext-1-resolve-after-verify",
                expected_version=4,
            )
        assert exc_again.value.code == ProtocolErrorCode.INVALID_TRANSITION
        assert ledger.get_budget(token) == BudgetState(initial=5, spent=2, reserved=0)
        assert side_log.read_text(encoding="utf-8").splitlines() == ["executed:op-ext-1"]
    finally:
        ledger.close()


def test_crash_c_verify_not_executed_releases_reservation_and_allows_single_retry(tmp_path: Path) -> None:
    root = tmp_path / "store"
    side_log = tmp_path / "external_side_effects_never.log"
    led, token = _setup_ledger(root, budget=5)
    token_dict = token.to_dict()
    led.close()

    _run_crash_worker(
        tmp_path,
        {
            "mode": "crash_external",
            "root": str(root),
            "token": token_dict,
            "operation_id": "op-never",
            "idempotency_key": "op-never-begin",
            "expected_version": 1,
            "cost": 3,
            "input_hash": HASH_A,
            "tool_name": "external_tool",
            "side_effect_log": str(side_log),
            "expected_point": "after_intent_commit_before_dispatch",
        },
    )
    # Crash occurred before external call was emitted.
    assert not side_log.exists() or side_log.read_text(encoding="utf-8") == ""

    ledger = Ledger(root)
    try:
        assert ledger.get_budget(token) == BudgetState(initial=5, spent=0, reserved=3)
        report = ledger.recover()
        assert report.operations_marked_unknown == ("op-never",)
        assert ledger.get_budget(token) == BudgetState(initial=5, spent=0, reserved=3)

        with pytest.raises(ProtocolError) as exc_release:
            ledger.release_budget(
                token,
                reservation_id="op-never",
                idempotency_key="release-never-unverified",
                expected_version=3,
            )
        assert exc_release.value.code == ProtocolErrorCode.VERIFICATION_REQUIRED

        released = ledger.verify_operation(
            token,
            operation_id="op-never",
            executed=False,
            idempotency_key="verify-never-not-executed",
            expected_version=3,
            executor_evidence={"executor": "external_service", "operation_id": "op-never", "executed": False},
        )
        assert released.operation is not None
        assert released.operation.status == "failed"
        assert released.operation.error_code == "verified_not_executed"
        assert released.receipt.status == "failed"
        assert released.receipt.cost == 0
        assert released.receipt.budget_remaining == 5
        assert ledger.get_budget(token) == BudgetState(initial=5, spent=0, reserved=0)
        _assert_views_equal(ledger, token)

        def execute_once() -> ExternalOutcome:
            with side_log.open("a", encoding="utf-8") as handle:
                handle.write("executed:op-never-retry\n")
            return ExternalOutcome(status="applied", output_hash=HASH_B)

        retry = ledger.run_operation(
            token,
            operation_id="op-never-retry",
            idempotency_key="op-never-retry-begin",
            tool_name="external_tool",
            input_hash=HASH_A,
            cost=3,
            expected_version=4,
            execute=execute_once,
            result_idempotency_key="op-never-retry-result",
        )
        assert retry.result is not None and retry.result.operation is not None
        assert retry.result.operation.status == "applied"
        assert ledger.get_budget(token) == BudgetState(initial=5, spent=3, reserved=0)
        assert side_log.read_text(encoding="utf-8").splitlines() == ["executed:op-never-retry"]
        assert ledger.recover().operations_marked_unknown == ()
        _assert_views_equal(ledger, token)
    finally:
        ledger.close()


def test_crash_d_outbox_pending_before_projection_then_consume_and_replay(tmp_path: Path) -> None:
    root = tmp_path / "store"
    led, token = _setup_ledger(root, budget=5)
    token_dict = token.to_dict()
    led.close()

    _run_crash_worker(
        tmp_path,
        {
            "mode": "crash_after_commit",
            "root": str(root),
            "token": token_dict,
            "expected_point": "after_commit_before_projection",
            "idempotency_key": "outbox-crash-key",
            "expected_version": 1,
            "cost": 1,
            "input_hash": HASH_A,
            "tool_name": "outbox_tool",
            "payload": {"pending_projection": True},
        },
    )

    ledger = Ledger(root)
    try:
        assert len(ledger.get_events(token)) == 2
        entries = ledger.fetch_outbox(0)
        assert len(entries) == 2
        assert ledger.get_projection_watermark("projector-1") == 0
        assert ledger.get_projection_state("projector-1") is None
        assert ledger.get_budget(token) == BudgetState(initial=5, spent=1, reserved=0)
        _assert_views_equal(ledger, token)

        projected = ledger.consume_outbox("projector-1")
        assert projected.consumed == 2
        assert projected.watermark == entries[-1].outbox_id
        rebuilt = ledger.rebuild_state_view()
        assert projected.state_canonical_json == rebuilt.canonical_json
        assert projected.state_digest == rebuilt.digest
        assert ledger.get_projection_watermark("projector-1") == entries[-1].outbox_id

        # Replay after crash is idempotent: consuming again applies nothing and keeps watermark.
        again = ledger.consume_outbox("projector-1")
        assert again.consumed == 0
        assert again.watermark == entries[-1].outbox_id
        assert again.state_digest == rebuilt.digest
        assert ledger.fetch_outbox(after_cursor=again.watermark) == []
        assert ledger.get_projection_watermark("projector-1") == entries[-1].outbox_id
        _assert_views_equal(ledger, token)
    finally:
        ledger.close()


def test_crash_during_outbox_projection_transaction_rolls_back_and_replays_once(tmp_path: Path) -> None:
    root = tmp_path / "store"
    led, token = _setup_ledger(root, budget=5)
    token_dict = token.to_dict()
    led.record_receipt(
        token,
        idempotency_key="pre-projection",
        tool_name="tool",
        input_hash=HASH_A,
        cost=1,
        expected_version=1,
    )
    assert len(led.get_events(token)) == 2
    led.close()

    _run_crash_worker(
        tmp_path,
        {
            "mode": "crash_outbox_consume",
            "root": str(root),
            "token": token_dict,
            "projector": "projector-crash",
        },
    )

    ledger = Ledger(root)
    try:
        # Transaction crashed before COMMIT: watermark/applied/state must be untouched.
        assert ledger.get_projection_watermark("projector-crash") == 0
        assert ledger.get_projection_state("projector-crash") is None
        assert ledger.get_budget(token) == BudgetState(initial=5, spent=1, reserved=0)
        assert len(ledger.get_events(token)) == 2

        projected = ledger.consume_outbox("projector-crash")
        assert projected.consumed == 2
        rebuilt = ledger.rebuild_state_view()
        assert projected.state_digest == rebuilt.digest
        assert projected.state_canonical_json == rebuilt.canonical_json
        assert ledger.get_projection_watermark("projector-crash") == projected.watermark

        again = ledger.consume_outbox("projector-crash")
        assert again.consumed == 0
        assert again.watermark == projected.watermark
        _assert_views_equal(ledger, token)
    finally:
        ledger.close()
