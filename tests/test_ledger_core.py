"""Offline deterministic tests for the P1.1 WAL event ledger core."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import re
import sqlite3
import threading
from typing import Any

import pytest

from recheck.core import (
    OUTBOX_TOPIC_EVENTS_V1,
    BudgetState,
    ExternalOutcome,
    LeaseToken,
    Ledger,
    ObjectStore,
)
from recheck.protocol import ProtocolError, ProtocolErrorCode, validate_against_schema

HASH_A = "sha256:" + "a" * 64
HASH_B = "sha256:" + "b" * 64
HASH_C = "sha256:" + "c" * 64
HASH_D = "sha256:" + "d" * 64


class FakeClock:
    def __init__(self, start: float = 1_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _open_ledger(tmp_path: Path, *, budget: int = 10, clock: FakeClock | None = None) -> tuple[Ledger, LeaseToken]:
    led = Ledger(tmp_path / "store", clock=clock)
    lease = led.acquire_lease("exp-1", "main", "ep-1", "worker-a", ttl_seconds=600.0)
    token = lease.to_token()
    led.initialize_budget(token, amount=budget, idempotency_key="budget-init", expected_version=0)
    return led, token


def test_sqlite_wal_pragmas_are_enforced(tmp_path: Path) -> None:
    led = Ledger(tmp_path / "store")
    pragmas = led.pragma_state()
    assert pragmas["journal_mode"] == "wal"
    assert pragmas["synchronous"] == 2  # PRAGMA synchronous=FULL
    assert pragmas["foreign_keys"] == 1
    assert pragmas["busy_timeout_ms"] == 30_000
    row = sqlite3.connect(str(led.db_path)).execute(
        "SELECT value FROM schema_meta WHERE key='schema_version'"
    ).fetchone()
    assert row == ("1",)
    led.close()


def test_lease_lifecycle_renew_takeover_epoch_and_expiry(tmp_path: Path) -> None:
    clock = FakeClock()
    led, token = _open_ledger(tmp_path, budget=10, clock=clock)

    # Exclusive acquire while active lease exists.
    with pytest.raises(ProtocolError) as exc:
        led.acquire_lease("exp-1", "main", "ep-1", "worker-b", ttl_seconds=10.0)
    assert exc.value.code == ProtocolErrorCode.LEASE_HELD

    # Renew keeps epoch and extends expiry.
    original_epoch = token.epoch
    renewed = led.renew_lease(token, ttl_seconds=100.0)
    assert renewed.epoch == original_epoch
    assert renewed.expires_at > clock.now

    # Takeover increments epoch; old epoch writes are rejected without side effects.
    takeover = led.takeover_lease("exp-1", "main", "ep-1", "worker-b", ttl_seconds=100.0)
    assert takeover.epoch == original_epoch + 1
    new_token = takeover.to_token()
    before_events = len(led.get_events(token))
    before_budget = led.get_budget(token)
    with pytest.raises(ProtocolError) as exc_stale:
        led.record_receipt(
            token,
            idempotency_key="stale-epoch-write",
            tool_name="tool",
            input_hash=HASH_A,
            cost=1,
            expected_version=1,
        )
    assert exc_stale.value.code == ProtocolErrorCode.EPOCH_STALE
    assert len(led.get_events(token)) == before_events
    assert led.get_budget(token) == before_budget
    assert led.get_receipt(token, "stale-epoch-write") is None

    with pytest.raises(ProtocolError) as exc_renew_stale:
        led.renew_lease(token, ttl_seconds=100.0)
    assert exc_renew_stale.value.code == ProtocolErrorCode.EPOCH_STALE

    # New epoch succeeds.
    ok = led.record_receipt(
        new_token,
        idempotency_key="new-epoch-write",
        tool_name="tool",
        input_hash=HASH_A,
        cost=1,
        expected_version=1,
    )
    assert not ok.replayed
    assert ok.event.epoch == takeover.epoch

    # Forged token claiming current epoch but wrong token string is rejected.
    forged = LeaseToken(
        experiment_id=new_token.experiment_id,
        branch_id=new_token.branch_id,
        episode_id=new_token.episode_id,
        owner=new_token.owner,
        token="0" * 48,
        epoch=new_token.epoch,
    )
    with pytest.raises(ProtocolError) as exc_forged:
        led.record_receipt(
            forged,
            idempotency_key="forged-token",
            tool_name="tool",
            input_hash=HASH_B,
            cost=1,
            expected_version=2,
        )
    assert exc_forged.value.code == ProtocolErrorCode.LEASE_NOT_HELD

    # Expiry rejects writes and renewals.
    clock.advance(500.0)
    with pytest.raises(ProtocolError) as exc_expired:
        led.record_receipt(
            new_token,
            idempotency_key="expired-write",
            tool_name="tool",
            input_hash=HASH_B,
            cost=1,
            expected_version=2,
        )
    assert exc_expired.value.code == ProtocolErrorCode.LEASE_EXPIRED
    with pytest.raises(ProtocolError) as exc_expired_renew:
        led.renew_lease(new_token, ttl_seconds=100.0)
    assert exc_expired_renew.value.code == ProtocolErrorCode.LEASE_EXPIRED

    # Expired lease can be taken over and increments epoch again.
    next_lease = led.acquire_lease("exp-1", "main", "ep-1", "worker-c", ttl_seconds=50.0)
    assert next_lease.epoch == takeover.epoch + 1

    # Release revokes token.
    next_token = next_lease.to_token()
    led.release_lease(next_token)
    with pytest.raises(ProtocolError) as exc_released:
        led.record_receipt(
            next_token,
            idempotency_key="released-write",
            tool_name="tool",
            input_hash=HASH_C,
            cost=1,
            expected_version=2,
        )
    assert exc_released.value.code == ProtocolErrorCode.LEASE_NOT_HELD
    led.assert_view_consistent()


def test_expected_version_and_input_validation_reject_without_writes(tmp_path: Path) -> None:
    led, token = _open_ledger(tmp_path, budget=10)
    and_events = len(led.get_events(token))
    before_budget = led.get_budget(token)
    before_version = led.get_scope_version(token)

    # Wrong expected_version.
    with pytest.raises(ProtocolError) as exc_ver:
        led.record_receipt(
            token,
            idempotency_key="wrong-version",
            tool_name="tool",
            input_hash=HASH_A,
            cost=1,
            expected_version=0,
        )
    assert exc_ver.value.code == ProtocolErrorCode.VERSION_CONFLICT

    # Bool cost / expected_version and malformed hash rejected before any writes.
    with pytest.raises(ProtocolError) as exc_bool_cost:
        led.record_receipt(
            token,
            idempotency_key="bool-cost",
            tool_name="tool",
            input_hash=HASH_A,
            cost=True,  # type: ignore[arg-type]
            expected_version=before_version,
        )
    assert exc_bool_cost.value.code == ProtocolErrorCode.INVALID_VALUE

    with pytest.raises(ProtocolError) as exc_bool_ver:
        led.record_receipt(
            token,
            idempotency_key="bool-ver",
            tool_name="tool",
            input_hash=HASH_A,
            cost=1,
            expected_version=True,  # type: ignore[arg-type]
        )
    assert exc_bool_ver.value.code == ProtocolErrorCode.INVALID_VALUE

    with pytest.raises(ProtocolError) as exc_hash:
        led.record_receipt(
            token,
            idempotency_key="bad-hash",
            tool_name="tool",
            input_hash="not-a-sha256",
            cost=1,
            expected_version=before_version,
        )
    assert exc_hash.value.code == ProtocolErrorCode.INVALID_HASH_FORMAT

    assert len(led.get_events(token)) == and_events
    assert led.get_budget(token) == before_budget
    assert led.get_scope_version(token) == before_version
    for key in ("wrong-version", "bool-cost", "bool-ver", "bad-hash"):
        assert led.get_receipt(token, key) is None


def test_budget_reserve_settle_release_and_overdraw(tmp_path: Path) -> None:
    led, token = _open_ledger(tmp_path, budget=3)
    assert led.get_budget(token) == BudgetState(initial=3, spent=0, reserved=0)

    r1 = led.reserve_budget(
        token,
        reservation_id="res-1",
        amount=2,
        idempotency_key="reserve-1",
        expected_version=1,
    )
    assert r1.operation is not None and r1.operation.status == "dispatched"
    assert r1.receipt.status == "received"
    assert r1.receipt.budget_remaining == 1
    assert led.get_budget(token) == BudgetState(initial=3, spent=0, reserved=2)

    # Overdraw during reservation is rejected atomically.
    with pytest.raises(ProtocolError) as exc_over:
        led.reserve_budget(
            token,
            reservation_id="res-too-big",
            amount=2,
            idempotency_key="reserve-too-big",
            expected_version=2,
        )
    assert exc_over.value.code == ProtocolErrorCode.BUDGET_EXCEEDED
    assert led.get_budget(token) == BudgetState(initial=3, spent=0, reserved=2)
    assert led.get_scope_version(token) == 2
    assert led.get_operation("res-too-big") is None

    settled = led.settle_budget(
        token,
        reservation_id="res-1",
        idempotency_key="settle-1",
        expected_version=2,
    )
    assert settled.operation is not None and settled.operation.status == "applied"
    assert settled.receipt.status == "applied"
    assert settled.receipt.cost == 2
    assert settled.receipt.budget_remaining == 1
    assert led.get_budget(token) == BudgetState(initial=3, spent=2, reserved=0)

    # Re-resolving an already applied operation is rejected and never double-charges.
    with pytest.raises(ProtocolError) as exc_twice:
        led.settle_budget(
            token,
            reservation_id="res-1",
            idempotency_key="settle-1-again",
            expected_version=3,
        )
    assert exc_twice.value.code == ProtocolErrorCode.INVALID_TRANSITION
    assert led.get_budget(token) == BudgetState(initial=3, spent=2, reserved=0)

    # Reserve remaining 1 and release it.
    r2 = led.reserve_budget(
        token,
        reservation_id="res-2",
        amount=1,
        idempotency_key="reserve-2",
        expected_version=3,
    )
    assert r2.receipt.budget_remaining == 0
    released = led.release_budget(
        token,
        reservation_id="res-2",
        idempotency_key="release-2",
        expected_version=4,
        error_code="external_rejected",
    )
    assert released.operation is not None and released.operation.status == "failed"
    assert released.receipt.status == "failed"
    assert released.receipt.cost == 0
    assert released.receipt.error_code == "external_rejected"
    assert released.receipt.budget_remaining == 1
    assert led.get_budget(token) == BudgetState(initial=3, spent=2, reserved=0)

    # Direct receipt overdraw is also rejected atomically.
    with pytest.raises(ProtocolError) as exc_direct:
        led.record_receipt(
            token,
            idempotency_key="direct-overdraw",
            tool_name="tool",
            input_hash=HASH_A,
            cost=2,
            expected_version=5,
        )
    assert exc_direct.value.code == ProtocolErrorCode.BUDGET_EXCEEDED
    assert led.get_budget(token) == BudgetState(initial=3, spent=2, reserved=0)
    assert led.get_scope_version(token) == 5

    for event in led.get_events(token):
        assert validate_against_schema("Event", event.to_canonical_dict()) == []
    for receipt in led.list_receipts(token):
        assert validate_against_schema("Receipt", receipt.to_canonical_dict()) == []
    led.assert_view_consistent()


def test_idempotency_sequential_replay_100_and_conflict_rejection(tmp_path: Path) -> None:
    led, token = _open_ledger(tmp_path, budget=10)
    kwargs = dict(
        idempotency_key="replay-key-1",
        tool_name="query_instrument",
        input_hash=HASH_A,
        cost=3,
        expected_version=1,
        payload={"instrument": "inst-1", "report_version": 2},
    )
    first = led.record_receipt(token, **kwargs)
    assert not first.replayed

    replay_results = [led.record_receipt(token, **kwargs) for _ in range(100)]
    assert all(r.replayed for r in replay_results)
    assert {r.receipt.receipt_id for r in replay_results} == {first.receipt.receipt_id}
    assert {r.event.event_id for r in replay_results} == {first.event.event_id}
    assert {r.receipt.to_canonical_json() for r in replay_results} == {first.receipt.to_canonical_json()}

    assert len([r for r in led.list_receipts(token) if r.idempotency_key == "replay-key-1"]) == 1
    assert len(led.list_receipts(token)) == 2  # budget init receipt + one request receipt
    assert len(led.get_events(token)) == 2  # budget init + one receipt event
    assert led.get_budget(token) == BudgetState(initial=10, spent=3, reserved=0)
    assert len(led.fetch_outbox(0)) == 2

    snapshot = (
        len(led.get_events(token)),
        len(led.list_receipts(token)),
        led.get_budget(token),
        led.get_scope_version(token),
        len(led.fetch_outbox(0)),
        first.receipt.to_canonical_json(),
    )

    conflict_variants = [
        {**kwargs, "input_hash": HASH_B},
        {**kwargs, "cost": 4},
        {**kwargs, "tool_name": "other_tool"},
        {**kwargs, "payload": {"instrument": "inst-1", "report_version": 3}},
        {**kwargs, "operation_id": "op-different"},
        {**kwargs, "status": "failed"},
        {**kwargs, "output_hash": HASH_D},
    ]
    for variant in conflict_variants:
        with pytest.raises(ProtocolError) as exc:
            led.record_receipt(token, **variant)
        assert exc.value.code == ProtocolErrorCode.IDEMPOTENCY_KEY_CONFLICT
        assert (
            len(led.get_events(token)),
            len(led.list_receipts(token)),
            led.get_budget(token),
            led.get_scope_version(token),
            len(led.fetch_outbox(0)),
            first.receipt.to_canonical_json(),
        ) == snapshot

    # Same key in a different scope is independent and allowed.
    lease2 = led.acquire_lease("exp-2", "main", "ep-1", "worker-b", ttl_seconds=600.0)
    tok2 = lease2.to_token()
    led.initialize_budget(tok2, amount=5, idempotency_key="budget-init", expected_version=0)
    other_scope = led.record_receipt(tok2, **kwargs)
    assert not other_scope.replayed
    assert other_scope.receipt.receipt_id != first.receipt.receipt_id
    led.assert_view_consistent()


def test_idempotency_concurrent_replay_100_threads(tmp_path: Path) -> None:
    led, token = _open_ledger(tmp_path, budget=10)
    root = led.root
    token_dict = token.to_dict()
    expected_version = led.get_scope_version(token)
    assert expected_version == 1

    barrier = threading.Barrier(100)

    def worker() -> dict[str, Any]:
        local_ledger = Ledger(root)
        local_token = LeaseToken.from_dict(token_dict)
        barrier.wait(timeout=60)
        try:
            result = local_ledger.record_receipt(
                local_token,
                idempotency_key="concurrent-replay-key",
                tool_name="replay_tool",
                input_hash=HASH_A,
                cost=2,
                expected_version=expected_version,
                payload={"same": True},
            )
            return {
                "replayed": result.replayed,
                "receipt_id": result.receipt.receipt_id,
                "event_id": result.event.event_id,
                "receipt_json": result.receipt.to_canonical_json(),
            }
        finally:
            local_ledger.close()

    with ThreadPoolExecutor(max_workers=100) as pool:
        futures = [pool.submit(worker) for _ in range(100)]
        results = [future.result(timeout=120) for future in futures]

    assert sum(1 for r in results if not r["replayed"]) == 1
    assert sum(1 for r in results if r["replayed"]) == 99
    assert len({r["receipt_id"] for r in results}) == 1
    assert len({r["event_id"] for r in results}) == 1
    assert len({r["receipt_json"] for r in results}) == 1
    assert len([r for r in led.list_receipts(token) if r.idempotency_key == "concurrent-replay-key"]) == 1
    assert len(led.list_receipts(token)) == 2  # budget init receipt + one request receipt
    assert len(led.get_events(token)) == 2
    assert led.get_budget(token) == BudgetState(initial=10, spent=2, reserved=0)
    led.assert_view_consistent()


def test_content_addressed_object_store_roundtrip_corruption_and_orphans(tmp_path: Path) -> None:
    store = ObjectStore(tmp_path / "store" / "objects")
    data = "材料实验报告 v1: Δ=7 MPa".encode("utf-8")
    expected_hex = hashlib.sha256(data).hexdigest()

    ref = store.put_bytes(data)
    assert ref.digest == f"sha256:{expected_hex}"
    assert ref.digest_hex == expected_hex
    assert ref.rel_path == f"objects/{expected_hex[:2]}/{expected_hex[2:]}"
    assert re.match(r"^objects/[0-9a-f]{2}/[0-9a-f]{62}$", ref.rel_path)
    archived = store.root / expected_hex[:2] / expected_hex[2:]
    assert archived.is_file()
    assert store.scan().temp_files == ()
    assert store.get_bytes(ref.digest) == data

    # Idempotent put of identical bytes.
    ref2 = store.put_bytes(data)
    assert ref2 == ref
    assert store.get_bytes(expected_hex) == data

    # Missing object rejected.
    with pytest.raises(ProtocolError) as exc_missing:
        store.get_bytes("sha256:" + "0" * 64)
    assert exc_missing.value.code == ProtocolErrorCode.OBJECT_NOT_FOUND

    # Tampered content is detected on read, then healed by re-put.
    archived.write_bytes(b"tampered")
    with pytest.raises(ProtocolError) as exc_corrupt:
        store.get_bytes(ref.digest)
    assert exc_corrupt.value.code == ProtocolErrorCode.OBJECT_HASH_MISMATCH
    store.put_bytes(data)
    assert store.get_bytes(ref.digest) == data

    # Orphan object archived without a ledger reference is reported by recovery and does not break view equality.
    led = Ledger(tmp_path / "ledger-root")
    lease = led.acquire_lease("exp-1", "main", "ep-1", "worker-a", ttl_seconds=600.0)
    token = lease.to_token()
    led.initialize_budget(token, amount=10, idempotency_key="budget-init", expected_version=0)
    orphan_ref = led.objects.put_bytes(b"orphan-content")
    report = led.recover()
    assert orphan_ref.digest in report.orphan_objects
    assert report.missing_objects == ()
    assert report.corrupted_objects == ()
    assert led.online_state_view().digest == led.rebuild_state_view().digest
    led.assert_view_consistent()

    # Committing an event that references the archived object adopts it; no longer orphan.
    committed = led.record_receipt(
        token,
        idempotency_key="with-object",
        tool_name="object_tool",
        input_hash=HASH_A,
        cost=1,
        expected_version=1,
        payload_bytes=b"orphan-content",
    )
    assert committed.event.payload_ref == orphan_ref.rel_path
    report2 = led.recover()
    assert orphan_ref.digest not in report2.orphan_objects
    assert led.objects.get_bytes(orphan_ref.digest) == b"orphan-content"

    # Tampered committed object is reported as corrupted; missing file as missing.
    archived_path = led.objects.path_for_digest(orphan_ref.digest)
    archived_path.write_bytes(b"corrupted-committed-object")
    report3 = led.recover()
    assert orphan_ref.digest in report3.corrupted_objects
    assert orphan_ref.digest not in report3.missing_objects
    archived_path.unlink()
    report4 = led.recover()
    assert orphan_ref.digest in report4.missing_objects
    # Restoring the valid object keeps state view equality intact.
    led.objects.put_bytes(b"orphan-content")
    assert led.objects.get_bytes(orphan_ref.digest) == b"orphan-content"
    led.assert_view_consistent()
    led.close()


def test_transactional_outbox_projection_and_watermark(tmp_path: Path) -> None:
    led, token = _open_ledger(tmp_path, budget=10)
    r1 = led.record_receipt(
        token,
        idempotency_key="o-1",
        tool_name="tool",
        input_hash=HASH_A,
        cost=2,
        expected_version=1,
    )
    r2 = led.record_receipt(
        token,
        idempotency_key="o-2",
        tool_name="tool",
        input_hash=HASH_B,
        cost=1,
        expected_version=2,
    )
    entries = led.fetch_outbox()
    events = led.get_events(token)
    assert len(entries) == len(events) == 3
    assert [e.outbox_id for e in entries] == sorted(e.outbox_id for e in entries)
    assert [e.event_id for e in entries] == [e.event_id for e in events]
    assert all(e.topic == OUTBOX_TOPIC_EVENTS_V1 for e in entries)
    assert entries[1].event == r1.event
    assert entries[2].event == r2.event
    assert led.fetch_outbox(after_cursor=entries[-1].outbox_id) == []
    assert len(led.fetch_outbox(after_cursor=entries[0].outbox_id, limit=1)) == 1

    ############################################################
    # A rejected write must not append an outbox row.
    with pytest.raises(ProtocolError):
        led.record_receipt(
            token,
            idempotency_key="o-rejected",
            tool_name="tool",
            input_hash=HASH_C,
            cost=999,
            expected_version=3,
        )
    assert len(led.fetch_outbox()) == 3

    # Default projection rebuilds the exact canonical state view.
    proj = led.consume_outbox("state_view_projector")
    assert proj.consumed == 3
    assert proj.watermark == entries[-1].outbox_id
    rebuilt = led.rebuild_state_view()
    assert proj.state_canonical_json == rebuilt.canonical_json
    assert proj.state_digest == rebuilt.digest
    assert led.get_projection_watermark("state_view_projector") == entries[-1].outbox_id
    assert led.get_projection_state("state_view_projector") == rebuilt.view

    # Idempotent consumption: second pass consumes nothing and preserves watermark/digest.
    proj_again = led.consume_outbox("state_view_projector")
    assert proj_again.consumed == 0
    assert proj_again.watermark == entries[-1].outbox_id
    assert proj_again.state_digest == rebuilt.digest

    # Custom reducer projection with explicit cursor acknowledgements.
    ack1 = led.acknowledge_outbox("custom_projector", entries[0].outbox_id, state={"seen": [entries[0].event_id]})
    assert ack1.applied is True
    assert ack1.watermark == entries[0].outbox_id
    duplicate = led.acknowledge_outbox("custom_projector", entries[0].outbox_id, state={"seen": ["duplicate"]})
    assert duplicate.applied is False
    assert duplicate.watermark == entries[0].outbox_id
    assert led.get_projection_state("custom_projector") == {"seen": [entries[0].event_id]}

    # Out-of-order acknowledgement rejected; cursor stays consistent.
    with pytest.raises(ProtocolError) as exc_gap:
        led.acknowledge_outbox("custom_projector", entries[2].outbox_id)
    assert exc_gap.value.code == ProtocolErrorCode.OUTBOX_CURSOR_INVALID
    ack2 = led.acknowledge_outbox("custom_projector", entries[1].outbox_id)
    assert ack2.applied is True and ack2.watermark == entries[1].outbox_id
    ack3 = led.acknowledge_outbox(
        "custom_projector",
        entries[2].outbox_id,
        state={"seen": [entries[0].event_id, entries[1].event_id, entries[2].event_id]},
    )
    assert ack3.applied is True and ack3.watermark == entries[2].outbox_id

    # Custom reducer consumption.
    def count_reducer(state: dict[str, Any], event: Any) -> dict[str, Any]:
        state = dict(state)
        state.setdefault("event_ids", []).append(event.event_id)
        return state

    custom = led.consume_outbox("counter", reducer=count_reducer)
    assert custom.consumed == 3
    assert custom.state == {"event_ids": [e.event_id for e in events]}
    led.assert_view_consistent()


def test_operation_two_phase_and_idempotent_resolution(tmp_path: Path) -> None:
    led, token = _open_ledger(tmp_path, budget=5)
    calls = {"n": 0}

    def execute() -> ExternalOutcome:
        calls["n"] += 1
        return ExternalOutcome(status="applied", output_hash=HASH_C, output_ref="objects/output.txt")

    run = led.run_operation(
        token,
        operation_id="op-1",
        idempotency_key="op-1-begin",
        tool_name="external_tool",
        input_hash=HASH_A,
        cost=2,
        expected_version=1,
        execute=execute,
        result_idempotency_key="op-1-result",
    )
    assert calls["n"] == 1
    assert run.begin.operation is not None and run.begin.operation.status == "dispatched"
    assert run.result is not None and run.result.operation is not None
    assert run.result.operation.status == "applied"
    assert run.result.receipt.status == "applied"
    assert run.result.receipt.cost == 2
    assert run.result.receipt.output_hash == HASH_C
    assert run.result.receipt.budget_remaining == 3
    assert led.get_budget(token) == BudgetState(initial=5, spent=2, reserved=0)

    # Replaying the completion request is idempotent and does not double-charge.
    replay = led.resolve_operation(
        token,
        operation_id="op-1",
        status="applied",
        idempotency_key="op-1-result",
        expected_version=run.begin.event.seq,
        output_hash=HASH_C,
        output_ref="objects/output.txt",
    )
    assert replay.replayed is True
    assert replay.receipt.receipt_id == run.result.receipt.receipt_id
    assert led.get_budget(token) == BudgetState(initial=5, spent=2, reserved=0)

    # New completion key against already-resolved operation rejected; no double charge.
    with pytest.raises(ProtocolError) as exc_done:
        led.resolve_operation(
            token,
            operation_id="op-1",
            status="applied",
            idempotency_key="op-1-result-second",
            expected_version=3,
        )
    assert exc_done.value.code == ProtocolErrorCode.INVALID_TRANSITION
    assert led.get_budget(token) == BudgetState(initial=5, spent=2, reserved=0)

    # run_operation replay of existing intent refuses to re-execute external side effect.
    with pytest.raises(ProtocolError) as exc_reexec:
        led.run_operation(
            token,
            operation_id="op-1",
            idempotency_key="op-1-begin",
            tool_name="external_tool",
            input_hash=HASH_A,
            cost=2,
            expected_version=1,
            execute=execute,
            result_idempotency_key="op-1-result",
        )
    assert exc_reexec.value.code == ProtocolErrorCode.INVALID_TRANSITION
    assert calls["n"] == 1

    # Failed external operation releases reservation.
    run_failed = led.run_operation(
        token,
        operation_id="op-2",
        idempotency_key="op-2-begin",
        tool_name="external_tool",
        input_hash=HASH_B,
        cost=2,
        expected_version=3,
        execute=lambda: ExternalOutcome(status="failed", error_code="timeout"),
    )
    assert run_failed.result is not None and run_failed.result.operation is not None
    assert run_failed.result.operation.status == "failed"
    assert run_failed.result.receipt.status == "failed"
    assert run_failed.result.receipt.error_code == "timeout"
    assert run_failed.result.receipt.cost == 0
    assert led.get_budget(token) == BudgetState(initial=5, spent=2, reserved=0)
    led.assert_view_consistent()


def test_crash_recovery_marks_outcome_unknown_and_requires_executor_verification(tmp_path: Path) -> None:
    led, token = _open_ledger(tmp_path, budget=5)
    begun = led.begin_operation(
        token,
        operation_id="op-unknown",
        idempotency_key="op-unknown-begin",
        tool_name="external_tool",
        input_hash=HASH_A,
        cost=2,
        expected_version=1,
    )
    assert begun.operation is not None and begun.operation.status == "dispatched"
    assert led.get_budget(token) == BudgetState(initial=5, spent=0, reserved=2)
    events_before_recovery = len(led.get_events(token))

    report = led.recover()
    assert report.operations_marked_unknown == ("op-unknown",)
    op = led.get_operation("op-unknown")
    assert op is not None and op.status == "outcome_unknown"
    assert op.reserved_cost == 2
    receipt = led.get_receipt(token, "op-unknown-begin")
    assert receipt is not None and receipt.status == "outcome_unknown"
    assert receipt.budget_remaining == 3  # 5 - 2 reserved retained
    assert led.get_budget(token) == BudgetState(initial=5, spent=0, reserved=2)
    assert len(led.get_events(token)) == events_before_recovery + 1

    # Recovery is idempotent.
    report2 = led.recover()
    assert report2.operations_marked_unknown == ()
    assert len(led.get_events(token)) == events_before_recovery + 1

    # Release/retry is forbidden before executor verification confirms not executed.
    with pytest.raises(ProtocolError) as exc_resolve:
        led.resolve_operation(
            token,
            operation_id="op-unknown",
            status="failed",
            idempotency_key="resolve-unknown-fail",
            expected_version=3,
        )
    assert exc_resolve.value.code == ProtocolErrorCode.VERIFICATION_REQUIRED
    with pytest.raises(ProtocolError) as exc_release2:
        led.release_budget(
            token,
            reservation_id="op-unknown",
            idempotency_key="release-unknown",
            expected_version=3,
        )
    assert exc_release2.value.code == ProtocolErrorCode.VERIFICATION_REQUIRED
    assert led.get_budget(token) == BudgetState(initial=5, spent=0, reserved=2)
    assert led.get_scope_version(token) == 3

    # Confirmed executed: converge to applied with no double charge.
    available_before = led.get_budget(token).available
    verified = led.verify_operation(
        token,
        operation_id="op-unknown",
        executed=True,
        idempotency_key="verify-executed",
        expected_version=3,
        executor_evidence={"executor": "fake-side-effect", "operation_id": "op-unknown", "executed": True},
        output_hash=HASH_D,
        output_ref="objects/result.bin",
    )
    assert verified.operation is not None and verified.operation.status == "applied"
    assert verified.operation.verification is not None
    assert verified.operation.verification["executed"] is True
    assert verified.receipt.status == "applied"
    assert verified.receipt.cost == 2
    assert verified.receipt.budget_remaining == available_before
    assert led.get_budget(token) == BudgetState(initial=5, spent=2, reserved=0)
    # Second verification rejected; no extra charge.
    with pytest.raises(ProtocolError) as exc_again:
        led.verify_operation(
            token,
            operation_id="op-unknown",
            executed=True,
            idempotency_key="verify-again",
            expected_version=4,
            executor_evidence={"executed": True},
        )
    assert exc_again.value.code == ProtocolErrorCode.INVALID_TRANSITION
    assert led.get_budget(token) == BudgetState(initial=5, spent=2, reserved=0)
    led.assert_view_consistent()


def test_verified_not_executed_releases_reservation_and_allows_retry(tmp_path: Path) -> None:
    led, token = _open_ledger(tmp_path, budget=5)
    led.begin_operation(
        token,
        operation_id="op-lost",
        idempotency_key="op-lost-begin",
        tool_name="external_tool",
        input_hash=HASH_A,
        cost=3,
        expected_version=1,
    )
    assert led.get_budget(token) == BudgetState(initial=5, spent=0, reserved=3)
    report = led.recover()
    assert report.operations_marked_unknown == ("op-lost",)

    # Release/retry forbidden until verification says not executed.
    with pytest.raises(ProtocolError) as exc_unverified:
        led.release_budget(
            token,
            reservation_id="op-lost",
            idempotency_key="release-lost-unverified",
            expected_version=3,
        )
    assert exc_unverified.value.code == ProtocolErrorCode.VERIFICATION_REQUIRED
    assert led.get_budget(token) == BudgetState(initial=5, spent=0, reserved=3)

    released = led.verify_operation(
        token,
        operation_id="op-lost",
        executed=False,
        idempotency_key="verify-not-executed",
        expected_version=3,
        executor_evidence={"executor": "fake-side-effect", "operation_id": "op-lost", "executed": False},
    )
    assert released.operation is not None and released.operation.status == "failed"
    assert released.operation.error_code == "verified_not_executed"
    assert released.receipt.status == "failed"
    assert released.receipt.cost == 0
    assert released.receipt.budget_remaining == 5
    assert led.get_budget(token) == BudgetState(initial=5, spent=0, reserved=0)

    # Same operation_id cannot be dispatched again.
    with pytest.raises(ProtocolError) as exc_reuse:
        led.begin_operation(
            token,
            operation_id="op-lost",
            idempotency_key="op-lost-retry-same-id",
            tool_name="external_tool",
            input_hash=HASH_A,
            cost=3,
            expected_version=4,
        )
    assert exc_reuse.value.code == ProtocolErrorCode.OPERATION_EXISTS

    # Retry with a new operation_id succeeds using restored budget.
    retry = led.begin_operation(
        token,
        operation_id="op-retry",
        idempotency_key="op-retry-begin",
        tool_name="external_tool",
        input_hash=HASH_A,
        cost=3,
        expected_version=4,
    )
    assert retry.operation is not None and retry.operation.status == "dispatched"
    assert led.get_budget(token) == BudgetState(initial=5, spent=0, reserved=3)
    settled = led.resolve_operation(
        token,
        operation_id="op-retry",
        status="applied",
        idempotency_key="op-retry-result",
        expected_version=5,
    )
    assert settled.operation is not None and settled.operation.status == "applied"
    assert led.get_budget(token) == BudgetState(initial=5, spent=3, reserved=0)
    led.assert_view_consistent()


def test_operation_rejects_wrong_scope_and_unknown_references(tmp_path: Path) -> None:
    led, token = _open_ledger(tmp_path, budget=5)
    # Operation in another scope cannot be resolved from this scope's lease.
    lease2 = led.acquire_lease("exp-2", "main", "ep-1", "worker-b", ttl_seconds=600.0)
    tok2 = lease2.to_token()
    led.initialize_budget(tok2, amount=5, idempotency_key="budget-init-2", expected_version=0)
    led.begin_operation(
        tok2,
        operation_id="op-scope-2",
        idempotency_key="op-scope-2-begin",
        tool_name="external_tool",
        input_hash=HASH_A,
        cost=1,
        expected_version=1,
    )
    with pytest.raises(ProtocolError) as exc_scope:
        led.resolve_operation(
            token,
            operation_id="op-scope-2",
            status="applied",
            idempotency_key="wrong-scope-resolve",
            expected_version=1,
        )
    assert exc_scope.value.code == ProtocolErrorCode.INVALID_TRANSITION
    with pytest.raises(ProtocolError) as exc_missing:
        led.resolve_operation(
            token,
            operation_id="op-does-not-exist",
            status="applied",
            idempotency_key="missing-resolve",
            expected_version=1,
        )
    assert exc_missing.value.code == ProtocolErrorCode.OPERATION_NOT_FOUND
    led.assert_view_consistent()


def test_state_view_detects_online_divergence(tmp_path: Path) -> None:
    led, token = _open_ledger(tmp_path, budget=5)
    led.record_receipt(
        token,
        idempotency_key="view-1",
        tool_name="tool",
        input_hash=HASH_A,
        cost=1,
        expected_version=1,
    )
    assert led.online_state_view().canonical_json == led.rebuild_state_view().canonical_json
    # Directly tamper with a materialized table to verify consistency check catches divergence.
    with led._write_tx() as conn:
        row = conn.execute("SELECT receipt_id, canonical_json FROM receipts").fetchone()
        import json

        tampered = json.loads(row["canonical_json"])
        tampered["cost"] = 999
        conn.execute(
            "UPDATE receipts SET canonical_json=? WHERE receipt_id=?",
            (json.dumps(tampered, sort_keys=True), row["receipt_id"]),
        )
    with pytest.raises(ProtocolError) as exc:
        led.assert_view_consistent()
    assert exc.value.code == ProtocolErrorCode.LEDGER_CORRUPT


def test_budget_init_idempotency_replay_conflict_and_duplicate_init(tmp_path: Path) -> None:
    led = Ledger(tmp_path / "store")
    lease = led.acquire_lease("exp-1", "main", "ep-1", "worker-a", ttl_seconds=600.0)
    token = lease.to_token()
    first = led.initialize_budget(token, amount=7, idempotency_key="init-1", expected_version=0)
    assert not first.replayed
    replay = led.initialize_budget(token, amount=7, idempotency_key="init-1", expected_version=0)
    assert replay.replayed is True
    assert replay.receipt.receipt_id == first.receipt.receipt_id
    assert replay.event.event_id == first.event.event_id
    assert len(led.get_events(token)) == 1
    assert led.get_scope_version(token) == 1

    with pytest.raises(ProtocolError) as exc_conflict:
        led.initialize_budget(token, amount=8, idempotency_key="init-1", expected_version=0)
    assert exc_conflict.value.code == ProtocolErrorCode.IDEMPOTENCY_KEY_CONFLICT

    with pytest.raises(ProtocolError) as exc_dup:
        led.initialize_budget(token, amount=8, idempotency_key="init-2", expected_version=1)
    assert exc_dup.value.code == ProtocolErrorCode.BUDGET_ALREADY_INITIALIZED
    assert led.get_budget(token) == BudgetState(initial=7, spent=0, reserved=0)
    assert len(led.get_events(token)) == 1
    led.assert_view_consistent()


def test_operation_begin_idempotency_replay_conflict_and_scope_isolation(tmp_path: Path) -> None:
    led, token = _open_ledger(tmp_path, budget=5)
    kwargs = dict(
        operation_id="op-idem",
        idempotency_key="op-idem-begin",
        tool_name="external_tool",
        input_hash=HASH_A,
        cost=2,
        expected_version=1,
        payload={"request": "payload"},
    )
    first = led.begin_operation(token, **kwargs)
    assert not first.replayed
    replay = led.begin_operation(token, **kwargs)
    assert replay.replayed is True
    assert replay.receipt.receipt_id == first.receipt.receipt_id
    assert replay.operation is not None and replay.operation.status == "dispatched"
    assert len(led.get_events(token)) == 2
    assert led.get_budget(token) == BudgetState(initial=5, spent=0, reserved=2)

    for variant in (
        {**kwargs, "cost": 3},
        {**kwargs, "tool_name": "other"},
        {**kwargs, "input_hash": HASH_B},
        {**kwargs, "payload": {"request": "different"}},
        {**kwargs, "operation_id": "op-other"},
    ):
        with pytest.raises(ProtocolError) as exc:
            led.begin_operation(token, **variant)
        assert exc.value.code == ProtocolErrorCode.IDEMPOTENCY_KEY_CONFLICT
        assert led.get_budget(token) == BudgetState(initial=5, spent=0, reserved=2)
        assert len(led.get_events(token)) == 2

    # Distinct key cannot reuse an existing operation_id.
    with pytest.raises(ProtocolError) as exc_exists:
        led.begin_operation(
            token,
            operation_id="op-idem",
            idempotency_key="op-idem-begin-second-key",
            tool_name="external_tool",
            input_hash=HASH_A,
            cost=1,
            expected_version=2,
        )
    assert exc_exists.value.code == ProtocolErrorCode.OPERATION_EXISTS
    assert led.get_budget(token) == BudgetState(initial=5, spent=0, reserved=2)
    led.assert_view_consistent()


def test_multiscope_interleaved_outbox_projection_matches_rebuilt_view(tmp_path: Path) -> None:
    led, tok1 = _open_ledger(tmp_path, budget=5)
    lease2 = led.acquire_lease("exp-2", "main", "ep-9", "worker-b", ttl_seconds=600.0)
    tok2 = lease2.to_token()
    led.initialize_budget(tok2, amount=4, idempotency_key="budget-init", expected_version=0)
    led.record_receipt(
        tok1,
        idempotency_key="m1",
        tool_name="t",
        input_hash=HASH_A,
        cost=1,
        expected_version=1,
        payload_bytes=b"scope-one-object",
    )
    led.begin_operation(
        tok2,
        operation_id="m-op-2",
        idempotency_key="m2-begin",
        tool_name="t",
        input_hash=HASH_B,
        cost=2,
        expected_version=1,
    )
    led.record_receipt(
        tok1,
        idempotency_key="m3",
        tool_name="t",
        input_hash=HASH_C,
        cost=1,
        expected_version=2,
    )
    led.resolve_operation(
        tok2,
        operation_id="m-op-2",
        status="applied",
        idempotency_key="m2-result",
        expected_version=2,
    )
    rebuilt = led.rebuild_state_view()
    projected = led.consume_outbox("multi")
    assert projected.state_canonical_json == rebuilt.canonical_json
    assert projected.state_digest == rebuilt.digest
    assert projected.consumed == len(led.fetch_outbox(0))
    led.assert_view_consistent()


def test_mixed_workload_state_view_and_budget_invariants(tmp_path: Path) -> None:
    import random

    rng = random.Random(20261216)
    led = Ledger(tmp_path / "store", clock=FakeClock())
    lease = led.acquire_lease("exp-mix", "main", "ep-0", "mixer", ttl_seconds=10_000.0)
    token = lease.to_token()
    led.initialize_budget(token, amount=20, idempotency_key="mix-init", expected_version=0)
    op_counter = 0
    receipt_count = 0

    for step in range(80):
        version = led.get_scope_version(token)
        budget = led.get_budget(token)
        assert budget is not None
        choice = rng.randrange(5)
        if choice == 0:
            cost = rng.randint(1, 3)
            if budget.available >= cost:
                key = f"mix-r-{step}"
                led.record_receipt(
                    token,
                    idempotency_key=key,
                    tool_name="mix_tool",
                    input_hash=HASH_A,
                    cost=cost,
                    expected_version=version,
                    payload={"step": step},
                )
                receipt_count += 1
                # Immediate replay is always idempotent.
                replay = led.record_receipt(
                    token,
                    idempotency_key=key,
                    tool_name="mix_tool",
                    input_hash=HASH_A,
                    cost=cost,
                    expected_version=version,
                    payload={"step": step},
                )
                assert replay.replayed is True
        elif choice == 1:
            op_counter += 1
            op_id = f"mix-op-{op_counter}"
            cost = rng.randint(1, 3)
            if budget.available >= cost:
                led.begin_operation(
                    token,
                    operation_id=op_id,
                    idempotency_key=f"{op_id}-begin",
                    tool_name="ext",
                    input_hash=HASH_B,
                    cost=cost,
                    expected_version=version,
                )
                # Simulate a crash before result for every third operation.
                if op_counter % 3 == 0:
                    report = led.recover()
                    assert op_id in report.operations_marked_unknown
                    resolved = led.verify_operation(
                        token,
                        operation_id=op_id,
                        executed=(op_counter % 2 == 0),
                        idempotency_key=f"{op_id}-verify",
                        expected_version=led.get_scope_version(token),
                        executor_evidence={"step": step, "op_id": op_id},
                    )
                    assert resolved.operation is not None
                else:
                    status = "applied" if rng.randrange(2) == 0 else "failed"
                    led.resolve_operation(
                        token,
                        operation_id=op_id,
                        status=status,
                        idempotency_key=f"{op_id}-result",
                        expected_version=version + 1,
                    )
        elif choice == 2:
            # Reserve/settle or release wrappers.
            op_counter += 1
            res_id = f"mix-res-{op_counter}"
            cost = rng.randint(1, 2)
            if budget.available >= cost:
                led.reserve_budget(
                    token,
                    reservation_id=res_id,
                    amount=cost,
                    idempotency_key=f"{res_id}-begin",
                    expected_version=version,
                )
                if rng.randrange(2) == 0:
                    led.settle_budget(
                        token,
                        reservation_id=res_id,
                        idempotency_key=f"{res_id}-settle",
                        expected_version=version + 1,
                    )
                else:
                    led.release_budget(
                        token,
                        reservation_id=res_id,
                        idempotency_key=f"{res_id}-release",
                        expected_version=version + 1,
                    )
        elif choice == 3:
            # Rejected overdraw must leave state untouched.
            if budget.available < 30:
                before = (
                    len(led.get_events(token)),
                    len(led.list_receipts(token)),
                    led.get_budget(token),
                    led.get_scope_version(token),
                )
                with pytest.raises(ProtocolError) as exc:
                    led.record_receipt(
                        token,
                        idempotency_key=f"mix-overdraw-{step}",
                        tool_name="mix_tool",
                        input_hash=HASH_C,
                        cost=30,
                        expected_version=version,
                    )
                assert exc.value.code == ProtocolErrorCode.BUDGET_EXCEEDED
                after = (
                    len(led.get_events(token)),
                    len(led.list_receipts(token)),
                    led.get_budget(token),
                    led.get_scope_version(token),
                )
                assert before == after
        else:
            _ = led.assert_view_consistent()

        b = led.get_budget(token)
        assert b is not None
        assert 0 <= b.spent <= b.initial
        assert 0 <= b.reserved <= b.initial - b.spent
        assert led.online_state_view().canonical_json == led.rebuild_state_view().canonical_json

    online = led.online_state_view()
    rebuilt = led.rebuild_state_view()
    assert online.canonical_json == rebuilt.canonical_json
    assert online.digest == rebuilt.digest
    projected = led.consume_outbox("mix-projector", batch_size=7)
    # Drain remaining batches.
    total = projected.consumed
    while projected.consumed > 0:
        projected = led.consume_outbox("mix-projector", batch_size=7)
        total += projected.consumed
    assert projected.state_digest == rebuilt.digest
    assert total == len(led.fetch_outbox(0))
    assert receipt_count >= 1


def _object_tree_snapshot(led: Ledger) -> dict[str, bytes]:
    root = led.objects.root
    if not root.exists():
        return {}
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_rejected_writes_do_not_archive_objects(tmp_path: Path) -> None:
    clock = FakeClock()
    led = Ledger(tmp_path / "store", clock=clock)
    try:
        t1 = led.acquire_lease("exp-rej", "main", "ep-1", "owner-1", ttl_seconds=60.0).to_token()
        led.initialize_budget(t1, amount=10, idempotency_key="init-rej", expected_version=0)
        t2 = led.takeover_lease("exp-rej", "main", "ep-1", "owner-2", ttl_seconds=60.0).to_token()

        rejected_calls = (
            (
                ProtocolErrorCode.EPOCH_STALE,
                lambda: led.record_receipt(
                    t1,
                    idempotency_key="stale-receipt-object",
                    tool_name="t",
                    input_hash=HASH_A,
                    cost=1,
                    expected_version=1,
                    payload_bytes=b"STALE_RECEIPT_OBJECT",
                ),
            ),
            (
                ProtocolErrorCode.EPOCH_STALE,
                lambda: led.begin_operation(
                    t1,
                    operation_id="op-stale-object",
                    idempotency_key="stale-operation-object",
                    tool_name="t",
                    input_hash=HASH_A,
                    cost=1,
                    expected_version=1,
                    payload_bytes=b"STALE_OPERATION_OBJECT",
                ),
            ),
            (
                ProtocolErrorCode.VERSION_CONFLICT,
                lambda: led.record_receipt(
                    t2,
                    idempotency_key="version-receipt-object",
                    tool_name="t",
                    input_hash=HASH_A,
                    cost=1,
                    expected_version=0,
                    payload_bytes=b"VERSION_RECEIPT_OBJECT",
                ),
            ),
            (
                ProtocolErrorCode.VERSION_CONFLICT,
                lambda: led.begin_operation(
                    t2,
                    operation_id="op-version-object",
                    idempotency_key="version-operation-object",
                    tool_name="t",
                    input_hash=HASH_A,
                    cost=1,
                    expected_version=0,
                    payload_bytes=b"VERSION_OPERATION_OBJECT",
                ),
            ),
            (
                ProtocolErrorCode.BUDGET_EXCEEDED,
                lambda: led.record_receipt(
                    t2,
                    idempotency_key="overbudget-receipt-object",
                    tool_name="t",
                    input_hash=HASH_A,
                    cost=99,
                    expected_version=1,
                    payload_bytes=b"OVERBUDGET_RECEIPT_OBJECT",
                ),
            ),
            (
                ProtocolErrorCode.BUDGET_EXCEEDED,
                lambda: led.begin_operation(
                    t2,
                    operation_id="op-overbudget-object",
                    idempotency_key="overbudget-operation-object",
                    tool_name="t",
                    input_hash=HASH_A,
                    cost=99,
                    expected_version=1,
                    payload_bytes=b"OVERBUDGET_OPERATION_OBJECT",
                ),
            ),
            (
                ProtocolErrorCode.INVALID_VALUE,
                lambda: led.record_receipt(
                    t2,
                    idempotency_key="invalid-cost-object",
                    tool_name="t",
                    input_hash=HASH_A,
                    cost=-1,
                    expected_version=1,
                    payload_bytes=b"INVALID_COST_OBJECT",
                ),
            ),
        )
        for expected_code, call in rejected_calls:
            with pytest.raises(ProtocolError) as exc:
                call()
            assert exc.value.code == expected_code

        # Expired lease (separate scope) with both write entry points.
        t_exp = led.acquire_lease("exp-expired", "main", "ep-1", "owner-exp", ttl_seconds=5.0).to_token()
        led.initialize_budget(t_exp, amount=2, idempotency_key="init-expired", expected_version=0)
        clock.advance(10.0)
        expired_calls = (
            lambda: led.record_receipt(
                t_exp,
                idempotency_key="expired-receipt-object",
                tool_name="t",
                input_hash=HASH_A,
                cost=1,
                expected_version=1,
                payload_bytes=b"EXPIRED_RECEIPT_OBJECT",
            ),
            lambda: led.begin_operation(
                t_exp,
                operation_id="op-expired-object",
                idempotency_key="expired-operation-object",
                tool_name="t",
                input_hash=HASH_A,
                cost=1,
                expected_version=1,
                payload_bytes=b"EXPIRED_OPERATION_OBJECT",
            ),
        )
        for call in expired_calls:
            with pytest.raises(ProtocolError) as exc_expired:
                call()
            assert exc_expired.value.code == ProtocolErrorCode.LEASE_EXPIRED

        assert not led.objects.root.exists()
        report = led.recover()
        assert report.orphan_objects == ()
        assert report.missing_objects == ()
        assert report.corrupted_objects == ()
        led.assert_view_consistent()
    finally:
        led.close()


def test_idempotent_replay_and_conflict_do_not_archive_objects(tmp_path: Path) -> None:
    clock = FakeClock()
    led = Ledger(tmp_path / "store", clock=clock)
    try:
        token = led.acquire_lease("exp-idem-obj", "main", "ep-1", "owner-1", ttl_seconds=60.0).to_token()
        led.initialize_budget(token, amount=10, idempotency_key="init-idem-obj", expected_version=0)

        receipt_payload = b"COMMITTED_RECEIPT_OBJECT"
        receipt_params = dict(
            idempotency_key="receipt-object-key",
            tool_name="t",
            input_hash=HASH_A,
            cost=1,
            expected_version=1,
            payload={"kind": "receipt-object"},
            payload_bytes=receipt_payload,
        )
        first = led.record_receipt(token, **receipt_params)
        assert not first.replayed
        receipt_digest = hashlib.sha256(receipt_payload).hexdigest()
        assert first.event.payload_ref == f"objects/{receipt_digest[:2]}/{receipt_digest[2:]}"
        snapshot_after_receipt = _object_tree_snapshot(led)
        assert sorted(snapshot_after_receipt.values()) == [receipt_payload]

        # Exact replay reuses the existing object and writes nothing new.
        replay = led.record_receipt(token, **receipt_params)
        assert replay.replayed is True
        assert replay.receipt.receipt_id == first.receipt.receipt_id
        assert _object_tree_snapshot(led) == snapshot_after_receipt

        # Same idempotency key with a different payload object is rejected before archiving.
        with pytest.raises(ProtocolError) as exc_conflict:
            led.record_receipt(token, **{**receipt_params, "payload_bytes": b"CONFLICT_RECEIPT_OBJECT"})
        assert exc_conflict.value.code == ProtocolErrorCode.IDEMPOTENCY_KEY_CONFLICT
        assert _object_tree_snapshot(led) == snapshot_after_receipt

        op_payload = b"COMMITTED_OPERATION_OBJECT"
        op_params = dict(
            operation_id="op-object-key",
            idempotency_key="operation-object-key",
            tool_name="t",
            input_hash=HASH_B,
            cost=1,
            expected_version=2,
            payload={"kind": "operation-object"},
            payload_bytes=op_payload,
        )
        first_op = led.begin_operation(token, **op_params)
        assert not first_op.replayed
        assert first_op.operation is not None
        op_digest = hashlib.sha256(op_payload).hexdigest()
        assert first_op.event.payload_ref == f"objects/{op_digest[:2]}/{op_digest[2:]}"
        snapshot_after_op = _object_tree_snapshot(led)
        assert sorted(snapshot_after_op.values()) == sorted([receipt_payload, op_payload])

        replay_op = led.begin_operation(token, **op_params)
        assert replay_op.replayed is True
        assert replay_op.receipt.receipt_id == first_op.receipt.receipt_id
        assert _object_tree_snapshot(led) == snapshot_after_op

        with pytest.raises(ProtocolError) as exc_op_conflict:
            led.begin_operation(token, **{**op_params, "payload_bytes": b"CONFLICT_OPERATION_OBJECT"})
        assert exc_op_conflict.value.code == ProtocolErrorCode.IDEMPOTENCY_KEY_CONFLICT
        assert _object_tree_snapshot(led) == snapshot_after_op

        report = led.recover()
        assert report.orphan_objects == ()
        assert report.missing_objects == ()
        assert report.corrupted_objects == ()
        led.assert_view_consistent()
    finally:
        led.close()


def test_non_finite_lease_ttl_rejected_without_state_change(tmp_path: Path) -> None:
    clock = FakeClock()
    led = Ledger(tmp_path / "store", clock=clock)
    try:
        bad_ttls = (float("nan"), float("inf"), float("-inf"))
        for index, bad_ttl in enumerate(bad_ttls):
            with pytest.raises(ProtocolError) as exc_acquire:
                led.acquire_lease("exp-bad-ttl", "main", f"ep-{index}", "owner-bad", ttl_seconds=bad_ttl)
            assert exc_acquire.value.code == ProtocolErrorCode.NON_FINITE_NUMBER

        # Failed acquires created no lease row: a valid acquire starts at epoch 1.
        valid_lease = led.acquire_lease(
            "exp-bad-ttl", "main", "ep-0", "owner-valid", ttl_seconds=50.0
        )
        token = valid_lease.to_token()
        assert valid_lease.epoch == 1
        assert valid_lease.expires_at == pytest.approx(clock.now + 50.0)
        led.initialize_budget(token, amount=2, idempotency_key="init-ttl", expected_version=0)

        for bad_ttl in bad_ttls:
            with pytest.raises(ProtocolError) as exc_renew:
                led.renew_lease(token, ttl_seconds=bad_ttl)
            assert exc_renew.value.code == ProtocolErrorCode.NON_FINITE_NUMBER

        # Rejected renewals left the original expiry untouched.
        clock.advance(45.0)
        ok = led.record_receipt(
            token,
            idempotency_key="ttl-still-active",
            tool_name="t",
            input_hash=HASH_A,
            cost=1,
            expected_version=1,
        )
        assert not ok.replayed
        clock.advance(6.0)
        with pytest.raises(ProtocolError) as exc_expired:
            led.record_receipt(
                token,
                idempotency_key="ttl-now-expired",
                tool_name="t",
                input_hash=HASH_B,
                cost=1,
                expected_version=2,
            )
        assert exc_expired.value.code == ProtocolErrorCode.LEASE_EXPIRED

        for invalid_ttl in (0.0, -1.0, True, "30"):
            with pytest.raises(ProtocolError) as exc_invalid:
                led.acquire_lease("exp-bad-ttl", "main", "ep-valid", "o", ttl_seconds=invalid_ttl)  # type: ignore[arg-type]
            assert exc_invalid.value.code == ProtocolErrorCode.INVALID_VALUE
        led.assert_view_consistent()
    finally:
        led.close()


def test_release_lease_requires_matching_owner_and_keeps_lease_active(tmp_path: Path) -> None:
    clock = FakeClock()
    led = Ledger(tmp_path / "store", clock=clock)
    try:
        lease = led.acquire_lease("exp-release", "main", "ep-1", "real-owner", ttl_seconds=60.0)
        token = lease.to_token()
        ledger = led.initialize_budget(token, amount=2, idempotency_key="init-release", expected_version=0)
        assert not ledger.replayed

        forged = LeaseToken(
            experiment_id=lease.experiment_id,
            branch_id=lease.branch_id,
            episode_id=lease.episode_id,
            owner="wrong-owner",
            token=lease.token,
            epoch=lease.epoch,
        )
        with pytest.raises(ProtocolError) as exc_forged:
            led.release_lease(forged)
        assert exc_forged.value.code == ProtocolErrorCode.LEASE_NOT_HELD

        # Original lease is still active: renewal and writes succeed.
        renewed = led.renew_lease(token, ttl_seconds=30.0)
        assert renewed.owner == "real-owner"
        assert renewed.epoch == lease.epoch
        committed = led.record_receipt(
            token,
            idempotency_key="release-active-write",
            tool_name="t",
            input_hash=HASH_A,
            cost=1,
            expected_version=1,
        )
        assert not committed.replayed

        # The true holder can still release the lease.
        led.release_lease(token)
        with pytest.raises(ProtocolError) as exc_released:
            led.record_receipt(
                token,
                idempotency_key="release-after-write",
                tool_name="t",
                input_hash=HASH_B,
                cost=1,
                expected_version=2,
            )
        assert exc_released.value.code == ProtocolErrorCode.LEASE_NOT_HELD
        with pytest.raises(ProtocolError) as exc_release_again:
            led.release_lease(token)
        assert exc_release_again.value.code == ProtocolErrorCode.LEASE_NOT_HELD
        led.assert_view_consistent()
    finally:
        led.close()
