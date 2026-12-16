"""Subprocess worker for real multi-process concurrency and os._exit crash tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any

from recheck.core import ExternalOutcome, LeaseToken, Ledger
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode


def _token(spec: dict[str, Any]) -> LeaseToken:
    return LeaseToken.from_dict(spec["token"])


def _hook(expected_point: str):
    def hook(point: str) -> None:
        if point == expected_point:
            os._exit(137)

    return hook


def _wait_gate(spec: dict[str, Any]) -> None:
    gate_dir = spec.get("gate_dir")
    if not gate_dir:
        return
    gate_path = Path(gate_dir)
    ready_file = gate_path / "ready" / str(os.getpid())
    ready_file.write_text("ready\n", encoding="utf-8")
    go_file = gate_path / "go"
    deadline = time.time() + 120.0
    while not go_file.exists():
        if time.time() > deadline:
            raise SystemExit("gate timeout")
        time.sleep(0.001)


def main(argv: list[str]) -> int:
    spec = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    mode = spec["mode"]
    ledger = Ledger(Path(spec["root"]))
    token = _token(spec)
    input_hash = spec.get("input_hash") or ("sha256:" + "a" * 64)

    if mode == "budget_race":
        _wait_gate(spec)
        while True:
            try:
                version = ledger.get_scope_version(token)
                result = ledger.record_receipt(
                    token,
                    idempotency_key=spec["idempotency_key"],
                    tool_name=spec.get("tool_name", "race_tool"),
                    input_hash=input_hash,
                    cost=spec["cost"],
                    expected_version=version,
                    payload=spec.get("payload"),
                )
                outcome = {
                    "status": "applied",
                    "replayed": result.replayed,
                    "receipt_id": result.receipt.receipt_id,
                    "event_id": result.event.event_id,
                    "version": result.event.seq,
                }
                print(json.dumps(outcome), flush=True)
                return 0
            except ProtocolError as exc:
                if exc.code == ProtocolErrorCode.VERSION_CONFLICT:
                    continue
                if exc.code == ProtocolErrorCode.BUDGET_EXCEEDED:
                    print(json.dumps({"status": "budget_exceeded", "error_code": exc.code.value}), flush=True)
                    return 0
                print(
                    json.dumps({"status": "error", "error_code": exc.code.value, "message": exc.message}),
                    flush=True,
                )
                return 1

    if mode == "idempotent_replay":
        _wait_gate(spec)
        try:
            result = ledger.record_receipt(
                token,
                idempotency_key=spec["idempotency_key"],
                tool_name=spec.get("tool_name", "replay_tool"),
                input_hash=input_hash,
                cost=spec["cost"],
                expected_version=spec["expected_version"],
                payload=spec.get("payload"),
            )
            print(
                json.dumps(
                    {
                        "status": "ok",
                        "replayed": result.replayed,
                        "receipt_id": result.receipt.receipt_id,
                        "event_id": result.event.event_id,
                    }
                ),
                flush=True,
            )
            return 0
        except ProtocolError as exc:
            print(json.dumps({"status": "error", "error_code": exc.code.value, "message": exc.message}), flush=True)
            return 1

    if mode == "crash_object_archive":
        ledger.record_receipt(
            token,
            idempotency_key=spec["idempotency_key"],
            tool_name=spec.get("tool_name", "object_tool"),
            input_hash=input_hash,
            cost=spec["cost"],
            expected_version=spec["expected_version"],
            payload=spec.get("payload"),
            payload_bytes=bytes.fromhex(spec["payload_bytes_hex"]),
            fault_hook=_hook("after_object_archive_before_commit"),
        )
        print(json.dumps({"status": "unexpected_no_crash"}), flush=True)
        return 0

    if mode == "crash_after_commit":
        expected_point = spec.get("expected_point", "after_commit_before_return")
        ledger.record_receipt(
            token,
            idempotency_key=spec["idempotency_key"],
            tool_name=spec.get("tool_name", "commit_tool"),
            input_hash=input_hash,
            cost=spec["cost"],
            expected_version=spec["expected_version"],
            payload=spec.get("payload"),
            payload_bytes=(
                bytes.fromhex(spec["payload_bytes_hex"]) if spec.get("payload_bytes_hex") is not None else None
            ),
            fault_hook=_hook(expected_point),
        )
        print(json.dumps({"status": "unexpected_no_crash"}), flush=True)
        return 0

    if mode == "crash_external":
        side_log = Path(spec["side_effect_log"])

        def execute() -> ExternalOutcome:
            with side_log.open("a", encoding="utf-8") as handle:
                handle.write(f"executed:{spec['operation_id']}\n")
                handle.flush()
                os.fsync(handle.fileno())
            return ExternalOutcome(
                status=spec.get("outcome_status", "applied"),
                output_hash=spec.get("output_hash"),
                output_ref=spec.get("output_ref"),
                error_code=spec.get("error_code"),
            )

        ledger.run_operation(
            token,
            operation_id=spec["operation_id"],
            idempotency_key=spec["idempotency_key"],
            result_idempotency_key=spec.get("result_idempotency_key"),
            tool_name=spec.get("tool_name", "external_tool"),
            input_hash=input_hash,
            cost=spec["cost"],
            expected_version=spec["expected_version"],
            execute=execute,
            payload=spec.get("payload"),
            fault_hook=_hook(spec.get("expected_point", "after_external_dispatch_before_response")),
        )
        print(json.dumps({"status": "unexpected_no_crash"}), flush=True)
        return 0

    if mode == "crash_outbox_consume":
        ledger.consume_outbox(
            spec["projector"],
            fault_hook=_hook("after_outbox_apply_before_commit"),
        )
        print(json.dumps({"status": "unexpected_no_crash"}), flush=True)
        return 0

    raise SystemExit(f"unknown mode: {mode}")


if __name__ == "__main__":
    sys.exit(main(sys.argv))
