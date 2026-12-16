"""Real multi-process concurrency tests: 100 clients racing 3-point budget and 100 identical replays."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from recheck.core import BudgetState, Ledger

WORKER = Path(__file__).resolve().parent / "helpers" / "ledger_worker.py"
HASH_A = "sha256:" + "a" * 64


def _setup_ledger(root: Path, *, budget: int, lease_ttl: float = 600.0):
    led = Ledger(root)
    lease = led.acquire_lease("exp-race", "main", "ep-1", "race-owner", ttl_seconds=lease_ttl)
    token = lease.to_token()
    led.initialize_budget(token, amount=budget, idempotency_key="budget-init", expected_version=0)
    return led, token


def _run_gated_workers(tmp_path: Path, specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    gate_dir = tmp_path / "gate"
    ready_dir = gate_dir / "ready"
    ready_dir.mkdir(parents=True, exist_ok=True)
    spec_dir = tmp_path / "specs"
    spec_dir.mkdir(parents=True, exist_ok=True)
    procs: list[tuple[int, subprocess.Popen[str]]] = []
    try:
        for idx, spec in enumerate(specs):
            payload = dict(spec)
            payload["gate_dir"] = str(gate_dir)
            spec_path = spec_dir / f"spec_{idx:03d}.json"
            spec_path.write_text(json.dumps(payload), encoding="utf-8")
            proc = subprocess.Popen(
                [sys.executable, str(WORKER), str(spec_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            procs.append((idx, proc))

        deadline = time.time() + 120.0
        while True:
            if len(list(ready_dir.iterdir())) >= len(specs):
                break
            if time.time() > deadline:
                raise AssertionError(
                    f"Workers did not become ready: {len(list(ready_dir.iterdir()))}/{len(specs)}"
                )
            # Fail fast if a worker exited early.
            for idx, proc in procs:
                if proc.poll() is not None:
                    out, err = proc.communicate()
                    raise AssertionError(
                        f"Worker {idx} exited early rc={proc.returncode} stdout={out!r} stderr={err!r}"
                    )
            time.sleep(0.02)
        (gate_dir / "go").write_text("go\n", encoding="utf-8")

        results: list[dict[str, Any]] = []
        for idx, proc in procs:
            out, err = proc.communicate(timeout=180)
            if proc.returncode != 0:
                raise AssertionError(
                    f"Worker {idx} failed rc={proc.returncode} stdout={out!r} stderr={err!r}"
                )
            lines = [line for line in out.splitlines() if line.strip()]
            if len(lines) != 1:
                raise AssertionError(f"Worker {idx} produced unexpected stdout={out!r} stderr={err!r}")
            results.append(json.loads(lines[0]))
        return results
    finally:
        for _idx, proc in procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)


def test_100_concurrent_processes_race_for_3_point_budget(tmp_path: Path) -> None:
    root = tmp_path / "store"
    led, token = _setup_ledger(root, budget=3)
    token_dict = token.to_dict()
    led.close()

    specs = [
        {
            "mode": "budget_race",
            "root": str(root),
            "token": token_dict,
            "idempotency_key": f"race-key-{i:03d}",
            "cost": 1,
            "input_hash": HASH_A,
            "tool_name": "race_tool",
        }
        for i in range(100)
    ]
    results = _run_gated_workers(tmp_path, specs)

    applied = [r for r in results if r["status"] == "applied"]
    rejected = [r for r in results if r["status"] == "budget_exceeded"]
    errors = [r for r in results if r["status"] == "error"]
    assert errors == []
    assert len(applied) == 3
    assert len(rejected) == 97
    assert all(r["replayed"] is False for r in applied)
    assert len({r["receipt_id"] for r in applied}) == 3

    ledger = Ledger(root)
    try:
        assert ledger.get_budget(token) == BudgetState(initial=3, spent=3, reserved=0)
        assert ledger.get_budget(token).available == 0
        receipts = ledger.list_receipts(token)
        race_receipts = [r for r in receipts if r.idempotency_key.startswith("race-key-")]
        assert len(race_receipts) == 3
        assert all(r.status == "applied" and r.cost == 1 for r in race_receipts)
        # 1 budget-init event + 3 applied receipt events; no event for rejected requests.
        assert len(ledger.get_events(token)) == 4
        assert len(ledger.fetch_outbox(0)) == 4
        assert ledger.get_scope_version(token) == 4
        online = ledger.online_state_view()
        rebuilt = ledger.rebuild_state_view()
        assert online.canonical_json == rebuilt.canonical_json
        assert online.digest == rebuilt.digest
    finally:
        ledger.close()


def test_100_concurrent_processes_replay_same_idempotency_key(tmp_path: Path) -> None:
    root = tmp_path / "store"
    led, token = _setup_ledger(root, budget=10)
    token_dict = token.to_dict()
    expected_version = led.get_scope_version(token)
    assert expected_version == 1
    led.close()

    specs = [
        {
            "mode": "idempotent_replay",
            "root": str(root),
            "token": token_dict,
            "idempotency_key": "shared-replay-key",
            "expected_version": expected_version,
            "cost": 2,
            "input_hash": HASH_A,
            "tool_name": "replay_tool",
            "payload": {"instrument": "inst-1", "version": 2},
        }
        for _ in range(100)
    ]
    results = _run_gated_workers(tmp_path, specs)
    assert len(results) == 100
    assert all(r["status"] == "ok" for r in results)
    assert sum(1 for r in results if r["replayed"] is False) == 1
    assert sum(1 for r in results if r["replayed"] is True) == 99
    assert len({r["receipt_id"] for r in results}) == 1
    assert len({r["event_id"] for r in results}) == 1

    ledger = Ledger(root)
    try:
        assert ledger.get_budget(token) == BudgetState(initial=10, spent=2, reserved=0)
        assert len([r for r in ledger.list_receipts(token) if r.idempotency_key == "shared-replay-key"]) == 1
        assert len(ledger.list_receipts(token)) == 2  # init receipt + single request receipt
        assert len(ledger.get_events(token)) == 2
        assert len(ledger.fetch_outbox(0)) == 2
        assert ledger.get_scope_version(token) == 2
        online = ledger.online_state_view()
        rebuilt = ledger.rebuild_state_view()
        assert online.canonical_json == rebuilt.canonical_json
        assert online.digest == rebuilt.digest
    finally:
        ledger.close()
