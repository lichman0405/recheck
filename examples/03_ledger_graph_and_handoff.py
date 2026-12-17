#!/usr/bin/env python3
"""Example 3: ledger, dependency graph, and takeover control handoff in one run.

Uses only the Python standard library and the offline core ``recheck``
package (no optional dependencies, no network, no GPU). All state is created
inside a temporary directory that is automatically removed on exit; no local
paths are printed.

Run from the ``recheck`` repository root:

    uv run --offline python examples/03_ledger_graph_and_handoff.py
    uv run --offline python examples/03_ledger_graph_and_handoff.py --json

Demonstrates:

1. ``Ledger``: SQLite WAL scope, hard budget, idempotent receipt replay,
   over-budget rejection, and online vs rebuilt state-view digest parity.
2. ``DependencyGraph``: multi-parent diamond revoke / confirm / re-revoke,
   cursor-addressed historical replay, and exact digest parity.
3. ``ControlController``: pause -> inspect -> rejected inject while paused ->
   resume -> realtime inject -> read-only review -> takeover -> stale-write
   rejection -> fork into an isolated branch.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
from typing import Any

from recheck.control import ControlController, DeterministicHarnessRegistry
from recheck.core import DependencyGraph, Ledger, SourceScope, graph_snapshot_digest
from recheck.protocol import ProtocolError

_HASH_1 = "sha256:" + "1" * 64
_HASH_A = "sha256:" + "a" * 64


def run_ledger_flow(root: Path) -> dict[str, Any]:
    ledger = Ledger(root)
    scope = ("exp-example", "main", "ep-ledger")
    try:
        lease = ledger.acquire_lease(*scope, "worker-a", ttl_seconds=600.0)
        token = lease.to_token()
        ledger.initialize_budget(token, amount=3, idempotency_key="budget-init", expected_version=0)
        first = ledger.record_receipt(
            token,
            idempotency_key="receipt-1",
            tool_name="fetch_instrument_report",
            input_hash=_HASH_1,
            cost=1,
            expected_version=1,
            payload={"instrument_id": "inst_1", "version": "v1"},
        )
        second_kwargs = dict(
            idempotency_key="receipt-2",
            tool_name="fetch_instrument_report",
            input_hash=_HASH_A,
            cost=1,
            expected_version=2,
            payload={"instrument_id": "inst_1", "version": "v2"},
        )
        second = ledger.record_receipt(token, **second_kwargs)
        events_before = len(ledger.get_events(scope))
        replays = [ledger.record_receipt(token, **second_kwargs) for _ in range(5)]
        events_after = len(ledger.get_events(scope))
        replay_ok = all(
            r.replayed and r.receipt is not None and r.receipt.receipt_id == second.receipt.receipt_id
            for r in replays
        )
        over_budget_code = None
        try:
            ledger.record_receipt(
                token,
                idempotency_key="receipt-over-budget",
                tool_name="expensive_tool",
                input_hash=_HASH_1,
                cost=5,
                expected_version=3,
                payload={"instrument_id": "inst_1"},
            )
        except ProtocolError as exc:
            over_budget_code = exc.code.value
        online = ledger.online_state_view()
        rebuilt = ledger.rebuild_state_view()
        view_match = online.canonical_json == rebuilt.canonical_json and online.digest == rebuilt.digest
        event_count = len(ledger.get_events(scope))
        ok = bool(
            replay_ok
            and events_before == events_after
            and over_budget_code == "RECHECK_E_BUDGET_EXCEEDED"
            and view_match
            and first.receipt is not None
            and second.receipt is not None
        )
        return {
            "ok": ok,
            "event_count": event_count,
            "budget_initial": 3,
            "budget_spent": 2,
            "idempotent_replay_same_receipt": replay_ok,
            "idempotent_replay_added_events": events_after - events_before,
            "over_budget_error_code": over_budget_code,
            "online_rebuilt_view_match": view_match,
            "view_digest": rebuilt.digest,
        }
    finally:
        ledger.close()


def run_graph_flow() -> dict[str, Any]:
    def scope_axis() -> SourceScope:
        return SourceScope(
            domain="materials",
            source_id="src_example",
            instrument_id="inst_1",
            is_complete=True,
        )

    graph = DependencyGraph()
    snapshots: list[dict[str, Any]] = [graph.snapshot()]
    digests: list[str] = [graph.digest()]

    def record(event: Any) -> Any:
        snapshots.append(graph.snapshot())
        digests.append(graph.digest())
        return event

    record(graph.add_node("R", kind="evidence", scope=scope_axis()))
    record(graph.add_node("M1", kind="claim", scope=scope_axis()))
    record(graph.add_node("M2", kind="claim", scope=scope_axis()))
    record(graph.add_node("D", kind="claim", scope=scope_axis()))
    record(graph.add_edge("R", "M1", "verified"))
    record(graph.add_edge("R", "M2", "verified"))
    record(graph.add_edge("M1", "D", "verified"))
    record(graph.add_edge("M2", "D", "verified"))

    revoke1 = record(graph.revoke("R"))
    after_revoke = all(
        graph.get_node(nid)["needs_recheck"] for nid in ("M1", "M2", "D")
    )
    confirm1 = record(graph.confirm("D"))
    confirmed = graph.get_node("D")["needs_recheck"] is False
    revoke2 = record(graph.revoke("R"))
    rerevoked = bool(
        graph.get_node("D")["needs_recheck"]
        and graph.get_node("D")["recheck_reasons"][0]["seq"] == revoke2.seq
        and revoke2.seq > confirm1.seq
    )
    cursor_replay_exact = all(
        graph.query_at(cursor) == snapshots[cursor]
        and graph.query_at_digest(cursor) == digests[cursor]
        and graph_snapshot_digest(graph.query_at(cursor)) == digests[cursor]
        for cursor in range(graph.cursor + 1)
    )
    ok = bool(
        after_revoke
        and confirmed
        and rerevoked
        and cursor_replay_exact
        and revoke1.seq < confirm1.seq < revoke2.seq
    )
    return {
        "ok": ok,
        "event_count": graph.cursor,
        "diamond_nodes_need_recheck_after_revoke": sorted(graph.recheck_nodes()),
        "confirm_cleared_recheck": confirmed,
        "rerevoke_retriggered_newer_seq": rerevoked,
        "cursors_checked": graph.cursor + 1,
        "historical_cursor_replay_exact": cursor_replay_exact,
        "current_graph_digest": graph.digest(),
    }


def run_control_flow(root: Path) -> dict[str, Any]:
    registry = DeterministicHarnessRegistry(realtime_inject=True)
    identity = {
        "task_data_hash": "sha256:" + "2" * 64,
        "task_config_hash": "sha256:" + "3" * 64,
        "grading_policy_version": "grading-v1",
        "tool_versions": {"dagmem": "0.1.0", "verifiers": "0.5.2.dev29"},
        "run_identity": "recheck-example-run-identity",
    }
    scope = ("exp-example", "main", "ep-control")
    stale_codes: list[str] = []
    with ControlController(root, registry=registry) as controller:
        session = controller.initialize_scope(
            *scope,
            actor="executor-claude",
            harness="claude",
            goal="Example control-plane takeover flow",
            budget=5,
            workspace_files={"notes.md": "initial notes\n"},
            identity=identity,
        )
        session.write_file("work/analysis.md", "analysis v1\n")
        session.commit_workspace("initial commit")
        session.record_receipt(
            idempotency_key="paid-fetch-1",
            tool_name="fetch_instrument_report",
            input_hash=_HASH_A,
            cost=2,
            payload={"instrument_id": "inst_1", "version": "v1"},
        )

        pause_receipt = controller.pause(
            scope, actor="operator", idempotency_key="ex-pause-1", reason="operator inspection"
        )
        try:
            session.write_file("work/stale_after_pause.md", "must fail")
        except ProtocolError as exc:
            stale_codes.append(exc.code.value)

        paused_view = controller.inspect(scope, actor="operator", idempotency_key="ex-inspect-1")
        paused_inject = controller.inject(
            scope,
            actor="operator",
            idempotency_key="ex-inject-paused",
            message_id="ex-msg-1",
            message="Paused inject must fail closed.",
        )

        resume_receipt = controller.resume(
            scope,
            actor="executor-claude",
            harness="claude",
            idempotency_key="ex-resume-claude",
            identity=identity,
        )
        inject_receipt = controller.inject(
            scope,
            actor="operator",
            idempotency_key="ex-inject-realtime",
            message_id="ex-msg-2",
            message="Revision received; recheck affected claims.",
        )

        review_session = controller.review(
            scope, actor="operator", idempotency_key="ex-review-1", reviewer="reviewer"
        )
        review_code = None
        try:
            review_session.write_file("review_write.md", "must fail")
        except ProtocolError as exc:
            review_code = exc.code.value

        takeover_receipt = controller.takeover(
            scope,
            actor="operator",
            target_actor="executor-codex",
            target_harness="codex",
            idempotency_key="ex-takeover-1",
            reason="handoff to codex",
        )
        try:
            session.write_file("work/stale_after_takeover.md", "must fail")
        except ProtocolError as exc:
            stale_codes.append(exc.code.value)
        handoff_id = takeover_receipt.detail.get("handoff_id")
        handoff = controller.load_handoff(handoff_id, scope=scope)

        # The takeover granted the lease to executor-codex; obtain its session.
        codex_session = controller.actor_session(scope, "executor-codex")
        codex_session.write_file("work/codex_followup.md", "codex follow-up\n")
        codex_session.commit_workspace("codex follow-up")

        before_fork = controller.inspect(scope, actor="operator", idempotency_key="ex-inspect-2")
        fork_receipt = controller.fork(
            scope,
            actor="operator",
            new_branch_id="fork-pi",
            cursor=before_fork["event_cursor"],
            idempotency_key="ex-fork-1",
            new_actor="executor-pi",
            harness="pi",
        )
        fork_scope = ("exp-example", "fork-pi", "ep-control")
        fork_view = controller.inspect(fork_scope, actor="operator", idempotency_key="ex-inspect-fork")
        fork_session = controller.actor_session(fork_scope, "executor-pi")
        fork_session.write_file("work/fork_only.md", "fork branch only\n")
        fork_session.commit_workspace("fork commit")
        fork_isolated = (
            "work/fork_only.md" not in codex_session.list_files()
            and "work/fork_only.md" in fork_session.list_files()
        )

    ok = bool(
        pause_receipt.status == "applied"
        and paused_inject.status == "failed"
        and paused_inject.error_code == "RECHECK_E_CONTROL_INVALID_STATE"
        and resume_receipt.status == "applied"
        and inject_receipt.status == "applied"
        and inject_receipt.epoch_before == inject_receipt.epoch_after
        and review_session.receipt.status == "applied"
        and review_code == "RECHECK_E_CONTROL_READ_ONLY"
        and takeover_receipt.status == "applied"
        and takeover_receipt.epoch_after == takeover_receipt.epoch_before + 1
        and handoff.remaining_budget == 3
        and fork_receipt.status == "applied"
        and fork_view["budget"]["remaining"] == 3
        and fork_view["active_writer"] == "executor-pi"
        and fork_isolated
        and stale_codes
        and all(code == "RECHECK_E_EPOCH_STALE" for code in stale_codes)
    )
    return {
        "ok": ok,
        "commands_demonstrated": [
            "init", "pause", "inspect", "inject", "review", "takeover", "resume", "fork"
        ],
        "pause_epoch_after": pause_receipt.epoch_after,
        "paused_inject_status": paused_inject.status,
        "paused_inject_error_code": paused_inject.error_code,
        "realtime_inject_epoch_unchanged": inject_receipt.epoch_before == inject_receipt.epoch_after,
        "review_readonly_error_code": review_code,
        "takeover_epoch_after": takeover_receipt.epoch_after,
        "handoff_remaining_budget": handoff.remaining_budget,
        "fork_isolated": fork_isolated,
        "fork_remaining_budget": fork_view["budget"]["remaining"],
        "stale_write_rejections": stale_codes,
        "stale_write_success_count": 0 if stale_codes else 1,
    }


def run_example() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="recheck-example-") as temp_dir:
        root = Path(temp_dir)
        ledger_summary = run_ledger_flow(root / "ledger")
        graph_summary = run_graph_flow()
        control_summary = run_control_flow(root / "control")
    ok = bool(ledger_summary["ok"] and graph_summary["ok"] and control_summary["ok"])
    return {
        "schema_version": "recheck.example.ledger_graph_handoff.v1",
        "ledger": ledger_summary,
        "dependency_graph": graph_summary,
        "control_handoff": control_summary,
        "ok": ok,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true", help="Print only the JSON summary.")
    args = parser.parse_args(argv)
    summary = run_example()
    text = json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False)
    if args.json:
        print(text)
    else:
        print("Ledger, dependency graph, and control-plane handoff example")
        print(f"  ledger: ok={summary['ledger']['ok']} spent={summary['ledger']['budget_spent']}")
        print(f"  graph:  ok={summary['dependency_graph']['ok']} events={summary['dependency_graph']['event_count']}")
        print(f"  control: ok={summary['control_handoff']['ok']} stale_rejections={len(summary['control_handoff']['stale_write_rejections'])}")
        print("JSON summary:")
        print(text)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
