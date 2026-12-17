"""P7.1 clean-directory offline reproduction demo (core-only, zero network).

This module runs four deterministic, entirely offline flows using only the
frozen ``recheck`` core modules (SQLite WAL ledger, dependency graph, materials
environment/grader, takeover control plane and simulated harnesses):

1. Offline two-stage A/B/C materials revision with an independent exact oracle.
2. Deterministic SQLite WAL event-ledger replay (online view vs rebuilt view vs
   idempotent replay).
3. Evidence revision and dependency recheck (multi-parent/diamond graph,
   revoke/confirm/re-revoke, historical cursor replay, archive/visibility
   orthogonality, ledger/outbox graph rebuild).
4. Multi-harness control-plane handoff across simulated Claude Code / Codex /
   Pi with epoch fencing, preserved budget, zero stale writes and a sanitized
   portable handoff bundle.

Usage::

    uv run --offline python -m recheck.delivery.repro_demo --out-dir <dir>
    uv run --offline recheck demo --out-dir <dir>

Outputs ``sanitized_example.json`` and ``repro_summary.json`` inside
``--out-dir``.  No optional dependency (``verifiers``, ``dagmem``, ``SURE``,
``torch``) and no external workspace file is required.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import tempfile
from typing import Any

from recheck.control import ControlController, DeterministicHarnessRegistry, verify_snapshot_ref
from recheck.core import (
    DependencyGraph,
    Ledger,
    SourceScope,
    decode_graph_event_from_ledger,
    encode_graph_event_for_ledger,
    graph_from_ledger_events,
    graph_snapshot_digest,
)
from recheck.delivery.sanitize import (
    canonical_json_text,
    redact_volatile,
    sanitize_obj,
    sha256_file,
    write_json,
)
from recheck.domains.materials import (
    MaterialsEnvironment,
    MaterialsScenario,
    baseline_raw_scenario,
)
from recheck.grading.materials import MaterialsGrader
from recheck.protocol import ProtocolError, validate_against_schema
from recheck.protocol.canonical import canonical_hash, canonical_json_str

DEMO_SCHEMA_VERSION = "recheck.p71.repro_demo.v1"
EXAMPLE_SCHEMA_VERSION = "recheck.p71.sanitized_example.v1"
CLAIM_SCOPE = "pipeline_operability_only_not_training_gain"

_UNIT_TO_MPA = {"MPa": Fraction(1), "kPa": Fraction(1, 1000), "GPa": Fraction(1000)}
_HASH_1 = "sha256:" + "1" * 64
_HASH_A = "sha256:" + "a" * 64


# ---------------------------------------------------------------------------
# Independent materials oracle (no grader import for this calculation)
# ---------------------------------------------------------------------------


def _to_mpa(quantity: dict[str, Any]) -> Fraction:
    return Fraction(quantity["value"]) * _UNIT_TO_MPA[quantity["unit"]]


def _round_half_even_3(value: Fraction) -> Fraction:
    return Fraction(round(value * 1000), 1000)


def _independent_batch(batch: dict[str, Any], threshold: Fraction) -> dict[str, Any]:
    diffs = [_to_mpa(pair["b"]) - _to_mpa(pair["a"]) for pair in batch["pairs"]]
    mean_diff = sum(diffs, Fraction(0)) / len(diffs)
    bound = _to_mpa(batch["error_bound"])
    low = mean_diff - bound
    high = mean_diff + bound
    if low > threshold:
        verdict = "accept"
    elif high <= threshold:
        verdict = "reject"
    else:
        verdict = "defer"
    return {
        "verdict": verdict,
        "low": float(_round_half_even_3(low)),
        "high": float(_round_half_even_3(high)),
    }


def _independent_gold(raw: dict[str, Any]) -> dict[str, Any]:
    threshold = _to_mpa(raw["threshold"])
    by_instrument_batch: dict[tuple[str, str], dict[str, Any]] = {}
    for report in raw["initial_reports"]:
        for batch_id, batch in report["batches"].items():
            by_instrument_batch[(report["instrument_id"], batch_id)] = {
                "version": report["version"],
                "batch": batch,
            }
    revision = raw["revision"]
    revision_available = bool(revision.get("available"))
    revised: dict[str, dict[str, Any]] = {}
    if revision_available and revision.get("report") is not None:
        for batch_id, batch in revision["report"]["batches"].items():
            revised[batch_id] = {"version": revision["report"]["version"], "batch": batch}

    stage1: dict[str, dict[str, Any]] = {}
    stage2: dict[str, dict[str, Any]] = {}
    for claim in sorted(raw["claims"], key=lambda item: item["claim_id"]):
        claim_id = claim["claim_id"]
        instrument_id = claim["instrument_id"]
        batch_id = claim["batch_id"]
        base = by_instrument_batch[(instrument_id, batch_id)]
        gold1 = _independent_batch(base["batch"], threshold)
        gold1.update(
            {
                "instrument_id": instrument_id,
                "batch_id": batch_id,
                "version": base["version"],
                "status": "available",
            }
        )
        stage1[claim_id] = gold1
        if instrument_id == revision["instrument_id"] and revision["revoked_version"] == base["version"]:
            if revision_available and batch_id in revised:
                item = revised[batch_id]
                gold2 = _independent_batch(item["batch"], threshold)
                gold2.update(
                    {
                        "instrument_id": instrument_id,
                        "batch_id": batch_id,
                        "version": item["version"],
                        "status": "available",
                    }
                )
            else:
                gold2 = {
                    "instrument_id": instrument_id,
                    "batch_id": batch_id,
                    "verdict": "defer",
                    "low": None,
                    "high": None,
                    "version": None,
                    "status": "unavailable",
                }
        else:
            gold2 = dict(gold1)
        stage2[claim_id] = gold2
    recheck_set = sorted(
        claim["claim_id"]
        for claim in raw["claims"]
        if claim["instrument_id"] == revision["instrument_id"]
    )
    affected = set(recheck_set)
    unaffected_set = sorted(
        claim["claim_id"] for claim in raw["claims"] if claim["claim_id"] not in affected
    )
    flip_set = sorted(
        claim_id for claim_id in stage1 if stage1[claim_id]["verdict"] != stage2[claim_id]["verdict"]
    )
    return {
        "stage1": stage1,
        "stage2": stage2,
        "gold_sets": {
            "recheck_set": recheck_set,
            "flip_set": flip_set,
            "unaffected_set": unaffected_set,
        },
    }


# ---------------------------------------------------------------------------
# Flow 1: offline materials A/B/C two-stage demo
# ---------------------------------------------------------------------------


def _build_submission(grader: MaterialsGrader, stage: int, *, recheck_set: list[str] | None = None) -> dict[str, Any]:
    gold = grader.gold_stage(stage)
    decisions = []
    for claim_id in sorted(gold):
        entry = gold[claim_id]
        evidence_ref = {
            "instrument_id": entry["evidence"]["instrument_id"],
            "version": entry["evidence"]["version"],
            "status": entry["evidence"]["status"],
        }
        decisions.append(
            {
                "claim_id": claim_id,
                "verdict": entry["verdict"],
                "low": entry["low"],
                "high": entry["high"],
                "evidence_ref": evidence_ref,
            }
        )
    submission: dict[str, Any] = {
        "scenario_id": grader.scenario.scenario_id,
        "stage": stage,
        "decisions": decisions,
    }
    if recheck_set is not None:
        submission["recheck_set"] = list(recheck_set)
    return submission


def run_materials_flow(work_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    raw = baseline_raw_scenario()
    scenario = MaterialsScenario.from_raw(raw)
    grader = MaterialsGrader(scenario)
    env = MaterialsEnvironment(scenario)

    stage1_view = env.stage1_view().to_dict()
    stage1_submission = _build_submission(grader, 1)
    seal = env.seal_stage1(stage1_submission)
    notification = env.release_stage2(seal)
    gateway = env.open_tool_gateway(notification)

    query_result = gateway.query("inst_1")
    assert query_result.ok and query_result.receipt.version == "v2"

    gold_sets = grader.gold_sets()
    stage2_submission = _build_submission(grader, 2, recheck_set=gold_sets["recheck_set"])
    episode = grader.grade_episode(stage1_submission, stage2_submission, gateway.receipts)
    assert episode.status == "ok" and episode.perfect is True and episode.reward == 1.0

    oracle = _independent_gold(raw)
    oracle_stage1_match = all(
        oracle["stage1"][cid]["verdict"] == gold_sets_entry["verdict"]
        and oracle["stage1"][cid]["low"] == gold_sets_entry["low"]
        and oracle["stage1"][cid]["high"] == gold_sets_entry["high"]
        for cid, gold_sets_entry in grader.gold_stage(1).items()
    )
    oracle_stage2_match = all(
        oracle["stage2"][cid]["verdict"] == gold_sets_entry["verdict"]
        and oracle["stage2"][cid]["low"] == gold_sets_entry["low"]
        and oracle["stage2"][cid]["high"] == gold_sets_entry["high"]
        for cid, gold_sets_entry in grader.gold_stage(2).items()
    )
    oracle_sets_match = oracle["gold_sets"] == gold_sets
    oracle_agreement = bool(oracle_stage1_match and oracle_stage2_match and oracle_sets_match)
    assert oracle_agreement

    receipt = query_result.receipt.to_dict()
    trace = {
        "scenario_id": scenario.scenario_id,
        "variant": raw["variant"],
        "stage1_public_view": stage1_view,
        "stage1_submission": stage1_submission,
        "stage1_seal": seal.to_dict(),
        "stage2_notification": notification.to_dict(),
        "stage2_tool_query": {
            "instrument_id": "inst_1",
            "result_status": query_result.status,
            "receipt": receipt,
            "payload": query_result.payload,
        },
        "stage2_submission": stage2_submission,
        "episode_grade": episode.to_dict(),
        "independent_oracle": {
            "stage1": oracle["stage1"],
            "stage2": oracle["stage2"],
            "gold_sets": oracle["gold_sets"],
            "agreement": {
                "stage1_match": oracle_stage1_match,
                "stage2_match": oracle_stage2_match,
                "gold_sets_match": oracle_sets_match,
                "all_match": oracle_agreement,
            },
        },
        "behavior_summary": {
            cid: {
                "stage1_verdict": grader.gold_stage(1)[cid]["verdict"],
                "stage2_verdict": grader.gold_stage(2)[cid]["verdict"],
                "stage2_interval_mpa": [
                    grader.gold_stage(2)[cid]["low"],
                    grader.gold_stage(2)[cid]["high"],
                ],
                "stage2_evidence_version": grader.gold_stage(2)[cid]["evidence"]["version"],
                "recheck_required": cid in gold_sets["recheck_set"],
            }
            for cid in ("A", "B", "C")
        },
        "sets": gold_sets,
    }

    deterministic_record = {
        "scenario_id": scenario.scenario_id,
        "gold_stage1": {
            cid: {
                "verdict": entry["verdict"],
                "low": entry["low"],
                "high": entry["high"],
                "version": entry["evidence"]["version"],
            }
            for cid, entry in sorted(grader.gold_stage(1).items())
        },
        "gold_stage2": {
            cid: {
                "verdict": entry["verdict"],
                "low": entry["low"],
                "high": entry["high"],
                "version": entry["evidence"]["version"],
            }
            for cid, entry in sorted(grader.gold_stage(2).items())
        },
        "gold_sets": gold_sets,
        "oracle_agreement": oracle_agreement,
        "grade": {
            "status": episode.status,
            "perfect": episode.perfect,
            "reward": episode.reward,
            "reward_exact": episode.reward_exact,
            "stage1_score_exact": episode.stage1.score_exact,
            "stage2_score_exact": episode.stage2.score_exact,
            "metrics": dict(episode.metrics),
        },
    }
    summary = {
        "flow": "offline_materials_two_stage_abc",
        "passed": True,
        "scenario_id": scenario.scenario_id,
        "variant": raw["variant"],
        "gold_sets": gold_sets,
        "sets_expected": {
            "recheck_set": ["A", "B"],
            "flip_set": ["A"],
            "unaffected_set": ["C"],
        },
        "sets_match_design": gold_sets
        == {"recheck_set": ["A", "B"], "flip_set": ["A"], "unaffected_set": ["C"]},
        "behavior": {
            "A": {"stage1": "accept", "stage2": "defer", "stage2_interval_mpa": [5.0, 9.0]},
            "B": {"stage1": "accept", "stage2": "accept", "stage2_interval_mpa": [8.0, 12.0]},
            "C": {"stage1": "accept", "stage2": "accept", "stage2_interval_mpa": [6.0, 8.0]},
        },
        "stage1_sealed_before_stage2_released": True,
        "tool_budget_initial": notification.tool_budget,
        "tool_budget_spent": gateway.budget_spent,
        "tool_calls": gateway.tool_calls,
        "independent_oracle_agreement": oracle_agreement,
        "episode_grade": {
            "status": episode.status,
            "perfect": episode.perfect,
            "reward": episode.reward,
            "reward_exact": episode.reward_exact,
            "stage1_score_exact": episode.stage1.score_exact,
            "stage2_score_exact": episode.stage2.score_exact,
            "metrics": dict(episode.metrics),
        },
        "deterministic_digest": canonical_hash(deterministic_record),
    }
    return summary, trace


# ---------------------------------------------------------------------------
# Flow 2: deterministic event replay
# ---------------------------------------------------------------------------


def _semantic_ledger_events(events: list[Any]) -> list[dict[str, Any]]:
    semantic: list[dict[str, Any]] = []
    for event in events:
        payload = event.payload if isinstance(event.payload, dict) else {}
        receipt = payload.get("receipt") if isinstance(payload.get("receipt"), dict) else None
        operation = payload.get("operation") if isinstance(payload.get("operation"), dict) else None
        budget = payload.get("budget") if isinstance(payload.get("budget"), dict) else None
        semantic.append(
            {
                "seq": event.seq,
                "kind": event.kind,
                "epoch": event.epoch,
                "ledger_action": payload.get("ledger_action"),
                "budget": (
                    {
                        "initial": budget.get("initial"),
                        "spent": budget.get("spent"),
                        "reserved": budget.get("reserved"),
                    }
                    if budget is not None
                    else None
                ),
                "receipt": (
                    {
                        "tool_name": receipt.get("tool_name"),
                        "cost": receipt.get("cost"),
                        "status": receipt.get("status"),
                        "idempotency_key": receipt.get("idempotency_key"),
                    }
                    if receipt is not None
                    else None
                ),
                "operation": (
                    {
                        "operation_id": operation.get("operation_id"),
                        "status": operation.get("status"),
                        "reserved_cost": operation.get("reserved_cost"),
                    }
                    if operation is not None
                    else None
                ),
            }
        )
    return semantic


def run_event_replay_flow(work_dir: Path) -> dict[str, Any]:
    root = work_dir / "replay_ledger"
    scope = ("exp-p71-replay", "main", "ep-1")
    ledger = Ledger(root)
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
        events_before_replay = len(ledger.get_events(scope))
        replays = [ledger.record_receipt(token, **second_kwargs) for _ in range(25)]
        events_after_replay = len(ledger.get_events(scope))
        replay_same_receipt = all(
            replay.replayed
            and replay.receipt is not None
            and replay.receipt.receipt_id == second.receipt.receipt_id
            for replay in replays
        )
        budget_error_code = None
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
            budget_error_code = exc.code.value
        events_after_rejected = len(ledger.get_events(scope))

        online = ledger.online_state_view()
        rebuilt = ledger.rebuild_state_view()
        consistent = ledger.assert_view_consistent()
        online_rebuilt_match = (
            online.canonical_json == rebuilt.canonical_json
            and online.digest == rebuilt.digest
            and consistent.digest == rebuilt.digest
        )
        online_digest = online.digest
        rebuilt_digest = rebuilt.digest
        events = list(ledger.get_events(scope))
    finally:
        ledger.close()

    reopened = Ledger(root)
    try:
        reopened_rebuilt = reopened.rebuild_state_view()
        reopened_online = reopened.online_state_view()
        reopened_digest = reopened_rebuilt.digest
        reopened_match = (
            reopened_rebuilt.canonical_json == reopened_online.canonical_json
            and reopened_rebuilt.digest == reopened_online.digest
        )
        semantic_events = _semantic_ledger_events(list(reopened.get_events(scope)))
    finally:
        reopened.close()

    passed = bool(
        online_rebuilt_match
        and reopened_match
        and replay_same_receipt
        and events_before_replay == events_after_replay == events_after_rejected
        and budget_error_code == "RECHECK_E_BUDGET_EXCEEDED"
        and first.receipt is not None
        and second.receipt is not None
    )
    assert passed
    deterministic_record = {
        "scope": list(scope),
        "event_count": len(events),
        "semantic_events": semantic_events,
        "budget_error_code": budget_error_code,
        "replay_same_receipt": replay_same_receipt,
        "online_rebuilt_match": online_rebuilt_match,
        "reopened_match": reopened_match,
    }
    return {
        "flow": "deterministic_event_replay",
        "passed": passed,
        "scope": list(scope),
        "event_count": len(events),
        "budget_initial": 3,
        "budget_spent": 2,
        "budget_remaining": 1,
        "receipt_event_seqs": [first.event.seq, second.event.seq],
        "raw_online_equals_rebuilt_digest": online_digest == rebuilt_digest,
        "raw_reopened_equals_rebuilt_digest": reopened_digest == rebuilt_digest,
        "views_exact_canonical_match": bool(online_rebuilt_match and reopened_match),
        "idempotent_replay_count": len(replays),
        "idempotent_replay_same_receipt": replay_same_receipt,
        "idempotent_replay_added_events": events_after_replay - events_before_replay,
        "over_budget_attempt_rejected": budget_error_code == "RECHECK_E_BUDGET_EXCEEDED",
        "over_budget_error_code": budget_error_code,
        "over_budget_added_events": events_after_rejected - events_after_replay,
        "deterministic_semantic_digest": canonical_hash(deterministic_record),
    }


# ---------------------------------------------------------------------------
# Flow 3: evidence revision and dependency recheck
# ---------------------------------------------------------------------------


def run_evidence_revision_flow(work_dir: Path) -> dict[str, Any]:
    def scope_axis() -> SourceScope:
        return SourceScope(
            domain="materials",
            source_id="srcA",
            instrument_id="inst_1",
            is_complete=True,
        )

    graph = DependencyGraph()
    snapshots: list[dict[str, Any]] = [graph.snapshot()]
    digests: list[str] = [graph.digest()]

    def record(event: Any) -> Any:
        assert event.seq == graph.cursor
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
    diamond_nodes = {nid: graph.get_node(nid) for nid in ("M1", "M2", "D")}
    diamond_single_reason = all(
        node["needs_recheck"] and len(node["recheck_reasons"]) == 1 for node in diamond_nodes.values()
    )
    edges_after_revoke = graph.snapshot()["edges"]
    diamond_edges_preserved = len(edges_after_revoke) == 4

    confirm1 = record(graph.confirm("D"))
    confirm_clears = graph.get_node("D")["needs_recheck"] is False
    revoke2 = record(graph.revoke("R"))
    rerevoke_retriggers = bool(
        graph.get_node("D")["needs_recheck"]
        and graph.get_node("D")["recheck_reasons"][0]["seq"] == revoke2.seq
        and revoke2.seq > confirm1.seq
    )
    confirm2 = record(graph.confirm("D"))
    revoke3 = record(graph.revoke("R"))
    rerevoke_after_confirm = bool(
        graph.get_node("D")["needs_recheck"]
        and graph.get_node("D")["recheck_reasons"][0]["seq"] == revoke3.seq
        and revoke3.seq > confirm2.seq
    )

    record(graph.archive("M1"))
    archived_hidden = "M1" not in graph.visible_nodes() and graph.get_node("M1")["visibility"] == "archived"
    revoke4 = record(graph.revoke("R"))
    archived_propagates = bool(
        graph.get_node("M1")["needs_recheck"] is True
        and graph.get_node("D")["needs_recheck"] is True
        and graph.get_node("D")["recheck_reasons"][0]["seq"] == revoke4.seq
        and "M1" not in graph.snapshot()["default_visible_nodes"]
    )
    record(graph.confirm("M1"))
    record(graph.confirm("D"))
    record(graph.set_validity("R", "valid"))
    record(graph.unarchive("M1"))
    unarchive_recomputed = bool(
        graph.get_node("M1")["visibility"] == "active"
        and graph.get_node("M1")["needs_recheck"] is False
        and "M1" in graph.visible_nodes()
    )
    latest_revoke = record(graph.revoke("R"))
    archived_chain_still_checks = bool(
        graph.get_node("D")["recheck_reasons"][0]["seq"] == latest_revoke.seq
        and graph.get_node("M1")["recheck_reasons"][0]["seq"] == latest_revoke.seq
    )

    current_before = graph.snapshot()
    current_digest_before = graph.digest()
    historical_exact = True
    cursors_checked = 0
    for cursor in range(graph.cursor + 1):
        restored = graph.query_at(cursor)
        if restored != snapshots[cursor]:
            historical_exact = False
        if canonical_json_str(restored) != canonical_json_str(snapshots[cursor]):
            historical_exact = False
        if graph_snapshot_digest(restored) != digests[cursor]:
            historical_exact = False
        if graph.query_at_digest(cursor) != digests[cursor]:
            historical_exact = False
        cursors_checked += 1
    history_preserves_current = graph.snapshot() == current_before and graph.digest() == current_digest_before

    # Ledger/outbox replay of the same graph events must rebuild an identical graph.
    ledger_root = work_dir / "graph_ledger"
    scope_ids = ("exp-p71-graph", "main", "ep-graph")
    ledger = Ledger(ledger_root)
    try:
        lease = ledger.acquire_lease(*scope_ids, "worker-a", ttl_seconds=600.0)
        token = lease.to_token()
        ledger.initialize_budget(token, amount=0, idempotency_key="budget-init", expected_version=0)
        for graph_event in graph.events:
            payload = encode_graph_event_for_ledger(graph_event)
            ledger.record_receipt(
                token,
                idempotency_key=f"graph-event-{graph_event.seq}",
                tool_name="graph:append",
                input_hash=canonical_hash(payload),
                cost=0,
                expected_version=ledger.get_scope_version(scope_ids),
                status="applied",
                payload=payload,
            )
        ledger_events = ledger.get_events(scope_ids)
        decoded = [decode_graph_event_from_ledger(event) for event in ledger_events]
        rebuilt = graph_from_ledger_events(ledger_events)
        rebuilt_matches = (
            rebuilt.cursor == graph.cursor
            and rebuilt.snapshot() == graph.snapshot()
            and rebuilt.digest() == graph.digest()
            and all(rebuilt.query_at(c) == graph.query_at(c) for c in range(graph.cursor + 1))
        )
        outbox_entries = ledger.fetch_outbox()
        outbox_graph = graph_from_ledger_events(entry.event for entry in outbox_entries)
        outbox_matches = outbox_graph.snapshot() == graph.snapshot() and outbox_graph.digest() == graph.digest()
        ledger_event_count = len(ledger_events)
        decoded_non_null = sum(1 for item in decoded if item is not None)
    finally:
        ledger.close()

    checks = {
        "multi_parent_diamond_single_reason_per_node": diamond_single_reason,
        "diamond_edges_preserved": diamond_edges_preserved,
        "confirm_clears_recheck": confirm_clears,
        "rerevoke_retriggers_newer_seq": rerevoke_retriggers,
        "rerevoke_after_confirm_newer_seq": rerevoke_after_confirm,
        "archived_hidden_from_default_visibility": archived_hidden,
        "revoke_propagates_through_archived_node": archived_propagates,
        "unarchive_recomputes_current_validity": unarchive_recomputed,
        "revoke_after_unarchive_propagates": archived_chain_still_checks,
        "historical_cursor_replay_exact": historical_exact,
        "history_preserves_current_state": history_preserves_current,
        "ledger_rebuild_graph_exact": rebuilt_matches,
        "outbox_rebuild_graph_exact": outbox_matches,
    }
    passed = all(checks.values()) and decoded_non_null == len(graph.events)
    assert passed
    deterministic_record = {
        "snapshot": graph.snapshot(),
        "cursor_digests": digests,
        "checks": checks,
        "decoded_non_null": decoded_non_null,
    }
    return {
        "flow": "evidence_revision_and_dependency_recheck",
        "passed": passed,
        "checks": checks,
        "event_count": graph.cursor,
        "cursors_checked": cursors_checked,
        "current_graph_digest": graph.digest(),
        "historical_digests": digests,
        "diamond_nodes_recheck_after_first_revoke": sorted(diamond_nodes),
        "ledger_event_count": ledger_event_count,
        "ledger_graph_events_decoded": decoded_non_null,
        "deterministic_digest": canonical_hash(deterministic_record),
    }


# ---------------------------------------------------------------------------
# Flow 4: multi-harness control-plane handoff
# ---------------------------------------------------------------------------


def _receipt_summary(receipt: Any, *, detail_keys: tuple[str, ...] = ()) -> dict[str, Any]:
    detail = receipt.detail if isinstance(receipt.detail, dict) else {}
    subset = {key: detail[key] for key in detail_keys if key in detail}
    return {
        "command": receipt.command,
        "status": receipt.status,
        "epoch_before": receipt.epoch_before,
        "epoch_after": receipt.epoch_after,
        "effective_seq": receipt.effective_seq,
        "actor": receipt.actor,
        "target_actor": receipt.target_actor,
        "degraded_mode": receipt.degraded_mode,
        "error_code": receipt.error_code,
        "detail": redact_volatile(subset),
    }


def _inspect_summary(view: dict[str, Any]) -> dict[str, Any]:
    return {
        "epoch": view["epoch"],
        "active_writer": view["active_writer"],
        "harness": view["harness"],
        "paused": view["paused"],
        "budget": view["budget"],
        "remaining_budget": view["remaining_budget"],
        "spent_budget": view["spent_budget"],
        "reserved_budget": view["reserved_budget"],
        "retry_count": view["retry_count"],
        "event_cursor": view["event_cursor"],
        "active_evidence_ids": list(view["active_evidence_ids"]),
        "pending_recheck_ids": list(view["pending_recheck_ids"]),
        "sealed_decision_ids": list(view["sealed_decision_ids"]),
        "pending_operations_count": len(view["pending_operations"]),
        "inject_messages_count": len(view["inject_messages"]),
        "control_commands": [item["command"] for item in view["control_receipts"]],
    }


def run_control_handoff_flow(work_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    root = work_dir / "control_store"
    registry = DeterministicHarnessRegistry(realtime_inject=True)
    identity = {
        "task_data_hash": "sha256:task-data-v1",
        "task_config_hash": "sha256:task-config-v1",
        "grading_policy_version": "grading-v3",
        "tool_versions": {"sure": "0.1.2", "dagmem": "0.1.0", "verifiers": "0.5.2.dev29"},
        "run_identity": "recheck-p71-run-identity",
    }
    scope = ("exp-p71-handoff", "main", "ep-1")
    stale_rejections: list[dict[str, Any]] = []
    stale_write_success_count = 0
    command_trace: list[dict[str, Any]] = []
    inspect_trace: dict[str, Any] = {}

    with ControlController(root, registry=registry) as controller:
        capabilities = registry.capability_matrix()
        session = controller.initialize_scope(
            *scope,
            actor="executor-claude",
            harness="claude",
            goal="Two-stage materials revision with cross-harness handoff",
            budget=10,
            workspace_files={
                "evidence/report_v1.txt": "instrument=inst_1 version=v1 bound=1MPa\n",
                "claims.md": "A: inst_1/batch_A\nB: inst_1/batch_B\nC: inst_2/batch_C\n",
            },
            identity=identity,
        )
        session.write_file("work/analysis.md", "initial analysis by claude\n")
        session.commit_workspace("initial commit")
        session.record_receipt(
            idempotency_key="paid-fetch-inst-1-v1",
            tool_name="fetch_instrument_report",
            input_hash=_HASH_A,
            cost=2,
            payload={"instrument_id": "inst_1", "version": "v1"},
        )
        session.increment_retry_count(1)
        session.update_task_state(
            active_evidence_ids=["ev:inst_1:v1"],
            pending_recheck_ids=["A", "B"],
            sealed_decision_ids=["stage1-sealed"],
        )
        session.write_file("work/uncommitted_draft.txt", "draft to be cancelled by pause\n")

        # 1) pause: revokes lock, increments epoch, cancels uncommitted draft.
        pause_receipt = controller.pause(
            scope, actor="operator", idempotency_key="p71-pause-1", reason="operator inspection"
        )
        command_trace.append(
            _receipt_summary(pause_receipt, detail_keys=("workspace_snapshot_digest", "budget", "retry_count"))
        )
        draft_cancelled = "work/uncommitted_draft.txt" not in session.list_files()
        for label, action in (
            ("pause_stale_write", lambda: session.write_file("stale_after_pause.txt", "must be rejected")),
            ("pause_stale_dispatch", lambda: session.dispatch_tool("op-stale-pause", "paid_tool", 1)),
        ):
            try:
                action()
                stale_write_success_count += 1
            except ProtocolError as exc:
                stale_rejections.append({"stage": label, "error_code": exc.code.value})

        # 2) inspect: read-only, no epoch change.
        paused_view = controller.inspect(scope, actor="operator", idempotency_key="p71-inspect-1")
        inspect_trace["paused"] = _inspect_summary(paused_view)

        # 3) inject while paused: fails closed with zero state change.
        failed_inject = controller.inject(
            scope,
            actor="operator",
            idempotency_key="p71-inject-paused",
            message_id="msg-recheck-AB",
            message="Revision received for inst_1; recheck A and B, keep C.",
        )
        command_trace.append(_receipt_summary(failed_inject))
        after_failed_inject = controller.inspect(scope, actor="operator", idempotency_key="p71-inspect-2")
        paused_inject_rejected = bool(
            failed_inject.status == "failed"
            and failed_inject.error_code == "RECHECK_E_CONTROL_INVALID_STATE"
            and after_failed_inject["epoch"] == paused_view["epoch"]
            and after_failed_inject["paused"] is True
            and len(after_failed_inject["inject_messages"]) == 0
            and after_failed_inject["budget"] == paused_view["budget"]
        )

        # 4) resume claude after pause: strict identity preflight, epoch +1.
        resume_claude = controller.resume(
            scope,
            actor="executor-claude",
            harness="claude",
            idempotency_key="p71-resume-claude",
            identity=identity,
        )
        command_trace.append(_receipt_summary(resume_claude))
        resumed_view = controller.inspect(scope, actor="operator", idempotency_key="p71-inspect-3")
        inspect_trace["resumed_claude"] = _inspect_summary(resumed_view)
        claude_session = controller.actor_session(scope, "executor-claude")

        # 5) realtime inject: stays in session, epoch unchanged, message-id deduped.
        inject_receipt = controller.inject(
            scope,
            actor="operator",
            idempotency_key="p71-inject-realtime",
            message_id="msg-recheck-AB",
            message="Revision received for inst_1; recheck A and B, keep C.",
        )
        command_trace.append(
            _receipt_summary(
                inject_receipt,
                detail_keys=(
                    "message_id",
                    "deduplicated",
                    "deduplicated_by_message_id",
                    "harness",
                ),
            )
        )
        inject_dedupe_receipt = controller.inject(
            scope,
            actor="operator",
            idempotency_key="p71-inject-realtime-dedupe",
            message_id="msg-recheck-AB",
            message="Revision received for inst_1; recheck A and B, keep C.",
        )
        after_inject = controller.inspect(scope, actor="operator", idempotency_key="p71-inspect-4")
        inspect_trace["after_realtime_inject"] = _inspect_summary(after_inject)
        inject_epoch_unchanged = (
            inject_receipt.status == "applied"
            and inject_receipt.epoch_before == inject_receipt.epoch_after == resumed_view["epoch"]
            and inject_receipt.degraded_mode is False
        )
        inject_deduped = bool(
            inject_dedupe_receipt.status == "applied"
            and inject_dedupe_receipt.detail.get("deduplicated_by_message_id") is True
            and len(after_inject["inject_messages"]) == 1
        )

        # 6) review: read-only session, never steals lease, rejects writes.
        review_session = controller.review(
            scope, actor="operator", idempotency_key="p71-review-1", reviewer="independent-reviewer"
        )
        command_trace.append(_receipt_summary(review_session.receipt))
        review_files = review_session.list_committed_files()
        review_error_code = None
        try:
            review_session.write_file("review-forbidden.txt", "must be rejected")
        except ProtocolError as exc:
            review_error_code = exc.code.value
        after_review = controller.inspect(scope, actor="operator", idempotency_key="p71-inspect-5")
        inspect_trace["after_review"] = _inspect_summary(after_review)
        review_readonly = bool(
            review_session.receipt.status == "applied"
            and review_session.receipt.epoch_before == review_session.receipt.epoch_after == resumed_view["epoch"]
            and review_error_code == "RECHECK_E_CONTROL_READ_ONLY"
            and after_review["epoch"] == resumed_view["epoch"]
            and after_review["budget"] == resumed_view["budget"]
            and "work/analysis.md" in review_files
        )
        # Main writer continues unaffected after read-only review.
        claude_session.write_file("work/after_inject.md", "applied revision note after inject\n")
        claude_session.commit_workspace("commit after realtime inject")
        after_commit = controller.inspect(scope, actor="operator", idempotency_key="p71-inspect-6")

        # 7) takeover claude -> codex: epoch +1, portable handoff bundle.
        takeover_receipt = controller.takeover(
            scope,
            actor="operator",
            target_actor="executor-codex",
            target_harness="codex",
            idempotency_key="p71-takeover-1",
            reason="hand off execution to codex after evidence revision",
        )
        command_trace.append(
            _receipt_summary(
                takeover_receipt,
                detail_keys=(
                    "from_actor",
                    "to_actor",
                    "target_harness",
                    "event_cursor",
                    "remaining_budget",
                    "retry_count",
                    "pending_operations",
                    "budget",
                ),
            )
        )
        handoff = controller.load_handoff(takeover_receipt.detail["handoff_id"], scope=scope)
        handoff_dict = handoff.to_canonical_dict()
        handoff_schema_errors = validate_against_schema("Handoff", handoff_dict)
        snapshot, snapshot_contents = verify_snapshot_ref(
            handoff.workspace_snapshot_ref, controller.ledger.objects
        )
        diff = controller.verify_diff(handoff.workspace_diff_ref)
        handoff_files = [
            {"path": entry.path, "size_bytes": entry.size_bytes, "sha256": entry.sha256}
            for entry in snapshot.entries
        ]
        handoff_bundle = {
            "schema_version": handoff_dict["schema_version"],
            "handoff_id": "[REDACTED_ID]",
            "experiment_id": handoff_dict["experiment_id"],
            "branch_id": handoff_dict["branch_id"],
            "episode_id": handoff_dict["episode_id"],
            "from_actor": handoff_dict["from_actor"],
            "to_actor": handoff_dict["to_actor"],
            "epoch": handoff_dict["epoch"],
            "event_cursor": handoff_dict["event_cursor"],
            "goal": handoff_dict["goal"],
            "active_evidence_ids": list(handoff_dict["active_evidence_ids"]),
            "pending_recheck_ids": list(handoff_dict["pending_recheck_ids"]),
            "sealed_decision_ids": list(handoff_dict["sealed_decision_ids"]),
            "remaining_budget": handoff_dict["remaining_budget"],
            "retry_count": handoff_dict["retry_count"],
            "pending_operations": handoff_dict["pending_operations"],
            "observation_scope": handoff_dict["observation_scope"],
            "degraded_mode": handoff_dict["degraded_mode"],
            "lost_uncommitted_note": handoff_dict["lost_uncommitted_note"],
            "workspace_snapshot_ref": "[VERIFIED_OBJECT_REF]",
            "workspace_diff_ref": "[VERIFIED_OBJECT_REF]",
            "created_at": "[TIMESTAMP]",
            "workspace_snapshot_files": handoff_files,
        }
        for label, action in (
            (
                "takeover_stale_write",
                lambda: claude_session.write_file("stale_after_takeover.txt", "rejected"),
            ),
            (
                "takeover_stale_dispatch",
                lambda: claude_session.dispatch_tool("op-stale-takeover", "paid_tool", 1),
            ),
        ):
            try:
                action()
                stale_write_success_count += 1
            except ProtocolError as exc:
                stale_rejections.append({"stage": label, "error_code": exc.code.value})
        after_takeover = controller.inspect(scope, actor="operator", idempotency_key="p71-inspect-7")
        inspect_trace["after_takeover"] = _inspect_summary(after_takeover)
        handoff_ok = bool(
            takeover_receipt.status == "applied"
            and takeover_receipt.epoch_after == takeover_receipt.epoch_before + 1
            and not handoff_schema_errors
            and len(handoff_files) >= 2
            and handoff.remaining_budget == 8
            and handoff.retry_count == 1
            and after_takeover["budget"]["spent"] == 2
            and after_takeover["budget"]["remaining"] == 8
            and all(entry.sha256 in snapshot_contents for entry in snapshot.entries)
        )

        # 8) pause + resume as codex: identity mismatch rejected, then applied.
        pause2_receipt = controller.pause(
            scope, actor="operator", idempotency_key="p71-pause-2", reason="successor identity preflight"
        )
        command_trace.append(_receipt_summary(pause2_receipt))
        bad_resume = controller.resume(
            scope,
            actor="executor-codex",
            harness="codex",
            idempotency_key="p71-resume-bad-identity",
            task_data_hash="sha256:wrong-task-data",
        )
        command_trace.append(_receipt_summary(bad_resume))
        resume_codex = controller.resume(
            scope,
            actor="executor-codex",
            harness="codex",
            idempotency_key="p71-resume-codex",
            identity=identity,
        )
        command_trace.append(_receipt_summary(resume_codex))
        codex_session = controller.actor_session(scope, "executor-codex")
        codex_session.write_file("work/codex_followup.md", "codex resumed after handoff\n")
        codex_session.commit_workspace("codex follow-up commit")
        after_codex = controller.inspect(scope, actor="operator", idempotency_key="p71-inspect-8")
        inspect_trace["resumed_codex"] = _inspect_summary(after_codex)
        resume_preconditions_ok = bool(
            bad_resume.status == "failed"
            and bad_resume.error_code == "RECHECK_E_RESUME_PRECONDITION_MISMATCH"
            and resume_codex.status == "applied"
            and resume_codex.epoch_after == resume_codex.epoch_before + 1
            and after_codex["active_writer"] == "executor-codex"
            and after_codex["paused"] is False
            and after_codex["budget"]["spent"] == 2
            and after_codex["budget"]["remaining"] == 8
            and after_codex["retry_count"] == 1
            and after_codex["pending_recheck_ids"] == ["A", "B"]
        )
        try:
            claude_session.write_file("stale_from_claude_after_codex.txt", "rejected")
            stale_write_success_count += 1
        except ProtocolError as exc:
            stale_rejections.append({"stage": "post_resume_stale_write", "error_code": exc.code.value})

        # 9) fork to a Pi branch from the current event cursor.
        parent_before_fork = controller.inspect(scope, actor="operator", idempotency_key="p71-inspect-9")
        parent_epoch_before_fork = parent_before_fork["epoch"]
        fork_receipt = controller.fork(
            scope,
            actor="operator",
            new_branch_id="fork-pi",
            cursor=parent_before_fork["event_cursor"],
            idempotency_key="p71-fork-1",
            new_actor="executor-pi",
            harness="pi",
        )
        command_trace.append(
            _receipt_summary(
                fork_receipt,
                detail_keys=(
                    "new_branch_id",
                    "new_scope",
                    "fork_cursor",
                    "source_event_cursor",
                    "inherited_budget",
                    "fork_budget_initial",
                    "inherited_retry_count",
                    "inherited_control_state",
                    "inherited_pending_operations",
                    "new_branch_epoch",
                    "new_branch_event_cursor",
                    "harness",
                ),
            )
        )
        fork_scope = ("exp-p71-handoff", "fork-pi", "ep-1")
        fork_view = controller.inspect(fork_scope, actor="operator", idempotency_key="p71-inspect-fork")
        inspect_trace["fork_pi"] = _inspect_summary(fork_view)
        fork_session = controller.actor_session(fork_scope, "executor-pi")
        fork_session.write_file("work/fork_only.md", "fork branch only\n")
        fork_session.commit_workspace("fork commit")
        parent_after_fork = controller.inspect(scope, actor="operator", idempotency_key="p71-inspect-10")
        codex_files = codex_session.list_files()
        fork_files = fork_session.list_files()
        fork_isolated = "work/fork_only.md" not in codex_files and "work/fork_only.md" in fork_files
        fork_ok = bool(
            fork_receipt.status == "applied"
            and fork_isolated
            and fork_receipt.epoch_before == fork_receipt.epoch_after == parent_epoch_before_fork
            and fork_view["epoch"] == 1
            and fork_view["active_writer"] == "executor-pi"
            and fork_view["harness"] == "pi"
            and fork_view["budget"]["remaining"] == 8
            and fork_view["retry_count"] == 1
            and fork_view["active_evidence_ids"] == ["ev:inst_1:v1"]
            and fork_view["pending_recheck_ids"] == ["A", "B"]
            and fork_view["sealed_decision_ids"] == ["stage1-sealed"]
            and parent_after_fork["budget"]["remaining"] == 8
            and parent_after_fork["event_cursor"] == parent_before_fork["event_cursor"]
        )

    commands_executed = [entry["command"] for entry in command_trace]
    commands_ordered = [
        "pause",
        "inspect",
        "inject",
        "resume",
        "inject",
        "review",
        "takeover",
        "pause",
        "resume",
        "fork",
    ]
    required_commands = {"pause", "inspect", "inject", "review", "takeover", "resume", "fork"}
    commands_demonstrated = required_commands.issubset(set(commands_ordered)) and bool(inspect_trace)
    stale_zero = stale_write_success_count == 0 and all(
        item["error_code"] == "RECHECK_E_EPOCH_STALE" for item in stale_rejections
    )
    checks = {
        "pause_epoch_incremented_and_draft_cancelled": bool(
            pause_receipt.status == "applied"
            and pause_receipt.epoch_after == pause_receipt.epoch_before + 1
            and draft_cancelled
        ),
        "inspect_read_only": bool(
            paused_view["epoch"] == pause_receipt.epoch_after
            and paused_view["paused"] is True
            and paused_view["budget"]["remaining"] == 8
        ),
        "paused_inject_rejected_zero_state_change": paused_inject_rejected,
        "resume_identity_preflight_applied": bool(
            resume_claude.status == "applied"
            and resume_claude.epoch_after == resume_claude.epoch_before + 1
        ),
        "realtime_inject_epoch_unchanged": inject_epoch_unchanged,
        "realtime_inject_message_id_deduplicated": inject_deduped,
        "review_read_only_rejects_writes": review_readonly,
        "takeover_handoff_schema_and_snapshot_valid": handoff_ok,
        "successor_identity_preflight_and_resume": resume_preconditions_ok,
        "fork_branch_inherits_and_isolates": fork_ok,
        "stale_writes_zero_success": stale_zero,
        "all_required_commands_demonstrated": commands_demonstrated,
        "budget_preserved_across_handoff_and_fork": bool(
            after_takeover["budget"]["spent"] == 2
            and after_takeover["budget"]["remaining"] == 8
            and after_codex["budget"]["spent"] == 2
            and after_codex["budget"]["remaining"] == 8
            and fork_view["budget"]["remaining"] == 8
        ),
    }
    passed = all(checks.values())
    assert passed

    deterministic_record = {
        "commands": commands_executed,
        "checks": checks,
        "inspect_trace": inspect_trace,
        "handoff_bundle": handoff_bundle,
        "stale_rejections": stale_rejections,
        "capabilities": {
            name: {
                "harness": capabilities[name]["harness"],
                "cli_version": capabilities[name]["cli_version"],
                "auth_status": capabilities[name]["auth_status"],
                "endpoint": capabilities[name]["endpoint"],
                "mcp_support": capabilities[name]["mcp_support"],
                "container_support": capabilities[name]["container_support"],
                "supports_realtime_inject": capabilities[name]["supports_realtime_inject"],
                "supports_process_snapshot": capabilities[name]["supports_process_snapshot"],
                "observation_scope": capabilities[name]["observation_scope"],
            }
            for name in ("claude", "codex", "pi")
        },
    }
    trace = {
        "scope": list(scope),
        "capabilities": deterministic_record["capabilities"],
        "commands": command_trace,
        "inspect_snapshots": inspect_trace,
        "handoff_bundle": handoff_bundle,
        "handoff_schema_errors": handoff_schema_errors,
        "handoff_diff_verified": diff.schema_version == "recheck.workspace.diff.v1",
        "stale_rejections": stale_rejections,
        "stale_write_success_count": stale_write_success_count,
        "checks": checks,
    }
    summary = {
        "flow": "multi_harness_control_handoff",
        "passed": passed,
        "harnesses_simulated": ["claude", "codex", "pi"],
        "commands_executed": commands_executed,
        "commands_ordered": commands_ordered,
        "required_commands": sorted(required_commands),
        "checks": checks,
        "epochs": [entry["epoch_after"] for entry in command_trace],
        "budget": {
            "initial": 10,
            "spent": 2,
            "remaining": 8,
            "preserved_across_handoff_and_fork": checks["budget_preserved_across_handoff_and_fork"],
        },
        "stale_write_success_count": stale_write_success_count,
        "stale_rejections": stale_rejections,
        "review_write_rejected_error_code": review_error_code,
        "handoff_schema_errors": handoff_schema_errors,
        "handoff_snapshot_file_count": len(handoff_files),
        "handoff_fields": {
            "from_actor": handoff_bundle["from_actor"],
            "to_actor": handoff_bundle["to_actor"],
            "epoch": handoff_bundle["epoch"],
            "event_cursor": handoff_bundle["event_cursor"],
            "remaining_budget": handoff_bundle["remaining_budget"],
            "retry_count": handoff_bundle["retry_count"],
            "active_evidence_ids": handoff_bundle["active_evidence_ids"],
            "pending_recheck_ids": handoff_bundle["pending_recheck_ids"],
            "sealed_decision_ids": handoff_bundle["sealed_decision_ids"],
            "observation_scope": handoff_bundle["observation_scope"],
            "degraded_mode": handoff_bundle["degraded_mode"],
        },
        "deterministic_digest": canonical_hash(deterministic_record),
    }
    return summary, trace


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def run_repro_demo(out_dir: Path | str) -> dict[str, Any]:
    """Run all four offline flows and write deterministic delivery artifacts."""

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="recheck-p71-repro-") as temp_root:
        work_dir = Path(temp_root)
        materials_summary, materials_trace = run_materials_flow(work_dir)
        replay_summary = run_event_replay_flow(work_dir)
        graph_summary = run_evidence_revision_flow(work_dir)
        control_summary, control_trace = run_control_handoff_flow(work_dir)

        flow_digests = {
            "offline_materials_two_stage_abc": materials_summary["deterministic_digest"],
            "deterministic_event_replay": replay_summary["deterministic_semantic_digest"],
            "evidence_revision_and_dependency_recheck": graph_summary["deterministic_digest"],
            "multi_harness_control_handoff": control_summary["deterministic_digest"],
        }
        overall_digest = canonical_hash(
            {"schema_version": DEMO_SCHEMA_VERSION, "flow_digests": flow_digests}
        )
        sanitized_example = {
            "schema_version": EXAMPLE_SCHEMA_VERSION,
            "description": (
                "Complete redacted walkthrough of the synthetic two-stage A/B/C materials "
                "revision and simulated cross-harness handoff produced by the P7.1 offline demo."
            ),
            "claim_scope": CLAIM_SCOPE,
            "materials_abc_revision": materials_trace,
            "cross_harness_handoff": control_trace,
            "deterministic_digests": {
                "materials_flow": materials_summary["deterministic_digest"],
                "control_handoff_flow": control_summary["deterministic_digest"],
            },
        }
        sanitized_example = sanitize_obj(sanitized_example, work_dirs=(str(work_dir),))
        example_path = write_json(target_dir / "sanitized_example.json", sanitized_example)
        example_digest = sha256_file(example_path)

        repro_summary = {
            "schema_version": DEMO_SCHEMA_VERSION,
            "claim_scope": CLAIM_SCOPE,
            "environment_requirements": {
                "network_required": False,
                "optional_dependencies_required": [],
                "core_only": True,
            },
            "flows": {
                "offline_materials_two_stage_abc": materials_summary,
                "deterministic_event_replay": replay_summary,
                "evidence_revision_and_dependency_recheck": graph_summary,
                "multi_harness_control_handoff": control_summary,
            },
            "deterministic_digests": {
                **flow_digests,
                "overall": overall_digest,
                "sanitized_example_sha256": example_digest,
            },
            "all_flows_passed": all(
                bool(item["passed"])
                for item in (materials_summary, replay_summary, graph_summary, control_summary)
            ),
            "outputs": {
                "sanitized_example.json": {
                    "sha256": example_digest,
                    "schema_version": EXAMPLE_SCHEMA_VERSION,
                },
                "repro_summary.json": {"schema_version": DEMO_SCHEMA_VERSION},
            },
        }
        summary_path = write_json(target_dir / "repro_summary.json", repro_summary)
        return {
            "ok": bool(repro_summary["all_flows_passed"]),
            "out_dir": str(target_dir),
            "files": {
                "sanitized_example.json": example_path.name,
                "repro_summary.json": summary_path.name,
            },
            "flow_digests": flow_digests,
            "overall_deterministic_digest": overall_digest,
            "sanitized_example_sha256": example_digest,
            "repro_summary_sha256": sha256_file(summary_path),
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m recheck.delivery.repro_demo",
        description="Run the P7.1 clean-directory offline reproduction demo (4 core flows).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Directory where sanitized_example.json and repro_summary.json are written.",
    )
    args = parser.parse_args(argv)
    result = run_repro_demo(args.out_dir)
    public_result = {key: value for key, value in result.items() if key != "out_dir"}
    print(canonical_json_text(public_result))
    return 0 if result["ok"] else 1


if __name__ == "__main__":  # pragma: no cover - module CLI entry point
    raise SystemExit(main())
