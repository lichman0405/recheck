"""P4.1 offline core tests (no Rust binary required, not marked dagmem)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import sys
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from memory_reference import reference_state, reference_truth, truth_provider
from memory_stub_backend import StubDagmemBackend, reset_stub_stores, stub_backend_factory

from recheck.core import Ledger
from recheck.memory import ARM_NAMES
from recheck.memory import (
    DagmemArm,
    DagmemCliError,
    DagmemClient,
    DagmemProjector,
    FlatLogArm,
    MemoryArm,
    MemoryEvent,
    NoMemoryArm,
    decode_memory_event_from_ledger,
    deterministic_tokens,
    encode_memory_event_for_ledger,
    evaluate_independent_state,
    generate_scenarios,
    memory_events_from_ledger_events,
    record_memory_event,
    render_markdown_table,
    resolve_dagmem_bin,
    run_ablation,
    score_proposals,
    write_summary_csv,
)
from recheck.memory.contracts import run_cli_contract_suite
from recheck.protocol import ProtocolError, ProtocolErrorCode


SCOPE_A = {
    "domain": "materials",
    "source_id": "srcA",
    "instrument_id": "inst1",
    "is_complete": True,
}
SCOPE_B = {
    "domain": "materials",
    "source_id": "srcB",
    "instrument_id": "inst2",
    "is_complete": True,
}
SCOPE_C = {
    "domain": "software",
    "source_id": "modA",
    "instrument_id": None,
    "is_complete": True,
}


def _setup_ledger(root: Path, scope: tuple[str, str, str], *, budget: int = 0):
    ledger = Ledger(root)
    lease = ledger.acquire_lease(*scope, "test-writer", ttl_seconds=3600.0)
    token = lease.to_token()
    ledger.initialize_budget(
        token, amount=budget, idempotency_key=f"init:{scope}", expected_version=0
    )
    return ledger, token


def _event(seq: int, kind: str, **kwargs: Any) -> MemoryEvent:
    defaults: dict[str, Any] = {"seq": seq, "event_id": f"ev-{seq}-{kind}", "kind": kind}
    defaults.update(kwargs)
    return MemoryEvent(**defaults)


class CrashInjected(Exception):
    pass


# ---------------------------------------------------------------------------
# Event schema and independent evaluator differential
# ---------------------------------------------------------------------------


def test_memory_event_schema_roundtrip_and_rejections(tmp_path: Path) -> None:
    ledger, token = _setup_ledger(tmp_path / "store", ("exp-schema", "main", "ep"))
    event = _event(
        1,
        "record_added",
        record_id="r1",
        record_type="evidence",
        text="alpha schema text",
        scope=SCOPE_A,
    )
    committed = record_memory_event(ledger, token, event)
    decoded = decode_memory_event_from_ledger(committed.event)
    assert decoded is not None
    assert decoded.event_id == committed.event.event_id
    assert decoded.seq == committed.event.seq
    assert decoded.record_id == "r1"
    assert decoded.scope == SCOPE_A
    events = memory_events_from_ledger_events(ledger.get_events(token))
    assert len(events) == 1 and events[0].text == "alpha schema text"
    ledger.close()

    from recheck.memory.schema import validate_memory_event

    with pytest.raises(ProtocolError) as exc:
        validate_memory_event({"kind": "unknown", "record_id": "r"}, seq=1, event_id="e")
    assert exc.value.code == ProtocolErrorCode.MEMORY_EVENT_INVALID
    with pytest.raises(ProtocolError):
        validate_memory_event(
            {
                "kind": "record_added",
                "record_id": "r",
                "record_type": "claim",
                "text": "x",
                "inputs": ["r"],
                "scope": SCOPE_A,
            },
            seq=1,
            event_id="e",
        )
    with pytest.raises(ProtocolError):
        validate_memory_event(
            {
                "kind": "record_superseded",
                "record_id": "r2",
                "record_type": "claim",
                "text": "x",
                "scope": SCOPE_A,
            },
            seq=1,
            event_id="e",
        )


def test_independent_evaluator_matches_decoupled_reference_oracle() -> None:
    scenarios = generate_scenarios(seed=424242, count=60)
    for scenario in scenarios:
        events = list(scenario.events)
        prod = evaluate_independent_state(events)
        ref = reference_state(events)
        assert list(prod.recheck_set) == ref["recheck_set"], scenario.scenario_id
        assert list(prod.active_records) == ref["active_records"]
        assert list(prod.archived_records) == ref["archived_records"]
        assert prod.recheck_reasons == ref["recheck_reasons"]
        for rid, state in ref["validity"].items():
            prod_record = prod.records[rid]
            assert prod_record["validity"] == state["validity"]
            assert prod_record["visibility"] == state["visibility"]
            assert prod_record["needs_recheck"] == state["needs_recheck"]


def test_independent_semantics_archive_revoke_declared_edge_and_missing_edge() -> None:
    # Archive then revoke archived upstream still flags downstream active node.
    events = [
        _event(1, "record_added", record_id="U", record_type="evidence", text="u", scope=SCOPE_A),
        _event(
            2, "record_added", record_id="D", record_type="claim", text="d",
            scope=SCOPE_A, verified_inputs=("U",),
        ),
        _event(3, "record_archived", record_id="U"),
        _event(4, "record_revoked", record_id="U"),
    ]
    state = evaluate_independent_state(events)
    assert state.archived_records == ("U",)
    assert state.active_records == ("D",)
    assert state.recheck_set == ("D",)
    state = evaluate_independent_state(
        events + [_event(5, "record_unarchived", record_id="U")]
    )
    assert state.active_records == ("D", "U")
    assert state.records["U"]["validity"] == "revoked"
    assert state.recheck_set == ("D",)
    assert reference_truth(events + [_event(5, "record_unarchived", record_id="U")]) == {"D"}

    # Declared model edge is advisory only; it cannot create required recheck.
    events = [
        _event(1, "record_added", record_id="X", record_type="evidence", text="x", scope=SCOPE_C),
        _event(2, "record_added", record_id="V", record_type="evidence", text="v", scope=SCOPE_B),
        _event(
            3, "record_added", record_id="D", record_type="claim", text="d", scope=SCOPE_B,
            inputs=("X",), verified_inputs=("V",),
        ),
        _event(4, "record_revoked", record_id="X"),
    ]
    prod = evaluate_independent_state(events)
    assert prod.recheck_set == ()
    assert reference_truth(events) == set()

    # Missing edge: coverage-gap conservative scope expansion flags D.
    events = [
        _event(1, "record_added", record_id="U", record_type="evidence", text="u", scope=SCOPE_A),
        _event(2, "record_added", record_id="D", record_type="claim", text="d", scope=SCOPE_A),
        _event(3, "record_revoked", record_id="U"),
    ]
    prod = evaluate_independent_state(events)
    assert prod.recheck_set == ("D",)
    assert prod.recheck_reasons["D"][0]["kind"] == "coverage_gap"
    assert reference_truth(events) == {"D"}

    # Declared wrong edge never shrinks the scope-expanded range.
    events_with_declared = events + [
        _event(
            2, "record_added", record_id="X", record_type="evidence", text="x", scope=SCOPE_C
        )
    ]
    # re-sequence cleanly
    events_with_declared = [
        _event(1, "record_added", record_id="U", record_type="evidence", text="u", scope=SCOPE_A),
        _event(2, "record_added", record_id="X", record_type="evidence", text="x", scope=SCOPE_C),
        _event(
            3, "record_added", record_id="D", record_type="claim", text="d",
            scope=SCOPE_A, inputs=("X",),
        ),
        _event(4, "record_revoked", record_id="U"),
        _event(5, "record_revoked", record_id="X"),
    ]
    prod = evaluate_independent_state(events_with_declared)
    assert "D" in prod.recheck_set
    assert reference_truth(events_with_declared) == set(prod.recheck_set)


# ---------------------------------------------------------------------------
# Projector: visibility table, branch isolation, lag guard, outbox replay
# ---------------------------------------------------------------------------


def _projection_events() -> list[MemoryEvent]:
    return [
        _event(1, "record_added", record_id="U", record_type="evidence", text="upstream alpha", scope=SCOPE_A),
        _event(
            2, "record_added", record_id="D", record_type="claim", text="downstream alpha",
            scope=SCOPE_A, verified_inputs=("U",),
        ),
        _event(
            3, "record_added", record_id="Rev", record_type="evidence", text="revision beta",
            scope=SCOPE_A,
        ),
        _event(
            4, "record_superseded", record_id="Rev2", record_type="evidence",
            text="revision beta updated", scope=SCOPE_A, supersedes="Rev",
        ),
        _event(5, "record_archived", record_id="U"),
        _event(6, "record_revoked", record_id="U"),
        _event(7, "record_confirmed", record_id="D"),
        _event(8, "record_revoked", record_id="U"),
        _event(9, "record_unarchived", record_id="U"),
    ]


def test_projector_visibility_branch_isolation_and_lag_guard(tmp_path: Path) -> None:
    reset_stub_stores()
    ledger = Ledger(tmp_path / "ledger")
    scopes = {
        "main": ("exp-proj", "main", "ep"),
        "dev": ("exp-proj", "dev", "ep"),
    }
    tokens = {}
    for branch, scope in scopes.items():
        lease = ledger.acquire_lease(*scope, f"writer-{branch}", ttl_seconds=3600.0)
        token = lease.to_token()
        tokens[branch] = token
        ledger.initialize_budget(
            token, amount=0, idempotency_key=f"init-{branch}", expected_version=0
        )
    for event in _projection_events():
        record_memory_event(ledger, tokens["main"], event)
    dev_events = [
        _event(1, "record_added", record_id="U", record_type="evidence", text="dev only record", scope=SCOPE_B),
        _event(2, "record_revoked", record_id="U"),
    ]
    for event in dev_events:
        record_memory_event(ledger, tokens["dev"], event)

    projector = DagmemProjector(
        ledger,
        tmp_path / "projector",
        backend_factory=stub_backend_factory,
        projector_name="proj-test",
    )
    report = projector.project_pending()
    assert report["processed"] >= 12
    main_store = projector.store_path("exp-proj", "main")
    dev_store = projector.store_path("exp-proj", "dev")
    assert main_store is not None and dev_store is not None and main_store != dev_store

    main_scope = scopes["main"]
    dev_scope = scopes["dev"]
    main_snap = projector.collection_snapshot(main_scope)
    dev_snap = projector.collection_snapshot(dev_scope)
    # Branch isolation: main records untouched by dev events and vice versa.
    assert "Rev2" in main_snap["validity"] and "Rev2" not in dev_snap["validity"]
    assert "Rev2" not in [r["record_id"] for r in projector.search(dev_scope, "revision beta")["results"]]
    assert main_snap["validity"]["U"]["visibility"] == "active"  # unarchived
    assert main_snap["validity"]["Rev"]["validity"] == "superseded"
    assert main_snap["recheck_set"] == ["D"]

    # Visibility is independent: archive hides default retrieval but keeps
    # validity/recheck and dependency traversal reachable.
    assert projector.visibility_rows("exp-proj", "main")
    events_more = [
        _event(10, "record_archived", record_id="U"),
    ]
    for event in events_more:
        record_memory_event(ledger, tokens["main"], event)
    with pytest.raises(ProtocolError) as lag_exc:
        projector.search(main_scope, "upstream alpha")
    assert lag_exc.value.code == ProtocolErrorCode.PROJECTION_LAG
    projector.project_pending()
    hidden = projector.search(main_scope, "upstream alpha")
    assert all(item["record_id"] != "U" for item in hidden["results"])
    assert hidden["hidden_archived"] >= 0
    included = projector.context(main_scope, "alpha", budget_chars=400)
    assert "U" not in included["included"]
    assert projector.collection_snapshot(main_scope)["archived_records"] == ["U"]
    assert projector.collection_snapshot(main_scope)["validity"]["U"]["validity"] == "revoked"
    assert projector.collection_snapshot(main_scope)["recheck_set"] == ["D"]
    trace = projector.trace_logical(main_scope, "D", direction="up")
    assert "U" in [node["record_id"] for node in trace["nodes"]]
    assert trace["nodes"][0]["visibility"] == "archived"

    # Mappings exist for every memory event and visibility rows are independent.
    mappings = projector.event_mapping_rows("exp-proj", "main")
    assert len(mappings) == len(_projection_events()) + len(events_more)
    assert all(row["event_id"] for row in mappings)
    vis = {row["record_id"]: row["visibility"] for row in projector.visibility_rows("exp-proj", "main")}
    assert vis["U"] == "archived"
    projector.close()
    ledger.close()


def test_outbox_crash_replay_state_machine_with_stub(tmp_path: Path) -> None:
    reset_stub_stores()
    ledger = Ledger(tmp_path / "ledger")
    scope = ("exp-crash", "main", "ep")
    lease = ledger.acquire_lease(*scope, "writer", ttl_seconds=3600.0)
    token = lease.to_token()
    ledger.initialize_budget(token, amount=0, idempotency_key="init", expected_version=0)
    events = _projection_events()
    committed_ids = []
    for event in events:
        committed = record_memory_event(ledger, token, event)
        committed_ids.append(committed.event.event_id)
    crash_event_id = committed_ids[1]  # D record_added

    def crash_hook(point: str, info: dict[str, Any]) -> None:
        if point == "after_dagmem_apply" and info.get("event_id") == crash_event_id:
            raise CrashInjected(point)

    projector = DagmemProjector(
        ledger,
        tmp_path / "proj-crash",
        backend_factory=stub_backend_factory,
        projector_name="proj-crash",
    )
    with pytest.raises(CrashInjected):
        projector.project_pending(fault_hook=crash_hook)
    # Real side effect happened, watermark and mapping did not advance.
    assert ledger.get_scope_version(scope) == len(events) + 1
    assert ledger.get_projection_watermark("proj-crash") < len(events)
    assert not any(row["event_id"] == crash_event_id for row in projector.event_mapping_rows(*scope[:2]))
    with pytest.raises(ProtocolError) as exc:
        projector.collection_snapshot(scope)
    assert exc.value.code == ProtocolErrorCode.PROJECTION_LAG
    projector.close()

    # Replay reconciles the orphan dagmem write through dagmem log.
    replay = DagmemProjector(
        ledger,
        tmp_path / "proj-crash",
        backend_factory=stub_backend_factory,
        projector_name="proj-crash",
    )
    report = replay.project_pending()
    assert crash_event_id in report["reconciled_events"]
    assert report["ledger_watermark"] == ledger.get_projection_watermark("proj-crash")
    assert replay.check_fresh(scope)["projected_seq"] == ledger.get_scope_version(scope)
    # No duplicate mappings and no duplicate active dagmem records.
    mappings = replay.event_mapping_rows(*scope[:2])
    assert len(mappings) == len(events)
    assert len({row["event_id"] for row in mappings}) == len(events)
    store = replay.store_path(*scope[:2])
    assert store is not None
    backend = StubDagmemBackend(store)
    export = backend.export()
    created_records = {e.record_id for e in events if e.kind in ("record_added", "record_superseded")}
    assert len(export["nodes"]) == len(created_records) == 4
    replay_snapshot = replay.collection_snapshot(scope)

    # Crash after local state persistence but before ledger ack: replay must
    # not re-issue the dagmem write.
    ledger2 = Ledger(tmp_path / "ledger2")
    lease2 = ledger2.acquire_lease(*scope, "writer2", ttl_seconds=3600.0)
    token2 = lease2.to_token()
    ledger2.initialize_budget(token2, amount=0, idempotency_key="init2", expected_version=0)
    ids2 = []
    for event in events:
        ids2.append(record_memory_event(ledger2, token2, event).event.event_id)

    def crash_ack_hook(point: str, info: dict[str, Any]) -> None:
        if point == "after_local_state_before_ack" and info.get("event_id") == ids2[2]:
            raise CrashInjected(point)

    p2 = DagmemProjector(
        ledger2,
        tmp_path / "proj-crash2",
        backend_factory=stub_backend_factory,
        projector_name="proj-crash2",
    )
    with pytest.raises(CrashInjected):
        p2.project_pending(fault_hook=crash_ack_hook)
    p2.close()
    p2 = DagmemProjector(
        ledger2,
        tmp_path / "proj-crash2",
        backend_factory=stub_backend_factory,
        projector_name="proj-crash2",
    )
    report2 = p2.project_pending()
    assert report2["reconciled_events"] == []
    nodes_after = StubDagmemBackend(p2.store_path(*scope[:2])).export()["nodes"]
    assert len(nodes_after) == len(export["nodes"])
    # Final logical result equals a completely clean projection.
    clean = DagmemProjector(
        ledger2,
        tmp_path / "proj-clean",
        backend_factory=stub_backend_factory,
        projector_name="proj-clean",
    )
    clean.project_pending()
    clean_snapshot = clean.collection_snapshot(scope)
    assert p2.collection_snapshot(scope)["snapshot_digest"] == clean_snapshot["snapshot_digest"]
    assert replay_snapshot["active_records"] == clean_snapshot["active_records"]
    assert replay_snapshot["recheck_set"] == clean_snapshot["recheck_set"]
    for proj in (replay, p2, clean):
        proj.close()
    ledger.close()
    ledger2.close()


# ---------------------------------------------------------------------------
# Unified arms, ablation scoring and stub-backed dagmem arm
# ---------------------------------------------------------------------------


def test_unified_arm_interface_no_memory_flat_log_and_stub_dagmem(tmp_path: Path) -> None:
    reset_stub_stores()
    ledger = Ledger(tmp_path / "ledger")
    scope = ("exp-arms", "main", "ep")
    lease = ledger.acquire_lease(*scope, "writer", ttl_seconds=3600.0)
    token = lease.to_token()
    ledger.initialize_budget(token, amount=0, idempotency_key="init", expected_version=0)
    events = _projection_events()
    for event in events:
        record_memory_event(ledger, token, event)
    projector = DagmemProjector(
        ledger,
        tmp_path / "proj",
        backend_factory=stub_backend_factory,
        projector_name="arms-proj",
    )
    arms: list[MemoryArm] = [
        NoMemoryArm(ledger, scope),
        FlatLogArm(ledger, scope),
        DagmemArm(ledger, scope, projector),
    ]
    results = {}
    for arm in arms:
        results[arm.name] = arm.run_scenario(
            "sc", "manual", ("upstream alpha", "downstream alpha"),
            limit=4, budget_chars=400,
        )
    assert set(results) == {"no-memory", "flat-log", "dagmem"}
    no_mem = results["no-memory"]
    assert no_mem.proposed == [] and no_mem.accesses == 0
    assert no_mem.injected_context_tokens == 0 and no_mem.tool_output_tokens == 0
    flat = results["flat-log"]
    assert flat.accesses > 0
    assert "D" in flat.proposed  # one-hop declared-revoke detection
    dag = results["dagmem"]
    assert dag.accesses > 0 and dag.cli_calls == dag.accesses  # stub counts as backend call
    truth = reference_truth(events)
    assert set(dag.proposed) == truth
    assert dag.advisory is not None
    for result in results.values():
        assert isinstance(result.injected_context_tokens, int)
        assert isinstance(result.latency_ms, float) and result.latency_ms >= 0.0
    assert deterministic_tokens("") == 0
    assert deterministic_tokens("abcd") == 1
    assert deterministic_tokens("abcde") == 2
    projector.close()
    ledger.close()


def test_ablation_runner_scoring_csv_markdown_with_stub_backend(tmp_path: Path) -> None:
    reset_stub_stores()
    assert score_proposals({"a", "b"}, {"b", "c"}) == {
        "truth_total": 2,
        "proposed_total": 2,
        "true_positives": 1,
        "false_positives": 1,
        "false_negatives": 1,
        "missed_recheck_rate": 0.5,
        "recheck_recall": 0.5,
        "recheck_precision": 0.5,
        "mischange_rate": 0.5,
    }
    scenarios = generate_scenarios(seed=99, count=6)
    results = run_ablation(
        scenarios,
        truth_provider,
        work_dir=tmp_path / "ablation",
        backend_factory=stub_backend_factory,
        projector_name="ablation-stub",
    )
    assert results["scenario_count"] == 6
    assert set(results["arms"]) == set(ARM_NAMES)
    assert results["arms"]["no-memory"]["recheck_recall"] == 0.0
    assert results["arms"]["no-memory"]["missed_recheck_rate"] == 1.0
    # The stub backend exposes only native review/effective status; the dagmem
    # arm must report those honest native metrics (no Python oracle injection).
    assert 0.0 < results["arms"]["dagmem"]["recheck_recall"] < 1.0
    assert results["arms"]["dagmem"]["missed_recheck_rate"] > 0.0
    assert results["arms"]["dagmem"]["recheck_precision"] < 1.0
    assert results["arms"]["dagmem"]["mischange_rate"] > 0.0
    assert results["arms"]["flat-log"]["recheck_recall"] < 1.0
    assert results["arms"]["flat-log"]["access_total"] > 0
    assert results["arms"]["dagmem"]["access_total"] > 0
    for scenario_result in results["per_scenario"]:
        dag = scenario_result["arms"]["dagmem"]
        assert dag["proposed"] == dag["advisory"]
        assert set(dag["proposed"]) == set(dag["details"]["native_suggested"])
    assert set(results["by_category"]) == {s.category for s in scenarios}
    assert results["per_scenario"][0]["truth_recheck"]
    csv_path = tmp_path / "summary.csv"
    write_summary_csv(results, csv_path)
    text = csv_path.read_text(encoding="utf-8")
    assert "dagmem" in text and "no-memory" in text and "flat-log" in text
    assert "category" in text and "multihop" in text
    table = render_markdown_table(results)
    assert "| Arm |" in table and "`dagmem`" in table


# ---------------------------------------------------------------------------
# Simulated CLI contract boundary (NOT the real binary)
# ---------------------------------------------------------------------------


def _make_fake_cli(tmp_path: Path) -> Path:
    script = tmp_path / "fake_dagmem.py"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys, time\n"
        "mode = os.environ.get('FAKE_MODE', '')\n"
        "args = sys.argv[1:]\n"
        "if '--version' in args:\n"
        "    print('dagmem 9.9.9-fake')\n"
        "    sys.exit(0)\n"
        "if mode == 'timeout':\n"
        "    time.sleep(5)\n"
        "if mode == 'init_ok':\n"
        "    print(json.dumps({'store': args[1] if '--store' in args else '', 'branch': 'main', 'core_version': 'fake'}))\n"
        "    sys.exit(0)\n"
        "if mode == 'missing_key':\n"
        "    print(json.dumps({'store': 'x'}))\n"
        "    sys.exit(0)\n"
        "if mode == 'malformed':\n"
        "    print('not-json')\n"
        "    sys.exit(0)\n"
        "if mode == 'error2':\n"
        "    print(json.dumps({'error': {'code': 'invalid_argument', 'message': 'bad arg'}}))\n"
        "    sys.exit(2)\n"
        "if mode == 'exit3':\n"
        "    print('boom', file=sys.stderr)\n"
        "    sys.exit(3)\n"
        "print(json.dumps({'results': []}))\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


def test_simulated_cli_contract_boundaries_and_missing_binary(tmp_path: Path) -> None:
    fake = _make_fake_cli(tmp_path)
    client_ok = DagmemClient(fake, tmp_path / "store", env={"FAKE_MODE": "init_ok"})
    parsed = client_ok.init()
    assert parsed["branch"] == "main" and parsed["core_version"] == "fake"

    with pytest.raises(DagmemCliError) as exc_missing:
        DagmemClient(fake, tmp_path / "store", env={"FAKE_MODE": "missing_key"}).init()
    assert exc_missing.value.code == "contract_mismatch"

    with pytest.raises(DagmemCliError) as exc_malformed:
        DagmemClient(fake, tmp_path / "store", env={"FAKE_MODE": "malformed"}).init()
    assert exc_malformed.value.code == "invalid_json"

    with pytest.raises(DagmemCliError) as exc_err2:
        DagmemClient(fake, tmp_path / "store", env={"FAKE_MODE": "error2"}).search(
            session="s", query="q"
        )
    assert exc_err2.value.code == "invalid_argument"
    assert exc_err2.value.exit_code == 2

    with pytest.raises(DagmemCliError) as exc_exit3:
        DagmemClient(fake, tmp_path / "store", env={"FAKE_MODE": "exit3"}).init()
    assert exc_exit3.value.exit_code == 3

    with pytest.raises(DagmemCliError) as exc_timeout:
        DagmemClient(fake, tmp_path / "store", timeout=0.1, env={"FAKE_MODE": "timeout"}).init()
    assert exc_timeout.value.code == "timeout"

    # resolve_dagmem_bin fails explicitly when env missing / missing file / not executable.
    old = os.environ.pop("RECHECK_DAGMEM_BIN", None)
    try:
        with pytest.raises(ProtocolError) as exc_env:
            resolve_dagmem_bin()
        assert exc_env.value.code == ProtocolErrorCode.DAGMEM_UNAVAILABLE
        os.environ["RECHECK_DAGMEM_BIN"] = str(tmp_path / "missing-bin")
        with pytest.raises(ProtocolError) as exc_missing_file:
            resolve_dagmem_bin()
        assert exc_missing_file.value.code == ProtocolErrorCode.DAGMEM_UNAVAILABLE
        plain = tmp_path / "plain.txt"
        plain.write_text("x", encoding="utf-8")
        os.environ["RECHECK_DAGMEM_BIN"] = str(plain)
        with pytest.raises(ProtocolError) as exc_not_exec:
            resolve_dagmem_bin()
        assert exc_not_exec.value.code == ProtocolErrorCode.DAGMEM_UNAVAILABLE
    finally:
        os.environ.pop("RECHECK_DAGMEM_BIN", None)
        if old is not None:
            os.environ["RECHECK_DAGMEM_BIN"] = old

    # Contract suite refuses a non-real fake binary (never reports real pass).
    with pytest.raises(DagmemCliError):
        run_cli_contract_suite(fake, tmp_path / "fake-contract")


# ---------------------------------------------------------------------------
# Multi-episode isolation and status-set crash replay regressions
# ---------------------------------------------------------------------------


def _init_scope_budget(ledger: Ledger, scope: tuple[str, str, str], label: str):
    lease = ledger.acquire_lease(*scope, f"writer-{label}", ttl_seconds=3600.0)
    token = lease.to_token()
    ledger.initialize_budget(
        token, amount=0, idempotency_key=f"init-multi-{label}", expected_version=0
    )
    return token


def test_projector_isolates_episodes_with_same_branch_and_record_id(tmp_path: Path) -> None:
    reset_stub_stores()
    ledger = Ledger(tmp_path / "ledger")
    ep1 = ("exp-multi", "main", "ep-1")
    ep2 = ("exp-multi", "main", "ep-2")
    token1 = _init_scope_budget(ledger, ep1, "ep1")
    ep1_events = [
        _event(1, "record_added", record_id="E1", record_type="evidence",
               text="episode one alpha evidence", scope=SCOPE_A),
        _event(2, "record_added", record_id="D", record_type="claim",
               text="episode one alpha downstream", scope=SCOPE_A, verified_inputs=("E1",)),
    ]
    for event in ep1_events:
        record_memory_event(ledger, token1, event)

    projector = DagmemProjector(
        ledger,
        tmp_path / "projector",
        backend_factory=stub_backend_factory,
        projector_name="multi-episode-proj",
    )
    projector.project_pending()
    ep1_initial = projector.collection_snapshot(ep1)
    ep1_store = projector.store_path(*ep1)
    assert ep1_store is not None
    assert ep1_initial["validity"]["E1"]["validity"] == "valid"

    # Create ep-2 after ep-1 is projected; ep-2 must have exact watermark 0.
    token2 = _init_scope_budget(ledger, ep2, "ep2")
    ep2_events = [
        _event(1, "record_added", record_id="E1", record_type="evidence",
               text="episode two beta evidence", scope=SCOPE_B),
        _event(2, "record_added", record_id="D", record_type="claim",
               text="episode two beta downstream", scope=SCOPE_B, verified_inputs=("E1",)),
    ]
    for event in ep2_events:
        record_memory_event(ledger, token2, event)

    assert projector.projected_seq(ep2) == 0
    assert projector.projected_seq(ep1) > 0
    with pytest.raises(ProtocolError) as lag_exc:
        projector.collection_snapshot(ep2)
    assert lag_exc.value.code == ProtocolErrorCode.PROJECTION_LAG

    projector.project_pending()
    ep2_initial = projector.collection_snapshot(ep2)
    ep2_store = projector.store_path(*ep2)
    assert ep2_store is not None and ep2_store != ep1_store
    assert ep2_initial["validity"]["E1"]["validity"] == "valid"
    ep1_mappings = projector.event_mapping_rows(*ep1)
    ep2_mappings = projector.event_mapping_rows(*ep2)
    assert len(ep1_mappings) == 2 and len(ep2_mappings) == 2
    assert {r["dagmem_id"] for r in ep1_mappings}.isdisjoint(
        {r["dagmem_id"] for r in ep2_mappings}
    )

    # Revoke E1 in ep-1; ep-2 must stay clean and valid.
    record_memory_event(
        ledger, token1,
        _event(3, "record_revoked", record_id="E1", reason="ep1 revoke"),
    )
    projector.project_pending()
    ep1_revoked = projector.collection_snapshot(ep1)
    ep2_after = projector.collection_snapshot(ep2)
    assert ep1_revoked["validity"]["E1"]["validity"] == "revoked"
    assert ep1_revoked["recheck_set"] == ["D"]
    assert ep2_after["validity"]["E1"]["validity"] == "valid"
    assert ep2_after["validity"]["D"]["validity"] == "valid"
    assert ep2_after["recheck_set"] == []

    # Revoke E1 in ep-2; ep-2 rechecks independently, ep-1 unchanged.
    record_memory_event(
        ledger, token2,
        _event(3, "record_revoked", record_id="E1", reason="ep2 revoke"),
    )
    projector.project_pending()
    ep2_revoked = projector.collection_snapshot(ep2)
    assert ep2_revoked["validity"]["E1"]["validity"] == "revoked"
    assert ep2_revoked["recheck_set"] == ["D"]
    assert projector.collection_snapshot(ep1)["recheck_set"] == ["D"]
    projector.close()
    ledger.close()


def test_outbox_crash_replay_status_set_reconciles_and_validates(tmp_path: Path) -> None:
    reset_stub_stores()
    ledger = Ledger(tmp_path / "ledger")
    scope = ("exp-status-crash", "main", "ep")
    token = _init_scope_budget(ledger, scope, "status")
    events = [
        _event(1, "record_added", record_id="U", record_type="evidence",
               text="status crash upstream", scope=SCOPE_A),
        _event(2, "record_added", record_id="D", record_type="claim",
               text="status crash downstream", scope=SCOPE_A, verified_inputs=("U",)),
        _event(3, "record_revoked", record_id="U", reason="status crash revoke"),
    ]
    event_ids = [record_memory_event(ledger, token, e).event.event_id for e in events]
    revoke_event_id = event_ids[2]

    def crash_hook(point: str, info: dict[str, Any]) -> None:
        if point == "after_dagmem_apply" and info.get("event_id") == revoke_event_id:
            raise CrashInjected(point)

    projector = DagmemProjector(
        ledger,
        tmp_path / "proj-status",
        backend_factory=stub_backend_factory,
        projector_name="proj-status",
    )
    with pytest.raises(CrashInjected):
        projector.project_pending(fault_hook=crash_hook)
    with pytest.raises(ProtocolError) as lag_exc:
        projector.collection_snapshot(scope)
    assert lag_exc.value.code == ProtocolErrorCode.PROJECTION_LAG
    projector.close()

    replay = DagmemProjector(
        ledger,
        tmp_path / "proj-status",
        backend_factory=stub_backend_factory,
        projector_name="proj-status",
    )
    report = replay.project_pending()
    assert revoke_event_id in report["reconciled_events"]
    mappings = replay.event_mapping_rows(*scope)
    revoke_rows = [row for row in mappings if row["event_id"] == revoke_event_id]
    assert len(revoke_rows) == 1
    assert revoke_rows[0]["memory_kind"] == "record_revoked"
    u_row = next(row for row in mappings if row["logical_record_id"] == "U"
                 and row["memory_kind"] == "record_added")
    assert revoke_rows[0]["dagmem_target_id"] == u_row["dagmem_id"]
    snapshot = replay.collection_snapshot(scope)
    assert snapshot["validity"]["U"]["validity"] == "revoked"
    assert snapshot["recheck_set"] == ["D"]
    replay.close()

    clean = DagmemProjector(
        ledger,
        tmp_path / "proj-status-clean",
        backend_factory=stub_backend_factory,
        projector_name="proj-status-clean",
    )
    clean.project_pending()
    clean_snapshot = clean.collection_snapshot(scope)
    assert snapshot["snapshot_digest"] == clean_snapshot["snapshot_digest"]
    clean.close()
    ledger.close()

    # Mismatch between the orphaned status state and the replayed event must
    # raise PROJECTION_STATE_CORRUPT instead of trusting the orphan commit.
    ledger2 = Ledger(tmp_path / "ledger-corrupt")
    scope2 = ("exp-status-corrupt", "main", "ep")
    token2 = _init_scope_budget(ledger2, scope2, "corrupt")
    corrupt_events = [
        _event(1, "record_added", record_id="U", record_type="evidence",
               text="corrupt upstream", scope=SCOPE_A),
        _event(2, "record_revoked", record_id="U", reason="corrupt revoke"),
    ]
    corrupt_ids = [
        record_memory_event(ledger2, token2, e).event.event_id for e in corrupt_events
    ]
    corrupt_revoke_id = corrupt_ids[1]

    def corrupt_hook(point: str, info: dict[str, Any]) -> None:
        if point == "after_dagmem_apply" and info.get("event_id") == corrupt_revoke_id:
            raise CrashInjected(point)

    corrupt_proj = DagmemProjector(
        ledger2,
        tmp_path / "proj-corrupt",
        backend_factory=stub_backend_factory,
        projector_name="proj-corrupt",
    )
    with pytest.raises(CrashInjected):
        corrupt_proj.project_pending(fault_hook=corrupt_hook)
    store = corrupt_proj.store_path(*scope2)
    assert store is not None
    u_mapping = next(
        row for row in corrupt_proj.event_mapping_rows(*scope2)
        if row["logical_record_id"] == "U" and row["memory_kind"] == "record_added"
    )
    # Tamper the orphaned dagmem explicit status so it no longer matches.
    StubDagmemBackend(store).data["explicit"][u_mapping["dagmem_id"]] = "confirmed"
    corrupt_proj.close()
    with pytest.raises(ProtocolError) as corrupt_exc:
        DagmemProjector(
            ledger2,
            tmp_path / "proj-corrupt",
            backend_factory=stub_backend_factory,
            projector_name="proj-corrupt",
        ).project_pending()
    assert corrupt_exc.value.code == ProtocolErrorCode.PROJECTION_STATE_CORRUPT
    ledger2.close()

