"""P4.1 real-dagmem verification helpers shared by tests and the evidence runner."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

from recheck.core import Ledger
from recheck.memory import (
    DAGMEM_ENV_VAR,
    DagmemClient,
    DagmemProjector,
    MemoryEvent,
    collect_binary_manifest,
    record_memory_event,
    rebuild_projector,
)
from recheck.protocol import ProtocolError, ProtocolErrorCode

WORKER = Path(__file__).resolve().parent / "helpers" / "dagmem_projection_worker.py"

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
SCOPE_M1 = {
    "domain": "software",
    "source_id": "modA",
    "instrument_id": None,
    "is_complete": True,
}
SCOPE_M2 = {
    "domain": "software",
    "source_id": "modB",
    "instrument_id": None,
    "is_complete": True,
}
SHARED_TEMPLATE = (
    "This version preserves the shared laboratory measurement reporting template sentence "
    "across all protocol revisions without change"
)


def _ev(seq: int, event_id: str, kind: str, **kwargs: Any) -> MemoryEvent:
    return MemoryEvent(seq=seq, event_id=event_id, kind=kind, **kwargs)


def setup_scope_ledger(
    root: Path,
    scopes: dict[str, tuple[str, str, str]],
) -> tuple[Ledger, dict[str, Any]]:
    ledger = Ledger(root)
    tokens: dict[str, Any] = {}
    for label, scope in scopes.items():
        lease = ledger.acquire_lease(*scope, f"p41-writer-{label}", ttl_seconds=7200.0)
        token = lease.to_token()
        tokens[label] = token
        ledger.initialize_budget(
            token,
            amount=0,
            idempotency_key=f"p41-budget-init-{label}",
            expected_version=0,
        )
    return ledger, tokens


def write_events(ledger: Ledger, token: Any, events: list[MemoryEvent], prefix: str) -> list[str]:
    ids: list[str] = []
    for event in events:
        committed = record_memory_event(
            ledger,
            token,
            event,
            idempotency_key=f"{prefix}:{event.event_id}",
        )
        ids.append(committed.event.event_id)
    return ids


# ---------------------------------------------------------------------------
# Edge case 1: shared template misjudgment (E4 ancestor chain + guard)
# ---------------------------------------------------------------------------


def run_shared_template_case(binary: Path, work_dir: Path) -> dict[str, Any]:
    case_dir = work_dir / "shared_template"
    case_dir.mkdir(parents=True, exist_ok=True)
    store = case_dir / "native_probe_store"
    client = DagmemClient(binary, store)
    client.init()
    s1 = client.session_start(
        harness="p41-edge", model="edge-model", branch="main", read_check="strict", project="p41"
    )["session"]
    v1 = client.put(
        session=s1,
        record_type="evidence",
        body={"text": f"{SHARED_TEMPLATE} ancestor version one unique alpha measurement"},
    )["id"]
    v2_result = client.put(
        session=s1,
        record_type="evidence",
        body={"text": f"{SHARED_TEMPLATE} ancestor version two unique beta revised"},
        supersedes=v1,
    )
    v2 = v2_result["id"]
    v2_show = client.status_show(session=s1, record_id=v2)
    ancestor_chain = {
        "v1_id": v1,
        "v2_id": v2,
        "v2_promoted_inputs": v2_result["promoted_inputs"],
        "v2_declared_inputs": v2_result["declared_inputs"],
        "v2_effective": v2_show["effective"],
        "ancestor_text_not_promoted": v2_result["promoted_inputs"] == []
        and v2_result["declared_inputs"] == [],
        "v2_not_stale": v2_show["effective"] != "stale",
    }

    # Unrelated record sharing the same template in a strict session's seen set.
    u1 = client.put(
        session=s1,
        record_type="evidence",
        body={"text": f"{SHARED_TEMPLATE} unrelated record gamma measurement"},
    )["id"]
    s2 = client.session_start(
        harness="p41-edge", model="edge-model", branch="main", read_check="strict", project="p41"
    )["session"]
    client.get(session=s2, record_id=u1)
    u2_result = client.put(
        session=s2,
        record_type="claim",
        body={"text": f"{SHARED_TEMPLATE} unrelated record delta measurement"},
        seen=[u1],
    )
    u2 = u2_result["id"]
    promoted_text = [
        item for item in u2_result["promoted_inputs"]
        if item.get("id") == u1 and item.get("match") == "text" and item.get("from") == "seen"
    ]
    client.status_set(session=s2, record_id=u1, status="revoked", reason="edge probe revocation")
    u2_after = client.status_show(session=s2, record_id=u2)
    unrelated_native = {
        "u1_id": u1,
        "u2_id": u2,
        "u2_promoted_inputs": u2_result["promoted_inputs"],
        "u2_declared_inputs": u2_result["declared_inputs"],
        "text_promoted": bool(promoted_text),
        "u2_effective_after_u1_revoked": u2_after["effective"],
        "native_hazard_confirmed": bool(promoted_text)
        and u2_after["effective"] in ("suspect", "stale", "possibly_affected"),
    }

    # Projector guard: isolated projector write session performs no get/seen
    # reads, so unrelated shared-template text does not create a dependency.
    ledger, tokens = setup_scope_ledger(
        case_dir / "ledger", {"main": ("exp-tpl", "main", "ep")}
    )
    events = [
        _ev(1, "tpl-1", "record_added", record_id="tpl_v1", record_type="evidence",
            text=f"{SHARED_TEMPLATE} projector template version one gamma", scope=SCOPE_A),
        _ev(2, "tpl-2", "record_superseded", record_id="tpl_v2", record_type="evidence",
            text=f"{SHARED_TEMPLATE} projector template version two delta",
            scope=SCOPE_A, supersedes="tpl_v1"),
        _ev(3, "tpl-3", "record_added", record_id="unrel_a", record_type="evidence",
            text=f"{SHARED_TEMPLATE} projector unrelated alpha", scope=SCOPE_B),
        _ev(4, "tpl-4", "record_added", record_id="unrel_b", record_type="evidence",
            text=f"{SHARED_TEMPLATE} projector unrelated beta", scope=SCOPE_B),
        _ev(5, "tpl-5", "record_revoked", record_id="unrel_a", reason="unrelated retracted"),
    ]
    write_events(ledger, tokens["main"], events, "tpl")
    projector = DagmemProjector(
        ledger, case_dir / "projector", binary=binary, projector_name="p41-tpl-projector"
    )
    projector.project_pending()
    scope = ("exp-tpl", "main", "ep")
    snapshot = projector.collection_snapshot(scope)
    mappings = {row["logical_record_id"]: row["dagmem_id"] for row in projector.event_mapping_rows(*scope[:2])}
    probe_client = DagmemClient(binary, projector.store_path(*scope[:2]))
    probe_session = probe_client.session_start(
        harness="p41-probe", model="probe", branch="main", read_check="off", project="exp-tpl"
    )["session"]
    v2_get = probe_client.get(session=probe_session, record_id=mappings["tpl_v2"])
    unrel_b_get = probe_client.get(session=probe_session, record_id=mappings["unrel_b"])
    projector_guard = {
        "mappings": mappings,
        "tpl_v2_effective": snapshot["validity"]["tpl_v2"]["effective"],
        "tpl_v2_validity": snapshot["validity"]["tpl_v2"]["validity"],
        "tpl_v2_declared_inputs": v2_get["derivation"]["declared_inputs"],
        "unrel_b_effective": snapshot["validity"]["unrel_b"]["effective"],
        "unrel_b_validity": snapshot["validity"]["unrel_b"]["validity"],
        "unrel_b_declared_inputs": unrel_b_get["derivation"]["declared_inputs"],
        "unrel_a_revoked": snapshot["validity"]["unrel_a"]["effective"] == "revoked",
        "recheck_set": snapshot["recheck_set"],
        "guard_holds": (
            snapshot["validity"]["tpl_v2"]["effective"] == "valid"
            and v2_get["derivation"]["declared_inputs"] == []
            and snapshot["validity"]["unrel_b"]["effective"] == "valid"
            and unrel_b_get["derivation"]["declared_inputs"] == []
            and snapshot["recheck_set"] == []
        ),
    }
    projector.close()
    ledger.close()
    passed = (
        ancestor_chain["ancestor_text_not_promoted"]
        and ancestor_chain["v2_not_stale"]
        and unrelated_native["native_hazard_confirmed"]
        and projector_guard["guard_holds"]
    )
    return {
        "name": "shared_template_misjudgment",
        "passed": passed,
        "ancestor_chain_exception": ancestor_chain,
        "unrelated_template_interference": unrelated_native,
        "projector_guard": projector_guard,
    }


# ---------------------------------------------------------------------------
# Edge case 2: archive-then-revoke, dependency reachability, unarchive recompute
# ---------------------------------------------------------------------------


def run_archive_then_revoke_case(binary: Path, work_dir: Path) -> dict[str, Any]:
    case_dir = work_dir / "archive_revoke"
    case_dir.mkdir(parents=True, exist_ok=True)
    scope = ("exp-archive", "main", "ep")
    ledger, tokens = setup_scope_ledger(case_dir / "ledger", {"main": scope})
    token = tokens["main"]

    def event(seq: int, kind: str, **kwargs: Any) -> MemoryEvent:
        return _ev(seq, f"arch-{seq}", kind, **kwargs)

    base_events = [
        event(1, "record_added", record_id="U", record_type="evidence",
              text="archived upstream alpha unique", scope=SCOPE_A),
        event(2, "record_added", record_id="D", record_type="claim",
              text="downstream claim beta unique", scope=SCOPE_A, verified_inputs=("U",)),
    ]
    write_events(ledger, token, base_events, "arch-base")
    projector = DagmemProjector(
        ledger, case_dir / "projector", binary=binary, projector_name="p41-archive-projector"
    )
    projector.project_pending()
    stages: dict[str, Any] = {}

    def snapshot_stage(name: str) -> None:
        snap = projector.collection_snapshot(scope)
        native_effective = projector.native_status_snapshot(scope)["effective"]
        report = projector.recheck_report(scope)
        stages[name] = {
            "visibility": {rid: state["visibility"] for rid, state in snap["validity"].items()},
            "validity": {rid: state["validity"] for rid, state in snap["validity"].items()},
            "dagmem_effective": native_effective,
            "recheck_set": snap["recheck_set"],
            "native_review_ids": report["native_review_ids"],
            "required": report["required"],
        }

    snapshot_stage("initial")
    seq = 3
    write_events(ledger, token, [event(seq, "record_archived", record_id="U")], "arch-archive")
    seq += 1
    projector.project_pending()
    snap = projector.collection_snapshot(scope)
    search_default = projector.search(scope, "archived upstream alpha", limit=5)
    context_default = projector.context(scope, "archived upstream alpha", budget_chars=400)
    trace_up = projector.trace_logical(scope, "D", direction="up")
    stages["after_archive"] = {
        "visibility": {rid: state["visibility"] for rid, state in snap["validity"].items()},
        "validity": {rid: state["validity"] for rid, state in snap["validity"].items()},
        "dagmem_effective": projector.native_status_snapshot(scope)["effective"],
        "recheck_set": snap["recheck_set"],
        "default_search_returns_u": any(
            item["record_id"] == "U" for item in search_default["results"]
        ),
        "hidden_archived": search_default["hidden_archived"],
        "default_context_includes_u": "U" in context_default["included"],
        "trace_reaches_archived_u": any(
            node["record_id"] == "U" and node["visibility"] == "archived"
            for node in trace_up["nodes"]
        ),
        "archive_does_not_change_dagmem_effective": (
            projector.native_status_snapshot(scope)["effective"].get("U") == "valid"
        ),
    }
    write_events(ledger, token, [event(seq, "record_revoked", record_id="U", reason="archived upstream revoked")], "arch-revoke")
    seq += 1
    projector.project_pending()
    snapshot_stage("after_archive_then_revoke")
    snap_revoked = projector.collection_snapshot(scope)
    stages["after_archive_then_revoke"]["downstream_active"] = (
        snap_revoked["validity"]["D"]["visibility"] == "active"
    )
    write_events(ledger, token, [event(seq, "record_unarchived", record_id="U")], "arch-unarchive")
    seq += 1
    projector.project_pending()
    snapshot_stage("after_unarchive")
    snap_unarchived = projector.collection_snapshot(scope)
    stages["after_unarchive"]["unarchived_validity_recomputed"] = (
        snap_unarchived["validity"]["U"]["visibility"] == "active"
        and snap_unarchived["validity"]["U"]["validity"] == "revoked"
        and snap_unarchived["validity"]["U"]["effective"] == "revoked"
        and "D" in snap_unarchived["recheck_set"]
    )
    write_events(ledger, token, [event(seq, "record_confirmed", record_id="D")], "arch-confirm")
    seq += 1
    projector.project_pending()
    snapshot_stage("after_confirm_downstream")
    write_events(ledger, token, [event(seq, "record_revoked", record_id="U", reason="re-revoked")], "arch-rerevoke")
    seq += 1
    projector.project_pending()
    snapshot_stage("after_confirm_then_rerevoke")

    checks = {
        "initial_clean": stages["initial"]["recheck_set"] == [],
        "archived_hidden_from_default_search": not stages["after_archive"]["default_search_returns_u"],
        "archived_hidden_from_default_context": not stages["after_archive"]["default_context_includes_u"],
        "archived_reachable_along_dependency": stages["after_archive"]["trace_reaches_archived_u"],
        "archive_preserves_dagmem_validity": stages["after_archive"]["archive_does_not_change_dagmem_effective"],
        "revoke_archived_upstream_flags_active_downstream": (
            stages["after_archive_then_revoke"]["recheck_set"] == ["D"]
            and stages["after_archive_then_revoke"]["downstream_active"]
            and "D" in stages["after_archive_then_revoke"]["native_review_ids"]
        ),
        "unarchive_recomputes_current_validity": stages["after_unarchive"]["unarchived_validity_recomputed"],
        "confirm_clears_downstream": stages["after_confirm_downstream"]["recheck_set"] == [],
        "rerevoke_retriggers_downstream": stages["after_confirm_then_rerevoke"]["recheck_set"] == ["D"],
    }
    projector.close()
    ledger.close()
    return {
        "name": "archive_then_revoke",
        "passed": all(checks.values()),
        "checks": checks,
        "stages": stages,
    }


# ---------------------------------------------------------------------------
# Edge case 3: bad declared edge and missing edge injection
# ---------------------------------------------------------------------------


def run_bad_edge_and_missing_edge_case(binary: Path, work_dir: Path) -> dict[str, Any]:
    case_dir = work_dir / "bad_missing_edge"
    case_dir.mkdir(parents=True, exist_ok=True)
    scopes = {
        "bad": ("exp-bad-edge", "main", "ep"),
        "missing": ("exp-missing-edge", "main", "ep"),
    }
    ledger, tokens = setup_scope_ledger(case_dir / "ledger", scopes)
    bad_events = [
        _ev(1, "bad-1", "record_added", record_id="X", record_type="evidence",
            text="unrelated foreign node x", scope=SCOPE_M2),
        _ev(2, "bad-2", "record_added", record_id="V", record_type="evidence",
            text="verified local node v", scope=SCOPE_M1),
        _ev(3, "bad-3", "record_added", record_id="D", record_type="claim",
            text="claim with wrong declared edge", scope=SCOPE_M1,
            inputs=("X",), verified_inputs=("V",)),
        _ev(4, "bad-4", "record_revoked", record_id="X", reason="foreign node revoked"),
    ]
    missing_events = [
        _ev(1, "miss-1", "record_added", record_id="U", record_type="evidence",
            text="missing edge upstream source", scope=SCOPE_A),
        _ev(2, "miss-2", "record_added", record_id="C", record_type="claim",
            text="claim with missing real dependency", scope=SCOPE_A),
        _ev(3, "miss-3", "record_added", record_id="Z", record_type="evidence",
            text="unrelated valid node z", scope=SCOPE_B),
        _ev(4, "miss-4", "record_added", record_id="C2", record_type="claim",
            text="claim with declared-only edge cannot shrink scope", scope=SCOPE_A,
            inputs=("Z",)),
        _ev(5, "miss-5", "record_revoked", record_id="U", reason="upstream revoked"),
    ]
    write_events(ledger, tokens["bad"], bad_events, "bad")
    write_events(ledger, tokens["missing"], missing_events, "missing")
    projector = DagmemProjector(
        ledger, case_dir / "projector", binary=binary, projector_name="p41-edge-projector"
    )
    projector.project_pending()
    bad_report = projector.recheck_report(scopes["bad"])
    missing_report = projector.recheck_report(scopes["missing"])
    bad_snapshot = projector.collection_snapshot(scopes["bad"])
    missing_snapshot = projector.collection_snapshot(scopes["missing"])

    # Monotonicity check: independent required set with declared edges must
    # not be smaller than without the injected declared edge.
    from recheck.memory.independence import evaluate_independent_state

    without_declared = [
        _ev(1, "bad-1", "record_added", record_id="X", record_type="evidence",
            text="unrelated foreign node x", scope=SCOPE_M2),
        _ev(2, "bad-2", "record_added", record_id="V", record_type="evidence",
            text="verified local node v", scope=SCOPE_M1),
        _ev(3, "bad-3", "record_added", record_id="D", record_type="claim",
            text="claim with wrong declared edge", scope=SCOPE_M1,
            verified_inputs=("V",)),
        _ev(4, "bad-4", "record_revoked", record_id="X", reason="foreign node revoked"),
    ]
    baseline_required = set(evaluate_independent_state(without_declared).recheck_set)
    with_declared_required = set(evaluate_independent_state(bad_events).recheck_set)
    checks = {
        "bad_declared_edge_native_advisory_only": (
            "D" in bad_report["native_suggested"]
            and "D" in bad_report["native_extra_unvalidated"]
            and bad_report["required"] == []
            and bad_report["advisory"] is True
            and bad_snapshot["validity"]["D"]["effective"] == "suspect"
        ),
        "bad_declared_edge_never_shrinks_required": baseline_required <= with_declared_required,
        "missing_edge_native_misses": (
            "C" in missing_report["required"]
            and "C" in missing_report["native_missed"]
            and "C" not in missing_report["native_suggested"]
            and missing_snapshot["validity"]["C"]["effective"] == "valid"
        ),
        "missing_edge_conservative_scope_expansion": (
            "C" in missing_report["required"]
            and "C2" in missing_report["required"]
            and any(
                reason["kind"] == "coverage_gap" and reason["via"] == "scope"
                for reason in missing_report["required_reasons"]["C"]
            )
        ),
    }
    projector.close()
    ledger.close()
    return {
        "name": "bad_declared_edge_and_missing_edge",
        "passed": all(checks.values()),
        "checks": checks,
        "bad_declared_edge": {
            "required": bad_report["required"],
            "native_suggested": bad_report["native_suggested"],
            "native_extra_unvalidated": bad_report["native_extra_unvalidated"],
            "native_missed": bad_report["native_missed"],
            "advisory": bad_report["advisory"],
            "dagmem_effective_D": bad_snapshot["validity"]["D"]["effective"],
            "baseline_required": sorted(baseline_required),
        },
        "missing_edge": {
            "required": missing_report["required"],
            "required_reasons": missing_report["required_reasons"],
            "native_suggested": missing_report["native_suggested"],
            "native_missed": missing_report["native_missed"],
            "dagmem_effective": {
                rid: state["effective"] for rid, state in missing_snapshot["validity"].items()
            },
            "coverage_gaps_used": True,
        },
    }


# ---------------------------------------------------------------------------
# Branch isolation, watermark lag, crash replay suite
# ---------------------------------------------------------------------------


def run_branch_isolation_and_lag_suite(binary: Path, work_dir: Path) -> dict[str, Any]:
    case_dir = work_dir / "isolation_lag"
    case_dir.mkdir(parents=True, exist_ok=True)
    main_scope = ("exp-iso", "main", "ep")
    dev_scope = ("exp-iso", "dev", "ep")
    ledger, tokens = setup_scope_ledger(case_dir / "ledger", {"main": main_scope, "dev": dev_scope})
    main_events = [
        _ev(1, "iso-m1", "record_added", record_id="U", record_type="evidence",
            text="main branch upstream alpha", scope=SCOPE_A),
        _ev(2, "iso-m2", "record_added", record_id="D", record_type="claim",
            text="main branch downstream alpha", scope=SCOPE_A, verified_inputs=("U",)),
        _ev(3, "iso-m3", "record_revoked", record_id="U", reason="main revoke"),
    ]
    dev_events = [
        _ev(1, "iso-d1", "record_added", record_id="U", record_type="evidence",
            text="dev branch upstream beta", scope=SCOPE_B),
        _ev(2, "iso-d2", "record_added", record_id="D", record_type="claim",
            text="dev branch downstream beta", scope=SCOPE_B, verified_inputs=("U",)),
    ]
    write_events(ledger, tokens["main"], main_events, "iso-main")
    write_events(ledger, tokens["dev"], dev_events, "iso-dev")
    projector = DagmemProjector(
        ledger, case_dir / "projector", binary=binary, projector_name="p41-iso-projector"
    )
    first_report = projector.project_pending()
    main_snap = projector.collection_snapshot(main_scope)
    dev_snap = projector.collection_snapshot(dev_scope)
    main_store = projector.store_path(*main_scope[:2])
    dev_store = projector.store_path(*dev_scope[:2])
    isolation = {
        "separate_store_dirs": main_store != dev_store,
        "main_recheck": main_snap["recheck_set"],
        "dev_recheck": dev_snap["recheck_set"],
        "main_U_validity": main_snap["validity"]["U"]["validity"],
        "dev_U_validity": dev_snap["validity"]["U"]["validity"],
        "dev_U_effective": dev_snap["validity"]["U"]["effective"],
        "dev_D_effective": dev_snap["validity"]["D"]["effective"],
        "branch_isolation_holds": (
            main_store != dev_store
            and main_snap["recheck_set"] == ["D"]
            and dev_snap["recheck_set"] == []
            and main_snap["validity"]["U"]["validity"] == "revoked"
            and dev_snap["validity"]["U"]["validity"] == "valid"
            and dev_snap["validity"]["D"]["effective"] == "valid"
        ),
    }
    # Watermark lag: append a memory event without projecting and confirm the
    # guard rejects stale reads with RECHECK_E_PROJECTION_LAG.
    write_events(
        ledger,
        tokens["main"],
        [_ev(4, "iso-m4", "record_confirmed", record_id="D")],
        "iso-lag",
    )
    lag_error = None
    try:
        projector.collection_snapshot(main_scope)
    except ProtocolError as exc:
        lag_error = exc.code.value
    lag = {
        "error_code": lag_error,
        "expected": ProtocolErrorCode.PROJECTION_LAG.value,
        "guard_triggered": lag_error == ProtocolErrorCode.PROJECTION_LAG.value,
        "ledger_seq": ledger.get_scope_version(main_scope),
        "projected_before": projector.branch_watermark(*main_scope[:2]),
    }
    catchup = projector.project_pending()
    lag["projected_after"] = projector.branch_watermark(*main_scope[:2])
    lag["caught_up"] = projector.check_fresh(main_scope)["projected_seq"] == ledger.get_scope_version(main_scope)
    lag["after_catchup_recheck"] = projector.collection_snapshot(main_scope)["recheck_set"]
    projector.close()
    ledger.close()
    return {
        "name": "branch_isolation_and_projection_lag",
        "passed": isolation["branch_isolation_holds"] and lag["guard_triggered"] and lag["caught_up"],
        "first_projection": first_report,
        "isolation": isolation,
        "lag_guard": lag,
        "catchup": catchup,
    }


def _crash_round(
    binary: Path,
    case_dir: Path,
    *,
    label: str,
    crash_point: str,
    crash_event_index: int | None,
    events: list[MemoryEvent],
) -> dict[str, Any]:
    scope = ("exp-crash", "main", "ep")
    ledger_root = case_dir / f"ledger_{label}"
    ledger, tokens = setup_scope_ledger(ledger_root, {"main": scope})
    ids = write_events(ledger, tokens["main"], events, f"crash-{label}")
    crash_event_id = ids[crash_event_index] if crash_event_index is not None else None
    projector_dir = case_dir / f"projector_{label}"
    projector_name = f"p41-crash-{label}"
    spec = {
        "ledger_root": str(ledger_root),
        "projector_dir": str(projector_dir),
        "binary": str(binary),
        "projector_name": projector_name,
        "crash_point": crash_point,
        "crash_event_id": crash_event_id,
    }
    spec_path = case_dir / f"crash_spec_{label}.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(WORKER), str(spec_path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    crashed = proc.returncode == 137
    watermark_after_crash = ledger.get_projection_watermark(projector_name)
    lag_error = None
    with DagmemProjector(
        ledger, projector_dir, binary=binary, projector_name=projector_name
    ) as probe:
        try:
            probe.collection_snapshot(scope)
        except ProtocolError as exc:
            lag_error = exc.code.value

    replay = DagmemProjector(
        ledger, projector_dir, binary=binary, projector_name=projector_name
    )
    replay_report = replay.project_pending()
    snapshot_after_replay = replay.collection_snapshot(scope)
    mappings = replay.event_mapping_rows(scope[0], scope[1], scope[2])
    store = replay.store_path(scope[0], scope[1], scope[2])
    assert store is not None
    export_nodes = DagmemClient(binary, store).export()["nodes"]
    created_records = {e.record_id for e in events if e.kind in ("record_added", "record_superseded")}
    created_dagmem = {
        row["logical_record_id"]: row["dagmem_id"]
        for row in mappings
        if row["memory_kind"] in ("record_added", "record_superseded")
    }
    status_mappings = [
        {
            "event_id": row["event_id"],
            "logical_record_id": row["logical_record_id"],
            "memory_kind": row["memory_kind"],
            "dagmem_id": row["dagmem_id"],
            "dagmem_target_id": row["dagmem_target_id"],
            "target_matches_record": (
                row["dagmem_target_id"]
                == created_dagmem.get(row["logical_record_id"])
            ),
        }
        for row in mappings
        if row["memory_kind"] in ("record_revoked", "record_confirmed")
    ]
    replay.close()

    clean = DagmemProjector(
        ledger,
        case_dir / f"clean_{label}",
        binary=binary,
        projector_name=f"p41-clean-{label}",
    )
    clean.project_pending()
    clean_snapshot = clean.collection_snapshot(scope)
    clean.close()
    ledger_watermark_final = ledger.get_projection_watermark(projector_name)
    outbox_entries = ledger.fetch_outbox()
    max_outbox_id = outbox_entries[-1].outbox_id if outbox_entries else 0
    ledger.close()
    return {
        "label": label,
        "crash_point": crash_point,
        "crash_exit_code": proc.returncode,
        "crashed_as_expected": crashed,
        "ledger_watermark_after_crash": watermark_after_crash,
        "lag_error_after_crash": lag_error,
        "replay_report": replay_report,
        "reconciled": bool(replay_report["reconciled_events"]),
        "reconciled_events": list(replay_report["reconciled_events"]),
        "event_ids": ids,
        "status_mappings": status_mappings,
        "memory_event_count": len(events),
        "mapping_count": len(mappings),
        "unique_mappings": len({row["event_id"] for row in mappings}),
        "dagmem_node_count": len(export_nodes),
        "expected_node_count": len(created_records),
        "no_duplicate_active_mappings": (
            len(mappings) == len(events)
            and len({row["event_id"] for row in mappings}) == len(events)
            and len(export_nodes) == len(created_records)
        ),
        "ledger_watermark_final": ledger_watermark_final,
        "max_outbox_id": max_outbox_id,
        "watermark_caught_up": (
            ledger_watermark_final == max_outbox_id
            and snapshot_after_replay["projected_seq"] == snapshot_after_replay["ledger_seq"]
        ),
        "replay_snapshot_digest": snapshot_after_replay["snapshot_digest"],
        "clean_snapshot_digest": clean_snapshot["snapshot_digest"],
        "identical_to_clean": snapshot_after_replay["snapshot_digest"] == clean_snapshot["snapshot_digest"],
        "active_records_equal": snapshot_after_replay["active_records"] == clean_snapshot["active_records"],
        "archived_records_equal": snapshot_after_replay["archived_records"] == clean_snapshot["archived_records"],
        "validity_equal": snapshot_after_replay["validity"] == clean_snapshot["validity"],
        "recheck_set_equal": snapshot_after_replay["recheck_set"] == clean_snapshot["recheck_set"],
    }


def run_crash_replay_suite(binary: Path, work_dir: Path) -> dict[str, Any]:
    case_dir = work_dir / "crash_replay"
    case_dir.mkdir(parents=True, exist_ok=True)
    events = [
        _ev(1, "cr-1", "record_added", record_id="U", record_type="evidence",
            text="crash upstream alpha", scope=SCOPE_A),
        _ev(2, "cr-2", "record_added", record_id="D", record_type="claim",
            text="crash downstream alpha", scope=SCOPE_A, verified_inputs=("U",)),
        _ev(3, "cr-3", "record_added", record_id="R", record_type="evidence",
            text="crash revision beta", scope=SCOPE_A),
        _ev(4, "cr-4", "record_superseded", record_id="R2", record_type="evidence",
            text="crash revision beta v2", scope=SCOPE_A, supersedes="R"),
        _ev(5, "cr-5", "record_archived", record_id="U"),
        _ev(6, "cr-6", "record_revoked", record_id="U", reason="crash revoke"),
        _ev(7, "cr-7", "record_confirmed", record_id="D"),
        _ev(8, "cr-8", "record_revoked", record_id="U", reason="crash re-revoke"),
        _ev(9, "cr-9", "record_unarchived", record_id="U"),
    ]
    rounds = [
        _crash_round(
            binary, case_dir, label="after_dagmem_apply",
            crash_point="after_dagmem_apply", crash_event_index=1, events=events,
        ),
        _crash_round(
            binary, case_dir, label="after_local_state_before_ack",
            crash_point="after_local_state_before_ack", crash_event_index=2, events=events,
        ),
        _crash_round(
            binary, case_dir, label="before_dagmem_apply",
            crash_point="before_dagmem_apply", crash_event_index=3, events=events,
        ),
    ]
    passed = all(
        r["crashed_as_expected"]
        and r["lag_error_after_crash"] == ProtocolErrorCode.PROJECTION_LAG.value
        and r["no_duplicate_active_mappings"]
        and r["watermark_caught_up"]
        and r["identical_to_clean"]
        and r["validity_equal"]
        and r["recheck_set_equal"]
        for r in rounds
    )
    return {
        "name": "outbox_crash_replay",
        "passed": passed,
        "rounds": rounds,
    }


def run_status_crash_replay_case(binary: Path, work_dir: Path) -> dict[str, Any]:
    """Crash after a real dagmem ``status set`` for record_revoked and replay."""
    case_dir = work_dir / "status_crash_replay"
    case_dir.mkdir(parents=True, exist_ok=True)
    events = [
        _ev(1, "st-1", "record_added", record_id="U", record_type="evidence",
            text="status crash upstream alpha", scope=SCOPE_A),
        _ev(2, "st-2", "record_added", record_id="D", record_type="claim",
            text="status crash downstream alpha", scope=SCOPE_A, verified_inputs=("U",)),
        _ev(3, "st-3", "record_revoked", record_id="U", reason="status crash revoke"),
    ]
    round_result = _crash_round(
        binary,
        case_dir,
        label="status_revoke_after_dagmem_apply",
        crash_point="after_dagmem_apply",
        crash_event_index=2,
        events=events,
    )
    revoke_event_id = round_result["event_ids"][2]
    status_rows = round_result["status_mappings"]
    checks = {
        "crashed_exit_137": round_result["crashed_as_expected"] is True,
        "lag_after_crash": (
            round_result["lag_error_after_crash"]
            == ProtocolErrorCode.PROJECTION_LAG.value
        ),
        "reconciled_revoke_event": revoke_event_id in round_result["reconciled_events"],
        "no_duplicate_mappings": round_result["no_duplicate_active_mappings"] is True,
        "identical_to_clean": round_result["identical_to_clean"] is True,
        "validity_equal": round_result["validity_equal"] is True,
        "recheck_set_equal": round_result["recheck_set_equal"] is True,
        "watermark_caught_up": round_result["watermark_caught_up"] is True,
        "status_mapping_recorded": (
            len(status_rows) == 1
            and status_rows[0]["event_id"] == revoke_event_id
            and status_rows[0]["memory_kind"] == "record_revoked"
            and status_rows[0]["target_matches_record"] is True
        ),
    }
    return {
        "name": "status_set_crash_replay",
        "passed": all(checks.values()),
        "checks": checks,
        "crash_round": round_result,
    }


# ---------------------------------------------------------------------------
# >= 100 events rebuild equality + verify/reindex
# ---------------------------------------------------------------------------


def build_rebuild_event_stream() -> dict[str, list[MemoryEvent]]:
    """Deterministic >=100 event stream across two branches."""
    def branch_events(branch: str, count_k: int) -> list[MemoryEvent]:
        events: list[MemoryEvent] = []
        seq = 0

        def push(kind: str, **kwargs: Any) -> None:
            nonlocal seq
            seq += 1
            events.append(_ev(seq, f"rb-{branch}-{seq:04d}", kind, **kwargs))

        for k in range(count_k):
            scope = SCOPE_A if k % 2 == 0 else SCOPE_B
            text_base = (
                f"{SHARED_TEMPLATE} branch {branch} source{ k } measurement baseline alpha"
            )
            push("record_added", record_id=f"E{k}", record_type="evidence", text=text_base, scope=scope)
            push(
                "record_added",
                record_id=f"C{k}",
                record_type="claim",
                text=f"branch {branch} claim {k} derived from source{k} measurement",
                scope=scope,
                verified_inputs=(f"E{k}",),
            )
            push(
                "record_added",
                record_id=f"C2_{k}",
                record_type="claim",
                text=f"branch {branch} second hop claim {k} derived from claim {k}",
                scope=scope,
                verified_inputs=(f"C{k}",),
            )
            if k % 2 == 0:
                push(
                    "record_superseded",
                    record_id=f"E{k}_v2",
                    record_type="evidence",
                    text=f"{SHARED_TEMPLATE} branch {branch} source{k} revised measurement v2",
                    scope=scope,
                    supersedes=f"E{k}",
                )
            if k % 3 == 0:
                push("record_revoked", record_id=f"E{k}", reason=f"branch {branch} revoke {k}")
                push("record_confirmed", record_id=f"C{k}")
                push("record_revoked", record_id=f"E{k}", reason=f"branch {branch} re-revoke {k}")
            if k % 4 == 0:
                push("record_archived", record_id=f"E{k}")
            elif k % 4 == 1:
                push("record_archived", record_id=f"E{k}")
                push("record_unarchived", record_id=f"E{k}")
        return events

    return {
        "main": branch_events("main", 10),
        "dev": branch_events("dev", 10),
    }


def run_rebuild_100_events_case(binary: Path, work_dir: Path) -> dict[str, Any]:
    case_dir = work_dir / "rebuild_100"
    case_dir.mkdir(parents=True, exist_ok=True)
    streams = build_rebuild_event_stream()
    scopes = {
        branch: ("exp-rebuild", branch, "ep")
        for branch in streams
    }
    ledger_root = case_dir / "ledger"
    ledger, tokens = setup_scope_ledger(ledger_root, scopes)
    total_events = 0
    for branch, events in streams.items():
        write_events(ledger, tokens[branch], events, f"rebuild-{branch}")
        total_events += len(events)
    assert total_events >= 100

    projector_dir = case_dir / "projector"
    projector = DagmemProjector(
        ledger, projector_dir, binary=binary, projector_name="p41-rebuild-projector-v1"
    )
    projection_report = projector.project_pending()
    before: dict[str, Any] = {}
    verify_before: dict[str, Any] = {}
    reindex_checks: dict[str, Any] = {}
    stores: dict[str, Path] = {}
    for branch, scope in scopes.items():
        snapshot = projector.collection_snapshot(scope)
        store_path = projector.store_path(*scope[:2])
        assert store_path is not None
        stores[branch] = store_path
        before[branch] = snapshot
        verify_before[branch] = projector.verify_store(*scope[:2])
        client = DagmemClient(binary, store_path)
        probe_session = client.session_start(
            harness="p41-reindex", model="probe", branch="main",
            read_check="off", project="exp-rebuild",
        )["session"]
        export_before = client.export()
        search_before = client.search(
            session=probe_session, query="measurement baseline alpha", limit=10
        )
        review_before = client.review(session=probe_session)
        index_dir = store_path / "index"
        index_existed = index_dir.exists()
        if index_dir.exists():
            shutil.rmtree(index_dir)
        reindex_result = client.reindex()
        export_after = client.export()
        search_after = client.search(
            session=probe_session, query="measurement baseline alpha", limit=10
        )
        review_after = client.review(session=probe_session)
        verify_after = client.verify()
        reindex_checks[branch] = {
            "index_existed_before_delete": index_existed,
            "reindex_result": reindex_result,
            "verify_after_reindex": verify_after,
            "export_identical_after_reindex": export_before == export_after,
            "search_identical_after_reindex": search_before == search_after,
            "review_identical_after_reindex": review_before == review_after,
        }
    projector.close()
    ledger.close()

    # Completely delete projector base dir (dagmem stores, indexes, projector
    # state) and rebuild from authoritative P1.1 ledger events only.
    shutil.rmtree(projector_dir)
    ledger = Ledger(ledger_root)
    rebound, rebuild_report = rebuild_projector(
        ledger,
        projector_dir,
        binary=binary,
        rebuild_projector_name="p41-rebuild-projector-v2-from-ledger",
    )
    after: dict[str, Any] = {}
    verify_after_rebuild: dict[str, Any] = {}
    comparisons: dict[str, Any] = {}
    for branch, scope in scopes.items():
        snapshot = rebound.collection_snapshot(scope)
        after[branch] = snapshot
        verify_after_rebuild[branch] = rebound.verify_store(*scope[:2])
        comparisons[branch] = {
            "active_records_equal": before[branch]["active_records"] == snapshot["active_records"],
            "archived_records_equal": before[branch]["archived_records"] == snapshot["archived_records"],
            "valid_records_equal": before[branch]["valid_records"] == snapshot["valid_records"],
            "validity_equal": before[branch]["validity"] == snapshot["validity"],
            "visibility_table_equal": (
                before[branch]["visibility_table"] == snapshot["visibility_table"]
            ),
            "native_effective_equal": (
                before[branch]["native_effective"] == snapshot["native_effective"]
            ),
            "native_review_ids_equal": (
                before[branch]["native_review_ids"] == snapshot["native_review_ids"]
            ),
            "native_effective_nonvalid_equal": (
                before[branch]["native_effective_nonvalid"]
                == snapshot["native_effective_nonvalid"]
            ),
            "native_suggested_equal": (
                before[branch]["native_suggested"] == snapshot["native_suggested"]
            ),
            "graph_edges_equal": (
                before[branch]["graph_edges"] == snapshot["graph_edges"]
            ),
            "recheck_set_equal": before[branch]["recheck_set"] == snapshot["recheck_set"],
            "recheck_reasons_equal": before[branch]["recheck_reasons"] == snapshot["recheck_reasons"],
            "records_metadata_equal": before[branch]["records"] == snapshot["records"],
            "snapshot_digest_equal": before[branch]["snapshot_digest"] == snapshot["snapshot_digest"],
            "before_digest": before[branch]["snapshot_digest"],
            "after_digest": snapshot["snapshot_digest"],
            "active_count": len(snapshot["active_records"]),
            "archived_count": len(snapshot["archived_records"]),
            "validity_count": len(snapshot["validity"]),
            "recheck_count": len(snapshot["recheck_set"]),
            "native_review_count": len(snapshot["native_review_ids"]),
            "native_suggested_count": len(snapshot["native_suggested"]),
            "graph_edge_counts": {
                rel: len(items) for rel, items in snapshot["graph_edges"].items()
            },
        }
    rebound.close()
    ledger.close()

    checks = {
        "event_count_at_least_100": total_events >= 100,
        "all_branches_have_records": all(len(s["active_records"]) > 0 for s in before.values()),
        "all_verify_ok": all(v.get("ok") is True and v.get("corrupt") == [] for v in verify_before.values())
        and all(v.get("ok") is True and v.get("corrupt") == [] for v in verify_after_rebuild.values()),
        "reindex_identical": all(
            item["reindex_result"].get("ok") is True
            and item["export_identical_after_reindex"]
            and item["search_identical_after_reindex"]
            and item["review_identical_after_reindex"]
            for item in reindex_checks.values()
        ),
        "rebuild_native_review_equal": all(
            comp["native_review_ids_equal"]
            and comp["native_effective_nonvalid_equal"]
            and comp["native_suggested_equal"]
            for comp in comparisons.values()
        ),
        "rebuild_graph_edges_equal": all(
            comp["graph_edges_equal"] for comp in comparisons.values()
        ),
        "rebuild_native_effective_equal": all(
            comp["native_effective_equal"] for comp in comparisons.values()
        ),
        "rebuild_visibility_table_equal": all(
            comp["visibility_table_equal"] for comp in comparisons.values()
        ),
        "rebuild_equal_100_percent": all(
            comp["active_records_equal"]
            and comp["archived_records_equal"]
            and comp["valid_records_equal"]
            and comp["validity_equal"]
            and comp["visibility_table_equal"]
            and comp["native_effective_equal"]
            and comp["native_review_ids_equal"]
            and comp["native_effective_nonvalid_equal"]
            and comp["native_suggested_equal"]
            and comp["graph_edges_equal"]
            and comp["recheck_set_equal"]
            and comp["recheck_reasons_equal"]
            and comp["records_metadata_equal"]
            and comp["snapshot_digest_equal"]
            for comp in comparisons.values()
        ),
    }
    return {
        "name": "rebuild_100_events",
        "passed": all(checks.values()),
        "event_count": total_events,
        "branch_event_counts": {branch: len(events) for branch, events in streams.items()},
        "projection_report": projection_report,
        "rebuild_report": rebuild_report,
        "checks": checks,
        "verify_before": verify_before,
        "verify_after_rebuild": verify_after_rebuild,
        "reindex_checks": reindex_checks,
        "comparisons": comparisons,
        "before": before,
        "after": after,
    }


def run_multi_episode_isolation_case(binary: Path, work_dir: Path) -> dict[str, Any]:
    """Same (experiment, branch) with two independent episodes writing record_id E1."""
    case_dir = work_dir / "multi_episode"
    case_dir.mkdir(parents=True, exist_ok=True)
    ledger_root = case_dir / "ledger"
    ledger = Ledger(ledger_root)
    ep1_scope = ("exp-multi", "main", "ep-1")
    ep2_scope = ("exp-multi", "main", "ep-2")

    def annotate(scope: tuple[str, str, str], label: str) -> Any:
        lease = ledger.acquire_lease(*scope, f"p41-multi-{label}", ttl_seconds=7200.0)
        token = lease.to_token()
        ledger.initialize_budget(
            token,
            amount=0,
            idempotency_key=f"p41-multi-budget-{label}",
            expected_version=0,
        )
        return token

    token1 = annotate(ep1_scope, "ep1")
    ep1_events = [
        _ev(1, "multi-e1-1", "record_added", record_id="E1", record_type="evidence",
            text="episode one alpha evidence", scope=SCOPE_A),
        _ev(2, "multi-e1-2", "record_added", record_id="D", record_type="claim",
            text="episode one alpha downstream", scope=SCOPE_A, verified_inputs=("E1",)),
    ]
    write_events(ledger, token1, ep1_events, "multi-ep1")

    projector = DagmemProjector(
        ledger, case_dir / "projector", binary=binary,
        projector_name="p41-multi-episode-projector",
    )
    projector.project_pending()
    ep1_initial = projector.collection_snapshot(ep1_scope)

    # Only now create ep-2 in the same (experiment, branch). It is entirely
    # unprojected, so its projected_seq must be 0 and reads must fail with
    # RECHECK_E_PROJECTION_LAG rather than borrowing ep-1's watermark.
    token2 = annotate(ep2_scope, "ep2")
    ep2_events = [
        _ev(1, "multi-e2-1", "record_added", record_id="E1", record_type="evidence",
            text="episode two beta evidence", scope=SCOPE_B),
        _ev(2, "multi-e2-2", "record_added", record_id="D", record_type="claim",
            text="episode two beta downstream", scope=SCOPE_B, verified_inputs=("E1",)),
    ]
    write_events(ledger, token2, ep2_events, "multi-ep2")
    ep2_projected_before = projector.projected_seq(ep2_scope)
    ep1_projected_before = projector.projected_seq(ep1_scope)
    lag_error = None
    try:
        projector.collection_snapshot(ep2_scope)
    except ProtocolError as exc:
        lag_error = exc.code.value

    second_report = projector.project_pending()
    ep2_initial = projector.collection_snapshot(ep2_scope)
    store1 = projector.store_path(*ep1_scope)
    store2 = projector.store_path(*ep2_scope)
    ep1_mappings = projector.event_mapping_rows(*ep1_scope)
    ep2_mappings = projector.event_mapping_rows(*ep2_scope)

    # Revoking E1 in ep-1 must affect only ep-1's D, never ep-2.
    write_events(
        ledger, token1,
        [_ev(3, "multi-e1-3", "record_revoked", record_id="E1", reason="ep1 revoke")],
        "multi-ep1-revoke",
    )
    projector.project_pending()
    ep1_revoked = projector.collection_snapshot(ep1_scope)
    ep2_after_ep1_revoke = projector.collection_snapshot(ep2_scope)

    # Revoking E1 in ep-2 must affect only ep-2's D, never ep-1.
    write_events(
        ledger, token2,
        [_ev(3, "multi-e2-3", "record_revoked", record_id="E1", reason="ep2 revoke")],
        "multi-ep2-revoke",
    )
    projector.project_pending()
    ep1_after_ep2_revoke = projector.collection_snapshot(ep1_scope)
    ep2_revoked = projector.collection_snapshot(ep2_scope)

    checks = {
        "ep2_unprojected_seq_is_zero": ep2_projected_before == 0,
        "ep1_watermark_not_borrowed": ep1_projected_before > 0,
        "ep2_unprojected_raises_lag": (
            lag_error == ProtocolErrorCode.PROJECTION_LAG.value
        ),
        "separate_store_dirs": store1 is not None and store2 is not None and store1 != store2,
        "ep1_initial_valid": (
            ep1_initial["validity"]["E1"]["validity"] == "valid"
            and ep1_initial["validity"]["D"]["validity"] == "valid"
        ),
        "ep2_initial_valid": (
            ep2_initial["validity"]["E1"]["validity"] == "valid"
            and ep2_initial["validity"]["D"]["validity"] == "valid"
        ),
        "mappings_isolated": (
            len(ep1_mappings) == 2
            and len(ep2_mappings) == 2
            and {r["event_id"] for r in ep1_mappings}.isdisjoint(
                {r["event_id"] for r in ep2_mappings}
            )
            and {r["dagmem_id"] for r in ep1_mappings}.isdisjoint(
                {r["dagmem_id"] for r in ep2_mappings}
            )
        ),
        "ep1_revoke_isolated_to_ep1": (
            ep1_revoked["validity"]["E1"]["validity"] == "revoked"
            and ep1_revoked["recheck_set"] == ["D"]
            and ep2_after_ep1_revoke["validity"]["E1"]["validity"] == "valid"
            and ep2_after_ep1_revoke["validity"]["D"]["validity"] == "valid"
            and ep2_after_ep1_revoke["recheck_set"] == []
        ),
        "ep2_revoke_isolated_to_ep2": (
            ep2_revoked["validity"]["E1"]["validity"] == "revoked"
            and ep2_revoked["recheck_set"] == ["D"]
            and ep1_after_ep2_revoke["validity"]["E1"]["validity"] == "revoked"
            and ep1_after_ep2_revoke["recheck_set"] == ["D"]
        ),
    }
    projector.close()
    ledger.close()
    return {
        "name": "multi_episode_isolation",
        "passed": all(checks.values()),
        "checks": checks,
        "ep1_scope": list(ep1_scope),
        "ep2_scope": list(ep2_scope),
        "ep2_projected_seq_before": ep2_projected_before,
        "ep1_projected_seq_before": ep1_projected_before,
        "lag_error": lag_error,
        "second_projection_report": second_report,
        "ep1_store": str(store1) if store1 is not None else None,
        "ep2_store": str(store2) if store2 is not None else None,
    }


def manifest_for_evidence(binary: Path) -> dict[str, Any]:
    return collect_binary_manifest(binary, env_var=DAGMEM_ENV_VAR)


__all__ = [
    "SCOPE_A",
    "SCOPE_B",
    "SCOPE_M1",
    "SCOPE_M2",
    "build_rebuild_event_stream",
    "manifest_for_evidence",
    "run_archive_then_revoke_case",
    "run_bad_edge_and_missing_edge_case",
    "run_branch_isolation_and_lag_suite",
    "run_crash_replay_suite",
    "run_rebuild_100_events_case",
    "run_shared_template_case",
    "run_status_crash_replay_case",
    "run_multi_episode_isolation_case",
    "setup_scope_ledger",
    "write_events",
]
