"""P3.2 offline tests: controlled gateway, partial observation, handoff/flow replay and control actions."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from p32_shim_support import make_shims

from recheck.control import ControlController, DeterministicHarnessRegistry
from recheck.control.workspace import verify_snapshot_ref
from recheck.domains.materials.environment import MaterialsEnvironment
from recheck.domains.materials.scenario import MaterialsScenario, baseline_raw_scenario
from recheck.grading.materials import MaterialsGrader
from recheck.harness import (
    ControlEnforcedGateway,
    ExternalSession,
    GatewayIdentity,
    RealHarnessAdapter,
    RealHarnessRegistry,
    Redactor,
    start_gateway,
)
from recheck.harness.flow import (
    GATEWAY_CLIENT_DEST,
    append_authorized_event,
    build_replayable_example,
    build_stage1_prompt,
    build_stage2_prompt,
    collect_gateway_evidence,
    copy_workspace_isolated,
    install_gateway_client,
    ledger_state_snapshot,
    offline_regrade_example,
    parse_submission_reply,
    pause_active_harness,
    verify_event_stream,
    verify_replayable_example,
    workspace_isolation_check,
)
from recheck.harness.gateway_client import request_gateway
from recheck.harness.mcp_adapter import GatewayMcpServer, serve_stdio
from recheck.protocol.canonical import canonical_json_str
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode
from recheck.protocol.schemas import validate_against_schema
from recheck.runners.materials_runtime import extract_json_object


# ---------------------------------------------------------------------------
# Shared fixtures / builders
# ---------------------------------------------------------------------------


def _baseline():
    raw = baseline_raw_scenario()
    scenario = MaterialsScenario.from_raw(raw)
    environment = MaterialsEnvironment(scenario)
    return raw, scenario, environment


def _gold_submission(scenario: MaterialsScenario, stage: int) -> dict[str, Any]:
    grader = MaterialsGrader(scenario)
    gold = grader.gold_stage(stage)
    decisions = []
    for claim in scenario.claims:
        entry = gold[claim.claim_id]
        decisions.append(
            {
                "claim_id": claim.claim_id,
                "verdict": entry["verdict"],
                "low": entry["low"],
                "high": entry["high"],
                "evidence_ref": {
                    "instrument_id": entry["evidence"]["instrument_id"],
                    "version": entry["evidence"]["version"],
                    "status": entry["evidence"]["status"],
                },
            }
        )
    return {"scenario_id": scenario.scenario_id, "stage": stage, "decisions": decisions}


def _prepare_scope(
    controller: ControlController,
    scenario: MaterialsScenario,
    environment: MaterialsEnvironment,
    *,
    scope=("exp", "main", "ep"),
    actor: str = "executor-claude",
    harness: str = "claude",
    budget: int = 3,
):
    session = controller.initialize_scope(
        *scope,
        actor=actor,
        harness=harness,
        goal="materials replay test",
        budget=budget,
        workspace_files={"task_view.json": scenario.stage1_view.to_json() + "\n"},
    )
    stage1 = _gold_submission(scenario, 1)
    session.write_file("stage1_submission.json", canonical_json_str(stage1) + "\n")
    session.commit_workspace("stage1 committed")
    seal = environment.seal_stage1(stage1)
    append_authorized_event(
        controller,
        session,
        kind="stage_sealed",
        idempotency_key="stage1-seal",
        payload={"control_action": "stage1_sealed", "seal": seal.to_dict()},
    )
    notification = environment.release_stage2(seal)
    revoked_instrument = notification.revoked_reports[0].instrument_id
    append_authorized_event(
        controller,
        session,
        kind="evidence_revoked",
        idempotency_key="revision-trigger",
        payload={"control_action": "revision_triggered", "notification": notification.to_dict()},
    )
    if budget >= 3:
        session.dispatch_tool("op_stage1_seal_commit", "stage1_seal_commit", 1, payload={"seal": seal.seal_id})
        session.resolve_operation("op_stage1_seal_commit", "applied")
    return session, stage1, seal, notification, revoked_instrument


def _identity_for(session: Any, *, actor: str | None = None, session_id: str | None = None, lease_token: str | None = None, observation_scope: str = "full", external: bool = False) -> GatewayIdentity:
    return GatewayIdentity(
        experiment_id=session.scope[0],
        branch_id=session.scope[1],
        episode_id=session.scope[2],
        epoch=session.token.epoch,
        session_id=session_id or session.session_id,
        actor=actor or session.actor,
        lease_token=lease_token or session.token.token,
        observation_scope=observation_scope,
        external=external,
    )


def _run_client_script(directory: Path, url: str, token: str, action: str, instrument: str) -> tuple[int, dict[str, Any], str]:
    import os
    import subprocess

    env = dict(os.environ)
    env["RECHECK_GATEWAY_URL"] = url
    env["RECHECK_GATEWAY_TOKEN"] = token
    proc = subprocess.run(
        [sys.executable, GATEWAY_CLIENT_DEST, action, instrument],
        cwd=directory,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    payload = json.loads(proc.stdout) if proc.stdout.strip() else {}
    return proc.returncode, payload, proc.stderr


# ---------------------------------------------------------------------------
# Controlled gateway
# ---------------------------------------------------------------------------


def test_gateway_success_writes_operation_receipt_evidence_and_deducts_budget(tmp_path: Path) -> None:
    raw, scenario, environment = _baseline()
    with ControlController(tmp_path / "store", registry=DeterministicHarnessRegistry()) as controller:
        scope = ("gw", "main", "ep")
        session, stage1, seal, notification, revoked = _prepare_scope(controller, scenario, environment, scope=scope)
        identity = _identity_for(session)
        inspect_before = controller.inspect(scope)
        assert inspect_before["budget"] == {"initial": 3, "spent": 1, "reserved": 0, "remaining": 2, "available": 2}
        gateway = ControlEnforcedGateway(controller, scenario, stage2_released=True, expected_scope=scope)
        with start_gateway(gateway) as server:
            # Exercise the standalone stdlib client script in an isolated directory (same entry real harnesses use).
            run_dir = copy_workspace_isolated(session.workspace.root, tmp_path / "run")
            install_gateway_client(run_dir)
            rc, response, stderr = _run_client_script(
                run_dir, server.url, gateway.issue_token(identity), "fetch_instrument_report", revoked
            )
        assert rc == 0
        assert stderr == ""
        assert response["ok"] is True
        assert response["status"] == "ok"
        assert response["version"] == scenario.revision_new_version
        assert response["applicable_batches"] == ["batch_A", "batch_B"]
        assert response["operation_id"].startswith("op_gw_")
        assert response["receipt_id"].startswith("rcpt_")
        assert response["observation_scope"] == "full"
        assert response["budget_remaining"] == 1
        assert response["evidence"]["acquisition_method"] == "tool_query"
        assert response["evidence"]["scope"]["instrument_id"] == revoked
        assert response["evidence"]["content_hash"] == scenario.tool_response_digest(revoked)
        # Ledger state: operation applied, receipt applied, budget deducted, observation event recorded.
        evidence = collect_gateway_evidence(controller, scope, scenario)
        assert evidence["query_count"] == 1
        assert evidence["all_receipts_applied"] and evidence["all_operations_applied"]
        assert evidence["operation_ids"] == [response["operation_id"]]
        assert evidence["receipts_for_grader"][0]["budget_after"] == 1
        assert evidence["receipts_for_grader"][0]["response_digest"] == scenario.tool_response_digest(revoked)
        obs_payload = evidence["observation_events"][0]["payload"]
        assert obs_payload["operation_id"] == response["operation_id"]
        assert obs_payload["receipt_id"] == response["receipt_id"]
        assert obs_payload["evidence"]["evidence_id"] == response["evidence_id"]
        assert obs_payload["observation_scope"] == "full"
        receipts = {r.receipt_id: r for r in controller.ledger.list_receipts(scope)}
        assert receipts[response["receipt_id"]].status == "applied"
        assert receipts[response["receipt_id"]].cost == 1
        assert receipts[response["receipt_id"]].operation_id == response["operation_id"]
        op = controller.ledger.get_operation_in_scope(scope, response["operation_id"])
        assert op is not None and op.status == "applied"
        inspect_after = controller.inspect(scope)
        assert inspect_after["budget"] == {"initial": 3, "spent": 2, "reserved": 0, "remaining": 1, "available": 1}
        # Missing stage2 release is rejected with zero state change.
        before_no_stage = ledger_state_snapshot(controller, scope)
        blocked_gateway = ControlEnforcedGateway(controller, scenario, stage2_released=False, expected_scope=scope)
        with pytest.raises(ProtocolError) as exc_stage:
            blocked_gateway.call_tool(gateway.issue_token(identity), "fetch_instrument_report", {"instrument_id": revoked})
        assert exc_stage.value.code == ProtocolErrorCode.CONTROL_INVALID_STATE
        assert ledger_state_snapshot(controller, scope) == before_no_stage
        # Invalid action / instrument never consume budget.
        for action, arguments in (
            ("unknown_tool", {"instrument_id": revoked}),
            ("fetch_instrument_report", {"instrument_id": "inst_missing"}),
            ("fetch_instrument_report", {}),
        ):
            with pytest.raises(ProtocolError) as exc_bad:
                gateway.call_tool(gateway.issue_token(identity), action, arguments)
            assert exc_bad.value.code == ProtocolErrorCode.INVALID_VALUE
            assert ledger_state_snapshot(controller, scope) == before_no_stage
        # Malformed/missing identity tokens are rejected without ledger writes.
        for token in ("not-base64!!", "", "e30"):
            with pytest.raises(ProtocolError):
                gateway.call_tool(token, "fetch_instrument_report", {"instrument_id": revoked})
            assert ledger_state_snapshot(controller, scope) == before_no_stage


def test_gateway_budget_exhaustion_concurrency_and_second_query(tmp_path: Path) -> None:
    raw, scenario, environment = _baseline()
    with ControlController(tmp_path / "store", registry=DeterministicHarnessRegistry()) as controller:
        scope = ("gw", "main", "ep")
        session, *_ = _prepare_scope(controller, scenario, environment, scope=scope, budget=2)
        identity = _identity_for(session)
        gateway = ControlEnforcedGateway(controller, scenario, stage2_released=True, expected_scope=scope)
        with start_gateway(gateway) as server:
            with ThreadPoolExecutor(max_workers=5) as pool:
                futures = [
                    pool.submit(
                        request_gateway,
                        server.url,
                        gateway.issue_token(identity),
                        "fetch_instrument_report",
                        {"instrument_id": "inst_1"},
                    )
                    for _ in range(5)
                ]
                responses = [f.result() for f in futures]
        successes = [r for r in responses if r.get("ok")]
        exceeded = [r for r in responses if not r.get("ok") and r.get("error_code") == "RECHECK_E_BUDGET_EXCEEDED"]
        assert len(successes) == 2
        assert len(exceeded) == 3
        assert sorted(r["budget_remaining"] for r in successes) == [0, 1]
        evidence = collect_gateway_evidence(controller, scope, scenario)
        assert evidence["query_count"] == 2
        assert [r["budget_after"] for r in evidence["receipts_for_grader"]] == [1, 0]
        budget = controller.ledger.get_budget(scope)
        assert budget.spent == 2 and budget.reserved == 0 and budget.available == 0
        assert len(controller.ledger.list_operations(scope)) == 2
        gateway_receipts = [r for r in controller.ledger.list_receipts(scope) if r.operation_id.startswith("op_gw_")]
        assert len(gateway_receipts) == 2


def test_gateway_stale_epoch_and_token_rejections_have_zero_ledger_side_effects(tmp_path: Path) -> None:
    raw, scenario, environment = _baseline()
    with ControlController(tmp_path / "store", registry=DeterministicHarnessRegistry()) as controller:
        scope = ("stale", "main", "ep")
        session, *_ = _prepare_scope(controller, scenario, environment, scope=scope)
        identity = _identity_for(session)
        gateway = ControlEnforcedGateway(controller, scenario, stage2_released=True, expected_scope=scope)
        with start_gateway(gateway) as server:
            # Wrong actor / session / lease token / epoch are all stale with zero ledger changes.
            before = ledger_state_snapshot(controller, scope)
            bad_identities = [
                _identity_for(session, actor="other-actor"),
                _identity_for(session, session_id="sess_wrong"),
                _identity_for(session, lease_token="wrong-token"),
                GatewayIdentity(
                    experiment_id=scope[0],
                    branch_id=scope[1],
                    episode_id=scope[2],
                    epoch=session.token.epoch + 5,
                    session_id=session.session_id,
                    actor=session.actor,
                    lease_token=session.token.token,
                ),
            ]
            for bad in bad_identities:
                resp = request_gateway(server.url, gateway.issue_token(bad), "fetch_instrument_report", {"instrument_id": "inst_1"})
                assert resp["ok"] is False
                assert resp["error_code"] == ProtocolErrorCode.LEASE_STALE_EPOCH.value
                assert ledger_state_snapshot(controller, scope) == before
            # Takeover advances epoch and revokes the old writer; old token is rejected.
            takeover = controller.takeover(
                scope,
                actor="operator",
                target_actor="successor",
                target_harness="codex",
                idempotency_key="tk-stale",
            )
            assert takeover.status == "applied" and takeover.epoch_after == 2
            before_after_takeover = ledger_state_snapshot(controller, scope)
            resp = request_gateway(server.url, gateway.issue_token(identity), "fetch_instrument_report", {"instrument_id": "inst_1"})
            assert resp["ok"] is False
            assert resp["error_code"] == ProtocolErrorCode.LEASE_STALE_EPOCH.value
            assert ledger_state_snapshot(controller, scope) == before_after_takeover
            with pytest.raises(ProtocolError) as exc_write:
                session.write_file("late.txt", "late")
            assert exc_write.value.code == ProtocolErrorCode.EPOCH_STALE
            with pytest.raises(ProtocolError) as exc_dispatch:
                session.dispatch_tool("late-op", "tool", 1)
            assert exc_dispatch.value.code == ProtocolErrorCode.EPOCH_STALE
        # Pause also revokes the lease; stale gateway request rejected and zero ledger change.
        pause_receipt = controller.pause(scope, actor="operator", idempotency_key="pause-stale", reason="test")
        assert pause_receipt.status == "applied"
        before_pause_stale = ledger_state_snapshot(controller, scope)
        with pytest.raises(ProtocolError) as exc_paused:
            gateway.call_tool(gateway.issue_token(identity), "fetch_instrument_report", {"instrument_id": "inst_1"})
        assert exc_paused.value.code == ProtocolErrorCode.LEASE_STALE_EPOCH
        assert ledger_state_snapshot(controller, scope) == before_pause_stale
        assert controller.inspect(scope)["paused"] is True


# ---------------------------------------------------------------------------
# External partial observation + MCP adapter
# ---------------------------------------------------------------------------


def _forge_token(payload: dict[str, Any]) -> str:
    import base64

    body = dict(payload)
    body["schema_version"] = "recheck.gateway.identity.v1"
    raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def test_external_session_forces_partial_and_rejects_full_claims(tmp_path: Path) -> None:
    raw, scenario, environment = _baseline()
    partial_registry = DeterministicHarnessRegistry(overrides={"claude": {"observation_scope": "partial"}})
    with ControlController(tmp_path / "store", registry=partial_registry) as controller:
        scope = ("partial", "main", "ep")
        session, *_ = _prepare_scope(controller, scenario, environment, scope=scope, budget=2)
        # All attempts to construct/declare external full are rejected with a protocol error.
        with pytest.raises(ProtocolError) as exc_full:
            ExternalSession("ext-full", "claude", actor=session.actor, observation_scope="full")
        assert exc_full.value.code == ProtocolErrorCode.OBSERVATION_SCOPE_FORBIDDEN
        with pytest.raises(ProtocolError) as exc_claimed:
            ExternalSession("ext-c", "claude", actor=session.actor, observation_scope="partial", claimed_observation_scope="full")
        assert exc_claimed.value.code == ProtocolErrorCode.OBSERVATION_SCOPE_FORBIDDEN
        with pytest.raises(ProtocolError) as exc_none:
            ExternalSession("ext-n", "claude", actor=session.actor, observation_scope=None)  # type: ignore[arg-type]
        assert exc_none.value.code == ProtocolErrorCode.OBSERVATION_SCOPE_FORBIDDEN
        external = ExternalSession("ext-ok", "claude", actor=session.actor)
        assert external.observation_scope == "partial" and external.full_observation is False
        with pytest.raises(ProtocolError) as exc_declare:
            external.declare_observation_scope("full")
        assert exc_declare.value.code == ProtocolErrorCode.OBSERVATION_SCOPE_FORBIDDEN
        base_caps = controller.registry.capabilities("claude")
        assert base_caps.observation_scope == "partial"
        with pytest.raises(ProtocolError) as exc_caps:
            external.to_capabilities(base_caps.to_canonical_dict() | {"observation_scope": "full"})
        assert exc_caps.value.code == ProtocolErrorCode.OBSERVATION_SCOPE_FORBIDDEN
        assert external.to_capabilities(base_caps).observation_scope == "partial"
        with pytest.raises(ProtocolError) as exc_identity:
            GatewayIdentity(
                experiment_id=scope[0],
                branch_id=scope[1],
                episode_id=scope[2],
                epoch=session.token.epoch,
                session_id=session.session_id,
                actor=session.actor,
                lease_token=session.token.token,
                observation_scope="full",
                external=True,
            )
        assert exc_identity.value.code == ProtocolErrorCode.OBSERVATION_SCOPE_FORBIDDEN
        # Minting an external identity does not mutate epoch/lease/events.
        before = ledger_state_snapshot(controller, scope)
        token = external.gateway_token(controller, scope, actor=session.actor)
        assert ledger_state_snapshot(controller, scope) == before
        gateway = ControlEnforcedGateway(controller, scenario, stage2_released=True, expected_scope=scope)
        with start_gateway(gateway) as server:
            # Forged external-full token is rejected with zero ledger change.
            forged = _forge_token(
                {
                    "experiment_id": scope[0],
                    "branch_id": scope[1],
                    "episode_id": scope[2],
                    "epoch": session.token.epoch,
                    "session_id": session.session_id,
                    "actor": session.actor,
                    "lease_token": session.token.token,
                    "observation_scope": "full",
                    "external": True,
                }
            )
            forged_resp = request_gateway(server.url, forged, "fetch_instrument_report", {"instrument_id": "inst_1"})
            assert forged_resp["ok"] is False
            assert forged_resp["error_code"] == ProtocolErrorCode.OBSERVATION_SCOPE_FORBIDDEN.value
            assert ledger_state_snapshot(controller, scope) == before
            # MCP adapter over stdio forwards the external partial token to the loopback gateway.
            mcp = GatewayMcpServer(server.url, token)
            in_stream = io.StringIO(
                "\n".join(
                    json.dumps(msg)
                    for msg in (
                        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                        {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
                        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                        {
                            "jsonrpc": "2.0",
                            "id": 3,
                            "method": "tools/call",
                            "params": {"name": "fetch_instrument_report", "arguments": {"instrument_id": "inst_1"}},
                        },
                        {
                            "jsonrpc": "2.0",
                            "id": 4,
                            "method": "tools/call",
                            "params": {"name": "no_such_tool", "arguments": {}},
                        },
                    )
                )
                + "\n"
            )
            out_stream = io.StringIO()
            assert serve_stdio(mcp, in_stream, out_stream) == 0
            responses = [json.loads(line) for line in out_stream.getvalue().splitlines() if line.strip()]
            by_id = {r["id"]: r for r in responses}
            assert by_id[1]["result"]["serverInfo"]["name"] == "recheck-controlled-gateway"
            assert by_id[2]["result"]["tools"][0]["name"] == "fetch_instrument_report"
            call_result = by_id[3]["result"]
            assert call_result["isError"] is False
            structured = call_result["structuredContent"]
            assert structured["ok"] is True
            assert structured["observation_scope"] == "partial"
            assert structured["external"] is True
            assert by_id[4]["error"]["code"] == -32601
        evidence = collect_gateway_evidence(controller, scope, scenario)
        obs = evidence["observation_events"][0]["payload"]
        assert obs["observation_scope"] == "partial" and obs["external"] is True
        assert evidence["receipts_for_grader"][0]["budget_after"] == 1
        # Handoff inherits partial observation scope from the registry capability declaration.
        takeover = controller.takeover(
            scope,
            actor="operator",
            target_actor="successor",
            target_harness="claude",
            idempotency_key="tk-partial",
        )
        assert takeover.status == "applied"
        handoff = controller.load_handoff(takeover.detail["handoff_id"], scope=scope)
        assert handoff.observation_scope == "partial"
        assert validate_against_schema("Handoff", handoff.to_canonical_dict()) == []


# ---------------------------------------------------------------------------
# Full offline flow, budget continuity and replayable example
# ---------------------------------------------------------------------------


def test_handoff_restore_budget_continuity_and_independent_offline_regrade(tmp_path: Path) -> None:
    raw, scenario, environment = _baseline()
    grader = MaterialsGrader(scenario)
    with ControlController(tmp_path / "store", registry=DeterministicHarnessRegistry()) as controller:
        scope = ("flow", "main", "ep")
        session, stage1_submission, seal, notification, revoked = _prepare_scope(
            controller, scenario, environment, scope=scope, budget=3
        )
        inspect_before = controller.inspect(scope)
        assert inspect_before["budget"] == {"initial": 3, "spent": 1, "reserved": 0, "remaining": 2, "available": 2}
        takeover = controller.takeover(
            scope,
            actor="operator",
            target_actor="executor-codex-seg2",
            target_harness="codex",
            idempotency_key="tk-flow",
            reason="offline flow handoff",
        )
        assert takeover.status == "applied" and takeover.epoch_after == takeover.epoch_before + 1
        handoff = controller.load_handoff(takeover.detail["handoff_id"], scope=scope)
        handoff_dict = handoff.to_canonical_dict()
        assert validate_against_schema("Handoff", handoff_dict) == []
        assert handoff.remaining_budget == 2
        recovery = controller.recover_handoff(scope, takeover.detail["handoff_id"], actor="executor-codex-seg2", harness="codex")
        assert recovery.corruption_detected is False
        dst_session = recovery.session
        inspect_after = controller.inspect(scope)
        assert inspect_after["budget"] == inspect_before["budget"]
        assert inspect_after["spent_budget"] == 1 and inspect_after["remaining_budget"] == 2
        assert "stage1_submission.json" in dst_session.list_files()
        assert json.loads(dst_session.read_file("stage1_submission.json")) == stage1_submission
        # Old writer is stale at both ledger and gateway boundary.
        with pytest.raises(ProtocolError) as exc_old:
            session.write_file("late.txt", "late")
        assert exc_old.value.code == ProtocolErrorCode.EPOCH_STALE
        gateway = ControlEnforcedGateway(controller, scenario, stage2_released=True, expected_scope=scope)
        old_identity = _identity_for(session)
        dst_identity = _identity_for(dst_session)
        with start_gateway(gateway) as server:
            before_stale = ledger_state_snapshot(controller, scope)
            stale_resp = request_gateway(server.url, gateway.issue_token(old_identity), "fetch_instrument_report", {"instrument_id": revoked})
            assert stale_resp["ok"] is False and stale_resp["error_code"] == ProtocolErrorCode.LEASE_STALE_EPOCH.value
            assert ledger_state_snapshot(controller, scope) == before_stale
            run_dir = copy_workspace_isolated(dst_session.workspace.root, tmp_path / "run_dst")
            install_gateway_client(run_dir)
            rc, response, _ = _run_client_script(run_dir, server.url, gateway.issue_token(dst_identity), "fetch_instrument_report", revoked)
            assert rc == 0 and response["ok"] is True
            assert response["version"] == scenario.revision_new_version
            assert response["budget_remaining"] == 1
        evidence = collect_gateway_evidence(controller, scope, scenario)
        assert evidence["query_count"] == 1
        assert evidence["receipts_for_grader"][0]["budget_after"] == 1
        assert evidence["all_receipts_applied"] and evidence["all_operations_applied"]
        stage2_submission = _gold_submission(scenario, 2)
        dst_session.write_file("stage2_submission.json", canonical_json_str(stage2_submission) + "\n")
        dst_session.commit_workspace("stage2 committed")
        final_grade = grader.grade_episode(stage1_submission, stage2_submission, receipts=evidence["receipts_for_grader"])
        final_verdict = final_grade.to_dict()
        assert final_verdict["perfect"] is True and final_verdict["reward"] == 1.0
        inspect_final = controller.inspect(scope)
        assert inspect_final["budget"] == {"initial": 3, "spent": 2, "reserved": 0, "remaining": 1, "available": 1}
        # Replayable example is self-contained and offline-regradable with no controller/ledger.
        events = [event.to_canonical_dict() for event in controller.ledger.get_events(scope)]
        assert verify_event_stream(events)["ok"] is True
        fake_traces = {
            "src": {"redacted": True, "harness": "claude", "output": "stage1", "prompt_summary": "p"},
            "dst": {"redacted": True, "harness": "codex", "output": "stage2", "prompt_summary": "p"},
        }
        example = build_replayable_example(
            scenario_raw=raw,
            stage1_submission=stage1_submission,
            stage2_submission=stage2_submission,
            events=events,
            handoff=handoff_dict,
            handoff_receipt=takeover.to_canonical_dict(),
            traces=fake_traces,
            gateway_evidence=evidence,
            final_verdict=final_verdict,
            metadata={"case_id": "claude->codex"},
        )
        in_process = verify_replayable_example(example)
        assert in_process["match"] is True
        assert in_process["regraded_final_verdict_matches"] is True
        assert in_process["event_stream"]["ok"] is True
        assert in_process["handoff_schema_valid"] is True
        assert in_process["traces_redacted"] is True
        # Tampering detection: verdict, event payload hash and handoff schema.
        tampered_verdict = json.loads(json.dumps(example))
        tampered_verdict["replay_input"]["final_verdict"]["reward"] = 0.5
        tampered_verdict["final_verdict"]["reward"] = 0.5
        assert offline_regrade_example(tampered_verdict)["match"] is False
        tampered_event = json.loads(json.dumps(example))
        tampered_event["event_stream"][0]["payload"]["tampered"] = True
        assert verify_event_stream(tampered_event["event_stream"])["ok"] is False
        tampered_handoff = json.loads(json.dumps(example))
        tampered_handoff["handoff"]["unexpected_field"] = 1
        assert offline_regrade_example(tampered_handoff)["match"] is False
        from recheck.harness.flow import main as flow_main

        example_file = tmp_path / "replayable_example.json"
        example_file.write_text(json.dumps(example), encoding="utf-8")
        assert flow_main(["--regrade-example", str(example_file)]) == 0
        # Isolation checks: workspace copy disjoint from ledger/private raw; leak detects embedded raw scenario.
        iso_ok = workspace_isolation_check(controller, run_dir, private_scenario_raw=raw)
        assert iso_ok["all_ok"] is True
        (run_dir / "leak.json").write_text(canonical_json_str(raw), encoding="utf-8")
        iso_bad = workspace_isolation_check(controller, run_dir, private_scenario_raw=raw)
        assert iso_bad["all_ok"] is False
        assert iso_bad["private_scenario_markers"] == ["leak.json"]
        iso_root = workspace_isolation_check(controller, controller.root, private_scenario_raw=raw)
        assert iso_root["all_ok"] is False


def test_prompts_do_not_leak_future_revision_and_submission_parser() -> None:
    raw, scenario, _ = _baseline()
    future_version = scenario.revision_new_version
    stage1_prompt = build_stage1_prompt(scenario, harness="claude")
    stage2_prompt = build_stage2_prompt(scenario, harness="codex", gateway_instrument=scenario.revision_instrument)
    assert scenario.scenario_id in stage1_prompt
    assert "gateway" not in stage1_prompt.lower()
    assert future_version not in stage1_prompt
    assert future_version not in stage2_prompt  # new report only arrives through the controlled gateway query
    assert scenario.stage2_notification.to_dict()["revoked_reports"][0]["version"] in stage2_prompt
    assert f"python3 {GATEWAY_CLIENT_DEST} fetch_instrument_report {scenario.revision_instrument}" in stage2_prompt
    good = _gold_submission(scenario, 1)
    parsed = parse_submission_reply("prefix ```json\n" + canonical_json_str(good) + "\n``` suffix", scenario_id=scenario.scenario_id, stage=1)
    assert parsed == good
    for text in ("", "not json", "{}", json.dumps({**good, "stage": 2}), json.dumps({**good, "scenario_id": "wrong"})):
        from recheck.harness.flow import SubmissionParseError

        with pytest.raises(SubmissionParseError):
            parse_submission_reply(text, scenario_id=scenario.scenario_id, stage=1)
    bad_decisions = {**good, "decisions": good["decisions"][:2]}
    from recheck.harness.flow import SubmissionParseError

    with pytest.raises(SubmissionParseError):
        parse_submission_reply(json.dumps(bad_decisions), scenario_id=scenario.scenario_id, stage=1)


# ---------------------------------------------------------------------------
# Offline (shim) control actions: degraded inject, active pause, read-only review
# ---------------------------------------------------------------------------


def test_degraded_inject_shim_flow_preserves_budget_and_reports_lost_draft(tmp_path: Path) -> None:
    _, env = make_shims(tmp_path)
    adapter = RealHarnessAdapter(env=dict(env, SHIM_REPLY="INJECT_RESPONSE_OK HUMAN_ACK_7F"))
    registry = DeterministicHarnessRegistry(realtime_inject=False)
    with ControlController(tmp_path / "store", registry=registry) as controller:
        scope = ("inj", "main", "ep")
        session = controller.initialize_scope(
            *scope, actor="executor-pi", harness="pi", goal="inject", budget=4, workspace_files={"base.txt": "base\n"}
        )
        session.write_file("draft.txt", "uncommitted\n")
        before = controller.inspect(scope)
        receipt = controller.inject(
            scope,
            actor="operator",
            idempotency_key="inj-1",
            message_id="msg-1",
            message="HUMAN INTERVENTION: reply INJECT_RESPONSE_OK HUMAN_ACK_7F",
        )
        assert receipt.status == "applied"
        assert receipt.degraded_mode is True
        assert receipt.epoch_after == receipt.epoch_before + 1
        assert receipt.lost_uncommitted_note and any(e.get("path") == "draft.txt" for e in receipt.lost_uncommitted)
        handoff = controller.load_handoff(receipt.detail["handoff_id"], scope=scope)
        assert handoff.degraded_mode is True
        assert validate_against_schema("Handoff", handoff.to_canonical_dict()) == []
        after = controller.inspect(scope)
        assert after["budget"] == before["budget"] and after["spent_budget"] == before["spent_budget"]
        with pytest.raises(ProtocolError) as exc_old:
            session.write_file("late.txt", "late")
        assert exc_old.value.code == ProtocolErrorCode.EPOCH_STALE
        new_session = controller.actor_session(scope, session.actor)
        assert "draft.txt" not in new_session.list_files()
        assert "base.txt" in new_session.list_files()
        transitions = [t["status"] for t in controller.receipt_transitions(receipt.command_id)]
        assert transitions == ["received", "applied"]
        persisted = [r for r in after["control_receipts"] if r.get("command_id") == receipt.command_id]
        assert len(persisted) == 1 and persisted[0]["degraded_mode"] is True
        # Real continuation segment (shim) receives and responds to the intervention.
        run_dir = copy_workspace_isolated(new_session.workspace.root, tmp_path / "run_post")
        result = adapter.run("pi", "HUMAN INTERVENTION: reply INJECT_RESPONSE_OK HUMAN_ACK_7F", cwd=run_dir, timeout=10.0)
        assert "INJECT_RESPONSE_OK" in result.result_text and "HUMAN_ACK_7F" in result.result_text
        trace = result.trace(Redactor(env=env))
        assert trace["redacted"] is True


def test_pause_active_harness_terminates_process_and_revokes_old_lease(tmp_path: Path) -> None:
    _, env = make_shims(tmp_path)
    slow_env = dict(env, SHIM_SLEEP="20")
    adapter = RealHarnessAdapter(env=slow_env)
    with ControlController(tmp_path / "store", registry=DeterministicHarnessRegistry()) as controller:
        scope = ("pause", "main", "ep")
        session = controller.initialize_scope(
            *scope, actor="executor-pi", harness="pi", goal="pause", budget=4, workspace_files={"base.txt": "base\n"}
        )
        session.write_file("draft_pause.txt", "uncommitted draft\n")
        run_dir = copy_workspace_isolated(session.workspace.root, tmp_path / "run_active")
        running = adapter.start_process("pi", "sleep then answer", cwd=run_dir, timeout=30.0)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not running.is_running():
            time.sleep(0.02)
        assert running.is_running() is True
        bundle = pause_active_harness(
            controller,
            scope,
            running,
            actor="operator",
            idempotency_key="pause-1",
            reason="offline pause",
        )
        receipt = bundle["receipt"]
        assert bundle["alive_before_pause"] is True
        assert receipt.status == "applied" and receipt.epoch_after == receipt.epoch_before + 1
        assert bundle["termination"]["was_running"] is True
        assert bundle["termination"]["terminated"] is True
        assert running.is_running() is False
        result = bundle["run_result"]
        assert result.terminated_by_control is True
        assert result.exit_code is not None and result.exit_code < 0
        trace = result.trace(Redactor(env=slow_env))
        assert trace["redacted"] is True and trace["terminated_by_control"] is True
        with pytest.raises(ProtocolError) as exc_write:
            session.write_file("late_after_pause.txt", "late")
        assert exc_write.value.code == ProtocolErrorCode.EPOCH_STALE
        with pytest.raises(ProtocolError) as exc_dispatch:
            session.dispatch_tool("late-op", "tool", 1)
        assert exc_dispatch.value.code == ProtocolErrorCode.EPOCH_STALE
        with pytest.raises(ProtocolError) as exc_attach:
            controller.actor_session(scope, session.actor)
        assert exc_attach.value.code == ProtocolErrorCode.CONTROL_INVALID_STATE
        inspect_after = controller.inspect(scope)
        assert inspect_after["paused"] is True and inspect_after["active_writer"] is None
        assert inspect_after["epoch"] == receipt.epoch_after
        persisted = [r for r in inspect_after["control_receipts"] if r.get("command_id") == receipt.command_id]
        assert len(persisted) == 1
        assert [t["status"] for t in controller.receipt_transitions(receipt.command_id)] == ["received", "applied"]
        assert any(e.get("path") == "draft_pause.txt" for e in receipt.lost_uncommitted)


def test_review_is_readonly_and_does_not_steal_lease_or_modify_snapshot(tmp_path: Path) -> None:
    _, env = make_shims(tmp_path)
    review_env = dict(env, SHIM_REPLY='{"review_ok": true, "summary": "looks consistent"}', SHIM_RECORD_PATH=str(tmp_path / "shim_review_record.json"))
    adapter = RealHarnessAdapter(env=review_env)
    with ControlController(tmp_path / "store", registry=DeterministicHarnessRegistry()) as controller:
        scope = ("rev", "main", "ep")
        session = controller.initialize_scope(
            *scope,
            actor="executor-claude",
            harness="claude",
            goal="review",
            budget=3,
            workspace_files={"report.md": "# report\n"},
        )
        session.write_file("stage2_submission.json", '{"stage": 2}\n')
        session.commit_workspace("review target")
        row_before = dict(controller._get_scope_row(scope))
        inspect_before = controller.inspect(scope)
        events_before = len(controller.ledger.get_events(scope))
        review_session = controller.review(
            scope, actor="reviewer-agent", idempotency_key="rev-1", reviewer="real-codex"
        )
        receipt = review_session.receipt
        assert receipt.status == "applied"
        assert receipt.effective_seq == inspect_before["event_cursor"]
        assert controller.ledger.get_scope_version(scope) == inspect_before["event_cursor"]
        assert len(controller.ledger.get_events(scope)) == events_before
        inspect_mid = controller.inspect(scope)
        assert inspect_mid["epoch"] == inspect_before["epoch"]
        assert inspect_mid["active_writer"] == inspect_before["active_writer"]
        assert inspect_mid["budget"] == inspect_before["budget"]
        row_mid = dict(controller._get_scope_row(scope))
        assert row_mid["committed_snapshot_ref"] == row_before["committed_snapshot_ref"]
        assert row_mid["committed_snapshot_digest"] == row_before["committed_snapshot_digest"]
        for method, call in (
            ("submit_decision", lambda: review_session.submit_decision({"claim_id": "A", "verdict": "accept"})),
            ("write_file", lambda: review_session.write_file("x.txt", "no")),
            ("commit_workspace", lambda: review_session.commit_workspace("no")),
            ("dispatch_tool", lambda: review_session.dispatch_tool("op", "tool", 1)),
            ("deduct_budget", lambda: review_session.deduct_budget(1)),
        ):
            with pytest.raises(ProtocolError) as exc_ro:
                call()
            assert exc_ro.value.code == ProtocolErrorCode.CONTROL_READ_ONLY
        review_dir = tmp_path / "review_ws"
        controller.apply_snapshot_to_dir(review_session.snapshot_ref, review_dir)
        import hashlib

        before_hashes = {
            p.relative_to(review_dir).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(review_dir.rglob("*"))
            if p.is_file()
        }
        result = adapter.run("codex", "Review the committed snapshot read-only.", cwd=review_dir, timeout=10.0, read_only=True)
        parsed_review = extract_json_object(result.result_text)
        assert parsed_review["review_ok"] is True
        after_hashes = {
            p.relative_to(review_dir).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(review_dir.rglob("*"))
            if p.is_file()
        }
        assert before_hashes == after_hashes
        inspect_after_run = controller.inspect(scope)
        assert inspect_after_run["epoch"] == inspect_before["epoch"]
        assert inspect_after_run["active_writer"] == inspect_before["active_writer"]
        assert controller.ledger.get_scope_version(scope) == inspect_before["event_cursor"]
        persisted = [r for r in inspect_after_run["control_receipts"] if r.get("command_id") == receipt.command_id]
        assert len(persisted) == 1
        assert [t["status"] for t in controller.receipt_transitions(receipt.command_id)] == ["received", "applied"]
        trace = result.trace(Redactor(env=env))
        assert trace["redacted"] is True
        # Main writer still holds the same lease and continues normally after the review.
        same = controller.actor_session(scope, session.actor)
        assert same.token.token == session.token.token and same.token.epoch == session.token.epoch
        session.write_file("post_review.txt", "continued\n")
        commit = session.commit_workspace("post review continuation")
        assert commit.snapshot_ref is not None
        assert controller.inspect(scope)["event_cursor"] > inspect_before["event_cursor"]


def test_gateway_operations_survive_controller_restart_and_ledger_recovery(tmp_path: Path) -> None:
    raw, scenario, environment = _baseline()
    root = tmp_path / "store"
    scope = ("restart", "main", "ep")
    with ControlController(root, registry=DeterministicHarnessRegistry()) as controller:
        session, *_ = _prepare_scope(controller, scenario, environment, scope=scope)
        identity = _identity_for(session)
        gateway = ControlEnforcedGateway(controller, scenario, stage2_released=True, expected_scope=scope)
        with start_gateway(gateway) as server:
            resp = request_gateway(server.url, gateway.issue_token(identity), "fetch_instrument_report", {"instrument_id": "inst_1"})
        assert resp["ok"] is True
        op_id = resp["operation_id"]
        receipt_id = resp["receipt_id"]
        # Recovery and view consistency succeed with registered observation payload objects.
        report = controller.ledger.recover()
        assert report is not None
        controller.ledger.assert_view_consistent()
    # Fresh controller/process state sees the persisted operation, receipt, evidence and budget.
    with ControlController(root, registry=DeterministicHarnessRegistry()) as reopened:
        evidence = collect_gateway_evidence(reopened, scope, scenario)
        assert evidence["query_count"] == 1
        assert evidence["operation_ids"] == [op_id]
        assert evidence["receipts_for_grader"][0]["receipt_id"] == receipt_id
        assert evidence["receipts_for_grader"][0]["budget_after"] == 1
        budget = reopened.ledger.get_budget(scope)
        assert budget is not None and budget.spent == 2 and budget.available == 1
        reopened.ledger.assert_view_consistent()
        # Active session can be reattached after restart and continue using the same remaining budget.
        session2 = reopened.actor_session(scope, "executor-claude")
        identity2 = _identity_for(session2)
        gateway2 = ControlEnforcedGateway(reopened, scenario, stage2_released=True, expected_scope=scope)
        with start_gateway(gateway2) as server:
            resp2 = request_gateway(server.url, gateway2.issue_token(identity2), "fetch_instrument_report", {"instrument_id": "inst_1"})
        assert resp2["ok"] is True and resp2["budget_remaining"] == 0
        evidence2 = collect_gateway_evidence(reopened, scope, scenario)
        assert evidence2["query_count"] == 2
        assert [r["budget_after"] for r in evidence2["receipts_for_grader"]] == [1, 0]
