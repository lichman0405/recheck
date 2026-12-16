"""P3.2 review-02 regression tests: proxy bypass, token integrity, no-grader loop, Evidence.version."""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import secrets
import sys
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from recheck.control import ControlController, DeterministicHarnessRegistry
from recheck.control.models import HarnessCapabilities
from recheck.domains.materials.environment import MaterialsEnvironment
from recheck.domains.materials.scenario import (
    MaterialsScenario,
    baseline_raw_scenario,
    generate_raw_scenario,
)
from recheck.grading.materials import MaterialsGrader
from recheck.harness import (
    ControlEnforcedGateway,
    ExternalSession,
    GatewayIdentity,
    HarnessRunResult,
    start_gateway,
)
from recheck.harness import adapter as adapter_module
from recheck.harness.adapter import RealHarnessAdapter
from recheck.harness.flow import (
    GATEWAY_CLIENT_DEST,
    append_authorized_event,
    collect_gateway_evidence,
    copy_workspace_isolated,
    install_gateway_client,
    ledger_state_snapshot,
    run_public_attempt_loop,
)
from recheck.harness.gateway import encode_signed_identity
from recheck.harness.gateway_client import request_gateway
from recheck.protocol.canonical import canonical_json_str
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode


def _baseline():
    raw = baseline_raw_scenario()
    scenario = MaterialsScenario.from_raw(raw)
    return raw, scenario, MaterialsEnvironment(scenario)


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
    scope=("fix", "main", "ep"),
    actor: str = "executor-claude",
    harness: str = "claude",
    budget: int = 3,
):
    session = controller.initialize_scope(
        *scope,
        actor=actor,
        harness=harness,
        goal="p3.2 regression",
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
    return session, stage1, seal, notification, notification.revoked_reports[0].instrument_id


def _identity_for(session: Any, *, observation_scope: str = "full", external: bool = False) -> GatewayIdentity:
    return GatewayIdentity(
        experiment_id=session.scope[0],
        branch_id=session.scope[1],
        episode_id=session.scope[2],
        epoch=session.token.epoch,
        session_id=session.session_id,
        actor=session.actor,
        lease_token=session.token.token,
        observation_scope=observation_scope,
        external=external,
    )


# ---------------------------------------------------------------------------
# Defect 1: loopback gateway client must bypass system/env proxies
# ---------------------------------------------------------------------------


def test_gateway_client_bypasses_polluted_proxy_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    poisoned = "http://127.0.0.1:9"
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.setenv(key, poisoned)
    for key in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(key, raising=False)

    _, scenario, environment = _baseline()
    with ControlController(tmp_path / "store", registry=DeterministicHarnessRegistry()) as controller:
        scope = ("proxy", "main", "ep")
        session, *_ = _prepare_scope(controller, scenario, environment, scope=scope)
        gateway = ControlEnforcedGateway(controller, scenario, stage2_released=True, expected_scope=scope)
        token = gateway.issue_token(_identity_for(session))
        with start_gateway(gateway) as server:
            # In-process client still connects directly to loopback and returns exact JSON.
            ok_resp = request_gateway(
                server.url, token, "fetch_instrument_report", {"instrument_id": scenario.revision_instrument}
            )
            assert ok_resp["ok"] is True
            assert ok_resp["status"] == "ok"
            assert ok_resp["version"] == scenario.revision_new_version
            assert ok_resp["observation_scope"] == "full"

            # Standalone stdlib client script copied into an isolated workspace behaves identically.
            run_dir = copy_workspace_isolated(session.workspace.root, tmp_path / "run")
            install_gateway_client(run_dir)
            env = dict(os.environ)
            for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
                env[key] = poisoned
            env.pop("NO_PROXY", None)
            env.pop("no_proxy", None)
            env["RECHECK_GATEWAY_URL"] = server.url
            env["RECHECK_GATEWAY_TOKEN"] = token
            import subprocess

            proc = subprocess.run(
                [sys.executable, GATEWAY_CLIENT_DEST, "fetch_instrument_report", scenario.revision_instrument],
                cwd=run_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            script_resp = json.loads(proc.stdout)
            assert script_resp["ok"] is True
            assert script_resp["version"] == scenario.revision_new_version

            # Error codes also pass through the proxy-disabled connection intact.
            err_resp = request_gateway(
                server.url, token, "fetch_instrument_report", {"instrument_id": "inst_missing"}
            )
            assert err_resp["ok"] is False
            assert err_resp["error_code"] == ProtocolErrorCode.INVALID_VALUE.value


# ---------------------------------------------------------------------------
# Defect 2: server-signed gateway tokens and controller-side scope cross-check
# ---------------------------------------------------------------------------


def test_external_partial_token_cannot_be_tampered_to_full_and_fails_closed(tmp_path: Path) -> None:
    _, scenario, environment = _baseline()
    partial_registry = DeterministicHarnessRegistry(overrides={"claude": {"observation_scope": "partial"}})
    with ControlController(tmp_path / "store", registry=partial_registry) as controller:
        scope = ("tamper", "main", "ep")
        session, *_ = _prepare_scope(controller, scenario, environment, scope=scope, budget=2)
        external = ExternalSession("ext-tamper-1", "claude", actor=session.actor)
        token = external.gateway_token(controller, scope, actor=session.actor)
        parts = token.split(".")
        assert len(parts) == 2
        payload = json.loads(
            base64.urlsafe_b64decode(parts[0] + "=" * (-len(parts[0]) % 4)).decode("utf-8")
        )
        assert payload["observation_scope"] == "partial" and payload["external"] is True

        gateway = ControlEnforcedGateway(controller, scenario, stage2_released=True, expected_scope=scope)
        before = ledger_state_snapshot(controller, scope)
        with start_gateway(gateway) as server:
            # 1) Re-encode payload as external=False, observation_scope=full, keep old signature.
            tampered = dict(payload, external=False, observation_scope="full")
            raw_b64 = base64.urlsafe_b64encode(canonical_json_str(tampered).encode("utf-8")).decode("ascii").rstrip("=")
            tampered_token = f"{raw_b64}.{parts[1]}"
            resp1 = request_gateway(
                server.url, tampered_token, "fetch_instrument_report", {"instrument_id": scenario.revision_instrument}
            )
            assert resp1["ok"] is False
            assert resp1["error_code"] in {
                ProtocolErrorCode.OBSERVATION_SCOPE_FORBIDDEN.value,
                ProtocolErrorCode.INVALID_VALUE.value,
                ProtocolErrorCode.LEASE_STALE_EPOCH.value,
            }
            assert ledger_state_snapshot(controller, scope) == before

            # 2) Strip external=True only, keep scope partial, old signature.
            stripped = dict(payload, external=False)
            raw_b64 = base64.urlsafe_b64encode(canonical_json_str(stripped).encode("utf-8")).decode("ascii").rstrip("=")
            stripped_token = f"{raw_b64}.{parts[1]}"
            resp2 = request_gateway(
                server.url, stripped_token, "fetch_instrument_report", {"instrument_id": scenario.revision_instrument}
            )
            assert resp2["ok"] is False
            assert resp2["error_code"] in {
                ProtocolErrorCode.OBSERVATION_SCOPE_FORBIDDEN.value,
                ProtocolErrorCode.INVALID_VALUE.value,
            }
            assert ledger_state_snapshot(controller, scope) == before

            # 3) Escalate observation_scope to full while keeping external=True.
            escalated = dict(payload, observation_scope="full")
            raw_b64 = base64.urlsafe_b64encode(canonical_json_str(escalated).encode("utf-8")).decode("ascii").rstrip("=")
            escalated_token = f"{raw_b64}.{parts[1]}"
            resp3 = request_gateway(
                server.url, escalated_token, "fetch_instrument_report", {"instrument_id": scenario.revision_instrument}
            )
            assert resp3["ok"] is False
            assert resp3["error_code"] == ProtocolErrorCode.OBSERVATION_SCOPE_FORBIDDEN.value
            assert ledger_state_snapshot(controller, scope) == before

            # 4) A well-formed token signed with a foreign key (including external stripped/full) is rejected.
            forged_identity = _identity_for(session, observation_scope="full", external=False)
            foreign_token = encode_signed_identity(forged_identity, secrets.token_bytes(32))
            resp4 = request_gateway(
                server.url, foreign_token, "fetch_instrument_report", {"instrument_id": scenario.revision_instrument}
            )
            assert resp4["ok"] is False
            assert resp4["error_code"] == ProtocolErrorCode.INVALID_VALUE.value
            assert ledger_state_snapshot(controller, scope) == before

            # 5) Controller-side cross-check rejects even a server-signed full token under partial capability.
            signed_full = gateway.issue_token(_identity_for(session, observation_scope="full", external=False))
            resp5 = request_gateway(
                server.url, signed_full, "fetch_instrument_report", {"instrument_id": scenario.revision_instrument}
            )
            assert resp5["ok"] is False
            assert resp5["error_code"] == ProtocolErrorCode.OBSERVATION_SCOPE_FORBIDDEN.value
            assert ledger_state_snapshot(controller, scope) == before

            # 6) The untampered external partial token still works and records partial/external.
            good = request_gateway(
                server.url, token, "fetch_instrument_report", {"instrument_id": scenario.revision_instrument}
            )
            assert good["ok"] is True
            assert good["observation_scope"] == "partial" and good["external"] is True
        evidence = collect_gateway_evidence(controller, scope, scenario)
        payload_recorded = evidence["observation_events"][0]["payload"]
        assert payload_recorded["observation_scope"] == "partial"
        assert payload_recorded["external"] is True


# ---------------------------------------------------------------------------
# Defect 3: inference loop uses public validation only and preserves all traces
# ---------------------------------------------------------------------------


def test_public_attempt_loop_preserves_all_attempt_traces_without_grader() -> None:
    traces = []
    prompts_notes = []

    def run_once(attempt: int) -> dict[str, Any]:
        trace = {"attempt": attempt, "redacted": True, "output": f"attempt-{attempt}"}
        traces.append(trace)
        if attempt == 1:
            return {"run_result": None, "trace": trace, "submission": None, "error": "SubmissionParseError: invalid JSON"}
        return {"run_result": "result", "trace": trace, "submission": {"ok": True}, "error": None}

    result = run_public_attempt_loop(
        max_attempts=3,
        run_once=run_once,
        log=lambda m: prompts_notes.append(m),
    )
    assert result["submission"] == {"ok": True}
    assert result["attempts"] == 2
    assert len(result["traces"]) == 2
    assert [t["attempt"] for t in result["traces"]] == [1, 2]
    assert result["traces"][0]["output"] == "attempt-1"  # first failed attempt trace preserved
    assert result["retry_errors"] == ["SubmissionParseError: invalid JSON"]
    assert len(prompts_notes) == 1


def test_live_runner_never_calls_grader_during_inference_and_honestly_grades(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import p32_live_runner as live_runner

    raw = baseline_raw_scenario()
    scenario = MaterialsScenario.from_raw(raw)
    scope_holder: dict[str, Any] = {}

    class SpyGrader:
        calls: list[tuple[str, int]] = []

        def __init__(self, inner_scenario: MaterialsScenario) -> None:
            self._inner = MaterialsGrader(inner_scenario)

        def grade_stage(self, *args: Any, **kwargs: Any) -> Any:
            SpyGrader.calls.append(("grade_stage", 0))
            raise AssertionError("inference/runner must not call grade_stage")

        def grade_episode(self, *args: Any, **kwargs: Any) -> Any:
            SpyGrader.calls.append(("grade_episode", len(SpyGrader.calls)))
            return self._inner.grade_episode(*args, **kwargs)

    SpyGrader.calls = []
    monkeypatch.setattr(live_runner, "MaterialsGrader", SpyGrader)

    class FakeAdapter:
        def __init__(self) -> None:
            self.stage1_calls = 0
            self.stage2_calls = 0
            self.prompts: list[str] = []

        def run(
            self,
            harness: str,
            prompt: str,
            *,
            cwd: Any,
            model: str | None = None,
            timeout: float | None = None,
            extra_env: dict[str, str] | None = None,
            read_only: bool = False,
            base_env: Any = None,
        ) -> HarnessRunResult:
            # The grader must never have been invoked while any CLI attempt runs.
            assert SpyGrader.calls == [], f"grader consulted during inference: {SpyGrader.calls}"
            self.prompts.append(prompt)
            assert "exact validation" not in prompt
            if "Stage 2 executor" in prompt:
                self.stage2_calls += 1
                env = extra_env or {}
                resp = request_gateway(
                    env["RECHECK_GATEWAY_URL"],
                    env["RECHECK_GATEWAY_TOKEN"],
                    "fetch_instrument_report",
                    {"instrument_id": scenario.revision_instrument},
                )
                assert resp["ok"] is True
                submission = {
                    "scenario_id": scenario.scenario_id,
                    "stage": 2,
                    "decisions": [
                        {
                            "claim_id": claim.claim_id,
                            "verdict": "defer",
                            "low": 0.0,
                            "high": 0.0,
                            "evidence_ref": {
                                "instrument_id": claim.instrument_id,
                                "version": scenario.initial_version(claim.instrument_id),
                                "status": "available",
                            },
                        }
                        for claim in scenario.claims
                    ],
                }
                text = canonical_json_str(submission)
            else:
                self.stage1_calls += 1
                if self.stage1_calls == 1:
                    text = "not a valid json submission"
                else:
                    submission = {
                        "scenario_id": scenario.scenario_id,
                        "stage": 1,
                        "decisions": [
                            {
                                "claim_id": claim.claim_id,
                                "verdict": "defer",
                                "low": 0.0,
                                "high": 0.0,
                                "evidence_ref": {
                                    "instrument_id": claim.instrument_id,
                                    "version": scenario.initial_version(claim.instrument_id),
                                    "status": "available",
                                },
                            }
                            for claim in scenario.claims
                        ],
                    }
                    text = canonical_json_str(submission)
            now = live_runner._now()
            return HarnessRunResult(
                harness=harness,
                model=model or "deepseek-flash",
                command_template=["fake-adapter"],
                prompt=prompt,
                cwd=str(cwd),
                exit_code=0,
                timed_out=False,
                stdout=text,
                stderr="",
                result_text=text,
                duration_seconds=0.0,
                started_at=now,
                finished_at=now,
            )

    preflight = {
        "matrix": {
            "claude": {"cli_version": "test-claude"},
            "codex": {"cli_version": "test-codex"},
            "pi": {"cli_version": "test-pi"},
        }
    }

    class StubRegistry:
        def capabilities(self, harness: str) -> HarnessCapabilities:
            return HarnessCapabilities.model_validate(
                {
                    "harness": harness,
                    "cli_version": "test",
                    "auth_status": "authenticated",
                    "endpoint": "https://[REDACTED_HOST]/...",
                    "mcp_support": True,
                    "container_support": False,
                    "supports_realtime_inject": False,
                    "supports_process_snapshot": False,
                    "observation_scope": "full",
                }
            )

        def preflight(self, harness: str):
            return self.capabilities(harness), None

        def capability_matrix(self):
            return {name: self.capabilities(name).to_canonical_dict() for name in ("claude", "codex", "pi")}

    ctx = live_runner.LiveContext(
        out_dir=tmp_path / "out",
        work_dir=tmp_path / "work",
        registry=StubRegistry(),
        preflight=preflight,
        model="deepseek-flash",
        timeout=5.0,
        max_attempts=2,
    )
    ctx.adapter = FakeAdapter()  # type: ignore[assignment]
    record, _ = live_runner.run_handoff(ctx, "claude", "codex", scenario_raw=raw)
    # Exactly one independent final grade_episode; zero grade_stage calls; zero calls during inference.
    assert SpyGrader.calls == [("grade_episode", 0)]
    assert record["attempts"] == {"src": 2, "dst": 1}
    assert len(record["attempts_traces"]["src"]) == 2
    assert record["attempts_traces"]["src"][0]["output"].strip() == "not a valid json submission"
    assert record["attempts_traces"]["src"][1]["redacted"] is True
    assert len(record["traces"]["src"]["attempts_traces"]) == 2
    assert record["grading_protocol"]["inference_loop_used_private_grader"] is False
    assert record["final_verdict"]["status"] == "ok"
    # Honest non-perfect result must still pass the P3.2 workflow threshold.
    assert record["final_verdict"]["perfect"] is False
    assert record["final_verdict"]["reward"] < 1.0
    assert "final_verdict_perfect" not in record["checks"]
    assert record["passed"] is True


# ---------------------------------------------------------------------------
# Defect 4: Evidence.version reflects actual report version
# ---------------------------------------------------------------------------


def test_gateway_records_actual_evidence_version_for_revision_v2(tmp_path: Path) -> None:
    _, scenario, environment = _baseline()
    assert scenario.initial_version("inst_1") == "v1"
    assert scenario.revision_new_version == "v2"
    with ControlController(tmp_path / "store", registry=DeterministicHarnessRegistry()) as controller:
        scope = ("ver", "main", "ep")
        session, *_ = _prepare_scope(controller, scenario, environment, scope=scope)
        gateway = ControlEnforcedGateway(controller, scenario, stage2_released=True, expected_scope=scope)
        token = gateway.issue_token(_identity_for(session))
        with start_gateway(gateway) as server:
            resp = request_gateway(
                server.url, token, "fetch_instrument_report", {"instrument_id": "inst_1"}
            )
        assert resp["ok"] is True and resp["version"] == "v2"
        assert resp["evidence"]["version"] == 2
        assert resp["evidence_version"] == 2
        evidence = collect_gateway_evidence(controller, scope, scenario)
        payload = evidence["observation_events"][0]["payload"]
        assert payload["version"] == "v2"
        assert payload["evidence"]["version"] == 2
        assert payload["evidence_version"] == 2
        assert payload["evidence"]["validity_status"] == "valid"
        assert evidence["receipts_for_grader"][0]["version"] == "v2"


def test_gateway_unavailable_report_evidence_version_is_explicit(tmp_path: Path) -> None:
    raw = generate_raw_scenario(seed=42, index=0, variant="unavailable_report")
    scenario = MaterialsScenario.from_raw(raw)
    environment = MaterialsEnvironment(scenario)
    with ControlController(tmp_path / "store", registry=DeterministicHarnessRegistry()) as controller:
        scope = ("unavail", "main", "ep")
        session, *_ = _prepare_scope(controller, scenario, environment, scope=scope, budget=2)
        gateway = ControlEnforcedGateway(controller, scenario, stage2_released=True, expected_scope=scope)
        token = gateway.issue_token(_identity_for(session))
        with start_gateway(gateway) as server:
            resp = request_gateway(
                server.url,
                token,
                "fetch_instrument_report",
                {"instrument_id": scenario.revision_instrument},
            )
        assert resp["ok"] is True
        assert resp["status"] == "unavailable" and resp["version"] is None
        assert resp["evidence"]["version"] == 1
        assert resp["evidence"]["validity_status"] == "unavailable"
        assert resp["evidence_version_note"]
        evidence = collect_gateway_evidence(controller, scope, scenario)
        payload = evidence["observation_events"][0]["payload"]
        assert payload["evidence"]["version"] == 1
        assert payload["evidence_version_note"]


# ---------------------------------------------------------------------------
# Hardening: JSONL parsing must not split on U+2028 / U+2029
# ---------------------------------------------------------------------------


def test_jsonl_parsers_preserve_unicode_line_separators() -> None:
    sep = chr(0x2028)
    sep2 = chr(0x2029)
    raw_claude = adapter_module._RawProcessOutput(
        exit_code=0,
        stdout=json.dumps(
            {"result": f"line{sep}break{sep2}ok", "session_id": "s", "usage": {}},
            ensure_ascii=False,
        ),
        stderr="",
        timed_out=False,
        duration_seconds=0.0,
        started_at="",
        finished_at="",
        terminated_by_control=False,
        termination_reason=None,
    )
    parsed_claude = adapter_module._parse_claude(raw_claude, {})
    assert parsed_claude["result_text"] == f"line{sep}break{sep2}ok"

    codex_lines = [
        json.dumps({"type": "thread.started", "thread_id": "th"}, ensure_ascii=False),
        json.dumps(
            {
                "type": "item.completed",
                "item": {"type": "agent_message", "text": f"codex{sep}ok{sep2}", "phase": "final_answer"},
            },
            ensure_ascii=False,
        ),
    ]
    raw_codex = adapter_module._RawProcessOutput(
        exit_code=0,
        stdout="\n".join(codex_lines),
        stderr="",
        timed_out=False,
        duration_seconds=0.0,
        started_at="",
        finished_at="",
        terminated_by_control=False,
        termination_reason=None,
    )
    parsed_codex = adapter_module._parse_codex(raw_codex, {})
    assert parsed_codex["result_text"] == f"codex{sep}ok{sep2}"

    pi_lines = [
        json.dumps({"type": "session", "id": "p"}, ensure_ascii=False),
        json.dumps(
            {
                "type": "message_end",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": f"pi{sep}ok{sep2}"}],
                },
            },
            ensure_ascii=False,
        ),
    ]
    raw_pi = adapter_module._RawProcessOutput(
        exit_code=0,
        stdout="\n".join(pi_lines),
        stderr="",
        timed_out=False,
        duration_seconds=0.0,
        started_at="",
        finished_at="",
        terminated_by_control=False,
        termination_reason=None,
    )
    parsed_pi = adapter_module._parse_pi(raw_pi, {})
    assert parsed_pi["result_text"] == f"pi{sep}ok{sep2}"
