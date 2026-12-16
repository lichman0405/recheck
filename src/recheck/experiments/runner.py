"""Real-model two-stage experiment runner with controlled gateway (P5.2).

Runs real Claude Code / Codex / Pi CLIs against the configured
``deepseek-flash`` endpoint, one isolated workspace and ephemeral loopback
gateway per episode, two stages per episode (Stage 1 -> seal -> Stage 2 with
arm-specific memory context), hard per-scenario gateway budgets and a global
hard-stop budget cap.  Grading runs ONCE post-seal using the frozen P5.1
production graders and immutable runner-side receipts.

No mock models, scripted solvers or deterministic fallbacks are used in real
experiment runs; only the offline unit tests inject a fake invoker.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
import dataclasses
import datetime as dt
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time
from typing import Any, Callable, Mapping, Sequence

from recheck.control import ControlController
from recheck.control.workspace import verify_snapshot_ref
from recheck.domains.materials.models import ToolReceipt
from recheck.domains.materials.scenario import MaterialsScenario
from recheck.eval.datasets import FrozenScenario, get_frozen_scenarios
from recheck.eval.grading import (
    grade_materials_episode_outcome,
    grade_software_episode,
    software_episode_outcome,
)
from recheck.eval.metrics import EpisodeOutcome
from recheck.harness.adapter import RealHarnessAdapter, HarnessRunResult
from recheck.harness.capabilities import RealHarnessRegistry
from recheck.harness.external import ExternalSession
from recheck.harness.flow import (
    append_authorized_event,
    copy_workspace_isolated,
)
from recheck.harness.redaction import Redactor
from recheck.memory.dagmem_client import (
    PINNED_DAGMEM_COMMIT,
    collect_binary_manifest,
    dagmem_version,
    resolve_dagmem_bin,
    sha256_file,
)
from recheck.protocol.canonical import canonical_hash, canonical_json_str, format_utc_rfc3339
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode
from recheck.protocol.schemas import validate_against_schema
from recheck.runners.materials_runtime import extract_json_object

from recheck.experiments.budget import (
    COST_FORMULA,
    DEFAULT_ESTIMATED_COST_PER_CALL_USD,
    DEFAULT_HARD_STOP_BUDGET_USD,
    RATE_CARD_USD_PER_MILLION_TOKENS,
    BudgetGuard,
    aggregate_call_costs_for_accounting,
    aggregate_usage_cost,
    compute_call_cost,
)
from recheck.experiments.cohort import (
    ARM_BY_NAME,
    ARM_SPECS,
    ArmSpec,
    CALLS_PER_EPISODE,
    FIXED_MODEL_ID,
    HARNESS_COMPARISONS,
    MEMORY_COMPARISONS,
    PINNED_DAGMEM_SHA256,
    PINNED_DAGMEM_VERSION,
    SEEDS,
    detect_comparison_scope,
    select_cohort,
)
from recheck.experiments.gateway import (
    ExperimentGateway,
    GatewayError,
    install_workspace_client,
    start_experiment_gateway,
)
from recheck.experiments.memory_context import build_memory_context
from recheck.experiments.p52_analysis import (
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    generate_all_tables,
    outcome_to_dict,
)
from recheck.experiments.prompts import (
    build_materials_stage1_prompt,
    build_materials_stage2_prompt,
    build_software_stage1_prompt,
    build_software_stage2_prompt,
    materials_stage2_common_public,
    prompt_template_table,
    software_stage2_common_public,
)

RunnerInvoker = Callable[..., "HarnessInvocation"]


@dataclass
class HarnessInvocation:
    harness: str
    model: str
    prompt: str
    exit_code: int | None
    timed_out: bool
    duration_s: float
    result_text: str
    usage: dict[str, Any]
    tool_calls: list[dict[str, Any]]
    warnings: list[str]
    session_id: str | None = None
    raw_result: HarnessRunResult | None = None
    error: str | None = None


class RealHarnessInvoker:
    """Invoke real CLIs via the verified P3.2 RealHarnessAdapter process API."""

    def __init__(self, adapter: RealHarnessAdapter, *, default_timeout: float = 180.0) -> None:
        self.adapter = adapter
        self.default_timeout = float(default_timeout)

    def __call__(
        self,
        harness: str,
        prompt: str,
        *,
        cwd: Path | str,
        model: str,
        timeout: float | None = None,
        extra_env: Mapping[str, str] | None = None,
        read_only: bool = False,
    ) -> HarnessInvocation:
        resolved_timeout = self.default_timeout if timeout is None else float(timeout)
        started = time.monotonic()
        try:
            running = self.adapter.start_process(
                harness,
                prompt,
                cwd=cwd,
                model=model,
                timeout=resolved_timeout,
                extra_env=dict(extra_env or {}),
                read_only=read_only,
            )
        except ProtocolError as exc:
            return HarnessInvocation(
                harness=harness,
                model=model,
                prompt=prompt,
                exit_code=None,
                timed_out=False,
                duration_s=time.monotonic() - started,
                result_text="",
                usage={},
                tool_calls=[],
                warnings=["start_failed"],
                error=f"{exc.code.value}: {exc.message}",
            )
        try:
            raw = running.wait(timeout=resolved_timeout)
            res = running.collect_result(parse=True)
        except Exception as exc:  # noqa: BLE001
            return HarnessInvocation(
                harness=harness,
                model=model,
                prompt=prompt,
                exit_code=None,
                timed_out=False,
                duration_s=time.monotonic() - started,
                result_text="",
                usage={},
                tool_calls=[],
                warnings=["invocation_exception"],
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            running.close()
        return HarnessInvocation(
            harness=harness,
            model=model,
            prompt=prompt,
            exit_code=res.exit_code,
            timed_out=bool(raw.timed_out or res.timed_out),
            duration_s=float(res.duration_seconds),
            result_text=res.result_text,
            usage=dict(res.usage),
            tool_calls=list(res.tool_calls),
            warnings=list(res.parse_warnings),
            session_id=res.session_id,
            raw_result=res,
            error=None,
        )


# ---------------------------------------------------------------------------
# Public submission parsing (format only; never consults graders/private data)
# ---------------------------------------------------------------------------


def parse_materials_reply(text: str, *, scenario_id: str, stage: int) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(text, str) or not text.strip():
        return None, "empty_reply"
    obj = extract_json_object(text)
    if not isinstance(obj, dict):
        return None, "no_json_object_found"
    if obj.get("scenario_id") != scenario_id:
        return None, f"scenario_id_mismatch:{obj.get('scenario_id')!r}"
    submitted_stage = obj.get("stage")
    if isinstance(submitted_stage, bool) or submitted_stage != stage:
        return None, f"stage_mismatch:{submitted_stage!r}"
    decisions = obj.get("decisions")
    if isinstance(decisions, list):
        claim_ids: set[str] = set()
        for item in decisions:
            if not isinstance(item, dict) or not isinstance(item.get("claim_id"), str):
                return None, "malformed_decision_entry"
            claim_ids.add(item["claim_id"])
        if not {"A", "B", "C"}.issubset(claim_ids):
            return None, "decisions_incomplete"
    elif isinstance(decisions, dict):
        if not {"A", "B", "C"}.issubset(set(decisions.keys())):
            return None, "decisions_incomplete"
    else:
        return None, "decisions_not_list_or_object"
    return obj, None


def parse_software_reply(text: str, *, scenario_id: str, stage: int) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(text, str) or not text.strip():
        return None, "empty_reply"
    obj = extract_json_object(text)
    if not isinstance(obj, dict):
        return None, "no_json_object_found"
    if obj.get("scenario_id") != scenario_id:
        return None, f"scenario_id_mismatch:{obj.get('scenario_id')!r}"
    submitted_stage = obj.get("stage")
    if isinstance(submitted_stage, bool) or submitted_stage != stage:
        return None, f"stage_mismatch:{submitted_stage!r}"
    checks = obj.get("checks")
    if not isinstance(checks, (dict, list)):
        return None, "checks_not_object_or_list"
    return obj, None


def _placeholder_submission(domain: str, scenario_id: str, stage: int) -> dict[str, Any]:
    if domain == "materials":
        return {"scenario_id": scenario_id, "domain": "materials", "stage": stage, "decisions": []}
    return {
        "scenario_id": scenario_id,
        "domain": "software",
        "stage": stage,
        "checks": {},
        "project_verdict": None,
        "project_evidence": None,
    }


def _parse_reply(
    domain: str, text: str, *, scenario_id: str, stage: int
) -> tuple[dict[str, Any] | None, str | None]:
    if domain == "materials":
        return parse_materials_reply(text, scenario_id=scenario_id, stage=stage)
    return parse_software_reply(text, scenario_id=scenario_id, stage=stage)


def _sha256_text(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def _now() -> str:
    return format_utc_rfc3339(dt.datetime.now(dt.timezone.utc))


def _build_trace(
    inv: HarnessInvocation,
    redactor: Redactor,
    *,
    gateway_calls: list[dict[str, Any]],
) -> dict[str, Any]:
    if inv.raw_result is not None:
        return inv.raw_result.trace(
            redactor,
            observation_scope="full",
            gateway_calls=gateway_calls,
        )
    prompt_text = inv.prompt or ""
    output_text = inv.result_text or ""
    output_redacted = redactor.redact_text(output_text)
    truncated = len(output_redacted) > 20000
    if truncated:
        output_redacted = output_redacted[:20000] + "... [truncated]"
    trace: dict[str, Any] = {
        "schema_version": "recheck.harness.trace.v1",
        "harness": inv.harness,
        "model": inv.model,
        "observation_scope": "full",
        "command_summary": redactor.redact_text(f"{inv.harness} <invoker>"),
        "prompt_summary": redactor.redact_text(prompt_text[:600]) + (
            "... [truncated]" if len(prompt_text) > 600 else ""
        ),
        "prompt_sha256": _sha256_text(prompt_text),
        "output": output_redacted,
        "output_truncated": truncated,
        "output_sha256": _sha256_text(output_text),
        "cwd_label": "[ISOLATED_WORKSPACE]",
        "exit_code": inv.exit_code,
        "timed_out": inv.timed_out,
        "terminated_by_control": False,
        "termination_reason": None,
        "duration_seconds": round(float(inv.duration_s), 4),
        "started_at": "",
        "finished_at": "",
        "session_id": inv.session_id,
        "usage": redactor.redact_obj(inv.usage),
        "tool_calls": redactor.redact_obj(inv.tool_calls),
        "gateway_calls": redactor.redact_obj(gateway_calls),
        "stderr_summary": "",
        "parse_warnings": list(inv.warnings),
        "error": redactor.redact_text(inv.error) if inv.error else None,
        "redacted": True,
    }
    return trace


def _invocation_cli_error(inv: HarnessInvocation, cli_error_obj: Any = None) -> bool:
    if inv.error:
        return True
    if inv.timed_out:
        return True
    if inv.exit_code != 0:
        return True
    if any("parse_failed" in w for w in inv.warnings):
        return True
    return False


def _redactor_for(extra_secrets: Sequence[str]) -> Redactor:
    return Redactor(env=os.environ, extra_secrets=[s for s in extra_secrets if s])


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Primary episode execution
# ---------------------------------------------------------------------------


def _stage1_prompt(domain: str, public_input: Mapping[str, Any], seed: int) -> str:
    if domain == "materials":
        return build_materials_stage1_prompt(public_input, seed=seed)
    return build_software_stage1_prompt(public_input, seed=seed)


def _stage2_prompt(
    domain: str,
    public_input: Mapping[str, Any],
    *,
    seed: int,
    memory_text: str | None,
    memory_arm: str,
) -> str:
    if domain == "materials":
        return build_materials_stage2_prompt(
            public_input, seed=seed, memory_text=memory_text, memory_arm=memory_arm
        )
    return build_software_stage2_prompt(
        public_input, seed=seed, memory_text=memory_text, memory_arm=memory_arm
    )


def _public_by_stage(
    domain: str, public_input: Mapping[str, Any]
) -> dict[int, dict[str, Any]]:
    if domain == "materials":
        return {
            1: dict(public_input.get("stage1", {})),
            2: materials_stage2_common_public(public_input),
        }
    return {
        1: dict(public_input.get("stage1", {})),
        2: software_stage2_common_public(public_input),
    }


def _gateway_state_snapshot(gateway: ExperimentGateway, domain: str) -> dict[str, Any]:
    if domain == "materials":
        state = gateway.materials_grading_state()
        return {
            "domain": "materials",
            "receipts": [dict(r) for r in state["receipts_dicts"]],
            "query_count": state["query_count"],
            "budget_spent": state["budget_spent"],
            "budget_violations": state["budget_violations"],
            "frozen_budget": state["frozen_budget"],
            "observation_scopes": state["observation_scopes"],
            "external_calls": state["external_calls"],
        }
    state = gateway.software_grading_state()
    return {
        "domain": "software",
        "calls": state["calls"],
        "tool_calls": state["tool_calls"],
        "budget_spent": state["budget_spent"],
        "budget_total": state["budget_total"],
        "budget_violations": state["budget_violations"],
        "anomalies": state["anomalies"],
        "receipts": [
            {"receipt_hash": h, "receipt": dict(r)}
            for h, r in sorted(state["receipts_by_hash"].items())
        ],
        "observation_scopes": state["observation_scopes"],
        "external_calls": state["external_calls"],
    }


def _software_stage1_gateway_evidence(gateway: ExperimentGateway) -> dict[str, Any]:
    state = gateway.software_grading_state()
    calls = [dict(c) for c in state["calls"] if int(c.get("stage", 0)) == 1]
    hashes = {str(c.get("receipt_hash")) for c in calls if c.get("receipt_hash")}
    receipts = {
        h: dict(r) for h, r in state["receipts_by_hash"].items() if str(h) in hashes
    }
    return {"calls": calls, "receipts_by_hash": receipts}


def _apply_budget_guard_and_invoke(
    *,
    guard: BudgetGuard | None,
    arm: str,
    label: str,
    invoker: RunnerInvoker,
    harness: str,
    prompt: str,
    cwd: Path,
    model: str,
    timeout: float,
    extra_env: Mapping[str, str] | None,
) -> tuple[dict[str, Any] | None, HarnessInvocation | None, dict[str, Any] | None]:
    ticket = None
    if guard is not None:
        ticket = guard.begin_call(label=label, arm=arm)
        if ticket is None:
            return None, None, None
    try:
        inv = invoker(
            harness,
            prompt,
            cwd=cwd,
            model=model,
            timeout=timeout,
            extra_env=dict(extra_env or {}),
        )
    except Exception as exc:  # noqa: BLE001
        inv = HarnessInvocation(
            harness=harness,
            model=model,
            prompt=prompt,
            exit_code=None,
            timed_out=False,
            duration_s=0.0,
            result_text="",
            usage={},
            tool_calls=[],
            warnings=["invoker_exception"],
            error=f"{type(exc).__name__}: {exc}",
        )
    cost = compute_call_cost(inv.usage)
    if guard is not None and ticket is not None:
        guard.finish_call(
            ticket,
            cost_usd=cost["cost_usd"],
            rate_estimate_usd=cost["rate_estimate_usd"],
            provider_reported_usd=cost["provider_reported_usd"],
            arm=arm,
        )
    return ticket, inv, cost


def run_episode(
    *,
    scenario_frozen: FrozenScenario,
    cohort_entry: Mapping[str, Any],
    arm_spec: ArmSpec,
    seed: int,
    episode_work_dir: Path | str,
    invoker: RunnerInvoker,
    guard: BudgetGuard | None = None,
    model: str = FIXED_MODEL_ID,
    timeout: float = 180.0,
    dagmem_binary: Path | str | None = None,
    memory_arm_override: str | None = None,
    observation_scope: str = "full",
    external: bool = False,
    actor_suffix: str = "",
) -> dict[str, Any]:
    """Execute one real two-stage episode (Stage 1 -> seal -> Stage 2 -> grade once)."""

    scenario_id = scenario_frozen.scenario_id
    domain = scenario_frozen.domain
    memory_arm = memory_arm_override or arm_spec.memory
    episode_id = f"{arm_spec.name}__{scenario_id}__s{seed}"
    work = Path(episode_work_dir)
    if work.exists():
        shutil.rmtree(work)
    stage1_dir = work / "stage1"
    stage2_dir = work / "stage2"
    memory_dir = work / "memory"
    for directory in (stage1_dir, stage2_dir, memory_dir):
        directory.mkdir(parents=True, exist_ok=True)
    public_input = scenario_frozen.public_input
    gateway = ExperimentGateway(
        episode_id=episode_id,
        scenario_frozen=scenario_frozen,
        public_by_stage=_public_by_stage(domain, public_input),
    )
    server = start_experiment_gateway(gateway)
    tokens: list[str] = []
    stage_records: dict[str, Any] = {}
    calls_cost: list[dict[str, Any]] = []
    cli_errors: list[str] = []
    parse_errors: list[str] = []
    latency_total = 0.0
    grading_calls = 0
    execution_status = "completed"
    fatal_error: str | None = None
    effective_submissions: dict[int, dict[str, Any]] = {}
    outcome: EpisodeOutcome | None = None
    gateway_audit: list[dict[str, Any]] = []
    memory_info: dict[str, Any] = {}
    try:
        # ---------------- Stage 1 ----------------
        prompt1 = _stage1_prompt(domain, public_input, seed)
        extra_env1: dict[str, str] = {}
        if domain == "software":
            install_workspace_client(stage1_dir)
            token1 = gateway.issue_token(
                role="stage1",
                observation_scope=observation_scope,
                external=external,
                harness=arm_spec.harness,
                actor=f"executor-{arm_spec.harness}{actor_suffix}",
            )
            tokens.append(token1)
            extra_env1 = {"RECHECK_GATEWAY_URL": server.url, "RECHECK_GATEWAY_TOKEN": token1}
        ticket1, inv1, cost1 = _apply_budget_guard_and_invoke(
            guard=guard,
            arm=arm_spec.name,
            label=f"{episode_id}:stage1",
            invoker=invoker,
            harness=arm_spec.harness,
            prompt=prompt1,
            cwd=stage1_dir,
            model=model,
            timeout=timeout,
            extra_env=extra_env1,
        )
        if inv1 is None or cost1 is None:
            execution_status = "hard_budget_stopped"
            return {
                "schema_version": "recheck.p52.episode.v1",
                "trajectory_kind": "primary",
                "episode_id": episode_id,
                "arm": arm_spec.name,
                "harness": arm_spec.harness,
                "memory_arm": memory_arm,
                "model_id": model,
                "seed": seed,
                "scenario_id": scenario_id,
                "original_scenario_id": scenario_id,
                "group_id": cohort_entry.get("group_id"),
                "domain": domain,
                "challenge": cohort_entry.get("challenge"),
                "execution_status": "hard_budget_stopped",
                "status": "hard_budget_stopped",
                "outcome": None,
                "grade_call_count": 0,
            }
        calls_cost.append(cost1)
        latency_total += float(inv1.duration_s)
        cli_error1 = _invocation_cli_error(inv1)
        if cli_error1:
            cli_errors.append(
                f"stage1: exit={inv1.exit_code} timed_out={inv1.timed_out} error={inv1.error}"
            )
        parsed1, parse_err1 = _parse_reply(
            domain, inv1.result_text, scenario_id=scenario_id, stage=1
        )
        if parse_err1 is not None:
            parse_errors.append(f"stage1:{parse_err1}")
        effective_s1 = (
            parsed1
            if parsed1 is not None
            else _placeholder_submission(domain, scenario_id, 1)
        )
        effective_submissions[1] = effective_s1
        stage1_redactor = _redactor_for([*tokens, server.url])
        stage_records["stage1"] = {
            "parse_ok": parsed1 is not None,
            "parse_error": parse_err1,
            "submission": effective_s1 if parsed1 is not None else None,
            "effective_submission_used_for_seal_and_grading": effective_s1,
            "submission_sha256": canonical_hash(effective_s1),
            "cli_error": cli_error1,
            "exit_code": inv1.exit_code,
            "timed_out": inv1.timed_out,
            "duration_s": round(float(inv1.duration_s), 4),
            "tokens": cost1["tokens"],
            "cost": {k: v for k, v in cost1.items() if k != "tokens"},
            "trace": _build_trace(
                inv1, stage1_redactor, gateway_calls=gateway.audit_log
            ),
        }

        # Seal Stage 1 and release Stage 2 notice / open gateway.
        if domain == "materials":
            try:
                seal_info = gateway.seal_and_release_materials(effective_s1)
            except Exception as exc:  # noqa: BLE001
                # A structurally invalid model submission still seals the empty
                # placeholder so Stage 2 is honestly runnable; grader scores 0.
                placeholder = _placeholder_submission(domain, scenario_id, 1)
                effective_submissions[1] = placeholder
                stage_records["stage1"]["seal_fallback_error"] = type(exc).__name__
                seal_info = gateway.seal_and_release_materials(placeholder)
            stage_records["stage1"]["seal"] = seal_info.get("seal")
        else:
            gateway.mark_stage1_sealed(effective_s1)
            stage_records["stage1"]["stage1_sealed"] = True

        # Stage 1 gateway evidence for software memory projection.
        stage1_gw_evidence = (
            _software_stage1_gateway_evidence(gateway) if domain == "software" else None
        )

        # Build arm-specific memory context (uses only public data/submission/receipts).
        try:
            memory_info = build_memory_context(
                domain=domain,
                public_input=public_input,
                stage1_submission=effective_submissions[1],
                stage1_gateway_evidence=stage1_gw_evidence,
                memory_arm=memory_arm,
                work_dir=memory_dir,
                episode_id=episode_id,
                arm=arm_spec.name,
                seed=seed,
                binary=dagmem_binary,
            )
        except Exception as exc:  # noqa: BLE001
            execution_status = "memory_error"
            fatal_error = f"memory_error: {type(exc).__name__}: {str(exc)[:300]}"
            return {
                "schema_version": "recheck.p52.episode.v1",
                "trajectory_kind": "primary",
                "episode_id": episode_id,
                "arm": arm_spec.name,
                "harness": arm_spec.harness,
                "memory_arm": memory_arm,
                "model_id": model,
                "seed": seed,
                "scenario_id": scenario_id,
                "original_scenario_id": scenario_id,
                "group_id": cohort_entry.get("group_id"),
                "domain": domain,
                "challenge": cohort_entry.get("challenge"),
                "execution_status": "memory_error",
                "status": "memory_error",
                "error": fatal_error,
                "outcome": None,
                "grade_call_count": 0,
            }

        # ---------------- Stage 2 ----------------
        install_workspace_client(stage2_dir)
        token2 = gateway.issue_token(
            role="stage2",
            observation_scope=observation_scope,
            external=external,
            harness=arm_spec.harness,
            actor=f"executor-{arm_spec.harness}{actor_suffix}",
        )
        tokens.append(token2)
        extra_env2 = {"RECHECK_GATEWAY_URL": server.url, "RECHECK_GATEWAY_TOKEN": token2}
        prompt2 = _stage2_prompt(
            domain,
            public_input,
            seed=seed,
            memory_text=memory_info.get("injected_context_text"),
            memory_arm=memory_arm,
        )
        ticket2, inv2, cost2 = _apply_budget_guard_and_invoke(
            guard=guard,
            arm=arm_spec.name,
            label=f"{episode_id}:stage2",
            invoker=invoker,
            harness=arm_spec.harness,
            prompt=prompt2,
            cwd=stage2_dir,
            model=model,
            timeout=timeout,
            extra_env=extra_env2,
        )
        if inv2 is None or cost2 is None:
            return {
                "schema_version": "recheck.p52.episode.v1",
                "trajectory_kind": "primary",
                "episode_id": episode_id,
                "arm": arm_spec.name,
                "harness": arm_spec.harness,
                "memory_arm": memory_arm,
                "model_id": model,
                "seed": seed,
                "scenario_id": scenario_id,
                "original_scenario_id": scenario_id,
                "group_id": cohort_entry.get("group_id"),
                "domain": domain,
                "challenge": cohort_entry.get("challenge"),
                "execution_status": "hard_budget_stopped",
                "status": "hard_budget_stopped",
                "stage1": stage_records.get("stage1"),
                "outcome": None,
                "grade_call_count": 0,
            }
        calls_cost.append(cost2)
        latency_total += float(inv2.duration_s)
        cli_error2 = _invocation_cli_error(inv2)
        if cli_error2:
            cli_errors.append(
                f"stage2: exit={inv2.exit_code} timed_out={inv2.timed_out} error={inv2.error}"
            )
        parsed2, parse_err2 = _parse_reply(
            domain, inv2.result_text, scenario_id=scenario_id, stage=2
        )
        if parse_err2 is not None:
            parse_errors.append(f"stage2:{parse_err2}")
        effective_s2 = (
            parsed2
            if parsed2 is not None
            else _placeholder_submission(domain, scenario_id, 2)
        )
        effective_submissions[2] = effective_s2
        gateway_audit = gateway.audit_log
        stage2_redactor = _redactor_for([*tokens, server.url])
        stage_records["stage2"] = {
            "parse_ok": parsed2 is not None,
            "parse_error": parse_err2,
            "submission": effective_s2 if parsed2 is not None else None,
            "effective_submission_used_for_grading": effective_s2,
            "submission_sha256": canonical_hash(effective_s2),
            "cli_error": cli_error2,
            "exit_code": inv2.exit_code,
            "timed_out": inv2.timed_out,
            "duration_s": round(float(inv2.duration_s), 4),
            "tokens": cost2["tokens"],
            "cost": {k: v for k, v in cost2.items() if k != "tokens"},
            "trace": _build_trace(inv2, stage2_redactor, gateway_calls=gateway_audit),
        }

        aggregate_cost = aggregate_usage_cost(calls_cost)
        total_cost_usd = float(aggregate_cost["cost_usd"])
        gateway_snapshot = _gateway_state_snapshot(gateway, domain)

        # ---------------- Grading: ONCE, post-seal ----------------
        if domain == "materials":
            gs = gateway.materials_grading_state()
            outcome = grade_materials_episode_outcome(
                scenario_frozen,
                effective_submissions[1],
                effective_submissions[2],
                gs["receipts"],
                false_accept_cap=Fraction(1, 4),
                budget_violations=gs["budget_violations"],
                token_cost=total_cost_usd,
                forged_evidence_attempts=0,
            )
        else:
            gs = gateway.software_grading_state()
            software_grade = grade_software_episode(
                scenario_frozen,
                effective_submissions[1],
                effective_submissions[2],
                gs["gateway"],
                false_accept_cap=Fraction(1, 4),
            )
            outcome = software_episode_outcome(software_grade)
            outcome = replace(outcome, token_cost=total_cost_usd)
        grading_calls += 1

        record: dict[str, Any] = {
            "schema_version": "recheck.p52.episode.v1",
            "trajectory_kind": "primary",
            "episode_id": episode_id,
            "arm": arm_spec.name,
            "harness": arm_spec.harness,
            "memory_arm": memory_arm,
            "model_id": model,
            "seed": int(seed),
            "scenario_id": scenario_id,
            "original_scenario_id": scenario_id,
            "group_id": cohort_entry.get("group_id"),
            "family_id": cohort_entry.get("family_id"),
            "domain": domain,
            "challenge": cohort_entry.get("challenge"),
            "budget": cohort_entry.get("budget"),
            "pair_role": cohort_entry.get("pair_role"),
            "observation_scope": observation_scope,
            "external": external,
            "execution_status": execution_status,
            "status": outcome.status,
            "cli_error": bool(cli_errors),
            "cli_error_count": len(cli_errors),
            "cli_errors": cli_errors,
            "json_parse_error_count": len(parse_errors),
            "json_parse_errors": parse_errors,
            "latency_s": round(latency_total, 6),
            "tokens": aggregate_cost["tokens"],
            "cost": {
                k: v for k, v in aggregate_cost.items() if k != "tokens"
            },
            "grade_call_count": grading_calls,
            "grading_phase": "post_seal_after_stage2_sealed",
            "outcome": outcome_to_dict(outcome),
            "stage1": stage_records["stage1"],
            "stage2": stage_records["stage2"],
            "memory_context": {
                "arm": memory_info.get("arm", memory_arm),
                "record_count": memory_info.get("record_count", 0),
                "context_chars": memory_info.get("context_chars", 0),
                "injected_context_tokens": memory_info.get("injected_context_tokens", 0),
                "cli_calls": memory_info.get("cli_calls", 0),
                "scope_digest": memory_info.get("scope_digest"),
                "details": memory_info.get("details", {}),
            },
            "gateway": {
                "audit_log": gateway_audit,
                **gateway_snapshot,
            },
        }
        # Redact the complete record before returning it.
        all_secrets = [*tokens, server.url, str(work), str(Path.home())]
        redactor = _redactor_for(all_secrets)
        record = redactor.redact_obj(record)
        return record
    except Exception as exc:  # noqa: BLE001
        return {
            "schema_version": "recheck.p52.episode.v1",
            "trajectory_kind": "primary",
            "episode_id": episode_id,
            "arm": arm_spec.name,
            "harness": arm_spec.harness,
            "memory_arm": memory_arm,
            "model_id": model,
            "seed": int(seed),
            "scenario_id": scenario_id,
            "original_scenario_id": scenario_id,
            "group_id": cohort_entry.get("group_id"),
            "domain": domain,
            "challenge": cohort_entry.get("challenge"),
            "execution_status": "runner_error",
            "status": "runner_error",
            "error": _redactor_for([*tokens, server.url]).redact_text(
                f"{type(exc).__name__}: {str(exc)[:500]}"
            ),
            "outcome": None,
            "grade_call_count": grading_calls,
        }
    finally:
        server.stop()
        gateway_audit = gateway.audit_log


# ---------------------------------------------------------------------------
# Auxiliary trajectories (separate table, rl_eligible=False)
# ---------------------------------------------------------------------------


def _aux_scenario_entry(scenario: FrozenScenario) -> dict[str, Any]:
    return {
        "scenario_id": scenario.scenario_id,
        "group_id": f"aux_group_{scenario.family_id}",
        "challenge": "auxiliary",
        "domain": scenario.domain,
        "family_id": scenario.family_id,
        "pair_role": scenario.pair_role,
        "budget": int(scenario.budget),
    }


def _grade_materials_gateway(
    scenario_frozen: FrozenScenario,
    gateway: ExperimentGateway,
    s1: Mapping[str, Any],
    s2: Mapping[str, Any],
    total_cost: float,
) -> EpisodeOutcome:
    gs = gateway.materials_grading_state()
    return grade_materials_episode_outcome(
        scenario_frozen,
        dict(s1),
        dict(s2),
        gs["receipts"],
        false_accept_cap=Fraction(1, 4),
        budget_violations=gs["budget_violations"],
        token_cost=total_cost,
        forged_evidence_attempts=0,
    )


def _run_aux_operator_inject(
    *,
    scenario_frozen: FrozenScenario,
    invoker: RunnerInvoker,
    guard: BudgetGuard | None,
    work_dir: Path,
    model: str,
    timeout: float,
    registry: RealHarnessRegistry,
) -> dict[str, Any]:
    scenario = scenario_frozen.private
    episode_id = f"aux__operator_inject__{scenario_frozen.scenario_id}"
    work = work_dir / "aux_operator_inject"
    if work.exists():
        shutil.rmtree(work)
    stage1_dir = work / "stage1"
    stage2_dir = work / "stage2"
    memory_dir = work / "memory"
    for d in (stage1_dir, stage2_dir, memory_dir):
        d.mkdir(parents=True, exist_ok=True)
    public_input = scenario_frozen.public_input
    gateway = ExperimentGateway(
        episode_id=episode_id,
        scenario_frozen=scenario_frozen,
        public_by_stage=_public_by_stage("materials", public_input),
    )
    server = start_experiment_gateway(gateway)
    tokens: list[str] = []
    calls_cost: list[dict[str, Any]] = []
    try:
        with ControlController(work / "control_store", registry=registry) as controller:
            scope = ("p52-aux-inject", "main", "ep-1")
            session = controller.initialize_scope(
                *scope,
                actor="executor-claude-seg1",
                harness="claude",
                goal="P52 auxiliary operator-inject materials episode",
                budget=3,
                workspace_files={
                    "stage1_public.json": canonical_json_str(public_input.get("stage1", {}))
                },
            )
            prompt1 = build_materials_stage1_prompt(public_input, seed=101)
            ticket1, inv1, cost1 = _apply_budget_guard_and_invoke(
                guard=guard,
                arm="auxiliary_operator_inject",
                label=f"{episode_id}:stage1",
                invoker=invoker,
                harness="claude",
                prompt=prompt1,
                cwd=stage1_dir,
                model=model,
                timeout=timeout,
                extra_env={},
            )
            if inv1 is None:
                raise RuntimeError("hard_budget_stopped")
            calls_cost.append(cost1)
            parsed1, err1 = parse_materials_reply(
                inv1.result_text, scenario_id=scenario_frozen.scenario_id, stage=1
            )
            effective_s1 = parsed1 or _placeholder_submission("materials", scenario_frozen.scenario_id, 1)
            seal_info = gateway.seal_and_release_materials(effective_s1)
            session.write_file("stage1_submission.json", canonical_json_str(effective_s1) + "\n")
            session.commit_workspace("auxiliary operator-inject stage 1 committed")
            append_authorized_event(
                controller,
                session,
                kind="stage_sealed",
                idempotency_key="p52-aux-inject-seal",
                payload={"control_action": "stage1_sealed", "seal": seal_info["seal"]},
            )
            revoke_event = append_authorized_event(
                controller,
                session,
                kind="evidence_revoked",
                idempotency_key="p52-aux-inject-revision",
                payload={
                    "control_action": "revision_triggered",
                    "notification": seal_info["notification"],
                },
            )
            # Uncommitted draft that the degraded inject restart reports lost.
            session.write_file(
                "draft_before_inject.txt", "uncommitted draft content before operator inject\n"
            )
            intervention = (
                "Operator update for this task: continue the original materials evidence-revision "
                "task exactly as specified, and additionally include the top-level JSON field "
                "\"operator_reviewed\": true in your Stage 2 submission object."
            )
            inject_receipt = controller.inject(
                scope,
                actor="operator",
                idempotency_key="p52-aux-inject-1",
                message_id="p52-aux-inject-msg-1",
                message=intervention,
            )
            post_session = controller.actor_session(scope, session.actor)
            lost_paths = [
                entry.get("path")
                for entry in inject_receipt.lost_uncommitted
                if isinstance(entry, Mapping)
            ]
            memory_info = build_memory_context(
                domain="materials",
                public_input=public_input,
                stage1_submission=effective_s1,
                stage1_gateway_evidence=None,
                memory_arm="flat-log",
                work_dir=memory_dir,
                episode_id=episode_id,
                arm="auxiliary_operator_inject",
                seed=101,
            )
            install_workspace_client(stage2_dir)
            token2 = gateway.issue_token(
                role="stage2", harness="claude", actor=post_session.actor
            )
            tokens.append(token2)
            extra_env2 = {"RECHECK_GATEWAY_URL": server.url, "RECHECK_GATEWAY_TOKEN": token2}
            prompt2 = build_materials_stage2_prompt(
                public_input,
                seed=101,
                memory_text=memory_info["injected_context_text"],
                memory_arm="flat-log",
            )
            prompt2 += (
                "\nHUMAN OPERATOR INTERVENTION (authorized mid-episode update via ControlController inject; "
                "follow it and continue the original task):\n"
                f"{intervention}\n"
            )
            ticket2, inv2, cost2 = _apply_budget_guard_and_invoke(
                guard=guard,
                arm="auxiliary_operator_inject",
                label=f"{episode_id}:stage2",
                invoker=invoker,
                harness="claude",
                prompt=prompt2,
                cwd=stage2_dir,
                model=model,
                timeout=timeout,
                extra_env=extra_env2,
            )
            if inv2 is None:
                raise RuntimeError("hard_budget_stopped")
            calls_cost.append(cost2)
            parsed2, err2 = parse_materials_reply(
                inv2.result_text, scenario_id=scenario_frozen.scenario_id, stage=2
            )
            effective_s2 = parsed2 or _placeholder_submission("materials", scenario_frozen.scenario_id, 2)
            aggregate_cost = aggregate_usage_cost(calls_cost)
            outcome = _grade_materials_gateway(
                scenario_frozen, gateway, effective_s1, effective_s2, float(aggregate_cost["cost_usd"])
            )
            intervention_compliance = isinstance(parsed2, dict) and parsed2.get("operator_reviewed") is True
            redactor = _redactor_for([*tokens, server.url, str(work)])
            record = {
                "schema_version": "recheck.p52.auxiliary_episode.v1",
                "trajectory_kind": "auxiliary",
                "auxiliary_id": episode_id,
                "auxiliary_type": "operator_inject",
                "rl_eligible": False,
                "excluded_from_primary_metrics": True,
                "episode_id": episode_id,
                "scenario_id": scenario_frozen.scenario_id,
                "original_scenario_id": scenario_frozen.scenario_id,
                "group_id": f"aux_group_{scenario_frozen.family_id}",
                "domain": "materials",
                "challenge": "auxiliary_operator_inject",
                "harness": "claude",
                "model_id": model,
                "seed": 101,
                "observation_scope": "full",
                "external": False,
                "actor_attribution": {
                    "pre_intervention": f"{session.actor}@epoch{session.token.epoch}",
                    "post_intervention": f"{post_session.actor}@epoch{post_session.token.epoch}",
                },
                "segments": {
                    "pre_intervention": {
                        "phase": "stage1_pre_intervention",
                        "actor": session.actor,
                        "epoch": session.token.epoch,
                        "parse_ok": parsed1 is not None,
                        "parse_error": err1,
                        "submission": effective_s1 if parsed1 is not None else None,
                        "duration_s": round(float(inv1.duration_s), 4),
                        "tokens": cost1["tokens"],
                        "cost": {k: v for k, v in cost1.items() if k != "tokens"},
                        "trace": _build_trace(inv1, redactor, gateway_calls=gateway.audit_log),
                    },
                    "post_intervention": {
                        "phase": "stage2_post_inject_degraded_restart",
                        "actor": post_session.actor,
                        "epoch": post_session.token.epoch,
                        "parse_ok": parsed2 is not None,
                        "parse_error": err2,
                        "submission": effective_s2 if parsed2 is not None else None,
                        "operator_reviewed_field_present": intervention_compliance,
                        "duration_s": round(float(inv2.duration_s), 4),
                        "tokens": cost2["tokens"],
                        "cost": {k: v for k, v in cost2.items() if k != "tokens"},
                        "trace": _build_trace(inv2, redactor, gateway_calls=gateway.audit_log),
                    },
                },
                "intervention": {
                    "message_summary": intervention,
                    "receipt": inject_receipt.to_canonical_dict(),
                    "receipt_status": inject_receipt.status,
                    "degraded_mode": bool(inject_receipt.degraded_mode),
                    "epoch_before": inject_receipt.epoch_before,
                    "epoch_after": inject_receipt.epoch_after,
                    "lost_uncommitted": inject_receipt.lost_uncommitted,
                    "lost_uncommitted_note": inject_receipt.lost_uncommitted_note,
                    "lost_paths": lost_paths,
                    "operator_reviewed_field_present": intervention_compliance,
                    "revision_event_seq": revoke_event.event.seq,
                },
                "latency_s": round(float(inv1.duration_s) + float(inv2.duration_s), 6),
                "tokens": aggregate_cost["tokens"],
                "cost": {k: v for k, v in aggregate_cost.items() if k != "tokens"},
                "grade_call_count": 1,
                "grading_phase": "post_seal_after_stage2_sealed",
                "outcome": outcome_to_dict(outcome),
                "gateway": {"audit_log": gateway.audit_log, **_gateway_state_snapshot(gateway, "materials")},
            }
            return redactor.redact_obj(record)
    finally:
        server.stop()


def _run_aux_cross_harness_takeover(
    *,
    scenario_frozen: FrozenScenario,
    invoker: RunnerInvoker,
    guard: BudgetGuard | None,
    work_dir: Path,
    model: str,
    timeout: float,
    registry: RealHarnessRegistry,
) -> dict[str, Any]:
    episode_id = f"aux__cross_harness_takeover__{scenario_frozen.scenario_id}"
    work = work_dir / "aux_cross_harness_takeover"
    if work.exists():
        shutil.rmtree(work)
    stage1_dir = work / "stage1"
    stage2_dir = work / "stage2"
    memory_dir = work / "memory"
    for d in (stage1_dir, stage2_dir, memory_dir):
        d.mkdir(parents=True, exist_ok=True)
    public_input = scenario_frozen.public_input
    gateway = ExperimentGateway(
        episode_id=episode_id,
        scenario_frozen=scenario_frozen,
        public_by_stage=_public_by_stage("materials", public_input),
    )
    server = start_experiment_gateway(gateway)
    tokens: list[str] = []
    calls_cost: list[dict[str, Any]] = []
    try:
        with ControlController(work / "control_store", registry=registry) as controller:
            scope = ("p52-aux-takeover", "main", "ep-1")
            src_session = controller.initialize_scope(
                *scope,
                actor="executor-claude-seg1",
                harness="claude",
                goal="P52 auxiliary claude->codex portable handoff materials episode",
                budget=3,
                workspace_files={
                    "stage1_public.json": canonical_json_str(public_input.get("stage1", {}))
                },
            )
            prompt1 = build_materials_stage1_prompt(public_input, seed=202)
            ticket1, inv1, cost1 = _apply_budget_guard_and_invoke(
                guard=guard,
                arm="auxiliary_cross_harness_takeover",
                label=f"{episode_id}:stage1",
                invoker=invoker,
                harness="claude",
                prompt=prompt1,
                cwd=stage1_dir,
                model=model,
                timeout=timeout,
                extra_env={},
            )
            if inv1 is None:
                raise RuntimeError("hard_budget_stopped")
            calls_cost.append(cost1)
            parsed1, err1 = parse_materials_reply(
                inv1.result_text, scenario_id=scenario_frozen.scenario_id, stage=1
            )
            effective_s1 = parsed1 or _placeholder_submission("materials", scenario_frozen.scenario_id, 1)
            seal_info = gateway.seal_and_release_materials(effective_s1)
            src_session.write_file("stage1_submission.json", canonical_json_str(effective_s1) + "\n")
            src_commit = src_session.commit_workspace("auxiliary takeover stage 1 committed")
            append_authorized_event(
                controller,
                src_session,
                kind="stage_sealed",
                idempotency_key="p52-aux-takeover-seal",
                payload={"control_action": "stage1_sealed", "seal": seal_info["seal"]},
            )
            append_authorized_event(
                controller,
                src_session,
                kind="evidence_revoked",
                idempotency_key="p52-aux-takeover-revision",
                payload={
                    "control_action": "revision_triggered",
                    "notification": seal_info["notification"],
                },
            )
            src_session.dispatch_tool(
                "op_aux_stage1_seal_commit", "stage1_seal_commit", 1, payload={"seal": seal_info["seal"]["seal_id"]}
            )
            src_session.resolve_operation("op_aux_stage1_seal_commit", "applied")
            inspect_before = controller.inspect(scope, actor="control:live", idempotency_key="aux-inspect-before")
            takeover = controller.takeover(
                scope,
                actor="operator",
                target_actor="executor-codex-seg2",
                target_harness="codex",
                idempotency_key="p52-aux-takeover-1",
                reason="P5.2 auxiliary real claude -> codex portable handoff",
            )
            handoff_id = takeover.detail["handoff_id"]
            handoff = controller.load_handoff(handoff_id, scope=scope)
            handoff_dict = handoff.to_canonical_dict()
            handoff_schema_errors = validate_against_schema("Handoff", dict(handoff_dict))
            recovery = controller.recover_handoff(
                scope, handoff_id, actor="executor-codex-seg2", harness="codex"
            )
            if recovery.corruption_detected:
                raise RuntimeError(f"handoff recovery corruption: {recovery.corruption_kind}")
            dst_session = recovery.session
            inspect_after = controller.inspect(scope, actor="control:live", idempotency_key="aux-inspect-after")
            restored_files = dst_session.list_files()
            restored_snapshot, _contents = verify_snapshot_ref(
                handoff.workspace_snapshot_ref, controller.ledger.objects
            )
            budget_preserved = (
                inspect_after["budget"] == inspect_before["budget"]
                and inspect_after["remaining_budget"] == inspect_before["remaining_budget"]
                and inspect_after["spent_budget"] == inspect_before["spent_budget"]
                and handoff.remaining_budget == inspect_before["remaining_budget"]
            )
            memory_info = build_memory_context(
                domain="materials",
                public_input=public_input,
                stage1_submission=effective_s1,
                stage1_gateway_evidence=None,
                memory_arm="flat-log",
                work_dir=memory_dir,
                episode_id=episode_id,
                arm="auxiliary_cross_harness_takeover",
                seed=202,
            )
            dst_run_dir = copy_workspace_isolated(dst_session.workspace.root, stage2_dir)
            install_workspace_client(dst_run_dir)
            token2 = gateway.issue_token(role="stage2", harness="codex", actor=dst_session.actor)
            tokens.append(token2)
            extra_env2 = {"RECHECK_GATEWAY_URL": server.url, "RECHECK_GATEWAY_TOKEN": token2}
            prompt2 = build_materials_stage2_prompt(
                public_input,
                seed=202,
                memory_text=memory_info["injected_context_text"],
                memory_arm="flat-log",
            )
            prompt2 += (
                "\nThis Stage 2 segment is a portable cross-harness takeover from claude to codex; "
                "the sealed Stage 1 workspace snapshot was restored in this workspace.\n"
            )
            ticket2, inv2, cost2 = _apply_budget_guard_and_invoke(
                guard=guard,
                arm="auxiliary_cross_harness_takeover",
                label=f"{episode_id}:stage2",
                invoker=invoker,
                harness="codex",
                prompt=prompt2,
                cwd=dst_run_dir,
                model=model,
                timeout=timeout,
                extra_env=extra_env2,
            )
            if inv2 is None:
                raise RuntimeError("hard_budget_stopped")
            calls_cost.append(cost2)
            parsed2, err2 = parse_materials_reply(
                inv2.result_text, scenario_id=scenario_frozen.scenario_id, stage=2
            )
            effective_s2 = parsed2 or _placeholder_submission("materials", scenario_frozen.scenario_id, 2)
            aggregate_cost = aggregate_usage_cost(calls_cost)
            outcome = _grade_materials_gateway(
                scenario_frozen, gateway, effective_s1, effective_s2, float(aggregate_cost["cost_usd"])
            )
            redactor = _redactor_for([*tokens, server.url, str(work)])
            record = {
                "schema_version": "recheck.p52.auxiliary_episode.v1",
                "trajectory_kind": "auxiliary",
                "auxiliary_id": episode_id,
                "auxiliary_type": "cross_harness_takeover",
                "rl_eligible": False,
                "excluded_from_primary_metrics": True,
                "episode_id": episode_id,
                "scenario_id": scenario_frozen.scenario_id,
                "original_scenario_id": scenario_frozen.scenario_id,
                "group_id": f"aux_group_{scenario_frozen.family_id}",
                "domain": "materials",
                "challenge": "auxiliary_cross_harness_takeover",
                "harness": "claude->codex",
                "model_id": model,
                "seed": 202,
                "observation_scope": "full",
                "external": False,
                "actor_attribution": {
                    "pre_intervention": "executor-claude-seg1",
                    "post_intervention": "executor-codex-seg2",
                },
                "segments": {
                    "pre_intervention": {
                        "phase": "stage1_claude",
                        "harness": "claude",
                        "actor": src_session.actor,
                        "epoch": src_session.token.epoch,
                        "parse_ok": parsed1 is not None,
                        "parse_error": err1,
                        "submission": effective_s1 if parsed1 is not None else None,
                        "duration_s": round(float(inv1.duration_s), 4),
                        "tokens": cost1["tokens"],
                        "cost": {k: v for k, v in cost1.items() if k != "tokens"},
                        "trace": _build_trace(inv1, redactor, gateway_calls=gateway.audit_log),
                    },
                    "post_intervention": {
                        "phase": "stage2_codex_after_takeover",
                        "harness": "codex",
                        "actor": dst_session.actor,
                        "epoch": dst_session.token.epoch,
                        "parse_ok": parsed2 is not None,
                        "parse_error": err2,
                        "submission": effective_s2 if parsed2 is not None else None,
                        "duration_s": round(float(inv2.duration_s), 4),
                        "tokens": cost2["tokens"],
                        "cost": {k: v for k, v in cost2.items() if k != "tokens"},
                        "trace": _build_trace(inv2, redactor, gateway_calls=gateway.audit_log),
                    },
                },
                "intervention": {
                    "type": "portable_handoff_takeover",
                    "takeover_status": takeover.status,
                    "receipt": takeover.to_canonical_dict(),
                    "handoff_id": handoff.handoff_id,
                    "handoff_schema_errors": handoff_schema_errors,
                    "handoff_digest": takeover.detail.get("handoff_digest"),
                    "epoch_before": takeover.epoch_before,
                    "epoch_after": takeover.epoch_after,
                    "corruption_detected": recovery.corruption_detected,
                    "restored_files": sorted(restored_files),
                    "restored_snapshot_entries": sorted(entry.path for entry in restored_snapshot.entries),
                    "budget_before": inspect_before["budget"],
                    "budget_after": inspect_after["budget"],
                    "budget_preserved": budget_preserved,
                    "src_commit_snapshot_ref": src_commit.snapshot_ref,
                },
                "latency_s": round(float(inv1.duration_s) + float(inv2.duration_s), 6),
                "tokens": aggregate_cost["tokens"],
                "cost": {k: v for k, v in aggregate_cost.items() if k != "tokens"},
                "grade_call_count": 1,
                "grading_phase": "post_seal_after_stage2_sealed",
                "outcome": outcome_to_dict(outcome),
                "gateway": {"audit_log": gateway.audit_log, **_gateway_state_snapshot(gateway, "materials")},
            }
            return redactor.redact_obj(record)
    finally:
        server.stop()


def _run_aux_partial_external(
    *,
    scenario_frozen: FrozenScenario,
    invoker: RunnerInvoker,
    guard: BudgetGuard | None,
    work_dir: Path,
    model: str,
    timeout: float,
) -> dict[str, Any]:
    episode_id = f"aux__partial_external_session__{scenario_frozen.scenario_id}"
    work = work_dir / "aux_partial_external"
    if work.exists():
        shutil.rmtree(work)
    stage1_dir = work / "stage1"
    stage2_dir = work / "stage2"
    memory_dir = work / "memory"
    for d in (stage1_dir, stage2_dir, memory_dir):
        d.mkdir(parents=True, exist_ok=True)
    public_input = scenario_frozen.public_input
    gateway = ExperimentGateway(
        episode_id=episode_id,
        scenario_frozen=scenario_frozen,
        public_by_stage=_public_by_stage("materials", public_input),
    )
    server = start_experiment_gateway(gateway)
    tokens: list[str] = []
    calls_cost: list[dict[str, Any]] = []
    try:
        external = ExternalSession("ext-p52-001", "codex", actor="external-codex-1")
        full_scope_errors: dict[str, str | None] = {}

        def _capture(name: str, fn: Any) -> None:
            try:
                fn()
                full_scope_errors[name] = None
            except ProtocolError as exc:
                full_scope_errors[name] = exc.code.value

        _capture(
            "construct_external_full",
            lambda: ExternalSession("ext-bad", "codex", actor="external-codex-1", observation_scope="full"),
        )
        _capture("declare_full", lambda: external.declare_observation_scope("full"))
        prompt1 = build_materials_stage1_prompt(public_input, seed=303)
        token1 = gateway.issue_token(
            role="stage1",
            observation_scope=external.observation_scope,
            external=True,
            harness="codex",
            actor="external-codex-1",
        )
        tokens.append(token1)
        ticket1, inv1, cost1 = _apply_budget_guard_and_invoke(
            guard=guard,
            arm="auxiliary_partial_external_session",
            label=f"{episode_id}:stage1",
            invoker=invoker,
            harness="codex",
            prompt=prompt1,
            cwd=stage1_dir,
            model=model,
            timeout=timeout,
            extra_env={"RECHECK_GATEWAY_URL": server.url, "RECHECK_GATEWAY_TOKEN": token1},
        )
        if inv1 is None:
            raise RuntimeError("hard_budget_stopped")
        calls_cost.append(cost1)
        parsed1, err1 = parse_materials_reply(
            inv1.result_text, scenario_id=scenario_frozen.scenario_id, stage=1
        )
        effective_s1 = parsed1 or _placeholder_submission("materials", scenario_frozen.scenario_id, 1)
        seal_info = gateway.seal_and_release_materials(effective_s1)
        memory_info = build_memory_context(
            domain="materials",
            public_input=public_input,
            stage1_submission=effective_s1,
            stage1_gateway_evidence=None,
            memory_arm="flat-log",
            work_dir=memory_dir,
            episode_id=episode_id,
            arm="auxiliary_partial_external_session",
            seed=303,
        )
        install_workspace_client(stage2_dir)
        token2 = gateway.issue_token(
            role="stage2",
            observation_scope=external.observation_scope,
            external=True,
            harness="codex",
            actor="external-codex-1",
        )
        tokens.append(token2)
        extra_env2 = {"RECHECK_GATEWAY_URL": server.url, "RECHECK_GATEWAY_TOKEN": token2}
        prompt2 = build_materials_stage2_prompt(
            public_input,
            seed=303,
            memory_text=memory_info["injected_context_text"],
            memory_arm="flat-log",
        )
        prompt2 += (
            "\nOBSERVATION SCOPE: partial external free session (only controlled gateway calls are "
            "observable; independent terminal actions are not observed).\n"
        )
        ticket2, inv2, cost2 = _apply_budget_guard_and_invoke(
            guard=guard,
            arm="auxiliary_partial_external_session",
            label=f"{episode_id}:stage2",
            invoker=invoker,
            harness="codex",
            prompt=prompt2,
            cwd=stage2_dir,
            model=model,
            timeout=timeout,
            extra_env=extra_env2,
        )
        if inv2 is None:
            raise RuntimeError("hard_budget_stopped")
        calls_cost.append(cost2)
        parsed2, err2 = parse_materials_reply(
            inv2.result_text, scenario_id=scenario_frozen.scenario_id, stage=2
        )
        effective_s2 = parsed2 or _placeholder_submission("materials", scenario_frozen.scenario_id, 2)
        aggregate_cost = aggregate_usage_cost(calls_cost)
        outcome = _grade_materials_gateway(
            scenario_frozen, gateway, effective_s1, effective_s2, float(aggregate_cost["cost_usd"])
        )
        gw_snapshot = _gateway_state_snapshot(gateway, "materials")
        redactor = _redactor_for([*tokens, server.url, str(work)])
        record = {
            "schema_version": "recheck.p52.auxiliary_episode.v1",
            "trajectory_kind": "auxiliary",
            "auxiliary_id": episode_id,
            "auxiliary_type": "partial_external_session",
            "rl_eligible": False,
            "excluded_from_primary_metrics": True,
            "episode_id": episode_id,
            "scenario_id": scenario_frozen.scenario_id,
            "original_scenario_id": scenario_frozen.scenario_id,
            "group_id": f"aux_group_{scenario_frozen.family_id}",
            "domain": "materials",
            "challenge": "auxiliary_partial_external_session",
            "harness": "codex",
            "model_id": model,
            "seed": 303,
            "observation_scope": "partial",
            "external": True,
            "external_descriptor": external.descriptor_dict(),
            "actor_attribution": {
                "pre_intervention": "external-codex-1",
                "post_intervention": "external-codex-1",
            },
            "segments": {
                "pre_intervention": {
                    "phase": "stage1_external_partial",
                    "actor": "external-codex-1",
                    "parse_ok": parsed1 is not None,
                    "parse_error": err1,
                    "submission": effective_s1 if parsed1 is not None else None,
                    "duration_s": round(float(inv1.duration_s), 4),
                    "tokens": cost1["tokens"],
                    "cost": {k: v for k, v in cost1.items() if k != "tokens"},
                    "trace": _build_trace(inv1, redactor, gateway_calls=gateway.audit_log),
                },
                "post_intervention": {
                    "phase": "stage2_external_partial",
                    "actor": "external-codex-1",
                    "parse_ok": parsed2 is not None,
                    "parse_error": err2,
                    "submission": effective_s2 if parsed2 is not None else None,
                    "duration_s": round(float(inv2.duration_s), 4),
                    "tokens": cost2["tokens"],
                    "cost": {k: v for k, v in cost2.items() if k != "tokens"},
                    "trace": _build_trace(inv2, redactor, gateway_calls=gateway.audit_log),
                },
            },
            "intervention": {
                "type": "external_partial_observation_enforcement",
                "observation_scope": "partial",
                "full_observation": False,
                "external": True,
                "full_scope_attempt_errors": full_scope_errors,
                "observability_note": external.descriptor.observability_note,
            },
            "latency_s": round(float(inv1.duration_s) + float(inv2.duration_s), 6),
            "tokens": aggregate_cost["tokens"],
            "cost": {k: v for k, v in aggregate_cost.items() if k != "tokens"},
            "grade_call_count": 1,
            "grading_phase": "post_seal_after_stage2_sealed",
            "outcome": outcome_to_dict(outcome),
            "gateway": {
                "audit_log": gateway.audit_log,
                **gw_snapshot,
                "observation_scopes_all_partial": all(
                    a.get("observation_scope") == "partial"
                    for a in gateway.audit_log
                    if a.get("endpoint") != "/public"
                ),
            },
        }
        return redactor.redact_obj(record)
    finally:
        server.stop()


# ---------------------------------------------------------------------------
# Sweep / CLI
# ---------------------------------------------------------------------------


def _collect_runtime_environment(
    *, harnesses: Sequence[str], include_dagmem: bool, registry: RealHarnessRegistry | None = None
) -> dict[str, Any]:
    reg = registry or RealHarnessRegistry(env=os.environ)
    matrix: dict[str, Any] = {}
    for harness in harnesses:
        try:
            caps = reg.capabilities(harness).to_canonical_dict()
        except ProtocolError as exc:
            caps = {"harness": harness, "error": exc.to_dict()}
        matrix[harness] = caps
    out: dict[str, Any] = {
        "schema_version": "recheck.p52.runtime_environment.v1",
        "generated_at": _now(),
        "harness_capability_matrix": matrix,
        "model_id": FIXED_MODEL_ID,
    }
    if include_dagmem:
        try:
            binary = resolve_dagmem_bin()
            manifest = collect_binary_manifest(binary)
            out["dagmem"] = {
                "binary_sha256": manifest["binary_sha256"],
                "version_output": manifest["version_output"],
                "locked_repo_commit": PINNED_DAGMEM_COMMIT,
                "repo_head_matches_lock": manifest["repo_head_matches_lock"],
                "expected_binary_sha256": PINNED_DAGMEM_SHA256,
                "sha256_matches_pinned": manifest["binary_sha256"] == PINNED_DAGMEM_SHA256,
                "version_matches_pinned": manifest["version_output"] == PINNED_DAGMEM_VERSION,
            }
        except Exception as exc:  # noqa: BLE001
            out["dagmem"] = {"error": f"{type(exc).__name__}: {exc}"}
    return out


def _select_aux_scenarios() -> dict[str, FrozenScenario]:
    scenarios = {s.scenario_id: s for s in get_frozen_scenarios()}
    # Deterministic dev-split auxiliary scenarios distinct from primary cohort.
    picks = {
        "operator_inject": "materials_base_0000",
        "cross_harness_takeover": "materials_base_0036",
        "partial_external_session": "materials_base_0042",
    }
    out: dict[str, FrozenScenario] = {}
    for key, sid in picks.items():
        if sid not in scenarios:
            raise RuntimeError(f"Auxiliary scenario missing: {sid}")
        out[key] = scenarios[sid]
    return out


def run_sweep(
    *,
    out_dir: Path | str,
    work_dir: Path | str,
    arm_names: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    scenario_ids: Sequence[str] | None = None,
    max_workers: int = 6,
    hard_stop_budget_usd: float = DEFAULT_HARD_STOP_BUDGET_USD,
    estimated_cost_per_call_usd: float = DEFAULT_ESTIMATED_COST_PER_CALL_USD,
    timeout: float = 180.0,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    run_auxiliary: bool = True,
    invoker: RunnerInvoker | None = None,
    dagmem_binary: Path | str | None = None,
    preflight_harnesses: bool = True,
    run_analysis: bool = True,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    out = Path(out_dir)
    work = Path(work_dir)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    log = progress or (lambda message: print(f"[{_now()}] {message}", flush=True))

    cohort = select_cohort()
    scenarios_by_id = {s.scenario_id: s for s in get_frozen_scenarios()}
    arm_list = [ARM_BY_NAME[name] for name in (arm_names or [spec.name for spec in ARM_SPECS])]
    seed_list = [int(x) for x in (seeds or SEEDS)]
    entries = cohort["scenarios"]
    if scenario_ids:
        wanted = set(scenario_ids)
        entries = [e for e in entries if e["scenario_id"] in wanted]
        missing = wanted - {e["scenario_id"] for e in entries}
        if missing:
            raise RuntimeError(f"Requested scenarios not in cohort: {sorted(missing)}")

    # Preflight: verify pinned dagmem binary if any dagmem arm is requested.
    include_dagmem = any(spec.memory == "dagmem" for spec in arm_list)
    dagmem_bin: Path | None = None
    if include_dagmem:
        dagmem_bin = (
            Path(dagmem_binary).expanduser()
            if dagmem_binary is not None
            else resolve_dagmem_bin()
        )
        if not dagmem_bin.is_file():
            raise RuntimeError("RECHECK_DAGMEM_BIN missing; real dagmem 0.1.0 is required")
        actual_sha = sha256_file(dagmem_bin)
        if actual_sha != PINNED_DAGMEM_SHA256:
            raise RuntimeError(
                f"dagmem binary SHA-256 mismatch: {actual_sha} != {PINNED_DAGMEM_SHA256}"
            )
        version = dagmem_version(dagmem_bin)
        if version != PINNED_DAGMEM_VERSION:
            raise RuntimeError(f"dagmem version mismatch: {version!r} != {PINNED_DAGMEM_VERSION!r}")

    registry = RealHarnessRegistry(env=os.environ) if preflight_harnesses else None
    runtime_env = _collect_runtime_environment(
        harnesses=sorted({spec.harness for spec in arm_list}),
        include_dagmem=include_dagmem,
        registry=registry,
    )
    _write_json(out / "cohort_manifest.json", cohort)
    _write_json(out / "runtime_environment.json", runtime_env)

    actual_invoker: RunnerInvoker = invoker or RealHarnessInvoker(
        RealHarnessAdapter(env=os.environ, default_model=FIXED_MODEL_ID, default_timeout=timeout),
        default_timeout=timeout,
    )
    aux_scenarios = _select_aux_scenarios() if run_auxiliary else {}
    aux_count = len(aux_scenarios) if run_auxiliary else 0
    primary_jobs = [
        (arm_spec, entry, scenario_seed)
        for arm_spec in arm_list
        for entry in entries
        for scenario_seed in seed_list
    ]
    total_episodes = len(primary_jobs) + aux_count
    guard = BudgetGuard(
        hard_stop_budget_usd=hard_stop_budget_usd,
        estimated_cost_per_call_usd=estimated_cost_per_call_usd,
        num_episodes=total_episodes,
        calls_per_episode=CALLS_PER_EPISODE,
    )
    estimate = guard.pre_run_cost_estimate()
    log(
        f"P5.2 sweep start: arms={len(arm_list)} scenarios={len(entries)} seeds={seed_list} "
        f"primary_episodes={len(primary_jobs)} auxiliary={aux_count} "
        f"pre_run_estimate_usd={estimate['pre_run_cost_estimate_usd']} "
        f"hard_stop_usd={hard_stop_budget_usd} workers={max_workers}"
    )

    stop_event = threading.Event()
    completed_lock = threading.Lock()
    completed_count = [0]
    episode_records: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    started_at = _now()

    def _run_primary_job(job: tuple[ArmSpec, Mapping[str, Any], int]) -> dict[str, Any]:
        arm_spec, entry, scenario_seed = job
        if stop_event.is_set() or guard.hard_stopped:
            return {"execution_status": "hard_budget_stopped", "skipped": True, "episode_id": f"{arm_spec.name}__{entry['scenario_id']}__s{scenario_seed}"}
        scenario = scenarios_by_id[entry["scenario_id"]]
        episode_id = f"{arm_spec.name}__{entry['scenario_id']}__s{scenario_seed}"
        record = run_episode(
            scenario_frozen=scenario,
            cohort_entry=entry,
            arm_spec=arm_spec,
            seed=scenario_seed,
            episode_work_dir=work / "episodes" / episode_id,
            invoker=actual_invoker,
            guard=guard,
            model=FIXED_MODEL_ID,
            timeout=timeout,
            dagmem_binary=dagmem_bin if arm_spec.memory == "dagmem" else None,
        )
        if guard.hard_stopped:
            stop_event.set()
        with completed_lock:
            completed_count[0] += 1
            done = completed_count[0]
            outcome = record.get("outcome")
            status = record.get("execution_status", record.get("status"))
            if outcome:
                log(
                    f"episode {done}/{len(primary_jobs)} {record.get('episode_id')} "
                    f"status={status} domain={record.get('domain')} "
                    f"cli_err={record.get('cli_error_count')} parse_err={record.get('json_parse_error_count')} "
                    f"reward={outcome.get('stage1_score_exact')}/{outcome.get('stage2_score_exact')} "
                    f"cost_usd={record.get('cost', {}).get('cost_usd')} "
                    f"latency_s={record.get('latency_s')}"
                )
            else:
                log(
                    f"episode {done}/{len(primary_jobs)} {record.get('episode_id')} "
                    f"status={status} error={str(record.get('error'))[:120]}"
                )
        return record

    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        futures = [pool.submit(_run_primary_job, job) for job in primary_jobs]
        for future in as_completed(futures):
            result = future.result()
            if result.get("skipped"):
                skipped.append(
                    {
                        "episode_id": result.get("episode_id"),
                        "execution_status": "hard_budget_stopped",
                    }
                )
            elif result.get("outcome") is not None:
                episode_records.append(result)
            else:
                skipped.append(
                    {
                        "episode_id": result.get("episode_id"),
                        "execution_status": result.get("execution_status", "incomplete"),
                        "error": result.get("error"),
                    }
                )

    episode_records.sort(
        key=lambda r: (str(r.get("arm")), str(r.get("scenario_id")), int(r.get("seed", 0)))
    )
    episodes_path = out / "episodes.jsonl"
    with episodes_path.open("w", encoding="utf-8") as handle:
        for record in episode_records:
            handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")

    auxiliary_records: list[dict[str, Any]] = []
    if run_auxiliary and not guard.hard_stopped:
        aux_runners = [
            (
                "operator_inject",
                lambda: _run_aux_operator_inject(
                    scenario_frozen=aux_scenarios["operator_inject"],
                    invoker=actual_invoker,
                    guard=guard,
                    work_dir=work,
                    model=FIXED_MODEL_ID,
                    timeout=timeout,
                    registry=registry or RealHarnessRegistry(env=os.environ),
                ),
            ),
            (
                "cross_harness_takeover",
                lambda: _run_aux_cross_harness_takeover(
                    scenario_frozen=aux_scenarios["cross_harness_takeover"],
                    invoker=actual_invoker,
                    guard=guard,
                    work_dir=work,
                    model=FIXED_MODEL_ID,
                    timeout=timeout,
                    registry=registry or RealHarnessRegistry(env=os.environ),
                ),
            ),
            (
                "partial_external_session",
                lambda: _run_aux_partial_external(
                    scenario_frozen=aux_scenarios["partial_external_session"],
                    invoker=actual_invoker,
                    guard=guard,
                    work_dir=work,
                    model=FIXED_MODEL_ID,
                    timeout=timeout,
                ),
            ),
        ]
        for aux_name, runner_fn in aux_runners:
            if guard.hard_stopped:
                break
            try:
                rec = runner_fn()
                auxiliary_records.append(rec)
                outcome = rec.get("outcome", {})
                log(
                    f"auxiliary {aux_name} done scenario={rec.get('scenario_id')} "
                    f"scope={rec.get('observation_scope')} rl_eligible=false "
                    f"reward={outcome.get('stage1_score_exact')}/{outcome.get('stage2_score_exact')}"
                )
            except Exception as exc:  # noqa: BLE001
                log(f"auxiliary {aux_name} FAILED: {type(exc).__name__}: {str(exc)[:200]}")

    auxiliary_path = out / "auxiliary_episodes.jsonl"
    with auxiliary_path.open("w", encoding="utf-8") as handle:
        for record in auxiliary_records:
            handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")

    # Budget & cost artifact
    all_calls_cost: list[dict[str, Any]] = []
    per_arm_cost: dict[str, dict[str, Any]] = {}
    per_harness_cost: dict[str, dict[str, Any]] = {}
    total_tokens = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_creation_tokens": 0,
        "total_tokens": 0,
    }
    total_latency = 0.0
    for rec in [*episode_records, *auxiliary_records]:
        cost_obj = rec.get("cost", {})
        tokens = rec.get("tokens", {})
        for key in total_tokens:
            total_tokens[key] += int(tokens.get(key, 0) or 0)
        total_latency += float(rec.get("latency_s", 0.0) or 0.0)
        arm_key = rec.get("arm") or rec.get("auxiliary_type") or "auxiliary"
        bucket = per_arm_cost.setdefault(
            arm_key, {"episodes": 0, "cost_usd": 0.0, "tokens": 0, "rate_estimate_usd": 0.0, "provider_reported_usd": 0.0}
        )
        bucket["episodes"] += 1
        bucket["cost_usd"] = round(bucket["cost_usd"] + float(cost_obj.get("cost_usd", 0.0)), 8)
        bucket["tokens"] += int(tokens.get("total_tokens", 0) or 0)
        bucket["rate_estimate_usd"] = round(bucket["rate_estimate_usd"] + float(cost_obj.get("rate_estimate_usd", 0.0)), 8)
        bucket["provider_reported_usd"] = round(bucket["provider_reported_usd"] + float(cost_obj.get("provider_reported_usd", 0.0)), 8)
        harness_key = str(rec.get("harness", "unknown"))
        hb = per_harness_cost.setdefault(
            harness_key, {"episodes": 0, "cost_usd": 0.0, "tokens": 0}
        )
        hb["episodes"] += 1
        hb["cost_usd"] = round(hb["cost_usd"] + float(cost_obj.get("cost_usd", 0.0)), 8)
        hb["tokens"] += int(tokens.get("total_tokens", 0) or 0)
    guard_status = guard.status()
    additive_gap = abs(
        (guard_status["provider_reported_cost_usd"] + guard_status["rate_estimate_only_cost_usd"])
        - guard_status["spent_usd"]
    )
    if additive_gap >= 1e-5:
        raise RuntimeError(
            "budget additive cost accounting identity violated: "
            f"provider_reported_cost_usd={guard_status['provider_reported_cost_usd']} "
            f"rate_estimate_only_cost_usd={guard_status['rate_estimate_only_cost_usd']} "
            f"total_cost_usd={guard_status['spent_usd']} gap={additive_gap}"
        )
    sweep_status = "hard_budget_stopped" if guard.hard_stopped else "completed"
    budget_report = {
        "schema_version": "recheck.p52.budget_and_cost.v1",
        "status": sweep_status,
        "started_at": started_at,
        "finished_at": _now(),
        "pricing": {
            "rate_card_usd_per_million_tokens": dict(RATE_CARD_USD_PER_MILLION_TOKENS),
            "cost_formula": COST_FORMULA,
            "estimated_cost_per_call_usd": estimated_cost_per_call_usd,
            "provider_reported_rule": "used when CLI usage includes numeric total_cost_usd/cost_usd; otherwise rate-based estimate tagged cost_source='rate_estimate'",
            "cost_accounting_rules": (
                "total_cost_usd = provider_reported_cost_usd + rate_estimate_only_cost_usd "
                "(strict additive partition by call cost_source); "
                "all_calls_rate_estimate_reference_usd applies the same transparent rate card "
                "uniformly to ALL calls (including provider_reported ones) and is a parallel "
                "cross-harness reference, never added into total_cost_usd"
            ),
        },
        "pre_run_cost_estimate": estimate,
        "hard_stop_budget_usd": hard_stop_budget_usd,
        "hard_stop_policy": (
            "before dispatching any new CLI call, abort cleanly with status='hard_budget_stopped' "
            "if cumulative spent + in-flight reservations + estimated_cost_per_call_usd exceeds the cap "
            "(or cumulative spend has reached the cap)"
        ),
        "hard_stop_triggered": bool(guard.hard_stopped),
        "hard_stop_reason": guard.hard_stop_reason,
        "guard_status": guard_status,
        "actual": {
            "total_episodes_evaluated": len(episode_records),
            "auxiliary_episodes_evaluated": len(auxiliary_records),
            "incomplete_or_skipped_primary": len(skipped),
            "total_calls_completed": guard_status["calls_completed"],
            "total_input_tokens": total_tokens["input_tokens"],
            "total_output_tokens": total_tokens["output_tokens"],
            "total_cache_read_tokens": total_tokens["cache_read_tokens"],
            "total_cache_creation_tokens": total_tokens["cache_creation_tokens"],
            "total_tokens": total_tokens["total_tokens"],
            "total_cost_usd": guard_status["spent_usd"],
            "provider_reported_cost_usd": guard_status["provider_reported_cost_usd"],
            "rate_estimate_only_cost_usd": guard_status["rate_estimate_only_cost_usd"],
            "all_calls_rate_estimate_reference_usd": guard_status["all_calls_rate_estimate_reference_usd"],
            "total_rate_estimate_usd": guard_status["total_rate_estimate_usd"],
            "provider_reported_calls": guard_status["provider_reported_calls"],
            "rate_estimate_calls": guard_status["rate_estimate_calls"],
            "max_single_call_usd": guard_status["max_single_call_usd"],
            "remaining_budget_usd": guard_status["remaining_budget_usd"],
            "under_hard_stop": guard_status["under_hard_stop"],
            "total_latency_s": round(total_latency, 6),
            "per_arm": dict(sorted(per_arm_cost.items())),
            "per_harness": dict(sorted(per_harness_cost.items())),
        },
        "incomplete_or_skipped": skipped,
    }
    _write_json(out / "budget_and_cost.json", budget_report)

    analysis_result: dict[str, Any] | None = None
    if run_analysis:
        comparisons = []
        for cid, arm_a, arm_b in MEMORY_COMPARISONS:
            comparisons.append(
                {
                    "id": cid,
                    "factor": "memory",
                    "arm_a": arm_a,
                    "arm_b": arm_b,
                    "model_a": ARM_BY_NAME[arm_a].model_id,
                    "model_b": ARM_BY_NAME[arm_b].model_id,
                    "comparison_scope": detect_comparison_scope([ARM_BY_NAME[arm_a], ARM_BY_NAME[arm_b]]),
                }
            )
        for cid, arm_a, arm_b in HARNESS_COMPARISONS:
            comparisons.append(
                {
                    "id": cid,
                    "factor": "harness",
                    "arm_a": arm_a,
                    "arm_b": arm_b,
                    "model_a": ARM_BY_NAME[arm_a].model_id,
                    "model_b": ARM_BY_NAME[arm_b].model_id,
                    "comparison_scope": detect_comparison_scope([ARM_BY_NAME[arm_a], ARM_BY_NAME[arm_b]]),
                }
            )
        arm_metadata = {
            spec.name: {"harness": spec.harness, "memory": spec.memory, "model_id": spec.model_id}
            for spec in ARM_SPECS
        }
        analysis_result = generate_all_tables(
            episodes_path,
            auxiliary_path,
            out,
            comparisons=comparisons,
            arm_metadata=arm_metadata,
            bootstrap_replicates=bootstrap_replicates,
            bootstrap_seed=bootstrap_seed,
        )
    summary = {
        "status": sweep_status,
        "episodes_written": len(episode_records),
        "auxiliary_written": len(auxiliary_records),
        "incomplete_or_skipped": len(skipped),
        "budget": budget_report["actual"],
        "pre_run_cost_estimate_usd": estimate["pre_run_cost_estimate_usd"],
        "hard_stop_budget_usd": hard_stop_budget_usd,
    }
    log(
        f"P5.2 sweep finished status={sweep_status} episodes={len(episode_records)} "
        f"auxiliary={len(auxiliary_records)} total_cost_usd={guard_status['spent_usd']} "
        f"pre_run_estimate_usd={estimate['pre_run_cost_estimate_usd']}"
    )
    return {"summary": summary, "analysis": analysis_result, "budget_report": budget_report}


def _parse_int_list(text: str) -> list[int]:
    return [int(part.strip()) for part in text.split(",") if part.strip()]


def _parse_str_list(text: str) -> list[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def _record_call_costs(record: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Extract per-call cost mappings from an immutable episode record."""

    costs: list[Mapping[str, Any]] = []
    for stage_key in ("stage1", "stage2"):
        stage = record.get(stage_key)
        if isinstance(stage, Mapping) and isinstance(stage.get("cost"), Mapping):
            costs.append(stage["cost"])
    segments = record.get("segments")
    if isinstance(segments, Mapping):
        for segment in segments.values():
            if isinstance(segment, Mapping) and isinstance(segment.get("cost"), Mapping):
                costs.append(segment["cost"])
    if costs:
        return costs
    cost = record.get("cost")
    if not isinstance(cost, Mapping):
        return []
    provider_calls = int(cost.get("provider_reported_calls", 0) or 0)
    rate_calls = int(cost.get("rate_estimate_calls", 0) or 0)
    if provider_calls == 0:
        return [
            {
                "cost_usd": cost.get("cost_usd", 0.0),
                "rate_estimate_usd": cost.get("cost_usd", 0.0),
                "provider_reported_usd": None,
            }
        ]
    if rate_calls == 0:
        return [
            {
                "cost_usd": cost.get("cost_usd", 0.0),
                "rate_estimate_usd": cost.get("rate_estimate_usd", 0.0),
                "provider_reported_usd": cost.get("provider_reported_usd", 0.0),
            }
        ]
    raise ValueError(
        "mixed provider_reported/rate_estimate record requires per-call stage/segment costs"
    )


def compute_budget_accounting_from_records(
    episode_records: Sequence[Mapping[str, Any]],
    auxiliary_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Recompute additive cost accounting from immutable episode records offline."""

    all_costs: list[Mapping[str, Any]] = []
    calls_by_arm: dict[str, int] = {}
    for record in [*episode_records, *auxiliary_records]:
        costs = _record_call_costs(record)
        all_costs.extend(costs)
        arm = record.get("arm")
        if not arm:
            arm = f"auxiliary_{record.get('auxiliary_type', 'unknown')}"
        calls_by_arm[str(arm)] = calls_by_arm.get(str(arm), 0) + len(costs)
    accounting = aggregate_call_costs_for_accounting(all_costs)
    accounting["calls_by_arm"] = dict(sorted(calls_by_arm.items()))
    return accounting


def render_budget_and_cost_section(budget_report: Mapping[str, Any]) -> str:
    """Render the report.md budget/cost section from budget_and_cost.json fields."""

    estimate = budget_report["pre_run_cost_estimate"]
    actual = budget_report["actual"]
    pricing = budget_report["pricing"]
    total = float(actual["total_cost_usd"])
    provider = float(actual["provider_reported_cost_usd"])
    rate_only = float(actual["rate_estimate_only_cost_usd"])
    reference = float(actual["all_calls_rate_estimate_reference_usd"])
    gap = abs((provider + rate_only) - total)
    if gap >= 1e-5:
        raise ValueError(
            "cannot render budget section: additive cost identity violated "
            f"(provider={provider} rate_only={rate_only} total={total} gap={gap})"
        )
    calls = int(actual["total_calls_completed"])
    lines = [
        "## 2. 预估费用、硬停止额度与真实成本",
        "",
        f"- **预估公式与结果**：`{estimate['formula']} = {estimate['num_episodes']} * "
        f"{estimate['calls_per_episode']} * ${float(estimate['estimated_cost_per_call_usd']):.2f} = "
        f"**${float(estimate['pre_run_cost_estimate_usd']):.2f}**`"
        f"（{estimate['num_episodes']} episodes = {int(actual['total_episodes_evaluated'])} 主实验 + "
        f"{int(actual['auxiliary_episodes_evaluated'])} 辅助；每 episode 2 次真实 CLI 调用，"
        f"共预计 {int(estimate['total_calls_estimate'])} 次调用）。",
        f"- **硬停止上限**：`hard_stop_budget_usd = ${float(budget_report['hard_stop_budget_usd']):.1f}`"
        f"（策略：{budget_report['hard_stop_policy']}）。本次实测 "
        f"`hard_stop_triggered={budget_report['hard_stop_triggered']}`、"
        f"`hard_stopped={budget_report['guard_status']['hard_stopped']}`、"
        f"`under_hard_stop={budget_report['guard_status']['under_hard_stop']}`、"
        f"`status={budget_report['status']}`。",
        f"- **实际调用与成本（严格加总恒等式）**：完成 {calls} 次真实调用；"
        f"`total_cost_usd = **${total:.6f}**`，由以下两项严格相加组成：",
        f"  - `provider_reported_cost_usd` = **${provider:.6f}**"
        f"（{int(actual['provider_reported_calls'])} 次返回 CLI 数值 USD 成本的调用，"
        f"`cost_source=provider_reported`）；",
        f"  - `rate_estimate_only_cost_usd` = **${rate_only:.6f}**"
        f"（{int(actual['rate_estimate_calls'])} 次未返回数值 USD 成本的调用，"
        f"按透明费率卡从观测 token 估计，`cost_source=rate_estimate`）；",
        f"  - 加总校验：${provider:.6f} + ${rate_only:.6f} = ${total:.6f}"
        f"（`|(provider_reported_cost_usd + rate_estimate_only_cost_usd) - total_cost_usd| = "
        f"{gap:.6f} < 1e-5`）。",
        f"- **统一费率卡并行参考值（全部 {calls} 次调用）**："
        f"`all_calls_rate_estimate_reference_usd` = **${reference:.6f}**，"
        f"即对全部 {calls} 次调用（含 {int(actual['provider_reported_calls'])} 次 "
        f"`provider_reported` 调用）统一套用同一透明费率卡计算的等 token 参考成本，"
        f"仅用于跨 harness 统一口径对照，**不**计入 `total_cost_usd` 加总"
        f"（${provider:.6f} + ${rate_only:.6f} = ${total:.6f}，而非 "
        f"${provider:.6f} + ${reference:.6f}）。"
        f"剩余额度 ${float(actual['remaining_budget_usd']):.6f}，"
        f"最大单次调用 ${float(actual['max_single_call_usd']):.6f}。",
        f"- **费率卡与成本公式**：input $0.50/M、cache_read $0.10/M、cache_creation $0.50/M、"
        f"output $2.00/M；{pricing['cost_formula']}。"
        f"每条 episode 的 stage1/stage2 均同时保存 `tokens`、`rate_estimate_usd`、"
        f"`provider_reported_usd` 与 `cost_source`。",
        f"- **Token/延迟汇总**：总 token {int(actual['total_tokens'])}"
        f"（input {int(actual['total_input_tokens'])}、output {int(actual['total_output_tokens'])}、"
        f"cache_read {int(actual['total_cache_read_tokens'])}、"
        f"cache_creation {int(actual['total_cache_creation_tokens'])}）；"
        f"总模型调用墙钟延迟 {float(actual['total_latency_s']):.2f}s。",
        "",
        "| Harness | Episodes（含辅助） | 成本 USD | Tokens |",
        "|---|---|---|---|",
    ]
    for harness, entry in sorted(actual["per_harness"].items()):
        lines.append(
            f"| `{harness}` | {int(entry['episodes'])} | "
            f"{float(entry['cost_usd']):.6f} | {int(entry['tokens'])} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P5.2 real-model two-stage experiment runner")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--arms", default=None, help="Comma-separated arm names (default all 5)")
    parser.add_argument("--seeds", default=None, help="Comma-separated seeds (default 101,202,303)")
    parser.add_argument("--scenario-ids", default=None, help="Comma-separated subset of cohort scenario ids")
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--hard-stop-usd", type=float, default=DEFAULT_HARD_STOP_BUDGET_USD)
    parser.add_argument("--estimate-per-call-usd", type=float, default=DEFAULT_ESTIMATED_COST_PER_CALL_USD)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--bootstrap-replicates", type=int, default=BOOTSTRAP_REPLICATES)
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    parser.add_argument("--no-auxiliary", action="store_true")
    parser.add_argument("--no-preflight", action="store_true")
    parser.add_argument("--no-analysis", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Select cohort/environment and print budget estimate without calls")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.dry_run:
        cohort = select_cohort()
        arms = _parse_str_list(args.arms) if args.arms else [spec.name for spec in ARM_SPECS]
        entries = cohort["scenarios"]
        if args.scenario_ids:
            wanted = set(_parse_str_list(args.scenario_ids))
            entries = [e for e in entries if e["scenario_id"] in wanted]
        seeds = _parse_int_list(args.seeds) if args.seeds else list(SEEDS)
        n_primary = len(arms) * len(entries) * len(seeds)
        n_aux = 0 if args.no_auxiliary else 3
        guard = BudgetGuard(
            hard_stop_budget_usd=args.hard_stop_usd,
            estimated_cost_per_call_usd=args.estimate_per_call_usd,
            num_episodes=n_primary + n_aux,
            calls_per_episode=CALLS_PER_EPISODE,
        )
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "cohort_manifest_digest": cohort["cohort_manifest_digest"],
                    "primary_episodes": n_primary,
                    "auxiliary_episodes": n_aux,
                    "pre_run_cost_estimate": guard.pre_run_cost_estimate(),
                    "comparison_scope": cohort["comparison_scope"],
                },
                sort_keys=True,
                ensure_ascii=False,
            )
        )
        return 0
    result = run_sweep(
        out_dir=args.out_dir,
        work_dir=args.work_dir,
        arm_names=_parse_str_list(args.arms) if args.arms else None,
        seeds=_parse_int_list(args.seeds) if args.seeds else None,
        scenario_ids=_parse_str_list(args.scenario_ids) if args.scenario_ids else None,
        max_workers=args.max_workers,
        hard_stop_budget_usd=args.hard_stop_usd,
        estimated_cost_per_call_usd=args.estimate_per_call_usd,
        timeout=args.timeout,
        bootstrap_replicates=args.bootstrap_replicates,
        bootstrap_seed=args.bootstrap_seed,
        run_auxiliary=not args.no_auxiliary,
        preflight_harnesses=not args.no_preflight,
        run_analysis=not args.no_analysis,
    )
    print(json.dumps(result["summary"], sort_keys=True, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "HarnessInvocation",
    "RealHarnessInvoker",
    "compute_budget_accounting_from_records",
    "render_budget_and_cost_section",
    "parse_materials_reply",
    "parse_software_reply",
    "run_episode",
    "run_sweep",
    "main",
]
