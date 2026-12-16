"""Custom Verifiers Env orchestrating the two-stage Recheck materials task."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
import math
from pathlib import Path
import shutil
from typing import Any
import uuid

from verifiers.v1.configs.runtime import SubprocessConfig
from verifiers.v1.harnesses.null import NullHarnessConfig
import verifiers.v1 as vf

from recheck.core import Ledger
from recheck.domains.materials import (
    MaterialsEnvironment,
    MaterialsValidationError,
)
from recheck.domains.materials.environment import StageAlreadySealedError
from recheck.grading.materials import MaterialsGrader
from recheck.protocol.canonical import canonical_json_str
from recheck.runners.materials_runtime import (
    PrivateScenarioStore,
    build_public_recheck_info,
    classify_scorable,
    create_isolated_solver_tmp_dir,
    load_materials_receipts,
    paths_overlap,
    receipt_refs,
    stage_public_summary,
    submission_from_trace_reply,
    trace_summary_from_verifiers_trace,
)
from recheck_materials.models import Stage1TaskData, Stage2TaskData
from recheck_materials.tasks import (
    RecheckMaterialsStage1Task,
    RecheckMaterialsStage2Task,
    Stage1TaskConfig,
    Stage2TaskConfig,
    stage1_prompt,
    stage2_prompt,
)
from recheck_materials.toolset import MaterialsToolsetConfig

_RUN_STATE: ContextVar[dict[str, Any] | None] = ContextVar(
    "recheck_materials_run_state", default=None
)


class RecheckMaterialsEnvConfig(vf.EnvConfig):
    """Config for the custom Recheck materials Env.

    The solver seat is pinned to the local ``null`` chat harness on the
    ``subprocess`` runtime; the model endpoint is supplied by the run's
    ``EvalClientConfig``.
    """

    solver: vf.AgentConfig = vf.AgentConfig(
        harness=NullHarnessConfig(id="null"),
        runtime=SubprocessConfig(),
    )


@dataclass
class _EpisodeRunState:
    scenario_id: str
    ledger_id: str
    ledger_dir: Path
    scope: tuple[str, str, str]
    token_dict: dict[str, Any]
    seal: Any = None
    cv_token: Any = None


class RecheckMaterialsEnv(vf.Env[RecheckMaterialsEnvConfig]):
    """Two-stage materials environment with sealing, controlled MCP tools and grading."""

    async def run(self, task: Any, agents: vf.Agents) -> None:
        taskset_config = self.taskset.config
        scenario_store_root = getattr(taskset_config, "scenario_store_root", "")
        ledger_root_base = getattr(taskset_config, "ledger_root", "")
        if not scenario_store_root or not ledger_root_base:
            raise ValueError(
                "RecheckMaterialsEnv requires scenario_store_root and ledger_root in taskset config"
            )
        scenario_id = task.data.scenario_id
        store = PrivateScenarioStore(scenario_store_root)
        scenario = store.get_scenario(scenario_id)

        ledger_id = f"ld_{uuid.uuid4().hex}"
        ledger_root = Path(ledger_root_base)
        ledger_dir = ledger_root / ledger_id
        ledger_dir.mkdir(parents=True, exist_ok=False)
        scope = ("recheck-materials", "main", ledger_id)

        ledger = Ledger(ledger_dir)
        try:
            lease = ledger.acquire_lease(
                scope[0], scope[1], scope[2], "recheck-materials-env", ttl_seconds=3600.0
            )
            token = lease.to_token()
            ledger.initialize_budget(
                token,
                amount=scenario.tool_budget,
                idempotency_key="budget-init",
                expected_version=0,
            )
        finally:
            ledger.close()

        state = _EpisodeRunState(
            scenario_id=scenario_id,
            ledger_id=ledger_id,
            ledger_dir=ledger_dir,
            scope=scope,
            token_dict=token.to_dict(),
        )
        solver_tmp_dir = create_isolated_solver_tmp_dir(
            ledger_id,
            forbidden_roots=(ledger_root, ledger_dir, Path(scenario_store_root)),
        )
        try:
            state.cv_token = _RUN_STATE.set(
                {
                    "state": state,
                    "scenario_id": scenario_id,
                    "ledger_id": ledger_id,
                    "ledger_dir": str(ledger_dir),
                    "scope": scope,
                }
            )
            if paths_overlap(solver_tmp_dir, ledger_dir) or paths_overlap(
                solver_tmp_dir, Path(scenario_store_root)
            ):
                raise RuntimeError("solver TMPDIR must be isolated from privileged stores")
            stage1_view_dict = scenario.stage1_view.to_dict()
            stage1_config = Stage1TaskConfig(
                private_store_root=str(scenario_store_root),
                solver_tmp_dir=str(solver_tmp_dir),
                ledger_dir=str(ledger_dir),
            )
            stage1_task = RecheckMaterialsStage1Task(
                Stage1TaskData(
                    idx=0,
                    id=f"{scenario_id}:stage1",
                    scenario_id=scenario_id,
                    stage=1,
                    stage1_view=stage1_view_dict,
                    prompt=stage1_prompt(stage1_view_dict),
                ),
                stage1_config,
            )
            try:
                async with agents.solver.interaction(stage1_task) as interaction1:
                    await interaction1.turn()
            except Exception:  # noqa: BLE001 - rollout failures live on the trace
                return
            trace1 = interaction1.trace
            if not trace1.ok:
                return
            stage1_sub = submission_from_trace_reply(
                trace1.last_reply, scenario_id, 1
            )
            materials_env = MaterialsEnvironment(scenario)
            try:
                seal = materials_env.seal_stage1(stage1_sub)
            except (MaterialsValidationError, StageAlreadySealedError):
                seal = materials_env.seal_stage1(
                    {"scenario_id": scenario_id, "stage": 1, "decisions": []}
                )
            state.seal = seal
            trace1.info["stage1_seal"] = {
                "sealed": True,
                "scenario_id": scenario_id,
                "seal_id": seal.seal_id,
                "submission_hash": seal.submission_hash,
                "stage1_view_hash": seal.stage1_view_hash,
            }
            notification = materials_env.release_stage2(seal)
            notification_dict = notification.to_dict()
            tool_config = MaterialsToolsetConfig(
                runtime=SubprocessConfig(),
                scenario_store_root=str(scenario_store_root),
                scenario_id=scenario_id,
                ledger_root=str(ledger_dir),
                lease_token=state.token_dict,
            )
            stage2_config = Stage2TaskConfig(
                private_store_root=str(scenario_store_root),
                solver_tmp_dir=str(solver_tmp_dir),
                ledger_dir=str(ledger_dir),
                tools=tool_config,
            )
            stage2_task = RecheckMaterialsStage2Task(
                Stage2TaskData(
                    idx=0,
                    id=f"{scenario_id}:stage2",
                    scenario_id=scenario_id,
                    stage=2,
                    stage2_notification=notification_dict,
                    prompt=stage2_prompt(notification_dict),
                ),
                stage2_config,
            )
            try:
                async with agents.solver.interaction(stage2_task) as interaction2:
                    await interaction2.turn()
            except Exception:  # noqa: BLE001 - rollout failures live on the trace
                return
        except BaseException:
            if state.cv_token is not None:
                _RUN_STATE.reset(state.cv_token)
            raise
        finally:
            # Task.finalize has already scanned solver workspaces during each
            # interaction's close; the isolated TMPDIR can now be removed.
            shutil.rmtree(solver_tmp_dir, ignore_errors=True)

    async def finalize(self, task: Any, episode: Any) -> None:
        raw = _RUN_STATE.get()
        state: _EpisodeRunState | None = raw["state"] if raw is not None else None
        if state is not None and state.cv_token is not None:
            try:
                _RUN_STATE.reset(state.cv_token)
            except ValueError:
                _RUN_STATE.set(None)
        traces = list(episode.traces)
        scenario_id = task.data.scenario_id
        summaries = [trace_summary_from_verifiers_trace(trace) for trace in traces]
        scorable, unscorable_reason = classify_scorable(summaries)
        if state is None:
            for trace in traces:
                trace.info["recheck"] = {
                    "schema_version": "recheck.materials.trace_info.v1",
                    "scenario_id": scenario_id,
                    "status": "unscorable",
                    "scorable": False,
                    "reason": "missing_run_state",
                    "reward": None,
                    "reward_exact": None,
                }
                trace.drop("unscorable:missing_run_state")
            return
        ledger_id = state.ledger_id
        ledger_dir = state.ledger_dir
        scope = state.scope
        receipts = []
        receipts_ok = True
        try:
            receipts = load_materials_receipts(ledger_dir, scope)
        except Exception:  # noqa: BLE001 - online ledger integrity failure is checker error
            receipts_ok = False
            receipts = []
        refs = receipt_refs(receipts)

        if not scorable:
            reason = unscorable_reason or "unscorable"
            for trace in traces:
                trace_stage = getattr(trace.task.data, "stage", None)
                info = build_public_recheck_info(
                    scenario_id=scenario_id,
                    trace_stage=trace_stage if isinstance(trace_stage, int) else None,
                    ledger_id=ledger_id,
                    ledger_scope=scope,
                    status="unscorable",
                    scorable=False,
                    reason=reason,
                    excluded_from_model_error=True,
                    reward=None,
                    reward_exact=None,
                    stage1=None,
                    stage2=None,
                    metrics={},
                    refs=[],
                )
                trace.info["recheck"] = info
                trace.drop(f"unscorable:{reason}")
                trace.record_metric("recheck_scorable", 0.0)
                trace.record_metric("recheck_excluded_from_model_error", 1.0)
            return

        stage_traces: dict[int, Any] = {}
        for trace in traces:
            stage = getattr(trace.task.data, "stage", None)
            if stage in (1, 2):
                stage_traces[stage] = trace
        scenario = PrivateScenarioStore(
            getattr(self.taskset.config, "scenario_store_root", "")
        ).get_scenario(scenario_id)
        stage1_sub = submission_from_trace_reply(
            stage_traces[1].last_reply, scenario_id, 1
        )
        stage2_sub = submission_from_trace_reply(
            stage_traces[2].last_reply, scenario_id, 2
        )
        if receipts_ok:
            grade = MaterialsGrader(scenario).grade_episode(
                stage1_sub, stage2_sub, receipts
            )
            grade_dict = grade.to_dict()
            status = grade.status
            reward = grade.reward
            reward_exact = grade.reward_exact
            excluded = grade.excluded_from_model_error
            metrics = dict(grade.metrics)
            stage1_summary = stage_public_summary(grade.stage1)
            stage2_summary = stage_public_summary(grade.stage2)
        else:
            grade_dict = None
            status = "checker_error"
            reward = None
            reward_exact = None
            excluded = True
            metrics = {}
            stage1_summary = None
            stage2_summary = None

        # Private grader-side snapshot for cold-start comparison; lives beside the
        # episode ledger, never in TaskData, prompts or trace.info.
        try:
            sidecar = {
                "schema_version": "recheck.materials.private_grade.v1",
                "episode_id": episode.id,
                "scenario_id": scenario_id,
                "grade": grade_dict,
                "stage1_submission": stage1_sub,
                "stage2_submission": stage2_sub,
                "receipts": refs,
            }
            (ledger_dir / "private_grade.json").write_text(
                canonical_json_str(sidecar), encoding="utf-8"
            )
        except OSError:
            pass

        for trace in traces:
            trace_stage = getattr(trace.task.data, "stage", None)
            info = build_public_recheck_info(
                scenario_id=scenario_id,
                trace_stage=trace_stage if isinstance(trace_stage, int) else None,
                ledger_id=ledger_id,
                ledger_scope=scope,
                status=status,
                scorable=True,
                reason=None,
                excluded_from_model_error=excluded,
                reward=reward,
                reward_exact=reward_exact,
                stage1=stage1_summary,
                stage2=stage2_summary,
                metrics=metrics,
                refs=refs,
            )
            trace.info["recheck"] = info
            if status != "ok":
                trace.drop(f"checker_error:{status}")
                trace.record_metric("recheck_scorable", 1.0)
                trace.record_metric("recheck_excluded_from_model_error", 1.0)
                continue
            assert reward is not None
            trace.record_reward("recheck_materials", reward, 1.0)
            trace.record_metric("recheck_episode_reward", float(reward))
            for key, value in metrics.items():
                if isinstance(value, bool) or value is None:
                    continue
                if isinstance(value, (int, float)) and math.isfinite(float(value)):
                    trace.record_metric(key, float(value))


__all__ = ["RecheckMaterialsEnv", "RecheckMaterialsEnvConfig"]
