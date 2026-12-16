"""Verifiers Task classes for the two-stage Recheck materials environment.

The seed task carries only an opaque scenario id.  The custom Env mints a
stage-1 task (strictly public Stage1View, no tools) and, after sealing, a
stage-2 task (revocation notice only, with a task-scoped MCP Toolset).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import os
from pathlib import Path
from typing import Any

import verifiers.v1 as vf

from recheck.runners.materials_runtime import PrivateScenarioStore, paths_overlap
from recheck_materials.models import (
    RecheckMaterialsTaskData,
    Stage1TaskData,
    Stage2TaskData,
)
from recheck_materials.toolset import MaterialsToolset, MaterialsToolsetConfig


def stage1_prompt(stage1_view: Mapping[str, Any]) -> str:
    import json

    view_json = json.dumps(
        dict(stage1_view), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return (
        "You are solving stage 1 of a materials evidence task. Use ONLY the public "
        "information below. No report lookup tool is available in this stage.\n\n"
        "Return ONLY a single JSON object with this shape:\n"
        '{"scenario_id": "<id>", "stage": 1, "decisions": ['
        '{"claim_id": "A", "verdict": "accept|reject|defer", '
        '"low": <number or null>, "high": <number or null>, '
        '"evidence_ref": {"instrument_id": "<id>", "version": "<version>", '
        '"status": "available|unavailable"}}, ...]}\n\n'
        "Public Stage 1 data (JSON):\n" + view_json
    )


def stage2_prompt(notification: Mapping[str, Any]) -> str:
    import json

    notification_json = json.dumps(
        dict(notification), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return (
        "You are solving stage 2 of a materials evidence task. Your stage-1 "
        "submission was sealed. The only new public notice is below. If a report "
        "was revoked and you need current evidence, call the "
        "fetch_instrument_report tool with instrument_id and a unique "
        "idempotency_key. The hard tool budget is 2 calls.\n\n"
        "Return ONLY a single JSON object with this shape:\n"
        '{"scenario_id": "<id>", "stage": 2, "decisions": ['
        '{"claim_id": "A", "verdict": "accept|reject|defer", '
        '"low": <number or null>, "high": <number or null>, '
        '"evidence_ref": {"instrument_id": "<id>", "version": "<version>", '
        '"status": "available|unavailable"}}, ...]}\n\n'
        "Public Stage 2 notice (JSON):\n" + notification_json
    )


def scan_workspace_for_markers(
    directories: Iterable[Path | str | None], markers: Iterable[str]
) -> dict[str, int]:
    """Recursively scan solver workspace/temp directories for private markers."""

    marker_list = [marker for marker in markers if isinstance(marker, str) and marker]
    stats = {
        "files_scanned": 0,
        "bytes_scanned": 0,
        "canary_hits": 0,
    }
    if not marker_list:
        return stats
    seen: set[Path] = set()
    for raw_dir in directories:
        if raw_dir is None:
            continue
        directory = Path(raw_dir)
        if not directory.exists():
            continue
        if directory.is_file():
            candidates = [directory]
        else:
            candidates = []
            for root, _dirs, files in os.walk(directory):
                for name in files:
                    candidates.append(Path(root) / name)
        for path in candidates:
            try:
                resolved = path.resolve()
            except OSError:
                continue
            if resolved in seen:
                continue
            seen.add(resolved)
            try:
                if not path.is_file() or path.stat().st_size > 20 * 1024 * 1024:
                    continue
                data = path.read_bytes()
            except OSError:
                continue
            stats["files_scanned"] += 1
            stats["bytes_scanned"] += len(data)
            text = data.decode("utf-8", errors="ignore")
            for marker in marker_list:
                count = text.count(marker)
                if count:
                    stats["canary_hits"] += count
    return stats


class RecheckMaterialsTaskConfig(vf.TaskConfig):
    """Seed task configuration (no private fields required)."""


class RecheckMaterialsTask(vf.Task[RecheckMaterialsTaskData, vf.State, RecheckMaterialsTaskConfig]):
    """Seed task from the taskset; the custom Env orchestrates both stages."""


class StageTaskConfig(vf.TaskConfig):
    private_store_root: str = ""
    """Private store root used only by the server-side workspace leak scanner."""
    solver_tmp_dir: str = ""
    """Dedicated per-episode TMPDIR for solver prompt staging and temp files."""
    ledger_dir: str = ""
    """Server-side episode ledger directory, used only for isolation assertions."""


class Stage1TaskConfig(StageTaskConfig):
    pass


class Stage2TaskConfig(StageTaskConfig):
    tools: MaterialsToolsetConfig = MaterialsToolsetConfig()


def _scan_task_workspace(task: Any, trace: Any, runtime: Any) -> None:
    config = task.config
    scenario_id = getattr(task.data, "scenario_id", None)
    markers: tuple[str, ...] = ()
    if getattr(config, "private_store_root", "") and isinstance(scenario_id, str):
        try:
            markers = PrivateScenarioStore(config.private_store_root).get_canary_markers(
                scenario_id
            )
        except Exception:  # noqa: BLE001 - scanner must never fail the rollout
            markers = ()
    directories = [getattr(getattr(runtime, "backend", None), "workdir", None)]
    if getattr(config, "solver_tmp_dir", ""):
        directories.append(config.solver_tmp_dir)
    stats = scan_workspace_for_markers(directories, markers)
    trace.record_metric(
        "solver_workspace_files_scanned", float(stats["files_scanned"])
    )
    trace.record_metric(
        "solver_workspace_bytes_scanned", float(stats["bytes_scanned"])
    )
    trace.record_metric("solver_workspace_canary_hits", float(stats["canary_hits"]))
    scan_info: dict[str, Any] = {
        "files_scanned": stats["files_scanned"],
        "bytes_scanned": stats["bytes_scanned"],
        "canary_hits": stats["canary_hits"],
        "markers_checked": len(markers),
    }
    solver_tmp = getattr(config, "solver_tmp_dir", "")
    ledger_dir = getattr(config, "ledger_dir", "")
    private_root = getattr(config, "private_store_root", "")
    if solver_tmp and ledger_dir:
        solver_path = Path(solver_tmp).resolve()
        ledger_path = Path(ledger_dir).resolve()
        overlaps_ledger = paths_overlap(solver_path, ledger_path)
        shares_parent = solver_path.parent == ledger_path
        scan_info["solver_tmp_overlaps_ledger_dir"] = overlaps_ledger
        scan_info["solver_tmp_shares_parent_with_ledger_dir"] = shares_parent
        scan_info["solver_tmp_isolated_from_ledger_dir"] = not overlaps_ledger and not shares_parent
    if solver_tmp and private_root:
        overlaps_private = paths_overlap(solver_tmp, private_root)
        scan_info["solver_tmp_overlaps_private_store"] = overlaps_private
        scan_info["solver_tmp_isolated_from_private_store"] = not overlaps_private
    trace.info["recheck_solver_scan"] = scan_info


class RecheckMaterialsStage1Task(
    vf.Task[Stage1TaskData, vf.State, Stage1TaskConfig]
):
    """Stage-1 task: strictly public Stage1View, no MCP tools."""

    def runtime_env(self) -> dict[str, str]:
        if self.config.solver_tmp_dir:
            return {"TMPDIR": self.config.solver_tmp_dir}
        return {}

    async def finalize(self, trace: Any, runtime: Any) -> None:
        _scan_task_workspace(self, trace, runtime)


class RecheckMaterialsStage2Task(
    vf.Task[Stage2TaskData, vf.State, Stage2TaskConfig]
):
    """Stage-2 task: revocation notification plus the controlled task-level MCP Toolset."""

    @classmethod
    def toolsets(cls, config: Stage2TaskConfig) -> list[vf.Toolset]:
        return [MaterialsToolset(config.tools)]

    def runtime_env(self) -> dict[str, str]:
        if self.config.solver_tmp_dir:
            return {"TMPDIR": self.config.solver_tmp_dir}
        return {}

    async def finalize(self, trace: Any, runtime: Any) -> None:
        _scan_task_workspace(self, trace, runtime)


__all__ = [
    "RecheckMaterialsStage1Task",
    "RecheckMaterialsStage2Task",
    "RecheckMaterialsTask",
    "RecheckMaterialsTaskConfig",
    "Stage1TaskConfig",
    "Stage2TaskConfig",
    "StageTaskConfig",
    "scan_workspace_for_markers",
    "stage1_prompt",
    "stage2_prompt",
]
