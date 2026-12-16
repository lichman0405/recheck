"""Native Verifiers Taskset loading public seed tasks from the private store."""

from __future__ import annotations

from pathlib import Path

import verifiers.v1 as vf

from recheck.runners.materials_runtime import PrivateScenarioStore
from recheck_materials.models import RecheckMaterialsTaskData
from recheck_materials.tasks import RecheckMaterialsTask, RecheckMaterialsTaskConfig


class RecheckMaterialsTasksetConfig(vf.TasksetConfig):
    scenario_store_root: str = ""
    """Server/scoring-side private scenario store (never copied to task data)."""
    ledger_root: str = ""
    """Base directory where each episode's SQLite WAL ledger is created."""
    task: RecheckMaterialsTaskConfig = RecheckMaterialsTaskConfig()


class RecheckMaterialsTaskset(vf.Taskset[RecheckMaterialsTask, RecheckMaterialsTasksetConfig]):
    """Yields one public seed task per opaque scenario id in the private store."""

    def load(self) -> list[RecheckMaterialsTask]:
        store_root = self.config.scenario_store_root
        if not store_root:
            raise ValueError(
                "RecheckMaterialsTaskset requires scenario_store_root in its config"
            )
        store = PrivateScenarioStore(Path(store_root))
        tasks: list[RecheckMaterialsTask] = []
        for idx, scenario_id in enumerate(store.list_scenario_ids()):
            tasks.append(
                RecheckMaterialsTask(
                    RecheckMaterialsTaskData(
                        idx=idx,
                        id=scenario_id,
                        name=scenario_id,
                        scenario_id=scenario_id,
                        description="Recheck two-stage materials evidence revision task",
                    ),
                    self.config.task,
                )
            )
        return tasks


__all__ = ["RecheckMaterialsTaskset", "RecheckMaterialsTasksetConfig"]
