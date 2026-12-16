"""Public Verifiers TaskData models for the Recheck materials plugin.

Only public views and opaque identifiers live here.  Private scenarios,
future revisions, expected answers and canary markers stay in the server-side
``PrivateScenarioStore``.
"""

from __future__ import annotations

from typing import Any, Literal

import verifiers.v1 as vf


class RecheckMaterialsTaskData(vf.TaskData):
    """Seed task public data: an opaque scenario id only."""

    scenario_id: str


class Stage1TaskData(vf.TaskData):
    """Stage-1 public wire data: the strictly public Stage1View."""

    scenario_id: str
    stage: Literal[1] = 1
    stage1_view: dict[str, Any]


class Stage2TaskData(vf.TaskData):
    """Stage-2 public wire data: the revocation notice only (no replacement report)."""

    scenario_id: str
    stage: Literal[2] = 2
    stage2_notification: dict[str, Any]


__all__ = [
    "RecheckMaterialsTaskData",
    "Stage1TaskData",
    "Stage2TaskData",
]
