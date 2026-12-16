"""Export Verifiers Episodes and their ledger receipts for cold-start rescoring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from recheck.runners.materials_runtime import export_episode_record


def _recheck_info(episode_record: dict[str, Any]) -> dict[str, Any] | None:
    traces = episode_record.get("traces")
    if not isinstance(traces, list):
        return None
    for trace in traces:
        if not isinstance(trace, dict):
            continue
        info = trace.get("info")
        if isinstance(info, dict):
            recheck = info.get("recheck")
            if isinstance(recheck, dict):
                return recheck
    return None


def export_verifiers_episode(
    episode: Any,
    export_dir: Path | str,
    *,
    ledger_root_base: Path | str,
) -> dict[str, Any]:
    """Export one ``verifiers.v1.Episode`` into ``export_dir/traces.jsonl``.

    The public trace record is kept verbatim; saved receipt manifests and a
    sqlite backup of the episode ledger are written beside it.
    """

    encoded = episode.to_json()
    episode_record = json.loads(encoded.decode("utf-8"))
    info = _recheck_info(episode_record) or {}
    scenario_id = info.get("scenario_id")
    if not isinstance(scenario_id, str):
        scenario_id = getattr(getattr(episode.task, "data", None), "scenario_id", "")
    ledger_id = info.get("ledger_id")
    ledger_source = None
    if isinstance(ledger_id, str) and ledger_id:
        ledger_source = Path(ledger_root_base) / ledger_id
    scope_raw = info.get("ledger_scope")
    scope = None
    if isinstance(scope_raw, list) and len(scope_raw) == 3:
        scope = tuple(str(item) for item in scope_raw)
    return export_episode_record(
        export_dir,
        episode_record,
        scenario_id=str(scenario_id),
        episode_id=str(episode.id),
        ledger_source_dir=ledger_source,
        ledger_scope=scope,  # type: ignore[arg-type]
    )


__all__ = ["export_verifiers_episode"]
