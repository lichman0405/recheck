"""Subprocess worker injecting a real os._exit(137) crash into projection."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

from recheck.core import Ledger
from recheck.memory import DagmemProjector


def main(argv: list[str]) -> int:
    spec = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    crash_point = spec["crash_point"]
    crash_event_id = spec.get("crash_event_id")
    ledger = Ledger(Path(spec["ledger_root"]))
    projector = DagmemProjector(
        ledger,
        Path(spec["projector_dir"]),
        binary=Path(spec["binary"]),
        projector_name=spec.get("projector_name", "dagmem-projector-v1"),
    )

    def hook(point: str, info: dict) -> None:
        if point != crash_point:
            return
        if crash_event_id is not None and info.get("event_id") != crash_event_id:
            return
        os._exit(137)

    report = projector.project_pending(fault_hook=hook)
    print(json.dumps(report, sort_keys=True))
    projector.close()
    ledger.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
