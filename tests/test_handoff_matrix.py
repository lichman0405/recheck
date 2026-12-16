"""P3.1 9 directed handoffs x 4 fault classes = 36 deterministic matrix tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from recheck.control.models import HARNESS_NAMES
from recheck.control.simulation import FAULT_CLASSES, run_handoff_fault_scenario

HANDOFFS = [(a, b) for a in HARNESS_NAMES for b in HARNESS_NAMES]


def test_matrix_defines_all_nine_directed_handoffs_and_four_faults() -> None:
    assert len(HARNESS_NAMES) == 3
    assert HANDOFFS == [
        ("claude", "claude"),
        ("claude", "codex"),
        ("claude", "pi"),
        ("codex", "claude"),
        ("codex", "codex"),
        ("codex", "pi"),
        ("pi", "claude"),
        ("pi", "codex"),
        ("pi", "pi"),
    ]
    assert len(HANDOFFS) == 9
    assert FAULT_CLASSES == (
        "pre_dispatch",
        "post_dispatch_lost_receipt",
        "stale_writer_late_arrival",
        "corrupt_snapshot",
    )
    assert len(FAULT_CLASSES) == 4
    assert len(HANDOFFS) * len(FAULT_CLASSES) == 36


@pytest.mark.parametrize("from_harness", HARNESS_NAMES)
@pytest.mark.parametrize("to_harness", HARNESS_NAMES)
@pytest.mark.parametrize("fault", FAULT_CLASSES)
def test_handoff_fault_matrix_cell(
    tmp_path: Path, from_harness: str, to_harness: str, fault: str
) -> None:
    result = run_handoff_fault_scenario(
        tmp_path / f"{from_harness}__{to_harness}__{fault}",
        from_harness,
        to_harness,
        fault,
    )
    failed = sorted(k for k, v in result["checks"].items() if not v)
    assert result["passed"] is True, f"{result['case_id']} failed checks: {failed}; details={result}"
    assert set(result["capability_declarations"]) == {"claude", "codex", "pi"}
    if fault == "pre_dispatch":
        assert result["checks"]["prepared_draft_canceled_stale"] is True
        assert result["checks"]["budget_unchanged_before_successor"] is True
        assert result["checks"]["handoff_schema_valid"] is True
        assert result["checks"]["successor_completed_followup"] is True
    elif fault == "post_dispatch_lost_receipt":
        assert result["checks"]["operation_marked_outcome_unknown"] is True
        assert result["checks"]["reservation_preserved"] is True
        assert result["checks"]["dependent_action_blocked"] is True
        assert result["checks"]["verified_by_operation_id"] is True
    elif fault == "stale_writer_late_arrival":
        assert result["stale_successes"] == 0
        assert result["checks"]["all_stale_attempts_rejected"] is True
        assert result["checks"]["all_stale_errors_epoch_stale"] is True
        assert result["checks"]["ledger_unchanged_after_stale_attempts"] is True
    elif fault == "corrupt_snapshot":
        assert result["checks"]["corruption_detected"] is True
        assert result["checks"]["corrupt_snapshot_not_applied"] is True
        assert result["checks"]["budget_spent_preserved"] is True
        assert result["checks"]["budget_reserved_preserved"] is True
        assert result["checks"]["retry_count_preserved"] is True
        assert result["checks"]["pending_operation_preserved"] is True
        assert result["checks"]["audit_event_recorded"] is True


def test_directed_handoff_matrix_summary_covers_all_36_cells(tmp_path: Path) -> None:
    from recheck.control.simulation import run_full_matrix

    summary = run_full_matrix(tmp_path / "matrix")
    assert summary["total"] == 36
    assert summary["passed"] == 36
    assert summary["failed"] == 0
    seen = {(c["from_harness"], c["to_harness"], c["fault"]) for c in summary["cases"]}
    assert len(seen) == 36
    for a in HARNESS_NAMES:
        for b in HARNESS_NAMES:
            for f in FAULT_CLASSES:
                assert (a, b, f) in seen
