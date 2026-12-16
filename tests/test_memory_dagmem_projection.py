"""Real dagmem projection robustness tests (require RECHECK_DAGMEM_BIN)."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from conftest import require_dagmem_binary
from p41_support import (
    run_archive_then_revoke_case,
    run_bad_edge_and_missing_edge_case,
    run_branch_isolation_and_lag_suite,
    run_crash_replay_suite,
    run_multi_episode_isolation_case,
    run_rebuild_100_events_case,
    run_shared_template_case,
    run_status_crash_replay_case,
)

from recheck.memory import generate_scenarios
from memory_reference import reference_state

pytestmark = pytest.mark.dagmem


def test_real_dagmem_shared_template_misjudgment_and_guard(tmp_path: Path) -> None:
    binary = require_dagmem_binary()
    result = run_shared_template_case(binary, tmp_path)
    assert result["passed"] is True, result


def test_real_dagmem_archive_then_revoke_and_unarchive_recompute(tmp_path: Path) -> None:
    binary = require_dagmem_binary()
    result = run_archive_then_revoke_case(binary, tmp_path)
    assert result["passed"] is True, result


def test_real_dagmem_bad_declared_edge_and_missing_edge(tmp_path: Path) -> None:
    binary = require_dagmem_binary()
    result = run_bad_edge_and_missing_edge_case(binary, tmp_path)
    assert result["passed"] is True, result


def test_real_dagmem_branch_isolation_and_projection_lag_guard(tmp_path: Path) -> None:
    binary = require_dagmem_binary()
    result = run_branch_isolation_and_lag_suite(binary, tmp_path)
    assert result["passed"] is True, result
    assert result["isolation"]["branch_isolation_holds"] is True
    assert result["lag_guard"]["error_code"] == "RECHECK_E_PROJECTION_LAG"


def test_real_dagmem_outbox_crash_replay_no_duplicates(tmp_path: Path) -> None:
    binary = require_dagmem_binary()
    result = run_crash_replay_suite(binary, tmp_path)
    assert result["passed"] is True, result
    for round_result in result["rounds"]:
        assert round_result["crashed_as_expected"] is True
        assert round_result["no_duplicate_active_mappings"] is True
        assert round_result["identical_to_clean"] is True


def test_real_dagmem_rebuild_100_events_and_reindex(tmp_path: Path) -> None:
    binary = require_dagmem_binary()
    result = run_rebuild_100_events_case(binary, tmp_path)
    assert result["event_count"] >= 100
    assert result["passed"] is True, result["checks"]
    for branch, comp in result["comparisons"].items():
        assert comp["snapshot_digest_equal"] is True, branch
        assert comp["recheck_set_equal"] is True, branch
        assert comp["validity_equal"] is True, branch
        assert comp["visibility_table_equal"] is True, branch
        assert comp["native_effective_equal"] is True, branch
        assert comp["native_review_ids_equal"] is True, branch
        assert comp["native_effective_nonvalid_equal"] is True, branch
        assert comp["native_suggested_equal"] is True, branch
        assert comp["graph_edges_equal"] is True, branch
        assert set(comp["graph_edge_counts"]) >= {
            "declared", "observed", "seen", "supersedes"
        }
        assert set(result["before"][branch]["graph_edges"]) >= {
            "declared", "observed", "seen", "supersedes"
        }
    assert result["checks"]["reindex_identical"] is True
    assert result["checks"]["all_verify_ok"] is True
    assert result["checks"]["rebuild_native_review_equal"] is True
    assert result["checks"]["rebuild_graph_edges_equal"] is True
    assert result["checks"]["rebuild_native_effective_equal"] is True
    assert result["checks"]["rebuild_visibility_table_equal"] is True


def test_real_dagmem_multi_episode_same_branch_isolation(tmp_path: Path) -> None:
    binary = require_dagmem_binary()
    result = run_multi_episode_isolation_case(binary, tmp_path)
    assert result["passed"] is True, result
    assert result["checks"]["ep2_unprojected_seq_is_zero"] is True
    assert result["checks"]["ep2_unprojected_raises_lag"] is True
    assert result["checks"]["ep1_revoke_isolated_to_ep1"] is True
    assert result["checks"]["ep2_revoke_isolated_to_ep2"] is True


def test_real_dagmem_status_set_crash_replay_reconciles_orphan(tmp_path: Path) -> None:
    binary = require_dagmem_binary()
    result = run_status_crash_replay_case(binary, tmp_path)
    assert result["passed"] is True, result
    assert result["checks"]["crashed_exit_137"] is True
    assert result["checks"]["reconciled_revoke_event"] is True
    assert result["checks"]["status_mapping_recorded"] is True
    assert result["checks"]["identical_to_clean"] is True


def test_scenarios_truth_nonempty_all_categories() -> None:
    scenarios = generate_scenarios(seed=20261216, count=60)
    assert len(scenarios) == 60
    categories = {scenario.category for scenario in scenarios}
    assert len(categories) == 6
    for scenario in scenarios:
        state = reference_state(scenario.events)
        assert state["recheck_set"], scenario.scenario_id
    # Determinism with fixed seed.
    again = generate_scenarios(seed=20261216, count=60)
    assert [s.to_public_dict() for s in scenarios] == [s.to_public_dict() for s in again]
