"""Real dagmem three-arm ablation tests (require RECHECK_DAGMEM_BIN)."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from conftest import require_dagmem_binary
from memory_reference import truth_provider

from recheck.memory import generate_scenarios, render_markdown_table, run_ablation
from recheck.memory.interface import deterministic_tokens

pytestmark = pytest.mark.dagmem


def test_real_dagmem_three_arm_ablation(tmp_path: Path) -> None:
    binary = require_dagmem_binary()
    scenarios = generate_scenarios(seed=20261216, count=12)
    results = run_ablation(
        scenarios,
        truth_provider,
        work_dir=tmp_path / "ablation",
        binary=binary,
        projector_name="p41-test-ablation-projector",
    )
    assert results["scenario_count"] == 12
    arms = results["arms"]
    assert arms["no-memory"]["recheck_recall"] == 0.0
    assert arms["no-memory"]["missed_recheck_rate"] == 1.0
    assert arms["no-memory"]["access_total"] == 0
    assert arms["no-memory"]["injected_context_tokens_total"] == 0
    assert arms["dagmem"]["recheck_recall"] == 1.0
    assert arms["dagmem"]["missed_recheck_rate"] == 0.0
    assert arms["dagmem"]["recheck_precision"] == 1.0
    assert arms["dagmem"]["mischange_rate"] == 0.0
    assert arms["dagmem"]["access_total"] > arms["flat-log"]["access_total"] or arms["dagmem"]["cli_calls_total"] > 0
    assert 0.0 <= arms["flat-log"]["recheck_recall"] < 1.0
    assert arms["no-memory"]["truth_total"] == arms["dagmem"]["truth_total"] == arms["flat-log"]["truth_total"]
    assert "dagmem" in render_markdown_table(results)
    assert deterministic_tokens("四字节") == 1


def test_real_dagmem_ablation_native_advisory_metrics(tmp_path: Path) -> None:
    binary = require_dagmem_binary()
    scenarios = generate_scenarios(seed=20261216, count=6)
    results = run_ablation(
        scenarios,
        truth_provider,
        work_dir=tmp_path / "ablation-advisory",
        binary=binary,
        projector_name="p41-test-ablation-advisory",
    )
    for scenario_result in results["per_scenario"]:
        dag = scenario_result["arms"]["dagmem"]
        assert dag["arm"] == "dagmem"
        assert isinstance(dag["advisory"], list)
        assert isinstance(dag["native_missed"], list)
        assert dag["recheck_recall"] == 1.0
        assert dag["recheck_precision"] == 1.0
