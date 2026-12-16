"""Real dagmem three-arm ablation tests (require RECHECK_DAGMEM_BIN)."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from conftest import require_dagmem_binary
from memory_reference import truth_provider

from recheck.memory import (
    generate_scenarios,
    render_category_markdown_table,
    render_markdown_table,
    run_ablation,
    write_summary_csv,
)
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
    assert (
        arms["no-memory"]["truth_total"]
        == arms["dagmem"]["truth_total"]
        == arms["flat-log"]["truth_total"]
    )
    # The dagmem arm reports the real native binary's review/export output:
    # honest (non-perfect) recall/precision, never the Python oracle.
    assert 0.0 < arms["dagmem"]["recheck_recall"] < 1.0
    assert 0.0 < arms["dagmem"]["missed_recheck_rate"] < 1.0
    assert arms["dagmem"]["false_negatives"] > 0
    assert arms["dagmem"]["false_positives"] > 0
    assert arms["dagmem"]["recheck_precision"] < 1.0
    assert arms["dagmem"]["access_total"] > arms["flat-log"]["access_total"]
    assert arms["dagmem"]["cli_calls_total"] > 0
    assert 0.0 <= arms["flat-log"]["recheck_recall"] < 1.0

    for scenario_result in results["per_scenario"]:
        dag = scenario_result["arms"]["dagmem"]
        assert dag["arm"] == "dagmem"
        assert dag["proposed"] == dag["advisory"]
        assert set(dag["proposed"]) == set(dag["details"]["native_suggested"])
        assert set(dag["advisory"]) == set(dag["details"]["native_review_ids"]) | set(
            dag["details"]["native_effective_nonvalid"]
        )

    by_category = results["by_category"]
    assert set(by_category) == {scenario.category for scenario in scenarios}
    for category in ("multihop", "archive_revoke", "revoke_confirm_rerevoke"):
        dag = by_category[category]["dagmem"]
        flat = by_category[category]["flat-log"]
        none = by_category[category]["no-memory"]
        assert dag["recheck_recall"] > flat["recheck_recall"], category
        assert flat["recheck_recall"] > none["recheck_recall"], category
        assert dag["missed_recheck_rate"] < flat["missed_recheck_rate"], category
    # Real native limitations must be reported honestly, not fabricated as zero.
    assert by_category["scope_gap_missing_edge"]["dagmem"]["false_negatives"] > 0
    assert by_category["revision"]["dagmem"]["false_negatives"] > 0
    assert by_category["distractor_shared_template"]["dagmem"]["false_positives"] > 0
    assert by_category["distractor_shared_template"]["dagmem"]["false_negatives"] > 0

    assert "dagmem" in render_markdown_table(results)
    category_table = render_category_markdown_table(results)
    assert "`scope_gap_missing_edge`" in category_table
    csv_path = tmp_path / "summary.csv"
    write_summary_csv(results, csv_path)
    csv_text = csv_path.read_text(encoding="utf-8")
    assert "scope_gap_missing_edge" in csv_text and "ALL" in csv_text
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
    saw_miss_or_fp = False
    for scenario_result in results["per_scenario"]:
        dag = scenario_result["arms"]["dagmem"]
        assert dag["arm"] == "dagmem"
        assert isinstance(dag["advisory"], list)
        assert isinstance(dag["native_missed"], list)
        assert dag["proposed"] == dag["advisory"]
        assert dag["proposed"] == dag["details"]["native_suggested"]
        truth = set(scenario_result["truth_recheck"])
        proposed = set(dag["proposed"])
        assert dag["true_positives"] == len(truth & proposed)
        assert dag["false_positives"] == len(proposed - truth)
        assert dag["false_negatives"] == len(truth - proposed)
        if dag["false_positives"] or dag["false_negatives"]:
            saw_miss_or_fp = True
    assert saw_miss_or_fp is True
