"""P2.1 full 500-scenario differential test against independent reference."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from materials_differential_runner import run_differential


def test_500_scenarios_match_independent_reference_zero_difference() -> None:
    report = run_differential(seed=20261216, count=500)
    assert report["scenario_count"] == 500
    assert report["mismatch_count"] == 0
    assert report["mismatches"] == []
    assert report["gold_stage_matches"] == 500
    assert report["gold_sets_matches"] == 500
    assert report["policy_full_matches"] == report["policy_comparisons"]
    assert report["policy_comparisons"] == 500 * len(report["policies"])
    assert report["coverage"] == {
        "missing_variants": [],
        "missing_flip_directions": [],
        "missing_units": [],
    }
    assert report["all_consistent"] is True
    # Every required variant appears deterministically in the fixed-seed 500 set.
    assert set(report["variant_counts"]) == {
        "baseline_abc",
        "unrelated_correction",
        "unavailable_report",
        "unit_transform",
        "threshold_flip",
        "same_values_different_source",
    }
    assert all(count >= 80 for count in report["variant_counts"].values())
    # All six bidirectional flip directions appear among the generated A/B claims.
    for direction in (
        "accept->defer",
        "accept->reject",
        "reject->defer",
        "reject->accept",
        "defer->accept",
        "defer->reject",
    ):
        assert report["flip_direction_counts_ab"][direction] > 0
    assert report["unit_transform_scenarios_by_unit"] == {"GPa": 83, "kPa": 83, "MPa": 83}


def test_reference_program_does_not_import_production_package() -> None:
    source = (Path(__file__).resolve().parent / "materials_reference.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    assert imported
    assert not any(name == "recheck" or name.startswith("recheck.") for name in imported)
    assert "import recheck" not in source
    assert "from recheck" not in source
