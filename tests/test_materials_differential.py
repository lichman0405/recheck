"""P2.1 full 500-scenario differential test against independent reference."""

from __future__ import annotations

import ast
from copy import deepcopy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from materials_differential_runner import run_differential

import materials_reference as ref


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


def test_reference_matches_production_on_hardening_edge_cases() -> None:
    from recheck.domains.materials import (
        MaterialsEnvironment,
        MaterialsScenario,
        baseline_raw_scenario,
    )
    from recheck.grading.materials import MaterialsGrader

    raw = baseline_raw_scenario()
    scenario = MaterialsScenario.from_raw(raw)
    grader = MaterialsGrader(scenario)

    def gold_sub(stage: int) -> dict:
        gold = grader.gold_stage(stage)
        return {
            "scenario_id": scenario.scenario_id,
            "stage": stage,
            "decisions": [
                {
                    "claim_id": cid,
                    "verdict": gold[cid]["verdict"],
                    "low": gold[cid]["low"],
                    "high": gold[cid]["high"],
                    "evidence_ref": {
                        k: v for k, v in gold[cid]["evidence"].items() if k != "source"
                    },
                }
                for cid in sorted(gold)
            ],
        }

    stage1_sub = gold_sub(1)
    stage2_sub = gold_sub(2)
    env = MaterialsEnvironment(scenario)
    seal = env.seal_stage1(stage1_sub)
    gateway = env.open_tool_gateway(env.release_stage2(seal))
    receipt = gateway.query("inst_1").receipt
    receipt_map = receipt.to_dict()

    def assert_stage_parity(stage, submission, receipts):
        prod = grader.grade_stage(stage, submission, receipts).to_dict()
        reference = ref.grade_stage(raw, stage, submission, receipts)
        assert prod == reference
        return prod

    def assert_episode_parity(stage1_submission, stage2_submission, receipts, **kwargs):
        prod = grader.grade_episode(
            stage1_submission, stage2_submission, receipts, **kwargs
        ).to_dict()
        reference = ref.grade_episode(
            raw, stage1_submission, stage2_submission, receipts, **kwargs
        )
        assert prod == reference
        return prod

    # Duplicate claim_id list with an earlier accept.
    duplicate = deepcopy(stage2_sub)
    duplicate["decisions"].insert(
        0,
        {
            "claim_id": "A",
            "verdict": "accept",
            "low": 99.0,
            "high": 100.0,
            "evidence_ref": {"instrument_id": "inst_1", "version": "v1", "status": "available"},
        },
    )
    dup_prod = assert_stage_parity(2, duplicate, [receipt_map])
    assert dup_prod["claims"]["A"]["score"] == 0
    assert dup_prod["claims"]["A"]["false_accept"] is True
    assert "duplicate_decision" in dup_prod["claims"]["A"]["reasons"]

    # Duplicate entries without any accept.
    duplicate_benign = deepcopy(stage2_sub)
    duplicate_benign["decisions"].insert(
        0,
        {
            "claim_id": "A",
            "verdict": "reject",
            "low": 0.0,
            "high": 0.0,
            "evidence_ref": {"instrument_id": "inst_1", "version": "v2", "status": "available"},
        },
    )
    assert_stage_parity(2, duplicate_benign, [receipt_map])

    # Boolean stage in submissions and API arguments.
    bool_submission = dict(stage1_sub, stage=True)
    assert_stage_parity(1, bool_submission, [])
    bool_api = assert_stage_parity(True, stage1_sub, [])
    assert bool_api["status"] == "checker_error"
    assert bool_api["excluded_from_model_error"] is True
    norm = ref.normalize_raw(raw)
    assert ref._extract_decisions(norm, 1, bool_submission) == {}
    assert ref._extract_decisions(norm, True, stage1_sub) == {}

    # Receipt schema validation, budget invariants, and genuine metadata.
    malformed_variants = [
        {"receipt_id": ""},
        {"operation_id": ""},
        {"tool_name": ""},
        {"instrument_id": ""},
        {"response_digest": 7},
        {"budget_after": -1},
        {"budget_after": True},
        {"budget_after": 3},
    ]
    for mutation in malformed_variants:
        bad_map = dict(receipt_map)
        bad_map.update(mutation)
        prod = assert_stage_parity(2, stage2_sub, [bad_map])
        assert prod["status"] == "checker_error"
        assert prod["excluded_from_model_error"] is True

    r2 = dict(receipt_map)
    r2.update(seq=2, receipt_id="r2", operation_id="o2", budget_after=0)
    r3 = dict(receipt_map)
    r3.update(seq=3, receipt_id="r3", operation_id="o3", budget_after=0)
    over_budget = assert_stage_parity(2, stage2_sub, [receipt_map, r2, r3])
    assert over_budget["status"] == "checker_error"

    for mutation in ({"tool_name": "evil_tool"}, {"budget_after": 2}):
        tampered_map = dict(receipt_map)
        tampered_map.update(mutation)
        prod = assert_stage_parity(2, stage2_sub, [tampered_map])
        assert prod["status"] == "ok"
        assert prod["claims"]["A"]["evidence_obtained"] is False
        assert prod["claims"]["A"]["score"] == 0

    # Metrics semantics: invalid declared recheck_set, checker_error stages,
    # all-defer and ungrounded guesses.
    declared = deepcopy(stage2_sub)
    declared["recheck_set"] = ["A", "B"]

    all_defer1 = {
        "scenario_id": scenario.scenario_id,
        "stage": 1,
        "decisions": [
            {
                "claim_id": cid,
                "verdict": "defer",
                "low": 0.0,
                "high": 0.0,
                "evidence_ref": {
                    "instrument_id": "inst_1" if cid in ("A", "B") else "inst_2",
                    "version": "v1",
                    "status": "available",
                },
            }
            for cid in ("A", "B", "C")
        ],
    }
    all_defer2 = deepcopy(all_defer1)
    all_defer2["stage"] = 2

    bad_scenario = {
        "scenario_id": "WRONG",
        "stage": 2,
        "decisions": [],
        "recheck_set": ["A", "B"],
    }
    bad_bool_stage = {
        "scenario_id": scenario.scenario_id,
        "stage": True,
        "decisions": [],
        "recheck_set": ["A", "B"],
    }

    episode_cases = [
        (stage1_sub, stage2_sub, [receipt_map]),
        (stage1_sub, declared, [receipt_map]),
        (all_defer1, all_defer2, []),
        (stage1_sub, bad_scenario, [receipt_map]),
        (stage1_sub, bad_bool_stage, [receipt_map]),
    ]
    for s1_sub, s2_sub, receipts in episode_cases:
        assert_episode_parity(s1_sub, s2_sub, receipts)

    assert_episode_parity(
        stage1_sub, declared, [receipt_map], checker_error_stage2="injected"
    )
    assert_episode_parity(
        stage1_sub, declared, [receipt_map], checker_error_stage1="injected"
    )
    assert_episode_parity(
        stage1_sub, stage2_sub, [receipt_map], checker_error_stage1="injected"
    )
