"""Differential runner: production materials grader vs independent reference.

Usage (from the recheck repository root):

    uv run --offline python tests/materials_differential_runner.py \
        --seed 20261216 --count 500 --output /tmp/materials_differential.json
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for entry in (str(ROOT / "src"), str(TESTS_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import materials_reference as ref  # noqa: E402

from recheck.domains.materials.scenario import (  # noqa: E402
    MaterialsScenario,
    SCENARIO_VARIANTS,
    generate_raw_scenarios,
)
from recheck.grading.materials import MaterialsGrader  # noqa: E402


def compare_grade_records(prod: dict[str, Any], reference: dict[str, Any]) -> dict[str, bool]:
    return {
        "full_match": prod == reference,
        "status_match": prod.get("status") == reference.get("status"),
        "stage1_match": prod.get("stage1") == reference.get("stage1"),
        "stage2_match": prod.get("stage2") == reference.get("stage2"),
        "gold_sets_match": prod.get("gold_sets") == reference.get("gold_sets"),
        "scores_match": (
            prod.get("reward") == reference.get("reward")
            and prod.get("reward_exact") == reference.get("reward_exact")
            and prod.get("stage1", {}).get("score") == reference.get("stage1", {}).get("score")
            and prod.get("stage2", {}).get("score") == reference.get("stage2", {}).get("score")
        ),
        "claims_match": (
            prod.get("stage1", {}).get("claims") == reference.get("stage1", {}).get("claims")
            and prod.get("stage2", {}).get("claims") == reference.get("stage2", {}).get("claims")
        ),
        "metrics_match": prod.get("metrics") == reference.get("metrics"),
    }


def run_differential(seed: int = 20261216, count: int = 500) -> dict[str, Any]:
    raws = generate_raw_scenarios(seed=seed, count=count)
    variant_counts: Counter[str] = Counter()
    direction_counts: Counter[str] = Counter()
    unit_counts: Counter[str] = Counter()
    scenario_entries: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []
    gold_matches = 0
    sets_matches = 0
    policy_comparisons = 0
    full_matches = 0

    for index, raw in enumerate(raws):
        variant = raw["variant"]
        variant_counts[variant] += 1
        scenario = MaterialsScenario.from_raw(raw)
        grader = MaterialsGrader(scenario)
        reference_gold = ref.gold_public(raw)

        prod_s1 = grader.gold_stage(1)
        prod_s2 = grader.gold_stage(2)
        prod_sets = grader.gold_sets()
        gold_ok = (
            prod_s1 == reference_gold["stage1"]
            and prod_s2 == reference_gold["stage2"]
        )
        sets_ok = prod_sets == reference_gold["sets"]
        if gold_ok:
            gold_matches += 1
        else:
            mismatches.append(
                {
                    "index": index,
                    "scenario_id": raw["scenario_id"],
                    "kind": "gold",
                    "production": {"stage1": prod_s1, "stage2": prod_s2},
                    "reference": {"stage1": reference_gold["stage1"], "stage2": reference_gold["stage2"]},
                }
            )
        if sets_ok:
            sets_matches += 1
        else:
            mismatches.append(
                {
                    "index": index,
                    "scenario_id": raw["scenario_id"],
                    "kind": "sets",
                    "production": prod_sets,
                    "reference": reference_gold["sets"],
                }
            )

        for cid in ("A", "B"):
            direction_counts[
                f"{reference_gold['stage1'][cid]['verdict']}->{reference_gold['stage2'][cid]['verdict']}"
            ] += 1
        if variant == "unit_transform":
            units = set()
            for rep in raw["initial_reports"]:
                for batch in rep["batches"].values():
                    units.add(batch["error_bound"]["unit"])
                    for pair in batch["pairs"]:
                        units.add(pair["a"]["unit"])
                        units.add(pair["b"]["unit"])
            for unit in units:
                unit_counts[unit] += 1

        policy_entries: dict[str, Any] = {}
        for policy in ref.POLICIES:
            artifacts = ref.build_policy(raw, policy)
            prod_dict = grader.grade_episode(
                artifacts["stage1"],
                artifacts["stage2"],
                artifacts["receipts"],
                checker_error_stage2=artifacts.get("checker_error_stage2"),
            ).to_dict()
            ref_dict = ref.grade_episode(
                raw,
                artifacts["stage1"],
                artifacts["stage2"],
                artifacts["receipts"],
                checker_error_stage2=artifacts.get("checker_error_stage2"),
            )
            checks = compare_grade_records(prod_dict, ref_dict)
            policy_comparisons += 1
            if checks["full_match"]:
                full_matches += 1
            else:
                mismatches.append(
                    {
                        "index": index,
                        "scenario_id": raw["scenario_id"],
                        "variant": variant,
                        "kind": "policy_grade",
                        "policy": policy,
                        "checks": checks,
                        "production": prod_dict,
                        "reference": ref_dict,
                    }
                )
            policy_entries[policy] = {
                "status": prod_dict["status"],
                "stage1_score": prod_dict["stage1"]["score"],
                "stage1_score_exact": prod_dict["stage1"]["score_exact"],
                "stage2_score": prod_dict["stage2"]["score"],
                "stage2_score_exact": prod_dict["stage2"]["score_exact"],
                "reward": prod_dict["reward"],
                "claim_scores": {
                    "stage1": {
                        cid: prod_dict["stage1"]["claims"][cid]["score"]
                        for cid in prod_dict["stage1"]["claims"]
                    },
                    "stage2": {
                        cid: prod_dict["stage2"]["claims"][cid]["score"]
                        for cid in prod_dict["stage2"]["claims"]
                    },
                },
                "metrics": prod_dict["metrics"],
                "checks": checks,
            }

        scenario_entries.append(
            {
                "index": index,
                "scenario_id": raw["scenario_id"],
                "variant": variant,
                "gold": reference_gold,
                "gold_match": gold_ok,
                "sets_match": sets_ok,
                "policies": policy_entries,
            }
        )

    missing_variants = [v for v in SCENARIO_VARIANTS if variant_counts.get(v, 0) == 0]
    required_directions = {
        "accept->defer",
        "accept->reject",
        "reject->defer",
        "reject->accept",
        "defer->accept",
        "defer->reject",
    }
    missing_directions = sorted(d for d in required_directions if direction_counts.get(d, 0) == 0)
    missing_units = sorted(u for u in ("MPa", "kPa", "GPa") if unit_counts.get(u, 0) == 0)

    return {
        "schema": "materials_differential_v1",
        "seed": seed,
        "requested_count": count,
        "scenario_count": len(raws),
        "variant_counts": dict(sorted(variant_counts.items())),
        "flip_direction_counts_ab": dict(sorted(direction_counts.items())),
        "unit_transform_scenarios_by_unit": dict(sorted(unit_counts.items())),
        "policies": list(ref.POLICIES),
        "gold_stage_matches": gold_matches,
        "gold_sets_matches": sets_matches,
        "policy_comparisons": policy_comparisons,
        "policy_full_matches": full_matches,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "coverage": {
            "missing_variants": missing_variants,
            "missing_flip_directions": missing_directions,
            "missing_units": missing_units,
        },
        "all_consistent": (
            len(mismatches) == 0
            and not missing_variants
            and not missing_directions
            and not missing_units
            and gold_matches == count
            and sets_matches == count
            and full_matches == policy_comparisons
        ),
        "scenarios": scenario_entries,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Materials P2.1 500-scenario differential runner")
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args(argv)
    report = run_differential(seed=args.seed, count=args.count)
    summary = {
        k: report[k]
        for k in (
            "schema",
            "seed",
            "requested_count",
            "scenario_count",
            "variant_counts",
            "flip_direction_counts_ab",
            "unit_transform_scenarios_by_unit",
            "policies",
            "gold_stage_matches",
            "gold_sets_matches",
            "policy_comparisons",
            "policy_full_matches",
            "mismatch_count",
            "coverage",
            "all_consistent",
        )
    }
    text = json.dumps(report, indent=2, sort_keys=False, ensure_ascii=False)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if report["all_consistent"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
