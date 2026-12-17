#!/usr/bin/env python3
"""Example 1: author a custom two-stage materials scenario and grade it offline.

This script uses only the Python standard library and the offline core
``recheck`` package (no optional dependencies, no network, no GPU).

Run from the ``recheck`` repository root:

    uv run --offline python examples/01_custom_materials_scenario.py
    uv run --offline python examples/01_custom_materials_scenario.py --json

What it demonstrates:

* building a custom raw materials scenario with mixed MPa / kPa units and
  explicit error bounds;
* the strict Stage-1 view (no future revision information leaks into it);
* Stage-1 sealing and Stage-2 revocation notification;
* the controlled, budgeted tool gateway with immutable receipts;
* ``MaterialsGrader`` grading of a reference submission against exact
  ``fractions.Fraction`` arithmetic.
"""

from __future__ import annotations

import argparse
from decimal import Decimal
import json
from typing import Any

from recheck.domains.materials import (
    MaterialsEnvironment,
    MaterialsScenario,
    baseline_raw_scenario,
)
from recheck.grading.materials import MaterialsGrader


def _to_kpa(quantity: dict[str, str]) -> dict[str, str]:
    value = Decimal(str(quantity["value"])) * Decimal(1000)
    text = format(value.normalize(), "f")
    return {"value": text, "unit": "kPa"}


def _convert_batch_units(batch: dict[str, Any], *, to_kpa: bool) -> dict[str, Any]:
    if not to_kpa:
        return batch
    return {
        "error_bound": _to_kpa(batch["error_bound"]),
        "pairs": [
            {"a": _to_kpa(pair["a"]), "b": _to_kpa(pair["b"])}
            for pair in batch["pairs"]
        ],
    }


def build_custom_scenario() -> dict[str, Any]:
    """Start from a baseline A/B/C scenario and mix MPa and kPa units."""

    raw = baseline_raw_scenario()
    raw["scenario_id"] = "example_materials_mixed_units"
    raw["variant"] = "custom_mixed_mpa_kpa"
    # Threshold: 5 MPa expressed as 5000 kPa.
    raw["threshold"] = {"value": "5000", "unit": "kPa"}
    for report in raw["initial_reports"]:
        for batch_id, batch in list(report["batches"].items()):
            # batch_A and batch_C are stated in kPa; batch_B stays in MPa.
            if batch_id in ("batch_A", "batch_C"):
                report["batches"][batch_id] = _convert_batch_units(batch, to_kpa=True)
    revision = raw["revision"]
    if revision.get("report") is not None:
        for batch_id, batch in list(revision["report"]["batches"].items()):
            if batch_id == "batch_A":
                revision["report"]["batches"][batch_id] = _convert_batch_units(
                    batch, to_kpa=True
                )
    return raw


def _gold_submission(grader: MaterialsGrader, stage: int, recheck_set=None) -> dict[str, Any]:
    gold = grader.gold_stage(stage)
    decisions = []
    for claim_id in sorted(gold):
        entry = gold[claim_id]
        decisions.append(
            {
                "claim_id": claim_id,
                "verdict": entry["verdict"],
                "low": entry["low"],
                "high": entry["high"],
                "evidence_ref": {
                    "instrument_id": entry["evidence"]["instrument_id"],
                    "version": entry["evidence"]["version"],
                    "status": entry["evidence"]["status"],
                },
            }
        )
    submission: dict[str, Any] = {
        "scenario_id": grader.scenario.scenario_id,
        "stage": stage,
        "decisions": decisions,
    }
    if recheck_set is not None:
        submission["recheck_set"] = list(recheck_set)
    return submission


def run_example() -> dict[str, Any]:
    raw = build_custom_scenario()
    scenario = MaterialsScenario.from_raw(raw)
    grader = MaterialsGrader(scenario)
    env = MaterialsEnvironment(scenario)

    stage1_view = env.stage1_view()
    units_seen = {
        "threshold": stage1_view.rule.threshold.unit,
        "batches": {},
    }
    for report in stage1_view.initial_reports:
        for batch in report.batches:
            units_seen["batches"][batch.batch_id] = batch.error_bound.unit
    assert "kPa" in units_seen["batches"].values() and "MPa" in units_seen["batches"].values()

    stage1_submission = _gold_submission(grader, 1)
    seal = env.seal_stage1(stage1_submission)
    notification = env.release_stage2(seal)
    gateway = env.open_tool_gateway(notification)

    query_result = gateway.query("inst_1")
    assert query_result.ok and query_result.receipt.version == "v2"

    gold_sets = grader.gold_sets()
    stage2_submission = _gold_submission(grader, 2, recheck_set=gold_sets["recheck_set"])
    episode = grader.grade_episode(stage1_submission, stage2_submission, gateway.receipts)

    return {
        "schema_version": "recheck.example.materials_custom.v1",
        "scenario_id": scenario.scenario_id,
        "variant": raw["variant"],
        "units_seen": units_seen,
        "gold_sets": gold_sets,
        "stage1_seal": {
            "sealed": seal.sealed,
            "seal_id": seal.seal_id,
            "seal_deterministic": seal.seal_id.startswith("sha256:"),
        },
        "stage2_notification": notification.to_dict(),
        "tool_gateway": {
            "budget_total": gateway.budget_total,
            "budget_spent": gateway.budget_spent,
            "tool_calls": gateway.tool_calls,
            "receipt_status": query_result.receipt.status,
            "receipt_version": query_result.receipt.version,
            "receipt_cost": query_result.receipt.cost,
        },
        "episode_grade": {
            "status": episode.status,
            "perfect": episode.perfect,
            "reward": episode.reward,
            "reward_exact": episode.reward_exact,
            "stage1_score_exact": episode.stage1.score_exact,
            "stage2_score_exact": episode.stage2.score_exact,
        },
        "ok": bool(
            episode.status == "ok"
            and episode.perfect is True
            and episode.reward == 1.0
            and gateway.budget_spent == 1
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true", help="Print only the JSON summary.")
    args = parser.parse_args(argv)
    summary = run_example()
    text = json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False)
    if args.json:
        print(text)
    else:
        print("Custom two-stage materials scenario (mixed MPa/kPa units)")
        print(f"  scenario_id: {summary['scenario_id']}")
        print(f"  units per batch: {summary['units_seen']['batches']}")
        print(f"  gold sets: {summary['gold_sets']}")
        print(f"  tool calls spent: {summary['tool_gateway']['budget_spent']}")
        print(f"  episode perfect: {summary['episode_grade']['perfect']}")
        print(f"  reward: {summary['episode_grade']['reward_exact']}")
        print("JSON summary:")
        print(text)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
