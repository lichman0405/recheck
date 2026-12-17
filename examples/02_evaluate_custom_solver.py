#!/usr/bin/env python3
"""Example 2: evaluate custom solver policies on a slice of the frozen pool.

Uses only the Python standard library and the offline core ``recheck``
package (no optional dependencies, no network, no GPU).

Run from the ``recheck`` repository root:

    uv run --offline python examples/02_evaluate_custom_solver.py
    uv run --offline python examples/02_evaluate_custom_solver.py --json

The script plugs two tiny solver policies into 8 scenarios from the frozen
dual-domain suite (4 materials + 4 software):

* ``perfect_reference`` — the strictly public-interface reference solver
  (``golden_control``). It satisfies every claim at both stages.
* ``naive_partial_credit`` — a naive solver that answers Stage 1 correctly but
  simply copies its Stage-1 decisions into Stage 2 (``copy_stage1``). It earns
  partial credit on unaffected claims without ever being perfect.

It computes all P5.1 metrics via ``compute_metrics`` and prints the true
``strict_pass_rate`` (``outcome.perfect`` episodes / valid episodes) next to
``mean_reward`` (mean capped partial credit) to make the distinction explicit.
It also re-runs both solvers and verifies deterministic offline re-evaluation
consistency.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
from typing import Any, Callable

from recheck.eval import compute_metrics, get_frozen_scenarios, run_policy
from recheck.eval.metrics import EpisodeOutcome
from recheck.protocol.canonical import canonical_hash

SCENARIO_SLICE = (
    "materials_base_0000",
    "materials_base_0001",
    "materials_base_0003",
    "materials_var_0002",
    "software_base_0000",
    "software_base_0001",
    "software_base_0002",
    "software_var_0002",
)


def perfect_reference_solver(scenario) -> EpisodeOutcome:
    """Reference solver using only the public task interface."""

    return run_policy(scenario, "golden_control")


def naive_partial_credit_solver(scenario) -> EpisodeOutcome:
    """Naive solver: correct Stage 1, copy decisions unchanged to Stage 2."""

    return run_policy(scenario, "copy_stage1")


def _strict_pass_stats(outcomes: list[EpisodeOutcome]) -> dict[str, Any]:
    valid = [
        outcome
        for outcome in outcomes
        if outcome.status == "ok" and not outcome.excluded_from_model_error
    ]
    perfect = sum(1 for outcome in valid if outcome.perfect)
    return {
        "valid_episodes": len(valid),
        "perfect_episodes": perfect,
        "strict_pass_rate": (perfect / len(valid)) if valid else None,
    }


def _outcome_signature(outcome: EpisodeOutcome) -> dict[str, Any]:
    return {
        "scenario_id": outcome.scenario_id,
        "domain": outcome.domain,
        "status": outcome.status,
        "excluded_from_model_error": outcome.excluded_from_model_error,
        "perfect": outcome.perfect,
        "stage1_score_exact": outcome.stage1_score_exact,
        "stage2_score_exact": outcome.stage2_score_exact,
        "stage1_claims": [
            [c.claim_id, c.submitted_verdict, c.score, c.verdict_correct, c.evidence_correct]
            for c in outcome.stage1_claims
        ],
        "stage2_claims": [
            [c.claim_id, c.submitted_verdict, c.score, c.verdict_correct, c.evidence_correct]
            for c in outcome.stage2_claims
        ],
    }


def _evaluate_solver(
    scenarios: list,
    solver: Callable[[Any], EpisodeOutcome],
) -> tuple[dict[str, Any], str]:
    outcomes = [solver(scenario) for scenario in scenarios]
    # Deterministic offline re-evaluation: run the same solver again and check
    # that every serialized episode outcome is identical.
    outcomes_second = [solver(scenario) for scenario in scenarios]
    signatures = [_outcome_signature(o) for o in outcomes]
    signatures_second = [_outcome_signature(o) for o in outcomes_second]
    regrade_consistent = signatures == signatures_second
    metrics = compute_metrics(outcomes)
    overall = {
        "episode_count": metrics["episode_count"]["value"],
        "mean_reward": metrics["episode_reward"]["value"],
        "false_accept_rate": metrics["false_accept_rate"]["value"],
        "unnecessary_change_rate": metrics["unnecessary_change_rate"]["value"],
        "recheck_precision": metrics["recheck_precision"]["value"],
        "recheck_recall": metrics["recheck_recall"]["value"],
        "decidable_coverage": metrics["decidable_coverage"]["value"],
        "exception_rate": metrics["exception_rate"]["value"],
    }
    overall.update(_strict_pass_stats(outcomes))
    by_domain: dict[str, Any] = {}
    for domain in ("materials", "software"):
        domain_outcomes = [o for o in outcomes if o.domain == domain]
        domain_metrics = compute_metrics(domain_outcomes)
        stats = _strict_pass_stats(domain_outcomes)
        by_domain[domain] = {
            "episode_count": domain_metrics["episode_count"]["value"],
            "mean_reward": domain_metrics["episode_reward"]["value"],
            "strict_pass_rate": stats["strict_pass_rate"],
            "perfect_episodes": stats["perfect_episodes"],
            "nonzero_reward_episodes": sum(
                1
                for o in domain_outcomes
                if o.status == "ok"
                and not o.excluded_from_model_error
                and (
                    Fraction(o.stage1_score_exact) + Fraction(o.stage2_score_exact)
                ) > 0
            ),
        }
    return (
        {
            "overall": overall,
            "by_domain": by_domain,
            "offline_regrade_consistent": regrade_consistent,
            "outcome_signature_digest": canonical_hash(signatures),
        },
        canonical_hash({"metrics": overall, "by_domain": by_domain}),
    )


def run_example() -> dict[str, Any]:
    scenarios_by_id = {s.scenario_id: s for s in get_frozen_scenarios()}
    scenarios = [scenarios_by_id[sid] for sid in SCENARIO_SLICE]
    solvers = {
        "perfect_reference": perfect_reference_solver,
        "naive_partial_credit": naive_partial_credit_solver,
    }
    results: dict[str, Any] = {}
    for name, solver in solvers.items():
        summary, digest = _evaluate_solver(scenarios, solver)
        summary["metrics_digest"] = digest
        results[name] = summary
    ok = bool(
        all(item["offline_regrade_consistent"] for item in results.values())
        and results["perfect_reference"]["overall"]["strict_pass_rate"] == 1.0
        and results["naive_partial_credit"]["overall"]["strict_pass_rate"] == 0.0
        and results["naive_partial_credit"]["overall"]["mean_reward"] > 0.0
    )
    return {
        "schema_version": "recheck.example.custom_solver_eval.v1",
        "scenario_ids": list(SCENARIO_SLICE),
        "scenario_count": len(scenarios),
        "solvers": results,
        "metric_distinction": (
            "strict_pass_rate counts outcome.perfect episodes / valid non-excluded "
            "episodes; mean_reward is the mean capped partial-credit reward. They "
            "answer different questions and are never aliases."
        ),
        "ok": ok,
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
        print("Custom solver evaluation on the frozen dual-domain pool slice")
        for name, block in summary["solvers"].items():
            overall = block["overall"]
            print(
                f"  {name}: mean_reward={overall['mean_reward']:.6f} "
                f"strict_pass_rate={overall['strict_pass_rate']} "
                f"(perfect {overall['perfect_episodes']}/{overall['valid_episodes']})"
            )
        print("JSON summary:")
        print(text)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
