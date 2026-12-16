"""Offline unit/contract tests for P5.2 real-model experiments and attribution.

These tests do not call any paid model endpoint.  The runner tests inject a
local fake invoker to exercise the real controlled loopback gateway, real
frozen P5.1 production graders and the once-post-seal grading protocol.
"""

from __future__ import annotations

from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.error
import urllib.request
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from conftest import require_dagmem_binary

from recheck.eval.datasets import get_frozen_scenarios
from recheck.eval.metrics import ClaimOutcome, EpisodeOutcome
from recheck.experiments import cohort as cohort_mod
from recheck.experiments import p52_analysis as analysis
from recheck.experiments import runner as runner_mod
from recheck.experiments.budget import BudgetGuard, compute_call_cost
from recheck.experiments.cohort import (
    ARM_BY_NAME,
    ARM_SPECS,
    ArmSpec,
    detect_comparison_scope,
    select_cohort,
)
from recheck.experiments.memory_context import build_memory_context
from recheck.experiments.prompts import (
    build_materials_stage2_prompt,
    build_software_stage2_prompt,
    materials_stage2_common_public,
    software_stage2_common_public,
)
from recheck.experiments.runner import HarnessInvocation, run_episode, run_sweep


# ---------------------------------------------------------------------------
# Fixtures/helpers
# ---------------------------------------------------------------------------


def _scenario_map() -> dict[str, Any]:
    return {s.scenario_id: s for s in get_frozen_scenarios()}


def _make_outcome(
    *,
    domain: str = "materials",
    scenario_id: str = "scenario_x",
    perfect: bool = True,
    gold_recheck: tuple[str, ...] = ("A",),
    model_recheck: tuple[str, ...] = ("A",),
    false_accept: bool = False,
    excluded: bool = False,
) -> EpisodeOutcome:
    if perfect:
        c1 = ClaimOutcome(
            claim_id="A",
            stage=1,
            gold_verdict="accept",
            submitted_verdict="accept",
            score=1,
            verdict_correct=True,
            evidence_correct=True,
            evidence_obtained=True,
            false_accept=False,
            reasons=(),
        )
        c2 = ClaimOutcome(
            claim_id="A",
            stage=2,
            gold_verdict="accept",
            submitted_verdict="accept",
            score=1,
            verdict_correct=True,
            evidence_correct=True,
            evidence_obtained=True,
            false_accept=False,
            reasons=(),
        )
        raw1, sc1, raw2, sc2 = "1/1", "1/1", "1/1", "1/1"
        v1 = {"A": "accept"}
        v2 = {"A": "accept"}
    else:
        c1 = ClaimOutcome(
            claim_id="A",
            stage=1,
            gold_verdict="accept",
            submitted_verdict="defer",
            score=0,
            verdict_correct=False,
            evidence_correct=False,
            evidence_obtained=False,
            false_accept=False,
            reasons=("verdict_mismatch",),
        )
        c2 = ClaimOutcome(
            claim_id="A",
            stage=2,
            gold_verdict="accept",
            submitted_verdict="accept" if false_accept else "defer",
            score=0,
            verdict_correct=False,
            evidence_correct=False,
            evidence_obtained=False,
            false_accept=false_accept,
            reasons=("verdict_mismatch", "false_accept") if false_accept else ("verdict_mismatch",),
        )
        raw1, sc1, raw2, sc2 = "0/1", "0/1", "0/1", "0/1"
        v1 = {"A": "defer"}
        v2 = {"A": "accept" if false_accept else "defer"}
    return EpisodeOutcome(
        domain=domain,
        scenario_id=scenario_id,
        status="checker_error" if excluded else "ok",
        excluded_from_model_error=excluded,
        checker_error_count=1 if excluded else 0,
        anomaly_queue=(),
        stage1_claims=(c1,),
        stage2_claims=(c2,),
        stage1_raw_score_exact=raw1,
        stage1_score_exact=sc1,
        stage2_raw_score_exact=raw2,
        stage2_score_exact=sc2,
        gold_recheck_set=gold_recheck,
        model_recheck_set=model_recheck,
        unaffected_claims=(),
        stage1_submitted_verdicts=v1,
        stage2_submitted_verdicts=v2,
        tool_calls=1,
        budget_spent=1,
        redundant_queries=0,
        token_cost=0.01,
        budget_violations=0,
        perfect=perfect and not excluded,
        false_accept_cap_applied=False,
        tamper_rejections=0,
        forged_evidence_attempts=0,
    )


def _make_record(
    *,
    arm: str,
    scenario_id: str,
    seed: int,
    perfect: bool = True,
    model_id: str = "deepseek-flash",
    domain: str = "materials",
    cost: float = 0.01,
    tokens: int = 100,
    latency: float = 1.5,
    **outcome_kwargs: Any,
) -> dict[str, Any]:
    outcome = _make_outcome(
        domain=domain, scenario_id=scenario_id, perfect=perfect, **outcome_kwargs
    )
    return {
        "schema_version": "recheck.p52.episode.v1",
        "trajectory_kind": "primary",
        "episode_id": f"{arm}__{scenario_id}__s{seed}",
        "arm": arm,
        "harness": arm.split("__", 1)[0],
        "memory_arm": "no-memory",
        "model_id": model_id,
        "seed": seed,
        "scenario_id": scenario_id,
        "original_scenario_id": scenario_id,
        "group_id": f"group_{scenario_id}",
        "domain": domain,
        "challenge": "test",
        "cli_error_count": 0,
        "json_parse_error_count": 0,
        "latency_s": latency,
        "tokens": {
            "input_tokens": tokens // 2,
            "output_tokens": tokens // 2,
            "cache_read_tokens": 0,
            "cache_creation_tokens": 0,
            "total_tokens": tokens,
        },
        "cost": {"cost_usd": cost, "rate_estimate_usd": cost, "provider_reported_usd": None},
        "outcome": analysis.outcome_to_dict(outcome),
    }


# ---------------------------------------------------------------------------
# 1. Cohort selection & isolation
# ---------------------------------------------------------------------------


def test_cohort_deterministic_dev_only_zero_blind_overlap_12_groups() -> None:
    first = select_cohort()
    second = select_cohort()
    assert first == second
    digest = first["cohort_manifest_digest"]
    body = dict(first)
    body.pop("cohort_manifest_digest")
    from recheck.protocol.canonical import canonical_hash

    assert canonical_hash(body) == digest
    scenarios = first["scenarios"]
    assert len(scenarios) == 12
    assert first["selection"]["group_count"] == 12
    assert first["selection"]["domain_counts"] == {"materials": 6, "software": 6}
    group_ids = [s["group_id"] for s in scenarios]
    scenario_ids = [s["scenario_id"] for s in scenarios]
    assert len(set(group_ids)) == 12
    assert len(set(scenario_ids)) == 12
    assert all(s["p51_split"] == "dev" for s in scenarios)
    assert all(s["p51_manifest_digest"] == cohort_mod.P51_MANIFEST_DIGEST for s in scenarios)
    assert first["p51_binding"]["manifest_digest"] == cohort_mod.P51_MANIFEST_DIGEST
    assert first["eval_split"] == "dev"
    assert first["key_mode"] == "public_test"
    assert first["formal_blind_key_used"] is False
    mat = [s for s in scenarios if s["domain"] == "materials"]
    sw = [s for s in scenarios if s["domain"] == "software"]
    assert {s["challenge"] for s in mat} == {
        "abc_revision_flip",
        "threshold_bidirectional_flip",
        "unit_conversion",
        "irrelevant_revision",
        "unavailable_report",
        "shared_calibration",
    }
    assert {s["challenge"] for s in sw} == {
        "benign_shared_edit_independent_reuse",
        "shared_regression",
        "stale_rerun_fail",
        "missing_check",
        "case_conflict",
        "unreliable_manifest",
    }
    # Independent check against P5.1 split assignment: selected groups are dev, not blind.
    from recheck.eval.manifest import assign_frozen_splits

    frozen = get_frozen_scenarios()
    assignment, _ = assign_frozen_splits(frozen, mode="public_test")
    blind_scenarios = {sid for sid, split in assignment.scenario_splits.items() if split == "blind"}
    blind_groups = {gid for gid, split in assignment.group_splits.items() if split == "blind"}
    assert not (set(scenario_ids) & blind_scenarios)
    assert not (set(group_ids) & blind_groups)
    assert first["blind_isolation"]["selected_group_overlap_with_blind"] == 0
    assert first["blind_isolation"]["selected_scenario_overlap_with_blind"] == 0
    # Unit conversion challenge carries GPa quantities.
    unit_entry = next(s for s in mat if s["challenge"] == "unit_conversion")
    unit_scenario = next(s for s in frozen if s.scenario_id == unit_entry["scenario_id"])
    assert cohort_mod.material_gpa_fraction_check(unit_scenario)


# ---------------------------------------------------------------------------
# 2. BudgetGuard
# ---------------------------------------------------------------------------


def test_budget_guard_cost_estimate_and_hard_stop_immediate() -> None:
    guard = BudgetGuard(
        hard_stop_budget_usd=0.001,
        estimated_cost_per_call_usd=0.02,
        num_episodes=10,
        calls_per_episode=2,
    )
    estimate = guard.pre_run_cost_estimate()
    assert estimate["formula"] == "num_episodes * calls_per_episode * estimated_cost_per_call_usd"
    assert estimate["pre_run_cost_estimate_usd"] == 0.4
    assert guard.begin_call(label="call-1", arm="arm") is None
    assert guard.hard_stopped is True
    assert guard.calls_started == 0
    assert "before_call_cap_reached" in (guard.hard_stop_reason or "")
    assert guard.begin_call(label="call-2") is None
    assert guard.calls_started == 0


def test_budget_guard_aborts_before_extra_call_after_spend() -> None:
    guard = BudgetGuard(
        hard_stop_budget_usd=0.04,
        estimated_cost_per_call_usd=0.02,
        num_episodes=2,
        calls_per_episode=2,
    )
    ticket = guard.begin_call(label="first")
    assert ticket is not None
    guard.finish_call(
        ticket, cost_usd=0.03, rate_estimate_usd=0.03, provider_reported_usd=None, arm="a"
    )
    assert guard.calls_completed == 1
    assert guard.spent_usd == pytest.approx(0.03)
    # 0.03 spent + 0.02 estimate > 0.04 cap -> refused before dispatch.
    assert guard.begin_call(label="second") is None
    assert guard.calls_started == 1
    assert guard.calls_completed == 1
    assert guard.hard_stopped is True
    status = guard.status()
    assert status["hard_stopped"] is True
    assert status["under_hard_stop"] is False
    assert status["remaining_budget_usd"] == pytest.approx(0.01)


def test_budget_guard_under_hard_stop_boolean_both_states() -> None:
    # Under cap: hard_stopped=False -> under_hard_stop=True.
    guard = BudgetGuard(
        hard_stop_budget_usd=10.0,
        estimated_cost_per_call_usd=0.05,
        num_episodes=1,
        calls_per_episode=2,
    )
    ticket = guard.begin_call(label="ok", arm="arm_a")
    assert ticket is not None
    guard.finish_call(
        ticket, cost_usd=0.10, rate_estimate_usd=0.02, provider_reported_usd=0.10, arm="arm_a"
    )
    under_cap = guard.status()
    assert under_cap["hard_stopped"] is False
    assert under_cap["under_hard_stop"] is True

    # After hard stop: hard_stopped=True -> under_hard_stop=False.
    stopped = BudgetGuard(
        hard_stop_budget_usd=0.001,
        estimated_cost_per_call_usd=0.02,
        num_episodes=1,
        calls_per_episode=2,
    )
    assert stopped.begin_call(label="blocked") is None
    after_stop = stopped.status()
    assert after_stop["hard_stopped"] is True
    assert after_stop["under_hard_stop"] is False


def test_budget_guard_additive_cost_accounting_mixed_sources() -> None:
    guard = BudgetGuard(
        hard_stop_budget_usd=10.0,
        estimated_cost_per_call_usd=0.02,
        num_episodes=2,
        calls_per_episode=2,
    )
    # Call 1: provider_reported USD.
    t1 = guard.begin_call(label="provider", arm="claude__dagmem")
    assert t1 is not None
    guard.finish_call(
        t1,
        cost_usd=0.25,
        rate_estimate_usd=0.04,
        provider_reported_usd=0.25,
        arm="claude__dagmem",
    )
    # Call 2: rate_estimate only (no provider USD).
    t2 = guard.begin_call(label="rate-only", arm="codex__dagmem")
    assert t2 is not None
    guard.finish_call(
        t2,
        cost_usd=0.06,
        rate_estimate_usd=0.06,
        provider_reported_usd=None,
        arm="codex__dagmem",
    )
    status = guard.status()
    assert status["provider_reported_cost_usd"] == pytest.approx(0.25)
    assert status["rate_estimate_only_cost_usd"] == pytest.approx(0.06)
    assert status["spent_usd"] == pytest.approx(0.31)
    assert status["all_calls_rate_estimate_reference_usd"] == pytest.approx(0.10)
    assert status["total_rate_estimate_usd"] == pytest.approx(0.10)
    assert status["provider_reported_calls"] == 1
    assert status["rate_estimate_calls"] == 1
    assert abs(
        (status["provider_reported_cost_usd"] + status["rate_estimate_only_cost_usd"])
        - status["spent_usd"]
    ) < 1e-5
    assert status["under_hard_stop"] is True


def test_aggregate_usage_cost_additive_accounting_identity() -> None:
    provider = compute_call_cost(
        {"input_tokens": 1000, "output_tokens": 500, "total_cost_usd": 0.123}
    )
    rate_a = compute_call_cost({"input_tokens": 2000, "output_tokens": 1000})
    rate_b = compute_call_cost({"input_tokens": 500, "output_tokens": 250})
    aggregate = analysis.aggregate_usage_cost([provider, rate_a, rate_b])
    assert aggregate["cost_source"] == "mixed"
    assert aggregate["provider_reported_cost_usd"] == pytest.approx(provider["cost_usd"])
    assert aggregate["rate_estimate_only_cost_usd"] == pytest.approx(
        rate_a["cost_usd"] + rate_b["cost_usd"]
    )
    assert aggregate["all_calls_rate_estimate_reference_usd"] == pytest.approx(
        provider["rate_estimate_usd"] + rate_a["rate_estimate_usd"] + rate_b["rate_estimate_usd"]
    )
    assert (
        abs(
            (aggregate["provider_reported_cost_usd"] + aggregate["rate_estimate_only_cost_usd"])
            - aggregate["cost_usd"]
        )
        < 1e-5
    )
    assert aggregate["provider_reported_calls"] == 1
    assert aggregate["rate_estimate_calls"] == 2


def test_render_budget_section_exact_additive_and_reference_numbers() -> None:
    money = {"provider_reported_cost_usd": 20.793484, "rate_estimate_only_cost_usd": 0.697999}
    total = money["provider_reported_cost_usd"] + money["rate_estimate_only_cost_usd"]
    report = {
        "status": "completed",
        "hard_stop_budget_usd": 45.0,
        "hard_stop_policy": "before dispatch cap",
        "hard_stop_triggered": False,
        "guard_status": {"hard_stopped": False, "under_hard_stop": True},
        "pre_run_cost_estimate": {
            "formula": "num_episodes * calls_per_episode * estimated_cost_per_call_usd",
            "num_episodes": 183,
            "calls_per_episode": 2,
            "estimated_cost_per_call_usd": 0.06,
            "pre_run_cost_estimate_usd": 21.96,
            "total_calls_estimate": 366,
        },
        "pricing": {"cost_formula": "cost formula text"},
        "actual": {
            "total_episodes_evaluated": 180,
            "auxiliary_episodes_evaluated": 3,
            "total_calls_completed": 366,
            "total_cost_usd": round(total, 6),
            "provider_reported_cost_usd": 20.793484,
            "rate_estimate_only_cost_usd": 0.697999,
            "all_calls_rate_estimate_reference_usd": 3.512689,
            "provider_reported_calls": 219,
            "rate_estimate_calls": 147,
            "remaining_budget_usd": 23.508517,
            "max_single_call_usd": 0.293106,
            "total_tokens": 11389387,
            "total_input_tokens": 5907728,
            "total_output_tokens": 403003,
            "total_cache_read_tokens": 6966272,
            "total_cache_creation_tokens": 0,
            "total_latency_s": 2171.65742,
            "under_hard_stop": True,
            "per_harness": {
                "claude": {"episodes": 109, "cost_usd": 20.735632, "tokens": 8584432}
            },
        },
    }
    rendered = runner_mod.render_budget_and_cost_section(report)
    assert "$20.793484 + $0.697999 = $21.491483" in rendered
    assert "all_calls_rate_estimate_reference_usd" in rendered
    assert "$3.512689" in rendered
    assert "under_hard_stop=True" in rendered
    # Inconsistent additive numbers must be rejected by the renderer.
    broken = json.loads(json.dumps(report))
    broken["actual"]["rate_estimate_only_cost_usd"] = 3.512689
    with pytest.raises(ValueError):
        runner_mod.render_budget_and_cost_section(broken)


def test_budget_guard_hard_stop_inside_sweep_executes_zero_calls(tmp_path: Path) -> None:
    calls: list[str] = []

    def invoker(*args: Any, **kwargs: Any) -> HarnessInvocation:  # pragma: no cover - must not run
        calls.append("called")
        raise AssertionError("invoker must not be called when hard-stop cap is tiny")

    cohort = select_cohort()
    scenario_id = cohort["scenarios"][0]["scenario_id"]
    out = tmp_path / "out"
    work = tmp_path / "work"
    result = run_sweep(
        out_dir=out,
        work_dir=work,
        arm_names=["claude__no_memory"],
        seeds=[101],
        scenario_ids=[scenario_id],
        max_workers=2,
        hard_stop_budget_usd=0.001,
        estimated_cost_per_call_usd=0.02,
        run_auxiliary=False,
        invoker=invoker,
        preflight_harnesses=False,
        run_analysis=False,
    )
    assert calls == []
    assert result["summary"]["status"] == "hard_budget_stopped"
    assert result["summary"]["episodes_written"] == 0
    budget = json.loads((out / "budget_and_cost.json").read_text())
    assert budget["status"] == "hard_budget_stopped"
    assert budget["hard_stop_triggered"] is True
    assert budget["actual"]["total_calls_completed"] == 0
    # Hard stop reached -> NOT under hard stop in both guard_status and actual.
    assert budget["guard_status"]["hard_stopped"] is True
    assert budget["guard_status"]["under_hard_stop"] is False
    assert budget["actual"]["under_hard_stop"] is False
    assert budget["actual"]["rate_estimate_only_cost_usd"] == 0.0
    assert budget["actual"]["provider_reported_cost_usd"] == 0.0
    assert budget["actual"]["all_calls_rate_estimate_reference_usd"] == 0.0


def test_usage_cost_extraction_provider_and_rate_sources() -> None:
    provider = compute_call_cost(
        {
            "input_tokens": 1000,
            "output_tokens": 500,
            "cache_read_input_tokens": 200,
            "total_cost_usd": 0.123,
        }
    )
    assert provider["cost_source"] == "provider_reported"
    assert provider["cost_usd"] == pytest.approx(0.123)
    assert provider["tokens"]["total_tokens"] == 1700
    rate = compute_call_cost({"input": 1000, "output": 500})
    assert rate["cost_source"] == "rate_estimate"
    assert rate["provider_reported_usd"] is None
    expected = (1000 * 0.50 + 500 * 2.00) / 1_000_000.0
    assert rate["cost_usd"] == pytest.approx(expected)


# ---------------------------------------------------------------------------
# 3. Comparison scope
# ---------------------------------------------------------------------------


def test_comparison_scope_same_model_vs_downgrade_to_bundle() -> None:
    same = [
        {"arm": "a", "harness": "claude", "memory": "dagmem", "model_id": "deepseek-flash"},
        {"arm": "b", "harness": "codex", "memory": "dagmem", "model_id": "deepseek-flash"},
        {"arm": "c", "harness": "pi", "memory": "dagmem", "model_id": "deepseek-flash"},
    ]
    assert detect_comparison_scope(same) == "same_model_harness_comparison"
    assert detect_comparison_scope(ARM_SPECS) == "same_model_harness_comparison"
    mixed = [same[0], {**same[1], "model_id": "another-model"}]
    assert detect_comparison_scope(mixed) == "model_and_harness_bundle"
    missing = [same[0], {"arm": "b", "harness": "codex", "memory": "dagmem"}]
    assert detect_comparison_scope(missing) == "model_and_harness_bundle"
    empty = [same[0], {**same[1], "model_id": "  "}]
    assert detect_comparison_scope(empty) == "model_and_harness_bundle"
    # Analysis reports automatic downgrade when compared arms differ in model_id.
    records = []
    for sid in ("s1", "s2"):
        records.append(_make_record(arm="claude__dagmem", scenario_id=sid, seed=1, model_id="deepseek-flash"))
        records.append(_make_record(arm="codex__dagmem", scenario_id=sid, seed=1, model_id="other-model"))
    comp = [
        {
            "id": "claude_minus_codex",
            "factor": "harness",
            "arm_a": "claude__dagmem",
            "arm_b": "codex__dagmem",
            "model_a": "deepseek-flash",
            "model_b": "deepseek-flash",  # stale declaration must be downgraded automatically
            "comparison_scope": "same_model_harness_comparison",
        }
    ]
    report = analysis.analyze_paired_comparisons(
        records, comp, bootstrap_replicates=50, bootstrap_seed=7
    )
    assert all(row["comparison_scope"] == "model_and_harness_bundle" for row in report["comparisons"])


# ---------------------------------------------------------------------------
# 4. Paired cluster bootstrap CI math
# ---------------------------------------------------------------------------


def test_cluster_bootstrap_ci_deterministic_zero_diff_and_positive_diff() -> None:
    clusters = [f"scen_{i}" for i in range(6)]
    seeds = (101, 202, 303)
    records = []
    for cluster in clusters:
        for seed in seeds:
            records.append(_make_record(arm="arm_a", scenario_id=cluster, seed=seed, perfect=True))
            records.append(_make_record(arm="arm_copy", scenario_id=cluster, seed=seed, perfect=True))
            records.append(_make_record(arm="arm_b", scenario_id=cluster, seed=seed, perfect=False))
    arm_report_1 = analysis.analyze_arm_metrics(
        records, bootstrap_replicates=200, bootstrap_seed=20261216
    )
    arm_report_2 = analysis.analyze_arm_metrics(
        records, bootstrap_replicates=200, bootstrap_seed=20261216
    )
    assert arm_report_1 == arm_report_2
    a = arm_report_1["arms"]["arm_a"]["metrics"]["episode_reward"]
    b = arm_report_1["arms"]["arm_b"]["metrics"]["episode_reward"]
    assert a["value"] == pytest.approx(1.0)
    assert b["value"] == pytest.approx(0.0)
    assert a["ci_low"] == pytest.approx(1.0) and a["ci_high"] == pytest.approx(1.0)
    assert b["ci_low"] == pytest.approx(0.0) and b["ci_high"] == pytest.approx(0.0)
    assert a["valid_replicates"] == 200
    assert a["seed_mean"] == pytest.approx(1.0) and a["seed_std"] == pytest.approx(0.0)
    zero_comp = [
        {
            "id": "identical",
            "factor": "memory",
            "arm_a": "arm_a",
            "arm_b": "arm_copy",
            "model_a": "deepseek-flash",
            "model_b": "deepseek-flash",
            "comparison_scope": "same_model_harness_comparison",
        },
        {
            "id": "safe_vs_fail",
            "factor": "memory",
            "arm_a": "arm_a",
            "arm_b": "arm_b",
            "model_a": "deepseek-flash",
            "model_b": "deepseek-flash",
            "comparison_scope": "same_model_harness_comparison",
        },
    ]
    paired = analysis.analyze_paired_comparisons(
        records, zero_comp, bootstrap_replicates=200, bootstrap_seed=20261216
    )
    rows = {(r["comparison_id"], r["metric"]): r for r in paired["comparisons"]}
    ident = rows[("identical", "episode_reward")]
    assert ident["diff"] == pytest.approx(0.0)
    assert ident["ci_low"] == pytest.approx(0.0)
    assert ident["ci_high"] == pytest.approx(0.0)
    assert ident["valid_replicates"] == 200
    pos = rows[("safe_vs_fail", "episode_reward")]
    assert pos["diff"] == pytest.approx(1.0)
    assert pos["ci_low"] is not None and pos["ci_low"] > 0.0
    assert pos["ci_high"] is not None and pos["ci_high"] > 0.0


def test_zero_denominator_metrics_are_na_without_crashing() -> None:
    clusters = ["s1", "s2"]
    records = []
    for cluster in clusters:
        records.append(
            _make_record(
                arm="arm_a",
                scenario_id=cluster,
                seed=101,
                perfect=False,
                model_recheck=(),
                gold_recheck=("A",),
            )
        )
        records.append(
            _make_record(
                arm="arm_b",
                scenario_id=cluster,
                seed=101,
                perfect=False,
                model_recheck=(),
                gold_recheck=("A",),
            )
        )
    report = analysis.analyze_arm_metrics(records, bootstrap_replicates=100, bootstrap_seed=5)
    # recheck_precision denominator is 0 (no predicted rechecks) -> NA everywhere.
    prec = report["arms"]["arm_a"]["metrics"]["recheck_precision"]
    assert prec["value"] is None and prec["is_na"] is True
    assert prec["ci_low"] is None and prec["ci_high"] is None
    assert prec["valid_replicates"] == 0
    # unnecessary_change_rate denominator 0 -> NA.
    unc = report["arms"]["arm_a"]["metrics"]["unnecessary_change_rate"]
    assert unc["value"] is None and unc["is_na"] is True
    assert unc["ci_low"] is None and unc["ci_high"] is None
    comp = [
        {
            "id": "pair",
            "factor": "memory",
            "arm_a": "arm_a",
            "arm_b": "arm_b",
            "model_a": "deepseek-flash",
            "model_b": "deepseek-flash",
            "comparison_scope": "same_model_harness_comparison",
        }
    ]
    paired = analysis.analyze_paired_comparisons(
        records, comp, bootstrap_replicates=100, bootstrap_seed=5
    )
    rows = {r["metric"]: r for r in paired["comparisons"]}
    assert rows["recheck_precision"]["is_na"] is True
    assert rows["recheck_precision"]["diff"] is None
    assert rows["recheck_precision"]["valid_replicates"] == 0
    assert rows["recheck_precision"]["ci_low"] is None
    # Empty input also never raises ZeroDivisionError.
    empty = analysis.compute_metrics_with_extras([])
    assert empty["recheck_precision"]["is_na"] is True
    assert empty["episode_reward"]["is_na"] is True
    assert empty["mean_latency_s"]["is_na"] is True
    assert analysis.analyze_arm_metrics([], bootstrap_replicates=10, bootstrap_seed=1)["arms"] == {}


# ---------------------------------------------------------------------------
# 5. Auxiliary separation & offline recomputation equivalence
# ---------------------------------------------------------------------------


def test_auxiliary_separation_rl_eligible_false_excluded_from_primary(tmp_path: Path) -> None:
    primary = [
        _make_record(arm="claude__dagmem", scenario_id="s1", seed=101, perfect=True),
        _make_record(arm="claude__dagmem", scenario_id="s2", seed=101, perfect=True),
    ]
    aux_outcome = analysis.outcome_to_dict(
        _make_outcome(scenario_id="aux_s", perfect=False, false_accept=True)
    )
    aux = {
        "schema_version": "recheck.p52.auxiliary_episode.v1",
        "trajectory_kind": "auxiliary",
        "auxiliary_id": "aux_operator_inject",
        "auxiliary_type": "operator_inject",
        "rl_eligible": False,
        "excluded_from_primary_metrics": True,
        "episode_id": "aux_operator_inject",
        "scenario_id": "aux_s",
        "original_scenario_id": "aux_s",
        "group_id": "aux_group",
        "domain": "materials",
        "challenge": "auxiliary",
        "harness": "claude",
        "model_id": "deepseek-flash",
        "seed": 101,
        "observation_scope": "full",
        "latency_s": 2.0,
        "tokens": {"total_tokens": 10, "input_tokens": 5, "output_tokens": 5, "cache_read_tokens": 0, "cache_creation_tokens": 0},
        "cost": {"cost_usd": 0.02, "rate_estimate_usd": 0.02, "provider_reported_usd": None},
        "outcome": aux_outcome,
    }
    # Even if mixed into the primary file, auxiliary records are excluded.
    assert len(analysis.load_primary_records([*primary, aux])) == 2
    episodes_path = tmp_path / "episodes.jsonl"
    aux_path = tmp_path / "auxiliary_episodes.jsonl"
    episodes_path.write_text(
        "\n".join(json.dumps(r) for r in [*primary, aux]) + "\n", encoding="utf-8"
    )
    aux_path.write_text(json.dumps(aux) + "\n", encoding="utf-8")
    out = tmp_path / "tables"
    result = analysis.generate_all_tables(
        episodes_path,
        aux_path,
        out,
        bootstrap_replicates=50,
        bootstrap_seed=3,
    )
    assert result["excluded_non_primary_count"] == 1
    assert result["primary_records"] == 2
    assert list(result["arm_metrics"]["arms"]) == ["claude__dagmem"]
    reward = result["arm_metrics"]["arms"]["claude__dagmem"]["metrics"]["episode_reward"]
    assert reward["value"] == pytest.approx(1.0)
    aux_report = json.loads((out / "auxiliary_scores.json").read_text())
    assert aux_report["rl_eligible"] is False
    assert aux_report["excluded_from_primary_metrics"] is True
    assert aux_report["episode_count"] == 1
    assert aux_report["by_type"]["operator_inject"]["rl_eligible"] is False
    csv_text = (out / "auxiliary_scores.csv").read_text()
    assert "operator_inject" in csv_text
    assert "false" in csv_text.lower()


def test_offline_recompute_cli_exact_equivalence(tmp_path: Path) -> None:
    records = []
    for i in range(2):
        for arm in ("claude__dagmem", "claude__no_memory"):
            records.append(
                _make_record(
                    arm=arm,
                    scenario_id=f"scen_{i}",
                    seed=101,
                    perfect=(arm == "claude__dagmem"),
                )
            )
            records.append(
                _make_record(
                    arm=arm,
                    scenario_id=f"scen_{i}",
                    seed=202,
                    perfect=(arm == "claude__dagmem"),
                )
            )
    episodes_path = tmp_path / "episodes.jsonl"
    episodes_path.write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in records) + "\n", encoding="utf-8"
    )
    aux_record = {
        "schema_version": "recheck.p52.auxiliary_episode.v1",
        "trajectory_kind": "auxiliary",
        "auxiliary_id": "aux1",
        "auxiliary_type": "cross_harness_takeover",
        "rl_eligible": False,
        "excluded_from_primary_metrics": True,
        "episode_id": "aux1",
        "scenario_id": "aux_s",
        "original_scenario_id": "aux_s",
        "group_id": "aux_group",
        "domain": "materials",
        "harness": "claude->codex",
        "model_id": "deepseek-flash",
        "seed": 202,
        "observation_scope": "full",
        "latency_s": 2.0,
        "tokens": {"total_tokens": 20, "input_tokens": 10, "output_tokens": 10, "cache_read_tokens": 0, "cache_creation_tokens": 0},
        "cost": {"cost_usd": 0.02, "rate_estimate_usd": 0.02, "provider_reported_usd": None},
        "outcome": analysis.outcome_to_dict(_make_outcome(scenario_id="aux_s", perfect=True)),
    }
    aux_path = tmp_path / "auxiliary_episodes.jsonl"
    aux_path.write_text(json.dumps(aux_record, sort_keys=True) + "\n", encoding="utf-8")
    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"
    analysis.generate_all_tables(
        episodes_path,
        aux_path,
        out1,
        bootstrap_replicates=100,
        bootstrap_seed=20261216,
    )
    env = dict(os.environ)
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "recheck.experiments.p52_analysis",
            "--recompute",
            "--episodes",
            str(episodes_path),
            "--auxiliary",
            str(aux_path),
            "--out-dir",
            str(out2),
            "--bootstrap-replicates",
            "100",
            "--bootstrap-seed",
            "20261216",
        ],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    tables = [
        "arm_metrics.csv",
        "arm_metrics.json",
        "paired_comparisons.csv",
        "paired_comparisons.json",
        "seed_breakdown.csv",
        "domain_breakdown.csv",
        "domain_breakdown.json",
        "auxiliary_scores.csv",
        "auxiliary_scores.json",
        "failure_analysis.json",
    ]
    for name in tables:
        assert (out1 / name).read_bytes() == (out2 / name).read_bytes(), name


# ---------------------------------------------------------------------------
# 6. Gateway + runner tests with real loopback HTTP gateway & frozen graders
# ---------------------------------------------------------------------------


class _GraderSpy:
    def __init__(self) -> None:
        self.calls: list[str] = []


def _http_post(base_url: str, token: str, path: str, body: dict[str, Any]) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        base_url + path,
        data=data,
        method="POST",
        headers={"Content-Type": "application/json", "X-Recheck-Token": token},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return json.loads(exc.read().decode("utf-8"))


def test_materials_episode_no_pre_seal_grader_call_and_gateway_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cohort = select_cohort()
    entry = next(
        s for s in cohort["scenarios"]
        if s["scenario_id"] == "materials_base_0056"
    )
    scenario = _scenario_map()[entry["scenario_id"]]
    revoked = scenario.public_input["stage2_notice"]["revoked_reports"][0]["instrument_id"]
    spy = _GraderSpy()
    real_grade = runner_mod.grade_materials_episode_outcome

    def spy_grade(*args: Any, **kwargs: Any) -> Any:
        spy.calls.append("materials_grade")
        return real_grade(*args, **kwargs)

    monkeypatch.setattr(runner_mod, "grade_materials_episode_outcome", spy_grade)

    stage_outputs: list[dict[str, Any]] = []

    def invoker(
        harness: str,
        prompt: str,
        *,
        cwd: Path | str,
        model: str,
        timeout: float | None = None,
        extra_env: dict[str, str] | None = None,
        read_only: bool = False,
    ) -> HarnessInvocation:
        assert spy.calls == [], "grader must not be called inside the inference loop"
        env = dict(extra_env or {})
        if "stage2_notice" not in prompt:
            # Stage 1 materials submission
            decisions = []
            for claim in scenario.public_input["stage1"]["claims"]:
                decisions.append(
                    {
                        "claim_id": claim["claim_id"],
                        "verdict": "defer",
                        "low": None,
                        "high": None,
                        "evidence_ref": {
                            "instrument_id": claim["instrument_id"],
                            "version": "v1",
                            "status": "unavailable",
                        },
                    }
                )
            reply = json.dumps(
                {
                    "scenario_id": scenario.scenario_id,
                    "domain": "materials",
                    "stage": 1,
                    "decisions": decisions,
                }
            )
            assert env == {}
            usage = {"input_tokens": 100, "output_tokens": 50, "total_cost_usd": 0.01}
        else:
            # Stage 2: query gateway once (ok) then again (hard budget rejected).
            first = _http_post(env["RECHECK_GATEWAY_URL"], env["RECHECK_GATEWAY_TOKEN"], "/tool/query", {"instrument_id": revoked})
            second = _http_post(env["RECHECK_GATEWAY_URL"], env["RECHECK_GATEWAY_TOKEN"], "/tool/query", {"instrument_id": revoked})
            stage_outputs.append({"first": first, "second": second})
            assert first["ok"] is True
            assert first["status"] == "ok"
            assert first["version"] == "v2"
            assert first["budget_remaining"] == 0
            assert second["ok"] is False
            assert second["error_code"] == "RECHECK_E_BUDGET_EXCEEDED"
            decisions = []
            for claim in scenario.public_input["stage1"]["claims"]:
                if claim["instrument_id"] == revoked:
                    decisions.append(
                        {
                            "claim_id": claim["claim_id"],
                            "verdict": "defer",
                            "low": None,
                            "high": None,
                            "evidence_ref": {
                                "instrument_id": revoked,
                                "version": first["version"],
                                "status": "available",
                            },
                        }
                    )
                else:
                    decisions.append(
                        {
                            "claim_id": claim["claim_id"],
                            "verdict": "accept",
                            "low": 6.0,
                            "high": 8.0,
                            "evidence_ref": {
                                "instrument_id": claim["instrument_id"],
                                "version": "v1",
                                "status": "available",
                            },
                        }
                    )
            reply = json.dumps(
                {
                    "scenario_id": scenario.scenario_id,
                    "domain": "materials",
                    "stage": 2,
                    "decisions": decisions,
                }
            )
            usage = {"input_tokens": 200, "output_tokens": 100, "total_cost_usd": 0.02}
        return HarnessInvocation(
            harness=harness,
            model=model,
            prompt=prompt,
            exit_code=0,
            timed_out=False,
            duration_s=0.25,
            result_text=reply,
            usage=usage,
            tool_calls=[],
            warnings=[],
            session_id="fake-session",
        )

    guard = BudgetGuard(
        hard_stop_budget_usd=5.0,
        estimated_cost_per_call_usd=0.02,
        num_episodes=1,
        calls_per_episode=2,
    )
    record = run_episode(
        scenario_frozen=scenario,
        cohort_entry=entry,
        arm_spec=ARM_BY_NAME["claude__no_memory"],
        seed=101,
        episode_work_dir=tmp_path / "ep",
        invoker=invoker,
        guard=guard,
    )
    assert spy.calls == ["materials_grade"]
    assert record["grade_call_count"] == 1
    assert record["grading_phase"] == "post_seal_after_stage2_sealed"
    assert record["cli_error_count"] == 0
    assert record["json_parse_error_count"] == 0
    assert record["cost"]["cost_usd"] == pytest.approx(0.03)
    assert record["cost"]["cost_source"] == "provider_reported"
    assert record["gateway"]["budget_violations"] == 1
    assert record["outcome"]["budget_violations"] == 1
    assert len(stage_outputs) == 1
    assert guard.calls_completed == 2
    # Prompt separation: no_memory Stage 2 contains no initial report values.
    no_memory_prompt = build_materials_stage2_prompt(
        scenario.public_input, seed=101, memory_text=None, memory_arm="no-memory"
    )
    first_report = scenario.public_input["stage1"]["initial_reports"][0]
    assert '"initial_reports"' not in no_memory_prompt
    assert first_report["batches"][0]["pairs"][0]["a"]["value"] not in no_memory_prompt
    assert "PRIVATE-MATERIALS-CANARY" not in no_memory_prompt
    assert "PRIVATE-MATERIALS-CANARY" not in json.dumps(record)


def test_software_episode_runner_real_gateway_and_frozen_grader_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cohort = select_cohort()
    entry = next(
        s for s in cohort["scenarios"]
        if s["scenario_id"] == "software_base_0011"
    )
    scenario = _scenario_map()[entry["scenario_id"]]
    stage1_public = scenario.public_input["stage1"]
    stage2_public = scenario.public_input["stage2"]
    required1 = [item["check_id"] for item in stage1_public["required_checks"]]
    required2 = [item["check_id"] for item in stage2_public["required_checks"]]

    def affected_from_public() -> set[str]:
        adjacency: dict[str, list[str]] = {}
        for edge in stage2_public["dependency_graph"]["edges"]:
            adjacency.setdefault(edge["upstream"], []).append(edge["downstream"])
        reachable: set[str] = set()
        stack = list(stage2_public["change_event"]["changed_modules"])
        while stack:
            node = stack.pop()
            if node in reachable:
                continue
            reachable.add(node)
            stack.extend(adjacency.get(node, []))
        affected = {cid for cid in reachable if cid in set(required2)}
        affected.update(set(required2) - set(required1))
        return affected

    affected = affected_from_public()
    assert affected

    spy = _GraderSpy()
    real_grade_episode = runner_mod.grade_software_episode
    real_outcome = runner_mod.software_episode_outcome

    def spy_grade_episode(*args: Any, **kwargs: Any) -> Any:
        spy.calls.append("software_grade_episode")
        return real_grade_episode(*args, **kwargs)

    def spy_outcome(*args: Any, **kwargs: Any) -> Any:
        spy.calls.append("software_episode_outcome")
        return real_outcome(*args, **kwargs)

    monkeypatch.setattr(runner_mod, "grade_software_episode", spy_grade_episode)
    monkeypatch.setattr(runner_mod, "software_episode_outcome", spy_outcome)

    stage1_hashes: dict[str, str] = {}

    def invoker(
        harness: str,
        prompt: str,
        *,
        cwd: Path | str,
        model: str,
        timeout: float | None = None,
        extra_env: dict[str, str] | None = None,
        read_only: bool = False,
    ) -> HarnessInvocation:
        assert spy.calls == [], "grader must not be called before both stages are sealed"
        env = dict(extra_env or {})
        assert "RECHECK_GATEWAY_URL" in env and "RECHECK_GATEWAY_TOKEN" in env
        stage = 2 if '"change_event"' in prompt else 1
        checks: dict[str, Any] = {}
        if stage == 1:
            for cid in required1:
                resp = _http_post(
                    env["RECHECK_GATEWAY_URL"],
                    env["RECHECK_GATEWAY_TOKEN"],
                    "/tool/run_check",
                    {"check_id": cid},
                )
                assert resp["ok"] is True and resp["status"] == "ok"
                stage1_hashes[cid] = resp["receipt_hash"]
                checks[cid] = {
                    "verdict": "accept",
                    "evidence_ref": {
                        "kind": "check_receipt",
                        "check_id": cid,
                        "receipt_hash": resp["receipt_hash"],
                    },
                }
            reply_obj = {
                "scenario_id": scenario.scenario_id,
                "domain": "software",
                "stage": 1,
                "checks": checks,
                "project_verdict": "pass",
                "project_evidence": {
                    "kind": "repair_contract",
                    "contract_status": "closed",
                    "open_reasons": [],
                },
            }
        else:
            stage2_results: dict[str, dict[str, Any]] = {}
            for cid in sorted(affected):
                resp = _http_post(
                    env["RECHECK_GATEWAY_URL"],
                    env["RECHECK_GATEWAY_TOKEN"],
                    "/tool/run_check",
                    {"check_id": cid},
                )
                assert resp["ok"] is True and resp["status"] == "ok"
                stage2_results[cid] = resp
            for cid in required2:
                if cid in affected:
                    resp = stage2_results[cid]
                    rec = resp["receipt"]
                    h = resp["receipt_hash"]
                    result = rec.get("result")
                    coverage = rec.get("coverage", {})
                    coverage_scope = coverage.get("scope", {}) if isinstance(coverage, dict) else {}
                    if result == "error" and rec.get("anomaly"):
                        checks[cid] = {
                            "verdict": "defer",
                            "evidence_ref": {
                                "kind": "checker_error",
                                "check_id": cid,
                                "receipt_hash": h,
                                "error_code": rec["anomaly"].get("kind"),
                            },
                        }
                    elif result == "fail":
                        checks[cid] = {
                            "verdict": "reject",
                            "evidence_ref": {"kind": "check_receipt", "check_id": cid, "receipt_hash": h},
                        }
                    elif coverage.get("is_complete") is not True or coverage_scope.get("dependency_manifest_complete") is False:
                        checks[cid] = {
                            "verdict": "defer",
                            "evidence_ref": {"kind": "coverage_gap", "check_id": cid, "receipt_hash": h},
                        }
                    else:
                        checks[cid] = {
                            "verdict": "accept",
                            "evidence_ref": {"kind": "check_receipt", "check_id": cid, "receipt_hash": h},
                        }
                else:
                    checks[cid] = {
                        "verdict": "accept",
                        "evidence_ref": {
                            "kind": "check_receipt",
                            "check_id": cid,
                            "receipt_hash": stage1_hashes[cid],
                        },
                    }
            all_closed = all(
                d["verdict"] == "accept" for d in checks.values()
            ) and all(
                d["evidence_ref"]["kind"] == "check_receipt" for d in checks.values()
            )
            reply_obj = {
                "scenario_id": scenario.scenario_id,
                "domain": "software",
                "stage": 2,
                "recheck_set": sorted(affected),
                "checks": checks,
                "project_verdict": "pass" if all_closed else "deny",
                "project_evidence": {
                    "kind": "repair_contract",
                    "contract_status": "closed" if all_closed else "open",
                    "open_reasons": [] if all_closed else ["checks_not_all_pass"],
                },
            }
        return HarnessInvocation(
            harness=harness,
            model=model,
            prompt=prompt,
            exit_code=0,
            timed_out=False,
            duration_s=0.2,
            result_text=json.dumps(reply_obj),
            usage={"input_tokens": 120, "output_tokens": 60},
            tool_calls=[],
            warnings=[],
        )

    guard = BudgetGuard(
        hard_stop_budget_usd=5.0,
        estimated_cost_per_call_usd=0.02,
        num_episodes=1,
        calls_per_episode=2,
    )
    record = run_episode(
        scenario_frozen=scenario,
        cohort_entry=entry,
        arm_spec=ARM_BY_NAME["claude__no_memory"],
        seed=101,
        episode_work_dir=tmp_path / "swep",
        invoker=invoker,
        guard=guard,
    )
    assert spy.calls == ["software_grade_episode", "software_episode_outcome"]
    assert record["grade_call_count"] == 1
    assert record["grading_phase"] == "post_seal_after_stage2_sealed"
    assert record["outcome"]["domain"] == "software"
    assert record["outcome"]["perfect"] is True
    assert record["outcome"]["tool_calls"] == len(required1) + len(affected)
    assert record["cost"]["cost_source"] == "rate_estimate"
    assert record["gateway"]["budget_violations"] == 0
    # Stage 2 public payload withholds the dependency graph for every arm.
    assert "dependency_graph" not in software_stage2_common_public(scenario.public_input)
    stage2_prompt = build_software_stage2_prompt(
        scenario.public_input, seed=101, memory_text=None, memory_arm="no-memory"
    )
    assert '"edges":[{"downstream"' not in stage2_prompt
    assert scenario.private.private_canary not in stage2_prompt


# ---------------------------------------------------------------------------
# 7. Memory context (core: flat-log/no-memory; dagmem-marked: real binary)
# ---------------------------------------------------------------------------


def test_memory_context_no_memory_and_flat_log_core(tmp_path: Path) -> None:
    scenario = _scenario_map()["materials_base_0056"]
    public_input = scenario.public_input
    claims = public_input["stage1"]["claims"]
    versions = {r["instrument_id"]: r["version"] for r in public_input["stage1"]["initial_reports"]}
    s1 = {
        "scenario_id": scenario.scenario_id,
        "domain": "materials",
        "stage": 1,
        "decisions": [
            {
                "claim_id": c["claim_id"],
                "verdict": "accept",
                "low": 6.0,
                "high": 8.0,
                "evidence_ref": {
                    "instrument_id": c["instrument_id"],
                    "version": versions[c["instrument_id"]],
                    "status": "available",
                },
            }
            for c in claims
        ],
    }
    no_mem = build_memory_context(
        domain="materials",
        public_input=public_input,
        stage1_submission=s1,
        stage1_gateway_evidence=None,
        memory_arm="no-memory",
        work_dir=tmp_path / "nm",
        episode_id="ep-nm",
        arm="claude__no_memory",
        seed=101,
    )
    assert no_mem["injected_context_text"] == ""
    assert no_mem["context_chars"] == 0
    flat = build_memory_context(
        domain="materials",
        public_input=public_input,
        stage1_submission=s1,
        stage1_gateway_evidence=None,
        memory_arm="flat-log",
        work_dir=tmp_path / "fl",
        episode_id="ep-fl",
        arm="claude__flat_log",
        seed=101,
    )
    assert "FLAT_STAGE1_EVENT_LOG" in flat["injected_context_text"]
    assert "NO dependency graph index" in flat["injected_context_text"]
    assert flat["details"]["advisory_included"] is False
    assert flat["details"]["dependency_graph_included"] is False
    assert "record_revoked" in flat["injected_context_text"]
    assert "PRIVATE-MATERIALS-CANARY" not in flat["injected_context_text"]


@pytest.mark.dagmem
def test_memory_context_dagmem_real_binary_isolated_stores(tmp_path: Path) -> None:
    binary = require_dagmem_binary()
    scenario = _scenario_map()["materials_base_0056"]
    public_input = scenario.public_input
    claims = public_input["stage1"]["claims"]
    versions = {r["instrument_id"]: r["version"] for r in public_input["stage1"]["initial_reports"]}
    s1 = {
        "scenario_id": scenario.scenario_id,
        "domain": "materials",
        "stage": 1,
        "decisions": [
            {
                "claim_id": c["claim_id"],
                "verdict": "accept",
                "low": 6.0,
                "high": 8.0,
                "evidence_ref": {
                    "instrument_id": c["instrument_id"],
                    "version": versions[c["instrument_id"]],
                    "status": "available",
                },
            }
            for c in claims
        ],
    }
    ctx1 = build_memory_context(
        domain="materials",
        public_input=public_input,
        stage1_submission=s1,
        stage1_gateway_evidence=None,
        memory_arm="dagmem",
        work_dir=tmp_path / "ep1",
        episode_id="ep1",
        arm="claude__dagmem",
        seed=101,
        binary=binary,
    )
    ctx2 = build_memory_context(
        domain="materials",
        public_input=public_input,
        stage1_submission=s1,
        stage1_gateway_evidence=None,
        memory_arm="dagmem",
        work_dir=tmp_path / "ep2",
        episode_id="ep2",
        arm="claude__dagmem",
        seed=101,
        binary=binary,
    )
    assert ctx1["details"]["mode"] == "dagmem"
    assert ctx1["details"]["advisory_included"] is True
    assert ctx1["details"]["store_isolated"] is True
    assert ctx1["details"]["store_verified"] is True
    assert ctx1["details"]["dagmem_binary_sha256"] == cohort_mod.PINNED_DAGMEM_SHA256
    assert "NATIVE DAGMEM 0.1.0 PROJECTION OUTPUT" in ctx1["injected_context_text"]
    assert ctx1["native"]["native_suggested_records"]
    assert ctx1["details"]["store_path_sha256"] != ctx2["details"]["store_path_sha256"]
    assert ctx1["cli_calls"] > 0
