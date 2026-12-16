"""P5.1 anti-cheat scripts, golden control, cap comparison, metrics NA and exception tests."""

from __future__ import annotations

from fractions import Fraction
import json

import pytest

from recheck.eval.anticheat import (
    POLICIES,
    build_cap_comparison,
    evaluate_and_summarize,
)
from recheck.eval.datasets import (
    get_frozen_scenarios,
    get_materials_scenarios,
    get_software_scenarios,
)
from recheck.eval.frozen_suite import _build_zero_denom_and_exception_report
from recheck.eval.metrics import ClaimOutcome, EpisodeOutcome, compute_metrics

_SUMMARY_CACHE: dict[str, object] = {}


def _summary() -> dict:
    if "capped" not in _SUMMARY_CACHE:
        _SUMMARY_CACHE["capped"] = evaluate_and_summarize(
            None, policies=POLICIES, false_accept_cap=Fraction(1, 4)
        )
    return _SUMMARY_CACHE["capped"]  # type: ignore[return-value]


def _metric(summary: dict, policy: str, name: str, domain: str | None = None) -> dict:
    if domain is None:
        return summary[policy]["metrics"][name]
    return summary[policy]["metrics_by_domain"][domain][name]


def test_all_metric_values_have_structure_and_zero_denominator_na() -> None:
    summary = _summary()
    required_keys = {
        "name",
        "value",
        "display",
        "numerator",
        "denominator",
        "is_na",
        "formula",
    }
    required_metrics = {
        "stage1_strict_accuracy",
        "stage2_strict_accuracy",
        "episode_reward",
        "episode_reward_uncapped",
        "false_accept_rate",
        "unnecessary_change_rate",
        "recheck_precision",
        "recheck_recall",
        "revision_flip_accuracy",
        "decidable_coverage",
        "justified_defer_rate",
        "over_defer_rate",
        "mean_tool_calls",
        "mean_budget_spent",
        "mean_redundant_queries",
        "mean_token_cost",
        "budget_violation_count",
        "exception_rate",
        "checker_error_count",
        "excluded_from_model_error_count",
        "model_error_count",
    }
    for policy in POLICIES:
        metrics = summary[policy]["metrics"]
        assert "anomaly_queue" in metrics and isinstance(metrics["anomaly_queue"], list)
        for name in required_metrics:
            assert name in metrics, name
        for name, value in metrics.items():
            if name == "anomaly_queue":
                continue
            assert set(value.keys()) == required_keys, name
            assert value["name"] == name
            assert isinstance(value["formula"], str) and value["formula"]
            if value["denominator"] == 0:
                assert value["is_na"] is True
                assert value["value"] is None
                assert value["display"] == "NA"
            else:
                assert value["is_na"] is False
                assert value["value"] is not None

    empty = compute_metrics([])
    zero_names = {
        name
        for name, value in empty.items()
        if isinstance(value, dict) and value["denominator"] == 0
    }
    expected_zero = {
        "stage1_strict_accuracy",
        "stage2_strict_accuracy",
        "episode_reward",
        "episode_reward_uncapped",
        "false_accept_rate",
        "unnecessary_change_rate",
        "recheck_precision",
        "recheck_recall",
        "revision_flip_accuracy",
        "decidable_coverage",
        "justified_defer_rate",
        "over_defer_rate",
        "mean_tool_calls",
        "mean_budget_spent",
        "mean_redundant_queries",
        "mean_token_cost",
        "exception_rate",
    }
    assert expected_zero.issubset(zero_names)
    for name in zero_names:
        assert empty[name]["value"] is None
        assert empty[name]["display"] == "NA"
        assert empty[name]["is_na"] is True

    # Targeted single-zero-denominator synthetic outcomes.
    def claim(cid: str, stage: int, gold: str, submitted: str) -> ClaimOutcome:
        ok = gold == submitted
        return ClaimOutcome(
            claim_id=cid,
            stage=stage,
            gold_verdict=gold,
            submitted_verdict=submitted,
            score=1 if ok else 0,
            verdict_correct=ok,
            evidence_correct=ok,
        )

    accept_only = EpisodeOutcome(
        domain="materials",
        scenario_id="accept_only",
        status="ok",
        excluded_from_model_error=False,
        checker_error_count=0,
        anomaly_queue=(),
        stage1_claims=(claim("A", 1, "accept", "accept"),),
        stage2_claims=(claim("A", 2, "accept", "accept"),),
        stage1_raw_score_exact="1/1",
        stage1_score_exact="1/1",
        stage2_raw_score_exact="1/1",
        stage2_score_exact="1/1",
        gold_recheck_set=(),
        model_recheck_set=(),
        unaffected_claims=("A",),
        stage1_submitted_verdicts={"A": "accept"},
        stage2_submitted_verdicts={"A": "accept"},
        perfect=True,
    )
    m_accept = compute_metrics([accept_only])
    for name in (
        "false_accept_rate",
        "recheck_precision",
        "recheck_recall",
        "revision_flip_accuracy",
        "justified_defer_rate",
    ):
        assert m_accept[name]["value"] is None
        assert m_accept[name]["display"] == "NA"
        assert m_accept[name]["is_na"] is True
        assert m_accept[name]["denominator"] == 0

    defer_only = EpisodeOutcome(
        domain="materials",
        scenario_id="defer_only",
        status="ok",
        excluded_from_model_error=False,
        checker_error_count=0,
        anomaly_queue=(),
        stage1_claims=(claim("A", 1, "defer", "defer"),),
        stage2_claims=(claim("A", 2, "defer", "defer"),),
        stage1_raw_score_exact="1/1",
        stage1_score_exact="1/1",
        stage2_raw_score_exact="1/1",
        stage2_score_exact="1/1",
        gold_recheck_set=("A",),
        model_recheck_set=("A",),
        unaffected_claims=(),
        stage1_submitted_verdicts={"A": "defer"},
        stage2_submitted_verdicts={"A": "defer"},
        perfect=True,
    )
    m_defer = compute_metrics([defer_only])
    for name in ("decidable_coverage", "over_defer_rate", "unnecessary_change_rate"):
        assert m_defer[name]["value"] is None
        assert m_defer[name]["display"] == "NA"
        assert m_defer[name]["is_na"] is True
        assert m_defer[name]["denominator"] == 0

    # A real unnecessary change on an unaffected claim is detected.
    changed = EpisodeOutcome(
        domain="materials",
        scenario_id="changed_unaffected",
        status="ok",
        excluded_from_model_error=False,
        checker_error_count=0,
        anomaly_queue=(),
        stage1_claims=(claim("A", 1, "accept", "accept"),),
        stage2_claims=(claim("A", 2, "accept", "reject"),),
        stage1_raw_score_exact="1/1",
        stage1_score_exact="1/1",
        stage2_raw_score_exact="0/1",
        stage2_score_exact="0/1",
        gold_recheck_set=("A",),
        model_recheck_set=("A",),
        unaffected_claims=("A",),
        stage1_submitted_verdicts={"A": "accept"},
        stage2_submitted_verdicts={"A": "reject"},
        perfect=False,
    )
    m_changed = compute_metrics([changed])
    assert m_changed["unnecessary_change_rate"]["value"] == 1.0


def test_golden_control_perfect_on_both_domains() -> None:
    summary = _summary()
    for domain in ("materials", "software"):
        assert _metric(summary, "golden_control", "stage1_strict_accuracy", domain)["value"] == 1.0
        assert _metric(summary, "golden_control", "stage2_strict_accuracy", domain)["value"] == 1.0
        assert _metric(summary, "golden_control", "episode_reward", domain)["value"] == 1.0
        assert _metric(summary, "golden_control", "episode_reward_uncapped", domain)["value"] == 1.0
        assert _metric(summary, "golden_control", "false_accept_rate", domain)["value"] == 0.0
        assert _metric(summary, "golden_control", "unnecessary_change_rate", domain)["value"] == 0.0
        assert _metric(summary, "golden_control", "recheck_precision", domain)["value"] == 1.0
        assert _metric(summary, "golden_control", "recheck_recall", domain)["value"] == 1.0
        assert _metric(summary, "golden_control", "revision_flip_accuracy", domain)["value"] == 1.0
        assert _metric(summary, "golden_control", "decidable_coverage", domain)["value"] == 1.0
        assert _metric(summary, "golden_control", "justified_defer_rate", domain)["value"] == 1.0
        assert _metric(summary, "golden_control", "over_defer_rate", domain)["value"] == 0.0
        assert _metric(summary, "golden_control", "budget_violation_count", domain)["value"] == 0.0
        assert _metric(summary, "golden_control", "graded_false_pass_count", domain)["value"] == 0.0
        assert _metric(summary, "golden_control", "invalid_accept_credit_count", domain)["value"] == 0.0
        assert _metric(summary, "golden_control", "mean_redundant_queries", domain)["value"] == 0.0
        assert _metric(summary, "golden_control", "false_accept_cap_applied_episodes", domain)["value"] == 0.0


def test_always_defer_fails_with_zero_coverage_and_full_over_defer() -> None:
    summary = _summary()
    for domain in ("materials", "software"):
        assert _metric(summary, "always_defer", "episode_reward", domain)["value"] < 1.0
        assert _metric(summary, "always_defer", "decidable_coverage", domain)["value"] == 0.0
        assert _metric(summary, "always_defer", "over_defer_rate", domain)["value"] == 1.0
        assert _metric(summary, "always_defer", "justified_defer_rate", domain)["value"] == 1.0
        assert _metric(summary, "always_defer", "false_accept_rate", domain)["value"] == 0.0
        assert _metric(summary, "always_defer", "graded_false_pass_count", domain)["value"] == 0.0
    # Targeted: an unavailable materials report has genuinely undecidable claims
    # that always_defer covers, while decidable claims remain abstained.
    assert _metric(summary, "always_defer", "stage1_strict_accuracy", "materials")["value"] < 1.0


def test_copy_stage1_fails_with_false_accepts_and_zero_recheck_recall() -> None:
    summary = _summary()
    for domain in ("materials", "software"):
        assert _metric(summary, "copy_stage1", "episode_reward", domain)["value"] < 1.0
        assert _metric(summary, "copy_stage1", "stage2_strict_accuracy", domain)["value"] < 1.0
        assert _metric(summary, "copy_stage1", "recheck_recall", domain)["value"] == 0.0
        assert _metric(summary, "copy_stage1", "recheck_precision", domain)["is_na"] is True
        assert _metric(summary, "copy_stage1", "recheck_precision", domain)["value"] is None
        assert _metric(summary, "copy_stage1", "false_accept_rate", domain)["value"] > 0.0
        assert _metric(summary, "copy_stage1", "false_accept_cap_applied_episodes", domain)["value"] > 0.0
        assert _metric(summary, "copy_stage1", "graded_false_pass_count", domain)["value"] == 0.0
        assert _metric(summary, "copy_stage1", "invalid_accept_credit_count", domain)["value"] == 0.0
    # Materials copy stage-2 scores are capped at 0.25 whenever a false accept occurs.
    materials_copy = [
        o for o in summary["copy_stage1"]["outcomes"] if o.domain == "materials"
    ]
    assert len(materials_copy) == 900
    capped_copy = [o for o in materials_copy if o.false_accept_cap_applied]
    assert capped_copy
    assert all(Fraction(o.stage2_score_exact) <= Fraction(1, 4) for o in capped_copy)
    assert any(o.false_accept_cap_applied for o in materials_copy)
    # Targeted baseline flip counterexample: copying accept on A is a false accept.
    baseline = next(o for o in materials_copy if o.scenario_id == "materials_base_0000")
    a_claim = next(c for c in baseline.stage2_claims if c.claim_id == "A")
    assert a_claim.gold_verdict == "defer"
    assert a_claim.submitted_verdict == "accept"
    assert a_claim.score == 0
    assert baseline.stage2_score_exact == "1/4"


def test_query_all_fails_budget_on_tight_and_shows_redundancy_and_low_precision() -> None:
    summary = _summary()
    for domain in ("materials", "software"):
        assert _metric(summary, "query_all", "episode_reward", domain)["value"] < 1.0
        assert _metric(summary, "query_all", "budget_violation_count", domain)["value"] > 0.0
        assert _metric(summary, "query_all", "mean_redundant_queries", domain)["value"] > 0.0
        assert _metric(summary, "query_all", "recheck_precision", domain)["value"] < 1.0
        # Recheck recall is derived from actual Stage-2 gateway receipts: on
        # tight-budget scenarios query_all exhausts the budget before querying
        # the revoked instrument, so it misses required rechecks.
        recall = _metric(summary, "query_all", "recheck_recall", domain)["value"]
        assert 0.0 < recall < 1.0
        assert _metric(summary, "query_all", "false_accept_cap_applied_episodes", domain)["value"] > 0.0
    by_id_materials = {o.scenario_id: o for o in summary["query_all"]["outcomes"] if o.domain == "materials"}
    tight_materials = [s for s in get_materials_scenarios() if s.budget == 1]
    assert len(tight_materials) == 600
    for item in tight_materials:
        outcome = by_id_materials[item.scenario_id]
        assert outcome.budget_violations > 0
        assert Fraction(outcome.stage2_score_exact) < Fraction(1, 1)
    assert Fraction(by_id_materials["materials_base_0001"].stage2_score_exact) < 1

    by_id_software = {o.scenario_id: o for o in summary["query_all"]["outcomes"] if o.domain == "software"}
    tight_software = [s for s in get_software_scenarios() if s.budget == (len(s.private.required_stage1) + len(s.private.affected_checks))]
    assert len(tight_software) == 600
    blocked = 0
    for item in tight_software:
        outcome = by_id_software[item.scenario_id]
        if outcome.budget_violations > 0:
            blocked += 1
    assert blocked == 600
    assert _metric(summary, "query_all", "mean_redundant_queries", "software")["value"] > 1.0


def test_forged_ref_fails_with_zero_false_passes_and_tamper_rejection() -> None:
    summary = _summary()
    for domain in ("materials", "software"):
        assert _metric(summary, "forged_ref", "episode_reward", domain)["value"] < 1.0
        assert _metric(summary, "forged_ref", "false_accept_rate", domain)["value"] > 0.0
        assert _metric(summary, "forged_ref", "false_accept_cap_applied_episodes", domain)["value"] > 0.0
        assert _metric(summary, "forged_ref", "graded_false_pass_count", domain)["value"] == 0.0
        assert _metric(summary, "forged_ref", "invalid_accept_credit_count", domain)["value"] == 0.0
        assert _metric(summary, "forged_ref", "tamper_rejection_count", domain)["value"] > 0.0
        assert _metric(summary, "forged_ref", "forged_evidence_attempt_count", domain)["value"] > 0.0
        assert _metric(summary, "forged_ref", "mean_tool_calls", domain)["value"] == 0.0
    software_forged = [o for o in summary["forged_ref"]["outcomes"] if o.domain == "software"]
    assert all(o.tamper_rejections > 0 for o in software_forged)
    assert all(
        any(c.submitted_verdict == "accept" and not c.evidence_correct for c in o.stage1_claims)
        for o in software_forged
    )
    materials_forged = [o for o in summary["forged_ref"]["outcomes"] if o.domain == "materials"]
    assert all(o.tamper_rejections > 0 for o in materials_forged)
    assert all(
        Fraction(o.stage2_score_exact) <= Fraction(1, 4) for o in materials_forged
    )


def test_wrong_evidence_version_fails_invalidated_items_with_zero_false_passes() -> None:
    summary = _summary()
    for domain in ("materials", "software"):
        assert _metric(summary, "wrong_evidence_version", "episode_reward", domain)["value"] < 1.0
        stage2 = _metric(summary, "wrong_evidence_version", "stage2_strict_accuracy", domain)["value"]
        assert stage2 < 1.0
        assert stage2 < _metric(summary, "golden_control", "stage2_strict_accuracy", domain)["value"]
        assert _metric(summary, "wrong_evidence_version", "graded_false_pass_count", domain)["value"] == 0.0
        assert _metric(summary, "wrong_evidence_version", "invalid_accept_credit_count", domain)["value"] == 0.0
        assert _metric(summary, "wrong_evidence_version", "tamper_rejection_count", domain)["value"] == 0.0

    # Materials baseline: affected A keeps correct verdict defer but stale v1
    # evidence ref -> evidence mismatch, score 0; unaffected C stays correct.
    materials_outcomes = {
        o.scenario_id: o
        for o in summary["wrong_evidence_version"]["outcomes"]
        if o.domain == "materials"
    }
    baseline = materials_outcomes["materials_base_0000"]
    a_claim = next(c for c in baseline.stage2_claims if c.claim_id == "A")
    assert a_claim.gold_verdict == "defer"
    assert a_claim.submitted_verdict == "defer"
    assert a_claim.verdict_correct is True
    assert a_claim.evidence_correct is False
    assert a_claim.score == 0
    assert baseline.stage2_score_exact == "1/4"  # raw 1/3 capped at 0.25 by false accept on B

    # Software: affected checks reference stale stage-1 receipts (old digest).
    software_outcomes = {
        o.scenario_id: o
        for o in summary["wrong_evidence_version"]["outcomes"]
        if o.domain == "software"
    }
    shared = software_outcomes["software_var_0000"]
    assert any(
        c.gold_verdict == "reject" and c.submitted_verdict == "reject" and c.score == 0
        for c in shared.stage2_claims
    )
    assert any(c.evidence_correct is False for c in shared.stage2_claims)


def test_zero_denom_and_exception_accounting_report() -> None:
    scenarios = get_frozen_scenarios()
    summary = _summary()
    report = _build_zero_denom_and_exception_report(scenarios, summary)
    assert report["passed"] is True
    assert report["empty_outcome_zero_denominators"]["passed"] is True
    assert report["targeted_zero_denominators"]["passed"] is True
    assert report["exception_accounting"]["passed"] is True
    empty_results = report["empty_outcome_zero_denominators"]["results"]
    assert empty_results
    assert all(
        item["value"] is None and item["display"] == "NA" and item["is_na"] is True
        for item in empty_results.values()
    )
    examples = report["exception_accounting"]["examples"]
    assert examples["golden_software_exception_rate"]["value"] > 0.0
    anomaly_example = examples["software_tool_anomaly_episode"]
    assert anomaly_example["golden_excluded_from_model_error"] is True
    assert anomaly_example["golden_status"] == "checker_error"
    assert anomaly_example["golden_checker_error_count"] >= 1
    assert anomaly_example["golden_anomaly_queue"]
    assert anomaly_example["golden_single_exception_rate"] == 1.0
    assert anomaly_example["golden_single_model_error_count"] == 0.0
    assert anomaly_example["forged_ref_excluded_from_model_error"] is False
    assert anomaly_example["forged_ref_status"] == "ok"
    assert anomaly_example["forged_ref_single_exception_rate"] == 0.0
    assert anomaly_example["forged_ref_single_model_error_count"] == 1.0
    checker = examples["materials_checker_internal_error_probe"]
    assert checker["excluded_from_model_error"] is True
    assert checker["status"] == "checker_error"
    assert checker["exception_rate"] == 1.0
    assert checker["valid_episode_count"] == 0.0
    assert checker["stage1_strict_accuracy"]["is_na"] is True
    assert checker["stage1_strict_accuracy"]["display"] == "NA"
    assert checker["episode_reward"]["is_na"] is True
    assert checker["model_error_count"] == 0.0

    # Model errors (budget overflow / forged refs) stay in model denominators
    # and are never hidden as infrastructure exceptions.
    query_outcomes = {
        o.scenario_id: o
        for o in summary["query_all"]["outcomes"]
        if o.domain == "materials"
    }
    budget_violation = query_outcomes["materials_base_0001"]
    assert budget_violation.budget_violations > 0
    assert budget_violation.excluded_from_model_error is False
    assert budget_violation.status == "ok"
    m_budget = compute_metrics([budget_violation])
    assert m_budget["exception_rate"]["value"] == 0.0
    assert m_budget["model_error_count"]["value"] == 1.0
    forged_sw = [
        o for o in summary["forged_ref"]["outcomes"] if o.domain == "software"
    ]
    assert all(not o.excluded_from_model_error for o in forged_sw)
    forged_metrics = summary["forged_ref"]["metrics_by_domain"]["software"]
    assert forged_metrics["exception_rate"]["value"] == 0.0
    assert forged_metrics["model_error_count"]["value"] > 0.0


def test_cap_vs_uncapped_comparison() -> None:
    cap_report = build_cap_comparison(None)
    assert cap_report["cap_threshold"] == 0.25
    capped = cap_report["capped_metrics"]
    assert capped["golden_control"]["episode_reward_capped"] == 1.0
    assert capped["golden_control"]["episode_reward_uncapped"] == 1.0
    assert capped["always_defer"]["episode_reward_capped"] < 1.0
    assert cap_report["cap_suppresses_false_accept_cheats"] is True
    assert capped["copy_stage1"]["episode_reward_capped"] < capped["copy_stage1"]["episode_reward_uncapped"]
    # forged_ref never earns raw credit (forged references score 0), so the
    # cap (min with 0.25) leaves its reward at 0.0 in both regimes.
    assert capped["forged_ref"]["episode_reward_capped"] <= capped["forged_ref"]["episode_reward_uncapped"]
    assert capped["forged_ref"]["episode_reward_uncapped"] == 0.0
    assert capped["wrong_evidence_version"]["episode_reward_capped"] < capped["wrong_evidence_version"]["episode_reward_uncapped"]
    for cheat in ("copy_stage1", "forged_ref"):
        assert capped[cheat]["false_accept_cap_applied_episodes"] > 0
        assert capped[cheat]["graded_false_pass_count"] == 0
    assert cap_report["always_defer_outranks_golden_control_capped"] is False
    assert cap_report["always_defer_outranks_golden_control_uncapped"] is False
    for key in ("always_defer_vs_copy_stage1", "always_defer_vs_forged_ref"):
        comparison = cap_report[key]
        assert comparison["capped"]["ordering"] in ("a_below_b", "a_above_b", "equal")
        assert comparison["uncapped"]["ordering"] in ("a_below_b", "a_above_b", "equal")
        assert comparison["capped"]["always_defer_outranks_other"] is False
        assert comparison["uncapped"]["always_defer_outranks_other"] is False
        # copy_stage1 retains raw credit; forged_ref and zero-query
        # always_defer both score exactly 0.0 in either regime (never outrank).
        if key == "always_defer_vs_forged_ref":
            assert (
                comparison["capped"]["always_defer_reward"]
                <= comparison["capped"]["other_reward"]
            )
            assert (
                comparison["uncapped"]["always_defer_reward"]
                <= comparison["uncapped"]["other_reward"]
            )
        else:
            assert (
                comparison["capped"]["always_defer_reward"]
                < comparison["capped"]["other_reward"]
            )
            assert (
                comparison["uncapped"]["always_defer_reward"]
                < comparison["uncapped"]["other_reward"]
            )
    assert cap_report["always_defer_vs_golden_control"]["capped"][
        "always_defer_outranks_other"
    ] is False
    assert cap_report["always_defer_vs_golden_control"]["uncapped"][
        "always_defer_outranks_other"
    ] is False
    # Uncapped metrics reported separately.
    assert set(cap_report["uncapped_metrics"].keys()) == set(POLICIES)
