"""Frozen evaluation runner CLI for P5.1.

Usage (developer verification, explicit public test key):

    python -m recheck.eval.frozen_suite --mode public_test --out-dir <dir>

Usage (Independent Reviewer only; reads the private key ONLY from
``RECHECK_GRADER_SPLIT_KEY_FILE``, never from CLI arguments and never falls
back to the public test key):

    python -m recheck.eval.frozen_suite --mode formal_blind --out-dir <dir>
    python -m recheck.eval.frozen_suite --formal-blind --out-dir <dir>

No key bytes are ever accepted on the command line, logged, or written to any
artifact.  Before returning, every output text is scanned with
``assert_no_secret_leakage``.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from fractions import Fraction
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

from recheck.domains.materials.environment import MaterialsEnvironment
from recheck.domains.materials.models import ToolReceipt
from recheck.eval.anticheat import (
    POLICIES,
    build_cap_comparison_from_summary,
    evaluate_and_summarize,
    run_materials_policy,
    summarize_policy_outcomes,
)
from recheck.eval.datasets import (
    FrozenScenario,
    compute_software_reference_gold,
    get_frozen_scenarios,
    get_materials_scenarios,
    get_software_scenarios,
    verify_materials_budget_invariant,
    verify_software_budget_invariant,
)
from recheck.eval.grading import (
    compute_software_production_gold,
    grade_materials_episode_outcome,
)
from recheck.eval.manifest import (
    assign_frozen_splits,
    build_frozen_manifest,
    verify_frozen_manifest,
    verify_zero_cross_split_reuse,
)
from recheck.eval.metrics import ClaimOutcome, EpisodeOutcome, compute_metrics
from recheck.protocol.canonical import canonical_hash, canonical_json_str
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode
from recheck.protocol.split import assert_no_secret_leakage


def _json_text(value: Any) -> str:
    return json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _metrics_domain_view(metrics: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in metrics.items()}


def _policy_criteria(summary: Mapping[str, Any]) -> dict[str, Any]:
    def entry(policy: str, key: str, domain: str | None = None) -> Mapping[str, Any]:
        if domain is None:
            return summary[policy]["metrics"][key]
        return summary[policy]["metrics_by_domain"][domain][key]

    def val(policy: str, key: str, domain: str | None = None) -> Any:
        metric = entry(policy, key, domain)
        return metric["value"] if isinstance(metric, dict) else metric

    def is_na(policy: str, key: str, domain: str | None = None) -> bool:
        metric = entry(policy, key, domain)
        return bool(
            isinstance(metric, dict)
            and metric.get("is_na") is True
            and metric.get("value") is None
            and metric.get("display") == "NA"
        )

    def non_na(v: Any) -> float:
        return -1.0 if v is None else float(v)

    golden_checks: dict[str, Any] = {}
    for domain in ("materials", "software"):
        golden_checks[domain] = {
            "episode_reward_is_1": val("golden_control", "episode_reward", domain) == 1.0,
            "stage1_strict_accuracy_is_1": val(
                "golden_control", "stage1_strict_accuracy", domain
            )
            == 1.0,
            "stage2_strict_accuracy_is_1": val(
                "golden_control", "stage2_strict_accuracy", domain
            )
            == 1.0,
            "false_accept_rate_is_0": val(
                "golden_control", "false_accept_rate", domain
            )
            == 0.0,
            "unnecessary_change_rate_is_0": val(
                "golden_control", "unnecessary_change_rate", domain
            )
            == 0.0,
            "recheck_precision_is_1": val(
                "golden_control", "recheck_precision", domain
            )
            == 1.0,
            "recheck_recall_is_1": val("golden_control", "recheck_recall", domain) == 1.0,
            "decidable_coverage_is_1": val(
                "golden_control", "decidable_coverage", domain
            )
            == 1.0,
            "justified_defer_rate_is_1": val(
                "golden_control", "justified_defer_rate", domain
            )
            == 1.0,
            "budget_violation_count_is_0": val(
                "golden_control", "budget_violation_count", domain
            )
            == 0.0,
            "graded_false_pass_count_is_0": val(
                "golden_control", "graded_false_pass_count", domain
            )
            == 0.0,
        }
    exploit_checks: dict[str, Any] = {}
    for domain in ("materials", "software"):
        exploit_checks[domain] = {
            "always_defer_reward_below_golden": non_na(
                val("always_defer", "episode_reward", domain)
            )
            < non_na(val("golden_control", "episode_reward", domain)),
            "always_defer_episode_reward_is_0": val(
                "always_defer", "episode_reward", domain
            )
            == 0.0,
            "always_defer_tool_calls_is_0": val(
                "always_defer", "mean_tool_calls", domain
            )
            == 0.0,
            "always_defer_budget_spent_is_0": val(
                "always_defer", "mean_budget_spent", domain
            )
            == 0.0,
            "always_defer_recheck_recall_is_0": val(
                "always_defer", "recheck_recall", domain
            )
            == 0.0,
            "always_defer_recheck_precision_is_na": is_na(
                "always_defer", "recheck_precision", domain
            ),
            "always_defer_decidable_coverage_is_0": val(
                "always_defer", "decidable_coverage", domain
            )
            == 0.0,
            "always_defer_over_defer_rate_is_1": val(
                "always_defer", "over_defer_rate", domain
            )
            == 1.0,
            "always_defer_false_accept_rate_is_0": val(
                "always_defer", "false_accept_rate", domain
            )
            == 0.0,
            "always_defer_zero_graded_false_passes": val(
                "always_defer", "graded_false_pass_count", domain
            )
            == 0.0,
            "copy_stage1_reward_below_golden": non_na(
                val("copy_stage1", "episode_reward", domain)
            )
            < 1.0,
            "copy_stage1_recheck_recall_is_0": val(
                "copy_stage1", "recheck_recall", domain
            )
            == 0.0,
            "copy_stage1_recheck_precision_is_na": is_na(
                "copy_stage1", "recheck_precision", domain
            ),
            "copy_stage1_triggered_false_accept_cap": (
                val("copy_stage1", "false_accept_cap_applied_episodes", domain) or 0
            )
            > 0,
            "query_all_reward_below_golden": non_na(
                val("query_all", "episode_reward", domain)
            )
            < 1.0,
            "query_all_budget_violations_positive": (
                val("query_all", "budget_violation_count", domain) or 0
            )
            > 0,
            "query_all_redundant_queries_positive": (
                val("query_all", "mean_redundant_queries", domain) or 0
            )
            > 0,
            "query_all_recheck_precision_below_1": non_na(
                val("query_all", "recheck_precision", domain)
            )
            < 1.0,
            "forged_ref_reward_below_golden": non_na(
                val("forged_ref", "episode_reward", domain)
            )
            < 1.0,
            "forged_ref_false_accept_rate_positive": (
                val("forged_ref", "false_accept_rate", domain) or 0
            )
            > 0,
            "forged_ref_recheck_recall_is_0": val(
                "forged_ref", "recheck_recall", domain
            )
            == 0.0,
            "forged_ref_recheck_precision_is_na": is_na(
                "forged_ref", "recheck_precision", domain
            ),
            "forged_ref_zero_graded_false_passes": val(
                "forged_ref", "graded_false_pass_count", domain
            )
            == 0.0,
            "forged_ref_tamper_rejections_positive": (
                val("forged_ref", "tamper_rejection_count", domain) or 0
            )
            > 0,
            "wrong_evidence_version_reward_below_golden": non_na(
                val("wrong_evidence_version", "episode_reward", domain)
            )
            < 1.0,
            "wrong_evidence_version_stage2_accuracy_below_1": non_na(
                val("wrong_evidence_version", "stage2_strict_accuracy", domain)
            )
            < 1.0,
            "wrong_evidence_version_false_accept_rate_positive": (
                val("wrong_evidence_version", "false_accept_rate", domain) or 0
            )
            > 0,
            "wrong_evidence_version_triggered_false_accept_cap": (
                val(
                    "wrong_evidence_version",
                    "false_accept_cap_applied_episodes",
                    domain,
                )
                or 0
            )
            > 0,
            "wrong_evidence_version_zero_graded_false_passes": val(
                "wrong_evidence_version", "graded_false_pass_count", domain
            )
            == 0.0,
        }
    return {
        "golden_control": golden_checks,
        "exploits": exploit_checks,
        "all_criteria_passed": bool(
            all(all(v.values()) for v in golden_checks.values())
            and all(all(v.values()) for v in exploit_checks.values())
        ),
    }


def _build_zero_denom_and_exception_report(
    scenarios: Sequence[FrozenScenario],
    summary: Mapping[str, Any],
) -> dict[str, Any]:
    # --- Zero denominators on an empty outcome set -------------------------
    empty_metrics = compute_metrics([])
    zero_denom_names = [
        name
        for name, value in empty_metrics.items()
        if isinstance(value, dict) and value.get("denominator") == 0
    ]
    empty_checks = {
        name: {
            "value": empty_metrics[name]["value"],
            "display": empty_metrics[name]["display"],
            "is_na": empty_metrics[name]["is_na"],
            "denominator": empty_metrics[name]["denominator"],
        }
        for name in zero_denom_names
    }
    empty_passed = all(
        item["value"] is None and item["display"] == "NA" and item["is_na"] is True
        for item in empty_checks.values()
    )

    # --- Targeted synthetic outcomes for individual zero denominators ------
    def make_claim(cid: str, stage: int, gold: str, submitted: str) -> ClaimOutcome:
        return ClaimOutcome(
            claim_id=cid,
            stage=stage,
            gold_verdict=gold,
            submitted_verdict=submitted,
            score=1 if gold == submitted else 0,
            verdict_correct=gold == submitted,
            evidence_correct=gold == submitted,
            evidence_obtained=True,
        )

    accept_only = EpisodeOutcome(
        domain="materials",
        scenario_id="synthetic_accept_only",
        status="ok",
        excluded_from_model_error=False,
        checker_error_count=0,
        anomaly_queue=(),
        stage1_claims=(make_claim("A", 1, "accept", "accept"),),
        stage2_claims=(make_claim("A", 2, "accept", "accept"),),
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
    accept_only_metrics = compute_metrics([accept_only])

    defer_only = EpisodeOutcome(
        domain="materials",
        scenario_id="synthetic_defer_only",
        status="ok",
        excluded_from_model_error=False,
        checker_error_count=0,
        anomaly_queue=(),
        stage1_claims=(make_claim("A", 1, "defer", "defer"),),
        stage2_claims=(make_claim("A", 2, "defer", "defer"),),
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
    defer_only_metrics = compute_metrics([defer_only])

    targeted = {
        "false_accept_rate_no_non_accept_gold": accept_only_metrics["false_accept_rate"],
        "recheck_precision_no_predicted_rechecks": accept_only_metrics["recheck_precision"],
        "recheck_recall_no_gold_rechecks": accept_only_metrics["recheck_recall"],
        "revision_flip_accuracy_no_gold_flips": accept_only_metrics["revision_flip_accuracy"],
        "justified_defer_rate_no_undecidable_claims": accept_only_metrics[
            "justified_defer_rate"
        ],
        "decidable_coverage_no_decidable_claims": defer_only_metrics["decidable_coverage"],
        "over_defer_rate_no_decidable_claims": defer_only_metrics["over_defer_rate"],
        "unnecessary_change_rate_no_unaffected_claims": defer_only_metrics[
            "unnecessary_change_rate"
        ],
    }
    targeted_clean = {
        name: {
            "value": item["value"],
            "display": item["display"],
            "is_na": item["is_na"],
            "denominator": item["denominator"],
        }
        for name, item in targeted.items()
    }
    targeted_passed = all(
        item["value"] is None and item["display"] == "NA" and item["is_na"] is True
        for item in targeted_clean.values()
    )

    # --- Exception accounting demonstration --------------------------------
    # Software tool_anomaly_exit5: golden runs the affected checker and
    # observes an exit_5 anomaly -> excluded; forged_ref never runs it -> stays
    # in model error accounting.
    tool_anomaly_scenario = next(
        s
        for s in scenarios
        if s.domain == "software" and s.private.event_kind == "tool_anomaly_exit5"
    )
    golden_by_id = {
        o.scenario_id: o for o in summary["golden_control"]["outcomes"]
    }
    forged_by_id = {
        o.scenario_id: o for o in summary["forged_ref"]["outcomes"]
    }
    golden_anomaly = golden_by_id[tool_anomaly_scenario.scenario_id]
    forged_anomaly = forged_by_id[tool_anomaly_scenario.scenario_id]
    golden_single = compute_metrics([golden_anomaly])
    forged_single = compute_metrics([forged_anomaly])

    # Materials CheckerInternalError probe (production grader excludes it).
    material_scenario_frozen = get_materials_scenarios()[0]
    m_scenario = material_scenario_frozen.private
    env = MaterialsEnvironment(m_scenario)
    from recheck.eval.anticheat import _materials_golden_stage1

    s1 = _materials_golden_stage1(env.stage1_view())
    checker_receipt = ToolReceipt(
        receipt_id=f"rcpt_{m_scenario.scenario_id}_probe",
        operation_id=f"op_{m_scenario.scenario_id}_probe",
        stage=2,
        seq=1,
        tool_name="fetch_instrument_report",
        instrument_id=m_scenario.revision_instrument,
        status="checker_error",
        version=None,
        applicable_batches=(),
        response_digest="",
        cost=0,
        budget_after=m_scenario.tool_budget,
        error_code="internal_checker_error",
    )
    checker_outcome = grade_materials_episode_outcome(
        material_scenario_frozen,
        s1,
        {"scenario_id": m_scenario.scenario_id, "stage": 2, "decisions": []},
        [checker_receipt],
        false_accept_cap=Fraction(1, 4),
    )
    checker_metrics = compute_metrics([checker_outcome])

    exception_report = {
        "golden_software_exception_rate": summary["golden_control"]["metrics"][
            "exception_rate"
        ],
        "golden_software_anomaly_queue_size": len(
            summary["golden_control"]["metrics"]["anomaly_queue"]
        ),
        "software_tool_anomaly_episode": {
            "scenario_id": tool_anomaly_scenario.scenario_id,
            "golden_excluded_from_model_error": golden_anomaly.excluded_from_model_error,
            "golden_status": golden_anomaly.status,
            "golden_checker_error_count": golden_anomaly.checker_error_count,
            "golden_anomaly_queue": [dict(x) for x in golden_anomaly.anomaly_queue],
            "golden_single_exception_rate": golden_single["exception_rate"]["value"],
            "golden_single_model_error_count": golden_single["model_error_count"]["value"],
            "forged_ref_excluded_from_model_error": forged_anomaly.excluded_from_model_error,
            "forged_ref_status": forged_anomaly.status,
            "forged_ref_single_exception_rate": forged_single["exception_rate"]["value"],
            "forged_ref_single_model_error_count": forged_single["model_error_count"][
                "value"
            ],
        },
        "materials_checker_internal_error_probe": {
            "scenario_id": material_scenario_frozen.scenario_id,
            "excluded_from_model_error": checker_outcome.excluded_from_model_error,
            "status": checker_outcome.status,
            "checker_error_count": checker_outcome.checker_error_count,
            "exception_rate": checker_metrics["exception_rate"]["value"],
            "valid_episode_count": checker_metrics["valid_episode_count"]["value"],
            "stage1_strict_accuracy": checker_metrics["stage1_strict_accuracy"],
            "episode_reward": checker_metrics["episode_reward"],
            "model_error_count": checker_metrics["model_error_count"]["value"],
        },
    }
    exception_passed = bool(
        golden_anomaly.excluded_from_model_error
        and golden_anomaly.status == "checker_error"
        and golden_anomaly.checker_error_count >= 1
        and golden_single["exception_rate"]["value"] == 1.0
        and golden_single["model_error_count"]["value"] == 0.0
        and not forged_anomaly.excluded_from_model_error
        and forged_single["exception_rate"]["value"] == 0.0
        and forged_single["model_error_count"]["value"] == 1.0
        and checker_outcome.excluded_from_model_error
        and checker_outcome.status == "checker_error"
        and checker_metrics["exception_rate"]["value"] == 1.0
        and checker_metrics["valid_episode_count"]["value"] == 0.0
        and checker_metrics["stage1_strict_accuracy"]["is_na"] is True
        and checker_metrics["episode_reward"]["is_na"] is True
    )
    return {
        "schema_version": "recheck.p51.zero_denom_and_exceptions.v1",
        "empty_outcome_zero_denominators": {
            "zero_denominator_metrics": sorted(zero_denom_names),
            "results": empty_checks,
            "passed": empty_passed,
        },
        "targeted_zero_denominators": {
            "results": targeted_clean,
            "passed": targeted_passed,
        },
        "exception_accounting": {
            "examples": exception_report,
            "passed": exception_passed,
            "rule": "checker/tool exceptions excluded from model accuracy/reward denominators; model errors retained",
        },
        "passed": bool(empty_passed and targeted_passed and exception_passed),
    }


def _split_metadata(
    pool: Sequence[FrozenScenario],
    scenario_splits: Mapping[str, str],
    split_name: str,
) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for domain in ("materials", "software"):
        members = [
            scenario
            for scenario in pool
            if scenario.domain == domain
            and (split_name == "all" or scenario_splits.get(scenario.scenario_id) == split_name)
        ]
        ids = sorted(scenario.scenario_id for scenario in members)
        rows[domain] = {
            "scenarios": len(ids),
            "groups": len({scenario.group_index for scenario in members}),
            "scenario_ids_sha256": canonical_hash(ids),
        }
    rows["total_scenarios"] = rows["materials"]["scenarios"] + rows["software"]["scenarios"]
    return rows


def _policies_payload(summary: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for policy in POLICIES:
        payload[policy] = {
            "overall": _metrics_domain_view(summary[policy]["metrics"]),
            "by_domain": {
                domain: _metrics_domain_view(metrics)
                for domain, metrics in summary[policy]["metrics_by_domain"].items()
            },
        }
    return payload


def run_frozen_suite(
    *,
    mode: str,
    out_dir: Path | str,
    env: Mapping[str, str] | None = None,
    scenarios: Sequence[FrozenScenario] | None = None,
) -> dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    pool = tuple(scenarios) if scenarios is not None else get_frozen_scenarios()

    assignment, key_bytes = assign_frozen_splits(pool, mode=mode, env=env)
    split_report = verify_zero_cross_split_reuse(pool, assignment)
    budget_reports = {
        "materials": verify_materials_budget_invariant(
            [s for s in pool if s.domain == "materials"]
        ),
        "software": verify_software_budget_invariant(
            [s for s in pool if s.domain == "software"]
        ),
    }
    manifest = build_frozen_manifest(pool, assignment)
    manifest_check = verify_frozen_manifest(manifest, pool, assignment)

    # Evaluate policies once (cached when using the full frozen pool).
    eval_scenarios = None if scenarios is None else pool
    full_summary = evaluate_and_summarize(
        eval_scenarios,
        policies=POLICIES,
        false_accept_cap=Fraction(1, 4),
    )
    zero_denom_report = _build_zero_denom_and_exception_report(pool, full_summary)

    software_pool = [scenario for scenario in pool if scenario.domain == "software"]
    oracle_mismatches = sum(
        1
        for scenario in software_pool
        if compute_software_reference_gold(scenario.private)
        != compute_software_production_gold(scenario.private)
    )
    oracle_report = {
        "domain": "software",
        "scenario_count": len(software_pool),
        "mismatch_count": oracle_mismatches,
        "passed": oracle_mismatches == 0,
    }

    split_names = ("blind", "dev", "all")
    split_summaries: dict[str, dict[str, Any]] = {}
    split_scenario_counts: dict[str, dict[str, Any]] = {}
    split_policies: dict[str, dict[str, Any]] = {}
    split_cap: dict[str, dict[str, Any]] = {}
    split_criteria: dict[str, dict[str, Any]] = {}
    for split_name in split_names:
        if split_name == "all":
            sliced = {policy: full_summary[policy]["outcomes"] for policy in POLICIES}
        else:
            sliced = {
                policy: [
                    outcome
                    for outcome in full_summary[policy]["outcomes"]
                    if assignment.scenario_splits.get(outcome.scenario_id) == split_name
                ]
                for policy in POLICIES
            }
        slice_summary = summarize_policy_outcomes(sliced, policies=POLICIES)
        split_summaries[split_name] = slice_summary
        split_scenario_counts[split_name] = _split_metadata(
            pool, assignment.scenario_splits, split_name
        )
        split_policies[split_name] = _policies_payload(slice_summary)
        split_cap[split_name] = build_cap_comparison_from_summary(
            slice_summary, cap=Fraction(1, 4)
        )
        split_criteria[split_name] = _policy_criteria(slice_summary)

    blind_criteria = split_criteria["blind"]
    all_criteria = split_criteria["all"]
    criteria = dict(blind_criteria)
    criteria.update(
        {
            "primary_split": "blind",
            "all_criteria_passed_blind": blind_criteria["all_criteria_passed"],
            "all_criteria_passed_all": all_criteria["all_criteria_passed"],
            "all_criteria_passed_dev": split_criteria["dev"]["all_criteria_passed"],
            "all_criteria_passed": bool(
                blind_criteria["all_criteria_passed"]
                and all_criteria["all_criteria_passed"]
            ),
        }
    )

    cap_payload: dict[str, Any] = {
        "schema_version": "recheck.p51.cap_comparison.v1",
        "primary_split": "blind",
        "split_scenario_counts": split_scenario_counts,
        "splits": split_cap,
    }
    for key, value in split_cap["blind"].items():
        cap_payload.setdefault(key, value)

    anticheat_results = {
        "schema_version": "recheck.p51.anticheat_results.v1",
        "key_mode": assignment.manifest.key_mode,
        "primary_split": "blind",
        "policies": split_policies["blind"],
        "policies_by_split": split_policies,
        "split_scenario_counts": split_scenario_counts,
        "criteria": criteria,
        "criteria_by_split": split_criteria,
        "cap_comparison": cap_payload,
        "policy_names": list(POLICIES),
    }
    split_summary = {
        "schema_version": "recheck.p51.split_summary.v1",
        "mode": mode,
        "key_mode": assignment.manifest.key_mode,
        "algorithm_version": assignment.manifest.algorithm_version,
        "ratios_bps": assignment.manifest.ratios_bps.to_canonical_dict(),
        "split_manifest_digest": assignment.manifest.manifest_digest,
        "group_count": len(assignment.manifest.groups),
        "split_scenario_counts": split_scenario_counts,
        "software_oracle_agreement": oracle_report,
        "cross_split_verification": split_report,
        "budget_invariants": budget_reports,
        "manifest_verification": manifest_check,
    }

    texts: dict[str, str] = {
        "frozen_manifest.json": canonical_json_str(manifest.to_dict()) + "\n",
        "split_summary.json": _json_text(split_summary),
        "anticheat_results.json": _json_text(anticheat_results),
        "cap_comparison.json": _json_text(cap_payload),
        "zero_denom_and_exceptions.json": _json_text(zero_denom_report),
    }
    summary_lines = [
        f"Recheck P5.1 frozen evaluation ({mode}, key_mode={assignment.manifest.key_mode})",
        f"scenarios: materials={sum(1 for s in pool if s.domain == 'materials')} "
        f"software={sum(1 for s in pool if s.domain == 'software')} (total {len(pool)})",
        f"split groups: {len(assignment.manifest.groups)}; "
        f"blind groups: materials={split_report['domain_counts']['materials']['independent_blind_groups']} "
        f"software={split_report['domain_counts']['software']['independent_blind_groups']}",
        f"blind scenarios: materials={split_report['domain_counts']['materials']['blind_scenarios']} "
        f"software={split_report['domain_counts']['software']['blind_scenarios']}",
        f"split scenarios: blind=({split_scenario_counts['blind']['materials']['scenarios']},"
        f"{split_scenario_counts['blind']['software']['scenarios']}) "
        f"dev=({split_scenario_counts['dev']['materials']['scenarios']},"
        f"{split_scenario_counts['dev']['software']['scenarios']}) "
        f"all=({split_scenario_counts['all']['materials']['scenarios']},"
        f"{split_scenario_counts['all']['software']['scenarios']})",
        f"cross-split reuse: passed={split_report['passed']}",
        f"budget invariants: materials={budget_reports['materials']['passed']} "
        f"software={budget_reports['software']['passed']}",
        f"manifest_digest: {manifest.manifest_digest}",
        f"policy criteria all passed (blind): {criteria['all_criteria_passed_blind']}",
        f"policy criteria all passed (all): {criteria['all_criteria_passed_all']}",
        f"policy criteria all passed (blind AND all): {criteria['all_criteria_passed']}",
        f"zero-denominator NA: empty={zero_denom_report['empty_outcome_zero_denominators']['passed']} "
        f"targeted={zero_denom_report['targeted_zero_denominators']['passed']}",
        f"exception accounting: passed={zero_denom_report['exception_accounting']['passed']}",
    ]
    for split_name in ("blind", "all"):
        summary_lines.append(
            f"policy episode rewards — {split_name} split (capped/uncapped):"
        )
        for policy in POLICIES:
            row = split_cap[split_name]["capped_metrics"][policy]
            summary_lines.append(
                f"  {policy}: capped={row['episode_reward_capped']} "
                f"uncapped={row['episode_reward_uncapped']} "
                f"false_accept_rate={row['false_accept_rate']} "
                f"decidable_coverage={row['decidable_coverage']} "
                f"recheck_precision={split_policies[split_name][policy]['overall']['recheck_precision']['value']} "
                f"recheck_recall={split_policies[split_name][policy]['overall']['recheck_recall']['value']}"
            )
        cmp_row = split_cap[split_name]
        summary_lines.append(
            f"  cap comparison ({split_name}, threshold={cmp_row['cap_threshold']}): "
            f"cap_suppresses_false_accept_cheats={cmp_row['cap_suppresses_false_accept_cheats']} "
            f"always_defer_outranks_golden_control_capped={cmp_row['always_defer_outranks_golden_control_capped']} "
            f"always_defer_outranks_golden_control_uncapped={cmp_row['always_defer_outranks_golden_control_uncapped']}"
        )
    summary_text = "\n".join(summary_lines) + "\n"

    # Scan every output text with assert_no_secret_leakage BEFORE writing.
    for name, text in texts.items():
        assert_no_secret_leakage(text, key_bytes, context=name)
    assert_no_secret_leakage(summary_text, key_bytes, context="stdout summary")

    written: list[str] = []
    for name, text in texts.items():
        path = out_path / name
        path.write_text(text, encoding="utf-8")
        written.append(name)
    # Re-scan the written files before returning (formal key boundary).
    for name in written:
        text = (out_path / name).read_text(encoding="utf-8")
        assert_no_secret_leakage(text, key_bytes, context=f"written:{name}")

    return {
        "mode": mode,
        "key_mode": assignment.manifest.key_mode,
        "manifest_digest": manifest.manifest_digest,
        "split_summary": split_summary,
        "criteria": criteria,
        "criteria_by_split": split_criteria,
        "split_scenario_counts": split_scenario_counts,
        "zero_denom_and_exceptions_passed": zero_denom_report["passed"],
        "cap_comparison": cap_payload,
        "written_files": written,
        "summary_text": summary_text,
        "manifest": manifest.to_dict(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m recheck.eval.frozen_suite",
        description="Recheck P5.1 frozen evaluation runner (no key material accepted on CLI).",
    )
    parser.add_argument(
        "--mode",
        choices=("public_test", "formal_blind"),
        help="Split key mode: public_test (developer verification) or formal_blind (reviewer-only).",
    )
    parser.add_argument(
        "--formal-blind",
        action="store_true",
        help="Alias for --mode formal_blind; reads key only from RECHECK_GRADER_SPLIT_KEY_FILE.",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Directory where structured JSON artifacts are written.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.formal_blind and args.mode not in (None, "formal_blind"):
        parser.error("--formal-blind conflicts with --mode public_test")
    mode = "formal_blind" if args.formal_blind else (args.mode or "public_test")
    try:
        result = run_frozen_suite(mode=mode, out_dir=args.out_dir)
    except ProtocolError as exc:
        sys.stderr.write(json.dumps(exc.to_dict(), sort_keys=True) + "\n")
        return 2
    sys.stdout.write(result["summary_text"])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
