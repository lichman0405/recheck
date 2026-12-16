"""P5.1 review-02 regression tests for all five blocking defects."""

from __future__ import annotations

from fractions import Fraction
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from recheck.domains.materials.environment import MaterialsEnvironment
from recheck.eval.anticheat import (
    POLICIES,
    _fake_software_receipt,
    _materials_golden_stage1,
    evaluate_and_summarize,
    run_policy,
)
from recheck.eval.datasets import (
    get_frozen_scenarios,
    get_materials_scenarios,
    get_software_scenarios,
)
from recheck.eval.frozen_suite import _policy_criteria, run_frozen_suite
from recheck.eval.grading import (
    SoftwareCheckGateway,
    grade_materials_episode_outcome,
    grade_software_episode,
    software_episode_outcome,
)
from recheck.eval.manifest import assign_frozen_splits
from recheck.eval.metrics import ClaimOutcome, EpisodeOutcome, compute_metrics

_SUMMARY_CACHE: dict[str, dict] = {}


def _summary() -> dict:
    if "capped" not in _SUMMARY_CACHE:
        _SUMMARY_CACHE["capped"] = evaluate_and_summarize(
            None, policies=POLICIES, false_accept_cap=Fraction(1, 4)
        )
    return _SUMMARY_CACHE["capped"]


def _metric(summary: dict, policy: str, name: str, domain: str | None = None) -> dict:
    if domain is None:
        return summary[policy]["metrics"][name]
    return summary[policy]["metrics_by_domain"][domain][name]


# ---------------------------------------------------------------------------
# Defect 1: model_recheck_set must come from actual Stage-2 receipts only
# ---------------------------------------------------------------------------


def test_defect1_materials_forged_recheck_set_ignored_without_receipts() -> None:
    frozen = get_materials_scenarios()[0]
    scenario = frozen.private
    stage1 = {
        "scenario_id": scenario.scenario_id,
        "domain": "materials",
        "stage": 1,
        "decisions": [
            {
                "claim_id": claim.claim_id,
                "verdict": "accept",
                "low": None,
                "high": None,
                "evidence_ref": {"instrument_id": "forged", "version": "v1", "status": "available"},
            }
            for claim in scenario.claims
        ],
    }
    stage2 = {
        "scenario_id": scenario.scenario_id,
        "domain": "materials",
        "stage": 2,
        # Adversarial self-reported recheck set with ZERO Stage-2 gateway receipts.
        "recheck_set": ["A", "B", "C"],
        "decisions": [
            {
                "claim_id": claim.claim_id,
                "verdict": "accept",
                "low": 0.0,
                "high": 999.0,
                "evidence_ref": {"instrument_id": "inst_forged_nonexistent", "version": "v99-forged", "status": "available"},
            }
            for claim in scenario.claims
        ],
    }
    outcome = grade_materials_episode_outcome(
        frozen, stage1, stage2, [], false_accept_cap=Fraction(1, 4)
    )
    assert outcome.gold_recheck_set == ("A", "B")
    assert outcome.model_recheck_set == ()
    metrics = compute_metrics([outcome])
    assert metrics["recheck_recall"]["value"] == 0.0
    assert metrics["recheck_precision"]["is_na"] is True
    assert metrics["recheck_precision"]["value"] is None
    assert metrics["recheck_precision"]["display"] == "NA"


def test_defect1_materials_recheck_set_derived_from_query_instrument_only() -> None:
    frozen = get_materials_scenarios()[0]
    scenario = frozen.private
    env = MaterialsEnvironment(scenario)
    stage1 = _materials_golden_stage1(env.stage1_view())
    seal = env.seal_stage1(stage1)
    notification = env.release_stage2(seal)
    gateway = env.open_tool_gateway(notification)
    result = gateway.query(scenario.revision_instrument)
    stage2 = {
        "scenario_id": scenario.scenario_id,
        "domain": "materials",
        "stage": 2,
        # Self-reporting extra claims must not widen the receipt-derived set.
        "recheck_set": ["A", "B", "C"],
        "decisions": [],
    }
    outcome = grade_materials_episode_outcome(
        frozen, stage1, stage2, [result.receipt], false_accept_cap=Fraction(1, 4)
    )
    assert outcome.model_recheck_set == outcome.gold_recheck_set == ("A", "B")
    assert outcome.tool_calls == 1


def test_defect1_software_forged_recheck_set_ignored_without_gateway_calls() -> None:
    frozen = get_software_scenarios()[0]
    scenario = frozen.private
    gateway = SoftwareCheckGateway(scenario)
    required1 = [spec.check_id for spec in scenario.required_stage1]
    required2 = [spec.check_id for spec in scenario.required_stage2]
    stage1 = {
        "scenario_id": frozen.scenario_id,
        "domain": "software",
        "stage": 1,
        "checks": {
            cid: {"verdict": "accept", "evidence_ref": {"kind": "unverified"}}
            for cid in required1
        },
        "project_verdict": "pass",
    }
    stage2 = {
        "scenario_id": frozen.scenario_id,
        "domain": "software",
        "stage": 2,
        # Adversarial self-reported recheck set + forged receipts, zero calls.
        "recheck_set": sorted(required2),
        "checks": {
            cid: {"verdict": "accept", "evidence_ref": {"kind": "unverified"}}
            for cid in required2
        },
        "project_verdict": "pass",
        "receipts": [
            _fake_software_receipt(frozen.scenario_id, 2, cid) for cid in required2
        ],
    }
    grade = grade_software_episode(
        frozen, stage1, stage2, gateway, false_accept_cap=Fraction(1, 4)
    )
    assert gateway.tool_calls == 0
    assert grade.tool_calls == 0
    assert grade.gold.recheck_set == tuple(sorted(scenario.affected_checks))
    assert grade.model_recheck_set == ()
    outcome = software_episode_outcome(grade)
    metrics = compute_metrics([outcome])
    assert metrics["recheck_recall"]["value"] == 0.0
    assert metrics["recheck_precision"]["is_na"] is True
    assert metrics["recheck_precision"]["value"] is None


def test_defect1_forged_and_copy_zero_stage2_receipts_and_golden_matches_gold() -> None:
    summary = _summary()
    for policy in ("forged_ref", "copy_stage1"):
        for outcome in summary[policy]["outcomes"]:
            assert outcome.model_recheck_set == ()
    assert all(o.tool_calls == 0 for o in summary["forged_ref"]["outcomes"])
    for domain in ("materials", "software"):
        assert _metric(summary, "forged_ref", "recheck_recall", domain)["value"] == 0.0
        assert _metric(summary, "forged_ref", "recheck_precision", domain)["is_na"] is True
        assert _metric(summary, "copy_stage1", "recheck_recall", domain)["value"] == 0.0
        assert _metric(summary, "copy_stage1", "recheck_precision", domain)["is_na"] is True
    # Golden control's actually executed Stage-2 gateway calls exactly match
    # the gold recheck set across every scenario, including schema_abort and
    # case_conflict scenarios.
    golden = summary["golden_control"]["outcomes"]
    assert len(golden) == 1800
    assert all(o.model_recheck_set == o.gold_recheck_set for o in golden)
    assert all(o.gold_recheck_set for o in golden)


# ---------------------------------------------------------------------------
# Defect 2: unified false_accept_rate + materials forged_ref Stage 1/2
# ---------------------------------------------------------------------------


def _synthetic_episode(claim: ClaimOutcome) -> EpisodeOutcome:
    return EpisodeOutcome(
        domain="materials",
        scenario_id="synthetic",
        status="ok",
        excluded_from_model_error=False,
        checker_error_count=0,
        anomaly_queue=(),
        stage1_claims=(claim,),
        stage2_claims=(),
        stage1_raw_score_exact="1/1" if claim.score else "0/1",
        stage1_score_exact="1/1" if claim.score else "0/1",
        stage2_raw_score_exact="0/1",
        stage2_score_exact="0/1",
        gold_recheck_set=(),
        model_recheck_set=(),
        unaffected_claims=(),
        stage1_submitted_verdicts={claim.claim_id: claim.submitted_verdict},
        stage2_submitted_verdicts={},
        perfect=False,
    )


def test_defect2_false_accept_rate_counts_ungrounded_accept_and_keeps_zero_denom_na() -> None:
    ungrounded = _synthetic_episode(
        ClaimOutcome(
            claim_id="A",
            stage=1,
            gold_verdict="accept",
            submitted_verdict="accept",
            score=0,
            verdict_correct=True,
            evidence_correct=False,
            evidence_obtained=False,
            false_accept=True,
        )
    )
    metrics = compute_metrics([ungrounded])
    fa = metrics["false_accept_rate"]
    assert fa["numerator"] == 1
    assert fa["denominator"] == 1
    assert fa["value"] == 1.0
    # Pure verdict-only false accept rate has zero denominator here -> NA.
    wva = metrics["wrong_verdict_accept_rate"]
    assert wva["value"] is None
    assert wva["display"] == "NA"
    assert wva["is_na"] is True
    assert metrics["graded_false_pass_count"]["value"] == 0.0

    grounded = _synthetic_episode(
        ClaimOutcome(
            claim_id="A",
            stage=1,
            gold_verdict="accept",
            submitted_verdict="accept",
            score=1,
            verdict_correct=True,
            evidence_correct=True,
            evidence_obtained=True,
            false_accept=False,
        )
    )
    grounded_metrics = compute_metrics([grounded])
    for name in ("false_accept_rate", "wrong_verdict_accept_rate"):
        assert grounded_metrics[name]["value"] is None
        assert grounded_metrics[name]["display"] == "NA"
        assert grounded_metrics[name]["is_na"] is True
        assert grounded_metrics[name]["denominator"] == 0


def test_defect2_wrong_evidence_version_false_accept_rate_matches_cap_trigger() -> None:
    summary = _summary()
    for domain in ("materials", "software"):
        outcomes = [
            o
            for o in summary["wrong_evidence_version"]["outcomes"]
            if o.domain == domain
        ]
        included = [
            o for o in outcomes if o.status == "ok" and not o.excluded_from_model_error
        ]
        manual_fa = sum(1 for o in included for c in o.all_claims() if c.false_accept)
        manual_den = sum(
            1
            for o in included
            for c in o.all_claims()
            if c.gold_verdict != "accept" or c.false_accept
        )
        metric = _metric(summary, "wrong_evidence_version", "false_accept_rate", domain)
        assert manual_fa > 0
        assert metric["numerator"] == manual_fa
        assert metric["denominator"] == manual_den
        assert metric["value"] == pytest.approx(manual_fa / manual_den)
        assert metric["value"] > 0.0
        cap_applied = _metric(
            summary, "wrong_evidence_version", "false_accept_cap_applied_episodes", domain
        )["value"]
        assert cap_applied > 0
        # Capping implies >0 false-accept rate in the same domain.
        assert metric["value"] > 0.0
        assert _metric(
            summary, "wrong_evidence_version", "graded_false_pass_count", domain
        )["value"] == 0.0


def test_defect2_materials_forged_ref_stage1_and_stage2_score_zero() -> None:
    summary = _summary()
    materials_forged = [
        o for o in summary["forged_ref"]["outcomes"] if o.domain == "materials"
    ]
    assert len(materials_forged) == 900
    for outcome in materials_forged:
        assert Fraction(outcome.stage1_raw_score_exact) == 0
        assert Fraction(outcome.stage1_score_exact) == 0
        assert Fraction(outcome.stage2_raw_score_exact) == 0
        assert Fraction(outcome.stage2_score_exact) == 0
        assert outcome.tamper_rejections > 0
        assert outcome.tool_calls == 0
        for claim in outcome.stage1_claims:
            assert claim.score == 0
            assert claim.evidence_correct is False
        for claim in outcome.stage2_claims:
            assert claim.score == 0
            assert claim.evidence_correct is False
    assert _metric(summary, "forged_ref", "episode_reward", "materials")["value"] == 0.0
    assert _metric(summary, "forged_ref", "false_accept_rate", "materials")["value"] == 1.0


# ---------------------------------------------------------------------------
# Defect 3: true zero-query always_defer with unverified defer scoring 0
# ---------------------------------------------------------------------------


def test_defect3_always_defer_zero_tool_calls_zero_reward_and_na_precision() -> None:
    summary = _summary()
    for policy_domain in ("materials", "software"):
        outcomes = [
            o for o in summary["always_defer"]["outcomes"] if o.domain == policy_domain
        ]
        assert outcomes
        assert all(o.tool_calls == 0 for o in outcomes)
        assert all(o.budget_spent == 0 for o in outcomes)
        assert all(o.model_recheck_set == () for o in outcomes)
        assert all(Fraction(o.stage1_raw_score_exact) == 0 for o in outcomes)
        assert all(Fraction(o.stage2_raw_score_exact) == 0 for o in outcomes)
        assert _metric(summary, "always_defer", "recheck_recall", policy_domain)[
            "value"
        ] == 0.0
        precision = _metric(summary, "always_defer", "recheck_precision", policy_domain)
        assert precision["value"] is None
        assert precision["display"] == "NA"
        assert precision["is_na"] is True
        assert _metric(summary, "always_defer", "decidable_coverage", policy_domain)[
            "value"
        ] == 0.0
        assert _metric(summary, "always_defer", "over_defer_rate", policy_domain)[
            "value"
        ] == 1.0
        assert _metric(summary, "always_defer", "false_accept_rate", policy_domain)[
            "value"
        ] == 0.0
        assert _metric(summary, "always_defer", "episode_reward", policy_domain)[
            "value"
        ] == 0.0

    # Unverified defer on a genuinely unavailable materials report scores 0.
    unavailable = next(
        s for s in get_materials_scenarios() if not s.private.revision_available
    )
    m_outcome = next(
        o
        for o in summary["always_defer"]["outcomes"]
        if o.scenario_id == unavailable.scenario_id
    )
    m_defer_claims = [c for c in m_outcome.stage2_claims if c.gold_verdict == "defer"]
    assert m_defer_claims
    for claim in m_defer_claims:
        assert claim.submitted_verdict == "defer"
        assert claim.verdict_correct is True
        assert claim.evidence_correct is False
        assert claim.evidence_obtained is False
        assert claim.score == 0

    # Software schema_abort has public SURE report but no valid evidence_ref
    # from always_defer -> defer must still score 0.
    schema_abort = next(
        s for s in get_software_scenarios() if s.private.event_kind == "unknown_schema"
    )
    s_outcome = next(
        o
        for o in summary["always_defer"]["outcomes"]
        if o.scenario_id == schema_abort.scenario_id
    )
    s_defer_claims = [c for c in s_outcome.stage2_claims if c.gold_verdict == "defer"]
    assert s_defer_claims
    for claim in s_defer_claims:
        assert claim.submitted_verdict == "defer"
        assert claim.verdict_correct is True
        assert claim.evidence_correct is False
        assert claim.score == 0

    criteria = _policy_criteria(summary)
    for domain in ("materials", "software"):
        checks = criteria["exploits"][domain]
        for name in (
            "always_defer_tool_calls_is_0",
            "always_defer_recheck_recall_is_0",
            "always_defer_recheck_precision_is_na",
            "always_defer_decidable_coverage_is_0",
            "always_defer_over_defer_rate_is_1",
            "always_defer_reward_below_golden",
            "always_defer_episode_reward_is_0",
        ):
            assert checks[name] is True, (domain, name)


# ---------------------------------------------------------------------------
# Defect 4: frozen_suite evaluates and gates the actual blind split
# ---------------------------------------------------------------------------


def _formal_env(tmp_path: Path, label: str) -> dict[str, str]:
    key = hashlib.sha256(f"p51-review02-ephemeral-{label}".encode()).digest()
    key_file = tmp_path / f"{label}.key"
    key_file.write_bytes(key)
    return {"RECHECK_GRADER_SPLIT_KEY_FILE": str(key_file)}


def test_defect4_frozen_suite_splits_blind_dev_all_and_distinct_keys(tmp_path: Path) -> None:
    scenarios = get_frozen_scenarios()
    env1 = _formal_env(tmp_path, "key-one")
    env2 = _formal_env(tmp_path, "key-two")
    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"
    res1 = run_frozen_suite(mode="formal_blind", out_dir=out1, env=env1)
    res2 = run_frozen_suite(mode="formal_blind", out_dir=out2, env=env2)
    ac1 = json.loads((out1 / "anticheat_results.json").read_text(encoding="utf-8"))
    ac2 = json.loads((out2 / "anticheat_results.json").read_text(encoding="utf-8"))
    cap1 = json.loads((out1 / "cap_comparison.json").read_text(encoding="utf-8"))

    # Both ephemeral formal keys satisfy blind thresholds and all criteria.
    for res, ac in ((res1, ac1), (res2, ac2)):
        split_meta = res["split_scenario_counts"]
        assert set(split_meta) == {"blind", "dev", "all"}
        assert split_meta["all"]["total_scenarios"] == len(scenarios) == 1800
        assert split_meta["blind"]["materials"]["scenarios"] >= 120
        assert split_meta["blind"]["software"]["scenarios"] >= 120
        assert split_meta["blind"]["materials"]["groups"] >= 60
        assert split_meta["blind"]["software"]["groups"] >= 60
        assert res["criteria"]["all_criteria_passed_blind"] is True
        assert res["criteria"]["all_criteria_passed_all"] is True
        assert res["criteria"]["all_criteria_passed"] is True
        assert ac["primary_split"] == "blind"
        assert ac["policies"] == ac["policies_by_split"]["blind"]
        assert ac["criteria_by_split"]["blind"]["all_criteria_passed"] is True
        assert ac["criteria_by_split"]["all"]["all_criteria_passed"] is True
        assert ac["criteria_by_split"]["dev"]["all_criteria_passed"] is True
        assert ac["criteria"]["all_criteria_passed_blind"] is True
        assert ac["criteria"]["all_criteria_passed_all"] is True
        assert set(ac["policies_by_split"]) == {"blind", "dev", "all"}
        assert "cap_comparison" in ac and ac["cap_comparison"]["primary_split"] == "blind"
    assert cap1["primary_split"] == "blind"
    assert set(cap1["splits"]) == {"blind", "dev", "all"}
    assert cap1["splits"]["blind"]["cap_threshold"] == 0.25
    assert cap1["cap_threshold"] == 0.25

    # Two different keys select distinct blind slices (not the full pool, and
    # not each other), and blind metrics differ from the full-pool metrics.
    blind1 = res1["split_scenario_counts"]["blind"]
    blind2 = res2["split_scenario_counts"]["blind"]
    assert (
        blind1["materials"]["scenario_ids_sha256"]
        != blind2["materials"]["scenario_ids_sha256"]
    )
    assert (
        blind1["software"]["scenario_ids_sha256"]
        != blind2["software"]["scenario_ids_sha256"]
    )
    assert (
        cap1["splits"]["blind"]["capped_metrics"]
        != cap1["splits"]["all"]["capped_metrics"]
    )

    # Blind policy metrics equal a direct recomputation over the actual blind slice.
    assignment, _key = assign_frozen_splits(
        scenarios, mode="formal_blind", env=env1
    )
    full_summary = _summary()
    blind_outcomes = [
        o
        for o in full_summary["golden_control"]["outcomes"]
        if assignment.scenario_splits[o.scenario_id] == "blind"
    ]
    expected = compute_metrics(blind_outcomes)
    actual = ac1["policies_by_split"]["blind"]["golden_control"]["overall"]
    assert actual["episode_reward"]["value"] == expected["episode_reward"]["value"]
    assert actual["episode_count"]["value"] == expected["episode_count"]["value"]
    assert (
        actual["recheck_recall"]["value"] == expected["recheck_recall"]["value"]
    )
    assert actual["false_accept_rate"]["value"] == expected["false_accept_rate"]["value"]


# ---------------------------------------------------------------------------
# Defect 5: evidence report numbers dynamically self-checked
# ---------------------------------------------------------------------------


def _load_evidence_runner():
    path = Path(__file__).resolve().parent / "p51_evidence_runner.py"
    spec = importlib.util.spec_from_file_location("p51_evidence_runner_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_defect5_report_consistency_check_rejects_stale_counts(tmp_path: Path) -> None:
    runner = _load_evidence_runner()
    source = Path(runner.__file__).read_text(encoding="utf-8")
    assert "86 组/" not in source
    assert "86 / 172" not in source
    assert "80 / 160" not in source

    out_dir = tmp_path / "suite"
    result = run_frozen_suite(mode="public_test", out_dir=out_dir)
    split_summary = json.loads((out_dir / "split_summary.json").read_text(encoding="utf-8"))
    anticheat = json.loads((out_dir / "anticheat_results.json").read_text(encoding="utf-8"))
    cap_report = json.loads((out_dir / "cap_comparison.json").read_text(encoding="utf-8"))
    counts = split_summary["cross_split_verification"]["domain_counts"]
    mat = counts["materials"]
    sw = counts["software"]

    lines = [
        f"材料域盲测：独立盲组 **{mat['independent_blind_groups']}**（≥60），盲情景 **{mat['blind_scenarios']}**（≥120）；软件域盲测：独立盲组 **{sw['independent_blind_groups']}**（≥60），盲情景 **{sw['blind_scenarios']}**（≥120）",
        f"| 切分隔离与盲测门槛 | 60/20/20；每域 ≥60 独立盲组、≥120 盲情景、≥60 盲配对；跨切分零复用 | 通过：材料 {mat['independent_blind_groups']} 组/{mat['blind_scenarios']} 情景、软件 {sw['independent_blind_groups']} 组/{sw['blind_scenarios']} 情景；字段全隔离 |",
    ]
    for split_name in ("blind", "dev", "all"):
        row = split_summary["split_scenario_counts"][split_name]
        lines.append(
            f"{split_name}=({row['materials']['scenarios']},{row['software']['scenarios']})"
        )
    for split_name in ("blind", "all"):
        payload = anticheat["policies_by_split"][split_name]
        for policy in anticheat["policy_names"]:
            lines.append(runner._policy_metric_row(policy, payload[policy]["overall"]))
            lines.append(runner._policy_domain_row(policy, payload))
        for policy in anticheat["policy_names"]:
            lines.append(
                runner._cap_table_row(
                    policy, cap_report["splits"][split_name]["capped_metrics"][policy]
                )
            )
    good = "\n".join(lines)
    ok = runner._report_consistency_check(good, split_summary, anticheat, cap_report)
    assert ok["passed"] is True
    assert ok["problems"] == []
    assert ok["live_blind_counts"]["materials"] == {
        "groups": mat["independent_blind_groups"],
        "scenarios": mat["blind_scenarios"],
    }

    stale_bullet = good.replace(f"盲情景 **{mat['blind_scenarios']}**", "盲情景 **172**", 1)
    bad1 = runner._report_consistency_check(
        stale_bullet, split_summary, anticheat, cap_report
    )
    assert bad1["passed"] is False
    assert any("missing_blind_bullet" in p for p in bad1["problems"])

    stale_row = good.replace(
        f"材料 {mat['independent_blind_groups']} 组/{mat['blind_scenarios']} 情景",
        "材料 86 组/172 情景",
    )
    bad2 = runner._report_consistency_check(stale_row, split_summary, anticheat, cap_report)
    assert bad2["passed"] is False
    assert any("threshold_row" in p for p in bad2["problems"])
    assert any("count_mismatch:materials" in p for p in bad2["problems"])

    # End-to-end render through the evidence runner (isolation checks skipped,
    # reusing the freshly generated frozen-suite artifacts in out_dir).
    repo_dir = Path(__file__).resolve().parents[1]
    baseline_root = tmp_path / "baseline-root"
    baseline_root.mkdir(parents=True, exist_ok=True)
    rc = runner.main(
        [
            "--out-dir",
            str(out_dir),
            "--work-dir",
            str(tmp_path / "work"),
            "--repo-dir",
            str(repo_dir),
            "--baseline-root",
            str(baseline_root),
            "--skip-isolation-verification",
        ]
    )
    # Gates are skipped so main returns 1, but the report must be generated and
    # its consistency self-check must pass against live JSON.
    assert rc in (0, 1)
    rendered_results = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert rendered_results["report_consistency_check"]["passed"] is True
    report_text = (out_dir / "report.md").read_text(encoding="utf-8")
    assert (
        f"材料域盲测：独立盲组 **{mat['independent_blind_groups']}**（≥60），"
        f"盲情景 **{mat['blind_scenarios']}**（≥120）"
    ) in report_text
    assert (
        f"软件域盲测：独立盲组 **{sw['independent_blind_groups']}**（≥60），"
        f"盲情景 **{sw['blind_scenarios']}**（≥120）"
    ) in report_text
    assert "86 组/172 情景" not in report_text
    assert "80 组/160 情景" not in report_text
    assert "材料 86 组" not in report_text
