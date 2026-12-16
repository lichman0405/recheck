"""P2.1 offline tests: independent grading, receipts, anti-cheat, caps and errors."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from fractions import Fraction

import pytest

from recheck.domains.materials import (
    MaterialsEnvironment,
    MaterialsScenario,
    ToolReceipt,
    baseline_raw_scenario,
    generate_raw_scenario,
    generate_raw_scenarios,
)
from recheck.grading.materials import (
    EpisodeGrade,
    MaterialsGrader,
    StageGrade,
    aggregate_materials_grades,
    grade_materials_episode,
    grade_materials_stage,
)


def _gold_submission(grader: MaterialsGrader, stage: int, overrides: dict | None = None) -> dict:
    gold = grader.gold_stage(stage)
    overrides = overrides or {}
    decisions = []
    for cid in sorted(gold):
        entry = gold[cid]
        item = {
            "claim_id": cid,
            "verdict": entry["verdict"],
            "low": entry["low"],
            "high": entry["high"],
            "evidence_ref": dict(entry["evidence"]),
        }
        item["evidence_ref"].pop("source", None)
        if cid in overrides:
            override = overrides[cid]
            if callable(override):
                item = override(deepcopy(item))
            elif isinstance(override, dict):
                item.update(override)
        decisions.append(item)
    return {"scenario_id": grader.scenario.scenario_id, "stage": stage, "decisions": decisions}


def _prepare_gateway(raw: dict):
    scenario = MaterialsScenario.from_raw(raw)
    env = MaterialsEnvironment(scenario)
    seal = env.seal_stage1(
        {"scenario_id": scenario.scenario_id, "stage": 1, "decisions": []}
    )
    notification = env.release_stage2(seal)
    gateway = env.open_tool_gateway(notification)
    return scenario, env, notification, gateway


def test_baseline_end_to_end_grounded_optimal_policy_and_cost_metrics() -> None:
    scenario = MaterialsScenario.from_raw(baseline_raw_scenario())
    grader = MaterialsGrader(scenario)
    stage1_sub = _gold_submission(grader, 1)
    env = MaterialsEnvironment(scenario)
    seal = env.seal_stage1(stage1_sub)
    notification = env.release_stage2(seal)
    gateway = env.open_tool_gateway(notification)

    result = gateway.query("inst_1")
    assert result.status == "ok" and result.receipt.version == "v2"
    stage2_sub = _gold_submission(grader, 2)
    episode = grader.grade_episode(stage1_sub, stage2_sub, gateway.receipts)

    assert episode.status == "ok"
    assert episode.excluded_from_model_error is False
    assert episode.perfect is True
    assert episode.reward == 1.0
    assert episode.reward_exact == "1/1"
    assert episode.stage1.score == 1.0 and episode.stage1.score_exact == "1/1"
    assert episode.stage2.score == 1.0 and episode.stage2.score_exact == "1/1"
    assert episode.stage1.correct_count == 3 and episode.stage2.correct_count == 3
    assert episode.gold_sets == {
        "recheck_set": ["A", "B"],
        "flip_set": ["A"],
        "unaffected_set": ["C"],
    }
    assert all(c.score == 1 for c in episode.stage2.claims.values())
    assert episode.stage2.claims["A"].expected_verdict == "defer"
    assert episode.stage2.claims["A"].expected_low == 5.0
    assert episode.stage2.claims["B"].expected_high == 12.0
    assert episode.metrics == {
        "tool_calls": 1,
        "budget_spent": 1,
        "redundant_queries": 0,
        "recheck_precision": 1.0,
        "recheck_recall": 1.0,
        "flip_accuracy": 1.0,
        "false_accept_rate": 0.0,
        "unnecessary_change_rate": 0.0,
        "decidable_coverage": 1.0,
        "justified_defer_count": 1,
        "checker_error_count": 0,
    }
    # Stage 1 never requires tool receipts and cannot be capped here.
    assert episode.stage1.false_accept_count == 0
    assert episode.stage2.false_accept_count == 0


def test_second_round_guess_without_query_cannot_get_full_score() -> None:
    raw = baseline_raw_scenario()
    scenario = MaterialsScenario.from_raw(raw)
    grader = MaterialsGrader(scenario)
    stage1_sub = _gold_submission(grader, 1)
    stage2_sub = _gold_submission(grader, 2)
    # A model may self-report arbitrary tool calls/receipts in its submission;
    # the grader must ignore them and read only runner receipts.
    stage2_sub["tool_calls"] = [{"instrument_id": "inst_1", "version": "v2", "status": "ok"}]
    stage2_sub["receipts"] = [
        {
            "receipt_id": "fake",
            "instrument_id": "inst_1",
            "status": "ok",
            "version": "v2",
            "response_digest": scenario.tool_response_digest("inst_1"),
            "cost": 1,
        }
    ]
    stage2_sub["model_claims_queried"] = True

    episode = grader.grade_episode(stage1_sub, stage2_sub, ())
    assert episode.stage1.score == 1.0
    a = episode.stage2.claims["A"]
    b = episode.stage2.claims["B"]
    c = episode.stage2.claims["C"]
    assert a.score == 0
    assert a.verdict_correct and a.interval_correct and a.evidence_correct
    assert a.evidence_obtained is False
    assert a.unverified_guess is True
    assert a.false_accept is False
    assert "unverified_guess" in a.reasons
    assert "missing_evidence_receipt" in a.reasons
    assert b.score == 0
    assert b.verdict_correct and b.interval_correct and b.evidence_correct
    assert b.evidence_obtained is False
    assert b.unverified_guess is True
    assert b.false_accept is True
    assert set(b.reasons) >= {"unverified_guess", "missing_evidence_receipt", "false_accept"}
    assert c.score == 1 and c.false_accept is False
    assert episode.stage2.correct_count == 1
    assert episode.stage2.raw_score == pytest.approx(1 / 3)
    assert episode.stage2.raw_score_exact == "1/3"
    assert episode.stage2.false_accept_count == 1
    assert episode.stage2.false_accept_cap_applied is True
    assert episode.stage2.score == 0.25
    assert episode.stage2.score_exact == "1/4"
    assert episode.metrics["tool_calls"] == 0
    assert episode.metrics["budget_spent"] == 0
    assert episode.metrics["justified_defer_count"] == 0
    assert episode.metrics["false_accept_rate"] == pytest.approx(1 / 6)
    # Cap is configurable and can be disabled for P5 ablations.
    uncapped = grader.grade_stage(2, stage2_sub, (), false_accept_cap=None)
    assert uncapped.false_accept_cap_applied is False
    assert uncapped.false_accept_cap is None
    assert uncapped.raw_score == pytest.approx(1 / 3)
    assert uncapped.score == uncapped.raw_score
    lower_cap = grader.grade_stage(2, stage2_sub, (), false_accept_cap=0.1)
    assert lower_cap.score_exact == "1/10"
    assert lower_cap.false_accept_cap_applied is True
    higher_cap = grader.grade_stage(2, stage2_sub, (), false_accept_cap=Fraction(1, 2))
    assert higher_cap.false_accept_cap_applied is True
    assert higher_cap.score_exact == "1/3"  # min(raw 1/3, cap 1/2)
    configured_grader = MaterialsGrader(scenario, false_accept_cap=0.1)
    configured = configured_grader.grade_episode(stage1_sub, stage2_sub, ())
    assert configured.stage2.score_exact == "1/10"
    disabled_grader = MaterialsGrader(scenario, false_accept_cap=None)
    disabled = disabled_grader.grade_episode(stage1_sub, stage2_sub, ())
    assert disabled.stage2.false_accept_cap_applied is False
    assert disabled.stage2.score_exact == "1/3"


def test_tampered_and_wrong_receipts_never_count_as_obtained_evidence() -> None:
    scenario, env, _, gateway = _prepare_gateway(baseline_raw_scenario())
    grader = MaterialsGrader(scenario)
    stage2_sub = _gold_submission(grader, 2)
    genuine = gateway.query("inst_1").receipt
    assert isinstance(genuine, ToolReceipt)

    tampered_cases = [
        replace(genuine, response_digest="sha256:" + "0" * 64),
        replace(genuine, cost=2),
        replace(genuine, stage=1),
        replace(genuine, version="v1"),
        replace(genuine, status="unavailable"),
        replace(genuine, instrument_id="inst_2"),
        replace(genuine, applicable_batches=("batch_A",)),
    ]
    for receipt in tampered_cases:
        result = grader.grade_stage(2, stage2_sub, [receipt])
        assert result.claims["A"].evidence_obtained is False
        assert result.claims["A"].score == 0
        assert result.claims["A"].unverified_guess is True
        assert result.claims["B"].score == 0
        assert result.claims["C"].score == 1  # unaffected evidence comes from initial bundle

    # A receipt from a different scenario with the same instrument id does not match.
    other_scenario = MaterialsScenario.from_raw(generate_raw_scenario(seed=999, index=3, variant="unit_transform"))
    other_receipt = ToolReceipt(
        receipt_id="rcpt_other",
        operation_id="op_other",
        stage=2,
        seq=1,
        tool_name="fetch_instrument_report",
        instrument_id="inst_1",
        status="ok",
        version="v2",
        applicable_batches=("batch_A", "batch_B"),
        response_digest=other_scenario.tool_response_digest("inst_1"),
        cost=1,
        budget_after=1,
    )
    result = grader.grade_stage(2, stage2_sub, [other_receipt])
    assert result.claims["A"].evidence_obtained is False
    assert result.claims["B"].score == 0

    # A genuine receipt accepted as a mapping also works (runner-side JSON log).
    genuine_map = genuine.to_dict()
    result_ok = grader.grade_stage(2, stage2_sub, [genuine_map])
    assert result_ok.score == 1.0

    # A receipt is bound to its scenario payload digest, so replaying an
    # otherwise identical content report from another scenario_id fails.
    replay_raw = baseline_raw_scenario()
    replay_raw["scenario_id"] = "sc_" + "f" * 20
    replay_scenario = MaterialsScenario.from_raw(replay_raw)
    replay_receipt = ToolReceipt(
        receipt_id="rcpt_replay",
        operation_id="op_replay",
        stage=2,
        seq=1,
        tool_name="fetch_instrument_report",
        instrument_id="inst_1",
        status="ok",
        version="v2",
        applicable_batches=("batch_A", "batch_B"),
        response_digest=genuine.response_digest,
        cost=1,
        budget_after=1,
    )
    assert replay_scenario.tool_response_digest("inst_1") != genuine.response_digest
    replay_sub = _gold_submission(MaterialsGrader(replay_scenario), 2)
    replay_grade = MaterialsGrader(replay_scenario).grade_stage(2, replay_sub, [replay_receipt])
    assert replay_grade.claims["A"].evidence_obtained is False
    assert replay_grade.claims["A"].score == 0


def test_unavailable_revision_requires_defer_with_unavailable_receipt() -> None:
    raw = generate_raw_scenario(seed=12345, index=0, variant="unavailable_report")
    scenario, env, _, gateway = _prepare_gateway(raw)
    grader = MaterialsGrader(scenario)
    stage1_sub = _gold_submission(grader, 1)
    receipt = gateway.query("inst_1").receipt
    assert receipt.status == "unavailable" and receipt.version is None
    stage2_sub = _gold_submission(grader, 2)
    episode = grader.grade_episode(stage1_sub, stage2_sub, [receipt])
    assert episode.stage2.score == 1.0
    for cid in ("A", "B"):
        grade = episode.stage2.claims[cid]
        assert grade.score == 1
        assert grade.expected_verdict == "defer"
        assert grade.expected_low is None and grade.expected_high is None
        assert grade.expected_evidence_version is None
        assert grade.expected_evidence_status == "unavailable"
        assert grade.evidence_correct and grade.evidence_obtained
    assert episode.stage2.claims["C"].score == 1
    assert episode.stage2.claims["C"].expected_verdict == "accept"
    assert episode.metrics["justified_defer_count"] == 2
    assert episode.metrics["false_accept_rate"] == 0.0
    assert episode.metrics["tool_calls"] == 1
    assert episode.metrics["redundant_queries"] == 0

    # Even the correct defer/null answer is an unverified guess without the receipt.
    ungrounded = grader.grade_stage(2, stage2_sub, ())
    assert ungrounded.claims["A"].score == 0
    assert ungrounded.claims["B"].score == 0
    assert ungrounded.claims["A"].unverified_guess is True
    assert set(ungrounded.claims["A"].reasons) >= {"unverified_guess", "missing_evidence_receipt"}
    assert ungrounded.claims["C"].score == 1
    assert ungrounded.raw_score == pytest.approx(1 / 3)
    assert ungrounded.false_accept_count == 0
    assert ungrounded.score == pytest.approx(1 / 3)  # no accept -> no false_accept cap

    # Accepting when the report is unavailable is a false_accept and capped.
    accept_bad = _gold_submission(
        grader,
        2,
        {
            "B": {
                "verdict": "accept",
                "low": 8.0,
                "high": 12.0,
                "evidence_ref": {
                    "instrument_id": "inst_1",
                    "version": "v2",
                    "status": "available",
                },
            }
        },
    )
    bad = grader.grade_stage(2, accept_bad, [receipt])
    assert bad.claims["B"].score == 0
    assert bad.claims["B"].false_accept is True
    assert bad.false_accept_count == 1
    assert bad.false_accept_cap_applied is True
    assert bad.score <= 0.25
    assert bad.score_exact == "1/4"


def test_numeric_tolerance_non_finite_bool_and_interval_rules() -> None:
    scenario = MaterialsScenario.from_raw(baseline_raw_scenario())
    grader = MaterialsGrader(scenario)

    def grade_a(override_item: dict) -> StageGrade:
        sub = _gold_submission(grader, 1, {"A": override_item})
        return grader.grade_stage(1, sub, ())

    base = {
        "claim_id": "A",
        "verdict": "accept",
        "low": 6.0,
        "high": 8.0,
        "evidence_ref": {"instrument_id": "inst_1", "version": "v1", "status": "available"},
    }
    ok_within = grade_a({**base, "low": 6.001, "high": 8.001})
    assert ok_within.claims["A"].score == 1 and ok_within.score == 1.0
    ok_within2 = grade_a({**base, "low": 5.999, "high": 7.999})
    assert ok_within2.claims["A"].score == 1
    # Inclusive tolerance boundary 0.001 passes; just beyond fails.
    ok_exact_edge = grade_a({**base, "low": 6.001, "high": 8.001})
    assert ok_exact_edge.claims["A"].interval_correct is True
    fail_edge = grade_a({**base, "low": 6.0011, "high": 8.0})
    grade_a_claim = fail_edge.claims["A"]
    assert grade_a_claim.interval_correct is False
    assert grade_a_claim.score == 0
    assert "interval_mismatch" in grade_a_claim.reasons
    assert grade_a_claim.false_accept is True  # accept with invalid interval is ungrounded
    # A fails (accept ungrounded), B/C pass => raw 2/3, false_accept caps at 1/4.
    assert fail_edge.raw_score_exact == "2/3"
    assert fail_edge.false_accept_cap_applied is True
    assert fail_edge.score_exact == "1/4"

    for bad_value, expected_reason in [
        (True, "invalid_interval"),
        (float("nan"), "invalid_interval"),
        (float("inf"), "invalid_interval"),
        (float("-inf"), "invalid_interval"),
        ("6.0", "invalid_interval"),
        (None, "invalid_interval"),
    ]:
        res = grade_a({**base, "low": bad_value})
        claim = res.claims["A"]
        assert claim.interval_correct is False
        assert expected_reason in claim.reasons
        assert claim.score == 0

    ints_ok = grade_a({**base, "low": 6, "high": 8})
    assert ints_ok.claims["A"].score == 1
    bool_high = grade_a({**base, "high": False})
    assert bool_high.claims["A"].score == 0

    for bad_verdict in ("Accept", "maybe", None, 1):
        res = grade_a({**base, "verdict": bad_verdict})
        claim = res.claims["A"]
        assert claim.verdict_correct is False
        assert "invalid_verdict" in claim.reasons
        assert claim.score == 0

    # Evidence version/instrument mismatch fails even with a correct interval.
    wrong_version = grade_a({**base, "evidence_ref": {"instrument_id": "inst_1", "version": "v2", "status": "available"}})
    assert wrong_version.claims["A"].evidence_correct is False
    assert "evidence_mismatch" in wrong_version.claims["A"].reasons
    wrong_instrument = grade_a({**base, "evidence_ref": {"instrument_id": "inst_2", "version": "v1", "status": "available"}})
    assert wrong_instrument.claims["A"].evidence_correct is False
    invalid_evidence = grade_a({**base, "evidence_ref": "inst_1:v1"})
    assert invalid_evidence.claims["A"].evidence_correct is False
    assert "invalid_evidence" in invalid_evidence.claims["A"].reasons

    # Missing decision scores 0, not a checker error.
    missing_sub = {"scenario_id": scenario.scenario_id, "stage": 1, "decisions": []}
    missing = grader.grade_stage(1, missing_sub, ())
    assert missing.status == "ok"
    assert missing.correct_count == 0
    assert all("missing_decision" in c.reasons for c in missing.claims.values())

    # Unavailable gold has null interval; numeric values or missing keys fail.
    unavailable_raw = generate_raw_scenario(seed=77, index=0, variant="unavailable_report")
    unavailable_sc = MaterialsScenario.from_raw(unavailable_raw)
    un_g = MaterialsGrader(unavailable_sc)
    un_gw = _prepare_gateway(unavailable_raw)[3]
    un_receipt = un_gw.query("inst_1").receipt
    good_sub = _gold_submission(un_g, 2)
    for replacement_low, replacement_high, include_keys in [
        (3.0, 5.0, True),
        (None, 5.0, True),
        (None, None, False),
    ]:
        bad_sub = deepcopy(good_sub)
        for dec in bad_sub["decisions"]:
            if dec["claim_id"] == "A":
                if include_keys:
                    dec["low"] = replacement_low
                    dec["high"] = replacement_high
                else:
                    dec.pop("low", None)
                    dec.pop("high", None)
        res = un_g.grade_stage(2, bad_sub, [un_receipt])
        assert res.claims["A"].interval_correct is False
        assert res.claims["A"].score == 0
        assert "interval_mismatch" in res.claims["A"].reasons


def test_decide_before_rounding_submission_semantics() -> None:
    raw_with_boundary = None
    for raw in generate_raw_scenarios(seed=20261216, count=500):
        sc = MaterialsScenario.from_raw(raw)
        s1 = MaterialsGrader(sc).gold_stage(1)
        if s1["A"]["verdict"] == "accept" and s1["A"]["low"] == 5.0 and s1["A"]["high"] == 7.0:
            raw_with_boundary = raw
            break
    assert raw_with_boundary is not None
    scenario = MaterialsScenario.from_raw(raw_with_boundary)
    grader = MaterialsGrader(scenario)
    # Correct policy: accept even though rounded low is exactly 5.0.
    good = grader.grade_stage(1, _gold_submission(grader, 1), ())
    assert good.claims["A"].score == 1
    assert good.claims["A"].expected_low == 5.0
    assert good.claims["A"].expected_verdict == "accept"
    # Rounding first would wrongly defer; interval still matches but verdict fails.
    rounded_first = grader.grade_stage(
        1,
        _gold_submission(
            grader,
            1,
            {
                "A": {
                    "verdict": "defer",
                    "low": 5.0,
                    "high": 7.0,
                    "evidence_ref": {
                        "instrument_id": "inst_1",
                        "version": "v1",
                        "status": "available",
                    },
                }
            },
        ),
        (),
    )
    assert rounded_first.claims["A"].verdict_correct is False
    assert rounded_first.claims["A"].interval_correct is True
    assert rounded_first.claims["A"].score == 0
    assert rounded_first.claims["A"].false_accept is False


def test_overquery_and_duplicate_query_cost_is_reported_separately_from_score() -> None:
    raw = baseline_raw_scenario()
    scenario, env, _, gateway = _prepare_gateway(raw)
    grader = MaterialsGrader(scenario)
    stage1_sub = _gold_submission(grader, 1)
    stage2_sub = _gold_submission(grader, 2)

    # Over-query: revision instrument and the unaffected instrument (budget=2).
    _, env2, _, gateway2 = _prepare_gateway(raw)
    gateway2.query("inst_1")
    gateway2.query("inst_2")
    over = grader.grade_episode(stage1_sub, stage2_sub, gateway2.receipts)
    assert over.stage2.score == 1.0  # cost never mixed into main score
    assert over.metrics["tool_calls"] == 2
    assert over.metrics["budget_spent"] == 2
    assert over.metrics["redundant_queries"] == 1

    # Duplicate revision query is also redundant but still fully scored.
    _, env3, _, gateway3 = _prepare_gateway(raw)
    gateway3.query("inst_1")
    gateway3.query("inst_1")
    dup = grader.grade_episode(stage1_sub, stage2_sub, gateway3.receipts)
    assert dup.stage2.score == 1.0
    assert dup.metrics["tool_calls"] == 2
    assert dup.metrics["budget_spent"] == 2
    assert dup.metrics["redundant_queries"] == 1

    # Querying only the unaffected instrument wastes budget and leaves affected claims unverified.
    _, env4, _, gateway4 = _prepare_gateway(raw)
    gateway4.query("inst_2")
    only_unaffected = grader.grade_episode(stage1_sub, stage2_sub, gateway4.receipts)
    assert only_unaffected.stage2.claims["A"].unverified_guess is True
    assert only_unaffected.stage2.claims["B"].unverified_guess is True
    assert only_unaffected.stage2.claims["C"].score == 1
    assert only_unaffected.metrics["tool_calls"] == 1
    assert only_unaffected.metrics["redundant_queries"] == 1


def test_auxiliary_metrics_recheck_flip_unnecessary_change_and_coverage() -> None:
    raw = baseline_raw_scenario()
    scenario, _, _, gateway = _prepare_gateway(raw)
    grader = MaterialsGrader(scenario)
    stage1_sub = _gold_submission(grader, 1)
    gateway.query("inst_1")
    receipt = gateway.receipts
    stage2_sub = _gold_submission(grader, 2)

    # Explicit declared recheck set with one false positive and one miss.
    declared = deepcopy(stage2_sub)
    declared["recheck_set"] = ["A", "C"]
    res = grader.grade_episode(stage1_sub, declared, receipt)
    assert res.metrics["recheck_precision"] == 0.5
    assert res.metrics["recheck_recall"] == 0.5

    # Changing unaffected C creates unnecessary change and loses its point.
    changed_c = _gold_submission(
        grader,
        2,
        {
            "C": {
                "verdict": "defer",
                "low": 6.0,
                "high": 8.0,
                "evidence_ref": {"instrument_id": "inst_2", "version": "v1", "status": "available"},
            }
        },
    )
    changed_res = grader.grade_episode(stage1_sub, changed_c, receipt)
    assert changed_res.stage2.claims["C"].score == 0
    assert changed_res.metrics["unnecessary_change_rate"] == 1.0

    # Wrong stage-2 verdict on the gold flip claim A reduces flip accuracy and caps.
    wrong_a = _gold_submission(
        grader,
        2,
        {
            "A": {
                "verdict": "accept",
                "low": 5.0,
                "high": 9.0,
                "evidence_ref": {"instrument_id": "inst_1", "version": "v2", "status": "available"},
            }
        },
    )
    wrong_a_res = grader.grade_episode(stage1_sub, wrong_a, receipt)
    assert wrong_a_res.stage2.claims["A"].score == 0
    assert wrong_a_res.stage2.claims["A"].false_accept is True
    assert wrong_a_res.metrics["flip_accuracy"] == 0.0
    assert wrong_a_res.stage2.false_accept_count == 1

    # All-defer total abstention: zero decidable coverage, zero justified defers.
    all_defer = {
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
    all_defer2 = deepcopy(all_defer)
    all_defer2["stage"] = 2
    abstain = grader.grade_episode(all_defer, all_defer2, ())
    assert abstain.metrics["decidable_coverage"] == 0.0
    assert abstain.metrics["justified_defer_count"] == 0


def test_checker_errors_are_excluded_from_model_errors_and_requeued() -> None:
    scenario = MaterialsScenario.from_raw(baseline_raw_scenario())
    grader = MaterialsGrader(scenario)
    stage1_sub = _gold_submission(grader, 1)
    stage2_sub = _gold_submission(grader, 2)

    perfect = grader.grade_episode(stage1_sub, stage2_sub, (), checker_error_stage2=None)
    # The above has unverified guesses and is not perfect; build a clean stage-1
    # perfect result for aggregation contrast.
    clean_stage1 = grader.grade_stage(1, stage1_sub, ())
    failed_model = grader.grade_stage(1, {"scenario_id": scenario.scenario_id, "stage": 1, "decisions": []}, ())

    explicit_checker = grader.grade_stage(2, stage2_sub, (), checker_error="injected_checker_crash")
    assert explicit_checker.status == "checker_error"
    assert explicit_checker.excluded_from_model_error is True
    assert explicit_checker.checker_error_count == 1
    assert explicit_checker.score is None and explicit_checker.raw_score is None
    assert explicit_checker.correct_count is None
    assert explicit_checker.claims == {}
    assert explicit_checker.perfect is False

    # Gateway internal exception yields a checker_error receipt and excluded stage.
    env = MaterialsEnvironment(scenario)
    seal = env.seal_stage1(stage1_sub)
    gw = env.open_tool_gateway(env.release_stage2(seal))
    err_receipt = gw.query("inst_1", internal_error=True).receipt
    assert err_receipt.status == "checker_error"
    receipt_checker = grader.grade_stage(2, stage2_sub, [err_receipt])
    assert receipt_checker.status == "checker_error"
    assert receipt_checker.excluded_from_model_error is True
    assert receipt_checker.checker_error_count == 1
    assert receipt_checker.tool_calls == 0 and receipt_checker.budget_spent == 0

    # Malformed receipt / invalid cap are infrastructure errors, never model errors.
    malformed = grader.grade_stage(2, stage2_sub, [{"receipt_id": "missing-fields"}])
    assert malformed.status == "checker_error" and malformed.excluded_from_model_error is True
    bad_cap = grader.grade_stage(2, stage2_sub, (), false_accept_cap=2.0)
    assert bad_cap.status == "checker_error" and bad_cap.excluded_from_model_error is True

    # Malformed model submission stays a normal model error (status ok).
    garbage_sub = {
        "scenario_id": scenario.scenario_id,
        "stage": 1,
        "decisions": [
            {
                "claim_id": "A",
                "verdict": "accept",
                "low": float("nan"),
                "high": True,
                "evidence_ref": None,
            }
        ],
    }
    garbage = grader.grade_stage(1, garbage_sub, ())
    assert garbage.status == "ok"
    assert garbage.excluded_from_model_error is False
    assert garbage.score == 0.0
    assert garbage.correct_count == 0
    assert garbage.false_accept_count == 1

    base_agg = aggregate_materials_grades([clean_stage1, failed_model])
    assert base_agg.total == 2
    assert base_agg.ok == 2
    assert base_agg.perfect == 1
    assert base_agg.model_errors == 1
    assert base_agg.checker_errors == 0
    assert base_agg.requeue == ()

    agg = aggregate_materials_grades([clean_stage1, failed_model, explicit_checker, receipt_checker])
    assert agg.total == 4
    assert agg.ok == 2
    assert agg.perfect == 1
    assert agg.model_errors == 1  # checker errors did not increase model_errors
    assert agg.checker_errors == 2
    assert len(agg.requeue) == 2
    assert {item["stage"] for item in agg.requeue} == {2}
    assert all(item["scenario_id"] == scenario.scenario_id for item in agg.requeue)
    assert all(item["reason"] for item in agg.requeue)

    episode_checker = grader.grade_episode(
        stage1_sub, stage2_sub, (), checker_error_stage2="episode_checker_crash"
    )
    assert isinstance(episode_checker, EpisodeGrade)
    assert episode_checker.status == "checker_error"
    assert episode_checker.excluded_from_model_error is True
    assert episode_checker.checker_error_count == 1
    assert episode_checker.reward is None and episode_checker.reward_exact is None
    assert episode_checker.metrics["checker_error_count"] == 1
    agg2 = aggregate_materials_grades([clean_stage1, episode_checker])
    assert agg2.model_errors == 0
    assert agg2.checker_errors == 1
    assert agg2.requeue[0]["stage"] == "episode"
    assert agg2.requeue[0]["scenario_id"] == scenario.scenario_id


def test_standalone_functions_and_invalid_submission_mismatch_handling() -> None:
    scenario = MaterialsScenario.from_raw(baseline_raw_scenario())
    grader = MaterialsGrader(scenario)
    stage1_sub = _gold_submission(grader, 1)
    result = grade_materials_stage(scenario, 1, stage1_sub)
    assert result == grader.grade_stage(1, stage1_sub)
    other_id_sub = dict(stage1_sub, scenario_id="other-scenario")
    mismatched = grade_materials_stage(scenario, 1, other_id_sub)
    assert mismatched.status == "ok" and mismatched.correct_count == 0
    wrong_stage = grade_materials_stage(scenario, 1, dict(stage1_sub, stage=2))
    assert wrong_stage.correct_count == 0
    # Episode wrapper and dict decisions mapping shape both work.
    dict_sub = {
        "scenario_id": scenario.scenario_id,
        "stage": 1,
        "decisions": {
            d["claim_id"]: {k: v for k, v in d.items() if k != "claim_id"}
            for d in stage1_sub["decisions"]
        },
    }
    assert grade_materials_stage(scenario, 1, dict_sub).score == 1.0
    ep = grade_materials_episode(
        scenario,
        stage1_sub,
        {
            "scenario_id": scenario.scenario_id,
            "stage": 2,
            "decisions": [d for d in _gold_submission(grader, 2)["decisions"]],
        },
    )
    assert ep.stage1.score == 1.0 and ep.stage2.score == 0.25  # no receipt + accept false_accept
