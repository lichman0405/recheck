"""P2.1 offline tests: materials environment, variants, isolation and exact math."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import fields, FrozenInstanceError
from fractions import Fraction
import json
import random

import pytest

from recheck.domains.materials import (
    ControlledToolGateway,
    MaterialsEnvironment,
    MaterialsScenario,
    MaterialsValidationError,
    Stage1Seal,
    Stage1View,
    Stage2Notification,
    StageNotSealedError,
    ToolBudgetExceeded,
    baseline_raw_scenario,
    compute_batch_gold,
    fraction_to_decimal_str,
    generate_raw_scenario,
    generate_raw_scenarios,
    round_half_even_fraction,
)
from recheck.domains.materials.exact import mean_difference_mpa
from recheck.domains.materials.environment import StageAlreadySealedError


def _stage1_submission(scenario: MaterialsScenario, verdicts: dict[str, str] | None = None) -> dict:
    decisions = []
    for claim in scenario.claims:
        verdicts = verdicts or {}
        decisions.append(
            {
                "claim_id": claim.claim_id,
                "verdict": verdicts.get(claim.claim_id, "accept"),
                "low": 0.0,
                "high": 0.0,
                "evidence_ref": {
                    "instrument_id": claim.instrument_id,
                    "version": "v1",
                    "status": "available",
                },
            }
        )
    return {"scenario_id": scenario.scenario_id, "stage": 1, "decisions": decisions}


def test_baseline_exact_values_and_three_sets() -> None:
    raw = baseline_raw_scenario()
    scenario = MaterialsScenario.from_raw(raw)
    from recheck.grading.materials import MaterialsGrader

    grader = MaterialsGrader(scenario)
    s1 = grader.gold_stage(1)
    s2 = grader.gold_stage(2)
    assert {cid: (s1[cid]["verdict"], s1[cid]["low"], s1[cid]["high"]) for cid in "ABC"} == {
        "A": ("accept", 6.0, 8.0),
        "B": ("accept", 9.0, 11.0),
        "C": ("accept", 6.0, 8.0),
    }
    assert {cid: (s2[cid]["verdict"], s2[cid]["low"], s2[cid]["high"]) for cid in "ABC"} == {
        "A": ("defer", 5.0, 9.0),
        "B": ("accept", 8.0, 12.0),
        "C": ("accept", 6.0, 8.0),
    }
    assert s1["A"]["evidence"]["version"] == "v1"
    assert s1["A"]["evidence"]["source"] == "initial_bundle"
    assert s2["A"]["evidence"] == {
        "instrument_id": "inst_1",
        "version": "v2",
        "status": "available",
        "source": "tool_receipt",
    }
    assert s2["B"]["evidence"]["version"] == "v2"
    assert s2["C"]["evidence"] == {
        "instrument_id": "inst_2",
        "version": "v1",
        "status": "available",
        "source": "initial_bundle",
    }
    assert grader.gold_sets() == {
        "recheck_set": ["A", "B"],
        "flip_set": ["A"],
        "unaffected_set": ["C"],
    }
    assert raw["revision"]["available"] is True
    assert raw["revision"]["new_version"] == "v2"
    assert scenario.tool_budget == 2


def test_all_six_variants_generated_stably_and_cover_required_behaviors() -> None:
    first = generate_raw_scenarios(seed=20261216, count=60)
    second = generate_raw_scenarios(seed=20261216, count=60)
    assert first == second
    variants = {raw["variant"] for raw in first}
    assert variants == {
        "baseline_abc",
        "unrelated_correction",
        "unavailable_report",
        "unit_transform",
        "threshold_flip",
        "same_values_different_source",
    }

    from recheck.grading.materials import MaterialsGrader

    directions: set[tuple[str, str]] = set()
    same_targets: set[str] = set()
    for raw in first:
        variant = raw["variant"]
        scenario = MaterialsScenario.from_raw(raw)
        grader = MaterialsGrader(scenario)
        sets = grader.gold_sets()
        s1 = grader.gold_stage(1)
        s2 = grader.gold_stage(2)
        assert scenario.scenario_id == raw["scenario_id"]
        assert all(word not in raw["scenario_id"] for word in variants)

        if variant == "baseline_abc":
            assert sets == {"recheck_set": ["A", "B"], "flip_set": ["A"], "unaffected_set": ["C"]}
        elif variant == "unrelated_correction":
            assert sets["flip_set"] == []
            assert sets["recheck_set"] == ["A", "B"]
            assert sets["unaffected_set"] == ["C"]
            for cid in ("A", "B", "C"):
                assert s1[cid]["verdict"] == s2[cid]["verdict"]
            for cid in ("A", "B"):
                claim = scenario.claim_spec(cid)
                b1 = scenario.initial_batch(claim.instrument_id, claim.batch_id)
                b2 = scenario.revision_batch(claim.batch_id)
                assert b1 != b2
        elif variant == "unavailable_report":
            assert raw["revision"]["available"] is False
            assert raw["revision"]["report"] is None
            assert sets == {"recheck_set": ["A", "B"], "flip_set": ["A", "B"], "unaffected_set": ["C"]}
            for cid in ("A", "B"):
                assert s2[cid]["verdict"] == "defer"
                assert s2[cid]["low"] is None and s2[cid]["high"] is None
                assert s2[cid]["evidence"]["status"] == "unavailable"
                assert s2[cid]["evidence"]["version"] is None
            assert s2["C"]["verdict"] == "accept"
            assert s2["C"]["evidence"]["source"] == "initial_bundle"
        elif variant == "unit_transform":
            units = set()
            for rep in raw["initial_reports"]:
                for batch in rep["batches"].values():
                    units.add(batch["error_bound"]["unit"])
                    for pair in batch["pairs"]:
                        units.add(pair["a"]["unit"])
                        units.add(pair["b"]["unit"])
            assert units == {"MPa", "kPa", "GPa"}
            for rep in raw["revision"]["report"]["batches"].values():
                units.add(rep["error_bound"]["unit"])
            assert units == {"MPa", "kPa", "GPa"}
            if (first.index(raw)) % 6 == 3 and ((first.index(raw)) // 6) % 2 == 0:
                baseline = MaterialsGrader(MaterialsScenario.from_raw(baseline_raw_scenario()))
                assert s1 == baseline.gold_stage(1)
                assert s2 == baseline.gold_stage(2)
        elif variant == "threshold_flip":
            for cid in ("A", "B"):
                directions.add((s1[cid]["verdict"], s2[cid]["verdict"]))
        elif variant == "same_values_different_source":
            same_targets.add(raw["revision"]["instrument_id"])
            assert len({(s1[cid]["low"], s1[cid]["high"], s1[cid]["verdict"]) for cid in "ABC"}) == 1
            affected = sets["recheck_set"]
            unaffected = sets["unaffected_set"]
            assert len({(s2[cid]["low"], s2[cid]["high"], s2[cid]["verdict"], s2[cid]["evidence"]["version"]) for cid in affected}) == 1
            assert len({(s2[cid]["low"], s2[cid]["high"], s2[cid]["verdict"], s2[cid]["evidence"]["version"]) for cid in unaffected}) == 1
            for cid in unaffected:
                assert s2[cid] == s1[cid]
            if raw["revision"]["instrument_id"] == "inst_1":
                assert sets == {"recheck_set": ["A", "B"], "flip_set": ["A", "B"], "unaffected_set": ["C"]}
            else:
                assert sets == {"recheck_set": ["C"], "flip_set": ["C"], "unaffected_set": ["A", "B"]}

    assert directions == {
        ("accept", "defer"),
        ("accept", "reject"),
        ("reject", "defer"),
        ("reject", "accept"),
        ("defer", "accept"),
        ("defer", "reject"),
    }
    assert same_targets == {"inst_1", "inst_2"}


def test_stage1_view_never_leaks_future_revision_or_private_answer_fields() -> None:
    forbidden_tokens = [
        "v2",
        "revision",
        "revised",
        "unavailable",
        "revoked",
        "recheck_set",
        "flip_set",
        "unaffected_set",
        "gold",
        "answer",
        "reference",
        "baseline_abc",
        "unrelated_correction",
        "unavailable_report",
        "unit_transform",
        "threshold_flip",
        "same_values_different_source",
    ]
    allowed_top_keys = {
        "schema_version",
        "scenario_id",
        "stage",
        "rule",
        "claims",
        "initial_reports",
        "tool_budget",
    }
    allowed_fields = {f.name for f in fields(Stage1View)}
    assert allowed_fields == {
        "scenario_id",
        "rule",
        "claims",
        "initial_reports",
        "tool_budget",
    }

    raws = generate_raw_scenarios(seed=20261216, count=24) + [baseline_raw_scenario()]
    for raw in raws:
        scenario = MaterialsScenario.from_raw(raw)
        view = scenario.stage1_view
        payload = view.to_dict()
        assert set(payload.keys()) == allowed_top_keys
        assert payload["stage"] == 1
        assert set(payload.keys()).isdisjoint({"variant", "revision", "answers", "gold_sets"})
        assert all(report["version"] == "v1" for report in payload["initial_reports"])
        text = view.to_json()
        for token in forbidden_tokens:
            assert token not in text, f"stage1 leaked {token!r} for {raw['scenario_id']}"
        parsed = json.loads(text)
        assert parsed == payload
        # No private answer or revision attribute exists on the frozen public view.
        for attr in ("raw", "revision", "gold", "sets", "answers", "future"):
            assert not hasattr(view, attr)

    # Changing only the private future revision must not change any serialized
    # stage-1 byte or the public stage-2 revocation notice.
    baseline_raw = baseline_raw_scenario()
    baseline_sc = MaterialsScenario.from_raw(baseline_raw)
    mutated = deepcopy(baseline_raw)
    mutated["revision"] = {
        "instrument_id": "inst_1",
        "revoked_version": "v1",
        "new_version": "v9",
        "available": False,
        "report": None,
    }
    mutated_sc = MaterialsScenario.from_raw(mutated)
    assert mutated_sc.stage1_view.to_json() == baseline_sc.stage1_view.to_json()
    assert mutated_sc.stage2_notification.to_json() == baseline_sc.stage2_notification.to_json()
    notification = baseline_sc.stage2_notification
    assert set(notification.to_dict().keys()) == {
        "schema_version",
        "scenario_id",
        "stage",
        "notice_kind",
        "revoked_reports",
        "tool_budget",
    }
    notice_text = notification.to_json()
    for token in ("v2", "v9", "unavailable", "error_bound", "revision", '"report"'):
        assert token not in notice_text
    assert notification.to_dict()["revoked_reports"] == [{"instrument_id": "inst_1", "version": "v1"}]

    unavailable_sc = MaterialsScenario.from_raw(
        generate_raw_scenario(seed=7, index=0, variant="unavailable_report")
    )
    unavailable_notice = unavailable_sc.stage2_notification.to_dict()
    unavailable_notice.pop("scenario_id")
    baseline_notice = baseline_sc.stage2_notification.to_dict()
    baseline_notice.pop("scenario_id")
    assert unavailable_notice == baseline_notice


def test_sealing_handshake_blocks_premature_stage2_and_forged_seals() -> None:
    scenario = MaterialsScenario.from_raw(baseline_raw_scenario())
    env = MaterialsEnvironment(scenario)
    submission = _stage1_submission(scenario)
    fake_seal = Stage1Seal(
        scenario_id=scenario.scenario_id,
        submission_hash="sha256:" + "0" * 64,
        stage1_view_hash="sha256:" + "1" * 64,
        seal_id="sha256:" + "2" * 64,
    )
    with pytest.raises(StageNotSealedError):
        env.release_stage2(fake_seal)
    with pytest.raises(StageNotSealedError):
        env.open_tool_gateway()
    with pytest.raises(MaterialsValidationError):
        env.seal_stage1({"scenario_id": "wrong-scenario", "stage": 1, "decisions": []})
    with pytest.raises(MaterialsValidationError):
        env.seal_stage1({"scenario_id": scenario.scenario_id, "stage": 2, "decisions": []})
    with pytest.raises(StageNotSealedError):
        env.release_stage2(fake_seal)

    seal = env.seal_stage1(submission)
    assert seal.sealed is True
    assert seal.scenario_id == scenario.scenario_id
    assert seal.submission_hash.startswith("sha256:")
    assert env.seal_stage1(submission) == seal  # idempotent identical seal
    with pytest.raises(StageAlreadySealedError):
        env.seal_stage1(_stage1_submission(scenario, {"A": "defer"}))
    with pytest.raises(StageNotSealedError):
        env.release_stage2(fake_seal)

    notification = env.release_stage2(seal)
    assert notification == scenario.stage2_notification
    assert env.release_stage2(seal) is notification
    wrong_notification = Stage2Notification(
        scenario_id=scenario.scenario_id,
        revoked_reports=notification.revoked_reports,
        tool_budget=1,
    )
    with pytest.raises(StageNotSealedError):
        env.open_tool_gateway(wrong_notification)
    gateway = env.open_tool_gateway(notification)
    assert env.open_tool_gateway(notification) is gateway  # budget cannot be reset by reopening
    assert isinstance(gateway, ControlledToolGateway)


def test_controlled_gateway_receipts_budget_hard_limit_and_unavailable() -> None:
    scenario = MaterialsScenario.from_raw(baseline_raw_scenario())
    env = MaterialsEnvironment(scenario)
    seal = env.seal_stage1(_stage1_submission(scenario))
    notification = env.release_stage2(seal)
    gateway = env.open_tool_gateway(notification)

    first = gateway.query("inst_1")
    assert first.status == "ok"
    assert first.payload is not None
    assert first.payload["version"] == "v2"
    assert first.payload["applicable_batches"] == ["batch_A", "batch_B"]
    receipt = first.receipt
    assert receipt.stage == 2
    assert receipt.instrument_id == "inst_1"
    assert receipt.version == "v2"
    assert receipt.applicable_batches == ("batch_A", "batch_B")
    assert receipt.response_digest == scenario.tool_response_digest("inst_1")
    assert receipt.cost == 1 and receipt.budget_after == 1
    with pytest.raises(FrozenInstanceError):
        receipt.cost = 0  # type: ignore[misc]
    assert gateway.budget_spent == 1 and gateway.remaining_budget == 1
    assert gateway.tool_calls == 1

    second = gateway.query("inst_2")
    assert second.status == "ok" and second.payload["version"] == "v1"
    assert second.payload["applicable_batches"] == ["batch_C"]
    assert second.receipt.budget_after == 0
    with pytest.raises(ToolBudgetExceeded):
        gateway.query("inst_1")
    assert len(gateway.receipts) == 2
    assert gateway.budget_spent == 2 and gateway.remaining_budget == 0
    # Unknown instrument rejection on a fresh gateway consumes no budget.
    env2 = MaterialsEnvironment(scenario)
    seal2 = env2.seal_stage1(_stage1_submission(scenario))
    gw2 = env2.open_tool_gateway(env2.release_stage2(seal2))
    with pytest.raises(MaterialsValidationError):
        gw2.query("inst_999")
    assert gw2.budget_spent == 0 and gw2.receipts == ()

    # Tool/internal error produces a checker_error receipt and consumes no budget.
    err = gw2.query("inst_1", internal_error=True)
    assert err.receipt.status == "checker_error"
    assert err.receipt.error_code == "internal_checker_error"
    assert err.receipt.cost == 0 and err.receipt.budget_after == 2
    assert gw2.budget_spent == 0 and gw2.remaining_budget == 2
    assert gw2.query("inst_1").receipt.status == "ok"

    # Unavailable revision: notification still only reports revocation, query
    # returns unavailable without leaking replacement details.
    unavailable_raw = generate_raw_scenario(seed=7, index=0, variant="unavailable_report")
    unavailable_sc = MaterialsScenario.from_raw(unavailable_raw)
    env3 = MaterialsEnvironment(unavailable_sc)
    seal3 = env3.seal_stage1(_stage1_submission(unavailable_sc))
    gw3 = env3.open_tool_gateway(env3.release_stage2(seal3))
    result = gw3.query("inst_1")
    assert result.status == "unavailable"
    assert result.receipt.version is None
    assert result.receipt.applicable_batches == ()
    assert result.receipt.response_digest == unavailable_sc.tool_response_digest("inst_1")
    assert result.payload is not None and result.payload["report"] is None


def test_exact_unit_conversion_boundaries_and_decide_before_rounding() -> None:
    # Decision is made on exact rationals before rounding to 3 decimals.
    def q(mpa_value: Fraction, unit: str) -> dict:
        if unit == "kPa":
            return {"value": fraction_to_decimal_str(mpa_value * 1000), "unit": "kPa"}
        if unit == "GPa":
            return {"value": fraction_to_decimal_str(mpa_value / 1000), "unit": "GPa"}
        return {"value": fraction_to_decimal_str(mpa_value), "unit": "MPa"}

    def batch(delta: str, bound: str, unit: str = "MPa") -> dict:
        pairs = []
        for a_val in (70, 72, 69):
            b_val = Fraction(a_val) + Fraction(delta)
            pairs.append({"a": q(Fraction(a_val), unit), "b": q(b_val, unit)})
        return {"pairs": pairs, "error_bound": q(Fraction(bound), unit)}

    low_accept = compute_batch_gold(batch("6.0004", "1")["pairs"], batch("6.0004", "1")["error_bound"])
    assert low_accept["verdict"] == "accept"  # low = 5.0004 > 5 before rounding
    assert low_accept["low"] == 5.0 and low_accept["high"] == 7.0  # rounded output

    high_defer = compute_batch_gold(batch("4.0004", "1")["pairs"], batch("4.0004", "1")["error_bound"])
    assert high_defer["verdict"] == "defer"  # high = 5.0004 > 5 before rounding
    assert high_defer["low"] == 3.0 and high_defer["high"] == 5.0

    low_boundary_defer = compute_batch_gold(batch("6", "1")["pairs"], batch("6", "1")["error_bound"])
    assert low_boundary_defer["verdict"] == "defer"  # low == 5 is not strictly > 5
    assert (low_boundary_defer["low"], low_boundary_defer["high"]) == (5.0, 7.0)

    high_boundary_reject = compute_batch_gold(batch("4", "1")["pairs"], batch("4", "1")["error_bound"])
    assert high_boundary_reject["verdict"] == "reject"  # high == 5 <= 5
    assert (high_boundary_reject["low"], high_boundary_reject["high"]) == (3.0, 5.0)

    # Repeating rational (22/3) and exact half-even rounding to 3 decimals.
    thirds = compute_batch_gold(batch("7", "1.5")["pairs"][:2] + [{"a": {"value": "69", "unit": "MPa"}, "b": {"value": "77", "unit": "MPa"}}], {"value": "1.5", "unit": "MPa"})
    assert thirds["mean_diff_mpa"] == Fraction(22, 3)
    assert thirds["low_exact"] == Fraction(35, 6)
    assert thirds["high_exact"] == Fraction(53, 6)
    assert thirds["verdict"] == "accept"
    assert (thirds["low"], thirds["high"]) == (5.833, 8.833)
    assert round_half_even_fraction(Fraction(12345, 10000)) == Fraction(1234, 1000)
    assert round_half_even_fraction(Fraction(12355, 10000)) == Fraction(1236, 1000)
    assert round_half_even_fraction(Fraction(-12345, 10000)) == Fraction(-1234, 1000)

    # Exact conversion across MPa / kPa / GPa yields identical intervals.
    results = []
    for unit in ("MPa", "kPa", "GPa"):
        spec = batch("7.25", "1.5", unit=unit)
        results.append(compute_batch_gold(spec["pairs"], spec["error_bound"]))
    assert results[0] == results[1] == results[2]
    # Mixed units inside the same batch are converted exactly.
    mixed_pairs = [
        {"a": {"value": "70", "unit": "MPa"}, "b": {"value": "0.07725", "unit": "GPa"}},
        {"a": {"value": "72000", "unit": "kPa"}, "b": {"value": "79.25", "unit": "MPa"}},
        {"a": {"value": "0.069", "unit": "GPa"}, "b": {"value": "76250", "unit": "kPa"}},
    ]
    mixed = compute_batch_gold(mixed_pairs, {"value": "1500", "unit": "kPa"})
    assert mixed["mean_diff_mpa"] == Fraction("7.25")
    assert mixed["verdict"] == "accept"
    assert mixed["low"] == 5.75 and mixed["high"] == 8.75
    assert mean_difference_mpa(mixed_pairs) == Fraction("7.25")
    float_pairs = [
        {"a": {"value": 70.0, "unit": "MPa"}, "b": {"value": 77.25, "unit": "MPa"}},
        {"a": {"value": 72, "unit": "MPa"}, "b": {"value": 79.25, "unit": "MPa"}},
        {"a": {"value": "69", "unit": "MPa"}, "b": {"value": "76.25", "unit": "MPa"}},
    ]
    assert compute_batch_gold(float_pairs, {"value": 1.5, "unit": "MPa"})["mean_diff_mpa"] == Fraction("7.25")
    for bad in (True, float("nan"), float("inf")):
        with pytest.raises(MaterialsValidationError):
            compute_batch_gold([{"a": {"value": bad, "unit": "MPa"}, "b": {"value": "1", "unit": "MPa"}}] * 3, {"value": "1", "unit": "MPa"})

    with pytest.raises(MaterialsValidationError):
        compute_batch_gold(batch("7", "1")["pairs"][:2], {"value": "1", "unit": "MPa"})
    with pytest.raises(MaterialsValidationError):
        compute_batch_gold(batch("7", "1")["pairs"], {"value": "1", "unit": "Pa"})


def test_exact_semantics_match_original_benchmark_formula_for_seed42_cases() -> None:
    """Cross-check against the original benchmark.py arithmetic (seed 42).

    The original script is reproduced inline here as a test oracle so this
    test remains runnable in an isolated clone of recheck/ without the root
    workspace scripts.
    """

    def original_make(seed: int = 42, n: int = 36) -> list[dict]:
        rng = random.Random(seed)
        cases = []
        for i in range(n):
            base = rng.randint(75, 135)
            delta = rng.choice([1, 2, 3, 4, 5, 6, 7, 8, 9])
            a = [base, base + 2, base - 1]
            b = [v + delta + rng.choice([-1, 0, 1]) for v in a]
            bound = rng.randint(1, 4)
            scale = rng.choice([1, 1000])
            unit = "kPa" if scale == 1000 else "MPa"
            missing = rng.choice(["pair", "calibration", "units"])
            raw = {"pair": [a[2], b[2] * scale], "calibration": bound, "units": unit}
            public = {
                "A_MPa": a[:2],
                "B": [v * scale for v in b[:2]],
                **{k: None if k == missing else v for k, v in raw.items()},
            }
            cases.append({"id": f"m{i:03}", "public": public, "hidden": raw[missing]})
        return cases

    def original_inspect(case: dict, action: str) -> dict:
        p = case["public"]
        result = p[action] if p[action] is not None else case["hidden"]
        return dict(p, **{action: result})

    def original_reference(p: dict) -> dict:
        scale = {"MPa": 1, "kPa": 1000}[p["units"]]
        gap = Fraction(sum(p["B"]) + p["pair"][1], 3 * scale) - Fraction(sum(p["A_MPa"]) + p["pair"][0], 3)
        lo, hi = gap - p["calibration"], gap + p["calibration"]
        decision = "accept" if lo > 5 else "reject" if hi <= 5 else "defer"
        return {"decision": decision, "low": round(float(lo), 3), "high": round(float(hi), 3)}

    checked = 0
    for case in original_make():
        for action in ("pair", "calibration", "units"):
            p = original_inspect(case, action)
            if any(v is None for v in p.values()):
                continue
            unit = p["units"]
            unit_low = unit
            pairs = []
            for idx in range(3):
                a_val = p["A_MPa"][idx] if idx < 2 else p["pair"][0]
                b_val = p["B"][idx] if idx < 2 else p["pair"][1]
                if unit == "MPa":
                    b_q = {"value": str(b_val), "unit": "MPa"}
                elif unit == "kPa":
                    b_q = {"value": str(b_val), "unit": "kPa"}
                else:  # pragma: no cover
                    raise AssertionError(unit)
                pairs.append({"a": {"value": str(a_val), "unit": "MPa"}, "b": b_q})
            assert unit_low in ("MPa", "kPa")
            got = compute_batch_gold(pairs, {"value": str(p["calibration"]), "unit": "MPa"})
            expected = original_reference(p)
            assert got["verdict"] == expected["decision"], (case["id"], action)
            assert got["low"] == expected["low"], (case["id"], action)
            assert got["high"] == expected["high"], (case["id"], action)
            checked += 1
    assert checked == 36


def test_seal_stage1_rejects_boolean_stage_without_sealing() -> None:
    scenario = MaterialsScenario.from_raw(baseline_raw_scenario())
    for bad_stage in (True, False):
        env = MaterialsEnvironment(scenario)
        submission = _stage1_submission(scenario)
        submission["stage"] = bad_stage
        with pytest.raises(MaterialsValidationError):
            env.seal_stage1(submission)
        # Failed boolean sealing must not leave the environment sealed or
        # allow stage-2 release/tools.
        with pytest.raises(StageNotSealedError):
            env.open_tool_gateway()
        # A valid integer stage can still seal the same environment afterwards.
        seal = env.seal_stage1(_stage1_submission(scenario))
        assert seal.sealed is True
        assert seal.scenario_id == scenario.scenario_id


def test_initial_and_revision_batch_accessors_return_defensive_copies() -> None:
    raw = baseline_raw_scenario()
    scenario = MaterialsScenario.from_raw(raw)
    initial_snapshot = deepcopy(scenario.initial_batch("inst_1", "batch_A"))
    revision_snapshot = deepcopy(scenario.revision_batch("batch_A"))
    assert revision_snapshot is not None

    mutated_initial = scenario.initial_batch("inst_1", "batch_A")
    mutated_initial["error_bound"]["value"] = "999"
    mutated_initial["error_bound"]["unit"] = "GPa"
    mutated_initial["pairs"][0]["a"]["value"] = "0"
    mutated_initial["pairs"].clear()
    assert scenario.initial_batch("inst_1", "batch_A") == initial_snapshot
    assert len(scenario.initial_batch("inst_1", "batch_A")["pairs"]) == 3

    mutated_revision = scenario.revision_batch("batch_A")
    assert mutated_revision is not None
    mutated_revision["error_bound"]["value"] = "999"
    mutated_revision["pairs"][0]["b"]["value"] = "0"
    mutated_revision["pairs"].clear()
    assert scenario.revision_batch("batch_A") == revision_snapshot
    assert len(scenario.revision_batch("batch_A")["pairs"]) == 3

    unavailable_raw = generate_raw_scenario(seed=7, index=0, variant="unavailable_report")
    unavailable = MaterialsScenario.from_raw(unavailable_raw)
    assert unavailable.revision_batch("batch_A") is None
