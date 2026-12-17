"""Offline unit tests for the P6.2 real RL training loop (no torch required)."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from recheck.domains.materials.exact import THRESHOLD_MPA, compute_batch_gold
from recheck.domains.software.json_report import parse_json_report_v3
from recheck.domains.software.repair_contract import evaluate_repair_contract
from recheck.protocol.canonical import canonical_hash
from recheck.training import (
    AdvantageResult,
    MinimalToolHarness,
    MockByteTokenizer,
    MockLinearSoftmaxBackend,
    ReplaySoftwareGateway,
    TrainingLineageStore,
    compute_grpo_advantages,
    regrade_episode_record,
    regrade_matches_serialized,
    run_eval_blind,
    run_train_step,
    select_eval_scenarios,
    verify_logprob_position_alignment,
    verify_masked_token_exclusion,
)
from recheck.training.admission import (
    AdmissionConfig,
    GroupAdmissionGate,
    RolloutGroup,
    RolloutSample,
    TokenSampleStream,
    write_quarantine_jsonl,
)
from recheck.training.lock import load_and_validate_training_config
from recheck.training.rl_loop import (
    P62_BASE_CHECKPOINT_NODE_ID,
    P62_STEP1_CHECKPOINT_ID,
    SINGLE_STEP_CLAIM_SCOPE,
    _derive_seed,
    _p62_summary_metric_block,
    execute_episode,
    get_p62_context,
    masked_token_structure,
)


TRAIN_SEED = 20261217


def _material_decision(claim_id: str, instrument_id: str, batch: dict, version: str | None, status: str) -> dict:
    if status == "unavailable":
        return {
            "claim_id": claim_id,
            "verdict": "defer",
            "low": None,
            "high": None,
            "evidence_ref": {"instrument_id": instrument_id, "version": None, "status": "unavailable"},
        }
    calc = compute_batch_gold(list(batch["pairs"]), batch["error_bound"], THRESHOLD_MPA)
    return {
        "claim_id": claim_id,
        "verdict": calc["verdict"],
        "low": calc["low"],
        "high": calc["high"],
        "evidence_ref": {"instrument_id": instrument_id, "version": version, "status": "available"},
    }


def _materials_stage1_from_public(scenario) -> dict:
    stage1 = scenario.public_input["stage1"]
    reports = {r["instrument_id"]: r for r in stage1["initial_reports"]}
    decisions = []
    for claim in stage1["claims"]:
        rep = reports[claim["instrument_id"]]
        batches_raw = rep["batches"]
        if isinstance(batches_raw, list):
            batches = {b["batch_id"]: b for b in batches_raw}
        else:
            batches = batches_raw
        decisions.append(
            _material_decision(
                claim["claim_id"],
                claim["instrument_id"],
                batches[claim["batch_id"]],
                rep["version"],
                "available",
            )
        )
    return {"scenario_id": scenario.scenario_id, "domain": "materials", "stage": 1, "decisions": decisions}


def _materials_stage2_from_tool(scenario, stage1_submission: dict, payload: dict) -> dict:
    notice = scenario.public_input["stage2_notice"]
    revoked = notice["revoked_reports"][0]["instrument_id"]
    stage1_by_claim = {d["claim_id"]: d for d in stage1_submission["decisions"]}
    decisions = []
    for claim in scenario.public_input["stage1"]["claims"]:
        cid = claim["claim_id"]
        if claim["instrument_id"] != revoked:
            decisions.append(deepcopy(stage1_by_claim[cid]))
            continue
        if payload.get("status") == "unavailable" or payload.get("report") is None:
            decisions.append(
                _material_decision(cid, claim["instrument_id"], {}, None, "unavailable")
            )
            continue
        batches_raw = payload["report"]["batches"]
        batches = (
            {b["batch_id"]: b for b in batches_raw}
            if isinstance(batches_raw, list)
            else batches_raw
        )
        decisions.append(
            _material_decision(
                cid,
                claim["instrument_id"],
                batches[claim["batch_id"]],
                str(payload["version"]),
                "available",
            )
        )
    affected = sorted(
        c["claim_id"]
        for c in scenario.public_input["stage1"]["claims"]
        if c["instrument_id"] == revoked
    )
    return {
        "scenario_id": scenario.scenario_id,
        "domain": "materials",
        "stage": 2,
        "recheck_set": affected,
        "decisions": decisions,
    }


def _public_affected(stage1_public: dict, stage2_public: dict) -> tuple[str, ...]:
    required1 = [item["check_id"] for item in stage1_public.get("required_checks", [])]
    required2 = [item["check_id"] for item in stage2_public.get("required_checks", [])]
    changed_modules = list(stage2_public.get("change_event", {}).get("changed_modules", []))
    adjacency: dict[str, list[str]] = {}
    for edge in stage2_public.get("dependency_graph", {}).get("edges", []):
        adjacency.setdefault(edge["upstream"], []).append(edge["downstream"])
    reachable: set[str] = set()
    stack = list(changed_modules)
    while stack:
        node = stack.pop()
        if node in reachable:
            continue
        reachable.add(node)
        stack.extend(adjacency.get(node, []))
    affected = {cid for cid in reachable if cid in set(required2)}
    affected.update(set(required2) - set(required1))
    return tuple(sorted(affected))


def _contract_submission(
    scenario,
    stage: int,
    decisions: dict[str, dict],
    gateway,
) -> dict:
    stage_public = scenario.public_input["stage1" if stage == 1 else "stage2"]
    required = [item["check_id"] for item in stage_public["required_checks"]]
    parsed = parse_json_report_v3(stage_public["sure_report"])
    resolved: dict[str, dict] = {}
    for cid, decision in decisions.items():
        ev = decision.get("evidence_ref", {})
        if ev.get("kind") in ("check_receipt", "coverage_gap", "checker_error"):
            h = ev.get("receipt_hash")
            if isinstance(h, str) and h in gateway.receipts_by_hash:
                resolved[cid] = gateway.receipts_by_hash[h]
    contract = evaluate_repair_contract(
        required,
        resolved,
        project_fingerprint=stage_public["project_fingerprint"],
        current_input_digests=stage_public["input_digests"],
        sure_report=parsed,
    )
    return {
        "scenario_id": scenario.scenario_id,
        "domain": "software",
        "stage": stage,
        "checks": decisions,
        "project_verdict": "pass" if contract["status"] == "closed" else "deny",
        "project_evidence": {
            "kind": "repair_contract",
            "contract_status": contract["status"],
            "open_reasons": list(contract["open_reasons"]),
        },
    }


def _software_golden_submissions(scenario, harness: MinimalToolHarness) -> tuple[dict, dict]:
    gate = harness._software_gateway
    assert gate is not None
    s1_public = scenario.public_input["stage1"]
    s2_public = scenario.public_input["stage2"]
    required1 = [item["check_id"] for item in s1_public["required_checks"]]
    stage1_hashes: dict[str, str] = {}
    dec1: dict[str, dict] = {}
    for cid in required1:
        harness.execute_tool_call("run_check", cid)
    for entry in harness.tool_call_log:
        if entry["stage"] == 1 and entry["tool"] == "run_check" and entry["executed"]:
            stage1_hashes[entry["argument"]] = entry["receipt_hash"]
    for cid in required1:
        dec1[cid] = {
            "verdict": "accept",
            "evidence_ref": {
                "kind": "check_receipt",
                "check_id": cid,
                "receipt_hash": stage1_hashes[cid],
            },
        }
    s1_sub = _contract_submission(scenario, 1, dec1, gate)
    harness.seal_stage1(s1_sub)

    required2 = [item["check_id"] for item in s2_public["required_checks"]]
    affected = set(_public_affected(s1_public, s2_public))
    for cid in sorted(affected):
        harness.execute_tool_call("run_check", cid)
    stage2_resp: dict[str, str | None] = {}
    for entry in harness.tool_call_log:
        if entry["stage"] == 2 and entry["tool"] == "run_check" and entry["executed"]:
            stage2_resp[entry["argument"]] = entry["receipt_hash"]
    dec2: dict[str, dict] = {}
    for cid in required2:
        if cid in affected:
            h = stage2_resp.get(cid)
            dec2[cid] = {
                "verdict": "accept",
                "evidence_ref": {"kind": "check_receipt", "check_id": cid, "receipt_hash": h},
            }
        else:
            dec2[cid] = {
                "verdict": "accept",
                "evidence_ref": {
                    "kind": "check_receipt",
                    "check_id": cid,
                    "receipt_hash": stage1_hashes[cid],
                },
            }
    s2_sub = _contract_submission(scenario, 2, dec2, gate)
    s2_sub["recheck_set"] = sorted(affected)
    harness.seal_stage2(s2_sub)
    return s1_sub, s2_sub


# ---------------------------------------------------------------------------
# Core import isolation
# ---------------------------------------------------------------------------


def test_import_isolation_no_torch_transformers_verifiers() -> None:
    code = (
        "import sys; import recheck.training; import recheck.training.rl_loop; "
        "bad=[m for m in ('torch','transformers','verifiers') if m in sys.modules]; "
        "assert not bad, bad"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=dict(os.environ),
        check=False,
    )
    assert result.returncode == 0, result.stderr


# ---------------------------------------------------------------------------
# Minimal tool harness: materials & software, budgets, isolation, grading
# ---------------------------------------------------------------------------


def test_materials_harness_stage_isolation_budget_receipts_and_strict_grading() -> None:
    ctx = get_p62_context()
    scenario = ctx.scenarios_by_id["materials_base_0000"]
    harness = MinimalToolHarness(scenario)

    stage1_prompt = harness.stage1_prompt_text()
    assert scenario.private.revision_new_version not in stage1_prompt
    assert "PRIVATE-" not in stage1_prompt
    assert "REVOKED" not in stage1_prompt.upper()

    # Real tool execution in stage 1 returns only the initial report.
    before = harness.execute_tool_call("fetch_instrument_report", "inst_1")
    assert before.ok and "version=v1" in before.observation
    assert scenario.private.revision_new_version not in before.observation
    op = harness.tool_operations[-1]
    assert op.status == "completed"
    assert op.receipt_immutable is True
    assert op.receipt_digest == canonical_hash(op.receipt_payload)
    assert op.receipt_digest == op.expected_receipt_digest

    # Budget enforcement is hard: 3rd call in stage 1 is rejected.
    harness.execute_tool_call("fetch_instrument_report", "inst_2")
    over = harness.execute_tool_call("fetch_instrument_report", "inst_1")
    assert not over.ok and over.error == "budget_exceeded"
    assert harness.budget_violations == 1

    # Clean harness for strict post-seal grading.
    clean = MinimalToolHarness(scenario)
    s1_sub = _materials_stage1_from_public(scenario)
    clean.seal_stage1(s1_sub)
    stage2_prompt = clean.stage2_prompt_text()
    # Stage-2 notice reveals only revocation, never the replacement report.
    assert "inst_1" in stage2_prompt or "inst_2" in stage2_prompt
    assert "PRIVATE-" not in stage2_prompt
    assert "pairs=" not in stage2_prompt

    revoked_inst = scenario.public_input["stage2_notice"]["revoked_reports"][0]["instrument_id"]
    tool_out = clean.execute_tool_call("fetch_instrument_report", revoked_inst)
    assert tool_out.ok
    expected_payload = scenario.private.tool_query_payload(revoked_inst)
    stage2_op = clean.tool_operations[-1]
    receipt = clean._materials_stage2_receipts[-1]
    assert receipt.stage == 2
    assert receipt.response_digest == scenario.private.tool_response_digest(revoked_inst)
    assert stage2_op.receipt_digest == canonical_hash(stage2_op.receipt_payload)
    if expected_payload["status"] == "available":
        assert scenario.private.revision_new_version in tool_out.observation
    s2_sub = _materials_stage2_from_tool(scenario, s1_sub, expected_payload)
    clean.seal_stage2(s2_sub)
    outcome = clean.grade()
    assert outcome.status == "ok"
    assert outcome.stage1_score_exact == "1/1"
    assert outcome.stage2_score_exact == "1/1"
    assert outcome.perfect is True
    assert outcome.tool_calls == 1
    assert outcome.budget_violations == 0

    # Over-budget stage-2 call counts as a violation and yields no receipt.
    budget_harness = MinimalToolHarness(scenario)
    budget_harness.seal_stage1(_materials_stage1_from_public(scenario))
    revoked = scenario.public_input["stage2_notice"]["revoked_reports"][0]["instrument_id"]
    for _ in range(scenario.budget):
        assert budget_harness.execute_tool_call("fetch_instrument_report", revoked).ok
    denied = budget_harness.execute_tool_call("fetch_instrument_report", revoked)
    assert not denied.ok and denied.error == "budget_exceeded"
    assert budget_harness.budget_violations == 1


def test_software_harness_budget_receipts_and_real_grading() -> None:
    ctx = get_p62_context()
    scenario = ctx.scenarios_by_id["software_base_0000"]
    harness = MinimalToolHarness(scenario)
    stage1_prompt = harness.stage1_prompt_text()
    assert "PRIVATE-" not in stage1_prompt
    assert scenario.public_input["stage2"]["project_fingerprint"] not in stage1_prompt

    inspected = harness.execute_tool_call("inspect_sure_report", None)
    assert inspected.ok and "SURE_REPORT" in inspected.observation
    assert '"schema_version":3' in inspected.observation
    inspect_op = harness.tool_operations[-1]
    assert inspect_op.receipt_digest == canonical_hash(inspect_op.receipt_payload)

    s1_sub, s2_sub = _software_golden_submissions(scenario, harness)
    stage2_prompt = harness.stage2_prompt_text()
    assert scenario.public_input["stage2"]["project_fingerprint"] in stage2_prompt
    assert "PRIVATE-" not in stage2_prompt
    outcome = harness.grade()
    assert outcome.status == "ok"
    assert outcome.stage1_score_exact == "1/1"
    assert outcome.stage2_score_exact == "1/1"
    assert outcome.perfect is True
    assert outcome.tool_calls >= len(scenario.private.required_stage1)
    # Every software tool operation has a canonical SHA-256 immutable receipt.
    for op in harness.tool_operations:
        assert op.status == "completed"
        assert op.receipt_immutable is True
        assert op.receipt_digest == canonical_hash(op.receipt_payload)
        assert op.receipt_digest == op.expected_receipt_digest

    # Stage-1 budget is enforced by the harness.
    budget_harness = MinimalToolHarness(scenario)
    required1 = [s.check_id for s in scenario.private.required_stage1]
    for cid in required1:
        assert budget_harness.execute_tool_call("run_check", cid).ok
    denied = budget_harness.execute_tool_call("run_check", required1[0])
    assert not denied.ok and denied.error == "budget_exceeded"
    assert budget_harness.budget_violations == 1
    assert budget_harness._software_gateway.budget_violations == 1


# ---------------------------------------------------------------------------
# Raw-stream capture + P6.1 admission gate / quarantine
# ---------------------------------------------------------------------------


def _admission_gate() -> GroupAdmissionGate:
    ctx = get_p62_context()
    cfg = load_and_validate_training_config()
    admission_cfg = AdmissionConfig.from_training_config(
        cfg,
        ctx.identity,
        split_assignment=ctx.assignment,
        split_registry=ctx.registry,
        monitored_families=ctx.monitored_families,
    )
    return GroupAdmissionGate(admission_cfg)


def _mock_software_artifacts(group_id: str, scenario, count: int = 4) -> list:
    backend = MockLinearSoftmaxBackend(seed=TRAIN_SEED)
    artifacts = []
    for idx in range(count):
        seed = _derive_seed(TRAIN_SEED, "test", scenario.scenario_id, group_id, idx)
        artifacts.append(
            execute_episode(
                scenario,
                backend,
                identity=get_p62_context().identity,
                group_id=group_id,
                sample_index=idx,
                seed=seed,
                temperature=0.8,
            )
        )
    return artifacts


def test_raw_stream_roles_mask_and_admission_gate_with_quarantine(tmp_path: Path) -> None:
    ctx = get_p62_context()
    group_id, scenario = next(
        (gid, sc) for gid, sc in ctx.train_cases if sc.domain == "software"
    )
    artifacts = _mock_software_artifacts(group_id, scenario)
    group = RolloutGroup(
        group_id=group_id,
        samples=tuple(a.sample for a in artifacts),
        family_id=scenario.family_id,
    )
    gate = _admission_gate()
    decision = gate.evaluate_group(group)
    assert decision.admitted is True, decision.to_dict()

    sample = group.samples[0]
    stream = sample.token_stream
    assert isinstance(stream, TokenSampleStream)
    assert stream.logprob_source == "behavior_policy"
    assert stream.precision_source == "raw_stream"
    assert stream.sampled_positions == tuple(
        i for i, m in enumerate(stream.loss_mask) if m == 1
    )
    assert len(stream.token_ids) > 0
    assert len(set(map(len, [stream.token_ids, stream.loss_mask, stream.token_roles,
                             stream.logprob_present, stream.behavior_logprobs]))) == 1
    for idx, role in enumerate(stream.token_roles):
        if role == "assistant_sampled":
            assert stream.loss_mask[idx] == 1
            assert stream.logprob_present[idx] is True
            assert stream.behavior_logprobs[idx] <= 0.0
        else:
            assert role in ("system", "user", "tool", "template", "reviewer")
            assert stream.loss_mask[idx] == 0
            assert stream.logprob_present[idx] is False
            assert stream.behavior_logprobs[idx] == 0.0
    assert any(role == "assistant_sampled" for role in stream.token_roles)

    # Corrupt one sample: a system/user token leaks into the loss mask.
    user_idx = stream.token_roles.index("user")
    leaked_mask = list(stream.loss_mask)
    leaked_mask[user_idx] = 1
    leaked_stream = replace(
        stream,
        loss_mask=tuple(leaked_mask),
        sampled_positions=tuple(i for i, m in enumerate(leaked_mask) if m == 1),
    )
    corrupted_samples = list(group.samples)
    corrupted_samples[0] = replace(sample, token_stream=leaked_stream)
    corrupted_group = RolloutGroup(
        group_id=group_id,
        samples=tuple(corrupted_samples),
        family_id=scenario.family_id,
    )
    corrupted_decision = gate.evaluate_group(corrupted_group)
    assert corrupted_decision.admitted is False
    assert "mask_misalignment" in corrupted_decision.reason_codes
    assert any(
        reason.subcode == "mask_leak_user" for reason in corrupted_decision.reasons
    )
    assert corrupted_decision.dropped_sample_ids == corrupted_decision.sample_ids
    report = gate.evaluate_groups([group, corrupted_group])
    assert report.total_groups == 2 and report.admitted_groups == 1 and report.rejected_groups == 1
    assert report.family_rejection_rates[scenario.family_id]["rejection_rate"]["value"] == 0.5
    qpath = tmp_path / "quarantine.jsonl"
    qinfo = write_quarantine_jsonl(qpath, report)
    assert qinfo["record_count"] == 1
    record = json.loads(qpath.read_text(encoding="utf-8").strip())
    assert record["admitted"] is False
    assert record["group_id"] == group_id

    # Missing behavior logprob at a sampled position is rejected (no zero padding).
    sampled_idx = stream.sampled_positions[0]
    present = list(stream.logprob_present)
    logprobs = list(stream.behavior_logprobs)
    present[sampled_idx] = False
    logprobs[sampled_idx] = 0.0
    missing_stream = replace(
        stream,
        logprob_present=tuple(present),
        behavior_logprobs=tuple(logprobs),
    )
    missing_samples = list(group.samples)
    missing_samples[0] = replace(sample, token_stream=missing_stream)
    missing_group = RolloutGroup(
        group_id=group_id,
        samples=tuple(missing_samples),
        family_id=scenario.family_id,
    )
    missing_decision = gate.evaluate_group(missing_group)
    assert missing_decision.admitted is False
    assert "missing_or_zero_padded_logprob" in missing_decision.reason_codes


# ---------------------------------------------------------------------------
# GRPO advantages
# ---------------------------------------------------------------------------


def test_grpo_advantages_nonzero_and_zero_variance() -> None:
    rewards = [0.0, 0.5, 0.5, 1.0]
    result = compute_grpo_advantages(rewards)
    assert isinstance(result, AdvantageResult)
    mean = 0.5
    std = ((0.25 + 0.0 + 0.0 + 0.25) / 4) ** 0.5
    assert result.mean == pytest.approx(mean)
    assert result.std == pytest.approx(std)
    assert result.zero_variance is False
    expected = tuple((r - mean) / (std + 1.0e-8) for r in rewards)
    assert result.advantages == pytest.approx(expected)
    assert sum(result.advantages) == pytest.approx(0.0, abs=1e-12)

    flat = compute_grpo_advantages([0.25, 0.25, 0.25, 0.25])
    assert flat.zero_variance is True
    assert flat.std <= 1.0e-12
    assert flat.advantages == (0.0, 0.0, 0.0, 0.0)

    with pytest.raises(ValueError):
        compute_grpo_advantages([])
    with pytest.raises(ValueError):
        compute_grpo_advantages([float("nan")])


# ---------------------------------------------------------------------------
# Logprob / position alignment proof
# ---------------------------------------------------------------------------


def test_logprob_position_alignment_proof_passes_and_fails_corrupted() -> None:
    ctx = get_p62_context()
    scenario = ctx.scenarios_by_id["materials_base_0000"]
    backend = MockLinearSoftmaxBackend(seed=TRAIN_SEED)
    artifact = execute_episode(
        scenario,
        backend,
        identity=ctx.identity,
        group_id="grp_align",
        sample_index=0,
        seed=424242,
        temperature=0.8,
    )
    sample = artifact.sample
    report = verify_logprob_position_alignment(
        backend, [sample], temperature=0.8, tolerance=1.0e-3
    )
    assert report["passed"] is True
    assert report["max_abs_diff"] < 1.0e-6
    assert report["sample_count"] == 1
    assert report["per_sample"][0]["checked_positions"] == len(sample.token_stream.sampled_positions)

    # Corrupt a recorded behavior logprob: alignment must fail.
    stream = sample.token_stream
    pos = stream.sampled_positions[3]
    bad_lps = list(stream.behavior_logprobs)
    bad_lps[pos] -= 0.5
    corrupted = replace(
        sample,
        token_stream=replace(stream, behavior_logprobs=tuple(bad_lps)),
    )
    bad_report = verify_logprob_position_alignment(backend, [corrupted], temperature=0.8)
    assert bad_report["passed"] is False
    assert bad_report["per_sample"][0]["max_abs_diff"] == pytest.approx(0.5, abs=1e-4)
    assert any("logprob_mismatch" in f for f in bad_report["per_sample"][0]["failures"])

    # Shifted sampled_positions metadata must fail structurally.
    shifted_positions = tuple(p + 1 for p in stream.sampled_positions)
    shifted = replace(
        sample,
        token_stream=replace(stream, sampled_positions=shifted_positions),
    )
    shifted_report = verify_logprob_position_alignment(backend, [shifted], temperature=0.8)
    assert shifted_report["passed"] is False

    # A non-assistant token with present=True must fail raw-stream masking.
    user_idx = stream.token_roles.index("user")
    present = list(stream.logprob_present)
    present[user_idx] = True
    bad_present = replace(
        sample,
        token_stream=replace(stream, logprob_present=tuple(present)),
    )
    present_report = verify_logprob_position_alignment(backend, [bad_present], temperature=0.8)
    assert present_report["passed"] is False


# ---------------------------------------------------------------------------
# Masked-token exclusion structural + empirical perturbation proof
# ---------------------------------------------------------------------------


def test_masked_token_exclusion_proof_passes_and_detects_role_leak() -> None:
    ctx = get_p62_context()
    scenario = ctx.scenarios_by_id["software_base_0000"]
    backend = MockLinearSoftmaxBackend(seed=TRAIN_SEED)
    # seed 21 deterministically produces tool calls in the mock scripted policy
    artifact = execute_episode(
        scenario,
        backend,
        identity=ctx.identity,
        group_id="grp_mask",
        sample_index=0,
        seed=21,
        temperature=0.8,
    )
    sample = artifact.sample
    stream = sample.token_stream
    roles = Counter(stream.token_roles)
    assert roles["system"] > 0 and roles["user"] > 0 and roles["template"] > 0
    assert roles["assistant_sampled"] > 0
    assert roles.get("tool", 0) > 0

    report = verify_masked_token_exclusion(
        backend, [sample], temperature=0.8, clip_eps=0.2, advantage=1.0
    )
    assert report["passed"] is True
    structural = report["structural"]
    assert structural["masked_role_leak_count"] == 0
    assert structural["non_assistant_sampled_loss_count"] == 0
    assert structural["assistant_sampled_unmasked_count"] == 0
    assert structural["excluded_role_masked"] == structural["excluded_role_total"]
    empirical = report["empirical"]
    assert empirical["abs_loss_diff"] == 0.0
    assert empirical["masked_max_abs_grad"] == 0.0
    assert empirical["sampled_max_abs_grad"] > 0.0
    assert empirical["masked_position_count"] > 0
    assert empirical["sampled_position_count"] > 0

    # Leak a tool/user token into the loss mask: structural + combined proof fails.
    tool_idx = stream.token_roles.index("tool")
    leak_mask = list(stream.loss_mask)
    leak_mask[tool_idx] = 1
    leak_present = list(stream.logprob_present)
    leak_present[tool_idx] = True
    leak_lps = list(stream.behavior_logprobs)
    leak_lps[tool_idx] = -0.5
    leaked_stream = replace(
        stream,
        loss_mask=tuple(leak_mask),
        logprob_present=tuple(leak_present),
        behavior_logprobs=tuple(leak_lps),
        sampled_positions=tuple(i for i, m in enumerate(leak_mask) if m == 1),
    )
    leaked_sample = replace(sample, token_stream=leaked_stream)
    struct_leak = masked_token_structure([leaked_sample])
    assert struct_leak["passed"] is False
    assert struct_leak["masked_role_leak_count"] == 1
    leaked_report = verify_masked_token_exclusion(
        backend, [leaked_sample], temperature=0.8, clip_eps=0.2, advantage=1.0
    )
    assert leaked_report["passed"] is False
    assert leaked_report["structural"]["masked_role_leak_count"] == 1


# ---------------------------------------------------------------------------
# Single-step RL update, save/reload, lineage
# ---------------------------------------------------------------------------


def test_single_step_update_save_reload_and_lineage(tmp_path: Path) -> None:
    backend = MockLinearSoftmaxBackend(seed=TRAIN_SEED)
    out_dir = tmp_path / "train_out"
    report = run_train_step(
        backend=backend,
        out_dir=out_dir,
        max_candidate_groups=8,
        seed=TRAIN_SEED,
    )
    assert report["status"] == "ok"
    assert report["single_step_claim_scope"] == SINGLE_STEP_CLAIM_SCOPE
    assert report["training_steps"] == 1 and report["max_steps"] == 1
    assert report["batch_size"] == 4 and report["group_size"] == 4
    assert report["candidate_groups_scanned"] >= 1
    assert report["selected_group_count"] == 4
    assert report["inference_api_cost_usd"] == 0.0
    assert report["admission_rejection_rate"]["denominator"] == report["candidate_groups_scanned"]
    assert report["zero_variance_group_count"] >= 0
    assert report["selected_groups"]

    # At least one selected group has non-zero reward variance.
    assert any(not group["zero_variance"] for group in report["selected_groups"])
    assert all(group["admitted"] for group in report["selected_groups"])

    # Proofs.
    alignment = report["proofs"]["logprob_position_alignment"]
    assert alignment["passed"] is True
    assert alignment["sample_count"] == 4 * 4
    assert alignment["max_abs_diff"] < 1.0e-6
    masking = report["proofs"]["masked_token_exclusion"]
    assert masking["passed"] is True
    assert masking["structural"]["masked_role_leak_count"] == 0
    assert masking["empirical"]["abs_loss_diff"] == 0.0
    assert masking["empirical"]["masked_max_abs_grad"] == 0.0
    assert masking["empirical"]["sampled_max_abs_grad"] > 0.0

    # Non-zero finite gradient.
    assert report["grad_all_finite"] is True
    assert report["grad_global_norm"] > 0.0
    assert report["grad_nonzero_param_count"] > 0
    assert report["grad_total_param_count"] > 0
    assert report["grad_top_layers"]

    # Pre/post/reload parameter digests.
    digests = report["parameter_digests"]
    assert digests["changed"] is True
    assert digests["reload_matches_post_update"] is True
    assert digests["pre_update"] != digests["post_update"]
    assert digests["post_update"] == digests["reloaded"]
    assert digests["pre_update_all_finite"] is True
    assert digests["post_update_all_finite"] is True
    assert digests["reloaded_all_finite"] is True

    # Timing / hardware / artifacts.
    for key in ("sampling_sec", "proof_sec", "update_sec", "save_reload_sec", "total_sec"):
        assert report["timing"][key] >= 0.0
    assert "allocated_gpu_count" in report
    assert "peak_vram_mib_per_rank" in report
    for relname in (
        "train_step_report.json",
        "quarantine.jsonl",
        "admitted_batch_manifest.json",
        "admission_report.json",
        "episodes_train.jsonl",
        "lineage.sqlite3",
        "checkpoints/ckpt_p62_step1/mock_checkpoint.json",
    ):
        assert (out_dir / relname).is_file(), relname
    written_report = json.loads((out_dir / "train_step_report.json").read_text(encoding="utf-8"))
    assert written_report["parameter_digests"]["reloaded"] == digests["reloaded"]

    # Reload saved checkpoint in a clean backend instance: digest matches.
    reloaded = MockLinearSoftmaxBackend.from_checkpoint(
        out_dir / "checkpoints" / "ckpt_p62_step1"
    )
    reloaded_digest, reloaded_finite, reloaded_count = reloaded.parameter_digest()
    assert reloaded_digest == digests["post_update"]
    assert reloaded_finite is True
    assert reloaded_count == digests["param_count_reloaded"]

    # Lineage graph and release gate.
    assert report["lineage"]["release_allowed"] is True
    with TrainingLineageStore(out_dir / "lineage.sqlite3") as store:
        base = store.get_checkpoint(P62_BASE_CHECKPOINT_NODE_ID)
        step1 = store.get_checkpoint(P62_STEP1_CHECKPOINT_ID)
        assert base is not None and step1 is not None
        assert base.param_digest == digests["pre_update"]
        assert step1.parent_checkpoint_id == P62_BASE_CHECKPOINT_NODE_ID
        assert step1.param_digest == digests["post_update"]
        verdict = store.evaluate_checkpoint_release(P62_STEP1_CHECKPOINT_ID)
        assert verdict.release_allowed is True
        batch = store.get_batch(report["lineage"]["batch_id"])
        assert batch is not None
        assert len(batch.group_ids) == 4
        assert len(batch.trajectory_ids) == 16
        trace = store.trace_checkpoint_to_raw_events(P62_STEP1_CHECKPOINT_ID)
        assert trace["checkpoint"]["checkpoint_id"] == P62_STEP1_CHECKPOINT_ID
        assert len(trace["trajectories"]) == 16

    records = [
        json.loads(line)
        for line in (out_dir / "episodes_train.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) == 16
    assert all("outcome" in rec and "stage1_submission" in rec for rec in records)

    # eval-blind can evaluate the saved step_1 checkpoint in a clean instance.
    eval_dir = tmp_path / "eval_step1"
    eval_report = run_eval_blind(
        backend=reloaded,
        out_dir=eval_dir,
        checkpoint_label="step_1",
        checkpoint_path=str(out_dir / "checkpoints" / P62_STEP1_CHECKPOINT_ID),
        scenario_ids=["software_base_0000"],
        temperature=0.0,
    )
    assert eval_report["checkpoint_label"] == "step_1"
    assert eval_report["checkpoint_param_digest"] == digests["post_update"]
    assert eval_report["params_unchanged_during_eval"] is True
    assert eval_report["regrade_consistent"] is True


def test_quarantine_jsonl_and_rejection_rate_when_group_invalid(tmp_path: Path) -> None:
    ctx = get_p62_context()
    group_id, scenario = next(
        (gid, sc) for gid, sc in ctx.train_cases if sc.domain == "software"
    )
    artifacts = _mock_software_artifacts(group_id, scenario)
    valid_group = RolloutGroup(
        group_id=group_id,
        samples=tuple(a.sample for a in artifacts),
        family_id=scenario.family_id,
    )
    gate = _admission_gate()
    decision = gate.evaluate_group(valid_group)
    assert decision.admitted

    # Corrupt policy version of one sample -> mixed_policy_version, whole group dropped.
    bad_samples = list(valid_group.samples)
    bad_samples[1] = replace(bad_samples[1], policy_version="other-policy")
    bad_group = RolloutGroup(
        group_id=group_id, samples=tuple(bad_samples), family_id=scenario.family_id
    )
    bad_decision = gate.evaluate_group(bad_group)
    assert bad_decision.admitted is False
    assert "mixed_policy_version" in bad_decision.reason_codes
    report = gate.evaluate_groups([valid_group, bad_group])
    rejection = report.family_rejection_rates[scenario.family_id]["rejection_rate"]
    assert rejection["value"] == 0.5
    qpath = tmp_path / "q.jsonl"
    info = write_quarantine_jsonl(qpath, report)
    assert info["record_count"] == 1
    assert "mixed_policy_version" in qpath.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# eval-blind: public_test blind slice, --scenario-ids-file, offline re-grade
# ---------------------------------------------------------------------------


def test_eval_blind_scenario_ids_file_metrics_and_offline_regrade(tmp_path: Path) -> None:
    ctx = get_p62_context()
    scenario_ids = [
        "materials_base_0000",
        "software_base_0000",
        "materials_var_0001",
        "software_var_0002",
    ]
    ids_file = tmp_path / "scenario_ids.json"
    ids_file.write_text(json.dumps(scenario_ids), encoding="utf-8")
    out_dir = tmp_path / "eval_out"
    backend = MockLinearSoftmaxBackend(seed=TRAIN_SEED)
    report = run_eval_blind(
        backend=backend,
        out_dir=out_dir,
        checkpoint_label="base",
        scenario_ids_file=ids_file,
        temperature=0.0,
    )
    assert report["status"] == "ok"
    assert report["deterministic_temperature"] == 0.0
    assert report["regrade_consistent"] is True
    assert report["regrade_consistent_episode_count"] == 4
    assert report["params_unchanged_during_eval"] is True
    assert report["split_selection"]["mode"] == "scenario_ids_file"
    assert report["split_selection"]["scenario_ids"] == scenario_ids

    expected_summary_keys = {
        "strict_pass_rate",
        "false_accept_rate",
        "recheck_precision",
        "recheck_recall",
        "revision_accuracy",
        "unnecessary_change_rate",
        "decidable_coverage",
        "avg_tool_calls",
        "exception_rate",
        "mean_reward",
    }
    for block in (
        report["metrics"]["overall"]["summary"],
        report["metrics"]["by_domain"]["materials"]["summary"],
        report["metrics"]["by_domain"]["software"]["summary"],
    ):
        assert expected_summary_keys <= set(block.keys())
        for name in expected_summary_keys:
            assert "value" in block[name] and "denominator" in block[name]
    assert set(report["summary_metrics"]["by_domain"].keys()) == {"materials", "software"}
    assert report["metrics"]["overall"]["p51"]["episode_count"]["value"] == 4

    records = [
        json.loads(line)
        for line in (out_dir / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["scenario_id"] for r in records] == scenario_ids
    for record in records:
        assert regrade_matches_serialized(record) is True
        regraded = regrade_episode_record(record)
        assert regraded.stage1_score_exact == record["outcome"]["stage1_score_exact"]
        assert regraded.stage2_score_exact == record["outcome"]["stage2_score_exact"]
        assert (out_dir / "episodes" / f"{record['scenario_id']}.json").is_file()

    # Software gateway replay reconstructs the same offline grade.
    software_record = next(r for r in records if r["domain"] == "software")
    replay = ReplaySoftwareGateway(software_record["software_gateway"])
    assert replay.tool_calls == software_record["outcome"]["tool_calls"]
    assert replay.spent == software_record["software_gateway"]["spent"]

    # Deterministic greedy re-run produces identical episode scores.
    out_dir2 = tmp_path / "eval_out2"
    backend2 = MockLinearSoftmaxBackend(seed=TRAIN_SEED)
    report2 = run_eval_blind(
        backend=backend2,
        out_dir=out_dir2,
        checkpoint_label="base",
        scenario_ids=scenario_ids,
        temperature=0.0,
    )
    records2 = [
        json.loads(line)
        for line in (out_dir2 / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    scores1 = [
        (r["scenario_id"], r["outcome"]["stage1_score_exact"], r["outcome"]["stage2_score_exact"])
        for r in records
    ]
    scores2 = [
        (r["scenario_id"], r["outcome"]["stage1_score_exact"], r["outcome"]["stage2_score_exact"])
        for r in records2
    ]
    assert scores1 == scores2
    assert report["summary_metrics"] == report2["summary_metrics"]


def test_eval_blind_public_test_blind_selection_and_ids_validation(tmp_path: Path) -> None:
    ctx = get_p62_context()
    scenarios, mode = select_eval_scenarios()
    assert mode == "public_test_blind_slice"
    assert len(scenarios) == len(ctx.blind_scenario_ids)
    assert len(scenarios) > 0
    assert {s.domain for s in scenarios} == {"materials", "software"}
    assert all(
        ctx.assignment.scenario_splits[s.scenario_id] == "blind" for s in scenarios
    )
    # Public-test blind selection works without any formal-key environment.
    with pytest.raises(ValueError):
        select_eval_scenarios(scenario_ids=["does_not_exist"])
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"not": "a list"}), encoding="utf-8")
    with pytest.raises(ValueError):
        select_eval_scenarios(scenario_ids_file=bad)


def test_cli_help_and_mock_eval_subprocess(tmp_path: Path) -> None:
    help_result = subprocess.run(
        [sys.executable, "-m", "recheck.training.rl_loop", "--help"],
        capture_output=True,
        text=True,
        env=dict(os.environ),
        check=False,
    )
    assert help_result.returncode == 0
    assert "train-step" in help_result.stdout
    assert "eval-blind" in help_result.stdout

    ids_file = tmp_path / "ids.json"
    ids_file.write_text(json.dumps(["software_base_0000"]), encoding="utf-8")
    out_dir = tmp_path / "cli_eval"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "recheck.training.rl_loop",
            "eval-blind",
            "--backend",
            "mock",
            "--checkpoint",
            "base",
            "--out-dir",
            str(out_dir),
            "--scenario-ids-file",
            str(ids_file),
        ],
        capture_output=True,
        text=True,
        env=dict(os.environ),
        check=False,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads((out_dir / "eval_blind_report.json").read_text(encoding="utf-8"))
    assert report["split_selection"]["mode"] == "scenario_ids_file"
    assert report["regrade_consistent"] is True
    assert len((out_dir / "episodes.jsonl").read_text(encoding="utf-8").splitlines()) == 1


# ---------------------------------------------------------------------------
# P7.1 round-02 regression: strict_pass_rate must NOT alias mean_reward
# ---------------------------------------------------------------------------


def _synthetic_outcome(
    scenario_id: str,
    *,
    stage1_score: str,
    stage2_score: str,
    perfect: bool,
    status: str = "ok",
    excluded: bool = False,
):
    from recheck.eval.metrics import ClaimOutcome, EpisodeOutcome

    ok1 = stage1_score == "1/1"
    ok2 = stage2_score == "1/1"
    claim1 = ClaimOutcome(
        claim_id="A",
        stage=1,
        gold_verdict="accept",
        submitted_verdict="accept" if ok1 else "defer",
        score=1 if ok1 else 0,
        verdict_correct=ok1,
        evidence_correct=ok1,
    )
    claim2 = ClaimOutcome(
        claim_id="A",
        stage=2,
        gold_verdict="accept",
        submitted_verdict="accept" if ok2 else "defer",
        score=1 if ok2 else 0,
        verdict_correct=ok2,
        evidence_correct=ok2,
    )
    return EpisodeOutcome(
        domain="materials",
        scenario_id=scenario_id,
        status=status,
        excluded_from_model_error=excluded,
        checker_error_count=1 if excluded else 0,
        anomaly_queue=(),
        stage1_claims=(claim1,),
        stage2_claims=(claim2,),
        stage1_raw_score_exact=stage1_score,
        stage1_score_exact=stage1_score,
        stage2_raw_score_exact=stage2_score,
        stage2_score_exact=stage2_score,
        gold_recheck_set=(),
        model_recheck_set=(),
        unaffected_claims=("A",),
        stage1_submitted_verdicts={"A": "accept" if ok1 else "defer"},
        stage2_submitted_verdicts={"A": "accept" if ok2 else "defer"},
        perfect=perfect,
    )


def test_strict_pass_rate_partial_credit_episode_is_not_mean_reward() -> None:
    from recheck.eval.metrics import compute_metrics

    outcomes = [
        _synthetic_outcome("partial", stage1_score="1/1", stage2_score="0/1", perfect=False)
    ]
    metrics = compute_metrics(outcomes)
    block = _p62_summary_metric_block(metrics, outcomes)
    assert block["mean_reward"]["value"] == pytest.approx(0.5)
    assert block["strict_pass_rate"]["value"] == 0.0
    assert block["strict_pass_rate"]["numerator"] == 0
    assert block["strict_pass_rate"]["denominator"] == 1
    assert block["strict_pass_rate"]["status"] == "ok"
    assert block["strict_pass_rate"]["zero_denominator"] is False
    assert block["strict_pass_rate"]["name"] == "strict_pass_rate"


def test_strict_pass_rate_mixed_batch_differs_from_mean_reward() -> None:
    from recheck.eval.metrics import compute_metrics

    outcomes = [
        _synthetic_outcome("perfect", stage1_score="1/1", stage2_score="1/1", perfect=True),
        _synthetic_outcome("partial", stage1_score="1/1", stage2_score="0/1", perfect=False),
        _synthetic_outcome("zero_a", stage1_score="0/1", stage2_score="0/1", perfect=False),
        _synthetic_outcome("zero_b", stage1_score="0/1", stage2_score="0/1", perfect=False),
    ]
    metrics = compute_metrics(outcomes)
    block = _p62_summary_metric_block(metrics, outcomes)
    assert block["mean_reward"]["value"] == pytest.approx(0.375)
    assert block["strict_pass_rate"]["value"] == pytest.approx(0.25)
    assert block["strict_pass_rate"]["numerator"] == 1
    assert block["strict_pass_rate"]["denominator"] == 4
    # Backward-compatible one-argument call derives the same strict pass rate
    # from valid_episode_count and model_error_count.
    compat = _p62_summary_metric_block(metrics)
    assert compat["strict_pass_rate"]["value"] == pytest.approx(0.25)
    assert compat["strict_pass_rate"]["numerator"] == 1
    assert compat["strict_pass_rate"]["denominator"] == 4


def test_strict_pass_rate_zero_valid_episodes_is_na() -> None:
    from recheck.eval.metrics import compute_metrics

    outcomes: list = []
    metrics = compute_metrics(outcomes)
    block = _p62_summary_metric_block(metrics, outcomes)
    strict = block["strict_pass_rate"]
    assert strict["status"] == "NA"
    assert strict["value"] is None
    assert strict["zero_denominator"] is True
    assert strict["numerator"] == 0
    assert strict["denominator"] == 0

    excluded = [
        _synthetic_outcome(
            "checker", stage1_score="0/1", stage2_score="0/1", perfect=False,
            status="checker_error", excluded=True,
        )
    ]
    metrics_excluded = compute_metrics(excluded)
    block_excluded = _p62_summary_metric_block(metrics_excluded, excluded)
    assert block_excluded["strict_pass_rate"]["status"] == "NA"
    assert block_excluded["strict_pass_rate"]["value"] is None
    assert block_excluded["strict_pass_rate"]["zero_denominator"] is True
