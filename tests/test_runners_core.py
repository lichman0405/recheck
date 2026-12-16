"""Core (verifiers-free) tests for private scenario store, ledger receipts, export and cold rescore."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest

from recheck.core import BudgetState, Ledger
from recheck.domains.materials import (
    MaterialsScenario,
    baseline_raw_scenario,
    generate_raw_scenario,
)
from recheck.grading.materials import MaterialsGrader
from recheck.protocol.canonical import canonical_hash
from recheck.runners.materials_runtime import (
    PrivateScenarioStore,
    TOOL_NAME,
    build_public_recheck_info,
    classify_scorable,
    export_episode_record,
    load_materials_receipts,
    receipt_refs,
    rescore_export,
    stage_public_summary,
    submission_from_trace_reply,
)


def _gold_submission(grader: MaterialsGrader, stage: int, overrides: dict | None = None) -> dict:
    gold = grader.gold_stage(stage)
    overrides = overrides or {}
    decisions = []
    for cid in sorted(gold):
        entry = gold[cid]
        evidence = dict(entry["evidence"])
        evidence.pop("source", None)
        item = {
            "claim_id": cid,
            "verdict": entry["verdict"],
            "low": entry["low"],
            "high": entry["high"],
            "evidence_ref": evidence,
        }
        if cid in overrides:
            item.update(overrides[cid])
        decisions.append(item)
    return {"scenario_id": grader.scenario.scenario_id, "stage": stage, "decisions": decisions}


def _ledger_with_tool_call(
    ledger_dir: Path, scenario: MaterialsScenario, instrument_id: str | None
) -> tuple[tuple[str, str, str], list]:
    scope = ("recheck-materials", "main", "ep-core")
    ledger = Ledger(ledger_dir)
    try:
        lease = ledger.acquire_lease(*scope, "actor", ttl_seconds=3600.0)
        token = lease.to_token()
        ledger.initialize_budget(
            token,
            amount=scenario.tool_budget,
            idempotency_key="budget-init",
            expected_version=0,
        )
        if instrument_id is not None:
            payload = scenario.tool_query_payload(instrument_id)
            digest = scenario.tool_response_digest(instrument_id)
            version_now = ledger.get_scope_version(token)
            ledger.record_receipt(
                token,
                idempotency_key="core-call-1",
                tool_name=TOOL_NAME,
                input_hash=canonical_hash(
                    {
                        "tool": TOOL_NAME,
                        "scenario_id": scenario.scenario_id,
                        "instrument_id": instrument_id,
                        "stage": 2,
                    }
                ),
                cost=1,
                expected_version=version_now,
                payload={
                    "materials_query": {
                        "scenario_id": scenario.scenario_id,
                        "instrument_id": instrument_id,
                        "status": payload["status"],
                        "version": payload["version"],
                        "applicable_batches": list(payload["applicable_batches"]),
                        "response_digest": digest,
                        "idempotency_key": "core-call-1",
                    }
                },
                output_hash=digest,
            )
    finally:
        ledger.close()
    return scope, []


def _episode_record(
    scenario: MaterialsScenario,
    stage1_sub: dict,
    stage2_sub: dict,
    *,
    errors: list[dict] | None = None,
) -> dict:
    errors = errors or []
    def trace(stage: int, sub: dict, ok: bool = True) -> dict:
        return {
            "task": {"data": {"stage": stage, "scenario_id": scenario.scenario_id}},
            "ok": ok,
            "errors": errors if not ok else [],
            "nodes": [
                {
                    "sampled": True,
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(sub, sort_keys=True),
                    },
                }
            ],
        }
    return {
        "id": "ep-core",
        "attempt": 1,
        "ok": not errors,
        "env": {"id": "recheck_materials"},
        "errors": errors,
        "traces": [
            trace(1, stage1_sub, True),
            trace(2, stage2_sub, not errors),
        ],
    }


def test_private_scenario_store_roundtrip_and_public_view_isolation(tmp_path: Path) -> None:
    raw = baseline_raw_scenario()
    raw["private_canary"] = "CANARY_PRIVATE_CORE_1"
    sid = raw["scenario_id"]
    store = PrivateScenarioStore(tmp_path / "private")
    store.put_scenario(sid, raw, canary_markers=["CANARY_PRIVATE_CORE_1"])
    assert store.list_scenario_ids() == [sid]
    assert store.exists(sid)
    scenario = store.get_scenario(sid)
    assert scenario.scenario_id == sid
    assert store.get_canary_markers(sid) == ("CANARY_PRIVATE_CORE_1",)
    public_text = scenario.stage1_view.to_json() + scenario.stage2_notification.to_json()
    assert "CANARY_PRIVATE_CORE_1" not in public_text
    assert "v2" not in public_text
    tool_text = json.dumps(scenario.tool_query_payload("inst_1"), sort_keys=True)
    assert "CANARY_PRIVATE_CORE_1" not in tool_text


def test_submission_parser_is_shared_and_deterministic() -> None:
    assert submission_from_trace_reply("{\"a\": 1}", "sc", 1) == {"a": 1}
    assert submission_from_trace_reply("```json\n{\"a\": 2}\n```", "sc", 1) == {"a": 2}
    assert submission_from_trace_reply("noise {\"x\": 3} tail", "sc", 1) == {"x": 3}
    fallback = submission_from_trace_reply("not json", "sc", 2)
    assert fallback == {
        "scenario_id": "sc",
        "stage": 2,
        "decisions": [],
        "parse_error": "no_json_object_found",
    }


def test_load_materials_receipts_and_manifest_roundtrip_with_cold_rescore(tmp_path: Path) -> None:
    raw = generate_raw_scenario(seed=20261216, index=0, variant="baseline_abc")
    sid = raw["scenario_id"]
    raw["private_canary"] = "CANARY_PRIVATE_CORE_2"
    scenario = MaterialsScenario.from_raw(raw)
    grader = MaterialsGrader(scenario)
    stage1_sub = _gold_submission(grader, 1)
    stage2_sub = _gold_submission(grader, 2)
    ledger_dir = tmp_path / "ledgers" / "ld_core"
    scope, _ = _ledger_with_tool_call(ledger_dir, scenario, "inst_1")
    receipts = load_materials_receipts(ledger_dir, scope)
    assert len(receipts) == 1
    assert receipts[0].instrument_id == "inst_1"
    assert receipts[0].version == "v2"
    assert receipts[0].budget_after == 1
    assert receipts[0].seq == 1
    grade = grader.grade_episode(stage1_sub, stage2_sub, receipts)
    assert grade.reward == 1.0
    refs = receipt_refs(receipts)
    info = build_public_recheck_info(
        scenario_id=sid,
        trace_stage=2,
        ledger_id="ld_core",
        ledger_scope=scope,
        status=grade.status,
        scorable=True,
        reason=None,
        excluded_from_model_error=grade.excluded_from_model_error,
        reward=grade.reward,
        reward_exact=grade.reward_exact,
        stage1=stage_public_summary(grade.stage1),
        stage2=stage_public_summary(grade.stage2),
        metrics=grade.metrics,
        refs=refs,
    )
    record = _episode_record(scenario, stage1_sub, stage2_sub)
    for trace in record["traces"]:
        trace["info"] = {"recheck": info}
    store = PrivateScenarioStore(tmp_path / "private")
    store.put_scenario(sid, raw, canary_markers=["CANARY_PRIVATE_CORE_2"])
    export_dir = tmp_path / "export"
    exported = export_episode_record(
        export_dir,
        record,
        scenario_id=sid,
        episode_id="ep-core",
        ledger_source_dir=ledger_dir,
        ledger_scope=scope,
    )
    assert exported["receipts_manifest"] == "receipts/ep-core.json"
    assert exported["ledger_path"] == "ledgers/ep-core/ledger.sqlite3"
    assert (export_dir / exported["receipts_manifest"]).is_file()
    assert (export_dir / exported["ledger_path"]).is_file()

    results = rescore_export(export_dir, tmp_path / "private")
    assert len(results) == 1
    result = results[0]
    assert result["status"] == "ok"
    assert result["scorable"] is True
    assert result["reward"] == 1.0
    assert result["reward_exact"] == "1/1"
    assert result["grade"] == grade.to_dict()
    for key in (
        "status",
        "scorable",
        "reason",
        "excluded_from_model_error",
        "reward",
        "reward_exact",
        "stage1",
        "stage2",
        "metrics",
        "receipt_refs",
    ):
        assert result[key] == info[key]
    assert result["trusted_old_reward"] is False
    exported_text = (export_dir / "traces.jsonl").read_text(encoding="utf-8")
    assert "CANARY_PRIVATE_CORE_2" not in exported_text
    assert "expected_verdict" not in exported_text
    assert "gold_sets" not in exported_text


@pytest.mark.parametrize(
    "mutation,expected_reason",
    [
        ("tamper_digest", "receipt_manifest_sha256_mismatch"),
        ("delete_manifest", "receipts_missing"),
    ],
)
def test_cold_rescore_detects_missing_or_tampered_receipts(
    tmp_path: Path, mutation: str, expected_reason: str
) -> None:
    raw = baseline_raw_scenario()
    sid = raw["scenario_id"]
    scenario = MaterialsScenario.from_raw(raw)
    grader = MaterialsGrader(scenario)
    stage1_sub = _gold_submission(grader, 1)
    stage2_sub = _gold_submission(grader, 2)
    ledger_dir = tmp_path / "ledgers" / "ld_tamper"
    scope, _ = _ledger_with_tool_call(ledger_dir, scenario, "inst_1")
    receipts = load_materials_receipts(ledger_dir, scope)
    info = build_public_recheck_info(
        scenario_id=sid,
        trace_stage=2,
        ledger_id="ld_tamper",
        ledger_scope=scope,
        status="ok",
        scorable=True,
        reason=None,
        excluded_from_model_error=False,
        reward=1.0,
        reward_exact="1/1",
        stage1=stage_public_summary(grader.grade_stage(1, stage1_sub)),
        stage2=stage_public_summary(grader.grade_stage(2, stage2_sub, receipts)),
        metrics={"tool_calls": 1},
        refs=receipt_refs(receipts),
    )
    record = _episode_record(scenario, stage1_sub, stage2_sub)
    for trace in record["traces"]:
        trace["info"] = {"recheck": info}
    store = PrivateScenarioStore(tmp_path / "private")
    store.put_scenario(sid, raw)
    export_dir = tmp_path / "export"
    exported = export_episode_record(
        export_dir,
        record,
        scenario_id=sid,
        episode_id="ep-core",
        ledger_source_dir=ledger_dir,
        ledger_scope=scope,
    )
    manifest_path = export_dir / exported["receipts_manifest"]
    if mutation == "delete_manifest":
        manifest_path.unlink()
    else:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        doc["receipts"][0]["response_digest"] = "sha256:" + "0" * 64
        manifest_path.write_text(json.dumps(doc), encoding="utf-8")
    results = rescore_export(export_dir, tmp_path / "private")
    result = results[0]
    assert result["status"] == "rescoring_error"
    assert result["reason"] == expected_reason
    assert result["scorable"] is False
    assert result["reward"] is None
    assert result["grade"] is None
    assert result["trusted_old_reward"] is False


def test_cold_rescore_identifies_unscorable_trace_and_excludes_it(tmp_path: Path) -> None:
    raw = baseline_raw_scenario()
    sid = raw["scenario_id"]
    scenario = MaterialsScenario.from_raw(raw)
    grader = MaterialsGrader(scenario)
    stage1_sub = _gold_submission(grader, 1)
    stage2_sub = _gold_submission(grader, 2)
    error = {"type": "ProviderError", "stage": "agent"}
    record = _episode_record(scenario, stage1_sub, stage2_sub, errors=[error])
    info = build_public_recheck_info(
        scenario_id=sid,
        trace_stage=2,
        ledger_id="ld_unscorable",
        ledger_scope=("recheck-materials", "main", "ld_unscorable"),
        status="unscorable",
        scorable=False,
        reason="trace_error:stage2:ProviderError@agent",
        excluded_from_model_error=True,
        reward=None,
        reward_exact=None,
        stage1=None,
        stage2=None,
        metrics={},
        refs=[],
    )
    for trace in record["traces"]:
        trace["info"] = {"recheck": info}
    store = PrivateScenarioStore(tmp_path / "private")
    store.put_scenario(sid, raw)
    export_dir = tmp_path / "export"
    export_episode_record(
        export_dir,
        record,
        scenario_id=sid,
        episode_id="ep-unscorable",
        ledger_source_dir=None,
        ledger_scope=None,
    )
    results = rescore_export(export_dir, tmp_path / "private")
    result = results[0]
    assert result["status"] == "unscorable"
    assert result["scorable"] is False
    assert result["reason"] == "trace_error:stage2:ProviderError@agent"
    assert result["excluded_from_model_error"] is True
    assert result["reward"] is None
    assert result["reward_exact"] is None
    assert result["stage1"] is None and result["stage2"] is None
    assert result["metrics"] == {}
    assert result["grade"] is None


def test_classify_scorable_reasons_are_public_and_deterministic() -> None:
    assert classify_scorable(
        [
            {"stage": 1, "ok": True, "errors": []},
            {"stage": 2, "ok": True, "errors": []},
        ]
    ) == (True, None)
    assert classify_scorable(
        [
            {"stage": 1, "ok": True, "errors": []},
            {"stage": 2, "ok": False, "errors": [{"type": "ProviderError", "stage": "agent"}]},
        ]
    ) == (False, "trace_error:stage2:ProviderError@agent")
    assert classify_scorable([{"stage": 1, "ok": True, "errors": []}]) == (
        False,
        "missing_stage:2",
    )
    assert classify_scorable(
        [{"stage": 2, "ok": True, "errors": []}]
    ) == (False, "missing_stage:1")
