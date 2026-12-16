"""Core (verifiers-free) tests for private scenario store, ledger receipts, export and cold rescore."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile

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
    create_isolated_solver_tmp_dir,
    export_episode_record,
    extract_last_assistant_content,
    load_materials_receipts,
    paths_overlap,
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


def test_extract_last_assistant_content_matches_verifiers_trace_last_reply() -> None:
    earlier = {
        "sampled": True,
        "message": {"role": "assistant", "content": '{"stage": 2, "decisions": []}'},
    }
    empty_final = {
        "sampled": True,
        "message": {"role": "assistant", "content": ""},
    }
    # Final sampled assistant reply is empty: return "" and never fall back.
    assert (
        extract_last_assistant_content({"nodes": [earlier, empty_final]}) == ""
    )
    # None content also yields "" without falling back.
    none_final = {"sampled": True, "message": {"role": "assistant", "content": None}}
    assert extract_last_assistant_content({"nodes": [earlier, none_final]}) == ""
    # Whitespace is stripped; unsampled/tool nodes are skipped.
    assert (
        extract_last_assistant_content(
            {
                "nodes": [
                    earlier,
                    {"sampled": False, "message": {"role": "assistant", "content": "ignored"}},
                    {"sampled": True, "message": {"role": "tool", "content": "tool"}},
                    {"sampled": True, "message": {"role": "assistant", "content": "  final  "}},
                ]
            }
        )
        == "final"
    )
    # Explicit root_reply always takes precedence, even when empty.
    assert (
        extract_last_assistant_content(
            {"root_reply": "  root  ", "nodes": [earlier]}
        )
        == "root"
    )
    assert (
        extract_last_assistant_content(
            {"root_reply": "", "nodes": [earlier]}
        )
        == ""
    )
    assert (
        extract_last_assistant_content(
            {"root_reply": None, "nodes": [earlier]}
        )
        == '{"stage": 2, "decisions": []}'
    )
    # No assistant node and no root_reply.
    assert extract_last_assistant_content({"nodes": []}) == ""
    assert extract_last_assistant_content({"last_reply": "stale"}) == ""


def _build_integrity_export(tmp_path: Path) -> tuple[Path, dict, dict]:
    raw = baseline_raw_scenario()
    sid = raw["scenario_id"]
    scenario = MaterialsScenario.from_raw(raw)
    grader = MaterialsGrader(scenario)
    stage1_sub = _gold_submission(grader, 1)
    stage2_sub = _gold_submission(grader, 2)
    ledger_dir = tmp_path / "ledgers" / "ld_integrity"
    scope, _ = _ledger_with_tool_call(ledger_dir, scenario, "inst_1")
    receipts = load_materials_receipts(ledger_dir, scope)
    grade = grader.grade_episode(stage1_sub, stage2_sub, receipts)
    info = build_public_recheck_info(
        scenario_id=sid,
        trace_stage=2,
        ledger_id="ld_integrity",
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
    return export_dir, exported, info


def _rewrite_export_record(export_dir: Path, mutator) -> None:
    traces_path = export_dir / "traces.jsonl"
    lines = [line for line in traces_path.read_bytes().split(b"\n") if line.strip()]
    record = json.loads(lines[0].decode("utf-8"))
    mutator(record)
    traces_path.write_bytes(
        (
            json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\n"
        ).encode("utf-8")
    )


@pytest.mark.parametrize(
    "mutation,expected_reason",
    [
        ("delete_ledger", "ledger_copy_missing"),
        ("tamper_metadata_sha", "ledger_copy_sha256_mismatch"),
        ("tamper_ledger_bytes", "ledger_copy_sha256_mismatch"),
        ("path_escape", "ledger_copy_path"),
        ("invalid_scope", "ledger_scope_invalid"),
    ],
)
def test_cold_rescore_validates_exported_ledger_copy_completely(
    tmp_path: Path, mutation: str, expected_reason: str
) -> None:
    export_dir, exported, _info = _build_integrity_export(tmp_path)
    ledger_path = export_dir / exported["ledger_path"]
    if mutation == "delete_ledger":
        ledger_path.unlink()
    elif mutation == "tamper_metadata_sha":
        _rewrite_export_record(
            export_dir, lambda rec: rec.__setitem__("ledger_path_sha256", "0" * 64)
        )
    elif mutation == "tamper_ledger_bytes":
        ledger_path.write_bytes(ledger_path.read_bytes() + b"\x00")
    elif mutation == "path_escape":
        escaped = tmp_path / "escaped_ledger.sqlite3"
        shutil.copy2(ledger_path, escaped)
        _rewrite_export_record(
            export_dir, lambda rec: rec.__setitem__("ledger_path", "../escaped_ledger.sqlite3")
        )
    elif mutation == "invalid_scope":
        _rewrite_export_record(
            export_dir, lambda rec: rec.__setitem__("ledger_scope", ["recheck-materials", "main"])
        )
    results = rescore_export(export_dir, tmp_path / "private")
    result = results[0]
    assert result["status"] == "rescoring_error"
    assert result["reason"] == expected_reason
    assert result["scorable"] is False
    assert result["reward"] is None
    assert result["grade"] is None
    assert result["trusted_old_reward"] is False


def test_cold_rescore_reads_jsonl_by_physical_newline_with_unicode_separators(
    tmp_path: Path,
) -> None:
    raw = baseline_raw_scenario()
    sid = raw["scenario_id"]
    scenario = MaterialsScenario.from_raw(raw)
    grader = MaterialsGrader(scenario)
    stage1_sub = _gold_submission(grader, 1)
    stage2_sub = _gold_submission(grader, 2)
    ledger_dir = tmp_path / "ledgers" / "ld_unicode"
    scope, _ = _ledger_with_tool_call(ledger_dir, scenario, "inst_1")
    receipts = load_materials_receipts(ledger_dir, scope)
    grade = grader.grade_episode(stage1_sub, stage2_sub, receipts)
    info = build_public_recheck_info(
        scenario_id=sid,
        trace_stage=2,
        ledger_id="ld_unicode",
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
        refs=receipt_refs(receipts),
    )
    record = _episode_record(scenario, stage1_sub, stage2_sub)
    for trace in record["traces"]:
        trace["info"] = {"recheck": info}
        original = trace["nodes"][0]["message"]["content"]
        trace["nodes"][0]["message"]["content"] = (
            "note\u2028line\u2029next\u0085sep\n" + original + "\u2028tail"
        )
    store = PrivateScenarioStore(tmp_path / "private")
    store.put_scenario(sid, raw)
    export_dir = tmp_path / "export"
    export_episode_record(
        export_dir,
        record,
        scenario_id=sid,
        episode_id="ep-unicode",
        ledger_source_dir=ledger_dir,
        ledger_scope=scope,
    )
    raw_bytes = (export_dir / "traces.jsonl").read_bytes()
    assert "\u2028".encode("utf-8") in raw_bytes
    assert "\u2029".encode("utf-8") in raw_bytes
    assert "\u0085".encode("utf-8") in raw_bytes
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


def test_solver_tmp_dir_is_isolated_from_ledger_and_private_roots(tmp_path: Path) -> None:
    ledger_root = tmp_path / "ledgers"
    ledger_dir = ledger_root / "ld_isolated"
    private_root = tmp_path / "private"
    ledger_dir.mkdir(parents=True)
    private_root.mkdir()
    tmp_dir = create_isolated_solver_tmp_dir(
        "ld_isolated",
        forbidden_roots=(ledger_root, ledger_dir, private_root),
    )
    try:
        assert tmp_dir.is_dir()
        assert tmp_dir.name.startswith("recheck-solver-ld_isolated-")
        assert not paths_overlap(tmp_dir, ledger_root)
        assert not paths_overlap(tmp_dir, ledger_dir)
        assert not paths_overlap(tmp_dir, private_root)
        assert tmp_dir.parent != ledger_dir
        assert tmp_dir.parent != ledger_dir.parent
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_solver_tmp_dir_skips_forbidden_temp_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger_root = tmp_path / "ledgers"
    nested_temp = ledger_root / "solver_tmp_base"
    nested_temp.mkdir(parents=True)
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(nested_temp))
    tmp_dir = create_isolated_solver_tmp_dir("ld_nested", forbidden_roots=(ledger_root,))
    try:
        assert not paths_overlap(tmp_dir, ledger_root)
        assert tmp_dir.is_dir()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_solver_tmp_dir_tolerates_permission_errors_and_never_uses_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger_root = tmp_path / "ledgers"
    nested_temp = ledger_root / "solver_tmp_base"
    nested_temp.mkdir(parents=True)
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(nested_temp))

    original_is_dir = Path.is_dir

    def restricted_is_dir(self: Path) -> bool:
        if str(self) in {"/var/tmp", "/private/var/tmp"}:
            raise PermissionError(1, "Operation not permitted", str(self))
        return original_is_dir(self)

    def forbidden_home(*args: object, **kwargs: object) -> Path:
        raise AssertionError("Path.home() must not be consulted")

    monkeypatch.setattr(Path, "is_dir", restricted_is_dir)
    monkeypatch.setattr(Path, "home", classmethod(forbidden_home))

    tmp_dir = create_isolated_solver_tmp_dir("ld_sandbox", forbidden_roots=(ledger_root,))
    try:
        assert tmp_dir.is_dir()
        assert tmp_dir.name.startswith("recheck-solver-ld_sandbox-")
        assert tmp_dir.parent.resolve() == Path("/tmp").resolve()
        assert not paths_overlap(tmp_dir, ledger_root)
        assert tmp_dir.parent != ledger_root
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
