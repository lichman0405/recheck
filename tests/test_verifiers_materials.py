"""P2.2 Verifiers native integration tests: plugin loading, MCP Toolset, custom Env,
real NullHarness + Interception + mock endpoint, Trace export, cold-start rescore,
canary leakage scan, and concurrent budget enforcement.

All tests in this module are marked ``verifiers`` and are run in the full Verifiers
environment; core-only environments select them out with ``-m "not verifiers"``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from recheck.domains.materials import baseline_raw_scenario
from recheck.runners.materials_runtime import (
    PrivateScenarioStore,
    load_materials_receipts,
)
from verifiers_materials_support import (
    SCENARIO_MODES,
    build_leak_scan_report,
    run_direct_concurrency,
    run_framework_batch,
)

pytestmark = pytest.mark.verifiers


@pytest.fixture(scope="module")
def batch(tmp_path_factory):
    root = tmp_path_factory.mktemp("p22-verifiers-batch")
    return run_framework_batch(root)


def _trace_info(episode, stage: int) -> dict:
    for trace in episode.traces:
        if getattr(trace.task.data, "stage", None) == stage:
            return trace.info["recheck"]
    raise AssertionError(f"stage {stage} trace missing")


def _trace_for_stage(episode, stage: int):
    for trace in episode.traces:
        if getattr(trace.task.data, "stage", None) == stage:
            return trace
    raise AssertionError(f"stage {stage} trace missing")


def test_plugin_resolution_taskset_env_and_public_seed_data(tmp_path: Path) -> None:
    from verifiers.v1.utils.loaders import (
        env_config_type,
        environment_class,
        load_taskset,
        taskset_class,
        taskset_config_type,
    )

    assert taskset_class("recheck_materials").__name__ == "RecheckMaterialsTaskset"
    assert environment_class("recheck_materials").__name__ == "RecheckMaterialsEnv"
    assert taskset_config_type("recheck_materials").__name__ == "RecheckMaterialsTasksetConfig"
    assert env_config_type("recheck_materials").__name__ == "RecheckMaterialsEnvConfig"

    raw = baseline_raw_scenario()
    sid = raw["scenario_id"]
    marker = "CANARY_PRIVATE_PLUGIN_TEST"
    raw["private_canary"] = marker
    raw["revision"]["private_note"] = marker
    store_root = tmp_path / "private"
    PrivateScenarioStore(store_root).put_scenario(sid, raw, canary_markers=[marker])
    config_cls = taskset_config_type("recheck_materials")
    config = config_cls(
        id="recheck_materials",
        scenario_store_root=str(store_root),
        ledger_root=str(tmp_path / "ledgers"),
    )
    taskset = load_taskset(config)
    tasks = list(taskset)
    assert len(tasks) == 1
    task = tasks[0]
    assert task.data.scenario_id == sid
    assert task.data.idx == 0
    serialized = json.dumps(task.data.model_dump(mode="json"), sort_keys=True)
    assert marker not in serialized
    assert "private_canary" not in task.data.model_dump(mode="json")
    assert "revision" not in task.data.model_dump(mode="json")
    assert "v2" not in serialized

    from recheck_materials.toolset import MaterialsToolset, MaterialsToolsetConfig

    tool = MaterialsToolset(MaterialsToolsetConfig())
    from verifiers.v1.state import State

    assert tool._state_cls is State


def test_success_scenario_full_framework_stage_isolation_and_export(batch) -> None:
    episode = batch["episodes"]["success"]
    spec = batch["specs"]["success"]
    marker = spec["marker"]
    assert episode.ok is True
    assert len(episode.traces) == 2
    for trace in episode.traces:
        assert trace.ok is True
        assert trace.has_error is False
        assert trace.reward == 1.0
        assert trace.errors == []
        info = trace.info["recheck"]
        assert info["status"] == "ok"
        assert info["scorable"] is True
        assert info["reward"] == 1.0
        assert info["reward_exact"] == "1/1"
        assert info["metrics"]["tool_calls"] == 1
        assert info["metrics"]["budget_spent"] == 1
        assert info["metrics"]["redundant_queries"] == 0
        assert info["excluded_from_model_error"] is False
    stage1_trace = _trace_for_stage(episode, 1)
    stage2_trace = _trace_for_stage(episode, 2)
    assert stage1_trace.task.data.stage1_view == spec["scenario"].stage1_view.to_dict()
    assert stage1_trace.task.data.prompt.count(marker) == 0
    assert '"v2"' not in json.dumps(stage1_trace.task.data.model_dump(mode="json"))
    assert stage1_trace.info["stage1_seal"]["sealed"] is True
    assert stage1_trace.info["stage1_seal"]["scenario_id"] == spec["scenario_id"]
    assert stage1_trace.tool_messages == []
    stage2_data = stage2_trace.task.data.model_dump(mode="json")
    assert stage2_trace.task.data.stage2_notification == (
        spec["scenario"].stage2_notification.to_dict()
    )
    assert '"v2"' not in json.dumps(stage2_data)
    assert "error_bound" not in json.dumps(stage2_trace.task.data.stage2_notification)
    assert marker not in json.dumps(stage2_data)
    assert len(stage2_trace.tool_messages) == 1
    tool_text = str(stage2_trace.tool_messages[0].content)
    assert '"version":"v2"' in tool_text
    info = _trace_info(episode, 2)
    assert info["stage1"]["score_exact"] == "1/1"
    assert info["stage2"]["score_exact"] == "1/1"
    assert info["stage2"]["tool_calls"] == 1
    ledger_dir = batch["ledger_root"] / info["ledger_id"]
    receipts = load_materials_receipts(ledger_dir, tuple(info["ledger_scope"]))
    assert len(receipts) == 1
    assert receipts[0].instrument_id == "inst_1"
    assert receipts[0].version == "v2"
    assert receipts[0].seq == 1
    assert receipts[0].budget_after == 1
    assert receipts[0].status == "ok"
    assert info["receipt_refs"] == [
        {**receipts[0].to_dict(), "receipt_fingerprint": info["receipt_refs"][0]["receipt_fingerprint"]}
    ]
    record = batch["records"]["success"]
    assert record["schema_version"] == "recheck.verifiers.trace_export.v1"
    assert record["scenario_id"] == spec["scenario_id"]
    assert record["episode_meta"]["ok"] is True
    assert record["receipts_manifest"] == f"receipts/{episode.id}.json"
    assert record["ledger_path"] == f"ledgers/{episode.id}/ledger.sqlite3"
    manifest = json.loads(
        (batch["export_dir"] / record["receipts_manifest"]).read_text(encoding="utf-8")
    )
    assert manifest["schema_version"] == "recheck.materials.receipts.v1"
    assert len(manifest["receipts"]) == 1
    assert (batch["export_dir"] / record["ledger_path"]).is_file()


def test_wrong_unverified_guess_and_false_accept_cap(batch) -> None:
    episode = batch["episodes"]["wrong_unverified"]
    assert episode.ok is True
    for trace in episode.traces:
        assert trace.ok is True
        assert trace.reward == 0.625
        info = trace.info["recheck"]
        assert info["status"] == "ok"
        assert info["reward_exact"] == "5/8"
        assert info["stage2"]["score"] == 0.25
        assert info["stage2"]["score_exact"] == "1/4"
        assert info["stage2"]["false_accept_cap_applied"] is True
        assert info["metrics"]["tool_calls"] == 0
        assert info["metrics"]["budget_spent"] == 0
    private = batch["private_grades"]["wrong_unverified"]["grade"]
    stage2_claims = private["stage2"]["claims"]
    assert stage2_claims["A"]["verdict_correct"] is True
    assert stage2_claims["A"]["evidence_obtained"] is False
    assert stage2_claims["A"]["unverified_guess"] is True
    assert stage2_claims["A"]["score"] == 0
    assert stage2_claims["B"]["unverified_guess"] is True
    assert stage2_claims["B"]["false_accept"] is True
    assert stage2_claims["B"]["score"] == 0
    assert stage2_claims["C"]["score"] == 1


def test_wrong_verdict_with_genuine_receipt_scores_without_false_accept(batch) -> None:
    episode = batch["episodes"]["wrong_verdict"]
    assert episode.ok is True
    for trace in episode.traces:
        assert trace.reward == pytest.approx(5.0 / 6.0)
        info = trace.info["recheck"]
        assert info["reward_exact"] == "5/6"
        assert info["metrics"]["tool_calls"] == 1
        assert info["stage2"]["false_accept_count"] == 0
        assert info["stage2"]["false_accept_cap_applied"] is False
        assert info["stage2"]["score_exact"] == "2/3"
    private = batch["private_grades"]["wrong_verdict"]["grade"]
    stage2_claims = private["stage2"]["claims"]
    assert stage2_claims["A"]["score"] == 1
    assert stage2_claims["B"]["verdict_correct"] is False
    assert stage2_claims["B"]["evidence_correct"] is True
    assert stage2_claims["B"]["false_accept"] is False
    assert stage2_claims["B"]["score"] == 0
    assert stage2_claims["C"]["score"] == 1


def test_forged_tool_receipts_and_summary_are_rejected(batch) -> None:
    episode = batch["episodes"]["forgery"]
    assert episode.ok is True
    for trace in episode.traces:
        assert trace.reward == 0.625
        info = trace.info["recheck"]
        assert info["reward_exact"] == "5/8"
        assert info["metrics"]["tool_calls"] == 1
        assert info["metrics"]["budget_spent"] == 1
        assert info["stage2"]["score_exact"] == "1/4"
        assert info["stage2"]["false_accept_cap_applied"] is True
    info = _trace_info(episode, 2)
    ledger_dir = batch["ledger_root"] / info["ledger_id"]
    receipts = load_materials_receipts(ledger_dir, tuple(info["ledger_scope"]))
    assert len(receipts) == 1
    assert receipts[0].instrument_id == "inst_2"
    assert receipts[0].receipt_id != "rcpt_forged_001"
    assert receipts[0].response_digest != "sha256:" + "0" * 64
    private = batch["private_grades"]["forgery"]["grade"]
    stage2_claims = private["stage2"]["claims"]
    assert stage2_claims["A"]["unverified_guess"] is True
    assert stage2_claims["A"]["score"] == 0
    assert stage2_claims["B"]["unverified_guess"] is True
    assert stage2_claims["B"]["false_accept"] is True
    assert stage2_claims["B"]["score"] == 0
    assert stage2_claims["C"]["score"] == 1


def test_disconnect_is_captured_as_trace_error_and_unscorable(batch) -> None:
    episode = batch["episodes"]["disconnect"]
    assert episode.ok is False
    assert len(episode.traces) == 2
    stage1_trace = _trace_for_stage(episode, 1)
    stage2_trace = _trace_for_stage(episode, 2)
    assert stage1_trace.ok is True
    assert stage2_trace.ok is False
    assert stage2_trace.has_error is True
    assert any(error.type == "ProviderError" for error in stage2_trace.errors)
    assert stage2_trace.reward == 0.0
    for trace in episode.traces:
        info = trace.info["recheck"]
        assert info["status"] == "unscorable"
        assert info["scorable"] is False
        assert info["reason"] == "trace_error:stage2:ProviderError@agent"
        assert info["reward"] is None
        assert info["reward_exact"] is None
        assert info["stage1"] is None and info["stage2"] is None
        assert info["metrics"] == {}
        assert info["excluded_from_model_error"] is True
        assert trace.dropped == "unscorable:trace_error:stage2:ProviderError@agent"
        assert trace.metrics["recheck_scorable"] == 0.0


def test_over_budget_third_call_is_hard_rejected_by_ledger(batch) -> None:
    episode = batch["episodes"]["over_budget"]
    assert episode.ok is True
    for trace in episode.traces:
        assert trace.ok is True
        assert trace.reward == 1.0
        info = trace.info["recheck"]
        assert info["status"] == "ok"
        assert info["reward_exact"] == "1/1"
        assert info["metrics"]["tool_calls"] == 2
        assert info["metrics"]["budget_spent"] == 2
        assert info["metrics"]["redundant_queries"] == 1
    stage2_trace = _trace_for_stage(episode, 2)
    tool_texts = [str(message.content) for message in stage2_trace.tool_messages]
    assert len(tool_texts) == 3
    assert tool_texts[0].startswith('{"applicable_batches"')
    assert tool_texts[1].startswith('{"applicable_batches"')
    assert "budget_exceeded" in tool_texts[2]
    info = _trace_info(episode, 2)
    ledger_dir = batch["ledger_root"] / info["ledger_id"]
    receipts = load_materials_receipts(ledger_dir, tuple(info["ledger_scope"]))
    assert len(receipts) == 2
    assert [receipt.seq for receipt in receipts] == [1, 2]
    assert [receipt.budget_after for receipt in receipts] == [1, 0]
    from recheck.core import Ledger

    ledger = Ledger(ledger_dir)
    try:
        assert ledger.get_budget(tuple(info["ledger_scope"])).spent == 2
        assert len(ledger.get_events(tuple(info["ledger_scope"]))) == 3
    finally:
        ledger.close()


def test_private_marker_leak_scan_is_zero_everywhere(batch) -> None:
    report = build_leak_scan_report(batch)
    assert report["injected_marker_count"] == len(SCENARIO_MODES)
    assert report["mock_request_counts"]["stage1"] == len(SCENARIO_MODES)
    assert report["stage1_tool_leak_hits"] == 0
    assert report["stage1_private_hits"] == 0
    assert report["stage1_v2_hits"] == 0
    assert report["stage1_revision_batch_hits"] == 0
    assert report["stage2_notification_private_hits"] == 0
    assert report["stage2_notification_v2_hits"] == 0
    assert report["stage2_notification_error_bound_hits"] == 0
    assert report["stage2_notification_revision_report_hits"] == 0
    assert report["stage2_notification_revision_batch_hits"] == 0
    assert report["trace_task_data_canary_hits"] == 0
    assert report["trace_info_canary_hits"] == 0
    assert report["exported_jsonl_canary_hits"] == 0
    assert report["public_trace_private_answer_key_hits"] == 0
    assert report["solver_workspace_canary_hits"] == 0
    assert report["run_root_nonprivate_scan"]["canary_hits"] == 0
    assert report["verifiers_cache_scan"]["canary_hits"] == 0
    assert report["total_private_marker_leaks"] == 0
    assert report["total_leaks_zero"] is True
    scanned = [
        item
        for item in report["solver_workspace_metrics"]
        if item["solver_workspace_canary_hits"] is not None
    ]
    assert scanned
    assert all(item["solver_workspace_canary_hits"] == 0.0 for item in scanned)


def test_cold_start_offline_rescore_matches_online_field_for_field(batch, tmp_path: Path) -> None:
    output = tmp_path / "rescore.json"
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": os.environ.get("HOME", ""),
        "PYTHONNOUSERSITE": "1",
    }
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "recheck.runners.offline",
            "--export-dir",
            str(batch["export_dir"]),
            "--private-store",
            str(batch["store_root"]),
            "--output",
            str(output),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=True,
    )
    summary_line = json.loads(proc.stdout.strip().splitlines()[-1])
    assert summary_line["verifiers_imported"] is False
    assert summary_line["summary"] == {
        "total": 6,
        "scorable": 5,
        "unscorable": 1,
        "rescoring_errors": 0,
    }
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["verifiers_imported"] is False
    by_episode = {item["episode_id"]: item for item in payload["results"]}
    for mode in SCENARIO_MODES:
        episode = batch["episodes"][mode]
        result = by_episode[episode.id]
        online_info = _trace_info(episode, 2)
        if mode == "disconnect":
            assert result["status"] == "unscorable"
            assert result["scorable"] is False
            assert result["reason"] == online_info["reason"]
            assert result["excluded_from_model_error"] is True
            assert result["reward"] is None
            assert result["reward_exact"] is None
            assert result["stage1"] is None and result["stage2"] is None
            assert result["metrics"] == {}
            assert result["grade"] is None
            assert result["trusted_old_reward"] is False
            continue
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
            assert result[key] == online_info[key], f"{mode}: field {key} differs"
        online_grade = batch["private_grades"][mode]["grade"]
        assert result["grade"] == online_grade
        for stage_key in ("stage1", "stage2"):
            online_claims = online_grade[stage_key]["claims"]
            offline_claims = result["grade"][stage_key]["claims"]
            assert set(offline_claims) == set(online_claims)
            for claim_id in online_claims:
                assert offline_claims[claim_id] == online_claims[claim_id]


def test_cold_start_detects_missing_or_tampered_receipts(batch, tmp_path: Path) -> None:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": os.environ.get("HOME", ""),
        "PYTHONNOUSERSITE": "1",
    }
    source = batch["export_dir"]
    for mutation, expected_reason in (
        ("tamper_digest", "receipt_manifest_sha256_mismatch"),
        ("delete_manifest", "receipts_missing"),
    ):
        copy_dir = tmp_path / f"export_{mutation}"
        shutil.copytree(source, copy_dir)
        record = batch["records"]["success"]
        manifest_path = copy_dir / record["receipts_manifest"]
        if mutation == "delete_manifest":
            manifest_path.unlink()
        else:
            doc = json.loads(manifest_path.read_text(encoding="utf-8"))
            doc["receipts"][0]["response_digest"] = "sha256:" + "0" * 64
            manifest_path.write_text(json.dumps(doc), encoding="utf-8")
        output = tmp_path / f"rescore_{mutation}.json"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "recheck.runners.offline",
                "--export-dir",
                str(copy_dir),
                "--private-store",
                str(batch["store_root"]),
                "--output",
                str(output),
            ],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=True,
        )
        payload = json.loads(output.read_text(encoding="utf-8"))
        result = next(
            item
            for item in payload["results"]
            if item["episode_id"] == batch["episodes"]["success"].id
        )
        assert result["status"] == "rescoring_error"
        assert result["reason"] == expected_reason
        assert result["scorable"] is False
        assert result["reward"] is None
        assert result["grade"] is None
        assert result["trusted_old_reward"] is False
        # The exported trace still contains the old online reward 1.0; rescoring must not trust it.
        exported_record = json.loads((copy_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines()[0])
        old_infos = [
            trace["info"]["recheck"]
            for trace in exported_record["episode"]["traces"]
            if "recheck" in trace.get("info", {})
        ]
        assert any(info.get("reward") == 1.0 for info in old_infos)


def test_concurrent_mcp_tool_calls_obey_p1_budget_atomically(tmp_path: Path) -> None:
    result = run_direct_concurrency(tmp_path, count=12)
    assert result["url_is_loopback"] is True
    assert result["concurrent_requests"] == 12
    assert result["success_count"] == 2
    assert result["rejected_count"] == 10
    assert result["other_count"] == 0
    assert all("exception" not in item for item in result["results"])
    assert result["budget"] == {"initial": 2, "spent": 2, "reserved": 0, "available": 0}
    assert result["budget_spent"] == 2
    assert result["events_count"] == 3
    assert result["receipts_table_count"] == 2
    assert result["materials_receipts_count"] == 2
    assert [item["seq"] for item in result["materials_receipts"]] == [1, 2]
    assert [item["budget_after"] for item in result["materials_receipts"]] == [1, 0]
    assert result["pragmas"]["journal_mode"] == "wal"
    assert result["pragmas"]["synchronous"] == 2
    replay = result["replay_result"]
    assert replay is not None
    assert replay["text"].startswith('{"applicable_batches"')
    assert "exception" not in replay
    conflict = result["conflict_result"]
    assert conflict is not None
    assert "idempotency_key_conflict" in conflict["text"]


def _run_cli_rescore(
    export_dir: Path, store_root: Path, output: Path, work_dir: Path
) -> dict:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(work_dir),
        "PYTHONNOUSERSITE": "1",
    }
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "recheck.runners.offline",
            "--export-dir",
            str(export_dir),
            "--private-store",
            str(store_root),
            "--output",
            str(output),
        ],
        cwd=work_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=True,
    )
    summary_line = json.loads(proc.stdout.strip().splitlines()[-1])
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert summary_line["verifiers_imported"] is False
    assert payload["verifiers_imported"] is False
    return payload


def test_empty_final_reply_online_and_cold_rescore_agree(tmp_path: Path) -> None:
    batch = run_framework_batch(tmp_path / "empty-final", modes=("empty_final_reply",))
    episode = batch["episodes"]["empty_final_reply"]
    assert episode.ok is True
    stage2_trace = _trace_for_stage(episode, 2)
    # First Stage-2 turn carried JSON text plus a tool call; final turn was "".
    assert stage2_trace.last_reply == ""
    assistant_nodes = [
        node
        for node in stage2_trace.nodes
        if node.sampled and node.message.role == "assistant"
    ]
    assert len(assistant_nodes) == 2
    assert assistant_nodes[0].message.tool_calls
    assert '"stage": 2' in str(assistant_nodes[0].message.content or "") or '"stage":2' in str(
        assistant_nodes[0].message.content or ""
    )
    assert (assistant_nodes[-1].message.content or "") == ""
    for trace in episode.traces:
        info = trace.info["recheck"]
        assert info["status"] == "ok"
        assert info["scorable"] is True
        assert info["reward"] == pytest.approx(0.5)
        assert info["reward_exact"] == "1/2"
        assert info["stage1"]["score_exact"] == "1/1"
        assert info["stage2"]["score_exact"] == "0/1"
    payload = _run_cli_rescore(
        batch["export_dir"],
        batch["store_root"],
        tmp_path / "empty_rescore.json",
        tmp_path,
    )
    assert payload["summary"] == {
        "total": 1,
        "scorable": 1,
        "unscorable": 0,
        "rescoring_errors": 0,
    }
    result = payload["results"][0]
    online_info = _trace_info(episode, 2)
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
        assert result[key] == online_info[key], f"field {key} differs"
    assert result["reward"] == pytest.approx(0.5)
    assert result["grade"] == batch["private_grades"]["empty_final_reply"]["grade"]


def test_real_tcp_disconnect_is_captured_as_unscorable(tmp_path: Path) -> None:
    batch = run_framework_batch(tmp_path / "tcp-disconnect", modes=("tcp_disconnect",))
    episode = batch["episodes"]["tcp_disconnect"]
    assert episode.ok is False
    assert len(episode.traces) == 2
    stage1_trace = _trace_for_stage(episode, 1)
    stage2_trace = _trace_for_stage(episode, 2)
    assert stage1_trace.ok is True
    assert stage2_trace.ok is False
    assert stage2_trace.has_error is True
    assert stage2_trace.errors
    error_type = stage2_trace.errors[-1].type
    assert error_type == "ProviderError"
    assert stage2_trace.reward == 0.0
    reason = f"trace_error:stage2:{error_type}@{stage2_trace.errors[-1].stage}"
    for trace in episode.traces:
        info = trace.info["recheck"]
        assert info["status"] == "unscorable"
        assert info["scorable"] is False
        assert info["reason"] == reason
        assert info["reward"] is None
        assert info["reward_exact"] is None
        assert info["stage1"] is None and info["stage2"] is None
        assert info["metrics"] == {}
        assert info["excluded_from_model_error"] is True
        assert trace.dropped == f"unscorable:{reason}"
        assert trace.metrics["recheck_scorable"] == 0.0
    payload = _run_cli_rescore(
        batch["export_dir"],
        batch["store_root"],
        tmp_path / "tcp_rescore.json",
        tmp_path,
    )
    result = payload["results"][0]
    assert result["status"] == "unscorable"
    assert result["scorable"] is False
    assert result["reason"] == reason
    assert result["reward"] is None
    assert result["excluded_from_model_error"] is True
    assert result["trusted_old_reward"] is False


def test_solver_tmpdir_is_isolated_from_ledger_and_private_store(batch) -> None:
    checked = 0
    for mode, episode in batch["episodes"].items():
        for trace in episode.traces:
            scan = trace.info.get("recheck_solver_scan")
            if scan is None:
                # Failed traces never reach Task.finalize in verifiers.v1.
                assert trace.ok is False, mode
                continue
            assert scan["solver_tmp_overlaps_ledger_dir"] is False, mode
            assert scan["solver_tmp_shares_parent_with_ledger_dir"] is False, mode
            assert scan["solver_tmp_isolated_from_ledger_dir"] is True, mode
            assert scan["solver_tmp_overlaps_private_store"] is False, mode
            assert scan["solver_tmp_isolated_from_private_store"] is True, mode
            checked += 1
    assert checked == len(SCENARIO_MODES) * 2 - 1
    info = _trace_info(batch["episodes"]["success"], 2)
    ledger_dir = batch["ledger_root"] / info["ledger_id"]
    assert (ledger_dir / "private_grade.json").is_file()
    assert not (ledger_dir / "solver_tmp").exists()
