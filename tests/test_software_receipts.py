"""P4.2 independent fixed-check receipts, repair contract, and control-flow reuse."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from recheck.domains.software.checkers import (
    CHECKER_DIGEST,
    FixedCheckRunner,
    ReceiptStore,
    compute_input_digest,
    compute_project_fingerprint,
    validate_receipt,
)
from recheck.domains.software.control_reuse import (
    analyze_change_with_graph,
    build_software_dependency_graph,
    run_control_reuse_proof,
)
from recheck.domains.software.json_report import parse_json_report_v3
from recheck.domains.software.repair_contract import evaluate_repair_contract
from recheck.protocol import ProtocolError, ProtocolErrorCode
from recheck.protocol.canonical import sha256_prefixed


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _spec(check_id: str, *, inputs: list[str], mode: str = "always_pass", **extra) -> dict:
    spec: dict = {
        "check_id": check_id,
        "description": f"unit test check {check_id}",
        "mode": mode,
        "input_paths": inputs,
        "coverage": {
            "module_paths": inputs,
            "is_complete": True,
            "dependency_manifest_complete": True,
        },
    }
    spec.update(extra)
    return spec


def _valid_report_dict(**overrides) -> dict:
    report = {
        "schema_version": 3,
        "project_fingerprint": "fp_unit",
        "aggregate": {"severity": "needs_attention", "headline": "headline", "is_green": False},
        "ready_for_hand_off": True,
        "must_caveat_requirements": False,
        "capability": {"tier": 0, "summary": "summary", "blind_spots": []},
        "findings": [],
        "not_checked": [],
        "totals": {"checked": 1, "skipped": 0, "could_not_run": 0, "open_findings": 0},
    }
    report.update(overrides)
    return report


def test_project_fingerprint_stable_and_ignores_caches(tmp_path: Path) -> None:
    project = tmp_path / "project"
    _write(project / "src" / "a.py", "VALUE = 1\n")
    _write(project / "README.md", "hello\n")
    fp1 = compute_project_fingerprint(project)
    fp2 = compute_project_fingerprint(project)
    assert fp1 == fp2 and fp1.startswith("sha256:") and len(fp1) == 71
    _write(project / "target" / "out.bin", "build")
    _write(project / ".sure" / "cache", "cache")
    _write(project / "__pycache__" / "x.pyc", "pyc")
    assert compute_project_fingerprint(project) == fp1
    _write(project / "src" / "a.py", "VALUE = 2\n")
    assert compute_project_fingerprint(project) != fp1


def test_fixed_checker_receipt_fields_immutability_and_input_digest(tmp_path: Path) -> None:
    project = tmp_path / "project"
    _write(project / "src" / "feature_a.txt", "feature_a_ok\n")
    store = ReceiptStore(tmp_path / "receipts")
    runner = FixedCheckRunner(project, store)
    spec = _spec(
        "check:feature_a",
        inputs=["src/feature_a.txt"],
        mode="file_contains",
        file="src/feature_a.txt",
        expected_substring="feature_a_ok",
    )
    receipt = runner.run(spec)
    validate_receipt(receipt)
    for field in (
        "check_id",
        "checker_digest",
        "input_digest",
        "result",
        "artifact_hash",
        "coverage",
        "project_fingerprint",
    ):
        assert field in receipt
    assert receipt["result"] == "pass"
    assert receipt["check_id"] == "check:feature_a"
    assert receipt["checker_digest"] == CHECKER_DIGEST
    assert receipt["input_digest"].startswith("sha256:")
    assert receipt["artifact_hash"].startswith("sha256:")
    assert receipt["coverage"]["is_complete"] is True
    assert receipt["project_fingerprint"] == compute_project_fingerprint(project)
    assert receipt["receipt_hash"].startswith("sha256:")
    assert store.for_check("check:feature_a")[0] == receipt

    # Re-putting identical content is idempotent and leaves bytes unchanged.
    path = store.receipt_path("check:feature_a", receipt["receipt_hash"].split(":", 1)[1])
    original_bytes = path.read_bytes()
    store.put(receipt)
    assert path.read_bytes() == original_bytes

    # Tampering with a stored receipt is detected on load.
    tampered = json.loads(original_bytes)
    tampered["result"] = "fail"
    path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ProtocolError) as exc_tamper:
        store.load(path)
    assert exc_tamper.value.code == ProtocolErrorCode.OBJECT_HASH_MISMATCH
    path.write_bytes(original_bytes)

    # Same hash with different content is refused as an immutable receipt overwrite.
    forged = dict(receipt)
    forged["result"] = "fail"
    with pytest.raises(ProtocolError) as exc_forge:
        store.put(forged)
    assert exc_forge.value.code == ProtocolErrorCode.SOFTWARE_CHECK_ERROR

    # A real input change changes input_digest and the fail result is recorded.
    _write(project / "src" / "feature_a.txt", "changed\n")
    digest2, missing, existing = compute_input_digest(project, ["src/feature_a.txt"])
    assert missing == [] and existing == ["src/feature_a.txt"]
    assert digest2 != receipt["input_digest"]
    failing = runner.run(spec)
    assert failing["result"] == "fail"
    assert failing["input_digest"] == digest2
    assert failing["receipt_hash"] != receipt["receipt_hash"]


def test_fixed_checker_fault_modes_are_errors_and_queued(tmp_path: Path) -> None:
    project = tmp_path / "project"
    _write(project / "src" / "x.txt", "x\n")
    store = ReceiptStore(tmp_path / "receipts")
    runner = FixedCheckRunner(project, store)
    results = {}
    for check_id, fault, timeout in (
        ("check:fault_exit5", "exit_5", 5.0),
        ("check:fault_crash", "crash", 5.0),
        ("check:fault_non_json", "non_json", 5.0),
        ("check:fault_timeout", "timeout", 0.3),
    ):
        spec = _spec("check:x", inputs=["src/x.txt"], fault=fault, timeout_seconds=timeout)
        spec["check_id"] = check_id
        results[check_id] = runner.run(spec)
    kinds = {a["kind"] for a in runner.anomaly_queue}
    assert {"exit_5", "crash_exit_1", "non_json", "timeout"} <= kinds
    for check_id, receipt in results.items():
        assert receipt["result"] == "error"
        assert receipt["anomaly"] is not None
        assert receipt["anomaly"]["queue"] == "checker_anomalies"
        assert receipt["artifact_hash"].startswith("sha256:")
    assert results["check:fault_exit5"]["anomaly"]["kind"] == "exit_5"
    assert results["check:fault_non_json"]["anomaly"]["kind"] == "non_json"
    assert results["check:fault_timeout"]["anomaly"]["kind"] == "timeout"


def test_repair_contract_requires_every_receipt_pass_complete_and_clean(tmp_path: Path) -> None:
    project = tmp_path / "project"
    _write(project / "src" / "a.txt", "ok_a\n")
    _write(project / "src" / "b.txt", "ok_b\n")
    store = ReceiptStore(tmp_path / "receipts")
    runner = FixedCheckRunner(project, store)
    spec_a = _spec(
        "check:a",
        inputs=["src/a.txt"],
        mode="file_contains",
        file="src/a.txt",
        expected_substring="ok_a",
    )
    spec_b = _spec(
        "check:b",
        inputs=["src/b.txt"],
        mode="file_contains",
        file="src/b.txt",
        expected_substring="ok_b",
    )
    receipt_a = runner.run(spec_a)
    receipt_b = runner.run(spec_b)
    fp = compute_project_fingerprint(project)
    currents = {"check:a": receipt_a["input_digest"], "check:b": receipt_b["input_digest"]}
    report = parse_json_report_v3(_valid_report_dict())

    closed = evaluate_repair_contract(
        ["check:a", "check:b"],
        {"check:a": receipt_a, "check:b": receipt_b},
        project_fingerprint=fp,
        current_input_digests=currents,
        sure_report=report,
    )
    assert closed["status"] == "closed" and closed["hand_off_allowed"] is True

    # Missing any single required receipt keeps the contract open.
    missing = evaluate_repair_contract(
        ["check:a", "check:b"],
        {"check:a": receipt_a},
        project_fingerprint=fp,
        current_input_digests=currents,
        sure_report=report,
    )
    assert missing["status"] == "open" and missing["missing_checks"] == ["check:b"]
    assert missing["hand_off_allowed"] is False

    # Failing check keeps it open.
    _write(project / "src" / "a.txt", "changed\n")
    failing_a = runner.run(spec_a)
    fail_contract = evaluate_repair_contract(
        ["check:a", "check:b"],
        {"check:a": failing_a, "check:b": receipt_b},
        project_fingerprint=fp,
        current_input_digests={"check:a": failing_a["input_digest"], "check:b": receipt_b["input_digest"]},
        sure_report=report,
    )
    assert fail_contract["status"] == "open"
    assert fail_contract["failed_checks"] == ["check:a"]

    # Tool-error receipt keeps it open and queues the anomaly.
    error_spec = _spec("check:b", inputs=["src/b.txt"], fault="exit_5")
    error_b = runner.run(error_spec)
    error_contract = evaluate_repair_contract(
        ["check:a", "check:b"],
        {"check:a": receipt_a, "check:b": error_b},
        project_fingerprint=fp,
        sure_report=report,
    )
    assert error_contract["status"] == "open"
    assert "check:b" in error_contract["error_checks"]
    assert error_contract["tool_anomalies"]

    # Incomplete coverage keeps it open.
    incomplete_spec = _spec(
        "check:b",
        inputs=["src/b.txt"],
        mode="file_contains",
        file="src/b.txt",
        expected_substring="ok_b",
    )
    incomplete_spec["coverage"]["dependency_manifest_complete"] = False
    incomplete_b = runner.run(incomplete_spec)
    assert incomplete_b["coverage"]["is_complete"] is False
    assert "missing_reliable_dependency_manifest" in incomplete_b["coverage"]["coverage_gaps"]
    cov_contract = evaluate_repair_contract(
        ["check:a", "check:b"],
        {"check:a": receipt_a, "check:b": incomplete_b},
        project_fingerprint=fp,
        sure_report=report,
    )
    assert cov_contract["status"] == "open"
    assert any(g["kind"] == "incomplete_check_coverage" for g in cov_contract["coverage_gaps"])

    # Stale input digest (old receipt against changed inputs) keeps it open.
    stale_contract = evaluate_repair_contract(
        ["check:a", "check:b"],
        {"check:a": receipt_a, "check:b": receipt_b},
        project_fingerprint=fp,
        current_input_digests={"check:a": failing_a["input_digest"], "check:b": receipt_b["input_digest"]},
        sure_report=report,
    )
    assert stale_contract["status"] == "open"
    assert any(s["check_id"] == "check:a" for s in stale_contract["stale_checks"])

    # Blocking SURE finding keeps it open even when receipts pass.
    blocking_report = parse_json_report_v3(
        _valid_report_dict(
            findings=[
                {
                    "id": "fnd_1",
                    "title": "run the tests",
                    "what": "failed",
                    "impact": "regression",
                    "severity": "Must fix",
                    "status": "Open",
                    "next_action": "fix",
                    "is_model_only": False,
                    "evidence_anchors": [],
                }
            ],
            totals={"checked": 1, "skipped": 0, "could_not_run": 0, "open_findings": 1},
        )
    )
    block_contract = evaluate_repair_contract(
        ["check:a", "check:b"],
        {"check:a": receipt_a, "check:b": receipt_b},
        project_fingerprint=fp,
        current_input_digests=currents,
        sure_report=blocking_report,
    )
    assert block_contract["status"] == "open"
    assert block_contract["open_blocking_findings"]

    # Critical not_checked coverage gap keeps it open.
    gap_report = parse_json_report_v3(
        _valid_report_dict(
            not_checked=[
                {"id": "chk_1", "title": "run the tests", "reason": "not authorized", "is_critical": True}
            ],
            totals={"checked": 0, "skipped": 1, "could_not_run": 0, "open_findings": 0},
        )
    )
    gap_contract = evaluate_repair_contract(
        ["check:a", "check:b"],
        {"check:a": receipt_a, "check:b": receipt_b},
        project_fingerprint=fp,
        current_input_digests=currents,
        sure_report=gap_report,
    )
    assert gap_contract["status"] == "open"
    assert any(g["kind"] == "sure_critical_not_checked" for g in gap_contract["coverage_gaps"])

    # Schema abort and case conflict each keep it open.
    abort_contract = evaluate_repair_contract(
        ["check:a", "check:b"],
        {"check:a": receipt_a, "check:b": receipt_b},
        project_fingerprint=fp,
        current_input_digests=currents,
        schema_abort={"error_code": ProtocolErrorCode.UNKNOWN_MAJOR_VERSION.value, "message": "v4"},
    )
    assert abort_contract["status"] == "open" and abort_contract["schema_abort"] is not None
    case_contract = evaluate_repair_contract(
        ["check:a", "check:b"],
        {"check:a": receipt_a, "check:b": receipt_b},
        project_fingerprint=fp,
        current_input_digests=currents,
        case_conflict={"error_code": ProtocolErrorCode.WORKSPACE_CASE_CONFLICT.value},
    )
    assert case_contract["status"] == "open" and case_contract["case_conflict"] is not None

    # Unknown fields on an otherwise valid report never rescue a failed check.
    unknown_report = parse_json_report_v3(
        _valid_report_dict(
            future_auto_release=True,
            findings=[
                {
                    "id": "fnd_1",
                    "title": "run the tests",
                    "what": "failed",
                    "impact": "regression",
                    "severity": "Must fix",
                    "status": "Open",
                    "next_action": "fix",
                    "is_model_only": False,
                    "evidence_anchors": [],
                }
            ],
        )
    )
    unknown_contract = evaluate_repair_contract(
        ["check:a"],
        {"check:a": failing_a},
        project_fingerprint=fp,
        current_input_digests={"check:a": failing_a["input_digest"]},
        sure_report=unknown_report,
    )
    assert unknown_contract["status"] == "open"


def test_software_task_reuses_ledger_graph_and_control_controller(tmp_path: Path) -> None:
    digest = sha256_prefixed(b"receipt")
    proof = run_control_reuse_proof(
        tmp_path,
        project_files={"src/shared.rs": "pub fn v() -> i32 { 1 }\n"},
        check_receipts=[
            {
                "check_id": "check:feature_a",
                "input_digest": digest,
                "result": "pass",
                "artifact_hash": digest,
                "receipt_hash": digest,
            },
            {
                "check_id": "check:independent",
                "input_digest": sha256_prefixed(b"receipt2"),
                "result": "pass",
                "artifact_hash": sha256_prefixed(b"artifact2"),
                "receipt_hash": sha256_prefixed(b"receipt2"),
            },
        ],
    )
    assert proof["passed"] is True
    assert proof["ledger"]["all_receipts_recorded"] is True
    assert proof["ledger"]["receipt_count"] == 2
    assert proof["dependency_graph"]["rebuilt_matches"] is True
    assert proof["dependency_graph"]["affected_checks"] == ["check:feature_a", "check:feature_b"]
    assert proof["dependency_graph"]["unaffected_checks"] == ["check:independent"]
    assert any(
        "missing_reliable_dependency" in codes
        for codes in proof["dependency_graph"]["coverage_gap_codes"].values()
    )
    assert proof["read_only_review"]["write_rejected"] is True
    assert proof["read_only_review"]["lease_untouched"] is True
    assert proof["control"]["pause_status"] == "applied"
    assert proof["control"]["resume_status"] == "applied"
    assert proof["control"]["takeover_status"] == "applied"
    assert proof["control"]["inject_status"] == "applied"
    assert proof["control"]["fork_status"] == "applied"
    assert proof["control"]["active_writer_after_takeover"] == "codex-dev"
    assert proof["control"]["handoff_goal"].startswith("Ship software fixture")
    assert proof["budget_and_lease"]["budget_preserved_across_pause_resume_takeover"] is True
    assert proof["budget_and_lease"]["retry_count_preserved"] is True
    assert proof["budget_and_lease"]["old_token_blocked_count"] >= 2
    assert proof["budget_and_lease"]["budget_paused"]["spent"] == 2
    assert proof["budget_and_lease"]["budget_paused"]["reserved"] == 2


def test_dependency_graph_structure_and_coverage_gaps() -> None:
    graph = build_software_dependency_graph()
    change = analyze_change_with_graph(graph, changed_module="shared")
    assert change["affected_checks"] == ["check:feature_a", "check:feature_b"]
    assert change["unaffected_checks"] == ["check:independent"]
    assert change["coverage_gap_nodes"] == []
    gap_graph = build_software_dependency_graph(unreliable_dependency_manifests=("check:feature_b",))
    snapshot = gap_graph.snapshot()
    assert snapshot["nodes"]["check:feature_b"]["coverage_gaps"] == ["missing_reliable_dependency"]
    assert snapshot["nodes"]["check:feature_a"]["coverage_gaps"] == []
