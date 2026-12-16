"""Real Rust SURE CLI integration and all 8 software-task fixtures (@pytest.mark.sure)."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from conftest import require_sure_binary

from recheck.domains.software.fixtures import (
    EXPECTED_RELEASE,
    FIXTURE_CATEGORIES,
    evaluate_all_fixtures,
    make_sure_client,
    rust_project_files,
    write_project,
)
from recheck.domains.software.json_report import parse_json_report_v3
from recheck.domains.software.sure_cli import (
    SURE_ENV_VAR,
    SureClient,
    collect_binary_manifest,
    ensure_store_outside_project,
    resolve_sure_bin,
)
from recheck.pins import PINNED_UPSTREAM_REPOS
from recheck.protocol import ProtocolError, ProtocolErrorCode

pytestmark = pytest.mark.sure


def test_real_sure_binary_manifest_doctor_and_version(tmp_path: Path) -> None:
    binary = require_sure_binary()
    manifest = collect_binary_manifest(binary)
    assert len(manifest["binary_sha256"]) == 64
    assert manifest["version_output"].startswith("SURE ")
    assert manifest["locked_repo_commit"] == PINNED_UPSTREAM_REPOS["SURE"]
    if manifest["repo_head_commit"] is not None:
        assert manifest["repo_head_commit"] == PINNED_UPSTREAM_REPOS["SURE"]
        assert manifest["repo_head_matches_lock"] is True

    client = make_sure_client(binary, tmp_path / "global", grant_host_confirmed=False)
    version = client.version()
    assert version.exit_code == 0
    assert version.execution_status == "ok"
    assert version.tool_error_kind is None
    assert "--store-dir" in version.argv and "--format" in version.argv
    assert version.envelope is not None
    assert version.envelope["command"] == "version"
    assert version.envelope["outcome"] == "ok"
    assert manifest["version_output"].startswith("SURE ")

    doctor = client.doctor()
    assert doctor.exit_code in (0, 1)
    assert doctor.execution_status in ("ok", "domain_not_clean")
    assert doctor.tool_error_kind is None
    assert isinstance(doctor.envelope, dict)
    assert doctor.envelope["command"] == "doctor"
    places = doctor.envelope["details"]["places"]
    assert places["store_location"] == "caller"
    assert Path(places["store_file"]["path"]) == (client.store_dir / "sure.db").resolve()
    assert client.anomaly_queue == []

    project = tmp_path / "project"
    project.mkdir()
    with pytest.raises(ProtocolError) as exc:
        ensure_store_outside_project(project / "store", project)
    assert exc.value.code == ProtocolErrorCode.INVALID_PATH


def test_real_sure_check_recheck_repair_isolated_store_and_json_v3(tmp_path: Path) -> None:
    binary = require_sure_binary()
    base = tmp_path / "cli_contract"
    project = base / "project"
    write_project(project, rust_project_files())
    client = make_sure_client(binary, base)

    executions = {
        "check": client.check(project),
        "repair": client.repair(project),
        "recheck": client.recheck(project),
    }
    for name, execution in executions.items():
        assert execution.exit_code in (0, 1), (name, execution.stderr[:500])
        assert execution.execution_status in ("ok", "domain_not_clean")
        assert execution.tool_error_kind is None
        assert execution.outcome in ("ok", "not_green")
        assert "--store-dir" in execution.argv
        assert str(client.store_dir) in execution.argv
        assert "--format" in execution.argv and "json" in execution.argv
        assert client.store_dir.resolve() not in project.resolve().parents
        assert execution.envelope is not None
        assert execution.envelope["protocol_version"] == 1
        assert execution.envelope["sure_version"].startswith("0.1.2")
        assert isinstance(execution.raw_report, dict)
        parsed = parse_json_report_v3(execution.raw_report, raw_envelope=execution.envelope)
        assert parsed.schema_version == 3
        assert parsed.stage_fingerprint_digest is not None
        assert len(parsed.stage_fingerprint_digest) == 64
        assert not parsed.blocking_findings
        assert not parsed.critical_not_checked
        assert parsed.totals.checked >= 1

    # Isolated store lives outside the project; no default or project store leaked in.
    assert (client.store_dir / "sure.db").exists()
    assert not list(project.rglob("sure.db"))
    assert not (project / ".sure").exists()
    assert client.anomaly_queue == []

    # Real exit code 5 is classified as tool error, never as a domain verdict.
    missing_client = make_sure_client(binary, base / "missing")
    missing_exec = missing_client.check(base / "does_not_exist_project")
    assert missing_exec.exit_code == 5
    assert missing_exec.execution_status == "tool_error"
    assert missing_exec.tool_error_kind == "exit_5"
    assert missing_exec.raw_report is None
    assert len(missing_client.anomaly_queue) == 1


def test_real_sure_all_eight_software_fixtures(tmp_path: Path) -> None:
    binary = require_sure_binary()
    manifest = collect_binary_manifest(binary)
    results = evaluate_all_fixtures(
        tmp_path / "fixtures_work",
        binary,
        version_output=manifest["version_output"],
    )
    assert results["sure_binary_manifest"]["repo_head_matches_lock"] is True
    assert results["sure_doctor"]["execution_status"] in ("ok", "domain_not_clean")
    assert results["sure_doctor"]["outcome"] in ("ok", "not_green")
    assert results["sure_version"]["stdout"].strip().startswith("{")
    assert results["sure_version"]["manifest_version_output"].startswith("SURE ")
    summary = results["summary"]
    assert summary["fixture_count"] == 8
    assert summary["categories"] == list(FIXTURE_CATEGORIES)
    assert summary["all_fixtures_passed"] is True, summary["failed_fixtures"]
    assert summary["passed_fixtures"] == 8
    assert summary["false_pass_count"] == 0
    assert summary["false_pass_events"] == []
    assert summary["true_pass_allowed"] is True
    assert summary["missing_check_kept_open"] is True
    assert summary["independent_reuse_verified"] is True
    assert summary["shared_regression_verified"] is True
    assert summary["case_conflict_verified"] is True
    by_category = {item["category"]: item for item in results["fixtures"]}
    assert set(by_category) == set(FIXTURE_CATEGORIES)
    for category, item in by_category.items():
        assert item["passed"] is True, (category, item["assertions"])
        assert item["false_pass"] is False
        assert all(item["assertions"].values()), (category, item["assertions"])
        expected_pass = EXPECTED_RELEASE[category]
        assert bool(item["verdict"]["pass"]) is expected_pass, category
        if not expected_pass:
            assert item["contract"]["status"] == "open"
            assert item["verdict"]["hand_off_allowed"] is False
        else:
            assert item["contract"]["status"] == "closed"
            assert item["verdict"]["hand_off_allowed"] is True
    assert by_category["true_pass"]["sure_invocations"][0]["exit_code"] == 1
    assert by_category["true_pass"]["sure_invocations"][0]["execution_status"] == "domain_not_clean"
    assert by_category["shared_component_regression"]["assertions"]["regression_detected"] is True
    assert by_category["unknown_schema"]["subcases"]["schema_version_4"]["abort_code"] == (
        ProtocolErrorCode.UNKNOWN_MAJOR_VERSION.value
    )
    assert by_category["unknown_schema"]["subcases"]["missing_required_field_totals"]["abort_code"] == (
        ProtocolErrorCode.MISSING_REQUIRED_FIELD.value
    )
    assert by_category["unknown_schema"]["claim_checks_contract"]["passed"] is True
    assert by_category["case_conflict"]["error_code"] == (
        ProtocolErrorCode.WORKSPACE_CASE_CONFLICT.value
    )
