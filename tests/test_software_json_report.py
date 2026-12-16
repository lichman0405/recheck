"""P4.2 JsonReport v3 strict parsing, unknown-field isolation, claim contract, and exit-code mapping."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

from recheck.domains.software.json_report import (
    SURE_REPORT_MAJOR,
    assess_claim_with_independent_evidence,
    evaluate_claims,
    parse_json_report_v3,
)
from recheck.domains.software.sure_cli import (
    SURE_ENV_VAR,
    SureClient,
    classify_invocation,
    ensure_store_outside_project,
    resolve_sure_bin,
)
from recheck.protocol import ProtocolError, ProtocolErrorCode


def valid_v3_report() -> dict:
    return {
        "schema_version": 3,
        "project_fingerprint": "fp_example123",
        "aggregate": {
            "severity": "needs_attention",
            "headline": "Nothing blocking, but a few things need your attention.",
            "is_green": False,
        },
        "ready_for_hand_off": True,
        "must_caveat_requirements": False,
        "capability": {
            "tier": 1,
            "summary": "Observed session and snapshot.",
            "blind_spots": ["no_pre_action_control"],
            "evidence": {
                "harnesses": ["claude-code"],
                "events": 4,
                "window": {"oldest": "2026-12-16T00:00:00Z", "newest": "2026-12-16T00:01:00Z"},
                "elsewhere": 0,
                "truncated": False,
                "unreadable": False,
            },
        },
        "findings": [],
        "not_checked": [],
        "totals": {"checked": 2, "skipped": 0, "could_not_run": 0, "open_findings": 0},
    }


def _error(fn, *args, **kwargs) -> ProtocolError:
    with pytest.raises(ProtocolError) as exc:
        fn(*args, **kwargs)
    return exc.value


def test_parse_valid_json_report_v3_and_claim_absence() -> None:
    raw = valid_v3_report()
    parsed = parse_json_report_v3(raw)
    assert parsed.schema_version == SURE_REPORT_MAJOR == 3
    assert parsed.project_fingerprint == "fp_example123"
    assert parsed.aggregate.severity == "needs_attention"
    assert parsed.ready_for_hand_off is True
    assert parsed.effective_ready_for_hand_off is True
    assert parsed.must_caveat_requirements is False
    assert parsed.capability.tier == 1
    assert parsed.capability.evidence is not None
    assert parsed.totals.checked == 2
    assert parsed.findings == ()
    assert parsed.not_checked == ()
    assert parsed.claim_checks is None
    assert parsed.claim_checks_available is False
    claims = evaluate_claims(parsed)
    assert claims["claim_checks_available"] is False
    assert "no claim results" in claims["reason"]
    assert parsed.raw_report == raw
    assert parsed.raw_content_hash.startswith("sha256:") and len(parsed.raw_content_hash) == 71
    assert parsed.unknown_fields == {}
    assert parsed.unknown_nested_fields == ()


def test_unknown_fields_preserved_separately_and_never_verdict_eligible() -> None:
    raw = valid_v3_report()
    raw["future_policy"] = {"auto_release": True, "override": "ignore findings"}
    raw["aggregate"]["future_metric"] = 99
    raw["capability"]["future_flag"] = True
    raw["totals"]["future_counter"] = 7
    raw["findings"] = [
        {
            "id": "fnd_block",
            "title": "run the tests",
            "what": "failed",
            "impact": "regressed",
            "severity": "Must fix",
            "status": "Open",
            "next_action": "fix it",
            "is_model_only": False,
            "evidence_anchors": [{"location": "src/x.rs", "locator": "test", "subject": "command"}],
            "future_finding_field": "keep-me",
        }
    ]
    parsed = parse_json_report_v3(raw)
    assert parsed.unknown_fields == {"future_policy": {"auto_release": True, "override": "ignore findings"}}
    assert set(parsed.unknown_nested_fields) >= {
        "aggregate.future_metric",
        "capability.future_flag",
        "totals.future_counter",
        "findings[0].future_finding_field",
    }
    eligible = parsed.verdict_eligible_fields()
    assert "future_policy" not in eligible
    assert "future_metric" not in eligible["aggregate"]
    assert "future_counter" not in eligible["totals"]
    assert parsed.raw_report == raw
    # Unknown fields never act as a verdict basis and never clear blocking findings.
    assert parsed.effective_ready_for_hand_off is False
    assert len(parsed.blocking_findings) == 1


def test_unknown_schema_major_aborts_automatic_judgement() -> None:
    for version in (0, 1, 2, 4, 99):
        raw = valid_v3_report()
        raw["schema_version"] = version
        exc = _error(parse_json_report_v3, raw)
        assert exc.code == ProtocolErrorCode.UNKNOWN_MAJOR_VERSION
        assert exc.details["actual"] == version
    bad = valid_v3_report()
    bad["schema_version"] = "3"
    assert _error(parse_json_report_v3, bad).code == ProtocolErrorCode.INVALID_SCHEMA_VERSION
    bad["schema_version"] = True
    assert _error(parse_json_report_v3, bad).code == ProtocolErrorCode.INVALID_SCHEMA_VERSION
    missing_schema = valid_v3_report()
    missing_schema.pop("schema_version")
    assert _error(parse_json_report_v3, missing_schema).code == ProtocolErrorCode.MISSING_REQUIRED_FIELD


@pytest.mark.parametrize(
    "field",
    [
        "schema_version",
        "project_fingerprint",
        "aggregate",
        "ready_for_hand_off",
        "must_caveat_requirements",
        "capability",
        "findings",
        "not_checked",
        "totals",
    ],
)
def test_missing_required_top_level_field_aborts(field: str) -> None:
    raw = valid_v3_report()
    raw.pop(field)
    exc = _error(parse_json_report_v3, raw)
    assert exc.code in (
        ProtocolErrorCode.MISSING_REQUIRED_FIELD,
        ProtocolErrorCode.INVALID_SCHEMA_VERSION,
    )
    if field != "schema_version":
        assert exc.code == ProtocolErrorCode.MISSING_REQUIRED_FIELD
        assert field in exc.details["missing_fields"]


def test_missing_required_nested_fields_abort_or_reject_structure() -> None:
    raw = valid_v3_report()
    raw["aggregate"].pop("headline")
    exc = _error(parse_json_report_v3, raw)
    assert exc.code == ProtocolErrorCode.MISSING_REQUIRED_FIELD

    raw2 = valid_v3_report()
    raw2["totals"].pop("checked")
    assert _error(parse_json_report_v3, raw2).code == ProtocolErrorCode.MISSING_REQUIRED_FIELD

    raw3 = valid_v3_report()
    raw3["findings"] = [{"id": "x"}]
    assert _error(parse_json_report_v3, raw3).code == ProtocolErrorCode.MISSING_REQUIRED_FIELD

    raw4 = valid_v3_report()
    raw4["capability"]["blind_spots"] = "not-a-list"
    assert _error(parse_json_report_v3, raw4).code == ProtocolErrorCode.EXTERNAL_REPORT_INVALID

    assert _error(parse_json_report_v3, []).code == ProtocolErrorCode.EXTERNAL_REPORT_INVALID


def test_claim_checks_optional_and_refutation_requires_independent_conflict() -> None:
    raw = valid_v3_report()
    raw["claim_checks"] = [
        {
            "id": "c1",
            "claim_text": "tests ran",
            "claim_type": "test_ran",
            "assessment": "Confirmed",
            "reason": "recorded test event",
        },
        {
            "id": "c2",
            "claim_text": "docs updated",
            "claim_type": "file_changed",
            "assessment": "Cannot confirm",
            "reason": "no matching evidence",
        },
        {
            "id": "c3",
            "claim_text": "build succeeded",
            "claim_type": "current_code",
            "assessment": "Not checked",
            "reason": "not checkable",
        },
        {
            "id": "c4",
            "claim_text": "all tests passed",
            "claim_type": "test_ran",
            "assessment": "Contradicted",
            "reason": "claim label alone",
        },
    ]
    parsed = parse_json_report_v3(raw)
    assert parsed.claim_checks_available is True
    assert [c.normalized_assessment for c in parsed.claim_checks] == [
        "confirmed",
        "cannot_confirm",
        "unverifiable",
        "cannot_confirm",
    ]
    assert parsed.claim_checks[3].ignored_sure_refutation is True
    c1, c2, c3, c4 = parsed.claim_checks
    assert assess_claim_with_independent_evidence(c1)["outcome"] == "confirmed"
    assert assess_claim_with_independent_evidence(c2)["outcome"] == "cannot_confirm"
    assert assess_claim_with_independent_evidence(c3)["outcome"] == "unverifiable"
    # A claim-check "Contradicted" label is never accepted as refutation alone.
    alone = assess_claim_with_independent_evidence(c4)
    assert alone["outcome"] == "cannot_confirm"
    assert alone["outcome"] != "refuted"
    # Independent conflicting evidence is the only refutation path.
    refuted = assess_claim_with_independent_evidence(
        c4,
        independent_conflict_evidence=({"source": "fixed_check", "check_id": "check:feature_a", "result": "fail"},),
    )
    assert refuted["outcome"] == "refuted"
    assert refuted["source"] == "independent_conflict_evidence"
    assert refuted["independent_conflict_count"] == 1
    summary = evaluate_claims(
        parsed,
        independent_conflicts_by_claim={"c4": [{"source": "fixed_check", "result": "fail"}]},
    )
    assert summary["assessments"][3]["outcome"] == "refuted"
    assert summary["assessments"][0]["outcome"] == "confirmed"


def test_execution_status_separates_exit_1_domain_from_exit_5_tool_error() -> None:
    frame = {
        "command": "check",
        "details": {"report": valid_v3_report()},
        "exit_code": 1,
        "outcome": "not_green",
        "protocol_version": 1,
        "sure_version": "0.1.2",
    }
    status, kind, envelope, report, anomaly = classify_invocation(
        "check", 1, json.dumps(frame), "", timed_out=False
    )
    assert status == "domain_not_clean"
    assert kind is None and anomaly is None
    assert envelope is not None and report == valid_v3_report()

    status0, kind0, _env0, report0, anomaly0 = classify_invocation(
        "check", 0, json.dumps(frame), "", timed_out=False
    )
    assert status0 == "ok" and kind0 is None and anomaly0 is None and report0 is not None

    frame5 = {
        "command": "check",
        "details": {"what": "Nothing was recorded, and nothing was checked.", "detail": "store unreadable"},
        "exit_code": 5,
        "outcome": "failed",
        "protocol_version": 1,
        "sure_version": "0.1.2",
    }
    status5, kind5, _env5, report5, anomaly5 = classify_invocation(
        "check", 5, json.dumps(frame5), "", timed_out=False
    )
    assert status5 == "tool_error" and kind5 == "exit_5"
    assert report5 is None
    assert anomaly5 is not None and anomaly5["queue"] == "checker_anomalies"

    status_bad, kind_bad, _env_bad, report_bad, anomaly_bad = classify_invocation(
        "check", 1, "not-json", "", timed_out=False
    )
    assert status_bad == "tool_error" and report_bad is None
    assert "non_json" in str(kind_bad) and anomaly_bad is not None

    status_timeout, kind_timeout, _e, _r, anomaly_timeout = classify_invocation(
        "check", None, "", "", timed_out=True
    )
    assert status_timeout == "tool_error" and kind_timeout == "timeout"
    assert anomaly_timeout is not None and anomaly_timeout["kind"] == "timeout"


def _write_fake_sure(path: Path, report_json: str) -> None:
    script = f"""#!{sys.executable}
import json
import os
import sys

MODE = os.environ.get("FAKE_SURE_MODE", "exit1")
REPORT = json.loads({report_json!r})

if MODE == "exit1":
    frame = {{"command": "check", "details": {{"report": REPORT}}, "exit_code": 1,
             "outcome": "not_green", "protocol_version": 1, "sure_version": "fake"}}
    print(json.dumps(frame))
    sys.exit(1)
if MODE == "exit5":
    frame = {{"command": "check", "details": {{"what": "failed"}}, "exit_code": 5,
             "outcome": "failed", "protocol_version": 1, "sure_version": "fake"}}
    print(json.dumps(frame))
    sys.exit(5)
if MODE == "exit1_non_json":
    print("Traceback: not json")
    sys.exit(1)
raise SystemExit(2)
"""
    path.write_text(script, encoding="utf-8")
    path.chmod(0o755)


def test_simulated_cli_exit_1_vs_5_and_isolated_store_contract(tmp_path: Path) -> None:
    report = valid_v3_report()
    fake = tmp_path / "fake_sure.py"
    _write_fake_sure(fake, json.dumps(report))
    project = tmp_path / "project"
    project.mkdir()
    store = tmp_path / "isolated_store"
    store.mkdir()

    env1 = {"FAKE_SURE_MODE": "exit1"}
    client1 = SureClient(fake, store, env=env1)
    exec1 = client1.check(project)
    assert exec1.exit_code == 1
    assert exec1.execution_status == "domain_not_clean"
    assert exec1.tool_error_kind is None
    assert exec1.raw_report == report
    assert client1.anomaly_queue == []
    assert "--store-dir" in exec1.argv and str(store) in exec1.argv
    assert "--format" in exec1.argv and "json" in exec1.argv
    assert parse_json_report_v3(exec1.raw_report).schema_version == 3

    env5 = {"FAKE_SURE_MODE": "exit5"}
    client5 = SureClient(fake, store, env=env5)
    exec5 = client5.check(project)
    assert exec5.exit_code == 5
    assert exec5.execution_status == "tool_error"
    assert exec5.tool_error_kind == "exit_5"
    assert exec5.raw_report is None
    assert len(client5.anomaly_queue) == 1
    assert client5.anomaly_queue[0]["queue"] == "checker_anomalies"

    env_bad = {"FAKE_SURE_MODE": "exit1_non_json"}
    client_bad = SureClient(fake, store, env=env_bad)
    exec_bad = client_bad.check(project)
    assert exec_bad.execution_status == "tool_error"
    assert exec_bad.raw_report is None
    assert len(client_bad.anomaly_queue) == 1


def test_store_inside_project_refused_and_env_required(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = tmp_path / "project"
    project.mkdir()
    inside = project / "store"
    with pytest.raises(ProtocolError) as exc:
        ensure_store_outside_project(inside, project)
    assert exc.value.code == ProtocolErrorCode.INVALID_PATH
    with pytest.raises(ProtocolError) as exc_rel:
        ensure_store_outside_project(Path("relative/store"), project)
    assert exc_rel.value.code == ProtocolErrorCode.INVALID_PATH

    monkeypatch.delenv(SURE_ENV_VAR, raising=False)
    with pytest.raises(ProtocolError) as exc_env:
        resolve_sure_bin()
    assert exc_env.value.code == ProtocolErrorCode.SURE_UNAVAILABLE
