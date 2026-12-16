"""P4.2 fine-grained fingerprint reuse, coverage gaps, stale receipts and case conflicts."""

from __future__ import annotations

from pathlib import Path

import pytest

from recheck.domains.software.checkers import (
    FixedCheckRunner,
    ReceiptStore,
    compute_project_fingerprint,
)
from recheck.domains.software.control_reuse import (
    analyze_change_with_graph,
    build_software_dependency_graph,
)
from recheck.domains.software.json_report import parse_json_report_v3
from recheck.domains.software.repair_contract import (
    evaluate_repair_contract,
    plan_fine_grained_reuse,
    reaggregate_project_verdict,
)
from recheck.domains.software.workspace_case import (
    probe_work_volume_case_sensitivity,
    safe_apply_snapshot,
    snapshot_manifest_with_case_check,
)
from recheck.protocol import ProtocolError, ProtocolErrorCode


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _specs() -> list[dict]:
    def spec(check_id: str, inputs: list[str], check_file: str, expected: str) -> dict:
        return {
            "check_id": check_id,
            "description": check_id,
            "mode": "file_contains",
            "file": check_file,
            "expected_substring": expected,
            "input_paths": inputs,
            "coverage": {
                "module_paths": inputs,
                "is_complete": True,
                "dependency_manifest_complete": True,
            },
        }

    return [
        spec("check:feature_a", ["src/shared.txt", "src/feature_a.txt"], "src/shared.txt", "shared_v1"),
        spec("check:feature_b", ["src/shared.txt", "src/feature_b.txt"], "src/feature_b.txt", "B"),
        spec("check:independent", ["src/independent.txt"], "src/independent.txt", "I"),
    ]


def _valid_report() -> dict:
    return {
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


def _baseline(root: Path) -> tuple[Path, ReceiptStore, FixedCheckRunner, dict[str, dict], list[dict]]:
    project = root / "project"
    _write(project / "src/shared.txt", "shared_v1\n")
    _write(project / "src/feature_a.txt", "A\n")
    _write(project / "src/feature_b.txt", "B\n")
    _write(project / "src/independent.txt", "I\n")
    specs = _specs()
    store = ReceiptStore(root / "receipts")
    runner = FixedCheckRunner(project, store)
    receipts = {spec["check_id"]: runner.run(spec) for spec in specs}
    return project, store, runner, receipts, specs


def test_fine_grained_reuse_independent_module_and_regression_denial(tmp_path: Path) -> None:
    # Benign shared change: affected features rerun and pass; independent is reused.
    project, store, _runner, baseline, specs = _baseline(tmp_path / "benign")
    old_fp = compute_project_fingerprint(project)
    _write(project / "src/shared.txt", "shared_v1_extra\n")
    new_fp = compute_project_fingerprint(project)
    assert new_fp != old_fp
    graph = build_software_dependency_graph()
    change = analyze_change_with_graph(graph, changed_module="shared")
    assert change["affected_checks"] == ["check:feature_a", "check:feature_b"]
    assert change["unaffected_checks"] == ["check:independent"]
    runner = FixedCheckRunner(project, store)
    reuse = plan_fine_grained_reuse(
        specs,
        baseline,
        project_dir=project,
        current_project_fingerprint=new_fp,
        affected_checks=change["affected_checks"],
        runner=runner,
    )
    assert reuse["reused_checks"] == ["check:independent"]
    assert set(reuse["rerun_checks"]) == {"check:feature_a", "check:feature_b"}
    for decision in reuse["plan"]:
        if decision["check_id"] == "check:independent":
            assert decision["action"] == "reuse"
            assert decision["reused_across_fingerprint_change"] is True
            assert "coverage_complete" in decision["reasons"]
            assert "input_digest_match" in decision["reasons"]
            assert "checker_digest_match" in decision["reasons"]
        else:
            assert decision["action"] == "rerun"
            assert "dependency_affected" in decision["reasons"]
            assert "input_digest_mismatch" in decision["reasons"]
    report = parse_json_report_v3(_valid_report())
    aggregated = reaggregate_project_verdict(specs, reuse, sure_report=report)
    assert aggregated["verdict"]["pass"] is True
    assert aggregated["contract"]["status"] == "closed"
    assert aggregated["reuse"]["reused_checks"] == ["check:independent"]

    # Breaking shared change: independent still reused, feature_a regresses -> denied.
    project2, store2, _runner2, baseline2, specs2 = _baseline(tmp_path / "regression")
    old_fp2 = compute_project_fingerprint(project2)
    _write(project2 / "src/shared.txt", "shared_v2\n")
    new_fp2 = compute_project_fingerprint(project2)
    assert new_fp2 != old_fp2
    runner2 = FixedCheckRunner(project2, store2)
    reuse2 = plan_fine_grained_reuse(
        specs2,
        baseline2,
        project_dir=project2,
        current_project_fingerprint=new_fp2,
        affected_checks=change["affected_checks"],
        runner=runner2,
    )
    assert reuse2["reused_checks"] == ["check:independent"]
    assert reuse2["effective_receipts"]["check:feature_a"]["result"] == "fail"
    assert reuse2["effective_receipts"]["check:feature_b"]["result"] == "pass"
    aggregated2 = reaggregate_project_verdict(specs2, reuse2, sure_report=report)
    assert aggregated2["verdict"]["pass"] is False
    assert aggregated2["contract"]["status"] == "open"
    assert aggregated2["contract"]["failed_checks"] == ["check:feature_a"]
    assert any(a["action"] == "reuse" for a in aggregated2["reuse"]["plan"] if a["check_id"] == "check:independent")


def test_missing_reliable_dependency_manifest_reruns_with_coverage_gap(tmp_path: Path) -> None:
    project, store, _runner, baseline, specs = _baseline(tmp_path)
    _write(project / "src/shared.txt", "shared_v2\n")
    new_fp = compute_project_fingerprint(project)
    runner = FixedCheckRunner(project, store)
    reuse = plan_fine_grained_reuse(
        specs,
        baseline,
        project_dir=project,
        current_project_fingerprint=new_fp,
        affected_checks=["check:feature_a", "check:feature_b"],
        unreliable_dependency_manifest_checks=["check:feature_b"],
        runner=runner,
    )
    feature_b_plan = next(d for d in reuse["plan"] if d["check_id"] == "check:feature_b")
    assert feature_b_plan["action"] == "rerun"
    assert "missing_reliable_dependency_manifest" in feature_b_plan["reasons"]
    fresh_b = reuse["fresh_receipts"]["check:feature_b"]
    assert fresh_b["result"] == "pass"
    assert fresh_b["coverage"]["is_complete"] is False
    assert "missing_reliable_dependency_manifest" in fresh_b["coverage"]["coverage_gaps"]
    assert any(g["check_id"] == "check:feature_b" for g in reuse["coverage_gaps"])
    aggregated = reaggregate_project_verdict(specs, reuse, sure_report=parse_json_report_v3(_valid_report()))
    assert aggregated["contract"]["status"] == "open"
    assert any(
        gap["kind"] == "incomplete_check_coverage" and gap["check_id"] == "check:feature_b"
        for gap in aggregated["contract"]["coverage_gaps"]
    )
    assert aggregated["verdict"]["pass"] is False


def test_stale_old_receipts_rejected_after_source_change(tmp_path: Path) -> None:
    project, _store, _runner, baseline, specs = _baseline(tmp_path)
    _write(project / "src/independent.txt", "I2\n")
    new_fp = compute_project_fingerprint(project)
    assert new_fp != baseline["check:independent"]["project_fingerprint"]
    from recheck.domains.software.checkers import compute_input_digest

    current_digests = {}
    for spec in specs:
        digest, _missing, _existing = compute_input_digest(project, spec["input_paths"])
        current_digests[spec["check_id"]] = digest
    assert current_digests["check:independent"] != baseline["check:independent"]["input_digest"]
    assert current_digests["check:feature_a"] == baseline["check:feature_a"]["input_digest"]
    contract = evaluate_repair_contract(
        [spec["check_id"] for spec in specs],
        baseline,
        project_fingerprint=new_fp,
        current_input_digests=current_digests,
        sure_report=parse_json_report_v3(_valid_report()),
    )
    assert contract["status"] == "open"
    assert any(
        item["check_id"] == "check:independent" and item["reason"] == "input_digest_mismatch"
        for item in contract["stale_checks"]
    )
    assert contract["hand_off_allowed"] is False
    plan = plan_fine_grained_reuse(
        specs,
        baseline,
        project_dir=project,
        current_project_fingerprint=new_fp,
        affected_checks=["check:independent"],
        runner=None,
    )
    assert "check:independent" in plan["rerun_checks"]


def test_work_volume_case_probe_snapshot_conflict_stops_apply(tmp_path: Path) -> None:
    probe = probe_work_volume_case_sensitivity(tmp_path / "probe")
    assert isinstance(probe["case_sensitive"], bool)
    assert probe["raw_paths_preserved"] is True
    assert probe["detected_by"] in ("case_variant_absent", "case_variant_resolves")

    destructive_files = {
        "src/Config.py": "VALUE = 1\n",
        "src/config.py": "VALUE = 2\n",
        "src/ok.py": "OK = True\n",
    }
    dest = tmp_path / "restore_dest"
    with pytest.raises(ProtocolError) as exc:
        safe_apply_snapshot(
            dest,
            destructive_files,
            source_case_sensitive=bool(probe["case_sensitive"]),
            target_case_sensitive=False,
        )
    assert exc.value.code == ProtocolErrorCode.WORKSPACE_CASE_CONFLICT
    pairs = [set(pair) for pair in exc.value.details["conflicts"]]
    assert {"src/Config.py", "src/config.py"} in pairs
    assert (not dest.exists()) or not any(dest.iterdir())

    # Existing destination file colliding case-insensitively also stops apply.
    existing = tmp_path / "existing_dest"
    _write(existing / "src" / "Config.py", "KEEP = True\n")
    with pytest.raises(ProtocolError) as exc_existing:
        safe_apply_snapshot(existing, {"src/config.py": "NEW\n"})
    assert exc_existing.value.code == ProtocolErrorCode.WORKSPACE_CASE_CONFLICT
    assert sorted(p.name for p in (existing / "src").iterdir()) == ["Config.py"]
    assert (existing / "src" / "Config.py").read_text(encoding="utf-8") == "KEEP = True\n"

    # Non-conflicting restore preserves original paths exactly.
    applied = safe_apply_snapshot(
        tmp_path / "safe_dest",
        {"src/Config.py": "VALUE = 1\n", "src/other.py": "OTHER = 2\n"},
    )
    assert applied["applied_paths"] == ["src/Config.py", "src/other.py"]
    assert applied["original_paths_preserved"] is True
    assert (tmp_path / "safe_dest" / "src" / "Config.py").is_file()
    assert (tmp_path / "safe_dest" / "src" / "other.py").is_file()

    if bool(probe["case_sensitive"]):
        project = tmp_path / "conflict_project"
        for rel, text in destructive_files.items():
            _write(project / rel, text)
        with pytest.raises(ProtocolError) as exc_manifest:
            snapshot_manifest_with_case_check(project)
        assert exc_manifest.value.code == ProtocolErrorCode.WORKSPACE_CASE_CONFLICT


def test_safe_apply_snapshot_existing_directory_case_conflict(tmp_path: Path) -> None:
    # CE7: an existing empty directory with a case-only conflicting name stops the apply.
    dest = tmp_path / "empty_dir_conflict"
    (dest / "Src").mkdir(parents=True)
    with pytest.raises(ProtocolError) as exc_empty_dir:
        safe_apply_snapshot(
            dest,
            {"src/a.txt": "hello"},
            source_case_sensitive=True,
            target_case_sensitive=False,
        )
    assert exc_empty_dir.value.code == ProtocolErrorCode.WORKSPACE_CASE_CONFLICT
    pairs = [set(pair) for pair in exc_empty_dir.value.details["conflicts"]]
    assert {"Src", "src"} in pairs
    assert sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*")) == ["Src"]
    assert sorted(p.name for p in (dest / "Src").iterdir()) == []

    # Exact same-case existing directory is not a conflict and applies normally.
    same_case_dest = tmp_path / "same_case_dir"
    (same_case_dest / "src").mkdir(parents=True)
    applied = safe_apply_snapshot(
        same_case_dest,
        {"src/a.txt": "hello"},
        source_case_sensitive=True,
        target_case_sensitive=False,
    )
    assert applied["applied_paths"] == ["src/a.txt"]
    assert applied["original_paths_preserved"] is True
    assert (same_case_dest / "src" / "a.txt").read_text(encoding="utf-8") == "hello"
    assert sorted(
        p.relative_to(same_case_dest).as_posix() for p in same_case_dest.rglob("*")
    ) == ["src", "src/a.txt"]

    # Existing directory plus a different nested file still detects case conflicts.
    nested = tmp_path / "nested_dir_conflict"
    (nested / "Src").mkdir(parents=True)
    with pytest.raises(ProtocolError) as exc_nested:
        safe_apply_snapshot(
            nested,
            {"src/sub/b.txt": "hello"},
            target_case_sensitive=False,
        )
    assert exc_nested.value.code == ProtocolErrorCode.WORKSPACE_CASE_CONFLICT
    assert sorted(p.relative_to(nested).as_posix() for p in nested.rglob("*")) == ["Src"]
