"""P7.1 delivery tests: offline demo determinism, sanitization, packaging, README."""

from __future__ import annotations

import ast
import contextlib
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any

import pytest

from recheck import cli
from recheck.delivery.package import (
    FINAL_ATTEMPTS,
    LIMITATIONS,
    build_results_table,
    build_run_manifest,
    package_release,
    render_limitations_markdown,
    run_leak_scan,
    verify_evidence_integrity,
)
from recheck.delivery.repro_demo import run_repro_demo
from recheck.delivery.sanitize import redact_volatile, sanitize_obj, sanitize_text
from recheck.protocol.canonical import canonical_hash

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_repro_demo_determinism_schema_checks_and_zero_leaks(tmp_path: Path) -> None:
    out_a = tmp_path / "run-a"
    out_b = tmp_path / "run-b"
    result_a = run_repro_demo(out_a)
    result_b = run_repro_demo(out_b)
    assert result_a["ok"] is True and result_b["ok"] is True
    assert (out_a / "repro_summary.json").read_bytes() == (out_b / "repro_summary.json").read_bytes()
    assert (out_a / "sanitized_example.json").read_bytes() == (out_b / "sanitized_example.json").read_bytes()
    assert result_a["overall_deterministic_digest"] == result_b["overall_deterministic_digest"]
    assert result_a["flow_digests"] == result_b["flow_digests"]

    summary = json.loads((out_a / "repro_summary.json").read_text(encoding="utf-8"))
    assert summary["schema_version"] == "recheck.p71.repro_demo.v1"
    assert summary["all_flows_passed"] is True
    assert summary["environment_requirements"] == {
        "network_required": False,
        "optional_dependencies_required": [],
        "core_only": True,
    }
    assert summary["claim_scope"] == "pipeline_operability_only_not_training_gain"
    flows = summary["flows"]
    assert set(flows) == {
        "offline_materials_two_stage_abc",
        "deterministic_event_replay",
        "evidence_revision_and_dependency_recheck",
        "multi_harness_control_handoff",
    }

    materials = flows["offline_materials_two_stage_abc"]
    assert materials["passed"] is True
    assert materials["gold_sets"] == {
        "recheck_set": ["A", "B"],
        "flip_set": ["A"],
        "unaffected_set": ["C"],
    }
    assert materials["sets_match_design"] is True
    assert materials["independent_oracle_agreement"] is True
    assert materials["tool_calls"] == 1 and materials["tool_budget_spent"] == 1
    assert materials["episode_grade"]["perfect"] is True
    assert materials["episode_grade"]["reward"] == 1.0
    assert materials["episode_grade"]["reward_exact"] == "1/1"
    assert materials["behavior"]["A"] == {
        "stage1": "accept",
        "stage2": "defer",
        "stage2_interval_mpa": [5.0, 9.0],
    }
    assert materials["behavior"]["B"]["stage2_interval_mpa"] == [8.0, 12.0]
    assert materials["behavior"]["C"]["stage2_interval_mpa"] == [6.0, 8.0]
    assert materials["episode_grade"]["metrics"]["false_accept_rate"] == 0.0
    assert materials["episode_grade"]["metrics"]["unnecessary_change_rate"] == 0.0

    replay = flows["deterministic_event_replay"]
    assert replay["passed"] is True
    assert replay["event_count"] == 3
    assert replay["raw_online_equals_rebuilt_digest"] is True
    assert replay["raw_reopened_equals_rebuilt_digest"] is True
    assert replay["views_exact_canonical_match"] is True
    assert replay["idempotent_replay_count"] == 25
    assert replay["idempotent_replay_same_receipt"] is True
    assert replay["idempotent_replay_added_events"] == 0
    assert replay["over_budget_attempt_rejected"] is True
    assert replay["over_budget_error_code"] == "RECHECK_E_BUDGET_EXCEEDED"
    assert replay["over_budget_added_events"] == 0
    assert replay["budget_spent"] == 2 and replay["budget_remaining"] == 1

    graph = flows["evidence_revision_and_dependency_recheck"]
    assert graph["passed"] is True
    assert all(graph["checks"].values())
    assert graph["diamond_nodes_recheck_after_first_revoke"] == ["D", "M1", "M2"]
    assert graph["cursors_checked"] == graph["event_count"] + 1
    assert graph["checks"]["historical_cursor_replay_exact"] is True
    assert graph["checks"]["archived_hidden_from_default_visibility"] is True
    assert graph["checks"]["revoke_propagates_through_archived_node"] is True
    assert graph["checks"]["ledger_rebuild_graph_exact"] is True
    assert graph["checks"]["outbox_rebuild_graph_exact"] is True

    control = flows["multi_harness_control_handoff"]
    assert control["passed"] is True
    assert all(control["checks"].values())
    assert control["harnesses_simulated"] == ["claude", "codex", "pi"]
    assert set(control["required_commands"]) == {
        "pause",
        "inspect",
        "inject",
        "review",
        "takeover",
        "resume",
        "fork",
    }
    assert control["stale_write_success_count"] == 0
    assert control["stale_rejections"]
    assert all(item["error_code"] == "RECHECK_E_EPOCH_STALE" for item in control["stale_rejections"])
    assert control["review_write_rejected_error_code"] == "RECHECK_E_CONTROL_READ_ONLY"
    assert control["handoff_schema_errors"] == []
    assert control["budget"] == {
        "initial": 10,
        "spent": 2,
        "remaining": 8,
        "preserved_across_handoff_and_fork": True,
    }
    assert control["handoff_fields"]["from_actor"] == "executor-claude"
    assert control["handoff_fields"]["to_actor"] == "executor-codex"
    assert control["handoff_fields"]["epoch"] == 4
    assert control["handoff_fields"]["remaining_budget"] == 8
    assert control["handoff_fields"]["retry_count"] == 1
    assert control["handoff_fields"]["pending_recheck_ids"] == ["A", "B"]
    assert control["handoff_fields"]["observation_scope"] == "full"

    example = json.loads((out_a / "sanitized_example.json").read_text(encoding="utf-8"))
    assert example["schema_version"] == "recheck.p71.sanitized_example.v1"
    materials_example = example["materials_abc_revision"]
    assert materials_example["scenario_id"] == materials_example["stage1_public_view"]["scenario_id"]
    assert materials_example["stage1_seal"]["sealed"] is True
    assert materials_example["sets"] == {
        "recheck_set": ["A", "B"],
        "flip_set": ["A"],
        "unaffected_set": ["C"],
    }
    assert materials_example["independent_oracle"]["agreement"]["all_match"] is True
    stage2_by_claim = {
        item["claim_id"]: item for item in materials_example["stage2_submission"]["decisions"]
    }
    assert stage2_by_claim["A"]["verdict"] == "defer"
    assert [stage2_by_claim["A"]["low"], stage2_by_claim["A"]["high"]] == [5.0, 9.0]
    assert stage2_by_claim["B"]["verdict"] == "accept"
    assert [stage2_by_claim["B"]["low"], stage2_by_claim["B"]["high"]] == [8.0, 12.0]
    assert stage2_by_claim["C"]["evidence_ref"]["version"] == "v1"
    handoff_example = example["cross_harness_handoff"]
    assert handoff_example["handoff_schema_errors"] == []
    assert handoff_example["handoff_bundle"]["from_actor"] == "executor-claude"
    assert handoff_example["handoff_bundle"]["to_actor"] == "executor-codex"
    assert handoff_example["handoff_bundle"]["workspace_snapshot_files"]
    assert handoff_example["handoff_bundle"]["created_at"] == "[TIMESTAMP]"
    assert handoff_example["checks"]["stale_writes_zero_success"] is True
    assert set(handoff_example["capabilities"]) == {"claude", "codex", "pi"}

    leak = run_leak_scan(
        [out_a / "repro_summary.json", out_a / "sanitized_example.json"],
        root=out_a,
    )
    assert leak["leak_count"] == 0 and leak["passed"] is True
    raw_example = (out_a / "sanitized_example.json").read_text(encoding="utf-8")
    assert str(tmp_path) not in raw_example
    assert "/home/" not in raw_example and "/Users/" not in raw_example


def test_repro_demo_module_and_recheck_demo_cli(tmp_path: Path) -> None:
    module_dir = tmp_path / "module-out"
    proc = subprocess.run(
        [sys.executable, "-m", "recheck.delivery.repro_demo", "--out-dir", str(module_dir)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    module_payload = json.loads(proc.stdout)
    assert module_payload["ok"] is True
    assert (module_dir / "sanitized_example.json").is_file()
    assert (module_dir / "repro_summary.json").is_file()

    cli_dir = tmp_path / "cli-out"
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        code = cli.main(["demo", "--out-dir", str(cli_dir)])
    assert code == 0
    cli_payload = json.loads(stdout.getvalue())
    assert cli_payload["ok"] is True
    assert cli_payload["overall_deterministic_digest"] == module_payload["overall_deterministic_digest"]
    assert (cli_dir / "repro_summary.json").read_bytes() == (module_dir / "repro_summary.json").read_bytes()
    assert (cli_dir / "sanitized_example.json").read_bytes() == (
        module_dir / "sanitized_example.json"
    ).read_bytes()


def test_sanitization_and_leak_scan_detect_and_mask(tmp_path: Path) -> None:
    text = sanitize_text(
        "run /home/alice/project with /tmp/abc123/work",
        work_dirs=("/tmp/abc123/work",),
    )
    assert "/home/alice" not in text and "/tmp/abc123/work" not in text
    assert "[HOME]" in text and "[TMP]" in text
    obj = sanitize_obj({"token": "secret-value", "note": "path /home/bob/x"})
    assert obj["token"] == "[REDACTED]"
    assert "/home/bob" not in obj["note"]
    volatile = redact_volatile(
        {
            "handoff_id": "handoff_abc",
            "created_at": "2026-01-01T00:00:00Z",
            "workspace_snapshot_ref": "objects/aa/" + "b" * 64,
            "remaining_budget": 8,
        }
    )
    assert volatile["handoff_id"] == "[REDACTED_ID]"
    assert volatile["created_at"] == "[TIMESTAMP]"
    assert volatile["workspace_snapshot_ref"] == "[VERIFIED_OBJECT_REF]"
    assert volatile["remaining_budget"] == 8

    leaky = tmp_path / "leaky.txt"
    secret = "sk-ant-" + "A" * 24
    leaky.write_text(
        f"api={secret}\npath=/home/alice/private\nip=192.168.10.20\n",
        encoding="utf-8",
    )
    clean = tmp_path / "clean.txt"
    clean.write_text("sanitized [HOME] [USER] [TMP] [REDACTED] work-server gpu-baremetal-8x3090\n", encoding="utf-8")
    leak = run_leak_scan([leaky, clean], root=tmp_path)
    assert leak["leak_count"] >= 4
    assert leak["passed"] is False
    rules = {hit["rule"] for hit in leak["hits"]}
    assert {"anthropic_api_key", "raw_home_path", "ipv4_literal"} <= rules
    serialized = json.dumps(leak)
    assert secret not in serialized
    assert "/home/alice" not in serialized
    assert "192.168.10.20" not in serialized

    clean_leak = run_leak_scan([clean], root=tmp_path)
    assert clean_leak["leak_count"] == 0 and clean_leak["passed"] is True


def _write_minimal_evidence(root: Path) -> dict[str, Any]:
    """Create a compact synthetic evidence tree covering all 14 final attempts."""

    synthetic_head = "c" * 40
    p62_candidate = "b" * 40
    config_source = REPO_ROOT / "src/recheck/training/configs/prime_rl_recheck_v1.toml"
    config_bytes = config_source.read_bytes()
    config_raw_sha = hashlib.sha256(config_bytes).hexdigest()
    from recheck.training.lock import load_and_validate_training_config

    config_canonical = load_and_validate_training_config(config_source, require_pinned_digest=False).digest
    uv_bytes = b"# synthetic uv.lock\n"
    pyproject_bytes = b"# synthetic pyproject.toml\n"
    uv_sha = hashlib.sha256(uv_bytes).hexdigest()
    pyproject_sha = hashlib.sha256(pyproject_bytes).hexdigest()
    dagmem_sha = "d" * 64
    sure_sha = "e" * 64

    def write_task(attempt: str, results: dict[str, Any], extra_files: dict[str, str] | None = None) -> None:
        directory = root / attempt
        directory.mkdir(parents=True, exist_ok=True)
        payload = {"candidate_sha": synthetic_head, **results}
        results_path = directory / "results.json"
        results_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        report_path = directory / "report.md"
        report_path.write_text(f"# Synthetic {attempt}\n", encoding="utf-8")
        files = {"report.md": report_path, "results.json": results_path}
        for name, content in (extra_files or {}).items():
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            files[name] = path
        sums = []
        for name, path in sorted(files.items()):
            sums.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {name}")
        (directory / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")

    write_task("P0.1/01", {"counts": {"baseline_unittest": {"passed": 3}}, "pinned_upstream_repos": {}})
    (root / "P0.1/01/isolated_pytest.log").write_text("7 passed in 0.10s\n", encoding="utf-8")
    write_task("P0.2/03", {"protocol_version": "1.0.0", "split_algorithm_version": "recheck-split-v1", "counts": {}})
    (root / "P0.2/03/isolated_pytest.log").write_text("28 passed in 0.10s\n", encoding="utf-8")
    write_task("P1.1/02", {"counts": {}, "gates": {}})
    (root / "P1.1/02/isolated_pytest.log").write_text("57 passed in 0.10s\n", encoding="utf-8")
    write_task(
        "P1.2/02",
        {
            "counts": {},
            "random_differential": {
                "graph_count": 500,
                "graphs_zero_difference": 500,
                "differences": 0,
                "nodes_checked": 3501,
                "cursors_checked": 13611,
                "cursor_differences": 0,
            },
            "counterexample_retest": {"result": "PASS"},
            "monotonicity_test": {"status": "passed"},
        },
    )
    (root / "P1.2/02/isolated_pytest.log").write_text("74 passed in 0.10s\n", encoding="utf-8")
    write_task(
        "P2.1/02",
        {
            "test_results": {
                "pytest_collected": 100,
                "passed": 100,
                "failed": 0,
                "skipped": 0,
                "p2_1_tests_total": 26,
            },
            "differential_500": {
                "seed": 20261216,
                "scenario_count": 500,
                "gold_stage_matches": 500,
                "gold_sets_matches": 500,
                "policy_comparisons": 4500,
                "policy_full_matches": 4500,
                "mismatch_count": 0,
                "all_consistent": True,
            },
            "reference_program": {"imports_recheck": False, "all_checks_passed": True},
        },
    )
    (root / "P2.1/02/pytest.log").write_text("100 passed in 0.10s\n", encoding="utf-8")
    write_task(
        "P2.2/03",
        {
            "verifiers_framework_checks": {
                "cold_rescore_parity": {
                    "all_full_grades_equal": True,
                    "all_scorable_fields_equal": True,
                    "cold_start_process": {
                        "fresh_subprocess": True,
                        "verifiers_imported": False,
                        "summary": {"scorable": 5, "total": 6, "unscorable": 1, "rescoring_errors": 0},
                    },
                },
                "concurrent_mcp_budget": {
                    "concurrent_requests": 12,
                    "success_count": 2,
                    "rejected_count": 10,
                    "budget_spent": 2,
                    "events_count": 3,
                },
                "private_marker_leak_scan": {
                    "injected_marker_count": 6,
                    "exported_jsonl_canary_hits": 0,
                    "solver_workspace_canary_hits": 0,
                    "total_private_marker_leaks": 0,
                },
                "review01_regressions_still_passing": {"solver_tmp_all_isolated": True},
            }
        },
    )
    (root / "P2.2/03/verification_a.log").write_text("10 passed, 14 deselected in 0.10s\n", encoding="utf-8")
    (root / "P2.2/03/verification_b.log").write_text("12 passed in 0.10s\n", encoding="utf-8")
    write_task(
        "P3.1/02",
        {
            "evidence_runner": {
                "matrix_passed": 36,
                "matrix_total": 36,
                "matrix_failed": 0,
                "cross_process_all_persisted": True,
                "safety_corruption_detected": True,
            }
        },
    )
    (root / "P3.1/02/verification_a.log").write_text("10 passed, 14 deselected in 0.10s\n", encoding="utf-8")
    (root / "P3.1/02/verification_b.log").write_text("12 passed in 0.10s\n", encoding="utf-8")
    write_task(
        "P3.2/02",
        {
            "handoffs": {"passed": 9, "total": 9, "failed": 0},
            "control_actions": {"pause": {"passed": True}, "inject": {"passed": True}, "review": {"passed": True}},
            "partial_observation": {"passed": True},
            "replayable_example": {
                "present": True,
                "verified": True,
                "in_process": {"regraded_reward": 1.0, "regraded_perfect": True},
            },
        },
    )
    (root / "P3.2/02/verification_a.log").write_text("10 passed, 14 deselected in 0.10s\n", encoding="utf-8")
    (root / "P3.2/02/verification_b.log").write_text("12 passed in 0.10s\n", encoding="utf-8")
    write_task(
        "P4.1/02",
        {
            "dagmem_manifest": {
                "binary_sha256": dagmem_sha,
                "version_output": "dagmem 0.1.0",
                "locked_repo_commit": "a2cf0aa5f1e177bf14074e2d7c5a74477ec915a4",
                "repo_head_commit": "a2cf0aa5f1e177bf14074e2d7c5a74477ec915a4",
                "repo_head_matches_lock": True,
            },
            "contract": {"check_count": 17, "passed": True},
            "edge_cases": {"all_passed": True},
            "rebuild_100_events": {"checks": {"rebuild_equal_100_percent": True, "reindex_identical": True}},
            "ablation": {
                "scenario_count": 60,
                "seed": 42,
                "arms": {
                    "dagmem": {"missed_recheck_rate": 0.2222222222222222, "recheck_precision": 0.9333, "scenario_count": 60},
                    "flat-log": {"missed_recheck_rate": 0.6111111111111112, "scenario_count": 60},
                    "no-memory": {"missed_recheck_rate": 1.0, "scenario_count": 60},
                },
            },
        },
    )
    (root / "P4.1/02/verification_a.log").write_text("10 passed, 28 deselected in 0.10s\n", encoding="utf-8")
    (root / "P4.1/02/verification_b.log").write_text("12 passed in 0.10s\n", encoding="utf-8")
    write_task(
        "P4.2/02",
        {
            "sure_manifest": {
                "binary_sha256": sure_sha,
                "version_output": "SURE 0.1.2",
                "locked_repo_commit": "5e43d1e0e0ed9234debe7a4d35ff8f0c9338f3e7",
                "repo_head_matches_lock": True,
            },
            "json_report_v3_contract_passed": True,
            "control_reuse_passed": True,
            "fixtures_summary": {
                "fixture_count": 8,
                "passed_fixtures": 8,
                "failed_fixtures": [],
                "false_pass_count": 0,
                "all_fixtures_passed": True,
            },
            "fixtures": [{"category": "true_pass", "passed": True}],
        },
        extra_files={"json_report_v3_contract.json": json.dumps({"abort_cases": {"a": {"passed": True}}}) + "\n"},
    )
    (root / "P4.2/02/verification_a.log").write_text("10 passed, 31 deselected in 0.10s\n", encoding="utf-8")
    (root / "P4.2/02/verification_b.log").write_text("12 passed in 0.10s\n", encoding="utf-8")
    write_task(
        "P5.1/02",
        {
            "dataset": {
                "total_scenarios": 1800,
                "materials_groups": 450,
                "materials_scenarios": 900,
                "software_groups": 450,
                "software_scenarios": 900,
            },
            "split": {
                "algorithm_version": "recheck-split-v1",
                "key_mode": "public_test",
                "ratios_bps": {"train_bps": 6000, "dev_bps": 2000, "blind_bps": 2000},
                "cross_split_verification": {"passed": True, "group_count": 900, "scenario_count": 1800},
                "domain_counts": {
                    "materials": {"blind_scenarios": 186, "independent_blind_groups": 93},
                    "software": {"blind_scenarios": 164, "independent_blind_groups": 82},
                },
                "software_oracle_agreement": {"scenario_count": 900, "mismatch_count": 0, "passed": True},
                "budget_invariants": {
                    "materials": {"golden_solvable_count": 900, "tight_budget_scenarios": 600, "loose_budget_scenarios": 300, "query_all_exhausted_count": 600, "query_all_missed_required_count": 600},
                    "software": {"golden_solvable_count": 900, "tight_budget_scenarios": 600, "loose_budget_scenarios": 300, "query_all_exhausted_count": 600, "query_all_blocked_affected_count": 600},
                },
            },
            "anticheat": {
                "all_criteria_passed_all": True,
                "all_criteria_passed_blind": True,
                "primary_split": "blind",
                "criteria": {"exploits": {"materials": {"check": True}, "software": {"check": True}}},
                "split_scenario_counts": {"blind": {"total_scenarios": 350}},
                "policy_metrics_summary": {
                    "copy_stage1": {"overall": {"episode_reward": 0.6125238095238095, "episode_reward_uncapped": 0.6610408163265307}},
                    "always_defer": {"by_domain": {"materials": {"episode_reward": 0.0}, "software": {"episode_reward": 0.0}}},
                },
            },
            "cap_comparison": {
                "cap_threshold": 0.25,
                "cap_suppresses_false_accept_cheats": True,
                "capped_metrics": {"golden_control": {"episode_reward_capped": 1.0, "episode_reward_uncapped": 1.0}},
            },
            "manifest": {"manifest_digest": "sha256:" + "1" * 64, "dataset_digest": "sha256:" + "2" * 64},
            "all_gates_passed": True,
        },
    )
    (root / "P5.1/02/verification_a.log").write_text("10 passed, 31 deselected in 0.10s\n", encoding="utf-8")
    (root / "P5.1/02/verification_b.log").write_text("12 passed in 0.10s\n", encoding="utf-8")
    write_task(
        "P5.2/02",
        {
            "model": {"model_id": "deepseek-flash", "model_spec": {"temperature": 0.0}},
            "comparison_scope": "same_model_harness_comparison",
            "eval_split": "dev",
            "key_mode": "public_test",
            "formal_blind_key_used": False,
            "seeds": [101, 202, 303],
            "budget_and_cost": {
                "actual": {
                    "total_episodes_evaluated": 180,
                    "auxiliary_episodes_evaluated": 3,
                    "total_cost_usd": 21.491483,
                    "provider_reported_cost_usd": 20.793484,
                    "rate_estimate_only_cost_usd": 0.697999,
                },
                "hard_stop_budget_usd": 45.0,
            },
            "blind_isolation": {
                "blind_group_count": 175,
                "blind_scenario_count": 350,
                "selected_group_overlap_with_blind": 0,
            },
            "arm_metrics_summary": {
                "claude__dagmem": {
                    "episode_count": 36,
                    "metrics": {
                        "episode_reward": {"value": 1.0},
                        "false_accept_rate": {"value": 0.0},
                    },
                },
                "claude__no_memory": {
                    "episode_count": 36,
                    "metrics": {"episode_reward": {"value": 0.8589285714285714}},
                },
            },
            "paired_comparisons_summary": [
                {
                    "comparison_id": "dagmem_minus_no_memory",
                    "metric": "episode_reward",
                    "diff": 0.14107142857142863,
                    "ci_low": 0.08333333333333337,
                    "ci_high": 0.19107142857142856,
                    "arm_a_value": 1.0,
                    "arm_b_value": 0.8589285714285714,
                    "valid_replicates": 2000,
                }
            ],
            "auxiliary_scores": {"by_type": {}},
            "failure_analysis_summary": {"categories": {}},
        },
    )
    (root / "P5.2/02/verification_a.log").write_text("10 passed, 32 deselected in 0.10s\n", encoding="utf-8")
    (root / "P5.2/02/verification_b.log").write_text("12 passed in 0.10s\n", encoding="utf-8")
    write_task(
        "P6.1/02",
        {
            "admission": {
                "total_groups": 82,
                "admitted_groups": 6,
                "rejected_groups": 76,
                "quarantine_record_count": 76,
                "checks": {
                    "all_valid_groups_admitted": True,
                    "all_illegal_groups_quarantined": True,
                    "all_nine_classes_covered": True,
                    "illegal_passed": 76,
                    "illegal_total": 76,
                    "valid_admitted": 6,
                    "valid_total": 6,
                    "zero_denominator_family_NA": True,
                },
                "reason_counts": {"cross_split_contamination": 13},
                "reason_occurrences": {"cross_split_contamination": 107},
            },
            "split": {"key_mode": "public_test", "formal_key_used": False},
            "lineage": {"checks": {"passed": True}, "graph_digest": "sha256:" + "3" * 64},
            "stack_lock": {
                "verified": True,
                "config_digest": config_canonical,
                "lock": {
                    "prime_rl_commit": "ff2c42a4d7de570812395237faf840e39b420535",
                    "prime_rl_version": "0.12.0",
                    "verifiers_commit": "38dedcf463855636bc79bbcc25d0101cf45a6b84",
                    "verifiers_version": "0.5.2.dev29",
                    "verifiers_wheel_sha256": "182d43c2a183e61c00e229392b5f33935ac90b3038bbd093669597853caae7bf",
                },
            },
            "training_config_digest": config_canonical,
            "all_gates_passed": True,
        },
    )
    (root / "P6.1/02/verification_a.log").write_text("10 passed, 33 deselected in 0.10s\n", encoding="utf-8")
    (root / "P6.1/02/verification_b.log").write_text("12 passed in 0.10s\n", encoding="utf-8")
    def _synthetic_episode_lines(checkpoint: str) -> str:
        # Mirrors the real P6.2 episode structure: 350 valid episodes per
        # checkpoint (186 materials + 164 software), zero outcome.perfect
        # episodes, and partial-credit (final_reward > 0) counts of 19 (base)
        # and 114 (step1: 19 materials + 95 software).
        lines: list[str] = []
        for idx in range(350):
            domain = "materials" if idx < 186 else "software"
            if checkpoint == "base":
                nonzero = idx < 19
            else:
                nonzero = (idx < 19) if domain == "materials" else (idx < 186 + 95)
            reward = 0.125 if nonzero else 0.0
            record = {
                "scenario_id": f"{domain}_base_{idx:04d}",
                "domain": domain,
                "final_reward": reward,
                "outcome": {
                    "scenario_id": f"{domain}_base_{idx:04d}",
                    "domain": domain,
                    "status": "ok",
                    "excluded_from_model_error": False,
                    "perfect": False,
                },
            }
            lines.append(json.dumps(record, sort_keys=True))
        return "\n".join(lines) + "\n"

    write_task(
        "P6.2/01",
        {
            "candidate_sha": p62_candidate,
            "baseline_sha": "a" * 40,
            "boundaries": {
                "recheck_uv_lock_sha256": uv_sha,
                "recheck_pyproject_sha256": pyproject_sha,
                "frozen_config_raw_sha256_expected": config_raw_sha,
            },
            "train_step": {
                "status": "ok",
                "backend": "torch-hf",
                "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
                "training_steps": 1,
                "max_steps": 1,
                "zero_variance_group_count": 3,
                "grad_global_norm": 0.4254595641089658,
                "grad_all_finite": True,
                "single_step_claim_scope": "pipeline_operability_only_not_training_gain",
                "parameter_digests": {
                    "pre_update": "sha256:" + "4" * 64,
                    "post_update": "sha256:" + "5" * 64,
                    "reloaded": "sha256:" + "5" * 64,
                    "reload_matches_post_update": True,
                    "changed": True,
                },
                "selected_groups": [
                    {
                        "scenario_id": "software_base_0101",
                        "zero_variance": False,
                        "reward_std": 0.21650635094610965,
                        "rewards": [0.0, 0.0, 0.5, 0.0],
                    }
                ],
            },
            "blind_comparison": {
                "single_step_claim_scope": "pipeline_operability_only_not_training_gain",
                "blind_slice": {
                    "scenario_count": 350,
                    "mode": "public_test_blind_slice",
                    "domain_counts": {"materials": 186, "software": 164},
                },
                "metrics": {
                    "overall": {
                        "base": {"mean_reward": 0.008095238095238096},
                        "step1": {"mean_reward": 0.14416666666666667},
                        "delta": {"mean_reward": 0.13607142857142857},
                    },
                    "materials": {
                        "base": {"mean_reward": 0.015232974910394267},
                        "step1": {"mean_reward": 0.015905017921146954},
                    },
                    "software": {
                        "base": {"mean_reward": 0.0},
                        "step1": {"mean_reward": 0.2896341463414634},
                    },
                },
                "episode_changes": {
                    "changed_episodes": 107,
                    "improved_episodes": 101,
                    "by_domain": {
                        "materials": {"changed_episodes": 12, "improved_episodes": 6, "regressed_episodes": 6, "unchanged_episodes": 174},
                        "software": {"changed_episodes": 95, "improved_episodes": 95, "regressed_episodes": 0, "unchanged_episodes": 69},
                    },
                },
            },
            "offline_regrade_check": {
                "checks": {
                    "zero_mismatches": True,
                    "zero_exceptions": True,
                    "all_datasets_exact_score_metric_consistency": True,
                },
                "datasets": {
                    "eval_base": {"episode_count": 350, "regraded_count": 350, "exact_outcome_match_count": 350, "exceptions_count": 0},
                    "eval_step1": {"episode_count": 350, "regraded_count": 350, "exact_outcome_match_count": 350, "exceptions_count": 0},
                    "train": {"episode_count": 16, "regraded_count": 16, "exact_outcome_match_count": 16, "exceptions_count": 0},
                },
            },
            "baseline_root": {"benchmark_3_ok": True},
            "all_gates_passed": True,
        },
        extra_files={
            "eval_base_episodes.jsonl": _synthetic_episode_lines("base"),
            "eval_step1_episodes.jsonl": _synthetic_episode_lines("step1"),
        },
    )
    (root / "P6.2/01/verification_a.log").write_text("10 passed, 33 deselected in 0.10s\n", encoding="utf-8")
    (root / "P6.2/01/verification_b.log").write_text("12 passed in 0.10s\n", encoding="utf-8")

    repo_dir = root / "synthetic-repo"
    (repo_dir / "src/recheck/training/configs").mkdir(parents=True)
    (repo_dir / "uv.lock").write_bytes(uv_bytes)
    (repo_dir / "pyproject.toml").write_bytes(pyproject_bytes)
    (repo_dir / "src/recheck/training/configs/prime_rl_recheck_v1.toml").write_bytes(config_bytes)
    oversight_path = root / "events.jsonl"
    events = [
        {"task": task, "action": "pass", "sha": synthetic_head}
        for task in FINAL_ATTEMPTS
    ]
    oversight_path.write_text("\n".join(json.dumps(item) for item in events) + "\n", encoding="utf-8")
    return {
        "root": root,
        "repo_dir": repo_dir,
        "oversight": oversight_path,
        "head": synthetic_head,
        "p62_candidate": p62_candidate,
        "dagmem_sha": dagmem_sha,
        "sure_sha": sure_sha,
        "config_canonical": config_canonical,
    }


def test_package_release_minimal_synthetic_evidence(tmp_path: Path) -> None:
    fixture = _write_minimal_evidence(tmp_path / "evidence")
    out_dir = tmp_path / "package-out"
    result = package_release(
        fixture["root"],
        out_dir,
        repo_dir=fixture["repo_dir"],
        oversight_events=fixture["oversight"],
        candidate_sha_override=fixture["head"],
        strict=False,
    )
    assert result["ok"] is True
    assert result["leak_count"] == 0
    assert result["all_gates_passed"] is True
    for name in (
        "run_manifest.json",
        "results_table.json",
        "results_table.csv",
        "results_table.md",
        "limitations_and_known_issues.md",
        "leak_scan.json",
    ):
        assert (out_dir / name).is_file()

    table = json.loads((out_dir / "results_table.json").read_text(encoding="utf-8"))
    assert table["schema_version"] == "recheck.p71.results_table.v1"
    assert table["task_count"] == 14
    missing_keys = {(item["task"], item["metric"]) for item in table["missing_metrics"]}
    assert missing_keys, "partial synthetic evidence should report absent optional metrics"
    rows = {(row["task"], row["metric"]): row for row in table["metrics"]}
    assert rows[("P2.1", "differential_policy_comparisons")]["value"] == 4500
    assert rows[("P2.1", "differential_mismatch_count")]["value"] == 0
    assert rows[("P4.1", "dagmem_missed_recheck_rate")]["value"] == 0.2222222222222222
    assert rows[("P4.1", "dagmem_binary_sha256")]["value"] == fixture["dagmem_sha"]
    assert rows[("P4.2", "sure_binary_sha256")]["value"] == fixture["sure_sha"]
    assert rows[("P5.1", "dataset_total_scenarios")]["value"] == 1800
    assert rows[("P5.2", "total_cost_usd")]["value"] == 21.491483
    assert rows[("P5.2", "paired_dagmem_minus_no_memory_episode_reward_diff")]["value"] == pytest.approx(
        0.14107142857142863
    )
    assert rows[("P6.1", "admitted_groups")]["value"] == 6
    assert rows[("P6.2", "single_step_claim_scope")]["value"] == "pipeline_operability_only_not_training_gain"
    assert rows[("P6.2", "overall_base_mean_reward")]["value"] == 0.008095238095238096
    assert ("P6.2", "overall_base_mean_reward") not in missing_keys
    assert ("P5.2", "total_cost_usd") not in missing_keys
    assert rows[("P6.2", "zero_variance_group_count")]["value"] == 3
    assert rows[("P6.2", "overall_base_mean_reward")]["source_file"] == "evidence/P6.2/01/results.json"
    assert rows[("P6.2", "overall_base_mean_reward")]["source_key"] == "blind_comparison.metrics.overall.base.mean_reward"
    assert rows[("P2.1", "core_pytest_passed")]["value"] == 100
    assert rows[("P6.2", "verification_b_passed")]["value"] == 12
    # P7.1 round-02: strict_pass_rate is recomputed from saved episodes, never
    # aliased to mean_reward, and carries exact provenance.
    assert rows[("P6.2", "overall_base_strict_pass_rate")]["value"] == 0.0
    assert rows[("P6.2", "overall_step1_strict_pass_rate")]["value"] == 0.0
    assert rows[("P6.2", "overall_base_perfect_episodes")]["value"] == 0
    assert rows[("P6.2", "overall_step1_perfect_episodes")]["value"] == 0
    assert rows[("P6.2", "overall_base_nonzero_reward_episodes")]["value"] == 19
    assert rows[("P6.2", "overall_step1_nonzero_reward_episodes")]["value"] == 114
    assert rows[("P6.2", "materials_base_strict_pass_rate")]["value"] == 0.0
    assert rows[("P6.2", "software_step1_strict_pass_rate")]["value"] == 0.0
    assert rows[("P6.2", "materials_base_nonzero_reward_episodes")]["value"] == 19
    assert rows[("P6.2", "software_base_nonzero_reward_episodes")]["value"] == 0
    assert rows[("P6.2", "software_step1_nonzero_reward_episodes")]["value"] == 95
    for metric, file_name, key in (
        ("overall_base_strict_pass_rate", "eval_base_episodes.jsonl", "recomputed_outcome_perfect_rate"),
        ("overall_step1_strict_pass_rate", "eval_step1_episodes.jsonl", "recomputed_outcome_perfect_rate"),
        ("overall_base_nonzero_reward_episodes", "eval_base_episodes.jsonl", "recomputed_nonzero_reward_count"),
        ("overall_step1_nonzero_reward_episodes", "eval_step1_episodes.jsonl", "recomputed_nonzero_reward_count"),
        ("materials_step1_strict_pass_rate", "eval_step1_episodes.jsonl", "recomputed_outcome_perfect_rate"),
        ("software_step1_nonzero_reward_episodes", "eval_step1_episodes.jsonl", "recomputed_nonzero_reward_count"),
    ):
        row = rows[("P6.2", metric)]
        assert row["source_file"] == f"evidence/P6.2/01/{file_name}"
        assert row["source_key"] == key
        assert row["derived"] is True
    assert ("P6.2", "overall_base_strict_pass_rate") not in missing_keys
    assert ("P6.2", "overall_step1_strict_pass_rate") not in missing_keys

    csv_text = (out_dir / "results_table.csv").read_text(encoding="utf-8")
    assert "P6.2,01,rl_and_blind_eval,overall_base_mean_reward" in csv_text
    assert "evidence/P6.2/01/results.json" in csv_text
    md_text = (out_dir / "results_table.md").read_text(encoding="utf-8")
    assert "# Consolidated Results Table (P0.1–P6.2)" in md_text
    assert "| rl_and_blind_eval | overall_base_mean_reward | 0.008095238095238096 |" in md_text
    assert "## P6.2 — evidence/P6.2/01" in md_text

    manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "recheck.p71.run_manifest.v1"
    assert manifest["release_candidate"]["recheck_head_sha"] == fixture["head"]
    assert manifest["release_candidate"]["previous_accepted_baseline_sha"] == fixture["p62_candidate"]
    assert manifest["release_candidate"]["release_action_taken"] is False
    assert manifest["release_candidate"]["release_decision_owner"] == "user"
    assert manifest["python_lockfile"]["matches"] is True
    assert manifest["pyproject"]["matches"] is True
    assert manifest["frozen_training_config"]["raw_sha256_matches"] is True
    assert manifest["frozen_training_config"]["canonical_digest_matches"] is True
    assert manifest["frozen_training_config"]["canonical_digest"] == fixture["config_canonical"]
    assert manifest["pinned_upstream"]["dagmem"]["binary_sha256"] == fixture["dagmem_sha"]
    assert manifest["pinned_upstream"]["SURE"]["binary_sha256"] == fixture["sure_sha"]
    assert manifest["pinned_upstream"]["verifiers"]["pinned_commit"] == "38dedcf463855636bc79bbcc25d0101cf45a6b84"
    assert manifest["gate_status_summary"] and all(
        gate["workflow_status"] == "passed" and gate["integrity_ok"] for gate in manifest["gate_status_summary"]
    )
    assert manifest["all_gates_passed"] is True
    assert manifest["scientific_honesty"]["single_step_rl_claim_scope"] == "pipeline_operability_only_not_training_gain"

    limitations_md = (out_dir / "limitations_and_known_issues.md").read_text(encoding="utf-8")
    assert "pipeline_operability_only_not_training_gain" in limitations_md
    assert "multi-seed" in limitations_md
    assert "equal-budget" in limitations_md
    assert "zero reward variance" in limitations_md
    assert "4 of 8 RTX 3090" in limitations_md
    assert "public_test" in limitations_md and "formal blind split key" in limitations_md
    assert "macOS restricted sandbox" in limitations_md
    assert "P6.1 attempt-02 report header typo" in limitations_md
    assert "No publish or release action has been taken" in limitations_md
    assert "## L14" in limitations_md
    assert "aliased" in limitations_md and "0/350" in limitations_md
    assert "19/350" in limitations_md and "114/350" in limitations_md
    assert "0.008095" in limitations_md and "0.144167" in limitations_md
    assert "outcome.perfect" in limitations_md
    assert table["limitations_and_known_issues"][-1]["id"] == "L14"
    assert len(table["limitations_and_known_issues"]) == len(LIMITATIONS)
    assert "## L01" in render_limitations_markdown()

    integrity = verify_evidence_integrity(fixture["root"])
    assert integrity["all_ok"] is True and integrity["task_count"] == 14
    leak = json.loads((out_dir / "leak_scan.json").read_text(encoding="utf-8"))
    assert leak["leak_count"] == 0 and leak["passed"] is True
    assert leak["scanned_file_count"] >= 4

    # Strict mode rejects the deliberately partial synthetic evidence instead of inventing values.
    with pytest.raises(ValueError):
        build_results_table(fixture["root"], strict=True)
    with pytest.raises(ValueError):
        package_release(
            fixture["root"],
            tmp_path / "strict-out",
            repo_dir=fixture["repo_dir"],
            oversight_events=fixture["oversight"],
            candidate_sha_override=fixture["head"],
            strict=True,
        )


def test_readme_english_clean_directory_commands_and_no_optional_imports() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert not re.search(r"[一-鿿]", readme), "README.md must be 100% English"
    assert "Quickstart" in readme
    normalized_readme = " ".join(readme.split())
    for required in (
        'git clone --no-local',
        'uv sync --frozen --offline --python 3.12',
        'uv run --offline recheck doctor --json',
        'uv run --offline recheck demo --out-dir',
        'uv run --offline recheck viz',
        '--evidence-dir',
        '--ablation-dir',
        'uv run --offline pytest -m "not verifiers and not dagmem and not sure"',
        'examples/01_custom_materials_scenario.py',
        'examples/02_evaluate_custom_solver.py',
        'examples/03_ledger_graph_and_handoff.py',
        'pipeline_operability_only_not_training_gain',
        'strict_pass_rate',
        'mean_reward',
        '0/350',
        '19/350',
        '114/350',
        '0.0081',
        '0.1442',
        '15.4%',
        '66.7%',
        '0.3037',
        '0.3804',
        '0.3679',
        '0.4716',
        '9/23',
        'dagmem',
        'SURE',
        'verifiers',
        'multi-seed',
        'equal-budget',
        'public_test',
        'formal blind split key',
        '38dedcf463855636bc79bbcc25d0101cf45a6b84',
        '5e43d1e0e0ed9234debe7a4d35ff8f0c9338f3e7',
        'a2cf0aa5f1e177bf14074e2d7c5a74477ec915a4',
        '182d43c2a183e61c00e229392b5f33935ac90b3038bbd093669597853caae7bf',
        'd1ae0e52b053716001b78e63da6acf3995129ac94bc5242da7eba144f40137ed',
        '3c9306d1962f4a8f06c5caf8567ed1d3fd5c505b4edf1a1f0492c77e5b67c6f5',
        'Release and publication decisions belong to the user',
    ):
        assert required in normalized_readme, f"README missing: {required}"
    assert "/home/" not in readme and "/Users/" not in readme

    docs_dir = REPO_ROOT / "docs"
    docs_markdown = sorted(docs_dir.glob("*.md"))
    assert [path.name for path in docs_markdown] == [
        "ARCHITECTURE.md",
        "ARCHITECTURE.zh-CN.md",
        "CLI_REFERENCE.md",
        "CLI_REFERENCE.zh-CN.md",
        "USER_GUIDE.md",
        "USER_GUIDE.zh-CN.md",
    ]
    doc_files = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "README.zh-CN.md",
        REPO_ROOT / "LICENSE",
        *docs_markdown,
    ]
    assert len(doc_files) == 9
    assert all(path.is_file() for path in doc_files)
    leak = run_leak_scan(doc_files, root=REPO_ROOT)
    assert leak["leak_count"] == 0, leak["hits"]

    allowed_roots = {
        "__future__",
        "argparse",
        "collections",
        "csv",
        "dataclasses",
        "datetime",
        "fractions",
        "getpass",
        "hashlib",
        "json",
        "os",
        "pathlib",
        "re",
        "socket",
        "subprocess",
        "sys",
        "tempfile",
        "typing",
        "recheck",
    }
    forbidden_roots = {"torch", "transformers", "verifiers", "dagmem", "SURE", "sure"}
    delivery_dir = REPO_ROOT / "src/recheck/delivery"
    for path in sorted(delivery_dir.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                roots = [node.module.split(".")[0]]
            else:
                continue
            for root in roots:
                assert root not in forbidden_roots, f"{path.name} imports forbidden optional module {root}"
                assert root in allowed_roots, f"{path.name} imports unexpected module {root}"

    # Sanitized example produced by the demo obeys the same zero-leak rule and
    # canonical digest stability is covered by the determinism test above.
    assert canonical_hash({"ok": True}) == canonical_hash({"ok": True})


# ---------------------------------------------------------------------------
# P7.1 round-02: runnable examples, bilingual docs, link + leak checks
# ---------------------------------------------------------------------------


def test_examples_run_offline_and_emit_valid_json() -> None:
    examples = {
        "01_custom_materials_scenario.py": (
            "recheck.example.materials_custom.v1",
            lambda data: (
                data["ok"] is True
                and data["episode_grade"]["perfect"] is True
                and data["episode_grade"]["reward_exact"] == "1/1"
                and data["tool_gateway"]["budget_spent"] == 1
                and set(data["units_seen"]["batches"].values()) >= {"MPa", "kPa"}
            ),
        ),
        "02_evaluate_custom_solver.py": (
            "recheck.example.custom_solver_eval.v1",
            lambda data: (
                data["ok"] is True
                and data["solvers"]["perfect_reference"]["offline_regrade_consistent"] is True
                and data["solvers"]["perfect_reference"]["overall"]["strict_pass_rate"] == 1.0
                and data["solvers"]["naive_partial_credit"]["offline_regrade_consistent"] is True
                and data["solvers"]["naive_partial_credit"]["overall"]["strict_pass_rate"] == 0.0
                and data["solvers"]["naive_partial_credit"]["overall"]["mean_reward"] > 0.0
            ),
        ),
        "03_ledger_graph_and_handoff.py": (
            "recheck.example.ledger_graph_handoff.v1",
            lambda data: (
                data["ok"] is True
                and data["ledger"]["ok"] is True
                and data["ledger"]["online_rebuilt_view_match"] is True
                and data["dependency_graph"]["ok"] is True
                and data["dependency_graph"]["historical_cursor_replay_exact"] is True
                and data["control_handoff"]["ok"] is True
                and data["control_handoff"]["stale_write_success_count"] == 0
                and data["control_handoff"]["fork_isolated"] is True
            ),
        ),
    }
    for script_name, (schema_version, predicate) in examples.items():
        script = REPO_ROOT / "examples" / script_name
        assert script.is_file(), script_name
        result = subprocess.run(
            [sys.executable, str(script), "--json"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            env={"PATH": "/usr/bin:/bin", "PYTHONUTF8": "1"},
            check=False,
            timeout=180,
        )
        assert result.returncode == 0, f"{script_name}: {result.stderr}"
        data = json.loads(result.stdout)
        assert data["schema_version"] == schema_version
        assert predicate(data), f"{script_name} assertion failed: {data}"
        assert "/home/" not in result.stdout and "/Users/" not in result.stdout
        assert "/tmp/" not in result.stdout


def test_bilingual_docs_exist_nonempty_and_links_valid() -> None:
    required = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "README.zh-CN.md",
        REPO_ROOT / "docs/USER_GUIDE.md",
        REPO_ROOT / "docs/USER_GUIDE.zh-CN.md",
        REPO_ROOT / "docs/ARCHITECTURE.md",
        REPO_ROOT / "docs/ARCHITECTURE.zh-CN.md",
        REPO_ROOT / "docs/CLI_REFERENCE.md",
        REPO_ROOT / "docs/CLI_REFERENCE.zh-CN.md",
        REPO_ROOT / "examples/README.md",
        REPO_ROOT / "examples/01_custom_materials_scenario.py",
        REPO_ROOT / "examples/02_evaluate_custom_solver.py",
        REPO_ROOT / "examples/03_ledger_graph_and_handoff.py",
    ]
    for path in required:
        assert path.is_file(), path
        assert path.stat().st_size > 200, path

    # README.md stays 100% English; Chinese README contains CJK content.
    english_readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert not re.search(r"[一-鿿]", english_readme)
    zh_readme = (REPO_ROOT / "README.zh-CN.md").read_text(encoding="utf-8")
    assert re.search(r"[一-鿿]", zh_readme)
    assert "strict_pass_rate" in zh_readme and "mean_reward" in zh_readme
    assert "0/350" in zh_readme and "19/350" in zh_readme and "114/350" in zh_readme
    for token in ("US", "USER_GUIDE", "ARCHITECTURE", "CLI_REFERENCE"):
        assert token in english_readme and token in zh_readme

    docs_markdown = sorted((REPO_ROOT / "docs").glob("*.md"))
    assert len(docs_markdown) == 6
    markdown_files = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "README.zh-CN.md",
        *docs_markdown,
        REPO_ROOT / "examples/README.md",
    ]
    assert len(markdown_files) == 9
    link_pattern = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
    checked_links = 0
    for doc in markdown_files:
        text = doc.read_text(encoding="utf-8")
        assert "_V1.md" not in text, f"stale internal spec reference in {doc.name}"
        for match in link_pattern.finditer(text):
            target = match.group(1).strip("<>")
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            relative = target.split("#", 1)[0]
            if not relative:
                continue
            checked_links += 1
            destination = (doc.parent / relative).resolve()
            assert destination.exists(), f"broken relative link in {doc.name}: {target}"
    assert checked_links >= 80

    # Both architecture documents point at the surviving bilingual guides, and
    # all 9 Markdown files above are covered by the link check.
    arch_en = (REPO_ROOT / "docs/ARCHITECTURE.md").read_text(encoding="utf-8")
    arch_zh = (REPO_ROOT / "docs/ARCHITECTURE.zh-CN.md").read_text(encoding="utf-8")
    for doc_name in ("USER_GUIDE.md", "CLI_REFERENCE.md", "ARCHITECTURE.zh-CN.md"):
        assert doc_name in arch_en, doc_name
    for doc_name in ("USER_GUIDE.zh-CN.md", "CLI_REFERENCE.zh-CN.md", "ARCHITECTURE.md"):
        assert doc_name in arch_zh, doc_name

    # CLI reference mentions every documented module command and key flags.
    cli_en = (REPO_ROOT / "docs/CLI_REFERENCE.md").read_text(encoding="utf-8")
    cli_zh = (REPO_ROOT / "docs/CLI_REFERENCE.zh-CN.md").read_text(encoding="utf-8")
    for token in (
        "recheck --version",
        "recheck doctor",
        "recheck demo",
        "recheck schema export",
        "recheck validate",
        "recheck control",
        "recheck.delivery.repro_demo",
        "recheck.delivery.package",
        "recheck.eval.frozen_suite",
        "recheck.harness.capabilities",
        "recheck.experiments.runner",
        "recheck.experiments.p52_analysis",
        "recheck.runners.offline",
        "recheck.training.p61_audit",
        "recheck.training.rl_loop",
        "RECHECK_DAGMEM_BIN",
        "RECHECK_SURE_BIN",
        "RECHECK_GRADER_SPLIT_KEY_FILE",
        "RECHECK_VERIFIERS_WHEEL",
        "--hard-stop-usd",
        "--scenario-ids-file",
        "recheck viz",
        "recheck.delivery.viz",
        "--evidence-dir",
        "--demo-json",
        "--p41-dir",
        "--p52-dir",
        "--p62-dir",
        "--ablation-dir",
        "--lang",
        "--title",
    ):
        assert token in cli_en, token
        assert token in cli_zh, token


def test_all_docs_and_examples_pass_leak_scan() -> None:
    files = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "README.zh-CN.md",
        REPO_ROOT / "LICENSE",
        *sorted((REPO_ROOT / "docs").glob("*.md")),
        *sorted((REPO_ROOT / "examples").glob("*.md")),
        *sorted((REPO_ROOT / "examples").glob("*.py")),
    ]
    assert len(files) >= 8
    leak = run_leak_scan(files, root=REPO_ROOT)
    assert leak["leak_count"] == 0, leak["hits"]
    assert leak["passed"] is True


# ---------------------------------------------------------------------------
# P7.1 round-03: built-in recheck viz offline interactive HTML visualizer
# ---------------------------------------------------------------------------


def _extract_viz_payload(html: str) -> dict[str, Any]:
    match = re.search(
        r'<script id="recheck-viz-data" type="application/json">(.*?)</script>',
        html,
        flags=re.S,
    )
    assert match is not None, "missing embedded payload script"
    return json.loads(match.group(1))


def _assert_inline_js_valid(html: str) -> None:
    scripts = re.findall(
        r'<script(?![^>]*\btype="application/json")[^>]*>(.*?)</script>',
        html,
        flags=re.S,
    )
    assert len(scripts) == 1, "expected exactly one inline JavaScript block"
    script = scripts[0]
    assert '"use strict"' in script
    with tempfile.TemporaryDirectory(prefix="recheck-viz-js-") as temp_dir:
        path = Path(temp_dir) / "inline.js"
        path.write_text(script, encoding="utf-8")
        proc = subprocess.run(
            ["node", "--check", str(path)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, proc.stderr


def _visible_static_markup(html: str) -> str:
    stripped = re.sub(r"<script.*?</script>", "", html, flags=re.S)
    return re.sub(r"<style.*?</style>", "", stripped, flags=re.S)


def test_viz_standalone_cli_and_determinism(tmp_path: Path) -> None:
    from recheck.delivery.viz import generate_viz

    out_cli = tmp_path / "viz-cli.html"
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        code = cli.main(["viz", "--out", str(out_cli)])
    assert code == 0
    summary = json.loads(stdout.getvalue())
    assert summary["ok"] is True
    assert summary["views_available"] == ["A"]
    assert summary["leak_count"] == 0
    assert summary["default_lang"] == "en"
    assert summary["size_bytes"] == out_cli.stat().st_size
    assert summary["sha256"] == hashlib.sha256(out_cli.read_bytes()).hexdigest()
    assert str(tmp_path) not in stdout.getvalue()
    assert out_cli.is_file()

    out_module = tmp_path / "viz-module.html"
    proc = subprocess.run(
        [sys.executable, "-m", "recheck.delivery.viz", "--out", str(out_module)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    module_summary = json.loads(proc.stdout)
    assert module_summary["ok"] is True
    assert module_summary["views_available"] == ["A"]
    assert module_summary["leak_count"] == 0
    assert out_cli.read_bytes() == out_module.read_bytes()

    out_direct = tmp_path / "viz-direct.html"
    direct_summary = generate_viz(out_direct)
    assert direct_summary["sha256"] == summary["sha256"]
    assert out_cli.read_bytes() == out_direct.read_bytes()

    out_zh = tmp_path / "viz-zh.html"
    zh_summary = generate_viz(out_zh, lang="zh", title="Custom <Viz> & Report")
    assert zh_summary["default_lang"] == "zh"
    assert zh_summary["leak_count"] == 0
    zh_html = out_zh.read_text(encoding="utf-8")
    assert "<title>Custom &lt;Viz&gt; &amp; Report</title>" in zh_html

    html = out_cli.read_text(encoding="utf-8")
    assert "<title>Recheck — Selective Verification After Evidence Changes</title>" in html
    assert '<meta name="color-scheme" content="light dark">' in html
    assert 'role="tablist"' in html
    assert 'aria-selected="true"' in html
    assert 'hidden="until-found"' in html
    assert "prefers-color-scheme: dark" in html
    assert "light-dark(" in html
    assert "http://" not in html and "https://" not in html
    assert "innerHTML" not in html
    assert re.search(r"<script[^>]+\bsrc=", html, flags=re.I) is None
    assert re.search(r"<link[^>]+\bhref=", html, flags=re.I) is None
    assert html.count("</script>") == 2
    assert 'aria-selected="true" tabindex="0"' in html
    assert 'id="technical-appendix"' in html
    assert 'id="section-tasks"' in html and 'id="section-handoff"' in html
    assert 'id="section-ablation"' in html and 'id="section-rl"' in html
    assert 'id="header-conclusions"' in html
    assert 'id="header-integration"' in html
    header_js = html.split("function renderHeaderLede() {", 1)[1].split("// Task section:", 1)[0]
    assert not re.search(r"\bP[0-7](?:\.[0-9]+)?\b", header_js)
    for banned in ("要么", "极简", "点题", "反转", "高潮", "悬念", "重塑", "拆穿", "颠覆"):
        assert banned not in header_js, banned
    for view in ("q", "b", "c", "d"):
        assert f'id="appendix-tab-{view}"' in html
        assert f'id="appendix-panel-{view}"' in html

    visible = _visible_static_markup(html)
    for forbidden in ("P0.1", "P6.2", "P7.1", "View A", "View B", "View C", "View D"):
        assert forbidden not in visible
    for banned in ("要么", "极简", "点题", "反转", "高潮", "悬念", "重塑", "拆穿", "颠覆"):
        assert banned not in html, banned

    payload = _extract_viz_payload(html)
    assert payload["schema_version"] == "recheck.p71.viz.v1"
    assert payload["default_lang"] == "en"
    assert payload["views_available"] == ["A"]
    assert payload["views"]["A"] is not None
    assert payload["views"]["B"] is None
    assert payload["views"]["C"] is None
    assert payload["views"]["D"] is None
    assert payload["views"]["Q"] is None
    view_a = payload["views"]["A"]
    assert view_a["kpis"]["reward_exact"] == "1/1"
    assert view_a["kpis"]["budget_spent"] == 1 and view_a["kpis"]["tool_budget"] == 2
    assert view_a["kpis"]["stale_blocked"] == 5
    assert view_a["kpis"]["stale_success"] == 0
    assert len(view_a["steps"]) >= 12
    step_ids = [step["id"] for step in view_a["steps"]]
    for required_step in (
        "stage1_seal",
        "stage2_revocation",
        "stage2_gateway_query",
        "stage2_submission_grading",
        "control_pause",
        "paused_inject_rejected",
        "control_resume",
        "realtime_inject",
        "read_only_review",
        "takeover_handoff",
        "stale_write_rejected",
        "fork_pi_branch",
    ):
        assert required_step in step_ids

    _assert_inline_js_valid(html)
    _assert_inline_js_valid(zh_html)
    leak = run_leak_scan([out_cli, out_zh], root=tmp_path)
    assert leak["leak_count"] == 0 and leak["passed"] is True


def _write_viz_fixture(root: Path) -> dict[str, Path]:
    xss = "</script><img onerror=alert(1)>"
    demo_dir = root / "P7.1" / "02"
    demo_dir.mkdir(parents=True, exist_ok=True)
    example = {
        "schema_version": "recheck.p71.sanitized_example.v1",
        "description": "XSS/leak fixture " + xss + " at /home/alice/secret",
        "claim_scope": "pipeline_operability_only_not_training_gain",
        "materials_abc_revision": {
            "scenario_id": "sc_xss_fixture",
            "sets": {"recheck_set": ["A", "B"], "flip_set": ["A"], "unaffected_set": ["C"]},
            "behavior_summary": {
                "A": {
                    "recheck_required": True,
                    "stage1_verdict": "accept",
                    "stage2_verdict": "defer",
                    "stage2_interval_mpa": [5.0, 9.0],
                    "stage2_evidence_version": "v2",
                },
                "B": {
                    "recheck_required": True,
                    "stage1_verdict": "accept",
                    "stage2_verdict": "accept",
                    "stage2_interval_mpa": [8.0, 12.0],
                    "stage2_evidence_version": "v2",
                },
                "C": {
                    "recheck_required": False,
                    "stage1_verdict": "accept",
                    "stage2_verdict": "accept",
                    "stage2_interval_mpa": [6.0, 8.0],
                    "stage2_evidence_version": "v1",
                },
            },
            "stage1_public_view": {
                "scenario_id": "sc_xss_fixture",
                "tool_budget": 2,
                "claims": [
                    {"claim_id": "A", "instrument_id": "inst_1"},
                    {"claim_id": "B", "instrument_id": "inst_1"},
                    {"claim_id": "C", "instrument_id": "inst_2"},
                ],
                "initial_reports": [],
            },
            "stage1_submission": {
                "scenario_id": "sc_xss_fixture",
                "stage": 1,
                "decisions": [
                    {"claim_id": "A", "low": 6.0, "high": 8.0, "verdict": "accept"},
                    {"claim_id": "B", "low": 9.0, "high": 11.0, "verdict": "accept"},
                    {"claim_id": "C", "low": 6.0, "high": 8.0, "verdict": "accept"},
                ],
            },
            "stage1_seal": {"scenario_id": "sc_xss_fixture", "sealed": True, "seal_id": "sha256:" + "1" * 64},
            "stage2_notification": {
                "scenario_id": "sc_xss_fixture",
                "notice_kind": "report_revoked",
                "revoked_reports": [{"instrument_id": "inst_1", "version": "v1"}],
            },
            "stage2_tool_query": {
                "instrument_id": "inst_1",
                "result_status": "ok",
                "receipt": {"token": "raw-secret-token-value", "cost": 1, "budget_after": 1},
            },
            "stage2_submission": {
                "scenario_id": "sc_xss_fixture",
                "stage": 2,
                "recheck_set": ["A", "B"],
                "decisions": [
                    {"claim_id": "A", "low": 5.0, "high": 9.0, "verdict": "defer", "evidence_ref": {"version": "v2"}},
                    {"claim_id": "B", "low": 8.0, "high": 12.0, "verdict": "accept", "evidence_ref": {"version": "v2"}},
                    {"claim_id": "C", "low": 6.0, "high": 8.0, "verdict": "accept", "evidence_ref": {"version": "v1"}},
                ],
            },
            "independent_oracle": {
                "agreement": {"all_match": True},
                "gold_sets": {"recheck_set": ["A", "B"], "flip_set": ["A"], "unaffected_set": ["C"]},
                "stage1": {
                    "A": {"instrument_id": "inst_1", "version": "v1", "low": 6.0, "high": 8.0, "verdict": "accept"},
                    "B": {"instrument_id": "inst_1", "version": "v1", "low": 9.0, "high": 11.0, "verdict": "accept"},
                    "C": {"instrument_id": "inst_2", "version": "v1", "low": 6.0, "high": 8.0, "verdict": "accept"},
                },
                "stage2": {
                    "A": {"instrument_id": "inst_1", "version": "v2", "low": 5.0, "high": 9.0, "verdict": "defer"},
                    "B": {"instrument_id": "inst_1", "version": "v2", "low": 8.0, "high": 12.0, "verdict": "accept"},
                    "C": {"instrument_id": "inst_2", "version": "v1", "low": 6.0, "high": 8.0, "verdict": "accept"},
                },
            },
            "episode_grade": {
                "perfect": True,
                "reward": 1.0,
                "reward_exact": "1/1",
                "metrics": {"budget_spent": 1, "tool_calls": 1},
                "gold_sets": {"recheck_set": ["A", "B"], "flip_set": ["A"], "unaffected_set": ["C"]},
            },
        },
        "cross_harness_handoff": {
            "commands": [
                {
                    "actor": "operator",
                    "command": "pause",
                    "status": "applied",
                    "epoch_before": 1,
                    "epoch_after": 2,
                    "detail": {"budget": {"initial": 10, "spent": 2, "reserved": 0, "available": 8}, "retry_count": 1},
                },
                {
                    "actor": "operator",
                    "command": "inject",
                    "status": "failed",
                    "epoch_before": 2,
                    "epoch_after": 2,
                    "error_code": "RECHECK_E_CONTROL_INVALID_STATE",
                    "detail": {},
                },
                {
                    "actor": "executor-claude",
                    "command": "resume",
                    "status": "applied",
                    "epoch_before": 2,
                    "epoch_after": 3,
                    "detail": {},
                },
                {
                    "actor": "operator",
                    "command": "inject",
                    "status": "applied",
                    "epoch_before": 3,
                    "epoch_after": 3,
                    "detail": {"deduplicated": False, "harness": "claude", "message_id": "msg-" + xss},
                },
                {
                    "actor": "operator",
                    "command": "review",
                    "status": "applied",
                    "epoch_before": 3,
                    "epoch_after": 3,
                    "detail": {},
                },
                {
                    "actor": "operator",
                    "command": "takeover",
                    "status": "applied",
                    "epoch_before": 3,
                    "epoch_after": 4,
                    "detail": {
                        "from_actor": "executor-claude",
                        "to_actor": "executor-codex",
                        "target_harness": "codex",
                        "remaining_budget": 8,
                        "retry_count": 1,
                        "event_cursor": 11,
                        "pending_operations": [],
                    },
                },
                {
                    "actor": "operator",
                    "command": "pause",
                    "status": "applied",
                    "epoch_before": 4,
                    "epoch_after": 5,
                    "detail": {},
                },
                {
                    "actor": "executor-codex",
                    "command": "resume",
                    "status": "failed",
                    "epoch_before": 5,
                    "epoch_after": 5,
                    "error_code": "RECHECK_E_RESUME_PRECONDITION_MISMATCH",
                    "detail": {},
                },
                {
                    "actor": "executor-codex",
                    "command": "resume",
                    "status": "applied",
                    "epoch_before": 5,
                    "epoch_after": 6,
                    "detail": {},
                },
                {
                    "actor": "operator",
                    "command": "fork",
                    "status": "applied",
                    "epoch_before": 6,
                    "epoch_after": 6,
                    "detail": {
                        "new_branch_id": "fork-pi",
                        "new_branch_epoch": 1,
                        "new_branch_event_cursor": 2,
                        "source_event_cursor": 15,
                        "fork_cursor": 15,
                        "harness": "pi",
                        "inherited_budget": {"initial": 10, "spent": 2, "remaining": 8},
                        "inherited_control_state": {
                            "pending_recheck_ids": ["A", "B"],
                            "sealed_decision_ids": ["stage1-sealed"],
                        },
                        "inherited_retry_count": 1,
                    },
                },
            ],
            "handoff_bundle": {
                "from_actor": "executor-claude",
                "to_actor": "executor-codex",
                "epoch": 4,
                "event_cursor": 11,
                "remaining_budget": 8,
                "retry_count": 1,
                "pending_recheck_ids": ["A", "B"],
                "observation_scope": "full",
                "schema_version": "1.0.0",
                "workspace_snapshot_files": [{"path": "claims.md", "size_bytes": 54}],
            },
            "inspect_snapshots": {
                "paused": {
                    "epoch": 2,
                    "active_writer": None,
                    "harness": "claude",
                    "paused": True,
                    "remaining_budget": 8,
                    "event_cursor": 7,
                    "active_evidence_ids": ["ev:inst_1:v1"],
                    "pending_recheck_ids": ["A", "B"],
                    "sealed_decision_ids": ["stage1-sealed"],
                    "inject_messages_count": 0,
                },
                "resumed_claude": {
                    "epoch": 3,
                    "active_writer": "executor-claude",
                    "harness": "claude",
                    "paused": False,
                    "remaining_budget": 8,
                    "event_cursor": 8,
                    "active_evidence_ids": ["ev:inst_1:v1"],
                    "pending_recheck_ids": ["A", "B"],
                    "sealed_decision_ids": ["stage1-sealed"],
                    "inject_messages_count": 0,
                },
                "after_realtime_inject": {
                    "epoch": 3,
                    "active_writer": "executor-claude",
                    "harness": "claude",
                    "paused": False,
                    "remaining_budget": 8,
                    "event_cursor": 10,
                    "active_evidence_ids": ["ev:inst_1:v1"],
                    "pending_recheck_ids": ["A", "B"],
                    "sealed_decision_ids": ["stage1-sealed"],
                    "inject_messages_count": 1,
                },
                "after_review": {
                    "epoch": 3,
                    "active_writer": "executor-claude",
                    "harness": "claude",
                    "paused": False,
                    "remaining_budget": 8,
                    "event_cursor": 10,
                    "active_evidence_ids": ["ev:inst_1:v1"],
                    "pending_recheck_ids": ["A", "B"],
                    "sealed_decision_ids": ["stage1-sealed"],
                    "inject_messages_count": 1,
                },
                "after_takeover": {
                    "epoch": 4,
                    "active_writer": "executor-codex",
                    "harness": "codex",
                    "paused": False,
                    "remaining_budget": 8,
                    "event_cursor": 12,
                    "active_evidence_ids": ["ev:inst_1:v1"],
                    "pending_recheck_ids": ["A", "B"],
                    "sealed_decision_ids": ["stage1-sealed"],
                    "inject_messages_count": 1,
                },
                "resumed_codex": {
                    "epoch": 6,
                    "active_writer": "executor-codex",
                    "harness": "codex",
                    "paused": False,
                    "remaining_budget": 8,
                    "event_cursor": 15,
                    "active_evidence_ids": ["ev:inst_1:v1"],
                    "pending_recheck_ids": ["A", "B"],
                    "sealed_decision_ids": ["stage1-sealed"],
                    "inject_messages_count": 1,
                },
                "fork_pi": {
                    "epoch": 1,
                    "active_writer": "executor-pi",
                    "harness": "pi",
                    "paused": False,
                    "remaining_budget": 8,
                    "event_cursor": 2,
                    "active_evidence_ids": ["ev:inst_1:v1"],
                    "pending_recheck_ids": ["A", "B"],
                    "sealed_decision_ids": ["stage1-sealed"],
                    "inject_messages_count": 0,
                },
            },
            "stale_rejections": [
                {"error_code": "RECHECK_E_EPOCH_STALE", "stage": stage}
                for stage in (
                    "pause_stale_write",
                    "pause_stale_dispatch",
                    "takeover_stale_write",
                    "takeover_stale_dispatch",
                    "post_resume_stale_write",
                )
            ],
            "stale_write_success_count": 0,
        },
    }
    demo_json = demo_dir / "sanitized_example.json"
    demo_json.write_text(json.dumps(example, indent=2), encoding="utf-8")

    # P4.1
    p41 = root / "P4.1" / "02"
    p41.mkdir(parents=True, exist_ok=True)
    (p41 / "results.json").write_text(
        json.dumps(
            {
                "dagmem_manifest": {"version_output": "dagmem 0.1.0", "binary_sha256": "d" * 64},
                "contract": {"passed": True, "check_count": 17},
                "ablation": {
                    "scenario_count": 60,
                    "seed": 42,
                    "arms": {
                        "dagmem": {
                            "missed_recheck_rate": 0.2222222222222222,
                            "recheck_recall": 0.7777777777777778,
                            "recheck_precision": 0.9333333333333333,
                            "mischange_rate": 0.06666666666666667,
                            "injected_context_tokens_mean": 280.6666666666667,
                            "true_positives": 140,
                            "false_positives": 10,
                            "false_negatives": 40,
                            "truth_total": 180,
                            "proposed_total": 150,
                            "scenario_count": 60,
                        },
                        "flat-log": {
                            "missed_recheck_rate": 0.6111111111111112,
                            "recheck_recall": 0.3888888888888889,
                            "recheck_precision": 0.875,
                            "mischange_rate": 0.125,
                            "injected_context_tokens_mean": 279.8333333333333,
                            "true_positives": 70,
                            "false_positives": 10,
                            "false_negatives": 110,
                            "truth_total": 180,
                            "proposed_total": 80,
                            "scenario_count": 60,
                        },
                        "no-memory": {
                            "missed_recheck_rate": 1.0,
                            "recheck_recall": 0.0,
                            "recheck_precision": 0.0,
                            "mischange_rate": 0.0,
                            "injected_context_tokens_mean": 0.0,
                            "true_positives": 0,
                            "false_positives": 0,
                            "false_negatives": 180,
                            "truth_total": 180,
                            "proposed_total": 0,
                            "scenario_count": 60,
                        },
                    },
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # P5.2
    p52 = root / "P5.2" / "02"
    p52.mkdir(parents=True, exist_ok=True)
    arms = ["claude__dagmem", "claude__flat_log", "claude__no_memory", "codex__dagmem", "pi__dagmem"]
    arm_harness_memory = {
        "claude__dagmem": ("claude", "dagmem"),
        "claude__flat_log": ("claude", "flat-log"),
        "claude__no_memory": ("claude", "no-memory"),
        "codex__dagmem": ("codex", "dagmem"),
        "pi__dagmem": ("pi", "dagmem"),
    }
    scenarios = [
        {"scenario_id": "materials_base_0001", "domain": "materials", "challenge": "abc_revision_flip"},
        {"scenario_id": "software_base_0002", "domain": "software", "challenge": "software_patch"},
    ]
    seeds = [101, 202, 303]
    arm_metrics_summary: dict[str, Any] = {}
    arm_csv_rows: list[str] = []
    episode_lines: list[str] = []
    for arm in arms:
        harness, memory = arm_harness_memory[arm]
        metrics: dict[str, Any] = {}
        for metric in (
            "episode_reward",
            "stage2_strict_accuracy",
            "unnecessary_change_rate",
            "false_accept_rate",
            "recheck_precision",
            "recheck_recall",
            "mean_cost_usd",
            "mean_latency_s",
        ):
            value = 1.0 if arm == "claude__dagmem" else (0.5 if metric == "episode_reward" else 0.0)
            if metric == "mean_cost_usd":
                value = 0.17
            if metric == "mean_latency_s":
                value = 9.6
            metrics[metric] = {
                "value": value,
                "display": str(value),
                "ci_low": value,
                "ci_high": value,
                "is_na": False,
                "numerator": value,
                "denominator": 1,
                "kind": "ratio",
            }
            arm_csv_rows.append(
                f"{arm},{harness},{memory},deepseek-flash,same_model_harness_comparison,6,2,3,{metric},{value},{value},false,{value},{value},2000,{value},0,{value},{value},{value},1,\"{metric} formula\""
            )
        arm_metrics_summary[arm] = {
            "comparison_scope": "same_model_harness_comparison",
            "episode_count": 6,
            "scenario_count": 2,
            "seed_count": 3,
            "harness": harness,
            "memory": memory,
            "model_id": "deepseek-flash",
            "metrics": metrics,
        }
        for scn in scenarios:
            for seed in seeds:
                perfect = arm == "claude__dagmem"
                s1 = "1/1" if perfect else "1/2"
                s2 = "1/1" if perfect else "0/2"
                outcome = {
                    "domain": scn["domain"],
                    "scenario_id": scn["scenario_id"],
                    "status": "ok",
                    "excluded_from_model_error": False,
                    "stage1_score_exact": s1,
                    "stage2_score_exact": s2,
                    "perfect": perfect,
                    "tool_calls": 1,
                    "budget_spent": 1,
                    "false_accept_cap_applied": False,
                    "stage1_claims": [
                        {
                            "claim_id": "A",
                            "submitted_verdict": "accept",
                            "gold_verdict": "accept",
                            "verdict_correct": True,
                            "evidence_correct": True,
                            "evidence_obtained": True,
                            "false_accept": False,
                            "reasons": [],
                            "score": 1,
                        }
                    ],
                    "stage2_claims": [
                        {
                            "claim_id": "A",
                            "submitted_verdict": "defer" if not perfect else "accept",
                            "gold_verdict": "accept" if perfect else "defer",
                            "verdict_correct": perfect,
                            "evidence_correct": perfect,
                            "evidence_obtained": True,
                            "false_accept": False,
                            "reasons": [] if perfect else ["verdict_mismatch"],
                            "score": 1 if perfect else 0,
                        }
                    ],
                }
                episode_lines.append(
                    json.dumps(
                        {
                            "arm": arm,
                            "harness": harness,
                            "memory_arm": memory,
                            "model_id": "deepseek-flash",
                            "scenario_id": scn["scenario_id"],
                            "original_scenario_id": scn["scenario_id"],
                            "domain": scn["domain"],
                            "challenge": scn["challenge"],
                            "seed": seed,
                            "episode_id": f"{arm}__{scn['scenario_id']}__s{seed}",
                            "latency_s": 9.6,
                            "tokens": {"total_tokens": 1000},
                            "cost": {"cost_usd": 0.17},
                            "outcome": outcome,
                        }
                    )
                )
    (p52 / "episodes.jsonl").write_text("\n".join(episode_lines) + "\n", encoding="utf-8")
    aux_lines = []
    for aux_type in ("cross_harness_takeover", "operator_inject", "partial_external_session"):
        aux_lines.append(
            json.dumps(
                {
                    "auxiliary_id": f"aux__{aux_type}__materials_base_0000",
                    "auxiliary_type": aux_type,
                    "domain": "materials",
                    "scenario_id": "materials_base_0000",
                    "harness": "claude",
                    "latency_s": 5.0,
                    "cost": {"cost_usd": 0.06},
                    "intervention": {
                        "type": aux_type,
                        "degraded_mode": True,
                        "epoch_before": 1,
                        "epoch_after": 2,
                        "budget_preserved": True,
                        "operator_reviewed_field_present": True,
                        "observation_scope": "partial",
                        "full_observation": False,
                    },
                    "outcome": {
                        "status": "ok",
                        "perfect": True,
                        "stage1_score_exact": "1/1",
                        "stage2_score_exact": "1/1",
                        "tool_calls": 1,
                        "budget_spent": 1,
                        "domain": "materials",
                        "scenario_id": "materials_base_0000",
                    },
                }
            )
        )
    (p52 / "auxiliary_episodes.jsonl").write_text("\n".join(aux_lines) + "\n", encoding="utf-8")
    paired_summary = [
        {
            "comparison_id": "dagmem_minus_no_memory",
            "factor": "memory",
            "comparison_scope": "same_model_harness_comparison",
            "arm_a": "claude__dagmem",
            "arm_b": "claude__no_memory",
            "model_a": "deepseek-flash",
            "model_b": "deepseek-flash",
            "metric": "episode_reward",
            "arm_a_value": 1.0,
            "arm_b_value": 0.8589285714285714,
            "diff": 0.14107142857142863,
            "ci_low": 0.08333333333333337,
            "ci_high": 0.19107142857142856,
            "is_na": False,
        },
        {
            "comparison_id": "dagmem_minus_flat_log",
            "factor": "memory",
            "comparison_scope": "same_model_harness_comparison",
            "arm_a": "claude__dagmem",
            "arm_b": "claude__flat_log",
            "model_a": "deepseek-flash",
            "model_b": "deepseek-flash",
            "metric": "episode_reward",
            "arm_a_value": 1.0,
            "arm_b_value": 0.9756944444444444,
            "diff": 0.02430555555555558,
            "ci_low": 0.0,
            "ci_high": 0.055642361111110664,
            "is_na": False,
        },
    ]
    (p52 / "results.json").write_text(
        json.dumps(
            {
                "schema_version": "recheck.p52.results.v1",
                "model": {"model_id": "deepseek-flash", "model_spec": {"temperature": 0.0}},
                "seeds": seeds,
                "eval_split": "dev",
                "key_mode": "public_test",
                "scenarios": scenarios,
                "arms": [
                    {"arm": arm, "harness": arm_harness_memory[arm][0], "memory": arm_harness_memory[arm][1], "model_id": "deepseek-flash"}
                    for arm in arms
                ],
                "arm_metrics_summary": arm_metrics_summary,
                "paired_comparisons_summary": paired_summary,
                "budget_and_cost": {
                    "actual": {"total_cost_usd": 21.491483},
                    "guard_status": {"hard_stop_budget_usd": 45.0},
                },
                "blind_isolation": {
                    "selected_group_overlap_with_blind": 0,
                    "selected_scenario_overlap_with_blind": 0,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (p52 / "arm_metrics.csv").write_text(
        "arm,harness,memory,model_id,comparison_scope,episode_count,scenario_count,seed_count,metric,value,display,is_na,ci_low,ci_high,valid_replicates,seed_mean,seed_std,seed_min,seed_max,numerator,denominator,formula\n"
        + "\n".join(arm_csv_rows)
        + "\n",
        encoding="utf-8",
    )
    paired_csv_lines = [
        "comparison_id,factor,comparison_scope,arm_a,arm_b,model_a,model_b,metric,arm_a_value,arm_b_value,diff,ci_low,ci_high,valid_replicates,is_na,formula"
    ]
    for item in paired_summary:
        paired_csv_lines.append(
            ",".join(
                str(item[k])
                for k in (
                    "comparison_id",
                    "factor",
                    "comparison_scope",
                    "arm_a",
                    "arm_b",
                    "model_a",
                    "model_b",
                    "metric",
                    "arm_a_value",
                    "arm_b_value",
                    "diff",
                    "ci_low",
                    "ci_high",
                )
            )
            + ",2000,false,paired bootstrap"
        )
    (p52 / "paired_comparisons.csv").write_text("\n".join(paired_csv_lines) + "\n", encoding="utf-8")

    # P6.2
    p62 = root / "P6.2" / "01"
    p62.mkdir(parents=True, exist_ok=True)
    base_scenarios = [
        ("materials_base_xss" + xss, "materials", 0.0),
        ("software_base_0002", "software", 0.0),
    ]
    step1_rewards = {
        "materials_base_xss" + xss: 0.0,
        "software_base_0002": 0.5,
    }

    def p62_record(scenario_id: str, domain: str, reward: float) -> dict[str, Any]:
        perfect = False
        return {
            "scenario_id": scenario_id,
            "domain": domain,
            "final_reward": reward,
            "outcome": {
                "domain": domain,
                "scenario_id": scenario_id,
                "status": "ok",
                "excluded_from_model_error": False,
                "perfect": perfect,
                "stage1_score_exact": "1/2" if reward > 0 else "0/1",
                "stage2_score_exact": "0/2",
                "tool_calls": 1,
                "budget_spent": 1,
                "false_accept_cap_applied": reward == 0.0,
                "stage1_claims": [
                    {
                        "claim_id": "A",
                        "submitted_verdict": "accept",
                        "gold_verdict": "accept",
                        "verdict_correct": True,
                        "evidence_correct": True,
                        "evidence_obtained": True,
                        "false_accept": False,
                        "reasons": [],
                        "score": 1,
                    },
                    {
                        "claim_id": "B",
                        "submitted_verdict": "defer",
                        "gold_verdict": "reject",
                        "verdict_correct": False,
                        "evidence_correct": False,
                        "evidence_obtained": True,
                        "false_accept": False,
                        "reasons": ["verdict_mismatch"],
                        "score": 0,
                    },
                ],
                "stage2_claims": [
                    {
                        "claim_id": "A",
                        "submitted_verdict": "defer",
                        "gold_verdict": "accept",
                        "verdict_correct": False,
                        "evidence_correct": False,
                        "evidence_obtained": False,
                        "false_accept": False,
                        "reasons": ["missing_evidence_receipt"],
                        "score": 0,
                    }
                ],
            },
        }

    (p62 / "eval_base_episodes.jsonl").write_text(
        "\n".join(json.dumps(p62_record(sid, dom, r)) for sid, dom, r in base_scenarios) + "\n",
        encoding="utf-8",
    )
    (p62 / "eval_step1_episodes.jsonl").write_text(
        "\n".join(
            json.dumps(p62_record(sid, dom, step1_rewards[sid])) for sid, dom, _ in base_scenarios
        )
        + "\n",
        encoding="utf-8",
    )
    proofs = {
        "logprob_position_alignment": {
            "max_abs_diff": 5.6862831115722656e-05,
            "passed": True,
            "tolerance": 0.001,
        },
        "masked_token_exclusion": {
            "passed": True,
            "structural": {"masked_token_count": 17158, "masked_role_leak_count": 0},
        },
    }
    train_block = {
        "status": "ok",
        "backend": "torch-hf",
        "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "max_steps": 1,
        "allocated_gpu_count": 4,
        "distributed_world_size": 4,
        "admitted_groups_scanned": 4,
        "zero_variance_group_count": 3,
        "grad_global_norm": 0.4254595641089658,
        "grad_all_finite": True,
        "grad_nonzero_param_count": 338,
        "grad_total_param_count": 338,
        "parameter_digests": {
            "pre_update": "sha256:84991773" + "0" * 56,
            "post_update": "sha256:4aaf978f" + "0" * 56,
            "reloaded": "sha256:4aaf978f" + "0" * 56,
            "reload_matches_post_update": True,
            "param_count_post": 1543714304,
        },
        "proofs": proofs,
    }
    blind_metrics = {}
    for scope, count, base_mean, step_mean in (
        ("overall", 2, 0.0, 0.25),
        ("materials", 1, 0.0, 0.0),
        ("software", 1, 0.0, 0.5),
    ):
        blind_metrics[scope] = {
            "episode_count": count,
            "base": {
                "mean_reward": base_mean,
                "strict_pass_rate": 0.1234 if scope == "overall" else base_mean,
                "false_accept_rate": 0.5,
                "unnecessary_change_rate": 0.25,
                "decidable_coverage": 0.5,
                "recheck_precision": 0.5,
                "recheck_recall": 0.5,
                "avg_tool_calls": 1.0,
            },
            "step1": {
                "mean_reward": step_mean,
                "strict_pass_rate": 0.5678 if scope == "overall" else step_mean,
                "false_accept_rate": 0.25,
                "unnecessary_change_rate": 0.75,
                "decidable_coverage": 0.75,
                "recheck_precision": 0.5,
                "recheck_recall": 0.5,
                "avg_tool_calls": 1.0,
            },
        }
    blind_comparison = {
        "schema_version": "recheck.p62.blind_comparison.v1",
        "single_step_claim_scope": "pipeline_operability_only_not_training_gain",
        "scientific_honesty_notes": ["single step proves operability only " + xss],
        "blind_slice": {"scenario_count": 2, "domain_counts": {"materials": 1, "software": 1}},
        "metrics": blind_metrics,
        "episode_changes": {
            "by_domain": {
                "materials": {"improved_episodes": 0, "regressed_episodes": 0, "unchanged_episodes": 1},
                "software": {"improved_episodes": 1, "regressed_episodes": 0, "unchanged_episodes": 0},
            }
        },
    }
    (p62 / "blind_comparison.json").write_text(json.dumps(blind_comparison, indent=2), encoding="utf-8")
    (p62 / "train_step_report.json").write_text(json.dumps(train_block, indent=2), encoding="utf-8")
    (p62 / "results.json").write_text(
        json.dumps(
            {
                "train_step": train_block,
                "blind_comparison": blind_comparison,
                "offline_regrade_check": {
                    "total_episodes_regraded": 716,
                    "passed": True,
                    "datasets": {
                        "eval_base": {"episode_count": 350, "exact_outcome_match_count": 350},
                        "eval_step1": {"episode_count": 350, "exact_outcome_match_count": 350},
                        "train": {"episode_count": 16, "exact_outcome_match_count": 16},
                    },
                },
                "environment": {
                    "gpu_env_meta": {
                        "allocated_gpus_for_p62": 4,
                        "host_total_gpus": 8,
                        "host_alias": "gpu-baremetal-8x3090",
                        "gpu_model_and_driver": "NVIDIA GeForce RTX 3090",
                    }
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"root": root, "demo": demo_json, "p41": p41, "p52": p52, "p62": p62}


def test_viz_full_evidence_four_views_and_xss_safety(tmp_path: Path) -> None:
    from recheck.delivery.viz import generate_viz

    fixture = _write_viz_fixture(tmp_path / "evidence")
    xss = "</script><img onerror=alert(1)>"
    out = tmp_path / "viz-full.html"
    summary = generate_viz(out, evidence_dir=fixture["root"], lang="zh")
    assert summary["ok"] is True
    assert summary["views_available"] == ["A", "B", "C", "D"]
    assert summary["leak_count"] == 0
    assert summary["default_lang"] == "zh"

    html = out.read_text(encoding="utf-8")
    assert "http://" not in html and "https://" not in html
    assert "innerHTML" not in html
    assert html.count("</script>") == 2
    assert "</script><img" not in html
    assert "<img onerror" not in html
    assert "<script>alert" not in html
    assert "/home/alice" not in html
    assert 'hidden="until-found"' in html
    assert 'role="tablist"' in html
    assert 'id="technical-appendix"' in html
    assert 'id="header-conclusions"' in html
    assert 'id="header-integration"' in html
    assert 'aria-selected="true" tabindex="0"' in html
    assert '<meta name="color-scheme" content="light dark">' in html
    visible = _visible_static_markup(html)
    for forbidden in ("P0.1", "P6.2", "P7.1", "View A", "View B", "View C", "View D"):
        assert forbidden not in visible
    for banned in ("要么", "极简", "点题", "反转", "高潮", "悬念", "重塑", "拆穿", "颠覆"):
        assert banned not in html, banned

    payload = _extract_viz_payload(html)
    assert payload["views_available"] == ["A", "B", "C", "D"]
    view_a, view_b, view_c, view_d = (payload["views"][key] for key in "ABCD")
    assert view_a is not None and view_b is not None and view_c is not None and view_d is not None
    assert payload["views"]["Q"] is None
    # Sanitization in payload
    assert "[HOME]" in payload["views"]["A"]["description"]
    assert "/home/alice" not in json.dumps(payload)
    token_values = [
        step.get("detail", {}).get("stage2_tool_query", {}).get("receipt", {}).get("token")
        for step in view_a["steps"]
        if isinstance(step.get("detail"), dict)
    ]
    assert all(value != "raw-secret-token-value" for value in token_values)
    assert any(value == "[REDACTED]" for value in token_values)
    # XSS survives as inert data after JSON parsing but never breaks out in raw HTML
    assert xss in payload["views"]["A"]["description"]

    # View A replay
    assert view_a["kpis"]["reward_exact"] == "1/1"
    assert view_a["kpis"]["stale_blocked"] == 5 and view_a["kpis"]["stale_success"] == 0
    assert len(view_a["steps"]) == 15

    # View B
    assert view_b["scope"]["model_id"] == "deepseek-flash"
    assert view_b["scope"]["temperature"] == 0.0
    assert view_b["scope"]["scenario_count"] == 2
    assert view_b["scope"]["seed_count"] == 3
    assert view_b["scope"]["primary_episode_count"] == 30
    assert view_b["scope"]["auxiliary_episode_count"] == 3
    assert view_b["scope"]["total_cost_usd"] == 21.491483
    assert view_b["scope"]["hard_stop_usd"] == 45.0
    assert view_b["scope"]["blind_group_overlap"] == 0
    assert [arm["id"] for arm in view_b["arms"]] == [
        "claude__dagmem",
        "claude__flat_log",
        "claude__no_memory",
        "codex__dagmem",
        "pi__dagmem",
    ]
    assert view_b["arms"][0]["metrics"]["episode_reward"]["value"] == 1.0
    assert len(view_b["paired"]) == 2
    pair_by_id = {item["id"]: item for item in view_b["paired"]}
    assert pair_by_id["dagmem_minus_no_memory"]["lo"] == 0.08333333333333337
    assert pair_by_id["dagmem_minus_flat_log"]["lo"] == 0.0
    assert len(view_b["episodes"]) == 30
    assert len(view_b["scenarios"]) == 2
    assert len(view_b["auxiliary"]) == 3

    # View C
    assert view_c["scope"]["scenario_count"] == 60
    assert view_c["scope"]["ablation_seed"] == 42
    assert view_c["scope"]["dagmem_version"] == "dagmem 0.1.0"
    assert [arm["id"] for arm in view_c["arms"]] == ["dagmem", "flat-log", "no-memory"]
    assert view_c["arms"][0]["metrics"]["missed_recheck_rate"] == 0.2222222222222222

    # View D: true recomputed strict_pass_rate separated from mean_reward
    assert view_d["scope"]["claim_scope"] == "pipeline_operability_only_not_training_gain"
    assert view_d["recompute_available"] is True
    base_overall = view_d["recomputed"]["base"]["overall"]
    step_overall = view_d["recomputed"]["step1"]["overall"]
    assert base_overall["valid_episodes"] == 2 and step_overall["valid_episodes"] == 2
    assert base_overall["perfect_episodes"] == 0 and step_overall["perfect_episodes"] == 0
    assert base_overall["strict_pass_rate"] == 0.0 and step_overall["strict_pass_rate"] == 0.0
    assert view_d["erratum"]["true_strict_base"] == 0.0
    assert view_d["erratum"]["true_strict_step1"] == 0.0
    assert view_d["erratum"]["partial_base"] == 0 and view_d["erratum"]["partial_step1"] == 1
    assert view_d["erratum"]["mean_reward_step1"] == 0.25
    assert view_d["erratum"]["historical_alias_base"] == 0.1234
    assert view_d["erratum"]["historical_alias_step1"] == 0.5678
    assert view_d["chart_metrics"]["overall"]["base"]["strict_pass_rate"] == 0.0
    assert view_d["chart_metrics"]["overall"]["step1"]["strict_pass_rate"] == 0.0
    assert view_d["chart_metrics"]["overall"]["step1"]["mean_reward"] == 0.25
    assert view_d["proofs"]["grad_global_norm"] == 0.4254595641089658
    assert view_d["proofs"]["masked_token_count"] == 17158
    assert view_d["proofs"]["offline_regrade_text"] == "716/716"
    assert view_d["proofs"]["pre_digest"].startswith("sha256:84991773")
    assert view_d["proofs"]["reload_matches_post_update"] is True
    assert len(view_d["episodes"]) == 2
    by_id = {ep["id"]: ep for ep in view_d["episodes"]}
    assert by_id["software_base_0002"]["delta"] == "improved"
    assert by_id["materials_base_xss" + xss]["delta"] == "unchanged"
    assert view_d["delta"]["software"]["improved"] == 1
    assert view_d["delta"]["materials"]["unchanged"] == 1

    _assert_inline_js_valid(html)
    leak = run_leak_scan([out], root=out.parent)
    assert leak["leak_count"] == 0 and leak["passed"] is True

    # Explicit override flags work without --evidence-dir; View B also works
    # from a p52_analysis-style directory with no results.json (CSV fallback).
    p52_csv = tmp_path / "p52_csv_only"
    p52_csv.mkdir()
    for name in ("arm_metrics.csv", "paired_comparisons.csv", "episodes.jsonl", "auxiliary_episodes.jsonl"):
        (p52_csv / name).write_bytes((fixture["p52"] / name).read_bytes())
    out_override = tmp_path / "viz-override.html"
    override_summary = generate_viz(
        out_override,
        demo_json=fixture["demo"],
        p41_dir=fixture["p41"],
        p52_dir=p52_csv,
        p62_dir=fixture["p62"],
        lang="en",
    )
    assert override_summary["ok"] is True
    assert override_summary["views_available"] == ["A", "B", "C", "D"]
    override_payload = _extract_viz_payload(out_override.read_text(encoding="utf-8"))
    assert [arm["id"] for arm in override_payload["views"]["B"]["arms"]] == [
        "claude__dagmem",
        "claude__flat_log",
        "claude__no_memory",
        "codex__dagmem",
        "pi__dagmem",
    ]
    assert len(override_payload["views"]["B"]["episodes"]) == 30
    assert len(override_payload["views"]["B"]["paired"]) == 2
    assert override_payload["views"]["D"]["erratum"]["true_strict_step1"] == 0.0
    assert override_payload["views"]["Q"] is None
    assert run_leak_scan([out_override], root=tmp_path)["leak_count"] == 0


def _write_viz_ablation_fixture(root: Path) -> Path:
    """Create a compact open-model 4-arm ablation fixture with XSS content."""

    xss = "</script><img onerror=alert(1)>"
    ablation = root / "ablation_qwen7b_4arm"
    ablation.mkdir(parents=True, exist_ok=True)

    def metrics(mean_reward: float, budget_violations: int, strict: float, perfect: int, unnecessary: float) -> dict[str, Any]:
        return {
            "avg_tool_calls": 4.0,
            "budget_violations_total": budget_violations,
            "decidable_coverage": 0.95,
            "episode_count": 24,
            "exception_rate": 0.0,
            "false_accept_rate": 0.4,
            "mean_latency_s": 30.0,
            "mean_reward": mean_reward,
            "mean_total_tokens": 5000.0,
            "nonzero_reward_episodes": 20,
            "perfect_episodes": perfect,
            "recheck_precision": 1.0,
            "recheck_recall": 1.0,
            "revision_accuracy": 0.2,
            "stage1_strict_accuracy": 0.5,
            "stage2_strict_accuracy": 0.45,
            "strict_pass_rate": strict,
            "unnecessary_change_rate": unnecessary,
        }

    arm_metrics = {
        "bare": {
            "overall": metrics(0.3037, 33, 0.0, 0, 0.5909),
            "materials": metrics(0.2587, 12, 0.0, 0, 0.5926),
            "software": metrics(0.3508, 21, 0.0, 0, 0.5897),
        },
        "flat_log": {
            "overall": metrics(0.3804, 26, 0.1489, 7, 0.2727),
            "materials": metrics(0.2639, 0, 0.0, 0, 0.1481),
            "software": metrics(0.5020, 26, 0.3043, 7, 0.3590),
        },
        "dagmem": {
            "overall": metrics(0.3679, 35, 0.0851, 4, 0.2121),
            "materials": metrics(0.3333, 0, 0.0, 0, 0.0370),
            "software": metrics(0.4039, 35, 0.1739, 4, 0.3333),
        },
        "full_stack": {
            "overall": metrics(0.4716, 2, 0.1915, 9, 0.2273),
            "materials": metrics(0.3559, 0, 0.0, 0, 0.0),
            "software": metrics(0.5924, 2, 0.3913, 9, 0.3846),
        },
    }
    paired = []
    for cid, a, b, diff, lo, hi in (
        ("full_stack_minus_bare", "full_stack", "bare", 0.1679, 0.0967, 0.2314),
        ("full_stack_minus_flat_log", "full_stack", "flat_log", 0.0912, 0.0214, 0.1527),
        ("full_stack_minus_dagmem", "full_stack", "dagmem", 0.1038, 0.0580, 0.1531),
        ("dagmem_minus_bare", "dagmem", "bare", 0.0641, 0.0125, 0.1128),
        ("dagmem_minus_flat_log", "dagmem", "flat_log", -0.0126, -0.0660, 0.0339),
    ):
        paired.append(
            {
                "comparison_id": cid,
                "arm_a": a,
                "arm_b": b,
                "metric": "mean_reward",
                "diff": diff,
                "ci_low": lo,
                "ci_high": hi,
                "n_clusters": 48,
                "valid_replicates": 2000,
            }
        )
    domain_paired = []
    for domain in ("materials", "software"):
        for item in paired:
            domain_paired.append({**item, "domain": domain, "n_clusters": 24})

    summary = {
        "schema_version": "recheck.openweight_4arm_ablation.v1",
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "subset": "dev_48",
        "scenario_count": 2,
        "total_episodes": 8,
        "gpu_count": 4,
        "inference_api_cost_usd": 0.0,
        "regrade_all_matched": True,
        "public_blind_overlap": 0,
        "formal_blind_overlap": 0,
        "selection_rule": "pre-registered fixture " + xss,
        "binaries": {
            "dagmem_version": "dagmem 0.1.0",
            "dagmem_sha256": "d1" * 32,
            "sure_source": "parse_json_report_v3+check_case_conflicts+plan_fine_grained_reuse",
        },
        "arms": ["bare", "flat_log", "dagmem", "full_stack"],
        "arm_metrics": arm_metrics,
        "paired_contrasts": paired,
        "domain_paired_contrasts": domain_paired,
    }
    (ablation / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    scenario_specs = {
        "software_var_0029": {
            "domain": "software",
            "excluded": False,
            "arms": {
                "bare": (0.6, "1/5", False, 3, 0, 5033, ["check:g0029:f1"], ["check:g0029:f0"]),
                "flat_log": (0.6, "1/5", False, 3, 0, 10071, ["check:g0029:f1"], ["check:g0029:f0"]),
                "dagmem": (0.8, "3/5", False, 3, 20, 15933, ["check:g0029:f0"], ["check:g0029:f0"]),
                "full_stack": (1.0, "1/1", True, 0, 20, 6900, ["check:g0029:f0"], ["check:g0029:f0"]),
            },
        },
        "materials_base_0054": {
            "domain": "materials",
            "excluded": True,
            "arms": {
                "bare": (0.5, "0/1", False, 0, 0, 2582, ["A", "B", "C"], ["A", "B"]),
                "flat_log": (0.5, "0/1", False, 0, 0, 3658, ["A", "B"], ["A", "B"]),
                "dagmem": (0.625, "1/4", False, 0, 16, 4617, ["A", "B"], ["A", "B"]),
                "full_stack": (0.6666666666666666, "1/3", False, 0, 16, 3889, ["A", "B"], ["A", "B"]),
            },
        },
    }
    lines = []
    for sid, spec in scenario_specs.items():
        for arm, (reward, stage2, perfect, bv, cli_calls, tokens, recheck, gold) in spec["arms"].items():
            record = {
                "schema_version": "recheck.training.p62.eval_episode.v1",
                "arm": arm,
                "scenario_id": sid,
                "domain": spec["domain"],
                "final_reward": reward,
                "total_tokens": tokens,
                "dagmem_cli_calls": cli_calls,
                "budget_violations": None,
                "sure_guidance_enabled": arm == "full_stack",
                "stage1_last_reply": "SHOULD_NOT_BE_EMBEDDED_STAGE1_REPLY " + xss,
                "stage2_last_reply": "SHOULD_NOT_BE_EMBEDDED_STAGE2_REPLY " + xss,
                "outcome": {
                    "budget_violations": bv,
                    "stage1_score_exact": "1/1",
                    "stage2_score_exact": stage2,
                    "perfect": perfect,
                    "tool_calls": 5,
                    "false_accept_cap_applied": False,
                    "excluded_from_model_error": spec["excluded"],
                    "model_recheck_set": recheck,
                    "gold_recheck_set": gold,
                    "stage2_claims": [
                        {
                            "claim_id": "A",
                            "submitted_verdict": "accept",
                            "gold_verdict": "accept",
                            "verdict_correct": True,
                            "evidence_correct": True,
                            "false_accept": False,
                            "reasons": [],
                            "score": 1,
                        },
                        {
                            "claim_id": "B",
                            "submitted_verdict": "defer",
                            "gold_verdict": "accept",
                            "verdict_correct": False,
                            "evidence_correct": False,
                            "false_accept": True,
                            "reasons": ["verdict_mismatch"],
                            "score": 0,
                        },
                    ],
                },
            }
            lines.append(json.dumps(record, ensure_ascii=False))
    (ablation / "episodes.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ablation


def test_viz_ablation_dir_auto_discovery_and_xss_safety(tmp_path: Path) -> None:
    from recheck.delivery.viz import generate_viz

    xss = "</script><img onerror=alert(1)>"
    evidence_root = tmp_path / "evidence"
    ablation = _write_viz_ablation_fixture(evidence_root)

    # Explicit --ablation-dir through the CLI (standalone replay + Q).
    out_cli = tmp_path / "viz-q-cli.html"
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        code = cli.main(["viz", "--out", str(out_cli), "--ablation-dir", str(ablation), "--lang", "en"])
    assert code == 0, stdout.getvalue()
    cli_summary = json.loads(stdout.getvalue())
    assert cli_summary["views_available"] == ["A", "Q"]
    assert cli_summary["leak_count"] == 0
    assert cli_summary["default_lang"] == "en"

    # Auto-discovery of <evidence_dir>/ablation_qwen7b_4arm when only
    # --evidence-dir is passed (A comes from the offline demo fallback).
    out_auto = tmp_path / "viz-q-auto.html"
    auto_summary = generate_viz(out_auto, evidence_dir=evidence_root, lang="zh")
    assert auto_summary["ok"] is True
    assert auto_summary["views_available"] == ["A", "Q"]
    assert auto_summary["leak_count"] == 0
    assert auto_summary["default_lang"] == "zh"
    out_auto_repeat = tmp_path / "viz-q-auto-repeat.html"
    repeat_summary = generate_viz(out_auto_repeat, evidence_dir=evidence_root, lang="zh")
    assert repeat_summary["sha256"] == auto_summary["sha256"]
    assert out_auto.read_bytes() == out_auto_repeat.read_bytes()

    for out in (out_cli, out_auto):
        html = out.read_text(encoding="utf-8")
        assert "http://" not in html and "https://" not in html
        assert "innerHTML" not in html
        assert html.count("</script>") == 2
        assert "</script><img" not in html
        assert "<img onerror" not in html
        assert "SHOULD_NOT_BE_EMBEDDED" not in html
        assert "<script>alert" not in html
        assert 'id="technical-appendix"' in html
        assert 'id="header-conclusions"' in html
        assert 'id="header-integration"' in html
        assert 'role="tablist"' in html
        assert 'hidden="until-found"' in html
        assert '<meta name="color-scheme" content="light dark">' in html
        visible = _visible_static_markup(html)
        for forbidden in ("P0.1", "P6.2", "P7.1", "View A", "View B", "View C", "View D"):
            assert forbidden not in visible
        for banned in ("要么", "极简", "点题", "反转", "高潮", "悬念", "重塑", "拆穿", "颠覆"):
            assert banned not in html, banned
        _assert_inline_js_valid(html)
        payload = _extract_viz_payload(html)
        assert payload["views_available"] == ["A", "Q"]
        assert payload["views"]["Q"] is not None
        assert payload["views"]["B"] is None and payload["views"]["C"] is None and payload["views"]["D"] is None
        q = payload["views"]["Q"]
        assert q["model_id"] == "Qwen/Qwen2.5-7B-Instruct"
        assert q["subset"] == "dev_48"
        assert q["scenario_count"] == 2
        assert q["total_episodes"] == 8
        assert q["gpu_count"] == 4
        assert q["inference_api_cost_usd"] == 0.0
        assert q["regrade_all_matched"] is True
        assert q["public_blind_overlap"] == 0 and q["formal_blind_overlap"] == 0
        assert xss in q["selection_rule"]
        assert q["binaries"]["dagmem_version"] == "dagmem 0.1.0"
        assert q["arms"] == ["bare", "flat_log", "dagmem", "full_stack"]
        for arm in q["arms"]:
            for slice_name in ("overall", "materials", "software"):
                metrics = q["arm_metrics"][arm][slice_name]
                assert "mean_reward" in metrics
                assert "budget_violations_total" in metrics
                assert "recheck_precision" in metrics and "recheck_recall" in metrics
        assert q["paired_contrasts"][0]["comparison_id"] == "full_stack_minus_bare"
        for key in ("comparison_id", "arm_a", "arm_b", "metric", "diff", "ci_low", "ci_high", "n_clusters"):
            assert key in q["paired_contrasts"][0]
            assert key in q["domain_paired_contrasts"][0]
        assert q["domain_paired_contrasts"][0]["domain"] == "materials"
        assert [ep["id"] for ep in q["episodes"]] == ["materials_base_0054", "software_var_0029"]
        by_id = {ep["id"]: ep for ep in q["episodes"]}
        soft = by_id["software_var_0029"]
        assert soft["domain"] == "software"
        assert soft["stage1_score_exact"] == "1/1"
        assert soft["excluded"] is False
        assert soft["arms"]["bare"]["budget_violations"] == 3
        assert soft["arms"]["dagmem"]["reward"] == 0.8
        assert soft["arms"]["full_stack"]["reward"] == 1.0
        assert soft["arms"]["full_stack"]["perfect"] is True
        assert soft["arms"]["full_stack"]["budget_violations"] == 0
        for arm in q["arms"]:
            rec = soft["arms"][arm]
            for key in (
                "reward",
                "stage2_score_exact",
                "perfect",
                "tool_calls",
                "budget_violations",
                "false_accept_cap",
                "dagmem_cli_calls",
                "total_tokens",
                "recheck_set",
                "gold_recheck_set",
                "stage2_claims_summary",
            ):
                assert key in rec, (arm, key)
            assert isinstance(rec["stage2_claims_summary"], list)
            assert any("|" in item for item in rec["stage2_claims_summary"])
        mat = by_id["materials_base_0054"]
        assert mat["excluded"] is True
        assert mat["arms"]["full_stack"]["false_accept_cap"] is False
        assert "stage1_last_reply" not in json.dumps(payload)
        assert "stage2_last_reply" not in json.dumps(payload)
        assert "SHOULD_NOT_BE_EMBEDDED" not in json.dumps(payload)
        leak = run_leak_scan([out], root=tmp_path)
        assert leak["leak_count"] == 0 and leak["passed"] is True
