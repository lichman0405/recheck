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
    assert "Quickstart: Clean-Directory Offline Reproduction" in readme
    normalized_readme = " ".join(readme.split())
    for required in (
        'uv sync --frozen --offline --python 3.12',
        'uv sync --frozen --python 3.12',
        'uv run --offline recheck doctor --json',
        'uv run --offline pytest -m "not verifiers and not dagmem and not sure" -ra',
        'uv run --offline python -m recheck.delivery.repro_demo --out-dir',
        'uv run --offline recheck demo --out-dir',
        'git clone --no-local',
        'pipeline_operability_only_not_training_gain',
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
        'limitations_and_known_issues.md',
        'Release and publication decisions belong to the user',
    ):
        assert required in normalized_readme, f"README missing: {required}"
    assert "/home/" not in readme and "/Users/" not in readme
    leak = run_leak_scan([REPO_ROOT / "README.md", REPO_ROOT / "docs/DELIVERY_V1.md"])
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

    markdown_files = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "README.zh-CN.md",
        *sorted((REPO_ROOT / "docs").glob("*.md")),
        REPO_ROOT / "examples/README.md",
    ]
    link_pattern = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
    checked_links = 0
    for doc in markdown_files:
        text = doc.read_text(encoding="utf-8")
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

    # All 14 normative specs are indexed from both architecture documents.
    arch_en = (REPO_ROOT / "docs/ARCHITECTURE.md").read_text(encoding="utf-8")
    arch_zh = (REPO_ROOT / "docs/ARCHITECTURE.zh-CN.md").read_text(encoding="utf-8")
    for spec in sorted((REPO_ROOT / "docs").glob("*_V1.md")):
        assert spec.name in arch_en, spec.name
        assert spec.name in arch_zh, spec.name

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
    ):
        assert token in cli_en, token
        assert token in cli_zh, token


def test_all_docs_and_examples_pass_leak_scan() -> None:
    files = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "README.zh-CN.md",
        *sorted((REPO_ROOT / "docs").glob("*.md")),
        *sorted((REPO_ROOT / "examples").glob("*.md")),
        *sorted((REPO_ROOT / "examples").glob("*.py")),
    ]
    assert len(files) >= 8
    leak = run_leak_scan(files, root=REPO_ROOT)
    assert leak["leak_count"] == 0, leak["hits"]
    assert leak["passed"] is True
