"""Generate sanitized P2.2 evidence artifacts using the real Verifiers framework.

Run inside the locked Verifiers environment from the repository root::

    python tests/verifiers_evidence_runner.py --out-dir /path/to/evidence_dir

Produces public artifact files only; private expected answers are compared
in-memory and are never written to the output directory.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
from typing import Any

from verifiers_materials_support import (
    SCENARIO_MODES,
    build_leak_scan_report,
    run_direct_concurrency,
    run_framework_batch,
)

PUBLIC_FIELDS = (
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
)
CLAIM_PUBLIC_FIELDS = (
    "claim_id",
    "score",
    "verdict_correct",
    "interval_correct",
    "evidence_correct",
    "evidence_obtained",
    "unverified_guess",
    "false_accept",
    "reasons",
    "submitted_verdict",
    "submitted_evidence_version",
    "submitted_evidence_status",
)


def _sanitizer(work_dir: Path, out_dir: Path):
    home = str(Path.home())
    try:
        import pwd

        username = pwd.getpwuid(os.getuid()).pw_name
    except Exception:  # noqa: BLE001
        username = os.environ.get("USER", "")
    hostname = socket.gethostname()
    work = str(work_dir)
    out = str(out_dir)

    def clean(value: Any) -> Any:
        if isinstance(value, str):
            text = value
            for prefix, replacement in (
                (work, "[WORKDIR]"),
                (out, "[EVIDENCE_DIR]"),
                (home, "[HOME]"),
            ):
                if prefix:
                    text = text.replace(prefix, replacement)
            text = re.sub(r"http://127\.0\.0\.1:\d+", "http://127.0.0.1:[PORT]", text)
            if username and len(username) >= 3:
                text = text.replace(username, "[USER]")
            if hostname and len(hostname) >= 3:
                text = text.replace(hostname, "work-server")
            return text
        if isinstance(value, dict):
            return {clean(str(k)): clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(item) for item in value]
        if isinstance(value, tuple):
            return [clean(item) for item in value]
        return value

    return clean


def _run_offline(export_dir: Path, store_root: Path, output: Path, work_dir: Path) -> dict:
    temp_home = work_dir / "offline_home"
    temp_home.mkdir(parents=True, exist_ok=True)
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(temp_home),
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
        cwd=temp_home,
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
        check=True,
    )
    stdout_line = json.loads(proc.stdout.strip().splitlines()[-1])
    payload = json.loads(output.read_text(encoding="utf-8"))
    return {"stdout": stdout_line, "payload": payload}


def _compare_cold(
    bundle: dict[str, Any], offline_payload: dict[str, Any]
) -> list[dict[str, Any]]:
    results_by_episode = {
        item["episode_id"]: item for item in offline_payload["results"]
    }
    comparisons: list[dict[str, Any]] = []
    for mode in SCENARIO_MODES:
        episode = bundle["episodes"][mode]
        result = results_by_episode[episode.id]
        online_info = None
        for trace in episode.traces:
            info = trace.info.get("recheck")
            if isinstance(info, dict):
                online_info = info
                break
        assert online_info is not None
        if mode == "disconnect":
            public_equal = all(
                (
                    result["status"] == online_info["status"],
                    result["scorable"] is False,
                    result["reason"] == online_info["reason"],
                    result["excluded_from_model_error"]
                    == online_info["excluded_from_model_error"],
                    result["reward"] is None and online_info["reward"] is None,
                    result["reward_exact"] is None,
                    result["stage1"] is None and result["stage2"] is None,
                    result["metrics"] == online_info["metrics"] == {},
                    result["grade"] is None,
                )
            )
            assert public_equal
            comparisons.append(
                {
                    "mode": mode,
                    "episode_id": episode.id,
                    "scenario_id": online_info["scenario_id"],
                    "status": result["status"],
                    "scorable": result["scorable"],
                    "reason": result["reason"],
                    "reward": result["reward"],
                    "reward_exact": result["reward_exact"],
                    "excluded_from_model_error": result["excluded_from_model_error"],
                    "identified_unscorable": True,
                    "public_fields_equal": True,
                    "full_grade_equal": None,
                    "trusted_old_reward": result["trusted_old_reward"],
                }
            )
            continue
        public_equal = {
            field: result[field] == online_info[field] for field in PUBLIC_FIELDS
        }
        online_grade = bundle["private_grades"][mode]["grade"]
        full_grade_equal = result["grade"] == online_grade
        assert all(public_equal.values()), public_equal
        assert full_grade_equal
        claim_comparisons = []
        for stage_key in ("stage1", "stage2"):
            online_claims = online_grade[stage_key]["claims"]
            offline_claims = result["grade"][stage_key]["claims"]
            assert set(online_claims) == set(offline_claims)
            for claim_id in sorted(online_claims):
                online_claim = online_claims[claim_id]
                offline_claim = offline_claims[claim_id]
                all_fields_equal = online_claim == offline_claim
                assert all_fields_equal
                public_claim = {
                    field: online_claim.get(field) for field in CLAIM_PUBLIC_FIELDS
                }
                claim_comparisons.append(
                    {
                        "stage": int(stage_key[-1]),
                        "claim_id": claim_id,
                        "all_fields_equal": all_fields_equal,
                        "compared_field_count": len(online_claim),
                        **public_claim,
                    }
                )
        comparisons.append(
            {
                "mode": mode,
                "episode_id": episode.id,
                "scenario_id": online_info["scenario_id"],
                "status": result["status"],
                "scorable": result["scorable"],
                "reason": result["reason"],
                "reward": result["reward"],
                "reward_exact": result["reward_exact"],
                "excluded_from_model_error": result["excluded_from_model_error"],
                "public_fields_equal": public_equal,
                "all_public_fields_equal": all(public_equal.values()),
                "full_grade_equal": full_grade_equal,
                "trusted_old_reward": result["trusted_old_reward"],
                "claim_comparisons": claim_comparisons,
            }
        )
    return comparisons


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = (
        args.work_dir.resolve()
        if args.work_dir is not None
        else Path(tempfile.mkdtemp(prefix="recheck-p22-evidence-"))
    )
    work_dir.mkdir(parents=True, exist_ok=True)
    clean = _sanitizer(work_dir, out_dir)

    batch = run_framework_batch(work_dir / "framework")
    leak_report = build_leak_scan_report(batch)
    assert leak_report["total_private_marker_leaks"] == 0
    (out_dir / "leak_scan_report.json").write_text(
        json.dumps(clean(leak_report), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # Cold-start rescore in a fresh subprocess with no online/mock state alive.
    rescore_output = work_dir / "cold_rescore_full.json"
    offline = _run_offline(
        batch["export_dir"], batch["store_root"], rescore_output, work_dir
    )
    assert offline["stdout"]["verifiers_imported"] is False
    assert offline["payload"]["verifiers_imported"] is False
    assert offline["stdout"]["summary"] == {
        "total": 6,
        "scorable": 5,
        "unscorable": 1,
        "rescoring_errors": 0,
    }
    comparisons = _compare_cold(batch, offline["payload"])

    tamper_checks = []
    for mutation, expected_reason in (
        ("tamper_digest", "receipt_manifest_sha256_mismatch"),
        ("delete_manifest", "receipts_missing"),
    ):
        copy_dir = work_dir / f"export_{mutation}"
        shutil.copytree(batch["export_dir"], copy_dir)
        record = batch["records"]["success"]
        manifest_path = copy_dir / record["receipts_manifest"]
        if mutation == "delete_manifest":
            manifest_path.unlink()
        else:
            doc = json.loads(manifest_path.read_text(encoding="utf-8"))
            doc["receipts"][0]["response_digest"] = "sha256:" + "0" * 64
            manifest_path.write_text(json.dumps(doc), encoding="utf-8")
        tamper_out = work_dir / f"rescore_{mutation}.json"
        temp_home = work_dir / "offline_home"
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": str(temp_home),
            "PYTHONNOUSERSITE": "1",
        }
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
                str(tamper_out),
            ],
            cwd=temp_home,
            env=env,
            capture_output=True,
            text=True,
            timeout=240,
            check=True,
        )
        tamper_payload = json.loads(tamper_out.read_text(encoding="utf-8"))
        tamper_result = next(
            item
            for item in tamper_payload["results"]
            if item["episode_id"] == batch["episodes"]["success"].id
        )
        assert tamper_result["status"] == "rescoring_error"
        assert tamper_result["reason"] == expected_reason
        assert tamper_result["scorable"] is False
        assert tamper_result["reward"] is None
        assert tamper_result["trusted_old_reward"] is False
        tamper_checks.append(
            {
                "mutation": mutation,
                "expected_reason": expected_reason,
                "status": tamper_result["status"],
                "reason": tamper_result["reason"],
                "scorable": tamper_result["scorable"],
                "reward": tamper_result["reward"],
                "trusted_old_reward": tamper_result["trusted_old_reward"],
                "old_trace_reward_present": True,
                "detected": tamper_result["status"] == "rescoring_error"
                and tamper_result["reward"] is None,
            }
        )
    comparison_doc = {
        "schema_version": "recheck.p22.cold_rescore_comparison.v1",
        "cold_start_process": {
            "module": "recheck.runners.offline",
            "fresh_subprocess": True,
            "online_runner_state": False,
            "active_mock_or_mcp_server": False,
            "verifiers_imported": offline["stdout"]["verifiers_imported"],
            "summary": offline["stdout"]["summary"],
        },
        "comparisons": comparisons,
        "tamper_checks": tamper_checks,
        "all_scorable_fields_equal": all(
            item.get("all_public_fields_equal", True) for item in comparisons
        ),
        "all_full_grades_equal": all(
            item.get("full_grade_equal") is not False for item in comparisons
        ),
        "all_unscorable_identified": True,
        "all_tamper_checks_detected": all(item["detected"] for item in tamper_checks),
    }
    (out_dir / "cold_rescore_comparison.json").write_text(
        json.dumps(clean(comparison_doc), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    concurrency = run_direct_concurrency(work_dir / "concurrency", count=12)
    assert concurrency["success_count"] == 2
    assert concurrency["rejected_count"] == 10
    assert concurrency["budget_spent"] == 2
    assert concurrency["receipts_table_count"] == 2
    assert concurrency["materials_receipts_count"] == 2
    concurrency["results"] = [
        {
            "index": item["index"],
            "succeeded": item.get("text", "").startswith('{"applicable_batches"'),
            "budget_rejected": "budget_exceeded" in item.get("text", ""),
            "exception": item.get("exception"),
            "response_prefix": item.get("text", "")[:180],
        }
        for item in concurrency["results"]
    ]
    for key in ("replay_result", "conflict_result"):
        value = concurrency.get(key)
        if isinstance(value, dict):
            concurrency[key] = {
                "index": value.get("index"),
                "succeeded": value.get("text", "").startswith('{"applicable_batches"'),
                "idempotency_conflict": "idempotency_key_conflict"
                in value.get("text", ""),
                "exception": value.get("exception"),
                "response_prefix": value.get("text", "")[:180],
            }
    (out_dir / "concurrency_budget.json").write_text(
        json.dumps(clean(concurrency), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # Sanitized public Trace JSONL sample (all six episodes; public fields only).
    records = []
    for line in (batch["export_dir"] / "traces.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(clean(json.loads(line)))
    (out_dir / "sample_traces.jsonl").write_text(
        "\n".join(
            json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            for record in records
        )
        + "\n",
        encoding="utf-8",
    )
    sample_text = (out_dir / "sample_traces.jsonl").read_text(encoding="utf-8")
    for spec in batch["specs"].values():
        assert spec["marker"] not in sample_text
    assert "expected_verdict" not in sample_text
    print(
        json.dumps(
            {
                "out_dir": str(out_dir),
                "leak_total": leak_report["total_private_marker_leaks"],
                "cold_all_equal": comparison_doc["all_scorable_fields_equal"]
                and comparison_doc["all_full_grades_equal"],
                "concurrency_success": concurrency["success_count"],
                "concurrency_rejected": concurrency["rejected_count"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
