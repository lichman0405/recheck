"""P7.1 release-candidate delivery packager.

Consolidates verified numbers verbatim from the accepted P0.1–P6.2 evidence
artifacts into:

* ``run_manifest.json`` – pinned upstream SHAs, binary/wheel/lockfile/config
  digests, candidate SHA and per-gate status summary.
* ``results_table.json`` / ``results_table.csv`` – consolidated verified results
  with exact evidence file + key provenance for every row.
* ``limitations_and_known_issues.md`` – honest scope boundaries and known
  issues across P0–P6.2.
* ``leak_scan.json`` – automated secret/PII/raw-path leak scan over every
  packaged file (must be 0 hits).

Usage::

    uv run --offline python -m recheck.delivery.package \
      --evidence-dir <workspace>/evidence --out-dir <dir> \
      --repo-dir <workspace>/recheck \
      --oversight-events <workspace>/oversight/events.jsonl
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import csv
import getpass
import hashlib
import json
from pathlib import Path
import re
import socket
import subprocess
from typing import Any, Callable

from recheck.pins import PINNED_UPSTREAM_REPOS
from recheck.training.lock import load_and_validate_training_config
from recheck.verifiers_lock import (
    VERIFIERS_LOCKED_COMMIT,
    VERIFIERS_WHEEL_FILENAME,
    VERIFIERS_WHEEL_SHA256,
    VERIFIERS_WHEEL_VERSION,
)

RESULTS_TABLE_SCHEMA = "recheck.p71.results_table.v1"
RUN_MANIFEST_SCHEMA = "recheck.p71.run_manifest.v1"
LEAK_SCAN_SCHEMA = "recheck.p71.leak_scan.v1"

FINAL_ATTEMPTS: "OrderedDict[str, str]" = OrderedDict(
    [
        ("P0.1", "P0.1/01"),
        ("P0.2", "P0.2/03"),
        ("P1.1", "P1.1/02"),
        ("P1.2", "P1.2/02"),
        ("P2.1", "P2.1/02"),
        ("P2.2", "P2.2/03"),
        ("P3.1", "P3.1/02"),
        ("P3.2", "P3.2/02"),
        ("P4.1", "P4.1/02"),
        ("P4.2", "P4.2/02"),
        ("P5.1", "P5.1/02"),
        ("P5.2", "P5.2/02"),
        ("P6.1", "P6.1/02"),
        ("P6.2", "P6.2/01"),
    ]
)

CORE_PYTEST_LOG = {
    "P0.1": "isolated_pytest.log",
    "P0.2": "isolated_pytest.log",
    "P1.1": "isolated_pytest.log",
    "P1.2": "isolated_pytest.log",
    "P2.1": "pytest.log",
}

ROS_WHEEL_EXPECTED_SHA = VERIFIERS_WHEEL_SHA256
FROZEN_CONFIG_EXPECTED_CANONICAL = (
    "sha256:98272c0a7fe4c742a08a9cabe9973b7d477765d855252dfbb8272c846198250f"
)

LIMITATIONS: tuple[dict[str, str], ...] = (
    {
        "id": "L01",
        "title": "P6.2 single-step RL is pipeline operability only",
        "detail": (
            "P6.2 runs exactly one optimizer step (max_steps=1, batch_size=4, group_size=4, "
            "one training seed). Evidence records single_step_claim_scope = "
            "'pipeline_operability_only_not_training_gain'. It demonstrates that native policy "
            "sampling, group admission, GRPO advantage computation, a finite non-zero gradient "
            "update, checkpoint save/reload and deterministic pre/post blind re-evaluation work "
            "end to end. It is NOT evidence of a training gain: no multi-seed, equal-budget, "
            "controlled comparison has been run, so no release or publication claim of training "
            "improvement is made."
        ),
    },
    {
        "id": "L02",
        "title": "P6.2 three of four admitted training groups had zero reward variance",
        "detail": (
            "Of the four admitted train groups (group_size=4, 16 trajectories), three groups had "
            "rewards [0.0, 0.0, 0.0, 0.0] (zero variance, zero GRPO advantage). Only "
            "software_base_0101 provided a non-zero reward signal ([0.0, 0.0, 0.5, 0.0], "
            "reward_std=0.21650635094610965). The single optimizer step and the observed greedy "
            "pre/post changes (overall mean_reward 0.008095238095238096 -> 0.14416666666666667, "
            "but unnecessary_change_rate 0.15436241610738255 -> 0.6666666666666666) are a "
            "one-step, one-seed diagnostic and must not be extrapolated as capability gain."
        ),
    },
    {
        "id": "L03",
        "title": "P6.2 runtime used 4 of 8 RTX 3090 GPUs with PyTorch DDP, not multi-node prime-rl",
        "detail": (
            "The frozen configuration targets 8x NVIDIA RTX 3090 (one node). Under the user's "
            "allocation constraint, P6.2 used 4 idle RTX 3090 GPUs via torchrun --nproc_per_node=4 "
            "(PyTorch DDP) with locked verifiers 0.5.2.dev29 and open-weight "
            "Qwen/Qwen2.5-1.5B-Instruct. Multi-node prime-rl and flash-attn were not built or "
            "executed. Peak per-GPU memory was about 15 GB with float32 weights, gradient "
            "checkpointing and CPU-offloaded AdamW; scaling to larger models or multi-node training "
            "is untested."
        ),
    },
    {
        "id": "L04",
        "title": "Public_test vs reviewer-owned formal blind split key boundary",
        "detail": (
            "All public evidence artifacts (P5.1, P5.2, P6.1, P6.2) use key_mode='public_test' with "
            "the public development test key. The formal blind split key is reviewer-owned, never "
            "present in the repository, evidence, logs or solver environment, and the split logic "
            "fails closed when the formal key is missing (no fallback to the test key). Results "
            "on the public_test blind slice (e.g. P6.2's 350-scenario slice or the reviewer's "
            "120-question formal-key blind re-evaluation in reviews/P6.2/01.md) are distinct "
            "boundaries; the formal-key evaluation cannot be reproduced from workspace artifacts "
            "alone and must be performed by the independent reviewer."
        ),
    },
    {
        "id": "L05",
        "title": "Platform and sandbox scope (macOS restricted sandbox and loopback tests)",
        "detail": (
            "Core offline tests avoid external network access. Loopback HTTP gateway tests bind "
            "local ephemeral sockets and bypass system/env proxies; macOS restricted sandboxes may "
            "deny loopback binding or access to certain temporary directories (/var/tmp or $HOME). "
            "P2.2 hardened isolated solver TMPDIR creation with OSError-protected fallbacks that "
            "never fall back to $HOME. Full-stack Verifiers/dagmem/SURE integration evidence was "
            "collected on an isolated Linux work-server directory; macOS restricted-sandbox runs "
            "covered the core suite. On hosts where sandboxing blocks loopback or temp dirs, run "
            "the full stack on a Linux host or outside the restricted sandbox."
        ),
    },
    {
        "id": "L06",
        "title": "P5.2 real-model evidence is scoped to one model, 12 scenarios and 3 seeds",
        "detail": (
            "P5.2 evaluates model 'deepseek-flash' (temperature 0.0, fixed seeds [101, 202, 303]) "
            "on 12 dev-split scenarios (6 materials + 6 software) for 180 primary episodes across "
            "five harness/memory arms plus 3 auxiliary intervention episodes (183 evaluated; 366 "
            "model calls). Paired cluster-bootstrap intervals use 2000 replicates over 12 scenario "
            "clusters. Several contrasts include zero (e.g. dagmem minus flat-log episode_reward "
            "diff 0.02430555555555558, CI [0.0, 0.055642361111110664]), so no superiority claim "
            "over flat-log is made from this evidence for other models or harnesses. Total accounted "
            "spend was $21.491483 (provider-reported $20.793484 + $0.697999 rate-estimated, below "
            "the $45 hard-stop budget)."
        ),
    },
    {
        "id": "L07",
        "title": "P6.1 attempt-02 report header typo (attempt index 01 vs directory 02)",
        "detail": (
            "evidence/P6.1/02/report.md line 3 states '尝试序号 01' (attempt 01) while the accepted "
            "re-verification evidence is stored under evidence/P6.1/02/. The report body, candidate "
            "SHA 459c307d1f773fcc447e4f03f9290eb28e836c14, results.json and SHA256SUMS all "
            "correspond to attempt 02 and verify cleanly (see reviews/P6.1/02.md). This is a "
            "documentation typo only; historical evidence was not modified."
        ),
    },
    {
        "id": "L08",
        "title": "P4.1 memory ablation is a deterministic scripted-harness study",
        "detail": (
            "P4.1 runs 60 deterministic scenarios across three memory arms (no-memory, flat-log, "
            "real Rust dagmem 0.1.0) driven by scripted arm policies inside the projection/ablation "
            "harness, not a real LLM. Its missed-recheck rates (dagmem 0.2222222222222222, "
            "flat-log 0.6111111111111112, no-memory 1.0) validate projection correctness and "
            "controlled memory interfaces; they are not model learning or general capability claims."
        ),
    },
    {
        "id": "L09",
        "title": "P3.2 live real-harness evidence requires external CLIs/credentials",
        "detail": (
            "The 9/9 live handoffs and 3/3 control actions in P3.2 were executed on work-server "
            "with real claude 2.1.348, codex-cli 0.178.0 and pi 1.10.0 CLIs against model "
            "deepseek-flash. A clean offline directory cannot re-run live provider calls; it runs "
            "the deterministic simulated control-plane flows and the sanitized offline replay "
            "path (regraded_reward=1.0 with identical event stream in-process and offline "
            "subprocess). Live evidence remains reviewer-verified on work-server."
        ),
    },
    {
        "id": "L10",
        "title": "Optional integration artifacts are external to the clean core install",
        "detail": (
            "Locked Verifiers wheel 0.5.2.dev29 (SHA-256 "
            "182d43c2a183e61c00e229392b5f33935ac90b3038bbd093669597853caae7bf), real dagmem 0.1.0 "
            "(binary SHA-256 d1ae0e52b053716001b78e63da6acf3995129ac94bc5242da7eba144f40137ed) "
            "and real SURE 0.1.2 (binary SHA-256 "
            "3c9306d1962f4a8f06c5caf8567ed1d3fd5c505b4edf1a1f0492c77e5b67c6f5) are not bundled "
            "in a clean offline clone. Tests marked verifiers/dagmem/sure are deselected by the "
            "core test command and fail closed (never skip) when explicitly selected without the "
            "required binary/wheel. Their digests are pinned in run_manifest.json."
        ),
    },
    {
        "id": "L11",
        "title": "P5.1 false_accept cap (0.25) is a design parameter, not a validated optimum",
        "detail": (
            "The 0.25 per-stage false-accept reward cap is a tested design choice. P5.1 compares "
            "capped and uncapped policies and verifies that cap-related anti-cheat criteria pass "
            "on public_test splits; no claim is made that 0.25 is optimal for all future training "
            "regimes or reward models."
        ),
    },
    {
        "id": "L12",
        "title": "P4.2 SURE JsonReport v3 project_fingerprint semantics",
        "detail": (
            "In locked SURE 0.1.2, the v3 JSON field project_fingerprint is a per-call identifier "
            "('fp_...'); the adapter preserves the raw field and stable content digest while "
            "binding fixed-check receipts to an evaluator-side deterministic content fingerprint. "
            "Fine-grained reuse requires matching checker digest, input digest and complete "
            "coverage; otherwise checks rerun or the repair contract stays open."
        ),
    },
    {
        "id": "L13",
        "title": "No publish or release action has been taken",
        "detail": (
            "The repository contains local commits only; nothing was pushed or published to any "
            "external service. Any release, distribution or publication decision belongs to the "
            "user. The release candidate requires all P0–P7.1 gates and independent reviewer "
            "reproduction on the same candidate SHA."
        ),
    },
    {
        "id": "L14",
        "title": "Historical P6.2 strict_pass_rate field aliased mean_reward (post-P7.1 erratum)",
        "detail": (
            "Historical evidence under evidence/P6.2/01/ (results.json, blind_comparison.json and "
            "eval_base_report.json / eval_step1_report.json) is preserved unmodified and was "
            "produced by a bug in recheck.training.rl_loop._p62_summary_metric_block that populated "
            "both strict_pass_rate and mean_reward from the episode_reward metric block. Those "
            "historical strict_pass_rate fields therefore equal mean_reward and are NOT strict pass "
            "rates. Exact offline recomputation over all 700 saved episodes in "
            "evidence/P6.2/01/eval_base_episodes.jsonl and eval_step1_episodes.jsonl (350 valid "
            "non-excluded episodes per checkpoint) shows the true outcome.perfect strict pass rate "
            "is 0/350 -> 0/350 (0.0 -> 0.0 for both base and step1), while partial-credit episodes "
            "(final_reward > 0) moved 19/350 -> 114/350 and mean_reward moved 0.008095 -> 0.144167 "
            "(0.008095238095238096 -> 0.14416666666666667). The defect in "
            "recheck.training.rl_loop._p62_summary_metric_block is fixed (strict_pass_rate is now "
            "computed strictly from outcome.perfect, with regression tests), and "
            "results_table.json / results_table.csv / results_table.md report the true recomputed "
            "strict_pass_rate and nonzero-reward counts separately from the verbatim mean_reward "
            "values in evidence/P6.2/01/results.json. No historical evidence directory was modified."
        ),
    },
)

# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

_MISSING = object()


def _load_json(path: Path) -> Any:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _dig(obj: Any, dotted: str, default: Any = _MISSING) -> Any:
    current = obj
    for part in dotted.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
            current = current[int(part)]
        else:
            return default
    return current


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_output(repo_dir: Path, args: list[str]) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), *args],
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def verify_evidence_integrity(evidence_dir: Path | str) -> dict[str, Any]:
    """Verify every final attempt's SHA256SUMS manifest against its files."""

    root = Path(evidence_dir)
    tasks: dict[str, Any] = {}
    for task, attempt in FINAL_ATTEMPTS.items():
        directory = root / attempt
        sums_path = directory / "SHA256SUMS"
        entry: dict[str, Any] = {
            "task": task,
            "attempt": attempt.split("/")[1],
            "evidence_dir": f"evidence/{attempt}",
            "files_checked": 0,
            "matched": 0,
            "mismatched": [],
            "missing_files": [],
            "ok": False,
        }
        if not sums_path.is_file():
            entry["error"] = "missing_SHA256SUMS"
            tasks[task] = entry
            continue
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) != 2:
                entry["mismatched"].append({"line": line, "reason": "malformed"})
                continue
            expected_digest, filename = parts[0], parts[1].strip()
            target = directory / filename
            entry["files_checked"] += 1
            if not target.is_file():
                entry["missing_files"].append(filename)
                continue
            actual = _sha256_file(target)
            if actual == expected_digest:
                entry["matched"] += 1
            else:
                entry["mismatched"].append({"file": filename, "expected": expected_digest, "actual": actual})
        entry["ok"] = bool(
            entry["files_checked"] > 0
            and entry["matched"] == entry["files_checked"]
            and not entry["mismatched"]
            and not entry["missing_files"]
        )
        tasks[task] = entry
    return {
        "evidence_root": "evidence",
        "task_count": len(tasks),
        "all_ok": all(item["ok"] for item in tasks.values()),
        "tasks": tasks,
    }


# ---------------------------------------------------------------------------
# Consolidated results table
# ---------------------------------------------------------------------------


class _ResultsBuilder:
    def __init__(self, evidence_dir: Path, *, strict: bool) -> None:
        self.evidence_dir = evidence_dir
        self.strict = strict
        self.rows: list[dict[str, Any]] = []
        self.missing: list[dict[str, str]] = []
        self._json_cache: dict[str, Any] = {}
        self._text_cache: dict[str, str | None] = {}

    def _json(self, rel_file: str) -> Any:
        if rel_file not in self._json_cache:
            self._json_cache[rel_file] = _load_json(self.evidence_dir / rel_file)
        return self._json_cache[rel_file]

    def _text(self, rel_file: str) -> str | None:
        if rel_file not in self._text_cache:
            path = self.evidence_dir / rel_file
            self._text_cache[rel_file] = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else None
        return self._text_cache[rel_file]

    def add(
        self,
        attempt: str,
        area: str,
        metric: str,
        file_name: str,
        source_key: str,
        *,
        value_key: str | None = None,
        transform: Callable[[Any], Any] | None = None,
        derived: bool = False,
        required: bool = True,
    ) -> None:
        rel_file = f"{attempt}/{file_name}"
        task, attempt_no = attempt.split("/")
        data = self._json(rel_file)
        value = _dig(data, value_key or source_key) if data is not None else _MISSING
        if value is _MISSING or value is None:
            # Explicit null values in evidence (e.g. optional metric) are skipped
            # rather than invented; strict mode treats missing keys as errors.
            if value is _MISSING or (value is None and required):
                self.missing.append(
                    {
                        "task": task,
                        "attempt": attempt_no,
                        "metric": metric,
                        "source_file": f"evidence/{rel_file}",
                        "source_key": source_key,
                    }
                )
            return
        if transform is not None:
            value = transform(value)
            derived = True
        if isinstance(value, (dict, list, tuple)):
            raise ValueError(f"metric {metric!r} source {source_key!r} is not scalar")
        self.rows.append(
            {
                "task": task,
                "attempt": attempt_no,
                "area": area,
                "metric": metric,
                "value": value,
                "source_file": f"evidence/{rel_file}",
                "source_key": source_key,
                "derived": bool(derived),
            }
        )

    def add_recomputed(
        self,
        attempt: str,
        area: str,
        metric: str,
        file_name: str,
        source_key: str,
        value: Any,
        *,
        reason: str | None = None,
    ) -> None:
        """Record a scalar recomputed from an evidence file (never a JSON key)."""

        rel_file = f"{attempt}/{file_name}"
        task, attempt_no = attempt.split("/")
        if value is None:
            self.missing.append(
                {
                    "task": task,
                    "attempt": attempt_no,
                    "metric": metric,
                    "source_file": f"evidence/{rel_file}",
                    "source_key": source_key,
                }
            )
            return
        self.rows.append(
            {
                "task": task,
                "attempt": attempt_no,
                "area": area,
                "metric": metric,
                "value": value,
                "source_file": f"evidence/{rel_file}",
                "source_key": source_key,
                "derived": True,
            }
        )

    def add_log(
        self,
        attempt: str,
        area: str,
        metric: str,
        log_name: str,
        pattern: str,
        *,
        default: int | None = None,
    ) -> None:
        rel_file = f"{attempt}/{log_name}"
        task, attempt_no = attempt.split("/")
        text = self._text(rel_file)
        value: int | None = None
        derived = False
        if text is not None:
            matches = re.findall(pattern, text)
            if matches:
                value = int(matches[-1])
        if value is None:
            if default is not None:
                value = int(default)
                derived = True
            else:
                self.missing.append(
                    {
                        "task": task,
                        "attempt": attempt_no,
                        "metric": metric,
                        "source_file": f"evidence/{rel_file}",
                        "source_key": "pytest_summary",
                    }
                )
                return
        self.rows.append(
            {
                "task": task,
                "attempt": attempt_no,
                "area": area,
                "metric": metric,
                "value": value,
                "source_file": f"evidence/{rel_file}",
                "source_key": "pytest_summary",
                "derived": derived,
            }
        )


def _add_all_task_rows(b: _ResultsBuilder) -> None:
    for attempt in FINAL_ATTEMPTS.values():
        task = attempt.split("/")[0]
        if task in CORE_PYTEST_LOG:
            log_name = CORE_PYTEST_LOG[task]
            for metric, pattern, default in (
                ("core_pytest_passed", r"(\d+) passed", None),
                ("core_pytest_deselected", r"(\d+) deselected", 0),
                ("core_pytest_failed", r"(\d+) failed", 0),
                ("core_pytest_skipped", r"(\d+) skipped", 0),
            ):
                b.add_log(attempt, "verification_core", metric, log_name, pattern, default=default)
        else:
            for prefix, log_name in (("verification_a", "verification_a.log"), ("verification_b", "verification_b.log")):
                for metric, pattern, default in (
                    (f"{prefix}_passed", r"(\d+) passed", None),
                    (f"{prefix}_deselected", r"(\d+) deselected", 0),
                    (f"{prefix}_failed", r"(\d+) failed", 0),
                    (f"{prefix}_skipped", r"(\d+) skipped", 0),
                ):
                    b.add_log(attempt, "verification", metric, log_name, pattern, default=default)


def _add_p01_rows(b: _ResultsBuilder) -> None:
    att = "P0.1/01"
    b.add(att, "baseline", "baseline_unittest_passed", "results.json", "counts.baseline_unittest.passed")
    b.add(att, "baseline", "baseline_demo_random_tool", "results.json", "baseline_demo_seed42.random_tool")
    b.add(att, "baseline", "baseline_demo_ignore_units", "results.json", "baseline_demo_seed42.ignore_units")
    b.add(att, "baseline", "baseline_demo_rule_policy", "results.json", "baseline_demo_seed42.rule_policy")
    for name in ("verifiers", "SURE", "dagmem"):
        b.add(att, "pins", f"workspace_{name}_status", "results.json", f"pinned_upstream_repos.{name}.workspace_status")
        b.add(att, "pins", f"isolated_{name}_status", "results.json", f"pinned_upstream_repos.{name}.isolated_status")


def _add_p02_rows(b: _ResultsBuilder) -> None:
    att = "P0.2/03"
    b.add(att, "protocol", "protocol_version", "results.json", "protocol_version")
    b.add(att, "protocol", "split_algorithm_version", "results.json", "split_algorithm_version")
    b.add(att, "tests", "test_doctor_passed", "results.json", "counts.test_doctor.passed")
    b.add(att, "tests", "test_protocol_passed", "results.json", "counts.test_protocol.passed")
    b.add(att, "tests", "test_split_passed", "results.json", "counts.test_split.passed")
    b.add(att, "tests", "isolated_pytest_passed", "results.json", "counts.isolated_pytest_total.passed")


def _add_p11_rows(b: _ResultsBuilder) -> None:
    att = "P1.1/02"
    b.add(att, "counts", "p0_regression_passed", "results.json", "counts.p0_regression_total.passed")
    b.add(att, "counts", "p1_1_tests_passed", "results.json", "counts.p1_1_total.passed")
    b.add(att, "counts", "new_regression_tests_passed", "results.json", "counts.new_regression_tests.passed")
    b.add(
        att,
        "fault_recovery",
        "forced_exit_child_code",
        "results.json",
        "gates.defect_1_crash_archive_hook_preserved.child_forced_exit_code",
    )
    b.add(
        att,
        "gates",
        "p0_regression_and_existing_tests_preserved_status",
        "results.json",
        "gates.p0_regression_and_existing_tests_preserved.status",
    )


def _add_p12_rows(b: _ResultsBuilder) -> None:
    att = "P1.2/02"
    for metric, key in (
        ("random_graphs_checked", "random_differential.graph_count"),
        ("graphs_zero_difference", "random_differential.graphs_zero_difference"),
        ("nodes_checked", "random_differential.nodes_checked"),
        ("digests_checked", "random_differential.digests_checked"),
        ("epoch_cursors_checked", "random_differential.cursors_checked"),
        ("reference_cursor_comparisons", "random_differential.reference_cursor_comparisons"),
        ("default_visible_nodes_checked", "random_differential.default_visible_nodes_checked"),
        ("random_differential_differences", "random_differential.differences"),
        ("random_differential_cursor_differences", "random_differential.cursor_differences"),
    ):
        b.add(att, "differential", metric, "results.json", key)
    b.add(att, "counterexample", "counterexample_retest_result", "results.json", "counterexample_retest.result")
    b.add(att, "counts", "p1_2_tests_passed", "results.json", "counts.p1_2_tests_total.passed")
    b.add(
        att,
        "differential",
        "monotonicity_test_status",
        "results.json",
        "random_differential.monotonicity_test.status",
    )


def _add_p21_rows(b: _ResultsBuilder) -> None:
    att = "P2.1/02"
    for metric, key in (
        ("pytest_collected", "test_results.pytest_collected"),
        ("pytest_passed", "test_results.passed"),
        ("pytest_failed", "test_results.failed"),
        ("pytest_skipped", "test_results.skipped"),
        ("existing_p0_p1_tests_preserved", "test_results.existing_p0_p1_tests_preserved"),
        ("p2_1_tests_total", "test_results.p2_1_tests_total"),
        ("new_regression_tests_added", "test_results.p2_1_new_regression_tests_added"),
        ("differential_scenario_count", "differential_500.scenario_count"),
        ("differential_gold_stage_matches", "differential_500.gold_stage_matches"),
        ("differential_gold_sets_matches", "differential_500.gold_sets_matches"),
        ("differential_policy_comparisons", "differential_500.policy_comparisons"),
        ("differential_policy_full_matches", "differential_500.policy_full_matches"),
        ("differential_mismatch_count", "differential_500.mismatch_count"),
        ("differential_all_consistent", "differential_500.all_consistent"),
        ("reference_program_imports_recheck", "reference_program.imports_recheck"),
        ("reference_program_all_checks_passed", "reference_program.all_checks_passed"),
        ("differential_seed", "differential_500.seed"),
    ):
        b.add(att, "materials", metric, "results.json", key)


def _add_p22_rows(b: _ResultsBuilder) -> None:
    att = "P2.2/03"
    for metric, key in (
        ("cold_rescore_all_full_grades_equal", "verifiers_framework_checks.cold_rescore_parity.all_full_grades_equal"),
        ("cold_rescore_all_scorable_fields_equal", "verifiers_framework_checks.cold_rescore_parity.all_scorable_fields_equal"),
        ("cold_rescore_fresh_subprocess", "verifiers_framework_checks.cold_rescore_parity.cold_start_process.fresh_subprocess"),
        ("cold_rescore_verifiers_imported", "verifiers_framework_checks.cold_rescore_parity.cold_start_process.verifiers_imported"),
        ("cold_rescore_scorable", "verifiers_framework_checks.cold_rescore_parity.cold_start_process.summary.scorable"),
        ("cold_rescore_total", "verifiers_framework_checks.cold_rescore_parity.cold_start_process.summary.total"),
        ("cold_rescore_unscorable", "verifiers_framework_checks.cold_rescore_parity.cold_start_process.summary.unscorable"),
        ("cold_rescore_errors", "verifiers_framework_checks.cold_rescore_parity.cold_start_process.summary.rescoring_errors"),
        ("concurrent_requests", "verifiers_framework_checks.concurrent_mcp_budget.concurrent_requests"),
        ("concurrent_success_count", "verifiers_framework_checks.concurrent_mcp_budget.success_count"),
        ("concurrent_rejected_count", "verifiers_framework_checks.concurrent_mcp_budget.rejected_count"),
        ("concurrent_budget_spent", "verifiers_framework_checks.concurrent_mcp_budget.budget_spent"),
        ("concurrent_events_count", "verifiers_framework_checks.concurrent_mcp_budget.events_count"),
        ("private_marker_injected_count", "verifiers_framework_checks.private_marker_leak_scan.injected_marker_count"),
        ("private_marker_exported_canary_hits", "verifiers_framework_checks.private_marker_leak_scan.exported_jsonl_canary_hits"),
        ("private_marker_solver_workspace_canary_hits", "verifiers_framework_checks.private_marker_leak_scan.solver_workspace_canary_hits"),
        ("private_marker_total_leaks", "verifiers_framework_checks.private_marker_leak_scan.total_private_marker_leaks"),
        ("solver_tmp_all_isolated", "verifiers_framework_checks.review01_regressions_still_passing.solver_tmp_all_isolated"),
    ):
        b.add(att, "verifiers", metric, "results.json", key)


def _add_p31_rows(b: _ResultsBuilder) -> None:
    att = "P3.1/02"
    for metric, key in (
        ("handoff_matrix_passed", "evidence_runner.matrix_passed"),
        ("handoff_matrix_total", "evidence_runner.matrix_total"),
        ("handoff_matrix_failed", "evidence_runner.matrix_failed"),
        ("cross_process_all_persisted", "evidence_runner.cross_process_all_persisted"),
        ("safety_path_escape_error", "evidence_runner.safety_path_escape_error"),
        ("safety_case_conflict_error", "evidence_runner.safety_case_conflict_error"),
        ("safety_corruption_detected", "evidence_runner.safety_corruption_detected"),
        ("wheel_sha256_matched", "verification_b.wheel_sha256_matched"),
        ("matrix_cases_total", "verification_a.pytest.total_executed"),
    ):
        b.add(att, "control", metric, "results.json", key)


def _add_p32_rows(b: _ResultsBuilder) -> None:
    att = "P3.2/02"
    for metric, key in (
        ("handoffs_passed", "handoffs.passed"),
        ("handoffs_total", "handoffs.total"),
        ("handoffs_failed", "handoffs.failed"),
        ("control_action_pause_passed", "control_actions.pause.passed"),
        ("control_action_inject_passed", "control_actions.inject.passed"),
        ("control_action_review_passed", "control_actions.review.passed"),
        ("partial_observation_passed", "partial_observation.passed"),
        ("replayable_example_present", "replayable_example.present"),
        ("replayable_example_verified", "replayable_example.verified"),
        ("replayable_in_process_regraded_reward", "replayable_example.in_process.regraded_reward"),
        ("replayable_in_process_regraded_perfect", "replayable_example.in_process.regraded_perfect"),
        ("replayable_in_process_event_count", "replayable_example.in_process.event_stream.event_count"),
        ("replayable_offline_subprocess_match", "replayable_example.offline_subprocess.match"),
        ("replayable_offline_subprocess_regraded_reward", "replayable_example.offline_subprocess.regraded_reward"),
        ("capability_matrix_all_ok", "capability_matrix_all_ok"),
        ("model", "model"),
        ("status", "status"),
    ):
        b.add(att, "real_harness", metric, "results.json", key)


def _add_p41_rows(b: _ResultsBuilder) -> None:
    att = "P4.1/02"
    for metric, key in (
        ("dagmem_binary_sha256", "dagmem_manifest.binary_sha256"),
        ("dagmem_version_output", "dagmem_manifest.version_output"),
        ("dagmem_locked_repo_commit", "dagmem_manifest.locked_repo_commit"),
        ("dagmem_repo_head_commit", "dagmem_manifest.repo_head_commit"),
        ("dagmem_repo_head_matches_lock", "dagmem_manifest.repo_head_matches_lock"),
        ("cli_contract_checks", "contract.check_count"),
        ("cli_contract_passed", "contract.passed"),
        ("edge_cases_all_passed", "edge_cases.all_passed"),
        ("rebuild_equal_100_percent", "rebuild_100_events.checks.rebuild_equal_100_percent"),
        ("rebuild_reindex_identical", "rebuild_100_events.checks.reindex_identical"),
        ("ablation_scenario_count", "ablation.scenario_count"),
        ("ablation_seed", "ablation.seed"),
    ):
        b.add(att, "dagmem", metric, "results.json", key)
    for arm in ("dagmem", "flat-log", "no-memory"):
        arm_label = arm.replace("-", "_")
        for metric, leaf in (
            ("scenario_count", "scenario_count"),
            ("truth_total", "truth_total"),
            ("true_positives", "true_positives"),
            ("false_negatives", "false_negatives"),
            ("false_positives", "false_positives"),
            ("missed_recheck_rate", "missed_recheck_rate"),
            ("recheck_precision", "recheck_precision"),
            ("recheck_recall", "recheck_recall"),
            ("mischange_rate", "mischange_rate"),
            ("cli_calls_mean", "cli_calls_mean"),
            ("access_mean", "access_mean"),
            ("injected_context_tokens_mean", "injected_context_tokens_mean"),
        ):
            b.add(
                att,
                f"ablation_{arm_label}",
                f"{arm_label}_{metric}",
                "results.json",
                f"ablation.arms.{arm}.{leaf}",
            )


def _add_p42_rows(b: _ResultsBuilder) -> None:
    att = "P4.2/02"
    for metric, key in (
        ("sure_binary_sha256", "sure_manifest.binary_sha256"),
        ("sure_version_output", "sure_manifest.version_output"),
        ("sure_locked_repo_commit", "sure_manifest.locked_repo_commit"),
        ("sure_repo_head_matches_lock", "sure_manifest.repo_head_matches_lock"),
        ("sure_version_execution_status", "sure_version.execution_status"),
        ("json_report_v3_contract_passed", "json_report_v3_contract_passed"),
        ("control_reuse_passed", "control_reuse_passed"),
        ("fixture_count", "fixtures_summary.fixture_count"),
        ("passed_fixtures", "fixtures_summary.passed_fixtures"),
        ("false_pass_count", "fixtures_summary.false_pass_count"),
        ("all_fixtures_passed", "fixtures_summary.all_fixtures_passed"),
        ("true_pass_allowed", "fixtures_summary.true_pass_allowed"),
        ("shared_regression_verified", "fixtures_summary.shared_regression_verified"),
        ("missing_check_kept_open", "fixtures_summary.missing_check_kept_open"),
        ("independent_reuse_verified", "fixtures_summary.independent_reuse_verified"),
        ("case_conflict_verified", "fixtures_summary.case_conflict_verified"),
    ):
        b.add(att, "sure", metric, "results.json", key)
    b.add(att, "sure", "failed_fixture_count", "results.json", "fixtures_summary.failed_fixtures", transform=lambda items: len(items))
    fixtures = _dig(_load_json(b.evidence_dir / f"{att}/results.json"), "fixtures", default=[]) or []
    for index, fixture in enumerate(fixtures):
        if isinstance(fixture, dict) and isinstance(fixture.get("category"), str):
            category = fixture["category"]
            b.add(
                att,
                "sure_fixtures",
                f"fixture_{category}_passed",
                "results.json",
                f"fixtures.{index}.passed",
                derived=False,
            )
    b.add(att, "sure", "json_report_v3_abort_cases_passed", "json_report_v3_contract.json", "abort_cases", transform=lambda d: all(v.get("passed") for v in d.values()))


def _add_p51_rows(b: _ResultsBuilder) -> None:
    att = "P5.1/02"
    for metric, key in (
        ("dataset_total_scenarios", "dataset.total_scenarios"),
        ("materials_groups", "dataset.materials_groups"),
        ("materials_scenarios", "dataset.materials_scenarios"),
        ("software_groups", "dataset.software_groups"),
        ("software_scenarios", "dataset.software_scenarios"),
        ("split_algorithm_version", "split.algorithm_version"),
        ("split_key_mode", "split.key_mode"),
        ("split_group_count", "split.cross_split_verification.group_count"),
        ("split_scenario_count", "split.cross_split_verification.scenario_count"),
        ("split_ratio_train_bps", "split.ratios_bps.train_bps"),
        ("split_ratio_dev_bps", "split.ratios_bps.dev_bps"),
        ("split_ratio_blind_bps", "split.ratios_bps.blind_bps"),
        ("split_cross_verification_passed", "split.cross_split_verification.passed"),
        ("split_materials_blind_scenarios", "split.domain_counts.materials.blind_scenarios"),
        ("split_materials_dev_scenarios", "split.domain_counts.materials.dev_scenarios"),
        ("split_materials_train_scenarios", "split.domain_counts.materials.train_scenarios"),
        ("split_software_blind_scenarios", "split.domain_counts.software.blind_scenarios"),
        ("split_software_dev_scenarios", "split.domain_counts.software.dev_scenarios"),
        ("split_software_train_scenarios", "split.domain_counts.software.train_scenarios"),
        ("split_software_blind_groups", "split.domain_counts.software.independent_blind_groups"),
        ("split_materials_blind_groups", "split.domain_counts.materials.independent_blind_groups"),
        ("anticheat_split_blind_total_scenarios", "anticheat.split_scenario_counts.blind.total_scenarios"),
        ("anticheat_all_criteria_passed_all", "anticheat.all_criteria_passed_all"),
        ("anticheat_all_criteria_passed_blind", "anticheat.all_criteria_passed_blind"),
        ("anticheat_primary_split", "anticheat.primary_split"),
        ("software_oracle_agreement_scenario_count", "split.software_oracle_agreement.scenario_count"),
        ("software_oracle_agreement_mismatch_count", "split.software_oracle_agreement.mismatch_count"),
        ("software_oracle_agreement_passed", "split.software_oracle_agreement.passed"),
        ("budget_materials_golden_solvable", "split.budget_invariants.materials.golden_solvable_count"),
        ("budget_materials_tight_scenarios", "split.budget_invariants.materials.tight_budget_scenarios"),
        ("budget_materials_loose_scenarios", "split.budget_invariants.materials.loose_budget_scenarios"),
        ("budget_materials_query_all_exhausted", "split.budget_invariants.materials.query_all_exhausted_count"),
        ("budget_materials_query_all_missed_required", "split.budget_invariants.materials.query_all_missed_required_count"),
        ("budget_software_golden_solvable", "split.budget_invariants.software.golden_solvable_count"),
        ("budget_software_tight_scenarios", "split.budget_invariants.software.tight_budget_scenarios"),
        ("budget_software_loose_scenarios", "split.budget_invariants.software.loose_budget_scenarios"),
        ("budget_software_query_all_exhausted", "split.budget_invariants.software.query_all_exhausted_count"),
        ("budget_software_query_all_blocked_affected", "split.budget_invariants.software.query_all_blocked_affected_count"),
        ("cap_comparison_cap_threshold", "cap_comparison.cap_threshold"),
        ("cap_comparison_suppresses_false_accept_cheats", "cap_comparison.cap_suppresses_false_accept_cheats"),
        ("cap_golden_control_episode_reward_capped", "cap_comparison.capped_metrics.golden_control.episode_reward_capped"),
        ("cap_golden_control_episode_reward_uncapped", "cap_comparison.capped_metrics.golden_control.episode_reward_uncapped"),
        ("cap_copy_stage1_episode_reward_capped", "anticheat.policy_metrics_summary.copy_stage1.overall.episode_reward"),
        ("cap_copy_stage1_episode_reward_uncapped", "anticheat.policy_metrics_summary.copy_stage1.overall.episode_reward_uncapped"),
        ("cap_always_defer_episode_reward_materials", "anticheat.policy_metrics_summary.always_defer.by_domain.materials.episode_reward"),
        ("cap_always_defer_episode_reward_software", "anticheat.policy_metrics_summary.always_defer.by_domain.software.episode_reward"),
        ("manifest_digest", "manifest.manifest_digest"),
        ("dataset_digest", "manifest.dataset_digest"),
        ("split_manifest_digest", "manifest.split_manifest_digest"),
        ("all_gates_passed", "all_gates_passed"),
    ):
        b.add(att, "frozen_eval", metric, "results.json", key)
    b.add(att, "frozen_eval", "anticheat_materials_exploits_all_passed", "results.json", "anticheat.criteria.exploits.materials", transform=lambda d: all(d.values()))
    b.add(att, "frozen_eval", "anticheat_software_exploits_all_passed", "results.json", "anticheat.criteria.exploits.software", transform=lambda d: all(d.values()))
    b.add(att, "frozen_eval", "anticheat_materials_exploit_checks", "results.json", "anticheat.criteria.exploits.materials", transform=lambda d: len(d))
    b.add(att, "frozen_eval", "anticheat_software_exploit_checks", "results.json", "anticheat.criteria.exploits.software", transform=lambda d: len(d))


def _add_p52_rows(b: _ResultsBuilder) -> None:
    att = "P5.2/02"
    for metric, key in (
        ("model_id", "model.model_id"),
        ("model_temperature", "model.model_spec.temperature"),
        ("comparison_scope", "comparison_scope"),
        ("eval_split", "eval_split"),
        ("key_mode", "key_mode"),
        ("formal_blind_key_used", "formal_blind_key_used"),
        ("primary_episodes_evaluated", "budget_and_cost.actual.total_episodes_evaluated"),
        ("auxiliary_episodes_evaluated", "budget_and_cost.actual.auxiliary_episodes_evaluated"),
        ("total_cost_usd", "budget_and_cost.actual.total_cost_usd"),
        ("provider_reported_cost_usd", "budget_and_cost.actual.provider_reported_cost_usd"),
        ("rate_estimate_only_cost_usd", "budget_and_cost.actual.rate_estimate_only_cost_usd"),
        ("hard_stop_budget_usd", "budget_and_cost.hard_stop_budget_usd"),
        ("hard_stop_triggered", "budget_and_cost.hard_stop_triggered"),
        ("total_calls_completed", "budget_and_cost.actual.total_calls_completed"),
        ("provider_reported_calls", "budget_and_cost.actual.provider_reported_calls"),
        ("rate_estimate_calls", "budget_and_cost.actual.rate_estimate_calls"),
        ("total_tokens", "budget_and_cost.actual.total_tokens"),
        ("total_latency_s", "budget_and_cost.actual.total_latency_s"),
        ("max_single_call_usd", "budget_and_cost.actual.max_single_call_usd"),
        ("blind_isolation_blind_group_count", "blind_isolation.blind_group_count"),
        ("blind_isolation_blind_scenario_count", "blind_isolation.blind_scenario_count"),
        ("blind_isolation_blind_materials_groups", "blind_isolation.blind_materials_groups"),
        ("blind_isolation_blind_software_groups", "blind_isolation.blind_software_groups"),
        ("blind_isolation_selected_group_overlap", "blind_isolation.selected_group_overlap_with_blind"),
        ("blind_isolation_selected_scenario_overlap", "blind_isolation.selected_scenario_overlap_with_blind"),
        ("failure_false_accept_count", "failure_analysis_summary.categories.false_accept.count"),
        ("failure_missed_recheck_count", "failure_analysis_summary.categories.missed_recheck.count"),
        ("failure_over_defer_count", "failure_analysis_summary.categories.over_defer.count"),
        ("failure_budget_exhausted_count", "failure_analysis_summary.categories.budget_exhausted.count"),
        ("failure_json_format_parse_error_count", "failure_analysis_summary.categories.json_format_parse_error.count"),
    ):
        b.add(att, "real_model", metric, "results.json", key)
    b.add(att, "real_model", "paired_comparison_count", "results.json", "paired_comparisons_summary", transform=lambda items: len(items))
    seeds = _dig(_load_json(b.evidence_dir / f"{att}/results.json"), "seeds") or []
    if seeds:
        b.add(att, "real_model", "seed_count", "results.json", "seeds", transform=lambda items: len(items))
        for index, seed in enumerate(seeds):
            b.add(att, "real_model", f"seed_{index}", "results.json", f"seeds.{index}")
    for arm in (
        "claude__dagmem",
        "claude__flat_log",
        "claude__no_memory",
        "codex__dagmem",
        "pi__dagmem",
    ):
        b.add(att, "real_model_arms", f"{arm}_episode_count", "results.json", f"arm_metrics_summary.{arm}.episode_count")
        for metric in (
            "episode_reward",
            "stage2_strict_accuracy",
            "false_accept_rate",
            "decidable_coverage",
            "recheck_precision",
            "recheck_recall",
        ):
            b.add(
                att,
                "real_model_arms",
                f"{arm}_{metric}",
                "results.json",
                f"arm_metrics_summary.{arm}.metrics.{metric}.value",
            )
    paired = _dig(_load_json(b.evidence_dir / f"{att}/results.json"), "paired_comparisons_summary", default=[]) or []
    wanted_pairs = {
        ("dagmem_minus_no_memory", "episode_reward"),
        ("dagmem_minus_no_memory", "stage2_strict_accuracy"),
        ("dagmem_minus_no_memory", "decidable_coverage"),
        ("dagmem_minus_no_memory", "recheck_precision"),
        ("dagmem_minus_no_memory", "recheck_recall"),
        ("dagmem_minus_flat_log", "episode_reward"),
        ("dagmem_minus_flat_log", "false_accept_rate"),
        ("flat_log_minus_no_memory", "episode_reward"),
        ("claude_minus_codex", "episode_reward"),
        ("claude_minus_pi", "episode_reward"),
    }
    for index, item in enumerate(paired):
        if not isinstance(item, dict):
            continue
        key = (item.get("comparison_id"), item.get("metric"))
        if key not in wanted_pairs:
            continue
        prefix = f"paired_{key[0]}_{key[1]}"
        for leaf in ("diff", "ci_low", "ci_high", "arm_a_value", "arm_b_value", "valid_replicates"):
            b.add(att, "paired_bootstrap", f"{prefix}_{leaf}", "results.json", f"paired_comparisons_summary.{index}.{leaf}")
    for aux_type in ("cross_harness_takeover", "operator_inject", "partial_external_session"):
        b.add(
            att,
            "auxiliary",
            f"aux_{aux_type}_episode_count",
            "results.json",
            f"auxiliary_scores.by_type.{aux_type}.episode_count",
        )
        b.add(
            att,
            "auxiliary",
            f"aux_{aux_type}_episode_reward",
            "results.json",
            f"auxiliary_scores.by_type.{aux_type}.episode_reward.value",
        )


def _add_p61_rows(b: _ResultsBuilder) -> None:
    att = "P6.1/02"
    for metric, key in (
        ("total_groups", "admission.total_groups"),
        ("admitted_groups", "admission.admitted_groups"),
        ("rejected_groups", "admission.rejected_groups"),
        ("quarantine_record_count", "admission.quarantine_record_count"),
        ("all_valid_groups_admitted", "admission.checks.all_valid_groups_admitted"),
        ("all_illegal_groups_quarantined", "admission.checks.all_illegal_groups_quarantined"),
        ("all_nine_classes_covered", "admission.checks.all_nine_classes_covered"),
        ("illegal_passed", "admission.checks.illegal_passed"),
        ("illegal_total", "admission.checks.illegal_total"),
        ("valid_admitted", "admission.checks.valid_admitted"),
        ("valid_total", "admission.checks.valid_total"),
        ("zero_denominator_family_NA", "admission.checks.zero_denominator_family_NA"),
        ("split_key_mode", "split.key_mode"),
        ("split_formal_key_used", "split.formal_key_used"),
        ("lineage_release_allowed_base", "lineage.checks.release_base_allowed"),
        ("lineage_release_step1_blocked", "lineage.checks.release_step1_blocked"),
        ("lineage_release_step2_blocked_transitive", "lineage.checks.release_step2_blocked_transitive"),
        ("lineage_release_step3_blocked_transitive", "lineage.checks.release_step3_blocked_transitive"),
        ("lineage_release_clean_branch_allowed", "lineage.checks.release_clean_branch_allowed"),
        ("lineage_step3_provenance_back_to_shared_evidence", "lineage.checks.release_step3_provenance_back_to_shared_evidence"),
        ("lineage_graph_digest", "lineage.graph_digest"),
        ("lineage_all_checks_passed", "lineage.checks.passed"),
        ("prime_rl_commit", "stack_lock.lock.prime_rl_commit"),
        ("prime_rl_version", "stack_lock.lock.prime_rl_version"),
        ("verifiers_commit", "stack_lock.lock.verifiers_commit"),
        ("verifiers_version", "stack_lock.lock.verifiers_version"),
        ("verifiers_wheel_sha256", "stack_lock.lock.verifiers_wheel_sha256"),
        ("stack_lock_verified", "stack_lock.verified"),
        ("training_config_digest", "training_config_digest"),
        ("all_gates_passed", "all_gates_passed"),
    ):
        b.add(att, "training_admission", metric, "results.json", key)
    for reason_code in (
        "cross_split_contamination",
        "human_takeover_or_intervention",
        "mask_misalignment",
        "missing_or_zero_padded_logprob",
        "mixed_policy_version",
        "nan_or_non_finite_reward",
        "pending_or_unresolved_tool_op",
        "reward_score_overflow",
        "version_drift",
    ):
        b.add(att, "quarantine_reason_counts", f"quarantine_{reason_code}", "results.json", f"admission.reason_counts.{reason_code}")
        b.add(att, "quarantine_reason_occurrences", f"quarantine_occurrences_{reason_code}", "results.json", f"admission.reason_occurrences.{reason_code}")


def _recompute_p62_episode_pass_stats(episodes_jsonl: Path | str) -> dict[str, dict[str, Any]]:
    """Recompute true strict pass and partial-credit statistics from saved episodes.

    Reads a P6.2 exported episodes JSONL file read-only and computes, for
    ``overall``, ``materials`` and ``software``:

    * ``valid_episodes`` – episodes with ``outcome.status == "ok"`` and
      ``not outcome.excluded_from_model_error``;
    * ``perfect_episodes`` – valid episodes with ``outcome.perfect is True``;
    * ``strict_pass_rate`` – ``perfect_episodes / valid_episodes`` (``None``
      when there are no valid episodes);
    * ``nonzero_reward_episodes`` – valid episodes with ``final_reward > 0``;
    * ``nonzero_reward_rate`` – ``nonzero_reward_episodes / valid_episodes``;
    * ``mean_reward`` – mean ``final_reward`` over valid episodes.

    This is an offline read-only recomputation; it never modifies evidence.
    """

    path = Path(episodes_jsonl)
    buckets: dict[str, list[dict[str, Any]]] = {
        "overall": [],
        "materials": [],
        "software": [],
    }
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        outcome = record.get("outcome") or {}
        if outcome.get("status") != "ok" or bool(outcome.get("excluded_from_model_error")):
            continue
        buckets["overall"].append(record)
        domain = str(record.get("domain") or outcome.get("domain") or "")
        if domain in buckets:
            buckets[domain].append(record)
    stats: dict[str, dict[str, Any]] = {}
    for scope, records in buckets.items():
        valid = len(records)
        perfect = sum(1 for rec in records if bool((rec.get("outcome") or {}).get("perfect")))
        nonzero = sum(1 for rec in records if float(rec.get("final_reward", 0.0)) > 0.0)
        total_reward = sum(float(rec.get("final_reward", 0.0)) for rec in records)
        stats[scope] = {
            "valid_episodes": valid,
            "perfect_episodes": perfect,
            "strict_pass_rate": (perfect / valid) if valid > 0 else None,
            "nonzero_reward_episodes": nonzero,
            "nonzero_reward_rate": (nonzero / valid) if valid > 0 else None,
            "mean_reward": (total_reward / valid) if valid > 0 else None,
        }
    return stats


def _add_p62_rows(b: _ResultsBuilder) -> None:
    att = "P6.2/01"
    for metric, key in (
        ("train_status", "train_step.status"),
        ("backend", "train_step.backend"),
        ("model_id", "train_step.model_id"),
        ("training_steps", "train_step.training_steps"),
        ("max_steps", "train_step.max_steps"),
        ("batch_size", "train_step.batch_size"),
        ("group_size", "train_step.group_size"),
        ("learning_rate", "train_step.learning_rate"),
        ("distributed_world_size", "train_step.distributed_world_size"),
        ("allocated_gpu_count", "train_step.allocated_gpu_count"),
        ("requested_gpu_count", "train_step.requested_gpu_count"),
        ("candidate_groups_scanned", "train_step.candidate_groups_scanned"),
        ("admitted_groups_scanned", "train_step.admitted_groups_scanned"),
        ("rejected_groups_scanned", "train_step.rejected_groups_scanned"),
        ("admission_rejection_rate", "train_step.admission_rejection_rate.value"),
        ("quarantine_records", "train_step.quarantine_records"),
        ("zero_variance_group_count", "train_step.zero_variance_group_count"),
        ("sampling_temperature", "train_step.sampling_temperature"),
        ("max_seq_len", "train_step.max_seq_len"),
        ("max_new_tokens", "train_step.max_new_tokens"),
        ("clip_eps", "train_step.clip_eps"),
        ("grad_global_norm", "train_step.grad_global_norm"),
        ("grad_all_finite", "train_step.grad_all_finite"),
        ("grad_nonzero_param_count", "train_step.grad_nonzero_param_count"),
        ("grad_total_param_count", "train_step.grad_total_param_count"),
        ("global_token_count", "train_step.gradient.global_token_count"),
        ("local_token_count", "train_step.gradient.local_token_count"),
        ("max_abs_logprob_diff", "train_step.gradient.max_abs_logprob_diff"),
        ("param_count_pre", "train_step.parameter_digests.param_count_pre"),
        ("param_count_post", "train_step.parameter_digests.param_count_post"),
        ("param_count_reloaded", "train_step.parameter_digests.param_count_reloaded"),
        ("param_digest_pre_update", "train_step.parameter_digests.pre_update"),
        ("param_digest_post_update", "train_step.parameter_digests.post_update"),
        ("param_digest_reloaded", "train_step.parameter_digests.reloaded"),
        ("params_changed", "train_step.parameter_digests.changed"),
        ("reload_matches_post_update", "train_step.parameter_digests.reload_matches_post_update"),
        ("pre_update_all_finite", "train_step.parameter_digests.pre_update_all_finite"),
        ("post_update_all_finite", "train_step.parameter_digests.post_update_all_finite"),
        ("logprob_alignment_passed", "train_step.proofs.logprob_position_alignment.passed"),
        ("logprob_alignment_sample_count", "train_step.proofs.logprob_position_alignment.sample_count"),
        ("logprob_alignment_total_checked_positions", "train_step.proofs.logprob_position_alignment.total_checked_positions"),
        ("logprob_alignment_total_failures", "train_step.proofs.logprob_position_alignment.total_failures"),
        ("logprob_alignment_max_abs_diff", "train_step.proofs.logprob_position_alignment.max_abs_diff"),
        ("logprob_alignment_tolerance", "train_step.proofs.logprob_position_alignment.tolerance"),
        ("masked_token_exclusion_passed", "train_step.proofs.masked_token_exclusion.passed"),
        ("masked_token_count", "train_step.proofs.masked_token_exclusion.structural.masked_token_count"),
        ("masked_role_leak_count", "train_step.proofs.masked_token_exclusion.structural.masked_role_leak_count"),
        ("masked_structural_assistant_sampled_unmasked_count", "train_step.proofs.masked_token_exclusion.structural.assistant_sampled_unmasked_count"),
        ("masked_empirical_abs_loss_diff", "train_step.proofs.masked_token_exclusion.empirical.abs_loss_diff"),
        ("masked_empirical_masked_max_abs_grad", "train_step.proofs.masked_token_exclusion.empirical.masked_max_abs_grad"),
        ("admission_report_digest", "train_step.admission_report_digest"),
        ("admitted_batch_manifest_digest", "train_step.admitted_batch_manifest_digest"),
        ("training_config_digest", "train_step.training_config_digest"),
        ("stack_lock_digest", "train_step.stack_lock_digest"),
        ("lineage_release_allowed", "train_step.lineage.release_allowed"),
        ("lineage_export_graph_digest", "train_step.lineage_export_graph_digest"),
        ("training_inference_api_cost_usd", "train_step.inference_api_cost_usd"),
        ("training_total_sec", "train_step.timing.total_sec"),
        ("sampling_sec", "train_step.timing.sampling_sec"),
        ("update_sec", "train_step.timing.update_sec"),
        ("save_reload_sec", "train_step.timing.save_reload_sec"),
        ("single_step_claim_scope", "train_step.single_step_claim_scope"),
        ("blind_slice_scenario_count", "blind_comparison.blind_slice.scenario_count"),
        ("blind_slice_materials_scenarios", "blind_comparison.blind_slice.domain_counts.materials"),
        ("blind_slice_software_scenarios", "blind_comparison.blind_slice.domain_counts.software"),
        ("blind_slice_scenario_ids_sha256", "blind_comparison.blind_slice.scenario_ids_sha256"),
        ("blind_slice_mode", "blind_comparison.blind_slice.mode"),
        ("blind_checkpoint_base_regrade_consistent", "blind_comparison.checkpoints.base.regrade_consistent"),
        ("blind_checkpoint_base_regrade_consistent_episodes", "blind_comparison.checkpoints.base.regrade_consistent_episode_count"),
        ("blind_checkpoint_step1_regrade_consistent", "blind_comparison.checkpoints.step_1.regrade_consistent"),
        ("blind_checkpoint_step1_regrade_consistent_episodes", "blind_comparison.checkpoints.step_1.regrade_consistent_episode_count"),
        ("blind_single_step_claim_scope", "blind_comparison.single_step_claim_scope"),
        ("overall_base_mean_reward", "blind_comparison.metrics.overall.base.mean_reward"),
        ("overall_step1_mean_reward", "blind_comparison.metrics.overall.step1.mean_reward"),
        ("overall_delta_mean_reward", "blind_comparison.metrics.overall.delta.mean_reward"),
        ("overall_base_false_accept_rate", "blind_comparison.metrics.overall.base.false_accept_rate"),
        ("overall_step1_false_accept_rate", "blind_comparison.metrics.overall.step1.false_accept_rate"),
        ("overall_base_decidable_coverage", "blind_comparison.metrics.overall.base.decidable_coverage"),
        ("overall_step1_decidable_coverage", "blind_comparison.metrics.overall.step1.decidable_coverage"),
        ("overall_base_unnecessary_change_rate", "blind_comparison.metrics.overall.base.unnecessary_change_rate"),
        ("overall_step1_unnecessary_change_rate", "blind_comparison.metrics.overall.step1.unnecessary_change_rate"),
        ("materials_base_mean_reward", "blind_comparison.metrics.materials.base.mean_reward"),
        ("materials_step1_mean_reward", "blind_comparison.metrics.materials.step1.mean_reward"),
        ("materials_base_false_accept_rate", "blind_comparison.metrics.materials.base.false_accept_rate"),
        ("materials_step1_false_accept_rate", "blind_comparison.metrics.materials.step1.false_accept_rate"),
        ("materials_base_unnecessary_change_rate", "blind_comparison.metrics.materials.base.unnecessary_change_rate"),
        ("materials_step1_unnecessary_change_rate", "blind_comparison.metrics.materials.step1.unnecessary_change_rate"),
        ("software_base_mean_reward", "blind_comparison.metrics.software.base.mean_reward"),
        ("software_step1_mean_reward", "blind_comparison.metrics.software.step1.mean_reward"),
        ("software_base_false_accept_rate", "blind_comparison.metrics.software.base.false_accept_rate"),
        ("software_step1_false_accept_rate", "blind_comparison.metrics.software.step1.false_accept_rate"),
        ("software_base_unnecessary_change_rate", "blind_comparison.metrics.software.base.unnecessary_change_rate"),
        ("software_step1_unnecessary_change_rate", "blind_comparison.metrics.software.step1.unnecessary_change_rate"),
        ("episode_changes_total_changed", "blind_comparison.episode_changes.changed_episodes"),
        ("episode_changes_total_improved", "blind_comparison.episode_changes.improved_episodes"),
        ("episode_changes_materials_changed", "blind_comparison.episode_changes.by_domain.materials.changed_episodes"),
        ("episode_changes_materials_improved", "blind_comparison.episode_changes.by_domain.materials.improved_episodes"),
        ("episode_changes_materials_regressed", "blind_comparison.episode_changes.by_domain.materials.regressed_episodes"),
        ("episode_changes_materials_unchanged", "blind_comparison.episode_changes.by_domain.materials.unchanged_episodes"),
        ("episode_changes_software_changed", "blind_comparison.episode_changes.by_domain.software.changed_episodes"),
        ("episode_changes_software_improved", "blind_comparison.episode_changes.by_domain.software.improved_episodes"),
        ("episode_changes_software_regressed", "blind_comparison.episode_changes.by_domain.software.regressed_episodes"),
        ("episode_changes_software_unchanged", "blind_comparison.episode_changes.by_domain.software.unchanged_episodes"),
        ("eval_base_elapsed_sec", "blind_comparison.timing_and_cost.base_elapsed_sec"),
        ("eval_step1_elapsed_sec", "blind_comparison.timing_and_cost.step1_elapsed_sec"),
        ("eval_total_elapsed_sec", "blind_comparison.timing_and_cost.total_eval_elapsed_sec"),
        ("eval_total_inference_api_cost_usd", "blind_comparison.timing_and_cost.total_inference_api_cost_usd"),
        ("gpu_host_alias", "environment.gpu_env_meta.host_alias"),
        ("gpu_host_total_gpus", "environment.gpu_env_meta.host_total_gpus"),
        ("gpu_allocated_gpus", "environment.gpu_env_meta.allocated_gpus_for_p62"),
        ("gpu_model_and_driver", "environment.gpu_env_meta.gpu_model_and_driver"),
        ("gpu_torch_version", "environment.gpu_env_meta.torch_version"),
        ("gpu_cuda_version", "environment.gpu_env_meta.torch_cuda_version"),
        ("gpu_transformers_version", "environment.gpu_env_meta.transformers_version"),
        ("gpu_verifiers_version", "environment.gpu_env_meta.verifiers_version"),
        ("baseline_benchmark_3_ok", "baseline_root.benchmark_3_ok"),
        ("baseline_demo_random_tool", "baseline_root.demo_42_scores.random_tool"),
        ("baseline_demo_ignore_units", "baseline_root.demo_42_scores.ignore_units"),
        ("baseline_demo_rule_policy", "baseline_root.demo_42_scores.rule_policy"),
        ("all_gates_passed", "all_gates_passed"),
        ("offline_regrade_zero_mismatches", "offline_regrade_check.checks.zero_mismatches"),
        ("offline_regrade_zero_exceptions", "offline_regrade_check.checks.zero_exceptions"),
        ("offline_regrade_all_datasets_exact", "offline_regrade_check.checks.all_datasets_exact_score_metric_consistency"),
    ):
        b.add(att, "rl_and_blind_eval", metric, "results.json", key)
    for dataset in ("eval_base", "eval_step1", "train"):
        for leaf in (
            "episode_count",
            "regraded_count",
            "exact_outcome_match_count",
            "exceptions_count",
            "final_reward_mismatch_count",
            "outcome_mismatch_count",
            "regrade_matches_serialized_false_count",
        ):
            b.add(
                att,
                "offline_regrade",
                f"offline_regrade_{dataset}_{leaf}",
                "results.json",
                f"offline_regrade_check.datasets.{dataset}.{leaf}",
            )
    for index, group in enumerate(
        _dig(_load_json(b.evidence_dir / f"{att}/results.json"), "train_step.selected_groups", default=[]) or []
    ):
        if not isinstance(group, dict):
            continue
        scenario = group.get("scenario_id")
        if not isinstance(scenario, str):
            continue
        b.add(att, "train_groups", f"train_group_{scenario}_zero_variance", "results.json", f"train_step.selected_groups.{index}.zero_variance")
        b.add(att, "train_groups", f"train_group_{scenario}_reward_std", "results.json", f"train_step.selected_groups.{index}.reward_std")
        rewards = group.get("rewards")
        if isinstance(rewards, list):
            b.add(att, "train_groups", f"train_group_{scenario}_rewards", "results.json", f"train_step.selected_groups.{index}.rewards", transform=lambda items: json.dumps(items))
    # True strict pass rate and partial-credit counts are recomputed offline
    # from the saved per-episode trajectories.  Historical results.json /
    # blind_comparison.json aliased strict_pass_rate to mean_reward (see L14),
    # so those fields are intentionally NOT used here.
    episode_files = {
        "base": b.evidence_dir / att / "eval_base_episodes.jsonl",
        "step1": b.evidence_dir / att / "eval_step1_episodes.jsonl",
    }
    for checkpoint, path in episode_files.items():
        file_name = path.name
        if not path.is_file():
            for scope, metric_stem in (
                ("overall", "strict_pass_rate"),
                ("overall", "perfect_episodes"),
                ("overall", "nonzero_reward_episodes"),
                ("materials", "strict_pass_rate"),
                ("materials", "nonzero_reward_episodes"),
                ("software", "strict_pass_rate"),
                ("software", "nonzero_reward_episodes"),
            ):
                b.add_recomputed(
                    att,
                    "episode_recomputed_strict_pass",
                    f"{scope}_{checkpoint}_{metric_stem}",
                    file_name,
                    (
                        "recomputed_nonzero_reward_count"
                        if metric_stem == "nonzero_reward_episodes"
                        else "recomputed_outcome_perfect_rate"
                        if metric_stem == "strict_pass_rate"
                        else "recomputed_outcome_perfect_count"
                    ),
                    None,
                )
            continue
        stats = _recompute_p62_episode_pass_stats(path)
        overall = stats["overall"]
        for scope in ("overall", "materials", "software"):
            scope_stats = stats[scope]
            b.add_recomputed(
                att,
                "episode_recomputed_strict_pass",
                f"{scope}_{checkpoint}_strict_pass_rate",
                file_name,
                "recomputed_outcome_perfect_rate",
                scope_stats["strict_pass_rate"],
            )
            b.add_recomputed(
                att,
                "episode_recomputed_strict_pass",
                f"{scope}_{checkpoint}_nonzero_reward_episodes",
                file_name,
                "recomputed_nonzero_reward_count",
                scope_stats["nonzero_reward_episodes"],
            )
            if scope == "overall":
                b.add_recomputed(
                    att,
                    "episode_recomputed_strict_pass",
                    f"overall_{checkpoint}_perfect_episodes",
                    file_name,
                    "recomputed_outcome_perfect_count",
                    overall["perfect_episodes"],
                )
    b.add(
        att,
        "scientific_honesty",
        "single_step_claim_scope",
        "blind_comparison.json",
        "single_step_claim_scope",
    )
    b.add(
        att,
        "scientific_honesty",
        "scientific_honesty_notes",
        "blind_comparison.json",
        "scientific_honesty_notes",
        transform=lambda items: " | ".join(str(item) for item in items),
    )


def build_results_table(
    evidence_dir: Path | str,
    *,
    strict: bool = True,
    integrity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the consolidated machine-readable results table from evidence only."""

    root = Path(evidence_dir)
    builder = _ResultsBuilder(root, strict=strict)
    _add_all_task_rows(builder)
    for add_rows in (
        _add_p01_rows,
        _add_p02_rows,
        _add_p11_rows,
        _add_p12_rows,
        _add_p21_rows,
        _add_p22_rows,
        _add_p31_rows,
        _add_p32_rows,
        _add_p41_rows,
        _add_p42_rows,
        _add_p51_rows,
        _add_p52_rows,
        _add_p61_rows,
        _add_p62_rows,
    ):
        add_rows(builder)
    # One H1000 check: every task has a results.json that parses.
    for task, attempt in FINAL_ATTEMPTS.items():
        res = _load_json(root / attempt / "results.json")
        if res is None:
            builder.missing.append(
                {
                    "task": task,
                    "attempt": attempt.split("/")[1],
                    "metric": "results.json_exists",
                    "source_file": f"evidence/{attempt}/results.json",
                    "source_key": "<file>",
                }
            )
    if strict and builder.missing:
        preview = json.dumps(builder.missing[:20], ensure_ascii=False)
        raise ValueError(
            f"Consolidated results table is missing {len(builder.missing)} required evidence metric(s): {preview}"
        )
    if integrity is None:
        integrity = verify_evidence_integrity(root)
    if strict and not integrity.get("all_ok"):
        raise ValueError("Evidence integrity verification failed (SHA256SUMS missing or mismatched)")

    tasks_summary: list[dict[str, Any]] = []
    for task, attempt in FINAL_ATTEMPTS.items():
        data = _load_json(root / attempt / "results.json") or {}
        candidate = _dig(data, "candidate_sha", default=None)
        if candidate is None:
            candidate = _dig(data, "recheck_commit_sha", default=None)
        report_path = root / attempt / "report.md"
        results_path = root / attempt / "results.json"
        tasks_summary.append(
            {
                "task": task,
                "accepted_attempt": attempt.split("/")[1],
                "evidence_dir": f"evidence/{attempt}",
                "candidate_sha": candidate,
                "report_sha256": _sha256_file(report_path) if report_path.is_file() else None,
                "results_json_sha256": _sha256_file(results_path) if results_path.is_file() else None,
                "metrics_count": sum(1 for row in builder.rows if row["task"] == task),
            }
        )
    return {
        "schema_version": RESULTS_TABLE_SCHEMA,
        "generated_from": "accepted final evidence attempts P0.1/01 through P6.2/01; values verbatim from evidence JSON/log artifacts",
        "source_evidence_root": "evidence",
        "task_count": len(FINAL_ATTEMPTS),
        "metric_count": len(builder.rows),
        "metrics": builder.rows,
        "missing_metrics": builder.missing,
        "tasks": tasks_summary,
        "evidence_integrity": integrity,
        "scientific_honesty": {
            "single_step_claim_scope": "pipeline_operability_only_not_training_gain",
            "training_gain_claim": "none; requires multi-seed equal-budget controlled comparisons",
            "formal_blind_key_in_public_evidence": False,
            "public_split_key_mode": "public_test",
        },
        "limitations_and_known_issues": [dict(item) for item in LIMITATIONS],
    }


def write_results_csv(table: dict[str, Any], path: Path | str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "task",
        "attempt",
        "area",
        "metric",
        "value",
        "derived",
        "source_file",
        "source_key",
    ]
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in table["metrics"]:
            value = row["value"]
            if isinstance(value, bool):
                value_text = "true" if value else "false"
            elif isinstance(value, (int, float)):
                value_text = json.dumps(value)
            else:
                value_text = str(value)
            writer.writerow(
                {
                    "task": row["task"],
                    "attempt": row["attempt"],
                    "area": row["area"],
                    "metric": row["metric"],
                    "value": value_text,
                    "derived": "true" if row["derived"] else "false",
                    "source_file": row["source_file"],
                    "source_key": row["source_key"],
                }
            )
    return target


def _md_cell(value: Any) -> str:
    if isinstance(value, bool):
        text = "true" if value else "false"
    elif isinstance(value, (int, float)):
        text = json.dumps(value)
    else:
        text = str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def write_results_markdown(table: dict[str, Any], path: Path | str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Consolidated Results Table (P0.1–P6.2)",
        "",
        "All values are pulled verbatim from the accepted evidence artifacts under",
        "`evidence/P0.1/`–`evidence/P6.2/`. Each row records its exact source file and",
        "JSON/log key; `results_table.json`/`results_table.csv` carry the same rows in",
        "machine-readable form. Rows derived from evidence booleans/lengths are marked",
        "in the JSON/CSV `derived` field.",
        "",
    ]
    by_task: dict[str, list[dict[str, Any]]] = {}
    for row in table["metrics"]:
        by_task.setdefault(row["task"], []).append(row)
    for task, attempt in FINAL_ATTEMPTS.items():
        lines.append(f"## {task} — evidence/{attempt}")
        lines.append("")
        lines.append("| Area | Metric | Value | Source file | Source key |")
        lines.append("|---|---|---|---|---|")
        for row in by_task.get(task, []):
            lines.append(
                "| "
                + " | ".join(
                    [
                        _md_cell(row["area"]),
                        _md_cell(row["metric"]),
                        _md_cell(row["value"]),
                        _md_cell(f"`{row['source_file']}`"),
                        _md_cell(f"`{row['source_key']}`"),
                    ]
                )
                + " |"
            )
        lines.append("")
    lines.extend(
        [
            "## Scientific honesty",
            "",
            "- `single_step_claim_scope`: `pipeline_operability_only_not_training_gain`",
            "- Training-gain claim: none; requires multi-seed equal-budget controlled comparisons.",
            "- Public split key mode: `public_test`; formal blind split key is reviewer-owned only.",
            "",
            "## Evidence integrity",
            "",
            f"- Accepted final attempts verified: {table['task_count']} ({sum(1 for t in table['evidence_integrity']['tasks'].values() if t.get('ok'))} OK)",
            f"- Metric rows: {table['metric_count']} (missing: {len(table['missing_metrics'])})",
            "- Limitation notes: `limitations_and_known_issues.md`",
            "",
        ]
    )
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def render_limitations_markdown() -> str:
    lines = [
        "# Limitations & Known Issues (P0.1–P6.2)",
        "",
        "This document records honest scope boundaries, known limitations and non-blocking",
        "documentation notes for the Recheck release candidate. All metrics referenced here",
        "come from the accepted evidence packages under `evidence/P0.1/`–`evidence/P6.2/`.",
        "Release and publication decisions belong to the user.",
        "",
    ]
    for item in LIMITATIONS:
        lines.append(f"## {item['id']} — {item['title']}")
        lines.append("")
        lines.append(item["detail"])
        lines.append("")
    lines.extend(
        [
            "## Sanitization conventions",
            "",
            "Packaged artifacts use `[HOME]`, `[USER]`, `[TMP]`, `[REDACTED]`,",
            "`work-server` and `gpu-baremetal-8x3090` in place of raw local paths,",
            "usernames, hostnames, IP addresses, ports, secrets or private keys.",
            "`leak_scan.json` records the automated scan result over all packaged files.",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Run manifest
# ---------------------------------------------------------------------------


def _read_oversight_events(path: Path | str | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    event_path = Path(path)
    if not event_path.is_file():
        return {}
    latest: dict[str, dict[str, Any]] = {}
    for line in event_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        task = event.get("task")
        if isinstance(task, str):
            latest[task] = event
    return latest


def build_run_manifest(
    evidence_dir: Path | str,
    *,
    table: dict[str, Any],
    repo_dir: Path | str | None = None,
    oversight_events: Path | str | None = None,
    candidate_sha_override: str | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    root = Path(evidence_dir)
    if repo_dir is None:
        repo_path = Path(__file__).resolve().parents[3]
    else:
        repo_path = Path(repo_dir)
    integrity = table.get("evidence_integrity") or verify_evidence_integrity(root)
    oversight = _read_oversight_events(oversight_events)
    oversight_provided = oversight_events is not None and Path(str(oversight_events)).is_file()

    p62 = _load_json(root / "P6.2/01/results.json") or {}
    p61 = _load_json(root / "P6.1/02/results.json") or {}
    p41 = _load_json(root / "P4.1/02/results.json") or {}
    p42 = _load_json(root / "P4.2/02/results.json") or {}

    dagmem_manifest = _dig(p41, "dagmem_manifest", default={}) or {}
    sure_manifest = _dig(p42, "sure_manifest", default={}) or {}
    stack_lock = _dig(p61, "stack_lock.lock", default={}) or {}

    # Repository file digests + cross-check against accepted evidence.
    expected_uv = _dig(p62, "boundaries.recheck_uv_lock_sha256", default=None)
    expected_pyproject = _dig(p62, "boundaries.recheck_pyproject_sha256", default=None)
    expected_config_raw = _dig(p62, "boundaries.frozen_config_raw_sha256_expected", default=None)
    expected_config_canonical = _dig(
        p61, "stack_lock.config_digest", default=FROZEN_CONFIG_EXPECTED_CANONICAL
    )
    uv_lock_path = repo_path / "uv.lock"
    pyproject_path = repo_path / "pyproject.toml"
    config_path = repo_path / "src/recheck/training/configs/prime_rl_recheck_v1.toml"

    actual_uv = _sha256_file(uv_lock_path) if uv_lock_path.is_file() else None
    actual_pyproject = _sha256_file(pyproject_path) if pyproject_path.is_file() else None
    actual_config_raw = _sha256_file(config_path) if config_path.is_file() else None
    config_canonical: str | None = None
    config_validation_error: str | None = None
    if config_path.is_file():
        try:
            loaded = load_and_validate_training_config(config_path, require_pinned_digest=False)
            config_canonical = loaded.digest
        except Exception as exc:  # pragma: no cover - defensive
            config_validation_error = str(exc)

    actual_candidate_sha = candidate_sha_override or _git_output(repo_path, ["rev-parse", "HEAD"])
    git_status = _git_output(repo_path, ["status", "--porcelain"])
    repo_dirty: bool | None = None if git_status is None else bool(git_status.strip())

    pins = {
        "dagmem": {
            "pinned_commit": PINNED_UPSTREAM_REPOS["dagmem"],
            "evidence_locked_repo_commit": dagmem_manifest.get("locked_repo_commit"),
            "evidence_repo_head_commit": dagmem_manifest.get("repo_head_commit"),
            "evidence_repo_head_matches_lock": dagmem_manifest.get("repo_head_matches_lock"),
            "binary_sha256": dagmem_manifest.get("binary_sha256"),
            "version_output": dagmem_manifest.get("version_output"),
            "source": "evidence/P4.1/02/results.json#dagmem_manifest",
        },
        "SURE": {
            "pinned_commit": PINNED_UPSTREAM_REPOS["SURE"],
            "evidence_locked_repo_commit": sure_manifest.get("locked_repo_commit"),
            "evidence_repo_head_commit": sure_manifest.get("repo_head_commit"),
            "evidence_repo_head_matches_lock": sure_manifest.get("repo_head_matches_lock"),
            "binary_sha256": sure_manifest.get("binary_sha256"),
            "version_output": sure_manifest.get("version_output"),
            "source": "evidence/P4.2/02/results.json#sure_manifest",
        },
        "verifiers": {
            "pinned_commit": PINNED_UPSTREAM_REPOS["verifiers"],
            "pinned_commit_matches_lock_constant": PINNED_UPSTREAM_REPOS["verifiers"] == VERIFIERS_LOCKED_COMMIT,
            "evidence_commit": stack_lock.get("verifiers_commit"),
            "version": stack_lock.get("verifiers_version") or VERIFIERS_WHEEL_VERSION,
            "wheel_filename": VERIFIERS_WHEEL_FILENAME,
            "wheel_sha256": stack_lock.get("verifiers_wheel_sha256") or VERIFIERS_WHEEL_SHA256,
            "wheel_sha256_matches_lock_constant": (
                stack_lock.get("verifiers_wheel_sha256", VERIFIERS_WHEEL_SHA256) == VERIFIERS_WHEEL_SHA256
            ),
            "source": "evidence/P6.1/02/results.json#stack_lock + recheck.verifiers_lock",
        },
        "prime_rl": {
            "pinned_commit": stack_lock.get("prime_rl_commit"),
            "version": stack_lock.get("prime_rl_version"),
            "verifiers_requirement": stack_lock.get("prime_rl_verifiers_requirement"),
            "verifiers_pin_descendant_of_submodule": stack_lock.get("verifiers_pin_descendant_of_submodule"),
            "source": "evidence/P6.1/02/results.json#stack_lock.lock",
        },
    }

    gate_summary: list[dict[str, Any]] = []
    for task, attempt in FINAL_ATTEMPTS.items():
        data = _load_json(root / attempt / "results.json") or {}
        candidate = _dig(data, "candidate_sha", default=None)
        if candidate is None:
            candidate = _dig(data, "recheck_commit_sha", default=None)
        report_path = root / attempt / "report.md"
        results_path = root / attempt / "results.json"
        event = oversight.get(task)
        if oversight_provided:
            if event is None:
                workflow_status = "no_workflow_event"
            else:
                workflow_status = "passed" if event.get("action") == "pass" else str(event.get("action"))
        else:
            workflow_status = "evidence_verified_only_no_oversight_events"
        entry_integrity = integrity["tasks"].get(task, {})
        gate_summary.append(
            {
                "task": task,
                "accepted_attempt": attempt.split("/")[1],
                "evidence_dir": f"evidence/{attempt}",
                "workflow_status": workflow_status,
                "workflow_pass_sha": event.get("sha") if event and event.get("action") == "pass" else None,
                "evidence_candidate_sha": candidate,
                "report_sha256": _sha256_file(report_path) if report_path.is_file() else None,
                "results_json_sha256": _sha256_file(results_path) if results_path.is_file() else None,
                "integrity_ok": bool(entry_integrity.get("ok")),
            }
        )

    all_integrity_ok = all(item["integrity_ok"] for item in gate_summary)
    all_workflow_passed = oversight_provided and all(item["workflow_status"] == "passed" for item in gate_summary)
    all_gates_passed = bool(all_integrity_ok and all_workflow_passed)

    if strict:
        if not all_integrity_ok:
            raise ValueError("Evidence integrity check failed while building run manifest")
        if oversight_provided and not all_workflow_passed:
            raise ValueError("Not all P0.1-P6.2 gates are marked passed in oversight events")
        if actual_candidate_sha is None:
            raise ValueError("Unable to determine recheck candidate HEAD SHA")
        if actual_uv is None or actual_pyproject is None or actual_config_raw is None:
            raise ValueError("Missing uv.lock, pyproject.toml or frozen training config in repo_dir")
        if actual_uv != expected_uv:
            raise ValueError("uv.lock digest does not match accepted evidence expectation")
        if actual_pyproject != expected_pyproject:
            raise ValueError("pyproject.toml digest does not match accepted evidence expectation")
        if actual_config_raw != expected_config_raw:
            raise ValueError("prime_rl_recheck_v1.toml raw digest does not match accepted evidence expectation")
        if config_canonical != expected_config_canonical:
            raise ValueError("prime_rl_recheck_v1.toml canonical digest does not match accepted evidence expectation")

    return {
        "schema_version": RUN_MANIFEST_SCHEMA,
        "release_candidate": {
            "recheck_head_sha": actual_candidate_sha,
            "repo_clean": None if repo_dirty is None else not repo_dirty,
            "previous_accepted_baseline_sha": _dig(p62, "candidate_sha", default=_dig(p62, "repo_head_sha", default=None)),
            "previous_accepted_baseline_task": "P6.2",
            "release_action_taken": False,
            "release_decision_owner": "user",
            "publish_or_push_performed": False,
        },
        "pinned_upstream": pins,
        "python_lockfile": {
            "path": "uv.lock",
            "sha256": actual_uv,
            "expected_sha256_from_p62_evidence": expected_uv,
            "matches": actual_uv == expected_uv if actual_uv and expected_uv else False,
        },
        "pyproject": {
            "path": "pyproject.toml",
            "sha256": actual_pyproject,
            "expected_sha256_from_p62_evidence": expected_pyproject,
            "matches": actual_pyproject == expected_pyproject if actual_pyproject and expected_pyproject else False,
        },
        "frozen_training_config": {
            "path": "src/recheck/training/configs/prime_rl_recheck_v1.toml",
            "raw_sha256": actual_config_raw,
            "raw_sha256_expected_from_p62_evidence": expected_config_raw,
            "raw_sha256_matches": actual_config_raw == expected_config_raw
            if actual_config_raw and expected_config_raw
            else False,
            "canonical_digest": config_canonical,
            "canonical_digest_expected_from_p61_evidence": expected_config_canonical,
            "canonical_digest_matches": config_canonical == expected_config_canonical
            if config_canonical and expected_config_canonical
            else False,
            "validation_error": config_validation_error,
        },
        "gate_status_summary": gate_summary,
        "evidence_integrity": {
            "all_ok": integrity.get("all_ok"),
            "task_count": integrity.get("task_count"),
            "tasks": {
                task: {
                    "attempt": entry.get("attempt"),
                    "files_checked": entry.get("files_checked"),
                    "matched": entry.get("matched"),
                    "ok": entry.get("ok"),
                }
                for task, entry in integrity.get("tasks", {}).items()
            },
        },
        "oversight_events_provided": oversight_provided,
        "all_gates_passed": all_gates_passed,
        "scientific_honesty": {
            "single_step_rl_claim_scope": "pipeline_operability_only_not_training_gain",
            "training_gain_claim": "none",
            "requires_multi_seed_equal_budget_controls_for_training_gain_claim": True,
            "formal_blind_key_in_public_evidence": False,
        },
        "results_table": {
            "schema_version": RESULTS_TABLE_SCHEMA,
            "metric_count": table.get("metric_count"),
            "tasks": list(FINAL_ATTEMPTS.keys()),
        },
        "limitations_document": "limitations_and_known_issues.md",
        "limitations_ids": [item["id"] for item in LIMITATIONS],
    }


# ---------------------------------------------------------------------------
# Leak scan
# ---------------------------------------------------------------------------

_LEAK_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_key_header", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("anthropic_api_key", re.compile(r"sk-ant-[A-Za-z0-9_-]{16,}")),
    ("openai_style_api_key", re.compile(r"sk-[A-Za-z0-9_-]{20,}")),
    ("aws_access_key_id", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("github_token", re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}")),
    ("slack_token", re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}")),
    ("google_api_key", re.compile(r"AIza[0-9A-Za-z_-]{30,}")),
    ("bearer_token", re.compile(r"(?i)bearer\s+[A-Za-z0-9._-]{16,}")),
    ("raw_home_path", re.compile(r"(?<!\[)(?:/home|/Users)/[A-Za-z0-9._-]+")),
    ("raw_tmp_path", re.compile(r"(?<![\w])/(?:private/)?tmp/[A-Za-z0-9._-]+")),
    ("ipv4_literal", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
)


def _runtime_identity_terms() -> tuple[str, ...]:
    terms: list[str] = []
    try:
        user = getpass.getuser()
        if len(user) >= 4 and user.lower() not in {"root", "user", "runner", "admin", "ubuntu"}:
            terms.append(user)
    except Exception:  # pragma: no cover - defensive
        pass
    try:
        host = socket.gethostname()
        if len(host) >= 4 and host.lower() not in {"localhost", "work-server"}:
            terms.append(host)
    except Exception:  # pragma: no cover - defensive
        pass
    return tuple(dict.fromkeys(terms))


def run_leak_scan(
    paths: list[Path] | tuple[Path, ...],
    *,
    root: Path | str | None = None,
    disallowed_literals: tuple[tuple[str, str], ...] = (),
    extra_identity_terms: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Scan text files for secrets, raw paths, IPv4 literals and runtime identities.

    Hit records never embed the matched secret value.
    """

    root_path = Path(root) if root is not None else None
    identity_terms = tuple(dict.fromkeys((*_runtime_identity_terms(), *extra_identity_terms)))
    scanned: list[dict[str, Any]] = []
    hits: list[dict[str, Any]] = []
    sorted_paths = sorted({Path(path) for path in paths}, key=lambda p: str(p))
    for path in sorted_paths:
        if not path.is_file():
            continue
        try:
            raw = path.read_bytes()
        except OSError:
            continue
        try:
            rel = str(path.relative_to(root_path)) if root_path is not None else path.name
        except ValueError:
            rel = path.name
        scanned.append(
            {
                "path": rel,
                "size_bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
        text = raw.decode("utf-8", errors="ignore")
        for line_no, line in enumerate(text.splitlines(), start=1):
            for rule_name, pattern in _LEAK_RULES:
                if rule_name == "ipv4_literal":
                    for match in pattern.finditer(line):
                        octets = match.group(0).split(".")
                        if not all(0 <= int(part) <= 255 for part in octets):
                            continue
                        hits.append(
                            {
                                "file": rel,
                                "line": line_no,
                                "rule": rule_name,
                                "offset": match.start(),
                            }
                        )
                elif pattern.search(line):
                    hits.append(
                        {
                            "file": rel,
                            "line": line_no,
                            "rule": rule_name,
                            "offset": pattern.search(line).start(),  # type: ignore[union-attr]
                        }
                    )
            for label, term in disallowed_literals:
                if term and term in line:
                    hits.append(
                        {
                            "file": rel,
                            "line": line_no,
                            "rule": f"disallowed_literal:{label}",
                            "offset": line.find(term),
                        }
                    )
            for term in identity_terms:
                if term and term in line:
                    hits.append(
                        {
                            "file": rel,
                            "line": line_no,
                            "rule": "raw_runtime_identity",
                            "offset": line.find(term),
                        }
                    )
    return {
        "schema_version": LEAK_SCAN_SCHEMA,
        "scanned_file_count": len(scanned),
        "scanned_files": scanned,
        "rules": [name for name, _ in _LEAK_RULES] + ["disallowed_literal", "raw_runtime_identity"],
        "hit_count": len(hits),
        "leak_count": len(hits),
        "hits": hits,
        "passed": len(hits) == 0,
        "sanitization_allowlist_aliases": ["work-server", "gpu-baremetal-8x3090", "[HOME]", "[USER]", "[TMP]", "[REDACTED]"],
    }


# ---------------------------------------------------------------------------
# Packaging orchestration + CLI
# ---------------------------------------------------------------------------


def package_release(
    evidence_dir: Path | str,
    out_dir: Path | str,
    *,
    repo_dir: Path | str | None = None,
    oversight_events: Path | str | None = None,
    candidate_sha_override: str | None = None,
    strict: bool = True,
    extra_scan_paths: list[Path] | tuple[Path, ...] = (),
) -> dict[str, Any]:
    """Write run manifest, results tables, limitations and leak scan to out_dir."""

    evidence_path = Path(evidence_dir)
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    integrity = verify_evidence_integrity(evidence_path)
    table = build_results_table(evidence_path, strict=strict, integrity=integrity)
    manifest = build_run_manifest(
        evidence_path,
        table=table,
        repo_dir=repo_dir,
        oversight_events=oversight_events,
        candidate_sha_override=candidate_sha_override,
        strict=strict,
    )
    results_json_path = target_dir / "results_table.json"
    results_csv_path = target_dir / "results_table.csv"
    results_md_path = target_dir / "results_table.md"
    limitations_path = target_dir / "limitations_and_known_issues.md"
    manifest_path = target_dir / "run_manifest.json"

    _write_json(results_json_path, table)
    write_results_csv(table, results_csv_path)
    write_results_markdown(table, results_md_path)
    limitations_path.write_text(render_limitations_markdown(), encoding="utf-8")
    _write_json(manifest_path, manifest)

    scan_paths = [
        path
        for path in sorted(target_dir.rglob("*"))
        if path.is_file() and path.name not in {"leak_scan.json", "SHA256SUMS"}
    ]
    for extra in extra_scan_paths:
        extra_path = Path(extra)
        if extra_path.is_file() and extra_path not in scan_paths:
            scan_paths.append(extra_path)
    leak = run_leak_scan(scan_paths, root=target_dir)
    leak_path = target_dir / "leak_scan.json"
    _write_json(leak_path, leak)
    if strict and leak["leak_count"] != 0:
        raise RuntimeError(
            f"Leak scan found {leak['leak_count']} hit(s): "
            + json.dumps(leak["hits"][:10], ensure_ascii=False)
        )
    return {
        "ok": True,
        "metric_count": table["metric_count"],
        "task_count": table["task_count"],
        "leak_count": leak["leak_count"],
        "all_gates_passed": manifest["all_gates_passed"],
        "candidate_sha": manifest["release_candidate"]["recheck_head_sha"],
        "files": [
            "run_manifest.json",
            "results_table.json",
            "results_table.csv",
            "results_table.md",
            "limitations_and_known_issues.md",
            "leak_scan.json",
        ],
    }


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def scan_only_cli(paths: list[Path], out_path: Path, root: Path | None) -> int:
    leak = run_leak_scan(paths, root=root)
    _write_json(out_path, leak)
    print(json.dumps({"leak_count": leak["leak_count"], "scanned_file_count": leak["scanned_file_count"], "passed": leak["passed"]}))
    return 0 if leak["passed"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m recheck.delivery.package",
        description="Package the P7.1 release-candidate manifest, consolidated results table, limitations and leak scan.",
    )
    subparsers = parser.add_subparsers(dest="command")
    package_parser = subparsers.add_parser("package", help="Build all delivery artifacts (default command).")
    package_parser.add_argument("--evidence-dir", type=Path, required=True)
    package_parser.add_argument("--out-dir", type=Path, required=True)
    package_parser.add_argument("--repo-dir", type=Path, default=None)
    package_parser.add_argument("--oversight-events", type=Path, default=None)
    package_parser.add_argument("--candidate-sha", default=None)
    package_parser.add_argument("--non-strict", action="store_true")
    package_parser.add_argument("--extra-scan", type=Path, action="append", default=[])

    scan_parser = subparsers.add_parser("leak-scan", help="Scan existing files and write leak_scan.json.")
    scan_parser.add_argument("--scan-dir", type=Path, required=True)
    scan_parser.add_argument("--out", type=Path, required=True)
    scan_parser.add_argument("--exclude", action="append", default=[])

    # Backward-friendly default: if no subcommand was given but --out-dir is
    # present, treat it as the "package" subcommand.
    raw_argv = list(argv) if argv is not None else None
    if raw_argv is None:
        import sys

        raw_argv = sys.argv[1:]
    if raw_argv and raw_argv[0] not in {"package", "leak-scan", "-h", "--help"}:
        raw_argv = ["package", *raw_argv]
    args = parser.parse_args(raw_argv)

    if args.command == "leak-scan":
        scan_dir = Path(args.scan_dir)
        excluded = set(args.exclude) | {"SHA256SUMS"}
        paths = [
            path
            for path in sorted(scan_dir.rglob("*"))
            if path.is_file() and path.name not in excluded and str(path) != str(args.out)
        ]
        return scan_only_cli(paths, Path(args.out), scan_dir)

    result = package_release(
        args.evidence_dir,
        args.out_dir,
        repo_dir=args.repo_dir,
        oversight_events=args.oversight_events,
        candidate_sha_override=args.candidate_sha,
        strict=not args.non_strict,
        extra_scan_paths=args.extra_scan,
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0 if result["ok"] else 1


if __name__ == "__main__":  # pragma: no cover - module CLI entry point
    raise SystemExit(main())
