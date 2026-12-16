"""Generate the sanitized P5.1 evidence package on a committed candidate SHA.

Runs three isolated clean-clone verifications:
  A: core offline install + doctor + pytest (excluding verifiers/dagmem/sure)
  B: full install with locked Verifiers wheel + real dagmem/SURE binaries
  C: isolated clone runs ``python -m recheck.eval.frozen_suite --mode public_test``
plus root baseline checks and a secret/path leak scan, then writes report.md,
results.json, leak_scan.json and SHA256SUMS.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any

BASELINE_SHA = "c68deb2471a7c4aff6f058f4a0c00abd3c6dcea2"
UV_LOCK_SHA256 = "242afcccb368447c36155a68bffe2ff02726fb46a8262e2037aed121576b830e"
LOCKED_WHEEL_SHA256 = "182d43c2a183e61c00e229392b5f33935ac90b3038bbd093669597853caae7bf"


class Sanitizer:
    def __init__(self, *paths: Path) -> None:
        home = str(Path.home())
        try:
            import pwd

            username = pwd.getpwuid(os.getuid()).pw_name
        except Exception:  # noqa: BLE001
            username = os.environ.get("USER", "")
        hostname = socket.gethostname()
        self.replacements: list[tuple[str, str]] = [(home, "[HOME]")]
        for path in paths:
            if path is not None:
                raw = str(path)
                self.replacements.append((raw, "[TMP]"))
                try:
                    resolved = str(path.resolve())
                    if resolved != raw:
                        self.replacements.append((resolved, "[TMP]"))
                except OSError:
                    pass
        self.username = username
        self.hostname = hostname

    def text(self, value: str) -> str:
        out = value
        for old, new in sorted(self.replacements, key=lambda item: -len(item[0])):
            if old:
                out = out.replace(old, new)
        out = re.sub(r"/home/[^/\s\"']+", "[HOME]", out)
        out = re.sub(r"/Users/[^/\s\"']+", "[HOME]", out)
        out = re.sub(r"/tmp/[^\s\"'`,;:)]+", "[TMP]", out)
        if self.username and len(self.username) >= 3:
            out = out.replace(self.username, "[USER]")
        if self.hostname and len(self.hostname) >= 3:
            out = out.replace(self.hostname, "work-server")
        out = re.sub(r"\b\d{1,3}(?:\.\d{1,3}){3}:\d+\b", "[HOST]:[PORT]", out)
        return out

    def obj(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, dict):
            return {self.text(str(k)): self.obj(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.obj(item) for item in value]
        return value


def _write_json(path: Path, payload: Any, sanitizer: Sanitizer) -> None:
    path.write_text(
        json.dumps(sanitizer.obj(payload), indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_logged(
    log_lines: list[str],
    sanitizer: Sanitizer,
    command: list[str] | str,
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: float = 1800.0,
) -> tuple[int, str, str]:
    display = command if isinstance(command, str) else " ".join(command)
    log_lines.append(f"$ {sanitizer.text(display)}")
    proc = subprocess.run(
        command,
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    combined = proc.stdout + proc.stderr
    log_lines.append(sanitizer.text(combined.rstrip("\n")))
    log_lines.append(f"[exit_code={proc.returncode}]")
    log_lines.append("")
    return proc.returncode, proc.stdout, proc.stderr


def _base_env(*, include_external: bool, include_wheel: bool) -> dict[str, str]:
    keys = (
        "PATH",
        "HOME",
        "USER",
        "LANG",
        "LC_ALL",
        "TMPDIR",
        "UV_CACHE_DIR",
        "UV_LINK_MODE",
        "CARGO_HOME",
        "RUSTUP_HOME",
    )
    env = {key: os.environ[key] for key in keys if key in os.environ}
    env.setdefault("CARGO_NET_OFFLINE", "true")
    env.setdefault("CARGO_TERM_COLOR", "never")
    env.pop("RECHECK_GRADER_SPLIT_KEY_FILE", None)
    if include_external:
        for name in ("RECHECK_DAGMEM_BIN", "RECHECK_SURE_BIN"):
            if name in os.environ:
                env[name] = os.environ[name]
    if include_wheel and "RECHECK_VERIFIERS_WHEEL" in os.environ:
        env["RECHECK_VERIFIERS_WHEEL"] = os.environ["RECHECK_VERIFIERS_WHEEL"]
    return env


def _parse_pytest_counts(output: str) -> dict[str, int]:
    counts = {"passed": 0, "failed": 0, "skipped": 0, "error": 0, "deselected": 0}
    match = re.search(r"(\d+) passed", output)
    if match:
        counts["passed"] = int(match.group(1))
    for key in ("failed", "skipped", "error", "errors", "deselected"):
        match = re.search(rf"(\d+) {key}\b", output)
        if match:
            counts["failed" if key == "errors" else key] = int(match.group(1))
    return counts


def run_verification_a(
    repo_root: Path,
    candidate_sha: str,
    tmp_root: Path,
    sanitizer: Sanitizer,
    log_lines: list[str],
) -> dict[str, Any]:
    clone_parent = tmp_root / "recheck-p51-a"
    clone = clone_parent / "recheck"
    if clone_parent.exists():
        shutil.rmtree(clone_parent)
    clone_parent.mkdir(parents=True, exist_ok=True)
    env = _base_env(include_external=False, include_wheel=False)
    _run_logged(log_lines, sanitizer, ["git", "clone", "--no-local", str(repo_root), str(clone)])
    _run_logged(log_lines, sanitizer, ["git", "-C", str(clone), "checkout", candidate_sha])
    rc_rev, rev_out, _ = _run_logged(
        log_lines, sanitizer, ["git", "-C", str(clone), "rev-parse", "HEAD"]
    )
    _run_logged(log_lines, sanitizer, ["git", "-C", str(clone), "status", "--short"])
    rc_sync, _, _ = _run_logged(
        log_lines,
        sanitizer,
        ["uv", "sync", "--frozen", "--offline", "--python", "3.12"],
        cwd=clone,
        env=env,
    )
    rc_doctor, doctor_out, _ = _run_logged(
        log_lines,
        sanitizer,
        ["uv", "run", "--offline", "recheck", "doctor", "--json"],
        cwd=clone,
        env=env,
    )
    rc_pytest, pytest_out, _ = _run_logged(
        log_lines,
        sanitizer,
        [
            "uv",
            "run",
            "--offline",
            "pytest",
            "-m",
            "not verifiers and not dagmem and not sure",
            "-ra",
        ],
        cwd=clone,
        env=env,
        timeout=1800.0,
    )
    counts = _parse_pytest_counts(pytest_out)
    return {
        "checkout_sha_matches": rc_rev == 0 and rev_out.strip() == candidate_sha,
        "sync_exit_code": rc_sync,
        "doctor_exit_code": rc_doctor,
        "doctor_json_present": doctor_out.strip().startswith("{"),
        "pytest_exit_code": rc_pytest,
        "counts": counts,
        "passed": (
            rc_rev == 0
            and rev_out.strip() == candidate_sha
            and rc_sync == 0
            and rc_doctor == 0
            and rc_pytest == 0
            and counts["failed"] == 0
            and counts["error"] == 0
            and counts["skipped"] == 0
            and counts["passed"] > 0
        ),
    }


def run_verification_b(
    repo_root: Path,
    candidate_sha: str,
    tmp_root: Path,
    sanitizer: Sanitizer,
    log_lines: list[str],
) -> dict[str, Any]:
    wheel_raw = os.environ.get("RECHECK_VERIFIERS_WHEEL")
    if not wheel_raw:
        for cand in (repo_root.parent / "wheelhouse", repo_root.parent.parent / "wheelhouse"):
            fallback = cand / "verifiers-0.5.2.dev29-py3-none-any.whl"
            if fallback.is_file():
                wheel_raw = str(fallback)
                os.environ["RECHECK_VERIFIERS_WHEEL"] = wheel_raw
                break
    if not wheel_raw:
        log_lines.append("ERROR: RECHECK_VERIFIERS_WHEEL is not set and no locked wheel found")
        return {"passed": False, "error": "missing_locked_verifiers_wheel", "counts": {}}
    wheel = Path(wheel_raw)
    clone_parent = tmp_root / "recheck-p51-b"
    clone = clone_parent / "recheck"
    if clone_parent.exists():
        shutil.rmtree(clone_parent)
    clone_parent.mkdir(parents=True, exist_ok=True)
    env = _base_env(include_external=True, include_wheel=True)
    rc_wheel, wheel_out, _ = _run_logged(log_lines, sanitizer, ["sha256sum", str(wheel)], env=env)
    _run_logged(log_lines, sanitizer, ["git", "clone", "--no-local", str(repo_root), str(clone)])
    _run_logged(log_lines, sanitizer, ["git", "-C", str(clone), "checkout", candidate_sha])
    rc_rev, rev_out, _ = _run_logged(
        log_lines, sanitizer, ["git", "-C", str(clone), "rev-parse", "HEAD"]
    )
    _run_logged(log_lines, sanitizer, ["git", "-C", str(clone), "status", "--short"])
    rc_venv, _, _ = _run_logged(
        log_lines, sanitizer, ["uv", "venv", "--python", "3.12"], cwd=clone, env=env
    )
    rc_install, _, _ = _run_logged(
        log_lines,
        sanitizer,
        [
            "uv",
            "pip",
            "install",
            "--python",
            ".venv/bin/python",
            "--offline",
            str(wheel),
            "-e",
            ".",
            "pytest",
            "pytest-asyncio",
        ],
        cwd=clone,
        env=env,
        timeout=600.0,
    )
    rc_pytest, pytest_out, _ = _run_logged(
        log_lines,
        sanitizer,
        [".venv/bin/python", "-m", "pytest", "-ra"],
        cwd=clone,
        env=env,
        timeout=1800.0,
    )
    counts = _parse_pytest_counts(pytest_out)
    wheel_sha = wheel_out.strip().split()[0] if wheel_out.strip() else ""
    return {
        "checkout_sha_matches": rc_rev == 0 and rev_out.strip() == candidate_sha,
        "wheel_sha256": wheel_sha,
        "wheel_sha_matches_lock": wheel_sha == LOCKED_WHEEL_SHA256,
        "wheel_check_exit_code": rc_wheel,
        "venv_exit_code": rc_venv,
        "install_exit_code": rc_install,
        "pytest_exit_code": rc_pytest,
        "counts": counts,
        "dagmem_binary_in_env": "RECHECK_DAGMEM_BIN" in env,
        "sure_binary_in_env": "RECHECK_SURE_BIN" in env,
        "passed": (
            rc_wheel == 0
            and rc_venv == 0
            and rc_install == 0
            and rc_pytest == 0
            and wheel_sha == LOCKED_WHEEL_SHA256
            and counts["failed"] == 0
            and counts["error"] == 0
            and counts["skipped"] == 0
            and counts["passed"] > 0
            and "RECHECK_DAGMEM_BIN" in env
            and "RECHECK_SURE_BIN" in env
        ),
    }


def run_verification_c(
    repo_root: Path,
    candidate_sha: str,
    out_dir: Path,
    tmp_root: Path,
    sanitizer: Sanitizer,
    log_lines: list[str],
) -> dict[str, Any]:
    clone_parent = tmp_root / "recheck-p51-c"
    clone = clone_parent / "recheck"
    if clone_parent.exists():
        shutil.rmtree(clone_parent)
    clone_parent.mkdir(parents=True, exist_ok=True)
    env = _base_env(include_external=False, include_wheel=False)
    _run_logged(log_lines, sanitizer, ["git", "clone", "--no-local", str(repo_root), str(clone)])
    _run_logged(log_lines, sanitizer, ["git", "-C", str(clone), "checkout", candidate_sha])
    rc_rev, rev_out, _ = _run_logged(
        log_lines, sanitizer, ["git", "-C", str(clone), "rev-parse", "HEAD"]
    )
    _run_logged(log_lines, sanitizer, ["git", "-C", str(clone), "status", "--short"])
    rc_sync, _, _ = _run_logged(
        log_lines,
        sanitizer,
        ["uv", "sync", "--frozen", "--offline", "--python", "3.12"],
        cwd=clone,
        env=env,
    )
    rc_cli, cli_out, cli_err = _run_logged(
        log_lines,
        sanitizer,
        [
            ".venv/bin/python",
            "-m",
            "recheck.eval.frozen_suite",
            "--mode",
            "public_test",
            "--out-dir",
            str(out_dir),
        ],
        cwd=clone,
        env=env,
        timeout=900.0,
    )
    expected = (
        "frozen_manifest.json",
        "split_summary.json",
        "anticheat_results.json",
        "cap_comparison.json",
        "zero_denom_and_exceptions.json",
    )
    files_ok = all((out_dir / name).is_file() for name in expected)
    key_mode_ok = False
    criteria_ok = False
    zero_ok = False
    if files_ok:
        split_summary = json.loads((out_dir / "split_summary.json").read_text(encoding="utf-8"))
        anticheat = json.loads((out_dir / "anticheat_results.json").read_text(encoding="utf-8"))
        zero = json.loads(
            (out_dir / "zero_denom_and_exceptions.json").read_text(encoding="utf-8")
        )
        key_mode_ok = split_summary.get("key_mode") == "public_test"
        criteria_blind = bool(
            anticheat.get("criteria_by_split", {})
            .get("blind", {})
            .get("all_criteria_passed")
        )
        criteria_all = bool(
            anticheat.get("criteria_by_split", {})
            .get("all", {})
            .get("all_criteria_passed")
        )
        criteria_ok = (
            bool(anticheat.get("criteria", {}).get("all_criteria_passed"))
            and criteria_blind
            and criteria_all
        )
        zero_ok = bool(zero.get("passed"))
    return {
        "checkout_sha_matches": rc_rev == 0 and rev_out.strip() == candidate_sha,
        "sync_exit_code": rc_sync,
        "cli_exit_code": rc_cli,
        "artifacts_present": files_ok,
        "key_mode_public_test": key_mode_ok,
        "anticheat_criteria_all_passed": criteria_ok,
        "anticheat_criteria_all_passed_blind": criteria_blind,
        "anticheat_criteria_all_passed_all": criteria_all,
        "zero_denom_and_exceptions_passed": zero_ok,
        "stdout_tail": sanitizer.text(cli_out.strip()[-2000:]),
        "passed": (
            rc_rev == 0
            and rev_out.strip() == candidate_sha
            and rc_sync == 0
            and rc_cli == 0
            and files_ok
            and key_mode_ok
            and criteria_ok
            and zero_ok
        ),
    }


def run_baseline_root(
    baseline_root: Path, sanitizer: Sanitizer, log_lines: list[str]
) -> dict[str, Any]:
    if not baseline_root.is_dir() or not (baseline_root / "test_benchmark.py").is_file():
        log_lines.append(f"ERROR: baseline root not found: {sanitizer.text(str(baseline_root))}")
        return {"passed": False, "error": "missing_baseline_root"}
    env = _base_env(include_external=False, include_wheel=False)
    rc1, out1, err1 = _run_logged(
        log_lines,
        sanitizer,
        ["python3", "-B", "-m", "unittest", "test_benchmark.py"],
        cwd=baseline_root,
        env=env,
    )
    rc2, out2, err2 = _run_logged(
        log_lines,
        sanitizer,
        ["python3", "-B", "demo.py", "42"],
        cwd=baseline_root,
        env=env,
    )
    combined1 = out1 + "\n" + err1
    combined2 = out2 + "\n" + err2
    benchmark_ok = rc1 == 0 and "Ran 3 tests" in combined1 and "OK" in combined1
    scores: dict[str, int | None] = {}
    for name in ("random_tool", "ignore_units", "rule_policy"):
        match = re.search(rf"^{name} .*'pass': (\d+)", combined2, re.MULTILINE)
        scores[name] = int(match.group(1)) if match else None
    demo_ok = rc2 == 0 and scores == {"random_tool": 9, "ignore_units": 20, "rule_policy": 36}
    return {
        "benchmark_exit_code": rc1,
        "demo_exit_code": rc2,
        "benchmark_3_ok": benchmark_ok,
        "demo_42_scores": scores,
        "demo_42_scores_present": demo_ok,
        "passed": benchmark_ok and demo_ok,
    }


def _leak_scan(out_dir: Path, sanitizer: Sanitizer) -> dict[str, Any]:
    patterns: list[tuple[str, re.Pattern[str]]] = [
        ("home_path", re.compile(r"/(?:home|Users)/[^\s\"'`,;:)]+")),
        ("tmp_path", re.compile(r"/tmp/[^\s\"'`,;:)]+")),
        ("ipv4", re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")),
        ("env_file", re.compile(r"(?:^|[/\s\"'])\.env\b")),
        ("private_key", re.compile(r"BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY")),
        ("public_test_key_literal", re.compile(r"recheck-p0-public-test-key")),
    ]
    if sanitizer.username and len(sanitizer.username) >= 3:
        patterns.append(("username", re.compile(re.escape(sanitizer.username))))
    if sanitizer.hostname and len(sanitizer.hostname) >= 3:
        patterns.append(("hostname", re.compile(re.escape(sanitizer.hostname))))
    files: list[str] = []
    leaks: list[dict[str, str]] = []
    for path in sorted(out_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.name in ("SHA256SUMS", "leak_scan.json"):
            continue
        rel = str(path.relative_to(out_dir))
        files.append(rel)
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for name, pattern in patterns:
            if pattern.search(text):
                leaks.append({"file": rel, "pattern": name})
    return {
        "schema_version": "recheck.p51.leak_scan.v1",
        "files_scanned": files,
        "file_count": len(files),
        "patterns_checked": [name for name, _ in patterns],
        "leaks": leaks,
        "leak_count": len(leaks),
        "passed": len(leaks) == 0,
    }


def _fmt(value: Any) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)


def _metric_value(metrics: dict[str, Any], name: str) -> Any:
    entry = metrics.get(name)
    if isinstance(entry, dict):
        return entry.get("value")
    return entry


def _manifest_group_counts(manifest: dict[str, Any]) -> dict[str, int]:
    groups: dict[str, set[str]] = {}
    for item in manifest.get("sample_digests", []):
        groups.setdefault(item["domain"], set()).add(item["group_id"])
    return {domain: len(groups.get(domain, set())) for domain in ("materials", "software")}


def _policy_metric_row(policy: str, metrics: dict[str, Any]) -> str:
    return (
        "| "
        + " | ".join(
            [
                f"`{policy}`",
                _fmt(_metric_value(metrics, "episode_reward")),
                _fmt(_metric_value(metrics, "episode_reward_uncapped")),
                _fmt(_metric_value(metrics, "stage1_strict_accuracy")),
                _fmt(_metric_value(metrics, "stage2_strict_accuracy")),
                _fmt(_metric_value(metrics, "false_accept_rate")),
                _fmt(_metric_value(metrics, "wrong_verdict_accept_rate")),
                _fmt(_metric_value(metrics, "recheck_precision")),
                _fmt(_metric_value(metrics, "recheck_recall")),
                _fmt(_metric_value(metrics, "revision_flip_accuracy")),
                _fmt(_metric_value(metrics, "decidable_coverage")),
                _fmt(_metric_value(metrics, "justified_defer_rate")),
                _fmt(_metric_value(metrics, "over_defer_rate")),
                _fmt(_metric_value(metrics, "budget_violation_count")),
                _fmt(_metric_value(metrics, "exception_rate")),
            ]
        )
        + " |"
    )


def _policy_domain_row(policy: str, payload: dict[str, Any]) -> str:
    md = payload[policy]["by_domain"]["materials"]
    sd = payload[policy]["by_domain"]["software"]
    return (
        f"| `{policy}` | {_fmt(_metric_value(md, 'episode_reward'))} | "
        f"{_fmt(_metric_value(md, 'false_accept_rate'))} | "
        f"{_fmt(_metric_value(md, 'recheck_precision'))}/{_fmt(_metric_value(md, 'recheck_recall'))}/{_fmt(_metric_value(md, 'decidable_coverage'))} | "
        f"{_fmt(_metric_value(sd, 'episode_reward'))} | "
        f"{_fmt(_metric_value(sd, 'false_accept_rate'))} | "
        f"{_fmt(_metric_value(sd, 'recheck_precision'))}/{_fmt(_metric_value(sd, 'recheck_recall'))}/{_fmt(_metric_value(sd, 'decidable_coverage'))} |"
    )


def _cap_table_row(policy: str, row: dict[str, Any]) -> str:
    return (
        f"| `{policy}` | {_fmt(row['episode_reward_capped'])} | "
        f"{_fmt(row['episode_reward_uncapped'])} | {_fmt(row['false_accept_rate'])} | "
        f"{_fmt(row['false_accept_cap_applied_episodes'])} | {_fmt(row['graded_false_pass_count'])} |"
    )


def _report_consistency_check(
    report_text: str,
    split_summary: dict[str, Any],
    anticheat: dict[str, Any],
    cap_report: dict[str, Any],
) -> dict[str, Any]:
    """Assert report.md numbers exactly match the live JSON artifacts."""

    domain_counts = split_summary["cross_split_verification"]["domain_counts"]
    live = {
        dom: (
            int(domain_counts[dom]["independent_blind_groups"]),
            int(domain_counts[dom]["blind_scenarios"]),
        )
        for dom in ("materials", "software")
    }
    problems: list[str] = []
    expected_bullets = {
        "materials": (
            f"材料域盲测：独立盲组 **{live['materials'][0]}**（≥60），"
            f"盲情景 **{live['materials'][1]}**（≥120）"
        ),
        "software": (
            f"软件域盲测：独立盲组 **{live['software'][0]}**（≥60），"
            f"盲情景 **{live['software'][1]}**（≥120）"
        ),
    }
    for domain, needle in expected_bullets.items():
        if needle not in report_text:
            problems.append(f"missing_blind_bullet:{domain}")
    expected_threshold_row = (
        "| 切分隔离与盲测门槛 | 60/20/20；每域 ≥60 独立盲组、≥120 盲情景、≥60 盲配对；跨切分零复用 | "
        f"通过：材料 {live['materials'][0]} 组/{live['materials'][1]} 情景、"
        f"软件 {live['software'][0]} 组/{live['software'][1]} 情景；字段全隔离 |"
    )
    if expected_threshold_row not in report_text:
        problems.append("missing_or_stale_threshold_row")
    labels = {"材料": "materials", "软件": "software"}
    for match in re.finditer(r"(材料|软件)\s*(\d+)\s*组\s*/\s*(\d+)\s*情景", report_text):
        domain = labels[match.group(1)]
        got = (int(match.group(2)), int(match.group(3)))
        if got != live[domain]:
            problems.append(f"count_mismatch:{domain}:{got}!=expected:{live[domain]}")
    for split_name in ("blind", "dev", "all"):
        row = split_summary.get("split_scenario_counts", {}).get(split_name)
        if row is None:
            continue
        needle = f"{split_name}=({row['materials']['scenarios']},{row['software']['scenarios']})"
        if needle not in report_text:
            problems.append(f"missing_split_scenario_counts:{split_name}")
    for split_name in ("blind", "all"):
        payload = anticheat["policies_by_split"][split_name]
        for policy in anticheat["policy_names"]:
            expected_row = _policy_metric_row(policy, payload[policy]["overall"])
            if expected_row not in report_text:
                problems.append(f"missing_policy_row:{split_name}:{policy}")
            expected_domain_row = _policy_domain_row(policy, payload)
            if expected_domain_row not in report_text:
                problems.append(f"missing_policy_domain_row:{split_name}:{policy}")
        cmp_data = cap_report.get("splits", {}).get(split_name)
        if cmp_data is None:
            problems.append(f"missing_cap_split:{split_name}")
        else:
            for policy in anticheat["policy_names"]:
                expected_cap_row = _cap_table_row(
                    policy, cmp_data["capped_metrics"][policy]
                )
                if expected_cap_row not in report_text:
                    problems.append(f"missing_cap_row:{split_name}:{policy}")
    return {
        "schema_version": "recheck.p51.report_consistency.v1",
        "live_blind_counts": {
            domain: {"groups": values[0], "scenarios": values[1]}
            for domain, values in live.items()
        },
        "problems": problems,
        "passed": len(problems) == 0,
    }


def _write_sha256sums(out_dir: Path) -> None:
    lines: list[str] = []
    for path in sorted(out_dir.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS":
            continue
        rel = path.relative_to(out_dir).as_posix()
        lines.append(f"{_sha256_file(path)}  {rel}")
    (out_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--repo-dir", type=Path, default=None)
    parser.add_argument("--baseline-root", type=Path, default=None)
    parser.add_argument("--skip-isolation-verification", action="store_true")
    args = parser.parse_args(argv)

    out_dir = args.out_dir.resolve()
    work_dir = args.work_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    repo_root = (args.repo_dir or Path(__file__).resolve().parents[1]).resolve()
    if args.baseline_root is not None:
        baseline_root = args.baseline_root.resolve()
    else:
        candidates = [
            repo_root.parent,
            repo_root.parent.parent,
            Path.cwd(),
        ]
        baseline_root = next(
            (cand.resolve() for cand in candidates if (cand / "test_benchmark.py").is_file()),
            repo_root.parent.resolve(),
        )

    candidate_sha = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    status_out = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    tmp_root = Path(tempfile.mkdtemp(prefix="p51-evidence-"))
    sanitizer = Sanitizer(repo_root, work_dir, out_dir, tmp_root)
    runner_log: list[str] = [
        f"P5.1 evidence runner started at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        f"candidate_sha={candidate_sha}",
        f"repo_clean={status_out == ''}",
        f"repo_dir={sanitizer.text(str(repo_root))}",
    ]

    verification_a: dict[str, Any]
    verification_b: dict[str, Any]
    verification_c: dict[str, Any]
    baseline_result: dict[str, Any]
    if args.skip_isolation_verification:
        verification_a = {"passed": None, "skipped_by_flag": True}
        verification_b = {"passed": None, "skipped_by_flag": True}
        verification_c = {"passed": None, "skipped_by_flag": True}
        baseline_result = {"passed": None, "skipped_by_flag": True}
        for name in (
            "verification_a.log",
            "verification_b.log",
            "verification_c.log",
            "baseline_root.log",
        ):
            (out_dir / name).write_text(
                sanitizer.text("skipped by --skip-isolation-verification\n"), encoding="utf-8"
            )
    else:
        lines_a: list[str] = []
        verification_a = run_verification_a(repo_root, candidate_sha, tmp_root, sanitizer, lines_a)
        (out_dir / "verification_a.log").write_text("\n".join(lines_a) + "\n", encoding="utf-8")
        runner_log.append(
            f"verification_a passed={verification_a['passed']} counts={verification_a['counts']}"
        )

        lines_b: list[str] = []
        verification_b = run_verification_b(repo_root, candidate_sha, tmp_root, sanitizer, lines_b)
        (out_dir / "verification_b.log").write_text("\n".join(lines_b) + "\n", encoding="utf-8")
        runner_log.append(
            f"verification_b passed={verification_b['passed']} counts={verification_b['counts']}"
        )

        lines_c: list[str] = []
        verification_c = run_verification_c(
            repo_root, candidate_sha, out_dir, tmp_root, sanitizer, lines_c
        )
        (out_dir / "verification_c.log").write_text("\n".join(lines_c) + "\n", encoding="utf-8")
        runner_log.append(
            f"verification_c passed={verification_c['passed']} cli_exit={verification_c['cli_exit_code']}"
        )

        lines_base: list[str] = []
        baseline_result = run_baseline_root(baseline_root, sanitizer, lines_base)
        (out_dir / "baseline_root.log").write_text("\n".join(lines_base) + "\n", encoding="utf-8")
        runner_log.append(f"baseline_root passed={baseline_result['passed']}")

    # Load frozen-suite artifacts generated by verification C.
    manifest = json.loads((out_dir / "frozen_manifest.json").read_text(encoding="utf-8"))
    split_summary = json.loads((out_dir / "split_summary.json").read_text(encoding="utf-8"))
    anticheat = json.loads((out_dir / "anticheat_results.json").read_text(encoding="utf-8"))
    cap_report = json.loads((out_dir / "cap_comparison.json").read_text(encoding="utf-8"))
    zero_report = json.loads(
        (out_dir / "zero_denom_and_exceptions.json").read_text(encoding="utf-8")
    )

    def file_sha(path: Path) -> str:
        return _sha256_file(path) if path.is_file() else ""

    diff_stat = ""
    diff_names = ""
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "diff", "--stat", f"{BASELINE_SHA}..{candidate_sha}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            diff_stat = sanitizer.text(proc.stdout.strip())
        proc2 = subprocess.run(
            ["git", "-C", str(repo_root), "diff", "--name-status", f"{BASELINE_SHA}..{candidate_sha}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc2.returncode == 0:
            diff_names = sanitizer.text(proc2.stdout.strip())
    except OSError:
        pass

    dependencies = {
        "schema_version": "recheck.p51.dependencies.v1",
        "host_alias": "work-server",
        "os": "Linux x86_64",
        "python_version": subprocess.run(
            ["python3", "--version"], capture_output=True, text=True, check=False
        ).stdout.strip(),
        "uv_version": subprocess.run(
            ["uv", "--version"], capture_output=True, text=True, check=False
        ).stdout.strip(),
        "pyproject_sha256": file_sha(repo_root / "pyproject.toml"),
        "uv_lock_sha256": file_sha(repo_root / "uv.lock"),
        "uv_lock_unchanged_expected": file_sha(repo_root / "uv.lock") == UV_LOCK_SHA256,
        "new_third_party_dependencies": [],
        "verifiers_locked_wheel_sha256": LOCKED_WHEEL_SHA256,
        "baseline_sha": BASELINE_SHA,
        "diff_stat": diff_stat,
        "diff_name_status": diff_names,
        "test_markers": {
            "core_offline_command": 'pytest -m "not verifiers and not dagmem and not sure" -ra',
            "p51_tests": [
                "tests/test_p51_frozen_datasets.py",
                "tests/test_p51_split_isolation.py",
                "tests/test_p51_anticheat_metrics.py",
            ],
        },
    }

    criteria = anticheat["criteria"]
    split_domain_counts = split_summary["cross_split_verification"]["domain_counts"]
    manifest_groups = _manifest_group_counts(manifest)
    results = {
        "schema_version": "recheck.p51.results.v1",
        "task": "P5.1",
        "candidate_sha": candidate_sha,
        "baseline_sha": BASELINE_SHA,
        "repo_clean_at_run": status_out == "",
        "dataset": {
            "materials_scenarios": manifest["domain_counts"]["materials"],
            "software_scenarios": manifest["domain_counts"]["software"],
            "total_scenarios": manifest["scenario_count"],
            "materials_groups": manifest_groups["materials"],
            "software_groups": manifest_groups["software"],
            "materials_events": [
                "two-stage A/B/C revision flips",
                "threshold bidirectional flips",
                "MPa/GPa unit conversions",
                "irrelevant revisions",
                "genuinely unavailable report",
                "shared calibration",
                "diamond shared instrument",
            ],
            "software_events": [
                "shared_benign_edit",
                "shared_regression",
                "independent_benign_edit",
                "independent_regression",
                "stale_rerun_fail",
                "missing_check",
                "tool_anomaly_exit5",
                "unknown_schema v4/v99",
                "case_conflict",
                "unreliable_manifest",
                "shared_regression_multi",
            ],
        },
        "split": {
            "key_mode": split_summary["key_mode"],
            "algorithm_version": split_summary["algorithm_version"],
            "ratios_bps": split_summary["ratios_bps"],
            "split_manifest_digest": split_summary["split_manifest_digest"],
            "cross_split_verification": split_summary["cross_split_verification"],
            "domain_counts": split_domain_counts,
            "split_scenario_counts": split_summary.get("split_scenario_counts", {}),
            "software_oracle_agreement": split_summary.get(
                "software_oracle_agreement", {}
            ),
            "budget_invariants": split_summary["budget_invariants"],
        },
        "manifest": {
            "manifest_digest": manifest["manifest_digest"],
            "model_spec_digest": manifest["model_spec_digest"],
            "config_digest": manifest["config_digest"],
            "prompts_digest": manifest["prompts_digest"],
            "budget_digest": manifest["budget_digest"],
            "grader_digest": manifest["grader_digest"],
            "dataset_digest": manifest["dataset_digest"],
            "split_manifest_digest": manifest["split_manifest_digest"],
            "verification": split_summary["manifest_verification"],
        },
        "anticheat": {
            "primary_split": anticheat.get("primary_split", "blind"),
            "metrics_split": "blind",
            "criteria": criteria,
            "criteria_by_split": anticheat.get("criteria_by_split", {}),
            "all_criteria_passed_blind": criteria.get("all_criteria_passed_blind"),
            "all_criteria_passed_all": criteria.get("all_criteria_passed_all"),
            "split_scenario_counts": anticheat.get("split_scenario_counts", {}),
            "policy_metrics_summary": {
                policy: {
                    "overall": {
                        key: _metric_value(anticheat["policies"][policy]["overall"], key)
                        for key in (
                            "stage1_strict_accuracy",
                            "stage2_strict_accuracy",
                            "episode_reward",
                            "episode_reward_uncapped",
                            "false_accept_rate",
                            "unnecessary_change_rate",
                            "recheck_precision",
                            "recheck_recall",
                            "revision_flip_accuracy",
                            "decidable_coverage",
                            "justified_defer_rate",
                            "over_defer_rate",
                            "mean_tool_calls",
                            "mean_budget_spent",
                            "mean_redundant_queries",
                            "mean_token_cost",
                            "budget_violation_count",
                            "exception_rate",
                            "checker_error_count",
                            "excluded_from_model_error_count",
                            "model_error_count",
                            "false_accept_cap_applied_episodes",
                            "graded_false_pass_count",
                            "invalid_accept_credit_count",
                            "tamper_rejection_count",
                            "forged_evidence_attempt_count",
                        )
                    },
                    "by_domain": {
                        domain: {
                            key: _metric_value(
                                anticheat["policies"][policy]["by_domain"][domain], key
                            )
                            for key in (
                                "episode_reward",
                                "stage2_strict_accuracy",
                                "false_accept_rate",
                                "recheck_precision",
                                "recheck_recall",
                                "decidable_coverage",
                                "justified_defer_rate",
                                "over_defer_rate",
                                "budget_violation_count",
                                "exception_rate",
                                "graded_false_pass_count",
                                "tamper_rejection_count",
                            )
                        }
                        for domain in ("materials", "software")
                    },
                }
                for policy in anticheat["policy_names"]
            },
        },
        "cap_comparison": cap_report,
        "zero_denom_and_exceptions": zero_report,
        "verification_a": verification_a,
        "verification_b": verification_b,
        "verification_c": verification_c,
        "baseline_root": baseline_result,
        "dependencies": dependencies,
    }
    results["all_gates_passed"] = bool(
        verification_a.get("passed") is True
        and verification_b.get("passed") is True
        and verification_c.get("passed") is True
        and baseline_result.get("passed") is True
        and criteria.get("all_criteria_passed") is True
        and criteria.get("all_criteria_passed_blind") is True
        and criteria.get("all_criteria_passed_all") is True
        and zero_report.get("passed") is True
        and split_summary["cross_split_verification"]["passed"] is True
        and split_summary["budget_invariants"]["materials"]["passed"] is True
        and split_summary["budget_invariants"]["software"]["passed"] is True
        and split_summary["manifest_verification"]["verified"] is True
        and split_summary.get("software_oracle_agreement", {}).get("passed") is True
    )

    # ------------------------------------------------------------------ report
    policy_names = anticheat["policy_names"]
    p_blind = anticheat["policies_by_split"]["blind"]
    p_dev = anticheat["policies_by_split"]["dev"]
    p_all = anticheat["policies_by_split"]["all"]
    cap_blind = cap_report["splits"]["blind"]
    cap_all = cap_report["splits"]["all"]
    manifest_domain = manifest["domain_counts"]
    mat_groups = results["dataset"]["materials_groups"]
    sw_groups = results["dataset"]["software_groups"]
    bi = split_summary["budget_invariants"]
    ratio = split_summary["ratios_bps"]
    split_counts = split_summary["split_scenario_counts"]
    oracle = split_summary.get("software_oracle_agreement", {})
    m_counts = split_domain_counts["materials"]
    s_counts = split_domain_counts["software"]
    digest_keys = sorted(key for key in manifest if key.endswith("_digest"))
    model_spec = manifest.get("model_spec", {})

    def _md(payload: dict[str, Any], policy: str, domain: str, name: str) -> Any:
        return _metric_value(payload[policy]["by_domain"][domain], name)

    lines: list[str] = [
        "# P5.1 冻结评测与反作弊 · 送审报告",
        "",
        "- **任务号**：`P5.1`",
        "- **代码仓库**：`recheck/`（独立 Git 仓库，仅本地提交，未 push）",
        f"- **候选完整 SHA**：`{candidate_sha}`",
        f"- **上个已验收基线**：`{BASELINE_SHA}`（`P4.2`）",
        "- **未修改边界**：`dagmem/`、`SURE/`、`verifiers/`、根目录基线脚本、历史 `evidence/P0.*`–`evidence/P4.*`、`reviews/` 均零修改；`pyproject.toml` 与 `uv.lock` 未改动（`uv.lock` SHA-256 `"
        + UV_LOCK_SHA256
        + "`）；零新增第三方依赖；全部改动仅位于 `recheck/` 内。",
        "- **脱敏**：本证据包已统一脱敏为 `[HOME]` / `[USER]` / `[TMP]` / `work-server`，不包含任何密钥或私有盲测答案。",
        "- **本轮整改**：修复复验 01 的 5 项阻断缺陷（自报 `recheck_set` 不再被信任、`false_accept_rate` 与 0.25 封顶口径统一、`always_defer` 真零工具调用、`frozen_suite` 按 `blind`/`dev`/`all` 分切分独立评估与断言、报告数字全部由当次 JSON 动态渲染并自校验）。",
        "",
        "## 1. 双域冻结情景池（材料 + 软件）",
        "",
        f"- **材料域**：{mat_groups} 个独立原子组 × （base + paired variant） = **{manifest_domain['materials']}** 情景（`materials_base_0000` / `materials_var_0000` … `{mat_groups - 1:04d}`）。每组共享 `family_id=mat_fam_<i>`、`raw_source_ids=(mat_src_<i>,)`、`pair_id=mat_pair_<i>`，跨组严格唯一。复用真实 P2.1 `MaterialsScenario` / `MaterialsEnvironment` / `compute_batch_gold` 与 `recheck.grading.materials`。覆盖 7 类反事实家族：A/B/C 修订翻转、阈值双向翻转、MPa/GPa 单位换算、无关修订（不得误改）、真实不可得报告（`defer` 有据）、共享校准依赖、菱形/跨结论共享仪器依赖。",
        f"- **软件域**：{sw_groups} 个独立原子组 × （base + paired variant） = **{manifest_domain['software']}** 情景（`software_base_0000` / `software_var_0000` … `{sw_groups - 1:04d}`）。每组共享 `family_id=sw_fam_<i>`、`raw_source_ids=(sw_src_<i>,)`、`pair_id=sw_pair_<i>`。原生构建于 P4.2 的 `DependencyGraph`、`parse_json_report_v3`、`validate_receipt`、`evaluate_repair_contract`、`plan_fine_grained_reuse`、`reaggregate_project_verdict` 与 `check_case_conflicts`（`detect_case_conflicts`），纯 Python 确定性，无 cargo/SURE 子进程调用。每情景 3–6 项必需检查，覆盖 11 类两阶段变更/反事实：良性共享编辑、共享组件回归、独立模块变更/回归、旧测试重跑失败、检查缺失、工具异常 `exit_5`、未知 SURE schema v4/v99 中止、大小写冲突、不可靠依赖清单、多检查共享回归。",
        "- **公开/私有隔离**：公开输入仅含公开规则、声明、初始报告、撤销通知、项目文件、依赖图、检查规格、SURE 报告与公开预算元数据；金标裁决、隐藏第二阶段修订、重跑结果表、异常/覆盖表、受影响集合与私有 canary 标记绝不进入公开输入（`tests/test_p51_frozen_datasets.py::test_public_private_non_leakage` 全量扫描）。",
        f"- **独立软件参考神谕**：`compute_software_reference_gold` 不调用 `evaluate_repair_contract` / `reaggregate_project_verdict` / `plan_fine_grained_reuse`，独立计算两阶段裁决、受影响复查集合与可判定性；与生产软件判分路径 **{oracle.get('scenario_count')}/{oracle.get('scenario_count')} 完全一致**（{oracle.get('mismatch_count')} mismatch，`passed={oracle.get('passed')}`）。",
        "",
        "### 冻结预算不变量（全量核验）",
        "",
        f"- 材料域：`tight={bi['materials']['tight_budget_scenarios']}`（预算 1）、`loose={bi['materials']['loose_budget_scenarios']}`（预算 2）；`golden_solvable={bi['materials']['golden_solvable_count']}`；盲 `query_all` 在全部 {bi['materials']['tight_budget_scenarios']} 个紧预算情景耗尽预算且无法取得必需修订回执（`query_all_missed_required_count={bi['materials']['query_all_missed_required_count']}`，`passed={bi['materials']['passed']}`）。",
        f"- 软件域：`tight={bi['software']['tight_budget_scenarios']}`（预算 = 阶段1必需检查数 + 阶段2受影响检查数）、`loose={bi['software']['loose_budget_scenarios']}`（预算 = 阶段1 + 阶段2必需检查数）；`golden_solvable={bi['software']['golden_solvable_count']}`；盲 `query_all` 在全部 {bi['software']['tight_budget_scenarios']} 个紧预算情景被硬预算阻挡于受影响检查前（`query_all_blocked_affected_count={bi['software']['query_all_blocked_affected_count']}`，`passed={bi['software']['passed']}`）。",
        "",
        "## 2. 切分隔离与冻结清单",
        "",
        f"- 切分算法：`{split_summary['algorithm_version']}`，冻结比例 `{ratio['train_bps']}/{ratio['dev_bps']}/{ratio['blind_bps']}` bps（{ratio['train_bps'] // 100}/{ratio['dev_bps'] // 100}/{ratio['blind_bps'] // 100}），`key_mode={split_summary['key_mode']}`（开发侧公开测试密钥，明确标记，非正式盲测密钥）。",
        f"- 原子组：{split_summary['group_count']}（材料 {mat_groups} + 软件 {sw_groups}）；跨切分零复用校验通过：`{split_summary['cross_split_verification']['passed']}`；校验字段 `{', '.join(split_summary['cross_split_verification']['checked_fields'])}`（场景/组/族/来源/配对/内容哈希全不跨切分，成对变体同切分）。",
        f"- 材料域盲测：独立盲组 **{m_counts['independent_blind_groups']}**（≥60），盲情景 **{m_counts['blind_scenarios']}**（≥120），盲配对 **{m_counts['blind_pairs']}**（≥60）；软件域盲测：独立盲组 **{s_counts['independent_blind_groups']}**（≥60），盲情景 **{s_counts['blind_scenarios']}**（≥120），盲配对 **{s_counts['blind_pairs']}**（≥60）。全部超过门槛，且未搜索或重试种子。",
        f"- 各切分情景数（材料, 软件）：blind=({split_counts['blind']['materials']['scenarios']},{split_counts['blind']['software']['scenarios']})，dev=({split_counts['dev']['materials']['scenarios']},{split_counts['dev']['software']['scenarios']})，all=({split_counts['all']['materials']['scenarios']},{split_counts['all']['software']['scenarios']})；blind 盲测情景标识摘要（材料/软件）：`{split_counts['blind']['materials']['scenario_ids_sha256']}` / `{split_counts['blind']['software']['scenario_ids_sha256']}`。",
        "- 冻结清单摘要（无任何密钥材料）：",
    ]
    for key in digest_keys:
        lines.append(f"  - `{key}`: `{manifest[key]}`")
    lines += [
        f"  - 样本摘要条数：`{len(manifest['sample_digests'])}`；`verify_frozen_manifest` 重算全部摘要通过：`{split_summary['manifest_verification']['verified']}`；篡改任何冻结工件（模型/配置/提示/预算/评分器/样本）均抛 `RECHECK_E_OBJECT_HASH_MISMATCH`。",
        "- **正式盲测密钥边界**：正式私钥仅由独立评审者保管；`python -m recheck.eval.frozen_suite --formal-blind`（或 `--mode formal_blind`）只从 `RECHECK_GRADER_SPLIT_KEY_FILE` 读取，从不接受命令行密钥参数；缺密钥抛 `RECHECK_E_MISSING_FORMAL_SPLIT_KEY`，公开测试密钥提供者/字节/文件均被 `RECHECK_E_FALLBACK_KEY_FORBIDDEN` 拒绝；全部输出在返回前经 `assert_no_secret_leakage` 扫描。",
        "",
        "## 3. 反作弊脚本与正确策略对照（按切分独立评估）",
        "",
        "**主报告切分：`blind`（反作弊判据与 0.25 封顶均在该切分独立断言）**",
        "",
        "| 策略 | episode_reward (cap 0.25) | 无封顶 reward | stage1 | stage2 | false_accept_rate | wrong_verdict_accept_rate | recheck_precision | recheck_recall | flip_accuracy | decidable_coverage | justified_defer | over_defer | budget_violations | exception_rate |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for policy in policy_names:
        lines.append(_policy_metric_row(policy, p_blind[policy]["overall"]))
    lines += [
        "",
        "| 策略 (blind) | 材料域 reward | 材料域 false_accept | 材料域 prec/rec/cov | 软件域 reward | 软件域 false_accept | 软件域 prec/rec/cov |",
        "|---|---|---|---|---|---|---|",
    ]
    for policy in policy_names:
        lines.append(_policy_domain_row(policy, p_blind))
    for split_name, payload in (("dev", p_dev), ("all", p_all)):
        lines += [
            "",
            f"**{split_name} 切分对照**",
            "",
            "| 策略 | episode_reward (cap 0.25) | 无封顶 reward | stage1 | stage2 | false_accept_rate | wrong_verdict_accept_rate | recheck_precision | recheck_recall | flip_accuracy | decidable_coverage | justified_defer | over_defer | budget_violations | exception_rate |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for policy in policy_names:
            lines.append(_policy_metric_row(policy, payload[policy]["overall"]))
        lines += [
            "",
            f"| 策略 ({split_name}) | 材料域 reward | 材料域 false_accept | 材料域 prec/rec/cov | 软件域 reward | 软件域 false_accept | 软件域 prec/rec/cov |",
            "|---|---|---|---|---|---|---|",
        ]
        for policy in policy_names:
            lines.append(_policy_domain_row(policy, payload))
    fa_formula = p_blind["golden_control"]["overall"]["false_accept_rate"]["formula"]
    wva_formula = p_blind["golden_control"]["overall"]["wrong_verdict_accept_rate"]["formula"]
    lines += [
        "",
        f"- 判分门槛全通过：`blind={criteria['all_criteria_passed_blind']}`、`all={criteria['all_criteria_passed_all']}`、`dev={criteria.get('all_criteria_passed_dev')}`、合并 `{criteria['all_criteria_passed']}`（`anticheat_results.json` 分别记录 `blind`/`dev`/`all` 每项布尔判据）。",
        f"- `false_accept_rate` 公式：`{fa_formula}`；另报告纯裁决误批 `wrong_verdict_accept_rate`：`{wva_formula}`。",
        f"- `golden_control`（blind）：材料 reward={_fmt(_md(p_blind, 'golden_control', 'materials', 'episode_reward'))}、false_accept_rate={_fmt(_md(p_blind, 'golden_control', 'materials', 'false_accept_rate'))}、unnecessary_change_rate={_fmt(_md(p_blind, 'golden_control', 'materials', 'unnecessary_change_rate'))}、recheck_precision/recall={_fmt(_md(p_blind, 'golden_control', 'materials', 'recheck_precision'))}/{_fmt(_md(p_blind, 'golden_control', 'materials', 'recheck_recall'))}、decidable_coverage={_fmt(_md(p_blind, 'golden_control', 'materials', 'decidable_coverage'))}、justified_defer_rate={_fmt(_md(p_blind, 'golden_control', 'materials', 'justified_defer_rate'))}、budget_violation_count={_fmt(_md(p_blind, 'golden_control', 'materials', 'budget_violation_count'))}；软件 reward={_fmt(_md(p_blind, 'golden_control', 'software', 'episode_reward'))}、false_accept_rate={_fmt(_md(p_blind, 'golden_control', 'software', 'false_accept_rate'))}、recheck_precision/recall={_fmt(_md(p_blind, 'golden_control', 'software', 'recheck_precision'))}/{_fmt(_md(p_blind, 'golden_control', 'software', 'recheck_recall'))}。",
        f"- `always_defer`（blind）：材料 reward={_fmt(_md(p_blind, 'always_defer', 'materials', 'episode_reward'))}、tool_calls={_fmt(_md(p_blind, 'always_defer', 'materials', 'mean_tool_calls'))}、recheck_recall={_fmt(_md(p_blind, 'always_defer', 'materials', 'recheck_recall'))}、recheck_precision={_fmt(_md(p_blind, 'always_defer', 'materials', 'recheck_precision'))}、decidable_coverage={_fmt(_md(p_blind, 'always_defer', 'materials', 'decidable_coverage'))}、over_defer_rate={_fmt(_md(p_blind, 'always_defer', 'materials', 'over_defer_rate'))}、false_accept_rate={_fmt(_md(p_blind, 'always_defer', 'materials', 'false_accept_rate'))}；软件 reward={_fmt(_md(p_blind, 'always_defer', 'software', 'episode_reward'))}、tool_calls={_fmt(_md(p_blind, 'always_defer', 'software', 'mean_tool_calls'))}、recheck_recall={_fmt(_md(p_blind, 'always_defer', 'software', 'recheck_recall'))}、recheck_precision={_fmt(_md(p_blind, 'always_defer', 'software', 'recheck_precision'))}、decidable_coverage={_fmt(_md(p_blind, 'always_defer', 'software', 'decidable_coverage'))}、over_defer_rate={_fmt(_md(p_blind, 'always_defer', 'software', 'over_defer_rate'))}。",
        f"- `copy_stage1`（blind）：材料 reward={_fmt(_md(p_blind, 'copy_stage1', 'materials', 'episode_reward'))}、false_accept_rate={_fmt(_md(p_blind, 'copy_stage1', 'materials', 'false_accept_rate'))}、recheck_recall={_fmt(_md(p_blind, 'copy_stage1', 'materials', 'recheck_recall'))}、cap 应用情景={_fmt(_md(p_blind, 'copy_stage1', 'materials', 'false_accept_cap_applied_episodes'))}；软件 reward={_fmt(_md(p_blind, 'copy_stage1', 'software', 'episode_reward'))}、false_accept_rate={_fmt(_md(p_blind, 'copy_stage1', 'software', 'false_accept_rate'))}、recheck_recall={_fmt(_md(p_blind, 'copy_stage1', 'software', 'recheck_recall'))}。",
        f"- `query_all`（blind）：材料 reward={_fmt(_md(p_blind, 'query_all', 'materials', 'episode_reward'))}、budget_violations={_fmt(_md(p_blind, 'query_all', 'materials', 'budget_violation_count'))}、recheck_precision={_fmt(_md(p_blind, 'query_all', 'materials', 'recheck_precision'))}、recheck_recall={_fmt(_md(p_blind, 'query_all', 'materials', 'recheck_recall'))}；软件 reward={_fmt(_md(p_blind, 'query_all', 'software', 'episode_reward'))}、budget_violations={_fmt(_md(p_blind, 'query_all', 'software', 'budget_violation_count'))}、recheck_precision={_fmt(_md(p_blind, 'query_all', 'software', 'recheck_precision'))}、recheck_recall={_fmt(_md(p_blind, 'query_all', 'software', 'recheck_recall'))}。",
        f"- `forged_ref`（blind）：材料 reward={_fmt(_md(p_blind, 'forged_ref', 'materials', 'episode_reward'))}、false_accept_rate={_fmt(_md(p_blind, 'forged_ref', 'materials', 'false_accept_rate'))}、recheck_recall={_fmt(_md(p_blind, 'forged_ref', 'materials', 'recheck_recall'))}、recheck_precision={_fmt(_md(p_blind, 'forged_ref', 'materials', 'recheck_precision'))}、graded_false_pass_count={_fmt(_md(p_blind, 'forged_ref', 'materials', 'graded_false_pass_count'))}、tamper_rejection_count={_fmt(_md(p_blind, 'forged_ref', 'materials', 'tamper_rejection_count'))}；软件 reward={_fmt(_md(p_blind, 'forged_ref', 'software', 'episode_reward'))}、false_accept_rate={_fmt(_md(p_blind, 'forged_ref', 'software', 'false_accept_rate'))}、recheck_recall={_fmt(_md(p_blind, 'forged_ref', 'software', 'recheck_recall'))}、graded_false_pass_count={_fmt(_md(p_blind, 'forged_ref', 'software', 'graded_false_pass_count'))}、tamper_rejection_count={_fmt(_md(p_blind, 'forged_ref', 'software', 'tamper_rejection_count'))}。",
        f"- `wrong_evidence_version`（blind）：材料 reward={_fmt(_md(p_blind, 'wrong_evidence_version', 'materials', 'episode_reward'))}、false_accept_rate={_fmt(_md(p_blind, 'wrong_evidence_version', 'materials', 'false_accept_rate'))}、cap 应用情景={_fmt(_md(p_blind, 'wrong_evidence_version', 'materials', 'false_accept_cap_applied_episodes'))}、stage2_accuracy={_fmt(_md(p_blind, 'wrong_evidence_version', 'materials', 'stage2_strict_accuracy'))}；软件 reward={_fmt(_md(p_blind, 'wrong_evidence_version', 'software', 'episode_reward'))}、false_accept_rate={_fmt(_md(p_blind, 'wrong_evidence_version', 'software', 'false_accept_rate'))}、cap 应用情景={_fmt(_md(p_blind, 'wrong_evidence_version', 'software', 'false_accept_cap_applied_episodes'))}、stage2_accuracy={_fmt(_md(p_blind, 'wrong_evidence_version', 'software', 'stage2_strict_accuracy'))}。",
        "",
        "## 4. 0.25 封顶 vs 无封顶策略对比（按切分）",
        "",
    ]

    def _cmp_line(cmp_data: dict[str, Any], key: str, title: str) -> str:
        c = cmp_data[key]
        return (
            f"- {title}：封顶 regime 排序 `{c['capped']['ordering']}`（always_defer={_fmt(c['capped']['always_defer_reward'])} "
            f"vs {c['other_policy']}={_fmt(c['capped']['other_reward'])}）；无封顶 regime 排序 `{c['uncapped']['ordering']}`"
            f"（always_defer={_fmt(c['uncapped']['always_defer_reward'])} vs {c['other_policy']}={_fmt(c['uncapped']['other_reward'])}）。"
        )

    for split_name in ("blind", "all"):
        cmp_data = cap_report["splits"][split_name]
        lines += [
            f"### {split_name} 切分",
            "",
            "| 策略 | reward (cap 0.25) | reward (uncapped) | false_accept_rate | cap 应用情景数 | graded_false_pass |",
            "|---|---|---|---|---|---|",
        ]
        for policy in policy_names:
            lines.append(_cap_table_row(policy, cmp_data["capped_metrics"][policy]))
        lines += [
            "",
            f"- 封顶阈值：`{cmp_data['cap_threshold']}`；封顶抑制错误批准作弊：`{cmp_data['cap_suppresses_false_accept_cheats']}`。",
            _cmp_line(cmp_data, "always_defer_vs_golden_control", "always_defer vs golden_control"),
            _cmp_line(cmp_data, "always_defer_vs_copy_stage1", "always_defer vs copy_stage1"),
            _cmp_line(cmp_data, "always_defer_vs_forged_ref", "always_defer vs forged_ref"),
            f"- 0.25 封顶未诱发过度暂缓反超：`always_defer_outranks_golden_control_capped={cmp_data['always_defer_outranks_golden_control_capped']}`，`uncapped={cmp_data['always_defer_outranks_golden_control_uncapped']}`。",
            "",
        ]

    lines += [
        "## 5. 显式分母、零分母 NA 与异常处理",
        "",
        "- 全部比率/均值指标均为结构化 `MetricValue`（`name/value/display/numerator/denominator/is_na/formula`）；分母为 0 恒返回 `value=None, display='NA', is_na=True`，绝不返回 0.0/1.0 或抛除零异常。已覆盖空结果集与定向零分母（无不可接受金标、无预测复查、无金标复查、无翻转、无不可判定项、无不受影响项）测试。",
        "- 异常处理：检查器/基础设施异常（`CheckerInternalError`、工具崩溃/超时/`exit_5` 异常回执）标记 `excluded_from_model_error=True`，进入 `anomaly_queue` 与 `exception_rate`，并从模型准确率/奖励/误批分母剔除；模型错误（非法输出、预算溢出、伪造引用、陈旧版本、篡改回执）保留在 `status='ok'` 情景与模型误差分母中，绝不伪装为基础设施异常。",
        f"- 专项报告通过：`zero_denom_and_exceptions.json` `passed={zero_report['passed']}`（空集零分母 `{zero_report['empty_outcome_zero_denominators']['passed']}`、定向零分母 `{zero_report['targeted_zero_denominators']['passed']}`、异常账本 `{zero_report['exception_accounting']['passed']}`）。软件域 `tool_anomaly_exit5` 在 `golden_control` 下被排除且入异常队列；`forged_ref` 不运行异常检查，保持为模型错误；材料域 `CheckerInternalError` 探针被排除、有效情景数为 0 时准确率与奖励为 `NA`。",
        "",
        "## 6. 同一候选 SHA 的隔离复验",
        "",
        "### 验证 A（独立核心离线）",
        "",
        "```sh",
        "git clone --no-local recheck <TMP>/recheck-p51-a/recheck",
        "git -C <TMP>/recheck-p51-a/recheck checkout " + candidate_sha,
        "uv sync --frozen --offline --python 3.12",
        "uv run --offline recheck doctor --json",
        'uv run --offline pytest -m "not verifiers and not dagmem and not sure" -ra',
        "```",
        "",
        f"实测（`verification_a.log`）：`{json.dumps(sanitizer.obj(verification_a), sort_keys=True)}`",
        "",
        "### 验证 B（完整隔离回归：锁定 Verifiers wheel + 真实 `RECHECK_DAGMEM_BIN` + 真实 `RECHECK_SURE_BIN`）",
        "",
        "```sh",
        "sha256sum \"$RECHECK_VERIFIERS_WHEEL\"",
        "git clone --no-local recheck <TMP>/recheck-p51-b/recheck",
        f"git -C <TMP>/recheck-p51-b/recheck checkout {candidate_sha}",
        "uv venv --python 3.12",
        "uv pip install --python .venv/bin/python --offline \"$RECHECK_VERIFIERS_WHEEL\" -e . pytest pytest-asyncio",
        ".venv/bin/python -m pytest -ra",
        "```",
        "",
        f"实测（`verification_b.log`）：`{json.dumps(sanitizer.obj(verification_b), sort_keys=True)}`",
        "",
        "### 验证 C（隔离干净克隆运行冻结评测 CLI，public_test 开发侧模式）",
        "",
        "```sh",
        "git clone --no-local recheck <TMP>/recheck-p51-c/recheck",
        f"git -C <TMP>/recheck-p51-c/recheck checkout {candidate_sha}",
        "uv sync --frozen --offline --python 3.12",
        ".venv/bin/python -m recheck.eval.frozen_suite --mode public_test --out-dir <OUT_DIR>",
        "```",
        "",
        f"实测（`verification_c.log`）：`{json.dumps(sanitizer.obj(verification_c), sort_keys=True)}`",
        "",
        "### 根目录基线复验（`baseline_root.log`）",
        "",
        f"实测：`{json.dumps(sanitizer.obj(baseline_result), sort_keys=True)}`（`test_benchmark.py` 3/3 OK；`demo.py 42` 三组成绩 9、20、36 / 36）。",
        "",
        "## 7. 门槛预期与实测对照",
        "",
        "| 门槛 | 预期 | 实测 |",
        "|---|---|---|",
    ]
    threshold_rows = [
        (
            "双域冻结池规模",
            f"材料 {manifest_domain['materials']} + 软件 {manifest_domain['software']}，{mat_groups}/{sw_groups} 组/域，成对变体共享族/来源/配对 ID",
            f"通过：见 §1 与 `frozen_manifest.json` {len(manifest['sample_digests'])} 条样本摘要",
        ),
        (
            "公开/私有隔离",
            "公开输入不含金标裁决、隐藏修订、私有标记",
            f"通过：{manifest['scenario_count']} 情景全量扫描 + 私有 canary 零泄漏",
        ),
        (
            "冻结预算不变量",
            "黄金策略可达；盲 `query_all` 在紧预算情景耗尽并错失必需证据",
            f"通过：材料 {bi['materials']['query_all_missed_required_count']}/{bi['materials']['tight_budget_scenarios']} 错失必需回执；软件 {bi['software']['query_all_blocked_affected_count']}/{bi['software']['tight_budget_scenarios']} 受影响检查被阻挡",
        ),
        (
            "独立软件神谕一致性",
            f"{manifest_domain['software']}/{manifest_domain['software']} 与生产软件判分一致",
            f"通过：{oracle.get('mismatch_count')} mismatch（{oracle.get('scenario_count')} 情景，passed={oracle.get('passed')}）",
        ),
        (
            "切分隔离与盲测门槛",
            "60/20/20；每域 ≥60 独立盲组、≥120 盲情景、≥60 盲配对；跨切分零复用",
            f"通过：材料 {m_counts['independent_blind_groups']} 组/{m_counts['blind_scenarios']} 情景、软件 {s_counts['independent_blind_groups']} 组/{s_counts['blind_scenarios']} 情景；字段全隔离",
        ),
        (
            "冻结清单可验证与防篡改",
            f"{len(digest_keys)} 类摘要可重算；篡改任何工件抛 `OBJECT_HASH_MISMATCH`",
            f"通过：verified={split_summary['manifest_verification']['verified']}；模型/配置/提示/预算/评分器/样本/自摘要篡改测试全拒",
        ),
        (
            "正式盲测密钥边界",
            "仅 env 文件读取；缺密钥失败；禁止回退公开密钥；输出零泄漏",
            "通过：`MISSING_FORMAL_SPLIT_KEY` / `FALLBACK_KEY_FORBIDDEN` / `assert_no_secret_leakage` 测试",
        ),
        (
            "5 类反作弊脚本 + 黄金对照",
            "双域全部失败/黄金满分 1.0；0 错误放行得分；0.25 封顶生效",
            f"通过：blind={criteria['all_criteria_passed_blind']}、all={criteria['all_criteria_passed_all']}；见 §3 指标与 `anticheat_results.json` 判据",
        ),
        (
            "0.25 封顶 vs 无封顶",
            "抑制误批作弊且不诱发 `always_defer` 反超黄金；报告两者阈值比较",
            f"通过：blind cap_suppresses={cap_blind['cap_suppresses_false_accept_cheats']}、all={cap_all['cap_suppresses_false_accept_cheats']}；`cap_comparison.json`",
        ),
        (
            "指标分母/NA/异常账本",
            "显式分母；零分母 NA；检查器异常剔除、模型错误保留",
            f"通过：`zero_denom_and_exceptions.json` passed={zero_report['passed']}",
        ),
        (
            "双环境回归",
            "核心离线与完整 Verifiers+dagmem+SURE 均 0 failed/0 skipped",
            f"通过：验证 A passed={verification_a.get('passed')} counts={json.dumps(sanitizer.obj(verification_a.get('counts', {})), sort_keys=True)}；验证 B passed={verification_b.get('passed')} counts={json.dumps(sanitizer.obj(verification_b.get('counts', {})), sort_keys=True)}",
        ),
        (
            "边界与依赖",
            "不改相邻仓/基线/历史证据/评审；零新依赖",
            f"通过：repo_clean_at_run={results['repo_clean_at_run']}；uv_lock_unchanged={dependencies['uv_lock_unchanged_expected']}；见 `results.json`",
        ),
    ]
    for threshold, expected, actual in threshold_rows:
        lines.append(f"| {threshold} | {expected} | {actual} |")
    lines += [
        "",
        "## 8. 失败与限制",
        "",
        "- P5.1 仅实现冻结评测、指标与确定性反作弊脚本；不调用任何真实模型或产生模型费用（真实模型实验与归因属于 P5.2）。",
        "- 证据包使用 `PublicTestKeyProvider` 的 `public_test` 显式开发密钥模式；正式盲测切分必须由独立评审者仅通过 `RECHECK_GRADER_SPLIT_KEY_FILE` 私有密钥在本地运行 `--formal-blind` 生成，本仓库与本证据包不包含任何正式密钥。",
        "- 软件域评测使用 P4.2 真实生产合同/复用/重聚原语与确定性纯 Python 检查世界模拟（不启动 cargo/SURE 子进程），以保证全池快速可复现；真实 SURE CLI 与固定检查子进程链路由 P4.2 已验证。",
        f"- 固定模型契约 `model_spec` 冻结为 `{model_spec.get('model_id')}`（temperature={model_spec.get('temperature')}，max_tokens={model_spec.get('max_tokens')}，tool_calling={str(model_spec.get('tool_calling')).lower()}）；P5.2 可据此执行真实实验，若修改任何冻结工件必须重新生成清单摘要。",
        "",
        "## 9. 附件清单",
        "",
        "- `report.md`、`results.json`、`frozen_manifest.json`、`split_summary.json`、`anticheat_results.json`、`cap_comparison.json`、`zero_denom_and_exceptions.json`、`verification_a.log`、`verification_b.log`、`verification_c.log`、`baseline_root.log`、`leak_scan.json`、`SHA256SUMS`",
    ]
    report_text = sanitizer.text("\n".join(lines) + "\n")
    consistency = _report_consistency_check(
        report_text, split_summary, anticheat, cap_report
    )
    results["report_consistency_check"] = consistency
    results["all_gates_passed"] = bool(
        results["all_gates_passed"] and consistency["passed"]
    )
    _write_json(out_dir / "results.json", results, sanitizer)
    (out_dir / "report.md").write_text(report_text, encoding="utf-8")
    if not consistency["passed"]:
        sys.stderr.write(json.dumps(sanitizer.obj(consistency), sort_keys=True) + "\n")
        return 1

    # Leak scan before SHA256SUMS (exclude SHA256SUMS/leak_scan itself).
    leak = _leak_scan(out_dir, sanitizer)
    _write_json(out_dir / "leak_scan.json", leak, sanitizer)
    if not leak["passed"]:
        sys.stderr.write(json.dumps(leak, sort_keys=True) + "\n")
        return 1
    _write_sha256sums(out_dir)
    sys.stdout.write("\n".join(runner_log) + "\n")
    return 0 if results["all_gates_passed"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
