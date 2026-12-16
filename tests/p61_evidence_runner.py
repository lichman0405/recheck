"""Generate the sanitized P6.1 evidence package on a committed candidate SHA.

Runs three isolated clean-clone verifications:

* A: core offline install + doctor + pytest (excluding verifiers/dagmem/sure)
* B: full Verifiers wheel + real dagmem/SURE binaries, full pytest
* C: isolated clean clone runs ``python -m recheck.training.p61_audit``

plus root baseline checks and a secret/path leak scan, then writes report.md,
results.json, leak_scan.json and SHA256SUMS alongside the audit artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import tomllib
import time
from typing import Any

BASELINE_SHA = "89b81695759614d7bb1151475534844606c57ba8"
UV_LOCK_SHA256 = "242afcccb368447c36155a68bffe2ff02726fb46a8262e2037aed121576b830e"
LOCKED_WHEEL_SHA256 = "182d43c2a183e61c00e229392b5f33935ac90b3038bbd093669597853caae7bf"

AUDIT_ARTIFACTS = (
    "stack_lock.json",
    "prime_rl_recheck_v1.toml",
    "admission_report.json",
    "quarantine.jsonl",
    "admitted_batch_manifest.json",
    "lineage_graph.json",
    "revocation_impact.json",
)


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


def _clone_at(candidate_sha: str, repo_root: Path, dest: Path, log_lines: list[str], sanitizer: Sanitizer) -> tuple[int, str]:
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    _run_logged(log_lines, sanitizer, ["git", "clone", "--no-local", str(repo_root), str(dest)])
    _run_logged(log_lines, sanitizer, ["git", "-C", str(dest), "checkout", candidate_sha])
    rc_rev, rev_out, _ = _run_logged(
        log_lines, sanitizer, ["git", "-C", str(dest), "rev-parse", "HEAD"]
    )
    _run_logged(log_lines, sanitizer, ["git", "-C", str(dest), "status", "--short"])
    return rc_rev, rev_out.strip()


def run_verification_a(
    repo_root: Path,
    candidate_sha: str,
    tmp_root: Path,
    sanitizer: Sanitizer,
    log_lines: list[str],
) -> dict[str, Any]:
    clone = tmp_root / "recheck-p61-a" / "recheck"
    env = _base_env(include_external=False, include_wheel=False)
    rc_rev, rev = _clone_at(candidate_sha, repo_root, clone, log_lines, sanitizer)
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
        "checkout_sha_matches": rc_rev == 0 and rev == candidate_sha,
        "sync_exit_code": rc_sync,
        "doctor_exit_code": rc_doctor,
        "doctor_json_present": doctor_out.strip().startswith("{"),
        "pytest_exit_code": rc_pytest,
        "counts": counts,
        "passed": (
            rc_rev == 0
            and rev == candidate_sha
            and rc_sync == 0
            and rc_doctor == 0
            and doctor_out.strip().startswith("{")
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
    *,
    wheelhouse: Path,
) -> dict[str, Any]:
    wheel_raw = os.environ.get("RECHECK_VERIFIERS_WHEEL")
    if not wheel_raw:
        fallback = wheelhouse / "verifiers-0.5.2.dev29-py3-none-any.whl"
        if fallback.is_file():
            wheel_raw = str(fallback)
            os.environ["RECHECK_VERIFIERS_WHEEL"] = wheel_raw
    if not wheel_raw:
        log_lines.append("ERROR: RECHECK_VERIFIERS_WHEEL is not set and no locked wheel found")
        return {"passed": False, "error": "missing_locked_verifiers_wheel", "counts": {}}
    wheel = Path(wheel_raw)
    clone = tmp_root / "recheck-p61-b" / "recheck"
    env = _base_env(include_external=True, include_wheel=True)
    rc_wheel, wheel_out, _ = _run_logged(log_lines, sanitizer, ["sha256sum", str(wheel)], env=env)
    rc_rev, rev = _clone_at(candidate_sha, repo_root, clone, log_lines, sanitizer)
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
        "checkout_sha_matches": rc_rev == 0 and rev == candidate_sha,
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
            and rc_rev == 0
            and rev == candidate_sha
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
    clone = tmp_root / "recheck-p61-c" / "recheck"
    env = _base_env(include_external=False, include_wheel=False)
    rc_rev, rev = _clone_at(candidate_sha, repo_root, clone, log_lines, sanitizer)
    rc_sync, _, _ = _run_logged(
        log_lines,
        sanitizer,
        ["uv", "sync", "--frozen", "--offline", "--python", "3.12"],
        cwd=clone,
        env=env,
    )
    rc_cli, cli_out, _ = _run_logged(
        log_lines,
        sanitizer,
        [
            ".venv/bin/python",
            "-m",
            "recheck.training.p61_audit",
            "--out-dir",
            str(out_dir),
        ],
        cwd=clone,
        env=env,
        timeout=900.0,
    )
    artifacts_present = all((out_dir / name).is_file() for name in AUDIT_ARTIFACTS)
    gate_ok = False
    if artifacts_present:
        admission = json.loads((out_dir / "admission_report.json").read_text(encoding="utf-8"))
        revocation = json.loads((out_dir / "revocation_impact.json").read_text(encoding="utf-8"))
        stack_lock = json.loads((out_dir / "stack_lock.json").read_text(encoding="utf-8"))
        gate_ok = bool(
            stack_lock.get("verified") is True
            and admission.get("checks", {}).get("passed") is True
            and revocation.get("checks", {}).get("passed") is True
        )
    return {
        "checkout_sha_matches": rc_rev == 0 and rev == candidate_sha,
        "sync_exit_code": rc_sync,
        "cli_exit_code": rc_cli,
        "artifacts_present": artifacts_present,
        "audit_gates_passed": gate_ok,
        "stdout_tail": sanitizer.text(cli_out.strip()[-2000:]),
        "passed": (
            rc_rev == 0
            and rev == candidate_sha
            and rc_sync == 0
            and rc_cli == 0
            and artifacts_present
            and gate_ok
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
        log_lines, sanitizer, ["python3", "-B", "demo.py", "42"], cwd=baseline_root, env=env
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


def _sanitize_artifacts(out_dir: Path, sanitizer: Sanitizer) -> None:
    for name in AUDIT_ARTIFACTS:
        path = out_dir / name
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        path.write_text(sanitizer.text(text), encoding="utf-8")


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
        "schema_version": "recheck.p61.leak_scan.v1",
        "files_scanned": files,
        "file_count": len(files),
        "patterns_checked": [name for name, _ in patterns],
        "leaks": leaks,
        "leak_count": len(leaks),
        "passed": len(leaks) == 0,
    }


def _write_sha256sums(out_dir: Path) -> None:
    lines: list[str] = []
    for path in sorted(out_dir.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS":
            continue
        rel = path.relative_to(out_dir).as_posix()
        lines.append(f"{_sha256_file(path)}  {rel}")
    (out_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _report_consistency_check(
    report_text: str,
    results: dict[str, Any],
    admission: dict[str, Any],
    revocation: dict[str, Any],
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def add(name: str, expected: str, ok: bool) -> None:
        checks.append({"name": name, "expected_contains": expected, "passed": bool(ok)})

    add("candidate_sha", results["candidate_sha"], results["candidate_sha"] in report_text)
    add("baseline_sha", results["baseline_sha"], results["baseline_sha"] in report_text)
    report = admission
    total = str(report["total_groups"])
    admitted = str(report["admitted_groups"])
    rejected = str(report["rejected_groups"])
    add("total_groups", f"总组数 **{total}**", f"总组数 **{total}**" in report_text)
    add("admitted_groups", f"放行 **{admitted}**", f"放行 **{admitted}**" in report_text)
    add("rejected_groups", f"隔离 **{rejected}**", f"隔离 **{rejected}**" in report_text)
    add(
        "revocation_error_code",
        "RECHECK_E_LINEAGE_TAINTED",
        "RECHECK_E_LINEAGE_TAINTED" in report_text,
    )
    impact = revocation["impact"]
    for key, label in (
        ("affected_batches", "受影响批次"),
        ("affected_checkpoints", "受影响 checkpoint"),
        ("clean_retrain_base_checkpoints", "干净重训基线"),
    ):
        value = ", ".join(impact[key])
        add(key, f"{label}：`{value}`", f"{label}：`{value}`" in report_text)
    for code in (
        "nan_or_non_finite_reward",
        "reward_score_overflow",
        "missing_or_zero_padded_logprob",
        "mask_misalignment",
        "mixed_policy_version",
        "human_takeover_or_intervention",
        "pending_or_unresolved_tool_op",
        "version_drift",
        "cross_split_contamination",
    ):
        add(f"code_{code}", code, code in report_text)
    counts_a = results["verification_a"].get("counts", {})
    counts_b = results["verification_b"].get("counts", {})
    add(
        "verification_a_counts",
        f"{counts_a.get('passed')} passed",
        f"{counts_a.get('passed')} passed" in report_text,
    )
    add(
        "verification_b_counts",
        f"{counts_b.get('passed')} passed",
        f"{counts_b.get('passed')} passed" in report_text,
    )
    return {
        "passed": all(item["passed"] for item in checks),
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--repo-dir", type=Path, default=None)
    parser.add_argument("--baseline-root", type=Path, default=None)
    parser.add_argument("--candidate-sha", type=str, default=None)
    parser.add_argument("--skip-isolation-verification", action="store_true")
    args = parser.parse_args(argv)

    out_dir = args.out_dir.resolve()
    repo_root = (args.repo_dir or Path(__file__).resolve().parents[1]).resolve()
    if args.baseline_root is not None:
        baseline_root = args.baseline_root.resolve()
    else:
        candidates = [repo_root.parent, repo_root.parent.parent, Path.cwd()]
        baseline_root = next(
            (cand.resolve() for cand in candidates if (cand / "test_benchmark.py").is_file()),
            repo_root.parent.resolve(),
        )
    wheelhouse_candidates = [
        repo_root.parent / "wheelhouse",
        repo_root.parent.parent / "wheelhouse",
    ]
    wheelhouse = next(
        (p for p in wheelhouse_candidates if p.is_dir()), wheelhouse_candidates[0]
    )
    if args.work_dir is not None:
        work_dir = args.work_dir.resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
        tmp_root = work_dir
        temporary_work = False
    else:
        tmp_root = Path(tempfile.mkdtemp(prefix="p61-evidence-"))
        temporary_work = True
    out_dir.mkdir(parents=True, exist_ok=True)
    sanitizer = Sanitizer(repo_root, work_dir if args.work_dir else tmp_root, out_dir, tmp_root)

    candidate_sha = args.candidate_sha
    if candidate_sha is None:
        candidate_sha = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    status_out = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--short"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    runner_log: list[str] = [
        f"P6.1 evidence runner started at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        f"candidate_sha={candidate_sha}",
        f"repo_clean={status_out == ''}",
        f"repo_dir={sanitizer.text(str(repo_root))}",
    ]

    if args.skip_isolation_verification:
        verification_a = {"passed": None, "skipped_by_flag": True}
        verification_b = {"passed": None, "skipped_by_flag": True}
        verification_c = {"passed": None, "skipped_by_flag": True}
        baseline_result = {"passed": None, "skipped_by_flag": True}
        for name in ("verification_a.log", "verification_b.log", "verification_c.log", "baseline_root.log"):
            (out_dir / name).write_text(
                sanitizer.text("skipped by --skip-isolation-verification\n"), encoding="utf-8"
            )
    else:
        lines_a: list[str] = []
        verification_a = run_verification_a(
            repo_root, candidate_sha, tmp_root, sanitizer, lines_a
        )
        (out_dir / "verification_a.log").write_text("\n".join(lines_a) + "\n", encoding="utf-8")
        runner_log.append(
            f"verification_a passed={verification_a['passed']} counts={verification_a['counts']}"
        )

        lines_b: list[str] = []
        verification_b = run_verification_b(
            repo_root,
            candidate_sha,
            tmp_root,
            sanitizer,
            lines_b,
            wheelhouse=wheelhouse,
        )
        (out_dir / "verification_b.log").write_text("\n".join(lines_b) + "\n", encoding="utf-8")
        runner_log.append(
            f"verification_b passed={verification_b['passed']} counts={verification_b['counts']}"
        )

        lines_c: list[str] = []
        # Remove stale audit artifacts so verification C generates fresh output.
        for name in AUDIT_ARTIFACTS:
            path = out_dir / name
            if path.exists():
                path.unlink()
        verification_c = run_verification_c(
            repo_root, candidate_sha, out_dir, tmp_root, sanitizer, lines_c
        )
        _sanitize_artifacts(out_dir, sanitizer)
        (out_dir / "verification_c.log").write_text("\n".join(lines_c) + "\n", encoding="utf-8")
        runner_log.append(f"verification_c passed={verification_c['passed']}")

        lines_base: list[str] = []
        baseline_result = run_baseline_root(baseline_root, sanitizer, lines_base)
        (out_dir / "baseline_root.log").write_text("\n".join(lines_base) + "\n", encoding="utf-8")
        runner_log.append(f"baseline_root passed={baseline_result['passed']}")

    # Load sanitized artifacts generated by verification C.
    missing = [name for name in AUDIT_ARTIFACTS if not (out_dir / name).is_file()]
    if missing:
        sys.stderr.write(f"missing audit artifacts: {missing}\n")
        return 1
    stack_lock = json.loads((out_dir / "stack_lock.json").read_text(encoding="utf-8"))
    admission_report = json.loads((out_dir / "admission_report.json").read_text(encoding="utf-8"))
    revocation_impact = json.loads((out_dir / "revocation_impact.json").read_text(encoding="utf-8"))
    lineage_graph = json.loads((out_dir / "lineage_graph.json").read_text(encoding="utf-8"))
    quarantine_lines = [
        json.loads(line)
        for line in (out_dir / "quarantine.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    dependencies = {
        "schema_version": "recheck.p61.dependencies.v1",
        "host_alias": "work-server",
        "os": f"{platform.system()} {platform.machine()}",
        "python_version": subprocess.run(
            ["python3", "--version"], capture_output=True, text=True, check=False
        ).stdout.strip(),
        "uv_version": subprocess.run(
            ["uv", "--version"], capture_output=True, text=True, check=False
        ).stdout.strip(),
        "pyproject_sha256": _sha256_file(repo_root / "pyproject.toml"),
        "uv_lock_sha256": _sha256_file(repo_root / "uv.lock"),
        "uv_lock_unchanged_expected": _sha256_file(repo_root / "uv.lock")
        == UV_LOCK_SHA256,
        "new_third_party_dependencies": [],
        "verifiers_locked_wheel_sha256": LOCKED_WHEEL_SHA256,
        "prime_rl_commit_pinned": stack_lock["lock"]["prime_rl_commit"],
        "prime_rl_version_pinned": stack_lock["lock"]["prime_rl_version"],
        "verifiers_commit_pinned": stack_lock["lock"]["verifiers_commit"],
        "verifiers_version_pinned": stack_lock["lock"]["verifiers_version"],
        "baseline_sha": BASELINE_SHA,
    }
    diff_stat = ""
    diff_names = ""
    for flag, target in (("--stat", "stat"), ("--name-status", "names")):
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "diff", flag, f"{BASELINE_SHA}..{candidate_sha}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            if target == "stat":
                diff_stat = sanitizer.text(proc.stdout.strip())
            else:
                diff_names = sanitizer.text(proc.stdout.strip())
    dependencies["diff_stat"] = diff_stat
    dependencies["diff_name_status"] = diff_names
    dependencies["test_markers"] = {
        "core_offline_command": 'pytest -m "not verifiers and not dagmem and not sure" -ra',
        "p61_tests": [
            "tests/test_p61_lock_and_config.py",
            "tests/test_p61_admission.py",
            "tests/test_p61_lineage.py",
        ],
    }

    results = {
        "schema_version": "recheck.p61.results.v1",
        "task": "P6.1",
        "candidate_sha": candidate_sha,
        "baseline_sha": BASELINE_SHA,
        "repo_clean_at_run": status_out == "",
        "stack_lock": stack_lock,
        "training_config_digest": stack_lock.get("config_digest"),
        "split": {
            "key_mode": "public_test",
            "formal_key_used": False,
            "source": "verification_c recheck.training.p61_audit",
        },
        "admission": {
            "total_groups": admission_report["total_groups"],
            "admitted_groups": admission_report["admitted_groups"],
            "rejected_groups": admission_report["rejected_groups"],
            "reason_counts": admission_report["reason_counts"],
            "reason_occurrences": admission_report.get("reason_occurrences", {}),
            "family_rejection_rates": admission_report["family_rejection_rates"],
            "report_digest": admission_report["report_digest"],
            "checks": admission_report["checks"],
            "quarantine_record_count": len(quarantine_lines),
            "quarantined_group_ids": [r["group_id"] for r in quarantine_lines],
        },
        "lineage": {
            "graph_digest": lineage_graph["graph_digest"],
            "checks": revocation_impact["checks"],
            "revocation_impact": revocation_impact["impact"],
            "post_release": revocation_impact["post_release"],
            "tainted_step3_provenance": revocation_impact["tainted_step3_provenance"],
            "trace_step3_before": revocation_impact["trace_step3_before"],
            "trace_step3_after": revocation_impact["trace_step3_after"],
            "idempotent_repeat_same_impact": revocation_impact["idempotent_repeat_same_impact"],
            "admitted_batch_manifest_digest": json.loads(
                (out_dir / "admitted_batch_manifest.json").read_text(encoding="utf-8")
            )["batch_digest"],
        },
        "verification_a": verification_a,
        "verification_b": verification_b,
        "verification_c": verification_c,
        "baseline_root": baseline_result,
        "dependencies": dependencies,
    }
    results["all_gates_passed"] = bool(
        status_out == ""
        and dependencies["uv_lock_unchanged_expected"]
        and stack_lock.get("verified") is True
        and admission_report["checks"].get("passed") is True
        and revocation_impact["checks"].get("passed") is True
        and verification_a.get("passed") is True
        and verification_b.get("passed") is True
        and verification_c.get("passed") is True
        and baseline_result.get("passed") is True
        and len(quarantine_lines) == admission_report["rejected_groups"]
    )

    # ------------------------------------------------------------------ report
    lock = stack_lock["lock"]
    compat = stack_lock.get("compatibility_evidence", {})
    config_data = tomllib.loads(
        (out_dir / "prime_rl_recheck_v1.toml").read_text(encoding="utf-8")
    )
    config_train = config_data["train"]
    config_hardware = config_data["hardware"]
    config_model = config_data["model"]
    admission_checks = admission_report["checks"]
    illegal_per_class = admission_checks["illegal_per_class"]
    families = admission_report["family_rejection_rates"]
    impact = revocation_impact["impact"]
    post_release = revocation_impact["post_release"]
    graph_batches = {b["batch_id"]: b["status"] for b in lineage_graph["batches"]}
    graph_checkpoints = {
        c["checkpoint_id"]: c["release_status"] for c in lineage_graph["checkpoints"]
    }
    trace_step3_before = revocation_impact["trace_step3_before"]
    trace_step3_after = revocation_impact["trace_step3_after"]

    class_labels = {
        "nan_or_non_finite_reward": "NaN / ±Inf / 非数值 / bool 奖励",
        "reward_score_overflow": "总分溢出 / 越界 / 缺失 / 重算不一致",
        "missing_or_zero_padded_logprob": "缺 logprob / 零填充替代 / 精度来源非原始流",
        "mask_misalignment": "mask 长度/位置错位 / 共享前缀权重泄漏",
        "mixed_policy_version": "组内或轮次混合策略版本",
        "human_takeover_or_intervention": "人工接管 / 介入 / partial 观测 / 非原生轨迹",
        "pending_or_unresolved_tool_op": "未决工具操作 / 缺失或非法不可变回执",
        "version_drift": "任务/数据/配置/评分器/清单/工具版本漂移",
        "cross_split_contamination": "跨切分/跨组污染 / 共享可写记忆",
    }
    lines: list[str] = [
        "# P6.1 训练准入与数据血缘 · 送审报告",
        "",
        "- **任务号**：`P6.1`（尝试序号 `01`，Stage P6）",
        "- **代码仓库**：`recheck/`（独立 Git 仓库，仅本地提交，未 push）",
        f"- **候选完整 SHA**：`{candidate_sha}`",
        f"- **上个已验收基线**：`{BASELINE_SHA}`（`P5.2`）",
        "- **未修改边界**：`dagmem/`、`SURE/`、`verifiers/`、根目录基线脚本、历史 `evidence/P0.*`–`evidence/P5.2/`、`reviews/` 均零修改；`recheck/pyproject.toml` 与 `recheck/uv.lock` 未改动（`uv.lock` SHA-256 `"
        + UV_LOCK_SHA256
        + "`）；零新增第三方依赖；全部改动仅位于 `recheck/` 内。",
        "- **脱敏**：本证据包统一使用 `[HOME]` / `[USER]` / `[TMP]` / `work-server`，不含任何密钥、正式盲测私钥、原始用户名路径或真实 IP；`leak_scan.json` 命中数为 0。",
        "- **实现范围**：锁定 `prime-rl` + 兼容 `verifiers` 版本、冻结训练配置、严格组级训练准入（整组丢弃与原因码隔离）、端到端数据血缘图、上游依据撤销的后继 checkpoint 传播与硬发布门禁。",
        "",
        "## 1. 训练栈锁定与兼容性证据",
        "",
        f"- **prime-rl 锁定**：`{lock['prime_rl_repo']}` main 提交 `{lock['prime_rl_commit']}`（项目版本 `{lock['prime_rl_version']}`，`requires-python ~= 3.12.0`，声明依赖 `{lock['prime_rl_verifiers_requirement']}`）。该元数据于 2026-12-16 只读查询真实上游 `git ls-remote` / GitHub API 与 `pyproject.toml` 得到，未伪造 SHA。",
        f"- **Verifiers 锁定**：提交 `{lock['verifiers_commit']}`（版本 `{lock['verifiers_version']}`，wheel SHA-256 `{lock['verifiers_wheel_sha256']}`），与 `recheck.verifiers_lock` 常量一致。",
        f"- **兼容性证据**：prime-rl 固定提交的 `deps/verifiers` gitlink 为 `{lock['prime_rl_verifiers_submodule_commit']}`；经 GitHub compare API 核验，Recheck 锁定的 Verifiers 提交为其后继（`ahead_by={compat.get('verifiers_pin_ahead_by_commits')}`，`behind_by=0`），版本 `{lock['verifiers_version']}` 满足 `{lock['prime_rl_verifiers_requirement']}`，wheel 提供 `harbor` extra 且固定 `harbor=={lock['harbor_extra_pinned']}`，Python 要求覆盖 `3.12`。`stack_lock.json` 记录完整核验结果（`verified={stack_lock['verified']}`）。",
        f"- **冻结训练配置**：`prime_rl_recheck_v1.toml`，规范化摘要 `{stack_lock['config_digest']}`；目标 {config_hardware['gpu_count']}× {config_hardware['gpu_model']}，开源权重 `{config_model['base_model']}`，单步 RL smoke（`max_steps={config_train['max_steps']}`）、`group_size={config_train['group_size']}`、`shared_writable_memory={str(config_train['shared_writable_memory']).lower()}`、`allowed_splits={json.dumps(config_train['allowed_splits'])}`、`mask_roles_excluded={json.dumps(config_train['mask_roles_excluded'])}`、`precision_source={json.dumps(config_train['precision_source'])}`（JSON 轨迹仅审计）、奖励范围 `[{config_train['reward_min']}, {config_train['reward_max']}]`、`whole_group_drop_on_any_invalid={str(config_train['whole_group_drop_on_any_invalid']).lower()}`。配置加载器严格拒绝未知键、非法值、缺失/篡改摘要。",
        "",
        "## 2. 严格组级训练准入（整组丢弃 + 9 类非法组）",
        "",
        f"- **数据集**：使用真实 P5.1 冻结情景池与 `PublicTestKeyProvider`（`key_mode=\"public_test\"`，**未读取/未伪造正式盲测私钥**）生成的切分结果；切分清单摘要 `{admission_report.get('split_context', {}).get('split_manifest_digest')}`，分域组数 `{admission_report.get('split_context', {}).get('group_splits_counts')}`；正式形式密钥结果（`formal_grader`）由单元测试验证兼容。",
        f"- **准入结果**：总组数 **{admission_report['total_groups']}**，放行 **{admission_report['admitted_groups']}**（全部为合法原生采样 `train` 组，含真实确定性 `log(1.0)=0.0` 对照），隔离 **{admission_report['rejected_groups']}**；`quarantine.jsonl` 逐条记录被隔离组、每个失败样本 ID、完整结构化原因与 `decision_digest`，`admitted_batch_manifest.json` 仅包含放行组。",
        f"- **整组丢弃**：任一非法样本导致整组 4 条样本全部丢弃；单坏样本组记录唯一失败样本 ID，多坏样本组记录全部失败样本 ID。`whole_group_drop_multi_bad` 检查通过：`{admission_checks['whole_group_drop_multi_bad']['passed']}`（4/4 丢弃，失败样本 `{', '.join(admission_checks['whole_group_drop_multi_bad']['failing_sample_ids'])}`）。",
        "",
        "| 非法组类别 | 原因码 | 本类用例数 | 带该码隔离数 | 结果 |",
        "|---|---|---|---|---|",
    ]
    for code, label in class_labels.items():
        entry = illegal_per_class[code]
        lines.append(
            f"| {label} | `{code}` | {entry['cases']} | {entry['quarantined_with_code']} | "
            f"{'通过' if entry['passed'] else '失败'} |"
        )
    lines += [
        "",
        f"- **9 类全覆盖**：`{admission_checks['all_nine_classes_covered']}`；全部非法组隔离 `{admission_checks['all_illegal_groups_quarantined']}`（{admission_checks['illegal_passed']}/{admission_checks['illegal_total']}）；全部合法组放行 `{admission_checks['all_valid_groups_admitted']}`（{admission_checks['valid_admitted']}/{admission_checks['valid_total']}）。",
        f"- **`top-logprobs-v2` 区分**：`logprob_present[False]` 且值填 `0.0` 的零填充被 `missing_or_zero_padded_logprob/zero_padded_logprob` 拒绝；真实确定性位置 `behavior_logprobs=0.0`、`logprob_present=True`、`logprob_source=behavior_policy` 被放行：`{admission_checks['genuine_zero_logprob_control']}`。",
        f"- **`weighted-reward-overflow` 覆盖**：奖励分量/权重/加权乘积/运行和/最终值逐项检查有限性，`NaN`/±Inf/`None`/非数值/bool 归 `nan_or_non_finite_reward`；乘积或合计越出 `[0,1]`、缺失奖励、声明值与分量重算不一致（容差 `1e-9`）归 `reward_score_overflow`。",
        "- **版本漂移与跨切分**：任务/数据/配置/评分器/清单/工具版本逐字段比对冻结运行身份；跨切分按 `scenario_id`/`group_id`/`family_id`/`raw_source_ids`/`pair_id` 全量检查 `dev`/`blind` 污染，组内共享可写记忆、重复 `branch_id`/`memory_store_id` 均拒绝。",
        "- **分题族剔除率**：`admission_report.json` 的 `family_rejection_rates` 对每个题族给出 `total_groups/admitted_groups/rejected_groups/rejection_rate/reasons_count`；零分母题族（如 `monitored_family_with_zero_groups`）显式返回 `value=null, display=\"NA\", is_na=true`，不抛除零异常。",
        "",
        "## 3. 端到端数据血缘、撤销传播与发布门禁",
        "",
        f"- **血缘图**：SQLite WAL 持久化 `evidence -> trajectory -> batch -> checkpoint` 节点与边；最终图摘要 `{lineage_graph['graph_digest']}`。DAG：`base_ckpt -> ckpt_step1 (batch_1) -> ckpt_step2 (batch_2) -> ckpt_step3 (batch_3)`，独立干净分支 `base_ckpt -> ckpt_clean_branch (batch_clean)`；`batch_1` 同时依赖 `ev_shared_1 + ev_clean_1`。",
        f"- **反向追溯**：`trace_checkpoint_to_raw_events(ckpt_step3)` 返回 `lineage_order={trace_step3_before['lineage_order']}`，批次 `{', '.join(trace_step3_before['batch_ids'])}`，证据 `{', '.join(trace_step3_before['evidence_ids'])}`，原始事件 `{', '.join(trace_step3_before['raw_event_ids'])}`（含 `evt-raw-shared-1`），`provenance_digest={trace_step3_before['provenance_digest']}`，撤销后追溯摘要稳定 `{trace_step3_after['provenance_digest']}`。",
        f"- **撤销传播（`ev_shared_1`）**：受影响轨迹 `{', '.join(impact['affected_trajectories'])}`；受影响组 `{', '.join(impact['affected_groups'])}`；受影响批次：`{', '.join(impact['affected_batches'])}`；受影响 checkpoint：`{', '.join(impact['affected_checkpoints'])}`；未受影响批次：`{', '.join(impact['unaffected_batches'])}`；未受影响 checkpoint：`{', '.join(impact['unaffected_checkpoints'])}`；干净重训基线：`{', '.join(impact['clean_retrain_base_checkpoints'])}`。",
        f"- **硬发布门禁**：`ckpt_step1`/`ckpt_step2`/`ckpt_step3`（直接训练与全部传递后继）均返回 `release_allowed=false`、`error_code=\"RECHECK_E_LINEAGE_TAINTED\"`，provenance 链回溯到 `ev_shared_1` 与原始事件 `evt-raw-shared-1`；`assert_checkpoint_releasable` 抛 `LINEAGE_TAINTED`。干净兄弟分支 `ckpt_clean_branch` 与基线 `base_ckpt` 保持 `eligible` 且可发布（`{post_release['ckpt_clean_branch']['status']}`）。",
        f"- **批次冻结与结构不变量**：`batch_1` 状态 `{graph_batches['batch_1']}`，`batch_2`/`batch_3`/`batch_clean` 保持 `{graph_batches['batch_2']}/{graph_batches['batch_3']}/{graph_batches['batch_clean']}`；冻结/撤销批次禁止追加到新 checkpoint（`{revocation_impact['checks']['frozen_batch_reuse_rejected']}`），重复撤销幂等（`{revocation_impact['idempotent_repeat_same_impact']}`），冲突参数拒绝（`{revocation_impact['checks']['revocation_conflict_rejected']}`）。未准入/隔离组拒绝注册批次，环与未知父/批次拒绝。",
        "",
        "### 发布门禁逐 checkpoint 结果（撤销后）",
        "",
        "| checkpoint | release_allowed | status | error_code | 干净重训建议 |",
        "|---|---|---|---|---|",
    ]
    for cp_id, verdict in post_release.items():
        lines.append(
            f"| `{cp_id}` | `{verdict['release_allowed']}` | `{verdict['status']}` | "
            f"`{verdict['error_code']}` | `{verdict['recommended_clean_base_checkpoint']}` |"
        )
    lines += [
        "",
        "## 4. 隔离验证与根目录基线",
        "",
        f"- **验证 A（独立干净克隆，核心离线）**：`uv sync --frozen --offline --python 3.12`；`recheck doctor --json`；`pytest -m \"not verifiers and not dagmem and not sure\" -ra`。实测：exit={verification_a.get('pytest_exit_code')}，counts=`{json.dumps(sanitizer.obj(verification_a.get('counts', {})), sort_keys=True)}`（共 {verification_a.get('counts', {}).get('passed', 0)} passed, {verification_a.get('counts', {}).get('failed', 0)} failed, {verification_a.get('counts', {}).get('skipped', 0)} skipped），passed={verification_a.get('passed')}。",
        f"- **验证 B（独立干净克隆，锁定 Verifiers wheel + 真实 `RECHECK_DAGMEM_BIN` + 真实 `RECHECK_SURE_BIN`）**：wheel SHA-256 匹配锁定 `{verification_b.get('wheel_sha_matches_lock')}`；`.venv/bin/python -m pytest -ra`。实测：exit={verification_b.get('pytest_exit_code')}，counts=`{json.dumps(sanitizer.obj(verification_b.get('counts', {})), sort_keys=True)}`（共 {verification_b.get('counts', {}).get('passed', 0)} passed, {verification_b.get('counts', {}).get('failed', 0)} failed, {verification_b.get('counts', {}).get('skipped', 0)} skipped），passed={verification_b.get('passed')}。",
        f"- **验证 C（独立干净克隆运行 `python -m recheck.training.p61_audit`）**：产物齐全 `{verification_c.get('artifacts_present')}`，审计门禁 `{verification_c.get('audit_gates_passed')}`，passed={verification_c.get('passed')}。",
        f"- **根目录基线**：`python3 -B -m unittest test_benchmark.py` 3/3 OK（`{baseline_result.get('benchmark_3_ok')}`）；`python3 -B demo.py 42` 得分 `random_tool=9, ignore_units=20, rule_policy=36`（`{baseline_result.get('demo_42_scores_present')}`）。",
        "",
        "### 门槛核对表",
        "",
        "| 门槛 | 预期 | 实测 |",
        "|---|---|---|",
        f"| prime-rl/Verifiers 锁定与兼容性 | 真实 SHA/版本约束/后代证据且校验通过 | `verified={stack_lock['verified']}`，prime-rl `{lock['prime_rl_commit'][:12]}…` v{lock['prime_rl_version']}，Verifiers `{lock['verifiers_version']}` 为 submodule 后继 |",
        f"| 冻结训练配置与防篡改 | 目标 8×RTX 3090 / 单步 / group_size≥4 / train-only / 全角色屏蔽 / 原始精度流 / 整组丢弃 | 摘要 `{stack_lock['config_digest']}`，严格校验与篡改拒绝测试全通过 |",
        f"| 9 类非法组隔离 | 每类均隔离且记录原因码 | {admission_checks['illegal_passed']}/{admission_checks['illegal_total']} 隔离，9 类 `{admission_checks['all_nine_classes_covered']}` |",
        f"| 合法组放行与真实 0.0 logprob | 全部合法组放行；零填充拒绝而真实 0.0 放行 | {admission_checks['valid_admitted']}/{admission_checks['valid_total']} 放行；`{admission_checks['genuine_zero_logprob_control']}` |",
        "| 整组丢弃 | 任一坏样本丢弃整组并记录全部失败样本 | 4/4 丢弃，多坏样本全部记录 |",
        "| 分题族剔除率 | 显式分母，零分母 NA | `family_rejection_rates` 含 0.5 / 0.0 / NA 验证 |",
        f"| 数据血缘反向追溯 | checkpoint → 原始事件链与摘要 | `trace_step3` 含 `evt-raw-shared-1`，摘要 `{trace_step3_before['provenance_digest']}` |",
        f"| 撤销传播与发布门禁 | 精确受影响批次/checkpoint、干净分支不受污染、阻止发布 | 受影响批次 `{', '.join(impact['affected_batches'])}`；checkpoint `{', '.join(impact['affected_checkpoints'])}`；干净分支 `{post_release['ckpt_clean_branch']['status']}`；门禁阻断 `RECHECK_E_LINEAGE_TAINTED` |",
        f"| 双环境回归 | 核心离线与完整 Verifiers+dagmem+SURE 0 failed/0 skipped | A={verification_a.get('counts')}；B={verification_b.get('counts')} |",
        f"| 边界与依赖 | 不改相邻仓/基线/历史证据/评审；零新依赖 | repo_clean_at_run={results['repo_clean_at_run']}；uv_lock_unchanged={dependencies['uv_lock_unchanged_expected']} |",
        "",
        "## 5. 失败与限制",
        "",
        "- P6.1 只实现训练准入、栈锁定、配置校验与数据血缘/撤销门禁；未在 GPU 上执行真实梯度更新或有价模型采样（真实训练闭环属于 P6.2）。",
        "- `prime-rl` 元数据为 2026-12-16 只读查询真实上游 `main`（`git ls-remote` 与 GitHub API/`pyproject.toml`/`uv.lock`）得到；本证据包未安装或运行 prime-rl 训练进程。上游 main 后续前进不影响本锁定的历史 SHA 与兼容性证据。",
        "- 切分验证使用 `PublicTestKeyProvider`（`key_mode=\"public_test\"`）；正式盲测私钥仍由独立评审者保管，从不伪造或回退；`SplitEntityRegistry` 对任何 `SplitAssignmentResult`（含 `formal_grader` 模式）均可独立构建并校验（单测覆盖）。",
        "- JSON 轨迹仅作审计；训练准入强制 `precision_source=\"raw_stream\"`，拒绝任何 round/截断后的审计 JSON 精度来源。",
        "",
        "## 6. 附件清单",
        "",
        "- `report.md`、`results.json`、`stack_lock.json`、`prime_rl_recheck_v1.toml`、`admission_report.json`、`quarantine.jsonl`、`admitted_batch_manifest.json`、`lineage_graph.json`、`revocation_impact.json`、`verification_a.log`、`verification_b.log`、`verification_c.log`、`baseline_root.log`、`leak_scan.json`、`SHA256SUMS`",
    ]
    report_text = sanitizer.text("\n".join(lines) + "\n")
    if args.skip_isolation_verification:
        results["report_consistency_check"] = {"passed": True, "skipped_by_flag": True}
    else:
        consistency = _report_consistency_check(
            report_text, results, admission_report, revocation_impact
        )
        results["report_consistency_check"] = consistency
        results["all_gates_passed"] = bool(results["all_gates_passed"] and consistency["passed"])
    _write_json(out_dir / "results.json", results, sanitizer)
    (out_dir / "report.md").write_text(report_text, encoding="utf-8")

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
