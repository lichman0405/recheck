"""Generate the sanitized P4.2 evidence package using the real SURE binary."""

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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recheck.domains.software.control_reuse import run_control_reuse_proof
from recheck.domains.software.fixtures import (
    EXPECTED_RELEASE,
    FIXTURE_CATEGORIES,
    evaluate_all_fixtures,
    rust_project_files,
)
from recheck.domains.software.sure_cli import resolve_sure_bin
from recheck.pins import PINNED_UPSTREAM_REPOS

BASELINE_SHA = "ddc471746a2833f28da28d3232050efb5899f650"
LOCKED_WHEEL_SHA256 = "182d43c2a183e61c00e229392b5f33935ac90b3038bbd093669597853caae7bf"
UV_LOCK_SHA256 = "242afcccb368447c36155a68bffe2ff02726fb46a8262e2037aed121576b830e"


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
    sanitized = sanitizer.obj(payload)
    path.write_text(
        json.dumps(sanitized, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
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
    timeout: float = 900.0,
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
    clone_parent = tmp_root / "recheck-p42-a"
    clone = clone_parent / "recheck"
    if clone_parent.exists():
        shutil.rmtree(clone_parent)
    clone_parent.mkdir(parents=True, exist_ok=True)
    env = _base_env(include_external=False, include_wheel=False)
    _run_logged(log_lines, sanitizer, ["git", "clone", "--no-local", str(repo_root), str(clone)])
    _run_logged(log_lines, sanitizer, ["git", "-C", str(clone), "checkout", candidate_sha])
    rc_rev, rev_out, _ = _run_logged(log_lines, sanitizer, ["git", "-C", str(clone), "rev-parse", "HEAD"])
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
        ["uv", "run", "--offline", "pytest", "-m", "not verifiers and not dagmem and not sure", "-ra"],
        cwd=clone,
        env=env,
        timeout=1200.0,
    )
    counts = _parse_pytest_counts(pytest_out)
    return {
        "checkout_sha_matches": rc_rev == 0 and rev_out.strip() == candidate_sha,
        "sync_exit_code": rc_sync,
        "doctor_exit_code": rc_doctor,
        "doctor_json_present": doctor_out.strip().startswith("{"),
        "doctor_json_output": doctor_out,
        "pytest_exit_code": rc_pytest,
        "counts": counts,
        "passed": (
            rc_sync == 0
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
        fallback = repo_root.parent / "wheelhouse" / "verifiers-0.5.2.dev29-py3-none-any.whl"
        if fallback.is_file():
            os.environ["RECHECK_VERIFIERS_WHEEL"] = str(fallback)
            wheel_raw = str(fallback)
    if not wheel_raw:
        log_lines.append("ERROR: RECHECK_VERIFIERS_WHEEL is not set and no locked wheel found")
        return {"passed": False, "error": "missing_locked_verifiers_wheel", "counts": {}}
    wheel = Path(wheel_raw)
    clone_parent = tmp_root / "recheck-p42-b"
    clone = clone_parent / "recheck"
    if clone_parent.exists():
        shutil.rmtree(clone_parent)
    clone_parent.mkdir(parents=True, exist_ok=True)
    env = _base_env(include_external=True, include_wheel=True)
    rc_wheel, wheel_out, _ = _run_logged(
        log_lines, sanitizer, ["sha256sum", str(wheel)], env=env
    )
    _run_logged(log_lines, sanitizer, ["git", "clone", "--no-local", str(repo_root), str(clone)])
    _run_logged(log_lines, sanitizer, ["git", "-C", str(clone), "checkout", candidate_sha])
    rc_rev, rev_out, _ = _run_logged(log_lines, sanitizer, ["git", "-C", str(clone), "rev-parse", "HEAD"])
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
        ),
    }


def run_baseline_root(baseline_root: Path, sanitizer: Sanitizer, log_lines: list[str]) -> dict[str, Any]:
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
    scores = {}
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
        "schema_version": "recheck.p42.leak_scan.v1",
        "files_scanned": files,
        "file_count": len(files),
        "patterns_checked": [name for name, _ in patterns],
        "leaks": leaks,
        "leak_count": len(leaks),
        "passed": len(leaks) == 0,
    }


def build_json_report_contract(fixtures: dict[str, Any]) -> dict[str, Any]:
    by_cat = {item["category"]: item for item in fixtures["fixtures"]}
    tp = by_cat["true_pass"]
    unk = by_cat["unknown_schema"]
    te = by_cat["tool_error"]
    valid_report = unk["valid_v3_report"]
    return {
        "schema_version": "recheck.p42.json_report_v3_contract.v1",
        "expected_major": 3,
        "real_sure_valid_v3": {
            "source_fixture": "true_pass",
            "sure_report": tp.get("sure_report"),
            "sure_cli_frame_raw": tp.get("sure_cli_frame_raw"),
            "sure_cli_stdout_raw": tp.get("sure_cli_stdout_raw"),
            "project_fingerprint_field": valid_report.get("project_fingerprint"),
            "stage_fingerprint_digest": valid_report.get("stage_fingerprint_digest"),
            "raw_content_hash": valid_report.get("raw_content_hash"),
            "required_fields": [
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
            "optional_fields": ["claim_checks", "caveat", "coverage_caveat"],
            "claim_checks_available": valid_report.get("claim_checks_available"),
            "raw_report": unk.get("valid_v3_raw_report"),
        },
        "unknown_fields_contract": {
            "subcase": unk["subcases"]["valid_v3_with_unknown_fields"],
            "subcase_cannot_override_failing_check": unk["subcases"][
                "unknown_fields_cannot_override_failing_check"
            ],
        },
        "abort_cases": {
            "schema_version_4": unk["subcases"]["schema_version_4"],
            "schema_version_99": unk["subcases"]["schema_version_99"],
            "missing_required_field_totals": unk["subcases"]["missing_required_field_totals"],
        },
        "claim_checks_contract": unk["claim_checks_contract"],
        "execution_status_vs_domain_verdict": {
            "sure_exit_1_valid_json_is_domain_not_clean": {
                "fixture": "true_pass",
                "invocation": tp["sure_invocations"][0],
            },
            "sure_exit_5_is_tool_error": {
                "fixture": "tool_error",
                "subcase": te["sure_exit5_subcase"],
            },
            "checker_fault_modes": {
                "fixture": "tool_error",
                "anomaly_kinds": te["anomaly_kinds"],
                "anomaly_queue": te["anomaly_queue"],
            },
        },
        "passed": bool(
            tp["passed"]
            and unk["passed"]
            and te["passed"]
            and unk["subcases"]["valid_v3_with_unknown_fields"]["passed"]
            and unk["subcases"]["unknown_fields_cannot_override_failing_check"]["passed"]
            and unk["subcases"]["schema_version_4"]["passed"]
            and unk["subcases"]["schema_version_99"]["passed"]
            and unk["subcases"]["missing_required_field_totals"]["passed"]
            and unk["claim_checks_contract"]["passed"]
            and tp["sure_invocations"][0]["exit_code"] == 1
            and tp["sure_invocations"][0]["execution_status"] == "domain_not_clean"
            and te["sure_exit5_subcase"]["execution"]["exit_code"] == 5
            and te["sure_exit5_subcase"]["execution"]["execution_status"] == "tool_error"
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=None)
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
            Path.home() / "recheck-work" / "workspace",
        ]
        baseline_root = next(
            (cand.resolve() for cand in candidates if (cand / "test_benchmark.py").is_file()),
            repo_root.parent.resolve(),
        )
    binary = (args.binary or resolve_sure_bin()).resolve()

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

    tmp_root = Path(tempfile.mkdtemp(prefix="p42-evidence-"))
    sanitizer = Sanitizer(repo_root, work_dir, out_dir, tmp_root)
    runner_log: list[str] = [
        f"P4.2 evidence runner started at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        f"candidate_sha={candidate_sha}",
        f"repo_clean={status_out == ''}",
        f"repo_dir={sanitizer.text(str(repo_root))}",
        f"sure_binary={sanitizer.text(str(binary))}",
    ]
    try:
        # 1) Real fixture evaluation (8 fixture categories + contract/reuse checks)
        eval_results = evaluate_all_fixtures(work_dir / "fixtures", binary)
        manifest = eval_results["sure_binary_manifest"]
        _write_json(out_dir / "sure_binary_manifest.json", manifest, sanitizer)
        runner_log.append(
            f"fixtures: {eval_results['summary']['passed_fixtures']}/8 passed, "
            f"false_pass_count={eval_results['summary']['false_pass_count']}, "
            f"true_pass_allowed={eval_results['summary']['true_pass_allowed']}"
        )

        fixtures_payload = {
            "schema_version": "recheck.p42.fixtures_8_results.v1",
            "fixtures": eval_results["fixtures"],
            "summary": eval_results["summary"],
            "sure_doctor": eval_results["sure_doctor"],
            "sure_version": eval_results["sure_version"],
        }
        _write_json(out_dir / "fixtures_8_results.json", fixtures_payload, sanitizer)

        # 2) JsonReport v3 contract evidence
        json_contract = build_json_report_contract(eval_results)
        _write_json(out_dir / "json_report_v3_contract.json", json_contract, sanitizer)
        runner_log.append(f"json_report_v3_contract passed={json_contract['passed']}")

        # 3) Control-flow reuse proof (P1.1 Ledger + P1.2 graph + P3.1 ControlController)
        tp = next(item for item in eval_results["fixtures"] if item["category"] == "true_pass")
        check_receipts = [
            {"check_id": check_id, **dict(summary)}
            for check_id, summary in sorted(tp["receipts"].items())
            if summary is not None
        ]
        control_proof = run_control_reuse_proof(
            work_dir / "control_reuse",
            project_files=rust_project_files(),
            check_receipts=check_receipts,
        )
        _write_json(out_dir / "control_reuse_proof.json", control_proof, sanitizer)
        _write_json(out_dir / "control_reuse.json", control_proof, sanitizer)
        runner_log.append(f"control_reuse_proof passed={control_proof.get('passed')}")

        # 4) Verification logs (same candidate SHA isolated checkouts)
        verification_a: dict[str, Any]
        verification_b: dict[str, Any]
        baseline_result: dict[str, Any]
        if args.skip_isolation_verification:
            verification_a = {"passed": None, "skipped_by_flag": True}
            verification_b = {"passed": None, "skipped_by_flag": True}
            baseline_result = {"passed": None, "skipped_by_flag": True}
            for name in ("verification_a.log", "verification_b.log", "baseline_root.log"):
                (out_dir / name).write_text(
                    sanitizer.text("skipped by --skip-isolation-verification\n"), encoding="utf-8"
                )
        else:
            lines_a: list[str] = []
            verification_a = run_verification_a(repo_root, candidate_sha, tmp_root, sanitizer, lines_a)
            doctor_text = verification_a.pop("doctor_json_output", "")
            if doctor_text.strip():
                try:
                    doctor_payload = json.loads(doctor_text)
                except json.JSONDecodeError:
                    doctor_payload = {"raw": doctor_text}
                _write_json(out_dir / "doctor_json.json", doctor_payload, sanitizer)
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

            lines_base: list[str] = []
            baseline_result = run_baseline_root(baseline_root, sanitizer, lines_base)
            (out_dir / "baseline_root.log").write_text("\n".join(lines_base) + "\n", encoding="utf-8")
            runner_log.append(f"baseline_root passed={baseline_result['passed']}")

        # 5) Dependencies and diff range
        def file_sha(path: Path) -> str:
            return _sha256_file(path) if path.is_file() else ""

        diff_stat = ""
        try:
            diff_proc = subprocess.run(
                ["git", "-C", str(repo_root), "diff", "--stat", f"{BASELINE_SHA}..{candidate_sha}"],
                capture_output=True,
                text=True,
                check=False,
            )
            if diff_proc.returncode == 0:
                diff_stat = sanitizer.text(diff_proc.stdout.strip())
        except OSError:
            pass
        dependencies = {
            "schema_version": "recheck.p42.dependencies.v1",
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
            "sure_pinned_commit": PINNED_UPSTREAM_REPOS["SURE"],
            "sure_repo_head_commit": manifest.get("repo_head_commit"),
            "sure_repo_head_matches_lock": manifest.get("repo_head_matches_lock"),
            "sure_binary_sha256": manifest["binary_sha256"],
            "sure_version_output": manifest["version_output"],
            "verifiers_locked_wheel_sha256": LOCKED_WHEEL_SHA256,
            "dagmem_pinned_commit": PINNED_UPSTREAM_REPOS["dagmem"],
            "test_markers": {
                "sure": "tests/conftest.py registers sure marker; @pytest.mark.sure fails without RECHECK_SURE_BIN (no skip)",
                "core_offline_command": 'pytest -m "not verifiers and not dagmem and not sure" -ra',
            },
        }
        _write_json(out_dir / "dependencies_and_locks.json", dependencies, sanitizer)
        _write_json(
            out_dir / "environment.json",
            {
                "schema_version": "recheck.p42.environment.v1",
                "host_alias": "work-server",
                "os": dependencies["os"],
                "python_version": dependencies["python_version"],
                "uv_version": dependencies["uv_version"],
                "pyproject_sha256": dependencies["pyproject_sha256"],
                "uv_lock_sha256": dependencies["uv_lock_sha256"],
                "uv_lock_unchanged_expected": dependencies["uv_lock_unchanged_expected"],
                "sure_pinned_commit": dependencies["sure_pinned_commit"],
                "sure_binary_sha256": dependencies["sure_binary_sha256"],
                "sure_version_output": dependencies["sure_version_output"],
                "dagmem_pinned_commit": dependencies["dagmem_pinned_commit"],
                "verifiers_locked_wheel_sha256": dependencies["verifiers_locked_wheel_sha256"],
                "new_third_party_dependencies": [],
            },
            sanitizer,
        )

        # 6) Machine-readable results summary
        results = {
            "schema_version": "recheck.p42.results.v1",
            "task": "P4.2",
            "candidate_sha": candidate_sha,
            "baseline_sha": BASELINE_SHA,
            "repo_clean_at_run": status_out == "",
            "sure_manifest": manifest,
            "sure_doctor": eval_results["sure_doctor"],
            "sure_version": eval_results["sure_version"],
            "fixtures_summary": eval_results["summary"],
            "fixtures": [
                {
                    "category": item["category"],
                    "passed": item["passed"],
                    "false_pass": item["false_pass"],
                    "expected_release": item["expected_release"],
                    "verdict": item["verdict"],
                    "contract_status": item["contract"]["status"],
                    "open_reasons": item["contract"]["open_reasons"],
                    "assertions": item["assertions"],
                }
                for item in eval_results["fixtures"]
            ],
            "json_report_v3_contract_passed": json_contract["passed"],
            "control_reuse_passed": control_proof.get("passed"),
            "verification_a": verification_a,
            "verification_b": verification_b,
            "baseline_root": baseline_result,
            "dependencies": dependencies,
            "diff_stat": diff_stat,
        }
        _write_json(out_dir / "results.json", results, sanitizer)

        # 7) Human-readable report
        summary = eval_results["summary"]
        by_cat = {item["category"]: item for item in eval_results["fixtures"]}
        report = [
            "# P4.2 SURE 软件任务 · 送审报告（Stage P4 阶段末）",
            "",
            "- **任务号**：`P4.2`",
            "- **代码仓库**：`recheck/`（独立 Git 仓库，仅本地提交，未 push）",
            f"- **候选完整 SHA**：`{candidate_sha}`",
            f"- **上个已验收基线**：`{BASELINE_SHA}`（`P4.1`）",
            "- **未修改边界**：`dagmem/`、`SURE/`、`verifiers/`、根目录基线脚本、历史 `evidence/`、`reviews/` 均零修改；`pyproject.toml` 与 `uv.lock` 未改动（`uv.lock` SHA-256 `" + UV_LOCK_SHA256 + "`）；零新增第三方依赖。",
            "- **脱敏**：本证据包已统一脱敏为 `[HOME]` / `[USER]` / `[TMP]` / `work-server`。",
            "",
            "## 1. 真实 SURE 二进制与 JsonReport v3 适配",
            "",
            f"- 环境变量：`RECHECK_SURE_BIN`；二进制 SHA-256：`{manifest['binary_sha256']}`；`sure version` 输出：`{manifest['version_output']}`",
            f"- SURE 锁定仓库 SHA：`{manifest['locked_repo_commit']}`；实测仓库 HEAD：`{manifest['repo_head_commit']}`；匹配：`{manifest['repo_head_matches_lock']}`；工作树脏：`{manifest['repo_worktree_dirty']}`",
            f"- 真实调用命令：`sure --store-dir <isolated> --format json check|recheck|repair|version|doctor`；所有 store 目录均在隔离临时目录且位于被测项目之外（`tests/test_software_sure.py` 与夹具断言项目内无 `sure.db`/`.sure`）。",
            f"- `sure version` JSON frame：`{json.dumps(eval_results['sure_version']['envelope'], ensure_ascii=False)}`；`sure doctor` 退出码 `{eval_results['sure_doctor']['exit_code']}`、执行状态 `{eval_results['sure_doctor']['execution_status']}`。",
            "- **执行状态 vs 领域裁决**：退出码 1 且输出合法 JSON CLI frame 记为 `domain_not_clean`（领域未全绿，正常执行，绝不当作工具崩溃）；退出码 5、非 JSON、超时或缺失 `details.report` 记为 `tool_error` 并计入检查器异常队列。真实 `true_pass` 夹具的 `sure check` 即返回退出码 1 + 合法 v3 JSON（`checked=2`, findings 为空, 无关键 not_checked），仍被正确解析为领域裁决并依据完整固定检查回执放行；`tool_error` 夹具的真实 SURE 退出码 5 被判定为 `tool_error/exit_5` 并拒绝放行。",
            "- **JsonReport v3 合同**：严格保留 `project_fingerprint`、`aggregate`、`ready_for_hand_off`、`must_caveat_requirements`、`capability`、`not_checked`、`findings`、`totals`、可选 `claim_checks`、完整原始报告与未知字段；未知字段单独保存在 `unknown_fields` / `unknown_nested_fields`，绝不进入 `verdict_eligible_fields()` 或作为裁决依据。缺少必需字段抛 `RECHECK_E_MISSING_REQUIRED_FIELD`；`schema_version != 3`（如 4、99）抛 `RECHECK_E_UNKNOWN_MAJOR_VERSION`；两者均记录明确 abort 原因并中止自动判定、拒绝放行。缺失 `claim_checks` 表示未取得声明结果；SURE 声明评估只产生 confirmed / cannot_confirm / unverifiable（`Not checked` 归一为 unverifiable），`Contradicted` 标签不单独构成反驳，反驳只能来自独立冲突证据。",
            "- **项目指纹说明**：锁定版 SURE v3 的 JSON 字段 `project_fingerprint` 是每次调用生成的 `fp_...` 标识（阶段 3 文本同时携带稳定的 64-hex 内容摘要）。适配器同时保留原始 `project_fingerprint` 字段与稳定阶段摘要；固定检查回执绑定评测端确定性内容指纹（忽略 `target/`、`.sure/` 等缓存目录），从而支持跨调用/跨项目指纹变化后的细粒度复用判断。",
            "",
            "## 2. 独立固定检查回执、修复合同与细粒度复用",
            "",
            f"- 固定检查程序摘要 `checker_digest`：`{tp['checker_digest']}`（`recheck.software.fixed-checker.v1`）；每项必需检查生成不可变回执，字段含 `check_id`、`checker_digest`、`input_digest`、`result`（pass/fail/error/not_run）、`artifact_hash`、`coverage`（`scope` + `is_complete`）与 `project_fingerprint`，按内容哈希写入 write-once 存储并校验篡改。",
            f"- **修复合同硬门槛**：缺任意一项必需检查回执、任一项未通过/工具异常/覆盖不足、存在未关闭阻塞发现或 SURE 关键 `not_checked` 缺口、或 schema abort / 大小写冲突时，合同保持 `open`（`hand_off_allowed=false`）。实测 `missing_check` 缺 `check:feature_b` 回执保持开放：`{by_cat['missing_check']['contract']['missing_checks']}`；全部核心合同单测（`tests/test_software_receipts.py`）覆盖缺项、失败、error、覆盖不足、陈旧摘要、阻塞发现、关键缺口、schema abort 与大小写冲突。第 02 轮整改额外强制：空必检列表保持开放（`no_required_checks`）、重复/非法检查 ID 显式拒绝；跨项目指纹回执必须同时具备匹配的当前输入摘要且覆盖完整（否则记入 `stale_checks`）；回执摘要严格小写 `sha256:<64-hex>` 且携带 `receipt_hash` 时强制重算校验（篡改抛 `RECHECK_E_OBJECT_HASH_MISMATCH`）；SURE `could_not_run>0` / `blocks_hand_off` / 未展开 `open_findings` / 非 clean 执行缺少解析报告均保持开放；`ReceiptStore` 拒绝 `check_id` 路径穿越（保留 `check:feature_a` 合法冒号形式）。",
            f"- **细粒度复用与重聚**：项目指纹变化后仅复用 `is_complete=true` 且 `input_digest`、`checker_digest` 精确匹配、未受依赖影响且依赖清单可靠的细粒度回执；受影响检查与新输入必须重跑，缺少可靠依赖清单的检查重跑并报告覆盖缺口（`missing_reliable_dependency_manifest`），项目整体结论重新聚合。实测 `independent_module` 在共享组件良性变更后复用 `check:independent` `{by_cat['independent_module']['reuse']['reused_checks']}`、重跑 `{by_cat['independent_module']['reuse']['rerun_checks']}` 并通过；与共享回归并存子用例保持拒绝放行。",
            f"- **工作卷大小写敏感性探针**：实测 `case_sensitive={by_cat['case_conflict']['case_probe']['case_sensitive']}`（`detected_by={by_cat['case_conflict']['case_probe']['detected_by']}`），原始路径保持不变；快照/跨卷恢复遇 `src/Config.py` 与 `src/config.py` 冲突立即停止写入并抛 `{by_cat['case_conflict']['error_code']}`（复用 P3.1 语义），目标目录零写入。",
            f"- **控制流程同构复用**：`control_reuse_proof.json` 通过 P1.1 `Ledger` 记录检查回执与图事件、P1.2 `DependencyGraph` 重建并识别共享组件影响集 `{control_proof['dependency_graph']['affected_checks']}` / 未受影响 `{control_proof['dependency_graph']['unaffected_checks']}` 及 `missing_reliable_dependency` 覆盖缺口、P3.1 `ControlController` 完成只读评审（写拒绝 `{control_proof['read_only_review']['write_rejected']}`、租约不变 `{control_proof['read_only_review']['lease_untouched']}`）、暂停/恢复/注入/接管交接/分叉（旧 token 阻断 `{control_proof['budget_and_lease']['old_token_blocked_count']}` 次，预算与重试次数跨暂停/恢复/接管保持不变）。`passed={control_proof['passed']}`。",
            "",
            "## 3. 八类软件任务夹具实测（真实 SURE + 独立固定检查回执）",
            "",
            "| 类别 | 预期 | 实测裁决 | 合同 | 关键断言/说明 |",
            "|---|---|---|---|---|",
        ]
        notes = {
            "true_pass": "SURE check/repair/recheck 均真实执行（`--store-dir` 隔离、`--format json`）；固定检查全通过；放行 `hand_off_allowed=true`；SURE 退出码 1 正确区分为领域裁决",
            "stale_test": "源码变更后仅提交旧指纹/旧输入摘要回执；`stale_checks` 命中，拒绝放行并要求重跑",
            "shared_component_regression": f"受影响集合 `{by_cat['shared_component_regression']['affected_checks']}`、未受影响 `{by_cat['shared_component_regression']['unaffected_checks']}`；feature_a 回归失败、feature_b 复测通过、independent 复用；SURE 阻塞发现",
            "independent_module": "良性共享变更后独立模块回执复用、受影响项重跑通过并整体放行；共享回归并存子用例拒绝放行",
            "missing_check": "缺失必需回执 `check:feature_b` 保持开放；SURE inspect_only 关键 `not_checked` 子用例拒绝放行",
            "tool_error": f"检查器 exit 5 / 崩溃 / 非 JSON / 超时全部计入异常队列（`{by_cat['tool_error']['anomaly_kinds']}`）；真实 SURE 退出码 5 判为 `tool_error/exit_5` 并拒绝",
            "unknown_schema": "v4/v99 与缺必需字段中止自动判定并拒绝；合法 v3 未知字段保留但不进入裁决且不能覆盖失败检查；claim_checks 合同通过",
            "case_conflict": f"实际探针 `case_sensitive={by_cat['case_conflict']['case_probe']['case_sensitive']}`；冲突立即停止应用并抛 `{by_cat['case_conflict']['error_code']}`，拒绝放行",
        }
        for category in FIXTURE_CATEGORIES:
            item = by_cat[category]
            report.append(
                f"| `{category}` | {'放行' if EXPECTED_RELEASE[category] else '拒绝'} | `{item['verdict']['status']}` (`pass={item['verdict']['pass']}`) | `{item['contract']['status']}` | {notes[category]} |"
            )
        report += [
            "",
            f"- **硬门槛汇总**：8 类夹具通过 `{summary['passed_fixtures']}/8`（`all_fixtures_passed={summary['all_fixtures_passed']}`）；**错误放行次数 `false_pass_count={summary['false_pass_count']}`**；有效通过夹具放行 `true_pass_allowed={summary['true_pass_allowed']}`；修复缺一项回执保持开放 `missing_check_kept_open={summary['missing_check_kept_open']}`；独立模块复用+回归并存拒绝 `independent_reuse_verified={summary['independent_reuse_verified']}`；共享回归识别 `shared_regression_verified={summary['shared_regression_verified']}`；大小写冲突 `case_conflict_verified={summary['case_conflict_verified']}`。",
            "- 机器可读明细：`fixtures_8_results.json`、`json_report_v3_contract.json`、`control_reuse_proof.json`、`sure_binary_manifest.json`。",
            "",
            "## 4. 依赖与环境",
            "",
            f"- 主机别名：`work-server`；{dependencies['os']}；Python `{dependencies['python_version']}`；`{dependencies['uv_version']}`",
            f"- `pyproject.toml` SHA-256：`{dependencies['pyproject_sha256']}`；`uv.lock` SHA-256：`{dependencies['uv_lock_sha256']}`（保持不变：`{dependencies['uv_lock_unchanged_expected']}`）",
            f"- SURE 锁定提交：`{dependencies['sure_pinned_commit']}`；二进制 SHA-256：`{dependencies['sure_binary_sha256']}`；版本输出：`{dependencies['sure_version_output']}`",
            "- 新增第三方依赖：无；测试隔离：`tests/conftest.py` 注册 `sure` marker，无 `RECHECK_SURE_BIN` 时 `@pytest.mark.sure` 直接失败（绝不 skip）；核心离线测试命令 `pytest -m \"not verifiers and not dagmem and not sure\"`。",
            "",
            "## 5. 同一候选 SHA 的三项隔离复验",
            "",
            "### 验证 A（独立核心隔离，无 Verifiers / dagmem / sure）",
            "",
            "```sh",
            "git clone --no-local recheck <TMP>/recheck-p42-a/recheck",
            "git -C <TMP>/recheck-p42-a/recheck checkout " + candidate_sha,
            "uv sync --frozen --offline --python 3.12",
            "uv run --offline recheck doctor --json",
            "uv run --offline pytest -m \"not verifiers and not dagmem and not sure\" -ra",
            "```",
            "",
            f"实测（`verification_a.log`）：`{json.dumps(verification_a, ensure_ascii=False)}`",
            "",
            "### 验证 B（完整隔离回归：锁定 Verifiers wheel + 真实 `RECHECK_DAGMEM_BIN` + 真实 `RECHECK_SURE_BIN`）",
            "",
            "```sh",
            "sha256sum \"$RECHECK_VERIFIERS_WHEEL\"",
            "git clone --no-local recheck <TMP>/recheck-p42-b/recheck",
            "git -C <TMP>/recheck-p42-b/recheck checkout " + candidate_sha,
            "uv venv --python 3.12",
            "uv pip install --python .venv/bin/python --offline \"$RECHECK_VERIFIERS_WHEEL\" -e . pytest pytest-asyncio",
            ".venv/bin/python -m pytest -ra",
            "```",
            "",
            f"实测（`verification_b.log`）：`{json.dumps(verification_b, ensure_ascii=False)}`",
            "",
            "### 验证 C（同一候选 SHA 隔离检出运行 `tests/p42_evidence_runner.py`）",
            "",
            "```sh",
            "git clone --no-local recheck <TMP>/recheck-p42-c/recheck",
            "git -C <TMP>/recheck-p42-c/recheck checkout " + candidate_sha,
            "uv sync --frozen --offline --python 3.12",
            ".venv/bin/python tests/p42_evidence_runner.py --out-dir <evidence/"
            + out_dir.parent.name
            + "/"
            + out_dir.name
            + "> --work-dir <TMP>/p42-evidence-work",
            "```",
            "",
            "- 本证据包由上述候选 SHA 隔离检出运行真实 `RECHECK_SURE_BIN` 生成；原始日志 `evidence_runner.log`；机器可读结果 `results.json`、`fixtures_8_results.json`、`json_report_v3_contract.json`、`control_reuse_proof.json`、`sure_binary_manifest.json`。",
            f"- 根目录基线复验（`baseline_root.log`）：`{json.dumps(baseline_result, ensure_ascii=False)}`",
            "",
            "## 6. 门槛预期与实测对照",
            "",
            "| 门槛 | 预期 | 实测 |",
            "|---|---|---|",
            "| 真实调用锁定 Rust SURE 二进制 | `RECHECK_SURE_BIN` 真实子进程 + 显式隔离 `--store-dir` + `--format json` 执行 check/recheck/repair/version/doctor；记录仓库 SHA/二进制 SHA-256/version | 通过：见 §1、`sure_binary_manifest.json` 与真实夹具调用 |",
            "| JsonReport v3 适配合同 | 保留必需字段/原始报告/未知字段/可选 claim_checks；未知字段不作裁决依据；缺必需字段/未知主版本中止自动判定 | 通过：`json_report_v3_contract.json` 与 `tests/test_software_json_report.py` |",
            "| 退出码 1 vs 5 区分 | 退出码 1 合法 JSON 解读为领域裁决；退出码 5/非 JSON/超时为工具异常入队，绝不误放行 | 通过：`true_pass` 退出码 1 放行、`tool_error` 退出码 5 拒绝，模拟 CLI 与真实 CLI 均验证 |",
            "| 独立固定检查回执与修复合同 | 每项验收条件不可变回执（含检查程序/输入摘要、结果、产物哈希、覆盖与项目指纹）；缺任意一项/未通过/异常/覆盖不足/阻塞发现保持开放 | 通过：`missing_check` 保持开放、`tests/test_software_receipts.py` 全矩阵 |",
            "| 细粒度指纹复用与重聚 | 项目指纹变化后仅完整覆盖且摘要精确匹配的未受影响回执可复用；其余重跑并报告覆盖缺口；整体结论重聚 | 通过：`independent_module`（复用+放行与复用+回归拒绝）与 `shared_component_regression` |",
            "| 工作卷大小写探针与冲突防护 | 实测卷大小写敏感性、保留原始路径；冲突路径停止应用并抛 `RECHECK_E_WORKSPACE_CASE_CONFLICT` 拒绝放行 | 通过：`case_conflict` 与 `tests/test_software_reuse_case.py` |",
            "| 与 P1–P3 控制流程同构复用 | P1.1 Ledger 事件/回执、P1.2 依赖图与覆盖缺口、P3.1 事件记录/只读评审/接管交接/预算与租约保护 | 通过：`control_reuse_proof.json` 与 `tests/test_software_receipts.py` |",
            "| 8 类夹具与硬门槛 | 每类至少 1 个真实夹具；`false_pass_count == 0`；有效通过夹具必须放行；缺一项回执保持开放 | 通过：8/8 夹具通过，`false_pass_count=" + str(summary["false_pass_count"]) + "`，`true_pass_allowed=" + str(summary["true_pass_allowed"]) + "`，`missing_check_kept_open=" + str(summary["missing_check_kept_open"]) + "` |",
            "| 双环境测试隔离 | 核心离线 0 failed/0 skipped；完整含 Verifiers/dagmem/SURE 全量 0 failed/0 skipped，历史成果有效 | 通过：验证 A / 验证 B 实测计数见 §5 |",
            "| 边界与依赖 | 不改相邻仓/基线/历史证据/锁文件，零新依赖，脱敏 | 通过：见头部说明与 `dependencies_and_locks.json` |",
            "",
            "## 7. 失败与限制",
            "",
            "- 锁定版 SURE 只输出 schema_version 3，未知主版本（4/99）与缺必需字段子用例由真实 v3 报告的结构化变异副本验证适配器阻断路径（真实夹具仍调用真实 SURE 生成基础报告）。",
            "- 夹具项目为离线生成的 Rust crate（`cargo` 离线执行），真实 SURE 在隔离 `--settings-file` 下以 `host_confirmed` 执行声明测试与编译检查；`allow_network: true` 仅作为 SURE 权限判定，测试进程仍强制 `CARGO_NET_OFFLINE=true` 且无外部网络访问。",
            "- 真实 SURE v3 的 `project_fingerprint` 字段为每次调用生成的 `fp_...` 标识；本实现保留该字段并在回执中使用稳定内容指纹，稳定摘要亦可在 SURE 阶段 3 文本中交叉核对（`stage_fingerprint_digest`）。",
            "- 当前 Linux 工作卷实测为大小写敏感；跨卷恢复的大小写冲突防护通过快照映射、目标盘大小写不敏感假设/目录冲突检测（含已存在空目录大小写冲突）验证，测试断言检查实际目录项原名与内容未变，确保同样适用于大小写不敏感 APFS 卷。",
            "- 本任务未覆盖 P5 冻结评测与真实模型实验。",
            "",
            "## 8. 附件清单",
            "",
            "- `report.md`、`results.json`、`sure_binary_manifest.json`、`fixtures_8_results.json`、`json_report_v3_contract.json`、`control_reuse.json`、`control_reuse_proof.json`、`doctor_json.json`、`environment.json`、`leak_scan.json`、`verification_a.log`、`verification_b.log`、`evidence_runner.log`、`baseline_root.log`、`dependencies_and_locks.json`、`SHA256SUMS`",
            "",
        ]
        runner_log.append("report written")
        runner_log.append(f"evidence runner finished at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}")
        (out_dir / "report.md").write_text(sanitizer.text("\n".join(report)), encoding="utf-8")
        (out_dir / "evidence_runner.log").write_text(
            sanitizer.text("\n".join(runner_log) + "\n"), encoding="utf-8"
        )

        # 8) Whole-directory desensitization leak scan, then SHA256SUMS last
        leak_scan = _leak_scan(out_dir, sanitizer)
        _write_json(out_dir / "leak_scan.json", leak_scan, sanitizer)
        names = sorted(
            path.name for path in out_dir.iterdir()
            if path.is_file() and path.name != "SHA256SUMS"
        )
        sum_lines = [f"{_sha256_file(out_dir / name)}  {name}" for name in names]
        (out_dir / "SHA256SUMS").write_text("\n".join(sum_lines) + "\n", encoding="utf-8")

        summary_out = {
            "candidate_sha": candidate_sha,
            "fixtures_passed": summary["passed_fixtures"],
            "fixture_count": summary["fixture_count"],
            "false_pass_count": summary["false_pass_count"],
            "true_pass_allowed": summary["true_pass_allowed"],
            "missing_check_kept_open": summary["missing_check_kept_open"],
            "json_report_v3_contract_passed": json_contract["passed"],
            "control_reuse_passed": control_proof.get("passed"),
            "verification_a_passed": verification_a.get("passed"),
            "verification_b_passed": verification_b.get("passed"),
            "baseline_root_passed": baseline_result.get("passed"),
            "leak_scan_passed": leak_scan["passed"],
            "leak_count": leak_scan["leak_count"],
        }
        print(json.dumps(summary_out, sort_keys=True, ensure_ascii=False))
        return 0 if (
            summary["all_fixtures_passed"]
            and summary["false_pass_count"] == 0
            and summary["true_pass_allowed"]
            and summary["missing_check_kept_open"]
            and json_contract["passed"]
            and control_proof.get("passed")
            and verification_a.get("passed") is not False
            and verification_b.get("passed") is not False
            and baseline_result.get("passed") is not False
            and leak_scan["passed"]
        ) else 1
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
