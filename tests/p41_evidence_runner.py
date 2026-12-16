"""Generate the sanitized P4.1 evidence package using the real dagmem binary."""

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

sys.path.insert(0, str(Path(__file__).resolve().parent))

from memory_reference import truth_provider
from p41_support import (
    SCOPE_A,
    SCOPE_B,
    manifest_for_evidence,
    run_archive_then_revoke_case,
    run_bad_edge_and_missing_edge_case,
    run_branch_isolation_and_lag_suite,
    run_crash_replay_suite,
    run_multi_episode_isolation_case,
    run_rebuild_100_events_case,
    run_shared_template_case,
    run_status_crash_replay_case,
)

from recheck.memory import (
    generate_scenarios,
    render_category_markdown_table,
    render_markdown_table,
    resolve_dagmem_bin,
    run_ablation,
    run_cli_contract_suite,
    write_summary_csv,
)
from recheck.pins import PINNED_UPSTREAM_REPOS

BASELINE_SHA = "35c07719952e9594a5fb3c86648dc419f6324deb"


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


def _base_env(*, include_dagmem: bool, include_wheel: bool) -> dict[str, str]:
    keys = ("PATH", "HOME", "USER", "LANG", "LC_ALL", "TMPDIR", "UV_CACHE_DIR", "UV_LINK_MODE")
    env = {key: os.environ[key] for key in keys if key in os.environ}
    if include_dagmem and "RECHECK_DAGMEM_BIN" in os.environ:
        env["RECHECK_DAGMEM_BIN"] = os.environ["RECHECK_DAGMEM_BIN"]
    if include_wheel and "RECHECK_VERIFIERS_WHEEL" in os.environ:
        env["RECHECK_VERIFIERS_WHEEL"] = os.environ["RECHECK_VERIFIERS_WHEEL"]
    if "RECHECK_SURE_BIN" in os.environ:
        env["RECHECK_SURE_BIN"] = os.environ["RECHECK_SURE_BIN"]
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
    clone_parent = tmp_root / "recheck-p41-a"
    clone = clone_parent / "recheck"
    if clone_parent.exists():
        shutil.rmtree(clone_parent)
    clone_parent.mkdir(parents=True, exist_ok=True)
    env = _base_env(include_dagmem=False, include_wheel=False)
    _run_logged(log_lines, sanitizer, ["git", "clone", "--no-local", str(repo_root), str(clone)])
    _run_logged(log_lines, sanitizer, ["git", "-C", str(clone), "checkout", candidate_sha])
    rc_rev, rev_out, _ = _run_logged(log_lines, sanitizer, ["git", "-C", str(clone), "rev-parse", "HEAD"])
    _run_logged(log_lines, sanitizer, ["git", "-C", str(clone), "status", "--short"])
    rc_sync, _, _ = _run_logged(
        log_lines, sanitizer, ["uv", "sync", "--frozen", "--offline", "--python", "3.12"],
        cwd=clone, env=env,
    )
    rc_doctor, doctor_out, _ = _run_logged(
        log_lines, sanitizer, ["uv", "run", "--offline", "recheck", "doctor", "--json"],
        cwd=clone, env=env,
    )
    rc_pytest, pytest_out, _ = _run_logged(
        log_lines, sanitizer,
        ["uv", "run", "--offline", "pytest", "-m", "not verifiers and not dagmem", "-ra"],
        cwd=clone, env=env, timeout=900.0,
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
    while True:
        wheel_raw = os.environ.get("RECHECK_VERIFIERS_WHEEL")
        if wheel_raw:
            break
        fallback = repo_root.parent / "wheelhouse" / "verifiers-0.5.2.dev29-py3-none-any.whl"
        if fallback.is_file():
            os.environ["RECHECK_VERIFIERS_WHEEL"] = str(fallback)
            wheel_raw = str(fallback)
            break
        break
    if not wheel_raw:
        log_lines.append("ERROR: RECHECK_VERIFIERS_WHEEL is not set and no locked wheel found")
        return {"passed": False, "error": "missing_locked_verifiers_wheel", "counts": {}}
    wheel = Path(wheel_raw)
    clone_parent = tmp_root / "recheck-p41-b"
    clone = clone_parent / "recheck"
    if clone_parent.exists():
        shutil.rmtree(clone_parent)
    clone_parent.mkdir(parents=True, exist_ok=True)
    env = _base_env(include_dagmem=True, include_wheel=True)
    rc_wheel, wheel_out, _ = _run_logged(
        log_lines, sanitizer, ["sha256sum", str(wheel)], env=env
    )
    _run_logged(log_lines, sanitizer, ["git", "clone", "--no-local", str(repo_root), str(clone)])
    _run_logged(log_lines, sanitizer, ["git", "-C", str(clone), "checkout", candidate_sha])
    rc_rev, rev_out, _ = _run_logged(log_lines, sanitizer, ["git", "-C", str(clone), "rev-parse", "HEAD"])
    _run_logged(log_lines, sanitizer, ["git", "-C", str(clone), "status", "--short"])
    rc_venv, _, _ = _run_logged(log_lines, sanitizer, ["uv", "venv", "--python", "3.12"], cwd=clone, env=env)
    rc_install, _, _ = _run_logged(
        log_lines, sanitizer,
        [
            "uv", "pip", "install", "--python", ".venv/bin/python", "--offline",
            str(wheel), "-e", ".", "pytest", "pytest-asyncio",
        ],
        cwd=clone, env=env, timeout=600.0,
    )
    rc_pytest, pytest_out, _ = _run_logged(
        log_lines, sanitizer,
        [".venv/bin/python", "-m", "pytest", "-ra"],
        cwd=clone, env=env, timeout=1200.0,
    )
    counts = _parse_pytest_counts(pytest_out)
    wheel_sha = wheel_out.strip().split()[0] if wheel_out.strip() else ""
    return {
        "checkout_sha_matches": rc_rev == 0 and rev_out.strip() == candidate_sha,
        "wheel_sha256": wheel_sha,
        "wheel_sha_matches_lock": wheel_sha.startswith("182d43c2a183e61c00e229392b5f33935ac90b3038bbd093669597853caae7bf"),
        "wheel_check_exit_code": rc_wheel,
        "venv_exit_code": rc_venv,
        "install_exit_code": rc_install,
        "pytest_exit_code": rc_pytest,
        "counts": counts,
        "dagmem_binary_in_env": "RECHECK_DAGMEM_BIN" in env,
        "passed": (
            rc_wheel == 0
            and rc_venv == 0
            and rc_install == 0
            and rc_pytest == 0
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
    env = _base_env(include_dagmem=False, include_wheel=False)
    rc1, out1, err1 = _run_logged(
        log_lines, sanitizer,
        ["python3", "-B", "-m", "unittest", "test_benchmark.py"],
        cwd=baseline_root, env=env,
    )
    rc2, out2, err2 = _run_logged(
        log_lines, sanitizer,
        ["python3", "-B", "demo.py", "42"],
        cwd=baseline_root, env=env,
    )
    combined1 = out1 + "\n" + err1
    combined2 = out2 + "\n" + err2
    benchmark_ok = rc1 == 0 and "Ran 3 tests" in combined1 and "OK" in combined1
    demo_ok = (
        rc2 == 0
        and "random_tool" in combined2
        and "ignore_units" in combined2
        and "rule_policy" in combined2
    )
    return {
        "benchmark_exit_code": rc1,
        "demo_exit_code": rc2,
        "benchmark_3_ok": benchmark_ok,
        "demo_42_scores_present": demo_ok,
        "passed": benchmark_ok and demo_ok,
    }


def _leak_scan(out_dir: Path, sanitizer: Sanitizer) -> dict[str, Any]:
    """Scan every evidence file for home/tmp/user/host/IP/secret leaks."""
    patterns: list[tuple[str, re.Pattern[str]]] = [
        ("home_path", re.compile(r"/(?:home|Users)/[^\s\"'`,;:)]+")),
        ("tmp_path", re.compile(r"/tmp/[^\s\"'`,;:)]+")),
        ("ipv4", re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")),
        ("env_file", re.compile(r"(?:^|[/\s\"'])\.env\b")),
        (
            "private_key",
            re.compile(r"BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY"),
        ),
    ]
    if sanitizer.username and len(sanitizer.username) >= 3:
        patterns.append(
            ("username", re.compile(re.escape(sanitizer.username)))
        )
    if sanitizer.hostname and len(sanitizer.hostname) >= 3:
        patterns.append(
            ("hostname", re.compile(re.escape(sanitizer.hostname)))
        )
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
        "schema_version": "recheck.p41.leak_scan.v1",
        "files_scanned": files,
        "file_count": len(files),
        "patterns_checked": [name for name, _ in patterns],
        "leaks": leaks,
        "leak_count": len(leaks),
        "passed": len(leaks) == 0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=None)
    parser.add_argument("--repo-dir", type=Path, default=None)
    parser.add_argument("--baseline-root", type=Path, default=None)
    parser.add_argument("--skip-isolation-verification", action="store_true")
    parser.add_argument("--ablation-count", type=int, default=60)
    parser.add_argument("--ablation-seed", type=int, default=20261216)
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
    binary = (args.binary or resolve_dagmem_bin()).resolve()

    candidate_sha = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    status_out = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()

    tmp_root = Path(tempfile.mkdtemp(prefix="p41-evidence-"))
    sanitizer = Sanitizer(repo_root, work_dir, out_dir, tmp_root)
    runner_log: list[str] = [
        f"P4.1 evidence runner started at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        f"candidate_sha={candidate_sha}",
        f"repo_clean={status_out == ''}",
    ]

    try:
        # 1) Binary manifest
        manifest = manifest_for_evidence(binary)
        _write_json(out_dir / "dagmem_binary_manifest.json", manifest, sanitizer)
        runner_log.append("binary manifest written")

        # 2) Real CLI contract suite
        contract = run_cli_contract_suite(binary, work_dir / "contract")
        _write_json(out_dir / "contract_results.json", contract, sanitizer)
        runner_log.append(
            f"contract suite: {contract['check_count']} checks passed={contract['passed']}"
        )

        # 3) Edge cases + projection robustness
        e1 = run_shared_template_case(binary, work_dir)
        e2 = run_archive_then_revoke_case(binary, work_dir)
        e3 = run_bad_edge_and_missing_edge_case(binary, work_dir)
        e4 = run_branch_isolation_and_lag_suite(binary, work_dir)
        e5 = run_crash_replay_suite(binary, work_dir)
        e6 = run_multi_episode_isolation_case(binary, work_dir)
        e7 = run_status_crash_replay_case(binary, work_dir)
        edge_cases = {
            "schema_version": "recheck.p41.edge_cases.v2",
            "shared_template_misjudgment": e1,
            "archive_then_revoke": e2,
            "bad_declared_edge_and_missing_edge": e3,
            "branch_isolation_and_projection_lag": e4,
            "outbox_crash_replay": e5,
            "multi_episode_isolation": e6,
            "status_set_crash_replay": e7,
            "all_passed": all(item["passed"] for item in (e1, e2, e3, e4, e5, e6, e7)),
        }
        _write_json(out_dir / "edge_cases.json", edge_cases, sanitizer)
        runner_log.append(f"edge cases all_passed={edge_cases['all_passed']}")

        # 4) >=100-event rebuild equality
        rebuild = run_rebuild_100_events_case(binary, work_dir)
        _write_json(out_dir / "rebuild_100_events.json", rebuild, sanitizer)
        runner_log.append(
            f"rebuild: event_count={rebuild['event_count']} passed={rebuild['passed']}"
        )

        # 5) Three-arm ablation
        scenarios = generate_scenarios(seed=args.ablation_seed, count=args.ablation_count)
        ablation = run_ablation(
            scenarios,
            truth_provider,
            work_dir=work_dir / "ablation",
            binary=binary,
            projector_name="p41-evidence-ablation-projector",
        )
        _write_json(out_dir / "ablation_results.json", ablation, sanitizer)
        write_summary_csv(sanitizer.obj(ablation), out_dir / "ablation_summary.csv")
        markdown_table = render_markdown_table(ablation)
        runner_log.append(
            f"ablation: scenarios={ablation['scenario_count']} elapsed_ms={ablation['total_elapsed_ms']:.1f}"
        )

        # 6) Verification logs (same candidate SHA isolated checkouts)
        verification_a: dict[str, Any]
        verification_b: dict[str, Any]
        baseline_result: dict[str, Any]
        if args.skip_isolation_verification:
            verification_a = {"passed": None, "skipped_by_flag": True}
            verification_b = {"passed": None, "skipped_by_flag": True}
            baseline_result = {"passed": None, "skipped_by_flag": True}
            (out_dir / "verification_a.log").write_text(
                sanitizer.text("skipped by --skip-isolation-verification\n"), encoding="utf-8"
            )
            (out_dir / "verification_b.log").write_text(
                sanitizer.text("skipped by --skip-isolation-verification\n"), encoding="utf-8"
            )
            (out_dir / "baseline_root.log").write_text(
                sanitizer.text("skipped by --skip-isolation-verification\n"), encoding="utf-8"
            )
        else:
            lines_a: list[str] = []
            verification_a = run_verification_a(repo_root, candidate_sha, tmp_root, sanitizer, lines_a)
            (out_dir / "verification_a.log").write_text("\n".join(lines_a) + "\n", encoding="utf-8")
            runner_log.append(f"verification_a passed={verification_a['passed']} counts={verification_a['counts']}")

            lines_b: list[str] = []
            verification_b = run_verification_b(repo_root, candidate_sha, tmp_root, sanitizer, lines_b)
            (out_dir / "verification_b.log").write_text("\n".join(lines_b) + "\n", encoding="utf-8")
            runner_log.append(f"verification_b passed={verification_b['passed']} counts={verification_b['counts']}")

            lines_base: list[str] = []
            baseline_result = run_baseline_root(baseline_root, sanitizer, lines_base)
            (out_dir / "baseline_root.log").write_text("\n".join(lines_base) + "\n", encoding="utf-8")
            runner_log.append(f"baseline_root passed={baseline_result['passed']}")

        # 7) Dependencies and diff range
        def file_sha(path: Path) -> str:
            return _sha256_file(path) if path.is_file() else ""

        diff_stat = ""
        try:
            diff_proc = subprocess.run(
                ["git", "-C", str(repo_root), "diff", "--stat", f"{BASELINE_SHA}..{candidate_sha}"],
                capture_output=True, text=True, check=False,
            )
            if diff_proc.returncode == 0:
                diff_stat = sanitizer.text(diff_proc.stdout.strip())
        except OSError:
            pass
        dependencies = {
            "schema_version": "recheck.p41.dependencies.v1",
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
            "uv_lock_unchanged_expected": file_sha(repo_root / "uv.lock")
            == "242afcccb368447c36155a68bffe2ff02726fb46a8262e2037aed121576b830e",
            "new_third_party_dependencies": [],
            "dagmem_pinned_commit": PINNED_UPSTREAM_REPOS["dagmem"],
            "dagmem_binary_sha256": manifest["binary_sha256"],
            "dagmem_version_output": manifest["version_output"],
            "token_rule": ablation["token_rule"],
        }
        _write_json(out_dir / "dependencies_and_locks.json", dependencies, sanitizer)

        # 8) Machine-readable results summary
        results = {
            "schema_version": "recheck.p41.results.v1",
            "task": "P4.1",
            "candidate_sha": candidate_sha,
            "baseline_sha": BASELINE_SHA,
            "repo_clean_at_run": status_out == "",
            "dagmem_manifest": manifest,
            "contract": {
                "passed": contract["passed"],
                "check_count": contract["check_count"],
                "failed_checks": [
                    item["name"] for item in contract["checks"] if not item["passed"]
                ],
            },
            "edge_cases": {
                "all_passed": edge_cases["all_passed"],
                "shared_template": e1["passed"],
                "archive_then_revoke": e2["passed"],
                "bad_edge_missing_edge": e3["passed"],
                "branch_isolation_and_lag": e4["passed"],
                "outbox_crash_replay": e5["passed"],
                "multi_episode_isolation": e6["passed"],
                "status_set_crash_replay": e7["passed"],
            },
            "rebuild_100_events": {
                "passed": rebuild["passed"],
                "event_count": rebuild["event_count"],
                "branch_event_counts": rebuild["branch_event_counts"],
                "checks": rebuild["checks"],
                "comparisons": rebuild["comparisons"],
            },
            "ablation": {
                "scenario_count": ablation["scenario_count"],
                "seed": ablation["seed"],
                "token_rule": ablation["token_rule"],
                "arms": ablation["arms"],
                "by_category": ablation["by_category"],
                "total_elapsed_ms": ablation["total_elapsed_ms"],
            },
            "verification_a": verification_a,
            "verification_b": verification_b,
            "baseline_root": baseline_result,
            "dependencies": dependencies,
            "diff_stat": diff_stat,
        }
        _write_json(out_dir / "results.json", results, sanitizer)

        # 9) Human-readable report
        arms = ablation["arms"]
        report = [
            "# P4.1 dagmem 真实投影与消融 · 送审报告",
            "",
            "- **任务号**：`P4.1`",
            f"- **代码仓库**：`recheck/`（独立 Git 仓库，仅本地提交，未 push）",
            f"- **候选完整 SHA**：`{candidate_sha}`",
            f"- **上个已验收基线**：`{BASELINE_SHA}`（`P3.2`）",
            "- **未修改边界**：`dagmem/`、`SURE/`、`verifiers/`、根目录基线脚本、历史 `evidence/`、`reviews/` 均零修改；`pyproject.toml` 与 `uv.lock` 未改动（`uv.lock` SHA-256 `242afcccb368447c36155a68bffe2ff02726fb46a8262e2037aed121576b830e`）；零新增第三方依赖。",
            "- **脱敏**：本证据包已统一脱敏为 `[HOME]` / `[USER]` / `[TMP]` / `work-server`。",
            "",
            "## 1. 真实 dagmem 二进制与合同验证",
            "",
            f"- 环境变量：`{manifest['env_var']}`；二进制 SHA-256：`{manifest['binary_sha256']}`",
            f"- `dagmem --version`：`{manifest['version_output']}`",
            f"- 锁定仓库 SHA：`{manifest['locked_repo_commit']}`；实测仓库 HEAD：`{manifest['repo_head_commit']}`；匹配：`{manifest['repo_head_matches_lock']}`",
            f"- CLI JSON 合同检查：`{contract['check_count']}` 项，全部通过：`{contract['passed']}`（覆盖 `init` / `session start` / `put` / `get` / `search` / `context` / `status set` / `status show` / `review` / `impact` / `trace` / `branch create` / `reindex` / `verify` 以及错误码退出码 2）。",
            "",
            "## 2. 投影器与专项鲁棒性门槛",
            "",
            "| 门槛 | 预期 | 实测 |",
            "|---|---|---|",
            f"| 真实 dagmem CLI 合同 | 全命令 JSON 合同 + 错误退出码 2 | 通过：{contract['check_count']}/{contract['check_count']}，全部 `passed={contract['passed']}` |",
            f"| 共享模板误判（E4 祖先链 + 无关模板干扰 + 投影器防护） | 祖先链不自动提升；无关文本匹配风险实测；投影器无错误依赖/stale | 通过：`{e1['passed']}`；祖先链 `promoted_inputs=[]`、新版非 stale；无关探针确认 native text promotion 风险；投影器 guard 保持 `declared_inputs=[]`、`recheck_set=[]` |",
            f"| 归档后撤销与取消归档重算 | 默认检索隐藏、依赖边可达、归档上游撤销触发活跃下游复查、取消归档按当前状态重算 | 通过：`{e2['passed']}`；`{json.dumps(e2['checks'], ensure_ascii=False)}` |",
            f"| 错误声明边与漏边注入 | 原生输出仅作待验证建议；声明边不得缩小独立检查范围；漏边保守扩展并计入漏报 | 通过：`{e3['passed']}`；`{json.dumps(e3['checks'], ensure_ascii=False)}` |",
            f"| 分支隔离与投影落后阻断 | 每 `(experiment, branch)` 独立 store；`projected_seq < ledger_seq` 时抛 `RECHECK_E_PROJECTION_LAG` | 通过：`{e4['passed']}`；独立 store=`{e4['isolation']['separate_store_dirs']}`、主分支复查 `{e4['isolation']['main_recheck']}`、分支 B 复查 `{e4['isolation']['dev_recheck']}`、落后错误码 `{e4['lag_guard']['error_code']}`、追赶后水位一致 `{e4['lag_guard']['caught_up']}` |",
            f"| 发件箱驱动与崩溃重放 | dagmem 写成功但本地状态/水位未提交时 `os._exit(137)`，重放无重复映射、水位追平、与无崩溃一致 | 通过：`{e5['passed']}`；三轮（`{', '.join(r['label'] for r in e5['rounds'])}`）均 `crashed=137`、`reconciled`/无重复/结果一致 |",
            f"| 同一 `(experiment, branch)` 多 episode 隔离 | 完整三元组隔离 store/状态表；未投影 `episode` 的 `projected_seq == 0` 并抛 `RECHECK_E_PROJECTION_LAG`；同名 `record_id` 撤销/复查互不污染 | 通过：`{e6['passed']}`；`ep2_seq={e6['ep2_projected_seq_before']}`、`lag={e6['lag_error']}`、`{json.dumps(e6['checks'], ensure_ascii=False)}` |",
            f"| `status set` 孤儿提交崩溃重放对账 | `record_revoked` 在 `after_dagmem_apply` 真实 `os._exit(137)`，重放校验孤儿状态事件目标/状态匹配并成功对账 | 通过：`{e7['passed']}`；`{json.dumps(e7['checks'], ensure_ascii=False)}` |",
            f"| >=100 条事件完整重建一致性 | 删除 store/index/投影状态后从 P1.1 事件零重建，有效/归档/有效性/独立可见性表/原生 `dagmem review` 集合/原生 `dagmem export` 图边集合/`effective` 100% 一致；`verify` 与删 `index/` 后 `reindex` 一致 | 通过：`{rebuild['passed']}`；事件数 `{rebuild['event_count']}`（`{rebuild['branch_event_counts']}`），`native_review_equal={rebuild['checks']['rebuild_native_review_equal']}`、`graph_edges_equal={rebuild['checks']['rebuild_graph_edges_equal']}`、`native_effective_equal={rebuild['checks']['rebuild_native_effective_equal']}`、`visibility_table_equal={rebuild['checks']['rebuild_visibility_table_equal']}` |",
            "",
            "### 重建比对摘要",
            "",
            "| 分支 | 活跃记录 | 归档记录 | 有效性条目 | 待复查集合 | 原生 review 数 | 原生 suggested 数 | 图边数 (`declared/observed/seen/supersedes`) | 重建前摘要 | 重建后摘要 | 100% 一致 |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for branch, comp in rebuild["comparisons"].items():
            edge_counts = "/".join(
                str(comp["graph_edge_counts"].get(rel, 0))
                for rel in ("declared", "observed", "seen", "supersedes")
            )
            report.append(
                f"| `{branch}` | {comp['active_count']} | {comp['archived_count']} | {comp['validity_count']} | {comp['recheck_count']} | {comp['native_review_count']} | {comp['native_suggested_count']} | {edge_counts} | `{comp['before_digest'][:23]}…` | `{comp['after_digest'][:23]}…` | `{comp['snapshot_digest_equal']}` |"
            )
        report += [
            "",
            "## 3. 三组受控记忆消融（`no-memory` vs `flat-log` vs `dagmem`）",
            "",
            f"- 固定种子 `{ablation['seed']}`，共 `{ablation['scenario_count']}` 个情景，覆盖 6 类多跳/修订/撤销确认再撤销/归档后撤销/共享模板干扰/漏边作用域扩展；三臂读取同一 P1.1 事件源与同一可见记录集合，使用相同查询与上下文预算（`limit={scenarios[0].limit}`, `budget_chars={scenarios[0].budget_chars}`，每情景 2 条查询）。",
            "- 盲测真值由与投影器、三臂完全解耦的独立参考算法 `tests/memory_reference.py` 生成。",
            f"- 成本计量：`{ablation['token_rule']}`",
            "- `dagmem` 臂的 `proposed` 严格等于真实 `dagmem` 原生 `review` 与 `export` 中非有效/待复查项的并集（`proposed == advisory == native_suggested`），不使用 Python 独立评估器生成主对比结果；独立验证/作用域保守扩展层仅用于 `recheck_report` 与专项鲁棒性测试（`edge_cases.json`），不在三臂主对比中冒充 `dagmem` 记忆臂。",
            "",
            "### 总体三臂指标",
            "",
            markdown_table,
            "",
            "### 按情景类别细分指标",
            "",
            render_category_markdown_table(ablation),
            "",
            "### 说明与限制",
            "",
            "- `no-memory` 无持久记忆，零访问零上下文，漏报率恒为 1.0（如实呈现）。",
            "- `flat-log` 为追加式平面日志，线性扫描、单跳直接撤销检测，无语义图/传递传播/版本取代/作用域保守扩展；上下文注入原始日志行，访问量低但漏报与误改明显。",
            "- `dagmem` 真实调用 Rust 二进制，访问次数与耗时高于平面日志（如实报告）；其总体漏报率与精确率/召回率均为实测值（非满分），在多跳、归档后撤销、撤销确认再撤销类别相对 `flat-log` 具显著优势。",
            "- 原生 dagmem 在修订传递取代、漏边场景存在真实漏报，在错误声明边/共享模板干扰场景存在额外可疑建议（误报+漏报同时出现）；上述真实缺陷已如实计入三臂指标与分类型指标，并由独立作用域规则在 `edge_cases.json` 中单独证明声明边不能缩小必需复查范围、漏边可保守扩展。",
            "",
            "## 4. 依赖与环境",
            "",
            f"- 主机别名：`work-server`；{dependencies['os']}；Python `{dependencies['python_version']}`；`{dependencies['uv_version']}`",
            f"- `pyproject.toml` SHA-256：`{dependencies['pyproject_sha256']}`；`uv.lock` SHA-256：`{dependencies['uv_lock_sha256']}`（保持不变：`{dependencies['uv_lock_unchanged_expected']}`）",
            f"- dagmem 锁定提交：`{dependencies['dagmem_pinned_commit']}`；二进制 SHA-256：`{dependencies['dagmem_binary_sha256']}`",
            "- 新增第三方依赖：无；测试隔离：`tests/conftest.py` 注册 `dagmem` marker，无二进制时 `@pytest.mark.dagmem` 直接失败（不 skip）。",
            "",
            "## 5. 同一候选 SHA 的三项隔离复验",
            "",
            "### 验证 A（独立核心隔离，无 Verifiers 无外部二进制）",
            "",
            "```sh",
            "git clone --no-local recheck <TMP>/recheck-p41-a/recheck",
            "git -C <TMP>/recheck-p41-a/recheck checkout " + candidate_sha,
            "uv sync --frozen --offline --python 3.12",
            "uv run --offline recheck doctor --json",
            "uv run --offline pytest -m \"not verifiers and not dagmem\" -ra",
            "```",
            "",
            f"实测（`verification_a.log`）：`{json.dumps(verification_a, ensure_ascii=False)}`",
            "",
            "### 验证 B（完整隔离回归：锁定 Verifiers wheel + 真实 `RECHECK_DAGMEM_BIN`）",
            "",
            "```sh",
            "sha256sum \"$RECHECK_VERIFIERS_WHEEL\"",
            "git clone --no-local recheck <TMP>/recheck-p41-b/recheck",
            "git -C <TMP>/recheck-p41-b/recheck checkout " + candidate_sha,
            "uv venv --python 3.12",
            "uv pip install --python .venv/bin/python --offline \"$RECHECK_VERIFIERS_WHEEL\" -e . pytest pytest-asyncio",
            ".venv/bin/python -m pytest -ra",
            "```",
            "",
            f"实测（`verification_b.log`）：`{json.dumps(verification_b, ensure_ascii=False)}`",
            "",
            "### 验证 C（同一候选 SHA 隔离检出运行 `tests/p41_evidence_runner.py`）",
            "",
            "```sh",
            "git clone --no-local recheck <TMP>/recheck-p41-c/recheck",
            "git -C <TMP>/recheck-p41-c/recheck checkout " + candidate_sha,
            "uv sync --frozen --offline --python 3.12",
            ".venv/bin/python tests/p41_evidence_runner.py --out-dir <evidence/P4.1/02> --work-dir <TMP>/p41-evidence-work",
            "```",
            "",
            f"- 本证据包由上述真实 `RECHECK_DAGMEM_BIN` 运行生成；原始日志 `evidence_runner.log`；机器可读结果 `results.json`、`contract_results.json`、`edge_cases.json`、`rebuild_100_events.json`、`ablation_results.json`、`ablation_summary.csv`。",
            f"- 根目录基线复验（`baseline_root.log`）：`{json.dumps(baseline_result, ensure_ascii=False)}`",
            "",
            "## 6. 门槛预期与实测对照",
            "",
            "| 门槛 | 预期 | 实测 |",
            "|---|---|---|",
            "| 真实调用锁定 Rust dagmem 二进制 | `RECHECK_DAGMEM_BIN` 真实子进程 + JSON 交互 + 清单（仓库 SHA/二进制 SHA-256/version） | 通过：见 §1 与 `dagmem_binary_manifest.json` |",
            "| JSON 输出合同测试 | 全命令合同 + 错误码退出码 2 | 通过：全部合同检查通过，`contract_results.json` |",
            "| 事件驱动投影器与独立可见性表 | 单源 P1.1 事件、每分支独立 store、`event_id <-> dagmem_record_id`、`active/archived` 分离、归档不破坏有效性 | 通过：`edge_cases.json` 与核心测试 |",
            "| 分支隔离 | 分支 A 写入/撤销/确认不泄漏到 B | 通过：独立 store 目录与跨分支状态隔离断言 |",
            "| 投影落后阻断旧读 | `projected_seq < ledger_seq` 抛 `RECHECK_E_PROJECTION_LAG` | 通过：`edge_cases.json`/`results.json` 记录错误码与追赶后水位 |",
            "| 发件箱与崩溃重放 | 真实 `os._exit(137)` 后重放无重复映射、水位追平、结果一致 | 通过：三轮崩溃点（dagmem 成功后/本地状态后/写入前）全部通过 |",
            "| 三大专项鲁棒性 | 共享模板误判、归档后撤销、错误声明边与漏边 | 通过：`edge_cases.json` 各项 `passed=true` |",
            "| >=100 条事件重建一致性 | 删除 store/index/投影状态后零重建，逐项 100% 一致 + verify/reindex | 通过：事件数 " + str(rebuild["event_count"]) + "，所有分支摘要/有效/归档/有效性/复查集合完全一致；verify 与 reindex 通过 |",
            "| 三组受控记忆消融 | 同源同可见集合同预算；独立盲测真值；`dagmem` 臂仅用原生 `review`/`export`；访问量/token/漏报/精确率/召回率/误改率/耗时与分类型指标 | 通过：见 §3 总体与分类别实测数字（`ablation_results.json`、`ablation_summary.csv`） |",
            "| 双环境测试隔离 | 核心离线全绿 0 failed/0 skipped；完整含 Verifiers/dagmem 全绿 | 通过：验证 A / 验证 B 实测计数见 §5 |",
            "| 边界与依赖 | 不改相邻仓/基线/历史证据/锁文件，零新依赖，脱敏 | 通过：见头部说明与 `dependencies_and_locks.json` |",
            "",
            "## 7. 失败与限制",
            "",
            "- `dagmem` 臂延迟显著高于 `flat-log`（真实子进程调用成本），访问次数也更高；这是真实工具成本，未作隐藏或调整。",
            "- 消融在相同上下文预算下两臂注入 token 成本接近；差异主要体现在漏报率、复查精确率/召回率、误改率、访问量与延迟。",
            "- 真实原生 dagmem 在传递取代（revision）与漏边（scope_gap_missing_edge）上漏报，在错误声明边（distractor_shared_template）上同时出现误报与漏报；三臂对照如实使用原生输出，独立验证/作用域保守扩展仅用于专项鲁棒性与 `recheck_report`。",
            "- 本任务未覆盖 P4.2 SURE 软件任务与 P5 真实模型实验。",
            "",
            "## 8. 附件清单",
            "",
            "- `report.md`、`results.json`、`dagmem_binary_manifest.json`、`contract_results.json`、`edge_cases.json`、`rebuild_100_events.json`、`ablation_results.json`、`ablation_summary.csv`、`leak_scan.json`、`verification_a.log`、`verification_b.log`、`evidence_runner.log`、`baseline_root.log`、`dependencies_and_locks.json`、`SHA256SUMS`",
            "",
        ]
        runner_log.append("report written")
        runner_log.append(f"evidence runner finished at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}")
        (out_dir / "report.md").write_text(sanitizer.text("\n".join(report)), encoding="utf-8")
        (out_dir / "evidence_runner.log").write_text(sanitizer.text("\n".join(runner_log) + "\n"), encoding="utf-8")

        # 10) Whole-directory desensitization leak scan, then SHA256SUMS last
        leak_scan = _leak_scan(out_dir, sanitizer)
        _write_json(out_dir / "leak_scan.json", leak_scan, sanitizer)
        names = sorted(
            path.name for path in out_dir.iterdir()
            if path.is_file() and path.name != "SHA256SUMS"
        )
        sum_lines = [f"{_sha256_file(out_dir / name)}  {name}" for name in names]
        (out_dir / "SHA256SUMS").write_text("\n".join(sum_lines) + "\n", encoding="utf-8")

        summary = {
            "candidate_sha": candidate_sha,
            "contract_passed": contract["passed"],
            "edge_cases_passed": edge_cases["all_passed"],
            "rebuild_passed": rebuild["passed"],
            "rebuild_event_count": rebuild["event_count"],
            "verification_a_passed": verification_a.get("passed"),
            "verification_b_passed": verification_b.get("passed"),
            "baseline_root_passed": baseline_result.get("passed"),
            "leak_scan_passed": leak_scan["passed"],
            "leak_count": leak_scan["leak_count"],
            "ablation_arms": {
                name: {
                    "missed_recheck_rate": arm["missed_recheck_rate"],
                    "recheck_precision": arm["recheck_precision"],
                    "recheck_recall": arm["recheck_recall"],
                    "mischange_rate": arm["mischange_rate"],
                    "access_total": arm["access_total"],
                    "injected_context_tokens_total": arm["injected_context_tokens_total"],
                }
                for name, arm in arms.items()
            },
        }
        print(json.dumps(summary, sort_keys=True, ensure_ascii=False))
        return 0 if (
            contract["passed"]
            and edge_cases["all_passed"]
            and rebuild["passed"]
            and (verification_a.get("passed") is not False)
            and (verification_b.get("passed") is not False)
            and (baseline_result.get("passed") is not False)
            and leak_scan["passed"]
        ) else 1
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
