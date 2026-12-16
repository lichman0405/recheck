"""Offline tests for recheck doctor CLI and diagnostics."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import socket
import subprocess

import pytest

from recheck.cli import main
from recheck.doctor import check_repo, format_doctor_human, run_doctor
from recheck.pins import PINNED_UPSTREAM_REPOS


def _init_git_repo(repo_dir: Path) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    env = {
        "PATH": "/usr/bin:/bin:/opt/homebrew/bin:/usr/local/bin",
        "GIT_AUTHOR_NAME": "Recheck Test",
        "GIT_AUTHOR_EMAIL": "test@recheck.local",
        "GIT_COMMITTER_NAME": "Recheck Test",
        "GIT_COMMITTER_EMAIL": "test@recheck.local",
    }
    subprocess.run(["git", "-C", str(repo_dir), "init", "-q"], check=True, env=env)
    (repo_dir / "README.md").write_text("fixture\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo_dir), "add", "README.md"], check=True, env=env)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-q", "-m", "init"], check=True, env=env)
    head = subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True, env=env).strip()
    return head


def test_doctor_isolated_checkout_exits_zero_and_marks_repos_missing(tmp_path: Path) -> None:
    report = run_doctor(workspace_root=tmp_path, cwd=tmp_path)
    assert report.offline_only is True
    assert report.network_calls_made == 0
    assert report.exit_code == 0
    assert report.overall_status == "ok_isolated"

    for name, expected_sha in PINNED_UPSTREAM_REPOS.items():
        repo = report.repositories[name]
        assert repo.status == "missing"
        assert repo.expected_sha == expected_sha
        assert repo.actual_sha is None
        assert repo.worktree_dirty is None
        assert repo.worktree_status == "missing"


def test_doctor_detects_mismatch_and_never_reports_match(tmp_path: Path) -> None:
    wrong_repo = tmp_path / "verifiers"
    actual_sha = _init_git_repo(wrong_repo)
    assert actual_sha != PINNED_UPSTREAM_REPOS["verifiers"]

    report = run_doctor(workspace_root=tmp_path, cwd=tmp_path)
    verifiers_check = report.repositories["verifiers"]
    assert verifiers_check.status == "mismatch"
    assert verifiers_check.status != "match"
    assert verifiers_check.actual_sha == actual_sha
    assert verifiers_check.worktree_dirty is False
    assert verifiers_check.worktree_status == "clean"
    assert report.overall_status == "mismatch"
    assert report.exit_code == 1


def test_doctor_non_git_directory_is_mismatch_not_match(tmp_path: Path) -> None:
    fake_sure = tmp_path / "SURE"
    fake_sure.mkdir()
    (fake_sure / "file.txt").write_text("not a repo\n", encoding="utf-8")

    report = run_doctor(workspace_root=tmp_path, cwd=tmp_path)
    sure_check = report.repositories["SURE"]
    assert sure_check.status == "mismatch"
    assert sure_check.worktree_status == "invalid_git"
    assert sure_check.actual_sha is None
    assert report.exit_code == 1


def test_check_repo_match_clean_and_dirty(tmp_path: Path) -> None:
    git_bin = shutil.which("git")
    assert git_bin is not None
    repo_dir = tmp_path / "dagmem"
    head = _init_git_repo(repo_dir)

    clean = check_repo("dagmem", repo_dir, head, git_executable=git_bin)
    assert clean.status == "match"
    assert clean.actual_sha == head
    assert clean.worktree_dirty is False
    assert clean.worktree_status == "clean"

    (repo_dir / "untracked.txt").write_text("dirty\n", encoding="utf-8")
    dirty = check_repo("dagmem", repo_dir, head, git_executable=git_bin)
    assert dirty.status == "match"
    assert dirty.worktree_dirty is True
    assert dirty.worktree_status == "dirty"


def test_doctor_marks_missing_tools_with_empty_path(tmp_path: Path) -> None:
    report = run_doctor(workspace_root=tmp_path, env={"PATH": ""}, cwd=tmp_path)
    assert report.tools["python"].status == "available"
    for tool_name in ("uv", "git", "rustc", "cargo", "dagmem", "sure"):
        assert report.tools[tool_name].status == "missing"
        assert report.tools[tool_name].path is None
    for harness_name in ("claude", "codex", "pi"):
        assert report.harnesses[harness_name].status == "missing"
    for container_name in ("docker", "podman"):
        assert report.containers[container_name].status == "missing"
        assert report.containers[container_name].daemon_reachable is False
    for runtime_name in ("ollama", "vllm", "llama-server"):
        assert report.model_capabilities.local_runtimes[runtime_name].status == "missing"


def test_doctor_makes_zero_network_calls_and_never_leaks_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _forbid_network(*args: object, **kwargs: object) -> object:
        raise AssertionError("recheck doctor must not perform network calls")

    monkeypatch.setattr(socket, "socket", _forbid_network)
    monkeypatch.setattr(socket, "create_connection", _forbid_network)

    secret = "sk-test-secret-must-never-appear-99999"
    report = run_doctor(
        workspace_root=tmp_path,
        env={"PATH": "", "OPENAI_API_KEY": secret},
        cwd=tmp_path,
    )
    assert report.network_calls_made == 0
    assert report.model_capabilities.cloud_calls_attempted == 0
    assert report.model_capabilities.provider_env_configured["OPENAI_API_KEY"] is True

    as_json = report.to_json()
    as_human = format_doctor_human(report)
    assert secret not in as_json
    assert secret not in as_human


def test_cli_doctor_json_and_human_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc_json = main(["doctor", "--json", "--workspace-root", str(tmp_path)])
    assert rc_json == 0
    captured_json = capsys.readouterr()
    parsed = json.loads(captured_json.out)
    assert parsed["overall_status"] == "ok_isolated"
    assert parsed["network_calls_made"] == 0
    assert set(parsed["repositories"].keys()) == {"verifiers", "SURE", "dagmem"}

    rc_human = main(["doctor", "--workspace-root", str(tmp_path)])
    assert rc_human == 0
    captured_human = capsys.readouterr()
    assert "Recheck Doctor" in captured_human.out
    assert "Pinned Upstream Repositories:" in captured_human.out
