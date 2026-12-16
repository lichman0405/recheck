"""Local-only environment, pinned repository, tool, container, and model diagnostics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Literal, Mapping

from recheck import __version__
from recheck.pins import EXPECTED_PYTHON_MINOR, PINNED_UPSTREAM_REPOS

RepoStatus = Literal["match", "missing", "mismatch"]
WorktreeStatus = Literal["clean", "dirty", "missing", "invalid_git"]
ToolStatus = Literal["available", "missing", "error"]
ContainerStatus = Literal["ready", "installed_no_daemon", "missing", "error"]

_PROVIDER_ENV_KEYS: tuple[str, ...] = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "OPENROUTER_API_KEY",
    "PRIME_API_KEY",
)


@dataclass(frozen=True)
class RepoCheck:
    name: str
    path: str
    expected_sha: str
    actual_sha: str | None
    status: RepoStatus
    worktree_dirty: bool | None
    worktree_status: WorktreeStatus
    detail: str | None = None


@dataclass(frozen=True)
class ToolCheck:
    name: str
    status: ToolStatus
    path: str | None
    version: str | None
    detail: str | None = None


@dataclass(frozen=True)
class ContainerCheck:
    name: str
    status: ContainerStatus
    path: str | None
    version: str | None
    daemon_reachable: bool
    detail: str | None = None


@dataclass(frozen=True)
class ModelCapabilities:
    local_runtimes: dict[str, ToolCheck]
    accelerators: dict[str, object]
    provider_env_configured: dict[str, bool]
    cloud_calls_attempted: int


@dataclass(frozen=True)
class DoctorReport:
    schema_version: str
    recheck_version: str
    offline_only: bool
    network_calls_made: int
    overall_status: Literal["ok", "ok_isolated", "mismatch"]
    exit_code: int
    platform: dict[str, str]
    project: dict[str, str | None]
    workspace_root: str
    repositories: dict[str, RepoCheck]
    tools: dict[str, ToolCheck]
    harnesses: dict[str, ToolCheck]
    containers: dict[str, ContainerCheck]
    model_capabilities: ModelCapabilities

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False, sort_keys=True)


def _run_local_cmd(
    args: list[str],
    *,
    timeout: float = 5.0,
    env: Mapping[str, str] | None = None,
) -> tuple[int | None, str, str]:
    try:
        proc = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=dict(env) if env is not None else None,
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except FileNotFoundError as exc:
        return None, "", str(exc)
    except subprocess.TimeoutExpired:
        return None, "", f"command timed out after {timeout}s"
    except OSError as exc:
        return None, "", str(exc)


def _first_non_empty_line(*texts: str) -> str | None:
    for text in texts:
        for line in text.splitlines():
            stripped = line.strip()
            if stripped:
                return stripped
    return None


def _extract_version_and_detail(stdout: str, stderr: str) -> tuple[str | None, str | None]:
    lines = [
        line.strip()
        for text in (stdout, stderr)
        for line in text.splitlines()
        if line.strip()
    ]
    if not lines:
        return None, None
    warnings = [line for line in lines if "could not connect" in line.lower()]
    non_connect = [line for line in lines if "could not connect" not in line.lower()]
    version = non_connect[0] if non_connect else lines[0]
    detail = warnings[0] if warnings else None
    return version, detail


def _probe_tool(
    name: str,
    *,
    version_args: tuple[str, ...] = ("--version",),
    path_env: str | None = None,
    candidate_paths: tuple[Path, ...] = (),
    env: Mapping[str, str] | None = None,
) -> ToolCheck:
    resolved = shutil.which(name, path=path_env)
    if resolved is None:
        for candidate in candidate_paths:
            if candidate.is_file() and os.access(candidate, os.X_OK):
                resolved = str(candidate)
                break
    if resolved is None:
        return ToolCheck(name=name, status="missing", path=None, version=None, detail="not found on PATH")

    rc, stdout, stderr = _run_local_cmd([resolved, *version_args], env=env)
    if rc == 0:
        version, detail = _extract_version_and_detail(stdout, stderr)
        return ToolCheck(name=name, status="available", path=resolved, version=version, detail=detail)
    detail = _first_non_empty_line(stderr, stdout) or f"exit code {rc}"
    return ToolCheck(name=name, status="error", path=resolved, version=None, detail=detail)


def _probe_python() -> ToolCheck:
    ver = f"Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    detail = None
    if (sys.version_info.major, sys.version_info.minor) != EXPECTED_PYTHON_MINOR:
        detail = (
            f"expected Python {EXPECTED_PYTHON_MINOR[0]}.{EXPECTED_PYTHON_MINOR[1]}, "
            f"running {sys.version_info.major}.{sys.version_info.minor}"
        )
    return ToolCheck(
        name="python",
        status="available",
        path=sys.executable,
        version=ver,
        detail=detail,
    )


def _probe_container(
    name: str,
    *,
    path_env: str | None = None,
    env: Mapping[str, str] | None = None,
) -> ContainerCheck:
    resolved = shutil.which(name, path=path_env)
    if resolved is None:
        return ContainerCheck(
            name=name,
            status="missing",
            path=None,
            version=None,
            daemon_reachable=False,
            detail="not found on PATH",
        )

    rc_v, out_v, err_v = _run_local_cmd([resolved, "--version"], env=env)
    version = _first_non_empty_line(out_v, err_v) if rc_v == 0 else None
    if rc_v != 0:
        return ContainerCheck(
            name=name,
            status="error",
            path=resolved,
            version=None,
            daemon_reachable=False,
            detail=_first_non_empty_line(err_v, out_v) or f"exit code {rc_v}",
        )

    rc_i, out_i, err_i = _run_local_cmd([resolved, "info", "--format", "{{.ServerVersion}}"], env=env, timeout=3.0)
    if rc_i == 0:
        return ContainerCheck(
            name=name,
            status="ready",
            path=resolved,
            version=version,
            daemon_reachable=True,
            detail=_first_non_empty_line(out_i),
        )
    return ContainerCheck(
        name=name,
        status="installed_no_daemon",
        path=resolved,
        version=version,
        daemon_reachable=False,
        detail=_first_non_empty_line(err_i, out_i) or "local daemon not reachable",
    )


def check_repo(
    name: str,
    repo_path: Path,
    expected_sha: str,
    *,
    git_executable: str | None = None,
    env: Mapping[str, str] | None = None,
) -> RepoCheck:
    resolved_path = repo_path.resolve()
    if not resolved_path.exists():
        return RepoCheck(
            name=name,
            path=str(resolved_path),
            expected_sha=expected_sha,
            actual_sha=None,
            status="missing",
            worktree_dirty=None,
            worktree_status="missing",
            detail="directory not found",
        )

    if git_executable is None:
        return RepoCheck(
            name=name,
            path=str(resolved_path),
            expected_sha=expected_sha,
            actual_sha=None,
            status="mismatch",
            worktree_dirty=None,
            worktree_status="invalid_git",
            detail="git executable missing; cannot verify repository SHA",
        )

    rc_top, top_out, top_err = _run_local_cmd(
        [git_executable, "-C", str(resolved_path), "rev-parse", "--show-toplevel"],
        env=env,
    )
    if rc_top != 0 or not top_out:
        return RepoCheck(
            name=name,
            path=str(resolved_path),
            expected_sha=expected_sha,
            actual_sha=None,
            status="mismatch",
            worktree_dirty=None,
            worktree_status="invalid_git",
            detail=_first_non_empty_line(top_err, top_out) or "not a git repository",
        )

    if Path(top_out).resolve() != resolved_path:
        return RepoCheck(
            name=name,
            path=str(resolved_path),
            expected_sha=expected_sha,
            actual_sha=None,
            status="mismatch",
            worktree_dirty=None,
            worktree_status="invalid_git",
            detail=f"path is inside another git worktree ({top_out}), not an independent repository root",
        )

    rc_head, head_out, head_err = _run_local_cmd(
        [git_executable, "-C", str(resolved_path), "rev-parse", "HEAD"],
        env=env,
    )
    if rc_head != 0 or len(head_out) != 40:
        return RepoCheck(
            name=name,
            path=str(resolved_path),
            expected_sha=expected_sha,
            actual_sha=head_out or None,
            status="mismatch",
            worktree_dirty=None,
            worktree_status="invalid_git",
            detail=_first_non_empty_line(head_err, head_out) or "unable to resolve HEAD SHA",
        )

    rc_stat, stat_out, stat_err = _run_local_cmd(
        [git_executable, "-C", str(resolved_path), "status", "--porcelain"],
        env=env,
    )
    if rc_stat != 0:
        worktree_dirty: bool | None = None
        worktree_status: WorktreeStatus = "invalid_git"
        stat_detail = _first_non_empty_line(stat_err, stat_out) or "git status failed"
    else:
        worktree_dirty = bool(stat_out)
        worktree_status = "dirty" if worktree_dirty else "clean"
        stat_detail = "working tree has local modifications" if worktree_dirty else None

    actual_sha = head_out.lower()
    expected_norm = expected_sha.lower()
    if actual_sha == expected_norm:
        status: RepoStatus = "match"
        detail = stat_detail
    else:
        status = "mismatch"
        sha_msg = f"HEAD {actual_sha} != expected {expected_norm}"
        detail = f"{sha_msg}; {stat_detail}" if stat_detail else sha_msg

    return RepoCheck(
        name=name,
        path=str(resolved_path),
        expected_sha=expected_norm,
        actual_sha=actual_sha,
        status=status,
        worktree_dirty=worktree_dirty,
        worktree_status=worktree_status,
        detail=detail,
    )


def _find_project_root(start: Path) -> Path | None:
    cur = start.resolve()
    for candidate in (cur, *cur.parents):
        pyproject = candidate / "pyproject.toml"
        if pyproject.is_file() and (candidate / "src" / "recheck").is_dir():
            return candidate
    if (cur / "recheck" / "pyproject.toml").is_file() and (cur / "recheck" / "src" / "recheck").is_dir():
        return (cur / "recheck").resolve()
    return None


def _default_workspace_root(cwd: Path, project_root: Path | None) -> Path:
    if project_root is not None:
        return project_root.parent.resolve()
    return cwd.resolve()


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_doctor(
    *,
    workspace_root: Path | None = None,
    repo_overrides: Mapping[str, Path] | None = None,
    env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
) -> DoctorReport:
    """Inspect local repos, tools, containers, and model capabilities without network calls."""
    effective_env: Mapping[str, str] = os.environ if env is None else env
    effective_cwd = (cwd or Path.cwd()).resolve()
    path_env = effective_env.get("PATH", "")

    project_root = _find_project_root(effective_cwd)
    if workspace_root is not None:
        resolved_workspace = workspace_root.resolve()
    elif effective_env.get("RECHECK_WORKSPACE_ROOT"):
        resolved_workspace = Path(effective_env["RECHECK_WORKSPACE_ROOT"]).resolve()
    else:
        resolved_workspace = _default_workspace_root(effective_cwd, project_root)

    git_tool = _probe_tool("git", path_env=path_env, env=effective_env)
    git_bin = git_tool.path if git_tool.status == "available" else None

    overrides = dict(repo_overrides or {})
    env_override_map = {
        "verifiers": "RECHECK_VERIFIERS_DIR",
        "SURE": "RECHECK_SURE_DIR",
        "dagmem": "RECHECK_DAGMEM_DIR",
    }

    repos: dict[str, RepoCheck] = {}
    repo_paths: dict[str, Path] = {}
    for repo_name, expected_sha in PINNED_UPSTREAM_REPOS.items():
        if repo_name in overrides:
            rpath = overrides[repo_name]
        elif effective_env.get(env_override_map[repo_name]):
            rpath = Path(effective_env[env_override_map[repo_name]])
        else:
            rpath = resolved_workspace / repo_name
        repo_paths[repo_name] = rpath
        repos[repo_name] = check_repo(
            repo_name,
            rpath,
            expected_sha,
            git_executable=git_bin,
            env=effective_env,
        )

    dagmem_candidates = (
        repo_paths["dagmem"] / "target" / "release" / "dagmem",
        repo_paths["dagmem"] / "target" / "debug" / "dagmem",
    )
    sure_candidates = (
        repo_paths["SURE"] / "target" / "release" / "sure",
        repo_paths["SURE"] / "target" / "debug" / "sure",
    )

    tools: dict[str, ToolCheck] = {
        "python": _probe_python(),
        "uv": _probe_tool("uv", path_env=path_env, env=effective_env),
        "git": git_tool,
        "rustc": _probe_tool("rustc", path_env=path_env, env=effective_env),
        "cargo": _probe_tool("cargo", path_env=path_env, env=effective_env),
        "dagmem": _probe_tool("dagmem", path_env=path_env, candidate_paths=dagmem_candidates, env=effective_env),
        "sure": _probe_tool("sure", path_env=path_env, candidate_paths=sure_candidates, env=effective_env),
    }

    harnesses: dict[str, ToolCheck] = {
        "claude": _probe_tool("claude", path_env=path_env, env=effective_env),
        "codex": _probe_tool("codex", path_env=path_env, env=effective_env),
        "pi": _probe_tool("pi", path_env=path_env, env=effective_env),
    }

    containers: dict[str, ContainerCheck] = {
        "docker": _probe_container("docker", path_env=path_env, env=effective_env),
        "podman": _probe_container("podman", path_env=path_env, env=effective_env),
    }

    local_runtimes: dict[str, ToolCheck] = {
        "ollama": _probe_tool("ollama", path_env=path_env, env=effective_env),
        "vllm": _probe_tool("vllm", path_env=path_env, env=effective_env),
        "llama-server": _probe_tool("llama-server", path_env=path_env, env=effective_env),
    }
    nvidia_smi = _probe_tool("nvidia-smi", version_args=("--version",), path_env=path_env, env=effective_env)
    accelerators: dict[str, object] = {
        "apple_silicon": platform.system() == "Darwin" and platform.machine() == "arm64",
        "cuda_cli_status": nvidia_smi.status,
    }
    provider_env_configured = {
        key: bool(effective_env.get(key)) for key in _PROVIDER_ENV_KEYS
    }
    model_capabilities = ModelCapabilities(
        local_runtimes=local_runtimes,
        accelerators=accelerators,
        provider_env_configured=provider_env_configured,
        cloud_calls_attempted=0,
    )

    recheck_sha: str | None = None
    recheck_dirty: str | None = None
    lock_sha256: str | None = None
    if project_root is not None:
        lock_sha256 = _sha256_file(project_root / "uv.lock")
        if git_bin is not None:
            rc_h, out_h, _ = _run_local_cmd([git_bin, "-C", str(project_root), "rev-parse", "HEAD"], env=effective_env)
            if rc_h == 0 and len(out_h) == 40:
                recheck_sha = out_h.lower()
            rc_s, out_s, _ = _run_local_cmd(
                [git_bin, "-C", str(project_root), "status", "--porcelain"],
                env=effective_env,
            )
            if rc_s == 0:
                recheck_dirty = "dirty" if out_s else "clean"

    has_mismatch = any(repo.status == "mismatch" for repo in repos.values())
    has_missing = any(repo.status == "missing" for repo in repos.values())
    if has_mismatch:
        overall_status: Literal["ok", "ok_isolated", "mismatch"] = "mismatch"
        exit_code = 1
    elif has_missing:
        overall_status = "ok_isolated"
        exit_code = 0
    else:
        overall_status = "ok"
        exit_code = 0

    return DoctorReport(
        schema_version="1.0.0",
        recheck_version=__version__,
        offline_only=True,
        network_calls_made=0,
        overall_status=overall_status,
        exit_code=exit_code,
        platform={
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python_implementation": platform.python_implementation(),
        },
        project={
            "root": str(project_root) if project_root is not None else None,
            "git_sha": recheck_sha,
            "worktree_status": recheck_dirty,
            "uv_lock_sha256": lock_sha256,
        },
        workspace_root=str(resolved_workspace),
        repositories=repos,
        tools=tools,
        harnesses=harnesses,
        containers=containers,
        model_capabilities=model_capabilities,
    )


def format_doctor_human(report: DoctorReport) -> str:
    lines: list[str] = [
        f"Recheck Doctor v{report.recheck_version} (offline-only, network_calls_made={report.network_calls_made})",
        f"Overall status : {report.overall_status}",
        f"Platform       : {report.platform['system']} {report.platform['release']} ({report.platform['machine']})",
        f"Workspace root : {report.workspace_root}",
        f"Project root   : {report.project['root'] or 'unknown'} (sha={report.project['git_sha'] or 'unknown'}, worktree={report.project['worktree_status'] or 'unknown'})",
        f"uv.lock SHA256 : {report.project['uv_lock_sha256'] or 'missing'}",
        "",
        "Pinned Upstream Repositories:",
    ]
    for name, repo in report.repositories.items():
        actual = repo.actual_sha[:12] if repo.actual_sha else "-"
        expected = repo.expected_sha[:12]
        extra = f" ({repo.detail})" if repo.detail else ""
        lines.append(
            f"  - {name:<10} status={repo.status:<8} worktree={repo.worktree_status:<11} "
            f"actual={actual} expected={expected}{extra}"
        )

    lines.append("")
    lines.append("Tools:")
    for name, tool in report.tools.items():
        ver = tool.version or tool.detail or "-"
        lines.append(f"  - {name:<10} status={tool.status:<9} {ver}")

    lines.append("")
    lines.append("Harnesses:")
    for name, tool in report.harnesses.items():
        ver = tool.version or tool.detail or "-"
        lines.append(f"  - {name:<10} status={tool.status:<9} {ver}")

    lines.append("")
    lines.append("Containers:")
    for name, container in report.containers.items():
        ver = container.version or container.detail or "-"
        lines.append(
            f"  - {name:<10} status={container.status:<19} daemon={container.daemon_reachable} {ver}"
        )

    lines.append("")
    lines.append("Model Capabilities (local inspection only, no cloud calls):")
    for name, runtime in report.model_capabilities.local_runtimes.items():
        ver = runtime.version or runtime.detail or "-"
        lines.append(f"  - runtime/{name:<12} status={runtime.status:<9} {ver}")
    lines.append(
        f"  - accelerators         apple_silicon={report.model_capabilities.accelerators['apple_silicon']} "
        f"cuda_cli={report.model_capabilities.accelerators['cuda_cli_status']}"
    )
    configured_keys = [k for k, v in report.model_capabilities.provider_env_configured.items() if v]
    lines.append(
        f"  - provider env keys    {', '.join(configured_keys) if configured_keys else 'none configured'} (values never read or sent)"
    )
    return "\n".join(lines)
