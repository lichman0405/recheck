"""Real ``SURE`` CLI adapter with isolated stores and execution-state mapping.

The adapter invokes the locked Rust binary named by ``RECHECK_SURE_BIN`` through
its versioned ``--format json`` CLI.  It always passes an explicit isolated
``--store-dir`` outside the project under test (never the platform default
store and never a directory inside the checked project), records the binary and
repository provenance, and keeps *execution status* separate from *domain
verdict*.

SURE exit code 1 means "the command ran and the answer is not clean" (a domain
verdict: findings or not-checked checks).  Exit code 5 (or any non-JSON /
timed-out / crashed invocation) is a tool execution anomaly and is never parsed
as a domain pass.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Literal, Mapping

from recheck.pins import PINNED_UPSTREAM_REPOS
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode

SURE_ENV_VAR = "RECHECK_SURE_BIN"
PINNED_SURE_COMMIT = PINNED_UPSTREAM_REPOS["SURE"]

ExecutionStatus = Literal["ok", "domain_not_clean", "tool_error"]


def resolve_sure_bin(
    env_var: str = SURE_ENV_VAR,
    *,
    requirement: str = "SURE software task",
) -> Path:
    """Resolve the real SURE executable from the environment; never falls back."""
    raw = os.environ.get(env_var)
    if not raw:
        raise ProtocolError(
            ProtocolErrorCode.SURE_UNAVAILABLE,
            f"{env_var} is not set; a real Rust SURE binary is required for {requirement}",
            details={"env_var": env_var},
        )
    path = Path(raw).expanduser()
    if not path.is_file():
        raise ProtocolError(
            ProtocolErrorCode.SURE_UNAVAILABLE,
            f"{env_var} points to a missing file: {path}",
            details={"env_var": env_var, "path": str(path)},
        )
    if not os.access(path, os.X_OK):
        raise ProtocolError(
            ProtocolErrorCode.SURE_UNAVAILABLE,
            f"{env_var} is not executable: {path}",
            details={"env_var": env_var, "path": str(path)},
        )
    return path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _find_repo_root(binary: Path) -> Path | None:
    override = os.environ.get("RECHECK_SURE_REPO")
    if override:
        candidate = Path(override).expanduser().resolve()
        if (candidate / ".git").exists():
            return candidate
    current = binary.resolve().parent
    for candidate in (current, *current.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def _git_output(repo: Path, args: list[str]) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def sure_version(binary: Path, *, timeout: float = 15.0) -> str:
    """Run ``sure version`` and return its stdout line."""
    try:
        proc = subprocess.run(
            [str(binary), "version"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ProtocolError(
            ProtocolErrorCode.SURE_UNAVAILABLE,
            f"sure version could not be executed: {exc}",
        ) from exc
    if proc.returncode != 0:
        raise ProtocolError(
            ProtocolErrorCode.SURE_UNAVAILABLE,
            f"sure version failed with exit code {proc.returncode}",
            details={"stderr": proc.stderr[:500]},
        )
    output = proc.stdout.strip()
    if not output:
        raise ProtocolError(
            ProtocolErrorCode.SURE_UNAVAILABLE,
            "sure version produced empty output",
        )
    return output


def collect_binary_manifest(
    binary: Path,
    *,
    version_output: str | None = None,
) -> dict[str, Any]:
    """Record pinned repository SHA, full binary SHA-256 and version output."""
    resolved = binary.resolve()
    repo_root = _find_repo_root(resolved)
    head = _git_output(repo_root, ["rev-parse", "HEAD"]) if repo_root is not None else None
    dirty = _git_output(repo_root, ["status", "--porcelain"]) if repo_root is not None else None
    version = sure_version(binary) if version_output is None else version_output
    return {
        "source_tool": "sure",
        "env_var": SURE_ENV_VAR,
        "binary_path": str(resolved),
        "binary_sha256": sha256_file(resolved),
        "binary_size_bytes": resolved.stat().st_size,
        "version_output": version,
        "locked_repo_commit": PINNED_SURE_COMMIT,
        "repo_root": str(repo_root) if repo_root is not None else None,
        "repo_head_commit": head,
        "repo_head_matches_lock": head == PINNED_SURE_COMMIT if head is not None else None,
        "repo_worktree_dirty": bool(dirty) if dirty is not None else None,
    }


def _path_is_within(child: Path, parent: Path) -> bool:
    try:
        child_resolved = child.resolve(strict=False)
        parent_resolved = parent.resolve(strict=False)
    except OSError:
        return False
    return child_resolved == parent_resolved or parent_resolved in child_resolved.parents


def ensure_store_outside_project(store_dir: Path, project: Path) -> Path:
    """Validate an absolute isolated store directory that is outside the project."""
    if not isinstance(store_dir, Path):
        store_dir = Path(store_dir)
    if not store_dir.is_absolute():
        raise ProtocolError(
            ProtocolErrorCode.INVALID_PATH,
            f"--store-dir must be an absolute path, got {str(store_dir)!r}",
            details={"store_dir": str(store_dir)},
        )
    if _path_is_within(store_dir, project):
        raise ProtocolError(
            ProtocolErrorCode.INVALID_PATH,
            "Refusing to place the SURE store inside the project being checked",
            details={"store_dir": str(store_dir), "project": str(project)},
        )
    return store_dir


@dataclass(frozen=True)
class SureExecution:
    """One real SURE CLI invocation with separated execution and domain status."""

    command: str
    argv: tuple[str, ...]
    cwd: str
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool
    execution_status: ExecutionStatus
    tool_error_kind: str | None
    envelope: dict[str, Any] | None
    raw_report: dict[str, Any] | None
    outcome: str | None
    protocol_version: int | None
    sure_version_echo: str | None
    store_dir: str
    project: str | None
    anomaly_entry: dict[str, Any] | None = field(default=None)

    @property
    def domain_executed(self) -> bool:
        return self.execution_status in ("ok", "domain_not_clean")

    def to_dict(self) -> dict[str, Any]:
        return {
            "command": self.command,
            "argv": list(self.argv),
            "cwd": self.cwd,
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "timed_out": self.timed_out,
            "execution_status": self.execution_status,
            "tool_error_kind": self.tool_error_kind,
            "envelope": self.envelope,
            "raw_report": self.raw_report,
            "outcome": self.outcome,
            "protocol_version": self.protocol_version,
            "sure_version": self.sure_version_echo,
            "store_dir": self.store_dir,
            "project": self.project,
            "anomaly_entry": self.anomaly_entry,
        }


def _parse_single_json_object(stdout: str) -> tuple[dict[str, Any] | None, str | None]:
    text = stdout.strip()
    if not text:
        return None, "empty_stdout"
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, f"invalid_json:{exc.msg}"
    if not isinstance(parsed, dict):
        return None, "json_not_object"
    return parsed, None


def classify_invocation(
    command: str,
    exit_code: int | None,
    stdout: str,
    stderr: str,
    *,
    timed_out: bool,
) -> tuple[ExecutionStatus, str | None, dict[str, Any] | None, dict[str, Any] | None, dict[str, Any] | None]:
    """Map a process outcome to (execution_status, tool_error_kind, envelope, report, anomaly).

    Domain commands are ``check``, ``recheck`` and ``repair``.  Exit 1 with a
    valid CLI frame carrying ``details.report`` is a normal domain verdict.
    Exit 5, non-JSON output, missing report, timeout or spawn failure is a tool
    execution anomaly and queued as such.
    """
    if timed_out:
        anomaly = {"kind": "timeout", "command": command, "queue": "checker_anomalies"}
        return "tool_error", "timeout", None, None, anomaly
    if exit_code is None:
        anomaly = {"kind": "spawn_error", "command": command, "queue": "checker_anomalies"}
        return "tool_error", "spawn_error", None, None, anomaly

    if command in ("check", "recheck", "repair"):
        envelope, err = _parse_single_json_object(stdout)
        if err is not None:
            kind = "exit_5_non_json" if exit_code == 5 else f"non_json:{err}"
            if exit_code not in (0, 1, 5):
                kind = f"exit_{exit_code}_non_json"
            anomaly = {
                "kind": kind,
                "exit_code": exit_code,
                "command": command,
                "stderr_excerpt": stderr[:500],
                "queue": "checker_anomalies",
            }
            return "tool_error", kind, None, None, anomaly
        assert envelope is not None
        if exit_code == 5:
            anomaly = {
                "kind": "exit_5",
                "exit_code": 5,
                "command": command,
                "outcome": envelope.get("outcome"),
                "details": envelope.get("details"),
                "queue": "checker_anomalies",
            }
            return "tool_error", "exit_5", envelope, None, anomaly
        if exit_code not in (0, 1):
            kind = f"exit_{exit_code}"
            anomaly = {
                "kind": kind,
                "exit_code": exit_code,
                "command": command,
                "outcome": envelope.get("outcome"),
                "queue": "checker_anomalies",
            }
            return "tool_error", kind, envelope, None, anomaly
        details = envelope.get("details")
        report = details.get("report") if isinstance(details, dict) else None
        if not isinstance(report, dict):
            kind = "missing_details_report"
            anomaly = {
                "kind": kind,
                "exit_code": exit_code,
                "command": command,
                "queue": "checker_anomalies",
            }
            return "tool_error", kind, envelope, None, anomaly
        status: ExecutionStatus = "ok" if exit_code == 0 else "domain_not_clean"
        return status, None, envelope, report, None

    # Non-domain commands (doctor, version) — valid JSON on 0/1 is fine.
    if command == "doctor":
        envelope, err = _parse_single_json_object(stdout)
        if err is not None:
            kind = "exit_5_non_json" if exit_code == 5 else f"non_json:{err}"
            anomaly = {"kind": kind, "exit_code": exit_code, "command": command, "queue": "checker_anomalies"}
            return "tool_error", kind, None, None, anomaly
        if exit_code == 5:
            anomaly = {"kind": "exit_5", "exit_code": 5, "command": command, "queue": "checker_anomalies"}
            return "tool_error", "exit_5", envelope, None, anomaly
        if exit_code not in (0, 1):
            kind = f"exit_{exit_code}"
            anomaly = {"kind": kind, "exit_code": exit_code, "command": command, "queue": "checker_anomalies"}
            return "tool_error", kind, envelope, None, anomaly
        return ("ok" if exit_code == 0 else "domain_not_clean"), None, envelope, None, None

    if command == "version":
        envelope, err = _parse_single_json_object(stdout)
        if err is not None:
            kind = "exit_5_non_json" if exit_code == 5 else f"non_json:{err}"
            anomaly = {"kind": kind, "exit_code": exit_code, "command": command, "queue": "checker_anomalies"}
            return "tool_error", kind, None, None, anomaly
        if exit_code != 0:
            kind = f"exit_{exit_code}"
            anomaly = {"kind": kind, "exit_code": exit_code, "command": command, "queue": "checker_anomalies"}
            return "tool_error", kind, envelope, None, anomaly
        if envelope.get("command") != "version" or envelope.get("outcome") != "ok":
            anomaly = {
                "kind": "malformed_version_frame",
                "exit_code": exit_code,
                "command": command,
                "queue": "checker_anomalies",
            }
            return "tool_error", "malformed_version_frame", envelope, None, anomaly
        return "ok", None, envelope, None, None

    if exit_code == 0:
        return "ok", None, None, None, None
    kind = f"exit_{exit_code}"
    anomaly = {"kind": kind, "exit_code": exit_code, "command": command, "queue": "checker_anomalies"}
    return "tool_error", kind, None, None, anomaly


class SureClient:
    """Isolated real ``SURE`` CLI client."""

    def __init__(
        self,
        binary: Path,
        store_dir: Path,
        *,
        settings_file: Path | None = None,
        timeout: float = 120.0,
        env: Mapping[str, str] | None = None,
    ) -> None:
        if not Path(store_dir).is_absolute():
            raise ProtocolError(
                ProtocolErrorCode.INVALID_PATH,
                f"store_dir must be absolute: {str(store_dir)!r}",
            )
        self.binary = Path(binary).resolve()
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.settings_file = Path(settings_file).resolve() if settings_file is not None else None
        self.timeout = float(timeout)
        self.env = dict(env) if env is not None else None
        self.anomaly_queue: list[dict[str, Any]] = []
        self.invocations: list[SureExecution] = []

    def _cwd(self) -> Path:
        return self.store_dir

    def _invoke(
        self,
        command: str,
        *,
        project: Path | None = None,
        goal: str | None = None,
        timeout: float | None = None,
    ) -> SureExecution:
        if project is not None:
            project_path = Path(project).resolve()
            ensure_store_outside_project(self.store_dir, project_path)
        else:
            project_path = None
        argv: list[str] = [
            str(self.binary),
            "--store-dir",
            str(self.store_dir),
            "--format",
            "json",
        ]
        if self.settings_file is not None:
            argv.extend(["--settings-file", str(self.settings_file)])
        argv.append(command)
        if project_path is not None:
            argv.append(str(project_path))
        if command == "check" and goal is not None:
            argv.extend(["--goal", goal])

        effective_timeout = self.timeout if timeout is None else float(timeout)
        timed_out = False
        exit_code: int | None = None
        stdout = ""
        stderr = ""
        try:
            proc = subprocess.run(
                argv,
                cwd=str(self._cwd()),
                env=self.env,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=effective_timeout,
                check=False,
            )
            exit_code = proc.returncode
            stdout = proc.stdout
            stderr = proc.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            stderr = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
        except OSError as exc:
            stderr = str(exc)

        execution_status, tool_error_kind, envelope, raw_report, anomaly = classify_invocation(
            command,
            exit_code,
            stdout,
            stderr,
            timed_out=timed_out,
        )
        if anomaly is not None:
            self.anomaly_queue.append(anomaly)
        execution = SureExecution(
            command=command,
            argv=tuple(argv),
            cwd=str(self._cwd()),
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
            execution_status=execution_status,
            tool_error_kind=tool_error_kind,
            envelope=envelope,
            raw_report=raw_report,
            outcome=envelope.get("outcome") if isinstance(envelope, dict) else None,
            protocol_version=envelope.get("protocol_version") if isinstance(envelope, dict) else None,
            sure_version_echo=envelope.get("sure_version") if isinstance(envelope, dict) else None,
            store_dir=str(self.store_dir),
            project=str(project_path) if project_path is not None else None,
            anomaly_entry=anomaly,
        )
        self.invocations.append(execution)
        return execution

    def check(self, project: Path, *, goal: str | None = None, timeout: float | None = None) -> SureExecution:
        return self._invoke("check", project=project, goal=goal, timeout=timeout)

    def recheck(self, project: Path, *, timeout: float | None = None) -> SureExecution:
        return self._invoke("recheck", project=project, timeout=timeout)

    def repair(self, project: Path, *, timeout: float | None = None) -> SureExecution:
        return self._invoke("repair", project=project, timeout=timeout)

    def doctor(self, *, timeout: float | None = None) -> SureExecution:
        return self._invoke("doctor", timeout=timeout)

    def version(self, *, timeout: float | None = None) -> SureExecution:
        return self._invoke("version", timeout=timeout)

    def run_json(self, argv: list[str], *, timeout: float | None = None, command: str = "raw") -> SureExecution:
        """Run an arbitrary SURE argv (used for contract probes) with the same classification."""
        timed_out = False
        exit_code: int | None = None
        stdout = ""
        stderr = ""
        try:
            proc = subprocess.run(
                [str(self.binary), *argv],
                cwd=str(self._cwd()),
                env=self.env,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=self.timeout if timeout is None else float(timeout),
                check=False,
            )
            exit_code = proc.returncode
            stdout = proc.stdout
            stderr = proc.stderr
        except subprocess.TimeoutExpired:
            timed_out = True
        except OSError as exc:
            stderr = str(exc)
        execution_status, tool_error_kind, envelope, raw_report, anomaly = classify_invocation(
            command, exit_code, stdout, stderr, timed_out=timed_out
        )
        if anomaly is not None:
            self.anomaly_queue.append(anomaly)
        execution = SureExecution(
            command=command,
            argv=(str(self.binary), *argv),
            cwd=str(self._cwd()),
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
            execution_status=execution_status,
            tool_error_kind=tool_error_kind,
            envelope=envelope,
            raw_report=raw_report,
            outcome=envelope.get("outcome") if isinstance(envelope, dict) else None,
            protocol_version=envelope.get("protocol_version") if isinstance(envelope, dict) else None,
            sure_version_echo=envelope.get("sure_version") if isinstance(envelope, dict) else None,
            store_dir=str(self.store_dir),
            project=None,
            anomaly_entry=anomaly,
        )
        self.invocations.append(execution)
        return execution
