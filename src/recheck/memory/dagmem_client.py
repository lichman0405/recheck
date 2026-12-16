"""Real Rust ``dagmem`` CLI client and binary manifest helpers.

The Recheck memory projector never fakes dagmem semantics in Python: every
write, status change and query is delegated to the locked Rust binary named by
``RECHECK_DAGMEM_BIN`` through its versioned ``--json`` CLI contract.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Protocol

from recheck.pins import PINNED_UPSTREAM_REPOS
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode

DAGMEM_ENV_VAR = "RECHECK_DAGMEM_BIN"
PINNED_DAGMEM_COMMIT = PINNED_UPSTREAM_REPOS["dagmem"]

_REQUIRED_COMMAND_KEYS: dict[str, tuple[str, ...]] = {
    "init": ("store", "branch", "core_version"),
    "session_start": ("session", "branch", "read_check", "project"),
    "put": (
        "id",
        "derivation",
        "commit",
        "declared_inputs",
        "observed_inputs",
        "seen_inputs",
        "promoted_inputs",
    ),
    "get": ("id", "type", "body", "seq", "status", "derivation", "created_by"),
    "search": ("results",),
    "context": ("text", "included"),
    "status_set": ("event", "commit"),
    "status_show": ("id", "effective", "explicit", "reasons", "reasons_total", "superseded_by"),
    "review": ("items", "total", "truncated"),
    "impact": (
        "target",
        "would_be_suspect",
        "would_be_possibly_affected",
        "would_be_suspect_total",
        "would_be_possibly_affected_total",
        "already_suspect_total",
        "already_possibly_affected_total",
        "truncated",
    ),
    "trace": ("root", "nodes", "edges", "nodes_total", "truncated"),
    "branch_create": ("name", "head"),
    "branch_list": ("branches",),
    "log": ("commits",),
    "reindex": ("ok",),
    "verify": ("ok", "objects", "corrupt"),
    "stats": ("groups",),
}


class DagmemCliError(Exception):
    """Structured error returned by the dagmem CLI (exit code 2)."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        exit_code: int,
        stdout: str = "",
        stderr: str = "",
    ) -> None:
        super().__init__(f"[dagmem:{code}] {message}")
        self.code = code
        self.message = message
        self.exit_code = exit_code
        self.stdout = stdout
        self.stderr = stderr

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "exit_code": self.exit_code,
        }


def resolve_dagmem_bin(
    env_var: str = DAGMEM_ENV_VAR,
    *,
    requirement: str = "dagmem",
) -> Path:
    """Resolve and validate the real dagmem executable; never falls back."""
    raw = os.environ.get(env_var)
    if not raw:
        raise ProtocolError(
            ProtocolErrorCode.DAGMEM_UNAVAILABLE,
            f"{env_var} is not set; a real Rust dagmem binary is required for {requirement}",
            details={"env_var": env_var},
        )
    path = Path(raw).expanduser()
    if not path.is_file():
        raise ProtocolError(
            ProtocolErrorCode.DAGMEM_UNAVAILABLE,
            f"{env_var} points to a missing file: {path}",
            details={"env_var": env_var, "path": str(path)},
        )
    if not os.access(path, os.X_OK):
        raise ProtocolError(
            ProtocolErrorCode.DAGMEM_UNAVAILABLE,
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


def dagmem_version(binary: Path, *, timeout: float = 15.0) -> str:
    proc = subprocess.run(
        [str(binary), "--version"],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise ProtocolError(
            ProtocolErrorCode.DAGMEM_UNAVAILABLE,
            f"dagmem --version failed with exit code {proc.returncode}",
            details={"stderr": proc.stderr[:500]},
        )
    return proc.stdout.strip()


def _find_repo_root(binary: Path) -> Path | None:
    override = os.environ.get("RECHECK_DAGMEM_REPO")
    if override:
        candidate = Path(override).expanduser().resolve()
        if (candidate / ".git").exists():
            return candidate
    current = binary.resolve().parent
    for candidate in (current, *current.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def _git_commit(repo: Path) -> dict[str, Any]:
    try:
        head = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        status = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {"head": None, "dirty": None}
    if head.returncode != 0:
        return {"head": None, "dirty": None}
    return {
        "head": head.stdout.strip(),
        "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
    }


def collect_binary_manifest(
    binary: Path | None = None,
    *,
    env_var: str = DAGMEM_ENV_VAR,
) -> dict[str, Any]:
    """Collect the full run-manifest facts for the real dagmem binary."""
    bin_path = resolve_dagmem_bin(env_var) if binary is None else Path(binary)
    if not bin_path.is_file() or not os.access(bin_path, os.X_OK):
        raise ProtocolError(
            ProtocolErrorCode.DAGMEM_UNAVAILABLE,
            f"dagmem binary is missing or not executable: {bin_path}",
        )
    version_output = dagmem_version(bin_path)
    binary_sha = sha256_file(bin_path)
    repo = _find_repo_root(bin_path)
    repo_info = _git_commit(repo) if repo is not None else {"head": None, "dirty": None}
    return {
        "schema_version": "recheck.p41.dagmem_binary_manifest.v1",
        "env_var": env_var,
        "binary_path": str(bin_path),
        "binary_realpath": str(bin_path.resolve()),
        "binary_sha256": binary_sha,
        "version_output": version_output,
        "locked_repo_commit": PINNED_DAGMEM_COMMIT,
        "repo_path": str(repo) if repo is not None else None,
        "repo_head_commit": repo_info["head"],
        "repo_head_matches_lock": repo_info["head"] == PINNED_DAGMEM_COMMIT,
        "repo_dirty": repo_info["dirty"],
    }


class DagmemBackend(Protocol):
    """Backend interface used by the projector and arms (real CLI or test stub)."""

    store: Path

    def init(self) -> dict[str, Any]: ...
    def session_start(self, *, harness: str, model: str, branch: str = "main",
                      read_check: str = "strict", project: str | None = None,
                      model_version: str | None = None) -> dict[str, Any]: ...
    def put(self, *, session: str, record_type: str, body: dict[str, Any],
            inputs: list[str] | tuple[str, ...] = (), about: list[str] | tuple[str, ...] = (),
            seen: list[str] | tuple[str, ...] = (), supersedes: str | None = None,
            completeness: str | None = None, writer: str | None = None) -> dict[str, Any]: ...
    def get(self, *, session: str, record_id: str, max_reasons: int | None = None,
            max_path: int | None = None, writer: str | None = None) -> dict[str, Any]: ...
    def search(self, *, session: str, query: str, type: str | None = None,
               include_revoked: bool = False, limit: int | None = None,
               scope: str | None = None, writer: str | None = None) -> dict[str, Any]: ...
    def context(self, *, session: str, query: str, budget_chars: int | None = None,
                scope: str | None = None, writer: str | None = None) -> dict[str, Any]: ...
    def status_set(self, *, session: str, record_id: str, status: str, reason: str,
                   evidence: list[str] | tuple[str, ...] = ()) -> dict[str, Any]: ...
    def status_show(self, *, session: str, record_id: str, max_reasons: int | None = None,
                    max_path: int | None = None) -> dict[str, Any]: ...
    def review(self, *, session: str, type: str | None = None, scope: str | None = None,
               include_superseded: bool = False, limit: int | None = None) -> dict[str, Any]: ...
    def impact(self, *, session: str, record_id: str, limit: int | None = None) -> dict[str, Any]: ...
    def trace(self, *, session: str, record_id: str, direction: str, deps: str | None = None,
              depth: int | None = None, limit: int | None = None) -> dict[str, Any]: ...
    def branch_create(self, *, name: str, from_branch: str | None = None) -> dict[str, Any]: ...
    def branch_list(self) -> dict[str, Any]: ...
    def log(self, *, branch: str | None = None, limit: int | None = None) -> dict[str, Any]: ...
    def reindex(self) -> dict[str, Any]: ...
    def verify(self) -> dict[str, Any]: ...
    def export(self, *, branch: str | None = None) -> dict[str, Any]: ...
    def stats(self, *, by: str, branch: str | None = None) -> dict[str, Any]: ...


class DagmemClient:
    """Versioned JSON CLI client invoking the real ``dagmem`` executable."""

    def __init__(
        self,
        binary: Path | str,
        store: Path | str,
        *,
        timeout: float = 60.0,
        durability: str | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        self.binary = Path(binary)
        self.store = Path(store)
        self.timeout = float(timeout)
        self.durability = durability
        self.env = env

    # ------------------------------------------------------------------
    # Process boundary
    # ------------------------------------------------------------------

    def _command(self, args: list[str], *, with_store: bool = True) -> list[str]:
        if with_store:
            cmd = [str(self.binary), "--store", str(self.store), "--json"]
        else:
            cmd = [str(self.binary), "--json"]
        if self.durability is not None:
            cmd.extend(["--durability", self.durability])
        cmd.extend(args)
        return cmd

    def _run_raw(
        self,
        args: list[str],
        *,
        with_store: bool = True,
        allow_error: bool = False,
    ) -> tuple[int, str, str]:
        cmd = self._command(args, with_store=with_store)
        env = os.environ.copy()
        if self.env:
            env.update(self.env)
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                check=False,
                env=env,
            )
        except FileNotFoundError as exc:
            raise ProtocolError(
                ProtocolErrorCode.DAGMEM_UNAVAILABLE,
                f"dagmem binary not found: {self.binary}",
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise DagmemCliError(
                "timeout",
                f"dagmem command timed out after {self.timeout}s: {args[:2]}",
                exit_code=-1,
            ) from exc
        if proc.returncode == 0:
            return proc.returncode, proc.stdout, proc.stderr
        if proc.returncode == 2:
            code = "cli_error"
            message = proc.stdout.strip() or proc.stderr.strip()
            try:
                parsed = json.loads(proc.stdout)
                err = parsed.get("error") if isinstance(parsed, dict) else None
                if isinstance(err, dict):
                    code = str(err.get("code", code))
                    message = str(err.get("message", message))
            except (json.JSONDecodeError, AttributeError):
                pass
            if allow_error:
                return proc.returncode, proc.stdout, proc.stderr
            raise DagmemCliError(
                code,
                message,
                exit_code=2,
                stdout=proc.stdout,
                stderr=proc.stderr,
            )
        raise DagmemCliError(
            "unexpected_exit_code",
            f"dagmem exited with code {proc.returncode}: {proc.stderr.strip()[:300]}",
            exit_code=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )

    def _run(self, args: list[str], *, expect: str | None = None, with_store: bool = True) -> dict[str, Any]:
        _, stdout, _ = self._run_raw(args, with_store=with_store)
        try:
            parsed = json.loads(stdout)
        except json.JSONDecodeError as exc:
            raise DagmemCliError(
                "invalid_json",
                f"dagmem stdout is not a single JSON value: {stdout[:200]!r}",
                exit_code=0,
                stdout=stdout,
            ) from exc
        if not isinstance(parsed, dict):
            raise DagmemCliError(
                "invalid_json",
                "dagmem stdout JSON value must be an object",
                exit_code=0,
                stdout=stdout,
            )
        if expect is not None:
            required = _REQUIRED_COMMAND_KEYS.get(expect, ())
            missing = [key for key in required if key not in parsed]
            if missing:
                raise DagmemCliError(
                    "contract_mismatch",
                    f"dagmem {expect} output missing keys: {missing}",
                    exit_code=0,
                    stdout=stdout,
                )
        return parsed

    def call_raw_error(
        self,
        args: list[str],
        *,
        with_store: bool = True,
    ) -> dict[str, Any]:
        """Invoke a command expected to fail; return structured error + exit code."""
        rc, stdout, stderr = self._run_raw(args, with_store=with_store, allow_error=True)
        try:
            parsed = json.loads(stdout)
        except json.JSONDecodeError:
            parsed = None
        error_obj = None
        if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict):
            error_obj = parsed["error"]
        return {
            "exit_code": rc,
            "stdout_json": parsed,
            "error": error_obj,
            "stderr": stderr,
        }

    # ------------------------------------------------------------------
    # Contract commands
    # ------------------------------------------------------------------

    def compile_args(self, command: str, **options: Any) -> list[str]:
        """Build CLI args for one contract command without executing it."""
        args: list[str] = [command]
        return args

    def init(self) -> dict[str, Any]:
        return self._run(["init"], expect="init")

    def session_start(
        self,
        *,
        harness: str,
        model: str,
        branch: str = "main",
        read_check: str = "strict",
        project: str | None = None,
        model_version: str | None = None,
        harness_version: str | None = None,
    ) -> dict[str, Any]:
        args = [
            "session", "start",
            "--harness", harness,
            "--model", model,
            "--branch", branch,
            "--read-check", read_check,
        ]
        if project is not None:
            args.extend(["--project", project])
        if model_version is not None:
            args.extend(["--model-version", model_version])
        if harness_version is not None:
            args.extend(["--harness-version", harness_version])
        return self._run(args, expect="session_start")

    def put(
        self,
        *,
        session: str,
        record_type: str,
        body: dict[str, Any],
        inputs: list[str] | tuple[str, ...] = (),
        about: list[str] | tuple[str, ...] = (),
        seen: list[str] | tuple[str, ...] = (),
        supersedes: str | None = None,
        blobs: list[str] | tuple[str, ...] = (),
        completeness: str | None = None,
        writer: str | None = None,
    ) -> dict[str, Any]:
        args = [
            "put",
            "--session", session,
            "--type", record_type,
            "--body", json.dumps(body, ensure_ascii=False, separators=(",", ":")),
        ]
        for item in inputs:
            args.extend(["--input", item])
        for item in about:
            args.extend(["--about", item])
        for item in seen:
            args.extend(["--seen", item])
        for item in blobs:
            args.extend(["--blob", item])
        if supersedes is not None:
            args.extend(["--supersedes", supersedes])
        if completeness is not None:
            args.extend(["--completeness", completeness])
        if writer is not None:
            args.extend(["--writer", writer])
        return self._run(args, expect="put")

    def get(
        self,
        *,
        session: str,
        record_id: str,
        max_reasons: int | None = None,
        max_path: int | None = None,
        writer: str | None = None,
    ) -> dict[str, Any]:
        args = ["get", "--session", session, "--id", record_id]
        if max_reasons is not None:
            args.extend(["--max-reasons", str(max_reasons)])
        if max_path is not None:
            args.extend(["--max-path", str(max_path)])
        if writer is not None:
            args.extend(["--writer", writer])
        return self._run(args, expect="get")

    def search(
        self,
        *,
        session: str,
        query: str,
        type: str | None = None,
        include_revoked: bool = False,
        limit: int | None = None,
        scope: str | None = None,
        writer: str | None = None,
    ) -> dict[str, Any]:
        args = ["search", "--session", session, "--query", query]
        if type is not None:
            args.extend(["--type", type])
        if include_revoked:
            args.append("--include-revoked")
        if limit is not None:
            args.extend(["--limit", str(limit)])
        if scope is not None:
            args.extend(["--scope", scope])
        if writer is not None:
            args.extend(["--writer", writer])
        return self._run(args, expect="search")

    def context(
        self,
        *,
        session: str,
        query: str,
        budget_chars: int | None = None,
        scope: str | None = None,
        writer: str | None = None,
    ) -> dict[str, Any]:
        args = ["context", "--session", session, "--query", query]
        if budget_chars is not None:
            args.extend(["--budget-chars", str(budget_chars)])
        if scope is not None:
            args.extend(["--scope", scope])
        if writer is not None:
            args.extend(["--writer", writer])
        return self._run(args, expect="context")

    def status_set(
        self,
        *,
        session: str,
        record_id: str,
        status: str,
        reason: str,
        evidence: list[str] | tuple[str, ...] = (),
    ) -> dict[str, Any]:
        args = [
            "status", "set",
            "--session", session,
            "--id", record_id,
            "--status", status,
            "--reason", reason,
        ]
        for item in evidence:
            args.extend(["--evidence", item])
        return self._run(args, expect="status_set")

    def status_show(
        self,
        *,
        session: str,
        record_id: str,
        max_reasons: int | None = None,
        max_path: int | None = None,
    ) -> dict[str, Any]:
        args = ["status", "show", "--session", session, "--id", record_id]
        if max_reasons is not None:
            args.extend(["--max-reasons", str(max_reasons)])
        if max_path is not None:
            args.extend(["--max-path", str(max_path)])
        return self._run(args, expect="status_show")

    def review(
        self,
        *,
        session: str,
        type: str | None = None,
        scope: str | None = None,
        include_superseded: bool = False,
        limit: int | None = None,
    ) -> dict[str, Any]:
        args = ["review", "--session", session]
        if type is not None:
            args.extend(["--type", type])
        if scope is not None:
            args.extend(["--scope", scope])
        if include_superseded:
            args.append("--include-superseded")
        if limit is not None:
            args.extend(["--limit", str(limit)])
        return self._run(args, expect="review")

    def impact(self, *, session: str, record_id: str, limit: int | None = None) -> dict[str, Any]:
        args = ["impact", "--session", session, "--id", record_id]
        if limit is not None:
            args.extend(["--limit", str(limit)])
        return self._run(args, expect="impact")

    def trace(
        self,
        *,
        session: str,
        record_id: str,
        direction: str,
        deps: str | None = None,
        depth: int | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        args = ["trace", "--session", session, "--id", record_id, "--direction", direction]
        if deps is not None:
            args.extend(["--deps", deps])
        if depth is not None:
            args.extend(["--depth", str(depth)])
        if limit is not None:
            args.extend(["--limit", str(limit)])
        return self._run(args, expect="trace")

    def branch_create(self, *, name: str, from_branch: str | None = None) -> dict[str, Any]:
        args = ["branch", "create", "--name", name]
        if from_branch is not None:
            args.extend(["--from", from_branch])
        return self._run(args, expect="branch_create")

    def branch_list(self) -> dict[str, Any]:
        return self._run(["branch", "list"], expect="branch_list")

    def merge(self, *, session: str, from_branch: str) -> dict[str, Any]:
        return self._run(["merge", "--session", session, "--from", from_branch])

    def log(self, *, branch: str | None = None, limit: int | None = None) -> dict[str, Any]:
        args = ["log"]
        if branch is not None:
            args.extend(["--branch", branch])
        if limit is not None:
            args.extend(["--limit", str(limit)])
        return self._run(args, expect="log")

    def reindex(self) -> dict[str, Any]:
        return self._run(["reindex"], expect="reindex")

    def verify(self) -> dict[str, Any]:
        return self._run(["verify"], expect="verify")

    def stats(self, *, by: str, branch: str | None = None) -> dict[str, Any]:
        args = ["stats", "--by", by]
        if branch is not None:
            args.extend(["--branch", branch])
        return self._run(args, expect="stats")

    def export(self, *, branch: str | None = None) -> dict[str, Any]:
        """Return parsed export nodes/edges. Uses a temp file outside the store."""
        tmp_dir = self.store.parent
        tmp_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix="dagmem_export_", suffix=".jsonl", dir=str(tmp_dir))
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            args = ["export", "--format", "jsonl", "--out", str(tmp_path)]
            if branch is not None:
                args.extend(["--branch", branch])
            _, stdout, _ = self._run_raw(args)
            try:
                counts = json.loads(stdout)
            except json.JSONDecodeError as exc:
                raise DagmemCliError(
                    "invalid_json",
                    f"dagmem export stdout is not JSON: {stdout[:200]!r}",
                    exit_code=0,
                    stdout=stdout,
                ) from exc
            nodes: list[dict[str, Any]] = []
            edges: list[dict[str, Any]] = []
            for line in tmp_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                item = json.loads(line)
                if item.get("kind") == "node":
                    nodes.append(item)
                elif item.get("kind") == "edge":
                    edges.append(item)
            return {
                "counts": counts,
                "nodes": nodes,
                "edges": edges,
            }
        finally:
            try:
                tmp_path.unlink()
            except OSError:
                pass


__all__ = [
    "DAGMEM_ENV_VAR",
    "PINNED_DAGMEM_COMMIT",
    "DagmemBackend",
    "DagmemCliError",
    "DagmemClient",
    "collect_binary_manifest",
    "dagmem_version",
    "resolve_dagmem_bin",
    "sha256_file",
]
