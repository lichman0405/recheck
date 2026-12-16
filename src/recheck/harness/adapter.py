"""Real Claude Code / Codex / Pi CLI adapters with isolated execution and redacted traces."""

from __future__ import annotations

from dataclasses import dataclass, field
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import tempfile
import time
from typing import Any, Mapping

from recheck.harness.redaction import Redactor
from recheck.protocol.canonical import format_utc_rfc3339
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode

DEFAULT_MODEL = "deepseek-flash"


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _harness_env(harness: str, base_env: Mapping[str, str], extra_env: Mapping[str, str] | None) -> dict[str, str]:
    env = dict(base_env)
    if harness == "claude":
        # Remove nested-session anti-reentry and parent harness variables while
        # preserving the model endpoint/auth variables (ANTHROPIC_*).
        for key in list(env):
            if key == "CLAUDECODE" or key.startswith("CLAUDE_CODE_") or key.startswith("CLAUDE_"):
                env.pop(key, None)
    if extra_env:
        for key, value in extra_env.items():
            if value is None:
                env.pop(key, None)
            else:
                env[str(key)] = str(value)
    return env


@dataclass
class HarnessRunResult:
    harness: str
    model: str
    command_template: list[str]
    prompt: str
    cwd: str
    exit_code: int | None
    timed_out: bool
    stdout: str
    stderr: str
    result_text: str
    usage: dict[str, Any] = field(default_factory=dict)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    session_id: str | None = None
    duration_seconds: float = 0.0
    started_at: str = ""
    finished_at: str = ""
    terminated_by_control: bool = False
    termination_reason: str | None = None
    parse_warnings: list[str] = field(default_factory=list)

    def trace(
        self,
        redactor: Redactor,
        *,
        observation_scope: str = "full",
        gateway_calls: list[dict[str, Any]] | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        prompt_text = self.prompt or ""
        output_text = self.result_text or ""
        prompt_summary = redactor.redact_text(prompt_text[:600])
        if len(prompt_text) > 600:
            prompt_summary += "... [truncated]"
        command_summary = redactor.redact_text(" ".join(shlex.quote(part) for part in self.command_template))
        output_redacted = redactor.redact_text(output_text)
        output_truncated = len(output_redacted) > 20000
        if output_truncated:
            output_redacted = output_redacted[:20000] + "... [truncated]"
        trace_obj: dict[str, Any] = {
            "schema_version": "recheck.harness.trace.v1",
            "harness": self.harness,
            "model": self.model,
            "observation_scope": observation_scope,
            "command_summary": command_summary,
            "prompt_summary": prompt_summary,
            "prompt_sha256": "sha256:" + _sha256_text(prompt_text),
            "output": output_redacted,
            "output_truncated": output_truncated,
            "output_sha256": "sha256:" + _sha256_text(output_text),
            "cwd_label": "[ISOLATED_WORKSPACE]",
            "exit_code": self.exit_code,
            "timed_out": self.timed_out,
            "terminated_by_control": self.terminated_by_control,
            "termination_reason": self.termination_reason,
            "duration_seconds": round(float(self.duration_seconds), 4),
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "session_id": self.session_id,
            "usage": redactor.redact_obj(self.usage),
            "tool_calls": redactor.redact_obj(self.tool_calls),
            "gateway_calls": redactor.redact_obj(gateway_calls or []),
            "stderr_summary": redactor.redact_text((self.stderr or "")[:800]),
            "parse_warnings": list(self.parse_warnings),
            "redacted": True,
        }
        if extra:
            for key, value in extra.items():
                trace_obj[key] = redactor.redact_obj(value)
        return trace_obj


@dataclass
class _RawProcessOutput:
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool
    duration_seconds: float
    started_at: str
    finished_at: str
    terminated_by_control: bool
    termination_reason: str | None


class RunningHarnessProcess:
    """Handle for a running real harness process with control-driven termination."""

    def __init__(
        self,
        *,
        harness: str,
        model: str,
        command_template: list[str],
        argv: list[str],
        prompt: str,
        cwd: Path,
        env: Mapping[str, str],
        proc: subprocess.Popen[bytes],
        stdout_file: Any,
        stderr_file: Any,
        started_at: str,
        started_monotonic: float,
        read_only: bool,
    ) -> None:
        self.harness = harness
        self.model = model
        self.command_template = command_template
        self.argv = argv
        self.prompt = prompt
        self.cwd = cwd
        self._env = dict(env)
        self.proc = proc
        self._stdout_file = stdout_file
        self._stderr_file = stderr_file
        self.started_at = started_at
        self._started_monotonic = started_monotonic
        self.read_only = read_only
        self._terminated_by_control = False
        self._termination_reason: str | None = None
        self._raw: _RawProcessOutput | None = None

    @property
    def pid(self) -> int:
        return int(self.proc.pid)

    def poll(self) -> int | None:
        return self.proc.poll()

    def is_running(self) -> bool:
        return self.proc.poll() is None

    def _read_files(self) -> tuple[str, str]:
        self._stdout_file.flush()
        self._stderr_file.flush()
        self._stdout_file.seek(0)
        self._stderr_file.seek(0)
        stdout = self._stdout_file.read().decode("utf-8", errors="replace")
        stderr = self._stderr_file.read().decode("utf-8", errors="replace")
        return stdout, stderr

    def terminate_by_control(self, reason: str, *, grace_seconds: float = 2.0) -> dict[str, Any]:
        """Terminate the real harness process group on behalf of a control action."""

        was_running = self.proc.poll() is None
        self._terminated_by_control = True
        self._termination_reason = reason
        if was_running:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    self.proc.terminate()
                except OSError:
                    pass
            try:
                self.proc.wait(timeout=grace_seconds)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    try:
                        self.proc.kill()
                    except OSError:
                        pass
                try:
                    self.proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
        rc = self.proc.poll()
        return {
            "was_running": was_running,
            "terminated": True,
            "exit_code": rc,
            "termination_reason": reason,
            "signal_terminated": rc is not None and rc < 0,
        }

    def wait(self, timeout: float | None = None) -> _RawProcessOutput:
        if self._raw is not None:
            return self._raw
        timed_out = False
        try:
            self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            self._terminated_by_control = True
            self._termination_reason = self._termination_reason or "adapter_timeout"
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    self.proc.kill()
                except OSError:
                    pass
            try:
                self.proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
        finished_at = format_utc_rfc3339(_utcnow())
        duration = max(0.0, time.monotonic() - self._started_monotonic)
        stdout, stderr = self._read_files()
        self._raw = _RawProcessOutput(
            exit_code=self.proc.poll(),
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
            duration_seconds=duration,
            started_at=self.started_at,
            finished_at=finished_at,
            terminated_by_control=self._terminated_by_control,
            termination_reason=self._termination_reason,
        )
        return self._raw

    def collect_result(self, *, parse: bool = True) -> HarnessRunResult:
        raw = self.wait(timeout=5.0)
        return _build_result(
            harness=self.harness,
            model=self.model,
            command_template=self.command_template,
            prompt=self.prompt,
            cwd=self.cwd,
            env=self._env,
            raw=raw,
            parse=parse,
        )

    def close(self) -> None:
        for handle in (self._stdout_file, self._stderr_file):
            try:
                handle.close()
            except Exception:
                pass


class RealHarnessAdapter:
    """Executes real claude / codex / pi CLIs in isolated workspaces."""

    def __init__(
        self,
        *,
        env: Mapping[str, str] | None = None,
        default_model: str = DEFAULT_MODEL,
        default_timeout: float = 180.0,
    ) -> None:
        self.env = dict(os.environ if env is None else env)
        self.default_model = default_model
        self.default_timeout = float(default_timeout)

    def _build_argv(
        self,
        harness: str,
        prompt: str,
        *,
        model: str,
        read_only: bool,
    ) -> tuple[list[str], list[str]]:
        if harness == "claude":
            flags = [
                "claude",
                "-p",
                "--model",
                model,
                "--output-format",
                "json",
            ]
            if read_only:
                flags += [
                    "--permission-mode",
                    "plan",
                    "--allowedTools",
                    "Read,Grep,Glob",
                ]
            else:
                flags += [
                    "--dangerously-skip-permissions",
                    "--allowedTools",
                    "Bash",
                ]
            argv = flags + ["--", prompt]
            template = flags + ["--", "<PROMPT>"]
            return argv, template
        if harness == "codex":
            flags = [
                "codex",
                "exec",
                "--skip-git-repo-check",
                "--json",
                "--sandbox",
                "read-only" if read_only else "workspace-write",
                "-c",
                'approval_policy="never"',
            ]
            if not read_only:
                # Allow loopback access to the controlled tool gateway inside the isolated sandbox.
                flags += ["-c", "sandbox_workspace_write.network_access=true"]
            flags += ["--model", model]
            argv = flags + [prompt]
            template = flags + ["<PROMPT>"]
            return argv, template
        if harness == "pi":
            flags = [
                "pi",
                "-p",
                "--no-session",
                "--no-extensions",
                "--no-skills",
                "--no-prompt-templates",
                "--no-context-files",
                "--model",
                model,
                "--mode",
                "json",
            ]
            if read_only:
                flags += ["--tools", "read"]
            argv = flags + [prompt]
            template = flags + ["<PROMPT>"]
            return argv, template
        raise ProtocolError(
            ProtocolErrorCode.HARNESS_UNAVAILABLE,
            f"Unknown real harness {harness!r}",
            details={"harness": harness},
        )

    def start_process(
        self,
        harness: str,
        prompt: str,
        *,
        cwd: Path | str,
        model: str | None = None,
        timeout: float | None = None,
        extra_env: Mapping[str, str] | None = None,
        read_only: bool = False,
        base_env: Mapping[str, str] | None = None,
    ) -> RunningHarnessProcess:
        resolved_model = model or self.default_model
        cwd_path = Path(cwd)
        if not cwd_path.is_dir():
            raise ProtocolError(
                ProtocolErrorCode.CONTROL_INVALID_STATE,
                "Harness working directory does not exist",
                details={"cwd_label": "[ISOLATED_WORKSPACE]"},
            )
        argv, template = self._build_argv(harness, prompt, model=resolved_model, read_only=read_only)
        env = _harness_env(harness, self.env if base_env is None else base_env, extra_env)
        stdout_file = tempfile.TemporaryFile(mode="w+b")
        stderr_file = tempfile.TemporaryFile(mode="w+b")
        started_at = format_utc_rfc3339(_utcnow())
        started_monotonic = time.monotonic()
        try:
            proc = subprocess.Popen(
                argv,
                cwd=str(cwd_path),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=stdout_file,
                stderr=stderr_file,
                start_new_session=True,
            )
        except FileNotFoundError as exc:
            stdout_file.close()
            stderr_file.close()
            raise ProtocolError(
                ProtocolErrorCode.HARNESS_UNAVAILABLE,
                f"Harness executable {harness!r} was not found",
                details={"harness": harness, "reason": "executable_not_found"},
            ) from exc
        except OSError as exc:
            stdout_file.close()
            stderr_file.close()
            raise ProtocolError(
                ProtocolErrorCode.HARNESS_UNAVAILABLE,
                f"Harness {harness!r} could not be started",
                details={"harness": harness, "reason": type(exc).__name__},
            ) from exc
        return RunningHarnessProcess(
            harness=harness,
            model=resolved_model,
            command_template=template,
            argv=argv,
            prompt=prompt,
            cwd=cwd_path,
            env=env,
            proc=proc,
            stdout_file=stdout_file,
            stderr_file=stderr_file,
            started_at=started_at,
            started_monotonic=started_monotonic,
            read_only=read_only,
        )

    def run(
        self,
        harness: str,
        prompt: str,
        *,
        cwd: Path | str,
        model: str | None = None,
        timeout: float | None = None,
        extra_env: Mapping[str, str] | None = None,
        read_only: bool = False,
        base_env: Mapping[str, str] | None = None,
    ) -> HarnessRunResult:
        resolved_timeout = self.default_timeout if timeout is None else float(timeout)
        running = self.start_process(
            harness,
            prompt,
            cwd=cwd,
            model=model,
            timeout=resolved_timeout,
            extra_env=extra_env,
            read_only=read_only,
            base_env=base_env,
        )
        try:
            raw = running.wait(timeout=resolved_timeout)
            if raw.timed_out:
                raise ProtocolError(
                    ProtocolErrorCode.HARNESS_UNAVAILABLE,
                    f"Harness {harness!r} timed out after {resolved_timeout}s",
                    details={"harness": harness, "reason": "timeout", "timeout_seconds": resolved_timeout},
                )
            result = _build_result(
                harness=harness,
                model=running.model,
                command_template=running.command_template,
                prompt=prompt,
                cwd=Path(cwd),
                env=running._env,
                raw=raw,
                parse=True,
            )
            if result.exit_code != 0:
                redactor = Redactor(env=running._env)
                raise ProtocolError(
                    ProtocolErrorCode.HARNESS_UNAVAILABLE,
                    f"Harness {harness!r} exited non-zero ({result.exit_code})",
                    details={
                        "harness": harness,
                        "exit_code": result.exit_code,
                        "stderr_summary": redactor.redact_text(raw.stderr[:400]),
                    },
                )
            return result
        finally:
            running.close()


def _parse_claude(raw: _RawProcessOutput, env: Mapping[str, str]) -> dict[str, Any]:
    text = raw.stdout.strip()
    if not text:
        return {"result_text": "", "usage": {}, "tool_calls": [], "session_id": None, "warnings": ["empty_stdout"]}
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        # Claude may emit a JSON array/stream in some versions; try last JSON object line.
        obj = None
        for line in reversed(text.splitlines()):
            candidate = line.strip()
            if not candidate:
                continue
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    obj = parsed
                    break
            except json.JSONDecodeError:
                continue
        if obj is None:
            raise ProtocolError(
                ProtocolErrorCode.HARNESS_UNAVAILABLE,
                "Claude CLI output could not be parsed as JSON",
                details={"harness": "claude", "reason": "output_parse_failed"},
            )
    if not isinstance(obj, dict):
        raise ProtocolError(
            ProtocolErrorCode.HARNESS_UNAVAILABLE,
            "Claude CLI output was not a JSON object",
            details={"harness": "claude", "reason": "output_parse_failed"},
        )
    result_text = obj.get("result")
    if not isinstance(result_text, str):
        result_text = ""
    usage = dict(obj.get("usage") or {}) if isinstance(obj.get("usage"), dict) else {}
    if isinstance(obj.get("total_cost_usd"), (int, float)):
        usage["total_cost_usd"] = obj.get("total_cost_usd")
    if isinstance(obj.get("duration_ms"), (int, float)):
        usage["duration_ms"] = obj.get("duration_ms")
    if isinstance(obj.get("num_turns"), int):
        usage["num_turns"] = obj.get("num_turns")
    session_id = obj.get("session_id") if isinstance(obj.get("session_id"), str) else None
    tool_calls: list[dict[str, Any]] = []
    denials = obj.get("permission_denials")
    if isinstance(denials, list):
        for item in denials:
            tool_calls.append({"kind": "permission_denial", "detail": item})
    warnings = []
    if obj.get("is_error") is True:
        warnings.append("claude_is_error")
    return {
        "result_text": result_text,
        "usage": usage,
        "tool_calls": tool_calls,
        "session_id": session_id,
        "warnings": warnings,
    }


def _parse_codex(raw: _RawProcessOutput, env: Mapping[str, str]) -> dict[str, Any]:
    result_text = ""
    usage: dict[str, Any] = {}
    tool_calls: list[dict[str, Any]] = []
    session_id: str | None = None
    warnings: list[str] = []
    saw_json = False
    for line in raw.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        saw_json = True
        etype = event.get("type")
        if etype == "thread.started" and isinstance(event.get("thread_id"), str):
            session_id = event["thread_id"]
        elif etype == "item.completed":
            item = event.get("item")
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            if itype == "agent_message" and isinstance(item.get("text"), str):
                if item.get("phase") in (None, "final_answer"):
                    result_text = item["text"]
            elif itype == "command_execution":
                tool_calls.append(
                    {
                        "kind": "command_execution",
                        "command": item.get("command"),
                        "output": item.get("aggregated_output"),
                        "exit_code": item.get("exit_code"),
                        "status": item.get("status"),
                    }
                )
            elif itype == "error":
                warnings.append("codex_item_error")
        elif etype == "turn.completed":
            if isinstance(event.get("usage"), dict):
                usage = dict(event["usage"])
    if not saw_json:
        stripped = raw.stdout.strip()
        if stripped:
            result_text = stripped
            warnings.append("codex_output_not_jsonl")
        else:
            warnings.append("codex_empty_stdout")
    return {
        "result_text": result_text,
        "usage": usage,
        "tool_calls": tool_calls,
        "session_id": session_id,
        "warnings": warnings,
    }


def _parse_pi(raw: _RawProcessOutput, env: Mapping[str, str]) -> dict[str, Any]:
    result_text = ""
    usage: dict[str, Any] = {}
    tool_calls: list[dict[str, Any]] = []
    pending_tools: dict[str, dict[str, Any]] = {}
    session_id: str | None = None
    warnings: list[str] = []
    saw_json = False
    for line in raw.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        saw_json = True
        etype = event.get("type")
        if etype == "session" and isinstance(event.get("id"), str):
            session_id = event["id"]
        elif etype == "tool_execution_start":
            call_id = event.get("toolCallId")
            if isinstance(call_id, str):
                pending_tools[call_id] = {
                    "kind": "tool_call",
                    "tool_name": event.get("toolName"),
                    "input": event.get("args"),
                    "started_at": event.get("timestamp") or None,
                }
        elif etype == "tool_execution_end":
            call_id = event.get("toolCallId")
            record = pending_tools.pop(call_id, {"kind": "tool_call", "tool_name": event.get("toolName")}) if isinstance(call_id, str) else {"kind": "tool_call", "tool_name": event.get("toolName")}
            result_obj = event.get("result")
            output_text = ""
            if isinstance(result_obj, dict):
                content = result_obj.get("content")
                if isinstance(content, list):
                    texts = [c.get("text", "") for c in content if isinstance(c, dict) and isinstance(c.get("text"), str)]
                    output_text = "".join(texts)
            record.update(
                {
                    "output": output_text,
                    "is_error": event.get("isError"),
                    "duration_ms": event.get("durationMs"),
                }
            )
            tool_calls.append(record)
        elif etype == "message_end":
            message = event.get("message")
            if not isinstance(message, dict):
                continue
            role = message.get("role")
            if role == "assistant":
                content = message.get("content")
                texts: list[str] = []
                if isinstance(content, list):
                    for block in content:
                        if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
                            texts.append(block["text"])
                joined = "".join(texts)
                if joined:
                    result_text = joined
                if isinstance(message.get("usage"), dict):
                    usage = dict(message["usage"])
                if isinstance(message.get("provider"), str):
                    usage.setdefault("provider", message["provider"])
                if isinstance(message.get("model"), str):
                    usage.setdefault("model", message["model"])
            elif role == "toolResult":
                # Track tool results not already seen via tool_execution_end.
                pass
        elif etype == "agent_settled":
            if event.get("aborted"):
                warnings.append("pi_aborted")
    if not saw_json:
        stripped = raw.stdout.strip()
        if stripped:
            result_text = stripped
            warnings.append("pi_output_not_jsonl")
        else:
            warnings.append("pi_empty_stdout")
    return {
        "result_text": result_text,
        "usage": usage,
        "tool_calls": tool_calls,
        "session_id": session_id,
        "warnings": warnings,
    }


_PARSERS = {"claude": _parse_claude, "codex": _parse_codex, "pi": _parse_pi}


def _build_result(
    *,
    harness: str,
    model: str,
    command_template: list[str],
    prompt: str,
    cwd: Path,
    env: Mapping[str, str],
    raw: _RawProcessOutput,
    parse: bool,
) -> HarnessRunResult:
    parsed = {"result_text": raw.stdout, "usage": {}, "tool_calls": [], "session_id": None, "warnings": []}
    parse_error: str | None = None
    if parse:
        try:
            parsed = _PARSERS[harness](raw, env)
        except ProtocolError as exc:
            parse_error = exc.message
            parsed["warnings"] = ["parse_failed"]
    return HarnessRunResult(
        harness=harness,
        model=model,
        command_template=list(command_template),
        prompt=prompt,
        cwd=str(cwd),
        exit_code=raw.exit_code,
        timed_out=raw.timed_out,
        stdout=raw.stdout,
        stderr=raw.stderr,
        result_text=parsed["result_text"],
        usage=parsed.get("usage", {}),
        tool_calls=parsed.get("tool_calls", []),
        session_id=parsed.get("session_id"),
        duration_seconds=raw.duration_seconds,
        started_at=raw.started_at,
        finished_at=raw.finished_at,
        terminated_by_control=raw.terminated_by_control,
        termination_reason=raw.termination_reason,
        parse_warnings=parsed.get("warnings", []) + ([parse_error] if parse_error else []),
    )
