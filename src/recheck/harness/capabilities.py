"""Real capability preflight for the Claude Code, Codex and Pi CLIs (P3.2)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Callable, Mapping

from recheck.control.models import HARNESS_NAMES, HarnessCapabilities
from recheck.harness.redaction import Redactor, sanitize_endpoint
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode

_MISSING = "unavailable"

# Non-interactive one-shot CLI adapters do not support mid-turn live steering;
# the degraded restart path is used for inject.  This is an honest capability
# declaration for the invocation mode actually implemented by RealHarnessAdapter.
_REALTIME_INJECT_CAPABILITY: dict[str, bool] = {
    "claude": False,
    "codex": False,
    "pi": False,
}
_REALTIME_INJECT_NOTE: dict[str, str] = {
    "claude": "claude -p print mode is single-turn; no persistent mid-turn steering in this adapter",
    "codex": "codex exec is a single non-interactive turn; no streaming steering in this adapter",
    "pi": "pi -p print mode is single-turn in this adapter; rpc steering mode is not used",
}


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False


def _subprocess_runner(argv: list[str], env: Mapping[str, str], timeout: float) -> CommandResult:
    try:
        proc = subprocess.run(
            argv,
            env=dict(env),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            check=False,
        )
        return CommandResult(proc.returncode, proc.stdout, proc.stderr, False)
    except FileNotFoundError:
        return CommandResult(127, "", "executable not found", False)
    except subprocess.TimeoutExpired:
        return CommandResult(124, "", "timeout", True)
    except OSError as exc:
        return CommandResult(126, "", f"oserror: {type(exc).__name__}", False)


def _safe_user_home(env: Mapping[str, str]) -> Path:
    home = env.get("HOME") or str(Path.home())
    return Path(home)


def _auth_status(harness: str, env: Mapping[str, str]) -> tuple[bool, str]:
    def _has(key: str) -> bool:
        value = env.get(key)
        return isinstance(value, str) and bool(value.strip())

    if harness == "claude":
        if _has("ANTHROPIC_AUTH_TOKEN"):
            return True, "ANTHROPIC_AUTH_TOKEN"
        if _has("ANTHROPIC_API_KEY"):
            return True, "ANTHROPIC_API_KEY"
        return False, "missing"
    if harness == "codex":
        if _has("OPENAI_API_KEY"):
            return True, "OPENAI_API_KEY"
        codex_home = Path(env.get("CODEX_HOME") or (_safe_user_home(env) / ".codex"))
        for candidate in (codex_home / "auth.json", _safe_user_home(env) / ".codex" / "auth.json"):
            try:
                if candidate.is_file():
                    return True, "codex_auth_file"
            except OSError:
                pass
        return False, "missing"
    if harness == "pi":
        for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "DEEPSEEK_API_KEY"):
            if _has(key):
                return True, key
        pi_dir = Path(env.get("PI_CODING_AGENT_DIR") or (_safe_user_home(env) / ".pi" / "agent"))
        for candidate in (pi_dir / "auth.json", _safe_user_home(env) / ".pi" / "agent" / "auth.json"):
            try:
                if candidate.is_file():
                    return True, "pi_auth_file"
            except OSError:
                pass
        return False, "missing"
    return False, "unknown_harness"


def _endpoint_env_keys(harness: str) -> tuple[str, ...]:
    if harness == "claude":
        return ("ANTHROPIC_BASE_URL",)
    if harness == "codex":
        return ("OPENAI_BASE_URL",)
    return ("OPENAI_BASE_URL", "ANTHROPIC_BASE_URL")


def _default_container_probe(env: Mapping[str, str], runner: Callable[[list[str], Mapping[str, str], float], CommandResult], which: Callable[[str], str | None]) -> bool:
    docker = which("docker")
    if not docker:
        return False
    result = runner([docker, "info", "--format", "{{.ServerVersion}}"], env, 5.0)
    return result.returncode == 0 and bool(result.stdout.strip())


def _default_process_snapshot_probe(which: Callable[[str], str | None]) -> bool:
    return which("criu") is not None


class RealHarnessRegistry:
    """Capability-probing registry compatible with ``ControlController``.

    Implements the same ``capabilities`` / ``capability_matrix`` / ``preflight``
    surface as the P3.1 deterministic registry, but probes the real CLIs and
    authentication configuration.  Missing executables/auth/endpoints fail
    closed with ``RECHECK_E_HARNESS_UNAVAILABLE`` /
    ``RECHECK_E_HARNESS_UNAUTHENTICATED``.
    """

    def __init__(
        self,
        *,
        env: Mapping[str, str] | None = None,
        runner: Callable[[list[str], Mapping[str, str], float], CommandResult] | None = None,
        which: Callable[[str], str | None] | None = None,
        timeout: float = 15.0,
        overrides: Mapping[str, Mapping[str, Any]] | None = None,
        container_probe: Callable[[], bool] | None = None,
        process_snapshot_probe: Callable[[], bool] | None = None,
        realtime_inject: Mapping[str, bool] | None = None,
    ) -> None:
        self.env = dict(os.environ if env is None else env)
        self._runner = runner or _subprocess_runner
        self.timeout = float(timeout)
        self._overrides = {k: dict(v) for k, v in (overrides or {}).items()}
        self._container_probe = container_probe
        self._process_snapshot_probe = process_snapshot_probe
        self._realtime_inject = dict(_REALTIME_INJECT_CAPABILITY)
        if realtime_inject:
            for k, v in realtime_inject.items():
                if k in _REALTIME_INJECT_CAPABILITY:
                    self._realtime_inject[k] = bool(v)
        if which is not None:
            self._which = which
        else:
            path = self.env.get("PATH", "")

            def _which(name: str) -> str | None:
                return shutil.which(name, path=path)

            self._which = _which
        self._caps_cache: dict[str, HarnessCapabilities] = {}
        self._errors: dict[str, ProtocolError] = {}
        self._details: dict[str, dict[str, Any]] = {}
        self._redactor = Redactor(env=self.env)

    # ------------------------------------------------------------------
    # Probing
    # ------------------------------------------------------------------

    def _binary(self, harness: str) -> str | None:
        return self._which(harness)

    def _fail(self, harness: str, code: ProtocolErrorCode, message: str, **details: Any) -> ProtocolError:
        return ProtocolError(code, message, details={"harness": harness, **details})

    def _probe(self, harness: str) -> HarnessCapabilities:
        if harness in self._caps_cache:
            return self._caps_cache[harness]
        if harness in self._errors:
            raise self._errors[harness]
        try:
            caps, detail = self._probe_uncached(harness)
        except ProtocolError as exc:
            self._errors[harness] = exc
            raise
        self._caps_cache[harness] = caps
        self._details[harness] = detail
        return caps

    def _probe_uncached(self, harness: str) -> tuple[HarnessCapabilities, dict[str, Any]]:
        if harness not in HARNESS_NAMES:
            raise self._fail(
                harness,
                ProtocolErrorCode.HARNESS_UNAVAILABLE,
                f"Unknown harness {harness!r}",
                reason="unknown_harness",
                known=list(HARNESS_NAMES),
            )
        binary = self._binary(harness)
        if not binary:
            raise self._fail(
                harness,
                ProtocolErrorCode.HARNESS_UNAVAILABLE,
                f"Harness executable {harness!r} was not found on PATH",
                reason="executable_not_found",
            )
        version_result = self._runner([binary, "--version"], self.env, self.timeout)
        version_text = (version_result.stdout or "").splitlines()
        version_line = next((ln.strip() for ln in version_text if ln.strip()), "")
        if version_result.timed_out:
            raise self._fail(
                harness,
                ProtocolErrorCode.HARNESS_UNAVAILABLE,
                f"Harness {harness!r} --version timed out",
                reason="version_probe_timeout",
            )
        if version_result.returncode != 0 or not version_line:
            raise self._fail(
                harness,
                ProtocolErrorCode.HARNESS_UNAVAILABLE,
                f"Harness {harness!r} is not runnable: --version failed (exit {version_result.returncode})",
                reason="version_probe_failed",
                exit_code=version_result.returncode,
            )
        cli_version = self._redactor.redact_text(version_line)[:160]
        authenticated, auth_source = _auth_status(harness, self.env)
        if not authenticated:
            raise self._fail(
                harness,
                ProtocolErrorCode.HARNESS_UNAUTHENTICATED,
                f"Harness {harness!r} has no usable authentication configuration",
                reason="authentication_missing",
                auth_status="unauthenticated",
            )
        raw_endpoint = ""
        endpoint_env_key = None
        for key in _endpoint_env_keys(harness):
            value = self.env.get(key)
            if isinstance(value, str) and value.strip():
                raw_endpoint = value
                endpoint_env_key = key
                break
        endpoint = sanitize_endpoint(raw_endpoint)
        if not endpoint:
            raise self._fail(
                harness,
                ProtocolErrorCode.HARNESS_UNAVAILABLE,
                f"Harness {harness!r} has no model endpoint configured",
                reason="endpoint_missing",
                endpoint_env_keys=list(_endpoint_env_keys(harness)),
            )
        # MCP support probe: each CLI exposes an 'mcp --help' subcommand.
        mcp_result = self._runner([binary, "mcp", "--help"], self.env, self.timeout)
        mcp_text = ((mcp_result.stdout or "") + "\n" + (mcp_result.stderr or "")).lower()
        mcp_support = mcp_result.returncode == 0 and ("mcp" in mcp_text or "server" in mcp_text)
        if self._container_probe is not None:
            container_support = bool(self._container_probe())
        else:
            container_support = _default_container_probe(self.env, self._runner, self._which)
        if self._process_snapshot_probe is not None:
            supports_process_snapshot = bool(self._process_snapshot_probe())
        else:
            supports_process_snapshot = _default_process_snapshot_probe(self._which)
        caps = HarnessCapabilities(
            harness=harness,  # type: ignore[arg-type]
            cli_version=cli_version,
            auth_status="authenticated",
            endpoint=endpoint,
            mcp_support=bool(mcp_support),
            container_support=bool(container_support),
            supports_realtime_inject=bool(self._realtime_inject.get(harness, False)),
            supports_process_snapshot=bool(supports_process_snapshot),
            observation_scope="full",
        )
        if harness in self._overrides:
            patched = caps.to_canonical_dict()
            patched.update(self._overrides[harness])
            caps = HarnessCapabilities.model_validate(patched)
        detail = {
            "harness": harness,
            "binary": self._redactor.redact_text(binary),
            "binary_found": True,
            "version_command": [harness, "--version"],
            "version_exit_code": version_result.returncode,
            "auth_status": "authenticated",
            "auth_source": auth_source,
            "endpoint_env_key": endpoint_env_key,
            "endpoint_redacted": endpoint,
            "mcp_probe": {
                "command": [harness, "mcp", "--help"],
                "exit_code": mcp_result.returncode,
                "supported": bool(mcp_support),
            },
            "container_support": bool(container_support),
            "supports_realtime_inject": bool(caps.supports_realtime_inject),
            "realtime_inject_note": _REALTIME_INJECT_NOTE.get(harness, "configured by override"),
            "supports_process_snapshot": bool(supports_process_snapshot),
            "observation_scope": caps.observation_scope,
            "preflight_ok": True,
        }
        return caps, detail

    @staticmethod
    def _fallback_caps(harness: str) -> HarnessCapabilities:
        name = harness if harness in HARNESS_NAMES else "claude"
        return HarnessCapabilities(
            harness=name,  # type: ignore[arg-type]
            cli_version=_MISSING,
            auth_status="unauthenticated",
            endpoint=_MISSING,
            mcp_support=False,
            container_support=False,
            supports_realtime_inject=False,
            supports_process_snapshot=False,
            observation_scope="full",
        )

    # ------------------------------------------------------------------
    # ControlController registry interface
    # ------------------------------------------------------------------

    def capabilities(self, harness: str) -> HarnessCapabilities:
        return self._probe(harness)

    def declare(self, harness: str, caps: HarnessCapabilities | Mapping[str, Any]) -> None:
        if harness not in HARNESS_NAMES:
            raise self._fail(
                harness,
                ProtocolErrorCode.HARNESS_UNAVAILABLE,
                f"Unknown harness {harness!r}",
                reason="unknown_harness",
            )
        parsed = caps if isinstance(caps, HarnessCapabilities) else HarnessCapabilities.model_validate(caps)
        self._caps_cache[harness] = parsed
        self._errors.pop(harness, None)
        self._details.setdefault(harness, {"harness": harness, "declared": True})

    def capability_matrix(self) -> dict[str, dict[str, Any]]:
        return {name: self.capabilities(name).to_canonical_dict() for name in sorted(HARNESS_NAMES)}

    def preflight(self, harness: str) -> tuple[HarnessCapabilities, ProtocolError | None]:
        try:
            caps = self.capabilities(harness)
        except ProtocolError as exc:
            return self._fallback_caps(harness), exc
        failure = caps.preflight_failure()
        if failure is None:
            return caps, None
        suffix, message = failure
        if suffix == "unauthenticated":
            return caps, ProtocolError(
                ProtocolErrorCode.HARNESS_UNAUTHENTICATED,
                message,
                details={"harness": harness, "auth_status": caps.auth_status},
            )
        return caps, ProtocolError(
            ProtocolErrorCode.HARNESS_UNAVAILABLE,
            message,
            details={"harness": harness, "failure": suffix},
        )

    def preflight_all(self) -> dict[str, Any]:
        """Machine-readable preflight matrix for all three harnesses (redacted)."""

        results: dict[str, Any] = {}
        matrix: dict[str, dict[str, Any]] = {}
        errors: dict[str, dict[str, Any]] = {}
        for harness in HARNESS_NAMES:
            caps, error = self.preflight(harness)
            if error is None:
                matrix[harness] = caps.to_canonical_dict()
                results[harness] = {
                    "ok": True,
                    "capabilities": caps.to_canonical_dict(),
                    "preflight_report": caps.preflight_report(),
                    "probe_details": self._details.get(harness, {}),
                }
            else:
                errors[harness] = error.to_dict()
                results[harness] = {
                    "ok": False,
                    "capabilities": caps.to_canonical_dict(),
                    "error": error.to_dict(),
                    "probe_details": self._details.get(harness, {}),
                }
        return {
            "schema_version": "recheck.harness.capability_matrix.v1",
            "all_ok": len(errors) == 0,
            "matrix": matrix,
            "errors": errors,
            "harnesses": results,
        }

    def probe_details(self) -> dict[str, dict[str, Any]]:
        return {k: dict(v) for k, v in sorted(self._details.items())}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Recheck real harness capability preflight")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)
    registry = RealHarnessRegistry()
    report = registry.preflight_all()
    if args.as_json:
        print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
    else:
        for name, item in report["harnesses"].items():
            if item["ok"]:
                caps = item["capabilities"]
                print(
                    f"{name}: OK version={caps['cli_version']!r} auth={caps['auth_status']} "
                    f"endpoint={caps['endpoint']} mcp={caps['mcp_support']} "
                    f"container={caps['container_support']} realtime={caps['supports_realtime_inject']} "
                    f"process_snapshot={caps['supports_process_snapshot']} scope={caps['observation_scope']}"
                )
            else:
                print(f"{name}: BLOCKED {item['error']['error_code']}")
    return 0 if report["all_ok"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
