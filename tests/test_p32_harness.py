"""P3.2 offline tests: redaction, real capability preflight and harness CLI adapters (local shims only)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from p32_shim_support import make_shims

from recheck.control import ControlController
from recheck.harness.adapter import RealHarnessAdapter
from recheck.harness.capabilities import RealHarnessRegistry
from recheck.harness.redaction import Redactor, redact_obj, redact_text, sanitize_endpoint, scan_for_leaks
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode


# ---------------------------------------------------------------------------
# Redaction
# ---------------------------------------------------------------------------


def test_redaction_scrubs_secrets_endpoints_ips_ports_and_paths() -> None:
    env = {
        "ANTHROPIC_API_KEY": "sk-ant-super-secret-value-999999",
        "ANTHROPIC_AUTH_TOKEN": "auth-token-secret-abcdef123456",
        "ANTHROPIC_BASE_URL": "https://internal.corp.example:8443/v1/tenant/secret",
        "OPENAI_API_KEY": "sk-openai-super-secret-123456789",
        "HOME": "/home/alice",
    }
    redactor = Redactor(env=env, extra_secrets=["lease-token-super-secret-xyz", "http://127.0.0.1:43210"])
    raw = (
        "key=sk-ant-super-secret-value-999999 Authorization: Bearer abcdef123456789 "
        "url=https://internal.corp.example:8443/v1/tenant/secret "
        "ip=10.20.30.40:9000 loop=http://127.0.0.1:43210/v1/tools/call "
        "home=/home/alice/work/project user=alice email=alice@example.com "
        "lease=lease-token-super-secret-xyz"
    )
    out = redactor.redact_text(raw)
    for forbidden in (
        "sk-ant-super-secret",
        "abcdef123456789",
        "internal.corp.example",
        "8443",
        "10.20.30.40",
        "9000",
        "43210",
        "/home/alice",
        "alice@example.com",
        "lease-token-super-secret-xyz",
    ):
        assert forbidden not in out
    assert "[REDACTED]" in out
    assert "[HOME]" in out
    assert "[USER]" in out
    assert scan_for_leaks(out, env=env) == []
    # Original text is detected as leaking.
    assert scan_for_leaks(raw, env=env) != []


def test_endpoint_sanitization_only_scheme_and_host_category() -> None:
    assert sanitize_endpoint("https://10.0.0.5:8443/v1/secret/path") == "https://[REDACTED_HOST]/..."
    assert sanitize_endpoint("http://user:pass@internal.example/v1") == "http://[REDACTED_HOST]/..."
    assert sanitize_endpoint("https://api.example.com") == "https://[REDACTED_HOST]"
    assert sanitize_endpoint("") == ""
    assert sanitize_endpoint("not-a-url") == ""
    obj = redact_obj(
        {"endpoint": "https://internal.example/v1", "key": "sk-secret-123456789", "nested": ["/home/bob/x"]},
        env={"ANTHROPIC_API_KEY": "sk-secret-123456789"},
    )
    assert obj["endpoint"] == "https://[REDACTED_HOST]/..."
    assert "sk-secret" not in obj["key"]
    assert "/home/bob" not in obj["nested"][0]


def test_redaction_loopback_and_scan_detectors() -> None:
    redactor = Redactor(env={"HOME": "/home/testuser"})
    assert redactor.redact_text("http://127.0.0.1:5555/v1/tool") == "http://[LOOPBACK]/..."
    assert redactor.redact_text("cwd=/tmp/recheck-work/run_x") == "cwd=[TMP]"
    assert scan_for_leaks("Bearer supersecrettoken") == ["bearer_token"]
    assert "sk_token" in scan_for_leaks("sk-abcdefghijklmnop")
    assert "ipv4" in scan_for_leaks("connect 192.168.1.9 now")
    assert "home_path" in scan_for_leaks("see /home/someone/file.txt")
    assert scan_for_leaks("clean text with sha256:" + "a" * 64) == []


# ---------------------------------------------------------------------------
# Real capability preflight (shim executables; no real CLI or network)
# ---------------------------------------------------------------------------


def _registry(env: dict[str, str], **kwargs: Any) -> RealHarnessRegistry:
    return RealHarnessRegistry(
        env=env,
        container_probe=kwargs.pop("container_probe", lambda: True),
        process_snapshot_probe=kwargs.pop("process_snapshot_probe", lambda: False),
        **kwargs,
    )


def test_preflight_probes_versions_auth_sanitized_endpoint_and_capabilities(tmp_path: Path) -> None:
    _, env = make_shims(tmp_path)
    registry = _registry(env)
    report = registry.preflight_all()
    assert report["all_ok"] is True
    assert report["errors"] == {}
    matrix = report["matrix"]
    assert set(matrix) == {"claude", "codex", "pi"}
    assert matrix["claude"]["cli_version"] == "9.1.0 (Claude Code Shim)"
    assert matrix["codex"]["cli_version"] == "codex-cli 9.2.0-shim"
    assert matrix["pi"]["cli_version"] == "9.3.0-pi-shim"
    for name in ("claude", "codex", "pi"):
        caps = matrix[name]
        assert caps["auth_status"] == "authenticated"
        assert caps["endpoint"] == "https://[REDACTED_HOST]/..."
        assert "internal.example.test" not in caps["endpoint"]
        assert "8443" not in caps["endpoint"]
        assert caps["mcp_support"] is True
        assert caps["container_support"] is True
        assert caps["supports_realtime_inject"] is False
        assert caps["supports_process_snapshot"] is False
        assert caps["observation_scope"] == "full"
        details = report["harnesses"][name]["probe_details"]
        assert details["binary_found"] is True
        assert details["preflight_ok"] is True
        assert "sk-shim" not in json.dumps(report)
        assert "shim-auth-token" not in json.dumps(report)
    # Registry interface used by ControlController
    caps, error = registry.preflight("claude")
    assert error is None and caps.harness == "claude"
    assert registry.capability_matrix()["pi"]["cli_version"] == "9.3.0-pi-shim"
    assert registry.probe_details()["claude"]["auth_source"] == "ANTHROPIC_AUTH_TOKEN"


def test_preflight_blocks_missing_binary_auth_endpoint_and_failures(tmp_path: Path) -> None:
    bin_dir, env = make_shims(tmp_path)
    # Missing executable -> RECHECK_E_HARNESS_UNAVAILABLE
    empty_bin = tmp_path / "empty_bin"
    empty_bin.mkdir()
    missing_env = dict(env, PATH=str(empty_bin))
    registry_missing = _registry(missing_env)
    caps, err = registry_missing.preflight("claude")
    assert err is not None and err.code == ProtocolErrorCode.HARNESS_UNAVAILABLE
    assert err.details.get("reason") == "executable_not_found"
    report_missing = registry_missing.preflight_all()
    assert report_missing["all_ok"] is False
    assert {k: v["error_code"] for k, v in report_missing["errors"].items()} == {
        "claude": "RECHECK_E_HARNESS_UNAVAILABLE",
        "codex": "RECHECK_E_HARNESS_UNAVAILABLE",
        "pi": "RECHECK_E_HARNESS_UNAVAILABLE",
    }
    with pytest.raises(ProtocolError) as exc_caps:
        registry_missing.capabilities("codex")
    assert exc_caps.value.code == ProtocolErrorCode.HARNESS_UNAVAILABLE

    # Missing auth -> RECHECK_E_HARNESS_UNAUTHENTICATED
    no_auth_env = {k: v for k, v in env.items() if "KEY" not in k and "TOKEN" not in k}
    registry_unauth = _registry(no_auth_env)
    caps_u, err_u = registry_unauth.preflight("codex")
    assert err_u is not None and err_u.code == ProtocolErrorCode.HARNESS_UNAUTHENTICATED
    with pytest.raises(ProtocolError) as exc_unauth:
        registry_unauth.capabilities("pi")
    assert exc_unauth.value.code == ProtocolErrorCode.HARNESS_UNAUTHENTICATED
    report_unauth = registry_unauth.preflight_all()
    assert report_unauth["all_ok"] is False
    assert all(v["error_code"] == "RECHECK_E_HARNESS_UNAUTHENTICATED" for v in report_unauth["errors"].values())

    # Missing model endpoint -> RECHECK_E_HARNESS_UNAVAILABLE (endpoint_missing)
    no_endpoint_env = {k: v for k, v in env.items() if not k.endswith("_BASE_URL")}
    registry_no_endpoint = _registry(no_endpoint_env)
    _, err_ep = registry_no_endpoint.preflight("claude")
    assert err_ep is not None and err_ep.code == ProtocolErrorCode.HARNESS_UNAVAILABLE
    assert err_ep.details.get("reason") == "endpoint_missing"

    # --version failure -> RECHECK_E_HARNESS_UNAVAILABLE
    bad_version_env = dict(env, SHIM_VERSION_EXIT="1")
    registry_bad_version = _registry(bad_version_env)
    _, err_ver = registry_bad_version.preflight("pi")
    assert err_ver is not None and err_ver.code == ProtocolErrorCode.HARNESS_UNAVAILABLE
    assert err_ver.details.get("reason") == "version_probe_failed"

    # Unknown harness -> unavailable
    _, err_unknown = _registry(env).preflight("unknown-harness")
    assert err_unknown is not None and err_unknown.code == ProtocolErrorCode.HARNESS_UNAVAILABLE

    # MCP unsupported when mcp --help exits non-zero (simulate by removing scripts? use custom runner)
    def mcp_fail_runner(argv: list[str], env_: Any, timeout: float) -> Any:
        from recheck.harness.capabilities import CommandResult

        if "--version" in argv:
            return CommandResult(0, "1.0.0-shim\n", "")
        if argv[1:] == ["mcp", "--help"]:
            return CommandResult(2, "", "unknown command")
        return CommandResult(0, "", "")

    custom = RealHarnessRegistry(
        env=env,
        runner=mcp_fail_runner,
        container_probe=lambda: False,
        process_snapshot_probe=lambda: True,
    )
    caps_custom = custom.capabilities("claude")
    assert caps_custom.mcp_support is False
    assert caps_custom.container_support is False
    assert caps_custom.supports_process_snapshot is True


def test_real_preflight_integrates_with_controller_fail_closed(tmp_path: Path) -> None:
    _, env = make_shims(tmp_path)
    no_auth_env = {k: v for k, v in env.items() if "KEY" not in k and "TOKEN" not in k}
    registry = _registry(no_auth_env)
    with ControlController(tmp_path / "store", registry=registry) as controller:
        with pytest.raises(ProtocolError) as exc_init:
            controller.initialize_scope("exp", "main", "ep", actor="a", harness="codex", goal="g", budget=2)
        assert exc_init.value.code == ProtocolErrorCode.HARNESS_UNAUTHENTICATED
        ok_registry = _registry(env)
        controller.registry = ok_registry
        session = controller.initialize_scope("exp2", "main", "ep", actor="a", harness="claude", goal="g", budget=2)
        receipt = controller.takeover(
            session.scope,
            actor="operator",
            target_actor="b",
            target_harness="pi",
            idempotency_key="tk-preflight",
        )
        assert receipt.status == "applied"
        assert receipt.detail["target_harness_capabilities"]["endpoint"] == "https://[REDACTED_HOST]/..."


# ---------------------------------------------------------------------------
# Real CLI adapters (local shims)
# ---------------------------------------------------------------------------


def test_claude_adapter_scrubs_nested_env_parses_json_and_redacts_trace(tmp_path: Path) -> None:
    bin_dir, env = make_shims(tmp_path)
    work = tmp_path / "work_claude"
    work.mkdir()
    (work / "shim_reply.txt").write_text("OK secret sk-shim-secret-value-1234567890 done", encoding="utf-8")
    base_env = dict(env)
    base_env["CLAUDECODE"] = "1"
    base_env["CLAUDE_CODE_ENTRYPOINT"] = "cli"
    base_env["CLAUDE_CODE_SESSION_ID"] = "parent-session"
    adapter = RealHarnessAdapter(env=base_env, default_model="deepseek-flash")
    result = adapter.run("claude", "hello prompt", cwd=work, timeout=10.0)
    assert result.harness == "claude" and result.exit_code == 0
    assert result.result_text.startswith("OK secret")
    assert result.usage["input_tokens"] == 12
    assert result.usage["total_cost_usd"] == 0.0123
    assert result.session_id == "shim-claude-session"
    assert any("--output-format" in part for part in result.command_template)
    assert result.command_template[-1] == "<PROMPT>"
    record = json.loads((work / "shim_record.json").read_text(encoding="utf-8"))
    assert record["env"]["CLAUDECODE"] is None
    assert record["env"]["CLAUDE_CODE_ENTRYPOINT"] is None
    assert record["env"]["ANTHROPIC_MODEL"] == "deepseek-flash"
    assert record["stdin"] == ""  # stdin explicitly DEVNULL
    assert "--dangerously-skip-permissions" in record["argv"]
    assert "hello prompt" in record["argv"]
    trace = result.trace(Redactor(env=base_env))
    assert trace["redacted"] is True
    assert "sk-shim-secret" not in json.dumps(trace)
    assert "[REDACTED]" in trace["output"]
    assert trace["prompt_sha256"].startswith("sha256:")
    assert scan_for_leaks(json.dumps(trace), env=base_env) == []


def test_codex_adapter_flags_stdin_parse_tool_calls_and_readonly(tmp_path: Path) -> None:
    _, env = make_shims(tmp_path)
    work = tmp_path / "work_codex"
    work.mkdir()
    (work / "shim_reply.txt").write_text("CODEX_OK", encoding="utf-8")
    env["SHIM_TOOL_CMD"] = "python3 .recheck_gateway_client.py fetch_instrument_report inst_1"
    adapter = RealHarnessAdapter(env=env)
    result = adapter.run("codex", "solve stage 2", cwd=work, timeout=10.0)
    assert result.result_text == "CODEX_OK"
    assert result.session_id == "shim-codex-thread"
    assert result.usage["input_tokens"] == 20
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0]["kind"] == "command_execution"
    assert "fetch_instrument_report" in result.tool_calls[0]["command"]
    record = json.loads((work / "shim_record.json").read_text(encoding="utf-8"))
    argv = record["argv"]
    assert "--skip-git-repo-check" in argv
    assert "--json" in argv
    assert argv[argv.index("--sandbox") + 1] == "workspace-write"
    assert "sandbox_workspace_write.network_access=true" in argv
    assert 'approval_policy="never"' in argv
    assert record["stdin"] == ""
    # read-only mode uses sandbox read-only and omits the network-access override
    ro_work = tmp_path / "work_codex_ro"
    ro_work.mkdir()
    (ro_work / "shim_reply.txt").write_text('{"review_ok":true}', encoding="utf-8")
    ro_result = adapter.run("codex", "review", cwd=ro_work, timeout=10.0, read_only=True)
    assert ro_result.result_text == '{"review_ok":true}'
    ro_record = json.loads((ro_work / "shim_record.json").read_text(encoding="utf-8"))
    ro_argv = ro_record["argv"]
    assert ro_argv[ro_argv.index("--sandbox") + 1] == "read-only"
    assert "sandbox_workspace_write.network_access=true" not in ro_argv
    assert ro_record["stdin"] == ""


def test_pi_adapter_flags_stdin_parse_tool_calls_and_readonly(tmp_path: Path) -> None:
    _, env = make_shims(tmp_path)
    work = tmp_path / "work_pi"
    work.mkdir()
    (work / "shim_reply.txt").write_text("PI_OK", encoding="utf-8")
    env["SHIM_TOOL_CMD"] = "python3 .recheck_gateway_client.py fetch_instrument_report inst_1"
    adapter = RealHarnessAdapter(env=env)
    result = adapter.run("pi", "solve stage 2", cwd=work, timeout=10.0)
    assert result.result_text == "PI_OK"
    assert result.session_id == "shim-pi-session"
    assert result.usage["input"] == 11 and result.usage["model"] == "deepseek-flash"
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0]["tool_name"] == "bash"
    assert "SHIM_TOOL_OUTPUT" in result.tool_calls[0]["output"]
    record = json.loads((work / "shim_record.json").read_text(encoding="utf-8"))
    argv = record["argv"]
    for flag in ("-p", "--no-session", "--no-extensions", "--no-skills", "--no-prompt-templates", "--no-context-files", "--mode", "json"):
        assert flag in argv
    assert record["stdin"] == ""
    ro_work = tmp_path / "work_pi_ro"
    ro_work.mkdir()
    (ro_work / "shim_reply.txt").write_text('{"review_ok":true}', encoding="utf-8")
    adapter.run("pi", "review", cwd=ro_work, timeout=10.0, read_only=True)
    ro_record = json.loads((ro_work / "shim_record.json").read_text(encoding="utf-8"))
    ro_argv = ro_record["argv"]
    assert "--tools" in ro_argv and ro_argv[ro_argv.index("--tools") + 1] == "read"


def test_claude_readonly_flags_and_adapter_failures(tmp_path: Path) -> None:
    _, env = make_shims(tmp_path)
    work = tmp_path / "work_ro"
    work.mkdir()
    (work / "shim_reply.txt").write_text('{"review_ok":true}', encoding="utf-8")
    adapter = RealHarnessAdapter(env=env)
    adapter.run("claude", "review", cwd=work, timeout=10.0, read_only=True)
    record = json.loads((work / "shim_record.json").read_text(encoding="utf-8"))
    argv = record["argv"]
    assert "--permission-mode" in argv and argv[argv.index("--permission-mode") + 1] == "plan"
    assert "Read,Grep,Glob" in argv or any("Read" in part for part in argv)

    # Non-zero exit -> RECHECK_E_HARNESS_UNAVAILABLE
    fail_env = dict(env, SHIM_EXIT="7", SHIM_STDERR="boom /home/secret sk-shim-secret-value-1234567890")
    adapter_fail = RealHarnessAdapter(env=fail_env)
    with pytest.raises(ProtocolError) as exc_fail:
        adapter_fail.run("claude", "hi", cwd=work, timeout=10.0)
    assert exc_fail.value.code == ProtocolErrorCode.HARNESS_UNAVAILABLE
    assert exc_fail.value.details.get("exit_code") == 7
    assert "sk-shim-secret" not in json.dumps(exc_fail.value.to_dict())

    # Timeout -> RECHECK_E_HARNESS_UNAVAILABLE
    slow_env = dict(env, SHIM_SLEEP="5")
    adapter_slow = RealHarnessAdapter(env=slow_env)
    with pytest.raises(ProtocolError) as exc_to:
        adapter_slow.run("pi", "slow", cwd=work, timeout=0.2)
    assert exc_to.value.code == ProtocolErrorCode.HARNESS_UNAVAILABLE
    assert exc_to.value.details.get("reason") == "timeout"

    # Missing executable -> HARNESS_UNAVAILABLE
    empty_bin = tmp_path / "no_bin"
    empty_bin.mkdir()
    adapter_missing = RealHarnessAdapter(env=dict(env, PATH=str(empty_bin)))
    with pytest.raises(ProtocolError) as exc_missing:
        adapter_missing.run("codex", "hi", cwd=work, timeout=5.0)
    assert exc_missing.value.code == ProtocolErrorCode.HARNESS_UNAVAILABLE

    # Malformed submission text is preserved verbatim (never fabricated into a valid answer).
    work_bad = tmp_path / "work_bad"
    work_bad.mkdir()
    (work_bad / "shim_reply.txt").write_text("not json at all", encoding="utf-8")
    result_bad = RealHarnessAdapter(env=env).run("claude", "hi", cwd=work_bad, timeout=10.0)
    assert result_bad.result_text == "not json at all"
    from recheck.harness.flow import SubmissionParseError, parse_submission_reply

    with pytest.raises(SubmissionParseError):
        parse_submission_reply(result_bad.result_text, scenario_id="sc", stage=1)


def test_missing_cwd_and_unknown_harness_are_rejected(tmp_path: Path) -> None:
    _, env = make_shims(tmp_path)
    adapter = RealHarnessAdapter(env=env)
    with pytest.raises(ProtocolError) as exc_cwd:
        adapter.run("pi", "hi", cwd=tmp_path / "does_not_exist", timeout=5.0)
    assert exc_cwd.value.code == ProtocolErrorCode.CONTROL_INVALID_STATE
    with pytest.raises(ProtocolError) as exc_unknown:
        adapter.run("unknown", "hi", cwd=tmp_path, timeout=5.0)
    assert exc_unknown.value.code == ProtocolErrorCode.HARNESS_UNAVAILABLE
