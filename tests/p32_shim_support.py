"""Offline local executable shims for P3.2 real-harness adapter/preflight tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import sys

_SHIM_TEMPLATE = '''#!{python}
import json
import os
import sys
import time

HARNESS = {harness!r}


def _record():
    try:
        data = {{
            "argv": sys.argv[1:],
            "cwd": os.getcwd(),
            "stdin": sys.stdin.read(),
            "env": {{
                "CLAUDECODE": os.environ.get("CLAUDECODE"),
                "CLAUDE_CODE_ENTRYPOINT": os.environ.get("CLAUDE_CODE_ENTRYPOINT"),
                "ANTHROPIC_MODEL": os.environ.get("ANTHROPIC_MODEL"),
                "OPENAI_API_KEY_PRESENT": bool(os.environ.get("OPENAI_API_KEY")),
                "RECHECK_GATEWAY_URL": os.environ.get("RECHECK_GATEWAY_URL"),
            }},
        }}
        record_path = os.environ.get("SHIM_RECORD_PATH") or os.path.join(os.getcwd(), "shim_record.json")
        with open(record_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, sort_keys=True)
    except Exception:
        pass


def _reply_text():
    path = os.path.join(os.getcwd(), "shim_reply.txt")
    if os.path.isfile(path):
        return open(path, "r", encoding="utf-8").read()
    return os.environ.get("SHIM_REPLY", "DEFAULT_SHIM_REPLY")


args = sys.argv[1:]
if "--version" in args:
    if os.environ.get("SHIM_VERSION_EXIT"):
        sys.exit(int(os.environ["SHIM_VERSION_EXIT"]))
    print(os.environ.get("SHIM_VERSION", {fallback_version!r}))
    sys.exit(0)
if len(args) >= 2 and args[0] == "mcp" and args[1] == "--help":
    print("Usage: " + HARNESS + " mcp --help\\nManage MCP servers and tools")
    sys.exit(0)

_record()
sleep_seconds = float(os.environ.get("SHIM_SLEEP", "0"))
if sleep_seconds > 0:
    time.sleep(sleep_seconds)
if os.environ.get("SHIM_EXIT"):
    stderr = os.environ.get("SHIM_STDERR", "")
    if stderr:
        sys.stderr.write(stderr)
    sys.exit(int(os.environ["SHIM_EXIT"]))

reply = _reply_text()
tool_cmd = os.environ.get("SHIM_TOOL_CMD")
if HARNESS == "claude":
    print(json.dumps({{
        "result": reply,
        "usage": {{"input_tokens": 12, "output_tokens": 7}},
        "total_cost_usd": 0.0123,
        "duration_ms": 5,
        "num_turns": 2,
        "session_id": "shim-claude-session",
        "is_error": False,
        "permission_denials": [],
    }}))
elif HARNESS == "codex":
    print(json.dumps({{"type": "thread.started", "thread_id": "shim-codex-thread"}}))
    if tool_cmd:
        print(json.dumps({{"type": "item.started", "item": {{"type": "command_execution", "command": tool_cmd, "status": "in_progress"}}}}))
        print(json.dumps({{"type": "item.completed", "item": {{"type": "command_execution", "command": tool_cmd, "aggregated_output": "SHIM_TOOL_OUTPUT\\n", "exit_code": 0, "status": "completed"}}}}))
    print(json.dumps({{"type": "item.completed", "item": {{"type": "agent_message", "text": reply, "phase": "final_answer"}}}}))
    print(json.dumps({{"type": "turn.completed", "usage": {{"input_tokens": 20, "output_tokens": 9}}}}))
else:
    print(json.dumps({{"type": "session", "version": 3, "id": "shim-pi-session"}}))
    if tool_cmd:
        print(json.dumps({{"type": "tool_execution_start", "toolCallId": "tc1", "toolName": "bash", "args": {{"command": tool_cmd}}}}))
        print(json.dumps({{"type": "tool_execution_end", "toolCallId": "tc1", "toolName": "bash", "result": {{"content": [{{"type": "text", "text": "SHIM_TOOL_OUTPUT\\n"}}]}}, "isError": False, "durationMs": 3}}))
    print(json.dumps({{"type": "message_end", "message": {{"role": "assistant", "content": [{{"type": "text", "text": reply}}], "provider": "deepseek", "model": "deepseek-flash", "usage": {{"input": 11, "output": 4, "totalTokens": 15}}}}}}))
    print(json.dumps({{"type": "turn_end", "message": {{"role": "assistant"}}}}))
    print(json.dumps({{"type": "agent_settled", "aborted": False}}))
'''

FALLBACK_VERSIONS = {
    "claude": "9.1.0 (Claude Code Shim)",
    "codex": "codex-cli 9.2.0-shim",
    "pi": "9.3.0-pi-shim",
}


def make_shims(tmp_path: Path, *, python: str | None = None) -> tuple[Path, dict[str, str]]:
    """Create executable claude/codex/pi shims under tmp_path/shim_bin and a fake env."""

    interpreter = python or sys.executable
    bin_dir = tmp_path / "shim_bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    for harness in ("claude", "codex", "pi"):
        script = bin_dir / harness
        content = _SHIM_TEMPLATE.format(
            python=interpreter,
            harness=harness,
            fallback_version=FALLBACK_VERSIONS[harness],
        )
        script.write_text(content, encoding="utf-8")
        script.chmod(0o755)
    env = {
        "PATH": str(bin_dir),
        "ANTHROPIC_API_KEY": "sk-shim-secret-value-1234567890",
        "ANTHROPIC_AUTH_TOKEN": "shim-auth-token-abcdef123456",
        "ANTHROPIC_BASE_URL": "https://internal.example.test:8443/v1/tenant-secret",
        "ANTHROPIC_MODEL": "deepseek-flash",
        "OPENAI_API_KEY": "sk-shim-openai-secret-0987654321",
        "OPENAI_BASE_URL": "https://openai.internal.example.test:9443/v1/private",
        "CODEX_HOME": str(tmp_path / "codex_home_unused"),
        "PI_CODING_AGENT_DIR": str(tmp_path / "pi_home_unused"),
        "HOME": str(tmp_path / "home"),
    }
    return bin_dir, env
