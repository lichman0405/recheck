"""Lightweight stdio MCP adapter forwarding tools to the controlled loopback gateway."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

try:  # works both as module and as standalone copied script alongside gateway_client.py
    from .gateway_client import request_gateway
except Exception:  # pragma: no cover - standalone mode
    from gateway_client import request_gateway  # type: ignore


TOOL_DEFINITIONS = [
    {
        "name": "fetch_instrument_report",
        "description": "Fetch an instrument report through the Recheck control-enforced gateway.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "instrument_id": {"type": "string"},
            },
            "required": ["instrument_id"],
            "additionalProperties": False,
        },
    }
]


class GatewayMcpServer:
    def __init__(self, url: str, token: str, *, timeout: float = 30.0) -> None:
        self.url = url
        self.token = token
        self.timeout = timeout

    def _response(self, request_id: Any, result: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    def _error(self, request_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}

    def handle(self, message: dict[str, Any]) -> dict[str, Any] | None:
        method = message.get("method")
        request_id = message.get("id")
        params = message.get("params") or {}
        if method == "initialize":
            return self._response(
                request_id,
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "recheck-controlled-gateway", "version": "1.0.0"},
                },
            )
        if method == "notifications/initialized" or (isinstance(method, str) and method.startswith("notifications/")):
            return None
        if method == "ping":
            return self._response(request_id, {})
        if method == "tools/list":
            return self._response(request_id, {"tools": TOOL_DEFINITIONS})
        if method == "tools/call":
            if not isinstance(params, dict):
                return self._error(request_id, -32602, "params must be an object")
            name = params.get("name")
            arguments = params.get("arguments") or {}
            if name not in {tool["name"] for tool in TOOL_DEFINITIONS}:
                return self._error(request_id, -32601, f"unknown tool {name!r}")
            if not isinstance(arguments, dict):
                return self._error(request_id, -32602, "arguments must be an object")
            gateway_response = request_gateway(self.url, self.token, str(name), arguments, timeout=self.timeout)
            text = json.dumps(gateway_response, sort_keys=True, ensure_ascii=False)
            return self._response(
                request_id,
                {
                    "content": [{"type": "text", "text": text}],
                    "structuredContent": gateway_response,
                    "isError": not bool(gateway_response.get("ok")),
                },
            )
        return self._error(request_id, -32601, f"method not found: {method!r}")


def serve_stdio(server: GatewayMcpServer, stdin: Any = None, stdout: Any = None) -> int:
    in_stream = sys.stdin if stdin is None else stdin
    out_stream = sys.stdout if stdout is None else stdout
    for line in in_stream:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            response = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
        else:
            if isinstance(message, dict):
                response = server.handle(message)
            else:
                response = {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "invalid request"}}
        if response is not None:
            out_stream.write(json.dumps(response, sort_keys=True, ensure_ascii=False) + "\n")
            out_stream.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Recheck controlled gateway MCP stdio adapter")
    parser.add_argument("--url", default=None)
    parser.add_argument("--token", default=None)
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args(argv)
    url = args.url or os.environ.get("RECHECK_GATEWAY_URL", "")
    token = args.token or os.environ.get("RECHECK_GATEWAY_TOKEN", "")
    if not url or not token:
        sys.stderr.write("RECHECK_E_GATEWAY_CONFIG_MISSING\n")
        return 2
    return serve_stdio(GatewayMcpServer(url, token, timeout=args.timeout))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
