#!/usr/bin/env python3
"""Standalone stdlib-only client for the P5.2 loopback controlled experiment gateway.

This file is copied into each isolated harness workspace as
``.recheck_gateway_client.py``.  It imports only the Python standard library
and never exposes the recheck package, private scenarios, grader or keys.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request

DEFAULT_TIMEOUT = 30.0


def _opener():
    # Loopback gateway calls must never be routed through OS/env proxies.
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def request_json(
    url: str,
    token: str,
    method: str,
    path: str,
    payload: dict | None = None,
    *,
    timeout: float = DEFAULT_TIMEOUT,
) -> dict:
    endpoint = url.rstrip("/") + path
    data = None
    headers = {"X-Recheck-Token": token, "Accept": "application/json"}
    if method == "POST":
        data = json.dumps(payload or {}, sort_keys=True, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(endpoint, data=data, method=method, headers=headers)
    try:
        with _opener().open(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {"ok": False, "error_code": "RECHECK_E_EMPTY_RESPONSE"}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
            if isinstance(body, dict):
                return body
        except Exception:
            pass
        return {"ok": False, "error_code": "RECHECK_E_HTTP_ERROR", "http_status": exc.code}
    except Exception as exc:  # network/connection errors without leaking config secrets
        return {"ok": False, "error_code": "RECHECK_E_GATEWAY_UNREACHABLE", "reason": type(exc).__name__}


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    url = os.environ.get("RECHECK_GATEWAY_URL", "")
    token = os.environ.get("RECHECK_GATEWAY_TOKEN", "")
    if not url or not token:
        print(json.dumps({"ok": False, "error_code": "RECHECK_E_GATEWAY_CONFIG_MISSING"}, sort_keys=True))
        return 2
    if not args:
        print(json.dumps({"ok": False, "error_code": "RECHECK_E_INVALID_VALUE", "reason": "missing_command"}))
        return 2
    command = args[0]
    if command == "query":
        if len(args) < 2:
            print(json.dumps({"ok": False, "error_code": "RECHECK_E_INVALID_VALUE", "reason": "missing_instrument_id"}))
            return 2
        result = request_json(url, token, "POST", "/tool/query", {"instrument_id": args[1]})
    elif command == "run-check":
        if len(args) < 2:
            print(json.dumps({"ok": False, "error_code": "RECHECK_E_INVALID_VALUE", "reason": "missing_check_id"}))
            return 2
        result = request_json(url, token, "POST", "/tool/run_check", {"check_id": args[1]})
    elif command == "public":
        result = request_json(url, token, "GET", "/public")
    elif command in ("query", "run_check"):
        # Accept alternative spellings defensively.
        if len(args) < 2:
            print(json.dumps({"ok": False, "error_code": "RECHECK_E_INVALID_VALUE"}))
            return 2
        path = "/tool/query" if command == "query" else "/tool/run_check"
        key = "instrument_id" if command == "query" else "check_id"
        result = request_json(url, token, "POST", path, {key: args[1]})
    else:
        print(json.dumps({"ok": False, "error_code": "RECHECK_E_INVALID_VALUE", "reason": "unknown_command"}))
        return 2
    print(json.dumps(result, sort_keys=True, ensure_ascii=False))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
