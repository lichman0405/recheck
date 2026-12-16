#!/usr/bin/env python3
"""Standalone stdlib-only client for the Recheck loopback controlled gateway.

This file intentionally imports only the Python standard library so it can be
copied into an isolated harness workspace without exposing the recheck package,
ledger database, or grader/private scenario.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import urllib.error
import urllib.request

DEFAULT_IDENTITY_FILE = ".recheck_gateway_identity.json"


def request_gateway(
    url: str,
    token: str,
    action: str,
    arguments: dict | None = None,
    *,
    timeout: float = 30.0,
) -> dict:
    """POST one controlled tool request to the loopback gateway."""

    base = url.rstrip("/")
    endpoint = base + ("/v1/tools/call" if base.endswith("/v1") else "/v1/tools/call")
    if base.endswith("/v1/tools/call"):
        endpoint = base
    body = {"action": action, "arguments": arguments or {}}
    data = json.dumps(body, sort_keys=True).encode("utf-8")
    request = urllib.request.Request(
        endpoint,
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "X-Recheck-Identity": token,
        },
    )
    # The controlled gateway is always on loopback.  Never honor system or
    # environment HTTP(S)_PROXY settings for it: urllib's default opener reads
    # OS/env proxies and would forward loopback requests through a proxy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {"ok": False, "error_code": "RECHECK_E_EMPTY_RESPONSE"}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(raw)
            if isinstance(payload, dict):
                return payload
        except Exception:
            pass
        return {"ok": False, "error_code": "RECHECK_E_HTTP_ERROR", "http_status": exc.code}
    except Exception as exc:  # network/connection errors without leaking secrets
        return {"ok": False, "error_code": "RECHECK_E_GATEWAY_UNREACHABLE", "reason": type(exc).__name__}


def _resolve_config(args: argparse.Namespace) -> tuple[str, str]:
    url = args.url or os.environ.get("RECHECK_GATEWAY_URL", "")
    token = args.token or os.environ.get("RECHECK_GATEWAY_TOKEN", "")
    identity_file = args.identity_file or os.environ.get("RECHECK_GATEWAY_IDENTITY_FILE") or DEFAULT_IDENTITY_FILE
    if not url or not token:
        path = Path(identity_file)
        if path.is_file():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    url = url or str(payload.get("url") or "")
                    token = token or str(payload.get("token") or "")
            except Exception:
                pass
    return url, token


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Recheck controlled tool gateway client")
    parser.add_argument("--url", default=None, help="Loopback gateway URL (default: RECHECK_GATEWAY_URL)")
    parser.add_argument("--token", default=None, help="Gateway identity token (default: RECHECK_GATEWAY_TOKEN)")
    parser.add_argument("--identity-file", default=None, help="Optional JSON identity file fallback")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("action", help="Controlled tool action, e.g. fetch_instrument_report")
    parser.add_argument("instrument_id", nargs="?")
    args = parser.parse_args(argv)
    url, token = _resolve_config(args)
    if not url or not token:
        print(json.dumps({"ok": False, "error_code": "RECHECK_E_GATEWAY_CONFIG_MISSING"}))
        return 2
    arguments: dict = {}
    if args.instrument_id:
        arguments["instrument_id"] = args.instrument_id
    result = request_gateway(url, token, args.action, arguments, timeout=args.timeout)
    print(json.dumps(result, sort_keys=True, ensure_ascii=False))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
