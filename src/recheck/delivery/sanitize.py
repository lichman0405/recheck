"""Sanitization and hashing helpers for P7.1 delivery artifacts.

Everything in this module is pure standard library + ``recheck`` core helpers so
the delivery CLI keeps working in a clean offline environment with no optional
dependencies installed.
"""

from __future__ import annotations

import getpass
import hashlib
import json
from pathlib import Path
import re
import socket
from typing import Any

# Keys whose values are credentials, volatile identifiers or local paths and
# must never appear verbatim in a packaged delivery artifact.
REDACTED_KEYS = frozenset(
    {
        "token",
        "lease_token",
        "secret",
        "hmac_secret",
        "api_key",
        "authorization",
        "password",
    }
)

VOLATILE_ID_KEYS = frozenset(
    {
        "handoff_id",
        "command_id",
        "session_id",
        "workspace_rel",
        "workspace_dir",
        "duplicate_of_command_id",
        "new_branch_session_id",
        "new_branch_workspace_rel",
        "new_branch_workspace_dir",
        "source_checkpoint_id",
        "new_branch_checkpoint_id",
        "checkpoint_id",
        "lineage_path",
    }
)

VOLATILE_TS_KEYS = frozenset(
    {
        "created_at",
        "received_at",
        "applied_at",
        "expires_at",
        "generated_at",
        "timestamp",
    }
)

_OBJECT_REF_RE = re.compile(r"objects/[0-9a-f]{2}/[0-9a-f]{64}")
_HOME_RE = re.compile(r"(?<![\w])(?:/home|/Users)/[^/\s\"']+")
_TMP_RE = re.compile(r"(?<![\w])/(?:private/)?(?:tmp|var/folders)/[^\s\"']+")
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


def _safe_identity_tokens() -> tuple[str, str, str]:
    try:
        user = getpass.getuser()
    except Exception:  # pragma: no cover - defensive for restricted sandboxes
        user = ""
    try:
        home = str(Path.home())
    except Exception:  # pragma: no cover - defensive for restricted sandboxes
        home = ""
    try:
        host = socket.gethostname()
    except Exception:  # pragma: no cover - defensive for restricted sandboxes
        host = ""
    return user, home, host


def sanitize_text(
    value: str,
    *,
    work_dirs: tuple[str, ...] = (),
    redact_identity: bool = True,
) -> str:
    """Redact local paths, usernames, hostnames and object references in text."""

    out = value
    for directory in sorted({d for d in work_dirs if d}, key=len, reverse=True):
        out = out.replace(directory, "[TMP]")
        resolved = str(Path(directory).resolve())
        if resolved:
            out = out.replace(resolved, "[TMP]")
    user, home, host = _safe_identity_tokens() if redact_identity else ("", "", "")
    if home:
        out = out.replace(home, "[HOME]")
        resolved_home = str(Path(home).resolve())
        if resolved_home:
            out = out.replace(resolved_home, "[HOME]")
    out = _HOME_RE.sub("[HOME]", out)
    out = _TMP_RE.sub("[TMP]", out)
    out = _OBJECT_REF_RE.sub("objects/[REDACTED_OBJECT_REF]", out)
    # Also normalize content-addressed digests of timestamped snapshot manifests.
    if redact_identity:
        if user and len(user) >= 4 and user.lower() not in {"root", "user", "runner", "admin", "ubuntu"}:
            out = out.replace(user, "[USER]")
        if host and len(host) >= 4 and host.lower() not in {"localhost", "work-server"}:
            out = out.replace(host, "[HOST]")
    return out


def sanitize_obj(value: Any, *, work_dirs: tuple[str, ...] = ()) -> Any:
    """Recursively sanitize a JSON-compatible object for safe delivery output."""

    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if key_str.lower() in REDACTED_KEYS:
                out[key_str] = "[REDACTED]"
            else:
                out[key_str] = sanitize_obj(item, work_dirs=work_dirs)
        return out
    if isinstance(value, (list, tuple)):
        return [sanitize_obj(item, work_dirs=work_dirs) for item in value]
    if isinstance(value, str):
        return sanitize_text(value, work_dirs=work_dirs)
    return value


def redact_volatile(value: Any) -> Any:
    """Replace volatile identifiers, timestamps and object refs with placeholders."""

    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if key_str in VOLATILE_ID_KEYS:
                out[key_str] = "[REDACTED_ID]"
            elif key_str in VOLATILE_TS_KEYS:
                out[key_str] = "[TIMESTAMP]"
            elif key_str.endswith("_digest") and isinstance(item, str) and item.startswith("sha256:"):
                # Snapshot/diff digests cover timestamped manifests; keep
                # deterministic content digests only when explicitly preserved.
                out[key_str] = "[REDACTED_DIGEST]"
            elif key_str.endswith("_ref") and isinstance(item, str) and item.startswith("objects/"):
                out[key_str] = "[VERIFIED_OBJECT_REF]"
            else:
                out[key_str] = redact_volatile(item)
        return out
    if isinstance(value, (list, tuple)):
        return [redact_volatile(item) for item in value]
    if isinstance(value, str) and _OBJECT_REF_RE.fullmatch(value):
        return "[VERIFIED_OBJECT_REF]"
    return value


def contains_ipv4_literal(text: str) -> bool:
    """Return True when text contains a dotted-quad IPv4 literal (excluding loopback)."""

    for match in _IPV4_RE.finditer(text):
        literal = match.group(0)
        if literal in {"127.0.0.1", "0.0.0.0"}:
            continue
        octets = literal.split(".")
        if all(0 <= int(part) <= 255 for part in octets):
            return True
    return False


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path | str, payload: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return target


def canonical_json_text(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
