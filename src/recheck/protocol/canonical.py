"""Deterministic canonicalization, UTC timestamp normalization, hashing, and path validation."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import re
from typing import Any

from recheck.protocol.errors import ProtocolError, ProtocolErrorCode

SHA256_PREFIX_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
GIT_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")


def ensure_finite_json(value: Any, *, path: str = "$") -> Any:
    """Recursively verify that all numbers are finite and all dict keys are strings."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ProtocolError(
                ProtocolErrorCode.NON_FINITE_NUMBER,
                f"Non-finite float at {path}: {value!r}",
                details={"path": path},
            )
        return value
    if isinstance(value, dt.datetime):
        return format_utc_rfc3339(normalize_utc_datetime(value, field_name=path))
    if isinstance(value, (list, tuple)):
        return [ensure_finite_json(item, path=f"{path}[{idx}]") for idx, item in enumerate(value)]
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ProtocolError(
                    ProtocolErrorCode.INVALID_VALUE,
                    f"JSON object keys must be strings at {path}",
                    details={"path": path, "key_type": type(key).__name__},
                )
            out[key] = ensure_finite_json(item, path=f"{path}.{key}")
        return out
    raise ProtocolError(
        ProtocolErrorCode.INVALID_VALUE,
        f"Unsupported value type for canonical JSON at {path}: {type(value).__name__}",
        details={"path": path, "type": type(value).__name__},
    )


def canonical_json_str(value: Any) -> str:
    """Serialize a JSON-compatible object deterministically (sorted keys, UTF-8, compact, finite)."""
    cleaned = ensure_finite_json(value)
    return json.dumps(
        cleaned,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def canonical_json_bytes(value: Any) -> bytes:
    """Encode canonical JSON as UTF-8 bytes."""
    return canonical_json_str(value).encode("utf-8")


def sha256_prefixed(data: bytes) -> str:
    """Compute a lowercase `sha256:<64-hex>` digest."""
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def canonical_hash(value: Any) -> str:
    """Compute the SHA-256 digest of a value's canonical JSON representation."""
    return sha256_prefixed(canonical_json_bytes(value))


def normalize_utc_datetime(value: Any, *, field_name: str = "timestamp") -> dt.datetime:
    """Parse and normalize a timestamp to timezone-aware UTC; reject naive datetimes."""
    if isinstance(value, dt.datetime):
        parsed = value
    elif isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise ProtocolError(
                ProtocolErrorCode.INVALID_TIMESTAMP_FORMAT,
                f"Empty timestamp for {field_name}",
                details={"field": field_name},
            )
        if "T" not in raw and "t" not in raw and " " not in raw:
            raise ProtocolError(
                ProtocolErrorCode.INVALID_TIMESTAMP_FORMAT,
                f"Timestamp must include date and time with timezone for {field_name}: {raw!r}",
                details={"field": field_name},
            )
        iso_candidate = raw[:-1] + "+00:00" if raw.endswith(("Z", "z")) else raw
        try:
            parsed = dt.datetime.fromisoformat(iso_candidate)
        except ValueError as exc:
            raise ProtocolError(
                ProtocolErrorCode.INVALID_TIMESTAMP_FORMAT,
                f"Invalid RFC3339/ISO-8601 timestamp for {field_name}: {raw!r}",
                details={"field": field_name},
            ) from exc
    else:
        raise ProtocolError(
            ProtocolErrorCode.INVALID_TIMESTAMP_FORMAT,
            f"Timestamp for {field_name} must be an ISO-8601 string or datetime",
            details={"field": field_name, "type": type(value).__name__},
        )

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ProtocolError(
            ProtocolErrorCode.INVALID_TIMESTAMP_NAIVE,
            f"Naive timestamp without timezone offset is forbidden for {field_name}",
            details={"field": field_name},
        )
    return parsed.astimezone(dt.timezone.utc)


def format_utc_rfc3339(value: dt.datetime) -> str:
    """Format a timezone-aware UTC datetime as canonical RFC3339 with trailing `Z`."""
    utc_dt = normalize_utc_datetime(value)
    if utc_dt.microsecond:
        return utc_dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    return utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def validate_sha256_prefixed(value: str, *, field_name: str = "hash") -> str:
    if not isinstance(value, str) or not SHA256_PREFIX_RE.match(value):
        raise ProtocolError(
            ProtocolErrorCode.INVALID_HASH_FORMAT,
            f"Field {field_name} must match sha256:<64 lowercase hex>",
            details={"field": field_name},
        )
    return value


def validate_git_sha40(value: str, *, field_name: str = "sha") -> str:
    if not isinstance(value, str) or not GIT_SHA40_RE.match(value):
        raise ProtocolError(
            ProtocolErrorCode.INVALID_HASH_FORMAT,
            f"Field {field_name} must be a 40-char lowercase hexadecimal Git SHA",
            details={"field": field_name},
        )
    return value


def validate_path_str(value: str, *, field_name: str = "path") -> str:
    """Validate a UTF-8 path string (preserving Chinese/Unicode characters; rejecting empty or NUL)."""
    if not isinstance(value, str) or not value.strip():
        raise ProtocolError(
            ProtocolErrorCode.INVALID_PATH,
            f"Path field {field_name} must be a non-empty string",
            details={"field": field_name},
        )
    if "\x00" in value:
        raise ProtocolError(
            ProtocolErrorCode.INVALID_PATH,
            f"Path field {field_name} must not contain NUL bytes",
            details={"field": field_name},
        )
    try:
        value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise ProtocolError(
            ProtocolErrorCode.INVALID_PATH,
            f"Path field {field_name} contains invalid UTF-8/surrogate characters",
            details={"field": field_name},
        ) from exc
    return value
