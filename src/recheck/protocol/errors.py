"""Frozen protocol error codes and exception types."""

from __future__ import annotations

from enum import StrEnum
from typing import Any


class ProtocolErrorCode(StrEnum):
    """Frozen error codes for Recheck protocol validation and blind split."""

    MISSING_REQUIRED_FIELD = "RECHECK_E_MISSING_REQUIRED_FIELD"
    UNKNOWN_FIELD = "RECHECK_E_UNKNOWN_FIELD"
    INVALID_SCHEMA_VERSION = "RECHECK_E_INVALID_SCHEMA_VERSION"
    UNKNOWN_MAJOR_VERSION = "RECHECK_E_UNKNOWN_MAJOR_VERSION"
    UNSUPPORTED_MINOR_VERSION = "RECHECK_E_UNSUPPORTED_MINOR_VERSION"
    INVALID_TIMESTAMP_NAIVE = "RECHECK_E_INVALID_TIMESTAMP_NAIVE"
    INVALID_TIMESTAMP_FORMAT = "RECHECK_E_INVALID_TIMESTAMP_FORMAT"
    NON_FINITE_NUMBER = "RECHECK_E_NON_FINITE_NUMBER"
    INVALID_VALUE = "RECHECK_E_INVALID_VALUE"
    INVALID_HASH_FORMAT = "RECHECK_E_INVALID_HASH_FORMAT"
    PAYLOAD_HASH_MISMATCH = "RECHECK_E_PAYLOAD_HASH_MISMATCH"
    INVALID_PATH = "RECHECK_E_INVALID_PATH"
    DUPLICATE_EVENT = "RECHECK_E_DUPLICATE_EVENT"
    UNKNOWN_MODEL = "RECHECK_E_UNKNOWN_MODEL"
    EXTERNAL_REPORT_INVALID = "RECHECK_E_EXTERNAL_REPORT_INVALID"
    SPLIT_CONFIG_INVALID = "RECHECK_E_SPLIT_CONFIG_INVALID"
    MISSING_FORMAL_SPLIT_KEY = "RECHECK_E_MISSING_FORMAL_SPLIT_KEY"
    FALLBACK_KEY_FORBIDDEN = "RECHECK_E_FALLBACK_KEY_FORBIDDEN"
    SECRET_LEAKAGE_DETECTED = "RECHECK_E_SECRET_LEAKAGE_DETECTED"


class ProtocolError(Exception):
    """Structured protocol rejection error with a frozen error code."""

    def __init__(
        self,
        code: ProtocolErrorCode,
        message: str,
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(f"[{code.value}] {message}")
        self.code = code
        self.message = message
        self.details: dict[str, Any] = dict(details or {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_code": self.code.value,
            "message": self.message,
            "details": self.details,
        }
