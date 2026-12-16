"""Strict models for P3.1 takeover control, portable snapshots, and receipts."""

from __future__ import annotations

import datetime as dt
from typing import Annotated, Any, Literal

from pydantic import Field, PlainSerializer, field_validator

from recheck.protocol.canonical import format_utc_rfc3339, normalize_utc_datetime, validate_path_str
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode
from recheck.protocol.models import StrictProtocolModel

UtcDatetime = Annotated[
    dt.datetime,
    PlainSerializer(format_utc_rfc3339, return_type=str, when_used="json"),
]

HARNESS_NAMES = ("claude", "codex", "pi")
HarnessName = Literal["claude", "codex", "pi"]
CONTROL_COMMANDS = ("pause", "inspect", "inject", "review", "takeover", "resume", "fork")
ControlCommandName = Literal["pause", "inspect", "inject", "review", "takeover", "resume", "fork"]
ControlStatus = Literal["received", "applied", "failed"]


def _non_empty_str(v: Any) -> str:
    if not isinstance(v, str) or not v.strip():
        raise ValueError("must be a non-empty string")
    return v


def _int(v: Any) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError("must be an integer (booleans are not allowed)")
    return v


class HarnessCapabilities(StrictProtocolModel):
    """Unified capability declaration for a harness (claude / codex / pi)."""

    harness: HarnessName
    cli_version: str = Field(min_length=1)
    auth_status: Literal["authenticated", "unauthenticated"]
    endpoint: str = Field(min_length=1)
    mcp_support: bool
    container_support: bool
    supports_realtime_inject: bool
    supports_process_snapshot: bool
    observation_scope: Literal["full", "partial"] = "full"

    @field_validator("cli_version", "endpoint", mode="before")
    @classmethod
    def _check_strs(cls, v: Any) -> str:
        # Route through str formatting later; accept special tokens as-is for deterministic sims.
        if not isinstance(v, str):
            raise ValueError("must be a string")
        return v

    @field_validator("cli_version", "endpoint")
    @classmethod
    def _check_non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must be non-empty")
        return v

    @property
    def supports_mcp(self) -> bool:
        return self.mcp_support

    @property
    def supports_container(self) -> bool:
        return self.container_support

    def preflight_report(self) -> dict[str, bool]:
        """Complete capability precheck report (CLI version, auth, endpoint, MCP, container, steering)."""
        return {
            "cli_version_present": bool(self.cli_version.strip()),
            "authenticated": self.auth_status == "authenticated",
            "endpoint_present": bool(self.endpoint.strip()),
            "mcp_supported": bool(self.mcp_support),
            "container_supported": bool(self.container_support),
            "supports_realtime_inject": bool(self.supports_realtime_inject),
            "supports_process_snapshot": bool(self.supports_process_snapshot),
        }

    def preflight_failure(self) -> tuple[str, str] | None:
        """Return (error_code_suffix, message) when the harness cannot accept work."""
        if not self.cli_version.strip():
            return ("cli_version_missing", "CLI version is missing")
        if self.auth_status != "authenticated":
            return ("unauthenticated", f"Harness {self.harness!r} is not authenticated")
        if not self.endpoint.strip():
            return ("endpoint_missing", f"Harness {self.harness!r} has no model endpoint")
        return None


class ControlReceipt(StrictProtocolModel):
    """Structured persistent receipt for every control command."""

    command_id: str = Field(min_length=1)
    idempotency_key: str = Field(min_length=1)
    command: ControlCommandName
    status: ControlStatus
    effective_seq: int | None = None
    epoch_before: int = 0
    epoch_after: int = 0
    actor: str = Field(min_length=1)
    target_actor: str | None = None
    degraded_mode: bool = False
    lost_uncommitted_note: str | None = None
    lost_uncommitted: tuple[dict[str, Any], ...] = ()
    error_code: str | None = None
    detail: dict[str, Any] = Field(default_factory=dict)
    received_at: UtcDatetime
    applied_at: UtcDatetime | None = None

    @field_validator("effective_seq", "epoch_before", "epoch_after", mode="before")
    @classmethod
    def _check_ints(cls, v: Any) -> int | None:
        if v is None:
            return None
        return _int(v)

    @field_validator("command_id", "idempotency_key", "actor", mode="before")
    @classmethod
    def _check_strs(cls, v: Any) -> str:
        return _non_empty_str(v)

    @field_validator("received_at", "applied_at", mode="before")
    @classmethod
    def _check_ts(cls, v: Any) -> Any:
        if v is None:
            return None
        return normalize_utc_datetime(v, field_name="control_receipt.timestamp")


class RunIdentity(StrictProtocolModel):
    """Identity preconditions compared strictly before resume."""

    task_data_hash: str = Field(min_length=1)
    task_config_hash: str = Field(min_length=1)
    grading_policy_version: str = Field(min_length=1)
    tool_versions: dict[str, str]
    run_identity: str = Field(min_length=1)

    def to_comparable_dict(self) -> dict[str, Any]:
        return {
            "task_data_hash": self.task_data_hash,
            "task_config_hash": self.task_config_hash,
            "grading_policy_version": self.grading_policy_version,
            "tool_versions": dict(self.tool_versions),
            "run_identity": self.run_identity,
        }


class WorkspaceFileEntry(StrictProtocolModel):
    """Content manifest entry for one workspace file."""

    path: str = Field(min_length=1)
    size_bytes: int = Field(ge=0)
    sha256: str = Field(min_length=1)
    object_ref: str = Field(min_length=1)

    @field_validator("size_bytes", mode="before")
    @classmethod
    def _check_size(cls, v: Any) -> int:
        iv = _int(v)
        if iv < 0:
            raise ValueError("size_bytes must be >= 0")
        return iv

    @field_validator("path")
    @classmethod
    def _check_path(cls, v: str) -> str:
        return validate_path_str(v, field_name="workspace.path")

    @field_validator("sha256")
    @classmethod
    def _check_sha(cls, v: str) -> str:
        from recheck.protocol.canonical import validate_sha256_prefixed

        return validate_sha256_prefixed(v, field_name="workspace.sha256")

    @field_validator("object_ref")
    @classmethod
    def _check_ref(cls, v: str) -> str:
        return validate_path_str(v, field_name="workspace.object_ref")


class WorkspaceSnapshot(StrictProtocolModel):
    """Portable content-hash workspace snapshot manifest."""

    schema_version: Literal["recheck.workspace.snapshot.v1"] = "recheck.workspace.snapshot.v1"
    snapshot_id: str = Field(min_length=1)
    entries: tuple[WorkspaceFileEntry, ...] = ()
    created_at: UtcDatetime

    @field_validator("created_at", mode="before")
    @classmethod
    def _check_ts(cls, v: Any) -> dt.datetime:
        return normalize_utc_datetime(v, field_name="workspace_snapshot.created_at")


class WorkspaceDiffEntry(StrictProtocolModel):
    """One path-level difference between snapshots."""

    path: str = Field(min_length=1)
    change: Literal["added", "modified", "deleted"]
    size_bytes: int | None = None
    sha256: str | None = None
    object_ref: str | None = None

    @field_validator("size_bytes", mode="before")
    @classmethod
    def _check_size(cls, v: Any) -> int | None:
        if v is None:
            return None
        return _int(v)

    @field_validator("path")
    @classmethod
    def _check_path(cls, v: str) -> str:
        return validate_path_str(v, field_name="workspace_diff.path")

    @field_validator("sha256")
    @classmethod
    def _check_sha(cls, v: str | None) -> str | None:
        if v is None:
            return None
        from recheck.protocol.canonical import validate_sha256_prefixed

        return validate_sha256_prefixed(v, field_name="workspace_diff.sha256")

    @field_validator("object_ref")
    @classmethod
    def _check_ref(cls, v: str | None) -> str | None:
        if v is None:
            return None
        return validate_path_str(v, field_name="workspace_diff.object_ref")


class WorkspaceDiff(StrictProtocolModel):
    """Portable diff manifest relative to a baseline snapshot."""

    schema_version: Literal["recheck.workspace.diff.v1"] = "recheck.workspace.diff.v1"
    diff_id: str = Field(min_length=1)
    from_snapshot_digest: str = Field(min_length=1)
    to_snapshot_digest: str = Field(min_length=1)
    entries: tuple[WorkspaceDiffEntry, ...] = ()
    created_at: UtcDatetime

    @field_validator("created_at", mode="before")
    @classmethod
    def _check_ts(cls, v: Any) -> dt.datetime:
        return normalize_utc_datetime(v, field_name="workspace_diff.created_at")


class CorruptionAudit(StrictProtocolModel):
    """Persistent audit record emitted when a corrupt snapshot/handoff is detected."""

    audit_id: str = Field(min_length=1)
    experiment_id: str = Field(min_length=1)
    branch_id: str = Field(min_length=1)
    episode_id: str = Field(min_length=1)
    corruption_kind: Literal["workspace_snapshot", "handoff_object", "workspace_diff"]
    detected_reason: str = Field(min_length=1)
    rejected_ref: str | None = None
    fallback_checkpoint_id: str | None = None
    fallback_cursor: int | None = None
    new_epoch: int
    audit_event_id: str | None = None
    detail: dict[str, Any] = Field(default_factory=dict)
    recorded_at: UtcDatetime

    @field_validator("new_epoch", mode="before")
    @classmethod
    def _check_epoch(cls, v: Any) -> int:
        iv = _int(v)
        if iv < 0:
            raise ValueError("new_epoch must be >= 0")
        return iv

    @field_validator("recorded_at", mode="before")
    @classmethod
    def _check_ts(cls, v: Any) -> dt.datetime:
        return normalize_utc_datetime(v, field_name="corruption_audit.recorded_at")
