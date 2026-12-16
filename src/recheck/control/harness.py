"""Deterministic simulated harness capability declarations and adapters (claude / codex / pi)."""

from __future__ import annotations

import datetime as dt
from typing import Any

from recheck.control.models import HARNESS_NAMES, HarnessCapabilities, HarnessName, RunIdentity
from recheck.protocol.canonical import format_utc_rfc3339
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode


def default_capability(
    harness: HarnessName,
    *,
    supports_realtime_inject: bool = True,
    supports_process_snapshot: bool = True,
    auth_status: str = "authenticated",
    cli_version: str | None = None,
    endpoint: str | None = None,
    mcp_support: bool = True,
    container_support: bool = True,
    observation_scope: str = "full",
) -> HarnessCapabilities:
    """Deterministic simulated capability profile for one harness."""
    versions = {
        "claude": "claude-code-2.0.0-sim",
        "codex": "codex-cli-1.0.0-sim",
        "pi": "pi-cli-0.9.0-sim",
    }
    return HarnessCapabilities(
        harness=harness,
        cli_version=cli_version if cli_version is not None else versions[harness],
        auth_status=auth_status,
        endpoint=endpoint if endpoint is not None else f"local://simulated/{harness}",
        mcp_support=mcp_support,
        container_support=container_support,
        supports_realtime_inject=supports_realtime_inject,
        supports_process_snapshot=supports_process_snapshot,
        observation_scope=observation_scope,
    )


class DeterministicHarnessRegistry:
    """Registry of unified `HarnessCapabilities` for claude, codex, pi."""

    def __init__(
        self,
        capabilities: dict[str, HarnessCapabilities] | None = None,
        *,
        realtime_inject: bool | None = None,
        overrides: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        base: dict[str, HarnessCapabilities] = {}
        for name in HARNESS_NAMES:
            realtime = True if realtime_inject is None else bool(realtime_inject)
            base[name] = default_capability(name, supports_realtime_inject=realtime)  # type: ignore[arg-type]
        if capabilities:
            for k, v in capabilities.items():
                base[k] = v
        if overrides:
            for name, patch in overrides.items():
                current = base[name].to_canonical_dict()
                current.update(patch)
                # Validate by constructing strict model.
                base[name] = HarnessCapabilities.model_validate(current)
        self._caps: dict[str, HarnessCapabilities] = base

    @classmethod
    def realtime(cls, realtime: bool = True, **overrides: dict[str, Any]) -> "DeterministicHarnessRegistry":
        return cls(realtime_inject=realtime, overrides=overrides or None)

    def declare(self, harness: str, caps: HarnessCapabilities | dict[str, Any]) -> None:
        if harness not in HARNESS_NAMES:
            raise ProtocolError(ProtocolErrorCode.HARNESS_UNAVAILABLE, f"Unknown harness {harness!r}")
        parsed = caps if isinstance(caps, HarnessCapabilities) else HarnessCapabilities.model_validate(caps)
        self._caps[harness] = parsed

    def capabilities(self, harness: str) -> HarnessCapabilities:
        if harness not in self._caps:
            raise ProtocolError(
                ProtocolErrorCode.HARNESS_UNAVAILABLE,
                f"Harness {harness!r} has no declared capabilities",
                details={"harness": harness, "known": sorted(self._caps)},
            )
        return self._caps[harness]

    def capability_matrix(self) -> dict[str, dict[str, Any]]:
        return {name: self._caps[name].to_canonical_dict() for name in sorted(self._caps)}

    def preflight(self, harness: str) -> tuple[HarnessCapabilities, ProtocolError | None]:
        """Return (capabilities, error) where error is a Harness preflight failure."""
        try:
            caps = self.capabilities(harness)
        except ProtocolError as exc:
            return (
                default_capability(harness) if harness in HARNESS_NAMES else default_capability("claude"),  # type: ignore[arg-type]
                exc,
            )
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


class SimulatedHarnessAdapter:
    """Deterministic in-memory session adapter used to drive realtime/degraded inject branches."""

    def __init__(self, registry: DeterministicHarnessRegistry) -> None:
        self.registry = registry
        self.sessions: dict[str, dict[str, Any]] = {}
        self.messages: dict[str, dict[str, dict[str, Any]]] = {}
        self.stopped_sessions: set[str] = set()

    def ensure_session(self, session_id: str, *, harness: str, actor: str, segment: int = 1) -> dict[str, Any]:
        if session_id not in self.sessions:
            caps = self.registry.capabilities(harness)
            self.sessions[session_id] = {
                "session_id": session_id,
                "harness": harness,
                "actor": actor,
                "segment": segment,
                "capabilities": caps.to_canonical_dict(),
                "created_at": format_utc_rfc3339(dt.datetime.now(dt.timezone.utc)),
                "stopped": False,
            }
            self.messages.setdefault(session_id, {})
        return self.sessions[session_id]

    def restore_message(
        self,
        session_id: str,
        *,
        message_id: str,
        command_id: str,
        content_hash: str,
        effective_seq: int | None,
        received_at: str,
        applied_at: str | None,
    ) -> None:
        self.messages.setdefault(session_id, {})[message_id] = {
            "message_id": message_id,
            "command_id": command_id,
            "content_hash": content_hash,
            "effective_seq": effective_seq,
            "received_at": received_at,
            "applied_at": applied_at,
        }

    def stop_session(self, session_id: str) -> None:
        self.stopped_sessions.add(session_id)
        if session_id in self.sessions:
            self.sessions[session_id]["stopped"] = True

    def deliver_inject(
        self,
        session_id: str,
        *,
        message_id: str,
        command_id: str,
        content_hash: str,
        effective_seq: int | None = None,
    ) -> dict[str, Any]:
        if session_id in self.stopped_sessions:
            raise ProtocolError(
                ProtocolErrorCode.CONTROL_INVALID_STATE,
                f"Simulated session {session_id!r} is stopped",
                details={"session_id": session_id},
            )
        session_messages = self.messages.setdefault(session_id, {})
        if message_id in session_messages:
            existing_record = session_messages[message_id]
            if existing_record.get("content_hash") != content_hash:
                raise ProtocolError(
                    ProtocolErrorCode.IDEMPOTENCY_KEY_CONFLICT,
                    f"message_id {message_id!r} already delivered with different content",
                    details={
                        "session_id": session_id,
                        "message_id": message_id,
                        "existing_content_hash": existing_record.get("content_hash"),
                        "content_hash": content_hash,
                    },
                )
            return {
                "delivered": False,
                "deduplicated": True,
                "session_id": session_id,
                "message_id": message_id,
                "duplicate_of_command_id": existing_record.get("command_id"),
                "effective_seq": existing_record.get("effective_seq"),
            }
        now = format_utc_rfc3339(dt.datetime.now(dt.timezone.utc))
        record = {
            "message_id": message_id,
            "command_id": command_id,
            "content_hash": content_hash,
            "effective_seq": effective_seq,
            "received_at": now,
            "applied_at": None,
        }
        session_messages[message_id] = record
        return {
            "delivered": True,
            "deduplicated": False,
            "session_id": session_id,
            "message_id": message_id,
            "received_at": now,
        }

    def acknowledge_message(self, session_id: str, message_id: str, *, effective_seq: int) -> dict[str, Any]:
        record = self.messages.setdefault(session_id, {}).get(message_id)
        if record is None:
            raise ProtocolError(
                ProtocolErrorCode.CONTROL_INVALID_STATE,
                f"Inject message {message_id!r} was not received by session {session_id!r}",
            )
        record["effective_seq"] = effective_seq
        record["applied_at"] = format_utc_rfc3339(dt.datetime.now(dt.timezone.utc))
        return dict(record)

    def session_messages(self, session_id: str) -> list[dict[str, Any]]:
        return [dict(v) for _, v in sorted(self.messages.get(session_id, {}).items())]
