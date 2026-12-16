"""P4.1 memory event schema carried inside the authoritative P1.1 ledger.

Every memory group (``no-memory``, ``flat-log``, ``dagmem``) consumes the same
P1.1 ``Ledger`` outbox. Memory events are stored as ``receipt_recorded`` ledger
events whose payload carries ``{"memory_event_schema", "memory_event"}`` — the
same adapter pattern used by the P1.2 dependency graph. The ledger is the sole
source of truth; the projector's SQLite state is a derived, rebuildable cache.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from recheck.core.graph import normalize_scope
from recheck.core.ledger import Ledger
from recheck.core.lease import LeaseToken
from recheck.protocol.canonical import canonical_hash
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode
from recheck.protocol.models import Event as LedgerEvent

MEMORY_EVENT_SCHEMA = "recheck-memory-event-v1"
MEMORY_EVENT_KINDS: tuple[str, ...] = (
    "record_added",
    "record_superseded",
    "record_revoked",
    "record_confirmed",
    "record_archived",
    "record_unarchived",
)
WRITE_EVENT_KINDS = ("record_added", "record_superseded")


def _invalid(message: str, **details: Any) -> ProtocolError:
    return ProtocolError(ProtocolErrorCode.MEMORY_EVENT_INVALID, message, details=details or None)


def _require_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _invalid(f"{name} must be a non-empty string", field=name)
    return value


def _require_str_list(value: Any, name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        raise _invalid(f"{name} must be a list of record ids", field=name)
    out: list[str] = []
    for item in value:
        text = _require_str(item, f"{name}[]")
        if text not in out:
            out.append(text)
    return tuple(out)


@dataclass(frozen=True)
class MemoryEvent:
    """Validated memory event with its authoritative ledger ordering fields."""

    seq: int
    event_id: str
    kind: str
    record_id: str | None = None
    record_type: str | None = None
    text: str | None = None
    inputs: tuple[str, ...] = ()
    verified_inputs: tuple[str, ...] = ()
    supersedes: str | None = None
    scope: dict[str, Any] | None = None
    reason: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_payload_dict(self) -> dict[str, Any]:
        """Serialize without ledger-owned ordering fields (seq/event_id)."""
        payload: dict[str, Any] = {"kind": self.kind}
        if self.kind in WRITE_EVENT_KINDS:
            payload.update(
                {
                    "record_id": _require_str(self.record_id, "record_id"),
                    "record_type": _require_str(self.record_type, "record_type"),
                    "text": _require_str(self.text, "text"),
                    "inputs": list(self.inputs),
                    "verified_inputs": list(self.verified_inputs),
                    "supersedes": self.supersedes,
                    "scope": copy.deepcopy(self.scope),
                }
            )
            if self.extra:
                payload["extra"] = copy.deepcopy(self.extra)
        else:
            payload["record_id"] = _require_str(self.record_id, "record_id")
            if self.reason:
                payload["reason"] = self.reason
        return payload

    def to_dict(self) -> dict[str, Any]:
        out = self.to_payload_dict()
        out["seq"] = self.seq
        out["event_id"] = self.event_id
        return out


def validate_memory_event(
    raw: Mapping[str, Any],
    *,
    seq: int,
    event_id: str,
) -> MemoryEvent:
    """Validate a raw memory event payload with explicit ledger seq/event_id."""
    if not isinstance(raw, Mapping):
        raise _invalid("memory_event must be a JSON object")
    kind = raw.get("kind")
    if kind not in MEMORY_EVENT_KINDS:
        raise _invalid(
            f"Unknown memory event kind: {kind!r}",
            allowed=list(MEMORY_EVENT_KINDS),
        )
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 1:
        raise _invalid("event seq must be a positive integer", field="seq")
    event_id = _require_str(event_id, "event_id")
    record_id = _require_str(raw.get("record_id"), "record_id")
    if kind in WRITE_EVENT_KINDS:
        record_type = _require_str(raw.get("record_type"), "record_type")
        text = _require_str(raw.get("text"), "text")
        inputs = _require_str_list(raw.get("inputs", []), "inputs")
        verified = _require_str_list(raw.get("verified_inputs", []), "verified_inputs")
        if set(inputs) & set(verified):
            raise _invalid("inputs and verified_inputs must be disjoint", record_id=record_id)
        if record_id in inputs or record_id in verified:
            raise _invalid("record cannot depend on itself", record_id=record_id)
        supersedes = raw.get("supersedes")
        if supersedes is not None:
            supersedes = _require_str(supersedes, "supersedes")
            if supersedes == record_id:
                raise _invalid("record cannot supersede itself", record_id=record_id)
        if kind == "record_superseded" and supersedes is None:
            raise _invalid("record_superseded requires supersedes")
        if kind == "record_added" and supersedes is not None:
            raise _invalid("record_added must not carry supersedes; use record_superseded")
        scope_raw = raw.get("scope")
        scope = normalize_scope(scope_raw)
        extra_raw = raw.get("extra", {})
        if not isinstance(extra_raw, dict):
            raise _invalid("extra must be a JSON object", field="extra")
        return MemoryEvent(
            seq=seq,
            event_id=event_id,
            kind=kind,
            record_id=record_id,
            record_type=record_type,
            text=text,
            inputs=inputs,
            verified_inputs=verified,
            supersedes=supersedes,
            scope=scope,
            extra=copy.deepcopy(extra_raw),
        )
    reason = raw.get("reason", "")
    if not isinstance(reason, str):
        raise _invalid("reason must be a string", field="reason")
    return MemoryEvent(
        seq=seq,
        event_id=event_id,
        kind=kind,
        record_id=record_id,
        reason=reason,
    )


def encode_memory_event_for_ledger(event: MemoryEvent | Mapping[str, Any]) -> dict[str, Any]:
    """Return a ledger receipt payload carrying one memory event."""
    if isinstance(event, MemoryEvent):
        raw = event.to_payload_dict()
    else:
        raw = dict(event)
    return {
        "memory_event_schema": MEMORY_EVENT_SCHEMA,
        "memory_event": copy.deepcopy(raw),
    }


def decode_memory_event_from_ledger(ledger_event: LedgerEvent) -> MemoryEvent | None:
    """Extract a memory event from a ledger Event, or None for unrelated events."""
    payload = ledger_event.payload
    if not isinstance(payload, dict):
        return None
    request_payload = payload.get("request_payload")
    if not isinstance(request_payload, dict):
        return None
    schema = request_payload.get("memory_event_schema")
    if schema is None:
        return None
    if schema != MEMORY_EVENT_SCHEMA:
        raise _invalid(
            f"Unsupported memory_event_schema: {schema!r}",
            memory_event_schema=schema,
        )
    raw = request_payload.get("memory_event")
    if not isinstance(raw, dict):
        raise _invalid("Ledger memory event payload is missing memory_event object")
    return validate_memory_event(raw, seq=ledger_event.seq, event_id=ledger_event.event_id)


def memory_events_from_ledger_events(
    ledger_events: Iterable[LedgerEvent],
) -> list[MemoryEvent]:
    """Decode all memory events in ledger order (unrelated events skipped)."""
    events: list[MemoryEvent] = []
    for ledger_event in ledger_events:
        decoded = decode_memory_event_from_ledger(ledger_event)
        if decoded is not None:
            events.append(decoded)
    return events


def record_memory_event(
    ledger: Ledger,
    token: LeaseToken,
    event: MemoryEvent,
    *,
    idempotency_key: str | None = None,
    fault_hook: Any = None,
) -> Any:
    """Append a memory event to the authoritative P1.1 ledger."""
    payload = encode_memory_event_for_ledger(event)
    key = idempotency_key or f"memory:{token.experiment_id}:{token.branch_id}:{event.event_id}"
    return ledger.record_receipt(
        token,
        idempotency_key=key,
        tool_name="memory:append",
        input_hash=canonical_hash(payload),
        cost=0,
        expected_version=ledger.get_scope_version(token),
        status="applied",
        payload=payload,
        fault_hook=fault_hook,
    )


__all__ = [
    "MEMORY_EVENT_KINDS",
    "MEMORY_EVENT_SCHEMA",
    "WRITE_EVENT_KINDS",
    "MemoryEvent",
    "decode_memory_event_from_ledger",
    "encode_memory_event_for_ledger",
    "memory_events_from_ledger_events",
    "record_memory_event",
    "validate_memory_event",
]
