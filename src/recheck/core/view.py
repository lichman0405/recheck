"""Deterministic state-view replay from events (pure functions)."""

from __future__ import annotations

from typing import Any, Iterable

from recheck.core.models import StateViewResult
from recheck.protocol.canonical import canonical_json_str, sha256_prefixed
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode
from recheck.protocol.models import Event

STATE_VIEW_SCHEMA = "recheck-state-view-v1"

KNOWN_LEDGER_ACTIONS = frozenset(
    {
        "budget_initialized",
        "receipt_applied",
        "operation_dispatched",
        "operation_resolved",
        "operation_marked_outcome_unknown",
        "operation_verified",
        "control_event",
    }
)


def new_state_view() -> dict[str, Any]:
    return {"schema": STATE_VIEW_SCHEMA, "scopes": {}, "objects": []}


def scope_key(experiment_id: str, branch_id: str, episode_id: str) -> str:
    return canonical_json_str([experiment_id, branch_id, episode_id])


def empty_scope_state() -> dict[str, Any]:
    return {
        "version": 0,
        "events": [],
        "budget": None,
        "receipts": {},
        "operations": {},
    }


def apply_event_to_view(view: dict[str, Any], event: Event) -> dict[str, Any]:
    """Apply a single validated Event to a mutable state-view object."""
    if view.get("schema") != STATE_VIEW_SCHEMA:
        raise ProtocolError(
            ProtocolErrorCode.LEDGER_CORRUPT,
            f"Unexpected state view schema: {view.get('schema')!r}",
        )
    payload = event.payload
    if not isinstance(payload, dict):
        raise ProtocolError(
            ProtocolErrorCode.LEDGER_CORRUPT,
            f"Ledger event {event.event_id!r} must carry an inline object payload",
        )
    action = payload.get("ledger_action")
    if action not in KNOWN_LEDGER_ACTIONS:
        raise ProtocolError(
            ProtocolErrorCode.LEDGER_CORRUPT,
            f"Unknown ledger_action {action!r} on event {event.event_id!r}",
            details={"event_id": event.event_id, "ledger_action": action},
        )

    key = scope_key(event.experiment_id, event.branch_id, event.episode_id)
    state = view["scopes"].get(key)
    if state is None:
        state = empty_scope_state()
        view["scopes"][key] = state
    if event.seq != state["version"] + 1:
        raise ProtocolError(
            ProtocolErrorCode.LEDGER_CORRUPT,
            f"Non-contiguous event seq for {key}: got {event.seq}, expected {state['version'] + 1}",
            details={"scope": key, "seq": event.seq, "version": state["version"]},
        )
    state["version"] = event.seq
    state["events"].append(event.event_id)

    budget = payload.get("budget")
    if budget is not None:
        if not isinstance(budget, dict):
            raise ProtocolError(ProtocolErrorCode.LEDGER_CORRUPT, "Event budget snapshot must be an object")
        initial = int(budget["initial"])
        spent = int(budget["spent"])
        reserved = int(budget["reserved"])
        state["budget"] = {
            "initial": initial,
            "spent": spent,
            "reserved": reserved,
            "available": initial - spent - reserved,
        }

    receipt = payload.get("receipt")
    if receipt is not None:
        if not isinstance(receipt, dict) or not isinstance(receipt.get("receipt_id"), str):
            raise ProtocolError(ProtocolErrorCode.LEDGER_CORRUPT, "Event receipt snapshot is invalid")
        state["receipts"][receipt["receipt_id"]] = receipt

    operation = payload.get("operation")
    if operation is not None:
        if not isinstance(operation, dict) or not isinstance(operation.get("operation_id"), str):
            raise ProtocolError(ProtocolErrorCode.LEDGER_CORRUPT, "Event operation snapshot is invalid")
        state["operations"][operation["operation_id"]] = operation

    object_digest = payload.get("object_digest")
    if object_digest:
        if object_digest not in view["objects"]:
            view["objects"].append(object_digest)
            view["objects"].sort()
    object_digests = payload.get("object_digests")
    if isinstance(object_digests, list):
        changed = False
        for digest in object_digests:
            if isinstance(digest, str) and digest and digest not in view["objects"]:
                view["objects"].append(digest)
                changed = True
        if changed:
            view["objects"].sort()
    return view


def canonical_view(view: dict[str, Any]) -> StateViewResult:
    text = canonical_json_str(view)
    digest = sha256_prefixed(text.encode("utf-8"))
    return StateViewResult(view=view, canonical_json=text, digest=digest)


def build_view_from_events(events: Iterable[Event]) -> StateViewResult:
    view = new_state_view()
    ordered = sorted(
        events,
        key=lambda ev: (ev.experiment_id, ev.branch_id, ev.episode_id, ev.seq),
    )
    for event in ordered:
        apply_event_to_view(view, event)
    return canonical_view(view)
