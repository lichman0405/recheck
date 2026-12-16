"""Event-sourced dependency graph with independent visibility, validity, and recheck state.

P1.2 implementation. See ``docs/DEPENDENCY_GRAPH_V1.md`` for the normative
semantics. Core rules are pure functions over ordered graph events; the
``DependencyGraph`` class is a thin validated event accumulator around them.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from recheck.protocol.canonical import (
    canonical_json_str,
    ensure_finite_json,
    sha256_prefixed,
)
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode
from recheck.protocol.models import Event as LedgerEvent

GRAPH_SCHEMA = "recheck-dependency-graph-v1"
GRAPH_EVENT_SCHEMA = "recheck-dependency-graph-event-v1"

EDGE_KINDS: tuple[str, ...] = ("observed", "declared", "verified")
PROPAGATING_EDGE_KINDS: tuple[str, ...] = ("declared", "verified")
VISIBILITIES: tuple[str, ...] = ("active", "archived")
VALIDITIES: tuple[str, ...] = (
    "valid",
    "revoked",
    "superseded",
    "insufficient_evidence",
    "refuted",
    "checker_error",
    "uncovered",
)
VALIDITY_SETTABLE: tuple[str, ...] = (
    "valid",
    "revoked",
    "insufficient_evidence",
    "refuted",
    "checker_error",
    "uncovered",
)
INVALIDATING_VALIDITIES: frozenset[str] = frozenset(
    value for value in VALIDITIES if value != "valid"
)

REASON_KIND_BY_VALIDITY: dict[str, str] = {
    "revoked": "upstream_revoked",
    "superseded": "upstream_superseded",
    "insufficient_evidence": "upstream_insufficient_evidence",
    "refuted": "upstream_refuted",
    "checker_error": "upstream_checker_error",
    "uncovered": "upstream_uncovered",
}

GRAPH_EVENT_KINDS: tuple[str, ...] = (
    "node_added",
    "node_archived",
    "node_unarchived",
    "edge_added",
    "validity_set",
    "node_superseded",
    "node_confirmed",
    "scope_set",
)

COVERAGE_GAP_CODES: tuple[str, ...] = (
    "incomplete_scope",
    "missing_reliable_dependency",
    "missing_scope",
)


def _event_error(message: str, *, details: dict[str, Any] | None = None) -> ProtocolError:
    return ProtocolError(ProtocolErrorCode.INVALID_GRAPH_EVENT, message, details=details)


def _require_event_str(
    value: Any,
    field_name: str,
    *,
    code: ProtocolErrorCode = ProtocolErrorCode.INVALID_GRAPH_EVENT,
) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProtocolError(
            code,
            f"{field_name} must be a non-empty string",
            details={"field": field_name, "type": type(value).__name__},
        )
    return value


def _require_event_int(
    value: Any,
    field_name: str,
    *,
    minimum: int = 1,
    code: ProtocolErrorCode = ProtocolErrorCode.INVALID_GRAPH_EVENT,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProtocolError(
            code,
            f"{field_name} must be an integer (booleans are not allowed)",
            details={"field": field_name},
        )
    if value < minimum:
        raise ProtocolError(
            code,
            f"{field_name} must be >= {minimum}",
            details={"field": field_name, "value": value},
        )
    return value


@dataclass(frozen=True)
class SourceScope:
    """Source scope used by independent conservative recheck expansion."""

    domain: str
    source_id: str | None = None
    instrument_id: str | None = None
    is_complete: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.domain, str) or not self.domain.strip():
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                "scope.domain must be a non-empty string",
            )
        for name in ("source_id", "instrument_id"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ProtocolError(
                    ProtocolErrorCode.INVALID_VALUE,
                    f"scope.{name} must be null or a non-empty string",
                    details={"field": f"scope.{name}"},
                )
        if not isinstance(self.is_complete, bool):
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                "scope.is_complete must be a boolean",
                details={"field": "scope.is_complete"},
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "source_id": self.source_id,
            "instrument_id": self.instrument_id,
            "is_complete": self.is_complete,
        }


def normalize_scope(value: SourceScope | Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Validate and normalize a scope value to a canonical JSON-compatible dict."""
    if value is None:
        return None
    if isinstance(value, SourceScope):
        return value.to_dict()
    if not isinstance(value, Mapping):
        raise ProtocolError(
            ProtocolErrorCode.INVALID_VALUE,
            "scope must be a SourceScope, mapping, or None",
        )
    allowed = {"domain", "source_id", "instrument_id", "is_complete"}
    unknown = sorted(set(value.keys()) - allowed)
    if unknown:
        raise ProtocolError(
            ProtocolErrorCode.INVALID_VALUE,
            f"Unknown scope field(s): {', '.join(str(k) for k in unknown)}",
            details={"unknown_fields": unknown},
        )
    if "domain" not in value:
        raise ProtocolError(
            ProtocolErrorCode.INVALID_VALUE,
            "scope.domain is required",
        )
    scope = SourceScope(
        domain=value["domain"],
        source_id=value.get("source_id"),
        instrument_id=value.get("instrument_id"),
        is_complete=value.get("is_complete", True),
    )
    return scope.to_dict()


@dataclass(frozen=True)
class GraphEvent:
    """Immutable ordered graph event; ``seq`` is the 1-based event cursor."""

    seq: int
    kind: str
    payload: dict[str, Any]

    def __post_init__(self) -> None:
        _require_event_int(self.seq, "event.seq")
        _require_event_str(self.kind, "event.kind")
        if not isinstance(self.payload, dict):
            raise _event_error("event.payload must be a JSON object")
        ensure_finite_json(self.payload, path="$.payload")
        object.__setattr__(self, "payload", copy.deepcopy(self.payload))

    def to_dict(self) -> dict[str, Any]:
        return {"seq": self.seq, "kind": self.kind, "payload": copy.deepcopy(self.payload)}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> GraphEvent:
        if not isinstance(raw, Mapping):
            raise _event_error("Graph event must be a mapping")
        expected = {"seq", "kind", "payload"}
        if set(raw.keys()) != expected:
            raise _event_error(
                "Graph event must have exactly keys seq, kind, payload",
                details={"keys": sorted(str(k) for k in raw.keys())},
            )
        payload = raw["payload"]
        if not isinstance(payload, dict):
            raise _event_error("Graph event payload must be a JSON object")
        return cls(
            seq=_require_event_int(raw["seq"], "event.seq"),
            kind=_require_event_str(raw["kind"], "event.kind"),
            payload=copy.deepcopy(payload),
        )


def _require_exact_payload_keys(
    payload: Mapping[str, Any], expected: tuple[str, ...], event_kind: str
) -> None:
    if not isinstance(payload, Mapping):
        raise _event_error(f"Payload for {event_kind} must be a JSON object")
    got = set(payload.keys())
    want = set(expected)
    if got != want:
        raise _event_error(
            f"Payload keys for {event_kind} must be exactly {sorted(want)}",
            details={"kind": event_kind, "missing": sorted(want - got), "extra": sorted(got - want)},
        )


def _normalize_event_payload(kind: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    if kind == "node_added":
        _require_exact_payload_keys(payload, ("node_id", "kind", "scope", "validity"), kind)
        node_id = _require_event_str(payload["node_id"], "node_id")
        node_kind = _require_event_str(payload["kind"], "kind")
        scope = normalize_scope(payload["scope"])
        validity = payload["validity"]
        if validity not in VALIDITY_SETTABLE:
            raise _event_error(
                f"Invalid initial validity: {validity!r}",
                details={"allowed": list(VALIDITY_SETTABLE)},
            )
        return {
            "node_id": node_id,
            "kind": node_kind,
            "scope": scope,
            "validity": validity,
        }
    if kind in ("node_archived", "node_unarchived", "node_confirmed"):
        _require_exact_payload_keys(payload, ("node_id",), kind)
        return {"node_id": _require_event_str(payload["node_id"], "node_id")}
    if kind == "scope_set":
        _require_exact_payload_keys(payload, ("node_id", "scope"), kind)
        return {
            "node_id": _require_event_str(payload["node_id"], "node_id"),
            "scope": normalize_scope(payload["scope"]),
        }
    if kind == "edge_added":
        _require_exact_payload_keys(payload, ("upstream", "downstream", "kind"), kind)
        edge_kind = payload["kind"]
        if edge_kind not in EDGE_KINDS:
            raise _event_error(
                f"Invalid edge kind: {edge_kind!r}",
                details={"allowed": list(EDGE_KINDS)},
            )
        return {
            "upstream": _require_event_str(payload["upstream"], "upstream"),
            "downstream": _require_event_str(payload["downstream"], "downstream"),
            "kind": edge_kind,
        }
    if kind == "validity_set":
        _require_exact_payload_keys(payload, ("node_id", "validity"), kind)
        validity = payload["validity"]
        if validity not in VALIDITY_SETTABLE:
            raise _event_error(
                f"Invalid validity value: {validity!r}",
                details={"allowed": list(VALIDITY_SETTABLE)},
            )
        return {
            "node_id": _require_event_str(payload["node_id"], "node_id"),
            "validity": validity,
        }
    if kind == "node_superseded":
        _require_exact_payload_keys(payload, ("node_id", "superseded_by"), kind)
        return {
            "node_id": _require_event_str(payload["node_id"], "node_id"),
            "superseded_by": _require_event_str(payload["superseded_by"], "superseded_by"),
        }
    raise _event_error(
        f"Unknown graph event kind: {kind!r}",
        details={"allowed": list(GRAPH_EVENT_KINDS)},
    )


def validate_graph_event(event: GraphEvent | Mapping[str, Any]) -> GraphEvent:
    """Validate an event's shape and payload, returning a normalized ``GraphEvent``."""
    if isinstance(event, GraphEvent):
        raw_event = event
    else:
        raw_event = GraphEvent.from_dict(event)
    if raw_event.kind not in GRAPH_EVENT_KINDS:
        raise _event_error(
            f"Unknown graph event kind: {raw_event.kind!r}",
            details={"allowed": list(GRAPH_EVENT_KINDS)},
        )
    normalized_payload = _normalize_event_payload(raw_event.kind, raw_event.payload)
    return GraphEvent(seq=raw_event.seq, kind=raw_event.kind, payload=normalized_payload)


def new_graph_state() -> dict[str, Any]:
    """Return an empty raw graph state (pure reducer state)."""
    return {"cursor": 0, "nodes": {}, "edges": []}


def _find_path(
    edges: list[dict[str, Any]], start: str, target: str
) -> list[str] | None:
    """Return a directed path of node ids from start to target using all edges, or None."""
    if start == target:
        return [start]
    adjacency: dict[str, list[str]] = {}
    for edge in edges:
        adjacency.setdefault(edge["upstream"], []).append(edge["downstream"])
    queue: list[tuple[str, list[str]]] = [(start, [start])]
    visited = {start}
    while queue:
        current, path = queue.pop(0)
        for nxt in sorted(adjacency.get(current, [])):
            if nxt == target:
                return path + [nxt]
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, path + [nxt]))
    return None


def apply_graph_event(
    state: Mapping[str, Any], event: GraphEvent | Mapping[str, Any]
) -> dict[str, Any]:
    """Pure reducer: validate and apply one graph event, returning a new raw state.

    The input state is never mutated. Any rejection leaves callers' state intact.
    """
    validated = validate_graph_event(event)
    new_state = copy.deepcopy(dict(state))
    if "cursor" not in new_state or "nodes" not in new_state or "edges" not in new_state:
        raise _event_error("Graph state is missing required keys")
    expected_seq = int(new_state["cursor"]) + 1
    if validated.seq != expected_seq:
        raise _event_error(
            f"Non-contiguous graph event seq: got {validated.seq}, expected {expected_seq}",
            details={"got": validated.seq, "expected": expected_seq},
        )
    nodes: dict[str, dict[str, Any]] = new_state["nodes"]
    edges: list[dict[str, Any]] = new_state["edges"]
    kind = validated.kind
    payload = validated.payload
    seq = validated.seq

    if kind == "node_added":
        node_id = payload["node_id"]
        if node_id in nodes:
            raise ProtocolError(
                ProtocolErrorCode.DUPLICATE_NODE,
                f"Duplicate node id: {node_id!r}",
                details={"node_id": node_id},
            )
        nodes[node_id] = {
            "node_id": node_id,
            "kind": payload["kind"],
            "scope": copy.deepcopy(payload["scope"]),
            "visibility": "active",
            "validity": payload["validity"],
            "supersedes": None,
            "superseded_by": [],
            "created_seq": seq,
            "validity_seq": seq,
            "scope_seq": seq,
            "confirmed_seq": 0,
            "validity_history": [{"seq": seq, "validity": payload["validity"]}],
        }
    elif kind == "node_archived":
        node = _require_node(nodes, payload["node_id"])
        node["visibility"] = "archived"
    elif kind == "node_unarchived":
        node = _require_node(nodes, payload["node_id"])
        node["visibility"] = "active"
    elif kind == "scope_set":
        node = _require_node(nodes, payload["node_id"])
        node["scope"] = copy.deepcopy(payload["scope"])
        node["scope_seq"] = seq
    elif kind == "validity_set":
        node = _require_node(nodes, payload["node_id"])
        node["validity"] = payload["validity"]
        node["validity_seq"] = seq
        node["validity_history"].append({"seq": seq, "validity": payload["validity"]})
    elif kind == "node_superseded":
        old_id = payload["node_id"]
        new_id = payload["superseded_by"]
        old_node = _require_node(nodes, old_id)
        new_node = _require_node(nodes, new_id)
        if old_id == new_id:
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                "A node cannot supersede itself",
                details={"node_id": old_id},
            )
        if old_node["superseded_by"]:
            raise ProtocolError(
                ProtocolErrorCode.INVALID_TRANSITION,
                f"Node {old_id!r} is already superseded",
                details={"node_id": old_id, "superseded_by": list(old_node["superseded_by"])},
            )
        if new_node["supersedes"] is not None:
            raise ProtocolError(
                ProtocolErrorCode.INVALID_TRANSITION,
                f"Node {new_id!r} already supersedes {new_node['supersedes']!r}",
                details={"node_id": new_id, "supersedes": new_node["supersedes"]},
            )
        cursor_node: str | None = old_node["supersedes"]
        seen_supersedes = {old_id}
        while cursor_node is not None:
            if cursor_node == new_id:
                raise ProtocolError(
                    ProtocolErrorCode.DEPENDENCY_CYCLE,
                    f"Supersedes cycle rejected: {new_id!r} -> {old_id!r}",
                    details={"node_id": old_id, "superseded_by": new_id},
                )
            if cursor_node in seen_supersedes:
                break
            seen_supersedes.add(cursor_node)
            target_node = nodes.get(cursor_node)
            cursor_node = target_node["supersedes"] if target_node is not None else None
        old_node["validity"] = "superseded"
        old_node["validity_seq"] = seq
        old_node["validity_history"].append({"seq": seq, "validity": "superseded"})
        old_node["superseded_by"].append(new_id)
        new_node["supersedes"] = old_id
    elif kind == "node_confirmed":
        node = _require_node(nodes, payload["node_id"])
        node["confirmed_seq"] = seq
    elif kind == "edge_added":
        upstream = payload["upstream"]
        downstream = payload["downstream"]
        edge_kind = payload["kind"]
        _require_node(nodes, upstream)
        _require_node(nodes, downstream)
        if upstream == downstream:
            raise ProtocolError(
                ProtocolErrorCode.DEPENDENCY_CYCLE,
                f"Self-loop dependency rejected: {upstream!r}",
                details={"upstream": upstream, "downstream": downstream, "path": [upstream, upstream]},
            )
        for edge in edges:
            if (
                edge["upstream"] == upstream
                and edge["downstream"] == downstream
                and edge["kind"] == edge_kind
            ):
                raise ProtocolError(
                    ProtocolErrorCode.DUPLICATE_EDGE,
                    f"Duplicate edge rejected: {upstream!r} -[{edge_kind}]-> {downstream!r}",
                    details={
                        "upstream": upstream,
                        "downstream": downstream,
                        "kind": edge_kind,
                    },
                )
        cycle_path = _find_path(edges, downstream, upstream)
        if cycle_path is not None:
            full_path = [upstream] + cycle_path
            raise ProtocolError(
                ProtocolErrorCode.DEPENDENCY_CYCLE,
                "Dependency cycle rejected: " + " -> ".join(full_path),
                details={
                    "upstream": upstream,
                    "downstream": downstream,
                    "kind": edge_kind,
                    "path": full_path,
                },
            )
        edges.append(
            {
                "upstream": upstream,
                "downstream": downstream,
                "kind": edge_kind,
                "seq": seq,
            }
        )
    else:  # pragma: no cover - validate_graph_event already rejects unknown kinds
        raise _event_error(f"Unknown graph event kind: {kind!r}")

    new_state["cursor"] = seq
    return new_state


def _require_node(nodes: Mapping[str, dict[str, Any]], node_id: str) -> dict[str, Any]:
    node = nodes.get(node_id)
    if node is None:
        raise ProtocolError(
            ProtocolErrorCode.UNKNOWN_NODE,
            f"Unknown node: {node_id!r}",
            details={"node_id": node_id},
        )
    return node


def scopes_overlap(scope_a: Mapping[str, Any] | None, scope_b: Mapping[str, Any] | None) -> bool:
    """Conservative scope overlap rule (see docs/DEPENDENCY_GRAPH_V1.md)."""
    if scope_a is None or scope_b is None:
        return True
    if scope_a["domain"] != scope_b["domain"]:
        return False
    if not scope_a["is_complete"] or not scope_b["is_complete"]:
        return True
    a_source = scope_a["source_id"]
    b_source = scope_b["source_id"]
    a_instrument = scope_a["instrument_id"]
    b_instrument = scope_b["instrument_id"]
    if a_source is not None and b_source is not None and a_source == b_source:
        return True
    if a_instrument is not None and b_instrument is not None and a_instrument == b_instrument:
        return True
    if (a_source is None and a_instrument is None) or (
        b_source is None and b_instrument is None
    ):
        return True
    return False


def _topological_order(nodes: Mapping[str, Any], edges: list[dict[str, Any]]) -> list[str]:
    indegree = {node_id: 0 for node_id in nodes}
    adjacency: dict[str, list[str]] = {node_id: [] for node_id in nodes}
    for edge in edges:
        adjacency[edge["upstream"]].append(edge["downstream"])
        indegree[edge["downstream"]] += 1
    ready = sorted(node_id for node_id, deg in indegree.items() if deg == 0)
    order: list[str] = []
    while ready:
        current = ready.pop(0)
        order.append(current)
        for nxt in sorted(adjacency[current]):
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                ready.append(nxt)
                ready.sort()
    if len(order) != len(nodes):
        raise ProtocolError(
            ProtocolErrorCode.LEDGER_CORRUPT,
            "Dependency graph contains a cycle",
        )
    return order


def _supersedes_ancestors(nodes: Mapping[str, dict[str, Any]]) -> dict[str, set[str]]:
    ancestors: dict[str, set[str]] = {}
    for node_id in nodes:
        seen: set[str] = set()
        current = nodes[node_id].get("supersedes")
        guard = 0
        while current is not None and current not in seen and guard <= len(nodes):
            seen.add(current)
            ancestors_prev = nodes.get(current)
            current = ancestors_prev.get("supersedes") if ancestors_prev is not None else None
            guard += 1
        ancestors[node_id] = seen
    return ancestors


def compute_graph_snapshot(state: Mapping[str, Any]) -> dict[str, Any]:
    """Compute the deterministic full graph snapshot from a raw reducer state."""
    nodes: dict[str, dict[str, Any]] = state["nodes"]
    edges: list[dict[str, Any]] = state["edges"]
    cursor = int(state.get("cursor", 0))

    incoming_verified: dict[str, bool] = {node_id: False for node_id in nodes}
    propagating_incoming: dict[str, list[dict[str, Any]]] = {
        node_id: [] for node_id in nodes
    }
    propagating_outgoing: dict[str, list[dict[str, Any]]] = {
        node_id: [] for node_id in nodes
    }
    for edge in edges:
        if edge["kind"] == "verified":
            incoming_verified[edge["downstream"]] = True
        if edge["kind"] in PROPAGATING_EDGE_KINDS:
            propagating_incoming[edge["downstream"]].append(edge)
            propagating_outgoing[edge["upstream"]].append(edge)

    coverage_gaps: dict[str, list[str]] = {}
    for node_id, node in nodes.items():
        gaps: list[str] = []
        scope = node["scope"]
        if scope is None:
            gaps.append("missing_scope")
        elif not scope["is_complete"]:
            gaps.append("incomplete_scope")
        if node["kind"] != "evidence" and not incoming_verified[node_id]:
            gaps.append("missing_reliable_dependency")
        coverage_gaps[node_id] = sorted(gaps)

    topo_order = _topological_order(nodes, edges)
    supersedes_ancestors = _supersedes_ancestors(nodes)
    invalid_nodes = sorted(
        node_id
        for node_id, node in nodes.items()
        if node["validity"] in INVALIDATING_VALIDITIES
    )

    reasons_by_node: dict[str, list[dict[str, Any]]] = {node_id: [] for node_id in nodes}

    for upstream_id in invalid_nodes:
        upstream = nodes[upstream_id]
        status = upstream["validity"]
        upstream_seq = int(upstream["validity_seq"])
        reason_kind = REASON_KIND_BY_VALIDITY[status]

        # 1) Dependency propagation through declared/verified edges, archived nodes included.
        reachable: set[str] = set()
        stack = [upstream_id]
        while stack:
            current = stack.pop()
            for edge in propagating_outgoing[current]:
                nxt = edge["downstream"]
                if nxt not in reachable:
                    reachable.add(nxt)
                    stack.append(nxt)
        path_edge_max: dict[str, int] = {upstream_id: 0}
        for node_id in topo_order:
            if node_id == upstream_id or node_id not in reachable:
                continue
            best: int | None = None
            for edge in propagating_incoming[node_id]:
                pred = edge["upstream"]
                if pred in path_edge_max:
                    candidate = max(path_edge_max[pred], int(edge["seq"]))
                    if best is None or candidate > best:
                        best = candidate
            if best is not None:
                path_edge_max[node_id] = best
        for downstream_id in sorted(reachable):
            if downstream_id == upstream_id or downstream_id not in path_edge_max:
                continue
            causal_seq = max(upstream_seq, path_edge_max[downstream_id])
            reasons_by_node[downstream_id].append(
                {
                    "kind": reason_kind,
                    "upstream": upstream_id,
                    "seq": causal_seq,
                    "via": "dependency",
                    "cause_status": status,
                }
            )

        # 2) Conservative scope expansion for coverage-deficient nodes.
        for downstream_id, downstream in nodes.items():
            if downstream_id == upstream_id:
                continue
            if not coverage_gaps[downstream_id]:
                continue
            if not scopes_overlap(downstream["scope"], upstream["scope"]):
                continue
            insulated = False
            if coverage_gaps[downstream_id] == ["missing_reliable_dependency"]:
                for edge in propagating_incoming[downstream_id]:
                    source_id = edge["upstream"]
                    source_node = nodes[source_id]
                    if (
                        source_node["validity"] == "valid"
                        and upstream_id in supersedes_ancestors[source_id]
                    ):
                        insulated = True
                        break
            if insulated:
                continue
            causal_seq = max(
                upstream_seq,
                int(upstream["scope_seq"]),
                int(downstream["scope_seq"]),
            )
            reasons_by_node[downstream_id].append(
                {
                    "kind": "coverage_gap",
                    "upstream": upstream_id,
                    "seq": causal_seq,
                    "via": "scope",
                    "cause_status": status,
                }
            )

    snapshot_nodes: dict[str, dict[str, Any]] = {}
    for node_id in sorted(nodes):
        node = nodes[node_id]
        confirmed_seq = int(node["confirmed_seq"])
        deduped: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        for reason in reasons_by_node[node_id]:
            if int(reason["seq"]) <= confirmed_seq:
                continue
            identity = (
                reason["kind"],
                reason["upstream"],
                reason["via"],
                reason["cause_status"],
            )
            existing = deduped.get(identity)
            if existing is None or int(reason["seq"]) > int(existing["seq"]):
                deduped[identity] = reason
        ordered_reasons = sorted(
            deduped.values(),
            key=lambda r: (int(r["seq"]), r["kind"], r["upstream"], r["via"], r["cause_status"]),
        )
        snapshot_nodes[node_id] = {
            "node_id": node_id,
            "kind": node["kind"],
            "visibility": node["visibility"],
            "validity": node["validity"],
            "scope": copy.deepcopy(node["scope"]),
            "supersedes": node["supersedes"],
            "superseded_by": list(node["superseded_by"]),
            "needs_recheck": bool(ordered_reasons),
            "recheck_reasons": ordered_reasons,
            "coverage_gaps": list(coverage_gaps[node_id]),
            "confirmed_seq": confirmed_seq,
            "validity_seq": int(node["validity_seq"]),
            "scope_seq": int(node["scope_seq"]),
            "created_seq": int(node["created_seq"]),
            "validity_history": [dict(item) for item in node["validity_history"]],
        }

    snapshot_edges = sorted(
        (
            {
                "upstream": edge["upstream"],
                "downstream": edge["downstream"],
                "kind": edge["kind"],
                "seq": int(edge["seq"]),
            }
            for edge in edges
        ),
        key=lambda e: (e["upstream"], e["downstream"], e["kind"]),
    )
    default_visible_nodes = sorted(
        node_id for node_id, node in nodes.items() if node["visibility"] == "active"
    )
    recheck_nodes = sorted(
        node_id for node_id, node in snapshot_nodes.items() if node["needs_recheck"]
    )
    coverage_gap_nodes = sorted(
        node_id for node_id, node in snapshot_nodes.items() if node["coverage_gaps"]
    )
    return {
        "schema": GRAPH_SCHEMA,
        "cursor": cursor,
        "nodes": snapshot_nodes,
        "edges": snapshot_edges,
        "default_visible_nodes": default_visible_nodes,
        "recheck_nodes": recheck_nodes,
        "coverage_gap_nodes": coverage_gap_nodes,
    }


def graph_snapshot_digest(snapshot: Mapping[str, Any]) -> str:
    """Canonical SHA-256 digest of a graph snapshot."""
    text = canonical_json_str(dict(snapshot))
    return sha256_prefixed(text.encode("utf-8"))


def rebuild_graph_snapshot(
    events: Iterable[GraphEvent | Mapping[str, Any]],
    cursor: int | None = None,
) -> dict[str, Any]:
    """Replay an ordered event stream up to ``cursor`` (default: all) and return snapshot."""
    event_list = [validate_graph_event(event) for event in events]
    if cursor is None:
        cursor = len(event_list)
    cursor = _require_event_int(cursor, "cursor", minimum=0, code=ProtocolErrorCode.INVALID_VALUE)
    if cursor > len(event_list):
        raise ProtocolError(
            ProtocolErrorCode.INVALID_VALUE,
            f"cursor {cursor} is out of range for {len(event_list)} events",
            details={"cursor": cursor, "event_count": len(event_list)},
        )
    state = new_graph_state()
    for event in event_list[:cursor]:
        state = apply_graph_event(state, event)
    return compute_graph_snapshot(state)


class DependencyGraph:
    """Validated event-sourced dependency graph.

    Every write method validates and applies exactly one event atomically. A
    rejected write (for example a cycle) changes neither the event stream nor
    the current snapshot. ``query_at(cursor)`` replays the event prefix without
    touching the current state.
    """

    def __init__(self, events: Iterable[GraphEvent | Mapping[str, Any]] | None = None) -> None:
        self._state = new_graph_state()
        self._events: list[GraphEvent] = []
        if events is not None:
            self.replay(events)

    @classmethod
    def from_events(
        cls, events: Iterable[GraphEvent | Mapping[str, Any]]
    ) -> DependencyGraph:
        return cls(events)

    @property
    def cursor(self) -> int:
        return len(self._events)

    @property
    def events(self) -> tuple[GraphEvent, ...]:
        return tuple(self._events)

    def replay(self, events: Iterable[GraphEvent | Mapping[str, Any]]) -> DependencyGraph:
        """Atomically append a validated ordered event stream."""
        temp_state = copy.deepcopy(self._state)
        temp_events = list(self._events)
        for raw_event in events:
            validated = validate_graph_event(raw_event)
            temp_state = apply_graph_event(temp_state, validated)
            temp_events.append(validated)
        self._state = temp_state
        self._events = temp_events
        return self

    def _append(self, kind: str, payload: dict[str, Any]) -> GraphEvent:
        seq = len(self._events) + 1
        event = validate_graph_event(GraphEvent(seq=seq, kind=kind, payload=payload))
        new_state = apply_graph_event(self._state, event)
        self._state = new_state
        self._events.append(event)
        return event

    def add_node(
        self,
        node_id: str,
        *,
        kind: str = "evidence",
        scope: SourceScope | Mapping[str, Any] | None = None,
        validity: str = "valid",
    ) -> GraphEvent:
        return self._append(
            "node_added",
            {
                "node_id": node_id,
                "kind": kind,
                "scope": normalize_scope(scope),
                "validity": validity,
            },
        )

    def set_scope(
        self, node_id: str, scope: SourceScope | Mapping[str, Any] | None
    ) -> GraphEvent:
        return self._append(
            "scope_set",
            {"node_id": node_id, "scope": normalize_scope(scope)},
        )

    def add_edge(self, upstream: str, downstream: str, edge_kind: str) -> GraphEvent:
        return self._append(
            "edge_added",
            {"upstream": upstream, "downstream": downstream, "kind": edge_kind},
        )

    def set_validity(self, node_id: str, validity: str) -> GraphEvent:
        return self._append(
            "validity_set",
            {"node_id": node_id, "validity": validity},
        )

    def revoke(self, node_id: str) -> GraphEvent:
        return self.set_validity(node_id, "revoked")

    def supersede(self, node_id: str, superseded_by: str) -> GraphEvent:
        return self._append(
            "node_superseded",
            {"node_id": node_id, "superseded_by": superseded_by},
        )

    def archive(self, node_id: str) -> GraphEvent:
        return self._append("node_archived", {"node_id": node_id})

    def unarchive(self, node_id: str) -> GraphEvent:
        return self._append("node_unarchived", {"node_id": node_id})

    def confirm(self, node_id: str) -> GraphEvent:
        return self._append("node_confirmed", {"node_id": node_id})

    def snapshot(self) -> dict[str, Any]:
        return compute_graph_snapshot(self._state)

    def digest(self) -> str:
        return graph_snapshot_digest(self.snapshot())

    def query_at(self, cursor: int) -> dict[str, Any]:
        cursor_value = _require_event_int(
            cursor, "cursor", minimum=0, code=ProtocolErrorCode.INVALID_VALUE
        )
        if cursor_value > len(self._events):
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                f"cursor {cursor_value} is out of range for {len(self._events)} events",
                details={"cursor": cursor_value, "event_count": len(self._events)},
            )
        if cursor_value == len(self._events):
            return self.snapshot()
        state = new_graph_state()
        for event in self._events[:cursor_value]:
            state = apply_graph_event(state, event)
        return compute_graph_snapshot(state)

    def query_at_digest(self, cursor: int) -> str:
        return graph_snapshot_digest(self.query_at(cursor))

    def get_node(self, node_id: str) -> dict[str, Any]:
        nodes = self.snapshot()["nodes"]
        if node_id not in nodes:
            raise ProtocolError(
                ProtocolErrorCode.UNKNOWN_NODE,
                f"Unknown node: {node_id!r}",
                details={"node_id": node_id},
            )
        return nodes[node_id]

    def visible_nodes(self) -> list[str]:
        return list(self.snapshot()["default_visible_nodes"])

    def recheck_nodes(self) -> list[str]:
        return list(self.snapshot()["recheck_nodes"])


# ---------------------------------------------------------------------------
# P1.1 ledger adapter
# ---------------------------------------------------------------------------


def encode_graph_event_for_ledger(event: GraphEvent | Mapping[str, Any]) -> dict[str, Any]:
    """Return a JSON payload to pass as ``record_receipt(payload=...)``."""
    validated = validate_graph_event(event)
    return {
        "graph_event_schema": GRAPH_EVENT_SCHEMA,
        "graph_event": validated.to_dict(),
    }


def decode_graph_event_from_ledger(ledger_event: LedgerEvent) -> GraphEvent | None:
    """Extract a graph event from a P1.1 ledger Event, or None for unrelated events."""
    payload = ledger_event.payload
    if not isinstance(payload, dict):
        return None
    request_payload = payload.get("request_payload")
    if not isinstance(request_payload, dict):
        return None
    schema = request_payload.get("graph_event_schema")
    if schema is None:
        return None
    if schema != GRAPH_EVENT_SCHEMA:
        raise _event_error(
            f"Unsupported graph_event_schema: {schema!r}",
            details={"graph_event_schema": schema},
        )
    raw = request_payload.get("graph_event")
    if not isinstance(raw, dict):
        raise _event_error("Ledger graph event payload is missing graph_event object")
    return validate_graph_event(raw)


def graph_from_ledger_events(ledger_events: Iterable[LedgerEvent]) -> DependencyGraph:
    """Rebuild a DependencyGraph from P1.1 ledger or outbox Event objects."""
    graph_events: list[GraphEvent] = []
    for ledger_event in ledger_events:
        graph_event = decode_graph_event_from_ledger(ledger_event)
        if graph_event is not None:
            graph_events.append(graph_event)
    return DependencyGraph.from_events(graph_events)


__all__ = [
    "COVERAGE_GAP_CODES",
    "EDGE_KINDS",
    "GRAPH_EVENT_KINDS",
    "GRAPH_EVENT_SCHEMA",
    "GRAPH_SCHEMA",
    "INVALIDATING_VALIDITIES",
    "PROPAGATING_EDGE_KINDS",
    "REASON_KIND_BY_VALIDITY",
    "VALIDITIES",
    "VALIDITY_SETTABLE",
    "VISIBILITIES",
    "DependencyGraph",
    "GraphEvent",
    "SourceScope",
    "apply_graph_event",
    "compute_graph_snapshot",
    "decode_graph_event_from_ledger",
    "encode_graph_event_for_ledger",
    "graph_from_ledger_events",
    "graph_snapshot_digest",
    "new_graph_state",
    "normalize_scope",
    "rebuild_graph_snapshot",
    "scopes_overlap",
    "validate_graph_event",
]
