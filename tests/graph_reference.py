"""Independent naive reference model and fixed-seed graph generator for P1.2.

This module deliberately shares NO propagation, indexing, or snapshot code with
``recheck.core.graph``. It replays event history into plain dictionaries and
recomputes every node from scratch using brute-force path enumeration. It is
used only by tests and evidence scripts.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
from typing import Any, Iterable

REFERENCE_GRAPH_SCHEMA = "recheck-dependency-graph-v1"
REFERENCE_INCREMENTAL_VALIDITIES = {
    "revoked",
    "superseded",
    "insufficient_evidence",
    "refuted",
    "checker_error",
    "uncovered",
}
REFERENCE_REASON_BY_STATUS = {
    "revoked": "upstream_revoked",
    "superseded": "upstream_superseded",
    "insufficient_evidence": "upstream_insufficient_evidence",
    "refuted": "upstream_refuted",
    "checker_error": "upstream_checker_error",
    "uncovered": "upstream_uncovered",
}


def _reference_canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def reference_digest(snapshot: dict[str, Any]) -> str:
    return "sha256:" + hashlib.sha256(
        _reference_canonical_json(snapshot).encode("utf-8")
    ).hexdigest()


def _reference_overlap(a: dict[str, Any] | None, b: dict[str, Any] | None) -> bool:
    if a is None or b is None:
        return True
    if a["domain"] != b["domain"]:
        return False
    if a["is_complete"] is False or b["is_complete"] is False:
        return True
    if a["source_id"] is not None and b["source_id"] == a["source_id"]:
        return True
    if a["instrument_id"] is not None and b["instrument_id"] == a["instrument_id"]:
        return True
    a_has_key = a["source_id"] is not None or a["instrument_id"] is not None
    b_has_key = b["source_id"] is not None or b["instrument_id"] is not None
    if not a_has_key or not b_has_key:
        return True
    return False


def _replay_raw(events: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    nodes: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []
    for expected_seq, raw_event in enumerate(events, start=1):
        seq = raw_event["seq"]
        if seq != expected_seq:
            raise AssertionError(f"reference received non-contiguous seq {seq} vs {expected_seq}")
        kind = raw_event["kind"]
        payload = raw_event["payload"]
        if kind == "node_added":
            node_id = payload["node_id"]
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
            nodes[payload["node_id"]]["visibility"] = "archived"
        elif kind == "node_unarchived":
            nodes[payload["node_id"]]["visibility"] = "active"
        elif kind == "scope_set":
            node = nodes[payload["node_id"]]
            node["scope"] = copy.deepcopy(payload["scope"])
            node["scope_seq"] = seq
        elif kind == "validity_set":
            node = nodes[payload["node_id"]]
            node["validity"] = payload["validity"]
            node["validity_seq"] = seq
            node["validity_history"].append({"seq": seq, "validity": payload["validity"]})
        elif kind == "node_superseded":
            old = nodes[payload["node_id"]]
            new = nodes[payload["superseded_by"]]
            old["validity"] = "superseded"
            old["validity_seq"] = seq
            old["validity_history"].append({"seq": seq, "validity": "superseded"})
            old["superseded_by"].append(payload["superseded_by"])
            new["supersedes"] = payload["node_id"]
        elif kind == "node_confirmed":
            nodes[payload["node_id"]]["confirmed_seq"] = seq
        elif kind == "edge_added":
            edges.append(
                {
                    "upstream": payload["upstream"],
                    "downstream": payload["downstream"],
                    "kind": payload["kind"],
                    "seq": seq,
                }
            )
        else:
            raise AssertionError(f"reference received unknown event kind {kind}")
    return nodes, edges


def _supersedes_chain_reaches(nodes: dict[str, dict[str, Any]], newer: str, older: str) -> bool:
    seen: set[str] = set()
    cursor = nodes[newer]["supersedes"]
    while cursor is not None:
        if cursor == older:
            return True
        if cursor in seen:
            return False
        seen.add(cursor)
        cursor = nodes[cursor]["supersedes"]
    return False


def _all_path_edge_max(
    start: str, adjacency: dict[str, list[dict[str, Any]]]
) -> dict[str, int]:
    """Brute-force enumerate every simple path; record maximum edge seq per node."""
    best: dict[str, int] = {}

    def walk(node: str, current_max: int, path_nodes: tuple[str, ...]) -> None:
        for edge in adjacency.get(node, []):
            nxt = edge["downstream"]
            if nxt in path_nodes:
                continue
            value = edge["seq"] if edge["seq"] > current_max else current_max
            if nxt not in best or value > best[nxt]:
                best[nxt] = value
            walk(nxt, value, path_nodes + (nxt,))

    walk(start, 0, (start,))
    return best


def reference_snapshot(
    events: Iterable[dict[str, Any]], cursor: int | None = None
) -> dict[str, Any]:
    """Naively replay events and recompute the full snapshot from scratch."""
    event_list = [copy.deepcopy(dict(event)) for event in events]
    if cursor is None:
        cursor = len(event_list)
    if not isinstance(cursor, int) or isinstance(cursor, bool) or cursor < 0 or cursor > len(event_list):
        raise ValueError("invalid cursor")
    prefix = event_list[:cursor]
    nodes, edges = _replay_raw(prefix)

    incoming_verified: dict[str, bool] = {}
    adjacency: dict[str, list[dict[str, Any]]] = {}
    incoming_prop: dict[str, list[dict[str, Any]]] = {}
    for node_id in nodes:
        incoming_verified[node_id] = False
        adjacency[node_id] = []
        incoming_prop[node_id] = []
    for edge in edges:
        if edge["kind"] == "verified":
            incoming_verified[edge["downstream"]] = True
        if edge["kind"] in ("declared", "verified"):
            adjacency[edge["upstream"]].append(edge)
            incoming_prop[edge["downstream"]].append(edge)

    gaps: dict[str, list[str]] = {}
    for node_id, node in nodes.items():
        found: list[str] = []
        if node["scope"] is None:
            found.append("missing_scope")
        elif node["scope"].get("is_complete", True) is False:
            found.append("incomplete_scope")
        if node["kind"] != "evidence" and not incoming_verified[node_id]:
            found.append("missing_reliable_dependency")
        gaps[node_id] = sorted(found)

    reasons: dict[str, list[dict[str, Any]]] = {node_id: [] for node_id in nodes}
    for upstream_id, upstream in nodes.items():
        status = upstream["validity"]
        if status not in REFERENCE_INCREMENTAL_VALIDITIES:
            continue
        upstream_seq = upstream["validity_seq"]
        reason_kind = REFERENCE_REASON_BY_STATUS[status]

        path_best = _all_path_edge_max(upstream_id, adjacency)
        for downstream_id, edge_max in path_best.items():
            causal = upstream_seq if upstream_seq >= edge_max else edge_max
            reasons[downstream_id].append(
                {
                    "kind": reason_kind,
                    "upstream": upstream_id,
                    "seq": causal,
                    "via": "dependency",
                    "cause_status": status,
                }
            )

        for downstream_id, downstream in nodes.items():
            if downstream_id == upstream_id:
                continue
            if not gaps[downstream_id]:
                continue
            if not _reference_overlap(downstream["scope"], upstream["scope"]):
                continue
            insulated = False
            if gaps[downstream_id] == ["missing_reliable_dependency"]:
                for edge in incoming_prop[downstream_id]:
                    newer_id = edge["upstream"]
                    if nodes[newer_id]["validity"] != "valid":
                        continue
                    if _supersedes_chain_reaches(nodes, newer_id, upstream_id):
                        insulated = True
                        break
            if insulated:
                continue
            downstream_scope_seq = downstream["scope_seq"]
            upstream_scope_seq = upstream["scope_seq"]
            causal = upstream_seq
            if upstream_scope_seq > causal:
                causal = upstream_scope_seq
            if downstream_scope_seq > causal:
                causal = downstream_scope_seq
            reasons[downstream_id].append(
                {
                    "kind": "coverage_gap",
                    "upstream": upstream_id,
                    "seq": causal,
                    "via": "scope",
                    "cause_status": status,
                }
            )

    snapshot_nodes: dict[str, dict[str, Any]] = {}
    for node_id in sorted(nodes):
        node = nodes[node_id]
        confirmed = node["confirmed_seq"]
        unique: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        for reason in reasons[node_id]:
            if reason["seq"] <= confirmed:
                continue
            key = (reason["kind"], reason["upstream"], reason["via"], reason["cause_status"])
            if key not in unique or reason["seq"] > unique[key]["seq"]:
                unique[key] = reason
        ordered = sorted(
            unique.values(),
            key=lambda r: (r["seq"], r["kind"], r["upstream"], r["via"], r["cause_status"]),
        )
        snapshot_nodes[node_id] = {
            "node_id": node_id,
            "kind": node["kind"],
            "visibility": node["visibility"],
            "validity": node["validity"],
            "scope": copy.deepcopy(node["scope"]),
            "supersedes": node["supersedes"],
            "superseded_by": list(node["superseded_by"]),
            "needs_recheck": len(ordered) > 0,
            "recheck_reasons": ordered,
            "coverage_gaps": list(gaps[node_id]),
            "confirmed_seq": node["confirmed_seq"],
            "validity_seq": node["validity_seq"],
            "scope_seq": node["scope_seq"],
            "created_seq": node["created_seq"],
            "validity_history": [dict(item) for item in node["validity_history"]],
        }

    snapshot_edges = sorted(
        [
            {
                "upstream": edge["upstream"],
                "downstream": edge["downstream"],
                "kind": edge["kind"],
                "seq": edge["seq"],
            }
            for edge in edges
        ],
        key=lambda e: (e["upstream"], e["downstream"], e["kind"]),
    )
    return {
        "schema": REFERENCE_GRAPH_SCHEMA,
        "cursor": len(prefix),
        "nodes": snapshot_nodes,
        "edges": snapshot_edges,
        "default_visible_nodes": sorted(
            node_id for node_id, node in nodes.items() if node["visibility"] == "active"
        ),
        "recheck_nodes": sorted(
            node_id for node_id, node in snapshot_nodes.items() if node["needs_recheck"]
        ),
        "coverage_gap_nodes": sorted(
            node_id for node_id, node in snapshot_nodes.items() if node["coverage_gaps"]
        ),
    }


# ---------------------------------------------------------------------------
# Fixed-seed random graph generator (emits valid event scripts)
# ---------------------------------------------------------------------------

_SCOPE_POOL: list[dict[str, Any] | None] = [
    {
        "domain": "materials",
        "source_id": "srcA",
        "instrument_id": "inst1",
        "is_complete": True,
    },
    {
        "domain": "materials",
        "source_id": "srcB",
        "instrument_id": "inst1",
        "is_complete": True,
    },
    {
        "domain": "materials",
        "source_id": "srcC",
        "instrument_id": "inst2",
        "is_complete": True,
    },
    {
        "domain": "software",
        "source_id": "modA",
        "instrument_id": None,
        "is_complete": True,
    },
    {
        "domain": "software",
        "source_id": "modB",
        "instrument_id": "tool1",
        "is_complete": True,
    },
    {
        "domain": "materials",
        "source_id": "srcA",
        "instrument_id": None,
        "is_complete": False,
    },
    {
        "domain": "materials",
        "source_id": None,
        "instrument_id": None,
        "is_complete": False,
    },
    None,
]

_EDGE_KINDS = ("observed", "declared", "verified")
_INVALID_VALUES = ("revoked", "insufficient_evidence", "refuted", "checker_error", "uncovered")


def generate_graph_events(index: int, *, seed: int = 20261216) -> list[dict[str, Any]]:
    """Deterministically generate one valid random graph event script."""
    rng = random.Random(seed * 1_000_003 + index)
    events: list[dict[str, Any]] = []

    def emit(kind: str, payload: dict[str, Any]) -> None:
        events.append({"seq": len(events) + 1, "kind": kind, "payload": copy.deepcopy(payload)})

    n_nodes = rng.randint(5, 8)
    node_ids = [f"n{i}" for i in range(n_nodes)]
    scope_by_node: dict[str, dict[str, Any] | None] = {}
    kind_by_node: dict[str, str] = {}

    for position, node_id in enumerate(node_ids):
        if position == 0:
            node_kind = "evidence"
        else:
            node_kind = rng.choices(("evidence", "claim"), weights=(0.4, 0.6))[0]
        kind_by_node[node_id] = node_kind
        if position == 1 and rng.random() < 0.55:
            scope = copy.deepcopy(rng.choice(_SCOPE_POOL[5:]))
        else:
            scope = copy.deepcopy(rng.choice(_SCOPE_POOL))
        scope_by_node[node_id] = scope
        initial_validity = "valid"
        if rng.random() < 0.07:
            initial_validity = rng.choice(_INVALID_VALUES)
        emit(
            "node_added",
            {
                "node_id": node_id,
                "kind": node_kind,
                "scope": scope,
                "validity": initial_validity,
            },
        )

    pair_kind: dict[tuple[str, str], str] = {}
    for u_idx, d_idx in ((0, 1), (0, 2), (1, 3), (2, 3)):
        if u_idx < n_nodes and d_idx < n_nodes:
            pair_kind[(node_ids[u_idx], node_ids[d_idx])] = rng.choice(_EDGE_KINDS)
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            pair = (node_ids[i], node_ids[j])
            if pair in pair_kind:
                continue
            if rng.random() < 0.16:
                pair_kind[pair] = rng.choices(_EDGE_KINDS, weights=(0.25, 0.35, 0.4))[0]
    pair_list = sorted(pair_kind)
    if len(pair_list) >= 3:
        for required_kind in ("observed", "declared", "verified"):
            present_kinds = [pair_kind[pair] for pair in pair_list]
            if required_kind in present_kinds:
                continue
            counts = {kind: present_kinds.count(kind) for kind in set(present_kinds)}
            replaceable = [
                pair for pair in pair_list if counts[pair_kind[pair]] > 1
            ]
            if replaceable:
                pair_kind[replaceable[0]] = required_kind
    edge_order = list(pair_list)
    rng.shuffle(edge_order)
    for upstream_id, downstream_id in edge_order:
        emit(
            "edge_added",
            {
                "upstream": upstream_id,
                "downstream": downstream_id,
                "kind": pair_kind[(upstream_id, downstream_id)],
            },
        )

    archived: set[str] = set()
    superseded_by_count: dict[str, int] = {node_id: 0 for node_id in node_ids}
    supersedes_target: dict[str, str | None] = {node_id: None for node_id in node_ids}
    creation_order = list(node_ids)
    edge_pairs = set(pair_kind.keys())

    if n_nodes >= 4 and rng.random() < 0.78:
        emit("node_archived", {"node_id": node_ids[1]})
        archived.add(node_ids[1])
        if rng.random() < 0.8:
            emit("validity_set", {"node_id": node_ids[0], "validity": "revoked"})
    if rng.random() < 0.45:
        extra = rng.choice(node_ids)
        if extra not in archived:
            emit("node_archived", {"node_id": extra})
            archived.add(extra)

    if rng.random() < 0.68:
        eligible_old = [nid for nid in creation_order if superseded_by_count[nid] == 0]
        eligible_new = [nid for nid in creation_order if supersedes_target[nid] is None]
        def _would_cycle(old_id: str, new_id: str) -> bool:
            cursor = supersedes_target.get(old_id)
            seen: set[str] = set()
            while cursor is not None and cursor not in seen:
                if cursor == new_id:
                    return True
                seen.add(cursor)
                cursor = supersedes_target.get(cursor)
            return False

        pairs = [
            (o, n)
            for o in eligible_old
            for n in eligible_new
            if o != n and not _would_cycle(o, n)
        ]
        if pairs:
            same_domain = []
            for old_id, new_id in pairs:
                old_scope = scope_by_node.get(old_id)
                new_scope = scope_by_node.get(new_id)
                if old_scope is None or new_scope is None or old_scope["domain"] == new_scope["domain"]:
                    same_domain.append((old_id, new_id))
            old_id, new_id = rng.choice(same_domain or pairs)
            emit("node_superseded", {"node_id": old_id, "superseded_by": new_id})
            superseded_by_count[old_id] += 1
            supersedes_target[new_id] = old_id
            if rng.random() < 0.25:
                eligible_old2 = [nid for nid in creation_order if superseded_by_count[nid] == 0]
                eligible_new2 = [nid for nid in creation_order if supersedes_target[nid] is None]
                pairs2 = [
                    (o, n)
                    for o in eligible_old2
                    for n in eligible_new2
                    if o != n and not _would_cycle(o, n)
                ]
                if pairs2:
                    old2, new2 = rng.choice(pairs2)
                    emit("node_superseded", {"node_id": old2, "superseded_by": new2})
                    superseded_by_count[old2] += 1
                    supersedes_target[new2] = old2
            if rng.random() < 0.65:
                new_claim_id = f"x{len(creation_order)}"
                new_claim_scope = copy.deepcopy(scope_by_node.get(old_id))
                scope_by_node[new_claim_id] = new_claim_scope
                kind_by_node[new_claim_id] = "claim"
                superseded_by_count[new_claim_id] = 0
                supersedes_target[new_claim_id] = None
                emit(
                    "node_added",
                    {
                        "node_id": new_claim_id,
                        "kind": "claim",
                        "scope": new_claim_scope,
                        "validity": "valid",
                    },
                )
                creation_order.append(new_claim_id)
                ref_kind = rng.choice(("declared", "declared", "verified"))
                emit(
                    "edge_added",
                    {
                        "upstream": new_id,
                        "downstream": new_claim_id,
                        "kind": ref_kind,
                    },
                )
                edge_pairs.add((new_id, new_claim_id))
                pair_kind[(new_id, new_claim_id)] = ref_kind

    if rng.random() < 0.45:
        upstream_choice = rng.choice(creation_order)
        emit("validity_set", {"node_id": upstream_choice, "validity": "revoked"})
        for _ in range(rng.randint(1, 2)):
            emit("node_confirmed", {"node_id": rng.choice(creation_order)})
        emit("validity_set", {"node_id": upstream_choice, "validity": "revoked"})

    for _ in range(rng.randint(5, 8)):
        operation = rng.choice(
            (
                "validity",
                "validity",
                "confirm",
                "archive",
                "unarchive",
                "scope",
                "edge",
                "revoke_confirm_revoke",
            )
        )
        if operation == "validity":
            node_id = rng.choice(creation_order)
            validity = rng.choices(
                ("valid", "revoked", "refuted", "checker_error", "insufficient_evidence", "uncovered"),
                weights=(0.15, 0.35, 0.12, 0.12, 0.13, 0.13),
            )[0]
            emit("validity_set", {"node_id": node_id, "validity": validity})
        elif operation == "confirm":
            emit("node_confirmed", {"node_id": rng.choice(creation_order)})
        elif operation == "archive":
            node_id = rng.choice(creation_order)
            emit("node_archived", {"node_id": node_id})
            archived.add(node_id)
        elif operation == "unarchive":
            if archived:
                node_id = rng.choice(sorted(archived))
                emit("node_unarchived", {"node_id": node_id})
                archived.remove(node_id)
        elif operation == "scope":
            node_id = rng.choice(creation_order)
            scope = copy.deepcopy(rng.choice(_SCOPE_POOL))
            scope_by_node[node_id] = scope
            emit("scope_set", {"node_id": node_id, "scope": scope})
        elif operation == "edge":
            if len(creation_order) >= 2:
                for _ in range(8):
                    left, right = sorted(rng.sample(range(len(creation_order)), 2))
                    upstream_id = creation_order[left]
                    downstream_id = creation_order[right]
                    if (upstream_id, downstream_id) in edge_pairs:
                        continue
                    kind = rng.choice(_EDGE_KINDS)
                    emit(
                        "edge_added",
                        {
                            "upstream": upstream_id,
                            "downstream": downstream_id,
                            "kind": kind,
                        },
                    )
                    edge_pairs.add((upstream_id, downstream_id))
                    pair_kind[(upstream_id, downstream_id)] = kind
                    break
        elif operation == "revoke_confirm_revoke":
            node_id = rng.choice(creation_order)
            emit("validity_set", {"node_id": node_id, "validity": "revoked"})
            emit("node_confirmed", {"node_id": rng.choice(creation_order)})
            emit("validity_set", {"node_id": node_id, "validity": "revoked"})

    return events
