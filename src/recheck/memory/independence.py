"""Domain-independent, conservative recheck evaluation over memory events.

This module implements the authoritative Recheck semantics for the P4.1 memory
model. It is deliberately independent of dagmem and of the projector/arms:

- verified dependency edges propagate invalidation transitively (archived
  intermediate nodes remain traversable);
- declared/model-proposed edges and observed/native outputs are advisory only
  and can never shrink the independent recheck range;
- a node with a coverage gap (non-evidence without a verified incoming edge,
  incomplete scope, or missing scope) conservatively expands recheck to
  same-scope invalidating records (``coverage_gap`` reasons);
- confirmation clears causes with ``seq <= confirm_seq``; a later revocation
  re-triggers recheck;
- visibility (active/archived) is maintained independently of validity and
  recheck state.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from recheck.core.graph import normalize_scope, scopes_overlap
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode

from recheck.memory.schema import MemoryEvent, WRITE_EVENT_KINDS

REASON_KIND_BY_VALIDITY = {
    "revoked": "upstream_revoked",
    "superseded": "upstream_superseded",
}
COVERAGE_GAP_CODES = ("incomplete_scope", "missing_reliable_dependency", "missing_scope")


def _err(message: str, **details: Any) -> ProtocolError:
    return ProtocolError(ProtocolErrorCode.MEMORY_EVENT_INVALID, message, details=details or None)


@dataclass(frozen=True)
class IndependentState:
    records: dict[str, dict[str, Any]]
    recheck_reasons: dict[str, list[dict[str, Any]]]
    recheck_set: tuple[str, ...]
    active_records: tuple[str, ...]
    archived_records: tuple[str, ...]
    edges: tuple[dict[str, Any], ...]

    def to_snapshot(self) -> dict[str, Any]:
        return {
            "records": copy.deepcopy(self.records),
            "recheck_reasons": copy.deepcopy(self.recheck_reasons),
            "recheck_set": list(self.recheck_set),
            "active_records": list(self.active_records),
            "archived_records": list(self.archived_records),
            "edges": [dict(edge) for edge in self.edges],
        }


def evaluate_independent_state(events: Iterable[MemoryEvent]) -> IndependentState:
    """Evaluate verified propagation, scope expansion and orthogonality."""
    ordered = sorted(events, key=lambda item: item.seq)
    seen_seqs: set[int] = set()
    records: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []

    for event in ordered:
        if event.seq in seen_seqs:
            raise _err(f"Duplicate memory event seq {event.seq}")
        seen_seqs.add(event.seq)
        if event.kind in WRITE_EVENT_KINDS:
            rid = event.record_id
            assert rid is not None
            if rid in records:
                raise _err(f"Duplicate record id {rid!r}", record_id=rid, seq=event.seq)
            if event.kind == "record_superseded":
                old_id = event.supersedes
                if old_id is None or old_id not in records:
                    raise _err(
                        f"supersedes target {old_id!r} is not a known record",
                        record_id=rid,
                        seq=event.seq,
                    )
            for dep in (*event.inputs, *event.verified_inputs):
                if dep not in records:
                    raise _err(
                        f"dependency {dep!r} is not a known record",
                        record_id=rid,
                        seq=event.seq,
                    )
            records[rid] = {
                "record_id": rid,
                "record_type": event.record_type,
                "text": event.text,
                "scope": copy.deepcopy(event.scope),
                "created_seq": event.seq,
                "visibility": "active",
                "validity": "valid",
                "validity_seq": event.seq,
                "explicit": "valid",
                "supersedes": event.supersedes,
                "superseded_by": [],
                "inputs": list(event.inputs),
                "verified_inputs": list(event.verified_inputs),
                "confirmed_seq": 0,
            }
            for dep in event.inputs:
                edges.append(
                    {
                        "upstream": dep,
                        "downstream": rid,
                        "kind": "declared",
                        "seq": event.seq,
                    }
                )
            for dep in event.verified_inputs:
                edges.append(
                    {
                        "upstream": dep,
                        "downstream": rid,
                        "kind": "verified",
                        "seq": event.seq,
                    }
                )
            if event.kind == "record_superseded":
                old = records[event.supersedes]
                old["validity"] = "superseded"
                old["validity_seq"] = event.seq
                old["superseded_by"].append(rid)
            continue

        target = event.record_id
        if target is None or target not in records:
            raise _err(
                f"Unknown target record {target!r} for {event.kind}",
                record_id=target,
                seq=event.seq,
            )
        record = records[target]
        if event.kind == "record_revoked":
            record["validity"] = "revoked"
            record["validity_seq"] = event.seq
            record["explicit"] = "revoked"
        elif event.kind == "record_confirmed":
            record["confirmed_seq"] = event.seq
            record["explicit"] = "confirmed"
        elif event.kind == "record_archived":
            record["visibility"] = "archived"
        elif event.kind == "record_unarchived":
            record["visibility"] = "active"

    # Static coverage gaps and verified incoming edges.
    incoming_verified: dict[str, bool] = {rid: False for rid in records}
    verified_out: dict[str, list[dict[str, Any]]] = {rid: [] for rid in records}
    for edge in edges:
        if edge["kind"] == "verified":
            incoming_verified[edge["downstream"]] = True
            verified_out[edge["upstream"]].append(edge)
    coverage_gaps: dict[str, list[str]] = {}
    for rid, record in records.items():
        gaps: list[str] = []
        scope = record["scope"]
        if scope is None:
            gaps.append("missing_scope")
        elif not scope["is_complete"]:
            gaps.append("incomplete_scope")
        if record["record_type"] != "evidence" and not incoming_verified[rid]:
            gaps.append("missing_reliable_dependency")
        coverage_gaps[rid] = sorted(gaps)
        record["coverage_gaps"] = list(coverage_gaps[rid])

    reasons_by_node: dict[str, list[dict[str, Any]]] = {rid: [] for rid in records}
    creation_order = sorted(records, key=lambda item: (records[item]["created_seq"], item))
    invalidators = sorted(
        (rid for rid, rec in records.items() if rec["validity"] in REASON_KIND_BY_VALIDITY),
        key=lambda item: (records[item]["validity_seq"], item),
    )

    for upstream_id in invalidators:
        upstream = records[upstream_id]
        status = upstream["validity"]
        upstream_seq = int(upstream["validity_seq"])
        reason_kind = REASON_KIND_BY_VALIDITY[status]

        # 1) Transitive propagation through verified edges only. Declared edges
        # are model/memory claims and cannot establish required recheck.
        path_seq: dict[str, int] = {upstream_id: upstream_seq}
        for rid in creation_order:
            if rid == upstream_id:
                continue
            best: int | None = None
            for edge in edges:
                if edge["kind"] != "verified" or edge["downstream"] != rid:
                    continue
                pred = edge["upstream"]
                if pred in path_seq:
                    candidate = max(path_seq[pred], int(edge["seq"]))
                    if best is None or candidate > best:
                        best = candidate
            if best is not None:
                path_seq[rid] = best
        for downstream_id, causal_seq in path_seq.items():
            if downstream_id == upstream_id:
                continue
            if causal_seq <= int(records[downstream_id]["confirmed_seq"]):
                continue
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
        for downstream_id, downstream in records.items():
            if downstream_id == upstream_id:
                continue
            if not coverage_gaps[downstream_id]:
                continue
            if not scopes_overlap(downstream["scope"], upstream["scope"]):
                continue
            causal_seq = max(upstream_seq, int(downstream["created_seq"]))
            if causal_seq <= int(downstream["confirmed_seq"]):
                continue
            reasons_by_node[downstream_id].append(
                {
                    "kind": "coverage_gap",
                    "upstream": upstream_id,
                    "seq": causal_seq,
                    "via": "scope",
                    "cause_status": status,
                }
            )

    final_reasons: dict[str, list[dict[str, Any]]] = {}
    for rid in sorted(records):
        deduped: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        for reason in reasons_by_node[rid]:
            identity = (
                reason["kind"],
                reason["upstream"],
                reason["via"],
                reason["cause_status"],
            )
            existing = deduped.get(identity)
            if existing is None or int(reason["seq"]) > int(existing["seq"]):
                deduped[identity] = reason
        final_reasons[rid] = sorted(
            deduped.values(),
            key=lambda r: (int(r["seq"]), r["kind"], r["upstream"], r["via"], r["cause_status"]),
        )

    for rid, record in records.items():
        record["needs_recheck"] = bool(final_reasons[rid])
        record["recheck_reasons"] = copy.deepcopy(final_reasons[rid])

    recheck_set = tuple(sorted(rid for rid in records if final_reasons[rid]))
    active = tuple(sorted(rid for rid, rec in records.items() if rec["visibility"] == "active"))
    archived = tuple(sorted(rid for rid, rec in records.items() if rec["visibility"] == "archived"))
    return IndependentState(
        records=records,
        recheck_reasons=final_reasons,
        recheck_set=recheck_set,
        active_records=active,
        archived_records=archived,
        edges=tuple(sorted(edges, key=lambda e: (e["upstream"], e["downstream"], e["kind"]))),
    )


def independent_required_rechecks(events: Iterable[MemoryEvent]) -> set[str]:
    return set(evaluate_independent_state(events).recheck_set)


def validate_scope(scope: Mapping[str, Any] | None) -> dict[str, Any] | None:
    return normalize_scope(scope)


__all__ = [
    "COVERAGE_GAP_CODES",
    "IndependentState",
    "REASON_KIND_BY_VALIDITY",
    "evaluate_independent_state",
    "independent_required_rechecks",
    "validate_scope",
]
