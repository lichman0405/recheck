"""Independent blind truth oracle for P4.1 memory ablation.

Deliberately decoupled from ``recheck.memory`` (projector, arms, evaluator) and
from ``recheck.core.graph``: it imports no Recheck module and re-derives the
required recheck set from public memory events using a naive from-scratch
implementation of the documented memory semantics:

- verified dependency edges propagate invalidation transitively (archived
  intermediate nodes included);
- declared/model-proposed edges are advisory only and never establish
  required recheck;
- coverage-deficient nodes (non-evidence without verified incoming edge,
  incomplete scope, or missing scope) conservatively expand recheck to
  overlapping-scope invalidating records;
- confirmation suppresses causes with seq <= confirmed_seq;
- visibility is independent of validity/recheck.
"""

from __future__ import annotations

from typing import Any, Iterable


def _field(event: Any, name: str, default: Any = None) -> Any:
    if isinstance(event, dict):
        return event.get(name, default)
    return getattr(event, name, default)


def _scope_overlap(a: dict[str, Any] | None, b: dict[str, Any] | None) -> bool:
    if a is None or b is None:
        return True
    if a["domain"] != b["domain"]:
        return False
    if not a["is_complete"] or not b["is_complete"]:
        return True
    comparable = 0
    for axis in ("source_id", "instrument_id"):
        left = a.get(axis)
        right = b.get(axis)
        if left is not None and right is not None:
            if left == right:
                return True
            comparable += 1
    if comparable == 0:
        return True
    return False


def reference_state(events: Iterable[Any]) -> dict[str, Any]:
    ordered = sorted(events, key=lambda item: int(_field(item, "seq")))
    records: dict[str, dict[str, Any]] = {}
    verified_edges: list[dict[str, Any]] = []
    declared_edges: list[dict[str, Any]] = []

    for event in ordered:
        seq = int(_field(event, "seq"))
        kind = _field(event, "kind")
        rid = _field(event, "record_id")
        if kind in ("record_added", "record_superseded"):
            records[rid] = {
                "record_id": rid,
                "kind": _field(event, "record_type"),
                "text": _field(event, "text"),
                "scope": _field(event, "scope"),
                "created_seq": seq,
                "visibility": "active",
                "validity": "valid",
                "validity_seq": seq,
                "explicit": "valid",
                "supersedes": _field(event, "supersedes"),
                "superseded_by": [],
                "inputs": list(_field(event, "inputs", ()) or ()),
                "verified_inputs": list(_field(event, "verified_inputs", ()) or ()),
                "confirmed_seq": 0,
            }
            for dep in _field(event, "verified_inputs", ()) or ():
                verified_edges.append(
                    {"upstream": dep, "downstream": rid, "seq": seq}
                )
            for dep in _field(event, "inputs", ()) or ():
                declared_edges.append(
                    {"upstream": dep, "downstream": rid, "seq": seq}
                )
            if kind == "record_superseded":
                old = records[_field(event, "supersedes")]
                old["validity"] = "superseded"
                old["validity_seq"] = seq
                old["superseded_by"].append(rid)
        elif kind == "record_revoked":
            target = records[rid]
            target["validity"] = "revoked"
            target["validity_seq"] = seq
            target["explicit"] = "revoked"
        elif kind == "record_confirmed":
            target = records[rid]
            target["confirmed_seq"] = seq
            target["explicit"] = "confirmed"
        elif kind == "record_archived":
            records[rid]["visibility"] = "archived"
        elif kind == "record_unarchived":
            records[rid]["visibility"] = "active"

    incoming_verified = {rid: False for rid in records}
    for edge in verified_edges:
        incoming_verified[edge["downstream"]] = True

    gaps: dict[str, list[str]] = {}
    for rid, record in records.items():
        found: list[str] = []
        if record["scope"] is None:
            found.append("missing_scope")
        elif not record["scope"]["is_complete"]:
            found.append("incomplete_scope")
        if record["kind"] != "evidence" and not incoming_verified[rid]:
            found.append("missing_reliable_dependency")
        gaps[rid] = sorted(found)

    reasons: dict[str, list[dict[str, Any]]] = {rid: [] for rid in records}
    invalidators = [
        rid for rid, rec in records.items() if rec["validity"] in ("revoked", "superseded")
    ]
    for upstream_id in invalidators:
        upstream = records[upstream_id]
        status = upstream["validity"]
        upstream_seq = upstream["validity_seq"]
        kind_label = "upstream_revoked" if status == "revoked" else "upstream_superseded"

        # Naive fixpoint propagation over verified edges.
        causal: dict[str, int] = {upstream_id: upstream_seq}
        changed = True
        while changed:
            changed = False
            for edge in verified_edges:
                pred = edge["upstream"]
                if pred not in causal:
                    continue
                nxt = edge["downstream"]
                candidate = max(causal[pred], edge["seq"])
                if nxt not in causal or candidate > causal[nxt]:
                    causal[nxt] = candidate
                    changed = True
        for rid, seq_value in causal.items():
            if rid == upstream_id:
                continue
            if seq_value <= records[rid]["confirmed_seq"]:
                continue
            reasons[rid].append(
                {
                    "kind": kind_label,
                    "upstream": upstream_id,
                    "seq": seq_value,
                    "via": "dependency",
                    "cause_status": status,
                }
            )
        for rid, record in records.items():
            if rid == upstream_id or not gaps[rid]:
                continue
            if not _scope_overlap(record["scope"], upstream["scope"]):
                continue
            seq_value = max(upstream_seq, record["created_seq"])
            if seq_value <= record["confirmed_seq"]:
                continue
            reasons[rid].append(
                {
                    "kind": "coverage_gap",
                    "upstream": upstream_id,
                    "seq": seq_value,
                    "via": "scope",
                    "cause_status": status,
                }
            )

    final_reasons: dict[str, list[dict[str, Any]]] = {}
    for rid in sorted(records):
        grouped: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        for reason in reasons[rid]:
            key = (reason["kind"], reason["upstream"], reason["via"], reason["cause_status"])
            if key not in grouped or reason["seq"] > grouped[key]["seq"]:
                grouped[key] = reason
        final_reasons[rid] = sorted(
            grouped.values(),
            key=lambda r: (r["seq"], r["kind"], r["upstream"], r["via"], r["cause_status"]),
        )

    validity = {}
    for rid, record in records.items():
        validity[rid] = {
            "visibility": record["visibility"],
            "validity": record["validity"],
            "explicit": record["explicit"],
            "superseded_by": list(record["superseded_by"]),
            "needs_recheck": bool(final_reasons[rid]),
            "coverage_gaps": list(gaps[rid]),
        }

    return {
        "records": records,
        "validity": validity,
        "recheck_reasons": final_reasons,
        "recheck_set": sorted(rid for rid in records if final_reasons[rid]),
        "active_records": sorted(
            rid for rid, rec in records.items() if rec["visibility"] == "active"
        ),
        "archived_records": sorted(
            rid for rid, rec in records.items() if rec["visibility"] == "archived"
        ),
        "edges": {
            "verified": verified_edges,
            "declared": declared_edges,
        },
    }


def reference_truth(events: Iterable[Any]) -> set[str]:
    return set(reference_state(events)["recheck_set"])


def truth_provider(events: Iterable[Any], scenario: Any = None) -> set[str]:
    return reference_truth(events)


__all__ = ["reference_state", "reference_truth", "truth_provider"]
