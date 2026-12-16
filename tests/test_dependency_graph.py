"""P1.2 offline tests: evidence revision dependency graph and independent states."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from graph_reference import (
    generate_graph_events,
    reference_digest,
    reference_snapshot,
)

from recheck.core import (
    DependencyGraph,
    GraphEvent,
    Ledger,
    SourceScope,
    apply_graph_event,
    compute_graph_snapshot,
    decode_graph_event_from_ledger,
    encode_graph_event_for_ledger,
    graph_from_ledger_events,
    graph_snapshot_digest,
    new_graph_state,
    rebuild_graph_snapshot,
    scopes_overlap,
)
from recheck.protocol import ProtocolError, ProtocolErrorCode, canonical_hash, canonical_json_str


def _scope(
    domain: str = "materials",
    source: str | None = "srcA",
    instrument: str | None = "inst1",
    complete: bool = True,
) -> SourceScope:
    return SourceScope(
        domain=domain,
        source_id=source,
        instrument_id=instrument,
        is_complete=complete,
    )


def _assert_rejected_unchanged(graph: DependencyGraph, action: Any) -> ProtocolError:
    before_events = tuple(event.to_dict() for event in graph.events)
    before_snapshot = graph.snapshot()
    before_digest = graph.digest()
    with pytest.raises(ProtocolError) as exc_info:
        action()
    assert tuple(event.to_dict() for event in graph.events) == before_events
    assert graph.cursor == len(before_events)
    assert graph.snapshot() == before_snapshot
    assert graph.digest() == before_digest
    return exc_info.value


def _make_two_node_graph(
    upstream_kind: str = "evidence",
    downstream_kind: str = "claim",
    edge_kind: str = "verified",
) -> DependencyGraph:
    graph = DependencyGraph()
    graph.add_node("U", kind=upstream_kind, scope=_scope())
    graph.add_node("D", kind=downstream_kind, scope=_scope())
    graph.add_edge("U", "D", edge_kind)
    return graph


# ---------------------------------------------------------------------------
# Three edge types and propagation semantics
# ---------------------------------------------------------------------------


def test_three_edge_types_and_propagation_semantics() -> None:
    graph = DependencyGraph()
    graph.add_node("U", kind="evidence", scope=_scope())
    graph.add_node("O", kind="evidence", scope=_scope())
    graph.add_node("D", kind="claim", scope=_scope())
    graph.add_node("V", kind="claim", scope=_scope())
    graph.add_edge("U", "O", "observed")
    graph.add_edge("U", "D", "declared")
    graph.add_edge("U", "V", "verified")

    revoke_event = graph.revoke("U")
    snapshot = graph.snapshot()
    assert {edge["kind"] for edge in snapshot["edges"]} == {"observed", "declared", "verified"}

    # observed: records access only, never propagates invalidation.
    obs = snapshot["nodes"]["O"]
    assert obs["needs_recheck"] is False
    assert obs["recheck_reasons"] == []
    assert obs["validity"] == "valid"

    declared = snapshot["nodes"]["D"]
    assert declared["needs_recheck"] is True
    assert declared["validity"] == "valid"
    assert declared["coverage_gaps"] == ["missing_reliable_dependency"]
    dependency_reason = {
        "kind": "upstream_revoked",
        "upstream": "U",
        "seq": revoke_event.seq,
        "via": "dependency",
        "cause_status": "revoked",
    }
    assert dependency_reason in declared["recheck_reasons"]
    assert any(
        reason["kind"] == "coverage_gap" and reason["via"] == "scope" for reason in declared["recheck_reasons"]
    )

    verified = snapshot["nodes"]["V"]
    assert verified["needs_recheck"] is True
    assert verified["coverage_gaps"] == []
    assert verified["recheck_reasons"] == [dependency_reason]

    # Explicit upgrade / domain confirmation: adding a verified edge to a node that
    # previously only had an observed edge now triggers propagation.
    upgrade_event = graph.add_edge("U", "O", "verified")
    upgraded = graph.snapshot()["nodes"]["O"]
    assert upgraded["needs_recheck"] is True
    assert upgraded["recheck_reasons"] == [
        {
            "kind": "upstream_revoked",
            "upstream": "U",
            "seq": upgrade_event.seq,  # dependency edge activation is newer than revoke
            "via": "dependency",
            "cause_status": "revoked",
        }
    ]

    # observed edge alone never triggers downstream invalidation even when a
    # declared edge is absent; downstream node is a source with no coverage gaps.
    graph2 = DependencyGraph()
    graph2.add_node("U", kind="evidence", scope=_scope())
    graph2.add_node("O", kind="evidence", scope=_scope())
    graph2.add_edge("U", "O", "observed")
    graph2.revoke("U")
    assert graph2.snapshot()["nodes"]["O"]["needs_recheck"] is False
    assert graph2.snapshot()["nodes"]["O"]["recheck_reasons"] == []


def test_validity_states_are_distinct_and_reason_kinds_map_correctly() -> None:
    expected = {
        "revoked": "upstream_revoked",
        "insufficient_evidence": "upstream_insufficient_evidence",
        "refuted": "upstream_refuted",
        "checker_error": "upstream_checker_error",
        "uncovered": "upstream_uncovered",
    }
    for validity, reason_kind in expected.items():
        graph = _make_two_node_graph()
        event = graph.set_validity("U", validity)
        snapshot = graph.snapshot()
        upstream = snapshot["nodes"]["U"]
        downstream = snapshot["nodes"]["D"]
        assert upstream["validity"] == validity
        assert upstream["visibility"] == "active"
        assert downstream["validity"] == "valid"  # orthogonal to upstream validity
        assert downstream["needs_recheck"] is True
        assert downstream["coverage_gaps"] == []
        assert downstream["recheck_reasons"] == [
            {
                "kind": reason_kind,
                "upstream": "U",
                "seq": event.seq,
                "via": "dependency",
                "cause_status": validity,
            }
        ]

    # superseded is produced only through version replacement.
    graph = _make_two_node_graph()
    graph.add_node("V2", kind="evidence", scope=_scope())
    supersede_event = graph.supersede("U", "V2")
    snapshot = graph.snapshot()
    assert snapshot["nodes"]["U"]["validity"] == "superseded"
    assert snapshot["nodes"]["U"]["superseded_by"] == ["V2"]
    assert snapshot["nodes"]["V2"]["supersedes"] == "U"
    assert snapshot["nodes"]["D"]["recheck_reasons"][0]["kind"] == "upstream_superseded"
    assert snapshot["nodes"]["D"]["recheck_reasons"][0]["seq"] == supersede_event.seq


# ---------------------------------------------------------------------------
# Lifecycle and topology scenarios
# ---------------------------------------------------------------------------


def test_multi_parent_recheck_confirm_and_second_parent_revoke() -> None:
    graph = DependencyGraph()
    graph.add_node("P1", kind="evidence", scope=_scope())
    graph.add_node("P2", kind="evidence", scope=_scope())
    graph.add_node("C", kind="claim", scope=_scope())
    graph.add_edge("P1", "C", "verified")
    graph.add_edge("P2", "C", "verified")

    first = graph.revoke("P1")
    node_c = graph.get_node("C")
    assert node_c["needs_recheck"] is True
    assert [reason["upstream"] for reason in node_c["recheck_reasons"]] == ["P1"]
    assert node_c["recheck_reasons"][0]["seq"] == first.seq

    confirm_event = graph.confirm("C")
    node_c = graph.get_node("C")
    assert node_c["needs_recheck"] is False
    assert node_c["recheck_reasons"] == []
    assert node_c["confirmed_seq"] == confirm_event.seq

    second = graph.revoke("P2")
    node_c = graph.get_node("C")
    assert node_c["needs_recheck"] is True
    assert [reason["upstream"] for reason in node_c["recheck_reasons"]] == ["P2"]
    assert node_c["recheck_reasons"][0]["seq"] == second.seq > confirm_event.seq


def test_diamond_dag_no_duplicate_edges_or_reasons_and_restore_semantics() -> None:
    graph = DependencyGraph()
    graph.add_node("R", kind="evidence", scope=_scope())
    graph.add_node("M1", kind="claim", scope=_scope())
    graph.add_node("M2", kind="claim", scope=_scope())
    graph.add_node("D", kind="claim", scope=_scope())
    graph.add_edge("R", "M1", "verified")
    graph.add_edge("R", "M2", "verified")
    graph.add_edge("M1", "D", "verified")
    graph.add_edge("M2", "D", "verified")
    original_edges = graph.snapshot()["edges"]
    assert len(original_edges) == 4

    revoke_event = graph.revoke("R")
    snapshot = graph.snapshot()
    assert snapshot["edges"] == original_edges  # no dropped or duplicated edges
    for node_id in ("M1", "M2", "D"):
        node = snapshot["nodes"][node_id]
        assert node["needs_recheck"] is True
        assert node["recheck_reasons"] == [
            {
                "kind": "upstream_revoked",
                "upstream": "R",
                "seq": revoke_event.seq,
                "via": "dependency",
                "cause_status": "revoked",
            }
        ]

    for node_id in ("M1", "M2", "D"):
        graph.confirm(node_id)
    assert graph.recheck_nodes() == []

    # Restore to valid clears current invalidating causes without confirmation.
    graph.set_validity("R", "revoked")
    assert graph.recheck_nodes() == ["D", "M1", "M2"]
    graph.set_validity("R", "valid")
    assert graph.recheck_nodes() == []

    # New revocation after restore re-triggers with a newer sequence.
    again = graph.revoke("R")
    assert again.seq > revoke_event.seq
    for node_id in ("M1", "M2", "D"):
        reasons = graph.get_node(node_id)["recheck_reasons"]
        assert len(reasons) == 1
        assert reasons[0]["seq"] == again.seq


def test_cycle_rejection_self_two_node_multihop_all_kinds_and_archived() -> None:
    graph = DependencyGraph()
    for node_id in ("a", "b", "c", "d"):
        graph.add_node(node_id, kind="evidence", scope=_scope())
    graph.add_edge("a", "b", "declared")
    graph.add_edge("b", "c", "observed")
    graph.add_edge("c", "d", "verified")
    graph.archive("b")
    graph.archive("c")

    for edge_kind in ("observed", "declared", "verified"):
        err = _assert_rejected_unchanged(graph, lambda k=edge_kind: graph.add_edge("d", "a", k))
        assert err.code == ProtocolErrorCode.DEPENDENCY_CYCLE
    err_self = _assert_rejected_unchanged(graph, lambda: graph.add_edge("a", "a", "verified"))
    assert err_self.code == ProtocolErrorCode.DEPENDENCY_CYCLE
    err_two = _assert_rejected_unchanged(graph, lambda: graph.add_edge("b", "a", "declared"))
    assert err_two.code == ProtocolErrorCode.DEPENDENCY_CYCLE

    # Pure reducer also rejects cycles without mutating the supplied state.
    state = new_graph_state()
    for event in graph.events:
        state = apply_graph_event(state, event)
    before = copy.deepcopy(state)
    with pytest.raises(ProtocolError) as exc_info:
        apply_graph_event(
            state,
            GraphEvent(
                seq=graph.cursor + 1,
                kind="edge_added",
                payload={"upstream": "d", "downstream": "a", "kind": "declared"},
            ),
        )
    assert exc_info.value.code == ProtocolErrorCode.DEPENDENCY_CYCLE
    assert state == before

    # Forward shortcut edge remains allowed.
    graph.add_edge("a", "d", "declared")
    assert graph.cursor == 10


def test_version_replacement_history_and_new_revision_insulation() -> None:
    graph = DependencyGraph()
    graph.add_node("v1", kind="evidence", scope=_scope())
    graph.add_node("v2", kind="evidence", scope=_scope())
    graph.add_node("old_claim", kind="claim", scope=_scope())
    graph.add_edge("v1", "old_claim", "verified")

    supersede_event = graph.supersede("v1", "v2")
    node_v1 = graph.get_node("v1")
    assert node_v1["validity"] == "superseded"
    assert node_v1["supersedes"] is None
    assert node_v1["superseded_by"] == ["v2"]
    assert node_v1["validity_history"] == [
        {"seq": 1, "validity": "valid"},
        {"seq": supersede_event.seq, "validity": "superseded"},
    ]
    assert graph.get_node("v2")["supersedes"] == "v1"
    old_reasons = graph.get_node("old_claim")["recheck_reasons"]
    assert old_reasons == [
        {
            "kind": "upstream_superseded",
            "upstream": "v1",
            "seq": supersede_event.seq,
            "via": "dependency",
            "cause_status": "superseded",
        }
    ]

    # A new ClaimRevision with only a model-proposed declared edge still has
    # missing_reliable_dependency and stays subject to conservative scope
    # expansion from the superseded old version. Only a verified incoming
    # dependency with complete scope (coverage_gaps == []) is exempt.
    new_claim_event = graph.add_node("new_claim", kind="claim", scope=_scope())
    graph.add_edge("v2", "new_claim", "declared")
    graph.add_node("new_claim_verified", kind="claim", scope=_scope())
    graph.add_edge("v2", "new_claim_verified", "verified")
    snapshot = graph.snapshot()
    assert snapshot["nodes"]["new_claim"]["coverage_gaps"] == ["missing_reliable_dependency"]
    assert snapshot["nodes"]["new_claim"]["needs_recheck"] is True
    assert snapshot["nodes"]["new_claim"]["recheck_reasons"] == [
        {
            "kind": "coverage_gap",
            "upstream": "v1",
            "seq": new_claim_event.seq,
            "via": "scope",
            "cause_status": "superseded",
        }
    ]
    assert snapshot["nodes"]["new_claim_verified"]["coverage_gaps"] == []
    assert snapshot["nodes"]["new_claim_verified"]["needs_recheck"] is False

    # Later revocation of the old version only affects old downstream references;
    # history of the old version remains complete.
    revoke_old = graph.revoke("v1")
    snapshot = graph.snapshot()
    assert snapshot["nodes"]["v1"]["validity"] == "revoked"
    assert snapshot["nodes"]["v1"]["validity_history"] == [
        {"seq": 1, "validity": "valid"},
        {"seq": supersede_event.seq, "validity": "superseded"},
        {"seq": revoke_old.seq, "validity": "revoked"},
    ]
    assert snapshot["nodes"]["old_claim"]["needs_recheck"] is True
    assert snapshot["nodes"]["old_claim"]["recheck_reasons"] == [
        {
            "kind": "upstream_revoked",
            "upstream": "v1",
            "seq": revoke_old.seq,
            "via": "dependency",
            "cause_status": "revoked",
        }
    ]
    assert snapshot["nodes"]["new_claim"]["needs_recheck"] is True
    assert snapshot["nodes"]["new_claim"]["recheck_reasons"] == [
        {
            "kind": "coverage_gap",
            "upstream": "v1",
            "seq": revoke_old.seq,
            "via": "scope",
            "cause_status": "revoked",
        }
    ]
    assert snapshot["nodes"]["new_claim_verified"]["needs_recheck"] is False

    # Chain replacement preserves each version's history.
    graph.add_node("v3", kind="evidence", scope=_scope())
    supersede_v2 = graph.supersede("v2", "v3")
    snapshot = graph.snapshot()
    assert snapshot["nodes"]["v2"]["validity"] == "superseded"
    assert snapshot["nodes"]["v2"]["superseded_by"] == ["v3"]
    assert snapshot["nodes"]["v2"]["validity_history"][-1] == {
        "seq": supersede_v2.seq,
        "validity": "superseded",
    }
    assert snapshot["nodes"]["v3"]["supersedes"] == "v2"
    assert len(snapshot["nodes"]["v1"]["validity_history"]) == 3


def test_revoke_confirm_revoke_event_order_and_cursor_replay() -> None:
    graph = DependencyGraph()
    snapshots = [graph.snapshot()]
    digests = [graph.digest()]

    def record(event: GraphEvent) -> None:
        assert event.seq == graph.cursor
        snapshots.append(graph.snapshot())
        digests.append(graph.digest())

    record(graph.add_node("U", kind="evidence", scope=_scope()))
    record(graph.add_node("D", kind="claim", scope=_scope()))
    record(graph.add_edge("U", "D", "verified"))
    revoke1 = graph.revoke("U")
    record(revoke1)
    assert graph.get_node("D")["recheck_reasons"][0]["seq"] == revoke1.seq
    confirm1 = graph.confirm("D")
    record(confirm1)
    assert graph.get_node("D")["recheck_reasons"] == []
    revoke2 = graph.revoke("U")
    record(revoke2)
    reasons = graph.get_node("D")["recheck_reasons"]
    assert len(reasons) == 1
    assert reasons[0]["seq"] == revoke2.seq > confirm1.seq
    graph.confirm("D")
    record(graph.events[-1])
    graph.set_validity("U", "valid")
    record(graph.events[-1])
    assert graph.get_node("D")["needs_recheck"] is False
    revoke3 = graph.revoke("U")
    record(revoke3)
    assert graph.get_node("D")["recheck_reasons"][0]["seq"] == revoke3.seq

    # query_at restores every historical cursor byte-for-byte and leaves current state intact.
    current_before = graph.snapshot()
    current_digest_before = graph.digest()
    for cursor in range(graph.cursor + 1):
        restored = graph.query_at(cursor)
        assert restored == snapshots[cursor]
        assert canonical_json_str(restored) == canonical_json_str(snapshots[cursor])
        assert graph_snapshot_digest(restored) == digests[cursor]
        assert graph.query_at_digest(cursor) == digests[cursor]
    assert graph.snapshot() == current_before
    assert graph.digest() == current_digest_before


def test_missing_edges_and_conservative_scope_expansion_declared_cannot_shrink() -> None:
    # A) Claim lacking a reliable (verified) dependency edge is expanded by scope.
    graph = DependencyGraph()
    graph.add_node("U", kind="evidence", scope=_scope())
    graph.add_node("D", kind="claim", scope=_scope())
    graph.add_node("unrelated", kind="evidence", scope=_scope("software", "modA", None))
    graph.add_node("same_scope_decoy", kind="evidence", scope=_scope())
    before = graph.get_node("D")
    assert before["coverage_gaps"] == ["missing_reliable_dependency"]
    assert before["needs_recheck"] is False

    revoke1 = graph.revoke("U")
    node_d = graph.get_node("D")
    assert node_d["needs_recheck"] is True
    assert node_d["recheck_reasons"] == [
        {
            "kind": "coverage_gap",
            "upstream": "U",
            "seq": revoke1.seq,
            "via": "scope",
            "cause_status": "revoked",
        }
    ]

    # Model-proposed declared edges to valid unrelated/same-scope nodes cannot
    # shrink the independent scope-based recheck range.
    graph.add_edge("unrelated", "D", "declared")
    graph.add_edge("same_scope_decoy", "D", "declared")
    graph.confirm("D")
    revoke2 = graph.revoke("U")
    node_d = graph.get_node("D")
    assert node_d["coverage_gaps"] == ["missing_reliable_dependency"]
    assert node_d["needs_recheck"] is True
    assert node_d["recheck_reasons"] == [
        {
            "kind": "coverage_gap",
            "upstream": "U",
            "seq": revoke2.seq,
            "via": "scope",
            "cause_status": "revoked",
        }
    ]

    # B) Incomplete scope triggers expansion even when a verified edge exists.
    graph_b = DependencyGraph()
    graph_b.add_node("U", kind="evidence", scope=_scope("materials", "srcB", "inst2"))
    graph_b.add_node("E", kind="evidence", scope=_scope("software", "modB", "tool1"))
    graph_b.add_node(
        "D", kind="claim", scope=_scope("materials", "srcZ", "inst9", complete=False)
    )
    graph_b.add_edge("E", "D", "verified")
    assert graph_b.get_node("D")["coverage_gaps"] == ["incomplete_scope"]
    revoke_b = graph_b.revoke("U")
    node_d = graph_b.get_node("D")
    assert node_d["recheck_reasons"] == [
        {
            "kind": "coverage_gap",
            "upstream": "U",
            "seq": revoke_b.seq,
            "via": "scope",
            "cause_status": "revoked",
        }
    ]

    # C) Missing scope is unbounded and matches any domain.
    graph_c = DependencyGraph()
    graph_c.add_node("U", kind="evidence", scope=_scope("materials", "srcA", "inst1"))
    graph_c.add_node("D", kind="claim", scope=None)
    assert graph_c.get_node("D")["coverage_gaps"] == [
        "missing_reliable_dependency",
        "missing_scope",
    ]
    revoke_c = graph_c.revoke("U")
    reasons_c = graph_c.get_node("D")["recheck_reasons"]
    assert reasons_c == [
        {
            "kind": "coverage_gap",
            "upstream": "U",
            "seq": revoke_c.seq,
            "via": "scope",
            "cause_status": "revoked",
        }
    ]

    # E) Incomplete/missing scope is never cured by a declared edge to a
    # replacement version; scope coverage gaps always stay conservative.
    graph_e = DependencyGraph()
    graph_e.add_node("v1", kind="evidence", scope=_scope())
    graph_e.add_node("v2", kind="evidence", scope=_scope())
    graph_e.add_node(
        "D_inc", kind="claim", scope=_scope("materials", "srcA", "inst1", complete=False)
    )
    graph_e.add_node("D_missing", kind="claim", scope=None)
    graph_e.add_node("D_declared_only", kind="claim", scope=_scope())
    graph_e.add_edge("v2", "D_inc", "declared")
    graph_e.add_edge("v2", "D_missing", "verified")
    graph_e.add_edge("v2", "D_declared_only", "declared")
    graph_e.supersede("v1", "v2")
    graph_e.revoke("v1")
    snapshot_e = graph_e.snapshot()
    assert snapshot_e["nodes"]["D_declared_only"]["coverage_gaps"] == [
        "missing_reliable_dependency"
    ]
    assert snapshot_e["nodes"]["D_declared_only"]["needs_recheck"] is True
    assert any(
        reason["kind"] == "coverage_gap"
        and reason["upstream"] == "v1"
        and reason["via"] == "scope"
        for reason in snapshot_e["nodes"]["D_declared_only"]["recheck_reasons"]
    )
    assert snapshot_e["nodes"]["D_inc"]["needs_recheck"] is True
    assert any(
        reason["kind"] == "coverage_gap" and reason["upstream"] == "v1"
        for reason in snapshot_e["nodes"]["D_inc"]["recheck_reasons"]
    )
    assert snapshot_e["nodes"]["D_missing"]["needs_recheck"] is True
    assert any(
        reason["kind"] == "coverage_gap" and reason["upstream"] == "v1"
        for reason in snapshot_e["nodes"]["D_missing"]["recheck_reasons"]
    )
    # A scope change on an invalid upstream after confirmation is a new event
    # that must re-trigger recheck.
    graph_f = DependencyGraph()
    graph_f.add_node("U", kind="evidence", scope=_scope())
    graph_f.add_node("D", kind="claim", scope=None)
    graph_f.revoke("U")
    graph_f.confirm("D")
    assert graph_f.get_node("D")["needs_recheck"] is False
    graph_f.set_scope("U", _scope("software", "modA", None))
    assert graph_f.get_node("D")["needs_recheck"] is True
    latest_reason = graph_f.get_node("D")["recheck_reasons"][-1]
    assert latest_reason["seq"] == graph_f.cursor

    # D) uncovered validity is distinct and marks explicit coverage gaps.
    graph_d = DependencyGraph()
    graph_d.add_node("U", kind="evidence", scope=_scope())
    graph_d.add_node("V", kind="claim", scope=_scope())
    graph_d.add_node("D", kind="claim", scope=_scope())
    graph_d.add_edge("U", "V", "verified")
    uncovered = graph_d.set_validity("U", "uncovered")
    reasons_v = graph_d.get_node("V")["recheck_reasons"]
    assert reasons_v == [
        {
            "kind": "upstream_uncovered",
            "upstream": "U",
            "seq": uncovered.seq,
            "via": "dependency",
            "cause_status": "uncovered",
        }
    ]
    reasons_d = graph_d.get_node("D")["recheck_reasons"]
    assert {
        "kind": "coverage_gap",
        "upstream": "U",
        "seq": uncovered.seq,
        "via": "scope",
        "cause_status": "uncovered",
    } in reasons_d


def test_declared_and_observed_edges_cannot_shrink_recheck_nodes() -> None:
    # Regression for review P1.2/01 CE1: an unverified declared edge must not
    # insulate a claim with missing_reliable_dependency from conservative scope
    # expansion, even when the newer revision supersedes a revoked old version.
    scope = SourceScope(
        domain="materials", source_id="src_1", instrument_id="inst_1", is_complete=True
    )
    graph = DependencyGraph()
    graph.add_node("ev_v1", kind="evidence", scope=scope)
    graph.add_node("ev_v2", kind="evidence", scope=scope)
    graph.add_node("claim_a", kind="claim", scope=scope)
    graph.supersede("ev_v1", "ev_v2")
    graph.revoke("ev_v1")
    before = graph.get_node("claim_a")["needs_recheck"]
    assert before is True
    assert graph.recheck_nodes() == ["claim_a"]

    for edge_kind in ("declared", "observed"):
        extended = DependencyGraph.from_events(graph.events)
        extended.add_edge("ev_v2", "claim_a", edge_kind)
        node = extended.get_node("claim_a")
        assert node["coverage_gaps"] == ["missing_reliable_dependency"]
        assert node["needs_recheck"] is True
        assert set(graph.recheck_nodes()) <= set(extended.recheck_nodes())
        assert any(
            reason["kind"] == "coverage_gap"
            and reason["upstream"] == "ev_v1"
            and reason["via"] == "scope"
            for reason in node["recheck_reasons"]
        )

    # Only a domain-verified incoming edge with complete scope removes the
    # coverage gap and exempts the new revision from old-version expansion.
    verified = DependencyGraph.from_events(graph.events)
    verified.add_edge("ev_v2", "claim_a", "verified")
    node = verified.get_node("claim_a")
    assert node["coverage_gaps"] == []
    assert node["needs_recheck"] is False


def test_scopes_overlap_without_common_comparable_axis_is_conservative() -> None:
    source_only = _scope("materials", "s1", None, True)
    instrument_only = _scope("materials", None, "inst_1", True)
    # No axis is populated on both sides: disjointness is unprovable.
    assert scopes_overlap(source_only.to_dict(), instrument_only.to_dict()) is True
    assert scopes_overlap(instrument_only.to_dict(), source_only.to_dict()) is True
    # One shared key axis proves overlap.
    assert (
        scopes_overlap(
            _scope("materials", "s1", "inst_1").to_dict(),
            _scope("materials", "s1", "inst_2").to_dict(),
        )
        is True
    )
    assert (
        scopes_overlap(
            _scope("materials", "s1", "inst_1").to_dict(),
            _scope("materials", "s2", "inst_1").to_dict(),
        )
        is True
    )
    # At least one comparable axis that differs, with all comparable axes
    # differing, proves disjointness.
    assert (
        scopes_overlap(
            _scope("materials", "s1", "inst_1").to_dict(),
            _scope("materials", "s2", "inst_2").to_dict(),
        )
        is False
    )
    assert (
        scopes_overlap(
            _scope("materials", "s1", None).to_dict(),
            _scope("materials", "s2", "inst_1").to_dict(),
        )
        is False
    )
    # Domain-level complete scopes with no keys cannot be proven disjoint.
    assert (
        scopes_overlap(
            _scope("materials", None, None).to_dict(),
            _scope("materials", "s1", "inst_1").to_dict(),
        )
        is True
    )
    # Missing or incomplete scopes / different domains keep prior semantics.
    assert scopes_overlap(None, source_only.to_dict()) is True
    assert scopes_overlap(source_only.to_dict(), instrument_only.to_dict()) is True
    assert (
        scopes_overlap(
            _scope("materials", "s1", None, False).to_dict(),
            _scope("materials", "s2", None, True).to_dict(),
        )
        is True
    )
    assert (
        scopes_overlap(
            _scope("materials", "s1", None).to_dict(),
            _scope("software", "s1", None).to_dict(),
        )
        is False
    )

    # Regression for review P1.2/01 CE2: revoking a source-only evidence node
    # must conservatively mark a same-domain instrument-only claim for recheck.
    graph = DependencyGraph()
    graph.add_node(
        "ev_src_only",
        kind="evidence",
        scope=SourceScope(
            domain="materials", source_id="s1", instrument_id=None, is_complete=True
        ),
    )
    graph.add_node(
        "claim_inst_only",
        kind="claim",
        scope=SourceScope(
            domain="materials", source_id=None, instrument_id="inst_1", is_complete=True
        ),
    )
    graph.revoke("ev_src_only")
    node = graph.get_node("claim_inst_only")
    assert node["needs_recheck"] is True
    assert any(
        reason["kind"] == "coverage_gap"
        and reason["upstream"] == "ev_src_only"
        and reason["via"] == "scope"
        for reason in node["recheck_reasons"]
    )


def test_archived_intermediate_nodes_propagate_and_unarchive_recomputes() -> None:
    graph = DependencyGraph()
    graph.add_node("U", kind="evidence", scope=_scope())
    graph.add_node("M", kind="claim", scope=_scope())
    graph.add_node("D", kind="claim", scope=_scope())
    graph.add_edge("U", "M", "verified")
    graph.add_edge("M", "D", "verified")

    graph.archive("M")
    snap = graph.snapshot()
    assert snap["default_visible_nodes"] == ["D", "U"]
    assert "M" in snap["nodes"]
    assert snap["nodes"]["M"]["visibility"] == "archived"
    assert graph.get_node("M")["visibility"] == "archived"  # readable along edges/by id
    assert graph.visible_nodes() == ["D", "U"]

    revoke_u = graph.revoke("U")
    snap = graph.snapshot()
    assert snap["default_visible_nodes"] == ["D", "U"]
    for node_id in ("M", "D"):
        node = snap["nodes"][node_id]
        assert node["needs_recheck"] is True
        assert node["recheck_reasons"] == [
            {
                "kind": "upstream_revoked",
                "upstream": "U",
                "seq": revoke_u.seq,
                "via": "dependency",
                "cause_status": "revoked",
            }
        ]

    # Revoking an archived upstream node still propagates.
    graph.archive("U")
    revoke_u_again = graph.revoke("U")
    snap = graph.snapshot()
    assert snap["default_visible_nodes"] == ["D"]
    assert snap["nodes"]["U"]["visibility"] == "archived"
    assert snap["nodes"]["D"]["recheck_reasons"][0]["seq"] == revoke_u_again.seq
    assert snap["nodes"]["M"]["recheck_reasons"][0]["seq"] == revoke_u_again.seq

    # Confirm M while archived, then unarchive: state recomputed from current
    # upstream status and remains exactly consistent with event replay.
    graph.confirm("M")
    graph.confirm("D")
    graph.unarchive("M")
    snap = graph.snapshot()
    assert snap["nodes"]["M"]["visibility"] == "active"
    assert snap["nodes"]["M"]["needs_recheck"] is False
    assert snap["nodes"]["M"]["validity"] == "valid"
    assert snap["nodes"]["D"]["needs_recheck"] is False
    assert snap["default_visible_nodes"] == ["D", "M"]
    assert snap == reference_snapshot([event.to_dict() for event in graph.events])

    # A later upstream revoke re-triggers both archived/active chain nodes.
    later = graph.revoke("U")
    assert graph.get_node("D")["recheck_reasons"][0]["seq"] == later.seq
    graph.unarchive("U")
    snap = graph.snapshot()
    assert snap["default_visible_nodes"] == ["D", "M", "U"]
    assert snap["nodes"]["M"]["needs_recheck"] is True
    assert snap["nodes"]["D"]["needs_recheck"] is True


# ---------------------------------------------------------------------------
# Pure reducer, replay, and validation atomicity
# ---------------------------------------------------------------------------


def test_pure_reducer_replay_and_query_cursor_consistency() -> None:
    graph = DependencyGraph()
    graph.add_node("U", kind="evidence", scope=_scope())
    graph.add_node("M", kind="claim", scope=_scope())
    graph.add_node("D", kind="claim", scope=_scope())
    graph.add_edge("U", "M", "declared")
    graph.add_edge("M", "D", "verified")
    graph.archive("M")
    graph.revoke("U")
    graph.confirm("D")
    graph.revoke("U")
    graph.unarchive("M")
    events = graph.events

    state = new_graph_state()
    for event in events:
        before = copy.deepcopy(state)
        next_state = apply_graph_event(state, event)
        assert state == before  # pure reducer never mutates input
        state = next_state
    assert state["cursor"] == graph.cursor == len(events)
    assert compute_graph_snapshot(state) == graph.snapshot()
    assert graph_snapshot_digest(compute_graph_snapshot(state)) == graph.digest()

    rebuilt = DependencyGraph.from_events(event.to_dict() for event in events)
    assert rebuilt.snapshot() == graph.snapshot()
    assert rebuilt.digest() == graph.digest()
    for cursor in range(len(events) + 1):
        assert rebuild_graph_snapshot(events, cursor) == graph.query_at(cursor)
    with pytest.raises(ProtocolError) as out_of_range:
        graph.query_at(len(events) + 1)
    assert out_of_range.value.code == ProtocolErrorCode.INVALID_VALUE

    # GraphEvent payloads are defensively copied.
    event_dict = events[0].to_dict()
    event_dict["payload"]["node_id"] = "tampered"
    assert graph.events[0].payload["node_id"] == "U"


def test_validation_errors_are_atomic_for_graph_and_reducer() -> None:
    graph = DependencyGraph()
    graph.add_node("A", kind="evidence", scope=_scope())
    graph.add_node("B", kind="claim", scope=_scope())
    graph.add_edge("A", "B", "declared")

    assert _assert_rejected_unchanged(
        graph, lambda: graph.add_node("A", kind="evidence", scope=_scope())
    ).code == ProtocolErrorCode.DUPLICATE_NODE
    assert _assert_rejected_unchanged(
        graph, lambda: graph.add_edge("A", "B", "declared")
    ).code == ProtocolErrorCode.DUPLICATE_EDGE
    assert _assert_rejected_unchanged(
        graph, lambda: graph.add_edge("missing", "B", "declared")
    ).code == ProtocolErrorCode.UNKNOWN_NODE
    assert _assert_rejected_unchanged(
        graph, lambda: graph.revoke("missing")
    ).code == ProtocolErrorCode.UNKNOWN_NODE
    assert _assert_rejected_unchanged(
        graph, lambda: graph.add_edge("A", "B", "invalid-kind")
    ).code == ProtocolErrorCode.INVALID_GRAPH_EVENT
    assert _assert_rejected_unchanged(
        graph, lambda: graph.set_validity("A", "superseded")
    ).code == ProtocolErrorCode.INVALID_GRAPH_EVENT
    assert _assert_rejected_unchanged(
        graph, lambda: graph.supersede("A", "A")
    ).code == ProtocolErrorCode.INVALID_VALUE
    assert _assert_rejected_unchanged(
        graph, lambda: graph.add_node("C", kind="claim", scope={"domain": "materials", "bogus": 1})
    ).code == ProtocolErrorCode.INVALID_VALUE

    # Supersede transition rules and duplicate replacement rejection.
    graph.add_node("V1", kind="evidence", scope=_scope())
    graph.add_node("V2", kind="evidence", scope=_scope())
    graph.add_node("V3", kind="evidence", scope=_scope())
    graph.supersede("V1", "V2")
    assert _assert_rejected_unchanged(
        graph, lambda: graph.supersede("V1", "V3")
    ).code == ProtocolErrorCode.INVALID_TRANSITION
    assert _assert_rejected_unchanged(
        graph, lambda: graph.supersede("V2", "V2")
    ).code == ProtocolErrorCode.INVALID_VALUE

    # Supersedes cycles are rejected atomically as well.
    cycle_graph = DependencyGraph()
    cycle_graph.add_node("A", kind="evidence", scope=_scope())
    cycle_graph.add_node("B", kind="evidence", scope=_scope())
    cycle_graph.supersede("A", "B")
    assert _assert_rejected_unchanged(
        cycle_graph, lambda: cycle_graph.supersede("B", "A")
    ).code == ProtocolErrorCode.DEPENDENCY_CYCLE

    # Malformed replayed events are rejected and do not partially apply.
    base_events = [event.to_dict() for event in graph.events]
    for bad_event, expected_code in (
        (
            {"seq": len(base_events) + 2, "kind": "node_archived", "payload": {"node_id": "A"}},
            ProtocolErrorCode.INVALID_GRAPH_EVENT,
        ),
        (
            {"seq": len(base_events) + 1, "kind": "bogus_kind", "payload": {}},
            ProtocolErrorCode.INVALID_GRAPH_EVENT,
        ),
        (
            {"seq": len(base_events) + 1, "kind": "node_archived", "payload": {}},
            ProtocolErrorCode.INVALID_GRAPH_EVENT,
        ),
        (
            {
                "seq": len(base_events) + 1,
                "kind": "node_archived",
                "payload": {"node_id": "A", "extra": 1},
            },
            ProtocolErrorCode.INVALID_GRAPH_EVENT,
        ),
    ):
        before = copy.deepcopy(graph.snapshot())
        with pytest.raises(ProtocolError) as exc_info:
            graph.replay([bad_event])
        assert exc_info.value.code == expected_code
        assert graph.snapshot() == before
        assert [event.to_dict() for event in graph.events] == base_events

    # Scope validation strictness.
    with pytest.raises(ProtocolError):
        SourceScope(domain="")
    with pytest.raises(ProtocolError):
        SourceScope(domain="materials", is_complete=1)  # type: ignore[arg-type]
    plain_graph = DependencyGraph()
    event = plain_graph.add_node("N", scope=_scope())
    assert event.payload["scope"] == {
        "domain": "materials",
        "source_id": "srcA",
        "instrument_id": "inst1",
        "is_complete": True,
    }


# ---------------------------------------------------------------------------
# Fixed-seed 500+ random graph differential and cursor replay
# ---------------------------------------------------------------------------


def test_random_500_graphs_match_independent_naive_reference() -> None:
    graph_count = 500
    checked_nodes = 0
    differences: list[str] = []
    feature_counts = {
        "graphs": 0,
        "multi_parent_graphs": 0,
        "diamond_graphs": 0,
        "archived_node_graphs": 0,
        "unarchived_event_graphs": 0,
        "superseded_event_graphs": 0,
        "revoke_confirm_revoke_graphs": 0,
        "mixed_edge_kind_graphs": 0,
        "observed_edges": 0,
        "declared_edges": 0,
        "verified_edges": 0,
        "missing_or_incomplete_scope_graphs": 0,
        "coverage_gap_reason_graphs": 0,
        "archived_node_recheck_graphs": 0,
        "replacement_new_claim_graphs": 0,
    }

    for index in range(graph_count):
        events = generate_graph_events(index)
        graph = DependencyGraph.from_events(events)
        production = graph.snapshot()
        reference = reference_snapshot(events)
        feature_counts["graphs"] += 1

        if production != reference:
            differences.append(f"graph[{index}] snapshot mismatch")
            continue
        if graph.digest() != reference_digest(reference):
            differences.append(f"graph[{index}] digest mismatch")

        # Item-by-item comparison across every node and required fields.
        for node_id, prod_node in production["nodes"].items():
            ref_node = reference["nodes"][node_id]
            checked_nodes += 1
            for field in (
                "visibility",
                "validity",
                "needs_recheck",
                "recheck_reasons",
                "coverage_gaps",
            ):
                if prod_node[field] != ref_node[field]:
                    differences.append(f"graph[{index}].node[{node_id}].{field}")
        if production["default_visible_nodes"] != reference["default_visible_nodes"]:
            differences.append(f"graph[{index}].default_visible_nodes")

        edge_kinds: set[str] = set()
        incoming_parents: dict[str, set[str]] = {}
        archived_nodes: set[str] = set()
        saw_unarchive = False
        saw_supersede = False
        saw_revoke_confirm_revoke = False
        revoked_open: dict[str, bool] = {}
        saw_deficient_scope = False
        saw_replacement_new_claim = False
        for raw_event in events:
            kind = raw_event["kind"]
            payload = raw_event["payload"]
            if kind == "edge_added":
                edge_kinds.add(payload["kind"])
                feature_counts[f"{payload['kind']}_edges"] += 1
                incoming_parents.setdefault(payload["downstream"], set()).add(payload["upstream"])
            elif kind == "node_archived":
                archived_nodes.add(payload["node_id"])
            elif kind == "node_unarchived":
                saw_unarchive = True
                archived_nodes.discard(payload["node_id"])
            elif kind == "node_superseded":
                saw_supersede = True
            elif kind == "node_confirmed":
                if revoked_open.get(payload["node_id"]):
                    revoked_open[payload["node_id"]] = False
                    saw_revoke_confirm_revoke = True
            elif kind == "validity_set":
                node_id = payload["node_id"]
                if payload["validity"] == "revoked":
                    if node_id in revoked_open and not revoked_open[node_id]:
                        saw_revoke_confirm_revoke = True
                    revoked_open[node_id] = True
                else:
                    revoked_open[node_id] = False
            elif kind in ("node_added", "scope_set"):
                scope = payload["scope"]
                if scope is None or scope["is_complete"] is False:
                    saw_deficient_scope = True
            if kind == "edge_added" and payload["downstream"].startswith("x"):
                saw_replacement_new_claim = True

        if any(len(parents) >= 2 for parents in incoming_parents.values()):
            feature_counts["multi_parent_graphs"] += 1
        parents3 = incoming_parents.get("n3", set())
        if {"n1", "n2"}.issubset(parents3):
            feature_counts["diamond_graphs"] += 1
        if archived_nodes:
            feature_counts["archived_node_graphs"] += 1
        if saw_unarchive:
            feature_counts["unarchived_event_graphs"] += 1
        if saw_supersede:
            feature_counts["superseded_event_graphs"] += 1
        if saw_revoke_confirm_revoke:
            feature_counts["revoke_confirm_revoke_graphs"] += 1
        if edge_kinds == {"observed", "declared", "verified"}:
            feature_counts["mixed_edge_kind_graphs"] += 1
        if saw_deficient_scope:
            feature_counts["missing_or_incomplete_scope_graphs"] += 1
        if saw_replacement_new_claim:
            feature_counts["replacement_new_claim_graphs"] += 1
        if any(
            reason["kind"] == "coverage_gap"
            for node in production["nodes"].values()
            for reason in node["recheck_reasons"]
        ):
            feature_counts["coverage_gap_reason_graphs"] += 1
        if any(
            node["visibility"] == "archived" and node["needs_recheck"]
            for node in production["nodes"].values()
        ):
            feature_counts["archived_node_recheck_graphs"] += 1

    assert differences == []
    assert graph_count >= 500
    assert checked_nodes >= 2500
    # Coverage assertions: the fixed-seed corpus must exercise every required feature.
    assert feature_counts["mixed_edge_kind_graphs"] == graph_count
    assert feature_counts["multi_parent_graphs"] >= 400
    assert feature_counts["diamond_graphs"] == graph_count
    assert feature_counts["observed_edges"] >= 400
    assert feature_counts["declared_edges"] >= 400
    assert feature_counts["verified_edges"] >= 400
    assert feature_counts["archived_node_graphs"] >= 200
    assert feature_counts["unarchived_event_graphs"] >= 50
    assert feature_counts["superseded_event_graphs"] >= 150
    assert feature_counts["revoke_confirm_revoke_graphs"] >= 100
    assert feature_counts["missing_or_incomplete_scope_graphs"] >= 200
    assert feature_counts["coverage_gap_reason_graphs"] >= 200
    assert feature_counts["archived_node_recheck_graphs"] >= 100
    assert feature_counts["replacement_new_claim_graphs"] >= 50


def test_random_500_graphs_declared_and_observed_edges_are_monotone_non_shrinking() -> None:
    import random

    graph_count = 500
    checked_candidates = 0
    valid_edges_added = 0
    for index in range(graph_count):
        events = generate_graph_events(index)
        graph = DependencyGraph.from_events(events)
        base_snapshot = graph.snapshot()
        base_recheck = set(base_snapshot["recheck_nodes"])

        state = new_graph_state()
        for event in graph.events:
            state = apply_graph_event(state, event)
        node_ids = sorted(base_snapshot["nodes"])
        existing = {
            (edge["upstream"], edge["downstream"], edge["kind"])
            for edge in base_snapshot["edges"]
        }
        candidates = [
            (upstream, downstream, kind)
            for upstream in node_ids
            for downstream in node_ids
            if upstream != downstream
            for kind in ("declared", "observed")
            if (upstream, downstream, kind) not in existing
        ]
        # Exhaustively check every candidate on a subset of graphs and a
        # deterministic sample on the rest to keep the 500-graph sweep fast.
        if index < 50:
            selected = candidates
        else:
            rng = random.Random(20261216 * 1_000_003 + index + 17_000_000)
            selected = rng.sample(candidates, min(12, len(candidates)))
        for upstream, downstream, kind in selected:
            candidate_event = GraphEvent(
                seq=len(events) + 1,
                kind="edge_added",
                payload={
                    "upstream": upstream,
                    "downstream": downstream,
                    "kind": kind,
                },
            )
            try:
                next_state = apply_graph_event(state, candidate_event)
            except ProtocolError:
                # Cyclic or otherwise rejected additions do not apply.
                continue
            checked_candidates += 1
            valid_edges_added += 1
            after_recheck = set(compute_graph_snapshot(next_state)["recheck_nodes"])
            assert base_recheck <= after_recheck, (
                f"graph[{index}] adding {kind} edge {upstream}->{downstream} "
                f"shrunk recheck_nodes {sorted(base_recheck)} -> {sorted(after_recheck)}"
            )
    assert checked_candidates >= 4000
    assert valid_edges_added >= 4000


def test_query_at_all_cursors_for_random_graphs_matches_executed_snapshots() -> None:
    graph_count = 500
    cursors_checked = 0
    for index in range(graph_count):
        events = generate_graph_events(index)
        elapsed = DependencyGraph()
        progressive_snapshots = [elapsed.snapshot()]
        for event in events:
            elapsed.replay([event])
            progressive_snapshots.append(elapsed.snapshot())
        current_digest = elapsed.digest()
        current_snapshot = elapsed.snapshot()
        for cursor in range(len(events) + 1):
            restored = elapsed.query_at(cursor)
            original = progressive_snapshots[cursor]
            assert restored == original
            assert canonical_json_str(restored) == canonical_json_str(original)
            assert graph_snapshot_digest(restored) == graph_snapshot_digest(original)
            assert graph_snapshot_digest(restored) == elapsed.query_at_digest(cursor)
            if index < 100:
                assert restored == reference_snapshot(events, cursor)
                assert graph_snapshot_digest(restored) == reference_digest(
                    reference_snapshot(events, cursor)
                )
            cursors_checked += 1
        assert elapsed.snapshot() == current_snapshot
        assert elapsed.digest() == current_digest
    assert cursors_checked >= 5000


# ---------------------------------------------------------------------------
# P1.1 ledger and outbox integration
# ---------------------------------------------------------------------------


def test_ledger_and_outbox_replay_rebuilds_identical_graph(tmp_path: Path) -> None:
    graph = DependencyGraph()
    graph.add_node("U", kind="evidence", scope=_scope())
    graph.add_node("M", kind="claim", scope=_scope())
    graph.add_node("D", kind="claim", scope=_scope())
    graph.add_edge("U", "M", "declared")
    graph.add_edge("M", "D", "verified")
    graph.archive("M")
    graph.revoke("U")
    graph.confirm("D")
    graph.unarchive("M")
    graph.revoke("U")

    scope_ids = ("exp-graph", "main", "ep-graph")
    led = Ledger(tmp_path / "store")
    lease = led.acquire_lease(*scope_ids, "worker-a", ttl_seconds=600.0)
    token = lease.to_token()
    led.initialize_budget(token, amount=0, idempotency_key="budget-init", expected_version=0)

    for graph_event in graph.events:
        payload = encode_graph_event_for_ledger(graph_event)
        committed = led.record_receipt(
            token,
            idempotency_key=f"graph-event-{graph_event.seq}",
            tool_name="graph:append",
            input_hash=canonical_hash(payload),
            cost=0,
            expected_version=led.get_scope_version(scope_ids),
            status="applied",
            payload=payload,
        )
        assert committed.event.kind == "receipt_recorded"
        assert committed.event.seq == graph_event.seq + 1  # +1 for budget init event

    ledger_events = led.get_events(scope_ids)
    assert len(ledger_events) == len(graph.events) + 1
    decoded = [decode_graph_event_from_ledger(event) for event in ledger_events]
    assert decoded[0] is None
    assert all(item is not None for item in decoded[1:])

    rebuilt = graph_from_ledger_events(ledger_events)
    assert rebuilt.cursor == graph.cursor
    assert rebuilt.snapshot() == graph.snapshot()
    assert rebuilt.digest() == graph.digest()
    for cursor in range(graph.cursor + 1):
        assert rebuilt.query_at(cursor) == graph.query_at(cursor)
        assert rebuilt.query_at_digest(cursor) == graph.query_at_digest(cursor)

    # Outbox fetch and custom projection reducer replay the graph identically.
    outbox_entries = led.fetch_outbox()
    outbox_graph = graph_from_ledger_events(entry.event for entry in outbox_entries)
    assert outbox_graph.snapshot() == graph.snapshot()

    def reducer(state: dict[str, Any], ledger_event: Any) -> dict[str, Any]:
        graph_event = decode_graph_event_from_ledger(ledger_event)
        if graph_event is None:
            return state
        next_state = copy.deepcopy(state)
        next_state.setdefault("graph_events", []).append(graph_event.to_dict())
        return next_state

    projection = led.consume_outbox("graph-projector", reducer=reducer)
    assert projection.consumed == len(ledger_events)
    stored_events = led.get_projection_state("graph-projector")
    assert stored_events is not None
    assert len(stored_events["graph_events"]) == len(graph.events)
    projected_graph = DependencyGraph.from_events(stored_events["graph_events"])
    assert projected_graph.snapshot() == graph.snapshot()
    assert projected_graph.digest() == graph.digest()

    # Idempotent projection cursor: re-running consumes nothing and keeps state.
    again = led.consume_outbox("graph-projector", reducer=reducer)
    assert again.consumed == 0
    assert again.state_digest == projection.state_digest
    assert led.assert_view_consistent().digest
    led.close()
