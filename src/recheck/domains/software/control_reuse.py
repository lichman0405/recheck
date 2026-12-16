"""Proof that software tasks reuse the P1-P3 control stack unchanged.

A software task runs on the same P1.1 ``Ledger``, P1.2 ``DependencyGraph`` and
P3.1 ``ControlController`` (event recording, takeover handoff, read-only review,
budget and lease protection).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from recheck.control import ControlController, DeterministicHarnessRegistry, RunIdentity, Workspace
from recheck.core import Ledger
from recheck.core.graph import DependencyGraph, encode_graph_event_for_ledger, graph_from_ledger_events
from recheck.protocol.canonical import canonical_hash
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode


def build_software_dependency_graph(
    modules: tuple[str, ...] = ("shared", "feature_a", "feature_b", "independent"),
    check_ids: tuple[str, ...] = ("check:feature_a", "check:feature_b", "check:independent"),
    *,
    unreliable_dependency_manifests: tuple[str, ...] = (),
) -> DependencyGraph:
    """Build the P1.2 graph for the software task structure.

    ``shared`` feeds ``feature_a`` and ``feature_b`` through verified edges;
    ``independent`` stands alone.  A check node without a verified incoming
    dependency edge gets the graph's ``missing_reliable_dependency`` coverage
    gap.
    """
    graph = DependencyGraph()

    def scope_for(source_id: str) -> dict[str, Any]:
        return {
            "domain": "software",
            "source_id": source_id,
            "instrument_id": None,
            "is_complete": True,
        }

    for module in modules:
        graph.add_node(f"module:{module}", kind="evidence", scope=scope_for(module))
    graph.add_edge("module:shared", "module:feature_a", "verified")
    graph.add_edge("module:shared", "module:feature_b", "verified")

    check_inputs = {
        "check:feature_a": ("module:feature_a",),
        "check:feature_b": ("module:feature_b",),
        "check:independent": ("module:independent",),
    }
    for check_id in check_ids:
        graph.add_node(check_id, kind="claim", scope=scope_for(check_id.split(":", 1)[-1]))
        if check_id in unreliable_dependency_manifests:
            # Deliberately omit the verified dependency edge so the P1.2
            # coverage-gap rule reports `missing_reliable_dependency`.
            continue
        for upstream in check_inputs.get(check_id, ()):
            edge_kind = "verified"
            graph.add_edge(upstream, check_id, edge_kind)
    return graph


def analyze_change_with_graph(
    graph: DependencyGraph,
    *,
    changed_module: str,
    check_ids: tuple[str, ...] = ("check:feature_a", "check:feature_b", "check:independent"),
) -> dict[str, Any]:
    """Supersede a changed module version and report affected checks."""
    old_node = f"module:{changed_module}"
    new_node = f"module:{changed_module}@next"
    working = DependencyGraph(graph.events)
    if new_node not in working.snapshot()["nodes"]:
        working.add_node(
            new_node,
            kind="evidence",
            scope={
                "domain": "software",
                "source_id": f"{changed_module}@next",
                "instrument_id": None,
                "is_complete": True,
            },
        )
    working.supersede(old_node, new_node)
    snapshot = working.snapshot()
    recheck_nodes = list(snapshot["recheck_nodes"])
    affected_checks = sorted(node for node in recheck_nodes if node in set(check_ids))
    unaffected_checks = sorted(check_id for check_id in check_ids if check_id not in affected_checks)
    return {
        "snapshot": snapshot,
        "digest": working.digest(),
        "recheck_nodes": recheck_nodes,
        "affected_checks": affected_checks,
        "unaffected_checks": unaffected_checks,
        "coverage_gap_nodes": list(snapshot["coverage_gap_nodes"]),
    }


def run_control_reuse_proof(
    root: Path | str,
    *,
    project_files: Mapping[str, bytes | str] | None = None,
    check_receipts: list[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Exercise Ledger + DependencyGraph + ControlController for a software task."""
    root_path = Path(root)
    files = dict(project_files or {"src/shared.rs": "pub fn v() -> i32 { 1 }\n"})
    receipts = list(check_receipts or [])
    identity = RunIdentity(
        task_data_hash="sha256:" + "1" * 64,
        task_config_hash="sha256:" + "2" * 64,
        grading_policy_version="software-grading-v1",
        tool_versions={"sure": "sure-0.1.2", "recheck-fixed-checker": "v1"},
        run_identity="p42-software-reuse-proof",
    )
    registry = DeterministicHarnessRegistry(realtime_inject=True)
    controller = ControlController(root_path / "control", registry=registry)
    proof: dict[str, Any] = {}
    try:
        scope = ("exp-p42-software", "main", "ep-software")
        session = controller.initialize_scope(
            *scope,
            actor="claude-dev",
            harness="claude",
            goal="Ship software fixture with full check receipts",
            budget=12,
            workspace_files=files,
            identity=identity.to_comparable_dict(),
        )
        session.write_file("NOTES.md", "software task notes\n")
        commit = session.commit_workspace("initial software workspace")

        # P1.1 ledger: record each software check receipt (budgeted).
        recorded_receipts: list[str] = []
        for idx, receipt in enumerate(receipts):
            check_id = str(receipt.get("check_id", f"check:{idx}"))
            input_digest = str(receipt.get("input_digest") or canonical_hash({"check": check_id}))
            artifact_hash = receipt.get("artifact_hash")
            committed = session.record_receipt(
                idempotency_key=f"software-receipt:{check_id}",
                tool_name="recheck.software.fixed_check",
                input_hash=input_digest,
                cost=1,
                status="applied",
                payload={
                    "check_id": check_id,
                    "result": receipt.get("result"),
                    "receipt_hash": receipt.get("receipt_hash"),
                    "input_digest": input_digest,
                    "artifact_hash": artifact_hash,
                },
                output_hash=artifact_hash if isinstance(artifact_hash, str) and len(artifact_hash) == 71 else None,
            )
            recorded_receipts.append(committed.receipt.receipt_id)

        # P1.2 dependency graph: persist events through the same ledger.
        graph = build_software_dependency_graph()
        for graph_event in graph.events:
            payload = encode_graph_event_for_ledger(graph_event)
            session.record_receipt(
                idempotency_key=f"software-graph:{graph_event.seq}",
                tool_name="recheck.dependency_graph.append",
                input_hash=canonical_hash(payload),
                cost=0,
                status="applied",
                payload=payload,
            )
        ledger_events = controller.ledger.get_events(scope)
        rebuilt_graph = graph_from_ledger_events(ledger_events)
        graph_rebuilt_matches = (
            rebuilt_graph.cursor == graph.cursor
            and rebuilt_graph.snapshot() == graph.snapshot()
            and rebuilt_graph.digest() == graph.digest()
        )
        change = analyze_change_with_graph(rebuilt_graph, changed_module="shared")
        gap_graph = build_software_dependency_graph(unreliable_dependency_manifests=("check:independent",))
        gap_snapshot = gap_graph.snapshot()
        coverage_gap_codes = {
            node: list(info["coverage_gaps"])
            for node, info in gap_snapshot["nodes"].items()
            if info["coverage_gaps"]
        }

        # P3.1 read-only review: read committed snapshot, refuse writes, keep lease.
        review = controller.review(
            scope, actor="reviewer", idempotency_key="p42-review-1", reviewer="antigravity"
        )
        review_read_events = len(review.read_events())
        review_read_files = review.list_committed_files()
        review_read_contents = review.read_committed_file("NOTES.md").decode("utf-8")
        review_write_rejected = False
        try:
            review.write_file("illegal.txt", "nope")
        except ProtocolError as exc:
            review_write_rejected = exc.code == ProtocolErrorCode.CONTROL_READ_ONLY
        view_after_review = controller.inspect(scope, idempotency_key="p42-after-review")
        lease_untouched_by_review = view_after_review["active_writer"] == "claude-dev"

        # P1.1/P3.1 budget, retry and lease protection across pause/resume/takeover.
        session.increment_retry_count(1)
        session.dispatch_tool("op-p42-pending", "software_fixed_check", 2)
        view_before_pause = controller.inspect(scope, idempotency_key="p42-before-pause")
        pause_receipt = controller.pause(
            scope, actor="operator", idempotency_key="p42-pause-1", reason="operator pause for software recheck"
        )
        view_paused = controller.inspect(scope, idempotency_key="p42-paused")
        old_token_blocked = 0
        old_token_errors: list[str] = []
        try:
            controller.ledger.record_receipt(
                session.token,
                idempotency_key="p42-old-token-write",
                tool_name="software_fixed_check",
                input_hash="sha256:" + "a" * 64,
                cost=1,
                expected_version=controller.ledger.get_scope_version(scope),
                status="applied",
                payload={"stale": True},
            )
        except ProtocolError as exc:
            old_token_blocked += 1
            old_token_errors.append(exc.code.value)
        try:
            session.write_file("stale.txt", "blocked")
        except ProtocolError as exc:
            old_token_blocked += 1
            old_token_errors.append(exc.code.value)

        resume_receipt = controller.resume(
            scope,
            actor="claude-dev",
            harness="claude",
            idempotency_key="p42-resume-1",
            identity=identity.to_comparable_dict(),
        )
        inject_receipt = controller.inject(
            scope,
            actor="operator",
            idempotency_key="p42-inject-1",
            message_id="msg-p42-1",
            message="shared component changed; recheck affected features",
        )
        view_resumed = controller.inspect(scope, idempotency_key="p42-resumed")
        session.refresh_token()
        takeover_receipt = controller.takeover(
            scope,
            actor="operator",
            target_actor="codex-dev",
            target_harness="codex",
            idempotency_key="p42-takeover-1",
            reason="hand off software recheck to codex",
        )
        view_takeover = controller.inspect(scope, idempotency_key="p42-after-takeover")
        handoff = controller.load_handoff(takeover_receipt.detail["handoff_id"])
        try:
            controller.ledger.record_receipt(
                session.token,
                idempotency_key="p42-stale-epoch-write",
                tool_name="software_fixed_check",
                input_hash="sha256:" + "b" * 64,
                cost=1,
                expected_version=controller.ledger.get_scope_version(scope),
                status="applied",
                payload={"stale": True},
            )
        except ProtocolError as exc:
            old_token_blocked += 1
            old_token_errors.append(exc.code.value)

        fork_receipt = controller.fork(
            scope,
            actor="operator",
            new_branch_id="experiment-branch",
            cursor=controller.ledger.get_scope_version(scope),
            idempotency_key="p42-fork-1",
            new_actor="fork-worker",
            harness="pi",
        )

        budget_before = dict(view_before_pause["budget"])
        budget_paused = dict(view_paused["budget"])
        budget_resumed = dict(view_resumed["budget"])
        budget_takeover = dict(view_takeover["budget"])
        expected_spent = len(recorded_receipts)
        proof = {
            "scope": list(scope),
            "ledger": {
                "event_count": len(ledger_events),
                "receipt_count": len(recorded_receipts),
                "commit_snapshot_ref": commit.snapshot_ref,
                "all_receipts_recorded": len(recorded_receipts) == len(receipts),
            },
            "dependency_graph": {
                "nodes": sorted(rebuilt_graph.snapshot()["nodes"].keys()),
                "edges": rebuilt_graph.snapshot()["edges"],
                "rebuilt_matches": graph_rebuilt_matches,
                "shared_change_recheck_nodes": change["recheck_nodes"],
                "affected_checks": change["affected_checks"],
                "unaffected_checks": change["unaffected_checks"],
                "after_change_digest": change["digest"],
                "coverage_gap_codes": coverage_gap_codes,
            },
            "read_only_review": {
                "session_id": review.session_id,
                "event_cursor": review.event_cursor,
                "events_read": review_read_events,
                "committed_files": review_read_files,
                "notes_read": review_read_contents.strip(),
                "write_rejected": review_write_rejected,
                "lease_untouched": lease_untouched_by_review,
                "received_status": review.receipt.status,
            },
            "control": {
                "pause_status": pause_receipt.status,
                "pause_epoch_before": pause_receipt.epoch_before,
                "pause_epoch_after": pause_receipt.epoch_after,
                "paused_flag": view_paused["paused"],
                "inject_status": inject_receipt.status,
                "resume_status": resume_receipt.status,
                "resume_epoch_after": resume_receipt.epoch_after,
                "takeover_status": takeover_receipt.status,
                "takeover_epoch_after": takeover_receipt.epoch_after,
                "active_writer_after_takeover": view_takeover["active_writer"],
                "handoff_id": handoff.handoff_id,
                "handoff_goal": handoff.goal,
                "handoff_remaining_budget": handoff.remaining_budget,
                "handoff_pending_operations": [
                    {"operation_id": op.operation_id, "status": op.status, "reserved_cost": op.reserved_cost}
                    for op in handoff.pending_operations
                ],
                "fork_status": fork_receipt.status,
                "fork_new_branch": fork_receipt.detail.get("new_branch_id"),
            },
            "budget_and_lease": {
                "budget_before_pause": budget_before,
                "budget_paused": budget_paused,
                "budget_resumed": budget_resumed,
                "budget_after_takeover": budget_takeover,
                "expected_spent": expected_spent,
                "budget_preserved_across_pause_resume_takeover": (
                    budget_before == budget_paused == budget_resumed == budget_takeover
                ),
                "retry_count_preserved": (
                    view_before_pause["retry_count"]
                    == view_paused["retry_count"]
                    == view_resumed["retry_count"]
                    == view_takeover["retry_count"]
                    == 1
                ),
                "pending_operation_after_pause": [
                    {"operation_id": op["operation_id"], "status": op["status"]}
                    for op in view_paused["pending_operations"]
                ],
                "old_token_blocked_count": old_token_blocked,
                "old_token_errors": old_token_errors,
                "lease_revoked_on_pause": view_paused["active_writer"] is None,
            },
        }
        proof["passed"] = bool(
            proof["ledger"]["all_receipts_recorded"]
            and graph_rebuilt_matches
            and change["affected_checks"] == ["check:feature_a", "check:feature_b"]
            and change["unaffected_checks"] == ["check:independent"]
            and any(
                "missing_reliable_dependency" in codes
                for codes in coverage_gap_codes.values()
            )
            and review_write_rejected
            and lease_untouched_by_review
            and pause_receipt.status == "applied"
            and resume_receipt.status == "applied"
            and takeover_receipt.status == "applied"
            and inject_receipt.status == "applied"
            and fork_receipt.status == "applied"
            and proof["budget_and_lease"]["budget_preserved_across_pause_resume_takeover"]
            and proof["budget_and_lease"]["retry_count_preserved"]
            and old_token_blocked >= 2
            and view_paused["paused"] is True
            and view_takeover["active_writer"] == "codex-dev"
            and handoff.goal.startswith("Ship software fixture")
        )
    finally:
        controller.close()
    return proof
