"""Tests for the training lineage DAG, revocation propagation and release gate."""

from __future__ import annotations

from pathlib import Path
import sqlite3

import pytest

from recheck.protocol.canonical import canonical_hash
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode
from recheck.training.admission import (
    GroupAdmissionDecision,
    RejectionCode,
    RejectionReason,
)
from recheck.training.lineage import (
    BatchNode,
    CheckpointNode,
    EvidenceNode,
    TrajectoryNode,
    TrainingLineageStore,
    compute_batch_digest,
)

CONFIG_DIGEST = "sha256:" + "1" * 64
LOCK_DIGEST = "sha256:" + "2" * 64


def _admitted(group_id: str, family: str = "fam_x") -> GroupAdmissionDecision:
    body = {
        "group_id": group_id,
        "admitted": True,
        "sample_ids": [f"{group_id}_s0"],
        "failing_sample_ids": [],
        "dropped_sample_ids": [],
        "reason_codes": [],
        "reasons": [],
        "family_id": family,
    }
    return GroupAdmissionDecision(
        group_id=group_id,
        admitted=True,
        sample_ids=(f"{group_id}_s0",),
        failing_sample_ids=(),
        dropped_sample_ids=(),
        reasons=(),
        reason_codes=(),
        family_id=family,
        decision_digest=canonical_hash(body),
    )


def _quarantined(group_id: str, code: str = "nan_or_non_finite_reward") -> GroupAdmissionDecision:
    reason = RejectionReason(
        code=code,
        message="quarantined for test",
        sample_id=f"{group_id}_s0",
        subcode="test",
    )
    body = {
        "group_id": group_id,
        "admitted": False,
        "sample_ids": [f"{group_id}_s0"],
        "failing_sample_ids": [f"{group_id}_s0"],
        "dropped_sample_ids": [f"{group_id}_s0"],
        "reason_codes": [code],
        "reasons": [reason.to_dict()],
        "family_id": "fam_x",
    }
    return GroupAdmissionDecision(
        group_id=group_id,
        admitted=False,
        sample_ids=(f"{group_id}_s0",),
        failing_sample_ids=(f"{group_id}_s0",),
        dropped_sample_ids=(f"{group_id}_s0",),
        reasons=(reason,),
        reason_codes=(code,),
        family_id="fam_x",
        decision_digest=canonical_hash(body),
    )


def _register_evidence(
    store: TrainingLineageStore,
    evidence_id: str,
    raw_event_id: str,
    domain: str = "materials",
    payload: object | None = None,
) -> EvidenceNode:
    return store.register_evidence(
        EvidenceNode(
            evidence_id=evidence_id,
            version="1",
            raw_event_id=raw_event_id,
            content_hash=canonical_hash(payload or {"evidence": evidence_id}),
            domain=domain,
            status="active",
        )
    )


def _register_trajectory(
    store: TrainingLineageStore,
    trajectory_id: str,
    group_id: str,
    evidence_ids: tuple[str, ...],
    raw_event_ids: tuple[str, ...],
    *,
    scenario_id: str | None = None,
    family_id: str = "fam_x",
) -> TrajectoryNode:
    return store.register_trajectory(
        TrajectoryNode(
            trajectory_id=trajectory_id,
            group_id=group_id,
            scenario_id=scenario_id or f"scn_{group_id}",
            family_id=family_id,
            evidence_ids=evidence_ids,
            raw_event_ids=raw_event_ids,
            receipt_hashes=(canonical_hash({"receipt": trajectory_id}),),
            policy_version="recheck-policy-v1",
        )
    )


def _register_batch(
    store: TrainingLineageStore,
    batch_id: str,
    step: int,
    group_ids: tuple[str, ...],
    trajectory_ids: tuple[str, ...],
    **kwargs: object,
) -> BatchNode:
    return store.register_batch(
        BatchNode(
            batch_id=batch_id,
            step=step,
            group_ids=group_ids,
            trajectory_ids=trajectory_ids,
            batch_digest=compute_batch_digest(
                step=step,
                group_ids=group_ids,
                trajectory_ids=trajectory_ids,
                config_digest=CONFIG_DIGEST,
                lock_digest=LOCK_DIGEST,
            ),
            config_digest=CONFIG_DIGEST,
            lock_digest=LOCK_DIGEST,
        ),
        **kwargs,  # type: ignore[arg-type]
    )


def _register_checkpoint(
    store: TrainingLineageStore,
    checkpoint_id: str,
    parent: str | None,
    batch_ids: tuple[str, ...],
    step: int,
) -> CheckpointNode:
    return store.register_checkpoint(
        CheckpointNode(
            checkpoint_id=checkpoint_id,
            parent_checkpoint_id=parent,
            batch_ids=batch_ids,
            step=step,
            param_digest=canonical_hash({"checkpoint": checkpoint_id}),
        )
    )


def build_world(tmp_path: Path, name: str = "lineage.sqlite3") -> dict:
    store = TrainingLineageStore(tmp_path / name)
    for group_id in ("g1", "g2", "g3", "g4"):
        store.record_admission_decision(_admitted(group_id))
    store.record_admission_decision(_quarantined("g_quarantined"))
    for evidence_id, raw_event_id, domain in (
        ("ev_shared_1", "evt-raw-shared-1", "materials"),
        ("ev_clean_1", "evt-raw-clean-1", "materials"),
        ("ev_clean_2", "evt-raw-clean-2", "software"),
        ("ev_clean_3", "evt-raw-clean-3", "materials"),
        ("ev_clean_only", "evt-raw-clean-only", "software"),
    ):
        _register_evidence(store, evidence_id, raw_event_id, domain)
    _register_trajectory(
        store,
        "traj_step1",
        "g1",
        ("ev_shared_1", "ev_clean_1"),
        ("evt-raw-shared-1", "evt-raw-clean-1"),
    )
    _register_trajectory(
        store, "traj_step2", "g2", ("ev_clean_2",), ("evt-raw-clean-2",)
    )
    _register_trajectory(
        store, "traj_step3", "g3", ("ev_clean_3",), ("evt-raw-clean-3",)
    )
    _register_trajectory(
        store, "traj_clean", "g4", ("ev_clean_only",), ("evt-raw-clean-only",)
    )
    _register_batch(store, "batch_1", 1, ("g1",), ("traj_step1",))
    _register_batch(store, "batch_2", 2, ("g2",), ("traj_step2",))
    _register_batch(store, "batch_3", 3, ("g3",), ("traj_step3",))
    _register_batch(store, "batch_clean", 1, ("g4",), ("traj_clean",))
    _register_checkpoint(store, "base_ckpt", None, (), 0)
    _register_checkpoint(store, "ckpt_step1", "base_ckpt", ("batch_1",), 1)
    _register_checkpoint(store, "ckpt_step2", "ckpt_step1", ("batch_2",), 2)
    _register_checkpoint(store, "ckpt_step3", "ckpt_step2", ("batch_3",), 3)
    _register_checkpoint(store, "ckpt_clean_branch", "base_ckpt", ("batch_clean",), 1)
    return {
        "store": store,
        "path": tmp_path / name,
        "checkpoints": (
            "base_ckpt",
            "ckpt_step1",
            "ckpt_step2",
            "ckpt_step3",
            "ckpt_clean_branch",
        ),
    }


# ---------------------------------------------------------------------------
# Registration invariants
# ---------------------------------------------------------------------------


def test_evidence_and_trajectory_registration_and_conflicts(tmp_path: Path) -> None:
    store = TrainingLineageStore(tmp_path / "reg.sqlite3")
    node = _register_evidence(store, "ev_1", "evt-1")
    assert store.register_evidence(node) == node  # idempotent
    assert store.get_evidence("ev_1") == node
    with pytest.raises(ProtocolError) as exc:
        store.register_evidence(
            EvidenceNode(
                evidence_id="ev_1",
                version="2",
                raw_event_id="evt-1",
                content_hash=canonical_hash({"other": True}),
                domain="materials",
            )
        )
    assert exc.value.code == ProtocolErrorCode.LINEAGE_CONFLICT

    with pytest.raises(ProtocolError) as exc2:
        _register_trajectory(store, "traj_bad", "g1", ("ev_missing",), ("evt-1",))
    assert exc2.value.code == ProtocolErrorCode.LINEAGE_UNKNOWN_NODE

    traj = _register_trajectory(store, "traj_1", "g1", ("ev_1",), ("evt-1",))
    assert store.register_trajectory(traj) == traj  # idempotent
    assert store.get_trajectory("traj_1") == traj
    with pytest.raises(ProtocolError) as exc3:
        store.register_trajectory(
            TrajectoryNode(
                trajectory_id="traj_1",
                group_id="g2",
                scenario_id="scn",
                family_id="fam",
                evidence_ids=("ev_1",),
                raw_event_ids=("evt-1",),
                receipt_hashes=(),
                policy_version="recheck-policy-v1",
            )
        )
    assert exc3.value.code == ProtocolErrorCode.LINEAGE_CONFLICT
    store.close()


def test_batch_registration_rejects_unadmitted_quarantined_and_revoked(
    tmp_path: Path,
) -> None:
    store = TrainingLineageStore(tmp_path / "batch.sqlite3")
    store.record_admission_decision(_admitted("g_ok"))
    store.record_admission_decision(_quarantined("g_bad"))
    _register_evidence(store, "ev_a", "evt-a")
    _register_trajectory(store, "traj_ok", "g_ok", ("ev_a",), ("evt-a",))

    # Un-admitted (no admission record) group rejected.
    _register_trajectory(store, "traj_unadmitted", "g_unadmitted", ("ev_a",), ("evt-a",))
    with pytest.raises(ProtocolError) as exc:
        _register_batch(
            store, "b_unadmitted", 1, ("g_unadmitted",), ("traj_unadmitted",)
        )
    assert exc.value.code == ProtocolErrorCode.LINEAGE_BATCH_REJECTED

    # Quarantined group rejected even with explicit admission list not including it.
    _register_trajectory(store, "traj_bad", "g_bad", ("ev_a",), ("evt-a",))
    with pytest.raises(ProtocolError) as exc2:
        _register_batch(store, "b_bad", 1, ("g_bad",), ("traj_bad",))
    assert exc2.value.code == ProtocolErrorCode.LINEAGE_BATCH_REJECTED

    # Explicit admitted_groups allows a batch without prior admission record.
    _register_evidence(store, "ev_b", "evt-b")
    _register_trajectory(store, "traj_explicit", "g_explicit", ("ev_b",), ("evt-b",))
    batch = _register_batch(
        store,
        "b_explicit",
        1,
        ("g_explicit",),
        ("traj_explicit",),
        admitted_groups=("g_explicit",),
    )
    assert batch.status == "active"
    assert store.get_admission_status("g_explicit") == "admitted"
    # Same explicit group cannot also be quarantined.
    with pytest.raises(ProtocolError) as exc3:
        store.register_batch(
            BatchNode(
                batch_id="b_conflict",
                step=1,
                group_ids=("g_explicit",),
                trajectory_ids=("traj_explicit",),
                batch_digest=canonical_hash({"b": "conflict"}),
                config_digest=CONFIG_DIGEST,
                lock_digest=LOCK_DIGEST,
            ),
            quarantined_groups=("g_explicit",),
        )
    assert exc3.value.code == ProtocolErrorCode.LINEAGE_CONFLICT

    # Reliable admitted batch succeeds.
    ok_batch = _register_batch(store, "b_ok", 1, ("g_ok",), ("traj_ok",))
    assert ok_batch.batch_id == "b_ok"
    # Idempotent re-registration.
    assert _register_batch(store, "b_ok", 1, ("g_ok",), ("traj_ok",)) == ok_batch
    # Conflicting re-registration rejected.
    with pytest.raises(ProtocolError) as exc4:
        _register_batch(store, "b_ok", 2, ("g_ok",), ("traj_ok",))
    assert exc4.value.code == ProtocolErrorCode.LINEAGE_CONFLICT

    # Already-revoked evidence rejects a new batch.
    _register_evidence(store, "ev_rev", "evt-rev")
    _register_trajectory(store, "traj_rev", "g_ok", ("ev_rev",), ("evt-rev",))
    store.revoke_evidence(
        "ev_rev", reason="test revoke", revocation_event_id="rev_test_1"
    )
    with pytest.raises(ProtocolError) as exc5:
        _register_batch(store, "b_after_revoke", 2, ("g_ok",), ("traj_rev",))
    assert exc5.value.code == ProtocolErrorCode.LINEAGE_BATCH_REJECTED
    assert exc5.value.details["revoked_evidence_ids"] == ["ev_rev"]
    store.close()


def test_checkpoint_registration_rejects_unknowns_cycles_and_frozen_batches(
    tmp_path: Path,
) -> None:
    world = build_world(tmp_path)
    store: TrainingLineageStore = world["store"]

    with pytest.raises(ProtocolError) as exc_unknown_parent:
        _register_checkpoint(store, "ckpt_x", "missing_parent", (), 1)
    assert exc_unknown_parent.value.code == ProtocolErrorCode.LINEAGE_UNKNOWN_NODE

    with pytest.raises(ProtocolError) as exc_unknown_batch:
        _register_checkpoint(store, "ckpt_y", "base_ckpt", ("missing_batch",), 1)
    assert exc_unknown_batch.value.code == ProtocolErrorCode.LINEAGE_UNKNOWN_NODE

    with pytest.raises(ProtocolError) as exc_self:
        _register_checkpoint(store, "ckpt_self", "ckpt_self", (), 1)
    assert exc_self.value.code == ProtocolErrorCode.LINEAGE_CYCLE

    # Build cycle attempt: ckpt-a (root) -> ckpt-b -> attempt ckpt-a with parent ckpt-b.
    _register_checkpoint(store, "ckpt-a", None, (), 10)
    _register_checkpoint(store, "ckpt-b", "ckpt-a", (), 11)
    with pytest.raises(ProtocolError) as exc_cycle:
        _register_checkpoint(store, "ckpt-a", "ckpt-b", (), 12)
    assert exc_cycle.value.code == ProtocolErrorCode.LINEAGE_CYCLE

    # Idempotent checkpoint registration returns existing.
    existing = _register_checkpoint(store, "ckpt_step1", "base_ckpt", ("batch_1",), 1)
    assert existing.checkpoint_id == "ckpt_step1"
    assert existing.release_status == "eligible"

    # After revocation, frozen batch cannot be appended to a new checkpoint.
    store.revoke_evidence(
        "ev_shared_1",
        reason="upstream revision",
        revocation_event_id="rev_shared_1",
    )
    with pytest.raises(ProtocolError) as exc_frozen:
        _register_checkpoint(store, "ckpt_illegal", "ckpt_clean_branch", ("batch_1",), 2)
    assert exc_frozen.value.code == ProtocolErrorCode.LINEAGE_BATCH_FROZEN

    # A new checkpoint descending from a tainted parent is automatically blocked_tainted.
    child = _register_checkpoint(
        store, "ckpt_child_of_tainted", "ckpt_step3", ("batch_2",), 4
    )
    assert child.release_status == "blocked_tainted"
    verdict = store.evaluate_checkpoint_release("ckpt_child_of_tainted")
    assert verdict.release_allowed is False
    assert verdict.error_code == ProtocolErrorCode.LINEAGE_TAINTED.value
    assert verdict.recommended_clean_base_checkpoint == "base_ckpt"
    store.close()


# ---------------------------------------------------------------------------
# Backward tracing
# ---------------------------------------------------------------------------


def test_trace_batch_and_checkpoint_to_raw_events(tmp_path: Path) -> None:
    world = build_world(tmp_path)
    store: TrainingLineageStore = world["store"]

    batch_trace = store.trace_batch_to_raw_events("batch_1")
    assert batch_trace["batch"]["batch_id"] == "batch_1"
    assert [g["group_id"] for g in batch_trace["groups"]] == ["g1"]
    assert [t["trajectory_id"] for t in batch_trace["trajectories"]] == ["traj_step1"]
    assert [e["evidence_id"] for e in batch_trace["evidence_items"]] == [
        "ev_clean_1",
        "ev_shared_1",
    ]
    assert batch_trace["raw_event_ids"] == ["evt-raw-clean-1", "evt-raw-shared-1"]
    assert batch_trace["provenance_digest"].startswith("sha256:")
    assert (
        store.trace_batch_to_raw_events("batch_1")["provenance_digest"]
        == batch_trace["provenance_digest"]
    )
    with pytest.raises(ProtocolError) as exc:
        store.trace_batch_to_raw_events("missing_batch")
    assert exc.value.code == ProtocolErrorCode.LINEAGE_UNKNOWN_NODE

    trace = store.trace_checkpoint_to_raw_events("ckpt_step3")
    assert trace["lineage_order"] == [
        "base_ckpt",
        "ckpt_step1",
        "ckpt_step2",
        "ckpt_step3",
    ]
    assert trace["ancestor_checkpoint_ids"] == [
        "base_ckpt",
        "ckpt_step1",
        "ckpt_step2",
    ]
    assert [b["batch_id"] for b in trace["batches"]] == [
        "batch_1",
        "batch_2",
        "batch_3",
    ]
    assert [g["group_id"] for g in trace["groups"]] == ["g1", "g2", "g3"]
    assert [t["trajectory_id"] for t in trace["trajectories"]] == [
        "traj_step1",
        "traj_step2",
        "traj_step3",
    ]
    assert [e["evidence_id"] for e in trace["evidence_items"]] == [
        "ev_clean_1",
        "ev_clean_2",
        "ev_clean_3",
        "ev_shared_1",
    ]
    assert trace["raw_event_ids"] == [
        "evt-raw-clean-1",
        "evt-raw-clean-2",
        "evt-raw-clean-3",
        "evt-raw-shared-1",
    ]
    assert "evt-raw-clean-only" not in trace["raw_event_ids"]
    assert trace["provenance_digest"].startswith("sha256:")
    assert (
        store.trace_checkpoint_to_raw_events("ckpt_step3")["provenance_digest"]
        == trace["provenance_digest"]
    )

    clean_trace = store.trace_checkpoint_to_raw_events("ckpt_clean_branch")
    assert clean_trace["lineage_order"] == ["base_ckpt", "ckpt_clean_branch"]
    assert clean_trace["raw_event_ids"] == ["evt-raw-clean-only"]
    assert clean_trace["batches"][0]["batch_id"] == "batch_clean"

    with pytest.raises(ProtocolError) as exc2:
        store.trace_checkpoint_to_raw_events("missing_checkpoint")
    assert exc2.value.code == ProtocolErrorCode.LINEAGE_UNKNOWN_NODE
    store.close()


# ---------------------------------------------------------------------------
# Revocation propagation, release gate and clean sibling preservation
# ---------------------------------------------------------------------------


def test_revocation_impact_exact_propagation_and_release_gate(tmp_path: Path) -> None:
    world = build_world(tmp_path)
    store: TrainingLineageStore = world["store"]
    checkpoints = world["checkpoints"]

    pre = {cp: store.evaluate_checkpoint_release(cp) for cp in checkpoints}
    assert all(verdict.release_allowed for verdict in pre.values())
    assert all(verdict.status == "allowed" for verdict in pre.values())
    assert all(verdict.error_code is None for verdict in pre.values())

    impact = store.revoke_evidence(
        "ev_shared_1",
        reason="upstream instrument report revised",
        revocation_event_id="rev_shared_1",
    )
    assert impact.evidence_id == "ev_shared_1"
    assert impact.revocation_event_id == "rev_shared_1"
    assert impact.affected_trajectories == ("traj_step1",)
    assert impact.affected_groups == ("g1",)
    assert impact.affected_batches == ("batch_1",)
    assert impact.affected_checkpoints == (
        "ckpt_step1",
        "ckpt_step2",
        "ckpt_step3",
    )
    assert impact.unaffected_batches == ("batch_2", "batch_3", "batch_clean")
    assert impact.unaffected_checkpoints == ("base_ckpt", "ckpt_clean_branch")
    assert impact.clean_retrain_base_checkpoints == ("base_ckpt",)
    assert impact.affected_raw_event_ids == ("evt-raw-shared-1",)
    assert "ckpt_clean_branch" in impact.proved_clean_eligible_checkpoints
    assert "base_ckpt" in impact.proved_clean_eligible_checkpoints

    # Persisted node statuses.
    assert store.get_evidence("ev_shared_1").status == "revoked"
    assert store.get_evidence("ev_clean_1").status == "active"
    assert store.get_batch("batch_1").status == "frozen_revoked"
    assert store.get_batch("batch_2").status == "active"
    assert store.get_batch("batch_3").status == "active"
    assert store.get_batch("batch_clean").status == "active"
    for cp in ("ckpt_step1", "ckpt_step2", "ckpt_step3"):
        assert store.get_checkpoint(cp).release_status == "blocked_tainted"
    for cp in ("base_ckpt", "ckpt_clean_branch"):
        assert store.get_checkpoint(cp).release_status == "eligible"

    # Release verdicts: direct + transitive descendants blocked, clean sibling allowed.
    step1 = store.evaluate_checkpoint_release("ckpt_step1")
    assert step1.release_allowed is False
    assert step1.status == "blocked"
    assert step1.error_code == ProtocolErrorCode.LINEAGE_TAINTED.value == "RECHECK_E_LINEAGE_TAINTED"
    assert step1.tainted_evidence_ids == ("ev_shared_1",)
    assert step1.tainted_batch_ids == ("batch_1",)
    assert step1.tainted_ancestor_checkpoints == ()
    assert step1.recommended_clean_base_checkpoint == "base_ckpt"
    assert step1.provenance
    assert step1.provenance[0]["evidence_id"] == "ev_shared_1"
    assert step1.provenance[0]["raw_event_id"] == "evt-raw-shared-1"
    assert step1.provenance[0]["chain"]["batch_ids"] == ["batch_1"]
    assert step1.provenance[0]["chain"]["group_ids"] == ["g1"]
    assert step1.provenance[0]["chain"]["trajectory_ids"] == ["traj_step1"]
    assert "evt-raw-shared-1" in step1.provenance[0]["chain"]["raw_event_ids"]
    assert step1.lineage_trace_digest.startswith("sha256:")
    assert step1.verdict_digest.startswith("sha256:")

    step2 = store.evaluate_checkpoint_release("ckpt_step2")
    assert step2.release_allowed is False
    assert step2.tainted_ancestor_checkpoints == ("ckpt_step1",)
    assert step2.tainted_batch_ids == ("batch_1",)
    assert step2.recommended_clean_base_checkpoint == "base_ckpt"

    step3 = store.evaluate_checkpoint_release("ckpt_step3")
    assert step3.release_allowed is False
    assert step3.tainted_ancestor_checkpoints == ("ckpt_step1", "ckpt_step2")
    assert step3.tainted_evidence_ids == ("ev_shared_1",)
    assert step3.tainted_batch_ids == ("batch_1",)
    assert step3.recommended_clean_base_checkpoint == "base_ckpt"
    assert any(
        item["evidence_id"] == "ev_shared_1"
        and item["raw_event_id"] == "evt-raw-shared-1"
        for item in step3.provenance
    )

    clean = store.evaluate_checkpoint_release("ckpt_clean_branch")
    assert clean.release_allowed is True
    assert clean.status == "allowed"
    assert clean.error_code is None
    assert clean.tainted_evidence_ids == ()
    assert clean.tainted_batch_ids == ()
    assert clean.tainted_ancestor_checkpoints == ()
    assert clean.recommended_clean_base_checkpoint is None
    assert clean.provenance == ()
    base = store.evaluate_checkpoint_release("base_ckpt")
    assert base.release_allowed is True

    assert store.assert_checkpoint_releasable("ckpt_clean_branch").release_allowed is True
    with pytest.raises(ProtocolError) as exc:
        store.assert_checkpoint_releasable("ckpt_step3")
    assert exc.value.code == ProtocolErrorCode.LINEAGE_TAINTED
    assert exc.value.details["error_code"] == "RECHECK_E_LINEAGE_TAINTED"
    assert exc.value.details["tainted_evidence_ids"] == ["ev_shared_1"]

    # Idempotent repeat with identical params.
    repeat = store.revoke_evidence(
        "ev_shared_1",
        reason="upstream instrument report revised",
        revocation_event_id="rev_shared_1",
    )
    assert repeat.to_dict() == impact.to_dict()

    # Conflicting params rejected.
    with pytest.raises(ProtocolError) as exc_conflict:
        store.revoke_evidence(
            "ev_shared_1",
            reason="different reason",
            revocation_event_id="rev_shared_1",
        )
    assert exc_conflict.value.code == ProtocolErrorCode.LINEAGE_REVOCATION_CONFLICT
    with pytest.raises(ProtocolError) as exc_conflict2:
        store.revoke_evidence(
            "ev_clean_1",
            reason="different evidence",
            revocation_event_id="rev_shared_1",
        )
    assert exc_conflict2.value.code == ProtocolErrorCode.LINEAGE_REVOCATION_CONFLICT
    with pytest.raises(ProtocolError) as exc_conflict3:
        store.revoke_evidence(
            "ev_shared_1",
            reason="same reason new event",
            revocation_event_id="rev_shared_2",
        )
    assert exc_conflict3.value.code == ProtocolErrorCode.LINEAGE_REVOCATION_CONFLICT
    with pytest.raises(ProtocolError) as exc_unknown:
        store.revoke_evidence(
            "ev_missing", reason="unknown", revocation_event_id="rev_missing"
        )
    assert exc_unknown.value.code == ProtocolErrorCode.LINEAGE_UNKNOWN_NODE
    store.close()


# ---------------------------------------------------------------------------
# Graph export + SQLite WAL persistence/reload
# ---------------------------------------------------------------------------


def test_export_graph_and_sqlite_wal_persistence(tmp_path: Path) -> None:
    world = build_world(tmp_path)
    store: TrainingLineageStore = world["store"]
    store.revoke_evidence(
        "ev_shared_1",
        reason="upstream revision",
        revocation_event_id="rev_persist",
    )
    graph = store.export_graph()
    trace_step3 = store.trace_checkpoint_to_raw_events("ckpt_step3")
    verdict_step3 = store.evaluate_checkpoint_release("ckpt_step3").to_dict()
    impact = store.revoke_evidence(
        "ev_shared_1",
        reason="upstream revision",
        revocation_event_id="rev_persist",
    )
    store.close()

    # Confirm WAL journal mode persisted on the database file.
    conn = sqlite3.connect(str(world["path"]))
    try:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    finally:
        conn.close()
    assert str(mode).lower() == "wal"

    # Reload from disk in a brand-new store instance.
    reopened = TrainingLineageStore(world["path"])
    graph_reloaded = reopened.export_graph()
    assert graph_reloaded["graph_digest"] == graph["graph_digest"]
    assert reopened.trace_checkpoint_to_raw_events("ckpt_step3")["provenance_digest"] == (
        trace_step3["provenance_digest"]
    )
    assert reopened.evaluate_checkpoint_release("ckpt_step3").to_dict() == verdict_step3
    assert reopened.get_evidence("ev_shared_1").status == "revoked"
    assert reopened.get_batch("batch_1").status == "frozen_revoked"
    assert reopened.get_checkpoint("ckpt_step3").release_status == "blocked_tainted"
    assert reopened.get_checkpoint("ckpt_clean_branch").release_status == "eligible"
    repeat = reopened.revoke_evidence(
        "ev_shared_1",
        reason="upstream revision",
        revocation_event_id="rev_persist",
    )
    assert repeat.to_dict() == impact.to_dict()
    # Clean sibling is still releasable after reload.
    assert reopened.assert_checkpoint_releasable("ckpt_clean_branch").release_allowed is True
    with pytest.raises(ProtocolError):
        reopened.assert_checkpoint_releasable("ckpt_step2")

    # Graph export structure.
    assert graph["schema_version"] == "recheck.training.lineage_graph.v1"
    assert graph["graph_digest"].startswith("sha256:")
    assert graph["revocations"][0]["evidence_id"] == "ev_shared_1"
    assert {e["evidence_id"] for e in graph["evidence"]} == {
        "ev_shared_1",
        "ev_clean_1",
        "ev_clean_2",
        "ev_clean_3",
        "ev_clean_only",
    }
    batch_status = {b["batch_id"]: b["status"] for b in graph["batches"]}
    assert batch_status["batch_1"] == "frozen_revoked"
    assert batch_status["batch_clean"] == "active"
    cp_status = {c["checkpoint_id"]: c["release_status"] for c in graph["checkpoints"]}
    assert cp_status["ckpt_step1"] == "blocked_tainted"
    assert cp_status["ckpt_step3"] == "blocked_tainted"
    assert cp_status["ckpt_clean_branch"] == "eligible"
    edge_kinds = {edge["kind"] for edge in graph["edges"]}
    assert {
        "trajectory_depends_on_evidence",
        "batch_contains_trajectory",
        "batch_contains_group",
        "checkpoint_parent",
        "checkpoint_trained_on_batch",
    } <= edge_kinds
    adm_status = {g["group_id"]: g["status"] for g in graph["admission_groups"]}
    assert adm_status["g1"] == "admitted"
    assert adm_status["g_quarantined"] == "quarantined"
    reopened.close()


def test_release_gate_unknown_checkpoint_raises(tmp_path: Path) -> None:
    store = TrainingLineageStore(tmp_path / "unknown.sqlite3")
    with pytest.raises(ProtocolError) as exc:
        store.evaluate_checkpoint_release("nope")
    assert exc.value.code == ProtocolErrorCode.LINEAGE_UNKNOWN_NODE
    with pytest.raises(ProtocolError) as exc2:
        store.assert_checkpoint_releasable("nope")
    assert exc2.value.code == ProtocolErrorCode.LINEAGE_UNKNOWN_NODE
    store.close()


# ---------------------------------------------------------------------------
# P6.1 round-02 adversarial regression probes
# ---------------------------------------------------------------------------


def test_release_gate_sibling_trajectory_revocation_has_full_provenance(
    tmp_path: Path,
) -> None:
    """PROBE_5B: sibling trajectory in same group taints batch and is traced."""
    path = tmp_path / "sibling.sqlite3"
    store = TrainingLineageStore(path)
    store.record_admission_decision(_admitted("g_shared"))
    _register_evidence(store, "ev_g_x", "evt-g-x")
    _register_evidence(store, "ev_g_y", "evt-g-y")
    _register_trajectory(
        store, "t_gx", "g_shared", ("ev_g_x",), ("evt-g-x",)
    )
    _register_trajectory(
        store, "t_gy", "g_shared", ("ev_g_y",), ("evt-g-y",)
    )
    _register_batch(store, "b_gy", 1, ("g_shared",), ("t_gy",))
    _register_checkpoint(store, "ckpt_gy", None, ("b_gy",), 1)

    impact = store.revoke_evidence(
        "ev_g_x",
        reason="upstream evidence withdrawn",
        revocation_event_id="rev_g_x",
    )
    assert impact.affected_trajectories == ("t_gx",)
    assert impact.affected_groups == ("g_shared",)
    assert impact.affected_batches == ("b_gy",)
    assert impact.affected_checkpoints == ("ckpt_gy",)

    verdict = store.evaluate_checkpoint_release("ckpt_gy")
    assert verdict.release_allowed is False
    assert verdict.error_code == ProtocolErrorCode.LINEAGE_TAINTED.value
    assert verdict.tainted_evidence_ids == ("ev_g_x",)
    assert verdict.tainted_batch_ids == ("b_gy",)
    assert verdict.provenance
    entry = next(
        item for item in verdict.provenance if item["evidence_id"] == "ev_g_x"
    )
    assert entry["raw_event_id"] == "evt-g-x"
    assert entry["chain"]["batch_ids"] == ["b_gy"]
    assert entry["chain"]["group_ids"] == ["g_shared"]
    assert entry["chain"]["trajectory_ids"] == ["t_gx"]
    assert entry["chain"]["lineage_order"] == ["ckpt_gy"]
    assert "evt-g-x" in entry["chain"]["raw_event_ids"]
    store.close()


def test_release_gate_raw_event_id_revocation_has_full_provenance(
    tmp_path: Path,
) -> None:
    path = tmp_path / "raw_event.sqlite3"
    store = TrainingLineageStore(path)
    store.record_admission_decision(_admitted("g_raw"))
    _register_evidence(store, "ev_target", "evt-shared-target")
    _register_evidence(store, "ev_placeholder", "evt-placeholder")
    _register_trajectory(
        store,
        "t_raw",
        "g_raw",
        ("ev_placeholder",),
        ("evt-shared-target",),
    )
    _register_batch(store, "b_raw", 1, ("g_raw",), ("t_raw",))
    _register_checkpoint(store, "ckpt_raw", None, ("b_raw",), 1)

    impact = store.revoke_evidence(
        "ev_target",
        reason="raw event revoked",
        revocation_event_id="rev_target",
    )
    assert "t_raw" in impact.affected_trajectories
    assert impact.affected_batches == ("b_raw",)
    assert impact.affected_checkpoints == ("ckpt_raw",)

    verdict = store.evaluate_checkpoint_release("ckpt_raw")
    assert verdict.release_allowed is False
    assert verdict.error_code == ProtocolErrorCode.LINEAGE_TAINTED.value
    assert verdict.tainted_evidence_ids == ("ev_target",)
    assert verdict.tainted_batch_ids == ("b_raw",)
    entry = next(
        item for item in verdict.provenance if item["evidence_id"] == "ev_target"
    )
    assert entry["raw_event_id"] == "evt-shared-target"
    assert entry["chain"]["batch_ids"] == ["b_raw"]
    assert entry["chain"]["group_ids"] == ["g_raw"]
    assert entry["chain"]["trajectory_ids"] == ["t_raw"]
    assert "evt-shared-target" in entry["chain"]["raw_event_ids"]
    store.close()


def test_release_gate_propagates_ancestor_taint_even_with_stale_cache(
    tmp_path: Path,
) -> None:
    world = build_world(tmp_path, name="stale_status.sqlite3")
    store: TrainingLineageStore = world["store"]
    store.revoke_evidence(
        "ev_shared_1",
        reason="upstream revision",
        revocation_event_id="rev_stale",
    )
    store.close()

    # Simulate stale cached release_status columns on all tainted checkpoints.
    conn = sqlite3.connect(str(world["path"]))
    try:
        conn.execute(
            "UPDATE checkpoint_nodes SET release_status = 'eligible' "
            "WHERE checkpoint_id IN ('ckpt_step1', 'ckpt_step2', 'ckpt_step3')"
        )
        conn.commit()
    finally:
        conn.close()

    reopened = TrainingLineageStore(world["path"])
    step3 = reopened.evaluate_checkpoint_release("ckpt_step3")
    assert step3.release_allowed is False
    assert step3.error_code == ProtocolErrorCode.LINEAGE_TAINTED.value
    assert step3.tainted_ancestor_checkpoints == ("ckpt_step1", "ckpt_step2")
    assert step3.recommended_clean_base_checkpoint == "base_ckpt"
    assert step3.tainted_evidence_ids == ("ev_shared_1",)
    assert step3.tainted_batch_ids == ("batch_1",)
    assert step3.provenance
    assert any(
        item["evidence_id"] == "ev_shared_1"
        and item["raw_event_id"] == "evt-raw-shared-1"
        for item in step3.provenance
    )
    reopened.close()
