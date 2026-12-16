"""Persistent control-plane tables stored inside the P1.1 SQLite WAL ledger database."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from recheck.core.ledger import Ledger
from recheck.protocol.canonical import canonical_json_str
from recheck.protocol.compat import parse_core_model
from recheck.protocol.models import Handoff

CONTROL_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS control_scopes (
        experiment_id TEXT NOT NULL,
        branch_id TEXT NOT NULL,
        episode_id TEXT NOT NULL,
        goal TEXT NOT NULL,
        current_actor TEXT,
        current_harness TEXT,
        paused INTEGER NOT NULL DEFAULT 0,
        retry_count INTEGER NOT NULL DEFAULT 0,
        task_data_hash TEXT NOT NULL,
        task_config_hash TEXT NOT NULL,
        grading_policy_version TEXT NOT NULL,
        tool_versions_json TEXT NOT NULL,
        run_identity TEXT NOT NULL,
        active_evidence_json TEXT NOT NULL DEFAULT '[]',
        pending_recheck_json TEXT NOT NULL DEFAULT '[]',
        sealed_decisions_json TEXT NOT NULL DEFAULT '[]',
        parent_branch_id TEXT,
        fork_cursor INTEGER,
        workspace_rel TEXT NOT NULL,
        session_id TEXT NOT NULL,
        segment INTEGER NOT NULL DEFAULT 1,
        baseline_snapshot_ref TEXT,
        baseline_snapshot_digest TEXT,
        committed_snapshot_ref TEXT,
        committed_snapshot_digest TEXT,
        committed_diff_ref TEXT,
        committed_diff_digest TEXT,
        initial_budget INTEGER NOT NULL DEFAULT 0,
        latest_handoff_id TEXT,
        latest_handoff_ref TEXT,
        latest_handoff_digest TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        PRIMARY KEY (experiment_id, branch_id, episode_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS control_commands (
        command_id TEXT PRIMARY KEY,
        experiment_id TEXT NOT NULL,
        branch_id TEXT NOT NULL,
        episode_id TEXT NOT NULL,
        idempotency_key TEXT NOT NULL,
        command TEXT NOT NULL,
        request_fingerprint TEXT NOT NULL,
        status TEXT NOT NULL,
        effective_seq INTEGER,
        epoch_before INTEGER NOT NULL DEFAULT 0,
        epoch_after INTEGER NOT NULL DEFAULT 0,
        actor TEXT NOT NULL,
        target_actor TEXT,
        degraded_mode INTEGER NOT NULL DEFAULT 0,
        lost_uncommitted_note TEXT,
        lost_uncommitted_json TEXT NOT NULL DEFAULT '[]',
        error_code TEXT,
        detail_json TEXT NOT NULL DEFAULT '{}',
        message_id TEXT,
        received_at TEXT NOT NULL,
        applied_at TEXT,
        receipt_json TEXT NOT NULL,
        UNIQUE (experiment_id, branch_id, episode_id, idempotency_key)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_control_commands_scope
        ON control_commands (experiment_id, branch_id, episode_id, received_at)
    """,
    """
    CREATE TABLE IF NOT EXISTS control_command_transitions (
        transition_id INTEGER PRIMARY KEY AUTOINCREMENT,
        command_id TEXT NOT NULL,
        status TEXT NOT NULL,
        effective_seq INTEGER,
        epoch INTEGER,
        detail_json TEXT NOT NULL DEFAULT '{}',
        recorded_at TEXT NOT NULL,
        FOREIGN KEY (command_id) REFERENCES control_commands (command_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS control_handoffs (
        handoff_id TEXT PRIMARY KEY,
        experiment_id TEXT NOT NULL,
        branch_id TEXT NOT NULL,
        episode_id TEXT NOT NULL,
        from_actor TEXT NOT NULL,
        to_actor TEXT NOT NULL,
        epoch INTEGER NOT NULL,
        event_cursor INTEGER NOT NULL,
        object_ref TEXT NOT NULL,
        object_digest TEXT NOT NULL,
        handoff_json TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_control_handoffs_scope
        ON control_handoffs (experiment_id, branch_id, episode_id, created_at, handoff_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS control_checkpoints (
        checkpoint_id TEXT PRIMARY KEY,
        experiment_id TEXT NOT NULL,
        branch_id TEXT NOT NULL,
        episode_id TEXT NOT NULL,
        event_cursor INTEGER NOT NULL,
        workspace_snapshot_ref TEXT NOT NULL,
        workspace_snapshot_digest TEXT NOT NULL,
        state_json TEXT NOT NULL DEFAULT '{}',
        note TEXT,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_control_checkpoints_scope
        ON control_checkpoints (experiment_id, branch_id, episode_id, event_cursor, created_at)
    """,
    """
    CREATE TABLE IF NOT EXISTS control_inject_messages (
        message_row_id INTEGER PRIMARY KEY AUTOINCREMENT,
        experiment_id TEXT NOT NULL,
        branch_id TEXT NOT NULL,
        episode_id TEXT NOT NULL,
        session_id TEXT NOT NULL,
        message_id TEXT NOT NULL,
        command_id TEXT NOT NULL,
        content_hash TEXT NOT NULL,
        delivered INTEGER NOT NULL DEFAULT 0,
        received_at TEXT NOT NULL,
        applied_at TEXT,
        effective_seq INTEGER,
        UNIQUE (experiment_id, branch_id, episode_id, message_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS control_corruption_audit (
        audit_id TEXT PRIMARY KEY,
        experiment_id TEXT NOT NULL,
        branch_id TEXT NOT NULL,
        episode_id TEXT NOT NULL,
        corruption_kind TEXT NOT NULL,
        detected_reason TEXT NOT NULL,
        rejected_ref TEXT,
        fallback_checkpoint_id TEXT,
        fallback_cursor INTEGER,
        new_epoch INTEGER NOT NULL,
        audit_event_id TEXT,
        detail_json TEXT NOT NULL DEFAULT '{}',
        recorded_at TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_control_corruption_scope
        ON control_corruption_audit (experiment_id, branch_id, episode_id, recorded_at)
    """,
)


def scope_tuple(scope: Any) -> tuple[str, str, str]:
    return Ledger._normalize_scope(scope)


def _scope_params(scope: tuple[str, str, str]) -> tuple[str, str, str]:
    return (scope[0], scope[1], scope[2])


class ControlStore:
    """Low-level SQL helpers for the control tables (same WAL SQLite DB as the ledger)."""

    def __init__(self, ledger: Ledger) -> None:
        self.ledger = ledger
        with ledger._write_tx() as conn:
            for statement in CONTROL_SCHEMA_STATEMENTS:
                conn.execute(statement)

    # ------------------------------------------------------------------
    # Scopes
    # ------------------------------------------------------------------

    def _get_scope_conn(self, conn: sqlite3.Connection, scope: tuple[str, str, str]) -> dict[str, Any] | None:
        row = conn.execute(
            "SELECT * FROM control_scopes WHERE experiment_id=? AND branch_id=? AND episode_id=?",
            _scope_params(scope),
        ).fetchone()
        return dict(row) if row is not None else None

    def get_scope(self, scope: Any) -> dict[str, Any] | None:
        st = scope_tuple(scope)
        with self.ledger._read_tx() as conn:
            row = self._get_scope_conn(conn, st)
        if row is None:
            return None
        return self._decode_scope(row)

    @staticmethod
    def _decode_scope(row: dict[str, Any]) -> dict[str, Any]:
        out = dict(row)
        out["paused"] = bool(row["paused"])
        out["tool_versions"] = json.loads(row["tool_versions_json"])
        out["active_evidence_ids"] = json.loads(row["active_evidence_json"])
        out["pending_recheck_ids"] = json.loads(row["pending_recheck_json"])
        out["sealed_decision_ids"] = json.loads(row["sealed_decisions_json"])
        return out

    def insert_scope(self, conn: sqlite3.Connection, scope: tuple[str, str, str], fields: dict[str, Any]) -> None:
        now = fields["updated_at"]
        conn.execute(
            "INSERT INTO control_scopes("
            "experiment_id, branch_id, episode_id, goal, current_actor, current_harness, paused, "
            "retry_count, task_data_hash, task_config_hash, grading_policy_version, tool_versions_json, "
            "run_identity, active_evidence_json, pending_recheck_json, sealed_decisions_json, "
            "parent_branch_id, fork_cursor, workspace_rel, session_id, segment, "
            "baseline_snapshot_ref, baseline_snapshot_digest, committed_snapshot_ref, committed_snapshot_digest, "
            "committed_diff_ref, committed_diff_digest, initial_budget, latest_handoff_id, latest_handoff_ref, "
            "latest_handoff_digest, created_at, updated_at"
            ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                *_scope_params(scope),
                fields["goal"],
                fields.get("current_actor"),
                fields.get("current_harness"),
                1 if fields.get("paused") else 0,
                int(fields.get("retry_count", 0)),
                fields["task_data_hash"],
                fields["task_config_hash"],
                fields["grading_policy_version"],
                canonical_json_str(fields.get("tool_versions", {})),
                fields["run_identity"],
                canonical_json_str(fields.get("active_evidence_ids", [])),
                canonical_json_str(fields.get("pending_recheck_ids", [])),
                canonical_json_str(fields.get("sealed_decision_ids", [])),
                fields.get("parent_branch_id"),
                fields.get("fork_cursor"),
                fields["workspace_rel"],
                fields["session_id"],
                int(fields.get("segment", 1)),
                fields.get("baseline_snapshot_ref"),
                fields.get("baseline_snapshot_digest"),
                fields.get("committed_snapshot_ref"),
                fields.get("committed_snapshot_digest"),
                fields.get("committed_diff_ref"),
                fields.get("committed_diff_digest"),
                int(fields.get("initial_budget", 0)),
                fields.get("latest_handoff_id"),
                fields.get("latest_handoff_ref"),
                fields.get("latest_handoff_digest"),
                fields.get("created_at", now),
                now,
            ),
        )

    def update_scope(self, conn: sqlite3.Connection, scope: tuple[str, str, str], fields: dict[str, Any]) -> None:
        allowed = {
            "goal",
            "current_actor",
            "current_harness",
            "paused",
            "retry_count",
            "active_evidence_json",
            "pending_recheck_json",
            "sealed_decisions_json",
            "workspace_rel",
            "session_id",
            "segment",
            "baseline_snapshot_ref",
            "baseline_snapshot_digest",
            "committed_snapshot_ref",
            "committed_snapshot_digest",
            "committed_diff_ref",
            "committed_diff_digest",
            "initial_budget",
            "latest_handoff_id",
            "latest_handoff_ref",
            "latest_handoff_digest",
            "updated_at",
        }
        sets: list[str] = []
        params: list[Any] = []
        for key, value in fields.items():
            if key not in allowed:
                continue
            if key == "paused":
                value = 1 if value else 0
            sets.append(f"{key}=?")
            params.append(value)
        if not sets:
            return
        conn.execute(
            f"UPDATE control_scopes SET {', '.join(sets)} "
            "WHERE experiment_id=? AND branch_id=? AND episode_id=?",
            (*params, *_scope_params(scope)),
        )

    # ------------------------------------------------------------------
    # Commands / receipts
    # ------------------------------------------------------------------

    @staticmethod
    def decode_command_row(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
        raw = dict(row)
        raw["degraded_mode"] = bool(raw["degraded_mode"])
        raw["detail"] = json.loads(raw["detail_json"])
        raw["lost_uncommitted"] = json.loads(raw.get("lost_uncommitted_json") or "[]")
        raw["receipt"] = json.loads(raw["receipt_json"])
        return raw

    def get_command_by_key_conn(
        self,
        conn: sqlite3.Connection,
        scope: tuple[str, str, str],
        idempotency_key: str,
    ) -> dict[str, Any] | None:
        row = conn.execute(
            "SELECT * FROM control_commands WHERE experiment_id=? AND branch_id=? AND episode_id=? "
            "AND idempotency_key=?",
            (*_scope_params(scope), idempotency_key),
        ).fetchone()
        return self.decode_command_row(row) if row is not None else None

    def get_command_by_key(self, scope: Any, idempotency_key: str) -> dict[str, Any] | None:
        st = scope_tuple(scope)
        with self.ledger._read_tx() as conn:
            return self.get_command_by_key_conn(conn, st, idempotency_key)

    def get_command_by_id(self, command_id: str) -> dict[str, Any] | None:
        with self.ledger._read_tx() as conn:
            row = conn.execute(
                "SELECT * FROM control_commands WHERE command_id=?", (command_id,)
            ).fetchone()
        return self.decode_command_row(row) if row is not None else None

    def get_inject_by_message_conn(
        self,
        conn: sqlite3.Connection,
        scope: tuple[str, str, str],
        message_id: str,
    ) -> dict[str, Any] | None:
        row = conn.execute(
            "SELECT * FROM control_commands WHERE experiment_id=? AND branch_id=? AND episode_id=? "
            "AND message_id=? AND command='inject' AND status='applied' ORDER BY received_at LIMIT 1",
            (*_scope_params(scope), message_id),
        ).fetchone()
        return self.decode_command_row(row) if row is not None else None

    def insert_command_conn(self, conn: sqlite3.Connection, row: dict[str, Any]) -> None:
        conn.execute(
            "INSERT INTO control_commands("
            "command_id, experiment_id, branch_id, episode_id, idempotency_key, command, "
            "request_fingerprint, status, effective_seq, epoch_before, epoch_after, actor, target_actor, "
            "degraded_mode, lost_uncommitted_note, lost_uncommitted_json, error_code, detail_json, message_id, "
            "received_at, applied_at, receipt_json"
            ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                row["command_id"],
                row["experiment_id"],
                row["branch_id"],
                row["episode_id"],
                row["idempotency_key"],
                row["command"],
                row["request_fingerprint"],
                row["status"],
                row.get("effective_seq"),
                int(row.get("epoch_before", 0)),
                int(row.get("epoch_after", 0)),
                row["actor"],
                row.get("target_actor"),
                1 if row.get("degraded_mode") else 0,
                row.get("lost_uncommitted_note"),
                canonical_json_str(row.get("lost_uncommitted", [])),
                row.get("error_code"),
                canonical_json_str(row.get("detail", {})),
                row.get("message_id"),
                row["received_at"],
                row.get("applied_at"),
                row["receipt_json"],
            ),
        )

    def update_command_conn(
        self,
        conn: sqlite3.Connection,
        command_id: str,
        *,
        status: str,
        effective_seq: int | None,
        epoch_after: int | None = None,
        degraded_mode: bool | None = None,
        lost_uncommitted_note: str | None = None,
        lost_uncommitted: list[dict[str, Any]] | None = None,
        error_code: str | None = None,
        detail: dict[str, Any] | None = None,
        applied_at: str | None = None,
        receipt_json: str | None = None,
    ) -> None:
        sets = ["status=?", "effective_seq=?", "receipt_json=?"]
        params: list[Any] = [status, effective_seq, receipt_json]
        if epoch_after is not None:
            sets.append("epoch_after=?")
            params.append(epoch_after)
        if degraded_mode is not None:
            sets.append("degraded_mode=?")
            params.append(1 if degraded_mode else 0)
        if lost_uncommitted_note is not None:
            sets.append("lost_uncommitted_note=?")
            params.append(lost_uncommitted_note)
        if lost_uncommitted is not None:
            sets.append("lost_uncommitted_json=?")
            params.append(canonical_json_str(lost_uncommitted))
        if error_code is not None:
            sets.append("error_code=?")
            params.append(error_code)
        if detail is not None:
            sets.append("detail_json=?")
            params.append(canonical_json_str(detail))
        if applied_at is not None:
            sets.append("applied_at=?")
            params.append(applied_at)
        conn.execute(f"UPDATE control_commands SET {', '.join(sets)} WHERE command_id=?", (*params, command_id))

    def insert_transition_conn(
        self,
        conn: sqlite3.Connection,
        *,
        command_id: str,
        status: str,
        effective_seq: int | None,
        epoch: int,
        detail: dict[str, Any] | None = None,
        recorded_at: str,
    ) -> None:
        conn.execute(
            "INSERT INTO control_command_transitions("
            "command_id, status, effective_seq, epoch, detail_json, recorded_at"
            ") VALUES (?,?,?,?,?,?)",
            (command_id, status, effective_seq, epoch, canonical_json_str(detail or {}), recorded_at),
        )

    def list_transitions(self, command_id: str) -> list[dict[str, Any]]:
        with self.ledger._read_tx() as conn:
            rows = conn.execute(
                "SELECT * FROM control_command_transitions WHERE command_id=? ORDER BY transition_id",
                (command_id,),
            ).fetchall()
        out = []
        for row in rows:
            d = dict(row)
            d["detail"] = json.loads(d["detail_json"])
            out.append(d)
        return out

    def list_commands(self, scope: Any) -> list[dict[str, Any]]:
        st = scope_tuple(scope)
        with self.ledger._read_tx() as conn:
            rows = conn.execute(
                "SELECT * FROM control_commands WHERE experiment_id=? AND branch_id=? AND episode_id=? "
                "ORDER BY received_at, command_id",
                _scope_params(st),
            ).fetchall()
        return [self.decode_command_row(row) for row in rows]

    # ------------------------------------------------------------------
    # Handoffs
    # ------------------------------------------------------------------

    def insert_handoff_conn(self, conn: sqlite3.Connection, handoff: Handoff, object_ref: str, object_digest: str) -> None:
        conn.execute(
            "INSERT INTO control_handoffs("
            "handoff_id, experiment_id, branch_id, episode_id, from_actor, to_actor, epoch, "
            "event_cursor, object_ref, object_digest, handoff_json, created_at"
            ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                handoff.handoff_id,
                handoff.experiment_id,
                handoff.branch_id,
                handoff.episode_id,
                handoff.from_actor,
                handoff.to_actor,
                handoff.epoch,
                handoff.event_cursor,
                object_ref,
                object_digest,
                handoff.to_canonical_json(),
                handoff.to_canonical_dict()["created_at"],
            ),
        )

    def get_handoff(self, handoff_id: str) -> dict[str, Any] | None:
        with self.ledger._read_tx() as conn:
            row = conn.execute(
                "SELECT * FROM control_handoffs WHERE handoff_id=?", (handoff_id,)
            ).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["handoff"] = json.loads(d["handoff_json"])
        return d

    def latest_handoff(self, scope: Any) -> dict[str, Any] | None:
        st = scope_tuple(scope)
        with self.ledger._read_tx() as conn:
            row = conn.execute(
                "SELECT * FROM control_handoffs WHERE experiment_id=? AND branch_id=? AND episode_id=? "
                "ORDER BY created_at DESC, rowid DESC LIMIT 1",
                _scope_params(st),
            ).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["handoff"] = json.loads(d["handoff_json"])
        return d

    def list_handoffs(self, scope: Any) -> list[dict[str, Any]]:
        st = scope_tuple(scope)
        with self.ledger._read_tx() as conn:
            rows = conn.execute(
                "SELECT * FROM control_handoffs WHERE experiment_id=? AND branch_id=? AND episode_id=? "
                "ORDER BY created_at, rowid",
                _scope_params(st),
            ).fetchall()
        out = []
        for row in rows:
            d = dict(row)
            d["handoff"] = json.loads(d["handoff_json"])
            out.append(d)
        return out

    # ------------------------------------------------------------------
    # Checkpoints
    # ------------------------------------------------------------------

    def insert_checkpoint_conn(
        self,
        conn: sqlite3.Connection,
        *,
        checkpoint_id: str,
        scope: tuple[str, str, str],
        event_cursor: int,
        snapshot_ref: str,
        snapshot_digest: str,
        state: dict[str, Any],
        note: str | None,
        created_at: str,
    ) -> None:
        conn.execute(
            "INSERT INTO control_checkpoints("
            "checkpoint_id, experiment_id, branch_id, episode_id, event_cursor, "
            "workspace_snapshot_ref, workspace_snapshot_digest, state_json, note, created_at"
            ") VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                checkpoint_id,
                *_scope_params(scope),
                event_cursor,
                snapshot_ref,
                snapshot_digest,
                canonical_json_str(state),
                note,
                created_at,
            ),
        )

    def list_checkpoints(self, scope: Any, *, max_cursor: int | None = None) -> list[dict[str, Any]]:
        st = scope_tuple(scope)
        with self.ledger._read_tx() as conn:
            if max_cursor is None:
                rows = conn.execute(
                    "SELECT * FROM control_checkpoints WHERE experiment_id=? AND branch_id=? AND episode_id=? "
                    "ORDER BY event_cursor DESC, rowid DESC",
                    _scope_params(st),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM control_checkpoints WHERE experiment_id=? AND branch_id=? AND episode_id=? "
                    "AND event_cursor <= ? ORDER BY event_cursor DESC, rowid DESC",
                    (*_scope_params(st), max_cursor),
                ).fetchall()
        out = []
        for row in rows:
            d = dict(row)
            d["state"] = json.loads(d["state_json"])
            out.append(d)
        return out

    # ------------------------------------------------------------------
    # Inject messages
    # ------------------------------------------------------------------

    def insert_inject_message_conn(
        self,
        conn: sqlite3.Connection,
        *,
        scope: tuple[str, str, str],
        session_id: str,
        message_id: str,
        command_id: str,
        content_hash: str,
        delivered: bool,
        received_at: str,
        applied_at: str | None,
        effective_seq: int | None,
    ) -> None:
        conn.execute(
            "INSERT INTO control_inject_messages("
            "experiment_id, branch_id, episode_id, session_id, message_id, command_id, content_hash, "
            "delivered, received_at, applied_at, effective_seq"
            ") VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                *_scope_params(scope),
                session_id,
                message_id,
                command_id,
                content_hash,
                1 if delivered else 0,
                received_at,
                applied_at,
                effective_seq,
            ),
        )

    def list_inject_messages(self, scope: Any) -> list[dict[str, Any]]:
        st = scope_tuple(scope)
        with self.ledger._read_tx() as conn:
            rows = conn.execute(
                "SELECT * FROM control_inject_messages WHERE experiment_id=? AND branch_id=? AND episode_id=? "
                "ORDER BY message_row_id",
                _scope_params(st),
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Corruption audit
    # ------------------------------------------------------------------

    def insert_audit_conn(self, conn: sqlite3.Connection, row: dict[str, Any]) -> None:
        conn.execute(
            "INSERT INTO control_corruption_audit("
            "audit_id, experiment_id, branch_id, episode_id, corruption_kind, detected_reason, "
            "rejected_ref, fallback_checkpoint_id, fallback_cursor, new_epoch, audit_event_id, "
            "detail_json, recorded_at"
            ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                row["audit_id"],
                row["experiment_id"],
                row["branch_id"],
                row["episode_id"],
                row["corruption_kind"],
                row["detected_reason"],
                row.get("rejected_ref"),
                row.get("fallback_checkpoint_id"),
                row.get("fallback_cursor"),
                row["new_epoch"],
                row.get("audit_event_id"),
                canonical_json_str(row.get("detail", {})),
                row["recorded_at"],
            ),
        )

    def list_audit(self, scope: Any) -> list[dict[str, Any]]:
        st = scope_tuple(scope)
        with self.ledger._read_tx() as conn:
            rows = conn.execute(
                "SELECT * FROM control_corruption_audit WHERE experiment_id=? AND branch_id=? AND episode_id=? "
                "ORDER BY recorded_at, rowid",
                _scope_params(st),
            ).fetchall()
        out = []
        for row in rows:
            d = dict(row)
            d["detail"] = json.loads(d["detail_json"])
            out.append(d)
        return out
