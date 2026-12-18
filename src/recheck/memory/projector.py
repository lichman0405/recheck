"""Event-driven projector from the P1.1 ledger outbox onto real Rust dagmem.

Design invariants (see docs/ARCHITECTURE.md):

1. The P1.1 ``Ledger`` is the sole source of truth. The projector's SQLite state
   (event<->dagmem mappings, independent visibility table, watermarks) is a
   derived cache that can be deleted and rebuilt from ledger events.
2. Each full scope triple ``(experiment_id, branch_id, episode_id)`` owns an
   independent dagmem store and isolated projector state rows, so multiple
   independent episodes under the same branch never collide or leak into one
   another (even when they reuse logical record ids).
3. ``visibility`` (``active`` / ``archived``) lives in the projector's own
   table and is orthogonal to dagmem validity/recheck state. Archiving never
   calls dagmem ``status set``.
4. Before any read, the projector compares its exact-scope projected sequence
   watermark with the ledger scope version. If the projection lags, reads fail
   with ``RECHECK_E_PROJECTION_LAG`` until the outbox is caught up; an
   unprojected episode reports ``projected_seq == 0`` and never borrows another
   episode's watermark.
5. Projection is outbox-driven with idempotent crash replay: dagmem ``put`` /
   ``status set`` side effects are reconciled through the orphan commit in
   ``dagmem log`` if a process died after the real write but before local state
   / ledger acknowledgement. Orphan ``status set`` commits are verified against
   the dagmem status_event object and ``status show`` target/status before
   reconciliation.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import threading
from typing import Any, Callable, Iterable, Mapping

from recheck.core.ledger import Ledger
from recheck.protocol.canonical import canonical_json_str, sha256_prefixed
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode
from recheck.protocol.models import Event as LedgerEvent

from recheck.memory.dagmem_client import (
    DAGMEM_ENV_VAR,
    DagmemBackend,
    DagmemClient,
    resolve_dagmem_bin,
)
from recheck.memory.independence import IndependentState, evaluate_independent_state
from recheck.memory.schema import (
    MemoryEvent,
    WRITE_EVENT_KINDS,
    decode_memory_event_from_ledger,
)

FaultHook = Callable[[str, dict[str, Any]], None]

_STATE_SCHEMA: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS branch_stores (
        experiment_id TEXT NOT NULL,
        branch_id TEXT NOT NULL,
        episode_id TEXT NOT NULL,
        store_dir TEXT NOT NULL,
        session_id TEXT,
        projected_seq INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (experiment_id, branch_id, episode_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS scope_watermarks (
        experiment_id TEXT NOT NULL,
        branch_id TEXT NOT NULL,
        episode_id TEXT NOT NULL,
        projected_seq INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (experiment_id, branch_id, episode_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS event_mappings (
        experiment_id TEXT NOT NULL,
        branch_id TEXT NOT NULL,
        episode_id TEXT NOT NULL,
        event_id TEXT NOT NULL,
        ledger_seq INTEGER NOT NULL,
        memory_kind TEXT NOT NULL,
        logical_record_id TEXT,
        dagmem_id TEXT,
        dagmem_target_id TEXT,
        PRIMARY KEY (experiment_id, branch_id, episode_id, event_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS records (
        experiment_id TEXT NOT NULL,
        branch_id TEXT NOT NULL,
        episode_id TEXT NOT NULL,
        record_id TEXT NOT NULL,
        dagmem_record_id TEXT NOT NULL,
        record_type TEXT NOT NULL,
        text TEXT NOT NULL,
        ledger_seq INTEGER NOT NULL,
        supersedes TEXT,
        scope_json TEXT,
        PRIMARY KEY (experiment_id, branch_id, episode_id, record_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS visibility (
        experiment_id TEXT NOT NULL,
        branch_id TEXT NOT NULL,
        episode_id TEXT NOT NULL,
        record_id TEXT NOT NULL,
        visibility TEXT NOT NULL,
        updated_seq INTEGER NOT NULL,
        PRIMARY KEY (experiment_id, branch_id, episode_id, record_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS visibility_history (
        experiment_id TEXT NOT NULL,
        branch_id TEXT NOT NULL,
        episode_id TEXT NOT NULL,
        record_id TEXT NOT NULL,
        seq INTEGER NOT NULL,
        visibility TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS applied_commits (
        experiment_id TEXT NOT NULL,
        branch_id TEXT NOT NULL,
        episode_id TEXT NOT NULL,
        commit_id TEXT NOT NULL,
        op TEXT NOT NULL,
        added_json TEXT NOT NULL,
        records_json TEXT NOT NULL,
        PRIMARY KEY (experiment_id, branch_id, episode_id, commit_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS inflight (
        experiment_id TEXT NOT NULL,
        branch_id TEXT NOT NULL,
        episode_id TEXT NOT NULL,
        event_id TEXT NOT NULL,
        PRIMARY KEY (experiment_id, branch_id, episode_id, event_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS query_sessions (
        experiment_id TEXT NOT NULL,
        branch_id TEXT NOT NULL,
        episode_id TEXT NOT NULL,
        session_id TEXT NOT NULL,
        PRIMARY KEY (experiment_id, branch_id, episode_id)
    )
    """,
)


class _CountingBackend:
    """Transparent wrapper counting real backend (CLI) invocations."""

    def __init__(self, inner: DagmemBackend, counter: "CliCounter") -> None:
        self._inner = inner
        self._counter = counter
        self.store = inner.store

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._inner, name)
        if not callable(attr):
            return attr

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            self._counter.count += 1
            return attr(*args, **kwargs)

        return wrapped


class CliCounter:
    def __init__(self) -> None:
        self.count = 0


class DagmemProjector:
    """Outbox-driven projector from the P1.1 ledger to real dagmem stores."""

    def __init__(
        self,
        ledger: Ledger,
        base_dir: Path | str,
        *,
        binary: Path | str | None = None,
        backend_factory: Callable[[Path], DagmemBackend] | None = None,
        projector_name: str = "dagmem-projector-v1",
        timeout: float = 60.0,
    ) -> None:
        self.ledger = ledger
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.projector_name = projector_name
        self.binary = Path(binary) if binary is not None else None
        if backend_factory is None:
            resolved = self.binary if self.binary is not None else resolve_dagmem_bin()
            if not resolved.is_file():
                raise ProtocolError(
                    ProtocolErrorCode.DAGMEM_UNAVAILABLE,
                    f"dagmem binary does not exist: {resolved}",
                )
            backend_factory = lambda store: DagmemClient(resolved, store, timeout=timeout)
        self._backend_factory = backend_factory
        self.db_path = self.base_dir / "projector_state.sqlite3"
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA synchronous = FULL")
        self._conn.execute("PRAGMA busy_timeout = 30000")
        for statement in _STATE_SCHEMA:
            self._conn.execute(statement)
        self._backends: dict[tuple[str, str], DagmemBackend] = {}
        self.cli_counter = CliCounter()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass
        self._backends.clear()

    def __enter__(self) -> "DagmemProjector":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Low-level state helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _store_dir_for(
        base_dir: Path, experiment_id: str, branch_id: str, episode_id: str
    ) -> Path:
        digest = hashlib.sha256(
            f"{experiment_id}\x00{branch_id}\x00{episode_id}".encode("utf-8")
        ).hexdigest()
        return base_dir / "stores" / f"dm_{digest[:24]}"

    def _backend(self, experiment_id: str, branch_id: str, episode_id: str) -> DagmemBackend:
        key = (experiment_id, branch_id, episode_id)
        cached = self._backends.get(key)
        if cached is not None:
            return cached
        row = self._conn.execute(
            "SELECT store_dir, session_id FROM branch_stores "
            "WHERE experiment_id=? AND branch_id=? AND episode_id=?",
            key,
        ).fetchone()
        if row is None:
            raise ProtocolError(
                ProtocolErrorCode.PROJECTION_STATE_CORRUPT,
                f"No dagmem store projected for scope {key!r}",
                details={
                    "experiment_id": experiment_id,
                    "branch_id": branch_id,
                    "episode_id": episode_id,
                },
            )
        raw = self._backend_factory(Path(row["store_dir"]))
        wrapped = _CountingBackend(raw, self.cli_counter)
        self._backends[key] = wrapped
        return wrapped

    def _session(self, experiment_id: str, branch_id: str, episode_id: str) -> str:
        row = self._conn.execute(
            "SELECT session_id FROM branch_stores "
            "WHERE experiment_id=? AND branch_id=? AND episode_id=?",
            (experiment_id, branch_id, episode_id),
        ).fetchone()
        if row is None or not row["session_id"]:
            raise ProtocolError(
                ProtocolErrorCode.PROJECTION_STATE_CORRUPT,
                f"Scope store session missing for {experiment_id!r}/{branch_id!r}/{episode_id!r}",
            )
        return str(row["session_id"])

    def _query_session(self, experiment_id: str, branch_id: str, episode_id: str) -> str:
        row = self._conn.execute(
            "SELECT session_id FROM query_sessions "
            "WHERE experiment_id=? AND branch_id=? AND episode_id=?",
            (experiment_id, branch_id, episode_id),
        ).fetchone()
        if row is not None:
            return str(row["session_id"])
        backend = self._ensure_store(experiment_id, branch_id, episode_id)
        started = backend.session_start(
            harness="recheck-arm-query",
            model="recheck-arm-query",
            model_version="p4.1",
            branch="main",
            read_check="off",
            project=experiment_id,
        )
        session_id = started["session"]
        with self._lock:
            self._conn.execute(
                "INSERT INTO query_sessions(experiment_id, branch_id, episode_id, session_id) "
                "VALUES (?,?,?,?) ON CONFLICT(experiment_id, branch_id, episode_id) "
                "DO UPDATE SET session_id=excluded.session_id",
                (experiment_id, branch_id, episode_id, session_id),
            )
        return session_id

    def _ensure_store(
        self, experiment_id: str, branch_id: str, episode_id: str
    ) -> DagmemBackend:
        key = (experiment_id, branch_id, episode_id)
        if key in self._backends:
            return self._backends[key]
        row = self._conn.execute(
            "SELECT store_dir, session_id FROM branch_stores "
            "WHERE experiment_id=? AND branch_id=? AND episode_id=?",
            key,
        ).fetchone()
        if row is not None:
            return self._backend(experiment_id, branch_id, episode_id)
        store_dir = self._store_dir_for(
            self.base_dir, experiment_id, branch_id, episode_id
        )
        store_dir.mkdir(parents=True, exist_ok=True)
        raw = self._backend_factory(store_dir)
        wrapped = _CountingBackend(raw, self.cli_counter)
        wrapped.init()
        started = wrapped.session_start(
            harness="recheck-projector",
            model="recheck-projector",
            model_version="p4.1",
            branch="main",
            read_check="strict",
            project=experiment_id,
        )
        session_id = started["session"]
        with self._lock:
            self._conn.execute(
                "INSERT INTO branch_stores("
                "experiment_id, branch_id, episode_id, store_dir, session_id, projected_seq"
                ") VALUES (?,?,?,?,?,0) ON CONFLICT(experiment_id, branch_id, episode_id) "
                "DO UPDATE SET store_dir=excluded.store_dir, session_id=excluded.session_id",
                (experiment_id, branch_id, episode_id, str(store_dir), session_id),
            )
        self._backends[key] = wrapped
        return wrapped

    def _get_scope_watermark(self, conn: sqlite3.Connection, exp: str, branch: str, ep: str) -> int:
        row = conn.execute(
            "SELECT projected_seq FROM scope_watermarks WHERE experiment_id=? AND branch_id=? AND episode_id=?",
            (exp, branch, ep),
        ).fetchone()
        return int(row["projected_seq"]) if row is not None else 0

    def _advance_watermark_tx(
        self,
        conn: sqlite3.Connection,
        exp: str,
        branch: str,
        ep: str,
        seq: int,
    ) -> None:
        conn.execute(
            "INSERT INTO scope_watermarks(experiment_id, branch_id, episode_id, projected_seq) "
            "VALUES (?,?,?,?) ON CONFLICT(experiment_id, branch_id, episode_id) DO UPDATE SET "
            "projected_seq=MAX(projected_seq, excluded.projected_seq)",
            (exp, branch, ep, seq),
        )
        conn.execute(
            "UPDATE branch_stores SET projected_seq = MAX(projected_seq, ?) "
            "WHERE experiment_id=? AND branch_id=? AND episode_id=?",
            (seq, exp, branch, ep),
        )

    def _mapping_exists(self, exp: str, branch: str, ep: str, event_id: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM event_mappings WHERE experiment_id=? AND branch_id=? "
            "AND episode_id=? AND event_id=?",
            (exp, branch, ep, event_id),
        ).fetchone()
        return row is not None

    def _inflight_exists(self, exp: str, branch: str, ep: str, event_id: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM inflight WHERE experiment_id=? AND branch_id=? "
            "AND episode_id=? AND event_id=?",
            (exp, branch, ep, event_id),
        ).fetchone()
        return row is not None

    def _mark_inflight(self, exp: str, branch: str, ep: str, event_id: str) -> None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            self._conn.execute(
                "INSERT OR IGNORE INTO inflight(experiment_id, branch_id, episode_id, event_id) "
                "VALUES (?,?,?,?)",
                (exp, branch, ep, event_id),
            )
            self._conn.execute("COMMIT")

    def _clear_inflight_tx(
        self, conn: sqlite3.Connection, exp: str, branch: str, ep: str, event_id: str
    ) -> None:
        conn.execute(
            "DELETE FROM inflight WHERE experiment_id=? AND branch_id=? "
            "AND episode_id=? AND event_id=?",
            (exp, branch, ep, event_id),
        )

    def _record_row(
        self, exp: str, branch: str, ep: str, record_id: str
    ) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM records WHERE experiment_id=? AND branch_id=? "
            "AND episode_id=? AND record_id=?",
            (exp, branch, ep, record_id),
        ).fetchone()
        return dict(row) if row is not None else None

    def _visibility(
        self, conn: sqlite3.Connection, exp: str, branch: str, ep: str, record_id: str
    ) -> str:
        row = conn.execute(
            "SELECT visibility FROM visibility WHERE experiment_id=? AND branch_id=? "
            "AND episode_id=? AND record_id=?",
            (exp, branch, ep, record_id),
        ).fetchone()
        return str(row["visibility"]) if row is not None else "active"

    @staticmethod
    def _fire(hook: FaultHook | None, point: str, info: dict[str, Any]) -> None:
        if hook is not None:
            hook(point, info)

    # ------------------------------------------------------------------
    # Projection (outbox-driven + crash replay)
    # ------------------------------------------------------------------

    def _orphan_commits(
        self, exp: str, branch: str, ep: str, backend: DagmemBackend
    ) -> list[dict[str, Any]]:
        known = {
            str(row["commit_id"])
            for row in self._conn.execute(
                "SELECT commit_id FROM applied_commits "
                "WHERE experiment_id=? AND branch_id=? AND episode_id=?",
                (exp, branch, ep),
            ).fetchall()
        }
        log = backend.log()
        commits = list(log.get("commits", []))
        commits.reverse()  # oldest first
        return [
            commit
            for commit in commits
            if str(commit.get("id")) not in known
            and commit.get("op") in ("put", "status set")
        ]

    def _persist_commit_tx(
        self,
        conn: sqlite3.Connection,
        exp: str,
        branch: str,
        ep: str,
        commit_id: str | None,
        op: str,
        added: list[str],
        records: list[str],
    ) -> None:
        if not commit_id:
            return
        conn.execute(
            "INSERT OR IGNORE INTO applied_commits("
            "experiment_id, branch_id, episode_id, commit_id, op, added_json, records_json"
            ") VALUES (?,?,?,?,?,?,?)",
            (
                exp,
                branch,
                ep,
                commit_id,
                op,
                canonical_json_str(added),
                canonical_json_str(records),
            ),
        )

    def _read_store_object(
        self, backend: DagmemBackend, object_id: str
    ) -> tuple[str, dict[str, Any]] | None:
        """Read a raw dagmem object (kind + JSON payload) from the store if present."""
        raw_id = str(object_id)
        if not raw_id.startswith("b3:"):
            return None
        hex_id = raw_id[3:]
        if len(hex_id) < 3:
            return None
        path = Path(backend.store) / "objects" / hex_id[:2] / hex_id[2:]
        if not path.is_file():
            return None
        try:
            content = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ProtocolError(
                ProtocolErrorCode.PROJECTION_STATE_CORRUPT,
                f"Unable to read dagmem object {raw_id!r}: {exc}",
            ) from exc
        lines = content.splitlines()
        if len(lines) < 2:
            raise ProtocolError(
                ProtocolErrorCode.PROJECTION_STATE_CORRUPT,
                f"Malformed dagmem object {raw_id!r}",
            )
        kind = lines[0].strip()
        try:
            payload = json.loads("\n".join(lines[1:]))
        except json.JSONDecodeError as exc:
            raise ProtocolError(
                ProtocolErrorCode.PROJECTION_STATE_CORRUPT,
                f"Malformed JSON in dagmem object {raw_id!r}",
            ) from exc
        if not isinstance(payload, dict):
            raise ProtocolError(
                ProtocolErrorCode.PROJECTION_STATE_CORRUPT,
                f"Dagmem object payload is not an object: {raw_id!r}",
            )
        return kind, payload

    def _validate_orphan_status_event(
        self,
        *,
        exp: str,
        branch: str,
        ep: str,
        backend: DagmemBackend,
        added_event_id: str,
        dagmem_target_id: str,
        dagmem_status: str,
        ledger_event_id: str,
    ) -> None:
        """Verify an orphaned ``status set`` commit matches the replayed event."""
        obj = self._read_store_object(backend, added_event_id)
        if obj is not None:
            kind, payload = obj
            if (
                kind != "status_event"
                or str(payload.get("target")) != dagmem_target_id
                or str(payload.get("status")) != dagmem_status
            ):
                raise ProtocolError(
                    ProtocolErrorCode.PROJECTION_STATE_CORRUPT,
                    "Orphan status event target/status does not match replayed status set",
                    details={
                        "event_id": ledger_event_id,
                        "claimed_event_id": added_event_id,
                        "object_kind": kind,
                        "object_target": payload.get("target"),
                        "object_status": payload.get("status"),
                        "expected_target": dagmem_target_id,
                        "expected_status": dagmem_status,
                    },
                )
        try:
            show = backend.status_show(
                session=self._session(exp, branch, ep),
                record_id=dagmem_target_id,
            )
        except Exception as exc:  # noqa: BLE001 - surface as projection state corruption
            raise ProtocolError(
                ProtocolErrorCode.PROJECTION_STATE_CORRUPT,
                "Unable to verify orphan status event against dagmem status show",
                details={"event_id": ledger_event_id, "error": str(exc)[:300]},
            ) from exc
        if (
            str(show.get("id")) != dagmem_target_id
            or str(show.get("explicit")) != dagmem_status
        ):
            raise ProtocolError(
                ProtocolErrorCode.PROJECTION_STATE_CORRUPT,
                "Orphan status set state does not match replayed event",
                details={
                    "event_id": ledger_event_id,
                    "expected_target": dagmem_target_id,
                    "expected_status": dagmem_status,
                    "found_id": show.get("id"),
                    "found_explicit": show.get("explicit"),
                },
            )

    def _apply_memory_event(
        self,
        entry_outbox_id: int,
        ledger_event: LedgerEvent,
        event: MemoryEvent,
        *,
        fault_hook: FaultHook | None,
    ) -> dict[str, Any]:
        exp = ledger_event.experiment_id
        branch = ledger_event.branch_id
        ep = ledger_event.episode_id
        if self._mapping_exists(exp, branch, ep, ledger_event.event_id):
            with self._lock:
                self._conn.execute("BEGIN IMMEDIATE")
                self._advance_watermark_tx(self._conn, exp, branch, ep, ledger_event.seq)
                self._conn.execute("COMMIT")
            return {"event_id": ledger_event.event_id, "skipped": True, "reconciled": False}

        backend = self._ensure_store(exp, branch, ep)
        inflight = self._inflight_exists(exp, branch, ep, ledger_event.event_id)
        orphans = self._orphan_commits(exp, branch, ep, backend) if inflight else []
        reconciled = False
        dagmem_id: str | None = None
        dagmem_target_id: str | None = None
        commit_id: str | None = None
        commit_op = ""
        commit_added: list[str] = []
        commit_records: list[str] = []

        if event.kind in WRITE_EVENT_KINDS:
            old_row = None
            if event.kind == "record_superseded":
                assert event.supersedes is not None
                old_row = self._record_row(exp, branch, ep, event.supersedes)
                if old_row is None:
                    raise ProtocolError(
                        ProtocolErrorCode.MEMORY_UNKNOWN_RECORD,
                        f"Unknown supersedes record {event.supersedes!r}",
                        details={"record_id": event.record_id, "supersedes": event.supersedes},
                    )
            input_rows: list[dict[str, Any]] = []
            for dep in (*event.inputs, *event.verified_inputs):
                row = self._record_row(exp, branch, ep, dep)
                if row is None:
                    raise ProtocolError(
                        ProtocolErrorCode.MEMORY_UNKNOWN_RECORD,
                        f"Unknown dependency record {dep!r}",
                        details={"record_id": event.record_id, "dependency": dep},
                    )
                if row["dagmem_record_id"] not in [item["dagmem_record_id"] for item in input_rows]:
                    input_rows.append(row)
            if orphans:
                if len(orphans) != 1 or orphans[0].get("op") != "put":
                    raise ProtocolError(
                        ProtocolErrorCode.PROJECTION_STATE_CORRUPT,
                        "Ambiguous orphan dagmem commits during put replay",
                        details={"event_id": ledger_event.event_id, "orphans": [c.get("id") for c in orphans]},
                    )
                orphan = orphans[0]
                recs = list(orphan.get("records", []))
                if len(recs) != 1:
                    raise ProtocolError(
                        ProtocolErrorCode.PROJECTION_STATE_CORRUPT,
                        "Orphan put commit did not add exactly one record",
                    )
                dagmem_id = str(recs[0])
                commit_id = str(orphan["id"])
                commit_op = str(orphan.get("op"))
                commit_added = [str(x) for x in orphan.get("added", [])]
                commit_records = [str(x) for x in recs]
                export = backend.export()
                matched = None
                for node in export["nodes"]:
                    if node.get("id") == dagmem_id:
                        matched = node
                        break
                if matched is None:
                    raise ProtocolError(
                        ProtocolErrorCode.PROJECTION_STATE_CORRUPT,
                        "Orphan put record not found in dagmem export",
                        details={"dagmem_id": dagmem_id},
                    )
                body = matched.get("body")
                if isinstance(body, dict) and body.get("recheck_event_id") not in (
                    None,
                    ledger_event.event_id,
                ):
                    raise ProtocolError(
                        ProtocolErrorCode.PROJECTION_STATE_CORRUPT,
                        "Orphan put record event id mismatch",
                        details={"expected": ledger_event.event_id, "found": body.get("recheck_event_id")},
                    )
                reconciled = True
            else:
                body: dict[str, Any] = {
                    "text": event.text,
                    "recheck_event_id": ledger_event.event_id,
                }
                if event.extra:
                    body["extra"] = event.extra
                self._mark_inflight(exp, branch, ep, ledger_event.event_id)
                self._fire(
                    fault_hook,
                    "before_dagmem_apply",
                    {"event_id": ledger_event.event_id, "kind": event.kind, "seq": ledger_event.seq},
                )
                result = backend.put(
                    session=self._session(exp, branch, ep),
                    record_type=str(event.record_type),
                    body=body,
                    inputs=[str(row["dagmem_record_id"]) for row in input_rows],
                    supersedes=str(old_row["dagmem_record_id"]) if old_row is not None else None,
                    writer="recheck-projector",
                )
                dagmem_id = str(result["id"])
                commit_id = str(result["commit"])
                commit_op = "put"
                commit_added = []
                commit_records = [dagmem_id]
                self._fire(
                    fault_hook,
                    "after_dagmem_apply",
                    {"event_id": ledger_event.event_id, "kind": event.kind, "seq": ledger_event.seq,
                     "dagmem_id": dagmem_id, "commit": commit_id},
                )
            with self._lock:
                self._conn.execute("BEGIN IMMEDIATE")
                self._clear_inflight_tx(self._conn, exp, branch, ep, ledger_event.event_id)
                self._conn.execute(
                    "INSERT INTO event_mappings(experiment_id, branch_id, episode_id, event_id, "
                    "ledger_seq, memory_kind, logical_record_id, dagmem_id, dagmem_target_id) "
                    "VALUES (?,?,?,?,?,?,?,?,?)",
                    (exp, branch, ep, ledger_event.event_id, ledger_event.seq, event.kind,
                     event.record_id, dagmem_id, None),
                )
                self._conn.execute(
                    "INSERT INTO records(experiment_id, branch_id, episode_id, record_id, "
                    "dagmem_record_id, record_type, text, ledger_seq, supersedes, scope_json) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (exp, branch, ep, event.record_id, dagmem_id, event.record_type, event.text,
                     ledger_event.seq, event.supersedes,
                     canonical_json_str(event.scope) if event.scope is not None else None),
                )
                self._conn.execute(
                    "INSERT INTO visibility(experiment_id, branch_id, episode_id, record_id, "
                    "visibility, updated_seq) VALUES (?,?,?,?,?,?) "
                    "ON CONFLICT(experiment_id, branch_id, episode_id, record_id) DO NOTHING",
                    (exp, branch, ep, event.record_id, "active", ledger_event.seq),
                )
                self._conn.execute(
                    "INSERT INTO visibility_history(experiment_id, branch_id, episode_id, record_id, "
                    "seq, visibility) VALUES (?,?,?,?,?,?)",
                    (exp, branch, ep, event.record_id, ledger_event.seq, "active"),
                )
                self._persist_commit_tx(
                    self._conn, exp, branch, ep, commit_id, commit_op, commit_added, commit_records
                )
                self._advance_watermark_tx(self._conn, exp, branch, ep, ledger_event.seq)
                self._conn.execute("COMMIT")
        elif event.kind in ("record_revoked", "record_confirmed"):
            target_row = self._record_row(exp, branch, ep, str(event.record_id))
            if target_row is None:
                raise ProtocolError(
                    ProtocolErrorCode.MEMORY_UNKNOWN_RECORD,
                    f"Unknown record {event.record_id!r}",
                    details={"record_id": event.record_id},
                )
            dagmem_target_id = str(target_row["dagmem_record_id"])
            dagmem_status = "revoked" if event.kind == "record_revoked" else "confirmed"
            if orphans:
                if len(orphans) != 1 or orphans[0].get("op") != "status set":
                    raise ProtocolError(
                        ProtocolErrorCode.PROJECTION_STATE_CORRUPT,
                        "Ambiguous orphan dagmem status commits during replay",
                        details={"event_id": ledger_event.event_id},
                    )
                orphan = orphans[0]
                added = [str(x) for x in orphan.get("added", [])]
                if len(added) != 1:
                    raise ProtocolError(
                        ProtocolErrorCode.PROJECTION_STATE_CORRUPT,
                        "Orphan status commit must add exactly one status event",
                    )
                dagmem_id = added[0]
                self._validate_orphan_status_event(
                    exp=exp,
                    branch=branch,
                    ep=ep,
                    backend=backend,
                    added_event_id=dagmem_id,
                    dagmem_target_id=dagmem_target_id,
                    dagmem_status=dagmem_status,
                    ledger_event_id=ledger_event.event_id,
                )
                commit_id = str(orphan["id"])
                commit_op = "status set"
                commit_added = added
                commit_records = []
                reconciled = True
            else:
                self._mark_inflight(exp, branch, ep, ledger_event.event_id)
                self._fire(
                    fault_hook,
                    "before_dagmem_apply",
                    {"event_id": ledger_event.event_id, "kind": event.kind, "seq": ledger_event.seq},
                )
                result = backend.status_set(
                    session=self._session(exp, branch, ep),
                    record_id=dagmem_target_id,
                    status=dagmem_status,
                    reason=event.reason or f"recheck:{event.kind}",
                )
                dagmem_id = str(result["event"])
                commit_id = str(result["commit"])
                commit_op = "status set"
                commit_added = [dagmem_id]
                commit_records = []
                self._fire(
                    fault_hook,
                    "after_dagmem_apply",
                    {"event_id": ledger_event.event_id, "kind": event.kind, "seq": ledger_event.seq,
                     "dagmem_id": dagmem_id, "commit": commit_id},
                )
            with self._lock:
                self._conn.execute("BEGIN IMMEDIATE")
                self._clear_inflight_tx(self._conn, exp, branch, ep, ledger_event.event_id)
                self._conn.execute(
                    "INSERT INTO event_mappings(experiment_id, branch_id, episode_id, event_id, "
                    "ledger_seq, memory_kind, logical_record_id, dagmem_id, dagmem_target_id) "
                    "VALUES (?,?,?,?,?,?,?,?,?)",
                    (exp, branch, ep, ledger_event.event_id, ledger_event.seq, event.kind,
                     event.record_id, dagmem_id, dagmem_target_id),
                )
                self._persist_commit_tx(
                    self._conn, exp, branch, ep, commit_id, commit_op, commit_added, commit_records
                )
                self._advance_watermark_tx(self._conn, exp, branch, ep, ledger_event.seq)
                self._conn.execute("COMMIT")
        elif event.kind in ("record_archived", "record_unarchived"):
            if inflight or orphans:
                raise ProtocolError(
                    ProtocolErrorCode.PROJECTION_STATE_CORRUPT,
                    "Unexpected inflight state for visibility-only event",
                    details={"event_id": ledger_event.event_id},
                )
            target_row = self._record_row(exp, branch, ep, str(event.record_id))
            if target_row is None:
                raise ProtocolError(
                    ProtocolErrorCode.MEMORY_UNKNOWN_RECORD,
                    f"Unknown record {event.record_id!r}",
                    details={"record_id": event.record_id},
                )
            visibility = "archived" if event.kind == "record_archived" else "active"
            with self._lock:
                self._conn.execute("BEGIN IMMEDIATE")
                self._conn.execute(
                    "INSERT INTO event_mappings(experiment_id, branch_id, episode_id, event_id, "
                    "ledger_seq, memory_kind, logical_record_id, dagmem_id, dagmem_target_id) "
                    "VALUES (?,?,?,?,?,?,?,?,?)",
                    (exp, branch, ep, ledger_event.event_id, ledger_event.seq, event.kind,
                     event.record_id, None, None),
                )
                self._conn.execute(
                    "INSERT INTO visibility(experiment_id, branch_id, episode_id, record_id, "
                    "visibility, updated_seq) VALUES (?,?,?,?,?,?) "
                    "ON CONFLICT(experiment_id, branch_id, episode_id, record_id) DO UPDATE SET "
                    "visibility=excluded.visibility, updated_seq=excluded.updated_seq",
                    (exp, branch, ep, event.record_id, visibility, ledger_event.seq),
                )
                self._conn.execute(
                    "INSERT INTO visibility_history(experiment_id, branch_id, episode_id, record_id, "
                    "seq, visibility) VALUES (?,?,?,?,?,?)",
                    (exp, branch, ep, event.record_id, ledger_event.seq, visibility),
                )
                self._advance_watermark_tx(self._conn, exp, branch, ep, ledger_event.seq)
                self._conn.execute("COMMIT")
        else:  # pragma: no cover - schema validation rejects unknown kinds
            raise ProtocolError(ProtocolErrorCode.MEMORY_EVENT_INVALID, f"Unsupported kind {event.kind!r}")

        self._fire(
            fault_hook,
            "after_local_state_before_ack",
            {"event_id": ledger_event.event_id, "outbox_id": entry_outbox_id},
        )
        return {
            "event_id": ledger_event.event_id,
            "skipped": False,
            "reconciled": reconciled,
            "dagmem_id": dagmem_id,
        }

    def project_pending(
        self,
        *,
        max_entries: int | None = None,
        fault_hook: FaultHook | None = None,
    ) -> dict[str, Any]:
        """Consume ledger outbox entries after the projector watermark."""
        ledger = self.ledger
        watermark = ledger.get_projection_watermark(self.projector_name)
        entries = ledger.fetch_outbox(after_cursor=watermark)
        if max_entries is not None:
            entries = entries[:max_entries]
        processed = 0
        memory_events = 0
        skipped_non_memory = 0
        reconciled_events: list[str] = []
        for entry in entries:
            ledger_event = entry.event
            exp = ledger_event.experiment_id
            branch = ledger_event.branch_id
            ep = ledger_event.episode_id
            event = decode_memory_event_from_ledger(ledger_event)
            if event is None:
                with self._lock:
                    self._conn.execute("BEGIN IMMEDIATE")
                    self._advance_watermark_tx(self._conn, exp, branch, ep, ledger_event.seq)
                    self._conn.execute("COMMIT")
                skipped_non_memory += 1
            else:
                memory_events += 1
                outcome = self._apply_memory_event(
                    entry.outbox_id, ledger_event, event, fault_hook=fault_hook
                )
                if outcome.get("reconciled"):
                    reconciled_events.append(ledger_event.event_id)
            ledger.acknowledge_outbox(
                self.projector_name,
                entry.outbox_id,
                state={
                    "projector": self.projector_name,
                    "last_event_id": ledger_event.event_id,
                    "last_seq": ledger_event.seq,
                },
            )
            self._fire(
                fault_hook,
                "after_ack",
                {"event_id": ledger_event.event_id, "outbox_id": entry.outbox_id},
            )
            processed += 1
        return {
            "projector": self.projector_name,
            "processed": processed,
            "memory_events": memory_events,
            "skipped_non_memory": skipped_non_memory,
            "reconciled_events": reconciled_events,
            "ledger_watermark": ledger.get_projection_watermark(self.projector_name),
        }

    # ------------------------------------------------------------------
    # Watermark lag guard and ledger-derived state
    # ------------------------------------------------------------------

    def projected_seq(self, scope: tuple[str, str, str]) -> int:
        exp, branch, ep = scope
        return self._get_scope_watermark(self._conn, exp, branch, ep)

    def branch_watermark(self, experiment_id: str, branch_id: str) -> int:
        row = self._conn.execute(
            "SELECT MAX(projected_seq) AS mx FROM branch_stores "
            "WHERE experiment_id=? AND branch_id=?",
            (experiment_id, branch_id),
        ).fetchone()
        branch_seq = int(row["mx"]) if row is not None and row["mx"] is not None else 0
        scope_row = self._conn.execute(
            "SELECT MAX(projected_seq) AS mx FROM scope_watermarks "
            "WHERE experiment_id=? AND branch_id=?",
            (experiment_id, branch_id),
        ).fetchone()
        return max(
            branch_seq,
            int(scope_row["mx"]) if scope_row and scope_row["mx"] is not None else 0,
        )

    def check_fresh(self, scope: tuple[str, str, str]) -> dict[str, Any]:
        exp, branch, ep = scope
        ledger_version = self.ledger.get_scope_version(scope)
        scope_projected = self._get_scope_watermark(self._conn, exp, branch, ep)
        branch_projected = self.branch_watermark(exp, branch)
        if scope_projected < ledger_version:
            raise ProtocolError(
                ProtocolErrorCode.PROJECTION_LAG,
                "Projection is behind the authoritative ledger scope version",
                details={
                    "scope": list(scope),
                    "projected_seq": scope_projected,
                    "branch_projected_seq": branch_projected,
                    "ledger_seq": ledger_version,
                },
            )
        return {
            "scope": list(scope),
            "projected_seq": scope_projected,
            "branch_projected_seq": branch_projected,
            "ledger_seq": ledger_version,
        }

    def memory_events(self, scope: tuple[str, str, str]) -> list[MemoryEvent]:
        ledger_events = self.ledger.get_events(scope)
        decoded: list[MemoryEvent] = []
        for ledger_event in ledger_events:
            event = decode_memory_event_from_ledger(ledger_event)
            if event is not None:
                decoded.append(event)
        return decoded

    def independent_state(self, scope: tuple[str, str, str]) -> IndependentState:
        return evaluate_independent_state(self.memory_events(scope))

    # ------------------------------------------------------------------
    # Derived views and queries (watermark-guarded)
    # ------------------------------------------------------------------

    def _branch_rows(self, exp: str, branch: str, ep: str) -> list[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM records WHERE experiment_id=? AND branch_id=? AND episode_id=? "
            "ORDER BY ledger_seq, record_id",
            (exp, branch, ep),
        ).fetchall()

    def _dagmem_maps(
        self, exp: str, branch: str, ep: str
    ) -> tuple[DagmemBackend | None, dict[str, dict[str, Any]], dict[str, dict[str, Any]],
               list[dict[str, Any]]]:
        backend = None
        try:
            backend = self._backend(exp, branch, ep)
        except ProtocolError:
            backend = None
        if backend is None:
            return None, {}, {}, []
        export = backend.export()
        nodes_by_id = {str(node["id"]): node for node in export["nodes"]}
        edges = list(export["edges"])
        return backend, nodes_by_id, {edge["to"]: edge for edge in edges}, edges

    def collection_snapshot(
        self,
        scope: tuple[str, str, str],
        *,
        include_archived: bool = True,
    ) -> dict[str, Any]:
        exp, branch, ep = scope
        freshness = self.check_fresh(scope)
        independent = self.independent_state(scope)
        rows = self._branch_rows(exp, branch, ep)
        backend, nodes_by_id, _, edges = self._dagmem_maps(exp, branch, ep)
        superseded_logical: dict[str, list[str]] = {}
        dagmem_to_logical: dict[str, str] = {}
        for row in rows:
            dagmem_to_logical[str(row["dagmem_record_id"])] = str(row["record_id"])
        for edge in edges:
            if edge.get("rel") == "supersedes":
                new_id = dagmem_to_logical.get(str(edge.get("from")))
                old_id = dagmem_to_logical.get(str(edge.get("to")))
                if new_id and old_id:
                    superseded_logical.setdefault(old_id, []).append(new_id)
        for values in superseded_logical.values():
            values.sort()

        # Native dagmem review recommendations mapped back to logical ids.
        native_review_ids: list[str] = []
        if backend is not None:
            raw_review = backend.review(
                session=self._query_session(exp, branch, ep)
            )
            native_review_ids = sorted(
                {
                    dagmem_to_logical.get(str(item.get("id")), str(item.get("id")))
                    for item in raw_review.get("items", [])
                }
            )
        native_effective: dict[str, Any] = {}
        for node in nodes_by_id.values():
            node_id = str(node["id"])
            native_effective[dagmem_to_logical.get(node_id, node_id)] = node.get("effective")
        native_effective = dict(sorted(native_effective.items()))
        native_effective_nonvalid = sorted(
            rid
            for rid, status in native_effective.items()
            if status in ("suspect", "stale", "possibly_affected", "disputed")
        )
        native_suggested = sorted(set(native_review_ids) | set(native_effective_nonvalid))
        graph_edges: dict[str, list[dict[str, str]]] = {
            "declared": [],
            "observed": [],
            "seen": [],
            "supersedes": [],
        }
        for edge in edges:
            rel = str(edge.get("rel", "unknown"))
            entry: dict[str, Any] = {
                "from": dagmem_to_logical.get(
                    str(edge.get("from")), str(edge.get("from"))
                ),
                "to": dagmem_to_logical.get(
                    str(edge.get("to")), str(edge.get("to"))
                ),
            }
            for key, value in edge.items():
                if key in ("from", "to", "rel"):
                    continue
                entry[str(key)] = value
            graph_edges.setdefault(rel, []).append(entry)
        for rel in list(graph_edges):
            graph_edges[rel] = sorted(
                graph_edges[rel], key=lambda item: canonical_json_str(item)
            )
        graph_edges = {rel: graph_edges[rel] for rel in sorted(graph_edges)}

        validity: dict[str, dict[str, Any]] = {}
        records_meta: dict[str, dict[str, Any]] = {}
        active_records: list[str] = []
        archived_records: list[str] = []
        dagmem_record_map: dict[str, str] = {}
        visibility_table: dict[str, str] = {}
        for row in rows:
            rid = str(row["record_id"])
            dagmem_id = str(row["dagmem_record_id"])
            node = nodes_by_id.get(dagmem_id)
            effective = str(node.get("effective")) if node is not None else None
            vis_row = self._conn.execute(
                "SELECT visibility FROM visibility WHERE experiment_id=? AND branch_id=? "
                "AND episode_id=? AND record_id=?",
                (exp, branch, ep, rid),
            ).fetchone()
            visibility = str(vis_row["visibility"]) if vis_row is not None else "active"
            visibility_table[rid] = visibility
            ind_rec = independent.records.get(rid, {})
            validity_state = {
                "visibility": visibility,
                "validity": ind_rec.get("validity", "valid"),
                "explicit": ind_rec.get("explicit", "valid"),
                "effective": effective,
                "superseded_by": list(superseded_logical.get(rid, ind_rec.get("superseded_by", []))),
                "needs_recheck": rid in independent.recheck_reasons and bool(independent.recheck_reasons[rid]),
            }
            validity[rid] = validity_state
            records_meta[rid] = {
                "record_id": rid,
                "record_type": str(row["record_type"]),
                "text": str(row["text"]),
                "seq": int(row["ledger_seq"]),
                "supersedes": row["supersedes"],
            }
            dagmem_record_map[rid] = dagmem_id
            if visibility == "active":
                active_records.append(rid)
            else:
                archived_records.append(rid)
        active_records.sort()
        archived_records.sort()
        recheck_set = sorted(independent.recheck_set)
        core = {
            "scope": list(scope),
            "active_records": active_records,
            "archived_records": archived_records,
            "valid_records": sorted(
                rid for rid, state in validity.items() if state["validity"] == "valid"
            ),
            "validity": validity,
            "visibility_table": dict(sorted(visibility_table.items())),
            "native_effective": native_effective,
            "native_review_ids": native_review_ids,
            "native_effective_nonvalid": native_effective_nonvalid,
            "native_suggested": native_suggested,
            "graph_edges": graph_edges,
            "recheck_set": recheck_set,
            "recheck_reasons": {
                rid: independent.recheck_reasons[rid]
                for rid in sorted(independent.recheck_reasons)
                if independent.recheck_reasons[rid]
            },
            "records": records_meta,
        }
        digest = sha256_prefixed(canonical_json_str(core).encode("utf-8"))
        snapshot = dict(core)
        snapshot["projected_seq"] = freshness["projected_seq"]
        snapshot["ledger_seq"] = freshness["ledger_seq"]
        snapshot["dagmem_record_ids"] = dagmem_record_map
        snapshot["snapshot_digest"] = digest
        if not include_archived:
            snapshot["records"] = {
                rid: meta for rid, meta in records_meta.items() if rid in set(active_records)
            }
        return snapshot

    def _archived_ids(self, exp: str, branch: str, ep: str) -> set[str]:
        rows = self._conn.execute(
            "SELECT record_id FROM visibility WHERE experiment_id=? AND branch_id=? "
            "AND episode_id=? AND visibility='archived'",
            (exp, branch, ep),
        ).fetchall()
        return {str(row["record_id"]) for row in rows}

    def _logical_to_dagmem(self, exp: str, branch: str, ep: str) -> dict[str, str]:
        return {
            str(row["record_id"]): str(row["dagmem_record_id"])
            for row in self._branch_rows(exp, branch, ep)
        }

    def _dagmem_to_logical(self, exp: str, branch: str, ep: str) -> dict[str, str]:
        return {
            str(row["dagmem_record_id"]): str(row["record_id"])
            for row in self._branch_rows(exp, branch, ep)
        }

    def search(
        self,
        scope: tuple[str, str, str],
        query: str,
        *,
        limit: int = 10,
        include_archived: bool = False,
    ) -> dict[str, Any]:
        exp, branch, ep = scope
        self.check_fresh(scope)
        rows = self._branch_rows(exp, branch, ep)
        if not rows:
            return {"results": [], "accesses": 0, "hidden_archived": 0}
        backend = self._backend(exp, branch, ep)
        archived = self._archived_ids(exp, branch, ep)
        request_limit = limit if (include_archived or not archived) else limit + len(archived) + 5
        raw = backend.search(
            session=self._query_session(exp, branch, ep),
            query=query,
            limit=request_limit,
        )
        d2l = self._dagmem_to_logical(exp, branch, ep)
        results: list[dict[str, Any]] = []
        hidden = 0
        for item in raw.get("results", []):
            did = str(item["id"])
            rid = d2l.get(did)
            if rid is None:
                continue
            if rid in archived and not include_archived:
                hidden += 1
                continue
            results.append(
                {
                    "record_id": rid,
                    "dagmem_record_id": did,
                    "type": item.get("type"),
                    "score": item.get("score"),
                    "snippet": item.get("snippet"),
                    "effective": item.get("effective"),
                    "visibility": "archived" if rid in archived else "active",
                }
            )
            if len(results) >= limit:
                break
        return {"results": results, "accesses": 1, "hidden_archived": hidden}

    def context(
        self,
        scope: tuple[str, str, str],
        query: str,
        *,
        budget_chars: int = 4000,
        include_archived: bool = False,
    ) -> dict[str, Any]:
        exp, branch, ep = scope
        self.check_fresh(scope)
        rows = self._branch_rows(exp, branch, ep)
        if not rows:
            return {"text": "", "included": [], "included_dagmem_ids": [], "accesses": 0}
        backend = self._backend(exp, branch, ep)
        archived = self._archived_ids(exp, branch, ep)
        if include_archived or not archived:
            raw = backend.context(
                session=self._query_session(exp, branch, ep),
                query=query,
                budget_chars=budget_chars,
            )
            d2l = self._dagmem_to_logical(exp, branch, ep)
            included_ids = [str(x) for x in raw.get("included", [])]
            return {
                "text": str(raw.get("text", "")),
                "included": [d2l.get(x, x) for x in included_ids],
                "included_dagmem_ids": included_ids,
                "accesses": 1,
            }
        # Visibility-aware fallback when the branch has archived records: use
        # real dagmem search for ranking, then assemble a bounded context while
        # hiding archived records from default retrieval.
        raw_search = backend.search(
            session=self._query_session(exp, branch, ep),
            query=query,
            limit=max(20, len(archived) + 10),
        )
        d2l = self._dagmem_to_logical(exp, branch, ep)
        export = backend.export()
        nodes_by_id = {str(node["id"]): node for node in export["nodes"]}
        chunks: list[str] = []
        included: list[str] = []
        included_dids: list[str] = []
        total_len = 0
        for item in raw_search.get("results", []):
            did = str(item["id"])
            rid = d2l.get(did)
            if rid is None or rid in archived:
                continue
            node = nodes_by_id.get(did, {})
            body = node.get("body", {})
            text = str(body.get("text", "")) if isinstance(body, dict) else ""
            chunk = f"{did}\n{item.get('type')}\n{item.get('effective') or node.get('effective')}\n{text}"
            if total_len and total_len + 1 + len(chunk) > budget_chars:
                continue
            if not total_len and len(chunk) > budget_chars:
                chunk = chunk[:budget_chars]
            sep = "\n" if chunks else ""
            chunks.append(sep + chunk)
            total_len += len(sep) + len(chunk)
            included.append(rid)
            included_dids.append(did)
        return {
            "text": "".join(chunks),
            "included": included,
            "included_dagmem_ids": included_dids,
            "accesses": 2,
        }

    def trace_logical(
        self,
        scope: tuple[str, str, str],
        record_id: str,
        *,
        direction: str = "up",
        deps: str = "declared",
        depth: int | None = None,
    ) -> dict[str, Any]:
        exp, branch, ep = scope
        self.check_fresh(scope)
        l2d = self._logical_to_dagmem(exp, branch, ep)
        if record_id not in l2d:
            raise ProtocolError(
                ProtocolErrorCode.MEMORY_UNKNOWN_RECORD,
                f"Unknown record {record_id!r}",
                details={"record_id": record_id},
            )
        backend = self._backend(exp, branch, ep)
        raw = backend.trace(
            session=self._query_session(exp, branch, ep),
            record_id=l2d[record_id],
            direction=direction,
            deps=deps,
            depth=depth,
        )
        d2l = self._dagmem_to_logical(exp, branch, ep)
        archived = self._archived_ids(exp, branch, ep)
        nodes = []
        for node in raw.get("nodes", []):
            did = str(node.get("id"))
            rid = d2l.get(did)
            if rid is None:
                continue
            nodes.append(
                {
                    "record_id": rid,
                    "dagmem_record_id": did,
                    "type": node.get("type"),
                    "effective": node.get("effective"),
                    "visibility": "archived" if rid in archived else "active",
                }
            )
        edges = []
        for edge in raw.get("edges", []):
            edges.append(
                {
                    "from": d2l.get(str(edge.get("from")), str(edge.get("from"))),
                    "to": d2l.get(str(edge.get("to")), str(edge.get("to"))),
                    "kind": edge.get("kind"),
                }
            )
        return {
            "root": record_id,
            "nodes": nodes,
            "edges": edges,
            "nodes_total": raw.get("nodes_total", len(nodes)),
            "truncated": raw.get("truncated", False),
            "reachable_archived": sorted(
                node["record_id"] for node in nodes if node["visibility"] == "archived"
            ),
        }

    def native_review(self, scope: tuple[str, str, str]) -> dict[str, Any]:
        """Return native dagmem review output mapped to logical record ids (advisory)."""
        exp, branch, ep = scope
        self.check_fresh(scope)
        rows = self._branch_rows(exp, branch, ep)
        if not rows:
            return {"items": [], "total": 0, "truncated": False, "advisory": True}
        backend = self._backend(exp, branch, ep)
        raw = backend.review(session=self._query_session(exp, branch, ep))
        d2l = self._dagmem_to_logical(exp, branch, ep)
        items = []
        for item in raw.get("items", []):
            direct = []
            for cause in item.get("direct_causes", []):
                direct.append(
                    {
                        "cause": d2l.get(str(cause.get("cause")), str(cause.get("cause"))),
                        "replacements": [
                            d2l.get(str(rep), str(rep)) for rep in cause.get("replacements", [])
                        ],
                    }
                )
            items.append(
                {
                    "record_id": d2l.get(str(item.get("id")), str(item.get("id"))),
                    "dagmem_id": str(item.get("id")),
                    "type": item.get("type"),
                    "seq": item.get("seq"),
                    "direct_causes": direct,
                    "via": [d2l.get(str(x), str(x)) for x in item.get("via", [])],
                    "superseded_by": [
                        d2l.get(str(x), str(x)) for x in item.get("superseded_by", [])
                    ],
                }
            )
        return {
            "items": items,
            "total": raw.get("total", len(items)),
            "truncated": raw.get("truncated", False),
            "advisory": True,
        }

    def native_status_snapshot(self, scope: tuple[str, str, str]) -> dict[str, Any]:
        exp, branch, ep = scope
        self.check_fresh(scope)
        rows = self._branch_rows(exp, branch, ep)
        if not rows:
            return {"effective": {}}
        backend = self._backend(exp, branch, ep)
        export = backend.export()
        d2l = self._dagmem_to_logical(exp, branch, ep)
        effective = {}
        for node in export["nodes"]:
            rid = d2l.get(str(node["id"]))
            if rid is not None:
                effective[rid] = node.get("effective")
        return {"effective": effective, "node_count": len(export["nodes"])}

    def native_recheck_suggestions(self, scope: tuple[str, str, str]) -> dict[str, Any]:
        """Native dagmem-only recheck suggestions (no Python independent evaluator)."""
        exp, branch, ep = scope
        self.check_fresh(scope)
        rows = self._branch_rows(exp, branch, ep)
        if not rows:
            return {
                "native_review_ids": [],
                "native_effective_nonvalid": [],
                "native_suggested": [],
                "advisory": True,
            }
        review = self.native_review(scope)
        native_review_ids = sorted({item["record_id"] for item in review["items"]})
        native_effective = self.native_status_snapshot(scope)["effective"]
        native_nonvalid = sorted(
            rid
            for rid, status in native_effective.items()
            if status in ("suspect", "stale", "possibly_affected", "disputed")
        )
        return {
            "native_review": review,
            "native_review_ids": native_review_ids,
            "native_effective_nonvalid": native_nonvalid,
            "native_suggested": sorted(set(native_review_ids) | set(native_nonvalid)),
            "advisory": True,
        }

    def recheck_report(self, scope: tuple[str, str, str]) -> dict[str, Any]:
        """Required independent recheck set plus native dagmem advisory suggestions."""
        exp, branch, ep = scope
        self.check_fresh(scope)
        state = self.independent_state(scope)
        required = sorted(state.recheck_set)
        native = self.native_recheck_suggestions(scope)
        native_review_ids = native["native_review_ids"]
        native_nonvalid = native["native_effective_nonvalid"]
        native_suggested = native["native_suggested"]
        required_set = set(required)
        suggested_set = set(native_suggested)
        return {
            "required": required,
            "required_reasons": {
                rid: state.recheck_reasons[rid] for rid in required
            },
            "native_review": native["native_review"],
            "native_review_ids": native_review_ids,
            "native_effective_nonvalid": native_nonvalid,
            "native_suggested": native_suggested,
            "advisory": True,
            "native_missed": sorted(required_set - suggested_set),
            "native_extra_unvalidated": sorted(suggested_set - required_set),
        }

    # ------------------------------------------------------------------
    # Store maintenance helpers
    # ------------------------------------------------------------------

    def _resolve_episode(
        self, experiment_id: str, branch_id: str, episode_id: str | None
    ) -> str:
        if episode_id is not None:
            return episode_id
        rows = self._conn.execute(
            "SELECT episode_id FROM branch_stores WHERE experiment_id=? AND branch_id=?",
            (experiment_id, branch_id),
        ).fetchall()
        if len(rows) == 1:
            return str(rows[0]["episode_id"])
        if not rows:
            raise ProtocolError(
                ProtocolErrorCode.PROJECTION_STATE_CORRUPT,
                f"No dagmem store projected for branch "
                f"{experiment_id!r}/{branch_id!r}",
            )
        raise ProtocolError(
            ProtocolErrorCode.PROJECTION_STATE_CORRUPT,
            f"Multiple episodes exist for branch {experiment_id!r}/{branch_id!r}; "
            "specify episode_id",
        )

    def store_path(
        self, experiment_id: str, branch_id: str, episode_id: str | None = None
    ) -> Path | None:
        if episode_id is None:
            rows = self._conn.execute(
                "SELECT store_dir FROM branch_stores WHERE experiment_id=? AND branch_id=?",
                (experiment_id, branch_id),
            ).fetchall()
            if len(rows) == 1:
                return Path(rows[0]["store_dir"])
            return None
        row = self._conn.execute(
            "SELECT store_dir FROM branch_stores "
            "WHERE experiment_id=? AND branch_id=? AND episode_id=?",
            (experiment_id, branch_id, episode_id),
        ).fetchone()
        return Path(row["store_dir"]) if row is not None else None

    def verify_store(
        self, experiment_id: str, branch_id: str, episode_id: str | None = None
    ) -> dict[str, Any]:
        ep = self._resolve_episode(experiment_id, branch_id, episode_id)
        backend = self._backend(experiment_id, branch_id, ep)
        return backend.verify()

    def reindex_store(
        self, experiment_id: str, branch_id: str, episode_id: str | None = None
    ) -> dict[str, Any]:
        ep = self._resolve_episode(experiment_id, branch_id, episode_id)
        backend = self._backend(experiment_id, branch_id, ep)
        return backend.reindex()

    def event_mapping_rows(
        self,
        experiment_id: str,
        branch_id: str,
        episode_id: str | None = None,
    ) -> list[dict[str, Any]]:
        if episode_id is None:
            rows = self._conn.execute(
                "SELECT * FROM event_mappings WHERE experiment_id=? AND branch_id=? "
                "ORDER BY ledger_seq",
                (experiment_id, branch_id),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM event_mappings WHERE experiment_id=? AND branch_id=? "
                "AND episode_id=? ORDER BY ledger_seq",
                (experiment_id, branch_id, episode_id),
            ).fetchall()
        return [dict(row) for row in rows]

    def visibility_rows(
        self,
        experiment_id: str,
        branch_id: str,
        episode_id: str | None = None,
    ) -> list[dict[str, Any]]:
        if episode_id is None:
            rows = self._conn.execute(
                "SELECT record_id, visibility, updated_seq FROM visibility "
                "WHERE experiment_id=? AND branch_id=? ORDER BY record_id",
                (experiment_id, branch_id),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT record_id, visibility, updated_seq FROM visibility "
                "WHERE experiment_id=? AND branch_id=? AND episode_id=? ORDER BY record_id",
                (experiment_id, branch_id, episode_id),
            ).fetchall()
        return [dict(row) for row in rows]


def rebuild_projector(
    ledger: Ledger,
    base_dir: Path | str,
    *,
    binary: Path | str | None = None,
    backend_factory: Callable[[Path], DagmemBackend] | None = None,
    rebuild_projector_name: str = "dagmem-projector-rebuild-v1",
    fault_hook: FaultHook | None = None,
) -> tuple[DagmemProjector, dict[str, Any]]:
    """Delete all derived projector/dagmem state and rebuild from ledger events."""
    base = Path(base_dir)
    if base.exists():
        shutil.rmtree(base)
    projector = DagmemProjector(
        ledger,
        base,
        binary=binary,
        backend_factory=backend_factory,
        projector_name=rebuild_projector_name,
    )
    report = projector.project_pending(fault_hook=fault_hook)
    return projector, report


__all__ = [
    "CliCounter",
    "DagmemProjector",
    "FaultHook",
    "rebuild_projector",
]
