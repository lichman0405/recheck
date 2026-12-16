"""SQLite WAL authoritative event ledger with objects, outbox, leases, budget, and recovery."""

from __future__ import annotations

from contextlib import contextmanager
import datetime as dt
import json
import math
from pathlib import Path
import secrets
import sqlite3
import threading
import time
from typing import Any, Callable, Iterator, Literal

from recheck.core.lease import Lease, LeaseToken
from recheck.core.models import (
    BudgetState,
    CommitResult,
    ControlEventCommit,
    ExternalOutcome,
    OperationRecord,
    OperationRun,
    OutboxEntry,
    ProjectionAck,
    ProjectionResult,
    RecoveryReport,
    StateViewResult,
)
from recheck.core.objects import ObjectRef, ObjectStore, ScannedObject
from recheck.core.outbox import OUTBOX_TOPIC_EVENTS_V1
from recheck.core.view import (
    STATE_VIEW_SCHEMA,
    apply_event_to_view,
    build_view_from_events,
    canonical_view,
    new_state_view,
    scope_key,
)
from recheck.protocol.canonical import (
    canonical_hash,
    canonical_json_str,
    ensure_finite_json,
    format_utc_rfc3339,
    sha256_prefixed,
    validate_sha256_prefixed,
)
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode
from recheck.protocol.compat import parse_core_model
from recheck.protocol.models import Event, Receipt

FaultHook = Callable[[str], None]
Reducer = Callable[[dict[str, Any], Event], dict[str, Any]]

SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS schema_meta (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS scopes (
        experiment_id TEXT NOT NULL,
        branch_id TEXT NOT NULL,
        episode_id TEXT NOT NULL,
        version INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (experiment_id, branch_id, episode_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS events (
        event_id TEXT PRIMARY KEY,
        experiment_id TEXT NOT NULL,
        branch_id TEXT NOT NULL,
        episode_id TEXT NOT NULL,
        seq INTEGER NOT NULL,
        idempotency_key TEXT NOT NULL,
        expected_version INTEGER NOT NULL,
        epoch INTEGER NOT NULL,
        kind TEXT NOT NULL,
        payload_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        UNIQUE (experiment_id, branch_id, episode_id, seq)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_events_scope
        ON events (experiment_id, branch_id, episode_id, seq)
    """,
    """
    CREATE TABLE IF NOT EXISTS receipts (
        receipt_id TEXT PRIMARY KEY,
        experiment_id TEXT NOT NULL,
        branch_id TEXT NOT NULL,
        episode_id TEXT NOT NULL,
        operation_id TEXT NOT NULL,
        idempotency_key TEXT NOT NULL,
        request_fingerprint TEXT NOT NULL,
        canonical_json TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_receipts_scope
        ON receipts (experiment_id, branch_id, episode_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS idempotency_keys (
        experiment_id TEXT NOT NULL,
        branch_id TEXT NOT NULL,
        episode_id TEXT NOT NULL,
        idempotency_key TEXT NOT NULL,
        request_fingerprint TEXT NOT NULL,
        response_json TEXT NOT NULL,
        receipt_id TEXT NOT NULL,
        operation_id TEXT,
        event_id TEXT NOT NULL,
        created_at TEXT NOT NULL,
        PRIMARY KEY (experiment_id, branch_id, episode_id, idempotency_key)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS budgets (
        experiment_id TEXT NOT NULL,
        branch_id TEXT NOT NULL,
        episode_id TEXT NOT NULL,
        initial_budget INTEGER NOT NULL CHECK (initial_budget >= 0),
        spent INTEGER NOT NULL DEFAULT 0 CHECK (spent >= 0),
        reserved INTEGER NOT NULL DEFAULT 0 CHECK (reserved >= 0),
        PRIMARY KEY (experiment_id, branch_id, episode_id),
        CHECK (spent + reserved <= initial_budget)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS operations (
        operation_id TEXT NOT NULL,
        experiment_id TEXT NOT NULL,
        branch_id TEXT NOT NULL,
        episode_id TEXT NOT NULL,
        status TEXT NOT NULL,
        reserved_cost INTEGER NOT NULL,
        canonical_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        PRIMARY KEY (experiment_id, branch_id, episode_id, operation_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_operations_scope
        ON operations (experiment_id, branch_id, episode_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS leases (
        experiment_id TEXT NOT NULL,
        branch_id TEXT NOT NULL,
        episode_id TEXT NOT NULL,
        owner TEXT NOT NULL,
        token TEXT NOT NULL,
        epoch INTEGER NOT NULL,
        acquired_at REAL NOT NULL,
        expires_at REAL NOT NULL,
        revoked INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (experiment_id, branch_id, episode_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS objects (
        digest TEXT PRIMARY KEY,
        rel_path TEXT NOT NULL,
        size_bytes INTEGER NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS outbox (
        outbox_id INTEGER PRIMARY KEY AUTOINCREMENT,
        event_id TEXT NOT NULL,
        experiment_id TEXT NOT NULL,
        branch_id TEXT NOT NULL,
        episode_id TEXT NOT NULL,
        topic TEXT NOT NULL,
        event_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        UNIQUE (event_id, topic),
        FOREIGN KEY (event_id) REFERENCES events (event_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS projection_watermarks (
        projector TEXT PRIMARY KEY,
        last_outbox_id INTEGER NOT NULL DEFAULT 0,
        last_event_id TEXT,
        applied_count INTEGER NOT NULL DEFAULT 0,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS projection_applied (
        projector TEXT NOT NULL,
        outbox_id INTEGER NOT NULL,
        event_id TEXT NOT NULL,
        applied_at TEXT NOT NULL,
        PRIMARY KEY (projector, outbox_id),
        UNIQUE (projector, event_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS projection_state (
        projector TEXT PRIMARY KEY,
        state_json TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
)


def _require_non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProtocolError(
            ProtocolErrorCode.INVALID_VALUE,
            f"{name} must be a non-empty string",
            details={"field": name},
        )
    return value


def _require_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProtocolError(
            ProtocolErrorCode.INVALID_VALUE,
            f"{name} must be an integer (booleans are not allowed)",
            details={"field": name},
        )
    if value < minimum:
        raise ProtocolError(
            ProtocolErrorCode.INVALID_VALUE,
            f"{name} must be >= {minimum}",
            details={"field": name, "value": value},
        )
    return value


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ProtocolError(
            ProtocolErrorCode.INVALID_VALUE,
            f"{name} must be a boolean",
            details={"field": name},
        )
    return value


def _require_ttl_seconds(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProtocolError(
            ProtocolErrorCode.INVALID_VALUE,
            "ttl_seconds must be a positive finite number",
            details={"field": "ttl_seconds"},
        )
    if not math.isfinite(value):
        raise ProtocolError(
            ProtocolErrorCode.NON_FINITE_NUMBER,
            "ttl_seconds must be finite",
            details={"field": "ttl_seconds"},
        )
    if value <= 0:
        raise ProtocolError(
            ProtocolErrorCode.INVALID_VALUE,
            "ttl_seconds must be a positive number",
            details={"field": "ttl_seconds"},
        )
    try:
        ttl = float(value)
    except OverflowError as exc:
        raise ProtocolError(
            ProtocolErrorCode.NON_FINITE_NUMBER,
            "ttl_seconds must be finite",
            details={"field": "ttl_seconds"},
        ) from exc
    if not math.isfinite(ttl):
        raise ProtocolError(
            ProtocolErrorCode.NON_FINITE_NUMBER,
            "ttl_seconds must be finite",
            details={"field": "ttl_seconds"},
        )
    return ttl


class Ledger:
    """Authoritative local event ledger.

    Directory layout:
      <root>/ledger.sqlite3       SQLite WAL database
      <root>/objects/<aa>/<62hex> Content-addressed object archive
    """

    def __init__(
        self,
        root: Path,
        *,
        busy_timeout_ms: int = 30_000,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "ledger.sqlite3"
        self.objects = ObjectStore(self.root / "objects")
        self._busy_timeout_ms = _require_int(busy_timeout_ms, "busy_timeout_ms", minimum=0)
        self._clock = time.time if clock is None else clock
        self._lock = threading.RLock()
        self._conn = self._open_connection()
        if not self._schema_already_initialized():
            self._init_schema()

    # ------------------------------------------------------------------
    # Connection / transaction lifecycle
    # ------------------------------------------------------------------

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=max(self._busy_timeout_ms / 1000.0, 0.1),
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute(f"PRAGMA busy_timeout = {self._busy_timeout_ms}")
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA synchronous = FULL")
        last_exc: Exception | None = None
        for attempt in range(20):
            try:
                row = conn.execute("PRAGMA journal_mode = WAL").fetchone()
                mode = str(row[0]).lower() if row is not None else ""
                if mode == "wal":
                    break
                raise sqlite3.OperationalError(f"journal_mode is {mode!r}, expected wal")
            except sqlite3.OperationalError as exc:
                last_exc = exc
                if "locked" not in str(exc).lower() or attempt == 19:
                    conn.close()
                    raise
                time.sleep(0.01 * (attempt + 1))
        if last_exc is not None:
            # Loop ended through break on success; keep linter happy.
            pass
        return conn

    def _schema_already_initialized(self) -> bool:
        try:
            row = self._conn.execute(
                "SELECT value FROM schema_meta WHERE key='schema_version'"
            ).fetchone()
            return row is not None and row["value"] == "1"
        except sqlite3.OperationalError:
            return False

    def _init_schema(self) -> None:
        last_exc: Exception | None = None
        for attempt in range(10):
            try:
                with self._write_tx() as conn:
                    for statement in SCHEMA_STATEMENTS:
                        conn.execute(statement)
                    conn.execute(
                        "INSERT OR IGNORE INTO schema_meta(key, value) VALUES ('schema_version', '1')"
                    )
                return
            except sqlite3.OperationalError as exc:
                last_exc = exc
                if "locked" not in str(exc).lower() or attempt == 9:
                    raise
                time.sleep(0.02 * (attempt + 1))
        if last_exc is not None:
            raise last_exc

    def pragma_state(self) -> dict[str, Any]:
        with self._lock:
            journal = self._conn.execute("PRAGMA journal_mode").fetchone()[0]
            synchronous = self._conn.execute("PRAGMA synchronous").fetchone()[0]
            foreign_keys = self._conn.execute("PRAGMA foreign_keys").fetchone()[0]
            busy_timeout = self._conn.execute("PRAGMA busy_timeout").fetchone()[0]
        return {
            "journal_mode": str(journal).lower(),
            "synchronous": int(synchronous),
            "foreign_keys": int(foreign_keys),
            "busy_timeout_ms": int(busy_timeout),
        }

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass

    def __enter__(self) -> Ledger:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                try:
                    self._conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            else:
                self._conn.execute("COMMIT")

    @contextmanager
    def _read_tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN DEFERRED")
            try:
                yield self._conn
            finally:
                try:
                    self._conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass

    @staticmethod
    def _fire(hook: FaultHook | None, point: str) -> None:
        if hook is not None:
            hook(point)

    def _fire_post_commit(self, hook: FaultHook | None) -> None:
        self._fire(hook, "after_commit_before_return")
        self._fire(hook, "after_commit_before_projection")

    def _now(self) -> dt.datetime:
        return dt.datetime.now(dt.timezone.utc)

    @staticmethod
    def _normalize_scope(scope: Any) -> tuple[str, str, str]:
        if isinstance(scope, (LeaseToken, Lease)):
            return (scope.experiment_id, scope.branch_id, scope.episode_id)
        if isinstance(scope, (tuple, list)) and len(scope) == 3:
            values = tuple(scope)
            if all(isinstance(v, str) and v.strip() for v in values):
                return values  # type: ignore[return-value]
        raise ProtocolError(
            ProtocolErrorCode.INVALID_VALUE,
            "Scope must be a LeaseToken/Lease or (experiment_id, branch_id, episode_id) tuple",
        )

    # ------------------------------------------------------------------
    # Low-level SQL helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _scope_params(scope: tuple[str, str, str]) -> tuple[str, str, str]:
        return (scope[0], scope[1], scope[2])

    def _get_version(self, conn: sqlite3.Connection, scope: tuple[str, str, str]) -> int:
        row = conn.execute(
            "SELECT version FROM scopes WHERE experiment_id=? AND branch_id=? AND episode_id=?",
            self._scope_params(scope),
        ).fetchone()
        return int(row["version"]) if row is not None else 0

    def _assert_version(
        self, conn: sqlite3.Connection, scope: tuple[str, str, str], expected_version: int
    ) -> int:
        actual = self._get_version(conn, scope)
        if actual != expected_version:
            raise ProtocolError(
                ProtocolErrorCode.VERSION_CONFLICT,
                f"Expected version {expected_version}, but current version is {actual}",
                details={"expected_version": expected_version, "actual_version": actual},
            )
        return actual

    def _read_budget(self, conn: sqlite3.Connection, scope: tuple[str, str, str]) -> BudgetState | None:
        row = conn.execute(
            "SELECT initial_budget, spent, reserved FROM budgets "
            "WHERE experiment_id=? AND branch_id=? AND episode_id=?",
            self._scope_params(scope),
        ).fetchone()
        if row is None:
            return None
        return BudgetState(
            initial=int(row["initial_budget"]),
            spent=int(row["spent"]),
            reserved=int(row["reserved"]),
        )

    def _require_budget(self, conn: sqlite3.Connection, scope: tuple[str, str, str]) -> BudgetState:
        budget = self._read_budget(conn, scope)
        if budget is None:
            raise ProtocolError(
                ProtocolErrorCode.BUDGET_NOT_INITIALIZED,
                "Budget has not been initialized for this scope",
                details={"scope": list(scope)},
            )
        return budget

    def _deduct_budget(self, conn: sqlite3.Connection, scope: tuple[str, str, str], amount: int) -> BudgetState:
        cur = conn.execute(
            "UPDATE budgets SET spent = spent + ? "
            "WHERE experiment_id=? AND branch_id=? AND episode_id=? "
            "AND initial_budget - spent - reserved >= ?",
            (amount, *self._scope_params(scope), amount),
        )
        if cur.rowcount != 1:
            budget = self._read_budget(conn, scope)
            if budget is None:
                raise ProtocolError(
                    ProtocolErrorCode.BUDGET_NOT_INITIALIZED,
                    "Budget has not been initialized for this scope",
                )
            raise ProtocolError(
                ProtocolErrorCode.BUDGET_EXCEEDED,
                f"Insufficient budget: requested {amount}, available {budget.available}",
                details={"requested": amount, "available": budget.available},
            )
        return self._require_budget(conn, scope)

    def _reserve_budget(self, conn: sqlite3.Connection, scope: tuple[str, str, str], amount: int) -> BudgetState:
        cur = conn.execute(
            "UPDATE budgets SET reserved = reserved + ? "
            "WHERE experiment_id=? AND branch_id=? AND episode_id=? "
            "AND initial_budget - spent - reserved >= ?",
            (amount, *self._scope_params(scope), amount),
        )
        if cur.rowcount != 1:
            budget = self._read_budget(conn, scope)
            if budget is None:
                raise ProtocolError(
                    ProtocolErrorCode.BUDGET_NOT_INITIALIZED,
                    "Budget has not been initialized for this scope",
                )
            raise ProtocolError(
                ProtocolErrorCode.BUDGET_EXCEEDED,
                f"Insufficient budget to reserve {amount}; available {budget.available}",
                details={"requested": amount, "available": budget.available},
            )
        return self._require_budget(conn, scope)

    def _settle_budget(self, conn: sqlite3.Connection, scope: tuple[str, str, str], amount: int) -> BudgetState:
        cur = conn.execute(
            "UPDATE budgets SET reserved = reserved - ?, spent = spent + ? "
            "WHERE experiment_id=? AND branch_id=? AND episode_id=? AND reserved >= ?",
            (amount, amount, *self._scope_params(scope), amount),
        )
        if cur.rowcount != 1:
            raise ProtocolError(
                ProtocolErrorCode.LEDGER_CORRUPT,
                "Cannot settle reservation: reserved budget is insufficient",
                details={"scope": list(scope), "amount": amount},
            )
        return self._require_budget(conn, scope)

    def _release_budget(self, conn: sqlite3.Connection, scope: tuple[str, str, str], amount: int) -> BudgetState:
        cur = conn.execute(
            "UPDATE budgets SET reserved = reserved - ? "
            "WHERE experiment_id=? AND branch_id=? AND episode_id=? AND reserved >= ?",
            (amount, *self._scope_params(scope), amount),
        )
        if cur.rowcount != 1:
            raise ProtocolError(
                ProtocolErrorCode.LEDGER_CORRUPT,
                "Cannot release reservation: reserved budget is insufficient",
                details={"scope": list(scope), "amount": amount},
            )
        return self._require_budget(conn, scope)

    def _require_lease(self, conn: sqlite3.Connection, token: LeaseToken, now: float) -> None:
        if not isinstance(token, LeaseToken):
            raise ProtocolError(
                ProtocolErrorCode.LEASE_NOT_HELD,
                "A valid LeaseToken is required for every write",
            )
        scope = token.scope
        row = conn.execute(
            "SELECT owner, token, epoch, expires_at, revoked FROM leases "
            "WHERE experiment_id=? AND branch_id=? AND episode_id=?",
            self._scope_params(scope),
        ).fetchone()
        if row is None:
            raise ProtocolError(
                ProtocolErrorCode.LEASE_NOT_HELD,
                "No active lease exists for this scope",
                details={"scope": list(scope)},
            )
        stored_epoch = int(row["epoch"])
        if token.epoch < stored_epoch:
            raise ProtocolError(
                ProtocolErrorCode.EPOCH_STALE,
                f"Stale epoch {token.epoch}; current lease epoch is {stored_epoch}",
                details={"provided_epoch": token.epoch, "current_epoch": stored_epoch},
            )
        if (
            int(row["revoked"]) != 0
            or token.epoch != stored_epoch
            or row["token"] != token.token
            or row["owner"] != token.owner
        ):
            raise ProtocolError(
                ProtocolErrorCode.LEASE_NOT_HELD,
                "Lease token is not the current active holder for this scope",
                details={"epoch": token.epoch},
            )
        if now >= float(row["expires_at"]):
            raise ProtocolError(
                ProtocolErrorCode.LEASE_EXPIRED,
                "Lease has expired",
                details={"expires_at": float(row["expires_at"]), "now": now},
            )

    def _lookup_idempotency(
        self,
        conn: sqlite3.Connection,
        scope: tuple[str, str, str],
        idempotency_key: str,
        request_fingerprint: str,
    ) -> CommitResult | None:
        row = conn.execute(
            "SELECT request_fingerprint, response_json FROM idempotency_keys "
            "WHERE experiment_id=? AND branch_id=? AND episode_id=? AND idempotency_key=?",
            (*self._scope_params(scope), idempotency_key),
        ).fetchone()
        if row is None:
            return None
        if row["request_fingerprint"] != request_fingerprint:
            raise ProtocolError(
                ProtocolErrorCode.IDEMPOTENCY_KEY_CONFLICT,
                f"Idempotency key {idempotency_key!r} reused with different parameters",
                details={
                    "idempotency_key": idempotency_key,
                    "expected_fingerprint": row["request_fingerprint"],
                    "actual_fingerprint": request_fingerprint,
                },
            )
        return self._parse_idempotent_response(json.loads(row["response_json"]))

    @staticmethod
    def _parse_idempotent_response(raw: dict[str, Any]) -> CommitResult:
        event = parse_core_model("Event", raw["event"])
        receipt = parse_core_model("Receipt", raw["receipt"])
        assert isinstance(event, Event)
        assert isinstance(receipt, Receipt)
        operation_raw = raw.get("operation")
        operation = OperationRecord.from_dict(operation_raw) if operation_raw is not None else None
        return CommitResult(event=event, receipt=receipt, operation=operation, replayed=True)

    def _store_idempotency(
        self,
        conn: sqlite3.Connection,
        scope: tuple[str, str, str],
        idempotency_key: str,
        request_fingerprint: str,
        response: dict[str, Any],
        *,
        receipt_id: str,
        operation_id: str | None,
        event_id: str,
        created_at: str,
    ) -> None:
        response_json = canonical_json_str(response)
        conn.execute(
            "INSERT INTO idempotency_keys("
            "experiment_id, branch_id, episode_id, idempotency_key, request_fingerprint, "
            "response_json, receipt_id, operation_id, event_id, created_at"
            ") VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                *self._scope_params(scope),
                idempotency_key,
                request_fingerprint,
                response_json,
                receipt_id,
                operation_id,
                event_id,
                created_at,
            ),
        )

    def _store_receipt(
        self,
        conn: sqlite3.Connection,
        scope: tuple[str, str, str],
        receipt: Receipt,
        request_fingerprint: str,
    ) -> None:
        canonical = receipt.to_canonical_json()
        conn.execute(
            "INSERT INTO receipts("
            "receipt_id, experiment_id, branch_id, episode_id, operation_id, "
            "idempotency_key, request_fingerprint, canonical_json, created_at"
            ") VALUES (?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(receipt_id) DO UPDATE SET "
            "operation_id=excluded.operation_id, canonical_json=excluded.canonical_json",
            (
                receipt.receipt_id,
                *self._scope_params(scope),
                receipt.operation_id,
                receipt.idempotency_key,
                request_fingerprint,
                canonical,
                receipt.to_canonical_dict()["created_at"],
            ),
        )

    def _load_receipt_row(self, conn: sqlite3.Connection, receipt_id: str) -> Receipt:
        row = conn.execute(
            "SELECT canonical_json FROM receipts WHERE receipt_id=?",
            (receipt_id,),
        ).fetchone()
        if row is None:
            raise ProtocolError(
                ProtocolErrorCode.LEDGER_CORRUPT,
                f"Receipt {receipt_id!r} referenced by operation is missing",
            )
        parsed = parse_core_model("Receipt", json.loads(row["canonical_json"]))
        assert isinstance(parsed, Receipt)
        return parsed

    def _store_operation(
        self, conn: sqlite3.Connection, scope: tuple[str, str, str], operation: OperationRecord
    ) -> None:
        op_dict = operation.to_dict()
        canonical = canonical_json_str(op_dict)
        conn.execute(
            "INSERT INTO operations("
            "operation_id, experiment_id, branch_id, episode_id, status, reserved_cost, "
            "canonical_json, created_at, updated_at"
            ") VALUES (?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(experiment_id, branch_id, episode_id, operation_id) DO UPDATE SET "
            "status=excluded.status, reserved_cost=excluded.reserved_cost, "
            "canonical_json=excluded.canonical_json, updated_at=excluded.updated_at",
            (
                operation.operation_id,
                *self._scope_params(scope),
                operation.status,
                operation.reserved_cost,
                canonical,
                operation.created_at,
                operation.updated_at,
            ),
        )

    def _load_operation(
        self,
        conn: sqlite3.Connection,
        operation_id: str,
        scope: tuple[str, str, str] | None = None,
    ) -> OperationRecord | None:
        if scope is not None:
            row = conn.execute(
                "SELECT canonical_json FROM operations "
                "WHERE experiment_id=? AND branch_id=? AND episode_id=? AND operation_id=?",
                (*self._scope_params(scope), operation_id),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT canonical_json FROM operations WHERE operation_id=? "
                "ORDER BY created_at, experiment_id, branch_id, episode_id LIMIT 1",
                (operation_id,),
            ).fetchone()
        if row is None:
            return None
        return OperationRecord.from_dict(json.loads(row["canonical_json"]))

    def _register_object(self, conn: sqlite3.Connection, ref: ObjectRef, created_at: str) -> None:
        conn.execute(
            "INSERT OR IGNORE INTO objects(digest, rel_path, size_bytes, created_at) "
            "VALUES (?,?,?,?)",
            (ref.digest, ref.rel_path, ref.size_bytes, created_at),
        )

    def _append_event(
        self,
        conn: sqlite3.Connection,
        scope: tuple[str, str, str],
        *,
        actor: str,
        epoch: int,
        idempotency_key: str,
        expected_version: int,
        kind: str,
        payload: dict[str, Any],
        payload_ref: str | None,
        event_id: str,
        created_at: dt.datetime,
    ) -> Event:
        self._assert_version(conn, scope, expected_version)
        seq = expected_version + 1
        payload_hash = canonical_hash(payload)
        if payload_ref is None:
            payload_ref = f"inline/{payload_hash.split(':', 1)[1]}"
        created_at_str = format_utc_rfc3339(created_at)
        raw_event: dict[str, Any] = {
            "schema_version": "1.0.0",
            "experiment_id": scope[0],
            "branch_id": scope[1],
            "episode_id": scope[2],
            "seq": seq,
            "event_id": event_id,
            "actor": actor,
            "epoch": epoch,
            "kind": kind,
            "idempotency_key": idempotency_key,
            "expected_version": expected_version,
            "payload_hash": payload_hash,
            "payload_ref": payload_ref,
            "created_at": created_at_str,
            "payload": payload,
        }
        parsed = parse_core_model("Event", raw_event)
        assert isinstance(parsed, Event)
        canonical = parsed.to_canonical_json()
        parsed = parse_core_model("Event", json.loads(canonical))
        assert isinstance(parsed, Event)
        conn.execute(
            "INSERT INTO events("
            "event_id, experiment_id, branch_id, episode_id, seq, idempotency_key, "
            "expected_version, epoch, kind, payload_json, created_at"
            ") VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                parsed.event_id,
                *self._scope_params(scope),
                parsed.seq,
                parsed.idempotency_key,
                parsed.expected_version,
                parsed.epoch,
                parsed.kind,
                parsed.to_canonical_json(),
                created_at_str,
            ),
        )
        conn.execute(
            "INSERT INTO outbox(event_id, experiment_id, branch_id, episode_id, topic, event_json, created_at) "
            "VALUES (?,?,?,?,?,?,?)",
            (
                parsed.event_id,
                *self._scope_params(scope),
                OUTBOX_TOPIC_EVENTS_V1,
                parsed.to_canonical_json(),
                created_at_str,
            ),
        )
        conn.execute(
            "INSERT INTO scopes(experiment_id, branch_id, episode_id, version) VALUES (?,?,?,?) "
            "ON CONFLICT(experiment_id, branch_id, episode_id) DO UPDATE SET version=excluded.version",
            (*self._scope_params(scope), parsed.seq),
        )
        return parsed

    @staticmethod
    def _response_dict(
        kind: str,
        event: Event,
        receipt: Receipt,
        operation: OperationRecord | None,
    ) -> dict[str, Any]:
        return {
            "kind": kind,
            "event": event.to_canonical_dict(),
            "receipt": receipt.to_canonical_dict(),
            "operation": operation.to_dict() if operation is not None else None,
        }

    # ------------------------------------------------------------------
    # Leases
    # ------------------------------------------------------------------

    def acquire_lease(
        self,
        experiment_id: str,
        branch_id: str,
        episode_id: str,
        owner: str,
        *,
        ttl_seconds: float = 30.0,
        force: bool = False,
    ) -> Lease:
        scope = (
            _require_non_empty_str(experiment_id, "experiment_id"),
            _require_non_empty_str(branch_id, "branch_id"),
            _require_non_empty_str(episode_id, "episode_id"),
        )
        _require_non_empty_str(owner, "owner")
        ttl = _require_ttl_seconds(ttl_seconds)
        now = float(self._clock())
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT owner, token, epoch, expires_at, revoked FROM leases "
                "WHERE experiment_id=? AND branch_id=? AND episode_id=?",
                self._scope_params(scope),
            ).fetchone()
            if row is not None:
                active = int(row["revoked"]) == 0 and float(row["expires_at"]) > now
                if active and not force:
                    raise ProtocolError(
                        ProtocolErrorCode.LEASE_HELD,
                        f"Lease is currently held by {row['owner']!r} until {row['expires_at']}",
                        details={"owner": row["owner"], "epoch": int(row["epoch"])},
                    )
                epoch = int(row["epoch"]) + 1
            else:
                epoch = 1
            token = secrets.token_hex(24)
            expires_at = now + ttl
            conn.execute(
                "INSERT INTO leases("
                "experiment_id, branch_id, episode_id, owner, token, epoch, "
                "acquired_at, expires_at, revoked"
                ") VALUES (?,?,?,?,?,?,?,?,0) "
                "ON CONFLICT(experiment_id, branch_id, episode_id) DO UPDATE SET "
                "owner=excluded.owner, token=excluded.token, epoch=excluded.epoch, "
                "acquired_at=excluded.acquired_at, expires_at=excluded.expires_at, revoked=0",
                (*self._scope_params(scope), owner, token, epoch, now, expires_at),
            )
            return Lease(
                experiment_id=scope[0],
                branch_id=scope[1],
                episode_id=scope[2],
                owner=owner,
                token=token,
                epoch=epoch,
                acquired_at=now,
                expires_at=expires_at,
            )

    def takeover_lease(
        self,
        experiment_id: str,
        branch_id: str,
        episode_id: str,
        owner: str,
        *,
        ttl_seconds: float = 30.0,
    ) -> Lease:
        return self.acquire_lease(
            experiment_id,
            branch_id,
            episode_id,
            owner,
            ttl_seconds=ttl_seconds,
            force=True,
        )

    def renew_lease(self, token: LeaseToken, *, ttl_seconds: float = 30.0) -> Lease:
        if not isinstance(token, LeaseToken):
            raise ProtocolError(ProtocolErrorCode.LEASE_NOT_HELD, "A LeaseToken is required to renew")
        ttl = _require_ttl_seconds(ttl_seconds)
        now = float(self._clock())
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT owner, token, epoch, acquired_at, expires_at, revoked FROM leases "
                "WHERE experiment_id=? AND branch_id=? AND episode_id=?",
                self._scope_params(token.scope),
            ).fetchone()
            if row is None or int(row["revoked"]) != 0:
                raise ProtocolError(ProtocolErrorCode.LEASE_NOT_HELD, "No active lease to renew")
            stored_epoch = int(row["epoch"])
            if token.epoch < stored_epoch:
                raise ProtocolError(
                    ProtocolErrorCode.EPOCH_STALE,
                    f"Stale epoch {token.epoch}; current lease epoch is {stored_epoch}",
                )
            if (
                token.epoch != stored_epoch
                or row["token"] != token.token
                or row["owner"] != token.owner
            ):
                raise ProtocolError(ProtocolErrorCode.LEASE_NOT_HELD, "Lease token does not match active lease")
            if now >= float(row["expires_at"]):
                raise ProtocolError(ProtocolErrorCode.LEASE_EXPIRED, "Lease has expired and cannot be renewed")
            expires_at = now + ttl
            conn.execute(
                "UPDATE leases SET expires_at=? "
                "WHERE experiment_id=? AND branch_id=? AND episode_id=?",
                (expires_at, *self._scope_params(token.scope)),
            )
            return Lease(
                experiment_id=token.experiment_id,
                branch_id=token.branch_id,
                episode_id=token.episode_id,
                owner=token.owner,
                token=token.token,
                epoch=token.epoch,
                acquired_at=float(row["acquired_at"]),
                expires_at=expires_at,
            )

    def release_lease(self, token: LeaseToken) -> None:
        if not isinstance(token, LeaseToken):
            raise ProtocolError(ProtocolErrorCode.LEASE_NOT_HELD, "A LeaseToken is required to release")
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT owner, token, epoch, revoked FROM leases "
                "WHERE experiment_id=? AND branch_id=? AND episode_id=?",
                self._scope_params(token.scope),
            ).fetchone()
            if row is None or int(row["revoked"]) != 0:
                raise ProtocolError(ProtocolErrorCode.LEASE_NOT_HELD, "No active lease to release")
            if token.epoch < int(row["epoch"]):
                raise ProtocolError(ProtocolErrorCode.EPOCH_STALE, "Stale epoch cannot release current lease")
            if (
                token.epoch != int(row["epoch"])
                or row["token"] != token.token
                or row["owner"] != token.owner
            ):
                raise ProtocolError(ProtocolErrorCode.LEASE_NOT_HELD, "Lease token does not match active lease")
            conn.execute(
                "UPDATE leases SET revoked=1 WHERE experiment_id=? AND branch_id=? AND episode_id=?",
                self._scope_params(token.scope),
            )

    # ------------------------------------------------------------------
    # Budget initialization (atomic transaction)
    # ------------------------------------------------------------------

    def initialize_budget(
        self,
        token: LeaseToken,
        *,
        amount: int | None = None,
        initial_budget: int | None = None,
        idempotency_key: str,
        expected_version: int = 0,
        fault_hook: FaultHook | None = None,
    ) -> CommitResult:
        if amount is None and initial_budget is None:
            raise ProtocolError(ProtocolErrorCode.INVALID_VALUE, "amount or initial_budget is required")
        if amount is not None and initial_budget is not None and amount != initial_budget:
            raise ProtocolError(ProtocolErrorCode.INVALID_VALUE, "amount and initial_budget disagree")
        budget_amount = _require_int(amount if amount is not None else initial_budget, "amount", minimum=0)
        _require_non_empty_str(idempotency_key, "idempotency_key")
        _require_int(expected_version, "expected_version", minimum=0)
        if not isinstance(token, LeaseToken):
            raise ProtocolError(ProtocolErrorCode.LEASE_NOT_HELD, "A valid LeaseToken is required")
        scope = token.scope
        fingerprint = canonical_hash(
            {
                "kind": "budget_initialized",
                "experiment_id": scope[0],
                "branch_id": scope[1],
                "episode_id": scope[2],
                "initial_budget": budget_amount,
            }
        )
        now = self._now()
        now_str = format_utc_rfc3339(now)

        result: CommitResult | None = None
        replayed = False
        with self._write_tx() as conn:
            self._require_lease(conn, token, float(self._clock()))
            replay = self._lookup_idempotency(conn, scope, idempotency_key, fingerprint)
            if replay is not None:
                result = replay
                replayed = True
            else:
                self._assert_version(conn, scope, expected_version)
                if self._read_budget(conn, scope) is not None:
                    raise ProtocolError(
                        ProtocolErrorCode.BUDGET_ALREADY_INITIALIZED,
                        "Budget is already initialized for this scope",
                    )
                budget = BudgetState(initial=budget_amount, spent=0, reserved=0)
                receipt_id = f"rcpt_{secrets.token_hex(12)}"
                event_id = f"evt_{secrets.token_hex(12)}"
                input_hash = canonical_hash({"initial_budget": budget_amount})
                raw_receipt = {
                    "schema_version": "1.0.0",
                    "receipt_id": receipt_id,
                    "operation_id": f"budget-init-{receipt_id}",
                    "idempotency_key": idempotency_key,
                    "tool_name": "ledger:budget_init",
                    "actor": token.owner,
                    "epoch": token.epoch,
                    "status": "applied",
                    "cost": 0,
                    "budget_remaining": budget.available,
                    "input_hash": input_hash,
                    "output_hash": None,
                    "output_ref": None,
                    "error_code": None,
                    "created_at": now_str,
                    "applied_at": now_str,
                }
                receipt = parse_core_model("Receipt", raw_receipt)
                assert isinstance(receipt, Receipt)
                conn.execute(
                    "INSERT INTO budgets(experiment_id, branch_id, episode_id, initial_budget, spent, reserved) "
                    "VALUES (?,?,?,?,?,?)",
                    (*self._scope_params(scope), budget.initial, budget.spent, budget.reserved),
                )
                payload = {
                    "ledger_action": "budget_initialized",
                    "receipt": receipt.to_canonical_dict(),
                    "operation": None,
                    "budget": budget.snapshot(),
                    "object_digest": None,
                    "request_payload": None,
                    "request_payload_hash": None,
                }
                event = self._append_event(
                    conn,
                    scope,
                    actor=token.owner,
                    epoch=token.epoch,
                    idempotency_key=idempotency_key,
                    expected_version=expected_version,
                    kind="receipt_recorded",
                    payload=payload,
                    payload_ref=None,
                    event_id=event_id,
                    created_at=now,
                )
                self._store_receipt(conn, scope, receipt, fingerprint)
                response = self._response_dict("budget_initialized", event, receipt, None)
                self._store_idempotency(
                    conn,
                    scope,
                    idempotency_key,
                    fingerprint,
                    response,
                    receipt_id=receipt.receipt_id,
                    operation_id=None,
                    event_id=event.event_id,
                    created_at=now_str,
                )
                result = CommitResult(event=event, receipt=receipt, operation=None, replayed=False)
        assert result is not None
        if not replayed:
            self._fire_post_commit(fault_hook)
        return result

    # ------------------------------------------------------------------
    # Single-shot atomic receipt / budget deduction
    # ------------------------------------------------------------------

    def record_receipt(
        self,
        token: LeaseToken,
        *,
        idempotency_key: str,
        tool_name: str,
        input_hash: str,
        cost: int,
        expected_version: int,
        operation_id: str | None = None,
        status: Literal["applied", "failed"] = "applied",
        payload: Any = None,
        payload_bytes: bytes | None = None,
        output_hash: str | None = None,
        output_ref: str | None = None,
        error_code: str | None = None,
        fault_hook: FaultHook | None = None,
    ) -> CommitResult:
        if not isinstance(token, LeaseToken):
            raise ProtocolError(ProtocolErrorCode.LEASE_NOT_HELD, "A valid LeaseToken is required")
        _require_non_empty_str(idempotency_key, "idempotency_key")
        _require_non_empty_str(tool_name, "tool_name")
        _require_non_empty_str(input_hash, "input_hash")
        validate_sha256_prefixed(input_hash, field_name="input_hash")
        cost = _require_int(cost, "cost", minimum=0)
        expected_version = _require_int(expected_version, "expected_version", minimum=0)
        if status not in ("applied", "failed"):
            raise ProtocolError(ProtocolErrorCode.INVALID_VALUE, f"Unsupported receipt status: {status!r}")
        if operation_id is not None:
            _require_non_empty_str(operation_id, "operation_id")
        if output_hash is not None:
            validate_sha256_prefixed(output_hash, field_name="output_hash")
        if payload_bytes is not None and not isinstance(payload_bytes, (bytes, bytearray)):
            raise ProtocolError(ProtocolErrorCode.INVALID_VALUE, "payload_bytes must be bytes")
        if isinstance(payload, (bytes, bytearray)):
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                "payload must be JSON-compatible; use payload_bytes for raw bytes",
            )
        payload_hash = canonical_hash(payload) if payload is not None else None
        payload_raw: bytes | None = None
        payload_ref_obj: ObjectRef | None = None
        if payload_bytes is not None:
            payload_raw = bytes(payload_bytes)
            payload_ref_obj = self.objects.ref_for_bytes(payload_raw)
        object_digest = payload_ref_obj.digest if payload_ref_obj is not None else None
        scope = token.scope
        fingerprint = canonical_hash(
            {
                "kind": "receipt",
                "experiment_id": scope[0],
                "branch_id": scope[1],
                "episode_id": scope[2],
                "operation_id": operation_id,
                "tool_name": tool_name,
                "actor": token.owner,
                "input_hash": input_hash,
                "cost": cost,
                "status": status,
                "request_payload_hash": payload_hash,
                "object_digest": object_digest,
                "output_hash": output_hash,
                "output_ref": output_ref,
                "error_code": error_code,
            }
        )
        now = self._now()
        now_str = format_utc_rfc3339(now)

        result: CommitResult | None = None
        replayed = False
        with self._write_tx() as conn:
            self._require_lease(conn, token, float(self._clock()))
            replay = self._lookup_idempotency(conn, scope, idempotency_key, fingerprint)
            if replay is not None:
                result = replay
                replayed = True
            else:
                self._assert_version(conn, scope, expected_version)
                budget = self._require_budget(conn, scope)
                if status == "applied":
                    if budget.available < cost:
                        raise ProtocolError(
                            ProtocolErrorCode.BUDGET_EXCEEDED,
                            f"Insufficient budget: requested {cost}, available {budget.available}",
                            details={"requested": cost, "available": budget.available},
                        )
                    prospective = BudgetState(
                        initial=budget.initial,
                        spent=budget.spent + cost,
                        reserved=budget.reserved,
                    )
                    receipt_cost = cost
                    applied_at = now_str
                else:
                    prospective = budget
                    receipt_cost = 0
                    applied_at = None
                if payload_ref_obj is not None:
                    self._register_object(conn, payload_ref_obj, now_str)
                receipt_id = f"rcpt_{secrets.token_hex(12)}"
                event_id = f"evt_{secrets.token_hex(12)}"
                op_id = operation_id if operation_id is not None else f"op_{secrets.token_hex(12)}"
                raw_receipt = {
                    "schema_version": "1.0.0",
                    "receipt_id": receipt_id,
                    "operation_id": op_id,
                    "idempotency_key": idempotency_key,
                    "tool_name": tool_name,
                    "actor": token.owner,
                    "epoch": token.epoch,
                    "status": status,
                    "cost": receipt_cost,
                    "budget_remaining": prospective.available,
                    "input_hash": input_hash,
                    "output_hash": output_hash,
                    "output_ref": output_ref,
                    "error_code": error_code,
                    "created_at": now_str,
                    "applied_at": applied_at,
                }
                receipt = parse_core_model("Receipt", raw_receipt)
                assert isinstance(receipt, Receipt)
                if status == "applied":
                    budget = self._deduct_budget(conn, scope, cost)
                else:
                    budget = self._require_budget(conn, scope)
                payload_obj = {
                    "ledger_action": "receipt_applied",
                    "receipt": receipt.to_canonical_dict(),
                    "operation": None,
                    "budget": budget.snapshot(),
                    "object_digest": object_digest,
                    "request_payload": payload,
                    "request_payload_hash": payload_hash,
                }
                event = self._append_event(
                    conn,
                    scope,
                    actor=token.owner,
                    epoch=token.epoch,
                    idempotency_key=idempotency_key,
                    expected_version=expected_version,
                    kind="receipt_recorded",
                    payload=payload_obj,
                    payload_ref=payload_ref_obj.rel_path if payload_ref_obj is not None else None,
                    event_id=event_id,
                    created_at=now,
                )
                self._store_receipt(conn, scope, receipt, fingerprint)
                response = self._response_dict("receipt", event, receipt, None)
                self._store_idempotency(
                    conn,
                    scope,
                    idempotency_key,
                    fingerprint,
                    response,
                    receipt_id=receipt.receipt_id,
                    operation_id=None,
                    event_id=event.event_id,
                    created_at=now_str,
                )
                if payload_ref_obj is not None:
                    assert payload_raw is not None
                    self.objects.put_bytes(payload_raw)
                    self._fire(fault_hook, "after_object_archive_before_commit")
                result = CommitResult(event=event, receipt=receipt, operation=None, replayed=False)
        assert result is not None
        if not replayed:
            self._fire_post_commit(fault_hook)
        return result

    # ------------------------------------------------------------------
    # External operation two-phase protocol (dispatched -> applied/failed)
    # ------------------------------------------------------------------

    def begin_operation(
        self,
        token: LeaseToken,
        *,
        operation_id: str,
        idempotency_key: str,
        tool_name: str,
        input_hash: str,
        cost: int,
        expected_version: int,
        payload: Any = None,
        payload_bytes: bytes | None = None,
        fault_hook: FaultHook | None = None,
    ) -> CommitResult:
        if not isinstance(token, LeaseToken):
            raise ProtocolError(ProtocolErrorCode.LEASE_NOT_HELD, "A valid LeaseToken is required")
        _require_non_empty_str(operation_id, "operation_id")
        _require_non_empty_str(idempotency_key, "idempotency_key")
        _require_non_empty_str(tool_name, "tool_name")
        _require_non_empty_str(input_hash, "input_hash")
        validate_sha256_prefixed(input_hash, field_name="input_hash")
        cost = _require_int(cost, "cost", minimum=0)
        expected_version = _require_int(expected_version, "expected_version", minimum=0)
        if payload_bytes is not None and not isinstance(payload_bytes, (bytes, bytearray)):
            raise ProtocolError(ProtocolErrorCode.INVALID_VALUE, "payload_bytes must be bytes")
        if isinstance(payload, (bytes, bytearray)):
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                "payload must be JSON-compatible; use payload_bytes for raw bytes",
            )
        payload_hash = canonical_hash(payload) if payload is not None else None
        payload_raw: bytes | None = None
        payload_ref_obj: ObjectRef | None = None
        if payload_bytes is not None:
            payload_raw = bytes(payload_bytes)
            payload_ref_obj = self.objects.ref_for_bytes(payload_raw)
        object_digest = payload_ref_obj.digest if payload_ref_obj is not None else None
        scope = token.scope
        fingerprint = canonical_hash(
            {
                "kind": "operation_dispatched",
                "experiment_id": scope[0],
                "branch_id": scope[1],
                "episode_id": scope[2],
                "operation_id": operation_id,
                "tool_name": tool_name,
                "actor": token.owner,
                "input_hash": input_hash,
                "cost": cost,
                "request_payload_hash": payload_hash,
                "object_digest": object_digest,
            }
        )
        now = self._now()
        now_str = format_utc_rfc3339(now)

        result: CommitResult | None = None
        replayed = False
        with self._write_tx() as conn:
            self._require_lease(conn, token, float(self._clock()))
            replay = self._lookup_idempotency(conn, scope, idempotency_key, fingerprint)
            if replay is not None:
                result = replay
                replayed = True
            else:
                self._assert_version(conn, scope, expected_version)
                existing_op = self._load_operation(conn, operation_id, scope)
                if existing_op is not None:
                    raise ProtocolError(
                        ProtocolErrorCode.OPERATION_EXISTS,
                        f"Operation {operation_id!r} already exists with status {existing_op.status!r}",
                        details={"operation_id": operation_id, "status": existing_op.status},
                    )
                budget = self._require_budget(conn, scope)
                if budget.available < cost:
                    raise ProtocolError(
                        ProtocolErrorCode.BUDGET_EXCEEDED,
                        f"Insufficient budget to reserve {cost}; available {budget.available}",
                        details={"requested": cost, "available": budget.available},
                    )
                prospective = BudgetState(
                    initial=budget.initial,
                    spent=budget.spent,
                    reserved=budget.reserved + cost,
                )
                if payload_ref_obj is not None:
                    self._register_object(conn, payload_ref_obj, now_str)
                receipt_id = f"rcpt_{secrets.token_hex(12)}"
                event_id = f"evt_{secrets.token_hex(12)}"
                raw_receipt = {
                    "schema_version": "1.0.0",
                    "receipt_id": receipt_id,
                    "operation_id": operation_id,
                    "idempotency_key": idempotency_key,
                    "tool_name": tool_name,
                    "actor": token.owner,
                    "epoch": token.epoch,
                    "status": "received",
                    "cost": cost,
                    "budget_remaining": prospective.available,
                    "input_hash": input_hash,
                    "output_hash": None,
                    "output_ref": None,
                    "error_code": None,
                    "created_at": now_str,
                    "applied_at": None,
                }
                receipt = parse_core_model("Receipt", raw_receipt)
                assert isinstance(receipt, Receipt)
                operation = OperationRecord(
                    operation_id=operation_id,
                    experiment_id=scope[0],
                    branch_id=scope[1],
                    episode_id=scope[2],
                    actor=token.owner,
                    epoch=token.epoch,
                    tool_name=tool_name,
                    idempotency_key=idempotency_key,
                    input_hash=input_hash,
                    cost=cost,
                    reserved_cost=cost,
                    status="dispatched",
                    receipt_id=receipt_id,
                    output_hash=None,
                    output_ref=None,
                    error_code=None,
                    request_payload_hash=payload_hash,
                    object_digest=object_digest,
                    verification=None,
                    created_at=now_str,
                    updated_at=now_str,
                )
                budget = self._reserve_budget(conn, scope, cost)
                self._store_operation(conn, scope, operation)
                payload_obj = {
                    "ledger_action": "operation_dispatched",
                    "receipt": receipt.to_canonical_dict(),
                    "operation": operation.to_dict(),
                    "budget": budget.snapshot(),
                    "object_digest": object_digest,
                    "request_payload": payload,
                    "request_payload_hash": payload_hash,
                    "verification": None,
                }
                event = self._append_event(
                    conn,
                    scope,
                    actor=token.owner,
                    epoch=token.epoch,
                    idempotency_key=idempotency_key,
                    expected_version=expected_version,
                    kind="receipt_recorded",
                    payload=payload_obj,
                    payload_ref=payload_ref_obj.rel_path if payload_ref_obj is not None else None,
                    event_id=event_id,
                    created_at=now,
                )
                self._store_receipt(conn, scope, receipt, fingerprint)
                response = self._response_dict("operation_dispatched", event, receipt, operation)
                self._store_idempotency(
                    conn,
                    scope,
                    idempotency_key,
                    fingerprint,
                    response,
                    receipt_id=receipt.receipt_id,
                    operation_id=operation_id,
                    event_id=event.event_id,
                    created_at=now_str,
                )
                if payload_ref_obj is not None:
                    assert payload_raw is not None
                    self.objects.put_bytes(payload_raw)
                    self._fire(fault_hook, "after_object_archive_before_commit")
                result = CommitResult(event=event, receipt=receipt, operation=operation, replayed=False)
        assert result is not None
        if not replayed:
            self._fire_post_commit(fault_hook)
        return result

    def resolve_operation(
        self,
        token: LeaseToken,
        *,
        operation_id: str,
        status: Literal["applied", "failed"],
        idempotency_key: str,
        expected_version: int,
        output_hash: str | None = None,
        output_ref: str | None = None,
        error_code: str | None = None,
        fault_hook: FaultHook | None = None,
    ) -> CommitResult:
        if not isinstance(token, LeaseToken):
            raise ProtocolError(ProtocolErrorCode.LEASE_NOT_HELD, "A valid LeaseToken is required")
        _require_non_empty_str(operation_id, "operation_id")
        _require_non_empty_str(idempotency_key, "idempotency_key")
        if status not in ("applied", "failed"):
            raise ProtocolError(ProtocolErrorCode.INVALID_VALUE, f"Unsupported resolution status: {status!r}")
        expected_version = _require_int(expected_version, "expected_version", minimum=0)
        if output_hash is not None:
            validate_sha256_prefixed(output_hash, field_name="output_hash")
        if output_ref is not None:
            _require_non_empty_str(output_ref, "output_ref")
        scope = token.scope
        fingerprint = canonical_hash(
            {
                "kind": "operation_resolved",
                "experiment_id": scope[0],
                "branch_id": scope[1],
                "episode_id": scope[2],
                "operation_id": operation_id,
                "status": status,
                "actor": token.owner,
                "output_hash": output_hash,
                "output_ref": output_ref,
                "error_code": error_code,
            }
        )
        now = self._now()
        now_str = format_utc_rfc3339(now)

        result: CommitResult | None = None
        replayed = False
        with self._write_tx() as conn:
            self._require_lease(conn, token, float(self._clock()))
            replay = self._lookup_idempotency(conn, scope, idempotency_key, fingerprint)
            if replay is not None:
                result = replay
                replayed = True
            else:
                self._assert_version(conn, scope, expected_version)
                operation = self._load_operation(conn, operation_id, scope)
                if operation is None:
                    other = self._load_operation(conn, operation_id)
                    if other is not None:
                        raise ProtocolError(
                            ProtocolErrorCode.INVALID_TRANSITION,
                            "Operation belongs to a different scope",
                        )
                    raise ProtocolError(
                        ProtocolErrorCode.OPERATION_NOT_FOUND,
                        f"Operation {operation_id!r} does not exist",
                        details={"operation_id": operation_id},
                    )
                if operation.status == "outcome_unknown":
                    raise ProtocolError(
                        ProtocolErrorCode.VERIFICATION_REQUIRED,
                        "Operation outcome is unknown; verify with executor before release/retry",
                        details={"operation_id": operation_id},
                    )
                if operation.status != "dispatched":
                    raise ProtocolError(
                        ProtocolErrorCode.INVALID_TRANSITION,
                        f"Operation {operation_id!r} is already {operation.status!r}",
                        details={"operation_id": operation_id, "status": operation.status},
                    )
                if operation.reserved_cost != operation.cost:
                    raise ProtocolError(
                        ProtocolErrorCode.LEDGER_CORRUPT,
                        "Dispatched operation reserved_cost does not match cost",
                    )
                current_receipt = self._load_receipt_row(conn, operation.receipt_id)
                if status == "applied":
                    budget = self._settle_budget(conn, scope, operation.cost)
                    receipt_cost = operation.cost
                    applied_at: str | None = now_str
                    receipt_error = error_code
                    op_error = error_code
                else:
                    budget = self._release_budget(conn, scope, operation.cost)
                    receipt_cost = 0
                    applied_at = None
                    receipt_error = error_code if error_code is not None else "operation_failed"
                    op_error = receipt_error
                receipt_raw = current_receipt.to_canonical_dict()
                receipt_raw.update(
                    {
                        "epoch": token.epoch,
                        "status": status,
                        "cost": receipt_cost,
                        "budget_remaining": budget.available,
                        "output_hash": output_hash,
                        "output_ref": output_ref,
                        "error_code": receipt_error,
                        "applied_at": applied_at,
                    }
                )
                receipt = parse_core_model("Receipt", receipt_raw)
                assert isinstance(receipt, Receipt)
                operation = OperationRecord(
                    operation_id=operation.operation_id,
                    experiment_id=operation.experiment_id,
                    branch_id=operation.branch_id,
                    episode_id=operation.episode_id,
                    actor=token.owner,
                    epoch=token.epoch,
                    tool_name=operation.tool_name,
                    idempotency_key=operation.idempotency_key,
                    input_hash=operation.input_hash,
                    cost=operation.cost,
                    reserved_cost=0,
                    status=status,
                    receipt_id=operation.receipt_id,
                    output_hash=output_hash,
                    output_ref=output_ref,
                    error_code=op_error,
                    request_payload_hash=operation.request_payload_hash,
                    object_digest=operation.object_digest,
                    verification=operation.verification,
                    created_at=operation.created_at,
                    updated_at=now_str,
                )
                self._store_operation(conn, scope, operation)
                self._store_receipt(conn, scope, receipt, fingerprint)
                payload_obj = {
                    "ledger_action": "operation_resolved",
                    "receipt": receipt.to_canonical_dict(),
                    "operation": operation.to_dict(),
                    "budget": budget.snapshot(),
                    "object_digest": None,
                    "request_payload": None,
                    "request_payload_hash": None,
                    "verification": None,
                }
                event_id = f"evt_{secrets.token_hex(12)}"
                event = self._append_event(
                    conn,
                    scope,
                    actor=token.owner,
                    epoch=token.epoch,
                    idempotency_key=idempotency_key,
                    expected_version=expected_version,
                    kind="receipt_recorded",
                    payload=payload_obj,
                    payload_ref=None,
                    event_id=event_id,
                    created_at=now,
                )
                response = self._response_dict("operation_resolved", event, receipt, operation)
                self._store_idempotency(
                    conn,
                    scope,
                    idempotency_key,
                    fingerprint,
                    response,
                    receipt_id=receipt.receipt_id,
                    operation_id=operation_id,
                    event_id=event.event_id,
                    created_at=now_str,
                )
                result = CommitResult(event=event, receipt=receipt, operation=operation, replayed=False)
        assert result is not None
        if not replayed:
            self._fire_post_commit(fault_hook)
        return result

    def verify_operation(
        self,
        token: LeaseToken,
        *,
        operation_id: str,
        executed: bool,
        idempotency_key: str,
        expected_version: int,
        executor_evidence: Any = None,
        output_hash: str | None = None,
        output_ref: str | None = None,
        error_code: str | None = None,
        fault_hook: FaultHook | None = None,
    ) -> CommitResult:
        if not isinstance(token, LeaseToken):
            raise ProtocolError(ProtocolErrorCode.LEASE_NOT_HELD, "A valid LeaseToken is required")
        _require_non_empty_str(operation_id, "operation_id")
        _require_non_empty_str(idempotency_key, "idempotency_key")
        executed = _require_bool(executed, "executed")
        expected_version = _require_int(expected_version, "expected_version", minimum=0)
        if output_hash is not None:
            validate_sha256_prefixed(output_hash, field_name="output_hash")
        if output_ref is not None:
            _require_non_empty_str(output_ref, "output_ref")
        evidence_hash = canonical_hash(executor_evidence) if executor_evidence is not None else None
        scope = token.scope
        fingerprint = canonical_hash(
            {
                "kind": "operation_verified",
                "experiment_id": scope[0],
                "branch_id": scope[1],
                "episode_id": scope[2],
                "operation_id": operation_id,
                "executed": executed,
                "actor": token.owner,
                "executor_evidence_hash": evidence_hash,
                "output_hash": output_hash,
                "output_ref": output_ref,
                "error_code": error_code,
            }
        )
        now = self._now()
        now_str = format_utc_rfc3339(now)

        result: CommitResult | None = None
        replayed = False
        with self._write_tx() as conn:
            self._require_lease(conn, token, float(self._clock()))
            replay = self._lookup_idempotency(conn, scope, idempotency_key, fingerprint)
            if replay is not None:
                result = replay
                replayed = True
            else:
                self._assert_version(conn, scope, expected_version)
                operation = self._load_operation(conn, operation_id, scope)
                if operation is None:
                    other = self._load_operation(conn, operation_id)
                    if other is not None:
                        raise ProtocolError(
                            ProtocolErrorCode.INVALID_TRANSITION,
                            "Operation belongs to a different scope",
                        )
                    raise ProtocolError(
                        ProtocolErrorCode.OPERATION_NOT_FOUND,
                        f"Operation {operation_id!r} does not exist",
                        details={"operation_id": operation_id},
                    )
                if operation.status not in ("outcome_unknown", "dispatched"):
                    raise ProtocolError(
                        ProtocolErrorCode.INVALID_TRANSITION,
                        f"Operation {operation_id!r} is already {operation.status!r} and cannot be verified",
                        details={"operation_id": operation_id, "status": operation.status},
                    )
                if operation.reserved_cost != operation.cost:
                    raise ProtocolError(
                        ProtocolErrorCode.LEDGER_CORRUPT,
                        "Unresolved operation reserved_cost does not match cost",
                    )
                current_receipt = self._load_receipt_row(conn, operation.receipt_id)
                verification = {
                    "method": "executor_query",
                    "executed": executed,
                    "evidence": executor_evidence,
                    "verified_at": now_str,
                    "verified_by": token.owner,
                }
                ensure_finite_json(verification, path="$.verification")
                if executed:
                    budget = self._settle_budget(conn, scope, operation.cost)
                    receipt_cost = operation.cost
                    applied_at: str | None = now_str
                    receipt_error = error_code
                    op_error = error_code
                    new_status = "applied"
                else:
                    budget = self._release_budget(conn, scope, operation.cost)
                    receipt_cost = 0
                    applied_at = None
                    receipt_error = error_code if error_code is not None else "verified_not_executed"
                    op_error = receipt_error
                    new_status = "failed"
                receipt_raw = current_receipt.to_canonical_dict()
                receipt_raw.update(
                    {
                        "epoch": token.epoch,
                        "status": new_status,
                        "cost": receipt_cost,
                        "budget_remaining": budget.available,
                        "output_hash": output_hash,
                        "output_ref": output_ref,
                        "error_code": receipt_error,
                        "applied_at": applied_at,
                    }
                )
                receipt = parse_core_model("Receipt", receipt_raw)
                assert isinstance(receipt, Receipt)
                operation = OperationRecord(
                    operation_id=operation.operation_id,
                    experiment_id=operation.experiment_id,
                    branch_id=operation.branch_id,
                    episode_id=operation.episode_id,
                    actor=token.owner,
                    epoch=token.epoch,
                    tool_name=operation.tool_name,
                    idempotency_key=operation.idempotency_key,
                    input_hash=operation.input_hash,
                    cost=operation.cost,
                    reserved_cost=0,
                    status=new_status,
                    receipt_id=operation.receipt_id,
                    output_hash=output_hash,
                    output_ref=output_ref,
                    error_code=op_error,
                    request_payload_hash=operation.request_payload_hash,
                    object_digest=operation.object_digest,
                    verification=verification,
                    created_at=operation.created_at,
                    updated_at=now_str,
                )
                self._store_operation(conn, scope, operation)
                self._store_receipt(conn, scope, receipt, fingerprint)
                payload_obj = {
                    "ledger_action": "operation_verified",
                    "receipt": receipt.to_canonical_dict(),
                    "operation": operation.to_dict(),
                    "budget": budget.snapshot(),
                    "object_digest": None,
                    "request_payload": None,
                    "request_payload_hash": None,
                    "verification": verification,
                }
                event_id = f"evt_{secrets.token_hex(12)}"
                event = self._append_event(
                    conn,
                    scope,
                    actor=token.owner,
                    epoch=token.epoch,
                    idempotency_key=idempotency_key,
                    expected_version=expected_version,
                    kind="receipt_recorded",
                    payload=payload_obj,
                    payload_ref=None,
                    event_id=event_id,
                    created_at=now,
                )
                response = self._response_dict("operation_verified", event, receipt, operation)
                self._store_idempotency(
                    conn,
                    scope,
                    idempotency_key,
                    fingerprint,
                    response,
                    receipt_id=receipt.receipt_id,
                    operation_id=operation_id,
                    event_id=event.event_id,
                    created_at=now_str,
                )
                result = CommitResult(event=event, receipt=receipt, operation=operation, replayed=False)
        assert result is not None
        if not replayed:
            self._fire_post_commit(fault_hook)
        return result

    def run_operation(
        self,
        token: LeaseToken,
        *,
        operation_id: str,
        idempotency_key: str,
        tool_name: str,
        input_hash: str,
        cost: int,
        expected_version: int,
        execute: Callable[[], ExternalOutcome],
        result_idempotency_key: str | None = None,
        payload: Any = None,
        payload_bytes: bytes | None = None,
        fault_hook: FaultHook | None = None,
    ) -> OperationRun:
        begin = self.begin_operation(
            token,
            operation_id=operation_id,
            idempotency_key=idempotency_key,
            tool_name=tool_name,
            input_hash=input_hash,
            cost=cost,
            expected_version=expected_version,
            payload=payload,
            payload_bytes=payload_bytes,
            fault_hook=fault_hook,
        )
        if begin.replayed:
            raise ProtocolError(
                ProtocolErrorCode.INVALID_TRANSITION,
                "Operation intent was already recorded; resolve or verify existing operation instead of re-executing",
                details={"operation_id": operation_id},
            )
        self._fire(fault_hook, "after_intent_commit_before_dispatch")
        outcome = execute()
        if not isinstance(outcome, ExternalOutcome):
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                "execute() must return ExternalOutcome",
            )
        if outcome.status not in ("applied", "failed"):
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                f"Unsupported external outcome status: {outcome.status!r}",
            )
        self._fire(fault_hook, "after_external_dispatch_before_response")
        result_key = result_idempotency_key or f"{idempotency_key}:result"
        result = self.resolve_operation(
            token,
            operation_id=operation_id,
            status=outcome.status,
            idempotency_key=result_key,
            expected_version=begin.event.seq,
            output_hash=outcome.output_hash,
            output_ref=outcome.output_ref,
            error_code=outcome.error_code,
            fault_hook=fault_hook,
        )
        return OperationRun(begin=begin, outcome=outcome, result=result)

    # ------------------------------------------------------------------
    # Explicit budget reserve/settle/release wrappers
    # ------------------------------------------------------------------

    def reserve_budget(
        self,
        token: LeaseToken,
        *,
        reservation_id: str,
        amount: int,
        idempotency_key: str,
        expected_version: int,
        tool_name: str = "ledger:budget_reserve",
        input_hash: str | None = None,
        payload: Any = None,
        fault_hook: FaultHook | None = None,
    ) -> CommitResult:
        amount = _require_int(amount, "amount", minimum=0)
        resolved_input_hash = (
            input_hash
            if input_hash is not None
            else canonical_hash({"reservation_id": reservation_id, "amount": amount})
        )
        return self.begin_operation(
            token,
            operation_id=reservation_id,
            idempotency_key=idempotency_key,
            tool_name=tool_name,
            input_hash=resolved_input_hash,
            cost=amount,
            expected_version=expected_version,
            payload=payload,
            fault_hook=fault_hook,
        )

    def settle_budget(
        self,
        token: LeaseToken,
        *,
        reservation_id: str,
        idempotency_key: str,
        expected_version: int,
        fault_hook: FaultHook | None = None,
    ) -> CommitResult:
        return self.resolve_operation(
            token,
            operation_id=reservation_id,
            status="applied",
            idempotency_key=idempotency_key,
            expected_version=expected_version,
            fault_hook=fault_hook,
        )

    def release_budget(
        self,
        token: LeaseToken,
        *,
        reservation_id: str,
        idempotency_key: str,
        expected_version: int,
        error_code: str | None = None,
        fault_hook: FaultHook | None = None,
    ) -> CommitResult:
        return self.resolve_operation(
            token,
            operation_id=reservation_id,
            status="failed",
            idempotency_key=idempotency_key,
            expected_version=expected_version,
            error_code=error_code if error_code is not None else "released",
            fault_hook=fault_hook,
        )

    # ------------------------------------------------------------------
    # P3.1 control-plane additive helpers (no active-writer lease required)
    # ------------------------------------------------------------------

    def _append_control_event_in_tx(
        self,
        conn: sqlite3.Connection,
        scope: tuple[str, str, str],
        *,
        actor: str,
        epoch: int,
        kind: str,
        idempotency_key: str,
        payload: dict[str, Any],
        expected_version: int | None = None,
        object_payloads: tuple[bytes, ...] = (),
        now: dt.datetime | None = None,
    ) -> ControlEventCommit:
        _require_non_empty_str(actor, "actor")
        _require_non_empty_str(kind, "kind")
        _require_non_empty_str(idempotency_key, "idempotency_key")
        _require_int(epoch, "epoch", minimum=0)
        if not isinstance(payload, dict):
            raise ProtocolError(ProtocolErrorCode.INVALID_VALUE, "Control event payload must be an object")
        if expected_version is None:
            expected_version = self._get_version(conn, scope)
        else:
            _require_int(expected_version, "expected_version", minimum=0)
        now_dt = self._now() if now is None else now
        now_str = format_utc_rfc3339(now_dt)

        refs: list[ObjectRef] = []
        ref_material: list[tuple[ObjectRef, bytes]] = []
        for raw in object_payloads:
            if not isinstance(raw, (bytes, bytearray)):
                raise ProtocolError(ProtocolErrorCode.INVALID_VALUE, "object_payloads must be bytes")
            data = bytes(raw)
            ref = self.objects.ref_for_bytes(data)
            refs.append(ref)
            ref_material.append((ref, data))

        payload_copy = json.loads(canonical_json_str(payload))
        payload_copy["ledger_action"] = "control_event"
        if refs:
            existing = payload_copy.get("object_digests")
            digests = list(existing) if isinstance(existing, list) else []
            for ref in refs:
                if ref.digest not in digests:
                    digests.append(ref.digest)
            payload_copy["object_digests"] = sorted(digests)

        event_id = f"evt_{secrets.token_hex(12)}"
        event = self._append_event(
            conn,
            scope,
            actor=actor,
            epoch=epoch,
            idempotency_key=idempotency_key,
            expected_version=expected_version,
            kind=kind,
            payload=payload_copy,
            payload_ref=None,
            event_id=event_id,
            created_at=now_dt,
        )
        for ref, data in ref_material:
            self._register_object(conn, ref, now_str)
            self.objects.put_bytes(data)
        return ControlEventCommit(event=event, object_refs=tuple(refs))

    def append_control_event(
        self,
        scope: Any,
        *,
        actor: str,
        epoch: int,
        kind: str,
        idempotency_key: str,
        payload: dict[str, Any],
        expected_version: int | None = None,
        object_payloads: tuple[bytes, ...] = (),
        fault_hook: FaultHook | None = None,
    ) -> ControlEventCommit:
        normalized = self._normalize_scope(scope)
        with self._write_tx() as conn:
            commit = self._append_control_event_in_tx(
                conn,
                normalized,
                actor=actor,
                epoch=epoch,
                kind=kind,
                idempotency_key=idempotency_key,
                payload=payload,
                expected_version=expected_version,
                object_payloads=object_payloads,
            )
        self._fire_post_commit(fault_hook)
        return commit

    def _mark_dispatched_outcome_unknown_in_tx(
        self,
        conn: sqlite3.Connection,
        scope: tuple[str, str, str],
        *,
        actor: str,
        epoch: int,
        reason: str,
        now: dt.datetime | None = None,
    ) -> list[OperationRecord]:
        """Mark all currently-dispatched operations in scope as outcome_unknown without releasing reservations."""
        now_dt = self._now() if now is None else now
        now_str = format_utc_rfc3339(now_dt)
        rows = conn.execute(
            "SELECT canonical_json FROM operations "
            "WHERE experiment_id=? AND branch_id=? AND episode_id=? AND status='dispatched' "
            "ORDER BY operation_id",
            self._scope_params(scope),
        ).fetchall()
        updated: list[OperationRecord] = []
        for row in rows:
            operation = OperationRecord.from_dict(json.loads(row["canonical_json"]))
            budget = self._require_budget(conn, scope)
            current_receipt = self._load_receipt_row(conn, operation.receipt_id)
            receipt_raw = current_receipt.to_canonical_dict()
            receipt_raw.update(
                {
                    "status": "outcome_unknown",
                    "cost": operation.cost,
                    "budget_remaining": budget.available,
                    "applied_at": None,
                }
            )
            receipt = parse_core_model("Receipt", receipt_raw)
            assert isinstance(receipt, Receipt)
            verification = {"reason": reason, "reconciled_at": now_str, "reconciled_by": actor}
            updated_op = OperationRecord(
                operation_id=operation.operation_id,
                experiment_id=operation.experiment_id,
                branch_id=operation.branch_id,
                episode_id=operation.episode_id,
                actor=operation.actor,
                epoch=operation.epoch,
                tool_name=operation.tool_name,
                idempotency_key=operation.idempotency_key,
                input_hash=operation.input_hash,
                cost=operation.cost,
                reserved_cost=operation.reserved_cost,
                status="outcome_unknown",
                receipt_id=operation.receipt_id,
                output_hash=operation.output_hash,
                output_ref=operation.output_ref,
                error_code=operation.error_code,
                request_payload_hash=operation.request_payload_hash,
                object_digest=operation.object_digest,
                verification=verification,
                created_at=operation.created_at,
                updated_at=now_str,
            )
            current_version = self._get_version(conn, scope)
            payload_obj = {
                "ledger_action": "operation_marked_outcome_unknown",
                "receipt": receipt.to_canonical_dict(),
                "operation": updated_op.to_dict(),
                "budget": budget.snapshot(),
                "object_digest": None,
                "request_payload": None,
                "request_payload_hash": None,
                "verification": verification,
            }
            event_id = f"evt_{secrets.token_hex(12)}"
            self._append_event(
                conn,
                scope,
                actor=actor,
                epoch=epoch,
                idempotency_key=f"control:{reason}:outcome_unknown:{operation.operation_id}",
                expected_version=current_version,
                kind="receipt_recorded",
                payload=payload_obj,
                payload_ref=None,
                event_id=event_id,
                created_at=now_dt,
            )
            self._store_operation(conn, scope, updated_op)
            self._store_receipt(conn, scope, receipt, canonical_hash({"reconcile": operation.operation_id, "reason": reason}))
            updated.append(updated_op)
        return updated

    def fork_import_operation(
        self,
        token: LeaseToken,
        *,
        source_operation: OperationRecord,
        status: Literal["dispatched", "outcome_unknown"],
        idempotency_key: str,
        expected_version: int,
        fork_note: str = "",
    ) -> CommitResult:
        """Clone an unresolved operation into a new branch scope, reserving its cost there."""
        if not isinstance(token, LeaseToken):
            raise ProtocolError(ProtocolErrorCode.LEASE_NOT_HELD, "A valid LeaseToken is required")
        if status not in ("dispatched", "outcome_unknown"):
            raise ProtocolError(ProtocolErrorCode.INVALID_VALUE, f"Unsupported fork operation status: {status!r}")
        _require_non_empty_str(idempotency_key, "idempotency_key")
        expected_version = _require_int(expected_version, "expected_version", minimum=0)
        cost = _require_int(source_operation.cost, "cost", minimum=0)
        scope = token.scope
        fingerprint = canonical_hash(
            {
                "kind": "fork_operation",
                "experiment_id": scope[0],
                "branch_id": scope[1],
                "episode_id": scope[2],
                "operation_id": source_operation.operation_id,
                "status": status,
                "cost": cost,
                "actor": token.owner,
            }
        )
        now = self._now()
        now_str = format_utc_rfc3339(now)
        result: CommitResult | None = None
        replayed = False
        with self._write_tx() as conn:
            self._require_lease(conn, token, float(self._clock()))
            replay = self._lookup_idempotency(conn, scope, idempotency_key, fingerprint)
            if replay is not None:
                result = replay
                replayed = True
            else:
                self._assert_version(conn, scope, expected_version)
                if self._load_operation(conn, source_operation.operation_id, scope) is not None:
                    raise ProtocolError(
                        ProtocolErrorCode.OPERATION_EXISTS,
                        f"Operation {source_operation.operation_id!r} already exists in target scope",
                    )
                budget = self._require_budget(conn, scope)
                if budget.available < cost:
                    raise ProtocolError(
                        ProtocolErrorCode.BUDGET_EXCEEDED,
                        f"Insufficient budget to inherit reserved cost {cost}",
                    )
                receipt_id = f"rcpt_{secrets.token_hex(12)}"
                event_id = f"evt_{secrets.token_hex(12)}"
                receipt_status = "received" if status == "dispatched" else "outcome_unknown"
                raw_receipt = {
                    "schema_version": "1.0.0",
                    "receipt_id": receipt_id,
                    "operation_id": source_operation.operation_id,
                    "idempotency_key": idempotency_key,
                    "tool_name": source_operation.tool_name,
                    "actor": token.owner,
                    "epoch": token.epoch,
                    "status": receipt_status,
                    "cost": cost,
                    "budget_remaining": budget.available - cost,
                    "input_hash": source_operation.input_hash,
                    "output_hash": source_operation.output_hash,
                    "output_ref": source_operation.output_ref,
                    "error_code": source_operation.error_code,
                    "created_at": now_str,
                    "applied_at": None,
                }
                receipt = parse_core_model("Receipt", raw_receipt)
                assert isinstance(receipt, Receipt)
                verification = {"forked": True, "fork_note": fork_note, "forked_at": now_str}
                operation = OperationRecord(
                    operation_id=source_operation.operation_id,
                    experiment_id=scope[0],
                    branch_id=scope[1],
                    episode_id=scope[2],
                    actor=token.owner,
                    epoch=token.epoch,
                    tool_name=source_operation.tool_name,
                    idempotency_key=idempotency_key,
                    input_hash=source_operation.input_hash,
                    cost=cost,
                    reserved_cost=cost,
                    status=status,
                    receipt_id=receipt_id,
                    output_hash=source_operation.output_hash,
                    output_ref=source_operation.output_ref,
                    error_code=source_operation.error_code,
                    request_payload_hash=source_operation.request_payload_hash,
                    object_digest=source_operation.object_digest,
                    verification=verification,
                    created_at=now_str,
                    updated_at=now_str,
                )
                budget = self._reserve_budget(conn, scope, cost)
                self._store_operation(conn, scope, operation)
                self._store_receipt(conn, scope, receipt, fingerprint)
                ledger_action = "operation_dispatched" if status == "dispatched" else "operation_marked_outcome_unknown"
                payload_obj = {
                    "ledger_action": ledger_action,
                    "receipt": receipt.to_canonical_dict(),
                    "operation": operation.to_dict(),
                    "budget": budget.snapshot(),
                    "object_digest": operation.object_digest,
                    "request_payload": None,
                    "request_payload_hash": None,
                    "verification": verification,
                }
                event = self._append_event(
                    conn,
                    scope,
                    actor=token.owner,
                    epoch=token.epoch,
                    idempotency_key=idempotency_key,
                    expected_version=expected_version,
                    kind="receipt_recorded",
                    payload=payload_obj,
                    payload_ref=None,
                    event_id=event_id,
                    created_at=now,
                )
                response = self._response_dict("fork_operation", event, receipt, operation)
                self._store_idempotency(
                    conn,
                    scope,
                    idempotency_key,
                    fingerprint,
                    response,
                    receipt_id=receipt.receipt_id,
                    operation_id=operation.operation_id,
                    event_id=event.event_id,
                    created_at=now_str,
                )
                result = CommitResult(event=event, receipt=receipt, operation=operation, replayed=False)
        assert result is not None
        return result

    # ------------------------------------------------------------------
    # Read queries
    # ------------------------------------------------------------------

    def get_scope_version(self, scope: Any) -> int:
        normalized = self._normalize_scope(scope)
        with self._read_tx() as conn:
            return self._get_version(conn, normalized)

    def current_version(self, scope: Any) -> int:
        return self.get_scope_version(scope)

    def get_budget(self, scope: Any) -> BudgetState | None:
        normalized = self._normalize_scope(scope)
        with self._read_tx() as conn:
            return self._read_budget(conn, normalized)

    def get_operation(self, operation_id: str) -> OperationRecord | None:
        _require_non_empty_str(operation_id, "operation_id")
        with self._read_tx() as conn:
            return self._load_operation(conn, operation_id)

    def get_operation_in_scope(self, scope: Any, operation_id: str) -> OperationRecord | None:
        normalized = self._normalize_scope(scope)
        _require_non_empty_str(operation_id, "operation_id")
        with self._read_tx() as conn:
            return self._load_operation(conn, operation_id, normalized)

    def get_receipt(self, scope: Any, idempotency_key: str) -> Receipt | None:
        normalized = self._normalize_scope(scope)
        _require_non_empty_str(idempotency_key, "idempotency_key")
        with self._read_tx() as conn:
            row = conn.execute(
                "SELECT receipt_id FROM idempotency_keys "
                "WHERE experiment_id=? AND branch_id=? AND episode_id=? AND idempotency_key=?",
                (*self._scope_params(normalized), idempotency_key),
            ).fetchone()
            if row is None:
                return None
            row2 = conn.execute(
                "SELECT canonical_json FROM receipts WHERE receipt_id=?",
                (row["receipt_id"],),
            ).fetchone()
            if row2 is None:
                return None
            parsed = parse_core_model("Receipt", json.loads(row2["canonical_json"]))
            assert isinstance(parsed, Receipt)
            return parsed

    def get_receipt_by_id(self, receipt_id: str) -> Receipt | None:
        _require_non_empty_str(receipt_id, "receipt_id")
        with self._read_tx() as conn:
            row = conn.execute(
                "SELECT canonical_json FROM receipts WHERE receipt_id=?",
                (receipt_id,),
            ).fetchone()
            if row is None:
                return None
            parsed = parse_core_model("Receipt", json.loads(row["canonical_json"]))
            assert isinstance(parsed, Receipt)
            return parsed

    def get_events(self, scope: Any = None) -> list[Event]:
        with self._read_tx() as conn:
            if scope is None:
                rows = conn.execute(
                    "SELECT payload_json FROM events "
                    "ORDER BY experiment_id, branch_id, episode_id, seq"
                ).fetchall()
            else:
                normalized = self._normalize_scope(scope)
                rows = conn.execute(
                    "SELECT payload_json FROM events "
                    "WHERE experiment_id=? AND branch_id=? AND episode_id=? ORDER BY seq",
                    self._scope_params(normalized),
                ).fetchall()
        events: list[Event] = []
        for row in rows:
            parsed = parse_core_model("Event", json.loads(row["payload_json"]))
            assert isinstance(parsed, Event)
            events.append(parsed)
        return events

    def list_receipts(self, scope: Any) -> list[Receipt]:
        normalized = self._normalize_scope(scope)
        with self._read_tx() as conn:
            rows = conn.execute(
                "SELECT canonical_json FROM receipts "
                "WHERE experiment_id=? AND branch_id=? AND episode_id=? ORDER BY receipt_id",
                self._scope_params(normalized),
            ).fetchall()
        result: list[Receipt] = []
        for row in rows:
            parsed = parse_core_model("Receipt", json.loads(row["canonical_json"]))
            assert isinstance(parsed, Receipt)
            result.append(parsed)
        return result

    def list_operations(self, scope: Any) -> list[OperationRecord]:
        normalized = self._normalize_scope(scope)
        with self._read_tx() as conn:
            rows = conn.execute(
                "SELECT canonical_json FROM operations "
                "WHERE experiment_id=? AND branch_id=? AND episode_id=? ORDER BY operation_id",
                self._scope_params(normalized),
            ).fetchall()
        return [OperationRecord.from_dict(json.loads(row["canonical_json"])) for row in rows]

    # ------------------------------------------------------------------
    # State view (online vs event-table rebuild)
    # ------------------------------------------------------------------

    def online_state_view(self) -> StateViewResult:
        with self._read_tx() as conn:
            view = new_state_view()
            scope_rows = conn.execute(
                "SELECT experiment_id, branch_id, episode_id, version FROM scopes"
            ).fetchall()
            for scope_row in scope_rows:
                scope = (
                    scope_row["experiment_id"],
                    scope_row["branch_id"],
                    scope_row["episode_id"],
                )
                key = scope_key(*scope)
                event_rows = conn.execute(
                    "SELECT event_id FROM events "
                    "WHERE experiment_id=? AND branch_id=? AND episode_id=? ORDER BY seq",
                    self._scope_params(scope),
                ).fetchall()
                budget = self._read_budget(conn, scope)
                receipt_rows = conn.execute(
                    "SELECT receipt_id, canonical_json FROM receipts "
                    "WHERE experiment_id=? AND branch_id=? AND episode_id=?",
                    self._scope_params(scope),
                ).fetchall()
                op_rows = conn.execute(
                    "SELECT operation_id, canonical_json FROM operations "
                    "WHERE experiment_id=? AND branch_id=? AND episode_id=?",
                    self._scope_params(scope),
                ).fetchall()
                view["scopes"][key] = {
                    "version": int(scope_row["version"]),
                    "events": [row["event_id"] for row in event_rows],
                    "budget": budget.to_dict() if budget is not None else None,
                    "receipts": {
                        row["receipt_id"]: json.loads(row["canonical_json"])
                        for row in receipt_rows
                    },
                    "operations": {
                        row["operation_id"]: json.loads(row["canonical_json"])
                        for row in op_rows
                    },
                }
            object_rows = conn.execute("SELECT digest FROM objects ORDER BY digest").fetchall()
            view["objects"] = [row["digest"] for row in object_rows]
        return canonical_view(view)

    def rebuild_state_view(self) -> StateViewResult:
        events = self.get_events()
        return build_view_from_events(events)

    def assert_view_consistent(self) -> StateViewResult:
        online = self.online_state_view()
        rebuilt = self.rebuild_state_view()
        if online.canonical_json != rebuilt.canonical_json or online.digest != rebuilt.digest:
            raise ProtocolError(
                ProtocolErrorCode.LEDGER_CORRUPT,
                "Online state view diverges from event-table rebuild",
                details={
                    "online_digest": online.digest,
                    "rebuilt_digest": rebuilt.digest,
                },
            )
        return rebuilt

    # ------------------------------------------------------------------
    # Crash recovery and orphan object detection
    # ------------------------------------------------------------------

    def recover(self) -> RecoveryReport:
        marked: list[str] = []
        now = self._now()
        now_str = format_utc_rfc3339(now)
        with self._write_tx() as conn:
            rows = conn.execute(
                "SELECT canonical_json FROM operations WHERE status='dispatched' ORDER BY operation_id"
            ).fetchall()
            for row in rows:
                operation = OperationRecord.from_dict(json.loads(row["canonical_json"]))
                scope = (operation.experiment_id, operation.branch_id, operation.episode_id)
                budget = self._require_budget(conn, scope)
                current_receipt = self._load_receipt_row(conn, operation.receipt_id)
                receipt_raw = current_receipt.to_canonical_dict()
                receipt_raw.update(
                    {
                        "status": "outcome_unknown",
                        "cost": operation.cost,
                        "budget_remaining": budget.available,
                        "applied_at": None,
                    }
                )
                receipt = parse_core_model("Receipt", receipt_raw)
                assert isinstance(receipt, Receipt)
                updated_op = OperationRecord(
                    operation_id=operation.operation_id,
                    experiment_id=operation.experiment_id,
                    branch_id=operation.branch_id,
                    episode_id=operation.episode_id,
                    actor=operation.actor,
                    epoch=operation.epoch,
                    tool_name=operation.tool_name,
                    idempotency_key=operation.idempotency_key,
                    input_hash=operation.input_hash,
                    cost=operation.cost,
                    reserved_cost=operation.reserved_cost,
                    status="outcome_unknown",
                    receipt_id=operation.receipt_id,
                    output_hash=operation.output_hash,
                    output_ref=operation.output_ref,
                    error_code=operation.error_code,
                    request_payload_hash=operation.request_payload_hash,
                    object_digest=operation.object_digest,
                    verification={"reason": "crash_recovery", "recovered_at": now_str},
                    created_at=operation.created_at,
                    updated_at=now_str,
                )
                current_version = self._get_version(conn, scope)
                payload_obj = {
                    "ledger_action": "operation_marked_outcome_unknown",
                    "receipt": receipt.to_canonical_dict(),
                    "operation": updated_op.to_dict(),
                    "budget": budget.snapshot(),
                    "object_digest": None,
                    "request_payload": None,
                    "request_payload_hash": None,
                    "verification": updated_op.verification,
                }
                event_id = f"evt_{secrets.token_hex(12)}"
                self._append_event(
                    conn,
                    scope,
                    actor="system:recovery",
                    epoch=max(operation.epoch, 0),
                    idempotency_key=f"recovery:outcome_unknown:{operation.operation_id}",
                    expected_version=current_version,
                    kind="receipt_recorded",
                    payload=payload_obj,
                    payload_ref=None,
                    event_id=event_id,
                    created_at=now,
                )
                self._store_operation(conn, scope, updated_op)
                self._store_receipt(conn, scope, receipt, canonical_hash({"recovery": operation.operation_id}))
                marked.append(operation.operation_id)

        with self._read_tx() as conn:
            committed_rows = conn.execute("SELECT digest FROM objects ORDER BY digest").fetchall()
        committed = [row["digest"] for row in committed_rows]
        committed_set = set(committed)
        scan = self.objects.scan()
        orphan_objects = sorted(digest for digest in scan.objects if digest not in committed_set)
        missing_objects = sorted(digest for digest in committed if digest not in scan.objects)
        corrupted_objects = sorted(
            digest
            for digest in committed
            if digest in scan.objects and not scan.objects[digest].valid
        )
        return RecoveryReport(
            operations_marked_unknown=tuple(marked),
            orphan_objects=tuple(orphan_objects),
            missing_objects=tuple(missing_objects),
            corrupted_objects=tuple(corrupted_objects),
            temp_files=scan.temp_files,
        )

    # ------------------------------------------------------------------
    # Transactional outbox consumption / projection checkpoints
    # ------------------------------------------------------------------

    def fetch_outbox(self, after_cursor: int = 0, limit: int | None = None) -> list[OutboxEntry]:
        after_cursor = _require_int(after_cursor, "after_cursor", minimum=0)
        if limit is not None:
            limit = _require_int(limit, "limit", minimum=0)
        with self._read_tx() as conn:
            if limit is None:
                rows = conn.execute(
                    "SELECT outbox_id, event_id, topic, event_json, created_at FROM outbox "
                    "WHERE outbox_id > ? ORDER BY outbox_id",
                    (after_cursor,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT outbox_id, event_id, topic, event_json, created_at FROM outbox "
                    "WHERE outbox_id > ? ORDER BY outbox_id LIMIT ?",
                    (after_cursor, limit),
                ).fetchall()
        entries: list[OutboxEntry] = []
        for row in rows:
            event = parse_core_model("Event", json.loads(row["event_json"]))
            assert isinstance(event, Event)
            entries.append(
                OutboxEntry(
                    outbox_id=int(row["outbox_id"]),
                    event_id=row["event_id"],
                    topic=row["topic"],
                    created_at=row["created_at"],
                    event=event,
                    event_json=row["event_json"],
                )
            )
        return entries

    def get_projection_watermark(self, projector: str) -> int:
        _require_non_empty_str(projector, "projector")
        with self._read_tx() as conn:
            row = conn.execute(
                "SELECT last_outbox_id FROM projection_watermarks WHERE projector=?",
                (projector,),
            ).fetchone()
            return int(row["last_outbox_id"]) if row is not None else 0

    def get_projection_state(self, projector: str) -> dict[str, Any] | None:
        _require_non_empty_str(projector, "projector")
        with self._read_tx() as conn:
            row = conn.execute(
                "SELECT state_json FROM projection_state WHERE projector=?",
                (projector,),
            ).fetchone()
            return json.loads(row["state_json"]) if row is not None else None

    def consume_outbox(
        self,
        projector: str,
        *,
        reducer: Reducer | None = None,
        batch_size: int | None = None,
        fault_hook: FaultHook | None = None,
    ) -> ProjectionResult:
        _require_non_empty_str(projector, "projector")
        if batch_size is not None:
            batch_size = _require_int(batch_size, "batch_size", minimum=1)
        now_str = format_utc_rfc3339(self._now())
        watermark_after = 0
        consumed_count = 0
        state: dict[str, Any] = new_state_view() if reducer is None else {}
        with self._write_tx() as conn:
            wm_row = conn.execute(
                "SELECT last_outbox_id, last_event_id, applied_count FROM projection_watermarks "
                "WHERE projector=?",
                (projector,),
            ).fetchone()
            watermark = int(wm_row["last_outbox_id"]) if wm_row is not None else 0
            last_event_id = wm_row["last_event_id"] if wm_row is not None else None
            applied_count = int(wm_row["applied_count"]) if wm_row is not None else 0
            state_row = conn.execute(
                "SELECT state_json FROM projection_state WHERE projector=?",
                (projector,),
            ).fetchone()
            if state_row is not None:
                state = json.loads(state_row["state_json"])
            else:
                state = new_state_view() if reducer is None else {}
            if batch_size is None:
                rows = conn.execute(
                    "SELECT outbox_id, event_id, event_json FROM outbox "
                    "WHERE outbox_id > ? ORDER BY outbox_id",
                    (watermark,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT outbox_id, event_id, event_json FROM outbox "
                    "WHERE outbox_id > ? ORDER BY outbox_id LIMIT ?",
                    (watermark, batch_size),
                ).fetchall()
            for row in rows:
                event = parse_core_model("Event", json.loads(row["event_json"]))
                assert isinstance(event, Event)
                already = conn.execute(
                    "SELECT 1 FROM projection_applied WHERE projector=? AND event_id=?",
                    (projector, event.event_id),
                ).fetchone()
                if already is None:
                    if reducer is None:
                        apply_event_to_view(state, event)
                    else:
                        next_state = reducer(state, event)
                        if not isinstance(next_state, dict):
                            raise ProtocolError(
                                ProtocolErrorCode.INVALID_VALUE,
                                "Outbox reducer must return a JSON object",
                            )
                        state = next_state
                    conn.execute(
                        "INSERT INTO projection_applied(projector, outbox_id, event_id, applied_at) "
                        "VALUES (?,?,?,?)",
                        (projector, int(row["outbox_id"]), event.event_id, now_str),
                    )
                    applied_count += 1
                    consumed_count += 1
                watermark = int(row["outbox_id"])
                last_event_id = event.event_id
            if consumed_count > 0:
                state_json = canonical_json_str(state)
                conn.execute(
                    "INSERT INTO projection_state(projector, state_json, updated_at) VALUES (?,?,?) "
                    "ON CONFLICT(projector) DO UPDATE SET "
                    "state_json=excluded.state_json, updated_at=excluded.updated_at",
                    (projector, state_json, now_str),
                )
                conn.execute(
                    "INSERT INTO projection_watermarks("
                    "projector, last_outbox_id, last_event_id, applied_count, updated_at"
                    ") VALUES (?,?,?,?,?) "
                    "ON CONFLICT(projector) DO UPDATE SET "
                    "last_outbox_id=excluded.last_outbox_id, last_event_id=excluded.last_event_id, "
                    "applied_count=excluded.applied_count, updated_at=excluded.updated_at",
                    (projector, watermark, last_event_id, applied_count, now_str),
                )
            self._fire(fault_hook, "after_outbox_apply_before_commit")
            watermark_after = watermark
        state_json = canonical_json_str(state)
        state_digest = sha256_prefixed(state_json.encode("utf-8"))
        return ProjectionResult(
            projector=projector,
            consumed=consumed_count,
            watermark=watermark_after,
            state=state,
            state_canonical_json=state_json,
            state_digest=state_digest,
        )

    def acknowledge_outbox(
        self,
        projector: str,
        outbox_id: int,
        *,
        state: dict[str, Any] | None = None,
    ) -> ProjectionAck:
        _require_non_empty_str(projector, "projector")
        outbox_id = _require_int(outbox_id, "outbox_id", minimum=1)
        if state is not None and not isinstance(state, dict):
            raise ProtocolError(ProtocolErrorCode.INVALID_VALUE, "state must be a JSON object")
        state_json = canonical_json_str(state) if state is not None else None
        now_str = format_utc_rfc3339(self._now())
        with self._write_tx() as conn:
            entry_row = conn.execute(
                "SELECT outbox_id, event_id FROM outbox WHERE outbox_id=?",
                (outbox_id,),
            ).fetchone()
            if entry_row is None:
                raise ProtocolError(
                    ProtocolErrorCode.OUTBOX_CURSOR_INVALID,
                    f"Outbox entry {outbox_id} does not exist",
                )
            event_id = entry_row["event_id"]
            wm_row = conn.execute(
                "SELECT last_outbox_id, last_event_id, applied_count FROM projection_watermarks "
                "WHERE projector=?",
                (projector,),
            ).fetchone()
            watermark = int(wm_row["last_outbox_id"]) if wm_row is not None else 0
            last_event_id = wm_row["last_event_id"] if wm_row is not None else None
            applied_count = int(wm_row["applied_count"]) if wm_row is not None else 0
            already = conn.execute(
                "SELECT outbox_id FROM projection_applied WHERE projector=? AND event_id=?",
                (projector, event_id),
            ).fetchone()
            if already is not None:
                return ProjectionAck(
                    projector=projector,
                    outbox_id=outbox_id,
                    applied=False,
                    watermark=watermark,
                )
            next_row = conn.execute(
                "SELECT outbox_id FROM outbox WHERE outbox_id > ? ORDER BY outbox_id LIMIT 1",
                (watermark,),
            ).fetchone()
            if next_row is None or int(next_row["outbox_id"]) != outbox_id:
                raise ProtocolError(
                    ProtocolErrorCode.OUTBOX_CURSOR_INVALID,
                    f"Outbox cursor mismatch: expected next entry after {watermark}, got {outbox_id}",
                )
            conn.execute(
                "INSERT INTO projection_applied(projector, outbox_id, event_id, applied_at) "
                "VALUES (?,?,?,?)",
                (projector, outbox_id, event_id, now_str),
            )
            if state_json is not None:
                conn.execute(
                    "INSERT INTO projection_state(projector, state_json, updated_at) VALUES (?,?,?) "
                    "ON CONFLICT(projector) DO UPDATE SET "
                    "state_json=excluded.state_json, updated_at=excluded.updated_at",
                    (projector, state_json, now_str),
                )
            conn.execute(
                "INSERT INTO projection_watermarks("
                "projector, last_outbox_id, last_event_id, applied_count, updated_at"
                ") VALUES (?,?,?,?,?) "
                "ON CONFLICT(projector) DO UPDATE SET "
                "last_outbox_id=excluded.last_outbox_id, last_event_id=excluded.last_event_id, "
                "applied_count=excluded.applied_count, updated_at=excluded.updated_at",
                (projector, outbox_id, event_id, applied_count + 1, now_str),
            )
            return ProjectionAck(
                projector=projector,
                outbox_id=outbox_id,
                applied=True,
                watermark=outbox_id,
            )
