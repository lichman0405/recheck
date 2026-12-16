"""P3.1 takeover controller: pause/inspect/inject/review/takeover/resume/fork."""

from __future__ import annotations

from dataclasses import dataclass, field
import datetime as dt
import json
from pathlib import Path
import secrets
import time
from typing import Any, Literal

from recheck.control.harness import (
    DeterministicHarnessRegistry,
    SimulatedHarnessAdapter,
)
from recheck.control.models import (
    CONTROL_COMMANDS,
    ControlReceipt,
    CorruptionAudit,
    HarnessCapabilities,
    RunIdentity,
    WorkspaceDiff,
    WorkspaceSnapshot,
)
from recheck.control.store import ControlStore, scope_tuple
from recheck.control.workspace import (
    Workspace,
    assert_no_case_conflicts,
    compute_diff,
    ensure_under_root,
    resolve_object_ref,
    snapshot_from_files,
    validate_workspace_rel_path,
    verify_diff_ref,
    verify_snapshot_ref,
)
from recheck.core.ledger import Ledger
from recheck.core.lease import LeaseToken
from recheck.core.models import CommitResult, OperationRecord
from recheck.core.objects import ObjectRef
from recheck.protocol.canonical import (
    canonical_hash,
    canonical_json_str,
    format_utc_rfc3339,
    normalize_utc_datetime,
    sha256_prefixed,
)
from recheck.protocol.compat import parse_core_model
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode
from recheck.protocol.models import Handoff, PendingOperationRef
from recheck.protocol.schemas import validate_against_schema


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _canonical_bytes(model: Any) -> bytes:
    return model.to_canonical_json().encode("utf-8")


def _receipt_from_json(text: str | dict[str, Any]) -> ControlReceipt:
    raw = json.loads(text) if isinstance(text, str) else text
    return ControlReceipt.model_validate(raw)


def _make_receipt(
    *,
    command_id: str,
    idempotency_key: str,
    command: str,
    status: str,
    effective_seq: int | None,
    epoch_before: int,
    epoch_after: int,
    actor: str,
    target_actor: str | None,
    degraded_mode: bool = False,
    lost_uncommitted_note: str | None = None,
    lost_uncommitted: list[dict[str, Any]] | None = None,
    error_code: str | None = None,
    detail: dict[str, Any] | None = None,
    received_at: dt.datetime,
    applied_at: dt.datetime | None = None,
) -> ControlReceipt:
    return ControlReceipt(
        command_id=command_id,
        idempotency_key=idempotency_key,
        command=command,  # type: ignore[arg-type]
        status=status,  # type: ignore[arg-type]
        effective_seq=effective_seq,
        epoch_before=epoch_before,
        epoch_after=epoch_after,
        actor=actor,
        target_actor=target_actor,
        degraded_mode=bool(degraded_mode),
        lost_uncommitted_note=lost_uncommitted_note,
        lost_uncommitted=tuple(lost_uncommitted or []),
        error_code=error_code,
        detail=dict(detail or {}),
        received_at=received_at,
        applied_at=applied_at,
    )


def validate_handoff_model(raw: dict[str, Any]) -> Handoff:
    """Strictly validate a Handoff through P0.2 core model plus Draft 2020-12 JSON Schema."""
    parsed = parse_core_model("Handoff", raw)
    assert isinstance(parsed, Handoff)
    canonical = parsed.to_canonical_dict()
    errs = validate_against_schema("Handoff", canonical)
    if errs:
        raise ProtocolError(
            ProtocolErrorCode.HANDOFF_CORRUPT,
            f"Handoff failed frozen JSON Schema validation: {errs[0]}",
            details={"schema_errors": errs},
        )
    return parsed


@dataclass
class PreparedToolCall:
    operation_id: str
    tool_name: str
    cost: int
    input_hash: str
    payload: Any
    depends_on: tuple[str, ...] = ()
    actor: str = ""


@dataclass
class WorkspaceCommit:
    snapshot_ref: str
    snapshot_digest: str
    diff_ref: str
    diff_digest: str
    event_seq: int
    checkpoint_id: str


@dataclass
class RecoveryResult:
    corruption_detected: bool
    corruption_kind: str | None
    detected_reason: str | None
    rejected_ref: str | None
    fallback_checkpoint_id: str | None
    fallback_cursor: int | None
    applied_snapshot_ref: str
    applied_snapshot_digest: str
    new_epoch: int
    audit_event_id: str | None
    workspace_dir: str
    preserved_budget: dict[str, Any]
    preserved_retry_count: int
    preserved_pending_operations: list[dict[str, Any]]
    session: "ActorSession | None" = None
    handoff_id: str | None = None


class ActorSession:
    """Handle for an active main-executor session (persistent lease + isolated workspace)."""

    def __init__(
        self,
        controller: "ControlController",
        *,
        scope: tuple[str, str, str],
        actor: str,
        harness: str,
        token: LeaseToken,
        workspace: Workspace,
        workspace_rel: str,
        session_id: str,
        segment: int,
    ) -> None:
        self.controller = controller
        self.scope = scope
        self.actor = actor
        self.harness = harness
        self.token = token
        self.workspace = workspace
        self.workspace_rel = workspace_rel
        self.session_id = session_id
        self.segment = segment
        self._prepared: dict[str, PreparedToolCall] = {}

    # -- helpers -------------------------------------------------------

    def _now(self) -> dt.datetime:
        return self.controller.ledger._now()

    def _check_active_in_tx(self, conn: Any) -> dict[str, Any]:
        row = self.controller.store._get_scope_conn(conn, self.scope)
        if row is None:
            raise ProtocolError(ProtocolErrorCode.CONTROL_INVALID_STATE, "Scope is not initialized")
        decoded = self.controller.store._decode_scope(row)
        self.controller.ledger._require_lease(conn, self.token, float(self.controller.ledger._clock()))
        if decoded["paused"]:
            raise ProtocolError(
                ProtocolErrorCode.CONTROL_INVALID_STATE,
                "Scope is paused; writer actions are blocked",
                details={"scope": list(self.scope)},
            )
        if decoded["current_actor"] != self.actor:
            raise ProtocolError(
                ProtocolErrorCode.EPOCH_STALE,
                f"Actor {self.actor!r} is no longer the active writer",
                details={"actor": self.actor, "active_actor": decoded["current_actor"]},
            )
        return decoded

    def _require_active(self) -> dict[str, Any]:
        with self.controller.ledger._read_tx() as conn:
            return self._check_active_in_tx(conn)

    def refresh_token(self) -> LeaseToken:
        """Read the current active lease token for this actor from persistent storage."""
        with self.controller.ledger._read_tx() as conn:
            row = conn.execute(
                "SELECT owner, token, epoch, revoked, expires_at FROM leases "
                "WHERE experiment_id=? AND branch_id=? AND episode_id=?",
                self.scope,
            ).fetchone()
        if row is None or row["owner"] != self.actor or int(row["revoked"]) != 0:
            raise ProtocolError(ProtocolErrorCode.LEASE_NOT_HELD, "No active lease for this actor")
        self.token = LeaseToken(
            experiment_id=self.scope[0],
            branch_id=self.scope[1],
            episode_id=self.scope[2],
            owner=row["owner"],
            token=row["token"],
            epoch=int(row["epoch"]),
        )
        return self.token

    # -- workspace -----------------------------------------------------

    def write_file(self, path: str, content: bytes | str) -> None:
        self._require_active()
        self.workspace.write_bytes(path, content)

    def delete_file(self, path: str) -> None:
        self._require_active()
        self.workspace.delete_file(path)

    def read_file(self, path: str) -> bytes:
        return self.workspace.read_bytes(path)

    def list_files(self) -> list[str]:
        return self.workspace.list_files()

    # -- prepared (pre-dispatch) tool calls ----------------------------

    def prepare_tool_call(
        self,
        operation_id: str,
        tool_name: str,
        cost: int,
        *,
        input_hash: str | None = None,
        payload: Any = None,
        depends_on: tuple[str, ...] | list[str] = (),
    ) -> PreparedToolCall:
        resolved_hash = input_hash or canonical_hash(
            {
                "operation_id": operation_id,
                "tool_name": tool_name,
                "cost": cost,
                "payload": payload,
            }
        )
        prepared = PreparedToolCall(
            operation_id=operation_id,
            tool_name=tool_name,
            cost=int(cost),
            input_hash=resolved_hash,
            payload=payload,
            depends_on=tuple(depends_on),
            actor=self.actor,
        )
        self._prepared[operation_id] = prepared
        return prepared

    def cancel_prepared_calls(self) -> dict[str, PreparedToolCall]:
        prepared = dict(self._prepared)
        self._prepared.clear()
        return prepared

    def dispatch_prepared(self, prepared: PreparedToolCall) -> CommitResult:
        if prepared.operation_id not in self._prepared:
            raise ProtocolError(
                ProtocolErrorCode.CONTROL_INVALID_STATE,
                f"Prepared tool call {prepared.operation_id!r} is no longer pending",
            )
        result = self.dispatch_tool(
            prepared.operation_id,
            prepared.tool_name,
            prepared.cost,
            input_hash=prepared.input_hash,
            payload=prepared.payload,
            depends_on=prepared.depends_on,
        )
        self._prepared.pop(prepared.operation_id, None)
        return result

    # -- ledger write gateway ------------------------------------------

    def _check_dependencies(self, depends_on: tuple[str, ...] | list[str]) -> None:
        for dep in depends_on:
            op = self.controller.ledger.get_operation_in_scope(self.scope, dep)
            if op is None:
                raise ProtocolError(
                    ProtocolErrorCode.DEPENDENCY_BLOCKED,
                    f"Dependency operation {dep!r} does not exist",
                    details={"depends_on": dep},
                )
            if op.status in ("dispatched", "outcome_unknown"):
                raise ProtocolError(
                    ProtocolErrorCode.DEPENDENCY_BLOCKED,
                    f"Dependent action blocked until operation {dep!r} is verified (status={op.status})",
                    details={
                        "depends_on": dep,
                        "operation_status": op.status,
                        "operation_id": dep,
                    },
                )

    def dispatch_tool(
        self,
        operation_id: str,
        tool_name: str,
        cost: int,
        *,
        input_hash: str | None = None,
        payload: Any = None,
        depends_on: tuple[str, ...] | list[str] = (),
        idempotency_key: str | None = None,
    ) -> CommitResult:
        self._require_active()
        self._check_dependencies(depends_on)
        resolved_hash = input_hash or canonical_hash(
            {
                "operation_id": operation_id,
                "tool_name": tool_name,
                "cost": cost,
                "payload": payload,
            }
        )
        wrapped_payload = {
            "actor": self.actor,
            "harness": self.harness,
            "depends_on": list(depends_on),
            "request": payload,
        }
        key = idempotency_key or f"control-tool:{self.actor}:{operation_id}"
        expected_version = self.controller.ledger.get_scope_version(self.scope)
        return self.controller.ledger.begin_operation(
            self.token,
            operation_id=operation_id,
            idempotency_key=key,
            tool_name=tool_name,
            input_hash=resolved_hash,
            cost=cost,
            expected_version=expected_version,
            payload=wrapped_payload,
        )

    def resolve_operation(
        self,
        operation_id: str,
        status: Literal["applied", "failed"],
        *,
        output_hash: str | None = None,
        output_ref: str | None = None,
        error_code: str | None = None,
    ) -> CommitResult:
        expected_version = self.controller.ledger.get_scope_version(self.scope)
        return self.controller.ledger.resolve_operation(
            self.token,
            operation_id=operation_id,
            status=status,
            idempotency_key=f"control-resolve:{self.actor}:{operation_id}:{status}",
            expected_version=expected_version,
            output_hash=output_hash,
            output_ref=output_ref,
            error_code=error_code,
        )

    def verify_operation(
        self,
        operation_id: str,
        *,
        executed: bool,
        executor_evidence: Any = None,
        output_hash: str | None = None,
        output_ref: str | None = None,
        error_code: str | None = None,
    ) -> CommitResult:
        expected_version = self.controller.ledger.get_scope_version(self.scope)
        return self.controller.ledger.verify_operation(
            self.token,
            operation_id=operation_id,
            executed=executed,
            idempotency_key=f"control-verify:{self.actor}:{operation_id}:{int(bool(executed))}",
            expected_version=expected_version,
            executor_evidence=executor_evidence,
            output_hash=output_hash,
            output_ref=output_ref,
            error_code=error_code,
        )

    def record_receipt(
        self,
        *,
        idempotency_key: str,
        tool_name: str,
        input_hash: str,
        cost: int,
        status: Literal["applied", "failed"] = "applied",
        payload: Any = None,
        output_hash: str | None = None,
    ) -> CommitResult:
        expected_version = self.controller.ledger.get_scope_version(self.scope)
        return self.controller.ledger.record_receipt(
            self.token,
            idempotency_key=idempotency_key,
            tool_name=tool_name,
            input_hash=input_hash,
            cost=cost,
            expected_version=expected_version,
            status=status,
            payload=payload,
            output_hash=output_hash,
        )

    # -- workspace commit / merge --------------------------------------

    def commit_workspace(self, message: str = "") -> WorkspaceCommit:
        return self.controller._commit_workspace_for_session(self, message=message)

    def merge_workspace(self, message: str = "") -> WorkspaceCommit:
        return self.commit_workspace(message=message)

    # -- control state -------------------------------------------------

    def update_task_state(
        self,
        *,
        active_evidence_ids: list[str] | tuple[str, ...] | None = None,
        pending_recheck_ids: list[str] | tuple[str, ...] | None = None,
        sealed_decision_ids: list[str] | tuple[str, ...] | None = None,
    ) -> int:
        return self.controller._update_task_state(self, active_evidence_ids, pending_recheck_ids, sealed_decision_ids)

    def increment_retry_count(self, by: int = 1) -> int:
        if isinstance(by, bool) or not isinstance(by, int) or by < 0:
            raise ProtocolError(ProtocolErrorCode.INVALID_VALUE, "retry increment must be a non-negative integer")
        return self.controller._increment_retry_count(self, by)

    def record_retry(self) -> int:
        return self.increment_retry_count(1)

    def inspect(self) -> dict[str, Any]:
        return self.controller.inspect(self.scope)


class ReviewSession:
    """Read-only review session bound to a committed snapshot and event cursor."""

    def __init__(
        self,
        controller: "ControlController",
        *,
        scope: tuple[str, str, str],
        reviewer: str,
        session_id: str,
        event_cursor: int,
        snapshot_ref: str,
        snapshot_digest: str,
        epoch: int,
        receipt: ControlReceipt,
    ) -> None:
        self.controller = controller
        self.scope = scope
        self.reviewer = reviewer
        self.session_id = session_id
        self.event_cursor = event_cursor
        self.snapshot_ref = snapshot_ref
        self.snapshot_digest = snapshot_digest
        self.epoch = epoch
        self.receipt = receipt
        self.rejected_attempts: list[dict[str, Any]] = []

    def _reject(self, operation: str, **details: Any) -> None:
        record = {"operation": operation, **details}
        self.rejected_attempts.append(record)
        raise ProtocolError(
            ProtocolErrorCode.CONTROL_READ_ONLY,
            f"Review session is read-only; {operation} is forbidden",
            details={"operation": operation, "session_id": self.session_id, **details},
        )

    # allowed read-only views
    def read_events(self) -> list[Any]:
        return [ev for ev in self.controller.ledger.get_events(self.scope) if ev.seq <= self.event_cursor]

    def read_snapshot_manifest(self) -> WorkspaceSnapshot:
        snap, _ = verify_snapshot_ref(self.snapshot_ref, self.controller.ledger.objects)
        return snap

    def read_committed_file(self, path: str) -> bytes:
        """Read a file from the committed snapshot without modifying any state."""
        snap, contents = verify_snapshot_ref(self.snapshot_ref, self.controller.ledger.objects)
        for entry in snap.entries:
            if entry.path == path:
                data = contents[entry.sha256]
                if sha256_prefixed(data) != entry.sha256:
                    raise ProtocolError(ProtocolErrorCode.WORKSPACE_SNAPSHOT_CORRUPT, "Snapshot content mismatch")
                return data
        raise FileNotFoundError(path)

    def list_committed_files(self) -> list[str]:
        return [e.path for e in self.read_snapshot_manifest().entries]

    def inspect(self) -> dict[str, Any]:
        return self.controller.inspect(self.scope)

    # forbidden writes
    def submit_decision(self, *args: Any, **kwargs: Any) -> None:
        self._reject("submit_decision", args=list(args), kwargs=sorted(kwargs))

    def deduct_budget(self, *args: Any, **kwargs: Any) -> None:
        self._reject("deduct_budget", args=list(args), kwargs=sorted(kwargs))

    def record_receipt(self, *args: Any, **kwargs: Any) -> None:
        self._reject("record_receipt")

    def begin_operation(self, *args: Any, **kwargs: Any) -> None:
        self._reject("begin_operation")

    def reserve_budget(self, *args: Any, **kwargs: Any) -> None:
        self._reject("reserve_budget")

    def resolve_operation(self, *args: Any, **kwargs: Any) -> None:
        self._reject("resolve_operation")

    def dispatch_tool(self, *args: Any, **kwargs: Any) -> None:
        self._reject("dispatch_tool")

    def merge_workspace(self, *args: Any, **kwargs: Any) -> None:
        self._reject("merge_workspace")

    def commit_workspace(self, *args: Any, **kwargs: Any) -> None:
        self._reject("commit_workspace")

    def write_file(self, *args: Any, **kwargs: Any) -> None:
        self._reject("write_file")

    def delete_file(self, *args: Any, **kwargs: Any) -> None:
        self._reject("delete_file")

    def verify_operation(self, *args: Any, **kwargs: Any) -> None:
        self._reject("verify_operation")

    def update_task_state(self, *args: Any, **kwargs: Any) -> None:
        self._reject("update_task_state")

    def increment_retry_count(self, *args: Any, **kwargs: Any) -> None:
        self._reject("increment_retry_count")

    def prepare_tool_call(self, *args: Any, **kwargs: Any) -> None:
        self._reject("prepare_tool_call")


class ControlController:
    """Authoritative takeover controller persisted on the P1.1 WAL ledger + ObjectStore."""

    def __init__(
        self,
        root: Path | str,
        *,
        registry: DeterministicHarnessRegistry | None = None,
        workspace_root: Path | str | None = None,
        ledger: Ledger | None = None,
        lease_ttl_seconds: float = 3600.0,
    ) -> None:
        self.root = Path(root)
        self.ledger = ledger if ledger is not None else Ledger(self.root)
        self.store = ControlStore(self.ledger)
        self.registry = registry if registry is not None else DeterministicHarnessRegistry()
        self.adapter = SimulatedHarnessAdapter(self.registry)
        self.workspace_root = Path(workspace_root) if workspace_root is not None else self.root / "workspaces"
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        self.lease_ttl_seconds = float(lease_ttl_seconds)
        self._active_sessions: dict[tuple[str, str, str], ActorSession] = {}

    def close(self) -> None:
        self.ledger.close()

    def __enter__(self) -> "ControlController":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _scope(self, scope: Any) -> tuple[str, str, str]:
        return scope_tuple(scope)

    def _workspace_path(self, rel: str) -> Path:
        return self.workspace_root / rel

    def _new_workspace_rel(self) -> str:
        return f"ws_{secrets.token_hex(12)}"

    def _new_session_id(self, harness: str, actor: str, segment: int) -> str:
        return f"sess_{harness}_{secrets.token_hex(8)}_{segment}"

    def _decode_receipt_row(self, row: dict[str, Any]) -> ControlReceipt:
        return _receipt_from_json(row["receipt"])

    def _control_state_from_row(self, row: dict[str, Any]) -> dict[str, Any]:
        return {
            "active_evidence_ids": list(row["active_evidence_ids"]),
            "pending_recheck_ids": list(row["pending_recheck_ids"]),
            "sealed_decision_ids": list(row["sealed_decision_ids"]),
            "retry_count": int(row["retry_count"]),
        }

    def _get_scope_row(self, scope: tuple[str, str, str]) -> dict[str, Any]:
        row = self.store.get_scope(scope)
        if row is None:
            raise ProtocolError(
                ProtocolErrorCode.CONTROL_INVALID_STATE,
                f"Control scope {scope!r} is not initialized",
                details={"scope": list(scope)},
            )
        return row

    def _lease_row_conn(self, conn: Any, scope: tuple[str, str, str]) -> dict[str, Any] | None:
        row = conn.execute(
            "SELECT owner, token, epoch, acquired_at, expires_at, revoked FROM leases "
            "WHERE experiment_id=? AND branch_id=? AND episode_id=?",
            scope,
        ).fetchone()
        return dict(row) if row is not None else None

    def _revoke_lease_in_tx(self, conn: Any, scope: tuple[str, str, str], now: float) -> int:
        row = self._lease_row_conn(conn, scope)
        if row is None:
            epoch = 1
            conn.execute(
                "INSERT INTO leases(experiment_id, branch_id, episode_id, owner, token, epoch, "
                "acquired_at, expires_at, revoked) VALUES (?,?,?,?,?,?,?,?,1)",
                (*scope, "control:paused", secrets.token_hex(24), epoch, now, now),
            )
            return epoch
        new_epoch = int(row["epoch"]) + 1
        conn.execute(
            "UPDATE leases SET epoch=?, revoked=1, acquired_at=?, expires_at=? "
            "WHERE experiment_id=? AND branch_id=? AND episode_id=?",
            (new_epoch, now, now, *scope),
        )
        return new_epoch

    def _grant_lease_in_tx(
        self,
        conn: Any,
        scope: tuple[str, str, str],
        owner: str,
        now: float,
        ttl: float,
    ) -> LeaseToken:
        row = self._lease_row_conn(conn, scope)
        epoch = int(row["epoch"]) + 1 if row is not None else 1
        token = secrets.token_hex(24)
        expires_at = now + ttl
        if row is None:
            conn.execute(
                "INSERT INTO leases(experiment_id, branch_id, episode_id, owner, token, epoch, "
                "acquired_at, expires_at, revoked) VALUES (?,?,?,?,?,?,?,?,0)",
                (*scope, owner, token, epoch, now, expires_at),
            )
        else:
            conn.execute(
                "UPDATE leases SET owner=?, token=?, epoch=?, acquired_at=?, expires_at=?, revoked=0 "
                "WHERE experiment_id=? AND branch_id=? AND episode_id=?",
                (owner, token, epoch, now, expires_at, *scope),
            )
        return LeaseToken(
            experiment_id=scope[0],
            branch_id=scope[1],
            episode_id=scope[2],
            owner=owner,
            token=token,
            epoch=epoch,
        )

    def _current_epoch(self, conn: Any, scope: tuple[str, str, str]) -> int:
        row = self._lease_row_conn(conn, scope)
        return int(row["epoch"]) if row is not None else 0

    def _active_writer_from_state(
        self, conn: Any, scope: tuple[str, str, str], scope_row: dict[str, Any], now: float
    ) -> str | None:
        if scope_row["paused"]:
            return None
        row = self._lease_row_conn(conn, scope)
        if row is None or int(row["revoked"]) != 0:
            return None
        if now >= float(row["expires_at"]):
            return None
        return row["owner"]

    def _preflight_error_response(
        self, command: str, *, error: ProtocolError, scope: tuple[str, str, str]
    ) -> tuple[str, str]:
        return error.code.value, error.message

    def _check_idempotency_conn(
        self,
        conn: Any,
        scope: tuple[str, str, str],
        idempotency_key: str,
        fingerprint: str,
    ) -> ControlReceipt | None:
        existing = self.store.get_command_by_key_conn(conn, scope, idempotency_key)
        if existing is None:
            return None
        if existing["request_fingerprint"] != fingerprint:
            raise ProtocolError(
                ProtocolErrorCode.IDEMPOTENCY_KEY_CONFLICT,
                f"Control idempotency key {idempotency_key!r} reused with different parameters",
                details={
                    "idempotency_key": idempotency_key,
                    "command": existing["command"],
                    "expected_fingerprint": existing["request_fingerprint"],
                    "actual_fingerprint": fingerprint,
                },
            )
        return self._decode_receipt_row(existing)

    def _insert_received_command_conn(
        self,
        conn: Any,
        *,
        scope: tuple[str, str, str],
        command: str,
        idempotency_key: str,
        fingerprint: str,
        actor: str,
        target_actor: str | None,
        epoch_before: int,
        detail: dict[str, Any] | None = None,
        message_id: str | None = None,
        now: dt.datetime | None = None,
    ) -> tuple[str, ControlReceipt, dt.datetime]:
        now_dt = _utcnow() if now is None else now
        now_str = format_utc_rfc3339(now_dt)
        command_id = f"cmd_{secrets.token_hex(12)}"
        receipt = _make_receipt(
            command_id=command_id,
            idempotency_key=idempotency_key,
            command=command,
            status="received",
            effective_seq=None,
            epoch_before=epoch_before,
            epoch_after=epoch_before,
            actor=actor,
            target_actor=target_actor,
            detail=detail or {},
            received_at=now_dt,
            applied_at=None,
        )
        row = {
            "command_id": command_id,
            "experiment_id": scope[0],
            "branch_id": scope[1],
            "episode_id": scope[2],
            "idempotency_key": idempotency_key,
            "command": command,
            "request_fingerprint": fingerprint,
            "status": "received",
            "effective_seq": None,
            "epoch_before": epoch_before,
            "epoch_after": epoch_before,
            "actor": actor,
            "target_actor": target_actor,
            "degraded_mode": False,
            "lost_uncommitted_note": None,
            "lost_uncommitted": [],
            "error_code": None,
            "detail": detail or {},
            "message_id": message_id,
            "received_at": now_str,
            "applied_at": None,
            "receipt_json": receipt.to_canonical_json(),
        }
        self.store.insert_command_conn(conn, row)
        self.store.insert_transition_conn(
            conn,
            command_id=command_id,
            status="received",
            effective_seq=None,
            epoch=epoch_before,
            detail=detail or {},
            recorded_at=now_str,
        )
        return command_id, receipt, now_dt

    def _finalize_command_conn(
        self,
        conn: Any,
        *,
        command_id: str,
        scope: tuple[str, str, str],
        idempotency_key: str,
        command: str,
        status: str,
        effective_seq: int | None,
        epoch_before: int,
        epoch_after: int,
        actor: str,
        target_actor: str | None,
        degraded_mode: bool,
        lost_uncommitted_note: str | None,
        lost_uncommitted: list[dict[str, Any]],
        error_code: str | None,
        detail: dict[str, Any],
        received_at: dt.datetime,
        applied_at: dt.datetime | None,
    ) -> ControlReceipt:
        if applied_at is None and status in ("applied", "failed"):
            applied_at = _utcnow()
        receipt = _make_receipt(
            command_id=command_id,
            idempotency_key=idempotency_key,
            command=command,
            status=status,
            effective_seq=effective_seq,
            epoch_before=epoch_before,
            epoch_after=epoch_after,
            actor=actor,
            target_actor=target_actor,
            degraded_mode=degraded_mode,
            lost_uncommitted_note=lost_uncommitted_note,
            lost_uncommitted=lost_uncommitted,
            error_code=error_code,
            detail=detail,
            received_at=received_at,
            applied_at=applied_at,
        )
        applied_str = format_utc_rfc3339(applied_at) if applied_at is not None else None
        self.store.update_command_conn(
            conn,
            command_id,
            status=status,
            effective_seq=effective_seq,
            epoch_after=epoch_after,
            degraded_mode=degraded_mode,
            lost_uncommitted_note=lost_uncommitted_note,
            lost_uncommitted=lost_uncommitted,
            error_code=error_code,
            detail=detail,
            applied_at=applied_str,
            receipt_json=receipt.to_canonical_json(),
        )
        self.store.insert_transition_conn(
            conn,
            command_id=command_id,
            status=status,
            effective_seq=effective_seq,
            epoch=epoch_after,
            detail={"error_code": error_code, **detail},
            recorded_at=applied_str or format_utc_rfc3339(_utcnow()),
        )
        return receipt

    def _pending_operations_conn(self, conn: Any, scope: tuple[str, str, str]) -> list[OperationRecord]:
        rows = conn.execute(
            "SELECT canonical_json FROM operations WHERE experiment_id=? AND branch_id=? AND episode_id=? "
            "AND status IN ('dispatched','outcome_unknown') ORDER BY operation_id",
            scope,
        ).fetchall()
        return [OperationRecord.from_dict(json.loads(r["canonical_json"])) for r in rows]

    def _pending_refs(self, ops: list[OperationRecord]) -> tuple[PendingOperationRef, ...]:
        return tuple(
            PendingOperationRef(
                operation_id=op.operation_id,
                tool_name=op.tool_name,
                status="outcome_unknown" if op.status == "outcome_unknown" else "dispatched",
                reserved_cost=op.reserved_cost if op.reserved_cost else op.cost,
            )
            for op in ops
        )

    def _budget_available_conn(self, conn: Any, scope: tuple[str, str, str]) -> int:
        budget = self.ledger._read_budget(conn, scope)
        return budget.available if budget is not None else 0

    def _uncommitted_changes(self, scope_row: dict[str, Any]) -> tuple[list[dict[str, Any]], WorkspaceSnapshot, dict[str, bytes]]:
        """Compute uncommitted workspace changes vs the latest committed snapshot (read-only)."""
        committed_ref = scope_row.get("committed_snapshot_ref")
        if committed_ref is None:
            return [], WorkspaceSnapshot(snapshot_id="empty", entries=(), created_at=_utcnow()), {}
        committed_snap, _committed_contents = verify_snapshot_ref(committed_ref, self.ledger.objects)
        ws = Workspace(self._workspace_path(scope_row["workspace_rel"]))
        current_snap, current_contents = ws.snapshot(self.ledger.objects)
        diff = compute_diff(
            committed_snap,
            current_snap,
            from_digest=scope_row.get("committed_snapshot_digest") or "sha256:" + "0" * 64,
            to_digest=f"sha256:{'0' * 64}",
        )
        entries: list[dict[str, Any]] = []
        for entry in diff.entries:
            item: dict[str, Any] = {
                "path": entry.path,
                "change": entry.change,
                "size_bytes": entry.size_bytes,
                "sha256": entry.sha256,
                "object_ref": entry.object_ref,
            }
            if entry.change in ("added", "modified") and entry.sha256 in current_contents:
                item["size_bytes"] = len(current_contents[entry.sha256])
            entries.append(item)
        return entries, committed_snap, {}

    # ------------------------------------------------------------------
    # Initialization / sessions
    # ------------------------------------------------------------------

    def initialize_scope(
        self,
        experiment_id: str,
        branch_id: str,
        episode_id: str,
        *,
        actor: str,
        harness: str,
        goal: str,
        budget: int,
        workspace_files: dict[str, bytes | str] | None = None,
        identity: RunIdentity | dict[str, Any] | None = None,
        task_data_hash: str | None = None,
        task_config_hash: str | None = None,
        grading_policy_version: str | None = None,
        tool_versions: dict[str, str] | None = None,
        run_identity: str | None = None,
        lease_ttl_seconds: float | None = None,
    ) -> ActorSession:
        scope = (experiment_id, branch_id, episode_id)
        for value, name in ((experiment_id, "experiment_id"), (branch_id, "branch_id"), (episode_id, "episode_id")):
            if not isinstance(value, str) or not value.strip():
                raise ProtocolError(ProtocolErrorCode.INVALID_VALUE, f"{name} must be non-empty")
        if not isinstance(actor, str) or not actor.strip():
            raise ProtocolError(ProtocolErrorCode.INVALID_VALUE, "actor must be non-empty")
        if not isinstance(goal, str) or not goal.strip():
            raise ProtocolError(ProtocolErrorCode.INVALID_VALUE, "goal must be non-empty")
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
            raise ProtocolError(ProtocolErrorCode.INVALID_VALUE, "budget must be a non-negative integer")
        caps, pre_err = self.registry.preflight(harness)
        if pre_err is not None:
            raise pre_err

        if identity is not None:
            ident = identity if isinstance(identity, RunIdentity) else RunIdentity.model_validate(identity)
            task_data_hash = ident.task_data_hash
            task_config_hash = ident.task_config_hash
            grading_policy_version = ident.grading_policy_version
            tool_versions = dict(ident.tool_versions)
            run_identity = ident.run_identity
        resolved_task_data_hash = task_data_hash or canonical_hash({"experiment_id": experiment_id, "goal": goal})
        resolved_task_config_hash = task_config_hash or canonical_hash({"task_config": "default-v1"})
        resolved_grading_policy = grading_policy_version or "grading-v1"
        resolved_tool_versions = dict(tool_versions or {})
        resolved_run_identity = run_identity or f"{experiment_id}:{branch_id}:{episode_id}:{harness}:{actor}"

        if self.store.get_scope(scope) is not None:
            raise ProtocolError(
                ProtocolErrorCode.CONTROL_INVALID_STATE,
                f"Scope {scope!r} is already initialized",
            )
        if self.ledger.get_scope_version(scope) != 0:
            raise ProtocolError(
                ProtocolErrorCode.CONTROL_INVALID_STATE,
                f"Ledger scope {scope!r} already has events",
            )

        now_dt = _utcnow()
        workspace_rel = self._new_workspace_rel()
        workspace_path = self._workspace_path(workspace_rel)
        ws = Workspace(workspace_path)
        for rel_path in sorted(workspace_files or {}):
            ws.write_bytes(rel_path, (workspace_files or {})[rel_path])
        snap, contents = ws.snapshot(self.ledger.objects, created_at=now_dt)
        snap_bytes = _canonical_bytes(snap)
        snap_ref_obj = self.ledger.objects.ref_for_bytes(snap_bytes)
        diff = compute_diff(
            snap,
            snap,
            from_digest=snap_ref_obj.digest,
            to_digest=snap_ref_obj.digest,
            created_at=now_dt,
        )
        diff_bytes = _canonical_bytes(diff)
        diff_ref_obj = self.ledger.objects.ref_for_bytes(diff_bytes)
        payloads: list[bytes] = []
        for digest_key in sorted(contents):
            payloads.append(contents[digest_key])
        payloads.extend([snap_bytes, diff_bytes])

        ttl = self.lease_ttl_seconds if lease_ttl_seconds is None else float(lease_ttl_seconds)
        lease = self.ledger.acquire_lease(
            experiment_id, branch_id, episode_id, actor, ttl_seconds=ttl
        )
        token = lease.to_token()
        self.ledger.initialize_budget(
            token,
            amount=budget,
            idempotency_key=f"control-init-budget:{experiment_id}:{branch_id}:{episode_id}",
            expected_version=0,
        )

        control_state = {
            "active_evidence_ids": [],
            "pending_recheck_ids": [],
            "sealed_decision_ids": [],
            "retry_count": 0,
        }
        session_id = self._new_session_id(harness, actor, 1)
        now_dt = self.ledger._now()
        now_str = format_utc_rfc3339(now_dt)
        with self.ledger._write_tx() as conn:
            if self.store._get_scope_conn(conn, scope) is not None:
                raise ProtocolError(ProtocolErrorCode.CONTROL_INVALID_STATE, "Scope already initialized")
            commit = self.ledger._append_control_event_in_tx(
                conn,
                scope,
                actor=actor,
                epoch=token.epoch,
                kind="stage_sealed",
                idempotency_key=f"control-init-scope:{experiment_id}:{branch_id}:{episode_id}",
                payload={
                    "control_action": "scope_initialized",
                    "goal": goal,
                    "harness": harness,
                    "actor": actor,
                    "control_state": control_state,
                    "initial_budget": budget,
                    "task_data_hash": resolved_task_data_hash,
                    "task_config_hash": resolved_task_config_hash,
                    "grading_policy_version": resolved_grading_policy,
                    "tool_versions": resolved_tool_versions,
                    "run_identity": resolved_run_identity,
                    "workspace_snapshot_ref": snap_ref_obj.rel_path,
                    "workspace_snapshot_digest": snap_ref_obj.digest,
                    "workspace_diff_ref": diff_ref_obj.rel_path,
                    "workspace_diff_digest": diff_ref_obj.digest,
                },
                expected_version=None,
                object_payloads=tuple(payloads),
                now=now_dt,
            )
            self.store.insert_scope(
                conn,
                scope,
                {
                    "goal": goal,
                    "current_actor": actor,
                    "current_harness": harness,
                    "paused": False,
                    "retry_count": 0,
                    "task_data_hash": resolved_task_data_hash,
                    "task_config_hash": resolved_task_config_hash,
                    "grading_policy_version": resolved_grading_policy,
                    "tool_versions": resolved_tool_versions,
                    "run_identity": resolved_run_identity,
                    "active_evidence_ids": [],
                    "pending_recheck_ids": [],
                    "sealed_decision_ids": [],
                    "parent_branch_id": None,
                    "fork_cursor": None,
                    "workspace_rel": workspace_rel,
                    "session_id": session_id,
                    "segment": 1,
                    "baseline_snapshot_ref": snap_ref_obj.rel_path,
                    "baseline_snapshot_digest": snap_ref_obj.digest,
                    "committed_snapshot_ref": snap_ref_obj.rel_path,
                    "committed_snapshot_digest": snap_ref_obj.digest,
                    "committed_diff_ref": diff_ref_obj.rel_path,
                    "committed_diff_digest": diff_ref_obj.digest,
                    "initial_budget": budget,
                    "created_at": now_str,
                    "updated_at": now_str,
                },
            )
            self.store.insert_checkpoint_conn(
                conn,
                checkpoint_id=f"ckpt_{secrets.token_hex(12)}",
                scope=scope,
                event_cursor=commit.event.seq,
                snapshot_ref=snap_ref_obj.rel_path,
                snapshot_digest=snap_ref_obj.digest,
                state=control_state,
                note="initial",
                created_at=now_str,
            )
        return ActorSession(
            self,
            scope=scope,
            actor=actor,
            harness=harness,
            token=token,
            workspace=ws,
            workspace_rel=workspace_rel,
            session_id=session_id,
            segment=1,
        )

    def actor_session(
        self,
        scope: Any,
        actor: str | None = None,
        *,
        harness: str | None = None,
    ) -> ActorSession:
        st = self._scope(scope)
        row = self.store.get_scope(st)
        if row is None:
            raise ProtocolError(ProtocolErrorCode.CONTROL_INVALID_STATE, "Scope is not initialized")
        if row["paused"]:
            raise ProtocolError(ProtocolErrorCode.CONTROL_INVALID_STATE, "Scope is paused")
        resolved_actor = actor or row["current_actor"]
        if resolved_actor != row["current_actor"]:
            raise ProtocolError(
                ProtocolErrorCode.EPOCH_STALE,
                f"Actor {resolved_actor!r} is not the active writer",
            )
        with self.ledger._read_tx() as conn:
            lrow = self._lease_row_conn(conn, st)
        now = float(self.ledger._clock())
        if lrow is None or int(lrow["revoked"]) != 0 or lrow["owner"] != resolved_actor:
            raise ProtocolError(ProtocolErrorCode.LEASE_NOT_HELD, "No active lease for actor")
        if now >= float(lrow["expires_at"]):
            raise ProtocolError(ProtocolErrorCode.LEASE_EXPIRED, "Active lease has expired")
        token = LeaseToken(
            experiment_id=st[0],
            branch_id=st[1],
            episode_id=st[2],
            owner=lrow["owner"],
            token=lrow["token"],
            epoch=int(lrow["epoch"]),
        )
        ws = Workspace(self._workspace_path(row["workspace_rel"]))
        session = ActorSession(
            self,
            scope=st,
            actor=resolved_actor,
            harness=harness or row["current_harness"],
            token=token,
            workspace=ws,
            workspace_rel=row["workspace_rel"],
            session_id=row["session_id"],
            segment=int(row["segment"]),
        )
        self._active_sessions[st] = session
        return session

    # ------------------------------------------------------------------
    # Workspace commit and control state
    # ------------------------------------------------------------------

    def _commit_workspace_for_session(self, session: ActorSession, *, message: str = "") -> WorkspaceCommit:
        scope = session.scope
        row = self._get_scope_row(scope)
        baseline_ref = row.get("baseline_snapshot_ref") or row.get("committed_snapshot_ref")
        if baseline_ref is None:
            raise ProtocolError(ProtocolErrorCode.CONTROL_INVALID_STATE, "No baseline workspace snapshot exists")
        baseline_snap, _ = verify_snapshot_ref(baseline_ref, self.ledger.objects)
        now_dt = self.ledger._now()
        snap, contents = session.workspace.snapshot(self.ledger.objects, created_at=now_dt)
        snap_bytes = _canonical_bytes(snap)
        snap_ref_obj = self.ledger.objects.ref_for_bytes(snap_bytes)
        diff = compute_diff(
            baseline_snap,
            snap,
            from_digest=row.get("baseline_snapshot_digest") or self.ledger.objects.ref_for_bytes(_canonical_bytes(baseline_snap)).digest,
            to_digest=snap_ref_obj.digest,
            created_at=now_dt,
        )
        diff_bytes = _canonical_bytes(diff)
        diff_ref_obj = self.ledger.objects.ref_for_bytes(diff_bytes)
        payloads: list[bytes] = [contents[k] for k in sorted(contents)] + [snap_bytes, diff_bytes]
        now = float(self.ledger._clock())
        now_str = format_utc_rfc3339(now_dt)
        with self.ledger._write_tx() as conn:
            current_row = self._check_active_scope_conn(conn, session)
            current_version = self.ledger._get_version(conn, scope)
            control_state = self._control_state_from_row(current_row)
            checkpoint_id = f"ckpt_{secrets.token_hex(12)}"
            commit = self.ledger._append_control_event_in_tx(
                conn,
                scope,
                actor=session.actor,
                epoch=session.token.epoch,
                kind="stage_sealed",
                idempotency_key=f"control-commit:{scope[0]}:{scope[1]}:{scope[2]}:{current_version}:{snap_ref_obj.digest}",
                payload={
                    "control_action": "workspace_commit",
                    "actor": session.actor,
                    "harness": session.harness,
                    "message": message,
                    "control_state": control_state,
                    "workspace_snapshot_ref": snap_ref_obj.rel_path,
                    "workspace_snapshot_digest": snap_ref_obj.digest,
                    "workspace_diff_ref": diff_ref_obj.rel_path,
                    "workspace_diff_digest": diff_ref_obj.digest,
                },
                expected_version=current_version,
                object_payloads=tuple(payloads),
                now=now_dt,
            )
            self.store.update_scope(
                conn,
                scope,
                {
                    "committed_snapshot_ref": snap_ref_obj.rel_path,
                    "committed_snapshot_digest": snap_ref_obj.digest,
                    "committed_diff_ref": diff_ref_obj.rel_path,
                    "committed_diff_digest": diff_ref_obj.digest,
                    "updated_at": now_str,
                },
            )
            self.store.insert_checkpoint_conn(
                conn,
                checkpoint_id=checkpoint_id,
                scope=scope,
                event_cursor=commit.event.seq,
                snapshot_ref=snap_ref_obj.rel_path,
                snapshot_digest=snap_ref_obj.digest,
                state=control_state,
                note=f"commit:{message}" if message else "commit",
                created_at=now_str,
            )
        return WorkspaceCommit(
            snapshot_ref=snap_ref_obj.rel_path,
            snapshot_digest=snap_ref_obj.digest,
            diff_ref=diff_ref_obj.rel_path,
            diff_digest=diff_ref_obj.digest,
            event_seq=commit.event.seq,
            checkpoint_id=checkpoint_id,
        )

    def _check_active_scope_conn(self, conn: Any, session: ActorSession) -> dict[str, Any]:
        row = self.store._get_scope_conn(conn, session.scope)
        if row is None:
            raise ProtocolError(ProtocolErrorCode.CONTROL_INVALID_STATE, "Scope is not initialized")
        decoded = self.store._decode_scope(row)
        self.ledger._require_lease(conn, session.token, float(self.ledger._clock()))
        if decoded["paused"]:
            raise ProtocolError(ProtocolErrorCode.CONTROL_INVALID_STATE, "Scope is paused")
        if decoded["current_actor"] != session.actor:
            raise ProtocolError(ProtocolErrorCode.EPOCH_STALE, "Actor is no longer active writer")
        return decoded

    def _update_task_state(
        self,
        session: ActorSession,
        active_evidence_ids: list[str] | tuple[str, ...] | None,
        pending_recheck_ids: list[str] | tuple[str, ...] | None,
        sealed_decision_ids: list[str] | tuple[str, ...] | None,
    ) -> int:
        scope = session.scope
        now_dt = self.ledger._now()
        now_str = format_utc_rfc3339(now_dt)
        with self.ledger._write_tx() as conn:
            current_row = self._check_active_scope_conn(conn, session)
            new_state = {
                "active_evidence_ids": list(active_evidence_ids)
                if active_evidence_ids is not None
                else list(current_row["active_evidence_ids"]),
                "pending_recheck_ids": list(pending_recheck_ids)
                if pending_recheck_ids is not None
                else list(current_row["pending_recheck_ids"]),
                "sealed_decision_ids": list(sealed_decision_ids)
                if sealed_decision_ids is not None
                else list(current_row["sealed_decision_ids"]),
                "retry_count": int(current_row["retry_count"]),
            }
            for key in ("active_evidence_ids", "pending_recheck_ids", "sealed_decision_ids", "retry_count"):
                if key != "retry_count" and not all(isinstance(x, str) and x for x in new_state[key]):
                    raise ProtocolError(ProtocolErrorCode.INVALID_VALUE, f"{key} must contain non-empty strings")
            current_version = self.ledger._get_version(conn, scope)
            commit = self.ledger._append_control_event_in_tx(
                conn,
                scope,
                actor=session.actor,
                epoch=session.token.epoch,
                kind="stage_sealed",
                idempotency_key=f"control-state:{scope[0]}:{scope[1]}:{scope[2]}:{current_version}",
                payload={
                    "control_action": "task_state_updated",
                    "actor": session.actor,
                    "control_state": new_state,
                },
                expected_version=current_version,
                now=now_dt,
            )
            self.store.update_scope(
                conn,
                scope,
                {
                    "active_evidence_json": canonical_json_str(new_state["active_evidence_ids"]),
                    "pending_recheck_json": canonical_json_str(new_state["pending_recheck_ids"]),
                    "sealed_decisions_json": canonical_json_str(new_state["sealed_decision_ids"]),
                    "updated_at": now_str,
                },
            )
        return commit.event.seq

    def _increment_retry_count(self, session: ActorSession, by: int) -> int:
        scope = session.scope
        now_dt = self.ledger._now()
        now_str = format_utc_rfc3339(now_dt)
        with self.ledger._write_tx() as conn:
            current_row = self._check_active_scope_conn(conn, session)
            new_retry = int(current_row["retry_count"]) + by
            new_state = {
                "active_evidence_ids": list(current_row["active_evidence_ids"]),
                "pending_recheck_ids": list(current_row["pending_recheck_ids"]),
                "sealed_decision_ids": list(current_row["sealed_decision_ids"]),
                "retry_count": new_retry,
            }
            current_version = self.ledger._get_version(conn, scope)
            self.ledger._append_control_event_in_tx(
                conn,
                scope,
                actor=session.actor,
                epoch=session.token.epoch,
                kind="stage_sealed",
                idempotency_key=f"control-retry:{scope[0]}:{scope[1]}:{scope[2]}:{current_version}",
                payload={
                    "control_action": "retry_count_incremented",
                    "actor": session.actor,
                    "by": by,
                    "control_state": new_state,
                },
                expected_version=current_version,
                now=now_dt,
            )
            self.store.update_scope(
                conn,
                scope,
                {"retry_count": new_retry, "updated_at": now_str},
            )
        return new_retry

    # ------------------------------------------------------------------
    # Handoff helpers
    # ------------------------------------------------------------------

    def _build_handoff_in_tx(
        self,
        conn: Any,
        scope: tuple[str, str, str],
        scope_row: dict[str, Any],
        *,
        from_actor: str,
        to_actor: str,
        epoch: int,
        event_cursor: int,
        degraded_mode: bool,
        lost_uncommitted_note: str | None,
        now_dt: dt.datetime,
    ) -> Handoff:
        budget = self.ledger._read_budget(conn, scope)
        remaining = budget.available if budget is not None else 0
        pending_ops = self._pending_operations_conn(conn, scope)
        state = self._control_state_from_row(scope_row)
        try:
            caps = self.registry.capabilities(scope_row["current_harness"] or "claude")
            observation_scope = caps.observation_scope
        except ProtocolError:
            observation_scope = "full"
        raw = {
            "schema_version": "1.0.0",
            "handoff_id": f"handoff_{secrets.token_hex(12)}",
            "experiment_id": scope[0],
            "branch_id": scope[1],
            "episode_id": scope[2],
            "from_actor": from_actor,
            "to_actor": to_actor,
            "epoch": epoch,
            "event_cursor": event_cursor,
            "goal": scope_row["goal"],
            "active_evidence_ids": list(state["active_evidence_ids"]),
            "pending_recheck_ids": list(state["pending_recheck_ids"]),
            "sealed_decision_ids": list(state["sealed_decision_ids"]),
            "remaining_budget": remaining,
            "retry_count": int(scope_row["retry_count"]),
            "workspace_snapshot_ref": scope_row.get("committed_snapshot_ref"),
            "workspace_diff_ref": scope_row.get("committed_diff_ref"),
            "pending_operations": [
                {
                    "operation_id": op.operation_id,
                    "tool_name": op.tool_name,
                    "status": "outcome_unknown" if op.status == "outcome_unknown" else "dispatched",
                    "reserved_cost": op.reserved_cost if op.reserved_cost else op.cost,
                }
                for op in pending_ops
            ],
            "observation_scope": observation_scope,
            "degraded_mode": bool(degraded_mode),
            "lost_uncommitted_note": lost_uncommitted_note,
            "created_at": format_utc_rfc3339(now_dt),
        }
        return validate_handoff_model(raw)

    def _store_handoff_in_tx(
        self,
        conn: Any,
        scope: tuple[str, str, str],
        handoff: Handoff,
        *,
        actor: str,
        epoch: int,
        control_action: str,
        extra_payload: dict[str, Any] | None = None,
        now_dt: dt.datetime | None = None,
    ) -> tuple[ObjectRef, int, str]:
        now_dt = self.ledger._now() if now_dt is None else now_dt
        handoff_bytes = _canonical_bytes(handoff)
        handoff_ref = self.ledger.objects.ref_for_bytes(handoff_bytes)
        payload = {
            "control_action": control_action,
            "handoff_id": handoff.handoff_id,
            "handoff_ref": handoff_ref.rel_path,
            "handoff_digest": handoff_ref.digest,
            "from_actor": handoff.from_actor,
            "to_actor": handoff.to_actor,
            "epoch": handoff.epoch,
            "event_cursor": handoff.event_cursor,
            "remaining_budget": handoff.remaining_budget,
            "retry_count": handoff.retry_count,
            "degraded_mode": handoff.degraded_mode,
            "lost_uncommitted_note": handoff.lost_uncommitted_note,
            "pending_operations": [op.model_dump(mode="json") for op in handoff.pending_operations],
            **(extra_payload or {}),
        }
        commit = self.ledger._append_control_event_in_tx(
            conn,
            scope,
            actor=actor,
            epoch=epoch,
            kind="handoff_created",
            idempotency_key=f"control-handoff:{handoff.handoff_id}",
            payload=payload,
            expected_version=None,
            object_payloads=(handoff_bytes,),
            now=now_dt,
        )
        self.store.insert_handoff_conn(conn, handoff, handoff_ref.rel_path, handoff_ref.digest)
        self.store.update_scope(
            conn,
            scope,
            {
                "latest_handoff_id": handoff.handoff_id,
                "latest_handoff_ref": handoff_ref.rel_path,
                "latest_handoff_digest": handoff_ref.digest,
                "updated_at": format_utc_rfc3339(now_dt),
            },
        )
        return handoff_ref, commit.event.seq, commit.event.event_id

    # ------------------------------------------------------------------
    # Inspect (read-only)
    # ------------------------------------------------------------------

    def inspect(
        self,
        scope: Any,
        *,
        actor: str = "control:inspect",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        st = self._scope(scope)
        resolved_key = idempotency_key or f"inspect-auto:{secrets.token_hex(8)}"
        fp = self._fingerprint("inspect", st, {"actor": actor})
        with self.ledger._write_tx() as conn:
            replay = self._check_idempotency_conn(conn, st, resolved_key, fp)
            if replay is not None:
                inspect_receipt = replay
            else:
                raw_row0 = self.store._get_scope_conn(conn, st)
                if raw_row0 is None:
                    raise ProtocolError(ProtocolErrorCode.CONTROL_INVALID_STATE, "Scope is not initialized")
                epoch0 = self._current_epoch(conn, st)
                version0 = self.ledger._get_version(conn, st)
                command_id0, _rec0, recv_dt0 = self._insert_received_command_conn(
                    conn,
                    scope=st,
                    command="inspect",
                    idempotency_key=resolved_key,
                    fingerprint=fp,
                    actor=actor,
                    target_actor=None,
                    epoch_before=epoch0,
                    detail={"read_only": True},
                    now=self.ledger._now(),
                )
                inspect_receipt = self._finalize_command_conn(
                    conn,
                    command_id=command_id0,
                    scope=st,
                    idempotency_key=resolved_key,
                    command="inspect",
                    status="applied",
                    effective_seq=version0,
                    epoch_before=epoch0,
                    epoch_after=epoch0,
                    actor=actor,
                    target_actor=None,
                    degraded_mode=False,
                    lost_uncommitted_note=None,
                    lost_uncommitted=[],
                    error_code=None,
                    detail={"read_only": True, "event_cursor": version0},
                    received_at=recv_dt0,
                    applied_at=self.ledger._now(),
                )
        now = float(self.ledger._clock())
        with self.ledger._read_tx() as conn:
            raw_row = self.store._get_scope_conn(conn, st)
            if raw_row is None:
                raise ProtocolError(ProtocolErrorCode.CONTROL_INVALID_STATE, "Scope is not initialized")
            row = self.store._decode_scope(raw_row)
            version = self.ledger._get_version(conn, st)
            budget = self.ledger._read_budget(conn, st)
            lease = self._lease_row_conn(conn, st)
            active_writer = self._active_writer_from_state(conn, st, row, now)
            op_rows = conn.execute(
                "SELECT canonical_json FROM operations WHERE experiment_id=? AND branch_id=? AND episode_id=? "
                "ORDER BY operation_id",
                st,
            ).fetchall()
            operations = [json.loads(r["canonical_json"]) for r in op_rows]
            handoff_row = conn.execute(
                "SELECT * FROM control_handoffs WHERE experiment_id=? AND branch_id=? AND episode_id=? "
                "ORDER BY created_at DESC, rowid DESC LIMIT 1",
                st,
            ).fetchone()
            cmd_rows = conn.execute(
                "SELECT * FROM control_commands WHERE experiment_id=? AND branch_id=? AND episode_id=? "
                "ORDER BY received_at, command_id",
                st,
            ).fetchall()
            transition_rows = conn.execute(
                "SELECT t.* FROM control_command_transitions t "
                "JOIN control_commands c ON c.command_id = t.command_id "
                "WHERE c.experiment_id=? AND c.branch_id=? AND c.episode_id=? "
                "ORDER BY t.transition_id",
                st,
            ).fetchall()
            audit_rows = conn.execute(
                "SELECT * FROM control_corruption_audit WHERE experiment_id=? AND branch_id=? AND episode_id=? "
                "ORDER BY recorded_at, rowid",
                st,
            ).fetchall()
            msg_rows = conn.execute(
                "SELECT * FROM control_inject_messages WHERE experiment_id=? AND branch_id=? AND episode_id=? "
                "ORDER BY message_row_id",
                st,
            ).fetchall()
        budget_dict: dict[str, Any] = {}
        if budget is not None:
            budget_dict = {
                "initial": budget.initial,
                "spent": budget.spent,
                "reserved": budget.reserved,
                "remaining": budget.available,
                "available": budget.available,
            }
        pending_ops = [
            {
                "operation_id": op["operation_id"],
                "tool_name": op["tool_name"],
                "status": op["status"],
                "reserved_cost": op["reserved_cost"],
                "cost": op["cost"],
                "actor": op["actor"],
                "epoch": op["epoch"],
                "receipt_id": op["receipt_id"],
                "error_code": op.get("error_code"),
            }
            for op in operations
            if op["status"] in ("dispatched", "outcome_unknown")
        ]
        receipts: list[dict[str, Any]] = []
        transitions: dict[str, list[dict[str, Any]]] = {}
        for crow in transition_rows:
            td = dict(crow)
            td["detail"] = json.loads(td["detail_json"])
            transitions.setdefault(td["command_id"], []).append(td)
        for cmd in cmd_rows:
            decoded = self.store.decode_command_row(cmd)
            receipts.append(decoded["receipt"])
        latest_handoff = None
        if handoff_row is not None:
            hd = dict(handoff_row)
            latest_handoff = json.loads(hd["handoff_json"])
        audit = []
        for arow in audit_rows:
            ad = dict(arow)
            ad["detail"] = json.loads(ad["detail_json"])
            audit.append(ad)
        return {
            "experiment_id": st[0],
            "branch_id": st[1],
            "episode_id": st[2],
            "goal": row["goal"],
            "epoch": int(lease["epoch"]) if lease is not None else 0,
            "active_writer": active_writer,
            "paused": bool(row["paused"]),
            "lease": lease,
            "budget": budget_dict,
            "remaining_budget": budget_dict.get("remaining", 0),
            "spent_budget": budget_dict.get("spent", 0),
            "reserved_budget": budget_dict.get("reserved", 0),
            "retry_count": int(row["retry_count"]),
            "event_cursor": int(version),
            "active_evidence_ids": list(row["active_evidence_ids"]),
            "active_evidence": list(row["active_evidence_ids"]),
            "pending_recheck_ids": list(row["pending_recheck_ids"]),
            "pending_rechecks": list(row["pending_recheck_ids"]),
            "sealed_decision_ids": list(row["sealed_decision_ids"]),
            "sealed_decisions": list(row["sealed_decision_ids"]),
            "pending_operations": pending_ops,
            "latest_handoff": latest_handoff,
            "control_receipts": receipts,
            "command_receipts": receipts,
            "control_receipt_transitions": transitions,
            "harness": row["current_harness"],
            "current_actor": row["current_actor"],
            "session_id": row["session_id"],
            "segment": int(row["segment"]),
            "workspace_rel": row["workspace_rel"],
            "workspace_dir": str(self._workspace_path(row["workspace_rel"])),
            "workspace_snapshot_ref": row.get("committed_snapshot_ref"),
            "workspace_snapshot_digest": row.get("committed_snapshot_digest"),
            "workspace_diff_ref": row.get("committed_diff_ref"),
            "workspace_diff_digest": row.get("committed_diff_digest"),
            "baseline_snapshot_ref": row.get("baseline_snapshot_ref"),
            "parent_branch_id": row.get("parent_branch_id"),
            "fork_cursor": row.get("fork_cursor"),
            "identity": {
                "task_data_hash": row["task_data_hash"],
                "task_config_hash": row["task_config_hash"],
                "grading_policy_version": row["grading_policy_version"],
                "tool_versions": row["tool_versions"],
                "run_identity": row["run_identity"],
            },
            "watch": {
                "harness_capabilities": self.registry.capability_matrix(),
            },
            "corruption_audit": audit,
            "inject_messages": [dict(r) for r in msg_rows],
            "inspect_receipt": inspect_receipt.to_canonical_dict(),
            "observed_at": format_utc_rfc3339(self.ledger._now()),
        }

    def receipt_transitions(self, command_id: str) -> list[dict[str, Any]]:
        """Return persisted status transitions (received -> applied/failed) for a command."""
        return self.store.list_transitions(command_id)

    # ------------------------------------------------------------------
    # Receipt failure helper
    # ------------------------------------------------------------------

    def _fingerprint(self, command: str, scope: tuple[str, str, str], params: dict[str, Any]) -> str:
        return canonical_hash({"command": command, "scope": list(scope), "params": params})

    def _persist_failed_receipt(
        self,
        *,
        scope: tuple[str, str, str],
        command: str,
        idempotency_key: str,
        fingerprint: str,
        actor: str,
        target_actor: str | None,
        error_code: str,
        detail: dict[str, Any],
        lost_note: str | None = None,
        lost: list[dict[str, Any]] | None = None,
        degraded_mode: bool = False,
    ) -> ControlReceipt:
        with self.ledger._write_tx() as conn:
            replay = self._check_idempotency_conn(conn, scope, idempotency_key, fingerprint)
            if replay is not None:
                return replay
            now_dt = self.ledger._now()
            epoch = self._current_epoch(conn, scope)
            command_id, _rec, recv_dt = self._insert_received_command_conn(
                conn,
                scope=scope,
                command=command,
                idempotency_key=idempotency_key,
                fingerprint=fingerprint,
                actor=actor,
                target_actor=target_actor,
                epoch_before=epoch,
                detail=detail,
                now=now_dt,
            )
            return self._finalize_command_conn(
                conn,
                command_id=command_id,
                scope=scope,
                idempotency_key=idempotency_key,
                command=command,
                status="failed",
                effective_seq=None,
                epoch_before=epoch,
                epoch_after=epoch,
                actor=actor,
                target_actor=target_actor,
                degraded_mode=degraded_mode,
                lost_uncommitted_note=lost_note,
                lost_uncommitted=lost or [],
                error_code=error_code,
                detail=detail,
                received_at=recv_dt,
                applied_at=self.ledger._now(),
            )

    def _lost_note_from_entries(self, entries: list[dict[str, Any]], prefix: str) -> str | None:
        if not entries:
            return None
        parts = []
        for e in entries:
            size = e.get("size_bytes")
            size_text = f" ({size} bytes)" if size is not None else ""
            parts.append(f"{e['change']} {e['path']}{size_text}")
        return f"{prefix}: " + "; ".join(parts)

    def _uncommitted_and_cancel(self, scope_row: dict[str, Any]) -> tuple[list[dict[str, Any]], WorkspaceSnapshot, dict[str, bytes]]:
        """Detect uncommitted workspace edits vs committed snapshot, then reset workspace to committed."""
        committed_ref = scope_row.get("committed_snapshot_ref")
        if committed_ref is None:
            empty, _ = snapshot_from_files({}, self.ledger.objects, created_at=_utcnow())
            return [], empty, {}
        committed_snap, committed_contents = verify_snapshot_ref(committed_ref, self.ledger.objects)
        ws = Workspace(self._workspace_path(scope_row["workspace_rel"]))
        current_snap, current_contents = ws.snapshot(self.ledger.objects)
        diff = compute_diff(
            committed_snap,
            current_snap,
            from_digest=scope_row.get("committed_snapshot_digest") or "sha256:" + "0" * 64,
            to_digest=f"sha256:{'0' * 64}",
        )
        entries: list[dict[str, Any]] = []
        for entry in diff.entries:
            item: dict[str, Any] = {
                "path": entry.path,
                "change": entry.change,
                "size_bytes": entry.size_bytes,
                "sha256": entry.sha256,
                "object_ref": entry.object_ref,
            }
            if entry.change in ("added", "modified") and entry.sha256 in current_contents:
                item["size_bytes"] = len(current_contents[entry.sha256])
            entries.append(item)
        # Always reset isolated workspace to committed snapshot so drafts are cancelled.
        ws.apply_snapshot(committed_snap, self.ledger.objects, verify_contents=committed_contents)
        return entries, committed_snap, committed_contents

    # ------------------------------------------------------------------
    # pause
    # ------------------------------------------------------------------

    def pause(
        self,
        scope: Any,
        *,
        actor: str,
        idempotency_key: str,
        reason: str = "",
    ) -> ControlReceipt:
        st = self._scope(scope)
        fingerprint = self._fingerprint("pause", st, {"actor": actor, "reason": reason})
        existing = self.store.get_scope(st)
        if existing is None:
            return self._persist_failed_receipt(
                scope=st,
                command="pause",
                idempotency_key=idempotency_key,
                fingerprint=fingerprint,
                actor=actor,
                target_actor=None,
                error_code=ProtocolErrorCode.CONTROL_INVALID_STATE.value,
                detail={"reason": "scope_not_initialized"},
            )
        now_dt = self.ledger._now()
        now = float(self.ledger._clock())
        now_str = format_utc_rfc3339(now_dt)
        with self.ledger._write_tx() as conn:
            replay = self._check_idempotency_conn(conn, st, idempotency_key, fingerprint)
            if replay is not None:
                return replay
            raw_row = self.store._get_scope_conn(conn, st)
            assert raw_row is not None
            row = self.store._decode_scope(raw_row)
            epoch_before = self._current_epoch(conn, st)
            command_id, _rec, recv_dt = self._insert_received_command_conn(
                conn,
                scope=st,
                command="pause",
                idempotency_key=idempotency_key,
                fingerprint=fingerprint,
                actor=actor,
                target_actor=None,
                epoch_before=epoch_before,
                detail={"reason": reason},
                now=now_dt,
            )
            if row["paused"]:
                return self._finalize_command_conn(
                    conn,
                    command_id=command_id,
                    scope=st,
                    idempotency_key=idempotency_key,
                    command="pause",
                    status="failed",
                    effective_seq=None,
                    epoch_before=epoch_before,
                    epoch_after=epoch_before,
                    actor=actor,
                    target_actor=None,
                    degraded_mode=False,
                    lost_uncommitted_note=None,
                    lost_uncommitted=[],
                    error_code=ProtocolErrorCode.CONTROL_INVALID_STATE.value,
                    detail={"reason": "already_paused"},
                    received_at=recv_dt,
                    applied_at=now_dt,
                )
            try:
                lost_entries, _snap, _contents = self._uncommitted_and_cancel(row)
            except ProtocolError as exc:
                return self._finalize_command_conn(
                    conn,
                    command_id=command_id,
                    scope=st,
                    idempotency_key=idempotency_key,
                    command="pause",
                    status="failed",
                    effective_seq=None,
                    epoch_before=epoch_before,
                    epoch_after=epoch_before,
                    actor=actor,
                    target_actor=None,
                    degraded_mode=False,
                    lost_uncommitted_note=None,
                    lost_uncommitted=[],
                    error_code=exc.code.value,
                    detail={"reason": "workspace_snapshot_corrupt", "error": exc.to_dict()},
                    received_at=recv_dt,
                    applied_at=now_dt,
                )
            epoch_after = self._revoke_lease_in_tx(conn, st, now)
            reconciled = self.ledger._mark_dispatched_outcome_unknown_in_tx(
                conn, st, actor=actor, epoch=epoch_after, reason="pause", now=now_dt
            )
            self.store.update_scope(
                conn,
                st,
                {"paused": True, "updated_at": now_str},
            )
            budget = self.ledger._read_budget(conn, st)
            pending_ops = self._pending_operations_conn(conn, st)
            state = self._control_state_from_row(row)
            self.store.insert_checkpoint_conn(
                conn,
                checkpoint_id=f"ckpt_{secrets.token_hex(12)}",
                scope=st,
                event_cursor=self.ledger._get_version(conn, st),
                snapshot_ref=row["committed_snapshot_ref"],
                snapshot_digest=row["committed_snapshot_digest"],
                state=state,
                note="pause",
                created_at=now_str,
            )
            lost_note = self._lost_note_from_entries(lost_entries, "pause cancelled uncommitted changes")
            current_version = self.ledger._get_version(conn, st)
            commit = self.ledger._append_control_event_in_tx(
                conn,
                st,
                actor=actor,
                epoch=epoch_after,
                kind="intervention_applied",
                idempotency_key=f"control-pause:{command_id}",
                payload={
                    "control_action": "pause",
                    "command_id": command_id,
                    "reason": reason,
                    "epoch_before": epoch_before,
                    "epoch_after": epoch_after,
                    "control_state": state,
                    "workspace_snapshot_ref": row["committed_snapshot_ref"],
                    "workspace_snapshot_digest": row["committed_snapshot_digest"],
                    "workspace_diff_ref": row["committed_diff_ref"],
                    "workspace_diff_digest": row["committed_diff_digest"],
                    "pending_operations": [
                        {
                            "operation_id": op.operation_id,
                            "tool_name": op.tool_name,
                            "status": op.status,
                            "reserved_cost": op.reserved_cost,
                        }
                        for op in pending_ops
                    ],
                    "reconciled_operations": [op.operation_id for op in reconciled],
                    "lost_uncommitted": lost_entries,
                    "lost_uncommitted_note": lost_note,
                },
                expected_version=current_version,
                now=now_dt,
            )
            detail = {
                "reason": reason,
                "pending_operations": [
                    {
                        "operation_id": op.operation_id,
                        "tool_name": op.tool_name,
                        "status": op.status,
                        "reserved_cost": op.reserved_cost,
                    }
                    for op in pending_ops
                ],
                "reconciled_operations": [op.operation_id for op in reconciled],
                "workspace_snapshot_ref": row["committed_snapshot_ref"],
                "workspace_snapshot_digest": row["committed_snapshot_digest"],
                "workspace_diff_ref": row["committed_diff_ref"],
                "workspace_diff_digest": row["committed_diff_digest"],
                "budget": budget.to_dict() if budget is not None else {},
                "retry_count": int(row["retry_count"]),
            }
            return self._finalize_command_conn(
                conn,
                command_id=command_id,
                scope=st,
                idempotency_key=idempotency_key,
                command="pause",
                status="applied",
                effective_seq=commit.event.seq,
                epoch_before=epoch_before,
                epoch_after=epoch_after,
                actor=actor,
                target_actor=None,
                degraded_mode=False,
                lost_uncommitted_note=lost_note,
                lost_uncommitted=lost_entries,
                error_code=None,
                detail=detail,
                received_at=recv_dt,
                applied_at=now_dt,
            )

    # ------------------------------------------------------------------
    # takeover
    # ------------------------------------------------------------------

    def takeover(
        self,
        scope: Any,
        *,
        actor: str,
        target_actor: str,
        target_harness: str,
        idempotency_key: str,
        reason: str = "",
        lease_ttl_seconds: float | None = None,
    ) -> ControlReceipt:
        st = self._scope(scope)
        fingerprint = self._fingerprint(
            "takeover",
            st,
            {
                "actor": actor,
                "target_actor": target_actor,
                "target_harness": target_harness,
                "reason": reason,
            },
        )
        caps, pre_err = self.registry.preflight(target_harness)
        if pre_err is not None:
            return self._persist_failed_receipt(
                scope=st,
                command="takeover",
                idempotency_key=idempotency_key,
                fingerprint=fingerprint,
                actor=actor,
                target_actor=target_actor,
                error_code=pre_err.code.value,
                detail={
                    "reason": "harness_preflight_failed",
                    "target_harness": target_harness,
                    "preflight": pre_err.to_dict(),
                    "capabilities": caps.to_canonical_dict() if caps is not None else None,
                },
            )
        if self.store.get_scope(st) is None:
            return self._persist_failed_receipt(
                scope=st,
                command="takeover",
                idempotency_key=idempotency_key,
                fingerprint=fingerprint,
                actor=actor,
                target_actor=target_actor,
                error_code=ProtocolErrorCode.CONTROL_INVALID_STATE.value,
                detail={"reason": "scope_not_initialized"},
            )
        now_dt = self.ledger._now()
        now = float(self.ledger._clock())
        now_str = format_utc_rfc3339(now_dt)
        ttl = self.lease_ttl_seconds if lease_ttl_seconds is None else float(lease_ttl_seconds)
        with self.ledger._write_tx() as conn:
            replay = self._check_idempotency_conn(conn, st, idempotency_key, fingerprint)
            if replay is not None:
                return replay
            raw_row = self.store._get_scope_conn(conn, st)
            assert raw_row is not None
            row = self.store._decode_scope(raw_row)
            epoch_before = self._current_epoch(conn, st)
            command_id, _rec, recv_dt = self._insert_received_command_conn(
                conn,
                scope=st,
                command="takeover",
                idempotency_key=idempotency_key,
                fingerprint=fingerprint,
                actor=actor,
                target_actor=target_actor,
                epoch_before=epoch_before,
                detail={"reason": reason, "target_actor": target_actor, "target_harness": target_harness},
                now=now_dt,
            )
            try:
                lost_entries, committed_snap, committed_contents = self._uncommitted_and_cancel(row)
            except ProtocolError as exc:
                return self._finalize_command_conn(
                    conn,
                    command_id=command_id,
                    scope=st,
                    idempotency_key=idempotency_key,
                    command="takeover",
                    status="failed",
                    effective_seq=None,
                    epoch_before=epoch_before,
                    epoch_after=epoch_before,
                    actor=actor,
                    target_actor=target_actor,
                    degraded_mode=False,
                    lost_uncommitted_note=None,
                    lost_uncommitted=[],
                    error_code=exc.code.value,
                    detail={"reason": "workspace_snapshot_corrupt", "error": exc.to_dict()},
                    received_at=recv_dt,
                    applied_at=now_dt,
                )
            new_token = self._grant_lease_in_tx(conn, st, target_actor, now, ttl)
            epoch_after = new_token.epoch
            reconciled = self.ledger._mark_dispatched_outcome_unknown_in_tx(
                conn, st, actor=actor, epoch=epoch_after, reason="takeover", now=now_dt
            )
            new_workspace_rel = self._new_workspace_rel()
            new_workspace_path = self._workspace_path(new_workspace_rel)
            new_ws = Workspace(new_workspace_path)
            new_ws.apply_snapshot(committed_snap, self.ledger.objects, verify_contents=committed_contents)
            old_actor = row["current_actor"] or "unknown"
            new_segment = int(row["segment"]) + 1
            new_session_id = self._new_session_id(target_harness, target_actor, new_segment)
            self.store.update_scope(
                conn,
                st,
                {
                    "current_actor": target_actor,
                    "current_harness": target_harness,
                    "paused": False,
                    "workspace_rel": new_workspace_rel,
                    "session_id": new_session_id,
                    "segment": new_segment,
                    "updated_at": now_str,
                },
            )
            updated_raw = self.store._get_scope_conn(conn, st)
            assert updated_raw is not None
            updated_row = self.store._decode_scope(updated_raw)
            event_cursor = self.ledger._get_version(conn, st)
            lost_note = self._lost_note_from_entries(lost_entries, "takeover cancelled uncommitted changes")
            handoff = self._build_handoff_in_tx(
                conn,
                st,
                updated_row,
                from_actor=old_actor,
                to_actor=target_actor,
                epoch=epoch_after,
                event_cursor=event_cursor,
                degraded_mode=False,
                lost_uncommitted_note=lost_note,
                now_dt=now_dt,
            )
            handoff_ref, effective_seq, _event_id = self._store_handoff_in_tx(
                conn,
                st,
                handoff,
                actor=actor,
                epoch=epoch_after,
                control_action="takeover",
                extra_payload={
                    "command_id": command_id,
                    "reason": reason,
                    "reconciled_operations": [op.operation_id for op in reconciled],
                    "lost_uncommitted": lost_entries,
                    "target_harness_capabilities": caps.to_canonical_dict(),
                },
                now_dt=now_dt,
            )
            budget = self.ledger._read_budget(conn, st)
            pending_ops = self._pending_operations_conn(conn, st)
            detail = {
                "reason": reason,
                "from_actor": old_actor,
                "to_actor": target_actor,
                "target_harness": target_harness,
                "target_harness_capabilities": caps.to_canonical_dict(),
                "handoff_id": handoff.handoff_id,
                "handoff_ref": handoff_ref.rel_path,
                "handoff_digest": handoff_ref.digest,
                "event_cursor": handoff.event_cursor,
                "remaining_budget": handoff.remaining_budget,
                "retry_count": handoff.retry_count,
                "workspace_snapshot_ref": handoff.workspace_snapshot_ref,
                "workspace_diff_ref": handoff.workspace_diff_ref,
                "workspace_snapshot_digest": updated_row.get("committed_snapshot_digest"),
                "workspace_diff_digest": updated_row.get("committed_diff_digest"),
                "pending_operations": [op.model_dump(mode="json") for op in handoff.pending_operations],
                "reconciled_operations": [op.operation_id for op in reconciled],
                "cancelled_drafts": lost_entries,
                "session_id": new_session_id,
                "workspace_rel": new_workspace_rel,
                "workspace_dir": str(new_workspace_path),
                "budget": budget.to_dict() if budget is not None else {},
            }
            return self._finalize_command_conn(
                conn,
                command_id=command_id,
                scope=st,
                idempotency_key=idempotency_key,
                command="takeover",
                status="applied",
                effective_seq=effective_seq,
                epoch_before=epoch_before,
                epoch_after=epoch_after,
                actor=actor,
                target_actor=target_actor,
                degraded_mode=False,
                lost_uncommitted_note=lost_note,
                lost_uncommitted=lost_entries,
                error_code=None,
                detail=detail,
                received_at=recv_dt,
                applied_at=now_dt,
            )

    # ------------------------------------------------------------------
    # inject (realtime vs degraded restart)
    # ------------------------------------------------------------------

    def _hydrate_adapter_from_store(self, scope: tuple[str, str, str], session_id: str, *, harness: str, actor: str, segment: int) -> None:
        self.adapter.ensure_session(session_id, harness=harness, actor=actor, segment=segment)
        for msg in self.store.list_inject_messages(scope):
            if msg["session_id"] != session_id:
                continue
            self.adapter.restore_message(
                session_id,
                message_id=msg["message_id"],
                command_id=msg["command_id"],
                content_hash=msg["content_hash"],
                effective_seq=msg["effective_seq"],
                received_at=msg["received_at"],
                applied_at=msg["applied_at"],
            )

    def _finalize_deduped_inject_conn(
        self,
        conn: Any,
        *,
        command_id: str,
        recv_dt: dt.datetime,
        scope: tuple[str, str, str],
        idempotency_key: str,
        command: str,
        actor: str,
        target_actor: str | None,
        message_id: str,
        content_hash: str,
        epoch: int,
        now_dt: dt.datetime,
    ) -> ControlReceipt | None:
        existing = self.store.get_inject_by_message_conn(conn, scope, message_id)
        if existing is None:
            return None
        existing_detail = json.loads(existing["detail_json"])
        existing_content_hash = existing_detail.get("content_hash")
        if existing_content_hash != content_hash:
            # Same message_id with a different payload is an idempotency conflict, never a replay.
            return self._finalize_command_conn(
                conn,
                command_id=command_id,
                scope=scope,
                idempotency_key=idempotency_key,
                command=command,
                status="failed",
                effective_seq=None,
                epoch_before=epoch,
                epoch_after=epoch,
                actor=actor,
                target_actor=target_actor,
                degraded_mode=False,
                lost_uncommitted_note=None,
                lost_uncommitted=[],
                error_code=ProtocolErrorCode.IDEMPOTENCY_KEY_CONFLICT.value,
                detail={
                    "phase": "failed",
                    "reason": "message_id_content_conflict",
                    "message_id": message_id,
                    "existing_content_hash": existing_content_hash,
                    "content_hash": content_hash,
                    "duplicate_of_command_id": existing["command_id"],
                    "rejected_idempotency_key": idempotency_key,
                },
                received_at=recv_dt,
                applied_at=now_dt,
            )
        detail = {
            "phase": "applied",
            "message_id": message_id,
            "content_hash": content_hash,
            "deduplicated": True,
            "deduplicated_by_message_id": True,
            "duplicate_of_command_id": existing["command_id"],
            "effective_seq": existing["effective_seq"],
            "session_id": existing_detail.get("session_id"),
        }
        return self._finalize_command_conn(
            conn,
            command_id=command_id,
            scope=scope,
            idempotency_key=idempotency_key,
            command=command,
            status="applied",
            effective_seq=existing["effective_seq"],
            epoch_before=epoch,
            epoch_after=epoch,
            actor=actor,
            target_actor=target_actor,
            degraded_mode=bool(existing["degraded_mode"]),
            lost_uncommitted_note=existing.get("lost_uncommitted_note"),
            lost_uncommitted=json.loads(existing.get("lost_uncommitted_json") or "[]"),
            error_code=None,
            detail=detail,
            received_at=recv_dt,
            applied_at=now_dt,
        )

    def inject(
        self,
        scope: Any,
        *,
        actor: str,
        idempotency_key: str,
        message_id: str,
        message: Any,
        target_actor: str | None = None,
        lease_ttl_seconds: float | None = None,
    ) -> ControlReceipt:
        st = self._scope(scope)
        if not isinstance(message_id, str) or not message_id.strip():
            raise ProtocolError(ProtocolErrorCode.INVALID_VALUE, "message_id must be a non-empty string")
        if isinstance(message, (bytes, bytearray)):
            content_hash = sha256_prefixed(bytes(message))
            message_value: Any = bytes(message).decode("utf-8", errors="replace")
        else:
            content_hash = canonical_hash({"message": message})
            message_value = message
        fingerprint = self._fingerprint(
            "inject",
            st,
            {
                "actor": actor,
                "target_actor": target_actor,
                "message_id": message_id,
                "content_hash": content_hash,
            },
        )
        if self.store.get_scope(st) is None:
            return self._persist_failed_receipt(
                scope=st,
                command="inject",
                idempotency_key=idempotency_key,
                fingerprint=fingerprint,
                actor=actor,
                target_actor=target_actor,
                error_code=ProtocolErrorCode.CONTROL_INVALID_STATE.value,
                detail={"reason": "scope_not_initialized"},
            )
        pre_row = self._get_scope_row(st)
        now_dt = self.ledger._now()
        now = float(self.ledger._clock())
        now_str = format_utc_rfc3339(now_dt)
        ttl = self.lease_ttl_seconds if lease_ttl_seconds is None else float(lease_ttl_seconds)
        resolved_harness = pre_row["current_harness"]
        caps, pre_err = self.registry.preflight(resolved_harness)

        # Phase 1 (received) transaction for realtime injection; degraded path runs fully below.
        realtime_ctx: dict[str, Any] | None = None
        if caps.supports_realtime_inject:
          with self.ledger._write_tx() as conn:
            replay = self._check_idempotency_conn(conn, st, idempotency_key, fingerprint)
            if replay is not None:
                return replay
            raw_row = self.store._get_scope_conn(conn, st)
            assert raw_row is not None
            row = self.store._decode_scope(raw_row)
            epoch = self._current_epoch(conn, st)
            command_id, _rec, recv_dt = self._insert_received_command_conn(
                conn,
                scope=st,
                command="inject",
                idempotency_key=idempotency_key,
                fingerprint=fingerprint,
                actor=actor,
                target_actor=target_actor,
                epoch_before=epoch,
                detail={"phase": "received", "message_id": message_id, "content_hash": content_hash},
                message_id=message_id,
                now=now_dt,
            )
            if row["paused"]:
                return self._finalize_command_conn(
                    conn,
                    command_id=command_id,
                    scope=st,
                    idempotency_key=idempotency_key,
                    command="inject",
                    status="failed",
                    effective_seq=None,
                    epoch_before=epoch,
                    epoch_after=epoch,
                    actor=actor,
                    target_actor=target_actor,
                    degraded_mode=False,
                    lost_uncommitted_note=None,
                    lost_uncommitted=[],
                    error_code=ProtocolErrorCode.CONTROL_INVALID_STATE.value,
                    detail={"reason": "scope_paused", "message_id": message_id},
                    received_at=recv_dt,
                    applied_at=now_dt,
                )
            resolved_target = target_actor or row["current_actor"]
            if resolved_target != row["current_actor"]:
                return self._finalize_command_conn(
                    conn,
                    command_id=command_id,
                    scope=st,
                    idempotency_key=idempotency_key,
                    command="inject",
                    status="failed",
                    effective_seq=None,
                    epoch_before=epoch,
                    epoch_after=epoch,
                    actor=actor,
                    target_actor=target_actor,
                    degraded_mode=False,
                    lost_uncommitted_note=None,
                    lost_uncommitted=[],
                    error_code=ProtocolErrorCode.CONTROL_INVALID_STATE.value,
                    detail={
                        "reason": "target_actor_not_active_writer",
                        "target_actor": resolved_target,
                        "active_writer": row["current_actor"],
                    },
                    received_at=recv_dt,
                    applied_at=now_dt,
                )
            if pre_err is not None:
                return self._finalize_command_conn(
                    conn,
                    command_id=command_id,
                    scope=st,
                    idempotency_key=idempotency_key,
                    command="inject",
                    status="failed",
                    effective_seq=None,
                    epoch_before=epoch,
                    epoch_after=epoch,
                    actor=actor,
                    target_actor=resolved_target,
                    degraded_mode=False,
                    lost_uncommitted_note=None,
                    lost_uncommitted=[],
                    error_code=pre_err.code.value,
                    detail={"reason": "harness_preflight_failed", "preflight": pre_err.to_dict()},
                    received_at=recv_dt,
                    applied_at=now_dt,
                )
            dedup_receipt = self._finalize_deduped_inject_conn(
                conn,
                command_id=command_id,
                recv_dt=recv_dt,
                scope=st,
                idempotency_key=idempotency_key,
                command="inject",
                actor=actor,
                target_actor=resolved_target,
                message_id=message_id,
                content_hash=content_hash,
                epoch=epoch,
                now_dt=now_dt,
            )
            if dedup_receipt is not None:
                return dedup_receipt

            if caps.supports_realtime_inject:
                current_version = self.ledger._get_version(conn, st)
                req_commit = self.ledger._append_control_event_in_tx(
                    conn,
                    st,
                    actor=actor,
                    epoch=epoch,
                    kind="intervention_requested",
                    idempotency_key=f"control-inject-request:{command_id}",
                    payload={
                        "control_action": "inject_request",
                        "command_id": command_id,
                        "message_id": message_id,
                        "message": message_value,
                        "content_hash": content_hash,
                        "actor": actor,
                        "target_actor": resolved_target,
                        "harness": row["current_harness"],
                        "session_id": row["session_id"],
                        "degraded_mode": False,
                    },
                    expected_version=current_version,
                    now=now_dt,
                )
                realtime_ctx = {
                    "command_id": command_id,
                    "idempotency_key": idempotency_key,
                    "actor": actor,
                    "target_actor": resolved_target,
                    "message_id": message_id,
                    "content_hash": content_hash,
                    "message": message_value,
                    "epoch": epoch,
                    "epoch_before": epoch,
                    "session_id": row["session_id"],
                    "harness": row["current_harness"],
                    "current_actor": row["current_actor"],
                    "segment": int(row["segment"]),
                    "request_seq": req_commit.event.seq,
                    "recv_dt": recv_dt,
                    "degraded": False,
                }
                # continue after committing phase-1 receipt transition
            else:
                # Degraded path handled fully inside this transaction below.
                realtime_ctx = None

        if realtime_ctx is not None:
            session_id = realtime_ctx["session_id"]
            self._hydrate_adapter_from_store(
                st,
                session_id,
                harness=realtime_ctx["harness"],
                actor=realtime_ctx["current_actor"],
                segment=realtime_ctx["segment"],
            )
            try:
                ack = self.adapter.deliver_inject(
                    session_id,
                    message_id=message_id,
                    command_id=realtime_ctx["command_id"],
                    content_hash=content_hash,
                )
            except ProtocolError as exc:
                with self.ledger._write_tx() as conn:
                    return self._finalize_command_conn(
                        conn,
                        command_id=realtime_ctx["command_id"],
                        scope=st,
                        idempotency_key=idempotency_key,
                        command="inject",
                        status="failed",
                        effective_seq=None,
                        epoch_before=realtime_ctx["epoch_before"],
                        epoch_after=realtime_ctx["epoch_before"],
                        actor=actor,
                        target_actor=realtime_ctx["target_actor"],
                        degraded_mode=False,
                        lost_uncommitted_note=None,
                        lost_uncommitted=[],
                        error_code=exc.code.value,
                        detail={
                            "reason": "realtime_delivery_failed",
                            "error": exc.to_dict(),
                            "message_id": message_id,
                            "request_seq": realtime_ctx["request_seq"],
                        },
                        received_at=realtime_ctx["recv_dt"],
                        applied_at=self.ledger._now(),
                    )
            with self.ledger._write_tx() as conn:
                cur_version = self.ledger._get_version(conn, st)
                if ack.get("deduplicated"):
                    return self._finalize_command_conn(
                        conn,
                        command_id=realtime_ctx["command_id"],
                        scope=st,
                        idempotency_key=idempotency_key,
                        command="inject",
                        status="applied",
                        effective_seq=ack.get("effective_seq"),
                        epoch_before=realtime_ctx["epoch_before"],
                        epoch_after=realtime_ctx["epoch_before"],
                        actor=actor,
                        target_actor=realtime_ctx["target_actor"],
                        degraded_mode=False,
                        lost_uncommitted_note=None,
                        lost_uncommitted=[],
                        error_code=None,
                        detail={
                            "phase": "applied",
                            "message_id": message_id,
                            "content_hash": content_hash,
                            "deduplicated": True,
                            "deduplicated_by_message_id": True,
                            "duplicate_of_command_id": ack.get("duplicate_of_command_id"),
                            "effective_seq": ack.get("effective_seq"),
                            "session_id": session_id,
                            "request_seq": realtime_ctx["request_seq"],
                        },
                        received_at=realtime_ctx["recv_dt"],
                        applied_at=self.ledger._now(),
                    )
                applied_dt = self.ledger._now()
                applied_str = format_utc_rfc3339(applied_dt)
                apply_commit = self.ledger._append_control_event_in_tx(
                    conn,
                    st,
                    actor=actor,
                    epoch=realtime_ctx["epoch"],
                    kind="intervention_applied",
                    idempotency_key=f"control-inject-applied:{realtime_ctx['command_id']}",
                    payload={
                        "control_action": "inject_applied",
                        "command_id": realtime_ctx["command_id"],
                        "message_id": message_id,
                        "content_hash": content_hash,
                        "actor": actor,
                        "target_actor": realtime_ctx["target_actor"],
                        "harness": realtime_ctx["harness"],
                        "session_id": session_id,
                        "request_seq": realtime_ctx["request_seq"],
                        "effective_seq_hint": cur_version + 1,
                        "degraded_mode": False,
                    },
                    expected_version=cur_version,
                    now=applied_dt,
                )
                effective_seq = apply_commit.event.seq
                self.store.insert_inject_message_conn(
                    conn,
                    scope=st,
                    session_id=session_id,
                    message_id=message_id,
                    command_id=realtime_ctx["command_id"],
                    content_hash=content_hash,
                    delivered=True,
                    received_at=format_utc_rfc3339(realtime_ctx["recv_dt"]),
                    applied_at=applied_str,
                    effective_seq=effective_seq,
                )
                self.adapter.acknowledge_message(session_id, message_id, effective_seq=effective_seq)
                return self._finalize_command_conn(
                    conn,
                    command_id=realtime_ctx["command_id"],
                    scope=st,
                    idempotency_key=idempotency_key,
                    command="inject",
                    status="applied",
                    effective_seq=effective_seq,
                    epoch_before=realtime_ctx["epoch_before"],
                    epoch_after=realtime_ctx["epoch_before"],
                    actor=actor,
                    target_actor=realtime_ctx["target_actor"],
                    degraded_mode=False,
                    lost_uncommitted_note=None,
                    lost_uncommitted=[],
                    error_code=None,
                    detail={
                        "phase": "applied",
                        "message_id": message_id,
                        "content_hash": content_hash,
                        "deduplicated": False,
                        "session_id": session_id,
                        "harness": realtime_ctx["harness"],
                        "request_seq": realtime_ctx["request_seq"],
                        "effective_seq": effective_seq,
                        "ack": {k: v for k, v in ack.items() if k != "received_at"},
                        "harness_capabilities": caps.to_canonical_dict(),
                    },
                    received_at=realtime_ctx["recv_dt"],
                    applied_at=applied_dt,
                )

        # Degraded path: no realtime injection; stop old session, increment epoch, new segment + Handoff.
        with self.ledger._write_tx() as conn:
            replay = self._check_idempotency_conn(conn, st, idempotency_key, fingerprint)
            if replay is not None:
                return replay
            raw_row = self.store._get_scope_conn(conn, st)
            assert raw_row is not None
            row = self.store._decode_scope(raw_row)
            epoch_before = self._current_epoch(conn, st)
            command_id, _rec, recv_dt = self._insert_received_command_conn(
                conn,
                scope=st,
                command="inject",
                idempotency_key=idempotency_key,
                fingerprint=fingerprint,
                actor=actor,
                target_actor=target_actor,
                epoch_before=epoch_before,
                detail={"phase": "received", "message_id": message_id, "content_hash": content_hash},
                message_id=message_id,
                now=now_dt,
            )
            if row["paused"]:
                return self._finalize_command_conn(
                    conn,
                    command_id=command_id,
                    scope=st,
                    idempotency_key=idempotency_key,
                    command="inject",
                    status="failed",
                    effective_seq=None,
                    epoch_before=epoch_before,
                    epoch_after=epoch_before,
                    actor=actor,
                    target_actor=target_actor,
                    degraded_mode=False,
                    lost_uncommitted_note=None,
                    lost_uncommitted=[],
                    error_code=ProtocolErrorCode.CONTROL_INVALID_STATE.value,
                    detail={"reason": "scope_paused", "message_id": message_id},
                    received_at=recv_dt,
                    applied_at=now_dt,
                )
            resolved_target = target_actor or row["current_actor"]
            if resolved_target != row["current_actor"]:
                return self._finalize_command_conn(
                    conn,
                    command_id=command_id,
                    scope=st,
                    idempotency_key=idempotency_key,
                    command="inject",
                    status="failed",
                    effective_seq=None,
                    epoch_before=epoch_before,
                    epoch_after=epoch_before,
                    actor=actor,
                    target_actor=target_actor,
                    degraded_mode=False,
                    lost_uncommitted_note=None,
                    lost_uncommitted=[],
                    error_code=ProtocolErrorCode.CONTROL_INVALID_STATE.value,
                    detail={"reason": "target_actor_not_active_writer"},
                    received_at=recv_dt,
                    applied_at=now_dt,
                )
            if pre_err is not None:
                return self._finalize_command_conn(
                    conn,
                    command_id=command_id,
                    scope=st,
                    idempotency_key=idempotency_key,
                    command="inject",
                    status="failed",
                    effective_seq=None,
                    epoch_before=epoch_before,
                    epoch_after=epoch_before,
                    actor=actor,
                    target_actor=resolved_target,
                    degraded_mode=False,
                    lost_uncommitted_note=None,
                    lost_uncommitted=[],
                    error_code=pre_err.code.value,
                    detail={"reason": "harness_preflight_failed", "preflight": pre_err.to_dict()},
                    received_at=recv_dt,
                    applied_at=now_dt,
                )
            dedup_receipt = self._finalize_deduped_inject_conn(
                conn,
                command_id=command_id,
                recv_dt=recv_dt,
                scope=st,
                idempotency_key=idempotency_key,
                command="inject",
                actor=actor,
                target_actor=resolved_target,
                message_id=message_id,
                content_hash=content_hash,
                epoch=epoch_before,
                now_dt=now_dt,
            )
            if dedup_receipt is not None:
                return dedup_receipt

            request_commit = self.ledger._append_control_event_in_tx(
                conn,
                st,
                actor=actor,
                epoch=epoch_before,
                kind="intervention_requested",
                idempotency_key=f"control-inject-request:{command_id}",
                payload={
                    "control_action": "inject_degraded_request",
                    "command_id": command_id,
                    "message_id": message_id,
                    "message": message_value,
                    "content_hash": content_hash,
                    "actor": actor,
                    "target_actor": resolved_target,
                    "harness": row["current_harness"],
                    "session_id": row["session_id"],
                    "degraded_mode": True,
                    "degraded_reason": "harness_lacks_realtime_inject",
                },
                expected_version=self.ledger._get_version(conn, st),
                now=now_dt,
            )
            try:
                lost_entries, committed_snap, committed_contents = self._uncommitted_and_cancel(row)
            except ProtocolError as exc:
                return self._finalize_command_conn(
                    conn,
                    command_id=command_id,
                    scope=st,
                    idempotency_key=idempotency_key,
                    command="inject",
                    status="failed",
                    effective_seq=None,
                    epoch_before=epoch_before,
                    epoch_after=epoch_before,
                    actor=actor,
                    target_actor=resolved_target,
                    degraded_mode=True,
                    lost_uncommitted_note=None,
                    lost_uncommitted=[],
                    error_code=exc.code.value,
                    detail={"reason": "workspace_snapshot_corrupt", "error": exc.to_dict()},
                    received_at=recv_dt,
                    applied_at=now_dt,
                )
            old_session_id = row["session_id"]
            new_token = self._grant_lease_in_tx(conn, st, resolved_target, now, ttl)
            epoch_after = new_token.epoch
            reconciled = self.ledger._mark_dispatched_outcome_unknown_in_tx(
                conn, st, actor=actor, epoch=epoch_after, reason="inject_degraded", now=now_dt
            )
            new_workspace_rel = self._new_workspace_rel()
            new_workspace_path = self._workspace_path(new_workspace_rel)
            new_ws = Workspace(new_workspace_path)
            new_ws.apply_snapshot(committed_snap, self.ledger.objects, verify_contents=committed_contents)
            new_segment = int(row["segment"]) + 1
            new_session_id = self._new_session_id(row["current_harness"], resolved_target, new_segment)
            self.store.update_scope(
                conn,
                st,
                {
                    "current_actor": resolved_target,
                    "paused": False,
                    "workspace_rel": new_workspace_rel,
                    "session_id": new_session_id,
                    "segment": new_segment,
                    "updated_at": now_str,
                },
            )
            updated_raw = self.store._get_scope_conn(conn, st)
            assert updated_raw is not None
            updated_row = self.store._decode_scope(updated_raw)
            lost_note = self._lost_note_from_entries(
                lost_entries,
                f"harness {row['current_harness']!r} lacks realtime inject; degraded restart lost uncommitted content",
            )
            if lost_note is None:
                lost_note = (
                    f"harness {row['current_harness']!r} lacks realtime inject; degraded restart opened a new "
                    "session segment; no uncommitted content was lost"
                )
            event_cursor = self.ledger._get_version(conn, st)
            handoff = self._build_handoff_in_tx(
                conn,
                st,
                updated_row,
                from_actor=row["current_actor"],
                to_actor=resolved_target,
                epoch=epoch_after,
                event_cursor=event_cursor,
                degraded_mode=True,
                lost_uncommitted_note=lost_note,
                now_dt=now_dt,
            )
            handoff_ref, handoff_seq, _event_id = self._store_handoff_in_tx(
                conn,
                st,
                handoff,
                actor=actor,
                epoch=epoch_after,
                control_action="inject_degraded_handoff",
                extra_payload={
                    "command_id": command_id,
                    "degraded_reason": "harness_lacks_realtime_inject",
                    "lost_uncommitted": lost_entries,
                    "reconciled_operations": [op.operation_id for op in reconciled],
                    "target_harness_capabilities": caps.to_canonical_dict(),
                    "request_seq": request_commit.event.seq,
                },
                now_dt=now_dt,
            )
            applied_commit = self.ledger._append_control_event_in_tx(
                conn,
                st,
                actor=actor,
                epoch=epoch_after,
                kind="intervention_applied",
                idempotency_key=f"control-inject-applied:{command_id}",
                payload={
                    "control_action": "inject_degraded_applied",
                    "command_id": command_id,
                    "message_id": message_id,
                    "content_hash": content_hash,
                    "actor": actor,
                    "target_actor": resolved_target,
                    "harness": row["current_harness"],
                    "session_id": new_session_id,
                    "old_session_id": old_session_id,
                    "handoff_id": handoff.handoff_id,
                    "handoff_ref": handoff_ref.rel_path,
                    "handoff_digest": handoff_ref.digest,
                    "epoch_before": epoch_before,
                    "epoch_after": epoch_after,
                    "degraded_mode": True,
                    "degraded_reason": "harness_lacks_realtime_inject",
                    "lost_uncommitted": lost_entries,
                    "lost_uncommitted_note": lost_note,
                    "request_seq": request_commit.event.seq,
                    "handoff_event_seq": handoff_seq,
                },
                expected_version=self.ledger._get_version(conn, st),
                now=now_dt,
            )
            effective_seq = applied_commit.event.seq
            self.store.insert_inject_message_conn(
                conn,
                scope=st,
                session_id=new_session_id,
                message_id=message_id,
                command_id=command_id,
                content_hash=content_hash,
                delivered=False,
                received_at=format_utc_rfc3339(recv_dt),
                applied_at=now_str,
                effective_seq=effective_seq,
            )
            self.adapter.stop_session(old_session_id)
            self.adapter.ensure_session(
                new_session_id,
                harness=row["current_harness"],
                actor=resolved_target,
                segment=new_segment,
            )
            budget = self.ledger._read_budget(conn, st)
            pending_ops = self._pending_operations_conn(conn, st)
            detail = {
                "phase": "applied",
                "message_id": message_id,
                "content_hash": content_hash,
                "degraded_reason": "harness_lacks_realtime_inject",
                "harness": row["current_harness"],
                "harness_capabilities": caps.to_canonical_dict(),
                "handoff_id": handoff.handoff_id,
                "handoff_ref": handoff_ref.rel_path,
                "handoff_digest": handoff_ref.digest,
                "handoff_epoch": handoff.epoch,
                "handoff_event_cursor": handoff.event_cursor,
                "old_session_id": old_session_id,
                "session_id": new_session_id,
                "segment": new_segment,
                "workspace_rel": new_workspace_rel,
                "workspace_dir": str(new_workspace_path),
                "request_seq": request_commit.event.seq,
                "effective_seq": effective_seq,
                "handoff_event_seq": handoff_seq,
                "reconciled_operations": [op.operation_id for op in reconciled],
                "pending_operations": [
                    {
                        "operation_id": op.operation_id,
                        "tool_name": op.tool_name,
                        "status": op.status,
                        "reserved_cost": op.reserved_cost,
                    }
                    for op in pending_ops
                ],
                "budget": budget.to_dict() if budget is not None else {},
                "retry_count": int(row["retry_count"]),
            }
            return self._finalize_command_conn(
                conn,
                command_id=command_id,
                scope=st,
                idempotency_key=idempotency_key,
                command="inject",
                status="applied",
                effective_seq=effective_seq,
                epoch_before=epoch_before,
                epoch_after=epoch_after,
                actor=actor,
                target_actor=resolved_target,
                degraded_mode=True,
                lost_uncommitted_note=lost_note,
                lost_uncommitted=lost_entries,
                error_code=None,
                detail=detail,
                received_at=recv_dt,
                applied_at=now_dt,
            )

    # ------------------------------------------------------------------
    # review (read-only, never takes/increments lease or epoch)
    # ------------------------------------------------------------------

    def review(
        self,
        scope: Any,
        *,
        actor: str,
        idempotency_key: str,
        reviewer: str | None = None,
        cursor: int | None = None,
    ) -> ReviewSession:
        st = self._scope(scope)
        resolved_reviewer = reviewer or actor
        fingerprint = self._fingerprint(
            "review",
            st,
            {
                "actor": actor,
                "reviewer": reviewer,
                "cursor": cursor,
            },
        )
        if self.store.get_scope(st) is None:
            receipt = self._persist_failed_receipt(
                scope=st,
                command="review",
                idempotency_key=idempotency_key,
                fingerprint=fingerprint,
                actor=actor,
                target_actor=None,
                error_code=ProtocolErrorCode.CONTROL_INVALID_STATE.value,
                detail={"reason": "scope_not_initialized"},
            )
            return ReviewSession(
                self,
                scope=st,
                reviewer=resolved_reviewer,
                session_id=f"review_{secrets.token_hex(8)}",
                event_cursor=0,
                snapshot_ref="",
                snapshot_digest="",
                epoch=0,
                receipt=receipt,
            )
        now_dt = self.ledger._now()
        with self.ledger._write_tx() as conn:
            replay = self._check_idempotency_conn(conn, st, idempotency_key, fingerprint)
            if replay is not None:
                detail = replay.detail
                return ReviewSession(
                    self,
                    scope=st,
                    reviewer=resolved_reviewer,
                    session_id=detail.get("session_id", f"review_{secrets.token_hex(8)}"),
                    event_cursor=int(detail.get("cursor", replay.effective_seq or 0)),
                    snapshot_ref=detail.get("snapshot_ref", ""),
                    snapshot_digest=detail.get("snapshot_digest", ""),
                    epoch=replay.epoch_after,
                    receipt=replay,
                )
            raw_row = self.store._get_scope_conn(conn, st)
            assert raw_row is not None
            row = self.store._decode_scope(raw_row)
            epoch = self._current_epoch(conn, st)
            current_version = self.ledger._get_version(conn, st)
            command_id, _rec, recv_dt = self._insert_received_command_conn(
                conn,
                scope=st,
                command="review",
                idempotency_key=idempotency_key,
                fingerprint=fingerprint,
                actor=actor,
                target_actor=None,
                epoch_before=epoch,
                detail={"reviewer": resolved_reviewer, "requested_cursor": cursor},
                now=now_dt,
            )
            resolved_cursor = current_version if cursor is None else cursor
            if (
                isinstance(resolved_cursor, bool)
                or not isinstance(resolved_cursor, int)
                or resolved_cursor < 0
                or resolved_cursor > current_version
            ):
                receipt = self._finalize_command_conn(
                    conn,
                    command_id=command_id,
                    scope=st,
                    idempotency_key=idempotency_key,
                    command="review",
                    status="failed",
                    effective_seq=None,
                    epoch_before=epoch,
                    epoch_after=epoch,
                    actor=actor,
                    target_actor=None,
                    degraded_mode=False,
                    lost_uncommitted_note=None,
                    lost_uncommitted=[],
                    error_code=ProtocolErrorCode.INVALID_VALUE.value,
                    detail={
                        "reason": "invalid_review_cursor",
                        "cursor": resolved_cursor,
                        "current_event_cursor": current_version,
                    },
                    received_at=recv_dt,
                    applied_at=now_dt,
                )
                return ReviewSession(
                    self,
                    scope=st,
                    reviewer=resolved_reviewer,
                    session_id=f"review_{secrets.token_hex(8)}",
                    event_cursor=resolved_cursor if isinstance(resolved_cursor, int) else 0,
                    snapshot_ref="",
                    snapshot_digest="",
                    epoch=epoch,
                    receipt=receipt,
                )
            session_id = f"review_{secrets.token_hex(8)}"
            review_snapshot_ref = row.get("committed_snapshot_ref")
            review_snapshot_digest = row.get("committed_snapshot_digest")
            if resolved_cursor < current_version:
                cp_row = conn.execute(
                    "SELECT workspace_snapshot_ref, workspace_snapshot_digest FROM control_checkpoints "
                    "WHERE experiment_id=? AND branch_id=? AND episode_id=? AND event_cursor <= ? "
                    "ORDER BY event_cursor DESC, rowid DESC LIMIT 1",
                    (*st, resolved_cursor),
                ).fetchone()
                if cp_row is not None:
                    review_snapshot_ref = cp_row["workspace_snapshot_ref"]
                    review_snapshot_digest = cp_row["workspace_snapshot_digest"]
            receipt = self._finalize_command_conn(
                conn,
                command_id=command_id,
                scope=st,
                idempotency_key=idempotency_key,
                command="review",
                status="applied",
                effective_seq=resolved_cursor,
                epoch_before=epoch,
                epoch_after=epoch,
                actor=actor,
                target_actor=None,
                degraded_mode=False,
                lost_uncommitted_note=None,
                lost_uncommitted=[],
                error_code=None,
                detail={
                    "reviewer": resolved_reviewer,
                    "session_id": session_id,
                    "cursor": resolved_cursor,
                    "event_cursor": resolved_cursor,
                    "snapshot_ref": review_snapshot_ref,
                    "snapshot_digest": review_snapshot_digest,
                    "read_only": True,
                    "lease_unchanged": True,
                    "epoch_unchanged": True,
                },
                received_at=recv_dt,
                applied_at=now_dt,
            )
        return ReviewSession(
            self,
            scope=st,
            reviewer=resolved_reviewer,
            session_id=session_id,
            event_cursor=resolved_cursor,
            snapshot_ref=review_snapshot_ref or "",
            snapshot_digest=review_snapshot_digest or "",
            epoch=epoch,
            receipt=receipt,
        )

    # ------------------------------------------------------------------
    # resume (strict identity preconditions; budget/retry never reset)
    # ------------------------------------------------------------------

    def resume(
        self,
        scope: Any,
        *,
        actor: str,
        harness: str,
        idempotency_key: str,
        identity: RunIdentity | dict[str, Any] | None = None,
        task_data_hash: str | None = None,
        task_config_hash: str | None = None,
        grading_policy_version: str | None = None,
        tool_versions: dict[str, str] | None = None,
        run_identity: str | None = None,
        lease_ttl_seconds: float | None = None,
    ) -> ControlReceipt:
        st = self._scope(scope)
        if identity is not None:
            ident_payload: dict[str, Any] = (
                identity.to_comparable_dict()
                if isinstance(identity, RunIdentity)
                else dict(identity)
            )
        else:
            ident_payload = {}
            for key, value in (
                ("task_data_hash", task_data_hash),
                ("task_config_hash", task_config_hash),
                ("grading_policy_version", grading_policy_version),
                ("tool_versions", tool_versions),
                ("run_identity", run_identity),
            ):
                if value is not None:
                    ident_payload[key] = value
        fingerprint = self._fingerprint(
            "resume",
            st,
            {"actor": actor, "harness": harness, "identity": ident_payload},
        )
        if self.store.get_scope(st) is None:
            return self._persist_failed_receipt(
                scope=st,
                command="resume",
                idempotency_key=idempotency_key,
                fingerprint=fingerprint,
                actor=actor,
                target_actor=actor,
                error_code=ProtocolErrorCode.CONTROL_INVALID_STATE.value,
                detail={"reason": "scope_not_initialized"},
            )
        caps, pre_err = self.registry.preflight(harness)
        now_dt = self.ledger._now()
        now = float(self.ledger._clock())
        now_str = format_utc_rfc3339(now_dt)
        ttl = self.lease_ttl_seconds if lease_ttl_seconds is None else float(lease_ttl_seconds)
        with self.ledger._write_tx() as conn:
            replay = self._check_idempotency_conn(conn, st, idempotency_key, fingerprint)
            if replay is not None:
                return replay
            raw_row = self.store._get_scope_conn(conn, st)
            assert raw_row is not None
            row = self.store._decode_scope(raw_row)
            epoch_before = self._current_epoch(conn, st)
            command_id, _rec, recv_dt = self._insert_received_command_conn(
                conn,
                scope=st,
                command="resume",
                idempotency_key=idempotency_key,
                fingerprint=fingerprint,
                actor=actor,
                target_actor=actor,
                epoch_before=epoch_before,
                detail={"harness": harness, "identity_check": ident_payload},
                now=now_dt,
            )
            stored_identity = {
                "task_data_hash": row["task_data_hash"],
                "task_config_hash": row["task_config_hash"],
                "grading_policy_version": row["grading_policy_version"],
                "tool_versions": row["tool_versions"],
                "run_identity": row["run_identity"],
            }
            mismatches: dict[str, Any] = {}
            checked_fields: list[str] = []
            if identity is not None:
                try:
                    candidate = identity if isinstance(identity, RunIdentity) else RunIdentity.model_validate(identity)
                except Exception as exc:
                    return self._finalize_command_conn(
                        conn,
                        command_id=command_id,
                        scope=st,
                        idempotency_key=idempotency_key,
                        command="resume",
                        status="failed",
                        effective_seq=None,
                        epoch_before=epoch_before,
                        epoch_after=epoch_before,
                        actor=actor,
                        target_actor=actor,
                        degraded_mode=False,
                        lost_uncommitted_note=None,
                        lost_uncommitted=[],
                        error_code=ProtocolErrorCode.INVALID_VALUE.value,
                        detail={"reason": "identity_invalid", "error": str(exc)},
                        received_at=recv_dt,
                        applied_at=now_dt,
                    )
                comparable = candidate.to_comparable_dict()
                for field in (
                    "task_data_hash",
                    "task_config_hash",
                    "grading_policy_version",
                    "tool_versions",
                    "run_identity",
                ):
                    checked_fields.append(field)
                    if stored_identity[field] != comparable[field]:
                        mismatches[field] = {
                            "expected": stored_identity[field],
                            "actual": comparable[field],
                        }
            else:
                for field in (
                    "task_data_hash",
                    "task_config_hash",
                    "grading_policy_version",
                    "tool_versions",
                    "run_identity",
                ):
                    if field in ident_payload:
                        checked_fields.append(field)
                        if stored_identity[field] != ident_payload[field]:
                            mismatches[field] = {
                                "expected": stored_identity[field],
                                "actual": ident_payload[field],
                            }
            if mismatches:
                return self._finalize_command_conn(
                    conn,
                    command_id=command_id,
                    scope=st,
                    idempotency_key=idempotency_key,
                    command="resume",
                    status="failed",
                    effective_seq=None,
                    epoch_before=epoch_before,
                    epoch_after=epoch_before,
                    actor=actor,
                    target_actor=actor,
                    degraded_mode=False,
                    lost_uncommitted_note=None,
                    lost_uncommitted=[],
                    error_code=ProtocolErrorCode.RESUME_PRECONDITION_MISMATCH.value,
                    detail={
                        "reason": "resume_precondition_mismatch",
                        "mismatches": mismatches,
                        "checked_fields": checked_fields,
                    },
                    received_at=recv_dt,
                    applied_at=now_dt,
                )
            if pre_err is not None:
                return self._finalize_command_conn(
                    conn,
                    command_id=command_id,
                    scope=st,
                    idempotency_key=idempotency_key,
                    command="resume",
                    status="failed",
                    effective_seq=None,
                    epoch_before=epoch_before,
                    epoch_after=epoch_before,
                    actor=actor,
                    target_actor=actor,
                    degraded_mode=False,
                    lost_uncommitted_note=None,
                    lost_uncommitted=[],
                    error_code=pre_err.code.value,
                    detail={"reason": "harness_preflight_failed", "preflight": pre_err.to_dict()},
                    received_at=recv_dt,
                    applied_at=now_dt,
                )
            lrow = self._lease_row_conn(conn, st)
            lease_active = (
                (not row["paused"])
                and lrow is not None
                and int(lrow["revoked"]) == 0
                and now < float(lrow["expires_at"])
            )
            if lease_active:
                return self._finalize_command_conn(
                    conn,
                    command_id=command_id,
                    scope=st,
                    idempotency_key=idempotency_key,
                    command="resume",
                    status="failed",
                    effective_seq=None,
                    epoch_before=epoch_before,
                    epoch_after=epoch_before,
                    actor=actor,
                    target_actor=actor,
                    degraded_mode=False,
                    lost_uncommitted_note=None,
                    lost_uncommitted=[],
                    error_code=ProtocolErrorCode.CONTROL_INVALID_STATE.value,
                    detail={"reason": "already_active_writer", "active_owner": lrow["owner"] if lrow else None},
                    received_at=recv_dt,
                    applied_at=now_dt,
                )
            try:
                committed_snap, committed_contents = verify_snapshot_ref(
                    row["committed_snapshot_ref"], self.ledger.objects
                )
            except ProtocolError as exc:
                return self._finalize_command_conn(
                    conn,
                    command_id=command_id,
                    scope=st,
                    idempotency_key=idempotency_key,
                    command="resume",
                    status="failed",
                    effective_seq=None,
                    epoch_before=epoch_before,
                    epoch_after=epoch_before,
                    actor=actor,
                    target_actor=actor,
                    degraded_mode=False,
                    lost_uncommitted_note=None,
                    lost_uncommitted=[],
                    error_code=exc.code.value,
                    detail={"reason": "committed_snapshot_corrupt", "error": exc.to_dict()},
                    received_at=recv_dt,
                    applied_at=now_dt,
                )
            new_token = self._grant_lease_in_tx(conn, st, actor, now, ttl)
            epoch_after = new_token.epoch
            new_workspace_rel = self._new_workspace_rel()
            new_workspace_path = self._workspace_path(new_workspace_rel)
            new_ws = Workspace(new_workspace_path)
            new_ws.apply_snapshot(committed_snap, self.ledger.objects, verify_contents=committed_contents)
            new_segment = int(row["segment"]) + 1
            new_session_id = self._new_session_id(harness, actor, new_segment)
            self.store.update_scope(
                conn,
                st,
                {
                    "current_actor": actor,
                    "current_harness": harness,
                    "paused": False,
                    "workspace_rel": new_workspace_rel,
                    "session_id": new_session_id,
                    "segment": new_segment,
                    "updated_at": now_str,
                },
            )
            state = self._control_state_from_row(row)
            current_version = self.ledger._get_version(conn, st)
            commit = self.ledger._append_control_event_in_tx(
                conn,
                st,
                actor=actor,
                epoch=epoch_after,
                kind="intervention_applied",
                idempotency_key=f"control-resume:{command_id}",
                payload={
                    "control_action": "resume",
                    "command_id": command_id,
                    "actor": actor,
                    "harness": harness,
                    "epoch_before": epoch_before,
                    "epoch_after": epoch_after,
                    "identity_verified": True,
                    "checked_fields": checked_fields,
                    "control_state": state,
                    "session_id": new_session_id,
                    "workspace_rel": new_workspace_rel,
                    "workspace_snapshot_ref": row["committed_snapshot_ref"],
                    "workspace_snapshot_digest": row["committed_snapshot_digest"],
                },
                expected_version=current_version,
                now=now_dt,
            )
            budget = self.ledger._read_budget(conn, st)
            pending_ops = self._pending_operations_conn(conn, st)
            detail = {
                "reason": "resumed",
                "harness": harness,
                "harness_capabilities": caps.to_canonical_dict(),
                "identity_verified": True,
                "checked_fields": checked_fields,
                "mismatches": {},
                "session_id": new_session_id,
                "workspace_rel": new_workspace_rel,
                "workspace_dir": str(new_workspace_path),
                "workspace_snapshot_ref": row["committed_snapshot_ref"],
                "workspace_snapshot_digest": row["committed_snapshot_digest"],
                "budget": budget.to_dict() if budget is not None else {},
                "remaining_budget": budget.available if budget is not None else 0,
                "spent_budget": budget.spent if budget is not None else 0,
                "reserved_budget": budget.reserved if budget is not None else 0,
                "retry_count": int(row["retry_count"]),
                "pending_operations": [
                    {
                        "operation_id": op.operation_id,
                        "tool_name": op.tool_name,
                        "status": op.status,
                        "reserved_cost": op.reserved_cost,
                    }
                    for op in pending_ops
                ],
            }
            return self._finalize_command_conn(
                conn,
                command_id=command_id,
                scope=st,
                idempotency_key=idempotency_key,
                command="resume",
                status="applied",
                effective_seq=commit.event.seq,
                epoch_before=epoch_before,
                epoch_after=epoch_after,
                actor=actor,
                target_actor=actor,
                degraded_mode=False,
                lost_uncommitted_note=None,
                lost_uncommitted=[],
                error_code=None,
                detail=detail,
                received_at=recv_dt,
                applied_at=now_dt,
            )

    # ------------------------------------------------------------------
    # fork (branch isolation from event cursor)
    # ------------------------------------------------------------------

    def fork(
        self,
        scope: Any,
        *,
        actor: str,
        new_branch_id: str,
        cursor: int,
        idempotency_key: str,
        new_actor: str | None = None,
        harness: str | None = None,
        lease_ttl_seconds: float | None = None,
    ) -> ControlReceipt:
        st = self._scope(scope)
        resolved_new_actor = new_actor or actor
        fingerprint = self._fingerprint(
            "fork",
            st,
            {
                "actor": actor,
                "new_branch_id": new_branch_id,
                "cursor": cursor,
                "new_actor": new_actor,
                "harness": harness,
            },
        )
        existing_cmd = self.store.get_command_by_key(st, idempotency_key)
        if existing_cmd is not None:
            if existing_cmd["request_fingerprint"] != fingerprint:
                raise ProtocolError(
                    ProtocolErrorCode.IDEMPOTENCY_KEY_CONFLICT,
                    f"Control idempotency key {idempotency_key!r} reused with different parameters",
                )
            return self._decode_receipt_row(existing_cmd)
        if self.store.get_scope(st) is None:
            return self._persist_failed_receipt(
                scope=st,
                command="fork",
                idempotency_key=idempotency_key,
                fingerprint=fingerprint,
                actor=actor,
                target_actor=resolved_new_actor,
                error_code=ProtocolErrorCode.CONTROL_INVALID_STATE.value,
                detail={"reason": "scope_not_initialized"},
            )
        row = self._get_scope_row(st)
        if not isinstance(new_branch_id, str) or not new_branch_id.strip():
            return self._persist_failed_receipt(
                scope=st,
                command="fork",
                idempotency_key=idempotency_key,
                fingerprint=fingerprint,
                actor=actor,
                target_actor=resolved_new_actor,
                error_code=ProtocolErrorCode.INVALID_VALUE.value,
                detail={"reason": "invalid_new_branch_id"},
            )
        new_scope = (st[0], new_branch_id, st[2])
        source_version = self.ledger.get_scope_version(st)
        if new_branch_id == st[1] or self.store.get_scope(new_scope) is not None or self.ledger.get_scope_version(new_scope) != 0:
            return self._persist_failed_receipt(
                scope=st,
                command="fork",
                idempotency_key=idempotency_key,
                fingerprint=fingerprint,
                actor=actor,
                target_actor=resolved_new_actor,
                error_code=ProtocolErrorCode.CONTROL_INVALID_STATE.value,
                detail={"reason": "branch_already_exists", "new_branch_id": new_branch_id},
            )
        if isinstance(cursor, bool) or not isinstance(cursor, int) or cursor < 0 or cursor > source_version:
            return self._persist_failed_receipt(
                scope=st,
                command="fork",
                idempotency_key=idempotency_key,
                fingerprint=fingerprint,
                actor=actor,
                target_actor=resolved_new_actor,
                error_code=ProtocolErrorCode.INVALID_VALUE.value,
                detail={
                    "reason": "invalid_fork_cursor",
                    "cursor": cursor,
                    "current_event_cursor": source_version,
                },
            )
        new_harness = harness or row["current_harness"]
        caps, pre_err = self.registry.preflight(new_harness)
        if pre_err is not None:
            return self._persist_failed_receipt(
                scope=st,
                command="fork",
                idempotency_key=idempotency_key,
                fingerprint=fingerprint,
                actor=actor,
                target_actor=resolved_new_actor,
                error_code=pre_err.code.value,
                detail={"reason": "harness_preflight_failed", "preflight": pre_err.to_dict()},
            )

        # Reconstruct committed state at the requested event cursor.
        source_events = [ev for ev in self.ledger.get_events(st) if ev.seq <= cursor]
        budget_snap: dict[str, Any] | None = None
        state_snap: dict[str, Any] | None = None
        op_snapshots: dict[str, dict[str, Any]] = {}
        for ev in source_events:
            p = ev.payload or {}
            if isinstance(p.get("budget"), dict):
                budget_snap = dict(p["budget"])
            if isinstance(p.get("control_state"), dict):
                state_snap = dict(p["control_state"])
            if isinstance(p.get("operation"), dict) and isinstance(p["operation"].get("operation_id"), str):
                op_snapshots[p["operation"]["operation_id"]] = dict(p["operation"])
        if budget_snap is None:
            budget_snap = {"initial": int(row["initial_budget"]), "spent": 0, "reserved": 0}
        if state_snap is None:
            state_snap = {
                "active_evidence_ids": [],
                "pending_recheck_ids": [],
                "sealed_decision_ids": [],
                "retry_count": 0,
            }
        budget_initial = int(budget_snap["initial"])
        budget_spent = int(budget_snap["spent"])
        budget_reserved = int(budget_snap["reserved"])
        budget_available = budget_initial - budget_spent - budget_reserved
        if budget_available < 0:
            budget_available = 0
        pending_op_records: list[OperationRecord] = []
        for op_id in sorted(op_snapshots):
            snap = op_snapshots[op_id]
            if snap.get("status") not in ("dispatched", "outcome_unknown"):
                continue
            pending_op_records.append(OperationRecord.from_dict(snap))
        inherited_pending_cost = sum(op.cost for op in pending_op_records)

        # Select the latest consistent checkpoint at or before cursor.
        now_dt = self.ledger._now()
        now = float(self.ledger._clock())
        now_str = format_utc_rfc3339(now_dt)
        checkpoints = self.store.list_checkpoints(st, max_cursor=cursor)
        source_snap: WorkspaceSnapshot | None = None
        source_contents: dict[str, bytes] = {}
        source_checkpoint: dict[str, Any] | None = None
        for cp in checkpoints:
            try:
                s, c = verify_snapshot_ref(cp["workspace_snapshot_ref"], self.ledger.objects)
                source_snap, source_contents, source_checkpoint = s, c, cp
                break
            except ProtocolError:
                continue
        if source_snap is None:
            if checkpoints:
                base_ref = row.get("baseline_snapshot_ref")
                if base_ref:
                    try:
                        source_snap, source_contents = verify_snapshot_ref(base_ref, self.ledger.objects)
                    except ProtocolError as exc:
                        return self._persist_failed_receipt(
                            scope=st,
                            command="fork",
                            idempotency_key=idempotency_key,
                            fingerprint=fingerprint,
                            actor=actor,
                            target_actor=resolved_new_actor,
                            error_code=exc.code.value,
                            detail={"reason": "fork_snapshot_corrupt", "error": exc.to_dict()},
                        )
                else:
                    return self._persist_failed_receipt(
                        scope=st,
                        command="fork",
                        idempotency_key=idempotency_key,
                        fingerprint=fingerprint,
                        actor=actor,
                        target_actor=resolved_new_actor,
                        error_code=ProtocolErrorCode.WORKSPACE_SNAPSHOT_CORRUPT.value,
                        detail={"reason": "fork_snapshot_corrupt"},
                    )
            else:
                source_snap, source_contents = snapshot_from_files({}, self.ledger.objects, created_at=now_dt)

        ttl = self.lease_ttl_seconds if lease_ttl_seconds is None else float(lease_ttl_seconds)
        new_workspace_rel = self._new_workspace_rel()
        new_workspace_path = self._workspace_path(new_workspace_rel)
        new_ws = Workspace(new_workspace_path)
        new_ws.apply_snapshot(source_snap, self.ledger.objects, verify_contents=source_contents)

        try:
            target_lease = self.ledger.acquire_lease(
                new_scope[0], new_scope[1], new_scope[2], resolved_new_actor, ttl_seconds=ttl
            )
            target_token = target_lease.to_token()
            fork_budget_amount = budget_available + inherited_pending_cost
            self.ledger.initialize_budget(
                target_token,
                amount=fork_budget_amount,
                idempotency_key=f"control-fork-budget:{st[0]}:{new_branch_id}:{st[2]}",
                expected_version=0,
            )
            cloned_ops: list[dict[str, Any]] = []
            for op_rec in pending_op_records:
                status = "outcome_unknown" if op_rec.status == "outcome_unknown" else "dispatched"
                expected_version = self.ledger.get_scope_version(new_scope)
                imported = self.ledger.fork_import_operation(
                    target_token,
                    source_operation=op_rec,
                    status=status,
                    idempotency_key=f"control-fork-op:{st[1]}:{cursor}:{op_rec.operation_id}",
                    expected_version=expected_version,
                    fork_note=f"forked from {st[1]}@{cursor}",
                )
                cloned_ops.append(
                    {
                        "operation_id": imported.operation.operation_id if imported.operation else op_rec.operation_id,
                        "tool_name": op_rec.tool_name,
                        "status": status,
                        "reserved_cost": op_rec.cost,
                    }
                )
            new_snap, new_contents = new_ws.snapshot(self.ledger.objects, created_at=now_dt)
            new_snap_bytes = _canonical_bytes(new_snap)
            new_snap_ref = self.ledger.objects.ref_for_bytes(new_snap_bytes)
            new_diff = compute_diff(
                new_snap,
                new_snap,
                from_digest=new_snap_ref.digest,
                to_digest=new_snap_ref.digest,
                created_at=now_dt,
            )
            new_diff_bytes = _canonical_bytes(new_diff)
            new_diff_ref = self.ledger.objects.ref_for_bytes(new_diff_bytes)
            new_payloads: list[bytes] = [new_contents[k] for k in sorted(new_contents)] + [
                new_snap_bytes,
                new_diff_bytes,
            ]
            new_segment = 1
            new_session_id = self._new_session_id(new_harness, resolved_new_actor, new_segment)
            inherited_state = {
                "active_evidence_ids": list(state_snap.get("active_evidence_ids", [])),
                "pending_recheck_ids": list(state_snap.get("pending_recheck_ids", [])),
                "sealed_decision_ids": list(state_snap.get("sealed_decision_ids", [])),
                "retry_count": int(state_snap.get("retry_count", 0)),
            }
            checkpoint_id = f"ckpt_{secrets.token_hex(12)}"
            with self.ledger._write_tx() as conn:
                if self.store._get_scope_conn(conn, new_scope) is not None:
                    raise ProtocolError(ProtocolErrorCode.CONTROL_INVALID_STATE, "Target branch already exists")
                current_version = self.ledger._get_version(conn, new_scope)
                commit = self.ledger._append_control_event_in_tx(
                    conn,
                    new_scope,
                    actor=resolved_new_actor,
                    epoch=target_token.epoch,
                    kind="stage_sealed",
                    idempotency_key=f"control-fork-init:{st[0]}:{new_branch_id}:{st[2]}",
                    payload={
                        "control_action": "scope_forked",
                        "parent_scope": list(st),
                        "parent_branch_id": st[1],
                        "fork_cursor": cursor,
                        "goal": row["goal"],
                        "harness": new_harness,
                        "actor": resolved_new_actor,
                        "control_state": inherited_state,
                        "inherited_budget": {
                            "initial": budget_initial,
                            "spent": budget_spent,
                            "reserved": budget_reserved,
                            "available": budget_available,
                        },
                        "fork_budget_initial": fork_budget_amount,
                        "inherited_pending_operations": cloned_ops,
                        "workspace_snapshot_ref": new_snap_ref.rel_path,
                        "workspace_snapshot_digest": new_snap_ref.digest,
                        "workspace_diff_ref": new_diff_ref.rel_path,
                        "workspace_diff_digest": new_diff_ref.digest,
                    },
                    expected_version=current_version,
                    object_payloads=tuple(new_payloads),
                    now=now_dt,
                )
                self.store.insert_scope(
                    conn,
                    new_scope,
                    {
                        "goal": row["goal"],
                        "current_actor": resolved_new_actor,
                        "current_harness": new_harness,
                        "paused": False,
                        "retry_count": inherited_state["retry_count"],
                        "task_data_hash": row["task_data_hash"],
                        "task_config_hash": row["task_config_hash"],
                        "grading_policy_version": row["grading_policy_version"],
                        "tool_versions": row["tool_versions"],
                        "run_identity": row["run_identity"],
                        "active_evidence_ids": inherited_state["active_evidence_ids"],
                        "pending_recheck_ids": inherited_state["pending_recheck_ids"],
                        "sealed_decision_ids": inherited_state["sealed_decision_ids"],
                        "parent_branch_id": st[1],
                        "fork_cursor": cursor,
                        "workspace_rel": new_workspace_rel,
                        "session_id": new_session_id,
                        "segment": new_segment,
                        "baseline_snapshot_ref": new_snap_ref.rel_path,
                        "baseline_snapshot_digest": new_snap_ref.digest,
                        "committed_snapshot_ref": new_snap_ref.rel_path,
                        "committed_snapshot_digest": new_snap_ref.digest,
                        "committed_diff_ref": new_diff_ref.rel_path,
                        "committed_diff_digest": new_diff_ref.digest,
                        "initial_budget": fork_budget_amount,
                        "created_at": now_str,
                        "updated_at": now_str,
                    },
                )
                self.store.insert_checkpoint_conn(
                    conn,
                    checkpoint_id=checkpoint_id,
                    scope=new_scope,
                    event_cursor=commit.event.seq,
                    snapshot_ref=new_snap_ref.rel_path,
                    snapshot_digest=new_snap_ref.digest,
                    state=inherited_state,
                    note=f"fork from {st[1]}@{cursor}",
                    created_at=now_str,
                )
            new_branch_event_cursor = self.ledger.get_scope_version(new_scope)
        except ProtocolError as exc:
            return self._persist_failed_receipt(
                scope=st,
                command="fork",
                idempotency_key=idempotency_key,
                fingerprint=fingerprint,
                actor=actor,
                target_actor=resolved_new_actor,
                error_code=exc.code.value,
                detail={"reason": "fork_creation_failed", "error": exc.to_dict()},
            )

        with self.ledger._write_tx() as conn:
            replay = self._check_idempotency_conn(conn, st, idempotency_key, fingerprint)
            if replay is not None:
                return replay
            epoch_before = self._current_epoch(conn, st)
            command_id, _rec, recv_dt = self._insert_received_command_conn(
                conn,
                scope=st,
                command="fork",
                idempotency_key=idempotency_key,
                fingerprint=fingerprint,
                actor=actor,
                target_actor=resolved_new_actor,
                epoch_before=epoch_before,
                detail={"new_branch_id": new_branch_id, "cursor": cursor},
                now=now_dt,
            )
            detail = {
                "new_branch_id": new_branch_id,
                "new_scope": list(new_scope),
                "fork_cursor": cursor,
                "source_event_cursor": source_version,
                "inherited_budget": {
                    "initial": budget_initial,
                    "spent": budget_spent,
                    "reserved": budget_reserved,
                    "available": budget_available,
                    "remaining": budget_available,
                },
                "fork_budget_initial": fork_budget_amount,
                "inherited_retry_count": inherited_state["retry_count"],
                "inherited_control_state": inherited_state,
                "inherited_pending_operations": cloned_ops,
                "new_branch_epoch": target_token.epoch,
                "new_branch_event_cursor": new_branch_event_cursor,
                "new_branch_snapshot_ref": new_snap_ref.rel_path,
                "new_branch_snapshot_digest": new_snap_ref.digest,
                "new_branch_diff_ref": new_diff_ref.rel_path,
                "new_branch_checkpoint_id": checkpoint_id,
                "new_branch_session_id": new_session_id,
                "new_branch_workspace_rel": new_workspace_rel,
                "new_branch_workspace_dir": str(new_workspace_path),
                "source_checkpoint_id": source_checkpoint["checkpoint_id"] if source_checkpoint else None,
                "harness": new_harness,
                "harness_capabilities": caps.to_canonical_dict(),
            }
            return self._finalize_command_conn(
                conn,
                command_id=command_id,
                scope=st,
                idempotency_key=idempotency_key,
                command="fork",
                status="applied",
                effective_seq=source_version,
                epoch_before=epoch_before,
                epoch_after=epoch_before,
                actor=actor,
                target_actor=resolved_new_actor,
                degraded_mode=False,
                lost_uncommitted_note=None,
                lost_uncommitted=[],
                error_code=None,
                detail=detail,
                received_at=recv_dt,
                applied_at=now_dt,
            )

    # ------------------------------------------------------------------
    # Handoff loading and corruption fallback recovery
    # ------------------------------------------------------------------

    def load_handoff(self, handoff_id: str, *, scope: Any = None) -> Handoff:
        row = self.store.get_handoff(handoff_id)
        if row is None:
            raise ProtocolError(
                ProtocolErrorCode.HANDOFF_CORRUPT,
                f"Handoff {handoff_id!r} does not exist",
                details={"handoff_id": handoff_id},
            )
        if scope is not None:
            st = self._scope(scope)
            if (row.get("experiment_id"), row.get("branch_id"), row.get("episode_id")) != st:
                raise ProtocolError(
                    ProtocolErrorCode.HANDOFF_CORRUPT,
                    f"Handoff {handoff_id!r} does not belong to target scope",
                    details={
                        "handoff_id": handoff_id,
                        "target_scope": list(st),
                        "handoff_scope": [
                            row.get("experiment_id"),
                            row.get("branch_id"),
                            row.get("episode_id"),
                        ],
                    },
                )
        try:
            raw_bytes = self.ledger.objects.get_bytes(row["object_digest"])
        except ProtocolError as exc:
            raise ProtocolError(
                ProtocolErrorCode.HANDOFF_CORRUPT,
                f"Handoff object missing or hash-corrupt: {exc.code.value}",
                details={
                    "handoff_id": handoff_id,
                    "object_digest": row["object_digest"],
                    "cause": exc.to_dict(),
                },
            ) from exc
        try:
            raw = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProtocolError(
                ProtocolErrorCode.HANDOFF_CORRUPT,
                f"Handoff object JSON is corrupt: {exc}",
                details={"handoff_id": handoff_id},
            ) from exc
        if not isinstance(raw, dict):
            raise ProtocolError(
                ProtocolErrorCode.HANDOFF_CORRUPT,
                "Handoff object JSON must be an object",
                details={"handoff_id": handoff_id},
            )
        try:
            handoff = validate_handoff_model(raw)
        except ProtocolError as exc:
            raise ProtocolError(
                ProtocolErrorCode.HANDOFF_CORRUPT,
                f"Handoff object schema validation failed: {exc.message}",
                details={"handoff_id": handoff_id, "cause": exc.to_dict()},
            ) from exc
        if handoff.handoff_id != handoff_id:
            raise ProtocolError(
                ProtocolErrorCode.HANDOFF_CORRUPT,
                "Handoff object id does not match stored record",
                details={"handoff_id": handoff_id, "object_handoff_id": handoff.handoff_id},
            )
        if scope is not None:
            st = self._scope(scope)
            if (handoff.experiment_id, handoff.branch_id, handoff.episode_id) != st:
                raise ProtocolError(
                    ProtocolErrorCode.HANDOFF_CORRUPT,
                    "Handoff object scope does not match target scope",
                    details={
                        "handoff_id": handoff_id,
                        "target_scope": list(st),
                        "handoff_scope": [
                            handoff.experiment_id,
                            handoff.branch_id,
                            handoff.episode_id,
                        ],
                    },
                )
        return handoff

    def verify_snapshot(self, ref_or_digest: str) -> WorkspaceSnapshot:
        snap, _contents = verify_snapshot_ref(ref_or_digest, self.ledger.objects)
        return snap

    def verify_diff(self, ref_or_digest: str) -> WorkspaceDiff:
        return verify_diff_ref(ref_or_digest, self.ledger.objects)

    def apply_snapshot_to_dir(self, ref_or_digest: str, target_dir: Path | str) -> WorkspaceSnapshot:
        """Verify (paths, case conflicts, content hashes) then atomically apply a snapshot."""
        snap, contents = verify_snapshot_ref(ref_or_digest, self.ledger.objects)
        Workspace(Path(target_dir)).apply_snapshot(snap, self.ledger.objects, verify_contents=contents)
        return snap

    def recover_handoff(
        self,
        scope: Any,
        handoff_id: str | None = None,
        *,
        actor: str | None = None,
        harness: str | None = None,
        lease_ttl_seconds: float | None = None,
    ) -> RecoveryResult:
        st = self._scope(scope)
        now_dt = self.ledger._now()
        now = float(self.ledger._clock())
        now_str = format_utc_rfc3339(now_dt)
        ttl = self.lease_ttl_seconds if lease_ttl_seconds is None else float(lease_ttl_seconds)
        row_before = self._get_scope_row(st)
        if handoff_id is None:
            latest = self.store.latest_handoff(st)
            if latest is None:
                raise ProtocolError(
                    ProtocolErrorCode.HANDOFF_CORRUPT,
                    "No handoff exists for this scope",
                    details={"scope": list(st)},
                )
            handoff_id = latest["handoff_id"]
        handoff_row = self.store.get_handoff(handoff_id)
        if handoff_row is None:
            raise ProtocolError(
                ProtocolErrorCode.HANDOFF_CORRUPT,
                f"Handoff {handoff_id!r} is not registered for this scope",
                details={"handoff_id": handoff_id},
            )
        if (
            handoff_row.get("experiment_id"),
            handoff_row.get("branch_id"),
            handoff_row.get("episode_id"),
        ) != st:
            raise ProtocolError(
                ProtocolErrorCode.HANDOFF_CORRUPT,
                f"Handoff {handoff_id!r} row belongs to a different scope",
                details={
                    "handoff_id": handoff_id,
                    "target_scope": list(st),
                    "handoff_row_scope": [
                        handoff_row.get("experiment_id"),
                        handoff_row.get("branch_id"),
                        handoff_row.get("episode_id"),
                    ],
                },
            )

        corruption_kind: str | None = None
        detected_reason: str | None = None
        rejected_ref: str | None = None
        handoff: Handoff | None = None
        applied_snap: WorkspaceSnapshot | None = None
        applied_contents: dict[str, bytes] = {}
        applied_ref: str | None = None
        applied_digest: str | None = None
        fallback_checkpoint_id: str | None = None
        fallback_cursor: int | None = None
        try:
            handoff = self.load_handoff(handoff_id)
        except ProtocolError as exc:
            corruption_kind = "handoff_object"
            detected_reason = f"{exc.code.value}: {exc.message}"
            rejected_ref = handoff_row.get("object_ref")
        if handoff is not None and (
            handoff.experiment_id, handoff.branch_id, handoff.episode_id
        ) != st:
            # Cross-scope handoff must never be applied or silently downgraded to fallback.
            raise ProtocolError(
                ProtocolErrorCode.HANDOFF_CORRUPT,
                "Handoff object scope does not match target scope",
                details={
                    "handoff_id": handoff_id,
                    "target_scope": list(st),
                    "handoff_scope": [
                        handoff.experiment_id,
                        handoff.branch_id,
                        handoff.episode_id,
                    ],
                },
            )
        if handoff is not None:
            try:
                snap_ref = handoff.workspace_snapshot_ref
                if snap_ref is None:
                    corrupted_empty, _ = snapshot_from_files({}, self.ledger.objects, created_at=now_dt)
                    applied_snap, applied_contents = corrupted_empty, {}
                    applied_ref = handoff_row.get("object_ref")
                    applied_digest = handoff_row.get("object_digest")
                else:
                    applied_snap, applied_contents = verify_snapshot_ref(snap_ref, self.ledger.objects)
                    applied_ref = snap_ref
                    applied_digest = resolve_object_ref(snap_ref)
            except ProtocolError as exc:
                corruption_kind = "workspace_snapshot"
                detected_reason = f"{exc.code.value}: {exc.message}"
                rejected_ref = handoff.workspace_snapshot_ref
                applied_snap = None
                applied_contents = {}
            if corruption_kind is None and handoff.workspace_diff_ref:
                try:
                    verify_diff_ref(handoff.workspace_diff_ref, self.ledger.objects)
                except ProtocolError as exc:
                    corruption_kind = "workspace_diff"
                    detected_reason = f"{exc.code.value}: {exc.message}"
                    rejected_ref = handoff.workspace_diff_ref
                    applied_snap = None
                    applied_contents = {}

        if corruption_kind is not None:
            # Never apply a corrupt snapshot: walk checkpoints newest-first until one verifies.
            fallback_snap: WorkspaceSnapshot | None = None
            fallback_contents: dict[str, bytes] = {}
            fallback_cp: dict[str, Any] | None = None
            for cp in self.store.list_checkpoints(st):
                try:
                    s, c = verify_snapshot_ref(cp["workspace_snapshot_ref"], self.ledger.objects)
                    fallback_snap, fallback_contents, fallback_cp = s, c, cp
                    break
                except ProtocolError:
                    continue
            if fallback_snap is None:
                base_ref = row_before.get("baseline_snapshot_ref")
                if base_ref:
                    try:
                        fallback_snap, fallback_contents = verify_snapshot_ref(base_ref, self.ledger.objects)
                        applied_ref = base_ref
                        applied_digest = resolve_object_ref(base_ref)
                    except ProtocolError as exc:
                        raise ProtocolError(
                            ProtocolErrorCode.WORKSPACE_SNAPSHOT_CORRUPT,
                            "No consistent checkpoint or baseline snapshot available for fallback",
                            details={"original_error": detected_reason, "fallback_error": exc.to_dict()},
                        ) from exc
                else:
                    raise ProtocolError(
                        ProtocolErrorCode.WORKSPACE_SNAPSHOT_CORRUPT,
                        "No consistent checkpoint available for fallback",
                        details={"original_error": detected_reason},
                    )
            else:
                fallback_checkpoint_id = fallback_cp["checkpoint_id"]
                fallback_cursor = int(fallback_cp["event_cursor"])
                applied_ref = fallback_cp["workspace_snapshot_ref"]
                applied_digest = fallback_cp["workspace_snapshot_digest"]
            applied_snap = fallback_snap
            applied_contents = fallback_contents

        assert applied_snap is not None
        assert applied_ref is not None and applied_digest is not None
        actor_resolved = actor or (
            handoff.to_actor if handoff is not None else row_before["current_actor"]
        )
        harness_resolved = harness or row_before["current_harness"]
        caps, pre_err = self.registry.preflight(harness_resolved)
        if pre_err is not None:
            raise pre_err
        new_workspace_rel = self._new_workspace_rel()
        new_workspace_path = self._workspace_path(new_workspace_rel)
        new_ws = Workspace(new_workspace_path)
        new_ws.apply_snapshot(applied_snap, self.ledger.objects, verify_contents=applied_contents)

        with self.ledger._write_tx() as conn:
            raw_row = self.store._get_scope_conn(conn, st)
            assert raw_row is not None
            row = self.store._decode_scope(raw_row)
            epoch_before = self._current_epoch(conn, st)
            new_segment = int(row["segment"]) + 1
            new_session_id = self._new_session_id(harness_resolved, actor_resolved, new_segment)
            budget = self.ledger._read_budget(conn, st)
            if budget is not None:
                budget_snapshot = budget.to_dict()
                budget_snapshot["remaining"] = budget.available
            else:
                budget_snapshot = {}
            pending_before = self._pending_operations_conn(conn, st)
            pending_list = [
                {
                    "operation_id": op.operation_id,
                    "tool_name": op.tool_name,
                    "status": op.status,
                    "reserved_cost": op.reserved_cost,
                }
                for op in pending_before
            ]
            state = self._control_state_from_row(row)
            audit_event_id: str | None = None
            audit_id: str | None = None
            if corruption_kind is not None:
                new_token = self._grant_lease_in_tx(conn, st, actor_resolved, now, ttl)
                epoch_after = new_token.epoch
                # Recompute a valid committed diff for the actually applied fallback snapshot.
                diff_base_snap = applied_snap
                diff_base_digest = applied_digest
                base_ref = row.get("baseline_snapshot_ref")
                if base_ref:
                    try:
                        candidate_base, _ = verify_snapshot_ref(base_ref, self.ledger.objects)
                    except ProtocolError:
                        candidate_base = None
                    if candidate_base is not None:
                        diff_base_snap = candidate_base
                        diff_base_digest = (
                            row.get("baseline_snapshot_digest") or resolve_object_ref(base_ref)
                        )
                applied_diff = compute_diff(
                    diff_base_snap,
                    applied_snap,
                    from_digest=diff_base_digest,
                    to_digest=applied_digest,
                    created_at=now_dt,
                )
                applied_diff_bytes = _canonical_bytes(applied_diff)
                applied_diff_ref_obj = self.ledger.objects.ref_for_bytes(applied_diff_bytes)
                applied_diff_ref = applied_diff_ref_obj.rel_path
                applied_diff_digest = applied_diff_ref_obj.digest
                recovery_checkpoint_id = f"ckpt_{secrets.token_hex(12)}"
                self.store.update_scope(
                    conn,
                    st,
                    {
                        "current_actor": actor_resolved,
                        "current_harness": harness_resolved,
                        "paused": False,
                        "workspace_rel": new_workspace_rel,
                        "session_id": new_session_id,
                        "segment": new_segment,
                        "committed_snapshot_ref": applied_ref,
                        "committed_snapshot_digest": applied_digest,
                        "committed_diff_ref": applied_diff_ref,
                        "committed_diff_digest": applied_diff_digest,
                        "updated_at": now_str,
                    },
                )
                audit_id = f"audit_{secrets.token_hex(12)}"
                current_version = self.ledger._get_version(conn, st)
                commit = self.ledger._append_control_event_in_tx(
                    conn,
                    st,
                    actor=actor_resolved,
                    epoch=epoch_after,
                    kind="intervention_applied",
                    idempotency_key=f"control-corruption-audit:{handoff_id}:{audit_id}",
                    payload={
                        "control_action": "corruption_detected",
                        "audit_id": audit_id,
                        "corruption_kind": corruption_kind,
                        "detected_reason": detected_reason,
                        "rejected_ref": rejected_ref,
                        "handoff_id": handoff_id,
                        "fallback_checkpoint_id": fallback_checkpoint_id,
                        "fallback_cursor": fallback_cursor,
                        "applied_snapshot_ref": applied_ref,
                        "applied_snapshot_digest": applied_digest,
                        "applied_diff_ref": applied_diff_ref,
                        "applied_diff_digest": applied_diff_digest,
                        "recovery_checkpoint_id": recovery_checkpoint_id,
                        "new_epoch": epoch_after,
                        "epoch_before": epoch_before,
                        "preserved_budget": budget_snapshot,
                        "preserved_retry_count": int(row["retry_count"]),
                        "preserved_pending_operations": pending_list,
                        "control_state": state,
                        "session_id": new_session_id,
                        "workspace_rel": new_workspace_rel,
                    },
                    expected_version=current_version,
                    object_payloads=(applied_diff_bytes,),
                    now=now_dt,
                )
                self.store.insert_checkpoint_conn(
                    conn,
                    checkpoint_id=recovery_checkpoint_id,
                    scope=st,
                    event_cursor=commit.event.seq,
                    snapshot_ref=applied_ref,
                    snapshot_digest=applied_digest,
                    state=state,
                    note=f"recover_handoff_fallback:{corruption_kind}",
                    created_at=now_str,
                )
                audit_event_id = commit.event.event_id
                audit_row = {
                    "audit_id": audit_id,
                    "experiment_id": st[0],
                    "branch_id": st[1],
                    "episode_id": st[2],
                    "corruption_kind": corruption_kind,
                    "detected_reason": detected_reason or "corrupt",
                    "rejected_ref": rejected_ref,
                    "fallback_checkpoint_id": fallback_checkpoint_id,
                    "fallback_cursor": fallback_cursor,
                    "new_epoch": epoch_after,
                    "audit_event_id": audit_event_id,
                    "detail": {
                        "handoff_id": handoff_id,
                        "applied_snapshot_ref": applied_ref,
                        "applied_snapshot_digest": applied_digest,
                        "applied_diff_ref": applied_diff_ref,
                        "applied_diff_digest": applied_diff_digest,
                        "recovery_checkpoint_id": recovery_checkpoint_id,
                        "preserved_budget": budget_snapshot,
                        "preserved_retry_count": int(row["retry_count"]),
                        "preserved_pending_operations": pending_list,
                    },
                    "recorded_at": now_str,
                }
                # Validate audit model strictness before persisting.
                CorruptionAudit(
                    audit_id=audit_id,
                    experiment_id=st[0],
                    branch_id=st[1],
                    episode_id=st[2],
                    corruption_kind=corruption_kind,
                    detected_reason=audit_row["detected_reason"],
                    rejected_ref=rejected_ref,
                    fallback_checkpoint_id=fallback_checkpoint_id,
                    fallback_cursor=fallback_cursor,
                    new_epoch=epoch_after,
                    audit_event_id=audit_event_id,
                    detail=audit_row["detail"],
                    recorded_at=now_dt,
                )
                self.store.insert_audit_conn(conn, audit_row)
                session = ActorSession(
                    self,
                    scope=st,
                    actor=actor_resolved,
                    harness=harness_resolved,
                    token=new_token,
                    workspace=new_ws,
                    workspace_rel=new_workspace_rel,
                    session_id=new_session_id,
                    segment=new_segment,
                )
                self._active_sessions[st] = session
                return RecoveryResult(
                    corruption_detected=True,
                    corruption_kind=corruption_kind,
                    detected_reason=detected_reason,
                    rejected_ref=rejected_ref,
                    fallback_checkpoint_id=fallback_checkpoint_id,
                    fallback_cursor=fallback_cursor,
                    applied_snapshot_ref=applied_ref,
                    applied_snapshot_digest=applied_digest,
                    new_epoch=epoch_after,
                    audit_event_id=audit_event_id,
                    workspace_dir=str(new_workspace_path),
                    preserved_budget=budget_snapshot,
                    preserved_retry_count=int(row["retry_count"]),
                    preserved_pending_operations=pending_list,
                    session=session,
                    handoff_id=handoff_id,
                )
            else:
                # Valid handoff: reuse active lease if actor matches, else open a new segment.
                lrow = self._lease_row_conn(conn, st)
                lease_active = (
                    (not row["paused"])
                    and lrow is not None
                    and int(lrow["revoked"]) == 0
                    and now < float(lrow["expires_at"])
                    and lrow["owner"] == actor_resolved
                )
                if lease_active:
                    assert lrow is not None
                    token = LeaseToken(
                        experiment_id=st[0],
                        branch_id=st[1],
                        episode_id=st[2],
                        owner=lrow["owner"],
                        token=lrow["token"],
                        epoch=int(lrow["epoch"]),
                    )
                    epoch_after = int(lrow["epoch"])
                else:
                    token = self._grant_lease_in_tx(conn, st, actor_resolved, now, ttl)
                    epoch_after = token.epoch
                self.store.update_scope(
                    conn,
                    st,
                    {
                        "current_actor": actor_resolved,
                        "current_harness": harness_resolved,
                        "paused": False,
                        "workspace_rel": new_workspace_rel,
                        "session_id": new_session_id,
                        "segment": new_segment,
                        "updated_at": now_str,
                    },
                )
                current_version = self.ledger._get_version(conn, st)
                self.ledger._append_control_event_in_tx(
                    conn,
                    st,
                    actor=actor_resolved,
                    epoch=epoch_after,
                    kind="intervention_applied",
                    idempotency_key=f"control-handoff-recovered:{handoff_id}:{new_session_id}",
                    payload={
                        "control_action": "handoff_recovered_valid",
                        "handoff_id": handoff_id,
                        "actor": actor_resolved,
                        "harness": harness_resolved,
                        "new_epoch": epoch_after,
                        "applied_snapshot_ref": applied_ref,
                        "applied_snapshot_digest": applied_digest,
                        "control_state": state,
                        "session_id": new_session_id,
                        "workspace_rel": new_workspace_rel,
                        "preserved_budget": budget_snapshot,
                        "preserved_retry_count": int(row["retry_count"]),
                        "preserved_pending_operations": pending_list,
                    },
                    expected_version=current_version,
                    now=now_dt,
                )
                session = ActorSession(
                    self,
                    scope=st,
                    actor=actor_resolved,
                    harness=harness_resolved,
                    token=token,
                    workspace=new_ws,
                    workspace_rel=new_workspace_rel,
                    session_id=new_session_id,
                    segment=new_segment,
                )
                self._active_sessions[st] = session
                return RecoveryResult(
                    corruption_detected=False,
                    corruption_kind=None,
                    detected_reason=None,
                    rejected_ref=None,
                    fallback_checkpoint_id=None,
                    fallback_cursor=None,
                    applied_snapshot_ref=applied_ref,
                    applied_snapshot_digest=applied_digest,
                    new_epoch=epoch_after,
                    audit_event_id=None,
                    workspace_dir=str(new_workspace_path),
                    preserved_budget=budget_snapshot,
                    preserved_retry_count=int(row["retry_count"]),
                    preserved_pending_operations=pending_list,
                    session=session,
                    handoff_id=handoff_id,
                )


# Convenience aliases for documented API consumers.
Controller = ControlController
HarnessRegistry = DeterministicHarnessRegistry
