"""Core ledger value objects and result dataclasses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from recheck.protocol.errors import ProtocolError, ProtocolErrorCode
from recheck.protocol.models import Event, Receipt

OPERATION_STATUSES = ("dispatched", "applied", "failed", "outcome_unknown")


def _require_non_bool_int(value: Any, name: str, *, minimum: int = 0) -> int:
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


@dataclass(frozen=True)
class BudgetState:
    initial: int
    spent: int
    reserved: int

    def __post_init__(self) -> None:
        _require_non_bool_int(self.initial, "budget.initial")
        _require_non_bool_int(self.spent, "budget.spent")
        _require_non_bool_int(self.reserved, "budget.reserved")
        if self.spent + self.reserved > self.initial:
            raise ProtocolError(
                ProtocolErrorCode.LEDGER_CORRUPT,
                "Budget accounting exceeds initial budget",
                details={"initial": self.initial, "spent": self.spent, "reserved": self.reserved},
            )

    @property
    def available(self) -> int:
        return self.initial - self.spent - self.reserved

    def snapshot(self) -> dict[str, int]:
        return {"initial": self.initial, "spent": self.spent, "reserved": self.reserved}

    def to_dict(self) -> dict[str, int]:
        return {
            "initial": self.initial,
            "spent": self.spent,
            "reserved": self.reserved,
            "available": self.available,
        }


@dataclass(frozen=True)
class OperationRecord:
    operation_id: str
    experiment_id: str
    branch_id: str
    episode_id: str
    actor: str
    epoch: int
    tool_name: str
    idempotency_key: str
    input_hash: str
    cost: int
    reserved_cost: int
    status: str
    receipt_id: str
    output_hash: str | None = None
    output_ref: str | None = None
    error_code: str | None = None
    request_payload_hash: str | None = None
    object_digest: str | None = None
    verification: dict[str, Any] | None = None
    created_at: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "experiment_id": self.experiment_id,
            "branch_id": self.branch_id,
            "episode_id": self.episode_id,
            "actor": self.actor,
            "epoch": self.epoch,
            "tool_name": self.tool_name,
            "idempotency_key": self.idempotency_key,
            "input_hash": self.input_hash,
            "cost": self.cost,
            "reserved_cost": self.reserved_cost,
            "status": self.status,
            "receipt_id": self.receipt_id,
            "output_hash": self.output_hash,
            "output_ref": self.output_ref,
            "error_code": self.error_code,
            "request_payload_hash": self.request_payload_hash,
            "object_digest": self.object_digest,
            "verification": self.verification,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> OperationRecord:
        if not isinstance(raw, dict):
            raise ProtocolError(ProtocolErrorCode.LEDGER_CORRUPT, "Operation record must be a dict")
        try:
            record = cls(
                operation_id=raw["operation_id"],
                experiment_id=raw["experiment_id"],
                branch_id=raw["branch_id"],
                episode_id=raw["episode_id"],
                actor=raw["actor"],
                epoch=raw["epoch"],
                tool_name=raw["tool_name"],
                idempotency_key=raw["idempotency_key"],
                input_hash=raw["input_hash"],
                cost=raw["cost"],
                reserved_cost=raw["reserved_cost"],
                status=raw["status"],
                receipt_id=raw["receipt_id"],
                output_hash=raw.get("output_hash"),
                output_ref=raw.get("output_ref"),
                error_code=raw.get("error_code"),
                request_payload_hash=raw.get("request_payload_hash"),
                object_digest=raw.get("object_digest"),
                verification=raw.get("verification"),
                created_at=raw.get("created_at", ""),
                updated_at=raw.get("updated_at", ""),
            )
        except KeyError as exc:
            raise ProtocolError(
                ProtocolErrorCode.LEDGER_CORRUPT,
                f"Operation record missing field {exc.args[0]!r}",
            ) from exc
        if record.status not in OPERATION_STATUSES:
            raise ProtocolError(
                ProtocolErrorCode.LEDGER_CORRUPT,
                f"Invalid operation status: {record.status!r}",
            )
        return record


@dataclass(frozen=True)
class ExternalOutcome:
    status: Literal["applied", "failed"]
    output_hash: str | None = None
    output_ref: str | None = None
    error_code: str | None = None


@dataclass(frozen=True)
class CommitResult:
    event: Event
    receipt: Receipt
    operation: OperationRecord | None = None
    replayed: bool = False


@dataclass(frozen=True)
class OperationRun:
    begin: CommitResult
    outcome: ExternalOutcome | None
    result: CommitResult | None


@dataclass(frozen=True)
class OutboxEntry:
    outbox_id: int
    event_id: str
    topic: str
    created_at: str
    event: Event
    event_json: str


@dataclass(frozen=True)
class ProjectionResult:
    projector: str
    consumed: int
    watermark: int
    state: dict[str, Any]
    state_canonical_json: str
    state_digest: str


@dataclass(frozen=True)
class ProjectionAck:
    projector: str
    outbox_id: int
    applied: bool
    watermark: int


@dataclass(frozen=True)
class RecoveryReport:
    operations_marked_unknown: tuple[str, ...] = ()
    orphan_objects: tuple[str, ...] = ()
    missing_objects: tuple[str, ...] = ()
    corrupted_objects: tuple[str, ...] = ()
    temp_files: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "operations_marked_unknown": list(self.operations_marked_unknown),
            "orphan_objects": list(self.orphan_objects),
            "missing_objects": list(self.missing_objects),
            "corrupted_objects": list(self.corrupted_objects),
            "temp_files": list(self.temp_files),
        }


@dataclass(frozen=True)
class ControlEventCommit:
    """Result of appending an authoritative control-plane event."""

    event: Event
    object_refs: tuple[Any, ...] = ()


@dataclass(frozen=True)
class StateViewResult:
    view: dict[str, Any]
    canonical_json: str
    digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "view": self.view,
            "canonical_json": self.canonical_json,
            "digest": self.digest,
        }
