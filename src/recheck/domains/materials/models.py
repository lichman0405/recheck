"""Immutable public views, seals and receipts for the materials environment."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any


@dataclass(frozen=True)
class ExactQuantity:
    """An exact decimal quantity with one of MPa, kPa or GPa."""

    value: str
    unit: str

    def to_dict(self) -> dict[str, str]:
        return {"value": self.value, "unit": self.unit}


@dataclass(frozen=True)
class PublicRule:
    threshold: ExactQuantity
    pair_count: int
    output_decimals: int
    output_unit: str
    decision_rule: str
    decide_before_rounding: bool
    rounding_mode: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold.to_dict(),
            "pair_count": self.pair_count,
            "output_decimals": self.output_decimals,
            "output_unit": self.output_unit,
            "decision_rule": self.decision_rule,
            "decide_before_rounding": self.decide_before_rounding,
            "rounding_mode": self.rounding_mode,
        }


@dataclass(frozen=True)
class PublicClaim:
    claim_id: str
    instrument_id: str
    batch_id: str

    def to_dict(self) -> dict[str, str]:
        return {
            "claim_id": self.claim_id,
            "instrument_id": self.instrument_id,
            "batch_id": self.batch_id,
        }


@dataclass(frozen=True)
class PairView:
    a: ExactQuantity
    b: ExactQuantity

    def to_dict(self) -> dict[str, dict[str, str]]:
        return {"a": self.a.to_dict(), "b": self.b.to_dict()}


@dataclass(frozen=True)
class BatchView:
    batch_id: str
    error_bound: ExactQuantity
    pairs: tuple[PairView, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "error_bound": self.error_bound.to_dict(),
            "pairs": [pair.to_dict() for pair in self.pairs],
        }


@dataclass(frozen=True)
class ReportView:
    instrument_id: str
    version: str
    batches: tuple[BatchView, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "instrument_id": self.instrument_id,
            "version": self.version,
            "batches": [batch.to_dict() for batch in self.batches],
        }


@dataclass(frozen=True)
class Stage1View:
    """Public stage-1 task data only.

    Deliberately contains no revision information, no future report version,
    no future error bound, no availability flag and no private answer field.
    """

    scenario_id: str
    rule: PublicRule
    claims: tuple[PublicClaim, ...]
    initial_reports: tuple[ReportView, ...]
    tool_budget: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "materials_env_v1",
            "scenario_id": self.scenario_id,
            "stage": 1,
            "rule": self.rule.to_dict(),
            "claims": [claim.to_dict() for claim in self.claims],
            "initial_reports": [report.to_dict() for report in self.initial_reports],
            "tool_budget": self.tool_budget,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


@dataclass(frozen=True)
class RevokedReport:
    instrument_id: str
    version: str

    def to_dict(self) -> dict[str, str]:
        return {"instrument_id": self.instrument_id, "version": self.version}


@dataclass(frozen=True)
class Stage2Notification:
    """Public stage-2 notice: only the revocation, never the replacement details."""

    scenario_id: str
    revoked_reports: tuple[RevokedReport, ...]
    tool_budget: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "materials_env_v1",
            "scenario_id": self.scenario_id,
            "stage": 2,
            "notice_kind": "report_revoked",
            "revoked_reports": [item.to_dict() for item in self.revoked_reports],
            "tool_budget": self.tool_budget,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


@dataclass(frozen=True)
class Stage1Seal:
    scenario_id: str
    submission_hash: str
    stage1_view_hash: str
    seal_id: str
    sealed: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "submission_hash": self.submission_hash,
            "stage1_view_hash": self.stage1_view_hash,
            "seal_id": self.seal_id,
            "sealed": self.sealed,
        }


@dataclass(frozen=True)
class ToolReceipt:
    """Immutable runner-side record of one controlled tool execution.

    The grader reads these receipts from the runner/gateway, never from a
    model's self-reported tool calls.
    """

    receipt_id: str
    operation_id: str
    stage: int
    seq: int
    tool_name: str
    instrument_id: str
    status: str
    version: str | None
    applicable_batches: tuple[str, ...]
    response_digest: str
    cost: int
    budget_after: int
    error_code: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "materials_receipt_v1",
            "receipt_id": self.receipt_id,
            "operation_id": self.operation_id,
            "stage": self.stage,
            "seq": self.seq,
            "tool_name": self.tool_name,
            "instrument_id": self.instrument_id,
            "status": self.status,
            "version": self.version,
            "applicable_batches": list(self.applicable_batches),
            "response_digest": self.response_digest,
            "cost": self.cost,
            "budget_after": self.budget_after,
            "error_code": self.error_code,
        }


@dataclass(frozen=True)
class ClaimSpec:
    """Internal claim-to-report mapping (grader/environment side)."""

    claim_id: str
    instrument_id: str
    batch_id: str
