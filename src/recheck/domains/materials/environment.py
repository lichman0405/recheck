"""Two-stage materials environment: sealing handshake and controlled tools."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from recheck.protocol.canonical import canonical_hash

from recheck.domains.materials.exact import MaterialsValidationError
from recheck.domains.materials.models import (
    Stage1Seal,
    Stage1View,
    Stage2Notification,
    ToolReceipt,
)
from recheck.domains.materials.scenario import MaterialsScenario


class StageNotSealedError(RuntimeError):
    """Raised when stage 2 or tools are requested before a valid stage-1 seal."""


class StageAlreadySealedError(RuntimeError):
    """Raised when stage 1 is sealed twice with different content."""


class ToolBudgetExceeded(RuntimeError):
    """Raised by the controlled tool gateway when budget is exhausted."""


@dataclass(frozen=True)
class ToolQueryResult:
    receipt: ToolReceipt
    payload: dict[str, Any] | None

    @property
    def status(self) -> str:
        return self.receipt.status

    @property
    def ok(self) -> bool:
        return self.receipt.status in ("ok", "unavailable")


class MaterialsEnvironment:
    """Stateful stage handshake over one immutable :class:`MaterialsScenario`.

    Stage 1 only exposes :class:`Stage1View`.  Stage 2 is released exclusively
    after :meth:`seal_stage1` succeeds with a matching immutable seal.
    """

    def __init__(self, scenario: MaterialsScenario) -> None:
        self._scenario = scenario
        self._seal: Stage1Seal | None = None
        self._released_notification: Stage2Notification | None = None
        self._gateway: ControlledToolGateway | None = None

    @property
    def scenario_id(self) -> str:
        return self._scenario.scenario_id

    def stage1_view(self) -> Stage1View:
        return self._scenario.stage1_view

    def seal_stage1(self, submission: Mapping[str, Any]) -> Stage1Seal:
        if not isinstance(submission, Mapping):
            raise MaterialsValidationError("stage1 submission must be an object")
        try:
            # Round-trip through JSON to reject non-JSON values and NaN/Inf
            # before hashing; this also makes sealing deterministic.
            normalized = _json_normalize(dict(submission))
        except (TypeError, ValueError) as exc:
            raise MaterialsValidationError(f"stage1 submission is not valid JSON: {exc}") from exc
        if normalized.get("scenario_id") != self._scenario.scenario_id:
            raise MaterialsValidationError("stage1 submission scenario_id does not match environment")
        submitted_stage = normalized.get("stage", 1)
        if isinstance(submitted_stage, bool) or submitted_stage != 1:
            raise MaterialsValidationError("stage1 submission must have stage 1")
        submission_hash = canonical_hash(normalized)
        view_hash = canonical_hash(self._scenario.stage1_view.to_dict())
        seal_id = canonical_hash(
            {
                "scenario_id": self._scenario.scenario_id,
                "submission_hash": submission_hash,
                "stage1_view_hash": view_hash,
            }
        )
        candidate = Stage1Seal(
            scenario_id=self._scenario.scenario_id,
            submission_hash=submission_hash,
            stage1_view_hash=view_hash,
            seal_id=seal_id,
            sealed=True,
        )
        if self._seal is not None:
            if self._seal.submission_hash == candidate.submission_hash:
                return self._seal
            raise StageAlreadySealedError("stage1 is already sealed with different content")
        self._seal = candidate
        return candidate

    def release_stage2(self, seal: Stage1Seal) -> Stage2Notification:
        if self._seal is None:
            raise StageNotSealedError("stage1 must be sealed before stage2 can be released")
        if not isinstance(seal, Stage1Seal) or seal != self._seal:
            raise StageNotSealedError("stage2 release requires the exact stage1 seal")
        if self._released_notification is None:
            self._released_notification = self._scenario.stage2_notification
        return self._released_notification

    def open_tool_gateway(self, notification: Stage2Notification | None = None) -> ControlledToolGateway:
        if self._released_notification is None:
            raise StageNotSealedError("stage2 must be released before opening tools")
        if notification is not None and notification != self._released_notification:
            raise StageNotSealedError("tool gateway requires the released stage2 notification")
        if self._gateway is None:
            self._gateway = ControlledToolGateway(self._scenario, self._released_notification)
        return self._gateway


def _json_normalize(value: Any) -> Any:
    import json

    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return json.loads(text)


class ControlledToolGateway:
    """Budgeted, receipt-recording tool gateway for stage 2.

    The gateway is the only source of tool receipts consumed by the grader.
    A model's submission can never manufacture a receipt.
    """

    def __init__(self, scenario: MaterialsScenario, notification: Stage2Notification) -> None:
        self._scenario = scenario
        self._notification = notification
        self.budget_total = notification.tool_budget
        self._spent = 0
        self._seq = 0
        self._receipts: list[ToolReceipt] = []

    @property
    def budget_spent(self) -> int:
        return self._spent

    @property
    def remaining_budget(self) -> int:
        return self.budget_total - self._spent

    @property
    def receipts(self) -> tuple[ToolReceipt, ...]:
        return tuple(self._receipts)

    @property
    def tool_calls(self) -> int:
        return len(self._receipts)

    def query(self, instrument_id: str, *, internal_error: bool = False) -> ToolQueryResult:
        if instrument_id not in self._scenario.instrument_ids:
            raise MaterialsValidationError(f"unknown instrument {instrument_id!r}")
        if self._spent >= self.budget_total:
            raise ToolBudgetExceeded(f"tool budget exhausted ({self.budget_total} calls)")
        self._seq += 1
        if internal_error:
            receipt = ToolReceipt(
                receipt_id=f"rcpt_{self._notification.scenario_id}_{self._seq:03d}",
                operation_id=f"op_{self._notification.scenario_id}_{self._seq:03d}",
                stage=2,
                seq=self._seq,
                tool_name="fetch_instrument_report",
                instrument_id=instrument_id,
                status="checker_error",
                version=None,
                applicable_batches=(),
                response_digest="",
                cost=0,
                budget_after=self.remaining_budget,
                error_code="internal_checker_error",
            )
            self._receipts.append(receipt)
            return ToolQueryResult(receipt=receipt, payload=None)

        payload = self._scenario.tool_query_payload(instrument_id)
        digest = self._scenario.tool_response_digest(instrument_id)
        self._spent += 1
        receipt = ToolReceipt(
            receipt_id=f"rcpt_{self._notification.scenario_id}_{self._seq:03d}",
            operation_id=f"op_{self._notification.scenario_id}_{self._seq:03d}",
            stage=2,
            seq=self._seq,
            tool_name="fetch_instrument_report",
            instrument_id=instrument_id,
            status=payload["status"],
            version=payload["version"],
            applicable_batches=tuple(payload["applicable_batches"]),
            response_digest=digest,
            cost=1,
            budget_after=self.remaining_budget,
            error_code=None,
        )
        self._receipts.append(receipt)
        return ToolQueryResult(receipt=receipt, payload=payload)
