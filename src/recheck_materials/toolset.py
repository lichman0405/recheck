"""Task-scoped MCP Toolset backed atomically by the P1.1 SQLite WAL EventLedger.

No budget or receipt state is kept in Verifiers' shared ``self.state`` (whose
whole-document replacement is last-write-wins across concurrent calls).  Every
tool call opens the authoritative ledger, checks the budget inside the
transaction, charges one budget point, records the immutable receipt and event
atomically through ``Ledger.record_receipt`` and retries on optimistic version
conflicts.  Rejected calls (budget exhausted / unknown instrument / idempotency
conflict) neither charge nor append a receipt/event.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import time
from typing import Any

import verifiers.v1 as vf
from recheck.core import Ledger
from recheck.domains.materials import MaterialsValidationError
from recheck.protocol.canonical import canonical_hash
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode
from recheck.runners.materials_runtime import (
    PrivateScenarioStore,
    TOOL_NAME,
    load_materials_receipts,
)


class MaterialsToolsetConfig(vf.ToolsetConfig):
    """Server-side configuration for the per-task materials MCP toolset."""

    scenario_store_root: str = ""
    """Private scenario store root (server/scoring side only)."""
    scenario_id: str = ""
    """Opaque scenario id this server instance serves (server side only)."""
    ledger_root: str = ""
    """Authoritative P1.1 ledger directory for this episode."""
    lease_token: dict[str, Any] | None = None
    """Lease capability scoped to this episode's ledger scope."""


class MaterialsToolset(vf.Toolset[MaterialsToolsetConfig, vf.State]):
    """Per-task MCP tool server exposing ``fetch_instrument_report``.

    ``TOOL_PREFIX = None`` advertises the tool bare as ``fetch_instrument_report``.
    """

    TOOL_PREFIX = None

    def __init__(self, config: MaterialsToolsetConfig) -> None:
        super().__init__(config)
        self._scenario_id: str | None = None
        self._scenario = None
        self._token = None

    async def setup(self) -> None:
        if not self.config.scenario_store_root:
            raise ValueError("scenario_store_root is required for MaterialsToolset")
        if not self.config.ledger_root:
            raise ValueError("ledger_root is required for MaterialsToolset")
        if not isinstance(self.config.lease_token, dict):
            raise ValueError("lease_token is required for MaterialsToolset")
        from recheck.core import LeaseToken

        self._token = LeaseToken.from_dict(dict(self.config.lease_token))
        scenario_id = self.config.scenario_id
        if not scenario_id:
            # Without a direct server-side binding, the task channel supplies it.
            return
        store = PrivateScenarioStore(self.config.scenario_store_root)
        self._scenario = store.get_scenario(scenario_id)
        self._scenario_id = scenario_id

    async def setup_task(self, task: Any) -> None:
        """Validate the rollout task's public Stage-2 data against private state."""

        stage = getattr(task, "stage", None)
        scenario_id = getattr(task, "scenario_id", None)
        if stage != 2 or not isinstance(scenario_id, str) or not scenario_id:
            raise ValueError("MaterialsToolset requires a stage-2 task with a scenario_id")
        if self._scenario_id is not None and self._scenario_id != scenario_id:
            raise ValueError("toolset scenario_id does not match task scenario_id")
        store = PrivateScenarioStore(self.config.scenario_store_root)
        scenario = store.get_scenario(scenario_id)
        notification = getattr(task, "stage2_notification", None)
        if notification != scenario.stage2_notification.to_dict():
            raise ValueError("stage-2 task notification does not match released private notification")
        self._scenario = scenario
        self._scenario_id = scenario_id

    @vf.tool
    async def fetch_instrument_report(
        self, instrument_id: str, idempotency_key: str
    ) -> str:
        """Fetch the current report for one instrument, charging one budget point.

        Reusing the same idempotency_key with the same instrument replays the
        original receipt without charging again; the same key with different
        arguments is rejected.  The hard budget is enforced by the SQLite ledger.
        """

        if not isinstance(instrument_id, str) or not instrument_id:
            raise ValueError("instrument_id must be a non-empty string")
        if not isinstance(idempotency_key, str) or not idempotency_key.strip():
            raise ValueError("idempotency_key must be a non-empty string")
        return await asyncio.to_thread(self._query_sync, instrument_id, idempotency_key)

    def _query_sync(self, instrument_id: str, idempotency_key: str) -> str:
        if self._scenario is None or self._scenario_id is None or self._token is None:
            raise ValueError("MaterialsToolset is not initialized with a scenario and ledger token")
        scenario = self._scenario
        if instrument_id not in scenario.instrument_ids:
            raise MaterialsValidationError(f"unknown instrument {instrument_id!r}")
        payload = scenario.tool_query_payload(instrument_id)
        digest = scenario.tool_response_digest(instrument_id)
        status = payload["status"]
        version = payload["version"]
        batches = list(payload["applicable_batches"])
        input_hash = canonical_hash(
            {
                "tool": TOOL_NAME,
                "scenario_id": self._scenario_id,
                "instrument_id": instrument_id,
                "stage": 2,
            }
        )
        request_payload = {
            "materials_query": {
                "scenario_id": self._scenario_id,
                "instrument_id": instrument_id,
                "status": status,
                "version": version,
                "applicable_batches": batches,
                "response_digest": digest,
                "idempotency_key": idempotency_key,
            }
        }
        ledger_root = Path(self.config.ledger_root)
        token = self._token
        result = None
        last_conflict: ProtocolError | None = None
        for attempt in range(5000):
            ledger = Ledger(ledger_root)
            try:
                version_now = ledger.get_scope_version(token)
                try:
                    result = ledger.record_receipt(
                        token,
                        idempotency_key=idempotency_key,
                        tool_name=TOOL_NAME,
                        input_hash=input_hash,
                        cost=1,
                        expected_version=version_now,
                        payload=request_payload,
                        output_hash=digest,
                    )
                    break
                except ProtocolError as exc:
                    if exc.code == ProtocolErrorCode.VERSION_CONFLICT:
                        last_conflict = exc
                        time.sleep(0.001 + (attempt % 7) * 0.0005)
                        continue
                    if exc.code == ProtocolErrorCode.BUDGET_EXCEEDED:
                        raise ValueError(
                            f"budget_exceeded: tool budget exhausted; remaining 0"
                        ) from exc
                    if exc.code == ProtocolErrorCode.IDEMPOTENCY_KEY_CONFLICT:
                        raise ValueError(
                            f"idempotency_key_conflict: {idempotency_key!r} reused with different arguments"
                        ) from exc
                    raise ValueError(f"{exc.code.value}: {exc.message}") from exc
            finally:
                ledger.close()
        if result is None:
            raise RuntimeError(f"tool call lost version race: {last_conflict}")
        # The response payload is public to the caller (the model observed it as the
        # tool result); the private scenario stays server-side.
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


if __name__ == "__main__":
    MaterialsToolset.run()


__all__ = ["MaterialsToolset", "MaterialsToolsetConfig"]
