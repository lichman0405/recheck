"""Unified memory-arm interface and deterministic cost accounting (P4.1)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import time
from typing import Any

TOKEN_RULE_V1 = (
    "TOKEN_RULE_V1: deterministic_tokens(text) = 0 for empty text, otherwise "
    "ceil(len(text) / 4) over Unicode code points (no external tokenizer, no "
    "randomness); tool_output_tokens counts the raw backend output text and "
    "injected_context_tokens counts the text injected into the agent context."
)


def deterministic_tokens(text: str) -> int:
    if not text:
        return 0
    return (len(text) + 3) // 4


@dataclass
class RetrievalResult:
    records: list[dict[str, Any]] = field(default_factory=list)
    context_text: str = ""
    raw_output_text: str = ""
    accesses: int = 0
    cli_calls: int = 0
    latency_ms: float = 0.0


@dataclass
class RecheckResult:
    proposed: list[str] = field(default_factory=list)
    advisory: list[str] = field(default_factory=list)
    native_missed: list[str] = field(default_factory=list)
    native_extra_unvalidated: list[str] = field(default_factory=list)
    accesses: int = 0
    cli_calls: int = 0
    latency_ms: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ArmScenarioResult:
    arm: str
    scenario_id: str
    category: str
    proposed: list[str]
    advisory: list[str]
    native_missed: list[str]
    native_extra_unvalidated: list[str]
    retrieved_ids: list[str]
    accesses: int
    cli_calls: int
    injected_context_tokens: int
    tool_output_tokens: int
    latency_ms: float
    context_chars: int
    query_count: int
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "scenario_id": self.scenario_id,
            "category": self.category,
            "proposed": list(self.proposed),
            "advisory": list(self.advisory),
            "native_missed": list(self.native_missed),
            "native_extra_unvalidated": list(self.native_extra_unvalidated),
            "retrieved_ids": list(self.retrieved_ids),
            "accesses": self.accesses,
            "cli_calls": self.cli_calls,
            "injected_context_tokens": self.injected_context_tokens,
            "tool_output_tokens": self.tool_output_tokens,
            "latency_ms": self.latency_ms,
            "context_chars": self.context_chars,
            "query_count": self.query_count,
            "details": self.details,
        }


class MemoryArm(ABC):
    """Common interface implemented by no-memory, flat-log and dagmem arms."""

    name: str = "arm"

    @abstractmethod
    def prepare(self) -> dict[str, Any]:
        """Consume the shared ledger event source for this scope."""

    @abstractmethod
    def retrieve(self, query: str, *, limit: int, budget_chars: int) -> RetrievalResult:
        """Retrieve memory context under the shared query/context budget."""

    @abstractmethod
    def propose_recheck(self) -> RecheckResult:
        """Produce the set of records that need recheck."""

    def run_scenario(
        self,
        scenario_id: str,
        category: str,
        queries: tuple[str, ...] | list[str],
        *,
        limit: int,
        budget_chars: int,
    ) -> ArmScenarioResult:
        start = time.perf_counter()
        self.prepare()
        total_accesses = 0
        total_cli = 0
        injected_tokens = 0
        tool_output_tokens = 0
        retrieved: list[str] = []
        context_parts: list[str] = []
        total_chars = 0
        for query in queries:
            retrieval = self.retrieve(query, limit=limit, budget_chars=budget_chars)
            total_accesses += retrieval.accesses
            total_cli += retrieval.cli_calls
            injected_tokens += deterministic_tokens(retrieval.context_text)
            tool_output_tokens += deterministic_tokens(retrieval.raw_output_text)
            total_chars += len(retrieval.context_text)
            context_parts.append(retrieval.context_text)
            for record in retrieval.records:
                rid = record.get("record_id")
                if isinstance(rid, str) and rid not in retrieved:
                    retrieved.append(rid)
        recheck = self.propose_recheck()
        total_accesses += recheck.accesses
        total_cli += recheck.cli_calls
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return ArmScenarioResult(
            arm=self.name,
            scenario_id=scenario_id,
            category=category,
            proposed=sorted(set(recheck.proposed)),
            advisory=sorted(set(recheck.advisory)),
            native_missed=sorted(set(recheck.native_missed)),
            native_extra_unvalidated=sorted(set(recheck.native_extra_unvalidated)),
            retrieved_ids=sorted(set(retrieved)),
            accesses=total_accesses,
            cli_calls=total_cli,
            injected_context_tokens=injected_tokens,
            tool_output_tokens=tool_output_tokens,
            latency_ms=elapsed_ms,
            context_chars=total_chars,
            query_count=len(queries),
            details=recheck.details,
        )


__all__ = [
    "TOKEN_RULE_V1",
    "ArmScenarioResult",
    "MemoryArm",
    "RecheckResult",
    "RetrievalResult",
    "deterministic_tokens",
]
