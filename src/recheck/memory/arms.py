"""Three controlled memory arms: no-memory, flat-log and real dagmem."""

from __future__ import annotations

import re
import time
from typing import Any

from recheck.core.ledger import Ledger

from recheck.memory.interface import (
    MemoryArm,
    RecheckResult,
    RetrievalResult,
)
from recheck.memory.projector import DagmemProjector
from recheck.memory.schema import MemoryEvent, memory_events_from_ledger_events

_TOKEN_RE = re.compile(r"[a-z0-9_]+|[一-鿿]")


def tokenize_query(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def _score_overlap(query_tokens: set[str], text: str) -> int:
    if not query_tokens:
        return 0
    hay = text.lower()
    return sum(1 for token in query_tokens if token in hay)


class NoMemoryArm(MemoryArm):
    """Baseline with no persistent memory: always returns empty context/results."""

    name = "no-memory"

    def __init__(self, ledger: Ledger, scope: tuple[str, str, str]) -> None:
        self.ledger = ledger
        self.scope = scope

    def prepare(self) -> dict[str, Any]:
        return {"mode": "no-memory", "events_consumed": 0}

    def retrieve(self, query: str, *, limit: int, budget_chars: int) -> RetrievalResult:
        return RetrievalResult(records=[], context_text="", raw_output_text="", accesses=0, cli_calls=0)

    def propose_recheck(self) -> RecheckResult:
        return RecheckResult(proposed=[], advisory=[], accesses=0, cli_calls=0)


class FlatLogArm(MemoryArm):
    """Append-only flat log baseline with linear scans and one-hop recheck only.

    It consumes the exact same authoritative ledger event source and observes
    the same active/archived visibility, but stores events as an opaque flat
    log (no graph index, no transitive propagation, no scope expansion) and
    injects raw log lines into context.
    """

    name = "flat-log"

    def __init__(self, ledger: Ledger, scope: tuple[str, str, str]) -> None:
        self.ledger = ledger
        self.scope = scope
        self._log: list[dict[str, Any]] = []
        self._records: dict[str, dict[str, Any]] = {}
        self._revoked_seq: dict[str, int] = {}
        self._confirmed_seq: dict[str, int] = {}
        self._visibility: dict[str, str] = {}
        self._superseded: set[str] = set()
        self._prepared = False

    def _consume(self) -> None:
        events: list[MemoryEvent] = memory_events_from_ledger_events(self.ledger.get_events(self.scope))
        self._log = []
        self._records = {}
        self._revoked_seq = {}
        self._confirmed_seq = {}
        self._visibility = {}
        self._superseded = set()
        for event in events:
            line = {
                "seq": event.seq,
                "kind": event.kind,
                "record_id": event.record_id,
                "type": event.record_type,
                "text": event.text or "",
                "inputs": list(event.inputs),
                "verified_inputs": list(event.verified_inputs),
                "supersedes": event.supersedes,
                "reason": event.reason,
            }
            self._log.append(line)
            if event.kind in ("record_added", "record_superseded"):
                assert event.record_id is not None
                self._records[event.record_id] = {
                    "record_id": event.record_id,
                    "record_type": event.record_type,
                    "text": event.text,
                    "seq": event.seq,
                    "inputs": list(event.inputs),
                    "verified_inputs": list(event.verified_inputs),
                    "supersedes": event.supersedes,
                }
                self._visibility.setdefault(event.record_id, "active")
                if event.supersedes is not None:
                    self._superseded.add(event.supersedes)
            elif event.kind == "record_revoked":
                assert event.record_id is not None
                self._revoked_seq[event.record_id] = event.seq
            elif event.kind == "record_confirmed":
                assert event.record_id is not None
                self._confirmed_seq[event.record_id] = event.seq
            elif event.kind == "record_archived":
                assert event.record_id is not None
                self._visibility[event.record_id] = "archived"
            elif event.kind == "record_unarchived":
                assert event.record_id is not None
                self._visibility[event.record_id] = "active"
        self._prepared = True

    def prepare(self) -> dict[str, Any]:
        self._consume()
        return {"mode": "flat-log", "events_consumed": len(self._log)}

    def retrieve(self, query: str, *, limit: int, budget_chars: int) -> RetrievalResult:
        start = time.perf_counter()
        if not self._prepared:
            self._consume()
        query_tokens = tokenize_query(query)
        scored: list[tuple[int, int, str, dict[str, Any]]] = []
        for record_id, record in self._records.items():
            if self._visibility.get(record_id, "active") != "active":
                continue
            if record_id in self._revoked_seq:
                continue
            score = _score_overlap(query_tokens, f"{record['record_type']} {record['text']}")
            if score <= 0:
                continue
            scored.append((score, int(record["seq"]), record_id, record))
        scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        selected = scored[:limit]
        chunks: list[str] = []
        records: list[dict[str, Any]] = []
        total = 0
        for score, seq, record_id, record in selected:
            line = (
                f"seq={seq} kind=record record_id={record_id} type={record['record_type']} "
                f"visibility={self._visibility.get(record_id, 'active')} inputs={record['inputs']} "
                f"verified={record['verified_inputs']} supersedes={record['supersedes']} "
                f"text={record['text']}"
            )
            if chunks and total + 1 + len(line) > budget_chars:
                continue
            if not chunks and len(line) > budget_chars:
                line = line[:budget_chars]
            chunks.append(line)
            total += len(line) + (1 if len(chunks) > 1 else 0)
            records.append(
                {
                    "record_id": record_id,
                    "type": record["record_type"],
                    "score": float(score),
                    "snippet": str(record["text"])[:240],
                    "visibility": self._visibility.get(record_id, "active"),
                }
            )
        context = "\n".join(chunks)
        elapsed = (time.perf_counter() - start) * 1000.0
        return RetrievalResult(
            records=records,
            context_text=context,
            raw_output_text=context,
            accesses=1,
            cli_calls=0,
            latency_ms=elapsed,
        )

    def propose_recheck(self) -> RecheckResult:
        start = time.perf_counter()
        if not self._prepared:
            self._consume()
        proposed: list[str] = []
        for record_id, record in sorted(self._records.items(), key=lambda kv: int(kv[1]["seq"])):
            if self._visibility.get(record_id, "active") != "active":
                continue
            confirmed = int(self._confirmed_seq.get(record_id, 0))
            deps = list(dict.fromkeys([*record["inputs"], *record["verified_inputs"]]))
            for dep in deps:
                revoke_seq = self._revoked_seq.get(dep)
                if revoke_seq is not None and revoke_seq > confirmed:
                    proposed.append(record_id)
                    break
        elapsed = (time.perf_counter() - start) * 1000.0
        return RecheckResult(
            proposed=sorted(proposed),
            advisory=[],
            accesses=1,
            cli_calls=0,
            latency_ms=elapsed,
            details={"algorithm": "flat-log one-hop declared-revoke scan"},
        )


class DagmemArm(MemoryArm):
    """Real dagmem arm backed by the outbox projector and native CLI queries."""

    name = "dagmem"

    def __init__(
        self,
        ledger: Ledger,
        scope: tuple[str, str, str],
        projector: DagmemProjector,
    ) -> None:
        self.ledger = ledger
        self.scope = scope
        self.projector = projector

    def prepare(self) -> dict[str, Any]:
        return self.projector.project_pending()

    def retrieve(self, query: str, *, limit: int, budget_chars: int) -> RetrievalResult:
        start_calls = self.projector.cli_counter.count
        start = time.perf_counter()
        context = self.projector.context(
            self.scope, query, budget_chars=budget_chars
        )
        # Use native search for structured top-k records under the same limit.
        search = self.projector.search(self.scope, query, limit=limit)
        cli_calls = self.projector.cli_counter.count - start_calls
        elapsed = (time.perf_counter() - start) * 1000.0
        # Context text is what gets injected; search output is tool metadata.
        raw_output = context["text"]
        return RetrievalResult(
            records=search["results"],
            context_text=context["text"],
            raw_output_text=raw_output,
            accesses=cli_calls,
            cli_calls=cli_calls,
            latency_ms=elapsed,
        )

    def propose_recheck(self) -> RecheckResult:
        """Return only native dagmem review/export output as recheck proposals.

        In the three-arm ablation the dagmem arm must reflect what the real
        dagmem binary's own graph queries suggest. The Python independent
        evaluator is never consulted here: its role is validation/robustness
        checking in ``recheck_report`` and dedicated edge-case tests.
        """
        start_calls = self.projector.cli_counter.count
        start = time.perf_counter()
        native = self.projector.native_recheck_suggestions(self.scope)
        cli_calls = self.projector.cli_counter.count - start_calls
        elapsed = (time.perf_counter() - start) * 1000.0
        suggested = list(native["native_suggested"])
        return RecheckResult(
            proposed=suggested,
            advisory=list(suggested),
            native_missed=[],
            native_extra_unvalidated=[],
            accesses=cli_calls,
            cli_calls=cli_calls,
            latency_ms=elapsed,
            details={
                "algorithm": "native dagmem review + export effective status only",
                "native_review_ids": native["native_review_ids"],
                "native_effective_nonvalid": native["native_effective_nonvalid"],
                "native_suggested": suggested,
            },
        )

__all__ = [
    "DagmemArm",
    "FlatLogArm",
    "NoMemoryArm",
    "tokenize_query",
]
