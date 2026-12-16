"""Deterministic multi-hop / revision / revoke / archive / distractor scenarios.

The generator emits only *public* scenario inputs (events, queries, budget).
Ground-truth answers are produced independently by the blind oracle in
``tests/memory_reference.py``, never by this module or by any memory arm.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any

from recheck.core.graph import SourceScope
from recheck.memory.schema import MemoryEvent

SHARED_TEMPLATE = (
    "This version preserves the shared laboratory measurement reporting template sentence "
    "across all protocol revisions without change"
)

CATEGORIES: tuple[str, ...] = (
    "multihop",
    "revision",
    "revoke_confirm_rerevoke",
    "archive_revoke",
    "distractor_shared_template",
    "scope_gap_missing_edge",
)


@dataclass(frozen=True)
class AblationScenario:
    scenario_id: str
    experiment_id: str
    branch_id: str
    episode_id: str
    category: str
    events: tuple[MemoryEvent, ...]
    queries: tuple[str, ...]
    limit: int
    budget_chars: int
    seed: int

    @property
    def scope(self) -> tuple[str, str, str]:
        return (self.experiment_id, self.branch_id, self.episode_id)

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "experiment_id": self.experiment_id,
            "branch_id": self.branch_id,
            "episode_id": self.episode_id,
            "category": self.category,
            "queries": list(self.queries),
            "limit": self.limit,
            "budget_chars": self.budget_chars,
            "events": [event.to_dict() for event in self.events],
        }


def _scope(domain: str, source: str | None, instrument: str | None, complete: bool = True) -> dict[str, Any]:
    return SourceScope(
        domain=domain,
        source_id=source,
        instrument_id=instrument,
        is_complete=complete,
    ).to_dict()


class _Builder:
    def __init__(self, scenario_id: str) -> None:
        self.scenario_id = scenario_id
        self.events: list[MemoryEvent] = []

    def _next_seq(self) -> int:
        return len(self.events) + 1

    def _push(self, kind: str, **fields: Any) -> MemoryEvent:
        seq = self._next_seq()
        event = MemoryEvent(
            seq=seq,
            event_id=f"{self.scenario_id}-e{seq:03d}",
            kind=kind,
            **fields,
        )
        self.events.append(event)
        return event

    def add(
        self,
        record_id: str,
        record_type: str,
        text: str,
        *,
        scope: dict[str, Any] | None,
        inputs: list[str] | None = None,
        verified_inputs: list[str] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> MemoryEvent:
        return self._push(
            "record_added",
            record_id=record_id,
            record_type=record_type,
            text=text,
            inputs=tuple(inputs or ()),
            verified_inputs=tuple(verified_inputs or ()),
            scope=scope,
            extra=extra or {},
        )

    def revise(
        self,
        record_id: str,
        supersedes: str,
        record_type: str,
        text: str,
        *,
        scope: dict[str, Any] | None,
        inputs: list[str] | None = None,
        verified_inputs: list[str] | None = None,
    ) -> MemoryEvent:
        return self._push(
            "record_superseded",
            record_id=record_id,
            record_type=record_type,
            text=text,
            inputs=tuple(inputs or ()),
            verified_inputs=tuple(verified_inputs or ()),
            supersedes=supersedes,
            scope=scope,
        )

    def revoke(self, record_id: str, reason: str = "source retracted") -> MemoryEvent:
        return self._push("record_revoked", record_id=record_id, reason=reason)

    def confirm(self, record_id: str) -> MemoryEvent:
        return self._push("record_confirmed", record_id=record_id, reason="reviewed")

    def archive(self, record_id: str) -> MemoryEvent:
        return self._push("record_archived", record_id=record_id)

    def unarchive(self, record_id: str) -> MemoryEvent:
        return self._push("record_unarchived", record_id=record_id)


def _make_scenario(index: int, seed: int, category: str) -> AblationScenario:
    rng = random.Random(seed * 10007 + index)
    sid = f"sc{index:03d}"
    b = _Builder(sid)
    domain = rng.choice(("materials", "software"))
    source_a = f"src{chr(ord('A') + index % 5)}"
    inst_a = f"inst{index % 3}"
    scope_main = _scope(domain, source_a, inst_a)
    scope_other = _scope(domain, "srcZ", "inst9")
    tag = f"scenario{index:03d} batch{index % 7}"
    template = f"{SHARED_TEMPLATE} {tag}"

    # Every scenario starts with a reliable base chain so that at least one
    # ground-truth recheck item exists.
    b.add(
        "ev_base",
        "evidence",
        f"measurement baseline evidence alpha {tag} calibration protocol",
        scope=scope_main,
    )
    b.add(
        "cl_mid",
        "claim",
        f"claim mid measurement baseline derived from evidence alpha {tag}",
        scope=scope_main,
        verified_inputs=["ev_base"],
    )
    b.add(
        "cl_leaf",
        "claim",
        f"claim leaf measurement baseline downstream of claim mid alpha {tag}",
        scope=scope_main,
        verified_inputs=["cl_mid"],
    )
    b.add(
        "ev_side",
        "evidence",
        f"independent side evidence beta {tag} separate instrument",
        scope=_scope(domain, f"srcS{index % 4}", f"instS{index % 4}"),
    )
    b.add(
        "cl_side",
        "claim",
        f"independent side claim beta {tag} unrelated to main chain",
        scope=_scope(domain, f"srcS{index % 4}", f"instS{index % 4}"),
        verified_inputs=["ev_side"],
    )

    if category == "multihop":
        b.add(
            "cl_hop3",
            "claim",
            f"third hop downstream claim gamma {tag} depends on claim leaf",
            scope=scope_main,
            verified_inputs=["cl_leaf"],
        )
        b.revoke("ev_base", "primary measurement retracted")
        if index % 2 == 0:
            b.revoke("ev_side", "side instrument drift")
    elif category == "revision":
        b.add(
            "ev_base_v2",
            "evidence",
            f"{template} revised measurement baseline alpha v2 updated values",
            scope=scope_main,
        )
        # Build explicit supersede event (new record was added with a plain
        # record_added above only for schema purposes? No: use revise cleanly.)
        b.events.pop()
        b.revise(
            "ev_base_v2",
            "ev_base",
            "evidence",
            f"{template} revised measurement baseline alpha v2 updated values",
            scope=scope_main,
        )
        b.add(
            "cl_distractor",
            "claim",
            f"{template} unrelated distractor claim beta {tag}",
            scope=_scope(domain, f"srcS{index % 4}", f"instS{index % 4}"),
            verified_inputs=["ev_side"],
        )
    elif category == "revoke_confirm_rerevoke":
        b.revoke("ev_base", "first retraction")
        b.confirm("cl_mid")
        if index % 2 == 0:
            b.confirm("cl_leaf")
        b.revoke("ev_base", "second retraction after review")
        if index % 3 == 0:
            b.revoke("ev_side", "side retraction")
    elif category == "archive_revoke":
        b.archive("ev_base")
        b.revoke("ev_base", "archived upstream revoked")
        b.add(
            "cl_extra",
            "claim",
            f"extra active claim delta {tag} depends on archived evidence base",
            scope=scope_main,
            verified_inputs=["ev_base"],
        )
        if index % 2 == 0:
            b.revoke("ev_side", "side evidence retracted")
        else:
            b.confirm("cl_side")
    elif category == "distractor_shared_template":
        # Revision reusing the shared template (ancestor-chain exception), an
        # unrelated record sharing the same template, plus a wrong declared
        # edge from a disjoint-scope node.
        b.revise(
            "ev_base_v2",
            "ev_base",
            "evidence",
            f"{template} revised measurement baseline alpha v2 template reuse",
            scope=scope_main,
        )
        b.add(
            "cl_ancestor",
            "claim",
            f"{template} claim summarizing revised baseline alpha {tag}",
            scope=scope_main,
            verified_inputs=["ev_base_v2"],
        )
        b.add(
            "ev_unrelated",
            "evidence",
            f"{template} unrelated evidence omega {tag}",
            scope=scope_other,
        )
        b.add(
            "ev_other_ok",
            "evidence",
            f"reliable other-scope evidence sigma {tag}",
            scope=scope_other,
        )
        # Wrong declared edge: cl_wrong_edge declares ev_unrelated as input even
        # though its reliable verified dependency is ev_other_ok; native dagmem
        # will flag it as suspect when ev_unrelated is revoked, while the
        # independent domain check (verified edges + complete scope) does not.
        b.add(
            "cl_wrong_edge",
            "claim",
            f"claim with wrong declared edge epsilon {tag}",
            scope=scope_other,
            inputs=["ev_unrelated"],
            verified_inputs=["ev_other_ok"],
        )
        b.revoke("ev_unrelated", "unrelated source retracted")
        b.revoke("ev_side", "side retraction")
    elif category == "scope_gap_missing_edge":
        # Missing edge: a claim in the same source scope with no verified
        # dependency; conservative scope expansion must include it.
        b.add(
            "cl_gap",
            "claim",
            f"coverage gap claim theta {tag} silent dependency on base source",
            scope=scope_main,
        )
        b.add(
            "cl_incomplete",
            "claim",
            f"incomplete scope claim iota {tag} overlapping main source",
            scope=_scope(domain, source_a, None, complete=False),
            verified_inputs=["ev_side"],
        )
        b.revoke("ev_base", "base source retracted for scope expansion")
        b.add(
            "cl_late_ok",
            "claim",
            f"late claim kappa {tag} relies on side evidence only",
            scope=_scope(domain, "srcS9", "instS9"),
            verified_inputs=["ev_side"],
        )
    else:  # pragma: no cover
        raise ValueError(category)

    # Extra distractor noise varying by index without affecting truth.
    if index % 4 == 0:
        b.add(
            "note_noise",
            "note",
            f"note noise lambda {tag} untouched observation record",
            scope=_scope(domain, "srcNoise", "instNoise"),
        )

    queries = (
        f"measurement baseline evidence alpha scenario{index:03d}",
        f"claim measurement downstream template scenario{index:03d}",
    )
    return AblationScenario(
        scenario_id=sid,
        experiment_id=f"ablation-exp-{sid}",
        branch_id="main",
        episode_id=f"ep-{sid}",
        category=category,
        events=tuple(b.events),
        queries=queries,
        limit=4,
        budget_chars=600,
        seed=seed,
    )


def generate_scenarios(*, seed: int = 20261216, count: int = 60) -> list[AblationScenario]:
    """Generate ``count`` deterministic scenarios cycling through all categories."""
    scenarios: list[AblationScenario] = []
    for index in range(count):
        category = CATEGORIES[index % len(CATEGORIES)]
        scenarios.append(_make_scenario(index, seed, category))
    return scenarios


__all__ = [
    "AblationScenario",
    "CATEGORIES",
    "SHARED_TEMPLATE",
    "generate_scenarios",
]
