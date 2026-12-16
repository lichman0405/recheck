"""Controlled three-arm memory ablation runner and scoring (P4.1).

Truth sets are *not* computed here: the caller supplies an independent blind
oracle (``tests/memory_reference.py``) that is decoupled from the projector and
from every arm.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path
import time
from typing import Any, Callable, Iterable

from recheck.core.ledger import Ledger
from recheck.memory.arms import DagmemArm, FlatLogArm, NoMemoryArm
from recheck.memory.interface import (
    TOKEN_RULE_V1,
    ArmScenarioResult,
    deterministic_tokens,
)
from recheck.memory.projector import DagmemProjector
from recheck.memory.schema import record_memory_event
from recheck.memory.scenarios import AblationScenario

ARM_NAMES: tuple[str, ...] = ("no-memory", "flat-log", "dagmem")


def encode_scenario_into_ledger(
    ledger: Ledger,
    scenario: AblationScenario,
    *,
    owner: str = "ablation-writer",
) -> tuple[Any, int]:
    """Write one scenario's memory events into the authoritative ledger."""
    scope = scenario.scope
    lease = ledger.acquire_lease(*scope, owner, ttl_seconds=7200.0)
    token = lease.to_token()
    version = ledger.get_scope_version(scope)
    ledger.initialize_budget(
        token,
        amount=0,
        idempotency_key=f"{scenario.scenario_id}:budget-init",
        expected_version=version,
    )
    for event in scenario.events:
        record_memory_event(
            ledger,
            token,
            event,
            idempotency_key=f"{scenario.scenario_id}:{event.event_id}",
        )
    return token, len(scenario.events)


def score_proposals(truth: Iterable[str], proposed: Iterable[str]) -> dict[str, Any]:
    truth_set = set(truth)
    proposed_set = set(proposed)
    tp = len(truth_set & proposed_set)
    fp = len(proposed_set - truth_set)
    fn = len(truth_set - proposed_set)
    truth_total = len(truth_set)
    proposed_total = len(proposed_set)
    return {
        "truth_total": truth_total,
        "proposed_total": proposed_total,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "missed_recheck_rate": (fn / truth_total) if truth_total else 0.0,
        "recheck_recall": (tp / truth_total) if truth_total else 0.0,
        "recheck_precision": (tp / proposed_total) if proposed_total else 0.0,
        "mischange_rate": (fp / proposed_total) if proposed_total else 0.0,
    }


def _aggregate_arm(
    results: list[ArmScenarioResult],
    truth_by_scenario: dict[str, set[str]],
) -> dict[str, Any]:
    totals = {
        "truth_total": 0,
        "proposed_total": 0,
        "true_positives": 0,
        "false_positives": 0,
        "false_negatives": 0,
    }
    accesses = 0
    cli_calls = 0
    injected = 0
    tool_tokens = 0
    latency = 0.0
    context_chars = 0
    for result in results:
        scored = score_proposals(truth_by_scenario[result.scenario_id], result.proposed)
        for key in totals:
            totals[key] += int(scored[key])
        accesses += result.accesses
        cli_calls += result.cli_calls
        injected += result.injected_context_tokens
        tool_tokens += result.tool_output_tokens
        latency += result.latency_ms
        context_chars += result.context_chars
    scenario_count = len(results)
    truth_total = totals["truth_total"]
    proposed_total = totals["proposed_total"]
    tp = totals["true_positives"]
    fp = totals["false_positives"]
    fn = totals["false_negatives"]
    return {
        **totals,
        "scenario_count": scenario_count,
        "missed_recheck_rate": (fn / truth_total) if truth_total else 0.0,
        "recheck_recall": (tp / truth_total) if truth_total else 0.0,
        "recheck_precision": (tp / proposed_total) if proposed_total else 0.0,
        "mischange_rate": (fp / proposed_total) if proposed_total else 0.0,
        "access_total": accesses,
        "access_mean": (accesses / scenario_count) if scenario_count else 0.0,
        "cli_calls_total": cli_calls,
        "cli_calls_mean": (cli_calls / scenario_count) if scenario_count else 0.0,
        "injected_context_tokens_total": injected,
        "injected_context_tokens_mean": (injected / scenario_count) if scenario_count else 0.0,
        "tool_output_tokens_total": tool_tokens,
        "tool_output_tokens_mean": (tool_tokens / scenario_count) if scenario_count else 0.0,
        "context_chars_total": context_chars,
        "context_chars_mean": (context_chars / scenario_count) if scenario_count else 0.0,
        "total_latency_ms": latency,
        "mean_latency_ms": (latency / scenario_count) if scenario_count else 0.0,
    }


def run_ablation(
    scenarios: list[AblationScenario],
    truth_provider: Callable[[Any, AblationScenario], set[str]],
    *,
    work_dir: Path,
    binary: Path | str | None = None,
    backend_factory: Callable[[Path], Any] | None = None,
    projector_name: str = "dagmem-ablation-projector-v1",
    arm_names: tuple[str, ...] = ARM_NAMES,
) -> dict[str, Any]:
    """Run all requested arms on the same scenarios and budget."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    ledger_root = work_dir / "ledger"
    projector_dir = work_dir / "projector"
    ledger = Ledger(ledger_root)
    projector = DagmemProjector(
        ledger,
        projector_dir,
        binary=binary,
        backend_factory=backend_factory,
        projector_name=projector_name,
    )
    per_scenario: list[dict[str, Any]] = []
    results_by_arm: dict[str, list[ArmScenarioResult]] = {name: [] for name in arm_names}
    truth_by_scenario: dict[str, set[str]] = {}
    started = time.perf_counter()
    try:
        for scenario in scenarios:
            encode_scenario_into_ledger(ledger, scenario)
            decoded_events = projector.memory_events(scenario.scope)
            truth = set(truth_provider(decoded_events, scenario))
            truth_by_scenario[scenario.scenario_id] = truth
            entry: dict[str, Any] = {
                "scenario_id": scenario.scenario_id,
                "category": scenario.category,
                "event_count": len(decoded_events),
                "queries": list(scenario.queries),
                "limit": scenario.limit,
                "budget_chars": scenario.budget_chars,
                "truth_recheck": sorted(truth),
                "arms": {},
            }
            for name in arm_names:
                if name == "no-memory":
                    arm = NoMemoryArm(ledger, scenario.scope)
                elif name == "flat-log":
                    arm = FlatLogArm(ledger, scenario.scope)
                elif name == "dagmem":
                    arm = DagmemArm(ledger, scenario.scope, projector)
                else:  # pragma: no cover
                    raise ValueError(f"Unknown arm {name!r}")
                result = arm.run_scenario(
                    scenario.scenario_id,
                    scenario.category,
                    scenario.queries,
                    limit=scenario.limit,
                    budget_chars=scenario.budget_chars,
                )
                results_by_arm[name].append(result)
                scored = score_proposals(truth, result.proposed)
                entry["arms"][name] = {
                    **result.to_dict(),
                    **scored,
                }
            per_scenario.append(entry)
    finally:
        projector.close()
        ledger.close()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    aggregate = {
        name: _aggregate_arm(results_by_arm[name], truth_by_scenario) for name in arm_names
    }
    by_category: dict[str, dict[str, Any]] = {}
    for category in sorted({scenario.category for scenario in scenarios}):
        by_category[category] = {}
        for name in arm_names:
            subset = [r for r in results_by_arm[name] if r.category == category]
            by_category[category][name] = _aggregate_arm(subset, truth_by_scenario)
    return {
        "schema_version": "recheck.p41.ablation.v2",
        "seed": scenarios[0].seed if scenarios else None,
        "scenario_count": len(scenarios),
        "token_rule": TOKEN_RULE_V1,
        "token_rule_name": "TOKEN_RULE_V1 ceil(unicode_chars/4)",
        "arms": aggregate,
        "by_category": by_category,
        "per_scenario": per_scenario,
        "total_elapsed_ms": elapsed_ms,
    }


def write_summary_csv(results: dict[str, Any], path: Path) -> None:
    columns = [
        "category",
        "arm",
        "scenario_count",
        "truth_total",
        "proposed_total",
        "true_positives",
        "false_positives",
        "false_negatives",
        "missed_recheck_rate",
        "recheck_precision",
        "recheck_recall",
        "mischange_rate",
        "access_total",
        "access_mean",
        "cli_calls_total",
        "cli_calls_mean",
        "injected_context_tokens_total",
        "injected_context_tokens_mean",
        "tool_output_tokens_total",
        "tool_output_tokens_mean",
        "total_latency_ms",
        "mean_latency_ms",
    ]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    for arm_name in ARM_NAMES:
        if arm_name not in results["arms"]:
            continue
        row = {"category": "ALL", "arm": arm_name, **results["arms"][arm_name]}
        writer.writerow({key: row.get(key) for key in columns})
    for category in sorted(results.get("by_category", {})):
        for arm_name in ARM_NAMES:
            agg = results["by_category"][category].get(arm_name)
            if agg is None:
                continue
            row = {"category": category, "arm": arm_name, **agg}
            writer.writerow({key: row.get(key) for key in columns})
    path.write_text(buffer.getvalue(), encoding="utf-8")

def render_markdown_table(results: dict[str, Any]) -> str:
    headers = [
        "Arm",
        "Scenarios",
        "Accesses (total / mean)",
        "Injected tokens (total / mean)",
        "Tool output tokens (total / mean)",
        "Missed recheck rate",
        "Recheck precision",
        "Recheck recall",
        "Mischange rate",
        "Latency ms (total / mean)",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for arm_name in ARM_NAMES:
        agg = results["arms"].get(arm_name)
        if agg is None:
            continue
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{arm_name}`",
                    str(agg["scenario_count"]),
                    f"{agg['access_total']} / {agg['access_mean']:.2f}",
                    f"{agg['injected_context_tokens_total']} / {agg['injected_context_tokens_mean']:.2f}",
                    f"{agg['tool_output_tokens_total']} / {agg['tool_output_tokens_mean']:.2f}",
                    f"{agg['missed_recheck_rate']:.4f}",
                    f"{agg['recheck_precision']:.4f}",
                    f"{agg['recheck_recall']:.4f}",
                    f"{agg['mischange_rate']:.4f}",
                    f"{agg['total_latency_ms']:.1f} / {agg['mean_latency_ms']:.2f}",
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def render_category_markdown_table(results: dict[str, Any]) -> str:
    headers = [
        "Category",
        "Arm",
        "Scenarios",
        "Truth",
        "Proposed",
        "TP",
        "FP",
        "FN",
        "Missed recheck rate",
        "Recheck precision",
        "Recheck recall",
        "Mischange rate",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for category in sorted(results.get("by_category", {})):
        for arm_name in ARM_NAMES:
            agg = results["by_category"][category].get(arm_name)
            if agg is None:
                continue
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"`{category}`",
                        f"`{arm_name}`",
                        str(agg["scenario_count"]),
                        str(agg["truth_total"]),
                        str(agg["proposed_total"]),
                        str(agg["true_positives"]),
                        str(agg["false_positives"]),
                        str(agg["false_negatives"]),
                        f"{agg['missed_recheck_rate']:.4f}",
                        f"{agg['recheck_precision']:.4f}",
                        f"{agg['recheck_recall']:.4f}",
                        f"{agg['mischange_rate']:.4f}",
                    ]
                )
                + " |"
            )
    return "\n".join(lines)


__all__ = [
    "ARM_NAMES",
    "encode_scenario_into_ledger",
    "render_category_markdown_table",
    "render_markdown_table",
    "run_ablation",
    "score_proposals",
    "write_summary_csv",
]
