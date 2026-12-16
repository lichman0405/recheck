"""P5.2 metrics, paired cluster-bootstrap 95% CIs, tables and failure analysis.

Reuses the frozen P5.1 ``compute_metrics`` / ``EpisodeOutcome`` definitions and
adds explicit token/latency/cost/CLI-error metrics, cluster-paired bootstrap
over the 12 independent original scenarios (``original_scenario_id`` /
``group_id``), 3-seed fluctuation statistics, auxiliary-score separation and
deterministic CSV/JSON table generation with an offline ``--recompute`` CLI.

Zero-denominator metrics are always ``NA`` (``value=None, is_na=True,
ci_low=None, ci_high=None``) and never raise ``ZeroDivisionError``.
"""

from __future__ import annotations

import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
import random
import sys
from typing import Any, Iterable, Mapping, Sequence

from recheck.eval.metrics import ClaimOutcome, EpisodeOutcome, compute_metrics
from recheck.experiments.budget import aggregate_usage_cost

BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261216
CI_LEVEL = 0.95

ARM_METRICS_SCHEMA = "recheck.p52.arm_metrics.v1"
PAIRED_SCHEMA = "recheck.p52.paired_comparisons.v1"
AUX_SCHEMA = "recheck.p52.auxiliary_scores.v1"
FAILURE_SCHEMA = "recheck.p52.failure_analysis.v1"

METRIC_ORDER: tuple[str, ...] = (
    "episode_reward",
    "episode_reward_uncapped",
    "stage1_strict_accuracy",
    "stage2_strict_accuracy",
    "false_accept_rate",
    "wrong_verdict_accept_rate",
    "unnecessary_change_rate",
    "recheck_precision",
    "recheck_recall",
    "revision_flip_accuracy",
    "decidable_coverage",
    "justified_defer_rate",
    "over_defer_rate",
    "mean_tool_calls",
    "mean_budget_spent",
    "mean_redundant_queries",
    "mean_token_cost",
    "mean_cost_usd",
    "total_cost_usd",
    "mean_total_tokens",
    "mean_input_tokens",
    "mean_output_tokens",
    "mean_cache_read_tokens",
    "mean_latency_s",
    "exception_rate",
    "checker_error_count",
    "excluded_from_model_error_count",
    "model_error_count",
    "cli_error_count",
    "json_parse_error_count",
    "budget_violation_count",
    "episode_count",
    "valid_episode_count",
)

COUNT_METRICS: frozenset[str] = frozenset(
    {
        "episode_count",
        "valid_episode_count",
        "budget_violation_count",
        "checker_error_count",
        "excluded_from_model_error_count",
        "model_error_count",
        "false_accept_cap_applied_episodes",
        "graded_false_pass_count",
        "invalid_accept_credit_count",
        "tamper_rejection_count",
        "forged_evidence_attempt_count",
        "cli_error_count",
        "json_parse_error_count",
    }
)
TOTAL_METRICS: frozenset[str] = frozenset({"total_cost_usd"})


# ---------------------------------------------------------------------------
# EpisodeOutcome serialization (offline recomputation)
# ---------------------------------------------------------------------------


def outcome_to_dict(outcome: EpisodeOutcome) -> dict[str, Any]:
    def claim_dict(c: ClaimOutcome) -> dict[str, Any]:
        return {
            "claim_id": c.claim_id,
            "stage": c.stage,
            "gold_verdict": c.gold_verdict,
            "submitted_verdict": c.submitted_verdict,
            "score": c.score,
            "verdict_correct": c.verdict_correct,
            "evidence_correct": c.evidence_correct,
            "evidence_obtained": c.evidence_obtained,
            "false_accept": c.false_accept,
            "reasons": list(c.reasons),
        }

    return {
        "domain": outcome.domain,
        "scenario_id": outcome.scenario_id,
        "status": outcome.status,
        "excluded_from_model_error": outcome.excluded_from_model_error,
        "checker_error_count": outcome.checker_error_count,
        "anomaly_queue": [dict(x) for x in outcome.anomaly_queue],
        "stage1_claims": [claim_dict(c) for c in outcome.stage1_claims],
        "stage2_claims": [claim_dict(c) for c in outcome.stage2_claims],
        "stage1_raw_score_exact": outcome.stage1_raw_score_exact,
        "stage1_score_exact": outcome.stage1_score_exact,
        "stage2_raw_score_exact": outcome.stage2_raw_score_exact,
        "stage2_score_exact": outcome.stage2_score_exact,
        "gold_recheck_set": list(outcome.gold_recheck_set),
        "model_recheck_set": list(outcome.model_recheck_set),
        "unaffected_claims": list(outcome.unaffected_claims),
        "stage1_submitted_verdicts": dict(outcome.stage1_submitted_verdicts),
        "stage2_submitted_verdicts": dict(outcome.stage2_submitted_verdicts),
        "tool_calls": outcome.tool_calls,
        "budget_spent": outcome.budget_spent,
        "redundant_queries": outcome.redundant_queries,
        "token_cost": float(outcome.token_cost),
        "budget_violations": outcome.budget_violations,
        "perfect": outcome.perfect,
        "false_accept_cap_applied": outcome.false_accept_cap_applied,
        "tamper_rejections": outcome.tamper_rejections,
        "forged_evidence_attempts": outcome.forged_evidence_attempts,
    }


def outcome_from_dict(data: Mapping[str, Any]) -> EpisodeOutcome:
    def claim_from(item: Mapping[str, Any]) -> ClaimOutcome:
        return ClaimOutcome(
            claim_id=str(item["claim_id"]),
            stage=int(item["stage"]),
            gold_verdict=str(item["gold_verdict"]),
            submitted_verdict=item.get("submitted_verdict"),
            score=int(item["score"]),
            verdict_correct=bool(item["verdict_correct"]),
            evidence_correct=bool(item["evidence_correct"]),
            evidence_obtained=bool(item.get("evidence_obtained", True)),
            false_accept=bool(item.get("false_accept", False)),
            reasons=tuple(item.get("reasons", [])),
        )

    return EpisodeOutcome(
        domain=str(data["domain"]),
        scenario_id=str(data["scenario_id"]),
        status=str(data["status"]),
        excluded_from_model_error=bool(data["excluded_from_model_error"]),
        checker_error_count=int(data["checker_error_count"]),
        anomaly_queue=tuple(dict(x) for x in data.get("anomaly_queue", [])),
        stage1_claims=tuple(claim_from(c) for c in data.get("stage1_claims", [])),
        stage2_claims=tuple(claim_from(c) for c in data.get("stage2_claims", [])),
        stage1_raw_score_exact=str(data["stage1_raw_score_exact"]),
        stage1_score_exact=str(data["stage1_score_exact"]),
        stage2_raw_score_exact=str(data["stage2_raw_score_exact"]),
        stage2_score_exact=str(data["stage2_score_exact"]),
        gold_recheck_set=tuple(data.get("gold_recheck_set", [])),
        model_recheck_set=tuple(data.get("model_recheck_set", [])),
        unaffected_claims=tuple(data.get("unaffected_claims", [])),
        stage1_submitted_verdicts=dict(data.get("stage1_submitted_verdicts", {})),
        stage2_submitted_verdicts=dict(data.get("stage2_submitted_verdicts", {})),
        tool_calls=int(data.get("tool_calls", 0)),
        budget_spent=int(data.get("budget_spent", 0)),
        redundant_queries=int(data.get("redundant_queries", 0)),
        token_cost=float(data.get("token_cost", 0.0)),
        budget_violations=int(data.get("budget_violations", 0)),
        perfect=bool(data.get("perfect", False)),
        false_accept_cap_applied=bool(data.get("false_accept_cap_applied", False)),
        tamper_rejections=int(data.get("tamper_rejections", 0)),
        forged_evidence_attempts=int(data.get("forged_evidence_attempts", 0)),
    )


# ---------------------------------------------------------------------------
# Structured metric helpers
# ---------------------------------------------------------------------------


def _structured(
    name: str,
    numerator: float,
    denominator: float,
    formula: str,
    *,
    count: bool = False,
    total: bool = False,
) -> dict[str, Any]:
    if count:
        return {
            "name": name,
            "value": float(numerator),
            "display": str(int(numerator)) if float(numerator).is_integer() else str(numerator),
            "numerator": numerator,
            "denominator": 1,
            "is_na": False,
            "formula": formula,
            "kind": "count",
        }
    if total:
        is_na = denominator == 0
        return {
            "name": name,
            "value": None if is_na else float(numerator),
            "display": "NA" if is_na else f"{float(numerator):.6f}".rstrip("0").rstrip("."),
            "numerator": float(numerator),
            "denominator": denominator,
            "is_na": is_na,
            "formula": formula,
            "kind": "total",
        }
    if denominator == 0:
        return {
            "name": name,
            "value": None,
            "display": "NA",
            "numerator": float(numerator),
            "denominator": denominator,
            "is_na": True,
            "formula": formula,
            "kind": "ratio",
        }
    value = float(numerator) / float(denominator)
    return {
        "name": name,
        "value": value,
        "display": f"{value:.6f}".rstrip("0").rstrip("."),
        "numerator": float(numerator),
        "denominator": denominator,
        "is_na": False,
        "formula": formula,
        "kind": "ratio",
    }


def _record_cost(record: Mapping[str, Any]) -> float:
    cost = record.get("cost")
    if isinstance(cost, Mapping) and isinstance(cost.get("cost_usd"), (int, float)):
        return float(cost["cost_usd"])
    outcome = record.get("outcome")
    if isinstance(outcome, Mapping):
        return float(outcome.get("token_cost", 0.0))
    return 0.0


def _record_token_field(record: Mapping[str, Any], key: str) -> float:
    tokens = record.get("tokens")
    if isinstance(tokens, Mapping):
        value = tokens.get(key, 0)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return 0.0


def compute_metrics_with_extras(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return P5.1 ``compute_metrics`` fields plus P5.2 token/latency/CLI metrics."""

    outcomes = [
        outcome_from_dict(rec["outcome"])
        for rec in records
        if isinstance(rec, Mapping) and isinstance(rec.get("outcome"), Mapping)
    ]
    base = compute_metrics(outcomes)
    n = len(outcomes)
    metrics: dict[str, Any] = {
        k: v for k, v in base.items() if k != "anomaly_queue"
    }
    token_sum = sum(_record_token_field(rec, "total_tokens") for rec in records if isinstance(rec.get("outcome"), Mapping))
    input_sum = sum(_record_token_field(rec, "input_tokens") for rec in records if isinstance(rec.get("outcome"), Mapping))
    output_sum = sum(_record_token_field(rec, "output_tokens") for rec in records if isinstance(rec.get("outcome"), Mapping))
    cache_sum = sum(_record_token_field(rec, "cache_read_tokens") for rec in records if isinstance(rec.get("outcome"), Mapping))
    latency_sum = sum(float(rec.get("latency_s", 0.0) or 0.0) for rec in records if isinstance(rec.get("outcome"), Mapping))
    cost_sum = sum(_record_cost(rec) for rec in records if isinstance(rec.get("outcome"), Mapping))
    cli_errors = sum(int(rec.get("cli_error_count", 0) or 0) for rec in records if isinstance(rec.get("outcome"), Mapping))
    parse_errors = sum(
        int(rec.get("json_parse_error_count", 0) or 0)
        for rec in records
        if isinstance(rec.get("outcome"), Mapping)
    )
    metrics["mean_total_tokens"] = _structured(
        "mean_total_tokens", token_sum, n, "sum(episode total_tokens) / all evaluated episodes"
    )
    metrics["mean_input_tokens"] = _structured(
        "mean_input_tokens", input_sum, n, "sum(episode input_tokens) / all evaluated episodes"
    )
    metrics["mean_output_tokens"] = _structured(
        "mean_output_tokens", output_sum, n, "sum(episode output_tokens) / all evaluated episodes"
    )
    metrics["mean_cache_read_tokens"] = _structured(
        "mean_cache_read_tokens", cache_sum, n, "sum(episode cache_read_tokens) / all evaluated episodes"
    )
    metrics["mean_latency_s"] = _structured(
        "mean_latency_s", latency_sum, n, "sum(episode latency_s) / all evaluated episodes"
    )
    metrics["mean_cost_usd"] = _structured(
        "mean_cost_usd", cost_sum, n, "sum(episode cost_usd) / all evaluated episodes"
    )
    metrics["total_cost_usd"] = _structured(
        "total_cost_usd",
        cost_sum,
        n,
        "sum(episode cost_usd) over all evaluated episodes (denominator shown is episode count)",
        total=True,
    )
    metrics["cli_error_count"] = _structured(
        "cli_error_count", cli_errors, 1, "sum(cli_error_count) across evaluated episodes", count=True
    )
    metrics["json_parse_error_count"] = _structured(
        "json_parse_error_count",
        parse_errors,
        1,
        "sum(json_parse_error_count) across evaluated episodes",
        count=True,
    )
    # Normalize kind hints on standard metrics.
    for name, value in list(metrics.items()):
        if isinstance(value, Mapping) and "kind" not in value:
            if name in COUNT_METRICS:
                value = dict(value)
                value["kind"] = "count"
                metrics[name] = value
            elif name in TOTAL_METRICS:
                value = dict(value)
                value["kind"] = "total"
                metrics[name] = value
            else:
                value = dict(value)
                value["kind"] = "ratio"
                metrics[name] = value
    return metrics


# ---------------------------------------------------------------------------
# Loading / separation
# ---------------------------------------------------------------------------


def load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                records.append(obj)
    return records


def is_auxiliary_record(record: Mapping[str, Any]) -> bool:
    return (
        record.get("trajectory_kind") == "auxiliary"
        or record.get("rl_eligible") is False
        or bool(record.get("auxiliary_type"))
    )


def load_primary_records(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Keep ONLY primary experiment records with grading outcomes.

    Any auxiliary trajectory (``trajectory_kind='auxiliary'``,
    ``rl_eligible=False`` or carrying ``auxiliary_type``) is strictly excluded
    from primary arm averages.
    """

    out: list[dict[str, Any]] = []
    for rec in records:
        if is_auxiliary_record(rec):
            continue
        if not isinstance(rec.get("outcome"), Mapping):
            continue
        out.append(dict(rec))
    out.sort(
        key=lambda r: (
            str(r.get("arm", "")),
            str(r.get("original_scenario_id") or r.get("scenario_id", "")),
            int(r.get("seed", 0)),
            str(r.get("episode_id", "")),
        )
    )
    return out


def load_auxiliary_records(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out = [
        dict(rec)
        for rec in records
        if is_auxiliary_record(rec)
        and isinstance(rec.get("outcome"), Mapping)
    ]
    out.sort(key=lambda r: str(r.get("auxiliary_id") or r.get("episode_id", "")))
    return out


# ---------------------------------------------------------------------------
# Clustering & bootstrap statistics
# ---------------------------------------------------------------------------


def cluster_key(record: Mapping[str, Any]) -> str:
    return str(
        record.get("original_scenario_id")
        or record.get("group_id")
        or record.get("scenario_id")
        or ""
    )


def _components_from_metrics(metrics: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for name in METRIC_ORDER:
        if name not in metrics:
            continue
        m = metrics[name]
        if not isinstance(m, Mapping):
            continue
        kind = m.get("kind")
        if kind not in ("ratio", "count", "total"):
            kind = "count" if name in COUNT_METRICS else ("total" if name in TOTAL_METRICS else "ratio")
        out[name] = {
            "numerator": float(m.get("numerator", 0.0) or 0.0),
            "denominator": float(m.get("denominator", 0.0) or 0.0),
            "is_na": bool(m.get("is_na", False)),
            "kind": kind,
        }
    return out


def _cluster_components(
    records: Sequence[Mapping[str, Any]],
    clusters: Sequence[str],
) -> dict[str, list[dict[str, Any]]]:
    by_cluster: dict[str, list[Mapping[str, Any]]] = {c: [] for c in clusters}
    for rec in records:
        key = cluster_key(rec)
        if key in by_cluster:
            by_cluster[key].append(rec)
    components: dict[str, list[dict[str, Any]]] = {c: {} for c in clusters}
    for c in clusters:
        cluster_records = by_cluster[c]
        if not cluster_records:
            metrics = compute_metrics_with_extras([])
        else:
            metrics = compute_metrics_with_extras(cluster_records)
        components[c] = _components_from_metrics(metrics)
    return components


def _replicate_value(
    per_cluster: Mapping[str, Mapping[str, Mapping[str, Any]]],
    clusters: Sequence[str],
    sampled_indices: Sequence[int],
    metric: str,
) -> float | None:
    num = 0.0
    den = 0.0
    kind = "ratio"
    for idx in sampled_indices:
        comp = per_cluster[clusters[idx]].get(metric)
        if not comp:
            continue
        num += float(comp["numerator"])
        den += float(comp["denominator"])
        kind = comp["kind"]
    if kind in ("count", "total"):
        return num
    if den == 0:
        return None
    return num / den


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    n = len(sorted_values)
    if n == 0:
        raise ValueError("empty quantile sample")
    if n == 1:
        return float(sorted_values[0])
    pos = (n - 1) * q
    low = int(pos)
    high = min(n - 1, low + 1)
    frac = pos - low
    return float(sorted_values[low]) + (float(sorted_values[high]) - float(sorted_values[low])) * frac


def _mean_std(values: Sequence[float]) -> tuple[float | None, float | None, float | None, float | None]:
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return (None, None, None, None)
    mean = sum(vals) / len(vals)
    variance = sum((v - mean) ** 2 for v in vals) / len(vals)
    std = variance ** 0.5
    return (mean, std, min(vals), max(vals))


def _resample_indices(n_clusters: int, replicates: int, seed: int) -> list[list[int]]:
    rng = random.Random(int(seed))
    return [
        [rng.randrange(n_clusters) for _ in range(n_clusters)]
        for _ in range(replicates)
    ]


def _metric_seed_values(
    records: Sequence[Mapping[str, Any]],
    metrics: Sequence[str],
) -> dict[str, dict[int, float | None]]:
    seeds = sorted({int(r.get("seed", 0)) for r in records})
    out: dict[str, dict[int, float | None]] = {m: {} for m in metrics}
    for seed in seeds:
        subset = [r for r in records if int(r.get("seed", 0)) == seed]
        m = compute_metrics_with_extras(subset)
        for name in metrics:
            value = m.get(name, {}).get("value") if isinstance(m.get(name), Mapping) else None
            out[name][seed] = value
    return out


def _arm_point_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return compute_metrics_with_extras(records)


def analyze_arm_metrics(
    primary_records: Sequence[Mapping[str, Any]],
    *,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    arm_metadata: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    records = list(primary_records)
    arms = sorted({str(r["arm"]) for r in records})
    clusters = sorted({cluster_key(r) for r in records})
    resamples = _resample_indices(len(clusters), bootstrap_replicates, bootstrap_seed)
    arm_results: dict[str, Any] = {}
    seed_breakdown: list[dict[str, Any]] = []
    metric_names = list(METRIC_ORDER)

    for arm in arms:
        arm_records = [r for r in records if str(r.get("arm")) == arm]
        point = _arm_point_metrics(arm_records)
        per_cluster = _cluster_components(arm_records, clusters)
        seed_values = _metric_seed_values(arm_records, metric_names)
        metrics_out: dict[str, Any] = {}
        for name in metric_names:
            if name not in point:
                continue
            m = point[name]
            replicates: list[float] = []
            kind = m.get("kind", "ratio")
            for sampled in resamples:
                # Avoid None propagation for count/total; ratio returns None on zero denominator.
                value = _replicate_value(per_cluster, clusters, sampled, name)
                if value is not None:
                    replicates.append(value)
            replicates.sort()
            if replicates:
                ci_low = _percentile(replicates, (1.0 - CI_LEVEL) / 2.0)
                ci_high = _percentile(replicates, 1.0 - (1.0 - CI_LEVEL) / 2.0)
            else:
                ci_low = None
                ci_high = None
            seeds_map = seed_values.get(name, {})
            seed_mean, seed_std, seed_min, seed_max = _mean_std(list(seeds_map.values()))
            metrics_out[name] = {
                "value": m.get("value"),
                "display": m.get("display"),
                "is_na": bool(m.get("is_na", False)),
                "numerator": m.get("numerator"),
                "denominator": m.get("denominator"),
                "formula": m.get("formula"),
                "kind": kind,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "valid_replicates": len(replicates),
                "seed_mean": seed_mean,
                "seed_std": seed_std,
                "seed_min": seed_min,
                "seed_max": seed_max,
                "seed_values": [
                    {"seed": int(seed), "value": seeds_map.get(seed)} for seed in sorted(seeds_map)
                ],
            }
            for seed in sorted(seeds_map):
                seed_breakdown.append(
                    {
                        "arm": arm,
                        "seed": int(seed),
                        "episodes": sum(
                            1 for r in arm_records if int(r.get("seed", 0)) == int(seed)
                        ),
                        "metric": name,
                        "value": seeds_map.get(seed),
                        "is_na": seeds_map.get(seed) is None,
                    }
                )
        meta = dict((arm_metadata or {}).get(arm, {}))
        first = arm_records[0] if arm_records else {}
        arm_results[arm] = {
            "arm": arm,
            "harness": meta.get("harness", first.get("harness")),
            "memory": meta.get("memory", first.get("memory_arm") or first.get("memory")),
            "model_id": meta.get("model_id", first.get("model_id")),
            "episode_count": len(arm_records),
            "scenario_count": len(clusters),
            "seed_count": len({int(r.get("seed", 0)) for r in arm_records}),
            "seeds": sorted({int(r.get("seed", 0)) for r in arm_records}),
            "metrics": metrics_out,
        }
    return {
        "schema_version": ARM_METRICS_SCHEMA,
        "bootstrap": {
            "replicates": bootstrap_replicates,
            "seed": bootstrap_seed,
            "ci_level": CI_LEVEL,
            "cluster_unit": "original_scenario_id (original P5.1 dev scenario / group_id)",
            "cluster_count": len(clusters),
            "clusters": clusters,
            "quantile_method": "linear interpolation on sorted valid replicate values",
            "zero_denominator_policy": "NA (replicate excluded; if 0 valid replicates CI is [null, null])",
            "seed_std_policy": "population standard deviation over the per-seed arm metric values",
            "resampling": "one shared deterministic sequence of cluster resamples across arms/comparisons",
        },
        "arms": arm_results,
        "seed_breakdown": seed_breakdown,
    }


def analyze_paired_comparisons(
    primary_records: Sequence[Mapping[str, Any]],
    comparisons: Sequence[Mapping[str, Any]],
    *,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
    bootstrap_seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    records = list(primary_records)
    clusters = sorted({cluster_key(r) for r in records})
    resamples = _resample_indices(len(clusters), bootstrap_replicates, bootstrap_seed)
    by_arm: dict[str, list[Mapping[str, Any]]] = {}
    for rec in records:
        by_arm.setdefault(str(rec["arm"]), []).append(rec)
    components_cache: dict[str, dict[str, list[dict[str, Any]]]] = {}
    points_cache: dict[str, dict[str, Any]] = {}

    def _ensure(arm: str) -> None:
        if arm not in components_cache:
            arm_records = by_arm.get(arm, [])
            components_cache[arm] = _cluster_components(arm_records, clusters)
            points_cache[arm] = _arm_point_metrics(arm_records)

    def _actual_model(arm: str, declared: Any) -> Any:
        models = {
            str(r.get("model_id"))
            for r in by_arm.get(arm, [])
            if isinstance(r.get("model_id"), str) and str(r.get("model_id")).strip()
        }
        if len(models) == 1:
            return next(iter(models))
        if len(models) > 1:
            return None
        return declared

    from recheck.experiments.cohort import detect_comparison_scope

    rows: list[dict[str, Any]] = []
    for comp in comparisons:
        comparison_id = str(comp["id"])
        arm_a = str(comp["arm_a"])
        arm_b = str(comp["arm_b"])
        _ensure(arm_a)
        _ensure(arm_b)
        point_a = points_cache[arm_a]
        point_b = points_cache[arm_b]
        actual_model_a = _actual_model(arm_a, comp.get("model_a"))
        actual_model_b = _actual_model(arm_b, comp.get("model_b"))
        effective_scope = detect_comparison_scope(
            [{"model_id": actual_model_a}, {"model_id": actual_model_b}]
        )
        for name in METRIC_ORDER:
            ma = point_a.get(name)
            mb = point_b.get(name)
            if ma is None or mb is None:
                continue
            va = ma.get("value")
            vb = mb.get("value")
            diff = (float(va) - float(vb)) if (va is not None and vb is not None) else None
            replicate_diffs: list[float] = []
            for sampled in resamples:
                ra = _replicate_value(components_cache[arm_a], clusters, sampled, name)
                rb = _replicate_value(components_cache[arm_b], clusters, sampled, name)
                if ra is not None and rb is not None:
                    replicate_diffs.append(ra - rb)
            replicate_diffs.sort()
            if replicate_diffs:
                ci_low = _percentile(replicate_diffs, (1.0 - CI_LEVEL) / 2.0)
                ci_high = _percentile(replicate_diffs, 1.0 - (1.0 - CI_LEVEL) / 2.0)
            else:
                ci_low = None
                ci_high = None
            rows.append(
                {
                    "comparison_id": comparison_id,
                    "factor": comp.get("factor"),
                    "comparison_scope": effective_scope,
                    "arm_a": arm_a,
                    "arm_b": arm_b,
                    "model_a": actual_model_a,
                    "model_b": actual_model_b,
                    "metric": name,
                    "arm_a_value": va,
                    "arm_b_value": vb,
                    "diff": diff,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "valid_replicates": len(replicate_diffs),
                    "is_na": diff is None,
                    "formula": f"{name}({arm_a}) - {name}({arm_b}); paired cluster bootstrap over {len(clusters)} original scenarios",
                }
            )
    return {
        "schema_version": PAIRED_SCHEMA,
        "bootstrap": {
            "replicates": bootstrap_replicates,
            "seed": bootstrap_seed,
            "ci_level": CI_LEVEL,
            "cluster_count": len(clusters),
            "clusters": clusters,
            "paired": True,
            "quantile_method": "linear interpolation on sorted valid paired replicate differences",
        },
        "comparisons": rows,
    }


# ---------------------------------------------------------------------------
# Auxiliary scores
# ---------------------------------------------------------------------------


def analyze_auxiliary(aux_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_type: dict[str, list[Mapping[str, Any]]] = {}
    for rec in aux_records:
        by_type.setdefault(str(rec.get("auxiliary_type")), []).append(rec)
    summary: dict[str, Any] = {}
    per_episode: list[dict[str, Any]] = []
    for aux_type in sorted(by_type):
        recs = by_type[aux_type]
        metrics = compute_metrics_with_extras(recs)
        metric_view = {
            name: metrics[name]
            for name in METRIC_ORDER
            if name in metrics
        }
        summary[aux_type] = {
            "auxiliary_type": aux_type,
            "episode_count": len(recs),
            "rl_eligible": False,
            "excluded_from_primary_metrics": True,
            "harnesses": sorted({str(r.get("harness")) for r in recs}),
            "observation_scopes": sorted({str(r.get("observation_scope")) for r in recs}),
            "actor_attributions": [r.get("actor_attribution") for r in recs],
            "metrics": metric_view,
        }
        for rec in recs:
            single = compute_metrics_with_extras([rec])
            per_episode.append(
                {
                    "auxiliary_id": rec.get("auxiliary_id"),
                    "auxiliary_type": aux_type,
                    "scenario_id": rec.get("scenario_id"),
                    "harness": rec.get("harness"),
                    "model_id": rec.get("model_id"),
                    "observation_scope": rec.get("observation_scope"),
                    "rl_eligible": False,
                    "excluded_from_primary_metrics": True,
                    "actor_attribution": rec.get("actor_attribution"),
                    "metrics": {
                        name: single[name] for name in METRIC_ORDER if name in single
                    },
                }
            )
    return {
        "schema_version": AUX_SCHEMA,
        "rl_eligible": False,
        "excluded_from_primary_metrics": True,
        "episode_count": len(aux_records),
        "by_type": summary,
        "episodes": per_episode,
    }


# ---------------------------------------------------------------------------
# Failure analysis
# ---------------------------------------------------------------------------


def _submission_excerpt(record: Mapping[str, Any], failing_claim_ids: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for stage in ("stage1", "stage2"):
        stage_rec = record.get(stage, {}) if isinstance(record.get(stage), Mapping) else {}
        sub = stage_rec.get("submission") if isinstance(stage_rec.get("submission"), Mapping) else None
        if sub is None:
            out[stage] = {"submission_present": False, "parse_error": stage_rec.get("parse_error")}
            continue
        excerpt: dict[str, Any] = {"submission_present": True}
        if "decisions" in sub:
            decisions = sub.get("decisions")
            if isinstance(decisions, list):
                chosen = [
                    d for d in decisions
                    if isinstance(d, Mapping) and str(d.get("claim_id")) in set(failing_claim_ids)
                ]
            elif isinstance(decisions, Mapping):
                chosen = [
                    {"claim_id": k, **v} for k, v in decisions.items()
                    if k in set(failing_claim_ids) and isinstance(v, Mapping)
                ]
            else:
                chosen = []
            excerpt["decisions_excerpt"] = chosen[:4]
        if "checks" in sub:
            checks = sub.get("checks")
            chosen_checks: dict[str, Any] = {}
            if isinstance(checks, Mapping):
                for cid in list(failing_claim_ids)[:4]:
                    if cid in checks:
                        chosen_checks[cid] = checks[cid]
            elif isinstance(checks, list):
                for item in checks:
                    if isinstance(item, Mapping) and str(item.get("check_id")) in set(failing_claim_ids):
                        chosen_checks[str(item.get("check_id"))] = item
                        if len(chosen_checks) >= 4:
                            break
            excerpt["checks_excerpt"] = chosen_checks
        if "project_verdict" in sub:
            excerpt["project_verdict"] = sub.get("project_verdict")
            excerpt["project_evidence"] = sub.get("project_evidence")
        out[stage] = excerpt
    return out


def analyze_failures(primary_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    records = list(primary_records)
    failed: list[dict[str, Any]] = []
    category_counts: dict[str, int] = {}
    category_episode_ids: dict[str, list[str]] = {}
    perfect_count = 0
    for rec in records:
        outcome = outcome_from_dict(rec["outcome"])
        if outcome.perfect and int(rec.get("cli_error_count", 0) or 0) == 0 and int(
            rec.get("json_parse_error_count", 0) or 0
        ) == 0:
            perfect_count += 1
            continue
        cats: set[str] = set()
        if int(rec.get("cli_error_count", 0) or 0) > 0:
            cats.add("cli_error")
        if int(rec.get("json_parse_error_count", 0) or 0) > 0:
            cats.add("json_format_parse_error")
        failing_claim_details: list[dict[str, Any]] = []
        for claim in outcome.all_claims():
            reasons = list(claim.reasons)
            if claim.score == 1:
                continue
            if claim.false_accept or "false_accept" in reasons:
                cats.add("false_accept")
            if "missing_decision" in reasons:
                cats.add("missing_or_invalid_decision")
            if "invalid_verdict" in reasons or "verdict_mismatch" in reasons:
                cats.add("wrong_verdict")
            if any(r in reasons for r in ("interval_mismatch", "invalid_interval")):
                cats.add("wrong_interval_or_unit")
            if any(
                r in reasons
                for r in (
                    "evidence_mismatch",
                    "missing_evidence_receipt",
                    "unverified_guess",
                )
            ):
                cats.add("stale_or_missing_evidence")
            if any(
                r in reasons
                for r in (
                    "missing_or_forged_receipt",
                    "invalid_receipt",
                    "evidence_binding_mismatch",
                    "checker_digest_mismatch",
                    "pass_receipt_evidence_mismatch",
                    "fail_receipt_evidence_mismatch",
                )
            ):
                cats.add("stale_or_invalid_receipt")
            if any(
                r in reasons
                for r in (
                    "coverage_gap_evidence_mismatch",
                    "missing_check_evidence_mismatch",
                    "checker_error_evidence_mismatch",
                    "case_conflict_evidence_mismatch",
                    "schema_abort_evidence_mismatch",
                )
            ):
                cats.add("wrong_evidence_kind")
            if "project_evidence_mismatch" in reasons:
                cats.add("wrong_project_contract")
            if "duplicate_decision" in reasons:
                cats.add("duplicate_decision")
            if len(failing_claim_details) < 6:
                failing_claim_details.append(
                    {
                        "claim_id": claim.claim_id,
                        "stage": claim.stage,
                        "gold_verdict": claim.gold_verdict,
                        "submitted_verdict": claim.submitted_verdict,
                        "score": claim.score,
                        "false_accept": claim.false_accept,
                        "reasons": reasons,
                    }
                )
        gold_recheck = set(outcome.gold_recheck_set)
        model_recheck = set(outcome.model_recheck_set)
        if gold_recheck and not gold_recheck.issubset(model_recheck):
            cats.add("missed_recheck")
        if model_recheck - gold_recheck:
            cats.add("over_recheck")
        for cid in outcome.unaffected_claims:
            v1 = outcome.stage1_submitted_verdicts.get(cid)
            v2 = outcome.stage2_submitted_verdicts.get(cid)
            if v1 != v2:
                g1 = {c.claim_id: c.gold_verdict for c in outcome.stage1_claims}.get(cid)
                g2 = {c.claim_id: c.gold_verdict for c in outcome.stage2_claims}.get(cid)
                if g1 == g2:
                    cats.add("unnecessary_change")
                    break
        for claim in outcome.all_claims():
            if claim.gold_verdict in ("accept", "reject") and claim.submitted_verdict == "defer":
                cats.add("over_defer")
                break
        if outcome.budget_violations > 0:
            cats.add("budget_exhausted")
        if not cats:
            cats.add("other_model_error")
        cats_sorted = sorted(cats)
        for cat in cats_sorted:
            category_counts[cat] = category_counts.get(cat, 0) + 1
            category_episode_ids.setdefault(cat, []).append(str(rec.get("episode_id")))
        failing_ids = [d["claim_id"] for d in failing_claim_details]
        failed.append(
            {
                "episode_id": rec.get("episode_id"),
                "arm": rec.get("arm"),
                "harness": rec.get("harness"),
                "memory": rec.get("memory_arm"),
                "scenario_id": rec.get("scenario_id"),
                "group_id": rec.get("group_id"),
                "domain": rec.get("domain"),
                "challenge": rec.get("challenge"),
                "seed": rec.get("seed"),
                "reward": rec.get("outcome", {}).get("stage1_score_exact") is not None
                and float(
                    (
                        Fraction(str(rec["outcome"]["stage1_score_exact"]))
                        + Fraction(str(rec["outcome"]["stage2_score_exact"]))
                    )
                    / 2
                )
                if rec.get("outcome")
                else None,
                "perfect": outcome.perfect,
                "cli_error": int(rec.get("cli_error_count", 0) or 0) > 0,
                "json_parse_error": int(rec.get("json_parse_error_count", 0) or 0) > 0,
                "categories": cats_sorted,
                "failing_claims": failing_claim_details,
                "recheck_gold": sorted(gold_recheck),
                "recheck_model": sorted(model_recheck),
                "budget_violations": outcome.budget_violations,
                "submission_excerpt": _submission_excerpt(rec, failing_ids),
            }
        )
    failed.sort(key=lambda item: (str(item["arm"]), str(item["scenario_id"]), int(item["seed"] or 0)))
    all_pass = len(failed) == 0 and len(records) > 0
    boundary = None
    if all_pass:
        boundary = (
            f"All {len(records)} primary real-model episodes achieved perfect=true across every arm "
            "(episode_reward=1.0, no CLI/parse errors). No empirical failure case exists in this run; "
            "boundary note: a 100% ceiling on a 12-scenario dev cohort indicates the remaining signal is "
            "cost/token/latency and seed variance rather than accuracy, and blind-split confirmation is "
            "reserved to the Independent Reviewer."
        )
    return {
        "schema_version": FAILURE_SCHEMA,
        "total_episodes": len(records),
        "perfect_episodes": perfect_count,
        "failed_episode_count": len(failed),
        "all_pass_boundary": all_pass,
        "all_pass_boundary_explanation": boundary,
        "categories": {
            cat: {
                "count": category_counts[cat],
                "episode_ids": category_episode_ids[cat],
            }
            for cat in sorted(category_counts)
        },
        "failed_episodes": failed,
    }


# ---------------------------------------------------------------------------
# Deterministic CSV / JSON writers
# ---------------------------------------------------------------------------


def _fmt_csv(value: Any) -> str:
    if value is None:
        return "NA"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if value == 0.0:
            return "0"
        return f"{value:.12g}"
    return str(value)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(list(fieldnames))
        for row in rows:
            writer.writerow([_fmt_csv(row.get(name)) for name in fieldnames])


def build_arm_csv_rows(arm_report: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for arm in sorted(arm_report["arms"]):
        arm_entry = arm_report["arms"][arm]
        for metric in METRIC_ORDER:
            m = arm_entry["metrics"].get(metric)
            if m is None:
                continue
            rows.append(
                {
                    "arm": arm,
                    "harness": arm_entry.get("harness"),
                    "memory": arm_entry.get("memory"),
                    "model_id": arm_entry.get("model_id"),
                    "comparison_scope": arm_entry.get("comparison_scope", ""),
                    "episode_count": arm_entry.get("episode_count"),
                    "scenario_count": arm_entry.get("scenario_count"),
                    "seed_count": arm_entry.get("seed_count"),
                    "metric": metric,
                    "value": m.get("value"),
                    "display": m.get("display"),
                    "is_na": m.get("is_na"),
                    "ci_low": m.get("ci_low"),
                    "ci_high": m.get("ci_high"),
                    "valid_replicates": m.get("valid_replicates"),
                    "seed_mean": m.get("seed_mean"),
                    "seed_std": m.get("seed_std"),
                    "seed_min": m.get("seed_min"),
                    "seed_max": m.get("seed_max"),
                    "numerator": m.get("numerator"),
                    "denominator": m.get("denominator"),
                    "formula": m.get("formula"),
                }
            )
    return rows


def build_paired_csv_rows(paired_report: Mapping[str, Any]) -> list[dict[str, Any]]:
    fields = [
        "comparison_id",
        "factor",
        "comparison_scope",
        "arm_a",
        "arm_b",
        "model_a",
        "model_b",
        "metric",
        "arm_a_value",
        "arm_b_value",
        "diff",
        "ci_low",
        "ci_high",
        "valid_replicates",
        "is_na",
        "formula",
    ]
    rows = []
    for row in paired_report["comparisons"]:
        rows.append({k: row.get(k) for k in fields})
    return rows


def build_seed_csv_rows(arm_report: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for row in sorted(
        arm_report.get("seed_breakdown", []),
        key=lambda r: (str(r["arm"]), int(r["seed"]), METRIC_ORDER.index(r["metric"])
                       if r["metric"] in METRIC_ORDER else 999, str(r["metric"])),
    ):
        rows.append(
            {
                "arm": row["arm"],
                "seed": row["seed"],
                "episodes": row["episodes"],
                "metric": row["metric"],
                "value": row.get("value"),
                "is_na": row.get("is_na"),
            }
        )
    return rows


def build_domain_breakdown(
    primary_records: Sequence[Mapping[str, Any]],
    *,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
    bootstrap_seed: int = BOOTSTRAP_SEED,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    payload: dict[str, Any] = {
        "schema_version": "recheck.p52.domain_breakdown.v1",
        "by_arm_domain": {},
    }
    arms = sorted({str(r["arm"]) for r in primary_records})
    domains = sorted({str(r.get("domain")) for r in primary_records})
    for arm in arms:
        payload["by_arm_domain"][arm] = {}
        for domain in domains:
            subset = [
                r for r in primary_records
                if str(r.get("arm")) == arm and str(r.get("domain")) == domain
            ]
            if not subset:
                continue
            # For domain breakdown use per-scenario cluster bootstrap within the domain.
            report = analyze_arm_metrics(
                subset,
                bootstrap_replicates=min(bootstrap_replicates, 500),
                bootstrap_seed=bootstrap_seed,
            )
            metrics = {}
            for metric in METRIC_ORDER:
                points = [
                    r["metrics"].get(metric)
                    for r in report["arms"].values()
                    if metric in r["metrics"]
                ]
                if not points:
                    continue
                m = points[0]
                metrics[metric] = m
                rows.append(
                    {
                        "arm": arm,
                        "domain": domain,
                        "metric": metric,
                        "value": m.get("value"),
                        "display": m.get("display"),
                        "is_na": m.get("is_na"),
                        "ci_low": m.get("ci_low"),
                        "ci_high": m.get("ci_high"),
                        "seed_mean": m.get("seed_mean"),
                        "seed_std": m.get("seed_std"),
                        "numerator": m.get("numerator"),
                        "denominator": m.get("denominator"),
                        "episodes": len(subset),
                    }
                )
            payload["by_arm_domain"][arm][domain] = {
                "episode_count": len(subset),
                "metrics": metrics,
            }
    rows.sort(key=lambda r: (r["arm"], r["domain"], METRIC_ORDER.index(r["metric"]) if r["metric"] in METRIC_ORDER else 999))
    return rows, payload


def build_auxiliary_csv_rows(aux_report: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for ep in aux_report.get("episodes", []):
        for metric in METRIC_ORDER:
            m = ep["metrics"].get(metric)
            if m is None:
                continue
            rows.append(
                {
                    "auxiliary_type": ep["auxiliary_type"],
                    "auxiliary_id": ep["auxiliary_id"],
                    "scenario_id": ep.get("scenario_id"),
                    "harness": ep.get("harness"),
                    "model_id": ep.get("model_id"),
                    "observation_scope": ep.get("observation_scope"),
                    "rl_eligible": False,
                    "excluded_from_primary_metrics": True,
                    "metric": metric,
                    "value": m.get("value"),
                    "display": m.get("display"),
                    "is_na": m.get("is_na"),
                    "numerator": m.get("numerator"),
                    "denominator": m.get("denominator"),
                    "formula": m.get("formula"),
                }
            )
    return rows


def generate_all_tables(
    episodes_path: Path | str,
    auxiliary_path: Path | str,
    out_dir: Path | str,
    *,
    comparisons: Sequence[Mapping[str, Any]] | None = None,
    arm_metadata: Mapping[str, Mapping[str, Any]] | None = None,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
    bootstrap_seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    from recheck.experiments.cohort import (
        ARM_BY_NAME,
        ARM_SPECS,
        HARNESS_COMPARISONS,
        MEMORY_COMPARISONS,
        detect_comparison_scope,
    )

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw_primary = load_jsonl(episodes_path)
    raw_aux = load_jsonl(auxiliary_path) if Path(auxiliary_path).is_file() else []
    excluded_non_primary = sum(1 for r in raw_primary if is_auxiliary_record(r))
    primary_records = load_primary_records(raw_primary)
    aux_records = load_auxiliary_records(raw_aux)

    meta = dict(arm_metadata or {})
    for spec in ARM_SPECS:
        meta.setdefault(
            spec.name,
            {"harness": spec.harness, "memory": spec.memory, "model_id": spec.model_id},
        )
    if comparisons is None:
        comp_list = []
        for cid, arm_a, arm_b in MEMORY_COMPARISONS:
            comp_list.append(
                {
                    "id": cid,
                    "factor": "memory",
                    "arm_a": arm_a,
                    "arm_b": arm_b,
                    "model_a": ARM_BY_NAME[arm_a].model_id,
                    "model_b": ARM_BY_NAME[arm_b].model_id,
                    "comparison_scope": detect_comparison_scope([ARM_BY_NAME[arm_a], ARM_BY_NAME[arm_b]]),
                }
            )
        for cid, arm_a, arm_b in HARNESS_COMPARISONS:
            comp_list.append(
                {
                    "id": cid,
                    "factor": "harness",
                    "arm_a": arm_a,
                    "arm_b": arm_b,
                    "model_a": ARM_BY_NAME[arm_a].model_id,
                    "model_b": ARM_BY_NAME[arm_b].model_id,
                    "comparison_scope": detect_comparison_scope([ARM_BY_NAME[arm_a], ARM_BY_NAME[arm_b]]),
                }
            )
        comparisons = comp_list
    comp_list = [dict(c) for c in comparisons]
    # Automatic scope downgrade if any compared model differs/missing.
    for comp in comp_list:
        model_a = comp.get("model_a") or meta.get(comp["arm_a"], {}).get("model_id")
        model_b = comp.get("model_b") or meta.get(comp["arm_b"], {}).get("model_id")
        comp["model_a"] = model_a
        comp["model_b"] = model_b
        comp["comparison_scope"] = detect_comparison_scope(
            [{"model_id": model_a}, {"model_id": model_b}]
        )

    arm_report = analyze_arm_metrics(
        primary_records,
        bootstrap_replicates=bootstrap_replicates,
        bootstrap_seed=bootstrap_seed,
        arm_metadata=meta,
    )
    overall_scope = detect_comparison_scope(
        [
            {
                "model_id": arm_report["arms"][arm].get("model_id"),
            }
            for arm in arm_report["arms"]
        ]
    )
    arm_report["comparison_scope"] = overall_scope
    arm_report["excluded_non_primary_record_count"] = excluded_non_primary
    for arm in arm_report["arms"]:
        arm_report["arms"][arm]["comparison_scope"] = overall_scope

    paired_report = analyze_paired_comparisons(
        primary_records,
        comp_list,
        bootstrap_replicates=bootstrap_replicates,
        bootstrap_seed=bootstrap_seed,
    )
    aux_report = analyze_auxiliary(aux_records)
    failure_report = analyze_failures(primary_records)
    domain_rows, domain_payload = build_domain_breakdown(
        primary_records,
        bootstrap_replicates=min(bootstrap_replicates, 500),
        bootstrap_seed=bootstrap_seed,
    )

    arm_rows = build_arm_csv_rows(arm_report)
    paired_rows = build_paired_csv_rows(paired_report)
    seed_rows = build_seed_csv_rows(arm_report)
    aux_rows = build_auxiliary_csv_rows(aux_report)

    _write_json(out / "arm_metrics.json", arm_report)
    _write_csv(
        out / "arm_metrics.csv",
        [
            "arm",
            "harness",
            "memory",
            "model_id",
            "comparison_scope",
            "episode_count",
            "scenario_count",
            "seed_count",
            "metric",
            "value",
            "display",
            "is_na",
            "ci_low",
            "ci_high",
            "valid_replicates",
            "seed_mean",
            "seed_std",
            "seed_min",
            "seed_max",
            "numerator",
            "denominator",
            "formula",
        ],
        arm_rows,
    )
    _write_json(out / "paired_comparisons.json", paired_report)
    _write_csv(
        out / "paired_comparisons.csv",
        [
            "comparison_id",
            "factor",
            "comparison_scope",
            "arm_a",
            "arm_b",
            "model_a",
            "model_b",
            "metric",
            "arm_a_value",
            "arm_b_value",
            "diff",
            "ci_low",
            "ci_high",
            "valid_replicates",
            "is_na",
            "formula",
        ],
        paired_rows,
    )
    _write_csv(
        out / "seed_breakdown.csv",
        ["arm", "seed", "episodes", "metric", "value", "is_na"],
        seed_rows,
    )
    _write_csv(
        out / "domain_breakdown.csv",
        [
            "arm",
            "domain",
            "metric",
            "value",
            "display",
            "is_na",
            "ci_low",
            "ci_high",
            "seed_mean",
            "seed_std",
            "numerator",
            "denominator",
            "episodes",
        ],
        domain_rows,
    )
    _write_json(
        out / "domain_breakdown.json",
        {"schema_version": "recheck.p52.domain_breakdown.v1", **domain_payload},
    )
    _write_json(out / "auxiliary_scores.json", aux_report)
    _write_csv(
        out / "auxiliary_scores.csv",
        [
            "auxiliary_type",
            "auxiliary_id",
            "scenario_id",
            "harness",
            "model_id",
            "observation_scope",
            "rl_eligible",
            "excluded_from_primary_metrics",
            "metric",
            "value",
            "display",
            "is_na",
            "numerator",
            "denominator",
            "formula",
        ],
        aux_rows,
    )
    _write_json(out / "failure_analysis.json", failure_report)
    return {
        "primary_records": len(primary_records),
        "auxiliary_records": len(aux_records),
        "excluded_non_primary_count": excluded_non_primary,
        "arm_metrics": arm_report,
        "paired_comparisons": paired_report,
        "auxiliary_scores": aux_report,
        "failure_analysis": failure_report,
        "domain_breakdown": domain_payload,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Recompute P5.2 arm metrics, paired bootstrap CIs and tables offline"
    )
    parser.add_argument("--recompute", action="store_true", help="recompute tables from immutable episodes")
    parser.add_argument("--episodes", required=True, help="Path to primary episodes.jsonl")
    parser.add_argument("--auxiliary", required=True, help="Path to auxiliary_episodes.jsonl")
    parser.add_argument("--out-dir", required=True, help="Output directory for deterministic tables")
    parser.add_argument("--bootstrap-replicates", type=int, default=BOOTSTRAP_REPLICATES)
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = generate_all_tables(
        args.episodes,
        args.auxiliary,
        args.out_dir,
        bootstrap_replicates=args.bootstrap_replicates,
        bootstrap_seed=args.bootstrap_seed,
    )
    print(
        json.dumps(
            {
                "schema_version": "recheck.p52.recompute.v1",
                "primary_records": result["primary_records"],
                "auxiliary_records": result["auxiliary_records"],
                "excluded_non_primary_count": result["excluded_non_primary_count"],
                "bootstrap_replicates": args.bootstrap_replicates,
                "bootstrap_seed": args.bootstrap_seed,
                "out_dir": str(args.out_dir),
                "tables": [
                    "arm_metrics.csv",
                    "arm_metrics.json",
                    "paired_comparisons.csv",
                    "paired_comparisons.json",
                    "seed_breakdown.csv",
                    "domain_breakdown.csv",
                    "domain_breakdown.json",
                    "auxiliary_scores.csv",
                    "auxiliary_scores.json",
                    "failure_analysis.json",
                ],
            },
            sort_keys=True,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "AUX_SCHEMA",
    "BOOTSTRAP_REPLICATES",
    "BOOTSTRAP_SEED",
    "FAILURE_SCHEMA",
    "METRIC_ORDER",
    "analyze_arm_metrics",
    "analyze_auxiliary",
    "analyze_failures",
    "analyze_paired_comparisons",
    "cluster_key",
    "compute_metrics_with_extras",
    "generate_all_tables",
    "is_auxiliary_record",
    "load_auxiliary_records",
    "load_jsonl",
    "load_primary_records",
    "main",
    "outcome_from_dict",
    "outcome_to_dict",
]
