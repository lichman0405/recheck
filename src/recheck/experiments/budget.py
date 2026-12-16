"""Pre-run cost estimation, hard-stop budget guard and token/cost accounting (P5.2)."""

from __future__ import annotations

import threading
from typing import Any, Mapping

# Explicit, transparent assumed rate card (USD per 1M tokens).  Provider-reported
# USD cost is preserved when a CLI emits it; otherwise cost_usd is a clearly
# tagged rate-based estimate from observed tokens.
RATE_CARD_USD_PER_MILLION_TOKENS: dict[str, float] = {
    "input": 0.50,
    "cache_read": 0.10,
    "cache_creation": 0.50,
    "output": 2.00,
}
COST_FORMULA = (
    "rate_estimate_usd = (non_cached_input_tokens*0.50 + cache_read_tokens*0.10 + "
    "cache_creation_tokens*0.50 + output_tokens*2.00) / 1_000_000; for Claude/Pi-style usage "
    "input_tokens excludes cache tokens so non_cached_input_tokens = input_tokens; for "
    "OpenAI/Codex-style usage (cached_input_tokens present) cached tokens are a subset of "
    "input_tokens so non_cached_input_tokens = max(0, input_tokens - cached_input_tokens); "
    "total_tokens = max(provider_total_tokens, input_tokens + output_tokens + cache_read_tokens + "
    "cache_creation_tokens) for Claude/Pi-style, and max(provider_total_tokens, input_tokens + "
    "output_tokens) for Codex-style; cost_usd = provider_reported_total_cost_usd when a CLI "
    "reports a numeric USD cost, otherwise rate_estimate_usd (cost_source records which one was used)"
)
DEFAULT_ESTIMATED_COST_PER_CALL_USD = 0.06
DEFAULT_HARD_STOP_BUDGET_USD = 45.0


class BudgetExceeded(RuntimeError):
    """Raised when a call is attempted after the hard-stop cap is reached."""


class BudgetGuard:
    """Thread-safe pre-run estimator and hard-stop budget guard.

    A call is reserved at ``estimated_cost_per_call_usd`` before dispatch; the
    guard refuses to dispatch any new call whenever ``spent + reserved +
    estimated_cost_per_call_usd`` would exceed ``hard_stop_budget_usd`` (or
    when cumulative spend has already reached the cap).  A tiny cap therefore
    stops immediately with zero calls executed.
    """

    def __init__(
        self,
        *,
        hard_stop_budget_usd: float = DEFAULT_HARD_STOP_BUDGET_USD,
        estimated_cost_per_call_usd: float = DEFAULT_ESTIMATED_COST_PER_CALL_USD,
        num_episodes: int = 0,
        calls_per_episode: int = 2,
    ) -> None:
        self.hard_stop_budget_usd = float(hard_stop_budget_usd)
        self.estimated_cost_per_call_usd = float(estimated_cost_per_call_usd)
        if self.hard_stop_budget_usd < 0:
            raise ValueError("hard_stop_budget_usd must be non-negative")
        if self.estimated_cost_per_call_usd < 0:
            raise ValueError("estimated_cost_per_call_usd must be non-negative")
        self.num_episodes = int(num_episodes)
        self.calls_per_episode = int(calls_per_episode)
        self._lock = threading.RLock()
        self.spent_usd = 0.0
        self.reserved_usd = 0.0
        self.total_rate_estimate_usd = 0.0
        self.provider_reported_usd = 0.0
        self.rate_estimate_only_usd = 0.0
        self.provider_reported_calls = 0
        self.rate_estimate_calls = 0
        self.calls_started = 0
        self.calls_completed = 0
        self.hard_stopped = False
        self.hard_stop_reason: str | None = None
        self.max_single_call_usd = 0.0
        self.calls_by_arm: dict[str, int] = {}

    # ------------------------------------------------------------------
    # Pre-run estimate
    # ------------------------------------------------------------------

    def pre_run_cost_estimate(
        self,
        num_episodes: int | None = None,
        calls_per_episode: int | None = None,
    ) -> dict[str, Any]:
        episodes = self.num_episodes if num_episodes is None else int(num_episodes)
        calls = self.calls_per_episode if calls_per_episode is None else int(calls_per_episode)
        total_calls = episodes * calls
        estimate = total_calls * self.estimated_cost_per_call_usd
        return {
            "formula": "num_episodes * calls_per_episode * estimated_cost_per_call_usd",
            "num_episodes": episodes,
            "calls_per_episode": calls,
            "total_calls_estimate": total_calls,
            "estimated_cost_per_call_usd": self.estimated_cost_per_call_usd,
            "pre_run_cost_estimate_usd": round(estimate, 6),
            "hard_stop_budget_usd": self.hard_stop_budget_usd,
            "hard_stop_margin_usd": round(self.hard_stop_budget_usd - estimate, 6),
        }

    # ------------------------------------------------------------------
    # Guard
    # ------------------------------------------------------------------

    def _stop_locked(self, reason: str) -> None:
        self.hard_stopped = True
        if self.hard_stop_reason is None:
            self.hard_stop_reason = reason

    def begin_call(self, *, label: str = "", arm: str | None = None) -> dict[str, Any] | None:
        """Reserve one call or return None when the hard-stop cap is reached."""

        with self._lock:
            if self.hard_stopped:
                return None
            projected = self.spent_usd + self.reserved_usd + self.estimated_cost_per_call_usd
            if projected > self.hard_stop_budget_usd + 1e-12:
                self._stop_locked(
                    "before_call_cap_reached: "
                    f"spent={self.spent_usd:.6f} reserved={self.reserved_usd:.6f} "
                    f"next_estimate={self.estimated_cost_per_call_usd:.6f} "
                    f"cap={self.hard_stop_budget_usd:.6f}"
                )
                return None
            if self.spent_usd >= self.hard_stop_budget_usd - 1e-12 and self.hard_stop_budget_usd > 0:
                self._stop_locked(
                    f"cumulative_spend_reached_cap: spent={self.spent_usd:.6f} cap={self.hard_stop_budget_usd:.6f}"
                )
                return None
            self.reserved_usd += self.estimated_cost_per_call_usd
            self.calls_started += 1
            if arm:
                self.calls_by_arm[arm] = self.calls_by_arm.get(arm, 0) + 1
            return {"reservation_usd": self.estimated_cost_per_call_usd, "label": label}

    def finish_call(
        self,
        ticket: Mapping[str, Any],
        *,
        cost_usd: float,
        rate_estimate_usd: float,
        provider_reported_usd: float | None,
        arm: str | None = None,
    ) -> None:
        with self._lock:
            reservation = float(ticket.get("reservation_usd", self.estimated_cost_per_call_usd))
            self.reserved_usd = max(0.0, self.reserved_usd - reservation)
            actual = max(0.0, float(cost_usd))
            self.spent_usd += actual
            self.total_rate_estimate_usd += max(0.0, float(rate_estimate_usd))
            if provider_reported_usd is not None:
                self.provider_reported_usd += max(0.0, float(provider_reported_usd))
                self.provider_reported_calls += 1
            else:
                self.rate_estimate_only_usd += actual
                self.rate_estimate_calls += 1
            self.calls_completed += 1
            self.max_single_call_usd = max(self.max_single_call_usd, actual)
            if self.spent_usd >= self.hard_stop_budget_usd - 1e-12:
                self._stop_locked(
                    f"cumulative_spend_reached_cap: spent={self.spent_usd:.6f} "
                    f"cap={self.hard_stop_budget_usd:.6f}"
                )

    def release_unused(self, ticket: Mapping[str, Any]) -> None:
        """Release a reservation when a call was not dispatched."""

        with self._lock:
            reservation = float(ticket.get("reservation_usd", self.estimated_cost_per_call_usd))
            self.reserved_usd = max(0.0, self.reserved_usd - reservation)

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "hard_stop_budget_usd": self.hard_stop_budget_usd,
                "estimated_cost_per_call_usd": self.estimated_cost_per_call_usd,
                "calls_started": self.calls_started,
                "calls_completed": self.calls_completed,
                "spent_usd": round(self.spent_usd, 6),
                "reserved_usd": round(self.reserved_usd, 6),
                "total_rate_estimate_usd": round(self.total_rate_estimate_usd, 6),
                "all_calls_rate_estimate_reference_usd": round(self.total_rate_estimate_usd, 6),
                "provider_reported_usd": round(self.provider_reported_usd, 6),
                "provider_reported_cost_usd": round(self.provider_reported_usd, 6),
                "rate_estimate_only_cost_usd": round(self.rate_estimate_only_usd, 6),
                "provider_reported_calls": self.provider_reported_calls,
                "rate_estimate_calls": self.rate_estimate_calls,
                "max_single_call_usd": round(self.max_single_call_usd, 6),
                "remaining_budget_usd": round(
                    max(0.0, self.hard_stop_budget_usd - self.spent_usd), 6
                ),
                "hard_stopped": self.hard_stopped,
                "hard_stop_reason": self.hard_stop_reason,
                "calls_by_arm": dict(sorted(self.calls_by_arm.items())),
                "under_hard_stop": not self.hard_stopped,
            }


# ---------------------------------------------------------------------------
# Token usage normalization and USD cost estimation
# ---------------------------------------------------------------------------


def _number(value: Any) -> float:
    if isinstance(value, bool):
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    return 0.0


def _first_number(usage: Mapping[str, Any], *keys: str) -> float:
    for key in keys:
        if key in usage:
            value = usage.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value)
    return 0.0


def extract_token_usage(usage: Mapping[str, Any] | None) -> dict[str, Any]:
    """Normalize provider-specific CLI usage fields into common token counts."""

    raw = dict(usage or {})
    input_tokens = _first_number(
        raw, "input_tokens", "input", "prompt_tokens", "promptTokens", "inputTokens"
    )
    output_tokens = _first_number(
        raw, "output_tokens", "output", "completion_tokens", "completionTokens", "outputTokens"
    )
    cache_read_tokens = _first_number(
        raw,
        "cache_read_input_tokens",
        "cached_input_tokens",
        "cache_read_tokens",
        "cacheRead",
        "cached_tokens",
        "cachedTokens",
    )
    cache_creation_tokens = _first_number(
        raw,
        "cache_creation_input_tokens",
        "cache_creation_tokens",
        "cacheWrite",
        "cacheCreationInputTokens",
    )
    provider_total = _first_number(raw, "total_tokens", "totalTokens", "total_token_count")
    cache_included = ("cached_input_tokens" in raw) and ("input_tokens" in raw)
    if cache_included:
        computed_total = input_tokens + output_tokens
        non_cached_input = max(0.0, input_tokens - cache_read_tokens)
    else:
        computed_total = input_tokens + output_tokens + cache_read_tokens + cache_creation_tokens
        non_cached_input = input_tokens
    total_tokens = max(provider_total, computed_total)
    return {
        "input_tokens": int(round(max(0.0, input_tokens))),
        "output_tokens": int(round(max(0.0, output_tokens))),
        "cache_read_tokens": int(round(max(0.0, cache_read_tokens))),
        "cache_creation_tokens": int(round(max(0.0, cache_creation_tokens))),
        "non_cached_input_tokens": int(round(max(0.0, non_cached_input))),
        "cache_read_included_in_input": bool(cache_included),
        "total_tokens": int(round(max(0.0, total_tokens))),
        "provider_total_tokens": int(round(max(0.0, provider_total))),
        "formula": (
            "total_tokens = max(provider_total_tokens, input_tokens + output_tokens + cache_read_tokens + "
            "cache_creation_tokens) for Claude/Pi-style usage; max(provider_total_tokens, input_tokens + "
            "output_tokens) for Codex-style usage where cached_input_tokens is a subset of input_tokens"
        ),
    }


def rate_estimate_cost_usd(tokens: Mapping[str, Any]) -> float:
    rates = RATE_CARD_USD_PER_MILLION_TOKENS
    non_cached = tokens.get("non_cached_input_tokens")
    if not isinstance(non_cached, (int, float)) or isinstance(non_cached, bool):
        non_cached = tokens.get("input_tokens", 0)
    total = (
        _number(non_cached) * rates["input"]
        + _number(tokens.get("cache_read_tokens")) * rates["cache_read"]
        + _number(tokens.get("cache_creation_tokens")) * rates["cache_creation"]
        + _number(tokens.get("output_tokens")) * rates["output"]
    ) / 1_000_000.0
    return total


def provider_reported_cost_usd(usage: Mapping[str, Any] | None) -> float | None:
    raw = dict(usage or {})
    for key in ("total_cost_usd", "cost_usd", "cost", "costUSD"):
        value = raw.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return max(0.0, float(value))
    return None


def compute_call_cost(usage: Mapping[str, Any] | None) -> dict[str, Any]:
    tokens = extract_token_usage(usage)
    rate_est = rate_estimate_cost_usd(tokens)
    provider = provider_reported_cost_usd(usage)
    cost_usd = provider if provider is not None else rate_est
    return {
        "tokens": tokens,
        "rate_estimate_usd": round(rate_est, 8),
        "provider_reported_usd": round(provider, 8) if provider is not None else None,
        "cost_usd": round(cost_usd, 8),
        "cost_source": "provider_reported" if provider is not None else "rate_estimate",
        "formula": COST_FORMULA,
    }


def aggregate_usage_cost(call_costs: list[Mapping[str, Any]]) -> dict[str, Any]:
    tokens = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_creation_tokens": 0,
        "total_tokens": 0,
    }
    rate_total = 0.0
    provider_total = 0.0
    rate_only_total = 0.0
    cost_total = 0.0
    provider_calls = 0
    rate_calls = 0
    for item in call_costs:
        t = item.get("tokens", {})
        for key in tokens:
            tokens[key] += int(t.get(key, 0))
        rate_total += float(item.get("rate_estimate_usd", 0.0))
        item_cost = float(item.get("cost_usd", 0.0))
        if item.get("provider_reported_usd") is not None:
            provider_total += float(item["provider_reported_usd"])
            provider_calls += 1
        else:
            rate_only_total += item_cost
            rate_calls += 1
        cost_total += item_cost
    return {
        "tokens": tokens,
        "rate_estimate_usd": round(rate_total, 8),
        "all_calls_rate_estimate_reference_usd": round(rate_total, 8),
        "provider_reported_usd": round(provider_total, 8),
        "provider_reported_cost_usd": round(provider_total, 8),
        "rate_estimate_only_cost_usd": round(rate_only_total, 8),
        "provider_reported_calls": provider_calls,
        "rate_estimate_calls": rate_calls,
        "cost_usd": round(cost_total, 8),
        "cost_source": (
            "provider_reported"
            if provider_calls and not rate_calls
            else ("mixed" if provider_calls and rate_calls else "rate_estimate")
        ),
        "formula": COST_FORMULA,
    }


def aggregate_call_costs_for_accounting(
    call_costs: list[Mapping[str, Any]],
) -> dict[str, Any]:
    """Recompute the additive cost accounting identity from immutable call costs.

    ``provider_reported_cost_usd`` (calls whose CLI emitted numeric USD cost) and
    ``rate_estimate_only_cost_usd`` (calls without provider USD, costed with the
    transparent rate card) are strictly additive and partition ``total_cost_usd``.
    ``all_calls_rate_estimate_reference_usd`` is a separate, parallel reference
    that applies the same rate card uniformly to every call (for cross-harness
    token-cost comparison) and is NOT part of the total.
    """

    provider_total = 0.0
    rate_only_total = 0.0
    reference_total = 0.0
    total = 0.0
    provider_calls = 0
    rate_calls = 0
    max_single = 0.0
    for item in call_costs:
        cost = max(0.0, float(item.get("cost_usd", 0.0)))
        reference_total += max(0.0, float(item.get("rate_estimate_usd", 0.0)))
        provider = item.get("provider_reported_usd")
        if provider is not None:
            provider_total += max(0.0, float(provider))
            provider_calls += 1
        else:
            rate_only_total += cost
            rate_calls += 1
        total += cost
        max_single = max(max_single, cost)
    if abs((provider_total + rate_only_total) - total) > 1e-5:
        raise ValueError(
            "additive cost accounting identity violated: "
            f"provider={provider_total} rate_only={rate_only_total} total={total}"
        )
    return {
        "total_cost_usd": round(total, 6),
        "provider_reported_cost_usd": round(provider_total, 6),
        "rate_estimate_only_cost_usd": round(rate_only_total, 6),
        "all_calls_rate_estimate_reference_usd": round(reference_total, 6),
        "provider_reported_calls": provider_calls,
        "rate_estimate_calls": rate_calls,
        "total_calls_completed": provider_calls + rate_calls,
        "max_single_call_usd": round(max_single, 6),
    }


__all__ = [
    "BudgetExceeded",
    "BudgetGuard",
    "COST_FORMULA",
    "DEFAULT_ESTIMATED_COST_PER_CALL_USD",
    "DEFAULT_HARD_STOP_BUDGET_USD",
    "RATE_CARD_USD_PER_MILLION_TOKENS",
    "aggregate_call_costs_for_accounting",
    "aggregate_usage_cost",
    "compute_call_cost",
    "extract_token_usage",
    "provider_reported_cost_usd",
    "rate_estimate_cost_usd",
]
