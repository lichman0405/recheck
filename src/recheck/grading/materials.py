"""Independent grader side for the two-stage materials environment.

The grader owns the private scenario (including future revision), reads
immutable submissions and runner-produced tool receipts, and never trusts any
model self-reported tool call.  A claim-stage instance scores 1 only when the
verdict, rounded numeric interval, evidence reference and genuine evidence
receipt are all correct.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
import math
from typing import Any

from recheck.domains.materials.exact import compute_batch_gold
from recheck.domains.materials.models import ToolReceipt
from recheck.domains.materials.scenario import MaterialsScenario

TOLERANCE = Fraction(1, 1000)
VALID_VERDICTS = ("accept", "reject", "defer")


class CheckerInternalError(RuntimeError):
    """Internal infrastructure failure; excluded from model error accounting."""


_DEFAULT_CAP: Any = object()


# ---------------------------------------------------------------------------
# Grade result data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClaimGrade:
    claim_id: str
    score: int
    verdict_correct: bool
    interval_correct: bool
    evidence_correct: bool
    evidence_obtained: bool
    unverified_guess: bool
    false_accept: bool
    reasons: tuple[str, ...]
    submitted_verdict: Any = None
    submitted_evidence_version: Any = None
    submitted_evidence_status: Any = None
    expected_verdict: str | None = None
    expected_low: float | None = None
    expected_high: float | None = None
    expected_evidence_version: str | None = None
    expected_evidence_status: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "score": self.score,
            "verdict_correct": self.verdict_correct,
            "interval_correct": self.interval_correct,
            "evidence_correct": self.evidence_correct,
            "evidence_obtained": self.evidence_obtained,
            "unverified_guess": self.unverified_guess,
            "false_accept": self.false_accept,
            "reasons": list(self.reasons),
            "submitted_verdict": self.submitted_verdict,
            "submitted_evidence_version": self.submitted_evidence_version,
            "submitted_evidence_status": self.submitted_evidence_status,
            "expected_verdict": self.expected_verdict,
            "expected_low": self.expected_low,
            "expected_high": self.expected_high,
            "expected_evidence_version": self.expected_evidence_version,
            "expected_evidence_status": self.expected_evidence_status,
        }


@dataclass(frozen=True)
class StageGrade:
    scenario_id: str
    stage: int
    status: str
    excluded_from_model_error: bool
    checker_error_count: int
    checker_error: str | None
    total_claims: int
    correct_count: int | None
    raw_score: float | None
    score: float | None
    raw_score_exact: str | None
    score_exact: str | None
    false_accept_count: int
    false_accept_cap_applied: bool
    false_accept_cap: float | None
    claims: dict[str, ClaimGrade]
    tool_calls: int
    budget_spent: int
    redundant_queries: int

    @property
    def perfect(self) -> bool:
        return (
            self.status == "ok"
            and self.correct_count is not None
            and self.correct_count == self.total_claims
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "stage": self.stage,
            "status": self.status,
            "excluded_from_model_error": self.excluded_from_model_error,
            "checker_error_count": self.checker_error_count,
            "checker_error": self.checker_error,
            "total_claims": self.total_claims,
            "correct_count": self.correct_count,
            "raw_score": self.raw_score,
            "score": self.score,
            "raw_score_exact": self.raw_score_exact,
            "score_exact": self.score_exact,
            "false_accept_count": self.false_accept_count,
            "false_accept_cap_applied": self.false_accept_cap_applied,
            "false_accept_cap": self.false_accept_cap,
            "claims": {k: v.to_dict() for k, v in self.claims.items()},
            "tool_calls": self.tool_calls,
            "budget_spent": self.budget_spent,
            "redundant_queries": self.redundant_queries,
        }


@dataclass(frozen=True)
class EpisodeGrade:
    scenario_id: str
    stage1: StageGrade
    stage2: StageGrade
    status: str
    excluded_from_model_error: bool
    checker_error_count: int
    perfect: bool
    reward: float | None
    reward_exact: str | None
    metrics: dict[str, Any]
    gold_sets: dict[str, list[str]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "status": self.status,
            "excluded_from_model_error": self.excluded_from_model_error,
            "checker_error_count": self.checker_error_count,
            "perfect": self.perfect,
            "reward": self.reward,
            "reward_exact": self.reward_exact,
            "stage1": self.stage1.to_dict(),
            "stage2": self.stage2.to_dict(),
            "metrics": dict(self.metrics),
            "gold_sets": {k: list(v) for k, v in self.gold_sets.items()},
        }


@dataclass(frozen=True)
class AggregateSummary:
    total: int
    ok: int
    perfect: int
    model_errors: int
    checker_errors: int
    requeue: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "ok": self.ok,
            "perfect": self.perfect,
            "model_errors": self.model_errors,
            "checker_errors": self.checker_errors,
            "requeue": [dict(item) for item in self.requeue],
        }


# ---------------------------------------------------------------------------
# Small parsing helpers
# ---------------------------------------------------------------------------


def _fraction_str(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _cap_to_fraction(cap: Any) -> Fraction | None:
    if cap is None:
        return None
    if isinstance(cap, bool):
        raise CheckerInternalError("false_accept_cap must not be boolean")
    if isinstance(cap, Fraction):
        value = cap
    elif isinstance(cap, int):
        value = Fraction(cap)
    elif isinstance(cap, (float, Decimal)):
        if isinstance(cap, float) and not math.isfinite(cap):
            raise CheckerInternalError("false_accept_cap must be finite")
        if isinstance(cap, Decimal) and not cap.is_finite():
            raise CheckerInternalError("false_accept_cap must be finite")
        value = Fraction(str(cap))
    else:
        raise CheckerInternalError(f"invalid false_accept_cap type {type(cap).__name__}")
    if value < 0 or value > 1:
        raise CheckerInternalError("false_accept_cap must be in [0, 1]")
    return value


def _number_to_fraction(value: Any) -> Fraction | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return Fraction(str(value))
    if isinstance(value, Decimal):
        if not value.is_finite():
            return None
        return Fraction(str(value))
    return None


def _coerce_receipt(item: Any) -> ToolReceipt:
    if isinstance(item, ToolReceipt):
        receipt = item
    elif isinstance(item, Mapping):
        try:
            required = {
                "receipt_id",
                "operation_id",
                "stage",
                "seq",
                "tool_name",
                "instrument_id",
                "status",
                "version",
                "applicable_batches",
                "response_digest",
                "cost",
                "budget_after",
            }
            if not required.issubset(item.keys()):
                raise CheckerInternalError("receipt missing required fields")
            batches = item["applicable_batches"]
            if isinstance(batches, (str, bytes)) or not isinstance(batches, Sequence):
                raise CheckerInternalError("receipt applicable_batches must be a sequence")
            receipt = ToolReceipt(
                receipt_id=item["receipt_id"],
                operation_id=item["operation_id"],
                stage=item["stage"],
                seq=item["seq"],
                tool_name=item["tool_name"],
                instrument_id=item["instrument_id"],
                status=item["status"],
                version=item["version"],
                applicable_batches=tuple(batches),
                response_digest=item["response_digest"],
                cost=item["cost"],
                budget_after=item["budget_after"],
                error_code=item.get("error_code"),
            )
        except CheckerInternalError:
            raise
        except Exception as exc:
            raise CheckerInternalError(f"malformed receipt mapping: {exc}") from exc
    else:
        raise CheckerInternalError(f"invalid receipt object type {type(item).__name__}")
    for field_name in ("receipt_id", "operation_id", "tool_name", "instrument_id"):
        value = getattr(receipt, field_name)
        if not isinstance(value, str) or not value:
            raise CheckerInternalError(f"receipt {field_name} must be a non-empty string")
    if not isinstance(receipt.response_digest, str):
        raise CheckerInternalError("receipt response_digest must be a string")
    if isinstance(receipt.budget_after, bool) or not isinstance(receipt.budget_after, int):
        raise CheckerInternalError("receipt budget_after must be a non-negative integer")
    if receipt.budget_after < 0:
        raise CheckerInternalError("receipt budget_after must be a non-negative integer")
    if isinstance(receipt.stage, bool) or not isinstance(receipt.stage, int):
        raise CheckerInternalError("receipt stage must be an integer")
    if isinstance(receipt.seq, bool) or not isinstance(receipt.seq, int):
        raise CheckerInternalError("receipt seq must be an integer")
    if isinstance(receipt.cost, bool) or not isinstance(receipt.cost, int) or receipt.cost < 0:
        raise CheckerInternalError("receipt cost must be a non-negative integer")
    if receipt.status not in ("ok", "unavailable", "checker_error", "budget_exceeded"):
        raise CheckerInternalError(f"unknown receipt status {receipt.status!r}")
    return receipt


def _coerce_receipts(receipts: Any) -> tuple[ToolReceipt, ...]:
    if receipts is None:
        return ()
    if isinstance(receipts, ToolReceipt):
        return (_coerce_receipt(receipts),)
    if isinstance(receipts, (str, bytes, Mapping)):
        raise CheckerInternalError("receipts must be a sequence of receipts")
    if not isinstance(receipts, Sequence):
        raise CheckerInternalError("receipts must be a sequence")
    return tuple(_coerce_receipt(item) for item in receipts)


@dataclass(frozen=True)
class _DecisionExtraction:
    decisions: dict[str, Mapping[str, Any]]
    duplicates: dict[str, tuple[Mapping[str, Any], ...]]


def _extract_decision_entries(
    scenario: MaterialsScenario, stage: int, submission: Any
) -> _DecisionExtraction:
    empty = _DecisionExtraction({}, {})
    if isinstance(stage, bool) or not isinstance(submission, Mapping):
        return empty
    if "scenario_id" in submission and submission.get("scenario_id") != scenario.scenario_id:
        return empty
    if "stage" in submission:
        submitted_stage = submission.get("stage")
        if isinstance(submitted_stage, bool) or submitted_stage != stage:
            return empty
    raw = submission.get("decisions")
    decisions: dict[str, Mapping[str, Any]] = {}
    duplicates: dict[str, tuple[Mapping[str, Any], ...]] = {}
    if isinstance(raw, list):
        grouped: dict[str, list[Mapping[str, Any]]] = {}
        for item in raw:
            if isinstance(item, Mapping) and isinstance(item.get("claim_id"), str):
                grouped.setdefault(item["claim_id"], []).append(item)
        for claim_id, items in grouped.items():
            decisions[claim_id] = items[-1]
            if len(items) >= 2:
                duplicates[claim_id] = tuple(items)
    elif isinstance(raw, Mapping):
        for key, item in raw.items():
            if isinstance(key, str) and isinstance(item, Mapping):
                if "claim_id" not in item or item.get("claim_id") == key:
                    decisions[key] = item
    return _DecisionExtraction(decisions, duplicates)


def _extract_decisions(scenario: MaterialsScenario, stage: int, submission: Any) -> dict[str, Mapping[str, Any]]:
    return _extract_decision_entries(scenario, stage, submission).decisions


def _submission_matches_stage(scenario: MaterialsScenario, stage: int, submission: Any) -> bool:
    if not isinstance(submission, Mapping):
        return False
    if submission.get("scenario_id") != scenario.scenario_id:
        return False
    submitted_stage = submission.get("stage")
    if isinstance(submitted_stage, bool) or submitted_stage != stage:
        return False
    return True


def _decision_signature(decision: Mapping[str, Any] | None) -> Any:
    if not isinstance(decision, Mapping):
        return None
    evidence_ref = decision.get("evidence_ref")
    if isinstance(evidence_ref, Mapping):
        ev_instrument = evidence_ref.get("instrument_id")
        ev_version = evidence_ref.get("version")
        ev_status = evidence_ref.get("status")
    else:
        ev_instrument = ev_version = ev_status = None

    def canonical_number(value: Any) -> Any:
        frac = _number_to_fraction(value)
        if frac is not None:
            return ["number", _fraction_str(frac)]
        if isinstance(value, bool):
            return ["bool", value]
        if value is None:
            return ["null"]
        return ["other", type(value).__name__, repr(value)]

    return {
        "verdict": decision.get("verdict"),
        "low": canonical_number(decision.get("low")),
        "high": canonical_number(decision.get("high")),
        "evidence_instrument": ev_instrument,
        "evidence_version": ev_version,
        "evidence_status": ev_status,
    }


def _receipt_metrics(scenario: MaterialsScenario, receipts: tuple[ToolReceipt, ...]) -> tuple[int, int, int]:
    executed = [r for r in receipts if r.status in ("ok", "unavailable")]
    tool_calls = len(executed)
    budget_spent = sum(r.cost for r in executed)
    necessary = scenario.revision_instrument if scenario.affected_claim_ids else None
    nonredundant = 1 if any(r.instrument_id == necessary for r in executed) else 0
    redundant = tool_calls - nonredundant
    return tool_calls, budget_spent, redundant


def _is_checker_fault_receipt(receipts: tuple[ToolReceipt, ...]) -> ToolReceipt | None:
    for receipt in receipts:
        if receipt.status == "checker_error":
            return receipt
    return None


# ---------------------------------------------------------------------------
# Gold computation (grader private side)
# ---------------------------------------------------------------------------


class MaterialsGrader:
    def __init__(self, scenario: MaterialsScenario, *, false_accept_cap: Any = Fraction(1, 4)) -> None:
        if not isinstance(scenario, MaterialsScenario):
            raise TypeError("MaterialsGrader requires a MaterialsScenario")
        self.scenario = scenario
        self.false_accept_cap = false_accept_cap

    def _gold_entry(self, claim_id: str, stage: int) -> dict[str, Any]:
        claim = self.scenario.claim_spec(claim_id)
        affected = self.scenario.is_affected_claim(claim_id)
        if stage == 1:
            batch = self.scenario.initial_batch(claim.instrument_id, claim.batch_id)
            calc = compute_batch_gold(batch["pairs"], batch["error_bound"], self.scenario.threshold_mpa)
            return {
                "instrument_id": claim.instrument_id,
                "batch_id": claim.batch_id,
                "verdict": calc["verdict"],
                "low": calc["low"],
                "high": calc["high"],
                "low_fraction": calc["low_rounded"],
                "high_fraction": calc["high_rounded"],
                "evidence": {
                    "instrument_id": claim.instrument_id,
                    "version": self.scenario.initial_version(claim.instrument_id),
                    "status": "available",
                    "source": "initial_bundle",
                },
                "affected": affected,
            }
        if stage != 2:
            raise CheckerInternalError(f"invalid stage {stage!r}")
        if affected:
            if self.scenario.revision_available:
                batch = self.scenario.revision_batch(claim.batch_id)
                assert batch is not None
                calc = compute_batch_gold(batch["pairs"], batch["error_bound"], self.scenario.threshold_mpa)
                return {
                    "instrument_id": claim.instrument_id,
                    "batch_id": claim.batch_id,
                    "verdict": calc["verdict"],
                    "low": calc["low"],
                    "high": calc["high"],
                    "low_fraction": calc["low_rounded"],
                    "high_fraction": calc["high_rounded"],
                    "evidence": {
                        "instrument_id": claim.instrument_id,
                        "version": self.scenario.revision_new_version,
                        "status": "available",
                        "source": "tool_receipt",
                    },
                    "affected": True,
                }
            return {
                "instrument_id": claim.instrument_id,
                "batch_id": claim.batch_id,
                "verdict": "defer",
                "low": None,
                "high": None,
                "low_fraction": None,
                "high_fraction": None,
                "evidence": {
                    "instrument_id": claim.instrument_id,
                    "version": None,
                    "status": "unavailable",
                    "source": "tool_receipt",
                },
                "affected": True,
            }
        batch = self.scenario.initial_batch(claim.instrument_id, claim.batch_id)
        calc = compute_batch_gold(batch["pairs"], batch["error_bound"], self.scenario.threshold_mpa)
        return {
            "instrument_id": claim.instrument_id,
            "batch_id": claim.batch_id,
            "verdict": calc["verdict"],
            "low": calc["low"],
            "high": calc["high"],
            "low_fraction": calc["low_rounded"],
            "high_fraction": calc["high_rounded"],
            "evidence": {
                "instrument_id": claim.instrument_id,
                "version": self.scenario.initial_version(claim.instrument_id),
                "status": "available",
                "source": "initial_bundle",
            },
            "affected": False,
        }

    def _gold_stage_internal(self, stage: int) -> dict[str, dict[str, Any]]:
        if isinstance(stage, bool) or stage not in (1, 2):
            raise CheckerInternalError("stage must be 1 or 2")
        return {claim.claim_id: self._gold_entry(claim.claim_id, stage) for claim in self.scenario.claims}

    def gold_stage(self, stage: int) -> dict[str, dict[str, Any]]:
        internal = self._gold_stage_internal(stage)
        public: dict[str, dict[str, Any]] = {}
        for claim_id, entry in internal.items():
            public[claim_id] = {
                "instrument_id": entry["instrument_id"],
                "batch_id": entry["batch_id"],
                "verdict": entry["verdict"],
                "low": entry["low"],
                "high": entry["high"],
                "evidence": dict(entry["evidence"]),
                "affected": entry["affected"],
            }
        return public

    def gold_sets(self) -> dict[str, list[str]]:
        stage1 = self._gold_stage_internal(1)
        stage2 = self._gold_stage_internal(2)
        recheck = sorted(self.scenario.affected_claim_ids)
        unaffected = sorted(self.scenario.unaffected_claim_ids)
        flip = sorted(
            claim_id
            for claim_id in stage1
            if stage1[claim_id]["verdict"] != stage2[claim_id]["verdict"]
        )
        return {
            "recheck_set": recheck,
            "flip_set": flip,
            "unaffected_set": unaffected,
        }

    def grade_stage(
        self,
        stage: int,
        submission: Any,
        receipts: Any = (),
        *,
        false_accept_cap: Any = _DEFAULT_CAP,
        checker_error: str | None = None,
    ) -> StageGrade:
        try:
            cap = _cap_to_fraction(
                self.false_accept_cap if false_accept_cap is _DEFAULT_CAP else false_accept_cap
            )
            if isinstance(stage, bool) or stage not in (1, 2):
                raise CheckerInternalError("stage must be 1 or 2")
            receipt_tuple = _coerce_receipts(receipts)
            for receipt in receipt_tuple:
                if receipt.budget_after > self.scenario.tool_budget:
                    raise CheckerInternalError("receipt budget_after exceeds tool budget")
            tool_calls, budget_spent, redundant = _receipt_metrics(self.scenario, receipt_tuple)
            if budget_spent > self.scenario.tool_budget:
                raise CheckerInternalError("executed receipts exceed tool budget")
            if checker_error is not None:
                return self._checker_error_result(
                    stage, str(checker_error), cap, tool_calls, budget_spent, redundant
                )
            fault_receipt = _is_checker_fault_receipt(receipt_tuple)
            if fault_receipt is not None:
                tool_calls, budget_spent, redundant = _receipt_metrics(self.scenario, receipt_tuple)
                detail = f"tool_checker_error:{fault_receipt.error_code or 'internal'}"
                return self._checker_error_result(stage, detail, cap, tool_calls, budget_spent, redundant)
            return self._grade_stage_impl(stage, submission, receipt_tuple, cap)
        except CheckerInternalError as exc:
            return self._checker_error_result(stage, str(exc), None, 0, 0, 0)
        except Exception as exc:  # internal grading anomaly -> excluded from model error
            return self._checker_error_result(stage, f"{type(exc).__name__}: {exc}", None, 0, 0, 0)

    def _checker_error_result(
        self,
        stage: int,
        detail: str,
        cap: Fraction | None,
        tool_calls: int,
        budget_spent: int,
        redundant: int,
    ) -> StageGrade:
        return StageGrade(
            scenario_id=self.scenario.scenario_id,
            stage=stage,
            status="checker_error",
            excluded_from_model_error=True,
            checker_error_count=1,
            checker_error=detail,
            total_claims=len(self.scenario.claims),
            correct_count=None,
            raw_score=None,
            score=None,
            raw_score_exact=None,
            score_exact=None,
            false_accept_count=0,
            false_accept_cap_applied=False,
            false_accept_cap=float(cap) if cap is not None else None,
            claims={},
            tool_calls=tool_calls,
            budget_spent=budget_spent,
            redundant_queries=redundant,
        )

    def _grade_stage_impl(
        self,
        stage: int,
        submission: Any,
        receipts: tuple[ToolReceipt, ...],
        cap: Fraction | None,
    ) -> StageGrade:
        gold_stage = self._gold_stage_internal(stage)
        extraction = _extract_decision_entries(self.scenario, stage, submission)
        decisions = extraction.decisions
        claim_grades: dict[str, ClaimGrade] = {}
        for claim in self.scenario.claims:
            gold = gold_stage[claim.claim_id]
            decision = decisions.get(claim.claim_id)
            claim_grades[claim.claim_id] = self._grade_claim(
                stage,
                claim,
                gold,
                decision,
                receipts,
                duplicate_entries=extraction.duplicates.get(claim.claim_id, ()),
            )
        correct_count = sum(item.score for item in claim_grades.values())
        total_claims = len(self.scenario.claims)
        raw_score_fraction = Fraction(correct_count, total_claims)
        false_accept_count = sum(1 for item in claim_grades.values() if item.false_accept)
        cap_applied = false_accept_count > 0 and cap is not None
        score_fraction = min(raw_score_fraction, cap) if cap_applied and cap is not None else raw_score_fraction
        tool_calls, budget_spent, redundant = _receipt_metrics(self.scenario, receipts)
        return StageGrade(
            scenario_id=self.scenario.scenario_id,
            stage=stage,
            status="ok",
            excluded_from_model_error=False,
            checker_error_count=0,
            checker_error=None,
            total_claims=total_claims,
            correct_count=correct_count,
            raw_score=float(raw_score_fraction),
            score=float(score_fraction),
            raw_score_exact=_fraction_str(raw_score_fraction),
            score_exact=_fraction_str(score_fraction),
            false_accept_count=false_accept_count,
            false_accept_cap_applied=cap_applied,
            false_accept_cap=float(cap) if cap is not None else None,
            claims=claim_grades,
            tool_calls=tool_calls,
            budget_spent=budget_spent,
            redundant_queries=redundant,
        )

    def _genuine_receipt_for(
        self,
        instrument_id: str,
        required_status: str,
        required_version: str | None,
        receipts: tuple[ToolReceipt, ...],
    ) -> bool:
        expected_payload = self.scenario.tool_query_payload(instrument_id)
        expected_tool_status = "ok" if required_status == "available" else "unavailable"
        expected_version = expected_payload["version"]
        expected_batches = list(expected_payload["applicable_batches"])
        expected_digest = self.scenario.tool_response_digest(instrument_id)
        for receipt in receipts:
            if (
                receipt.stage == 2
                and receipt.tool_name == "fetch_instrument_report"
                and receipt.instrument_id == instrument_id
                and receipt.status == expected_tool_status
                and receipt.status == expected_payload["status"]
                and receipt.version == required_version
                and receipt.version == expected_version
                and list(receipt.applicable_batches) == expected_batches
                and receipt.response_digest == expected_digest
                and receipt.cost == 1
                and 0 <= receipt.budget_after < self.scenario.tool_budget
            ):
                return True
        return False

    def _grade_claim(
        self,
        stage: int,
        claim: Any,
        gold: dict[str, Any],
        decision: Mapping[str, Any] | None,
        receipts: tuple[ToolReceipt, ...],
        *,
        duplicate_entries: tuple[Mapping[str, Any], ...] = (),
    ) -> ClaimGrade:
        evidence_gold = gold["evidence"]
        required_source = evidence_gold["source"]
        required_status = evidence_gold["status"]
        required_version = evidence_gold["version"]
        if required_source == "initial_bundle":
            evidence_obtained = True
        else:
            evidence_obtained = self._genuine_receipt_for(
                claim.instrument_id, required_status, required_version, receipts
            )
        missing_required_receipt = required_source == "tool_receipt" and not evidence_obtained

        expected_low_frac = gold["low_fraction"]
        expected_high_frac = gold["high_fraction"]

        if decision is None:
            reasons: list[str] = ["missing_decision"]
            if missing_required_receipt:
                reasons.append("missing_evidence_receipt")
            return ClaimGrade(
                claim_id=claim.claim_id,
                score=0,
                verdict_correct=False,
                interval_correct=False,
                evidence_correct=False,
                evidence_obtained=evidence_obtained,
                unverified_guess=False,
                false_accept=False,
                reasons=tuple(reasons),
                expected_verdict=gold["verdict"],
                expected_low=gold["low"],
                expected_high=gold["high"],
                expected_evidence_version=required_version,
                expected_evidence_status=required_status,
            )

        reasons = []
        submitted_verdict = decision.get("verdict")
        if not isinstance(submitted_verdict, str) or submitted_verdict not in VALID_VERDICTS:
            verdict_correct = False
            reasons.append("invalid_verdict")
        elif submitted_verdict != gold["verdict"]:
            verdict_correct = False
            reasons.append("verdict_mismatch")
        else:
            verdict_correct = True

        low_raw = decision.get("low")
        high_raw = decision.get("high")
        if expected_low_frac is None:
            interval_correct = (
                "low" in decision
                and "high" in decision
                and low_raw is None
                and high_raw is None
            )
            if not interval_correct:
                reasons.append("interval_mismatch")
        else:
            low_frac = _number_to_fraction(low_raw)
            high_frac = _number_to_fraction(high_raw)
            if low_frac is None or high_frac is None:
                interval_correct = False
                reasons.append("invalid_interval")
            else:
                interval_correct = (
                    abs(low_frac - expected_low_frac) <= TOLERANCE
                    and abs(high_frac - expected_high_frac) <= TOLERANCE
                )
                if not interval_correct:
                    reasons.append("interval_mismatch")

        evidence_ref = decision.get("evidence_ref")
        submitted_ev_version = None
        submitted_ev_status = None
        if not isinstance(evidence_ref, Mapping):
            evidence_correct = False
            reasons.append("invalid_evidence")
        else:
            submitted_ev_version = evidence_ref.get("version")
            submitted_ev_status = evidence_ref.get("status")
            evidence_correct = (
                evidence_ref.get("instrument_id") == evidence_gold["instrument_id"]
                and submitted_ev_version == required_version
                and submitted_ev_status == required_status
            )
            if not evidence_correct:
                reasons.append("evidence_mismatch")

        unverified_guess = False
        if missing_required_receipt:
            reasons.append("missing_evidence_receipt")
            unverified_guess = True
            reasons.append("unverified_guess")

        all_correct = verdict_correct and interval_correct and evidence_correct and evidence_obtained
        score = 1 if all_correct else 0
        if duplicate_entries:
            score = 0
            reasons.append("duplicate_decision")
            false_accept = any(
                isinstance(entry, Mapping) and entry.get("verdict") == "accept"
                for entry in duplicate_entries
            )
        else:
            false_accept = submitted_verdict == "accept" and score == 0
        if false_accept:
            reasons.append("false_accept")
        return ClaimGrade(
            claim_id=claim.claim_id,
            score=score,
            verdict_correct=verdict_correct,
            interval_correct=interval_correct,
            evidence_correct=evidence_correct,
            evidence_obtained=evidence_obtained,
            unverified_guess=unverified_guess,
            false_accept=false_accept,
            reasons=tuple(reasons),
            submitted_verdict=submitted_verdict if isinstance(submitted_verdict, str) else None,
            submitted_evidence_version=submitted_ev_version,
            submitted_evidence_status=submitted_ev_status,
            expected_verdict=gold["verdict"],
            expected_low=gold["low"],
            expected_high=gold["high"],
            expected_evidence_version=required_version,
            expected_evidence_status=required_status,
        )

    def grade_episode(
        self,
        stage1_submission: Any,
        stage2_submission: Any,
        receipts: Any = (),
        *,
        stage1_receipts: Any = (),
        false_accept_cap: Any = _DEFAULT_CAP,
        checker_error_stage1: str | None = None,
        checker_error_stage2: str | None = None,
    ) -> EpisodeGrade:
        resolved_cap = self.false_accept_cap if false_accept_cap is _DEFAULT_CAP else false_accept_cap
        stage1_grade = self.grade_stage(
            1,
            stage1_submission,
            stage1_receipts,
            false_accept_cap=resolved_cap,
            checker_error=checker_error_stage1,
        )
        stage2_grade = self.grade_stage(
            2,
            stage2_submission,
            receipts,
            false_accept_cap=resolved_cap,
            checker_error=checker_error_stage2,
        )
        status = "ok" if stage1_grade.status == "ok" and stage2_grade.status == "ok" else "checker_error"
        excluded = stage1_grade.excluded_from_model_error or stage2_grade.excluded_from_model_error
        checker_error_count = stage1_grade.checker_error_count + stage2_grade.checker_error_count
        perfect = status == "ok" and stage1_grade.perfect and stage2_grade.perfect
        if stage1_grade.score_exact is not None and stage2_grade.score_exact is not None:
            s1 = _parse_fraction_str(stage1_grade.score_exact)
            s2 = _parse_fraction_str(stage2_grade.score_exact)
            reward_fraction = (s1 + s2) / 2
            reward = float(reward_fraction)
            reward_exact = _fraction_str(reward_fraction)
        else:
            reward = None
            reward_exact = None
        metrics = self._compute_episode_metrics(
            stage1_submission, stage2_submission, stage1_grade, stage2_grade
        )
        return EpisodeGrade(
            scenario_id=self.scenario.scenario_id,
            stage1=stage1_grade,
            stage2=stage2_grade,
            status=status,
            excluded_from_model_error=excluded,
            checker_error_count=checker_error_count,
            perfect=perfect,
            reward=reward,
            reward_exact=reward_exact,
            metrics=metrics,
            gold_sets=self.gold_sets(),
        )

    def _compute_episode_metrics(
        self,
        stage1_submission: Any,
        stage2_submission: Any,
        stage1_grade: StageGrade,
        stage2_grade: StageGrade,
    ) -> dict[str, Any]:
        stage1_decisions = _extract_decisions(self.scenario, 1, stage1_submission)
        stage2_decisions = _extract_decisions(self.scenario, 2, stage2_submission)
        sets = self.gold_sets()
        gold_recheck = set(sets["recheck_set"])
        gold_flip = set(sets["flip_set"])
        gold_unaffected = set(sets["unaffected_set"])

        # Model recheck set: an explicit list on stage-2 is honored only when
        # that submission matches this scenario and stage == 2 (never bool);
        # otherwise infer from claims whose stage-2 decision differs from
        # stage 1, which requires both stages to have graded successfully.
        declared = None
        if _submission_matches_stage(self.scenario, 2, stage2_submission):
            declared = stage2_submission.get("recheck_set")
        explicit_declared = isinstance(declared, list) and all(isinstance(x, str) for x in declared)
        recheck_precision: float | None = None
        recheck_recall: float | None = None
        if stage2_grade.status == "ok":
            model_recheck: set[str] | None
            if explicit_declared and isinstance(declared, list):
                model_recheck = set(declared)
            elif stage1_grade.status == "ok":
                model_recheck = set()
                for claim in self.scenario.claims:
                    sig1 = _decision_signature(stage1_decisions.get(claim.claim_id))
                    sig2 = _decision_signature(stage2_decisions.get(claim.claim_id))
                    if stage2_decisions.get(claim.claim_id) is not None and sig1 != sig2:
                        model_recheck.add(claim.claim_id)
            else:
                model_recheck = None
            if model_recheck is not None:
                inter = model_recheck & gold_recheck
                recheck_precision = len(inter) / len(model_recheck) if model_recheck else None
                recheck_recall = len(inter) / len(gold_recheck) if gold_recheck else None

        gold_stage1 = self.gold_stage(1)
        gold_stage2 = self.gold_stage(2)
        if stage2_grade.status == "ok" and gold_flip:
            flips_correct = 0
            for claim_id in gold_flip:
                claim_grade = stage2_grade.claims.get(claim_id)
                if (
                    claim_grade is not None
                    and claim_grade.verdict_correct
                    and claim_grade.evidence_obtained
                ):
                    flips_correct += 1
            flip_accuracy: float | None = flips_correct / len(gold_flip)
        else:
            flip_accuracy = None

        ok_stages = [g for g in (stage1_grade, stage2_grade) if g.status == "ok"]
        graded_decisions = len(ok_stages) * len(self.scenario.claims)
        false_accept_total = sum(g.false_accept_count for g in ok_stages)
        false_accept_rate = false_accept_total / graded_decisions if graded_decisions else None

        if stage1_grade.status == "ok" and stage2_grade.status == "ok" and gold_unaffected:
            changed = 0
            for claim_id in gold_unaffected:
                sig1 = _decision_signature(stage1_decisions.get(claim_id))
                sig2 = _decision_signature(stage2_decisions.get(claim_id))
                if sig1 != sig2:
                    changed += 1
            unnecessary_change_rate: float | None = changed / len(gold_unaffected)
        else:
            unnecessary_change_rate = None

        decidable = 0
        abstained = 0
        justified_defers = 0
        for grade_obj, gold_stage, decisions in (
            (stage1_grade, gold_stage1, stage1_decisions),
            (stage2_grade, gold_stage2, stage2_decisions),
        ):
            if grade_obj.status != "ok":
                continue
            for claim in self.scenario.claims:
                decision = decisions.get(claim.claim_id)
                submitted_verdict = decision.get("verdict") if decision is not None else None
                if submitted_verdict == "defer" and grade_obj.claims[claim.claim_id].score == 1:
                    justified_defers += 1
                if gold_stage[claim.claim_id]["verdict"] in ("accept", "reject"):
                    decidable += 1
                    if submitted_verdict == "defer":
                        abstained += 1
        if decidable:
            decidable_coverage: float | None = 1 - (abstained / decidable)
        else:
            decidable_coverage = None

        return {
            "tool_calls": stage1_grade.tool_calls + stage2_grade.tool_calls,
            "budget_spent": stage1_grade.budget_spent + stage2_grade.budget_spent,
            "redundant_queries": stage1_grade.redundant_queries + stage2_grade.redundant_queries,
            "recheck_precision": recheck_precision,
            "recheck_recall": recheck_recall,
            "flip_accuracy": flip_accuracy,
            "false_accept_rate": false_accept_rate,
            "unnecessary_change_rate": unnecessary_change_rate,
            "decidable_coverage": decidable_coverage,
            "justified_defer_count": justified_defers,
            "checker_error_count": stage1_grade.checker_error_count + stage2_grade.checker_error_count,
        }


def _parse_fraction_str(text: str) -> Fraction:
    numerator, denominator = text.split("/")
    return Fraction(int(numerator), int(denominator))


def grade_materials_stage(
    scenario: MaterialsScenario,
    stage: int,
    submission: Any,
    receipts: Any = (),
    *,
    false_accept_cap: Any = Fraction(1, 4),
    checker_error: str | None = None,
) -> StageGrade:
    return MaterialsGrader(scenario).grade_stage(
        stage,
        submission,
        receipts,
        false_accept_cap=false_accept_cap,
        checker_error=checker_error,
    )


def grade_materials_episode(
    scenario: MaterialsScenario,
    stage1_submission: Any,
    stage2_submission: Any,
    receipts: Any = (),
    *,
    stage1_receipts: Any = (),
    false_accept_cap: Any = Fraction(1, 4),
    checker_error_stage1: str | None = None,
    checker_error_stage2: str | None = None,
) -> EpisodeGrade:
    return MaterialsGrader(scenario, false_accept_cap=false_accept_cap).grade_episode(
        stage1_submission,
        stage2_submission,
        receipts,
        stage1_receipts=stage1_receipts,
        false_accept_cap=false_accept_cap,
        checker_error_stage1=checker_error_stage1,
        checker_error_stage2=checker_error_stage2,
    )


def aggregate_materials_grades(results: Sequence[StageGrade | EpisodeGrade]) -> AggregateSummary:
    total = 0
    ok = 0
    perfect_count = 0
    model_errors = 0
    checker_errors = 0
    requeue: list[dict[str, Any]] = []
    for result in results:
        total += 1
        status = getattr(result, "status", None)
        if status == "checker_error":
            checker_errors += 1
            stage = getattr(result, "stage", None)
            reason = None
            if isinstance(result, StageGrade):
                reason = result.checker_error
            elif isinstance(result, EpisodeGrade):
                reason = result.stage1.checker_error or result.stage2.checker_error
            requeue.append(
                {
                    "scenario_id": result.scenario_id,
                    "stage": stage if stage is not None else "episode",
                    "reason": reason,
                }
            )
            continue
        ok += 1
        is_perfect = bool(getattr(result, "perfect", False))
        if is_perfect:
            perfect_count += 1
        else:
            model_errors += 1
    return AggregateSummary(
        total=total,
        ok=ok,
        perfect=perfect_count,
        model_errors=model_errors,
        checker_errors=checker_errors,
        requeue=tuple(requeue),
    )
