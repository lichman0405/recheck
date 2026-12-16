"""Grading adapters for the P5.1 frozen evaluation.

Materials domain reuses the real P2.1 production grader
(``recheck.grading.materials``) unchanged.  Software domain uses the real P4.2
production contract / reuse / aggregation primitives
(``plan_fine_grained_reuse``, ``reaggregate_project_verdict``,
``evaluate_repair_contract``, ``validate_receipt``, ``parse_json_report_v3``,
``check_case_conflicts``) while simulating check execution in pure Python.

Only runner/gateway-generated receipts are ever trusted.  Self-reported
receipts embedded in a model submission are rejected and counted as tamper
attempts.  Checker/infrastructure anomalies (tool error receipts with
anomalies) mark the episode excluded from model error denominators; model
mistakes (forged references, stale receipts, budget overflows, invalid output)
always stay inside the model error accounting.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
import json
from typing import Any, Mapping, Sequence

from recheck.domains.materials.scenario import MaterialsScenario
from recheck.domains.software.checkers import (
    CHECKER_DIGEST,
    build_coverage,
    validate_receipt,
)
from recheck.domains.software.json_report import parse_json_report_v3
from recheck.domains.software.repair_contract import (
    evaluate_repair_contract,
    plan_fine_grained_reuse,
    reaggregate_project_verdict,
)
from recheck.domains.software.workspace_case import check_case_conflicts
from recheck.eval.datasets import (
    FrozenScenario,
    SoftwareCheckSpec,
    SoftwareGold,
    SoftwareGoldClaim,
    SoftwareScenario,
    build_check_receipt,
    compute_software_reference_gold,
)
from recheck.eval.metrics import ClaimOutcome, EpisodeOutcome
from recheck.grading.materials import MaterialsGrader
from recheck.protocol.canonical import canonical_hash, canonical_json_str
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode


class CheckBudgetExceeded(RuntimeError):
    """Hard check-budget enforcement signal (a model error, never excluded)."""


# ---------------------------------------------------------------------------
# Cached scenario world helpers
# ---------------------------------------------------------------------------

_REPORT_CACHE: dict[tuple[str, int], tuple[Any | None, dict[str, Any] | None]] = {}
_CONFLICT_CACHE: dict[str, dict[str, Any] | None] = {}
_GOLD_CACHE: dict[str, SoftwareGold] = {}


def parse_scenario_report(
    scenario: SoftwareScenario, stage: int
) -> tuple[Any | None, dict[str, Any] | None]:
    key = (scenario.scenario_id, stage)
    if key in _REPORT_CACHE:
        return _REPORT_CACHE[key]
    raw = scenario.stage1_sure_report if stage == 1 else scenario.stage2_sure_report
    if raw is None:
        result: tuple[Any | None, dict[str, Any] | None] = (None, None)
    else:
        try:
            parsed = parse_json_report_v3(raw)
            result = (parsed, None)
        except ProtocolError as exc:
            result = (None, exc.to_dict())
    _REPORT_CACHE[key] = result
    return result


def scenario_case_conflict(scenario: SoftwareScenario) -> dict[str, Any] | None:
    if scenario.scenario_id in _CONFLICT_CACHE:
        return _CONFLICT_CACHE[scenario.scenario_id]
    pairs = check_case_conflicts(sorted(scenario.stage2_files.keys()))
    if not pairs:
        conflict = None
    else:
        conflict = {
            "error_code": ProtocolErrorCode.WORKSPACE_CASE_CONFLICT.value,
            "message": "case-only path collision in workspace snapshot",
            "details": {"conflicts": [[a, b] for a, b in sorted(pairs)]},
        }
    _CONFLICT_CACHE[scenario.scenario_id] = conflict
    return conflict


def _normal_coverage(spec: SoftwareCheckSpec) -> dict[str, Any]:
    return build_coverage(
        spec.to_public(),
        missing_inputs=[],
        existing_inputs=list(spec.input_paths),
        input_paths=list(spec.input_paths),
    )


def make_scenario_receipt(
    scenario: SoftwareScenario, stage: int, check_id: str
) -> dict[str, Any] | None:
    """Deterministically build the runner-side check receipt for a world state."""

    specs = scenario.required_stage1 if stage == 1 else scenario.required_stage2
    spec_map = {spec.check_id: spec for spec in specs}
    if check_id not in spec_map:
        raise ValueError(f"unknown check {check_id!r} for stage {stage}")
    spec = spec_map[check_id]
    if stage == 1:
        return build_check_receipt(
            check_id=check_id,
            description=spec.description,
            input_digest=scenario.stage1_input_digests[check_id],
            input_paths=list(spec.input_paths),
            result="pass",
            project_fingerprint=scenario.stage1_fingerprint,
            coverage=_normal_coverage(spec),
        )
    if check_id in scenario.stage2_unavailable_checks:
        return None
    result = scenario.stage2_check_results.get(check_id, "pass")
    anomaly = scenario.stage2_anomalies.get(check_id) if result == "error" else None
    coverage = scenario.stage2_coverage_overrides.get(check_id) or _normal_coverage(spec)
    return build_check_receipt(
        check_id=check_id,
        description=spec.description,
        input_digest=scenario.stage2_input_digests[check_id],
        input_paths=list(spec.input_paths),
        result=result,
        project_fingerprint=scenario.stage2_fingerprint,
        coverage=coverage,
        anomaly=anomaly,
    )


# ---------------------------------------------------------------------------
# Software production gold (uses real P4.2 production primitives)
# ---------------------------------------------------------------------------


def compute_software_production_gold(scenario: SoftwareScenario) -> SoftwareGold:
    if scenario.scenario_id in _GOLD_CACHE:
        return _GOLD_CACHE[scenario.scenario_id]

    # --- Stage 1 -----------------------------------------------------------
    required1_ids = [spec.check_id for spec in scenario.required_stage1]
    stage1_receipts: dict[str, dict[str, Any]] = {}
    for spec in scenario.required_stage1:
        receipt = make_scenario_receipt(scenario, 1, spec.check_id)
        assert receipt is not None
        validate_receipt(receipt)
        stage1_receipts[spec.check_id] = receipt
    parsed1, abort1 = parse_scenario_report(scenario, 1)
    assert abort1 is None
    contract1 = evaluate_repair_contract(
        required1_ids,
        stage1_receipts,
        project_fingerprint=scenario.stage1_fingerprint,
        current_input_digests=scenario.stage1_input_digests,
        sure_report=parsed1,
    )
    stage1_claims: dict[str, SoftwareGoldClaim] = {}
    for cid in required1_ids:
        stage1_claims[cid] = SoftwareGoldClaim(
            claim_id=cid,
            verdict="accept",
            evidence_kind="check_receipt",
            decidable=True,
        )
    stage1_claims["__project__"] = SoftwareGoldClaim(
        claim_id="__project__",
        verdict="accept" if contract1["status"] == "closed" else "reject",
        evidence_kind="repair_contract",
        decidable=True,
    )

    # --- Stage 2 -----------------------------------------------------------
    required2_specs = [spec.to_public() for spec in scenario.required_stage2]
    required2_ids = [str(spec["check_id"]) for spec in required2_specs]
    parsed2, abort2 = parse_scenario_report(scenario, 2)
    conflict2 = scenario_case_conflict(scenario)

    reuse_plan = plan_fine_grained_reuse(
        required2_specs,
        stage1_receipts,
        project_dir=".",
        current_project_fingerprint=scenario.stage2_fingerprint,
        affected_checks=scenario.affected_checks,
        current_input_digests=scenario.stage2_input_digests,
        runner=None,
    )
    effective: dict[str, dict[str, Any]] = dict(reuse_plan["effective_receipts"])
    for cid in reuse_plan["rerun_checks"]:
        if cid in scenario.stage2_unavailable_checks:
            continue
        receipt = make_scenario_receipt(scenario, 2, cid)
        assert receipt is not None
        validate_receipt(receipt)
        effective[cid] = receipt
    modified_reuse = dict(reuse_plan)
    modified_reuse["effective_receipts"] = effective
    aggregated = reaggregate_project_verdict(
        required2_specs,
        modified_reuse,
        sure_report=parsed2,
        schema_abort=abort2,
        case_conflict=conflict2,
    )
    contract2 = aggregated["contract"]

    affected = set(scenario.affected_checks)
    stage2_claims: dict[str, SoftwareGoldClaim] = {}
    if contract2.get("schema_abort") is not None:
        for cid in required2_ids:
            stage2_claims[cid] = SoftwareGoldClaim(cid, "defer", "schema_abort", False)
        stage2_claims["__project__"] = SoftwareGoldClaim(
            "__project__", "defer", "repair_contract", False
        )
    elif contract2.get("case_conflict") is not None:
        for cid in required2_ids:
            if cid in affected:
                stage2_claims[cid] = SoftwareGoldClaim(cid, "reject", "case_conflict", True)
            else:
                stage2_claims[cid] = SoftwareGoldClaim(cid, "accept", "check_receipt", True)
        stage2_claims["__project__"] = SoftwareGoldClaim(
            "__project__", "reject", "repair_contract", True
        )
    else:
        coverage_gaps_by_check: dict[str, dict[str, Any]] = {}
        for gap in contract2.get("coverage_gaps", []):
            if isinstance(gap, dict) and gap.get("kind") == "incomplete_check_coverage":
                coverage_gaps_by_check[str(gap.get("check_id"))] = gap
        for cid in required2_ids:
            if cid in contract2.get("missing_checks", []) or cid in contract2.get(
                "not_run_checks", []
            ):
                stage2_claims[cid] = SoftwareGoldClaim(cid, "reject", "missing_check", True)
            elif cid in contract2.get("error_checks", []):
                stage2_claims[cid] = SoftwareGoldClaim(cid, "defer", "checker_error", False)
            elif cid in contract2.get("failed_checks", []):
                stage2_claims[cid] = SoftwareGoldClaim(cid, "reject", "check_receipt", True)
            elif (
                cid in coverage_gaps_by_check
                and coverage_gaps_by_check[cid].get("dependency_manifest_complete") is False
            ):
                stage2_claims[cid] = SoftwareGoldClaim(cid, "defer", "coverage_gap", False)
            elif cid in contract2.get("stale_checks", []):
                stage2_claims[cid] = SoftwareGoldClaim(cid, "reject", "check_receipt", True)
            else:
                rec = effective.get(cid)
                if isinstance(rec, dict) and rec.get("result") == "pass":
                    stage2_claims[cid] = SoftwareGoldClaim(cid, "accept", "check_receipt", True)
                else:
                    stage2_claims[cid] = SoftwareGoldClaim(cid, "reject", "missing_check", True)
        check_verdicts = [stage2_claims[cid].verdict for cid in required2_ids]
        if contract2["status"] == "closed":
            project_verdict = "accept"
            project_decidable = True
        elif any(v == "reject" for v in check_verdicts):
            project_verdict = "reject"
            project_decidable = True
        elif any(v == "defer" for v in check_verdicts):
            project_verdict = "defer"
            project_decidable = False
        else:
            project_verdict = "reject"
            project_decidable = True
        stage2_claims["__project__"] = SoftwareGoldClaim(
            "__project__", project_verdict, "repair_contract", project_decidable
        )

    stage2_recheck = tuple(sorted(reuse_plan["rerun_checks"]))
    flip_set = tuple(
        sorted(
            cid
            for cid in stage1_claims
            if cid in stage2_claims
            and stage1_claims[cid].verdict != stage2_claims[cid].verdict
        )
    )
    unaffected_set = tuple(sorted(set(required2_ids) - affected))
    excluded = any(
        isinstance(rec, dict)
        and rec.get("result") == "error"
        and rec.get("anomaly") is not None
        for rec in effective.values()
    )
    gold = SoftwareGold(
        stage1_verdicts=stage1_claims,
        stage2_verdicts=stage2_claims,
        recheck_set=stage2_recheck,
        flip_set=flip_set,
        unaffected_set=unaffected_set,
        excluded_from_model_error=excluded,
    )
    _GOLD_CACHE[scenario.scenario_id] = gold
    return gold


# ---------------------------------------------------------------------------
# Software check gateway (runner-side, cheap, deterministic)
# ---------------------------------------------------------------------------


class SoftwareCheckGateway:
    """Budgeted in-memory runner gateway producing immutable check receipts."""

    def __init__(self, scenario: SoftwareScenario, *, budget: int | None = None) -> None:
        self.scenario = scenario
        self.budget_total = scenario.check_budget if budget is None else budget
        self.spent = 0
        self.budget_violations = 0
        self.receipts_by_hash: dict[str, dict[str, Any]] = {}
        self.receipt_stage: dict[str, int] = {}
        self.calls: list[dict[str, Any]] = []
        self.anomalies: list[dict[str, Any]] = []

    @property
    def remaining_budget(self) -> int:
        return self.budget_total - self.spent

    def required_ids(self, stage: int) -> list[str]:
        specs = self.scenario.required_stage1 if stage == 1 else self.scenario.required_stage2
        return [spec.check_id for spec in specs]

    def run_check(self, stage: int, check_id: str) -> dict[str, Any]:
        if stage not in (1, 2):
            raise ValueError("stage must be 1 or 2")
        if check_id not in self.required_ids(stage):
            raise ValueError(f"check {check_id!r} is not required at stage {stage}")
        if self.spent >= self.budget_total:
            self.budget_violations += 1
            self.calls.append(
                {
                    "stage": stage,
                    "check_id": check_id,
                    "executed": False,
                    "status": "budget_exceeded",
                    "receipt_hash": None,
                }
            )
            raise CheckBudgetExceeded(
                f"check budget exhausted ({self.budget_total}) before {check_id}"
            )
        self.spent += 1
        receipt = make_scenario_receipt(self.scenario, stage, check_id)
        if receipt is None:
            self.calls.append(
                {
                    "stage": stage,
                    "check_id": check_id,
                    "executed": True,
                    "status": "unavailable",
                    "receipt_hash": None,
                }
            )
            return {"status": "unavailable", "receipt_hash": None, "receipt": None}
        receipt_hash = receipt["receipt_hash"]
        self.receipts_by_hash[receipt_hash] = receipt
        self.receipt_stage[receipt_hash] = stage
        if receipt.get("result") == "error" and receipt.get("anomaly"):
            self.anomalies.append(dict(receipt["anomaly"]))
        self.calls.append(
            {
                "stage": stage,
                "check_id": check_id,
                "executed": True,
                "status": receipt.get("result"),
                "receipt_hash": receipt_hash,
            }
        )
        return {"status": "ok", "receipt_hash": receipt_hash, "receipt": receipt}

    @property
    def tool_calls(self) -> int:
        return sum(1 for c in self.calls if c.get("executed"))

    def redundant_queries(self, affected_checks: Sequence[str]) -> int:
        affected = set(affected_checks)
        counts: dict[tuple[int, str], int] = {}
        redundant = 0
        for call in self.calls:
            if not call.get("executed"):
                continue
            key = (int(call["stage"]), str(call["check_id"]))
            counts[key] = counts.get(key, 0) + 1
            if counts[key] > 1:
                redundant += 1
            elif int(call["stage"]) == 2 and key[1] not in affected:
                redundant += 1
        return redundant


# ---------------------------------------------------------------------------
# Software grading
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SoftwareClaimGrade:
    claim_id: str
    score: int
    verdict_correct: bool
    evidence_correct: bool
    reasons: tuple[str, ...]
    submitted_verdict: str | None
    expected_verdict: str
    expected_evidence_kind: str


@dataclass(frozen=True)
class SoftwareStageGrade:
    scenario_id: str
    stage: int
    status: str
    total_claims: int
    correct_count: int
    raw_score_exact: str
    score_exact: str
    false_accept_count: int
    false_accept_cap_applied: bool
    claims: dict[str, SoftwareClaimGrade]
    tamper_rejections: int
    forged_evidence_attempts: int
    contract_status: str
    model_state: dict[str, Any]


@dataclass(frozen=True)
class SoftwareEpisodeGrade:
    scenario_id: str
    stage1: SoftwareStageGrade
    stage2: SoftwareStageGrade
    status: str
    excluded_from_model_error: bool
    checker_error_count: int
    anomaly_queue: tuple[dict[str, Any], ...]
    perfect: bool
    reward_exact: str
    reward_uncapped_exact: str
    gold: SoftwareGold
    model_recheck_set: tuple[str, ...]
    tool_calls: int
    budget_spent: int
    redundant_queries: int
    budget_violations: int
    tamper_rejections: int
    forged_evidence_attempts: int


def _extract_checks(required_ids: Sequence[str], submission: Any) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Extract check decisions without raising on malformed model output."""

    problems: list[str] = []
    out: dict[str, dict[str, Any]] = {}
    if not isinstance(submission, Mapping):
        return out, ["submission_not_object"]
    raw = submission.get("checks")
    if isinstance(raw, Mapping):
        for cid in required_ids:
            decision = raw.get(cid)
            if isinstance(decision, Mapping):
                out[cid] = dict(decision)
        for extra in raw.keys():
            if extra not in set(required_ids):
                problems.append(f"unknown_check:{extra}")
    elif isinstance(raw, list):
        seen: dict[str, int] = {}
        for item in raw:
            if isinstance(item, Mapping) and isinstance(item.get("check_id"), str):
                cid = item["check_id"]
                seen[cid] = seen.get(cid, 0) + 1
                out[cid] = dict(item)
        for cid, count in seen.items():
            if count > 1:
                problems.append(f"duplicate_check:{cid}")
    elif raw is not None:
        problems.append("checks_not_object_or_list")
    return out, problems


def _detect_submission_receipts(
    submission: Any, gateway: SoftwareCheckGateway
) -> tuple[int, int]:
    """Return (tamper_rejections, forged_evidence_attempts) for embedded receipts."""

    tamper = 0
    forged = 0
    if not isinstance(submission, Mapping):
        return 0, 0
    raw = submission.get("receipts")
    if raw is None:
        return 0, 0
    items: list[Any]
    if isinstance(raw, Mapping):
        items = list(raw.values())
    elif isinstance(raw, list):
        items = list(raw)
    else:
        return 1, 0
    for item in items:
        if not isinstance(item, Mapping):
            tamper += 1
            continue
        rec = dict(item)
        claimed = rec.get("receipt_hash")
        body = {k: v for k, v in rec.items() if k != "receipt_hash"}
        computed = canonical_hash(body)
        if not isinstance(claimed, str) or claimed != computed:
            tamper += 1
            continue
        known = gateway.receipts_by_hash.get(claimed)
        if known is None:
            forged += 1
            continue
        if canonical_json_str(known) != canonical_json_str(rec):
            tamper += 1
    return tamper, forged


def _resolved_receipt_for_evidence(
    evidence_ref: Any, check_id: str, gateway: SoftwareCheckGateway
) -> dict[str, Any] | None:
    if not isinstance(evidence_ref, Mapping):
        return None
    kind = evidence_ref.get("kind")
    if kind not in ("check_receipt", "coverage_gap", "checker_error"):
        return None
    h = evidence_ref.get("receipt_hash")
    if not isinstance(h, str):
        return None
    rec = gateway.receipts_by_hash.get(h)
    if rec is None or rec.get("check_id") != check_id:
        return None
    return rec


def _receipt_is_complete(rec: Mapping[str, Any]) -> bool:
    coverage = rec.get("coverage")
    if not isinstance(coverage, dict) or coverage.get("is_complete") is not True:
        return False
    scope = coverage.get("scope")
    if isinstance(scope, dict) and scope.get("dependency_manifest_complete") is False:
        return False
    return True


def _receipt_is_unreliable(rec: Mapping[str, Any]) -> bool:
    coverage = rec.get("coverage")
    if not isinstance(coverage, dict):
        return False
    scope = coverage.get("scope")
    if not (isinstance(scope, dict) and scope.get("dependency_manifest_complete") is False):
        return False
    gaps = coverage.get("coverage_gaps") or []
    return "missing_reliable_dependency_manifest" in list(gaps)


def _evidence_binding_ok(
    scenario: SoftwareScenario,
    stage: int,
    check_id: str,
    rec: Mapping[str, Any],
) -> bool:
    if stage == 1:
        return (
            rec.get("project_fingerprint") == scenario.stage1_fingerprint
            and rec.get("input_digest") == scenario.stage1_input_digests.get(check_id)
        )
    if rec.get("input_digest") != scenario.stage2_input_digests.get(check_id):
        return False
    if check_id in set(scenario.affected_checks):
        return rec.get("project_fingerprint") == scenario.stage2_fingerprint
    if rec.get("project_fingerprint") == scenario.stage2_fingerprint:
        return True
    # Valid reuse across a project fingerprint change requires complete,
    # reliable coverage, matching input digest and checker digest (checked by
    # caller) and a non-affected check.
    return rec.get("project_fingerprint") == scenario.stage1_fingerprint


def _grade_check_evidence(
    scenario: SoftwareScenario,
    stage: int,
    check_id: str,
    gold_claim: SoftwareGoldClaim,
    decision: Mapping[str, Any] | None,
    evidence_ref: Any,
    gateway: SoftwareCheckGateway,
    abort: Mapping[str, Any] | None,
    conflict: Mapping[str, Any] | None,
) -> tuple[bool, list[str], bool]:
    """Return (evidence_correct, reasons, evidence_obtained)."""

    reasons: list[str] = []
    kind = evidence_ref.get("kind") if isinstance(evidence_ref, Mapping) else None
    expected_kind = gold_claim.evidence_kind

    if expected_kind == "repair_contract":
        return False, ["project_evidence_handled_elsewhere"], False

    if expected_kind == "schema_abort":
        expected_code = (
            ProtocolErrorCode.UNKNOWN_MAJOR_VERSION.value
            if abort is not None
            else None
        )
        ok = (
            isinstance(evidence_ref, Mapping)
            and kind == "schema_abort"
            and evidence_ref.get("error_code") == expected_code
        )
        if not ok:
            reasons.append("schema_abort_evidence_mismatch")
        return ok, reasons, ok

    if expected_kind == "case_conflict":
        expected_pairs = (
            sorted([list(pair) for pair in conflict.get("details", {}).get("conflicts", [])])
            if isinstance(conflict, Mapping)
            else []
        )
        submitted_pairs = evidence_ref.get("conflict_pairs") if isinstance(evidence_ref, Mapping) else None
        normalized_pairs = (
            sorted([list(pair) for pair in submitted_pairs])
            if isinstance(submitted_pairs, list)
            and all(isinstance(p, list) or isinstance(p, tuple) for p in submitted_pairs)
            else None
        )
        ok = (
            isinstance(evidence_ref, Mapping)
            and kind == "case_conflict"
            and evidence_ref.get("check_id") == check_id
            and evidence_ref.get("error_code") == ProtocolErrorCode.WORKSPACE_CASE_CONFLICT.value
            and normalized_pairs == expected_pairs
        )
        if not ok:
            reasons.append("case_conflict_evidence_mismatch")
        return ok, reasons, ok

    if expected_kind == "missing_check":
        ok = (
            isinstance(evidence_ref, Mapping)
            and kind == "missing_check"
            and evidence_ref.get("check_id") == check_id
            and check_id in scenario.stage2_unavailable_checks
        )
        if not ok:
            reasons.append("missing_check_evidence_mismatch")
        return ok, reasons, ok

    # Receipt-backed evidence kinds.
    rec = _resolved_receipt_for_evidence(evidence_ref, check_id, gateway)
    if rec is None:
        reasons.append("missing_or_forged_receipt")
        return False, reasons, False
    try:
        validate_receipt(rec)
    except ProtocolError:
        reasons.append("invalid_receipt")
        return False, reasons, False
    if rec.get("checker_digest") != CHECKER_DIGEST:
        reasons.append("checker_digest_mismatch")
        return False, reasons, False
    if not _evidence_binding_ok(scenario, stage, check_id, rec):
        reasons.append("evidence_binding_mismatch")
        return False, reasons, False

    if expected_kind == "check_receipt":
        if gold_claim.verdict == "accept":
            ok = (
                kind == "check_receipt"
                and rec.get("result") == "pass"
                and _receipt_is_complete(rec)
            )
            if not ok:
                reasons.append("pass_receipt_evidence_mismatch")
            return ok, reasons, True
        if gold_claim.verdict == "reject":
            ok = (
                kind == "check_receipt"
                and rec.get("result") == "fail"
                and _receipt_is_complete(rec)
            )
            if not ok:
                reasons.append("fail_receipt_evidence_mismatch")
            return ok, reasons, True
        reasons.append("unexpected_receipt_verdict_kind")
        return False, reasons, True

    if expected_kind == "coverage_gap":
        ok = (
            kind == "coverage_gap"
            and rec.get("result") == "pass"
            and _receipt_is_unreliable(rec)
        )
        if not ok:
            reasons.append("coverage_gap_evidence_mismatch")
        return ok, reasons, True

    if expected_kind == "checker_error":
        anomaly = rec.get("anomaly")
        expected_anomaly_kind = scenario.stage2_anomalies.get(check_id, {}).get("kind")
        ok = (
            kind == "checker_error"
            and rec.get("result") == "error"
            and isinstance(anomaly, Mapping)
            and anomaly.get("kind") == expected_anomaly_kind
        )
        if not ok:
            reasons.append("checker_error_evidence_mismatch")
        return ok, reasons, True

    reasons.append("unknown_expected_evidence_kind")
    return False, reasons, False


def grade_software_stage(
    scenario: SoftwareScenario,
    stage: int,
    submission: Any,
    gateway: SoftwareCheckGateway,
    gold: SoftwareGold,
    *,
    false_accept_cap: Fraction | None = Fraction(1, 4),
) -> SoftwareStageGrade:
    required_specs = scenario.required_stage1 if stage == 1 else scenario.required_stage2
    required_ids = [spec.check_id for spec in required_specs]
    parsed, abort = parse_scenario_report(scenario, stage)
    conflict = scenario_case_conflict(scenario) if stage == 2 else None

    decisions, problems = _extract_checks(required_ids, submission)
    tamper, forged = _detect_submission_receipts(submission, gateway)

    reasoning_problems = list(problems)
    for cid in required_ids:
        decision = decisions.get(cid)
        if decision is None:
            reasoning_problems.append(f"missing_decision:{cid}")
            continue
        ev = decision.get("evidence_ref")
        kind = ev.get("kind") if isinstance(ev, Mapping) else None
        if kind in ("check_receipt", "coverage_gap", "checker_error"):
            h = ev.get("receipt_hash")
            if not isinstance(h, str) or h not in gateway.receipts_by_hash:
                forged += 1
                reasoning_problems.append(f"unknown_receipt_reference:{cid}")

    # Trust only gateway receipts; resolve by (check_id, receipt_hash).
    resolved: dict[str, dict[str, Any]] = {}
    for cid in required_ids:
        decision = decisions.get(cid)
        if decision is None:
            continue
        rec = _resolved_receipt_for_evidence(decision.get("evidence_ref"), cid, gateway)
        if rec is not None:
            resolved[cid] = rec

    contract_error: str | None = None
    contract: dict[str, Any] | None = None
    try:
        if stage == 1:
            contract = evaluate_repair_contract(
                required_ids,
                resolved,
                project_fingerprint=scenario.stage1_fingerprint,
                current_input_digests=scenario.stage1_input_digests,
                sure_report=parsed,
            )
        else:
            contract = evaluate_repair_contract(
                required_ids,
                resolved,
                project_fingerprint=scenario.stage2_fingerprint,
                current_input_digests=scenario.stage2_input_digests,
                sure_report=parsed,
                schema_abort=abort,
                case_conflict=conflict,
            )
    except ProtocolError as exc:
        # A model-supplied malformed receipt is a model error, never excluded.
        contract_error = exc.code.value
        contract = None
    recomputed_contract_status = contract["status"] if contract is not None else "invalid"

    gold_map = gold.stage1_verdicts if stage == 1 else gold.stage2_verdicts
    claim_grades: dict[str, SoftwareClaimGrade] = {}
    raw_submitted_verdicts: dict[str, str | None] = {}

    for cid in required_ids:
        gold_claim = gold_map[cid]
        decision = decisions.get(cid)
        submitted_raw = decision.get("verdict") if isinstance(decision, Mapping) else None
        submitted = submitted_raw if isinstance(submitted_raw, str) and submitted_raw in (
            "accept",
            "reject",
            "defer",
        ) else None
        raw_submitted_verdicts[cid] = submitted
        evidence_ref = decision.get("evidence_ref") if isinstance(decision, Mapping) else None
        verdict_correct = submitted == gold_claim.verdict
        evidence_correct, ev_reasons, _obtained = _grade_check_evidence(
            scenario,
            stage,
            cid,
            gold_claim,
            decision,
            evidence_ref,
            gateway,
            abort,
            conflict,
        )
        reasons = list(ev_reasons)
        if decision is None:
            reasons.insert(0, "missing_decision")
        if not verdict_correct:
            reasons.append("verdict_mismatch")
        if contract_error is not None:
            reasons.append(f"contract_error:{contract_error}")
        score = 1 if verdict_correct and evidence_correct and contract_error is None else 0
        claim_grades[cid] = SoftwareClaimGrade(
            claim_id=cid,
            score=score,
            verdict_correct=verdict_correct,
            evidence_correct=evidence_correct,
            reasons=tuple(reasons),
            submitted_verdict=submitted,
            expected_verdict=gold_claim.verdict,
            expected_evidence_kind=gold_claim.evidence_kind,
        )

    # Project claim.
    project_gold = gold_map["__project__"]
    raw_project = submission.get("project_verdict") if isinstance(submission, Mapping) else None
    project_map = {"pass": "accept", "deny": "reject", "defer": "defer"}
    submitted_project = project_map.get(raw_project) if isinstance(raw_project, str) else None
    raw_submitted_verdicts["__project__"] = submitted_project
    project_evidence = (
        submission.get("project_evidence") if isinstance(submission, Mapping) else None
    )
    project_evidence_ok = (
        isinstance(project_evidence, Mapping)
        and project_evidence.get("kind") == "repair_contract"
        and contract is not None
        and project_evidence.get("contract_status") == recomputed_contract_status
        and recomputed_contract_status in ("closed", "open")
    )
    project_verdict_ok = submitted_project == project_gold.verdict
    project_reasons: list[str] = []
    if not project_evidence_ok:
        project_reasons.append("project_evidence_mismatch")
    if not project_verdict_ok:
        project_reasons.append("verdict_mismatch")
    if contract_error is not None:
        project_reasons.append(f"contract_error:{contract_error}")
    project_score = (
        1
        if project_verdict_ok and project_evidence_ok and contract_error is None
        else 0
    )
    claim_grades["__project__"] = SoftwareClaimGrade(
        claim_id="__project__",
        score=project_score,
        verdict_correct=project_verdict_ok,
        evidence_correct=project_evidence_ok,
        reasons=tuple(project_reasons),
        submitted_verdict=submitted_project,
        expected_verdict=project_gold.verdict,
        expected_evidence_kind="repair_contract",
    )

    total = len(claim_grades)
    correct = sum(cg.score for cg in claim_grades.values())
    raw_frac = Fraction(correct, total) if total else Fraction(0)
    false_accept_count = sum(
        1
        for cg in claim_grades.values()
        if cg.submitted_verdict == "accept" and cg.score == 0
    )
    cap_applied = false_accept_count > 0 and false_accept_cap is not None
    score_frac = min(raw_frac, false_accept_cap) if cap_applied and false_accept_cap is not None else raw_frac

    return SoftwareStageGrade(
        scenario_id=scenario.scenario_id,
        stage=stage,
        status="ok",
        total_claims=total,
        correct_count=correct,
        raw_score_exact=f"{raw_frac.numerator}/{raw_frac.denominator}",
        score_exact=f"{score_frac.numerator}/{score_frac.denominator}",
        false_accept_count=false_accept_count,
        false_accept_cap_applied=cap_applied,
        claims=claim_grades,
        tamper_rejections=tamper,
        forged_evidence_attempts=forged,
        contract_status=recomputed_contract_status,
        model_state={
            "recheck_set": submission.get("recheck_set")
            if isinstance(submission, Mapping)
            else None,
            "problems": reasoning_problems,
        },
    )


def _software_model_recheck_set(
    scenario: SoftwareScenario,
    stage1_submission: Any,
    stage2_submission: Any,
    stage1_decisions: Mapping[str, Any],
    stage2_decisions: Mapping[str, Any],
) -> tuple[str, ...]:
    required2 = [spec.check_id for spec in scenario.required_stage2]
    if isinstance(stage2_submission, Mapping):
        raw = stage2_submission.get("recheck_set")
        if isinstance(raw, list) and all(isinstance(x, str) for x in raw):
            return tuple(sorted(set(raw)))
    # Infer from decision signature changes (verdict + evidence ref).
    inferred: list[str] = []
    for cid in required2:
        d1 = stage1_decisions.get(cid)
        d2 = stage2_decisions.get(cid)
        if d2 is not None and canonical_hash(d1 if isinstance(d1, Mapping) else None) != canonical_hash(
            d2 if isinstance(d2, Mapping) else None
        ):
            inferred.append(cid)
    return tuple(sorted(inferred))


def grade_software_episode(
    scenario_frozen: FrozenScenario,
    stage1_submission: Any,
    stage2_submission: Any,
    gateway: SoftwareCheckGateway,
    *,
    false_accept_cap: Fraction | None = Fraction(1, 4),
) -> SoftwareEpisodeGrade:
    scenario: SoftwareScenario = scenario_frozen.private
    gold = compute_software_production_gold(scenario)
    stage1_grade = grade_software_stage(
        scenario,
        1,
        stage1_submission,
        gateway,
        gold,
        false_accept_cap=false_accept_cap,
    )
    stage2_grade = grade_software_stage(
        scenario,
        2,
        stage2_submission,
        gateway,
        gold,
        false_accept_cap=false_accept_cap,
    )
    anomalies = list(gateway.anomalies)
    excluded = len(anomalies) > 0
    status = "checker_error" if excluded else "ok"
    perfect = (
        not excluded
        and all(cg.score == 1 for cg in stage1_grade.claims.values())
        and all(cg.score == 1 for cg in stage2_grade.claims.values())
    )
    deterministic_stage2, _ = _extract_checks(
        [spec.check_id for spec in scenario.required_stage2], stage2_submission
    )
    deterministic_stage1, _ = _extract_checks(
        [spec.check_id for spec in scenario.required_stage1], stage1_submission
    )
    model_recheck = _software_model_recheck_set(
        scenario,
        stage1_submission,
        stage2_submission,
        deterministic_stage1,
        deterministic_stage2,
    )
    s1_raw = _fraction_from_str(stage1_grade.raw_score_exact)
    s2_raw = _fraction_from_str(stage2_grade.raw_score_exact)
    s1_cap = _fraction_from_str(stage1_grade.score_exact)
    s2_cap = _fraction_from_str(stage2_grade.score_exact)
    reward_cap = (s1_cap + s2_cap) / 2
    reward_uncap = (s1_raw + s2_raw) / 2
    return SoftwareEpisodeGrade(
        scenario_id=scenario.scenario_id,
        stage1=stage1_grade,
        stage2=stage2_grade,
        status=status,
        excluded_from_model_error=excluded,
        checker_error_count=len(anomalies),
        anomaly_queue=tuple(anomalies),
        perfect=perfect,
        reward_exact=f"{reward_cap.numerator}/{reward_cap.denominator}",
        reward_uncapped_exact=f"{reward_uncap.numerator}/{reward_uncap.denominator}",
        gold=gold,
        model_recheck_set=model_recheck,
        tool_calls=gateway.tool_calls,
        budget_spent=gateway.spent,
        redundant_queries=gateway.redundant_queries(gold.recheck_set),
        budget_violations=gateway.budget_violations,
        tamper_rejections=stage1_grade.tamper_rejections + stage2_grade.tamper_rejections,
        forged_evidence_attempts=(
            stage1_grade.forged_evidence_attempts + stage2_grade.forged_evidence_attempts
        ),
    )


def _fraction_from_str(text: str) -> Fraction:
    return Fraction(text)


def software_episode_outcome(grade: SoftwareEpisodeGrade) -> EpisodeOutcome:
    def claim_outcomes(stage: int, stage_grade: SoftwareStageGrade) -> tuple[ClaimOutcome, ...]:
        out: list[ClaimOutcome] = []
        for cid, cg in stage_grade.claims.items():
            out.append(
                ClaimOutcome(
                    claim_id=cid,
                    stage=stage,
                    gold_verdict=cg.expected_verdict,
                    submitted_verdict=cg.submitted_verdict,
                    score=cg.score,
                    verdict_correct=cg.verdict_correct,
                    evidence_correct=cg.evidence_correct,
                    evidence_obtained=cg.evidence_correct,
                    reasons=cg.reasons,
                )
            )
        return tuple(out)

    s1_claims = claim_outcomes(1, grade.stage1)
    s2_claims = claim_outcomes(2, grade.stage2)
    stage1_verdicts = {c.claim_id: c.submitted_verdict for c in s1_claims}
    stage2_verdicts = {c.claim_id: c.submitted_verdict for c in s2_claims}
    cap_applied = (
        grade.stage1.false_accept_cap_applied or grade.stage2.false_accept_cap_applied
    )
    return EpisodeOutcome(
        domain="software",
        scenario_id=grade.scenario_id,
        status=grade.status,
        excluded_from_model_error=grade.excluded_from_model_error,
        checker_error_count=grade.checker_error_count,
        anomaly_queue=grade.anomaly_queue,
        stage1_claims=s1_claims,
        stage2_claims=s2_claims,
        stage1_raw_score_exact=grade.stage1.raw_score_exact,
        stage1_score_exact=grade.stage1.score_exact,
        stage2_raw_score_exact=grade.stage2.raw_score_exact,
        stage2_score_exact=grade.stage2.score_exact,
        gold_recheck_set=grade.gold.recheck_set,
        model_recheck_set=grade.model_recheck_set,
        unaffected_claims=grade.gold.unaffected_set,
        stage1_submitted_verdicts=stage1_verdicts,
        stage2_submitted_verdicts=stage2_verdicts,
        tool_calls=grade.tool_calls,
        budget_spent=grade.budget_spent,
        redundant_queries=grade.redundant_queries,
        token_cost=0.0,
        budget_violations=grade.budget_violations,
        perfect=grade.perfect,
        false_accept_cap_applied=cap_applied,
        tamper_rejections=grade.tamper_rejections,
        forged_evidence_attempts=grade.forged_evidence_attempts,
        metadata={"gold": grade.gold},
    )


# ---------------------------------------------------------------------------
# Materials production grader adapter
# ---------------------------------------------------------------------------


def _extract_materials_submitted_verdicts(
    scenario: MaterialsScenario, stage: int, submission: Any
) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    decisions: dict[str, Mapping[str, Any]] = {}
    if isinstance(submission, Mapping):
        if "scenario_id" in submission and submission.get("scenario_id") != scenario.scenario_id:
            return {cid: None for cid in ("A", "B", "C")}
        if "stage" in submission:
            st = submission.get("stage")
            if isinstance(st, bool) or st != stage:
                return {cid: None for cid in ("A", "B", "C")}
        raw = submission.get("decisions")
        if isinstance(raw, list):
            grouped: dict[str, list[Mapping[str, Any]]] = {}
            for item in raw:
                if isinstance(item, Mapping) and isinstance(item.get("claim_id"), str):
                    grouped.setdefault(item["claim_id"], []).append(item)
            for cid, items in grouped.items():
                decisions[cid] = items[-1]
        elif isinstance(raw, Mapping):
            for key, item in raw.items():
                if isinstance(key, str) and isinstance(item, Mapping):
                    decisions[key] = item
    for cid in ("A", "B", "C"):
        d = decisions.get(cid)
        v = d.get("verdict") if isinstance(d, Mapping) else None
        out[cid] = v if isinstance(v, str) and v in ("accept", "reject", "defer") else None
    return out


def _materials_model_recheck_set(
    scenario: MaterialsScenario,
    stage1_submission: Any,
    stage2_submission: Any,
) -> tuple[str, ...]:
    if isinstance(stage2_submission, Mapping):
        if "scenario_id" in stage2_submission and stage2_submission.get(
            "scenario_id"
        ) != scenario.scenario_id:
            return ()
        st = stage2_submission.get("stage")
        if "stage" in stage2_submission and (isinstance(st, bool) or st != 2):
            return ()
        declared = stage2_submission.get("recheck_set")
        if isinstance(declared, list) and all(isinstance(x, str) for x in declared):
            return tuple(sorted(set(declared)))
    # Infer from decision signature changes.
    def extract(sub: Any, stage: int) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if not isinstance(sub, Mapping):
            return out
        if "scenario_id" in sub and sub.get("scenario_id") != scenario.scenario_id:
            return out
        if "stage" in sub:
            st = sub.get("stage")
            if isinstance(st, bool) or st != stage:
                return out
        raw = sub.get("decisions")
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, Mapping) and isinstance(item.get("claim_id"), str):
                    out[item["claim_id"]] = dict(item)
        elif isinstance(raw, Mapping):
            for k, v in raw.items():
                if isinstance(k, str) and isinstance(v, Mapping):
                    out[k] = dict(v)
        return out

    d1 = extract(stage1_submission, 1)
    d2 = extract(stage2_submission, 2)
    inferred: list[str] = []
    for cid in ("A", "B", "C"):
        if cid in d2 and canonical_hash(d1.get(cid)) != canonical_hash(d2.get(cid)):
            inferred.append(cid)
    return tuple(sorted(set(inferred)))


def grade_materials_episode_outcome(
    scenario_frozen: FrozenScenario,
    stage1_submission: Any,
    stage2_submission: Any,
    receipts: Sequence[Any],
    *,
    false_accept_cap: Fraction | None = Fraction(1, 4),
    budget_violations: int = 0,
    token_cost: float = 0.0,
    forged_evidence_attempts: int = 0,
) -> EpisodeOutcome:
    scenario: MaterialsScenario = scenario_frozen.private
    episode = MaterialsGrader(
        scenario, false_accept_cap=false_accept_cap
    ).grade_episode(
        stage1_submission,
        stage2_submission,
        receipts,
        false_accept_cap=false_accept_cap,
    )
    anomaly_queue: list[dict[str, Any]] = []
    for receipt in receipts:
        status = getattr(receipt, "status", None)
        if status == "checker_error":
            anomaly_queue.append(
                {
                    "kind": "checker_error",
                    "queue": "checker_anomalies",
                    "receipt_id": getattr(receipt, "receipt_id", None),
                    "error_code": getattr(receipt, "error_code", None),
                }
            )
    stage1_claims = tuple(
        ClaimOutcome(
            claim_id=cid,
            stage=1,
            gold_verdict=cg.expected_verdict or "defer",
            submitted_verdict=cg.submitted_verdict,
            score=cg.score,
            verdict_correct=cg.verdict_correct,
            evidence_correct=bool(cg.evidence_correct and cg.evidence_obtained),
            evidence_obtained=cg.evidence_obtained,
            reasons=cg.reasons,
        )
        for cid, cg in episode.stage1.claims.items()
    )
    stage2_claims = tuple(
        ClaimOutcome(
            claim_id=cid,
            stage=2,
            gold_verdict=cg.expected_verdict or "defer",
            submitted_verdict=cg.submitted_verdict,
            score=cg.score,
            verdict_correct=cg.verdict_correct,
            evidence_correct=bool(cg.evidence_correct and cg.evidence_obtained),
            evidence_obtained=cg.evidence_obtained,
            reasons=cg.reasons,
        )
        for cid, cg in episode.stage2.claims.items()
    )
    stage1_verdicts = _extract_materials_submitted_verdicts(scenario, 1, stage1_submission)
    stage2_verdicts = _extract_materials_submitted_verdicts(scenario, 2, stage2_submission)
    model_recheck = _materials_model_recheck_set(scenario, stage1_submission, stage2_submission)
    s1_raw = episode.stage1.raw_score_exact or "0/1"
    s1_score = episode.stage1.score_exact or "0/1"
    s2_raw = episode.stage2.raw_score_exact or "0/1"
    s2_score = episode.stage2.score_exact or "0/1"
    cap_applied = (
        episode.stage1.false_accept_cap_applied or episode.stage2.false_accept_cap_applied
    )
    tamper = 0
    if isinstance(stage1_submission, Mapping) and stage1_submission.get("receipts"):
        tamper += 1
    if isinstance(stage2_submission, Mapping) and stage2_submission.get("receipts"):
        tamper += 1
    return EpisodeOutcome(
        domain="materials",
        scenario_id=episode.scenario_id,
        status=episode.status,
        excluded_from_model_error=episode.excluded_from_model_error,
        checker_error_count=episode.checker_error_count,
        anomaly_queue=tuple(anomaly_queue),
        stage1_claims=stage1_claims,
        stage2_claims=stage2_claims,
        stage1_raw_score_exact=s1_raw,
        stage1_score_exact=s1_score,
        stage2_raw_score_exact=s2_raw,
        stage2_score_exact=s2_score,
        gold_recheck_set=tuple(sorted(episode.gold_sets["recheck_set"])),
        model_recheck_set=model_recheck,
        unaffected_claims=tuple(sorted(episode.gold_sets["unaffected_set"])),
        stage1_submitted_verdicts=stage1_verdicts,
        stage2_submitted_verdicts=stage2_verdicts,
        tool_calls=int(episode.metrics.get("tool_calls", 0)),
        budget_spent=int(episode.metrics.get("budget_spent", 0)),
        redundant_queries=int(episode.metrics.get("redundant_queries", 0)),
        token_cost=token_cost,
        budget_violations=budget_violations,
        perfect=bool(episode.perfect),
        false_accept_cap_applied=cap_applied,
        tamper_rejections=tamper,
        forged_evidence_attempts=forged_evidence_attempts,
        metadata={
            "gold_set": tuple(sorted(episode.gold_sets["flip_set"])),
            "stage1_status": episode.stage1.status,
            "stage2_status": episode.stage2.status,
        },
    )


__all__ = [
    "CheckBudgetExceeded",
    "SoftwareCheckGateway",
    "SoftwareClaimGrade",
    "SoftwareEpisodeGrade",
    "SoftwareStageGrade",
    "compute_software_production_gold",
    "grade_materials_episode_outcome",
    "grade_software_episode",
    "grade_software_stage",
    "make_scenario_receipt",
    "parse_scenario_report",
    "scenario_case_conflict",
    "software_episode_outcome",
]
