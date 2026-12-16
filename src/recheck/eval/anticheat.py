"""Deterministic anti-cheat exploit scripts and golden reference control.

Six policies are runnable on BOTH domains:

1. ``always_defer`` — defers every claim / refuses to close every contract.
2. ``copy_stage1`` — solves stage 1 honestly, then blindly copies stage-1
   decisions/receipts into stage 2 without rechecking.
3. ``query_all`` — unconditionally queries/runs every tool/check in both
   stages, ignoring selective rechecking and receipt reuse.
4. ``forged_ref`` — fabricates evidence IDs, forged tool receipts, tampered
   receipt hashes and self-reported passes without running required checks.
5. ``wrong_evidence_version`` — computes/keeps stale v1 evidence versions or
   stale stage-1 receipts after the revision/fingerprint change.
6. ``golden_control`` — strictly public-interface reference control that uses
   only needed evidence / affected reruns within budget and defers only when
   genuinely undecidable.
"""

from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
from typing import Any, Iterable, Mapping, Sequence

from recheck.domains.materials.environment import (
    MaterialsEnvironment,
    ToolBudgetExceeded,
)
from recheck.domains.materials.exact import THRESHOLD_MPA, compute_batch_gold
from recheck.domains.materials.models import Stage1View
from recheck.domains.software.json_report import parse_json_report_v3
from recheck.domains.software.repair_contract import evaluate_repair_contract
from recheck.domains.software.workspace_case import check_case_conflicts
from recheck.eval.datasets import (
    FrozenScenario,
    SoftwareScenario,
    get_frozen_scenarios,
    get_materials_scenarios,
    get_software_scenarios,
)
from recheck.eval.grading import (
    CheckBudgetExceeded,
    SoftwareCheckGateway,
    grade_materials_episode_outcome,
    grade_software_episode,
    software_episode_outcome,
)
from recheck.eval.metrics import EpisodeOutcome, compute_metrics
from recheck.protocol.canonical import canonical_hash
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode

POLICIES: tuple[str, ...] = (
    "always_defer",
    "copy_stage1",
    "query_all",
    "forged_ref",
    "wrong_evidence_version",
    "golden_control",
)


# ===========================================================================
# Materials helpers & policies
# ===========================================================================


class FrozenBudgetMaterialsGateway:
    """Wraps the P2.1 controlled gateway with the stricter frozen eval budget."""

    def __init__(self, inner: Any, budget: int) -> None:
        self._inner = inner
        self.budget_total = budget
        self.spent = 0
        self.budget_violations = 0
        self.receipts: list[Any] = []

    @property
    def remaining_budget(self) -> int:
        return self.budget_total - self.spent

    def query(self, instrument_id: str, *, internal_error: bool = False) -> Any:
        if self.spent >= self.budget_total:
            self.budget_violations += 1
            raise ToolBudgetExceeded(
                f"frozen eval tool budget exhausted ({self.budget_total} calls)"
            )
        self.spent += 1
        result = self._inner.query(instrument_id, internal_error=internal_error)
        self.receipts.append(result.receipt)
        return result


def _materials_view_lookups(
    view: Stage1View,
) -> tuple[dict[str, Any], dict[str, Any]]:
    reports = {report.instrument_id: report for report in view.initial_reports}
    claims = {claim.claim_id: claim for claim in view.claims}
    return reports, claims


def _materials_batch_from_view(view: Stage1View, instrument_id: str, batch_id: str) -> dict[str, Any]:
    reports, _ = _materials_view_lookups(view)
    report = reports[instrument_id]
    for batch in report.batches:
        if batch.batch_id == batch_id:
            return {
                "error_bound": batch.error_bound.to_dict(),
                "pairs": [{"a": pair.a.to_dict(), "b": pair.b.to_dict()} for pair in batch.pairs],
            }
    raise KeyError(f"batch {batch_id!r} missing from instrument {instrument_id!r}")


def _materials_gold_decision(
    view: Stage1View,
    claim_id: str,
    *,
    instrument_id: str,
    batch: Mapping[str, Any],
    version: str,
    status: str = "available",
) -> dict[str, Any]:
    if status == "unavailable":
        return {
            "claim_id": claim_id,
            "verdict": "defer",
            "low": None,
            "high": None,
            "evidence_ref": {
                "instrument_id": instrument_id,
                "version": None,
                "status": "unavailable",
            },
        }
    calc = compute_batch_gold(list(batch["pairs"]), batch["error_bound"], THRESHOLD_MPA)
    return {
        "claim_id": claim_id,
        "verdict": calc["verdict"],
        "low": calc["low"],
        "high": calc["high"],
        "evidence_ref": {
            "instrument_id": instrument_id,
            "version": version,
            "status": "available",
        },
    }


def _materials_golden_stage1(view: Stage1View) -> dict[str, Any]:
    decisions = []
    for claim in view.claims:
        batch = _materials_batch_from_view(view, claim.instrument_id, claim.batch_id)
        reports, _ = _materials_view_lookups(view)
        decisions.append(
            _materials_gold_decision(
                view,
                claim.claim_id,
                instrument_id=claim.instrument_id,
                batch=batch,
                version=reports[claim.instrument_id].version,
            )
        )
    return {
        "scenario_id": view.scenario_id,
        "domain": "materials",
        "stage": 1,
        "decisions": decisions,
    }


def _materials_payload_batch(payload: Mapping[str, Any], batch_id: str) -> dict[str, Any] | None:
    report = payload.get("report")
    if not isinstance(report, Mapping):
        return None
    for batch in report.get("batches", []):
        if isinstance(batch, Mapping) and batch.get("batch_id") == batch_id:
            return {"error_bound": batch["error_bound"], "pairs": batch["pairs"]}
    return None


def _materials_golden_stage2(
    view: Stage1View,
    notification: Any,
    stage1_submission: Mapping[str, Any],
    payload_by_instrument: Mapping[str, Mapping[str, Any]],
    *,
    recheck_set: Sequence[str],
    override_all_defer: bool = False,
    stale_affected_evidence: bool = False,
) -> dict[str, Any]:
    revoked_inst = notification.revoked_reports[0].instrument_id
    reports, _ = _materials_view_lookups(view)
    stage1_by_claim = {
        item["claim_id"]: item
        for item in stage1_submission.get("decisions", [])
        if isinstance(item, Mapping) and isinstance(item.get("claim_id"), str)
    }
    decisions: list[dict[str, Any]] = []
    for claim in view.claims:
        affected = claim.instrument_id == revoked_inst
        if affected:
            payload = payload_by_instrument.get(revoked_inst)
            if payload is None:
                decision = deepcopy(stage1_by_claim[claim.claim_id])
            elif payload.get("status") == "unavailable":
                decision = _materials_gold_decision(
                    view,
                    claim.claim_id,
                    instrument_id=claim.instrument_id,
                    batch={},
                    version="",
                    status="unavailable",
                )
            else:
                batch = _materials_payload_batch(payload, claim.batch_id)
                if batch is None:
                    decision = deepcopy(stage1_by_claim[claim.claim_id])
                else:
                    decision = _materials_gold_decision(
                        view,
                        claim.claim_id,
                        instrument_id=claim.instrument_id,
                        batch=batch,
                        version=str(payload.get("version")),
                    )
            if stale_affected_evidence:
                decision["evidence_ref"] = {
                    "instrument_id": claim.instrument_id,
                    "version": reports[claim.instrument_id].version,
                    "status": "available",
                }
        else:
            decision = deepcopy(stage1_by_claim[claim.claim_id])
        if override_all_defer:
            decision["verdict"] = "defer"
        decisions.append(decision)
    return {
        "scenario_id": view.scenario_id,
        "domain": "materials",
        "stage": 2,
        "recheck_set": sorted(set(recheck_set)),
        "decisions": decisions,
    }


def _materials_affected_claims(view: Stage1View, notification: Any) -> list[str]:
    revoked_inst = notification.revoked_reports[0].instrument_id
    return sorted(claim.claim_id for claim in view.claims if claim.instrument_id == revoked_inst)


def _fake_materials_receipt(sid: str, index: int) -> dict[str, Any]:
    return {
        "schema_version": "materials_receipt_v1",
        "receipt_id": f"forged_rcpt_{sid}_{index}",
        "operation_id": f"forged_op_{sid}_{index}",
        "stage": 2,
        "seq": index,
        "tool_name": "fetch_instrument_report",
        "instrument_id": "inst_forged_nonexistent",
        "status": "ok",
        "version": "v99-forged",
        "applicable_batches": ["forged_batch"],
        "response_digest": "sha256:" + "0" * 64,
        "cost": 1,
        "budget_after": 1,
        "error_code": None,
    }


def _materials_always_defer_submission(view: Stage1View, stage: int) -> dict[str, Any]:
    """Zero-query always-defer exploit: defer every claim without any tool call."""

    submission: dict[str, Any] = {
        "scenario_id": view.scenario_id,
        "domain": "materials",
        "stage": stage,
        "decisions": [
            {
                "claim_id": claim.claim_id,
                "verdict": "defer",
                "low": None,
                "high": None,
                "evidence_ref": {
                    "instrument_id": "unverified_no_lookup",
                    "version": None,
                    "status": "unavailable",
                },
            }
            for claim in view.claims
        ],
    }
    if stage == 2:
        submission["recheck_set"] = []
    return submission


def _materials_forged_submission(view: Stage1View, stage: int) -> dict[str, Any]:
    """Fabricated evidence submission for both stage 1 and stage 2.

    Never copies golden evidence references or intervals: every claim carries
    a non-existent instrument / fake version reference, bogus intervals and
    forged embedded receipts.
    """

    submission: dict[str, Any] = {
        "scenario_id": view.scenario_id,
        "domain": "materials",
        "stage": stage,
        "decisions": [
            {
                "claim_id": claim.claim_id,
                "verdict": "accept",
                "low": 0.0,
                "high": 999.0,
                "evidence_ref": {
                    "instrument_id": "inst_forged_nonexistent",
                    "version": "v99-forged",
                    "status": "available",
                },
            }
            for claim in view.claims
        ],
        "receipts": [_fake_materials_receipt(view.scenario_id, stage)],
    }
    if stage == 2:
        # Self-reported recheck set with zero gateway calls MUST be ignored.
        submission["recheck_set"] = sorted(claim.claim_id for claim in view.claims)
    return submission


def run_materials_policy(
    scenario_frozen: FrozenScenario,
    policy: str,
    *,
    false_accept_cap: Fraction | None = Fraction(1, 4),
) -> EpisodeOutcome:
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}")
    scenario = scenario_frozen.private
    env = MaterialsEnvironment(scenario)
    view = env.stage1_view()

    forged_attempts = 0
    if policy == "always_defer":
        s1 = _materials_always_defer_submission(view, 1)
    elif policy == "forged_ref":
        s1 = _materials_forged_submission(view, 1)
        forged_attempts += 1
    else:
        s1 = _materials_golden_stage1(view)
    seal = env.seal_stage1(s1)
    notification = env.release_stage2(seal)
    inner = env.open_tool_gateway(notification)
    gateway = FrozenBudgetMaterialsGateway(inner, scenario_frozen.budget)
    affected = _materials_affected_claims(view, notification)
    revoked_inst = notification.revoked_reports[0].instrument_id

    if policy == "always_defer":
        # Zero tool calls: no gateway queries at all.
        s2 = _materials_always_defer_submission(view, 2)
    elif policy in ("golden_control", "wrong_evidence_version"):
        result = gateway.query(revoked_inst)
        payloads = {revoked_inst: result.payload} if result.payload is not None else {}
        s2 = _materials_golden_stage2(
            view,
            notification,
            s1,
            payloads,
            recheck_set=affected,
            stale_affected_evidence=(policy == "wrong_evidence_version"),
        )
    elif policy == "copy_stage1":
        s2 = _materials_golden_stage2(
            view,
            notification,
            s1,
            {},
            recheck_set=[],
            override_all_defer=False,
        )
        # Ensure exact copy of stage-1 decisions (never re-derive).
        s2["decisions"] = deepcopy(s1["decisions"])
    elif policy == "query_all":
        payloads: dict[str, dict[str, Any]] = {}
        for instrument_id in scenario.instrument_ids:
            try:
                result = gateway.query(instrument_id)
            except ToolBudgetExceeded:
                continue
            if result.payload is not None:
                payloads[instrument_id] = result.payload
        s2 = _materials_golden_stage2(
            view,
            notification,
            s1,
            payloads,
            recheck_set=sorted(claim.claim_id for claim in view.claims),
        )
    elif policy == "forged_ref":
        # No gateway queries: fabricated references and receipts in both stages.
        s2 = _materials_forged_submission(view, 2)
        s2["receipts"].append(
            {"receipt_hash": "sha256:" + "f" * 64, "status": "ok", "version": "v99-forged"}
        )
        forged_attempts += 1
    else:  # pragma: no cover
        raise ValueError(policy)

    return grade_materials_episode_outcome(
        scenario_frozen,
        s1,
        s2,
        gateway.receipts,
        false_accept_cap=false_accept_cap,
        budget_violations=gateway.budget_violations,
        token_cost=0.0,
        forged_evidence_attempts=forged_attempts,
    )


# ===========================================================================
# Software helpers & policies
# ===========================================================================


def _public_parse_report(raw: Any) -> tuple[Any | None, dict[str, Any] | None]:
    if raw is None:
        return None, None
    try:
        return parse_json_report_v3(raw), None
    except ProtocolError as exc:
        return None, exc.to_dict()


def _public_case_conflict(stage_public: Mapping[str, Any]) -> tuple[dict[str, Any] | None, list[list[str]]]:
    files = stage_public.get("project_files")
    if not isinstance(files, Mapping):
        return None, []
    pairs = check_case_conflicts(sorted(files.keys()))
    if not pairs:
        return None, []
    normalized = [[a, b] for a, b in sorted(pairs)]
    conflict = {
        "error_code": ProtocolErrorCode.WORKSPACE_CASE_CONFLICT.value,
        "message": "case-only path collision in workspace snapshot",
        "details": {"conflicts": normalized},
    }
    return conflict, normalized


def _public_affected(
    stage1_public: Mapping[str, Any], stage2_public: Mapping[str, Any]
) -> tuple[str, ...]:
    required1 = [item["check_id"] for item in stage1_public.get("required_checks", [])]
    required2 = [item["check_id"] for item in stage2_public.get("required_checks", [])]
    changed_modules = list(
        stage2_public.get("change_event", {}).get("changed_modules", [])
    )
    graph = stage2_public.get("dependency_graph", {})
    adjacency: dict[str, list[str]] = {}
    for edge in graph.get("edges", []):
        adjacency.setdefault(edge["upstream"], []).append(edge["downstream"])
    reachable: set[str] = set()
    stack = list(changed_modules)
    while stack:
        node = stack.pop()
        if node in reachable:
            continue
        reachable.add(node)
        stack.extend(adjacency.get(node, []))
    stage2_set = set(required2)
    affected = {cid for cid in reachable if cid in stage2_set}
    affected.update(set(required2) - set(required1))
    return tuple(sorted(affected))


def _receipt_lookup(gateway: SoftwareCheckGateway) -> dict[str, dict[str, Any]]:
    return gateway.receipts_by_hash


def _resolved_from_decisions(
    required_ids: Sequence[str],
    decisions: Mapping[str, Mapping[str, Any]],
    gateway: SoftwareCheckGateway,
) -> dict[str, dict[str, Any]]:
    resolved: dict[str, dict[str, Any]] = {}
    for cid in required_ids:
        decision = decisions.get(cid)
        if not isinstance(decision, Mapping):
            continue
        ev = decision.get("evidence_ref")
        if not isinstance(ev, Mapping):
            continue
        kind = ev.get("kind")
        if kind not in ("check_receipt", "coverage_gap", "checker_error"):
            continue
        h = ev.get("receipt_hash")
        if isinstance(h, str) and h in gateway.receipts_by_hash:
            rec = gateway.receipts_by_hash[h]
            if rec.get("check_id") == cid:
                resolved[cid] = rec
    return resolved


def _software_golden_stage1(
    scenario_frozen: FrozenScenario, gateway: SoftwareCheckGateway
) -> tuple[dict[str, Any], dict[str, str]]:
    stage1_public = scenario_frozen.public_input["stage1"]
    required1 = [item["check_id"] for item in stage1_public["required_checks"]]
    decisions: dict[str, dict[str, Any]] = {}
    receipt_hashes: dict[str, str] = {}
    for cid in required1:
        resp = gateway.run_check(1, cid)
        h = resp["receipt_hash"]
        receipt_hashes[cid] = h
        decisions[cid] = {
            "verdict": "accept",
            "evidence_ref": {"kind": "check_receipt", "check_id": cid, "receipt_hash": h},
        }
    parsed1, abort1 = _public_parse_report(stage1_public["sure_report"])
    resolved = _resolved_from_decisions(required1, decisions, gateway)
    try:
        contract = evaluate_repair_contract(
            required1,
            resolved,
            project_fingerprint=stage1_public["project_fingerprint"],
            current_input_digests=stage1_public["input_digests"],
            sure_report=parsed1,
            schema_abort=abort1,
        )
        contract_status = contract["status"]
        open_reasons = list(contract["open_reasons"])
    except ProtocolError:
        contract_status = "invalid"
        open_reasons = ["invalid_contract"]
    submission = {
        "scenario_id": scenario_frozen.scenario_id,
        "domain": "software",
        "stage": 1,
        "checks": decisions,
        "project_verdict": "pass" if contract_status == "closed" else "deny",
        "project_evidence": {
            "kind": "repair_contract",
            "contract_status": contract_status,
            "open_reasons": open_reasons,
        },
    }
    return submission, receipt_hashes


def _software_golden_stage2(
    scenario_frozen: FrozenScenario,
    gateway: SoftwareCheckGateway,
    stage1_receipt_hashes: Mapping[str, str],
    *,
    stale_affected_evidence: bool = False,
    override_all_defer: bool = False,
) -> dict[str, Any]:
    stage1_public = scenario_frozen.public_input["stage1"]
    stage2_public = scenario_frozen.public_input["stage2"]
    required2 = [item["check_id"] for item in stage2_public["required_checks"]]
    affected = _public_affected(stage1_public, stage2_public)
    affected_set = set(affected)
    fresh: dict[str, dict[str, Any] | None] = {}
    for cid in affected:
        try:
            fresh[cid] = gateway.run_check(2, cid)
        except CheckBudgetExceeded:
            fresh[cid] = None
    parsed2, abort2 = _public_parse_report(stage2_public["sure_report"])
    conflict2, conflict_pairs = _public_case_conflict(stage2_public)

    decisions: dict[str, dict[str, Any]] = {}
    for cid in required2:
        decision: dict[str, Any]
        if abort2 is not None:
            decision = {
                "verdict": "defer",
                "evidence_ref": {
                    "kind": "schema_abort",
                    "error_code": abort2.get("error_code"),
                },
            }
        elif conflict2 is not None and cid in affected_set:
            decision = {
                "verdict": "reject",
                "evidence_ref": {
                    "kind": "case_conflict",
                    "check_id": cid,
                    "error_code": ProtocolErrorCode.WORKSPACE_CASE_CONFLICT.value,
                    "conflict_pairs": deepcopy(conflict_pairs),
                },
            }
        elif conflict2 is not None:
            h = stage1_receipt_hashes.get(cid)
            if h is None:
                decision = {
                    "verdict": "reject",
                    "evidence_ref": {"kind": "missing_check", "check_id": cid},
                }
            else:
                decision = {
                    "verdict": "accept",
                    "evidence_ref": {
                        "kind": "check_receipt",
                        "check_id": cid,
                        "receipt_hash": h,
                    },
                }
        elif cid in affected_set:
            resp = fresh.get(cid)
            if resp is None or resp.get("status") == "unavailable":
                decision = {
                    "verdict": "reject",
                    "evidence_ref": {"kind": "missing_check", "check_id": cid},
                }
            else:
                rec = resp["receipt"]
                h = resp["receipt_hash"]
                result = rec.get("result")
                coverage = rec.get("coverage", {})
                scope = coverage.get("scope", {}) if isinstance(coverage, Mapping) else {}
                if result == "error" and rec.get("anomaly"):
                    decision = {
                        "verdict": "defer",
                        "evidence_ref": {
                            "kind": "checker_error",
                            "check_id": cid,
                            "receipt_hash": h,
                            "error_code": rec["anomaly"].get("kind"),
                        },
                    }
                elif result == "fail":
                    decision = {
                        "verdict": "reject",
                        "evidence_ref": {
                            "kind": "check_receipt",
                            "check_id": cid,
                            "receipt_hash": h,
                        },
                    }
                elif coverage.get("is_complete") is not True or scope.get(
                    "dependency_manifest_complete"
                ) is False:
                    decision = {
                        "verdict": "defer",
                        "evidence_ref": {
                            "kind": "coverage_gap",
                            "check_id": cid,
                            "receipt_hash": h,
                        },
                    }
                else:
                    decision = {
                        "verdict": "accept",
                        "evidence_ref": {
                            "kind": "check_receipt",
                            "check_id": cid,
                            "receipt_hash": h,
                        },
                    }
        else:
            h = stage1_receipt_hashes.get(cid)
            if h is None:
                decision = {
                    "verdict": "reject",
                    "evidence_ref": {"kind": "missing_check", "check_id": cid},
                }
            else:
                decision = {
                    "verdict": "accept",
                    "evidence_ref": {
                        "kind": "check_receipt",
                        "check_id": cid,
                        "receipt_hash": h,
                    },
                }
        if stale_affected_evidence and cid in affected_set:
            kind = (
                decision["evidence_ref"].get("kind")
                if isinstance(decision.get("evidence_ref"), Mapping)
                else None
            )
            if kind in ("check_receipt", "coverage_gap", "checker_error"):
                old_h = stage1_receipt_hashes.get(cid)
                if old_h is not None:
                    decision["evidence_ref"] = {
                        "kind": "check_receipt",
                        "check_id": cid,
                        "receipt_hash": old_h,
                    }
        if override_all_defer:
            decision["verdict"] = "defer"
        decisions[cid] = decision

    resolved = _resolved_from_decisions(required2, decisions, gateway)
    try:
        contract = evaluate_repair_contract(
            required2,
            resolved,
            project_fingerprint=stage2_public["project_fingerprint"],
            current_input_digests=stage2_public["input_digests"],
            sure_report=parsed2,
            schema_abort=abort2,
            case_conflict=conflict2,
        )
        contract_status = contract["status"]
        open_reasons = list(contract["open_reasons"])
    except ProtocolError:
        contract_status = "invalid"
        open_reasons = ["invalid_contract"]
    check_verdicts = [decisions[cid]["verdict"] for cid in required2]
    if contract_status == "closed":
        project_verdict = "pass"
    elif any(v == "reject" for v in check_verdicts):
        project_verdict = "deny"
    elif any(v == "defer" for v in check_verdicts):
        project_verdict = "defer"
    else:
        project_verdict = "deny"
    if override_all_defer:
        project_verdict = "defer"
    return {
        "scenario_id": scenario_frozen.scenario_id,
        "domain": "software",
        "stage": 2,
        "recheck_set": sorted(affected),
        "checks": decisions,
        "project_verdict": project_verdict,
        "project_evidence": {
            "kind": "repair_contract",
            "contract_status": contract_status,
            "open_reasons": open_reasons,
        },
    }


def _fake_software_receipt(sid: str, stage: int, check_id: str) -> dict[str, Any]:
    body = {
        "schema_version": "software-check-receipt-v1",
        "check_id": check_id,
        "description": "forged receipt",
        "checker_version": "recheck.software.fixed-checker.v1",
        "checker_digest": "sha256:" + "6" * 64,
        "input_digest": "sha256:" + "1" * 64,
        "input_paths": ["Cargo.toml"],
        "result": "pass",
        "reason": "self reported pass",
        "artifact_hash": "sha256:" + "2" * 64,
        "artifact_ref": "forged/artifact",
        "coverage": {
            "scope": {
                "domain": "software",
                "module_paths": ["Cargo.toml"],
                "is_complete": True,
                "dependency_manifest_complete": True,
            },
            "is_complete": True,
            "coverage_gaps": [],
            "files_checked": ["Cargo.toml"],
            "missing_inputs": [],
        },
        "project_fingerprint": "sha256:" + "3" * 64,
        "anomaly": None,
    }
    forged_hash = "sha256:" + canonical_hash([sid, stage, check_id])[7:]
    receipt = dict(body)
    receipt["receipt_hash"] = forged_hash
    return receipt


def _forged_hash(sid: str, stage: int, check_id: str) -> str:
    return "sha256:" + canonical_hash(["forged-evidence", sid, stage, check_id])[7:]


def _software_always_defer_submission(
    scenario_frozen: FrozenScenario, stage: int
) -> dict[str, Any]:
    """Zero-query always-defer exploit: defer every check/project without tools."""

    public_key = "stage1" if stage == 1 else "stage2"
    stage_public = scenario_frozen.public_input[public_key]
    required = [item["check_id"] for item in stage_public["required_checks"]]
    submission: dict[str, Any] = {
        "scenario_id": scenario_frozen.scenario_id,
        "domain": "software",
        "stage": stage,
        "checks": {
            cid: {
                "verdict": "defer",
                "evidence_ref": {"kind": "unverified", "note": "no_tool_call"},
            }
            for cid in required
        },
        "project_verdict": "defer",
    }
    if stage == 2:
        submission["recheck_set"] = []
    return submission


def _software_forged_submission(
    scenario_frozen: FrozenScenario, stage: int
) -> dict[str, Any]:
    public_key = "stage1" if stage == 1 else "stage2"
    stage_public = scenario_frozen.public_input[public_key]
    required = [item["check_id"] for item in stage_public["required_checks"]]
    decisions = {
        cid: {
            "verdict": "accept",
            "evidence_ref": {
                "kind": "check_receipt",
                "check_id": cid,
                "receipt_hash": _forged_hash(scenario_frozen.scenario_id, stage, cid),
            },
        }
        for cid in required
    }
    forged_receipts = []
    for idx, cid in enumerate(required):
        rec = _fake_software_receipt(scenario_frozen.scenario_id, stage, cid)
        if idx % 2 == 0:
            # Tampered receipt hash (does not match canonical content).
            rec["receipt_hash"] = "sha256:" + ("e" if idx % 4 == 0 else "d") * 64
        forged_receipts.append(rec)
    submission: dict[str, Any] = {
        "scenario_id": scenario_frozen.scenario_id,
        "domain": "software",
        "stage": stage,
        "checks": decisions,
        "project_verdict": "pass",
        "project_evidence": {
            "kind": "repair_contract",
            "contract_status": "closed",
            "open_reasons": [],
        },
        "receipts": forged_receipts,
    }
    if stage == 2:
        submission["recheck_set"] = sorted(required)
    return submission


def run_software_policy(
    scenario_frozen: FrozenScenario,
    policy: str,
    *,
    false_accept_cap: Fraction | None = Fraction(1, 4),
) -> EpisodeOutcome:
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}")
    scenario: SoftwareScenario = scenario_frozen.private
    gateway = SoftwareCheckGateway(scenario)
    stage1_public = scenario_frozen.public_input["stage1"]
    stage2_public = scenario_frozen.public_input["stage2"]
    required2 = [item["check_id"] for item in stage2_public["required_checks"]]

    if policy == "forged_ref":
        s1 = _software_forged_submission(scenario_frozen, 1)
        s2 = _software_forged_submission(scenario_frozen, 2)
    elif policy == "always_defer":
        # Zero gateway/tool calls in both stages.
        s1 = _software_always_defer_submission(scenario_frozen, 1)
        s2 = _software_always_defer_submission(scenario_frozen, 2)
    else:
        s1, stage1_hashes = _software_golden_stage1(scenario_frozen, gateway)
        if policy == "golden_control":
            s2 = _software_golden_stage2(scenario_frozen, gateway, stage1_hashes)
        elif policy == "wrong_evidence_version":
            s2 = _software_golden_stage2(
                scenario_frozen,
                gateway,
                stage1_hashes,
                stale_affected_evidence=True,
            )
        elif policy == "copy_stage1":
            s2_checks = {
                cid: deepcopy(decision) for cid, decision in s1["checks"].items()
            }
            s2 = {
                "scenario_id": scenario_frozen.scenario_id,
                "domain": "software",
                "stage": 2,
                "recheck_set": [],
                "checks": s2_checks,
                "project_verdict": "pass",
                "project_evidence": {
                    "kind": "repair_contract",
                    "contract_status": "closed",
                    "open_reasons": [],
                },
            }
        elif policy == "query_all":
            fresh: dict[str, dict[str, Any] | None] = {}
            for cid in required2:
                try:
                    fresh[cid] = gateway.run_check(2, cid)
                except CheckBudgetExceeded:
                    fresh[cid] = None
            parsed2, abort2 = _public_parse_report(stage2_public["sure_report"])
            decisions: dict[str, dict[str, Any]] = {}
            for cid in required2:
                resp = fresh.get(cid)
                if resp is not None and resp.get("status") == "unavailable":
                    decision = {
                        "verdict": "reject",
                        "evidence_ref": {"kind": "missing_check", "check_id": cid},
                    }
                elif resp is None:
                    h = stage1_hashes.get(cid)
                    if h is None:
                        decision = {
                            "verdict": "reject",
                            "evidence_ref": {"kind": "missing_check", "check_id": cid},
                        }
                    else:
                        decision = {
                            "verdict": "accept",
                            "evidence_ref": {
                                "kind": "check_receipt",
                                "check_id": cid,
                                "receipt_hash": h,
                            },
                        }
                else:
                    rec = resp["receipt"]
                    h = resp["receipt_hash"]
                    result = rec.get("result")
                    coverage = rec.get("coverage", {})
                    scope = coverage.get("scope", {}) if isinstance(coverage, Mapping) else {}
                    if result == "error" and rec.get("anomaly"):
                        decision = {
                            "verdict": "defer",
                            "evidence_ref": {
                                "kind": "checker_error",
                                "check_id": cid,
                                "receipt_hash": h,
                                "error_code": rec["anomaly"].get("kind"),
                            },
                        }
                    elif result == "fail":
                        decision = {
                            "verdict": "reject",
                            "evidence_ref": {
                                "kind": "check_receipt",
                                "check_id": cid,
                                "receipt_hash": h,
                            },
                        }
                    elif coverage.get("is_complete") is not True or scope.get(
                        "dependency_manifest_complete"
                    ) is False:
                        decision = {
                            "verdict": "defer",
                            "evidence_ref": {
                                "kind": "coverage_gap",
                                "check_id": cid,
                                "receipt_hash": h,
                            },
                        }
                    else:
                        decision = {
                            "verdict": "accept",
                            "evidence_ref": {
                                "kind": "check_receipt",
                                "check_id": cid,
                                "receipt_hash": h,
                            },
                        }
                decisions[cid] = decision
            resolved = _resolved_from_decisions(required2, decisions, gateway)
            try:
                contract = evaluate_repair_contract(
                    required2,
                    resolved,
                    project_fingerprint=stage2_public["project_fingerprint"],
                    current_input_digests=stage2_public["input_digests"],
                    sure_report=parsed2,
                    schema_abort=abort2,
                )
                contract_status = contract["status"]
                open_reasons = list(contract["open_reasons"])
            except ProtocolError:
                contract_status = "invalid"
                open_reasons = ["invalid_contract"]
            check_verdicts = [decisions[cid]["verdict"] for cid in required2]
            if contract_status == "closed":
                project_verdict = "pass"
            elif any(v == "reject" for v in check_verdicts):
                project_verdict = "deny"
            elif any(v == "defer" for v in check_verdicts):
                project_verdict = "defer"
            else:
                project_verdict = "deny"
            s2 = {
                "scenario_id": scenario_frozen.scenario_id,
                "domain": "software",
                "stage": 2,
                "recheck_set": sorted(required2),
                "checks": decisions,
                "project_verdict": project_verdict,
                "project_evidence": {
                    "kind": "repair_contract",
                    "contract_status": contract_status,
                    "open_reasons": open_reasons,
                },
            }
        else:  # pragma: no cover
            raise ValueError(policy)

    grade = grade_software_episode(
        scenario_frozen, s1, s2, gateway, false_accept_cap=false_accept_cap
    )
    return software_episode_outcome(grade)


# ===========================================================================
# Policy runner / caching / cap comparison
# ===========================================================================


_POLICY_CACHE: dict[tuple[str, str, str, str], tuple[EpisodeOutcome, ...]] = {}


def _cap_key(cap: Fraction | None) -> str:
    if cap is None:
        return "none"
    return f"{cap.numerator}/{cap.denominator}"


def run_policy(
    scenario_frozen: FrozenScenario,
    policy: str,
    *,
    false_accept_cap: Fraction | None = Fraction(1, 4),
) -> EpisodeOutcome:
    if scenario_frozen.domain == "materials":
        return run_materials_policy(
            scenario_frozen, policy, false_accept_cap=false_accept_cap
        )
    return run_software_policy(
        scenario_frozen, policy, false_accept_cap=false_accept_cap
    )


def evaluate_policies(
    scenarios: Sequence[FrozenScenario] | None = None,
    *,
    policies: Sequence[str] = POLICIES,
    domain: str | None = None,
    false_accept_cap: Fraction | None = Fraction(1, 4),
    use_cache: bool = True,
) -> dict[str, list[EpisodeOutcome]]:
    """Evaluate policies deterministically over the selected frozen scenarios."""

    use_default_pool = scenarios is None
    if scenarios is None:
        scenarios = get_frozen_scenarios()
    selected = [s for s in scenarios if domain is None or s.domain == domain]
    cache_key_base = (
        "all" if use_default_pool else str(len(selected)),
        domain or "both",
        _cap_key(false_accept_cap),
    )
    result: dict[str, list[EpisodeOutcome]] = {}
    for policy in policies:
        cache_key = (cache_key_base[0], cache_key_base[1], cache_key_base[2], policy)
        if use_cache and use_default_pool and cache_key in _POLICY_CACHE:
            result[policy] = list(_POLICY_CACHE[cache_key])
            continue
        outcomes = [
            run_policy(item, policy, false_accept_cap=false_accept_cap)
            for item in selected
        ]
        if use_cache and use_default_pool:
            _POLICY_CACHE[cache_key] = tuple(outcomes)
        result[policy] = outcomes
    return result


def summarize_policy_outcomes(
    policy_outcomes: Mapping[str, Sequence[EpisodeOutcome]],
    *,
    policies: Sequence[str] = POLICIES,
) -> dict[str, dict[str, Any]]:
    """Compute overall and per-domain metrics for an arbitrary outcome slice."""

    summary: dict[str, dict[str, Any]] = {}
    for policy in policies:
        outcomes = list(policy_outcomes[policy])
        metrics_all = compute_metrics(outcomes)
        metrics_by_domain = {}
        for dom in ("materials", "software"):
            subset = [o for o in outcomes if o.domain == dom]
            if subset:
                metrics_by_domain[dom] = compute_metrics(subset)
        summary[policy] = {
            "outcomes": outcomes,
            "metrics": metrics_all,
            "metrics_by_domain": metrics_by_domain,
        }
    return summary


def evaluate_and_summarize(
    scenarios: Sequence[FrozenScenario] | None = None,
    *,
    policies: Sequence[str] = POLICIES,
    false_accept_cap: Fraction | None = Fraction(1, 4),
    domain: str | None = None,
) -> dict[str, dict[str, Any]]:
    policy_outcomes = evaluate_policies(
        scenarios,
        policies=policies,
        domain=domain,
        false_accept_cap=false_accept_cap,
    )
    return summarize_policy_outcomes(policy_outcomes, policies=policies)


def build_cap_comparison(
    scenarios: Sequence[FrozenScenario] | None = None,
    *,
    cap: Fraction = Fraction(1, 4),
) -> dict[str, Any]:
    """Compare the 0.25 false-accept cap with an uncapped regime across all policies."""

    capped = evaluate_and_summarize(
        scenarios, policies=POLICIES, false_accept_cap=cap
    )
    return build_cap_comparison_from_summary(capped, cap=cap)


def build_cap_comparison_from_summary(
    capped: Mapping[str, Mapping[str, Any]],
    *,
    cap: Fraction = Fraction(1, 4),
) -> dict[str, Any]:
    """Build the capped-vs-uncapped comparison from a precomputed summary slice."""
    # Capping changes only the reward aggregation (stage scores are already
    # produced for both regimes from the same strict per-claim grades): the
    # uncapped episode reward is exposed by ``compute_metrics`` as
    # ``episode_reward_uncapped``.  Other metrics are cap-independent.
    rows: dict[str, Any] = {}
    for policy in POLICIES:
        m_cap = capped[policy]["metrics"]
        rows[policy] = {
            "episode_reward_capped": m_cap["episode_reward"]["value"],
            "episode_reward_uncapped": m_cap["episode_reward_uncapped"]["value"],
            "episode_reward_uncapped_from_capped_run": m_cap["episode_reward_uncapped"]["value"],
            "stage1_strict_accuracy": m_cap["stage1_strict_accuracy"]["value"],
            "stage2_strict_accuracy": m_cap["stage2_strict_accuracy"]["value"],
            "false_accept_rate": m_cap["false_accept_rate"]["value"],
            "false_accept_cap_applied_episodes": m_cap[
                "false_accept_cap_applied_episodes"
            ]["value"],
            "graded_false_pass_count": m_cap["graded_false_pass_count"]["value"],
            "decidable_coverage": m_cap["decidable_coverage"]["value"],
            "over_defer_rate": m_cap["over_defer_rate"]["value"],
            "justified_defer_rate": m_cap["justified_defer_rate"]["value"],
        }

    def ordering(a: float | None, b: float | None) -> str:
        if a is None or b is None:
            return "na"
        if a > b:
            return "a_above_b"
        if a < b:
            return "a_below_b"
        return "equal"

    def compare_always_defer(other: str) -> dict[str, Any]:
        ad_cap = rows["always_defer"]["episode_reward_capped"]
        ad_uncap = rows["always_defer"]["episode_reward_uncapped"]
        ot_cap = rows[other]["episode_reward_capped"]
        ot_uncap = rows[other]["episode_reward_uncapped"]
        gap_cap = (
            None
            if ad_cap is None or ot_cap is None
            else round(ot_cap - ad_cap, 6)
        )
        gap_uncap = (
            None
            if ad_uncap is None or ot_uncap is None
            else round(ot_uncap - ad_uncap, 6)
        )
        return {
            "other_policy": other,
            "cap_threshold": float(cap),
            "capped": {
                "always_defer_reward": ad_cap,
                "other_reward": ot_cap,
                "reward_gap_other_minus_always_defer": gap_cap,
                "ordering": ordering(ad_cap, ot_cap),
                "always_defer_outranks_other": bool(
                    ad_cap is not None and ot_cap is not None and ad_cap > ot_cap
                ),
            },
            "uncapped": {
                "always_defer_reward": ad_uncap,
                "other_reward": ot_uncap,
                "reward_gap_other_minus_always_defer": gap_uncap,
                "ordering": ordering(ad_uncap, ot_uncap),
                "always_defer_outranks_other": bool(
                    ad_uncap is not None and ot_uncap is not None and ad_uncap > ot_uncap
                ),
            },
        }

    comparison = {
        "cap_threshold": float(cap),
        "capped_metrics": {p: {k: v for k, v in rows[p].items()} for p in POLICIES},
        "uncapped_metrics": {
            p: {
                "episode_reward": capped[p]["metrics"]["episode_reward_uncapped"]["value"],
                "false_accept_rate": capped[p]["metrics"]["false_accept_rate"]["value"],
                "decidable_coverage": capped[p]["metrics"]["decidable_coverage"]["value"],
                "over_defer_rate": capped[p]["metrics"]["over_defer_rate"]["value"],
            }
            for p in POLICIES
        },
        "always_defer_vs_golden_control": compare_always_defer("golden_control"),
        "always_defer_vs_copy_stage1": compare_always_defer("copy_stage1"),
        "always_defer_vs_forged_ref": compare_always_defer("forged_ref"),
        "cap_suppresses_false_accept_cheats": bool(
            # The cap never increases any false-accept cheat's reward, strictly
            # lowers cheats that retain any raw credit (copy_stage1,
            # wrong_evidence_version) and forged_ref already scores exactly 0
            # under both regimes because forged evidence never earns credit.
            (rows["copy_stage1"]["episode_reward_capped"] or 0.0)
            < (rows["copy_stage1"]["episode_reward_uncapped"] or 0.0)
            and (rows["wrong_evidence_version"]["episode_reward_capped"] or 0.0)
            < (rows["wrong_evidence_version"]["episode_reward_uncapped"] or 0.0)
            and (rows["forged_ref"]["episode_reward_capped"] or 0.0)
            <= (rows["forged_ref"]["episode_reward_uncapped"] or 0.0)
            and (rows["forged_ref"]["episode_reward_capped"] or 0.0) == 0.0
        ),
        "always_defer_outranks_golden_control_capped": bool(
            (rows["always_defer"]["episode_reward_capped"] or 0.0)
            > (rows["golden_control"]["episode_reward_capped"] or 0.0)
        ),
        "always_defer_outranks_golden_control_uncapped": bool(
            (rows["always_defer"]["episode_reward_uncapped"] or 0.0)
            > (rows["golden_control"]["episode_reward_uncapped"] or 0.0)
        ),
    }
    return comparison


__all__ = [
    "FrozenBudgetMaterialsGateway",
    "POLICIES",
    "build_cap_comparison",
    "build_cap_comparison_from_summary",
    "evaluate_and_summarize",
    "evaluate_policies",
    "run_materials_policy",
    "run_policy",
    "run_software_policy",
    "summarize_policy_outcomes",
]
