"""Repair contract, fine-grained receipt reuse, and project re-aggregation."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from recheck.domains.software.checkers import (
    CHECKER_DIGEST,
    FixedCheckRunner,
    _coverage_is_inconsistent,
    compute_input_digest,
    validate_check_id,
    validate_receipt,
)
from recheck.protocol.canonical import canonical_hash, canonical_json_str
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode

CONTRACT_SCHEMA_VERSION = "software-repair-contract-v1"


def _receipt_summary(receipt: Mapping[str, Any]) -> dict[str, Any]:
    coverage = receipt.get("coverage") if isinstance(receipt.get("coverage"), dict) else {}
    scope = coverage.get("scope") if isinstance(coverage.get("scope"), dict) else {}
    return {
        "receipt_hash": receipt.get("receipt_hash"),
        "check_id": receipt.get("check_id"),
        "result": receipt.get("result"),
        "checker_digest": receipt.get("checker_digest"),
        "input_digest": receipt.get("input_digest"),
        "artifact_hash": receipt.get("artifact_hash"),
        "coverage_is_complete": coverage.get("is_complete"),
        "coverage_gaps": list(coverage.get("coverage_gaps", []) or []),
        "dependency_manifest_complete": scope.get("dependency_manifest_complete"),
        "project_fingerprint": receipt.get("project_fingerprint"),
    }


def evaluate_repair_contract(
    required_check_ids: Sequence[str],
    receipts_by_check: Mapping[str, Mapping[str, Any] | None],
    *,
    project_fingerprint: str,
    current_input_digests: Mapping[str, str] | None = None,
    current_checker_digest: str = CHECKER_DIGEST,
    sure_report: Any | None = None,
    sure_execution: Any | None = None,
    schema_abort: Mapping[str, Any] | None = None,
    case_conflict: Mapping[str, Any] | None = None,
    extra_findings: Sequence[Mapping[str, Any]] = (),
    extra_tool_anomalies: Sequence[Mapping[str, Any]] = (),
    reuse_plan: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Evaluate whether the repair contract is closed.

    The contract is closed **only** when every required check has a valid
    passing receipt with complete coverage and matching digests, there are no
    unclosed blocking findings, no critical SURE coverage gaps, no schema abort,
    no case conflict and no tool execution anomaly.
    """
    missing_checks: list[str] = []
    failed_checks: list[str] = []
    error_checks: list[str] = []
    not_run_checks: list[str] = []
    stale_checks: list[dict[str, Any]] = []
    coverage_gaps: list[dict[str, Any]] = []
    tool_anomalies: list[dict[str, Any]] = []
    linked_receipts: dict[str, dict[str, Any]] = {}
    open_reasons: list[str] = []

    normalized_required: list[str] = []
    seen_required: set[str] = set()
    for raw_check_id in required_check_ids:
        check_id = validate_check_id(raw_check_id)
        if check_id in seen_required:
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                f"Duplicate required check_id: {check_id!r}",
                details={"check_id": check_id},
            )
        seen_required.add(check_id)
        normalized_required.append(check_id)
    if not normalized_required:
        open_reasons.append("no_required_checks")

    for anomaly in extra_tool_anomalies:
        entry = dict(anomaly)
        entry.setdefault("queue", "checker_anomalies")
        tool_anomalies.append(entry)

    for check_id in normalized_required:
        receipt = receipts_by_check.get(check_id)
        if receipt is None:
            missing_checks.append(check_id)
            open_reasons.append(f"missing_check_receipt:{check_id}")
            continue
        try:
            validate_receipt(receipt)
        except ProtocolError as exc:
            # Inconsistent coverage is also flagged as an open coverage gap and
            # blocked below instead of aborting evaluation; all other receipt
            # protocol violations (including tampered receipt_hash) propagate.
            if not (
                exc.code == ProtocolErrorCode.INVALID_VALUE
                and _coverage_is_inconsistent(receipt.get("coverage"))
            ):
                raise
        if receipt.get("check_id") != check_id:
            raise ProtocolError(
                ProtocolErrorCode.SOFTWARE_CHECK_ERROR,
                f"Receipt for {receipt.get('check_id')!r} linked under required check {check_id!r}",
            )
        linked_receipts[check_id] = _receipt_summary(receipt)
        result = receipt.get("result")
        if result == "fail":
            failed_checks.append(check_id)
            open_reasons.append(f"check_failed:{check_id}")
        elif result == "error":
            error_checks.append(check_id)
            open_reasons.append(f"check_error:{check_id}")
        elif result == "not_run":
            not_run_checks.append(check_id)
            open_reasons.append(f"check_not_run:{check_id}")
        elif result != "pass":
            error_checks.append(check_id)
            open_reasons.append(f"check_invalid_result:{check_id}:{result}")

        if receipt.get("checker_digest") != current_checker_digest:
            stale_checks.append(
                {
                    "check_id": check_id,
                    "reason": "checker_digest_mismatch",
                    "expected": current_checker_digest,
                    "actual": receipt.get("checker_digest"),
                }
            )
            open_reasons.append(f"checker_digest_mismatch:{check_id}")

        fingerprint_mismatch = receipt.get("project_fingerprint") != project_fingerprint
        current_digest_present = (
            current_input_digests is not None and check_id in current_input_digests
        )
        if fingerprint_mismatch and not current_digest_present:
            stale_checks.append(
                {
                    "check_id": check_id,
                    "reason": "project_fingerprint_mismatch_without_current_input_digest",
                    "expected": project_fingerprint,
                    "actual": receipt.get("project_fingerprint"),
                    "receipt_input_digest": receipt.get("input_digest"),
                    "current_input_digest": None,
                }
            )
            open_reasons.append(f"project_fingerprint_mismatch:{check_id}")
        elif current_digest_present:
            if receipt.get("input_digest") != current_input_digests[check_id]:
                stale_checks.append(
                    {
                        "check_id": check_id,
                        "reason": "input_digest_mismatch",
                        "expected": current_input_digests[check_id],
                        "actual": receipt.get("input_digest"),
                    }
                )
                open_reasons.append(f"stale_input_digest:{check_id}")

        coverage = receipt.get("coverage")
        coverage_ok = isinstance(coverage, dict) and coverage.get("is_complete") is True
        gaps: list[Any] = []
        missing_inputs: list[Any] = []
        dependency_manifest_complete: Any = None
        if isinstance(coverage, dict):
            raw_gaps = coverage.get("coverage_gaps", []) or []
            gaps = list(raw_gaps) if isinstance(raw_gaps, list) else [raw_gaps]
            raw_missing = coverage.get("missing_inputs", []) or []
            missing_inputs = list(raw_missing) if isinstance(raw_missing, list) else [raw_missing]
            scope = coverage.get("scope") if isinstance(coverage.get("scope"), dict) else {}
            dependency_manifest_complete = scope.get("dependency_manifest_complete")
            if gaps or missing_inputs:
                coverage_ok = False
            if fingerprint_mismatch:
                if dependency_manifest_complete is not True:
                    coverage_ok = False
            elif dependency_manifest_complete is False:
                coverage_ok = False
        if not coverage_ok:
            coverage_gaps.append(
                {
                    "kind": "incomplete_check_coverage",
                    "check_id": check_id,
                    "coverage_gaps": gaps,
                    "missing_inputs": missing_inputs,
                    "dependency_manifest_complete": dependency_manifest_complete,
                }
            )
            open_reasons.append(f"incomplete_check_coverage:{check_id}")

        anomaly = receipt.get("anomaly")
        if isinstance(anomaly, dict):
            entry = dict(anomaly)
            entry.setdefault("queue", "checker_anomalies")
            tool_anomalies.append(entry)

    # SURE execution status vs domain verdict.
    if schema_abort is not None:
        open_reasons.append("schema_abort")
    if sure_execution is not None:
        execution_status = (
            sure_execution.get("execution_status")
            if isinstance(sure_execution, Mapping)
            else getattr(sure_execution, "execution_status", None)
        )
        if execution_status == "tool_error":
            anomaly_entry = (
                sure_execution.get("anomaly_entry")
                if isinstance(sure_execution, Mapping)
                else getattr(sure_execution, "anomaly_entry", None)
            )
            if isinstance(anomaly_entry, dict):
                entry = dict(anomaly_entry)
                entry.setdefault("queue", "checker_anomalies")
                entry.setdefault("source", "sure_cli")
                tool_anomalies.append(entry)
            else:
                tool_anomalies.append(
                    {
                        "kind": "sure_tool_error",
                        "queue": "checker_anomalies",
                        "source": "sure_cli",
                    }
                )
            open_reasons.append("sure_tool_execution_error")
        if sure_report is None and execution_status != "ok":
            open_reasons.append("missing_sure_report")

    open_blocking_findings: list[dict[str, Any]] = []
    critical_not_checked: list[dict[str, Any]] = []
    if sure_report is not None:
        for finding in sure_report.blocking_findings:
            open_blocking_findings.append(finding.to_dict())
            open_reasons.append(f"open_blocking_finding:{finding.id}")
        for nc in sure_report.critical_not_checked:
            critical_not_checked.append(nc.to_dict())
            coverage_gaps.append(
                {
                    "kind": "sure_critical_not_checked",
                    "id": nc.id,
                    "title": nc.title,
                    "reason": nc.reason,
                }
            )
            open_reasons.append(f"sure_critical_not_checked:{nc.id}")

        sure_totals = (
            sure_report.get("totals")
            if isinstance(sure_report, Mapping)
            else getattr(sure_report, "totals", None)
        )
        could_not_run = (
            sure_totals.get("could_not_run")
            if isinstance(sure_totals, Mapping)
            else getattr(sure_totals, "could_not_run", 0)
        )
        open_findings_count = (
            sure_totals.get("open_findings")
            if isinstance(sure_totals, Mapping)
            else getattr(sure_totals, "open_findings", 0)
        )
        if isinstance(could_not_run, int) and could_not_run > 0:
            coverage_gaps.append(
                {
                    "kind": "sure_checks_could_not_run",
                    "could_not_run": could_not_run,
                }
            )
            open_reasons.append("sure_checks_could_not_run")

        sure_aggregate = (
            sure_report.get("aggregate")
            if isinstance(sure_report, Mapping)
            else getattr(sure_report, "aggregate", None)
        )
        sure_severity = (
            sure_aggregate.get("severity")
            if isinstance(sure_aggregate, Mapping)
            else getattr(sure_aggregate, "severity", "")
        )
        if str(sure_severity or "").strip().lower() in (
            "blocks_hand_off",
            "must_fix",
            "must fix",
        ):
            open_reasons.append("sure_aggregate_blocks_hand_off")

        sure_findings = (
            sure_report.get("findings")
            if isinstance(sure_report, Mapping)
            else getattr(sure_report, "findings", ())
        )
        try:
            findings_len = len(sure_findings) if sure_findings is not None else 0
        except TypeError:
            findings_len = 0
        if (
            isinstance(open_findings_count, int)
            and open_findings_count > 0
            and findings_len == 0
        ):
            open_reasons.append("sure_unexpanded_open_findings")
    for finding in extra_findings:
        if not isinstance(finding, Mapping):
            continue
        severity = str(finding.get("severity", "")).strip().lower()
        status = str(finding.get("status", "open")).strip().lower()
        if severity in ("must_fix", "must fix", "blocks_hand_off") and status not in (
            "resolved",
            "fixed",
            "closed",
            "dismissed",
        ):
            open_blocking_findings.append(dict(finding))
            open_reasons.append(f"open_blocking_finding:{finding.get('id', 'unknown')}")

    if case_conflict is not None:
        open_reasons.append("workspace_case_conflict")
    if tool_anomalies:
        open_reasons.append("checker_anomaly_queue_nonempty")

    status = "closed" if not open_reasons else "open"
    contract: dict[str, Any] = {
        "schema_version": CONTRACT_SCHEMA_VERSION,
        "project_fingerprint": project_fingerprint,
        "required_checks": normalized_required,
        "linked_receipts": linked_receipts,
        "missing_checks": missing_checks,
        "failed_checks": failed_checks,
        "error_checks": error_checks,
        "not_run_checks": not_run_checks,
        "stale_checks": stale_checks,
        "coverage_gaps": coverage_gaps,
        "open_blocking_findings": open_blocking_findings,
        "sure_critical_not_checked": critical_not_checked,
        "tool_anomalies": tool_anomalies,
        "schema_abort": deepcopy(dict(schema_abort)) if schema_abort is not None else None,
        "case_conflict": deepcopy(dict(case_conflict)) if case_conflict is not None else None,
        "reuse_plan": [deepcopy(dict(item)) for item in reuse_plan],
        "open_reasons": open_reasons,
        "status": status,
        "is_open": status == "open",
        "hand_off_allowed": status == "closed",
    }
    contract["contract_hash"] = canonical_hash(
        {
            "schema_version": CONTRACT_SCHEMA_VERSION,
            "project_fingerprint": project_fingerprint,
            "required_checks": normalized_required,
            "linked_receipts": linked_receipts,
            "open_reasons": open_reasons,
            "status": status,
        }
    )
    return contract


def plan_fine_grained_reuse(
    required_specs: Sequence[Mapping[str, Any]],
    previous_receipts: Mapping[str, Mapping[str, Any] | None],
    *,
    project_dir: Path | str,
    current_project_fingerprint: str,
    affected_checks: Sequence[str] = (),
    unreliable_dependency_manifest_checks: Sequence[str] = (),
    runner: FixedCheckRunner | None = None,
    current_input_digests: Mapping[str, str] | None = None,
    current_checker_digest: str = CHECKER_DIGEST,
) -> dict[str, Any]:
    """Decide which receipts may be reused and rerun the rest.

    After a project fingerprint change, a fine-grained receipt is reusable
    **only** when its coverage is provably complete (``is_complete == true``),
    its ``input_digest`` and ``checker_digest`` still match exactly, it is not
    in the dependency-affected set and it has a reliable dependency manifest.
    Everything else is rerun; checks with an unreliable/missing dependency
    manifest are rerun and their fresh receipt reports a coverage gap.
    """
    affected = set(affected_checks)
    unreliable = set(unreliable_dependency_manifest_checks)
    plan: list[dict[str, Any]] = []
    effective: dict[str, dict[str, Any]] = {}
    fresh_receipts: dict[str, dict[str, Any]] = {}
    computed_digests: dict[str, str] = {}

    for spec in required_specs:
        check_id = str(spec["check_id"])
        input_paths = list(spec.get("input_paths", []) or [])
        if current_input_digests is not None and check_id in current_input_digests:
            digest = current_input_digests[check_id]
        else:
            digest, _missing, _existing = compute_input_digest(project_dir, input_paths)
        computed_digests[check_id] = digest
        prev = previous_receipts.get(check_id)
        reuse_reasons: list[str] = []
        rerun_reasons: list[str] = []

        if prev is None:
            rerun_reasons.append("no_previous_receipt")
        else:
            validate_receipt(prev)
            coverage = prev.get("coverage") if isinstance(prev.get("coverage"), dict) else {}
            scope = coverage.get("scope") if isinstance(coverage.get("scope"), dict) else {}
            if prev.get("result") in ("error", "not_run"):
                rerun_reasons.append("previous_result_not_usable")
            if coverage.get("is_complete") is not True:
                rerun_reasons.append("coverage_incomplete")
            if scope.get("dependency_manifest_complete") is not True:
                rerun_reasons.append("dependency_manifest_unreliable")
            if prev.get("checker_digest") != current_checker_digest:
                rerun_reasons.append("checker_digest_mismatch")
            if prev.get("input_digest") != digest:
                rerun_reasons.append("input_digest_mismatch")
            if check_id in affected:
                rerun_reasons.append("dependency_affected")
            if check_id in unreliable:
                rerun_reasons.append("missing_reliable_dependency_manifest")

        if prev is not None and not rerun_reasons:
            reuse_reasons.append("coverage_complete")
            reuse_reasons.append("input_digest_match")
            reuse_reasons.append("checker_digest_match")
            reuse_reasons.append("not_dependency_affected")
            decision = {
                "check_id": check_id,
                "action": "reuse",
                "reasons": reuse_reasons,
                "receipt_hash": prev.get("receipt_hash"),
                "receipt_project_fingerprint": prev.get("project_fingerprint"),
                "current_project_fingerprint": current_project_fingerprint,
                "reused_across_fingerprint_change": prev.get("project_fingerprint")
                != current_project_fingerprint,
            }
            plan.append(decision)
            effective[check_id] = dict(prev)
            continue

        if not rerun_reasons:
            rerun_reasons.append("rerun_required")
        decision = {
            "check_id": check_id,
            "action": "rerun",
            "reasons": rerun_reasons,
            "previous_receipt_hash": prev.get("receipt_hash") if prev is not None else None,
            "current_project_fingerprint": current_project_fingerprint,
        }
        if runner is None:
            plan.append(decision)
            continue
        run_spec = dict(spec)
        if check_id in unreliable:
            coverage_spec = dict(run_spec.get("coverage") if isinstance(run_spec.get("coverage"), dict) else {})
            coverage_spec["dependency_manifest_complete"] = False
            gaps = list(coverage_spec.get("coverage_gaps", []) or [])
            if "missing_reliable_dependency_manifest" not in gaps:
                gaps.append("missing_reliable_dependency_manifest")
            coverage_spec["coverage_gaps"] = gaps
            run_spec["coverage"] = coverage_spec
        receipt = runner.run(
            run_spec,
            project_fingerprint=current_project_fingerprint,
            input_digest=digest,
        )
        fresh_receipts[check_id] = receipt
        effective[check_id] = receipt
        decision["new_receipt_hash"] = receipt.get("receipt_hash")
        decision["new_result"] = receipt.get("result")
        decision["new_coverage_is_complete"] = receipt.get("coverage", {}).get("is_complete")
        plan.append(decision)

    return {
        "project_fingerprint": current_project_fingerprint,
        "affected_checks": sorted(affected),
        "reused_checks": [d["check_id"] for d in plan if d["action"] == "reuse"],
        "rerun_checks": [d["check_id"] for d in plan if d["action"] == "rerun"],
        "missing_previous_receipts": [
            d["check_id"] for d in plan if d["action"] == "rerun" and "no_previous_receipt" in d["reasons"]
        ],
        "plan": plan,
        "effective_receipts": effective,
        "fresh_receipts": fresh_receipts,
        "current_input_digests": computed_digests,
        "coverage_gaps": [
            {
                "check_id": d["check_id"],
                "kind": "check_rerun_coverage",
                "reasons": d["reasons"],
            }
            for d in plan
            if d["action"] == "rerun" and (
                "coverage_incomplete" in d["reasons"]
                or "missing_reliable_dependency_manifest" in d["reasons"]
                or "dependency_manifest_unreliable" in d["reasons"]
            )
        ],
    }


def reaggregate_project_verdict(
    required_specs: Sequence[Mapping[str, Any]],
    reuse_result: Mapping[str, Any],
    *,
    sure_report: Any | None = None,
    sure_execution: Any | None = None,
    schema_abort: Mapping[str, Any] | None = None,
    case_conflict: Mapping[str, Any] | None = None,
    extra_findings: Sequence[Mapping[str, Any]] = (),
    extra_tool_anomalies: Sequence[Mapping[str, Any]] = (),
    previous_receipts: Mapping[str, Mapping[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Re-aggregate the project verdict from effective (reused/rerun) receipts."""
    project_fingerprint = str(reuse_result["project_fingerprint"])
    effective = reuse_result.get("effective_receipts", {})
    required_ids = [str(spec["check_id"]) for spec in required_specs]
    # Detect stale receipts when a caller passed previous receipts directly
    # rather than running the reuse engine.
    if previous_receipts is not None and not reuse_result.get("current_input_digests"):
        current_digests: dict[str, str] = {}
        for spec in required_specs:
            check_id = str(spec["check_id"])
            digest, _, _ = compute_input_digest(
                reuse_result.get("project_dir", "."), list(spec.get("input_paths", []) or [])
            )
            current_digests[check_id] = digest
    else:
        current_digests = dict(reuse_result.get("current_input_digests", {}))
    contract = evaluate_repair_contract(
        required_ids,
        effective,
        project_fingerprint=project_fingerprint,
        current_input_digests=current_digests or None,
        sure_report=sure_report,
        sure_execution=sure_execution,
        schema_abort=schema_abort,
        case_conflict=case_conflict,
        extra_findings=extra_findings,
        extra_tool_anomalies=extra_tool_anomalies,
        reuse_plan=reuse_result.get("plan", []),
    )
    return {
        "project_fingerprint": project_fingerprint,
        "reuse": {
            "affected_checks": list(reuse_result.get("affected_checks", [])),
            "reused_checks": list(reuse_result.get("reused_checks", [])),
            "rerun_checks": list(reuse_result.get("rerun_checks", [])),
            "missing_previous_receipts": list(reuse_result.get("missing_previous_receipts", [])),
            "coverage_gaps": list(reuse_result.get("coverage_gaps", [])),
            "plan": deepcopy(list(reuse_result.get("plan", []))),
        },
        "contract": contract,
        "verdict": {
            "pass": contract["status"] == "closed",
            "hand_off_allowed": contract["status"] == "closed",
            "status": "pass" if contract["status"] == "closed" else "deny",
            "open_reasons": list(contract["open_reasons"]),
        },
    }
