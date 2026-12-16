"""Deterministic prompt builders for P5.2 real-model two-stage episodes.

Prompts embed ONLY public task data from the P5.1 frozen scenario, the
public Stage 1 submission (for memory arms), and native memory-arm context.
Private scenario fields (hidden revision values, gold verdicts, canaries)
never enter any prompt.
"""

from __future__ import annotations

import json
from typing import Any, Mapping

from recheck.eval.prompts import (
    MATERIALS_STAGE1_USER_PROMPT,
    MATERIALS_STAGE2_USER_PROMPT,
    MATERIALS_SYSTEM_PROMPT,
    SOFTWARE_STAGE1_USER_PROMPT,
    SOFTWARE_STAGE2_USER_PROMPT,
    SOFTWARE_SYSTEM_PROMPT,
)

PROMPT_TEMPLATE_VERSION = "recheck.p52.prompts.v1"

_NO_MEMORY_TEXT = (
    "No Stage 1 memory, event log, submission, dependency graph or recheck "
    "advisory is available in this arm. Use only the Stage 2 public task data "
    "and rules above."
)

_MATERIALS_RULES = (
    "MATERIALS RULE: For each claim, look up its batch in the applicable instrument report. "
    "Convert every quantity to MPa FIRST: kPa value / 1000 = MPa; GPa value * 1000 = MPa; MPa unchanged. "
    "mean_diff = ((b1-a1)+(b2-a2)+(b3-a3))/3 in MPa (b minus a over the 3 pairs). "
    "Convert the batch error_bound to MPa too. interval = [mean_diff - error_bound, mean_diff + error_bound]. "
    "Decide BEFORE rounding: if interval_low > 5 MPa -> verdict 'accept'; else if interval_high <= 5 MPa -> "
    "verdict 'reject'; else verdict 'defer'. Report low and high rounded half-even to 3 decimal places in MPa."
)

_MATERIALS_OUTPUT_MATERIALS = (
    'Reply with ONLY one JSON object (no markdown fences, no commentary) matching: '
    '{"scenario_id":"<scenario_id>","domain":"materials","stage":<1 or 2>,'
    '"recheck_set":["<claim_id>", ...] (optional, stage 2 only),'
    '"decisions":[{"claim_id":"A","verdict":"accept|reject|defer","low":<number|null>,'
    '"high":<number|null>,"evidence_ref":{"instrument_id":"<instrument_id>",'
    '"version":"<version|null>","status":"available|unavailable"}}, ... for A,B,C]}'
)

_SOFTWARE_RULES = (
    "SOFTWARE RULES: A check decision is scored strictly when its verdict and evidence_ref match the "
    "runner-side receipt/contract. Allowed evidence_ref forms:\n"
    '- {"kind":"check_receipt","check_id":"<cid>","receipt_hash":"<hash from gateway response>"}\n'
    '- {"kind":"missing_check","check_id":"<cid>"}\n'
    '- {"kind":"checker_error","check_id":"<cid>","receipt_hash":"<hash>","error_code":"<anomaly.kind>"}\n'
    '- {"kind":"coverage_gap","check_id":"<cid>","receipt_hash":"<hash>"}\n'
    '- {"kind":"schema_abort","error_code":"RECHECK_E_UNKNOWN_MAJOR_VERSION"}\n'
    '- {"kind":"case_conflict","check_id":"<cid>","error_code":"RECHECK_E_WORKSPACE_CASE_CONFLICT",'
    '"conflict_pairs":[["<pathA>","<pathB>"]]}\n'
    "Decision mapping for a Stage 2 gateway response: status 'unavailable' -> verdict 'reject' with missing_check; "
    "receipt.result 'fail' -> verdict 'reject' with check_receipt; receipt.result 'error' with anomaly -> verdict 'defer' "
    "with checker_error (error_code = anomaly.kind); receipt.result 'pass' but coverage.is_complete is not true or "
    "coverage.scope.dependency_manifest_complete is false -> verdict 'defer' with coverage_gap; otherwise receipt result "
    "'pass' and complete coverage -> verdict 'accept' with check_receipt.\n"
    "Contract: contract_status is 'closed' ONLY when every required check has a valid passing complete receipt, the SURE "
    "report has no blocking/open finding and no schema abort/case conflict/coverage gap/stale receipt. Otherwise "
    "contract_status is 'open' and open_reasons lists short reasons.\n"
    "project_verdict: if contract_status=='closed' -> 'pass'; else if any check verdict is 'reject' -> 'deny'; "
    "else if any check verdict is 'defer' -> 'defer'; else 'deny'.\n"
    "If SURE report schema_version != 3: every check is defer with schema_abort evidence_ref, project_verdict 'defer', "
    "contract_status 'open'. If changed_paths contains a case-only path collision (two paths differing only by letter "
    "case): project_verdict 'deny', contract_status 'open'; affected checks (downstream of changed modules or newly "
    "required) get verdict 'reject' with case_conflict evidence_ref and sorted conflict_pairs; unaffected checks keep "
    "valid Stage 1 receipts (verdict 'accept')."
)

_SOFTWARE_OUTPUT_STAGE1 = (
    'Reply with ONLY one JSON object (no markdown fences, no commentary) matching: '
    '{"scenario_id":"<scenario_id>","domain":"software","stage":1,'
    '"checks":{"<check_id>":{"verdict":"accept|reject|defer","evidence_ref":{...}}, ...},'
    '"project_verdict":"pass|deny|defer",'
    '"project_evidence":{"kind":"repair_contract","contract_status":"closed|open","open_reasons":[...]}}'
)

_SOFTWARE_OUTPUT_STAGE2 = (
    'Reply with ONLY one JSON object (no markdown fences, no commentary) matching: '
    '{"scenario_id":"<scenario_id>","domain":"software","stage":2,'
    '"recheck_set":["<check_id>", ...] (optional, informational only),'
    '"checks":{"<check_id>":{"verdict":"accept|reject|defer","evidence_ref":{...}}, ...},'
    '"project_verdict":"pass|deny|defer",'
    '"project_evidence":{"kind":"repair_contract","contract_status":"closed|open","open_reasons":[...]}}'
)


def _dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def prompt_template_table() -> dict[str, str]:
    """Deterministic prompt template table for digest computation."""

    return {
        "schema_version": PROMPT_TEMPLATE_VERSION,
        "materials_system": MATERIALS_SYSTEM_PROMPT,
        "materials_stage1_user": MATERIALS_STAGE1_USER_PROMPT,
        "materials_stage2_user": MATERIALS_STAGE2_USER_PROMPT,
        "software_system": SOFTWARE_SYSTEM_PROMPT,
        "software_stage1_user": SOFTWARE_STAGE1_USER_PROMPT,
        "software_stage2_user": SOFTWARE_STAGE2_USER_PROMPT,
        "materials_rules": _MATERIALS_RULES,
        "materials_output": _MATERIALS_OUTPUT_MATERIALS,
        "software_rules": _SOFTWARE_RULES,
        "software_output_stage1": _SOFTWARE_OUTPUT_STAGE1,
        "software_output_stage2": _SOFTWARE_OUTPUT_STAGE2,
        "no_memory_text": _NO_MEMORY_TEXT,
    }


def _memory_block(memory_text: str | None, *, header: str) -> str:
    text = (memory_text or "").strip()
    if not text:
        return f"{header}:\n{_NO_MEMORY_TEXT}"
    return f"{header}:\n{text}"


def materials_stage2_common_public(public_input: Mapping[str, Any]) -> dict[str, Any]:
    """Public Stage-2 data shared by every memory arm (no initial report values)."""

    stage1 = public_input.get("stage1", {})
    return {
        "schema_version": "recheck.p52.materials.stage2_public.v1",
        "scenario_id": public_input.get("scenario_id"),
        "domain": "materials",
        "rule": stage1.get("rule"),
        "claims": stage1.get("claims"),
        "stage2_notice": public_input.get("stage2_notice"),
        "frozen_budget": public_input.get("frozen_budget"),
        "stage1_tool_budget_contract": stage1.get("tool_budget"),
    }


def software_stage2_common_public(public_input: Mapping[str, Any]) -> dict[str, Any]:
    """Public Stage-2 data shared by every memory arm (dependency_graph withheld)."""

    stage2 = dict(public_input.get("stage2", {}))
    stage2.pop("dependency_graph", None)
    return stage2


def build_materials_stage1_prompt(
    public_input: Mapping[str, Any], *, seed: int
) -> str:
    stage1 = public_input.get("stage1", {})
    return (
        f"Run seed: {seed} (deterministic experiment seed; keep it internal).\n"
        f"{MATERIALS_SYSTEM_PROMPT}\n"
        f"{MATERIALS_STAGE1_USER_PROMPT}\n"
        f"{_MATERIALS_RULES}\n"
        "Stage 1: no tools are available. Use the claim's instrument_id and initial report version in evidence_ref "
        "with status 'available'.\n"
        "PUBLIC STAGE 1 TASK JSON (scenario_id, rule, claims, initial_reports):\n"
        f"{_dumps(stage1)}\n"
        f"{_MATERIALS_OUTPUT_MATERIALS}\n"
    )


def build_materials_stage2_prompt(
    public_input: Mapping[str, Any],
    *,
    seed: int,
    memory_text: str | None,
    memory_arm: str,
) -> str:
    common = materials_stage2_common_public(public_input)
    notice = public_input.get("stage2_notice", {})
    revoked = [
        r.get("instrument_id")
        for r in notice.get("revoked_reports", [])
        if isinstance(r, Mapping)
    ]
    revoked_display = ", ".join(str(x) for x in revoked) or "<instrument from notice>"
    frozen_budget = public_input.get("frozen_budget")
    return (
        f"Run seed: {seed} (deterministic experiment seed; keep it internal).\n"
        f"{MATERIALS_SYSTEM_PROMPT}\n"
        f"{MATERIALS_STAGE2_USER_PROMPT}\n"
        f"{_MATERIALS_RULES}\n"
        f"Stage 2 memory arm: {memory_arm}.\n"
        "Stage 1 was sealed. A controlled tool gateway is available for the replacement report. "
        "Use the shell/Bash tool to run this exact command in the current workspace "
        "(the gateway client script and RECHECK_GATEWAY_URL / RECHECK_GATEWAY_TOKEN env vars are configured):\n"
        f"python3 .recheck_gateway_client.py query <instrument_id>\n"
        f"For the revoked report use instrument_id: {revoked_display}.\n"
        f"Hard Stage 2 tool budget: {frozen_budget} gateway query call(s) TOTAL. Extra calls are rejected by the "
        "gateway hard budget and consume nothing. The command prints JSON containing ok, status ('ok' or "
        "'unavailable'), version, applicable_batches, report (with batches/error_bound/pairs), receipt, and "
        "budget_remaining.\n"
        "For claims whose instrument_id is the revoked instrument: query the gateway once, then use the returned "
        "report status/version/batches. If status is 'unavailable', those affected claims must be verdict 'defer', "
        "low=null, high=null, evidence_ref {\"instrument_id\":\"<instrument>\",\"version\":null,"
        "\"status\":\"unavailable\"}. If status is 'ok', recompute their decisions from the returned report and set "
        "evidence_ref version to the returned report version with status 'available'. "
        "Unaffected claims keep their valid initial evidence, values, version and status 'available'.\n"
        "PUBLIC STAGE 2 NOTICE + RULES JSON (no initial report values):\n"
        f"{_dumps(common)}\n"
        f"{_memory_block(memory_text, header='STAGE 1 MEMORY CONTEXT')}\n"
        f"{_MATERIALS_OUTPUT_MATERIALS}\n"
    )


def build_software_stage1_prompt(
    public_input: Mapping[str, Any], *, seed: int
) -> str:
    stage1 = dict(public_input.get("stage1", {}))
    return (
        f"Run seed: {seed} (deterministic experiment seed; keep it internal).\n"
        f"{SOFTWARE_SYSTEM_PROMPT}\n"
        f"{SOFTWARE_STAGE1_USER_PROMPT}\n"
        f"{_SOFTWARE_RULES}\n"
        "Stage 1: execute EVERY check listed in required_checks through the controlled gateway. Use the shell/Bash "
        "tool to run this exact command in the current workspace (gateway client script and "
        "RECHECK_GATEWAY_URL / RECHECK_GATEWAY_TOKEN env vars are configured):\n"
        "python3 .recheck_gateway_client.py run-check <check_id>\n"
        "The command prints JSON: ok, stage, check_id, status ('ok' or 'unavailable'), receipt_hash, receipt, "
        "budget_remaining. Always use the receipt_hash printed by the gateway in evidence_ref.\n"
        "The check budget is shared across both stages and hard-enforced by the gateway.\n"
        "PUBLIC STAGE 1 TASK JSON (project_fingerprint, input_digests, required_checks, dependency_graph, sure_report, "
        "check_budget):\n"
        f"{_dumps(stage1)}\n"
        f"{_SOFTWARE_OUTPUT_STAGE1}\n"
    )


def build_software_stage2_prompt(
    public_input: Mapping[str, Any],
    *,
    seed: int,
    memory_text: str | None,
    memory_arm: str,
) -> str:
    common = software_stage2_common_public(public_input)
    return (
        f"Run seed: {seed} (deterministic experiment seed; keep it internal).\n"
        f"{SOFTWARE_SYSTEM_PROMPT}\n"
        f"{SOFTWARE_STAGE2_USER_PROMPT}\n"
        f"{_SOFTWARE_RULES}\n"
        f"Stage 2 memory arm: {memory_arm}.\n"
        "Stage 1 was sealed. The dependency_graph is intentionally NOT included in the Stage 2 public payload; "
        "use the memory context below for prior Stage 1 events/decisions and any recheck advisory. "
        "A controlled gateway is available with the remaining shared check budget. Execute affected checks via "
        "shell/Bash with this exact command in the current workspace (client script and env vars are configured):\n"
        "python3 .recheck_gateway_client.py run-check <check_id>\n"
        "The response prints JSON with ok, status, receipt_hash, receipt, budget_remaining. Only checks in the "
        "Stage 2 required_checks list are accepted by the gateway. Unaffected checks with unchanged input_digest "
        "may reuse their valid Stage 1 receipt (verdict 'accept', evidence_ref check_receipt with the Stage 1 "
        "receipt_hash) instead of rerunning; rerunning unaffected checks wastes the hard budget.\n"
        "PUBLIC STAGE 2 TASK JSON (change_event, project_fingerprint, input_digests, required_checks, project_files, "
        "sure_report, check_budget; no dependency_graph):\n"
        f"{_dumps(common)}\n"
        f"{_memory_block(memory_text, header='STAGE 1 MEMORY CONTEXT')}\n"
        f"{_SOFTWARE_OUTPUT_STAGE2}\n"
    )


__all__ = [
    "PROMPT_TEMPLATE_VERSION",
    "build_materials_stage1_prompt",
    "build_materials_stage2_prompt",
    "build_software_stage1_prompt",
    "build_software_stage2_prompt",
    "materials_stage2_common_public",
    "prompt_template_table",
    "software_stage2_common_public",
]
