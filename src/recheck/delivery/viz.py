"""P7.1 built-in offline single-file interactive narrative report generator.

Pure Python standard library + core ``recheck`` modules only. Generates one
fully self-contained HTML file (no external scripts, stylesheets, fonts or
network calls) laid out as a single-column narrative with five sections and a
collapsible technical appendix:

* tasks — materials interval revision and software dependency reuse;
* handoff — cross-harness control replay with lease protection;
* ablation — open-model (Qwen2.5-7B-Instruct) four-arm controlled ablation plus
  the deepseek-flash cross-harness comparison;
* RL diagnostic — single-step RL pipeline check and 350-scenario blind re-score;
* appendix — searchable full datasets and data provenance.

Views are encoded as ``A`` (task replay), ``B`` (deepseek-flash comparison),
``C`` (deterministic memory ablation), ``D`` (single-step RL) and ``Q`` (open
model four-arm ablation). The embedded JSON payload is sanitized and escaped so
``</script>`` breakout is impossible; the generated file is leak-scanned and
fails closed on any hit.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import tempfile
from typing import Any

from recheck.delivery.package import _recompute_p62_episode_pass_stats, run_leak_scan
from recheck.delivery.sanitize import sanitize_obj, sha256_hex

VIZ_SCHEMA_VERSION = "recheck.p71.viz.v1"
VIEW_IDS = ("A", "B", "C", "D", "Q")
CANONICAL_P52_ARMS = (
    "claude__dagmem",
    "claude__flat_log",
    "claude__no_memory",
    "codex__dagmem",
    "pi__dagmem",
)
CANONICAL_P41_ARMS = ("dagmem", "flat-log", "no-memory")
P52_BAR_METRICS = (
    "episode_reward",
    "stage2_strict_accuracy",
    "unnecessary_change_rate",
    "false_accept_rate",
    "recheck_precision",
    "recheck_recall",
    "mean_cost_usd",
    "mean_latency_s",
)
P52_FOREST_METRICS = (
    "episode_reward",
    "stage2_strict_accuracy",
    "unnecessary_change_rate",
    "false_accept_rate",
    "recheck_precision",
    "mean_cost_usd",
)
P52_COMPARISON_ORDER = (
    "dagmem_minus_no_memory",
    "dagmem_minus_flat_log",
    "flat_log_minus_no_memory",
    "claude_minus_codex",
    "claude_minus_pi",
    "codex_minus_pi",
)
P41_METRICS = (
    "missed_recheck_rate",
    "recheck_recall",
    "recheck_precision",
    "mischange_rate",
    "injected_context_tokens_mean",
    "true_positives",
    "false_positives",
    "false_negatives",
    "truth_total",
    "proposed_total",
    "tool_output_tokens_mean",
    "access_mean",
    "mean_latency_ms",
    "scenario_count",
)
DEFAULT_TITLE = "Recheck — Selective Verification After Evidence Changes"
DEFAULT_TITLE_ZH = "Recheck — 证据变更后的选择性复核基准"


# ---------------------------------------------------------------------------
# Small generic helpers
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _load_jsonl(path: Path) -> list[dict[str, Any]] | None:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return None
    records: list[dict[str, Any]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            records.append(item)
    return records


def _safe_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _exact_score(value: Any) -> float:
    if isinstance(value, bool) or value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if "/" in text:
        numerator, _, denominator = text.partition("/")
        try:
            den = int(denominator)
            return (float(int(numerator)) / float(den)) if den else 0.0
        except ValueError:
            return 0.0
    try:
        return float(text)
    except ValueError:
        return 0.0


def _episode_reward(outcome: dict[str, Any]) -> float:
    return (_exact_score(outcome.get("stage1_score_exact")) + _exact_score(outcome.get("stage2_score_exact"))) / 2.0


def _compact_claims(claims: Any) -> list[str]:
    """Encode claim verdict rows compactly as ``id|submitted|gold|vc|ec|eo``."""

    out: list[str] = []
    if not isinstance(claims, list):
        return out
    for claim in claims:
        if not isinstance(claim, dict):
            continue
        submitted = claim.get("submitted_verdict")
        sub_text = "-" if submitted is None else str(submitted)
        out.append(
            "|".join(
                [
                    str(claim.get("claim_id", "")),
                    sub_text,
                    str(claim.get("gold_verdict", "")),
                    "1" if bool(claim.get("verdict_correct")) else "0",
                    "1" if bool(claim.get("evidence_correct")) else "0",
                    "1" if bool(claim.get("evidence_obtained", True)) else "0",
                ]
            )
        )
    return out


def _episode_failures(outcome: dict[str, Any], record: dict[str, Any]) -> list[str]:
    reasons: set[str] = set()
    for stage in ("stage1_claims", "stage2_claims"):
        claims = outcome.get(stage)
        if not isinstance(claims, list):
            continue
        for claim in claims:
            if not isinstance(claim, dict):
                continue
            failed = (
                not bool(claim.get("verdict_correct", True))
                or not bool(claim.get("evidence_correct", True))
                or bool(claim.get("false_accept"))
            )
            if failed:
                for reason in claim.get("reasons") or []:
                    reasons.add(str(reason))
    if outcome.get("budget_violations"):
        reasons.add("budget_violation")
    if outcome.get("false_accept_cap_applied"):
        reasons.add("false_accept_cap_applied")
    if record.get("json_parse_error_count"):
        reasons.add("json_parse_error")
    if record.get("cli_error_count") or record.get("cli_error"):
        reasons.add("cli_error")
    return sorted(reasons)


def _ordered_arms(available: list[str], canonical: tuple[str, ...]) -> list[str]:
    ordered = [arm for arm in canonical if arm in available]
    for arm in sorted(available):
        if arm not in ordered:
            ordered.append(arm)
    return ordered


def _escape_json_for_script(payload: Any) -> str:
    text = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    text = text.replace("</", "<\\/")
    text = text.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    text = text.replace("<", "\\u003c")
    return text


def _escape_html(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#x27;")
    )


# ---------------------------------------------------------------------------
# View A — single-episode replay (materials revision + control handoff)
# ---------------------------------------------------------------------------


def _build_view_a(example: dict[str, Any]) -> dict[str, Any]:
    materials = example.get("materials_abc_revision") if isinstance(example.get("materials_abc_revision"), dict) else {}
    control = example.get("cross_harness_handoff") if isinstance(example.get("cross_harness_handoff"), dict) else {}
    behavior = materials.get("behavior_summary") if isinstance(materials.get("behavior_summary"), dict) else {}
    grade = materials.get("episode_grade") if isinstance(materials.get("episode_grade"), dict) else {}
    grade_metrics = grade.get("metrics") if isinstance(grade.get("metrics"), dict) else {}
    sets = materials.get("sets") if isinstance(materials.get("sets"), dict) else {}
    if not sets and isinstance(grade.get("gold_sets"), dict):
        sets = grade["gold_sets"]
    public_view = materials.get("stage1_public_view") if isinstance(materials.get("stage1_public_view"), dict) else {}
    seal = materials.get("stage1_seal") if isinstance(materials.get("stage1_seal"), dict) else {}
    notification = materials.get("stage2_notification") if isinstance(materials.get("stage2_notification"), dict) else {}
    tool_query = materials.get("stage2_tool_query") if isinstance(materials.get("stage2_tool_query"), dict) else {}
    oracle = materials.get("independent_oracle") if isinstance(materials.get("independent_oracle"), dict) else {}
    oracle_stage1 = oracle.get("stage1") if isinstance(oracle.get("stage1"), dict) else {}
    oracle_stage2 = oracle.get("stage2") if isinstance(oracle.get("stage2"), dict) else {}

    def decision_map(submission: Any) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        if isinstance(submission, dict) and isinstance(submission.get("decisions"), list):
            for item in submission["decisions"]:
                if isinstance(item, dict) and item.get("claim_id"):
                    out[str(item["claim_id"])] = item
        return out

    stage1_map = decision_map(materials.get("stage1_submission"))
    stage2_map = decision_map(materials.get("stage2_submission"))

    claim_ids: list[str] = []
    for source in (
        public_view.get("claims") if isinstance(public_view.get("claims"), list) else [],
        list(stage1_map.values()),
        list(stage2_map.values()),
    ):
        for item in source:
            cid = item.get("claim_id") if isinstance(item, dict) else None
            if cid and str(cid) not in claim_ids:
                claim_ids.append(str(cid))
    if not claim_ids:
        claim_ids = ["A", "B", "C"]

    initial_claims: dict[str, dict[str, Any]] = {}
    final_claims: dict[str, dict[str, Any]] = {}
    kpi_claims: list[dict[str, Any]] = []
    for cid in claim_ids:
        beh = behavior.get(cid) if isinstance(behavior.get(cid), dict) else {}
        d1 = stage1_map.get(cid, {})
        d2 = stage2_map.get(cid, {})
        o1 = oracle_stage1.get(cid) if isinstance(oracle_stage1.get(cid), dict) else {}
        o2 = oracle_stage2.get(cid) if isinstance(oracle_stage2.get(cid), dict) else {}
        s1_verdict = beh.get("stage1_verdict") or d1.get("verdict") or o1.get("verdict") or "accept"
        s2_verdict = beh.get("stage2_verdict") or d2.get("verdict") or o2.get("verdict") or s1_verdict
        s1_low = d1.get("low", o1.get("low"))
        s1_high = d1.get("high", o1.get("high"))
        stage2_interval = beh.get("stage2_interval_mpa")
        if isinstance(stage2_interval, list) and len(stage2_interval) == 2:
            s2_low, s2_high = stage2_interval[0], stage2_interval[1]
        else:
            s2_low = d2.get("low", o2.get("low", s1_low))
            s2_high = d2.get("high", o2.get("high", s1_high))
        s2_version = (
            beh.get("stage2_evidence_version")
            or ((d2.get("evidence_ref") or {}).get("version") if isinstance(d2.get("evidence_ref"), dict) else None)
            or o2.get("version")
            or "v1"
        )
        recheck_required = beh.get("recheck_required")
        if recheck_required is None:
            recheck_required = cid in (sets.get("recheck_set") or [])
        changed = (str(s2_version) != "v1") or (s1_verdict != s2_verdict)
        initial_claims[cid] = {
            "verdict": s1_verdict,
            "low": s1_low,
            "high": s1_high,
            "version": "v1",
            "changed": False,
            "recheck_required": bool(recheck_required),
        }
        final_claims[cid] = {
            "verdict": s2_verdict,
            "low": s2_low,
            "high": s2_high,
            "version": str(s2_version),
            "changed": bool(changed),
            "recheck_required": bool(recheck_required),
        }
        kpi_claims.append(
            {
                "claim_id": cid,
                "stage1_verdict": s1_verdict,
                "stage2_verdict": s2_verdict,
                "low": s2_low,
                "high": s2_high,
                "version": str(s2_version),
            }
        )

    stale_rejections = control.get("stale_rejections") if isinstance(control.get("stale_rejections"), list) else []
    stale_success = _safe_int(control.get("stale_write_success_count")) or 0
    commands = control.get("commands") if isinstance(control.get("commands"), list) else []
    snapshots = control.get("inspect_snapshots") if isinstance(control.get("inspect_snapshots"), dict) else {}
    handoff_bundle = control.get("handoff_bundle") if isinstance(control.get("handoff_bundle"), dict) else {}

    def cmd_at(index: int) -> dict[str, Any]:
        if 0 <= index < len(commands) and isinstance(commands[index], dict):
            return commands[index]
        return {}

    def snap(name: str) -> dict[str, Any]:
        value = snapshots.get(name)
        return value if isinstance(value, dict) else {}

    first_paused = snap("paused")
    first_snap = first_paused or snap("after_takeover") or (next(iter(snapshots.values()), {}) if snapshots else {})
    budget_source = first_snap.get("budget") if isinstance(first_snap.get("budget"), dict) else {}
    if not budget_source and isinstance(cmd_at(0).get("detail"), dict):
        detail_budget = cmd_at(0)["detail"].get("budget")
        if isinstance(detail_budget, dict):
            budget_source = detail_budget
    control_budget = {
        "initial": _safe_int(budget_source.get("initial")) or 10,
        "spent": _safe_int(budget_source.get("spent")) or 2,
        "remaining": _safe_int(budget_source.get("remaining", budget_source.get("available"))) or 8,
    }
    control_default = {
        "harness": first_snap.get("harness") or "claude",
        "actor": first_snap.get("active_writer") or "executor-claude",
        "branch": "main",
        "epoch": _safe_int(first_snap.get("epoch")) or 1,
        "paused": bool(first_snap.get("paused", False)),
        "control_budget": control_budget,
        "pending_recheck_ids": list(first_snap.get("pending_recheck_ids") or sets.get("recheck_set") or []),
        "sealed_decision_ids": list(first_snap.get("sealed_decision_ids") or ["stage1-sealed"]),
        "active_evidence_ids": list(first_snap.get("active_evidence_ids") or ["ev:inst_1:v1"]),
        "inject_messages_count": _safe_int(first_snap.get("inject_messages_count")) or 0,
        "review_readonly": False,
        "last_error": None,
        "last_error_phase": None,
        "handoff": None,
        "fork": None,
        "event_cursor": first_snap.get("event_cursor"),
    }
    tool_budget_initial = _safe_int(public_view.get("tool_budget")) or 2
    budget_spent = _safe_int(grade_metrics.get("budget_spent")) or 0

    material_ids_initial = (
        [f"ev:inst_1:v1", f"ev:inst_2:v1"] if oracle_stage1.get("C") or claim_ids else [f"ev:inst_1:v1"]
    )

    def material_state(stage: str) -> dict[str, Any]:
        state: dict[str, Any] = {
            "harness": control_default["harness"],
            "actor": control_default["actor"],
            "branch": "main",
            "epoch": control_default["epoch"],
            "paused": False,
            "control_budget": dict(control_budget),
            "tool_budget": {
                "initial": tool_budget_initial,
                "spent": budget_spent if stage == "grading" else 0,
            },
            "pending_recheck_ids": [],
            "sealed_decision_ids": [],
            "active_evidence_ids": list(material_ids_initial),
            "inject_messages_count": 0,
            "review_readonly": False,
            "last_error": None,
            "last_error_phase": None,
            "handoff": None,
            "fork": None,
            "event_cursor": 0,
            "inst_1": {"version": "v1", "revoked": False, "status": "active", "supersedes": None},
            "inst_2": {"version": "v1", "revoked": False, "status": "active", "supersedes": None},
            "claims": {cid: dict(initial_claims[cid]) for cid in claim_ids},
        }
        if stage in {"seal", "revocation", "query", "grading"}:
            state["pending_recheck_ids"] = list(sets.get("recheck_set") or ["A", "B"])
            state["sealed_decision_ids"] = ["stage1-sealed"]
        if stage == "revocation":
            state["inst_1"] = {"version": "v1", "revoked": True, "status": "revoked", "supersedes": None}
        if stage in {"query", "grading"}:
            state["inst_1"] = {"version": "v2", "revoked": False, "status": "updated", "supersedes": "v1"}
            state["active_evidence_ids"] = ["ev:inst_1:v2", "ev:inst_2:v1"]
        if stage == "grading":
            state["claims"] = {cid: dict(final_claims[cid]) for cid in claim_ids}
            state["pending_recheck_ids"] = []
        return state

    def snap_state(snapshot_name: str, *, fallback: dict[str, Any] | None = None) -> dict[str, Any]:
        snapshot = snap(snapshot_name)
        base = material_state("grading")
        base.update(dict(control_default))
        base["claims"] = {cid: dict(final_claims[cid]) for cid in claim_ids}
        base["tool_budget"] = {"initial": tool_budget_initial, "spent": budget_spent}
        base["pending_recheck_ids"] = list(sets.get("recheck_set") or ["A", "B"])
        base["sealed_decision_ids"] = ["stage1-sealed"]
        base["inst_1"] = {"version": "v2", "revoked": False, "status": "updated", "supersedes": "v1"}
        base["inst_2"] = {"version": "v1", "revoked": False, "status": "active", "supersedes": None}
        if fallback:
            base.update(fallback)
        if snapshot:
            for key in (
                "harness",
                "actor",
                "epoch",
                "paused",
                "pending_recheck_ids",
                "sealed_decision_ids",
                "active_evidence_ids",
                "inject_messages_count",
                "event_cursor",
            ):
                src_key = "active_writer" if key == "actor" else key
                if src_key in snapshot and snapshot[src_key] is not None:
                    base[key] = snapshot[src_key]
            if isinstance(snapshot.get("budget"), dict):
                sb = snapshot["budget"]
                base["control_budget"] = {
                    "initial": _safe_int(sb.get("initial")) or control_budget["initial"],
                    "spent": _safe_int(sb.get("spent")) or control_budget["spent"],
                    "remaining": _safe_int(sb.get("remaining", sb.get("available"))) or control_budget["remaining"],
                }
            base["paused"] = bool(snapshot.get("paused", False))
            if snapshot.get("remaining_budget") is not None:
                base["control_budget"]["remaining"] = _safe_int(snapshot.get("remaining_budget")) or base["control_budget"]["remaining"]
        return base

    pause_cmd = cmd_at(0)
    paused_inject_cmd = cmd_at(1)
    resume_cmd = cmd_at(2)
    realtime_inject_cmd = cmd_at(3)
    review_cmd = cmd_at(4)
    takeover_cmd = cmd_at(5)
    pause2_cmd = cmd_at(6)
    resume_failed_cmd = cmd_at(7)
    resume_codex_cmd = cmd_at(8)
    fork_cmd = cmd_at(9)

    takeover_detail = takeover_cmd.get("detail") if isinstance(takeover_cmd.get("detail"), dict) else {}
    handoff_summary = None
    if handoff_bundle:
        handoff_summary = {
            "from_actor": handoff_bundle.get("from_actor"),
            "to_actor": handoff_bundle.get("to_actor"),
            "epoch": handoff_bundle.get("epoch"),
            "event_cursor": handoff_bundle.get("event_cursor"),
            "remaining_budget": handoff_bundle.get("remaining_budget"),
            "retry_count": handoff_bundle.get("retry_count"),
            "pending_recheck_ids": list(handoff_bundle.get("pending_recheck_ids") or []),
            "observation_scope": handoff_bundle.get("observation_scope"),
            "schema_version": handoff_bundle.get("schema_version"),
            "workspace_snapshot_file_count": len(handoff_bundle.get("workspace_snapshot_files") or []),
        }
    if not handoff_summary and takeover_detail:
        handoff_summary = {
            "from_actor": takeover_detail.get("from_actor"),
            "to_actor": takeover_detail.get("to_actor"),
            "target_harness": takeover_detail.get("target_harness"),
            "remaining_budget": takeover_detail.get("remaining_budget"),
            "retry_count": takeover_detail.get("retry_count"),
            "event_cursor": takeover_detail.get("event_cursor"),
            "pending_operations": takeover_detail.get("pending_operations"),
        }

    fork_detail = fork_cmd.get("detail") if isinstance(fork_cmd.get("detail"), dict) else {}
    fork_summary = None
    if fork_detail:
        inherited_budget = fork_detail.get("inherited_budget") if isinstance(fork_detail.get("inherited_budget"), dict) else {}
        fork_summary = {
            "new_branch_id": fork_detail.get("new_branch_id"),
            "new_branch_epoch": fork_detail.get("new_branch_epoch"),
            "new_branch_event_cursor": fork_detail.get("new_branch_event_cursor"),
            "source_event_cursor": fork_detail.get("source_event_cursor"),
            "fork_cursor": fork_detail.get("fork_cursor"),
            "harness": fork_detail.get("harness"),
            "inherited_budget": {
                "initial": _safe_int(inherited_budget.get("initial")),
                "spent": _safe_int(inherited_budget.get("spent")),
                "remaining": _safe_int(inherited_budget.get("remaining", inherited_budget.get("available"))),
            },
            "inherited_pending_recheck_ids": list(
                ((fork_detail.get("inherited_control_state") or {}).get("pending_recheck_ids"))
                if isinstance(fork_detail.get("inherited_control_state"), dict)
                else []
            ),
            "inherited_sealed_decision_ids": list(
                ((fork_detail.get("inherited_control_state") or {}).get("sealed_decision_ids"))
                if isinstance(fork_detail.get("inherited_control_state"), dict)
                else []
            ),
            "inherited_retry_count": fork_detail.get("inherited_retry_count"),
        }

    def stale_prefix(count: int) -> list[Any]:
        return stale_rejections[: max(0, min(count, len(stale_rejections)))]

    steps: list[dict[str, Any]] = []

    def add_step(
        step_id: str,
        phase: str,
        title: str,
        title_zh: str,
        desc: str,
        desc_zh: str,
        state: dict[str, Any],
        detail: Any,
        *,
        status: str = "info",
    ) -> None:
        steps.append(
            {
                "id": step_id,
                "phase": phase,
                "index": len(steps),
                "title": title,
                "title_zh": title_zh,
                "desc": desc,
                "desc_zh": desc_zh,
                "status": status,
                "state": state,
                "detail": detail,
            }
        )

    # 0 — Stage-1 public view
    st = material_state("public")
    st["inst_1"] = {"version": "v1", "revoked": False, "status": "active", "supersedes": None}
    st["inst_2"] = {"version": "v1", "revoked": False, "status": "active", "supersedes": None}
    st["pending_recheck_ids"] = []
    st["sealed_decision_ids"] = []
    add_step(
        "stage1_public",
        "stage1",
        "Stage-1 public view",
        "第一阶段公开视图",
        "Only the Stage1View is exposed: inst_1 (v1) serves claims A and B, inst_2 (v1) serves claim C. Hidden answers and future revisions are absent.",
        "仅公开 Stage1View：inst_1（v1）服务于 claim A、B，inst_2（v1）服务于 claim C；隐藏答案与未来修订均不可见。",
        st,
        {"stage1_public_view": public_view},
        status="info",
    )

    # 1 — Stage-1 submission and gold sets
    st = material_state("submission")
    st["inst_1"] = {"version": "v1", "revoked": False, "status": "active", "supersedes": None}
    st["inst_2"] = {"version": "v1", "revoked": False, "status": "active", "supersedes": None}
    add_step(
        "stage1_submission",
        "stage1",
        "Stage-1 submission & gold sets",
        "第一阶段提交与黄金集合",
        "The agent accepts A/B/C using v1 intervals. Gold sets require rechecking {A, B}; only A flips; C is unaffected.",
        "智能体依据 v1 区间对 A/B/C 给出 accept；黄金集合要求复核 {A, B}，仅 A 翻转，C 不受影响。",
        st,
        {"stage1_submission": materials.get("stage1_submission"), "sets": sets},
        status="info",
    )

    # 2 — Stage-1 seal
    st = material_state("seal")
    add_step(
        "stage1_seal",
        "stage1",
        "Stage-1 sealed",
        "第一阶段封存",
        "The Stage-1 submission is sealed with immutable view and submission hashes; sealed decisions are frozen against later evidence.",
        "第一阶段提交以不可变视图哈希与提交哈希封存；已封存决策在后续证据变更前保持冻结。",
        st,
        {"stage1_seal": seal},
        status="applied" if seal.get("sealed", True) else "info",
    )

    # 3 — Stage-2 revocation
    st = material_state("revocation")
    add_step(
        "stage2_revocation",
        "stage2",
        "Stage-2 evidence revocation",
        "第二阶段证据撤销",
        "inst_1 v1 is revoked in the Stage-2 notification; any decision grounded in that version must be revisited.",
        "第二阶段通知撤销 inst_1 v1；任何基于该版本的决策都必须重新复核。",
        st,
        {"stage2_notification": notification},
        status="warning",
    )

    # 4 — Gateway query
    st = material_state("query")
    add_step(
        "stage2_gateway_query",
        "stage2",
        "Controlled gateway query (inst_1 v2)",
        "受控网关查询（inst_1 v2）",
        "One budgeted query fetches inst_1 v2; an immutable receipt is recorded and the tool budget drops from 2 to 1.",
        "一次受控预算查询获取 inst_1 v2；记录不可变回执，工具预算由 2 降为 1。",
        st,
        {"stage2_tool_query": tool_query},
        status="applied",
    )

    # 5 — Stage-2 submission & grading
    st = material_state("grading")
    add_step(
        "stage2_submission_grading",
        "stage2",
        "Stage-2 submission, recheck & grading",
        "第二阶段提交、复核与评分",
        "A accept -> defer [5, 9] (v2); B accept -> accept [8, 12] (v2); C stays accept [6, 8] (v1). Episode is perfect, reward 1/1.",
        "A 由 accept 改为 defer [5, 9]（v2）；B 保持 accept [8, 12]（v2）；C 保持 accept [6, 8]（v1）。episode 满分，reward 1/1。",
        st,
        {
            "stage2_submission": materials.get("stage2_submission"),
            "episode_grade": grade,
        },
        status="ok" if grade.get("perfect") else "info",
    )

    # 6 — Control plane pause + stale write rejected
    st = snap_state("paused", fallback={"paused": True, "epoch": _safe_int(pause_cmd.get("epoch_after")) or 2})
    st["stale_rejections"] = stale_prefix(2)
    st["stale_blocked_count"] = len(st["stale_rejections"])
    st["stale_success_count"] = stale_success
    add_step(
        "control_pause",
        "control",
        "Control plane: pause (+ stale writes rejected)",
        "控制面：暂停（陈旧写入被拒绝）",
        "Operator pause advances epoch 1 -> 2, revokes the lease and cancels drafts. Stale writers holding epoch 1 fail with RECHECK_E_EPOCH_STALE.",
        "操作员暂停推进 epoch 1 -> 2，撤销租约并取消草稿；持有 epoch 1 的陈旧写入以 RECHECK_E_EPOCH_STALE 失败。",
        st,
        {"command": pause_cmd, "snapshot": snap("paused"), "stale_rejections": stale_prefix(2)},
        status="applied" if pause_cmd.get("status") == "applied" else "info",
    )

    # 7 — Paused inject rejected
    st = snap_state("paused", fallback={"paused": True, "epoch": _safe_int(paused_inject_cmd.get("epoch_after")) or 2})
    st["stale_rejections"] = stale_prefix(2)
    st["stale_blocked_count"] = len(st["stale_rejections"])
    st["stale_success_count"] = stale_success
    st["last_error"] = paused_inject_cmd.get("error_code") or "RECHECK_E_CONTROL_INVALID_STATE"
    st["last_error_phase"] = "paused_inject_rejected"
    add_step(
        "paused_inject_rejected",
        "control",
        "Paused inject rejected (fail closed)",
        "暂停期间注入被拒绝（失败关闭）",
        "While paused, op=inject fails closed with RECHECK_E_CONTROL_INVALID_STATE and leaves state unchanged (zero new events).",
        "暂停期间 inject 命令以 RECHECK_E_CONTROL_INVALID_STATE 失败关闭，状态保持不变（零新增事件）。",
        st,
        {"command": paused_inject_cmd, "snapshot": snap("paused")},
        status="rejected",
    )

    # 8 — Resume with identity preflight
    st = snap_state("resumed_claude", fallback={"paused": False, "epoch": _safe_int(resume_cmd.get("epoch_after")) or 3})
    st["stale_rejections"] = stale_prefix(2)
    st["stale_blocked_count"] = len(st["stale_rejections"])
    st["stale_success_count"] = stale_success
    add_step(
        "control_resume",
        "control",
        "Resume after strict identity preflight",
        "严格身份预检后恢复",
        "executor-claude resumes with matching identity preconditions; epoch advances 2 -> 3 and a fresh lease is granted.",
        "executor-claude 通过严格身份预检后恢复；epoch 由 2 推进到 3 并授予新租约。",
        st,
        {"command": resume_cmd, "snapshot": snap("resumed_claude")},
        status="applied" if resume_cmd.get("status") == "applied" else "info",
    )

    # 9 — Realtime inject
    inject_detail = realtime_inject_cmd.get("detail") if isinstance(realtime_inject_cmd.get("detail"), dict) else {}
    st = snap_state("after_realtime_inject", fallback={"paused": False, "epoch": _safe_int(realtime_inject_cmd.get("epoch_after")) or 3})
    st["inject_messages_count"] = _safe_int(st.get("inject_messages_count")) or 1
    st["stale_rejections"] = stale_prefix(2)
    st["stale_blocked_count"] = len(st["stale_rejections"])
    st["stale_success_count"] = stale_success
    add_step(
        "realtime_inject",
        "control",
        "Realtime inject applied",
        "实时注入生效",
        "After resume, the operator message is injected in real time without changing epoch; message_id deduplication prevents duplicates.",
        "恢复后操作员消息实时注入且 epoch 不变；message_id 去重避免重复注入。",
        st,
        {"command": realtime_inject_cmd, "snapshot": snap("after_realtime_inject"), "inject_detail": inject_detail},
        status="applied" if realtime_inject_cmd.get("status") == "applied" else "info",
    )

    # 10 — Read-only review
    st = snap_state("after_review", fallback={"paused": False, "epoch": _safe_int(review_cmd.get("epoch_after")) or 3})
    st["review_readonly"] = True
    st["stale_rejections"] = stale_prefix(2)
    st["stale_blocked_count"] = len(st["stale_rejections"])
    st["stale_success_count"] = stale_success
    add_step(
        "read_only_review",
        "control",
        "Read-only review session",
        "只读审阅会话",
        "The operator opens a read-only review: it never steals the lease and rejects writes (RECHECK_E_CONTROL_READ_ONLY).",
        "操作员开启只读审阅：不抢占租约且拒绝写入（RECHECK_E_CONTROL_READ_ONLY）。",
        st,
        {"command": review_cmd, "snapshot": snap("after_review")},
        status="applied" if review_cmd.get("status") == "applied" else "info",
    )

    # 11 — Takeover + handoff bundle
    st = snap_state("after_takeover", fallback={"paused": False, "epoch": _safe_int(takeover_cmd.get("epoch_after")) or 4})
    st["handoff"] = handoff_summary
    st["stale_rejections"] = stale_prefix(4)
    st["stale_blocked_count"] = len(st["stale_rejections"])
    st["stale_success_count"] = stale_success
    add_step(
        "takeover_handoff",
        "control",
        "Takeover Claude -> Codex + handoff bundle",
        "接管 Claude -> Codex 与交接包",
        "Takeover advances epoch 3 -> 4, transfers the lease to executor-codex (harness codex), preserves budget 8/10 and emits a schema-valid portable handoff bundle with snapshot files.",
        "接管将 epoch 3 -> 4，租约移交 executor-codex（harness codex），保留预算 8/10，并生成模式校验通过的便携交接包与快照文件。",
        st,
        {
            "command": takeover_cmd,
            "snapshot": snap("after_takeover"),
            "handoff_bundle": handoff_bundle,
            "stale_rejections": stale_prefix(4),
        },
        status="applied" if takeover_cmd.get("status") == "applied" else "info",
    )

    # 12 — Pause, precondition mismatch, resume
    st = snap_state("resumed_codex", fallback={"paused": False, "epoch": _safe_int(resume_codex_cmd.get("epoch_after")) or 6})
    st["stale_rejections"] = stale_prefix(4)
    st["stale_blocked_count"] = len(st["stale_rejections"])
    st["stale_success_count"] = stale_success
    st["last_error"] = resume_failed_cmd.get("error_code")
    st["last_error_phase"] = "resume_precondition_mismatch"
    add_step(
        "pause_precondition_resume",
        "control",
        "Pause, identity mismatch, then valid resume",
        "暂停、身份不匹配与合法恢复",
        "A second pause advances epoch 4 -> 5; a resume with mismatched preconditions fails (RECHECK_E_RESUME_PRECONDITION_MISMATCH); a matching resume advances epoch 5 -> 6.",
        "第二次暂停推进 epoch 4 -> 5；前置条件不匹配的 resume 失败（RECHECK_E_RESUME_PRECONDITION_MISMATCH）；匹配的 resume 推进 epoch 5 -> 6。",
        st,
        {
            "commands": [pause2_cmd, resume_failed_cmd, resume_codex_cmd],
            "snapshot": snap("resumed_codex"),
        },
        status="applied" if resume_codex_cmd.get("status") == "applied" else "info",
    )

    # 13 — Stale-write rejected log
    st = snap_state("resumed_codex", fallback={"paused": False, "epoch": _safe_int(resume_codex_cmd.get("epoch_after")) or 6})
    st["stale_rejections"] = list(stale_rejections)
    st["stale_blocked_count"] = len(st["stale_rejections"])
    st["stale_success_count"] = stale_success
    add_step(
        "stale_write_rejected",
        "control",
        "Stale-write rejection log (5/5 blocked)",
        "陈旧写入拒绝日志（5/5 拦截）",
        "All stale writes across pause, takeover and post-resume are rejected with RECHECK_E_EPOCH_STALE; zero stale writes succeed (5/5 blocked, 0 succeeded).",
        "跨暂停、接管与恢复后的全部陈旧写入均以 RECHECK_E_EPOCH_STALE 拒绝；陈旧写入成功数为 0（5/5 拦截，0 成功）。",
        st,
        {"stale_rejections": stale_rejections, "stale_write_success_count": stale_success},
        status="ok" if stale_success == 0 else "warning",
    )

    # 14 — Fork Pi branch
    st = snap_state("fork_pi", fallback={"paused": False, "epoch": _safe_int(fork_cmd.get("epoch_after")) or 1})
    st["fork"] = fork_summary
    st["branch"] = (fork_summary or {}).get("new_branch_id") or "fork-pi"
    st["harness"] = "pi"
    st["actor"] = "executor-pi"
    st["epoch"] = (fork_summary or {}).get("new_branch_epoch") or 1
    st["inject_messages_count"] = _safe_int(st.get("inject_messages_count")) or 0
    st["stale_rejections"] = list(stale_rejections)
    st["stale_blocked_count"] = len(st["stale_rejections"])
    st["stale_success_count"] = stale_success
    if fork_summary:
        inherited_budget = fork_summary.get("inherited_budget") or {}
        if inherited_budget.get("initial") is not None:
            st["control_budget"] = {
                "initial": _safe_int(inherited_budget.get("initial")) or control_budget["initial"],
                "spent": _safe_int(inherited_budget.get("spent")) or control_budget["spent"],
                "remaining": _safe_int(inherited_budget.get("remaining")) or control_budget["remaining"],
            }
        if fork_summary.get("inherited_pending_recheck_ids"):
            st["pending_recheck_ids"] = list(fork_summary["inherited_pending_recheck_ids"])
        if fork_summary.get("inherited_sealed_decision_ids"):
            st["sealed_decision_ids"] = list(fork_summary["inherited_sealed_decision_ids"])
    add_step(
        "fork_pi_branch",
        "control",
        "Fork isolated Pi branch",
        "分叉隔离的 Pi 分支",
        "Fork creates an isolated branch fork-pi (harness pi, epoch reset to 1) inheriting budget 8/10, retry count, pending rechecks [A, B] and sealed decisions without disturbing the source branch.",
        "fork 创建隔离分支 fork-pi（harness pi，epoch 重置为 1），继承预算 8/10、重试次数、待复核 [A, B] 与已封存决策，且不影响源分支。",
        st,
        {"command": fork_cmd, "snapshot": snap("fork_pi"), "fork_detail": fork_detail},
        status="applied" if fork_cmd.get("status") == "applied" else "info",
    )

    return {
        "schema_version": "recheck.p71.viz.view_a.v1",
        "description": example.get("description"),
        "claim_scope": example.get("claim_scope"),
        "kpis": {
            "claims": kpi_claims,
            "reward_exact": grade.get("reward_exact") or "1/1",
            "reward": grade.get("reward"),
            "perfect": bool(grade.get("perfect", False)),
            "budget_spent": budget_spent,
            "tool_budget": tool_budget_initial,
            "stale_blocked": len(stale_rejections),
            "stale_total": len(stale_rejections),
            "stale_success": stale_success,
        },
        "steps": steps,
    }


# ---------------------------------------------------------------------------
# View B — P5.2 real-model 5-arm experiment & attribution
# ---------------------------------------------------------------------------


def _compact_metric_entry(metric: Any) -> dict[str, Any] | None:
    if not isinstance(metric, dict):
        return None
    return {
        "value": metric.get("value"),
        "display": metric.get("display"),
        "ci_low": metric.get("ci_low"),
        "ci_high": metric.get("ci_high"),
        "is_na": bool(metric.get("is_na", False)),
        "numerator": metric.get("numerator"),
        "denominator": metric.get("denominator"),
        "kind": metric.get("kind"),
    }


def _arm_metrics_from_csv(path: Path) -> dict[str, dict[str, Any]]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return {}
    arms: dict[str, dict[str, Any]] = {}
    reader = csv.DictReader(text.splitlines())
    for row in reader:
        arm = (row.get("arm") or "").strip()
        metric = (row.get("metric") or "").strip()
        if not arm or not metric:
            continue
        entry: dict[str, Any] = {
            "harness": (row.get("harness") or "").strip() or None,
            "memory": (row.get("memory") or "").strip() or None,
            "model_id": (row.get("model_id") or "").strip() or None,
            "episode_count": _safe_int(row.get("episode_count")),
            "scenario_count": _safe_int(row.get("scenario_count")),
            "seed_count": _safe_int(row.get("seed_count")),
            "metrics": {},
        }
        is_na = str(row.get("is_na", "false")).strip().lower() in {"true", "1", "yes"}
        entry["metrics"][metric] = {
            "value": None if is_na else _safe_float(row.get("value")),
            "display": row.get("display"),
            "ci_low": None if is_na else _safe_float(row.get("ci_low")),
            "ci_high": None if is_na else _safe_float(row.get("ci_high")),
            "is_na": is_na,
            "numerator": _safe_float(row.get("numerator")),
            "denominator": _safe_float(row.get("denominator")),
            "kind": None,
        }
        arms.setdefault(arm, entry)
        if not arms[arm]["harness"] and entry["harness"]:
            arms[arm]["harness"] = entry["harness"]
        if not arms[arm]["memory"] and entry["memory"]:
            arms[arm]["memory"] = entry["memory"]
    return arms


def _arm_metrics_from_dir(p52_dir: Path, results: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if isinstance(results, dict) and isinstance(results.get("arm_metrics_summary"), dict):
        return results["arm_metrics_summary"]
    json_data = _load_json(p52_dir / "arm_metrics.json")
    if isinstance(json_data, dict):
        if isinstance(json_data.get("arm_metrics_summary"), dict):
            return json_data["arm_metrics_summary"]
        if isinstance(json_data.get("arms"), dict):
            return json_data["arms"]
    if isinstance(json_data, list):
        arms: dict[str, dict[str, Any]] = {}
        for item in json_data:
            if isinstance(item, dict) and item.get("arm"):
                arms[str(item["arm"])] = item
        if arms:
            return arms
    return _arm_metrics_from_csv(p52_dir / "arm_metrics.csv")


def _paired_from_csv(path: Path) -> list[dict[str, Any]]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    out: list[dict[str, Any]] = []
    reader = csv.DictReader(text.splitlines())
    for row in reader:
        metric = (row.get("metric") or "").strip()
        comparison_id = (row.get("comparison_id") or "").strip()
        if not metric or not comparison_id:
            continue
        is_na = str(row.get("is_na", "false")).strip().lower() in {"true", "1", "yes"}
        out.append(
            {
                "comparison_id": comparison_id,
                "factor": (row.get("factor") or "").strip(),
                "arm_a": (row.get("arm_a") or "").strip(),
                "arm_b": (row.get("arm_b") or "").strip(),
                "metric": metric,
                "arm_a_value": None if is_na else _safe_float(row.get("arm_a_value")),
                "arm_b_value": None if is_na else _safe_float(row.get("arm_b_value")),
                "diff": None if is_na else _safe_float(row.get("diff")),
                "ci_low": None if is_na else _safe_float(row.get("ci_low")),
                "ci_high": None if is_na else _safe_float(row.get("ci_high")),
                "is_na": is_na,
            }
        )
    return out


def _paired_from_dir(p52_dir: Path, results: dict[str, Any] | None) -> list[dict[str, Any]]:
    if isinstance(results, dict) and isinstance(results.get("paired_comparisons_summary"), list):
        return results["paired_comparisons_summary"]
    json_data = _load_json(p52_dir / "paired_comparisons.json")
    if isinstance(json_data, list):
        return [item for item in json_data if isinstance(item, dict)]
    if isinstance(json_data, dict):
        for key in ("comparisons", "paired_comparisons_summary", "rows"):
            if isinstance(json_data.get(key), list):
                return [item for item in json_data[key] if isinstance(item, dict)]
    return _paired_from_csv(p52_dir / "paired_comparisons.csv")


def _compact_p52_episode(record: dict[str, Any]) -> dict[str, Any]:
    outcome = record.get("outcome") if isinstance(record.get("outcome"), dict) else {}
    tokens = record.get("tokens") if isinstance(record.get("tokens"), dict) else {}
    cost = record.get("cost") if isinstance(record.get("cost"), dict) else {}
    return {
        "a": str(record.get("arm", "")),
        "s": str(record.get("scenario_id") or outcome.get("scenario_id") or ""),
        "d": str(record.get("domain") or outcome.get("domain") or ""),
        "sd": record.get("seed"),
        "ch": str(record.get("challenge", "")),
        "s1": outcome.get("stage1_score_exact"),
        "s2": outcome.get("stage2_score_exact"),
        "r": _episode_reward(outcome),
        "p": bool(outcome.get("perfect")),
        "tc": _safe_int(outcome.get("tool_calls")) or 0,
        "bs": _safe_int(outcome.get("budget_spent")) or 0,
        "tk": _safe_int(tokens.get("total_tokens")) or 0,
        "c": _safe_float(cost.get("cost_usd")) or 0.0,
        "l": _safe_float(record.get("latency_s")) or 0.0,
        "f": _episode_failures(outcome, record),
        "c1": _compact_claims(outcome.get("stage1_claims")),
        "c2": _compact_claims(outcome.get("stage2_claims")),
    }


def _compact_aux_episode(record: dict[str, Any]) -> dict[str, Any]:
    outcome = record.get("outcome") if isinstance(record.get("outcome"), dict) else {}
    intervention = record.get("intervention") if isinstance(record.get("intervention"), dict) else {}
    cost = record.get("cost") if isinstance(record.get("cost"), dict) else {}
    kind = str(record.get("auxiliary_type") or "")
    if kind == "operator_inject":
        summary = (
            f"degraded={intervention.get('degraded_mode')} "
            f"epoch {intervention.get('epoch_before')}->{intervention.get('epoch_after')} "
            f"operator_reviewed={intervention.get('operator_reviewed_field_present')}"
        )
    elif kind == "cross_harness_takeover":
        summary = (
            f"{intervention.get('type')} budget_preserved={intervention.get('budget_preserved')} "
            f"epoch {intervention.get('epoch_before')}->{intervention.get('epoch_after')}"
        )
    elif kind == "partial_external_session":
        summary = (
            f"{intervention.get('type')} observation_scope={intervention.get('observation_scope')} "
            f"full_observation={intervention.get('full_observation')}"
        )
    else:
        summary = str(intervention.get("type") or "")
    return {
        "id": str(record.get("auxiliary_id") or record.get("episode_id") or ""),
        "type": kind,
        "domain": str(record.get("domain") or outcome.get("domain") or ""),
        "scenario_id": str(record.get("scenario_id") or outcome.get("scenario_id") or ""),
        "harness": str(record.get("harness") or ""),
        "s1": outcome.get("stage1_score_exact"),
        "s2": outcome.get("stage2_score_exact"),
        "r": _episode_reward(outcome),
        "p": bool(outcome.get("perfect")),
        "tc": _safe_int(outcome.get("tool_calls")) or 0,
        "bs": _safe_int(outcome.get("budget_spent")) or 0,
        "c": _safe_float(cost.get("cost_usd")) or 0.0,
        "l": _safe_float(record.get("latency_s")) or 0.0,
        "summary": summary,
    }


def _build_view_b(p52_dir: Path) -> dict[str, Any] | None:
    if not p52_dir.is_dir():
        return None
    results = _load_json(p52_dir / "results.json")
    if not isinstance(results, dict):
        results = {}
    episodes_raw = _load_jsonl(p52_dir / "episodes.jsonl")
    auxiliary_raw = _load_jsonl(p52_dir / "auxiliary_episodes.jsonl")
    if not results and episodes_raw is None and auxiliary_raw is None:
        return None

    arm_metrics = _arm_metrics_from_dir(p52_dir, results if results else None)
    paired_raw = _paired_from_dir(p52_dir, results if results else None)
    arms_available = list(arm_metrics.keys()) if arm_metrics else []
    if not arms_available and isinstance(results.get("arms"), list):
        arms_available = [str(a.get("arm")) for a in results["arms"] if isinstance(a, dict) and a.get("arm")]
        for arm in arms_available:
            arm_metrics.setdefault(arm, {"metrics": {}})
    if not arms_available and episodes_raw:
        arms_available = sorted({str(r.get("arm")) for r in episodes_raw if r.get("arm")})
        for arm in arms_available:
            arm_metrics.setdefault(arm, {"metrics": {}})
    arm_order = _ordered_arms(arms_available, CANONICAL_P52_ARMS)

    arms_payload = []
    for arm in arm_order:
        info = arm_metrics.get(arm) if isinstance(arm_metrics.get(arm), dict) else {}
        raw_metrics = info.get("metrics") if isinstance(info.get("metrics"), dict) else {}
        compact_metrics = {}
        for metric_name in sorted(raw_metrics):
            compact = _compact_metric_entry(raw_metrics[metric_name])
            if compact is not None:
                compact_metrics[metric_name] = compact
        arms_payload.append(
            {
                "id": arm,
                "harness": info.get("harness"),
                "memory": info.get("memory"),
                "model_id": info.get("model_id"),
                "episode_count": info.get("episode_count"),
                "scenario_count": info.get("scenario_count"),
                "seed_count": info.get("seed_count"),
                "metrics": compact_metrics,
            }
        )

    paired_payload = []
    for item in paired_raw:
        if not isinstance(item, dict):
            continue
        metric = str(item.get("metric", ""))
        comparison_id = str(item.get("comparison_id", ""))
        if not metric or not comparison_id:
            continue
        paired_payload.append(
            {
                "id": comparison_id,
                "factor": item.get("factor"),
                "a": item.get("arm_a"),
                "b": item.get("arm_b"),
                "metric": metric,
                "diff": item.get("diff"),
                "lo": item.get("ci_low"),
                "hi": item.get("ci_high"),
                "va": item.get("arm_a_value"),
                "vb": item.get("arm_b_value"),
                "na": bool(item.get("is_na", False)),
            }
        )

    episodes = [_compact_p52_episode(rec) for rec in episodes_raw] if episodes_raw is not None else []

    raw_scenarios = results.get("scenarios") if isinstance(results.get("scenarios"), list) else []
    scenarios: list[dict[str, Any]] = []
    seen_scenarios: set[str] = set()
    for item in raw_scenarios:
        if not isinstance(item, dict):
            continue
        sid = str(item.get("scenario_id") or "")
        if not sid or sid in seen_scenarios:
            continue
        seen_scenarios.add(sid)
        scenarios.append(
            {
                "id": sid,
                "domain": str(item.get("domain") or ""),
                "challenge": str(item.get("challenge") or ""),
                "description": str(item.get("challenge_description") or ""),
            }
        )
    if not scenarios:
        for ep in episodes:
            sid = ep["s"]
            if sid and sid not in seen_scenarios:
                seen_scenarios.add(sid)
                scenarios.append(
                    {"id": sid, "domain": ep["d"], "challenge": ep["ch"], "description": ""}
                )
        scenarios.sort(key=lambda item: item["id"])

    auxiliary = [_compact_aux_episode(rec) for rec in auxiliary_raw] if auxiliary_raw is not None else []

    model = results.get("model") if isinstance(results.get("model"), dict) else {}
    model_spec = model.get("model_spec") if isinstance(model.get("model_spec"), dict) else {}
    model_id = model.get("model_id") or model_spec.get("model_id")
    if not model_id and episodes_raw:
        model_id = episodes_raw[0].get("model_id")
    temperature = model_spec.get("temperature")
    seeds = results.get("seeds") if isinstance(results.get("seeds"), list) else sorted(
        {ep["sd"] for ep in episodes if isinstance(ep.get("sd"), int)}
    )
    budget_block = results.get("budget_and_cost") if isinstance(results.get("budget_and_cost"), dict) else {}
    actual = budget_block.get("actual") if isinstance(budget_block.get("actual"), dict) else {}
    guard = budget_block.get("guard_status") if isinstance(budget_block.get("guard_status"), dict) else {}
    total_cost = _safe_float(actual.get("total_cost_usd"))
    hard_stop = _safe_float(guard.get("hard_stop_budget_usd"))
    blind = results.get("blind_isolation") if isinstance(results.get("blind_isolation"), dict) else {}

    return {
        "schema_version": "recheck.p71.viz.view_b.v1",
        "scope": {
            "model_id": model_id or "deepseek-flash",
            "temperature": temperature,
            "scenario_count": len(scenarios) if scenarios else _safe_int(actual.get("total_episodes_evaluated")),
            "seed_count": len(seeds),
            "seeds": seeds,
            "primary_episode_count": len(episodes),
            "auxiliary_episode_count": len(auxiliary),
            "total_cost_usd": total_cost,
            "hard_stop_usd": hard_stop,
            "blind_group_overlap": blind.get("selected_group_overlap_with_blind"),
            "blind_scenario_overlap": blind.get("selected_scenario_overlap_with_blind"),
            "eval_split": results.get("eval_split"),
            "key_mode": results.get("key_mode"),
        },
        "arms": arms_payload,
        "bar_metrics": list(P52_BAR_METRICS),
        "forest_metrics": list(P52_FOREST_METRICS),
        "comparison_order": list(P52_COMPARISON_ORDER),
        "paired": paired_payload,
        "scenarios": scenarios,
        "episodes": episodes,
        "auxiliary": auxiliary,
    }


# ---------------------------------------------------------------------------
# View C — P4.1 deterministic memory ablation (60 scenarios)
# ---------------------------------------------------------------------------


def _build_view_c(p41_dir: Path) -> dict[str, Any] | None:
    if not p41_dir.is_dir():
        return None
    results = _load_json(p41_dir / "results.json")
    if not isinstance(results, dict):
        return None
    ablation = results.get("ablation") if isinstance(results.get("ablation"), dict) else {}
    raw_arms = ablation.get("arms") if isinstance(ablation.get("arms"), dict) else {}
    if not raw_arms:
        return None
    arm_order = _ordered_arms(list(raw_arms.keys()), CANONICAL_P41_ARMS)
    arms_payload = []
    for arm in arm_order:
        metrics = raw_arms.get(arm) if isinstance(raw_arms.get(arm), dict) else {}
        arms_payload.append(
            {
                "id": arm,
                "metrics": {key: metrics.get(key) for key in P41_METRICS if key in metrics},
            }
        )
    manifest = results.get("dagmem_manifest") if isinstance(results.get("dagmem_manifest"), dict) else {}
    contract = results.get("contract") if isinstance(results.get("contract"), dict) else {}
    return {
        "schema_version": "recheck.p71.viz.view_c.v1",
        "scope": {
            "scenario_count": _safe_int(ablation.get("scenario_count")),
            "ablation_seed": ablation.get("seed"),
            "demo_seed": 42,
            "dagmem_version": manifest.get("version_output") or "dagmem 0.1.0",
            "dagmem_binary_sha256": manifest.get("binary_sha256"),
            "contract_passed": contract.get("passed"),
            "contract_check_count": contract.get("check_count"),
        },
        "metrics": list(P41_METRICS),
        "arms": arms_payload,
    }


# ---------------------------------------------------------------------------
# View D — P6.2 single-step RL loop & 350-scenario blind re-evaluation
# ---------------------------------------------------------------------------


def _compact_p62_side(record: dict[str, Any]) -> dict[str, Any]:
    outcome = record.get("outcome") if isinstance(record.get("outcome"), dict) else {}
    return {
        "r": _safe_float(record.get("final_reward")) or 0.0,
        "p": bool(outcome.get("perfect")),
        "s1": outcome.get("stage1_score_exact"),
        "s2": outcome.get("stage2_score_exact"),
        "tc": _safe_int(outcome.get("tool_calls")) or 0,
        "bs": _safe_int(outcome.get("budget_spent")) or 0,
        "cap": bool(outcome.get("false_accept_cap_applied")),
        "c1": _compact_claims(outcome.get("stage1_claims")),
        "c2": _compact_claims(outcome.get("stage2_claims")),
    }


def _build_view_d(p62_dir: Path) -> dict[str, Any] | None:
    if not p62_dir.is_dir():
        return None
    results = _load_json(p62_dir / "results.json")
    blind = _load_json(p62_dir / "blind_comparison.json")
    train_report = _load_json(p62_dir / "train_step_report.json")
    base_path = p62_dir / "eval_base_episodes.jsonl"
    step1_path = p62_dir / "eval_step1_episodes.jsonl"
    base_raw = _load_jsonl(base_path)
    step1_raw = _load_jsonl(step1_path)
    if (
        not isinstance(results, dict)
        and not isinstance(blind, dict)
        and not isinstance(train_report, dict)
        and base_raw is None
        and step1_raw is None
    ):
        return None

    results_dict = results if isinstance(results, dict) else {}
    blind_dict = blind if isinstance(blind, dict) else {}
    if not blind_dict and isinstance(results_dict.get("blind_comparison"), dict):
        blind_dict = results_dict["blind_comparison"]
    train_dict = train_report if isinstance(train_report, dict) else {}
    if not train_dict and isinstance(results_dict.get("train_step"), dict):
        train_dict = results_dict["train_step"]
    if train_dict and isinstance(results_dict.get("train_step"), dict):
        # Prefer the detailed train_step_block from results.json when the
        # standalone report lacks proof payloads.
        if not train_dict.get("proofs") and results_dict["train_step"].get("proofs"):
            train_dict = results_dict["train_step"]

    recomputed: dict[str, Any] = {"base": None, "step1": None}
    if base_path.is_file():
        recomputed["base"] = _recompute_p62_episode_pass_stats(base_path)
    if step1_path.is_file():
        recomputed["step1"] = _recompute_p62_episode_pass_stats(step1_path)
    recompute_available = isinstance(recomputed.get("base"), dict) and isinstance(recomputed.get("step1"), dict)

    def _scope_stats(side: str, scope: str) -> dict[str, Any]:
        bucket = recomputed.get(side)
        if isinstance(bucket, dict) and isinstance(bucket.get(scope), dict):
            return bucket[scope]
        return {}

    blind_metrics = blind_dict.get("metrics") if isinstance(blind_dict.get("metrics"), dict) else {}

    def _historical(scope: str, side: str, key: str) -> Any:
        block = blind_metrics.get(scope) if isinstance(blind_metrics.get(scope), dict) else {}
        side_block = block.get(side) if isinstance(block.get(side), dict) else {}
        return side_block.get(key)

    chart_metrics: dict[str, Any] = {}
    for scope in ("overall", "materials", "software"):
        base_stats = _scope_stats("base", scope)
        step_stats = _scope_stats("step1", scope)
        baseline_mean = base_stats.get("mean_reward")
        if baseline_mean is None:
            baseline_mean = _historical(scope, "base", "mean_reward")
        step_mean = step_stats.get("mean_reward")
        if step_mean is None:
            step_mean = _historical(scope, "step1", "mean_reward")
        chart_metrics[scope] = {
            "base": {
                "mean_reward": baseline_mean,
                "strict_pass_rate": base_stats.get("strict_pass_rate") if recompute_available else None,
                "false_accept_rate": _historical(scope, "base", "false_accept_rate"),
                "unnecessary_change_rate": _historical(scope, "base", "unnecessary_change_rate"),
                "decidable_coverage": _historical(scope, "base", "decidable_coverage"),
                "recheck_precision": _historical(scope, "base", "recheck_precision"),
                "recheck_recall": _historical(scope, "base", "recheck_recall"),
                "avg_tool_calls": _historical(scope, "base", "avg_tool_calls"),
            },
            "step1": {
                "mean_reward": step_mean,
                "strict_pass_rate": step_stats.get("strict_pass_rate") if recompute_available else None,
                "false_accept_rate": _historical(scope, "step1", "false_accept_rate"),
                "unnecessary_change_rate": _historical(scope, "step1", "unnecessary_change_rate"),
                "decidable_coverage": _historical(scope, "step1", "decidable_coverage"),
                "recheck_precision": _historical(scope, "step1", "recheck_precision"),
                "recheck_recall": _historical(scope, "step1", "recheck_recall"),
                "avg_tool_calls": _historical(scope, "step1", "avg_tool_calls"),
            },
            "episode_count": (
                base_stats.get("valid_episodes")
                if base_stats.get("valid_episodes") is not None
                else _historical(scope, "base", "episode_count")
            ),
        }

    overall_base = _scope_stats("base", "overall")
    overall_step = _scope_stats("step1", "overall")
    erratum = {
        "recompute_available": recompute_available,
        "valid_base": overall_base.get("valid_episodes"),
        "valid_step1": overall_step.get("valid_episodes"),
        "true_perfect_base": overall_base.get("perfect_episodes"),
        "true_perfect_step1": overall_step.get("perfect_episodes"),
        "true_strict_base": overall_base.get("strict_pass_rate") if recompute_available else None,
        "true_strict_step1": overall_step.get("strict_pass_rate") if recompute_available else None,
        "partial_base": overall_base.get("nonzero_reward_episodes"),
        "partial_step1": overall_step.get("nonzero_reward_episodes"),
        "mean_reward_base": chart_metrics["overall"]["base"]["mean_reward"],
        "mean_reward_step1": chart_metrics["overall"]["step1"]["mean_reward"],
        "unnecessary_base": chart_metrics["overall"]["base"]["unnecessary_change_rate"],
        "unnecessary_step1": chart_metrics["overall"]["step1"]["unnecessary_change_rate"],
        "historical_alias_base": _historical("overall", "base", "strict_pass_rate"),
        "historical_alias_step1": _historical("overall", "step1", "strict_pass_rate"),
    }

    # Compact combined episodes.
    base_records = base_raw or []
    step_records = step1_raw or []
    step_by_id = {
        str(rec.get("scenario_id")): rec for rec in step_records if isinstance(rec, dict) and rec.get("scenario_id")
    }
    episodes: list[dict[str, Any]] = []
    delta_counts = {
        "materials": {"improved": 0, "regressed": 0, "unchanged": 0},
        "software": {"improved": 0, "regressed": 0, "unchanged": 0},
        "overall": {"improved": 0, "regressed": 0, "unchanged": 0},
    }
    for rec in base_records:
        if not isinstance(rec, dict):
            continue
        sid = str(rec.get("scenario_id") or "")
        if not sid:
            continue
        step_rec = step_by_id.get(sid)
        side_base = _compact_p62_side(rec)
        side_step = _compact_p62_side(step_rec) if step_rec else None
        if side_step is None:
            delta = "unchanged"
        elif side_step["r"] > side_base["r"] + 1e-12:
            delta = "improved"
        elif side_step["r"] < side_base["r"] - 1e-12:
            delta = "regressed"
        else:
            delta = "unchanged"
        domain = str(rec.get("domain") or "materials")
        if domain not in ("materials", "software"):
            domain = "materials" if "material" in domain else "software" if "software" in domain else domain
        if delta in ("improved", "regressed", "unchanged"):
            delta_counts.setdefault(domain, {"improved": 0, "regressed": 0, "unchanged": 0})[delta] += 1
            delta_counts["overall"][delta] += 1
        episodes.append(
            {
                "id": sid,
                "d": domain,
                "b": side_base,
                "s": side_step,
                "delta": delta,
            }
        )

    # Prefer the recorded blind_comparison per-domain counts when available
    # (they are derived from the same episodes); fall back to our counts.
    recorded_changes = (
        blind_dict.get("episode_changes", {}).get("by_domain")
        if isinstance(blind_dict.get("episode_changes"), dict)
        else None
    )
    if isinstance(recorded_changes, dict):
        for domain in ("materials", "software"):
            block = recorded_changes.get(domain)
            if isinstance(block, dict):
                for key in ("improved", "regressed", "unchanged"):
                    value = _safe_int(block.get(f"{key}_episodes"))
                    if value is not None:
                        delta_counts[domain][key] = value
        for key in ("improved", "regressed", "unchanged"):
            delta_counts["overall"][key] = delta_counts["materials"][key] + delta_counts["software"][key]

    parameter_digests = train_dict.get("parameter_digests") if isinstance(train_dict.get("parameter_digests"), dict) else {}
    proofs_src = train_dict.get("proofs") if isinstance(train_dict.get("proofs"), dict) else {}
    alignment = proofs_src.get("logprob_position_alignment") if isinstance(proofs_src.get("logprob_position_alignment"), dict) else {}
    masked = proofs_src.get("masked_token_exclusion") if isinstance(proofs_src.get("masked_token_exclusion"), dict) else {}
    masked_structural = masked.get("structural") if isinstance(masked.get("structural"), dict) else {}
    offline = results_dict.get("offline_regrade_check") if isinstance(results_dict.get("offline_regrade_check"), dict) else {}
    offline_datasets = offline.get("datasets") if isinstance(offline.get("datasets"), dict) else {}
    offline_total = _safe_int(offline.get("total_episodes_regraded"))
    if offline_total is None and offline_datasets:
        offline_total = sum(_safe_int((block or {}).get("episode_count")) or 0 for block in offline_datasets.values() if isinstance(block, dict))
    offline_exact = sum(
        _safe_int((block or {}).get("exact_outcome_match_count")) or 0
        for block in offline_datasets.values()
        if isinstance(block, dict)
    ) if offline_datasets else None
    env = results_dict.get("environment") if isinstance(results_dict.get("environment"), dict) else {}
    gpu_meta = env.get("gpu_env_meta") if isinstance(env.get("gpu_env_meta"), dict) else {}

    proofs = {
        "grad_global_norm": train_dict.get("grad_global_norm"),
        "grad_all_finite": train_dict.get("grad_all_finite"),
        "grad_nonzero_param_count": train_dict.get("grad_nonzero_param_count"),
        "grad_total_param_count": train_dict.get("grad_total_param_count"),
        "max_steps": train_dict.get("max_steps"),
        "backend": train_dict.get("backend"),
        "model_id": train_dict.get("model_id"),
        "status": train_dict.get("status"),
        "pre_digest": parameter_digests.get("pre_update"),
        "post_digest": parameter_digests.get("post_update"),
        "reloaded_digest": parameter_digests.get("reloaded"),
        "reload_matches_post_update": parameter_digests.get("reload_matches_post_update"),
        "param_count": parameter_digests.get("param_count_post"),
        "max_abs_logprob_diff": alignment.get("max_abs_diff"),
        "alignment_tolerance": alignment.get("tolerance"),
        "alignment_passed": alignment.get("passed"),
        "masked_token_count": masked_structural.get("masked_token_count"),
        "masked_role_leak_count": masked_structural.get("masked_role_leak_count"),
        "masked_passed": masked.get("passed"),
        "offline_regrade_total": offline_total,
        "offline_regrade_exact": offline_exact,
        "offline_regrade_passed": offline.get("passed"),
        "offline_regrade_text": (
            f"{offline_exact}/{offline_total}" if offline_exact is not None and offline_total is not None else None
        ),
    }

    claim_scope = blind_dict.get("single_step_claim_scope") or "pipeline_operability_only_not_training_gain"
    honesty_notes = blind_dict.get("scientific_honesty_notes") if isinstance(blind_dict.get("scientific_honesty_notes"), list) else []
    scope_payload = {
        "claim_scope": claim_scope,
        "max_steps": _safe_int(train_dict.get("max_steps")),
        "allocated_gpu_count": _safe_int(train_dict.get("allocated_gpu_count")) or _safe_int(gpu_meta.get("allocated_gpus_for_p62")),
        "total_gpu_count": _safe_int(gpu_meta.get("host_total_gpus")),
        "host_alias": gpu_meta.get("host_alias") or "gpu-baremetal-8x3090",
        "gpu_model": gpu_meta.get("gpu_model_and_driver"),
        "distributed_world_size": _safe_int(train_dict.get("distributed_world_size")),
        "backend": train_dict.get("backend"),
        "model_id": train_dict.get("model_id"),
        "admitted_groups": _safe_int(train_dict.get("admitted_groups_scanned")),
        "zero_variance_groups": _safe_int(train_dict.get("zero_variance_group_count")),
        "blind_scenario_count": _safe_int(
            (blind_dict.get("blind_slice") or {}).get("scenario_count") if isinstance(blind_dict.get("blind_slice"), dict) else None
        ),
        "domain_counts": (
            (blind_dict.get("blind_slice") or {}).get("domain_counts")
            if isinstance(blind_dict.get("blind_slice"), dict)
            else None
        ),
    }

    return {
        "schema_version": "recheck.p71.viz.view_d.v1",
        "scope": scope_payload,
        "honesty_notes": [str(note) for note in honesty_notes],
        "recomputed": recomputed,
        "recompute_available": recompute_available,
        "erratum": erratum,
        "chart_metrics": chart_metrics,
        "delta": delta_counts,
        "proofs": proofs,
        "episodes": episodes,
    }


# ---------------------------------------------------------------------------
# HTML assembly
# ---------------------------------------------------------------------------


CANONICAL_Q_ARMS = ("bare", "flat_log", "dagmem", "full_stack")

_VIZ_STATIC_TEXT: dict[str, dict[str, str]] = {
    "skip": {"en": "Skip to content", "zh": "跳至正文"},
    "nav_aria": {"en": "Report sections", "zh": "报告章节"},
    "nav_tasks": {"en": "1. Tasks", "zh": "1. 任务机制"},
    "nav_handoff": {"en": "2. Handoff", "zh": "2. 跨框架接续"},
    "nav_ablation": {"en": "3. Ablation", "zh": "3. 四臂消融"},
    "nav_rl": {"en": "4. RL Diagnostic", "zh": "4. RL 诊断"},
    "nav_appendix": {"en": "Appendix", "zh": "附录"},
    "lang_aria": {"en": "Display language", "zh": "界面语言"},
    "theme_aria": {"en": "Theme", "zh": "主题"},
    "theme_auto": {"en": "Auto", "zh": "自动"},
    "theme_light": {"en": "Light", "zh": "浅色"},
    "theme_dark": {"en": "Dark", "zh": "深色"},
    "eyebrow": {"en": "Technical report · offline interactive", "zh": "技术报告 · 离线交互"},
    "heading_tasks": {"en": "Two concrete tasks", "zh": "两个具体任务示例"},
    "intro_tasks": {
        "en": "Each task seals an initial judgment before an upstream report or code change arrives. Under a hard tool budget, the agent has to recheck only the affected items, confirm changed items that remain valid with new evidence, and leave unaffected items unchanged.",
        "zh": "每个任务先封存初始判断，随后上游报告或代码发生变更。在硬工具预算下，智能体必须只复核受影响项，用新证据确认变更后仍成立的项目，并保持未受影响项不变。",
    },
    "heading_handoff": {"en": "Cross-harness handoff and lease protection", "zh": "跨框架接续与租约防写回放"},
    "intro_handoff": {
        "en": "The replay follows ownership transfer across three harnesses and one control plane. It shows how lease epochs, budget, pending rechecks and a portable handoff bundle are preserved while stale writers are rejected.",
        "zh": "该回放展示三个 harness 与一个控制面之间的所有权移交：租约 epoch、预算、待复核集合与可移植交接包在移交中保持不变，同时陈旧写入被拒绝。",
    },
    "heading_ablation": {"en": "Controlled ablation: Verifiers + SURE + dagmem", "zh": "受控消融：Verifiers + SURE + dagmem"},
    "intro_ablation": {
        "en": "A controlled four-arm comparison isolates the contribution of the memory layer and the verification stack. Every chart, interval and per-task record below is rendered from the embedded dataset.",
        "zh": "受控四臂实验分别隔离记忆层与验证栈的贡献。下方所有图表、置信区间与逐题记录均由内嵌数据动态渲染。",
    },
    "heading_rl": {"en": "Single-step RL pipeline diagnostic", "zh": "单步 RL 链路诊断"},
    "intro_rl": {
        "en": "This single-step run checks that training admission, parameter update, checkpoint reload and blind re-scoring execute end to end; it does not establish a training gain.",
        "zh": "该单步实验用于验证训练准入、参数更新、checkpoint 重载与盲测复评分闭环可运行，不构成训练增益证明。",
    },
    "appendix_summary": {"en": "Technical Appendix — full datasets and provenance", "zh": "技术附录 — 完整数据与溯源"},
    "appendix_tablist_aria": {"en": "Appendix datasets", "zh": "附录数据集"},
    "app_tab_q": {"en": "Qwen2.5-7B 4-arm ablation (48 × 4)", "zh": "Qwen2.5-7B 四臂消融（48 × 4）"},
    "app_tab_b": {"en": "deepseek-flash cross-harness", "zh": "deepseek-flash 跨框架"},
    "app_tab_c": {"en": "Deterministic memory ablation", "zh": "确定性记忆消融"},
    "app_tab_d": {"en": "Single-step RL diagnostic", "zh": "单步 RL 诊断"},
    "footer": {
        "en": "Offline single-file report. No external resources; embedded data is sanitized and leak-scanned.",
        "zh": "离线单文件报告 · 零外部资源 · 内嵌数据已脱敏并通过泄漏扫描。",
    },
}


def _compact_q_claims(claims: Any) -> list[str]:
    """Encode Stage-2 claim rows compactly as ``id|submitted|gold|vc|ec|fa``."""

    out: list[str] = []
    if not isinstance(claims, list):
        return out
    for claim in claims:
        if not isinstance(claim, dict):
            continue
        submitted = claim.get("submitted_verdict")
        sub_text = "-" if submitted is None else str(submitted)
        out.append(
            "|".join(
                [
                    str(claim.get("claim_id", "")),
                    sub_text,
                    str(claim.get("gold_verdict", "")),
                    "1" if bool(claim.get("verdict_correct")) else "0",
                    "1" if bool(claim.get("evidence_correct")) else "0",
                    "1" if bool(claim.get("false_accept")) else "0",
                ]
            )
        )
    return out


def _compact_q_arm(record: dict[str, Any]) -> dict[str, Any]:
    outcome = record.get("outcome") if isinstance(record.get("outcome"), dict) else {}
    budget_violations = outcome.get("budget_violations")
    if budget_violations is None:
        budget_violations = record.get("budget_violations")
    reward = _safe_float(record.get("final_reward"))
    if reward is None:
        reward = (
            _exact_score(outcome.get("stage1_score_exact"))
            + _exact_score(outcome.get("stage2_score_exact"))
        ) / 2.0
    return {
        "reward": reward,
        "stage2_score_exact": str(outcome.get("stage2_score_exact", record.get("stage2_score_exact", ""))),
        "perfect": bool(outcome.get("perfect")),
        "tool_calls": _safe_int(outcome.get("tool_calls")) or 0,
        "budget_violations": _safe_int(budget_violations) or 0,
        "false_accept_cap": bool(outcome.get("false_accept_cap_applied")),
        "dagmem_cli_calls": _safe_int(record.get("dagmem_cli_calls")) or 0,
        "total_tokens": _safe_int(record.get("total_tokens")) or 0,
        "recheck_set": list(outcome.get("model_recheck_set") or []),
        "gold_recheck_set": list(outcome.get("gold_recheck_set") or []),
        "stage2_claims_summary": _compact_q_claims(outcome.get("stage2_claims")),
    }


def _build_view_q(ablation_dir: Path | None) -> dict[str, Any] | None:
    """Build the compact open-model 4-arm ablation view from summary + episodes."""

    if ablation_dir is None:
        return None
    directory = Path(ablation_dir)
    summary = _load_json(directory / "summary.json")
    if not isinstance(summary, dict):
        return None
    records = _load_jsonl(directory / "episodes.jsonl") or []
    grouped: dict[str, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        arm = str(record.get("arm", ""))
        if arm not in CANONICAL_Q_ARMS:
            continue
        scenario_id = record.get("scenario_id")
        if not isinstance(scenario_id, str) or not scenario_id:
            continue
        outcome = record.get("outcome") if isinstance(record.get("outcome"), dict) else {}
        entry = grouped.get(scenario_id)
        if entry is None:
            entry = {
                "id": scenario_id,
                "domain": str(record.get("domain") or outcome.get("domain") or ""),
                "stage1_score_exact": str(outcome.get("stage1_score_exact", record.get("stage1_score_exact", ""))),
                "excluded": bool(outcome.get("excluded_from_model_error")),
                "arms": {},
            }
            grouped[scenario_id] = entry
        entry["arms"][arm] = _compact_q_arm(record)
    episodes: list[dict[str, Any]] = []
    for scenario_id in sorted(grouped):
        entry = grouped[scenario_id]
        ordered = {arm: entry["arms"][arm] for arm in CANONICAL_Q_ARMS if arm in entry["arms"]}
        episodes.append(
            {
                "id": entry["id"],
                "domain": entry["domain"],
                "stage1_score_exact": entry["stage1_score_exact"],
                "excluded": entry["excluded"],
                "arms": ordered,
            }
        )
    summary_arms = summary.get("arms")
    if isinstance(summary_arms, list):
        arms = [str(arm) for arm in summary_arms if str(arm) in CANONICAL_Q_ARMS]
        if not arms:
            arms = list(CANONICAL_Q_ARMS)
    else:
        arms = list(CANONICAL_Q_ARMS)
    arm_metrics = summary.get("arm_metrics") if isinstance(summary.get("arm_metrics"), dict) else {}
    paired = summary.get("paired_contrasts") if isinstance(summary.get("paired_contrasts"), list) else []
    domain_paired = (
        summary.get("domain_paired_contrasts")
        if isinstance(summary.get("domain_paired_contrasts"), list)
        else []
    )
    binaries = summary.get("binaries") if isinstance(summary.get("binaries"), dict) else {}
    return {
        "schema_version": "recheck.p71.viz.view_q.v1",
        "model_id": str(summary.get("model_id", "")),
        "subset": str(summary.get("subset", "")),
        "scenario_count": _safe_int(summary.get("scenario_count")) or 0,
        "total_episodes": _safe_int(summary.get("total_episodes")) or 0,
        "gpu_count": _safe_int(summary.get("gpu_count")) or 0,
        "inference_api_cost_usd": _safe_float(summary.get("inference_api_cost_usd")) or 0.0,
        "regrade_all_matched": bool(summary.get("regrade_all_matched")),
        "public_blind_overlap": _safe_int(summary.get("public_blind_overlap")) or 0,
        "formal_blind_overlap": _safe_int(summary.get("formal_blind_overlap")) or 0,
        "selection_rule": str(summary.get("selection_rule", "")),
        "binaries": binaries,
        "arms": arms,
        "arm_metrics": arm_metrics,
        "paired_contrasts": paired,
        "domain_paired_contrasts": domain_paired,
        "episodes": episodes,
    }


def _resolve_demo_example(
    evidence_dir: Path | None,
    demo_json: Path | None,
) -> tuple[dict[str, Any], str]:
    """Load the task replay example, falling back to the offline demo."""

    candidates: list[Path] = []
    if demo_json is not None:
        candidates.append(demo_json)
    elif evidence_dir is not None:
        candidates.extend(
            [
                evidence_dir / "P7.1" / "02" / "sanitized_example.json",
                evidence_dir / "P7.1" / "01" / "sanitized_example.json",
            ]
        )
    for candidate in candidates:
        data = _load_json(candidate)
        if isinstance(data, dict):
            return data, "file"
    from recheck.delivery.repro_demo import run_repro_demo

    with tempfile.TemporaryDirectory(prefix="recheck-viz-demo-") as temp_dir:
        run_repro_demo(Path(temp_dir))
        data = _load_json(Path(temp_dir) / "sanitized_example.json")
    if not isinstance(data, dict):
        raise RuntimeError("offline repro demo did not produce sanitized_example.json")
    return data, "repro_demo"


def _build_html(
    payload_json: str,
    *,
    lang: str,
    title: str,
    views_available: list[str],
) -> str:
    lang_code = "zh" if lang == "zh" else "en"

    def T(key: str) -> str:
        return _VIZ_STATIC_TEXT[key][lang_code]

    tab_defs = [
        ("Q", "q", "app_tab_q"),
        ("B", "b", "app_tab_b"),
        ("C", "c", "app_tab_c"),
        ("D", "d", "app_tab_d"),
    ]
    available = [view for view in ("Q", "B", "C", "D") if view in views_available]
    active = available[0] if available else "Q"
    tabs_html: list[str] = []
    panels_html: list[str] = []
    for view, lower, key in tab_defs:
        is_available = view in available
        selected = "true" if view == active else "false"
        tabindex = "0" if view == active else "-1"
        hidden_attr = "" if is_available else " hidden"
        tabs_html.append(
            f'<button type="button" role="tab" id="appendix-tab-{lower}" '
            f'aria-controls="appendix-panel-{lower}" '
            f'aria-selected="{selected}" tabindex="{tabindex}" '
            f'data-appendix-view="{view}" class="appendix-tab"{hidden_attr}>'
            f'<span data-i18n="{key}">{_escape_html(T(key))}</span></button>'
        )
        panel_hidden = "" if (is_available and view == active) else ' hidden="until-found"'
        panels_html.append(
            f'<section role="tabpanel" id="appendix-panel-{lower}" '
            f'aria-labelledby="appendix-tab-{lower}" tabindex="0" class="appendix-panel"{panel_hidden}>'
            f'<div class="panel-inner" id="appendix-panel-{lower}-inner"></div></section>'
        )
    html = _HTML_TEMPLATE
    replacements = {
        "__HTML_LANG__": "zh-CN" if lang_code == "zh" else "en",
        "__LANG_CODE__": lang_code,
        "__TITLE__": _escape_html(title),
        "__HEADER_TITLE__": _escape_html(title),
        "__SKIP_LINK__": _escape_html(T("skip")),
        "__NAV_ARIA__": _escape_html(T("nav_aria")),
        "__NAV_TASKS__": _escape_html(T("nav_tasks")),
        "__NAV_HANDOFF__": _escape_html(T("nav_handoff")),
        "__NAV_ABLATION__": _escape_html(T("nav_ablation")),
        "__NAV_RL__": _escape_html(T("nav_rl")),
        "__NAV_APPENDIX__": _escape_html(T("nav_appendix")),
        "__LANG_ARIA__": _escape_html(T("lang_aria")),
        "__EN_PRESSED__": "true" if lang_code == "en" else "false",
        "__ZH_PRESSED__": "true" if lang_code == "zh" else "false",
        "__THEME_ARIA__": _escape_html(T("theme_aria")),
        "__THEME_AUTO__": _escape_html(T("theme_auto")),
        "__THEME_LIGHT__": _escape_html(T("theme_light")),
        "__THEME_DARK__": _escape_html(T("theme_dark")),
        "__EYEBROW__": _escape_html(T("eyebrow")),
        "__HEADING_TASKS__": _escape_html(T("heading_tasks")),
        "__INTRO_TASKS__": _escape_html(T("intro_tasks")),
        "__HEADING_HANDOFF__": _escape_html(T("heading_handoff")),
        "__INTRO_HANDOFF__": _escape_html(T("intro_handoff")),
        "__HEADING_ABLATION__": _escape_html(T("heading_ablation")),
        "__INTRO_ABLATION__": _escape_html(T("intro_ablation")),
        "__HEADING_RL__": _escape_html(T("heading_rl")),
        "__INTRO_RL__": _escape_html(T("intro_rl")),
        "__APPENDIX_SUMMARY__": _escape_html(T("appendix_summary")),
        "__APPENDIX_TABLIST_ARIA__": _escape_html(T("appendix_tablist_aria")),
        "__APPENDIX_TABS__": "\n        ".join(tabs_html),
        "__APPENDIX_PANELS__": "\n        ".join(panels_html),
        "__FOOTER__": _escape_html(T("footer")),
        "__CSS__": _CSS,
        "__RECHECK_DATA__": payload_json,
        "__RECHECK_JS__": _JS,
    }
    for needle, value in replacements.items():
        html = html.replace(needle, value)
    return html


def generate_viz(
    out_path: Path | str,
    *,
    evidence_dir: Path | str | None = None,
    demo_json: Path | str | None = None,
    p41_dir: Path | str | None = None,
    p52_dir: Path | str | None = None,
    p62_dir: Path | str | None = None,
    ablation_dir: Path | str | None = None,
    lang: str = "en",
    title: str | None = None,
) -> dict[str, Any]:
    """Generate the single-file offline interactive narrative HTML report."""

    out = Path(out_path)
    lang_code = "zh" if str(lang).lower().startswith("zh") else "en"
    evidence = Path(evidence_dir) if evidence_dir is not None else None
    demo_path = Path(demo_json) if demo_json is not None else None
    p41 = Path(p41_dir) if p41_dir is not None else (evidence / "P4.1" / "02" if evidence else None)
    p52 = Path(p52_dir) if p52_dir is not None else (evidence / "P5.2" / "02" if evidence else None)
    p62 = Path(p62_dir) if p62_dir is not None else (evidence / "P6.2" / "01" if evidence else None)
    if ablation_dir is not None:
        ablation = Path(ablation_dir)
    elif evidence is not None:
        ablation = evidence / "ablation_qwen7b_4arm"
    else:
        ablation = None

    example, demo_source = _resolve_demo_example(evidence, demo_path)
    view_a = _build_view_a(example)
    view_b = _build_view_b(p52) if p52 is not None else None
    view_c = _build_view_c(p41) if p41 is not None else None
    view_d = _build_view_d(p62) if p62 is not None else None
    view_q = _build_view_q(ablation) if ablation is not None else None

    views = {"A": view_a, "B": view_b, "C": view_c, "D": view_d, "Q": view_q}
    views_available = [key for key in VIEW_IDS if views[key] is not None]
    resolved_title = title or (DEFAULT_TITLE_ZH if lang_code == "zh" else DEFAULT_TITLE)
    payload = {
        "schema_version": VIZ_SCHEMA_VERSION,
        "default_lang": lang_code,
        "title": resolved_title,
        "demo_source": demo_source,
        "views_available": views_available,
        "views": views,
    }
    sanitized_payload = sanitize_obj(payload)
    payload_json = _escape_json_for_script(sanitized_payload)
    html = _build_html(
        payload_json,
        lang=lang_code,
        title=resolved_title,
        views_available=views_available,
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = html.encode("utf-8")
    out.write_bytes(raw_bytes)

    leak = run_leak_scan([out], root=out.parent)
    leak_count = int(leak.get("leak_count", 0))
    if leak_count != 0:
        raise RuntimeError(f"viz leak scan failed closed with leak_count={leak_count}")

    digest = sha256_hex(raw_bytes)
    return {
        "ok": True,
        "views_available": views_available,
        "sha256": digest,
        "size_bytes": len(raw_bytes),
        "leak_count": leak_count,
        "default_lang": lang_code,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="recheck viz",
        description=(
            "Generate a self-contained offline interactive narrative HTML report of the Recheck "
            "two-stage tasks, cross-harness handoff replay, open-model four-arm ablation, "
            "deepseek-flash comparison, memory ablation and single-step RL diagnostic."
        ),
    )
    parser.add_argument("--out", type=Path, required=True, help="Output path for the standalone HTML report.")
    parser.add_argument(
        "--evidence-dir",
        type=Path,
        default=None,
        help="Root evidence directory (auto-discovers P7.1/02, P5.2/02, P4.1/02, P6.2/01 and ablation_qwen7b_4arm).",
    )
    parser.add_argument(
        "--demo-json",
        type=Path,
        default=None,
        help="Explicit sanitized_example.json path (overrides auto-discovery; runs the offline demo if absent).",
    )
    parser.add_argument("--p41-dir", type=Path, default=None, help="Override P4.1 directory containing results.json.")
    parser.add_argument("--p52-dir", type=Path, default=None, help="Override P5.2 experiment/p52_analysis output directory.")
    parser.add_argument("--p62-dir", type=Path, default=None, help="Override P6.2 training.rl_loop output directory.")
    parser.add_argument(
        "--ablation-dir",
        type=Path,
        default=None,
        help="Explicit open-model 4-arm ablation directory containing summary.json and episodes.jsonl.",
    )
    parser.add_argument("--lang", choices=("en", "zh"), default="en", help="Initial display language (default: en).")
    parser.add_argument("--title", default=None, help="Custom HTML title and header title.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        summary = generate_viz(
            args.out,
            evidence_dir=args.evidence_dir,
            demo_json=args.demo_json,
            p41_dir=args.p41_dir,
            p52_dir=args.p52_dir,
            p62_dir=args.p62_dir,
            ablation_dir=args.ablation_dir,
            lang=args.lang,
            title=args.title,
        )
    except Exception as exc:  # fail closed with a sanitized error payload
        from recheck.delivery.sanitize import sanitize_text

        print(
            json.dumps(
                {"ok": False, "error": sanitize_text(str(exc)), "error_type": type(exc).__name__},
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return 1
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    return 0


# ---------------------------------------------------------------------------
# Static assets (inline CSS / HTML shell / inline JavaScript)

_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="__HTML_LANG__" data-lang="__LANG_CODE__">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light dark">
  <title>__TITLE__</title>
  <style>
__CSS__
  </style>
</head>
<body>
  <a class="skip-link" href="#main" data-i18n="skip">__SKIP_LINK__</a>
  <header class="topbar">
    <div class="topbar-inner">
      <a class="brand" href="#top">Recheck</a>
      <nav class="section-nav" aria-label="__NAV_ARIA__">
        <a href="#section-tasks">__NAV_TASKS__</a>
        <a href="#section-handoff">__NAV_HANDOFF__</a>
        <a href="#section-ablation">__NAV_ABLATION__</a>
        <a href="#section-rl">__NAV_RL__</a>
        <a href="#technical-appendix" class="nav-appendix">__NAV_APPENDIX__</a>
      </nav>
      <div class="controls">
        <div class="segmented" id="lang-group" role="group" aria-label="__LANG_ARIA__">
          <button type="button" id="lang-en" data-lang-target="en" aria-pressed="__EN_PRESSED__">EN</button>
          <button type="button" id="lang-zh" data-lang-target="zh" aria-pressed="__ZH_PRESSED__">中文</button>
        </div>
        <div class="segmented" id="theme-group" role="group" aria-label="__THEME_ARIA__">
          <button type="button" data-theme-target="auto" aria-pressed="true" data-i18n="theme_auto">__THEME_AUTO__</button>
          <button type="button" data-theme-target="light" aria-pressed="false" data-i18n="theme_light">__THEME_LIGHT__</button>
          <button type="button" data-theme-target="dark" aria-pressed="false" data-i18n="theme_dark">__THEME_DARK__</button>
        </div>
      </div>
    </div>
  </header>
  <main id="main" class="page">
    <header class="report-header" id="top">
      <p class="eyebrow" data-i18n="eyebrow">__EYEBROW__</p>
      <h1 id="page-title">__HEADER_TITLE__</h1>
      <p class="lede" id="header-lede"></p>
      <div id="header-conclusions" class="conclusions-section"></div>
      <div id="header-integration" class="integration-section"></div>
    </header>

    <section class="narrative-section" id="section-tasks" aria-labelledby="heading-tasks">
      <div class="section-head">
        <span class="section-num" aria-hidden="true">1</span>
        <h2 id="heading-tasks" data-i18n="heading_tasks">__HEADING_TASKS__</h2>
      </div>
      <p class="section-intro" data-i18n="intro_tasks">__INTRO_TASKS__</p>
      <div id="materials-task-host" class="stack"></div>
      <div id="software-task-host" class="stack"></div>
    </section>

    <section class="narrative-section" id="section-handoff" aria-labelledby="heading-handoff">
      <div class="section-head">
        <span class="section-num" aria-hidden="true">2</span>
        <h2 id="heading-handoff" data-i18n="heading_handoff">__HEADING_HANDOFF__</h2>
      </div>
      <p class="section-intro" data-i18n="intro_handoff">__INTRO_HANDOFF__</p>
      <div id="handoff-host"></div>
    </section>

    <section class="narrative-section" id="section-ablation" aria-labelledby="heading-ablation">
      <div class="section-head">
        <span class="section-num" aria-hidden="true">3</span>
        <h2 id="heading-ablation" data-i18n="heading_ablation">__HEADING_ABLATION__</h2>
      </div>
      <p class="section-intro" data-i18n="intro_ablation">__INTRO_ABLATION__</p>
      <div id="ablation-host" class="stack"></div>
    </section>

    <section class="narrative-section" id="section-rl" aria-labelledby="heading-rl">
      <div class="section-head">
        <span class="section-num" aria-hidden="true">4</span>
        <h2 id="heading-rl" data-i18n="heading_rl">__HEADING_RL__</h2>
      </div>
      <p class="section-intro" data-i18n="intro_rl">__INTRO_RL__</p>
      <div id="rl-host" class="stack"></div>
    </section>

    <details id="technical-appendix" class="appendix">
      <summary data-i18n="appendix_summary">__APPENDIX_SUMMARY__</summary>
      <div class="appendix-body">
        <p id="appendix-provenance" class="provenance"></p>
        <div role="tablist" aria-label="__APPENDIX_TABLIST_ARIA__" id="appendix-tablist" class="appendix-tablist">
__APPENDIX_TABS__
        </div>
__APPENDIX_PANELS__
        <p id="appendix-empty" class="muted" hidden></p>
      </div>
    </details>
  </main>
  <footer class="site-footer">
    <span data-i18n="footer">__FOOTER__</span>
  </footer>
  <script id="recheck-viz-data" type="application/json">__RECHECK_DATA__</script>
  <script>
__RECHECK_JS__
  </script>
</body>
</html>
"""

_CSS = r""":root {
  color-scheme: light dark;
  --font-sans: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --font-mono: ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace;
  --bg: light-dark(#fafaf8, #12151a);
  --surface: light-dark(#ffffff, #1a1f27);
  --surface-2: light-dark(#f3f2ed, #202630);
  --surface-3: light-dark(#ebe9e2, #27303c);
  --ink: light-dark(#1a1d21, #e8ecf2);
  --ink-muted: light-dark(#525b66, #aab4c0);
  --ink-faint: light-dark(#737c87, #8c97a6);
  --border: light-dark(#dcd9d0, #303845);
  --border-strong: light-dark(#c4c0b5, #3d4757);
  --accent: light-dark(#1f5f8b, #7db8e3);
  --accent-strong: light-dark(#17496b, #a7d3f2);
  --accent-soft: light-dark(#e5eff6, #1d3141);
  --ok: light-dark(#1c6b4a, #7bd3a8);
  --ok-soft: light-dark(#e3f2ea, #1b3228);
  --warn: light-dark(#8a5a00, #e8bd76);
  --warn-soft: light-dark(#f8eed8, #372b16);
  --danger: light-dark(#9b2c2c, #f1a2a2);
  --danger-soft: light-dark(#f7e2e2, #3b2020);
  --neutral-bar: light-dark(#8a95a3, #8793a3);
  --arm-bare: light-dark(#8a95a3, #8d98a8);
  --arm-flat-log: light-dark(#b07d2a, #d7a85f);
  --arm-dagmem: light-dark(#2f7d78, #6cc2bb);
  --arm-full-stack: light-dark(#2f669e, #7fb3e0);
  --revise: light-dark(#a36a12, #e0ad62);
  --confirm: light-dark(#2f669e, #7fb3e0);
  --keep: light-dark(#2c7a5b, #74c7a2);
  --shadow: none;
  --radius: 10px;
  --radius-sm: 6px;
  --page-max: 1040px;
  --measure: 74ch;
}

:root[data-theme="light"] {
  color-scheme: light;
}

:root[data-theme="dark"] {
  color-scheme: dark;
}

@media (prefers-color-scheme: dark) {
  :root:not([data-theme]) {
    color-scheme: dark;
  }
}

* {
  box-sizing: border-box;
}

html {
  scroll-behavior: smooth;
  scroll-padding-top: 84px;
}

body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: var(--font-sans);
  font-size: 16px;
  line-height: 1.65;
  -webkit-font-smoothing: antialiased;
  text-rendering: optimizeLegibility;
}

a {
  color: var(--accent);
  text-underline-offset: 3px;
}

a:hover {
  color: var(--accent-strong);
}

code,
pre,
.mono {
  font-family: var(--font-mono);
  font-size: 0.9em;
}

.num {
  font-variant-numeric: tabular-nums;
  font-feature-settings: "tnum" 1;
}

.skip-link {
  position: absolute;
  left: 12px;
  top: -48px;
  z-index: 50;
  padding: 8px 12px;
  border-radius: var(--radius-sm);
  background: var(--surface);
  border: 1px solid var(--border-strong);
  color: var(--ink);
  text-decoration: none;
}

.skip-link:focus {
  top: 10px;
}

.topbar {
  position: sticky;
  top: 0;
  z-index: 20;
  background: color-mix(in srgb, var(--bg) 92%, transparent);
  backdrop-filter: blur(8px);
  border-bottom: 1px solid var(--border);
}

.topbar-inner {
  max-width: 1040px;
  margin: 0 auto;
  padding: 10px 24px;
  display: flex;
  align-items: center;
  gap: 18px;
  flex-wrap: wrap;
}

.brand {
  font-weight: 700;
  letter-spacing: 0.01em;
  color: var(--ink);
  text-decoration: none;
  font-size: 0.98rem;
}

.section-nav {
  display: flex;
  align-items: center;
  gap: 14px;
  flex: 1 1 auto;
  flex-wrap: wrap;
}

.section-nav a {
  color: var(--ink-muted);
  text-decoration: none;
  font-size: 0.86rem;
  padding: 4px 2px;
  border-bottom: 2px solid transparent;
}

.section-nav a:hover,
.section-nav a:focus-visible {
  color: var(--ink);
  border-bottom-color: var(--accent);
  outline: none;
}

.controls {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}

.segmented {
  display: inline-flex;
  border: 1px solid var(--border);
  border-radius: 999px;
  padding: 2px;
  background: var(--surface);
}

.segmented button {
  appearance: none;
  border: 0;
  background: transparent;
  color: var(--ink-muted);
  font: inherit;
  font-size: 0.78rem;
  padding: 4px 10px;
  border-radius: 999px;
  cursor: pointer;
  line-height: 1.4;
}

.segmented button[aria-pressed="true"] {
  background: var(--accent-soft);
  color: var(--accent-strong);
  font-weight: 600;
}

.segmented button:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}

.page {
  max-width: 1040px;
  margin: 0 auto;
  padding: 0 24px 80px;
}

.report-header {
  padding: 56px 0 28px;
  border-bottom: 1px solid var(--border);
}

.eyebrow {
  margin: 0 0 12px;
  color: var(--ink-faint);
  font-size: 0.78rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}

h1 {
  margin: 0 0 18px;
  font-size: clamp(1.75rem, 1.2rem + 2vw, 2.55rem);
  line-height: 1.18;
  letter-spacing: -0.015em;
  font-weight: 700;
}

.lede {
  margin: 0;
  max-width: var(--measure);
  color: var(--ink-muted);
  font-size: 1.05rem;
  line-height: 1.7;
}

.conclusions-section,
.integration-section {
  margin-top: 28px;
}

.conclusions-section > h2,
.integration-section > h2 {
  margin: 0 0 12px;
  font-size: 1.12rem;
  font-weight: 650;
  color: var(--ink);
}

.conclusions-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 14px;
}

.integration-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 14px;
}

.conclusion-card {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 16px 18px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
}

.conclusion-num {
  font-family: var(--font-mono);
  font-size: 0.78rem;
  font-weight: 600;
  letter-spacing: 0.04em;
  color: var(--accent);
}

.conclusion-title {
  margin: 0;
  font-size: 0.98rem;
  line-height: 1.4;
  font-weight: 650;
  color: var(--ink);
}

.conclusion-body {
  margin: 0;
  font-size: 0.9rem;
  line-height: 1.65;
  color: var(--ink-muted);
}

@media (max-width: 720px) {
  .conclusions-grid,
  .integration-grid {
    grid-template-columns: 1fr;
  }
}

.narrative-section {
  padding: 48px 0 8px;
  border-bottom: 1px solid var(--border);
}

.narrative-section:last-of-type {
  border-bottom: 0;
}

.section-head {
  display: flex;
  align-items: baseline;
  gap: 12px;
  margin-bottom: 12px;
}

.section-num {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 26px;
  height: 26px;
  border-radius: 50%;
  border: 1px solid var(--border-strong);
  color: var(--ink-muted);
  font-size: 0.78rem;
  font-weight: 600;
  flex: 0 0 auto;
  transform: translateY(-2px);
}

h2 {
  margin: 0;
  font-size: clamp(1.3rem, 1.1rem + 0.8vw, 1.65rem);
  line-height: 1.28;
  letter-spacing: -0.01em;
  font-weight: 650;
}

h3 {
  margin: 0 0 10px;
  font-size: 1.08rem;
  line-height: 1.35;
  font-weight: 650;
}

h4 {
  margin: 0 0 8px;
  font-size: 0.96rem;
  line-height: 1.4;
  font-weight: 650;
}

.section-intro {
  margin: 0 0 26px;
  max-width: var(--measure);
  color: var(--ink-muted);
}

p {
  margin: 0 0 12px;
}

p:last-child {
  margin-bottom: 0;
}

.muted {
  color: var(--ink-muted);
}

.note-small,
.note {
  font-size: 0.85rem;
  color: var(--ink-muted);
  line-height: 1.55;
}

.stack {
  display: flex;
  flex-direction: column;
  gap: 18px;
}

.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 22px 24px;
}

.card + .card {
  margin-top: 18px;
}

.subcard {
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  padding: 16px 18px;
}

.card-head,
.row-between {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
}

.badge {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 2px 9px;
  border-radius: 999px;
  font-size: 0.76rem;
  line-height: 1.5;
  font-weight: 600;
  border: 1px solid transparent;
  white-space: nowrap;
}

.badge-ok {
  color: var(--ok);
  background: var(--ok-soft);
  border-color: color-mix(in srgb, var(--ok) 25%, transparent);
}

.badge-warn {
  color: var(--warn);
  background: var(--warn-soft);
  border-color: color-mix(in srgb, var(--warn) 28%, transparent);
}

.badge-danger {
  color: var(--danger);
  background: var(--danger-soft);
  border-color: color-mix(in srgb, var(--danger) 28%, transparent);
}

.badge-accent {
  color: var(--accent-strong);
  background: var(--accent-soft);
  border-color: color-mix(in srgb, var(--accent) 28%, transparent);
}

.badge-muted {
  color: var(--ink-muted);
  background: var(--surface-2);
  border-color: var(--border);
}

.btn {
  appearance: none;
  font: inherit;
  font-size: 0.85rem;
  padding: 7px 13px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-strong);
  background: var(--surface);
  color: var(--ink);
  cursor: pointer;
  line-height: 1.35;
}

.btn:hover:not(:disabled) {
  background: var(--surface-2);
}

.btn:focus-visible,
select:focus-visible,
input:focus-visible,
summary:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}

.btn:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}

.btn-primary {
  background: var(--accent-soft);
  border-color: color-mix(in srgb, var(--accent) 50%, var(--border));
  color: var(--accent-strong);
  font-weight: 600;
}

.btn-active {
  background: var(--accent-soft);
  border-color: var(--accent);
  color: var(--accent-strong);
  font-weight: 600;
}

.button-row,
.controls-row,
.filter-row,
.selector-row {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.controls-row .note-small {
  margin-left: 6px;
}

.stage-switch {
  display: inline-flex;
  gap: 8px;
  flex-wrap: wrap;
  margin: 4px 0 16px;
}

.control-group {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.control-label {
  font-size: 0.82rem;
  color: var(--ink-muted);
  font-weight: 600;
}

select,
input[type="search"] {
  font: inherit;
  font-size: 0.86rem;
  color: var(--ink);
  background: var(--surface);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-sm);
  padding: 6px 9px;
  min-height: 34px;
}

input[type="search"] {
  min-width: 220px;
}

.chart-box {
  width: 100%;
  overflow-x: auto;
}

.chart-svg {
  display: block;
  width: 100%;
  height: auto;
  min-width: 640px;
  font-family: var(--font-sans);
}

.chart-svg text {
  fill: var(--ink-muted);
}

.chart-svg .tick-text {
  font-size: 11px;
  fill: var(--ink-faint);
}

.chart-svg .axis-label {
  font-size: 12px;
  fill: var(--ink);
}

.chart-svg .node-title {
  font-size: 13px;
  font-weight: 650;
  fill: var(--ink);
}

.chart-svg .node-sub {
  font-size: 11px;
  fill: var(--ink-muted);
}

.chart-svg .value-label {
  font-size: 12px;
  font-weight: 600;
  fill: var(--ink);
}

.chart-svg .value-label-muted {
  font-size: 12px;
  fill: var(--ink-faint);
}

.chart-svg .axis-line {
  stroke: var(--border-strong);
  stroke-width: 1;
}

.chart-svg .gridline {
  stroke: var(--border);
  stroke-width: 1;
  stroke-dasharray: 2 4;
}

.chart-svg .zero-line {
  stroke: var(--ink-muted);
  stroke-width: 1.2;
  stroke-dasharray: 5 4;
}

.chart-svg .forest-ci {
  stroke: var(--ink);
  stroke-width: 1.8;
}

.chart-svg .forest-dot {
  fill: var(--accent);
  stroke: var(--surface);
  stroke-width: 1.5;
}

.chart-svg .node-box {
  fill: var(--surface-2);
  stroke: var(--border-strong);
  stroke-width: 1;
}

.chart-svg .node-box-updated,
.chart-svg .node-box-changed {
  fill: var(--warn-soft);
  stroke: var(--warn);
  stroke-width: 1.5;
}

.chart-svg .node-box-revoked {
  fill: var(--danger-soft);
  stroke: var(--danger);
}

.chart-svg .node-box-highlight {
  fill: var(--accent-soft);
  stroke: var(--accent);
  stroke-width: 1.8;
}

.chart-svg .node-box-reused {
  fill: var(--ok-soft);
  stroke: color-mix(in srgb, var(--ok) 55%, transparent);
}

.chart-svg .node-box-quiet {
  fill: var(--surface-2);
  stroke: var(--border);
}

.chart-svg .edge {
  fill: none;
  stroke-width: 1.5;
}

.chart-svg .edge-active {
  stroke: var(--border-strong);
}

.chart-svg .edge-strong {
  stroke: var(--accent);
  stroke-width: 2.4;
}

.chart-svg .edge-warn {
  stroke: var(--warn);
  stroke-width: 1.8;
}

.chart-svg .edge-danger {
  stroke: var(--danger);
  stroke-dasharray: 4 3;
}

.chart-svg .lane-box {
  fill: var(--surface-2);
  stroke: var(--border);
}

.chart-svg .lane-box-active {
  fill: var(--accent-soft);
  stroke: var(--accent);
  stroke-width: 1.5;
}

.chart-svg .lane-guide {
  stroke: var(--border);
  stroke-dasharray: 3 5;
}

.chart-svg .lane-edge {
  fill: none;
  stroke: var(--border-strong);
  stroke-width: 1.5;
}

.chart-svg .lane-edge-past {
  stroke: var(--accent);
  stroke-width: 2;
}

.chart-svg .step-dot {
  fill: var(--surface);
  stroke: var(--ink-faint);
  stroke-width: 1.5;
}

.chart-svg .step-dot-past {
  fill: var(--accent-soft);
  stroke: var(--accent);
}

.chart-svg .step-dot-active {
  fill: var(--accent);
  stroke: var(--accent-strong);
  stroke-width: 2.5;
}

.chart-svg .step-dot-label {
  font-size: 9px;
  fill: var(--ink);
  pointer-events: none;
}

.chart-svg .step-dot-label-active {
  fill: var(--surface);
  font-weight: 700;
}

.chart-svg .step-hit {
  fill: transparent;
  cursor: pointer;
}

.chart-svg .fill-arm-bare {
  fill: var(--arm-bare);
}

.chart-svg .fill-arm-flat_log {
  fill: var(--arm-flat-log);
}

.chart-svg .fill-arm-dagmem {
  fill: var(--arm-dagmem);
}

.chart-svg .fill-arm-full_stack {
  fill: var(--arm-full-stack);
}

.chart-svg .fill-s1 { fill: light-dark(#2f669e, #7fb3e0); }
.chart-svg .fill-s2 { fill: light-dark(#b07d2a, #d7a85f); }
.chart-svg .fill-s3 { fill: light-dark(#2f7d78, #6cc2bb); }
.chart-svg .fill-s4 { fill: light-dark(#8a4a8f, #c58fca); }
.chart-svg .fill-s5 { fill: light-dark(#6f7a3f, #a9b86b); }

.chart-svg .fill-accent {
  fill: var(--accent);
}

.chart-svg .fill-base {
  fill: var(--arm-bare);
}

.chart-svg .fill-step1 {
  fill: var(--accent);
}

.chart-svg .fill-revise {
  fill: var(--revise);
}

.chart-svg .fill-confirm {
  fill: var(--confirm);
}

.chart-svg .fill-keep {
  fill: var(--keep);
}

.chart-svg .fill-good {
  fill: var(--ok);
}

.chart-svg .fill-danger {
  fill: var(--danger);
}

.chart-svg .fill-neutral {
  fill: var(--neutral-bar);
}

.chart-svg .fill-track {
  fill: var(--surface-2);
}

.chart-svg .bar-end {
  font-size: 12px;
  font-weight: 650;
  fill: var(--ink);
}

.chart-svg .pill-ok {
  fill: var(--ok-soft);
  stroke: color-mix(in srgb, var(--ok) 40%, transparent);
}

.chart-svg .pill-warn {
  fill: var(--warn-soft);
  stroke: color-mix(in srgb, var(--warn) 40%, transparent);
}

.chart-svg .pill-danger {
  fill: var(--danger-soft);
  stroke: color-mix(in srgb, var(--danger) 40%, transparent);
}

.chart-svg .pill-muted {
  fill: var(--surface-2);
  stroke: var(--border);
}

.chart-svg .pill-text-ok {
  font-size: 11px;
  font-weight: 600;
  fill: var(--ok);
}

.chart-svg .pill-text-warn {
  font-size: 11px;
  font-weight: 600;
  fill: var(--warn);
}

.chart-svg .pill-text-danger {
  font-size: 11px;
  font-weight: 600;
  fill: var(--danger);
}

.chart-svg .pill-text-muted {
  font-size: 11px;
  font-weight: 600;
  fill: var(--ink-muted);
}

.legend {
  display: flex;
  gap: 14px;
  flex-wrap: wrap;
  margin: 6px 0 10px;
  font-size: 0.8rem;
  color: var(--ink-muted);
}

.legend-item {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.legend-swatch {
  width: 12px;
  height: 12px;
  border-radius: 2px;
  display: inline-block;
  border: 1px solid color-mix(in srgb, var(--ink) 15%, transparent);
}

.swatch-s1 { background: light-dark(#2f669e, #7fb3e0); }
.swatch-s2 { background: light-dark(#b07d2a, #d7a85f); }
.swatch-s3 { background: light-dark(#2f7d78, #6cc2bb); }
.swatch-s4 { background: light-dark(#8a4a8f, #c58fca); }
.swatch-s5 { background: light-dark(#6f7a3f, #a9b86b); }
.swatch-base { background: var(--arm-bare); }
.swatch-step1 { background: var(--accent); }
.swatch-good { background: var(--ok); }
.swatch-danger { background: var(--danger); }
.swatch-neutral { background: var(--neutral-bar); }
.swatch-revise { background: var(--revise); }
.swatch-confirm { background: var(--confirm); }
.swatch-keep { background: var(--keep); }
.swatch-bare { background: var(--arm-bare); }
.swatch-flat-log { background: var(--arm-flat-log); }
.swatch-dagmem { background: var(--arm-dagmem); }
.swatch-full-stack { background: var(--arm-full-stack); }

.stat-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
  gap: 12px;
  margin: 14px 0;
}

.stat-card {
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  background: var(--surface-2);
  padding: 12px 14px;
}

.stat-label {
  font-size: 0.76rem;
  color: var(--ink-muted);
  margin-bottom: 3px;
}

.stat-value {
  font-size: 1.18rem;
  font-weight: 700;
  line-height: 1.3;
  font-variant-numeric: tabular-nums;
}

.stat-sub {
  font-size: 0.76rem;
  color: var(--ink-faint);
  margin-top: 3px;
  line-height: 1.4;
}

.action-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
  margin-top: 14px;
}

.action-card {
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  background: var(--surface-2);
  padding: 13px 15px;
}

.action-card h4 {
  display: flex;
  align-items: center;
  gap: 7px;
  margin-bottom: 8px;
}

.action-dot {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  display: inline-block;
}

.action-dot-revise { background: var(--revise); }
.action-dot-confirm { background: var(--confirm); }
.action-dot-keep { background: var(--keep); }

.action-item {
  font-size: 0.85rem;
  color: var(--ink-muted);
  margin: 0 0 5px;
}

.arm-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
  margin-top: 12px;
}

.arm-card {
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  background: var(--surface);
  padding: 14px;
}

.arm-card-best {
  border-color: color-mix(in srgb, var(--accent) 55%, var(--border));
  background: var(--accent-soft);
}

.arm-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 8px;
}

.arm-name {
  font-weight: 700;
  font-size: 0.92rem;
}

.arm-reward {
  font-size: 1.32rem;
  font-weight: 700;
  line-height: 1.2;
  margin-bottom: 8px;
  font-variant-numeric: tabular-nums;
}

.kv-list {
  display: flex;
  flex-direction: column;
  gap: 4px;
  font-size: 0.8rem;
}

.kv-row {
  display: flex;
  justify-content: space-between;
  gap: 8px;
  align-items: baseline;
}

.kv-key {
  color: var(--ink-muted);
}

.kv-val {
  text-align: right;
  word-break: break-word;
  font-variant-numeric: tabular-nums;
}

.fact-card {
  border: 1px solid var(--border);
  border-left: 3px solid var(--accent);
  border-radius: var(--radius-sm);
  background: var(--surface-2);
  padding: 16px 18px;
}

.fact-card h4 {
  margin-bottom: 8px;
}

.fact-card p {
  font-size: 0.9rem;
  color: var(--ink-muted);
  line-height: 1.65;
}

.handoff-layout {
  display: grid;
  grid-template-columns: minmax(0, 1.65fr) minmax(260px, 1fr);
  gap: 18px;
  align-items: start;
}

.state-card {
  position: sticky;
  top: 76px;
}

.state-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
  margin-bottom: 12px;
}

.state-item {
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  background: var(--surface-2);
  padding: 9px 11px;
  min-width: 0;
}

.state-label {
  font-size: 0.72rem;
  color: var(--ink-muted);
  text-transform: uppercase;
  letter-spacing: 0.04em;
  margin-bottom: 2px;
}

.state-value {
  font-size: 0.88rem;
  font-weight: 650;
  line-height: 1.35;
  word-break: break-word;
  font-variant-numeric: tabular-nums;
}

.state-sub {
  font-size: 0.72rem;
  color: var(--ink-faint);
  margin-top: 2px;
  line-height: 1.35;
}

.step-detail {
  border-top: 1px solid var(--border);
  padding-top: 12px;
}

.step-detail-title {
  font-weight: 650;
  margin-bottom: 4px;
}

.step-detail-desc {
  font-size: 0.86rem;
  color: var(--ink-muted);
  line-height: 1.6;
  margin-bottom: 8px;
}

.step-detail-meta {
  font-size: 0.78rem;
  color: var(--ink-faint);
  line-height: 1.5;
}

.jump-row {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
  margin: 10px 0 4px;
}

.jump-row .btn {
  font-size: 0.76rem;
  padding: 4px 9px;
}

.banner {
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  padding: 13px 15px;
  font-size: 0.88rem;
  line-height: 1.6;
}

.banner-info {
  background: var(--accent-soft);
  border-color: color-mix(in srgb, var(--accent) 30%, var(--border));
}

.banner-warn {
  background: var(--warn-soft);
  border-color: color-mix(in srgb, var(--warn) 35%, var(--border));
}

.banner-title {
  font-weight: 650;
  margin-bottom: 4px;
}

.provenance {
  font-size: 0.78rem;
  color: var(--ink-muted);
  line-height: 1.65;
  margin-bottom: 14px;
}

.two-col {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 14px;
}

.appendix {
  margin-top: 52px;
  border: 1px solid var(--border);
  border-radius: var(--radius);
  background: var(--surface);
  padding: 0;
}

.appendix > summary {
  cursor: pointer;
  padding: 18px 22px;
  font-weight: 650;
  font-size: 1.02rem;
  list-style: none;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}

.appendix > summary::-webkit-details-marker {
  display: none;
}

.appendix > summary::after {
  content: "+";
  font-size: 1.2rem;
  color: var(--ink-muted);
  font-weight: 400;
}

.appendix[open] > summary::after {
  content: "−";
}

.appendix > summary:hover {
  background: var(--surface-2);
  border-radius: var(--radius);
}

.appendix-body {
  padding: 0 22px 22px;
  border-top: 1px solid var(--border);
  padding-top: 16px;
}

.appendix-tablist {
  display: flex;
  gap: 2px;
  overflow-x: auto;
  border-bottom: 1px solid var(--border);
  margin-bottom: 18px;
}

.appendix-tab {
  appearance: none;
  border: 0;
  border-bottom: 3px solid transparent;
  background: transparent;
  color: var(--ink-muted);
  font: inherit;
  font-size: 0.86rem;
  padding: 9px 13px;
  cursor: pointer;
  white-space: nowrap;
}

.appendix-tab:hover {
  color: var(--ink);
}

.appendix-tab[aria-selected="true"] {
  color: var(--accent-strong);
  border-bottom-color: var(--accent);
  font-weight: 650;
}

.appendix-tab:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: -2px;
}

.appendix-panel {
  outline: none;
}

.appendix-panel:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}

.panel-inner {
  display: flex;
  flex-direction: column;
  gap: 16px;
}

.table-wrapper {
  width: 100%;
  overflow-x: auto;
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  background: var(--surface);
}

.table-wrapper.scroll-y {
  max-height: 480px;
  overflow-y: auto;
}

table {
  border-collapse: collapse;
  width: 100%;
  font-size: 0.82rem;
}

caption {
  text-align: left;
  padding: 10px 12px;
  color: var(--ink-muted);
  font-size: 0.8rem;
  border-bottom: 1px solid var(--border);
  background: var(--surface-2);
}

thead th {
  position: sticky;
  top: 0;
  z-index: 1;
  background: var(--surface-2);
  color: var(--ink-muted);
  font-weight: 650;
  text-align: left;
  padding: 8px 10px;
  border-bottom: 1px solid var(--border);
  white-space: nowrap;
}

tbody th,
tbody td {
  padding: 7px 10px;
  border-bottom: 1px solid var(--border);
  text-align: left;
  vertical-align: top;
}

tbody tr:last-child th,
tbody tr:last-child td {
  border-bottom: 0;
}

tbody th {
  font-weight: 600;
}

td.num,
th.num {
  text-align: right;
  font-variant-numeric: tabular-nums;
}

td.mono,
th.mono {
  font-family: var(--font-mono);
  font-size: 0.78rem;
}

tbody tr.row-selected {
  background: var(--accent-soft);
}

.link-button {
  appearance: none;
  border: 0;
  background: transparent;
  color: var(--accent);
  font: inherit;
  padding: 0;
  cursor: pointer;
  text-align: left;
  text-decoration: underline;
  text-underline-offset: 2px;
}

.link-button:hover {
  color: var(--accent-strong);
}

.heatmap-table td {
  padding: 4px;
  text-align: center;
}

.heat-cell {
  width: 100%;
  min-width: 72px;
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  padding: 8px 4px;
  cursor: pointer;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 1px;
  font: inherit;
  color: var(--ink);
}

.heat-cell[data-bin="0"] { background: light-dark(#f1f2f0, #1f2630); }
.heat-cell[data-bin="1"] { background: light-dark(#e2ebe4, #1e3034); }
.heat-cell[data-bin="2"] { background: light-dark(#cfe2dc, #1f3b47); }
.heat-cell[data-bin="3"] { background: light-dark(#b7d4cf, #204756); }
.heat-cell[data-bin="4"] { background: light-dark(#9dc4c3, #225666); }
.heat-cell[data-bin="5"] { background: light-dark(#82b2b9, #256678); }

.heat-cell.selected {
  outline: 2px solid var(--accent);
  outline-offset: 1px;
}

.heat-value {
  font-weight: 650;
  font-size: 0.82rem;
}

.heat-sub {
  font-size: 0.7rem;
  color: var(--ink-muted);
}

.detail-panel {
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  background: var(--surface-2);
  padding: 14px 16px;
}

.seed-card {
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  background: var(--surface);
  padding: 12px 14px;
  margin-bottom: 10px;
}

.seed-card:last-child {
  margin-bottom: 0;
}

.seed-head {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  margin-bottom: 8px;
}

.seed-title {
  margin: 0;
  font-size: 0.88rem;
  font-weight: 650;
}

.claims-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
  margin-top: 8px;
}

.claim-block {
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  padding: 10px 12px;
  background: var(--surface-2);
}

.claim-block-title {
  font-size: 0.78rem;
  color: var(--ink-muted);
  font-weight: 600;
  margin-bottom: 6px;
}

.claim-badges {
  display: flex;
  gap: 5px;
  flex-wrap: wrap;
}

.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 12px;
}

.kpi-card {
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  background: var(--surface-2);
  padding: 12px 14px;
}

.kpi-label {
  font-size: 0.76rem;
  color: var(--ink-muted);
  margin-bottom: 3px;
}

.kpi-value {
  font-size: 1.02rem;
  font-weight: 650;
  line-height: 1.35;
  word-break: break-word;
}

.kpi-sub {
  font-size: 0.74rem;
  color: var(--ink-faint);
  margin-top: 3px;
}

.empty-state {
  border: 1px dashed var(--border-strong);
  border-radius: var(--radius-sm);
  padding: 16px 18px;
  background: var(--surface-2);
}

.empty-state h3 {
  margin-bottom: 6px;
}

.empty-state pre {
  margin: 8px 0 0;
  padding: 10px 12px;
  border-radius: var(--radius-sm);
  background: var(--surface-3);
  overflow-x: auto;
  white-space: pre-wrap;
  word-break: break-word;
}

details.json-inspector {
  margin-top: 12px;
}

details.json-inspector summary {
  cursor: pointer;
  font-size: 0.82rem;
  color: var(--ink-muted);
  padding: 6px 0;
}

.json-block {
  margin: 8px 0 0;
  padding: 12px 14px;
  border-radius: var(--radius-sm);
  background: var(--surface-3);
  font-size: 0.76rem;
  line-height: 1.5;
  overflow-x: auto;
  max-height: 360px;
}

.site-footer {
  border-top: 1px solid var(--border);
  padding: 22px 24px 34px;
  color: var(--ink-faint);
  font-size: 0.78rem;
  text-align: center;
}

.site-footer span {
  max-width: 1040px;
  margin: 0 auto;
  display: block;
}

@media (max-width: 860px) {
  .handoff-layout,
  .two-col {
    grid-template-columns: 1fr;
  }

  .state-card {
    position: static;
  }

  .arm-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }

  .action-grid {
    grid-template-columns: 1fr;
  }
}

@media (max-width: 640px) {
  .topbar-inner,
  .page {
    padding-left: 16px;
    padding-right: 16px;
  }

  .report-header {
    padding-top: 34px;
  }

  .card {
    padding: 16px 16px;
  }

  .arm-grid,
  .claims-grid {
    grid-template-columns: 1fr;
  }

  .state-grid {
    grid-template-columns: 1fr;
  }

  .chart-svg {
    min-width: 560px;
  }

  .appendix-body {
    padding-left: 14px;
    padding-right: 14px;
  }
}

@media (prefers-reduced-motion: reduce) {
  html {
    scroll-behavior: auto;
  }

  * {
    transition: none !important;
    animation: none !important;
  }
}
"""

_JS = r"""(function () {
  "use strict";

  var DATA = JSON.parse(document.getElementById("recheck-viz-data").textContent);
  var SVG_NS = "http" + "://www.w3.org/2000/svg";
  var LANG = DATA.default_lang === "zh" ? "zh" : "en";
  var THEME = "auto";
  var VIEWS = DATA.views || {};
  var ARM_ORDER_Q = ["bare", "flat_log", "dagmem", "full_stack"];
  var APPENDIX_VIEWS = ["Q", "B", "C", "D"];
  var COMPARISON_ORDER_Q = [
    "full_stack_minus_bare",
    "full_stack_minus_flat_log",
    "full_stack_minus_dagmem",
    "dagmem_minus_bare",
    "dagmem_minus_flat_log"
  ];

  function tr(en, zh) {
    return LANG === "zh" ? zh : en;
  }

  var STATIC = {
    skip: { en: "Skip to content", zh: "跳至正文" },
    nav_aria: { en: "Report sections", zh: "报告章节" },
    nav_tasks: { en: "1. Tasks", zh: "1. 任务机制" },
    nav_handoff: { en: "2. Handoff", zh: "2. 跨框架接续" },
    nav_ablation: { en: "3. Ablation", zh: "3. 四臂消融" },
    nav_rl: { en: "4. RL Diagnostic", zh: "4. RL 诊断" },
    nav_appendix: { en: "Appendix", zh: "附录" },
    lang_aria: { en: "Display language", zh: "界面语言" },
    theme_aria: { en: "Theme", zh: "主题" },
    theme_auto: { en: "Auto", zh: "自动" },
    theme_light: { en: "Light", zh: "浅色" },
    theme_dark: { en: "Dark", zh: "深色" },
    eyebrow: { en: "Technical report · offline interactive", zh: "技术报告 · 离线交互" },
    heading_tasks: { en: "Two concrete tasks", zh: "两个具体任务示例" },
    intro_tasks: {
      en: "Each task seals an initial judgment before an upstream report or code change arrives. Under a hard tool budget, the agent has to recheck only the affected items, confirm changed items that remain valid with new evidence, and leave unaffected items unchanged.",
      zh: "每个任务先封存初始判断，随后上游报告或代码发生变更。在硬工具预算下，智能体必须只复核受影响项，用新证据确认变更后仍成立的项目，并保持未受影响项不变。"
    },
    heading_handoff: { en: "Cross-harness handoff and lease protection", zh: "跨框架接续与租约防写回放" },
    intro_handoff: {
      en: "The replay follows ownership transfer across three harnesses and one control plane. It shows how lease epochs, budget, pending rechecks and a portable handoff bundle are preserved while stale writers are rejected.",
      zh: "该回放展示三个 harness 与一个控制面之间的所有权移交：租约 epoch、预算、待复核集合与可移植交接包在移交中保持不变，同时陈旧写入被拒绝。"
    },
    heading_ablation: { en: "Controlled ablation: Verifiers + SURE + dagmem", zh: "受控消融：Verifiers + SURE + dagmem" },
    intro_ablation: {
      en: "A controlled four-arm comparison isolates the contribution of the memory layer and the verification stack. Every chart, interval and per-task record below is rendered from the embedded dataset.",
      zh: "受控四臂实验分别隔离记忆层与验证栈的贡献。下方所有图表、置信区间与逐题记录均由内嵌数据动态渲染。"
    },
    heading_rl: { en: "Single-step RL pipeline diagnostic", zh: "单步 RL 链路诊断" },
    intro_rl: {
      en: "This single-step run checks that training admission, parameter update, checkpoint reload and blind re-scoring execute end to end; it does not establish a training gain.",
      zh: "该单步实验用于验证训练准入、参数更新、checkpoint 重载与盲测复评分闭环可运行，不构成训练增益证明。"
    },
    appendix_summary: { en: "Technical Appendix — full datasets and provenance", zh: "技术附录 — 完整数据与溯源" },
    appendix_tablist_aria: { en: "Appendix datasets", zh: "附录数据集" },
    app_tab_q: { en: "Qwen2.5-7B 4-arm ablation (48 × 4)", zh: "Qwen2.5-7B 四臂消融（48 × 4）" },
    app_tab_b: { en: "deepseek-flash cross-harness", zh: "deepseek-flash 跨框架" },
    app_tab_c: { en: "Deterministic memory ablation", zh: "确定性记忆消融" },
    app_tab_d: { en: "Single-step RL diagnostic", zh: "单步 RL 诊断" },
    footer: { en: "Offline single-file report. No external resources; embedded data is sanitized and leak-scanned.", zh: "离线单文件报告 · 零外部资源 · 内嵌数据已脱敏并通过泄漏扫描。" }
  };

  var taskState = { materialsStage: 2 };
  var handoffState = { step: 0, playing: false, timer: null };
  var ablationState = { domain: "all", metric: "mean_reward", scenario: null };
  var appendixState = { active: null, rendered: {} };
  var viewCState = { metric: "missed_recheck_rate" };
  var viewDState = { domain: "all", change: "all", search: "", selectedId: null };

  // -----------------------------------------------------------------------
  // DOM and formatting helpers
  // -----------------------------------------------------------------------

  function el(tag, attrs, children) {
    var node = document.createElement(tag);
    applyAttrs(node, attrs);
    appendChildren(node, children);
    return node;
  }

  function applyAttrs(node, attrs) {
    if (!attrs) return;
    Object.keys(attrs).forEach(function (key) {
      var value = attrs[key];
      if (value === null || value === undefined || value === false) return;
      if (key === "className") { node.className = value; return; }
      if (key === "text") { node.textContent = String(value); return; }
      if (key.indexOf("on") === 0 && typeof value === "function") {
        node.addEventListener(key.slice(2), value);
        return;
      }
      node.setAttribute(key, value === true ? "" : String(value));
    });
  }

  function appendChildren(node, children) {
    if (children === null || children === undefined) return;
    var list = Array.isArray(children) ? children : [children];
    list.forEach(function (child) {
      if (child === null || child === undefined || child === false) return;
      if (typeof child === "string" || typeof child === "number") {
        node.appendChild(document.createTextNode(String(child)));
      } else {
        node.appendChild(child);
      }
    });
  }

  function textEl(tag, text, attrs) {
    var node = el(tag, attrs || {});
    node.textContent = (text === null || text === undefined) ? "" : String(text);
    return node;
  }

  function clear(node) {
    node.replaceChildren();
    return node;
  }

  function sEl(tag, attrs) {
    var node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (key) {
        var value = attrs[key];
        if (value === null || value === undefined || value === false) return;
        node.setAttribute(key, String(value));
      });
    }
    return node;
  }

  function sText(parent, x, y, text, attrs) {
    var merged = { x: x, y: y };
    if (attrs) Object.keys(attrs).forEach(function (k) { merged[k] = attrs[k]; });
    var node = sEl("text", merged);
    node.textContent = (text === null || text === undefined) ? "" : String(text);
    parent.appendChild(node);
    return node;
  }

  function badge(text, tone) {
    return textEl("span", text, { className: "badge badge-" + (tone || "muted") });
  }

  function card(children, extraClass) {
    return el("div", { className: "card" + (extraClass ? " " + extraClass : "") }, children);
  }

  function statCard(label, value, sub) {
    var children = [
      textEl("div", label, { className: "stat-label" }),
      textEl("div", value, { className: "stat-value" })
    ];
    if (sub) children.push(textEl("div", sub, { className: "stat-sub" }));
    return el("div", { className: "stat-card" }, children);
  }

  function kvRow(key, val) {
    return el("div", { className: "kv-row" }, [
      textEl("span", key, { className: "kv-key" }),
      textEl("span", (val === null || val === undefined || val === "") ? "—" : String(val), { className: "kv-val" })
    ]);
  }

  function isFiniteNum(v) {
    return v !== null && v !== undefined && typeof v === "number" && isFinite(v);
  }

  function fmtRatio(v, digits) {
    if (!isFiniteNum(v)) return "—";
    return v.toFixed(digits === undefined ? 4 : digits);
  }

  function fmtPct(v, digits) {
    if (!isFiniteNum(v)) return "—";
    return (v * 100).toFixed(digits === undefined ? 1 : digits) + "%";
  }

  function fmtUsd(v, digits) {
    if (!isFiniteNum(v)) return "—";
    return "$" + v.toFixed(digits === undefined ? 4 : digits);
  }

  function fmtInt(v) {
    if (v === null || v === undefined || typeof v === "boolean") return "—";
    var n = Number(v);
    if (!isFinite(n)) return "—";
    return Math.round(n).toLocaleString("en-US");
  }

  function fmtSigned(v, digits) {
    if (!isFiniteNum(v)) return "—";
    var d = digits === undefined ? 4 : digits;
    var eps = Math.pow(10, -d) / 2;
    if (Math.abs(v) < eps) return (0).toFixed(d);
    return (v > 0 ? "+" : "") + v.toFixed(d);
  }

  function fmtBound(v, digits) {
    if (!isFiniteNum(v)) return "—";
    var d = digits === undefined ? 4 : digits;
    var eps = Math.pow(10, -d) / 2;
    if (Math.abs(v) < eps) return (0).toFixed(d);
    return (v > 0 ? "+" : "") + v.toFixed(d);
  }

  function niceMax(value) {
    if (!(value > 0)) return 1;
    var mag = Math.pow(10, Math.floor(Math.log(value) / Math.LN10));
    var n = value / mag;
    var nice;
    if (n <= 1) nice = 1;
    else if (n <= 1.2) nice = 1.2;
    else if (n <= 1.5) nice = 1.5;
    else if (n <= 2) nice = 2;
    else if (n <= 2.5) nice = 2.5;
    else if (n <= 3) nice = 3;
    else if (n <= 4) nice = 4;
    else if (n <= 5) nice = 5;
    else if (n <= 6) nice = 6;
    else if (n <= 8) nice = 8;
    else nice = 10;
    return Math.round(nice * mag * 1e9) / 1e9;
  }

  function axisTick(fmt, v) {
    if (fmt === "ratio2") return Number(v).toFixed(2);
    if (fmt === "pct") return (Number(v) * 100).toFixed(0) + "%";
    if (fmt === "int") return String(Math.round(Number(v)));
    if (fmt === "num1") return Number(v).toFixed(1);
    if (fmt === "fixed4") return Number(v).toFixed(4);
    if (fmt === "fixed3") return Number(v).toFixed(3);
    return String(v);
  }

  function legend(items) {
    return el("div", { className: "legend" }, (items || []).map(function (item) {
      return el("span", { className: "legend-item" }, [
        el("span", { className: "legend-swatch " + item.swatch }),
        textEl("span", item.label)
      ]);
    }));
  }

  function buildTable(opts) {
    var wrapper = el("div", {
      className: "table-wrapper" + (opts.scroll ? " scroll-y" : ""),
      tabindex: "0",
      role: "region",
      "aria-labelledby": opts.id
    });
    var table = document.createElement("table");
    var caption = document.createElement("caption");
    caption.id = opts.id;
    caption.textContent = opts.caption || "";
    table.appendChild(caption);
    var thead = document.createElement("thead");
    var headRow = document.createElement("tr");
    (opts.columns || []).forEach(function (col) {
      var th = document.createElement("th");
      th.setAttribute("scope", "col");
      if (col.align === "right") th.className = "num";
      th.textContent = col.label;
      headRow.appendChild(th);
    });
    thead.appendChild(headRow);
    table.appendChild(thead);
    var tbody = document.createElement("tbody");
    (opts.rows || []).forEach(function (row, rIdx) {
      var trEl = document.createElement("tr");
      if (opts.rowClass) {
        var cls = opts.rowClass(rIdx);
        if (cls) trEl.className = cls;
      }
      if (opts.onRowClick) {
        trEl.addEventListener("click", function (event) {
          if (event.target && event.target.tagName === "BUTTON") return;
          opts.onRowClick(rIdx);
        });
      }
      row.forEach(function (cell, cIdx) {
        var col = (opts.columns || [])[cIdx] || {};
        var isRowHeader = cIdx === (opts.rowHeaderIndex === undefined ? 0 : opts.rowHeaderIndex);
        var cellEl = document.createElement(isRowHeader ? "th" : "td");
        if (isRowHeader) cellEl.setAttribute("scope", "row");
        var clsList = [];
        if (col.align === "right") clsList.push("num");
        if (col.mono) clsList.push("mono");
        if (clsList.length) cellEl.className = clsList.join(" ");
        if (cell && typeof cell === "object" && cell.nodeType) cellEl.appendChild(cell);
        else cellEl.textContent = (cell === null || cell === undefined) ? "—" : String(cell);
        trEl.appendChild(cellEl);
      });
      tbody.appendChild(trEl);
    });
    table.appendChild(tbody);
    wrapper.appendChild(table);
    return wrapper;
  }

  function emptyNote(titleText, bodyText, command) {
    var children = [
      textEl("h3", titleText),
      textEl("p", bodyText, { className: "muted" })
    ];
    if (command) children.push(textEl("pre", command, { className: "mono" }));
    return el("div", { className: "empty-state" }, children);
  }

  function decodeClaims(list) {
    if (!Array.isArray(list)) return [];
    return list.map(function (item) {
      if (Array.isArray(item)) return item;
      var parts = String(item).split("|");
      var submitted = parts[1] === "-" ? null : parts[1];
      return [
        parts[0],
        submitted === undefined ? null : submitted,
        parts[2],
        parts[3] === "1",
        parts[4] === "1",
        parts[5] === "1"
      ];
    });
  }

  function claimsBadges(claims) {
    var wrap = el("div", { className: "claim-badges" });
    if (!Array.isArray(claims) || !claims.length) {
      wrap.appendChild(badge(tr("none", "无"), "muted"));
      return wrap;
    }
    claims.forEach(function (c) {
      var cid = c[0];
      var sub = c[1];
      var gold = c[2];
      var verdictOk = !!c[3];
      var evOk = !!c[4];
      var evObtained = !!c[5];
      var text = cid + ": " + (sub === null || sub === undefined ? "—" : sub) +
        (verdictOk ? " ✓" : " ✗") + " (" + tr("gold", "金标准") + " " + gold + ")";
      if (!evObtained || !evOk) text += " · " + tr("evidence issue", "证据问题");
      wrap.appendChild(badge(text, verdictOk && evOk ? "ok" : "danger"));
    });
    return wrap;
  }

  // -----------------------------------------------------------------------
  // Generic inline SVG charts
  // -----------------------------------------------------------------------

  function drawHorizontalBars(host, opts) {
    clear(host);
    var items = opts.items || [];
    var W = opts.width || 860;
    var rowH = opts.rowH || 52;
    var margin = { l: opts.left || 150, r: opts.right || 130, t: 34, b: 34 };
    var plotW = W - margin.l - margin.r;
    var maxVal = 0;
    items.forEach(function (it) {
      if (isFiniteNum(it.value)) maxVal = Math.max(maxVal, Number(it.value));
    });
    var axisMax = opts.axisMax || niceMax(maxVal);
    if (!(axisMax > 0)) axisMax = 1;
    var H = margin.t + Math.max(1, items.length) * rowH + margin.b;
    var root = sEl("svg", {
      viewBox: "0 0 " + W + " " + H,
      role: "img",
      "aria-label": opts.ariaLabel,
      class: "chart-svg"
    });
    var ticks = 4;
    for (var ti = 0; ti <= ticks; ti++) {
      var tv = axisMax * ti / ticks;
      var gx = margin.l + (tv / axisMax) * plotW;
      root.appendChild(sEl("line", {
        x1: gx, y1: margin.t - 10, x2: gx, y2: margin.t + items.length * rowH,
        class: ti === 0 ? "axis-line" : "gridline"
      }));
      sText(root, gx, margin.t - 16, axisTick(opts.axisFmt || "ratio2", tv), {
        "text-anchor": "middle", class: "tick-text"
      });
    }
    items.forEach(function (it, idx) {
      var cy = margin.t + idx * rowH + rowH / 2;
      var g = sEl("g", {});
      var tip = sEl("title", {});
      tip.textContent = it.tooltip || (it.label + ": " + it.display);
      g.appendChild(tip);
      sText(g, 8, cy + 4, it.label, { class: "axis-label" });
      g.appendChild(sEl("rect", {
        x: margin.l, y: cy - 11, width: Math.max(0, plotW), height: 22, rx: 4, class: "fill-track"
      }));
      var valid = isFiniteNum(it.value);
      var barW = 0;
      if (valid && Number(it.value) > 0) {
        barW = Math.max(2, (Number(it.value) / axisMax) * plotW);
        g.appendChild(sEl("rect", {
          x: margin.l, y: cy - 11, width: Math.min(plotW, barW), height: 22, rx: 4, class: it.cls || "fill-accent"
        }));
      }
      var textX = Math.min(W - 8, margin.l + Math.min(plotW, barW) + 8);
      sText(g, textX, cy + 4, valid ? it.display : "—", { class: valid ? "bar-end" : "value-label-muted" });
      root.appendChild(g);
    });
    host.appendChild(root);
  }

  function drawQForest(host, opts) {
    clear(host);
    var rows = opts.rows || [];
    var W = 920;
    var rowH = 52;
    var count = Math.max(1, rows.length);
    var margin = { l: 188, r: 320, t: 38, b: 34 };
    var plotX0 = margin.l;
    var plotX1 = W - margin.r;
    var plotW = plotX1 - plotX0;
    var plotTop = margin.t;
    var plotBottom = margin.t + count * rowH;
    var H = plotBottom + margin.b;
    var vals = [0];
    rows.forEach(function (r) {
      if (isFiniteNum(r.diff)) vals.push(Number(r.diff));
      if (isFiniteNum(r.lo)) vals.push(Number(r.lo));
      if (isFiniteNum(r.hi)) vals.push(Number(r.hi));
    });
    var minV = Math.min.apply(null, vals);
    var maxV = Math.max.apply(null, vals);
    var span = maxV - minV;
    if (!(span > 1e-9)) {
      minV = -0.05;
      maxV = 0.05;
      span = 0.1;
    }
    var pad = span * 0.12;
    var domMin = minV - pad;
    var domMax = maxV + pad;
    function xPos(v) {
      return plotX0 + ((Number(v) - domMin) / (domMax - domMin)) * plotW;
    }
    var root = sEl("svg", {
      viewBox: "0 0 " + W + " " + H,
      role: "img",
      "aria-label": opts.ariaLabel,
      class: "chart-svg"
    });
    for (var ti = 0; ti <= 4; ti++) {
      var tv = domMin + ((domMax - domMin) * ti) / 4;
      var gx = xPos(tv);
      root.appendChild(sEl("line", {
        x1: gx, y1: plotTop - 10, x2: gx, y2: plotBottom, class: "gridline"
      }));
      sText(root, gx, plotBottom + 17, axisTick(opts.axisFmt || "ratio2", tv), {
        "text-anchor": "middle", class: "tick-text"
      });
    }
    var zeroX = xPos(0);
    root.appendChild(sEl("line", {
      x1: zeroX, y1: plotTop - 12, x2: zeroX, y2: plotBottom, class: "zero-line"
    }));
    sText(root, zeroX, plotTop - 17, "0", { "text-anchor": "middle", class: "tick-text" });
    rows.forEach(function (r, idx) {
      var cy = plotTop + idx * rowH + rowH / 2;
      var g = sEl("g", {});
      var tip = sEl("title", {});
      tip.textContent = r.tooltip || r.label;
      g.appendChild(tip);
      sText(g, 8, cy + 4, r.label, { class: "axis-label" });
      var valid = isFiniteNum(r.diff);
      if (!valid) {
        sText(g, plotX0 + 10, cy + 4, "NA", { class: "value-label-muted" });
      } else {
        var lo = isFiniteNum(r.lo) ? Number(r.lo) : Number(r.diff);
        var hi = isFiniteNum(r.hi) ? Number(r.hi) : Number(r.diff);
        var xLo = xPos(Math.min(lo, hi));
        var xHi = xPos(Math.max(lo, hi));
        g.appendChild(sEl("line", { x1: xLo, y1: cy, x2: xHi, y2: cy, class: "forest-ci" }));
        g.appendChild(sEl("line", { x1: xLo, y1: cy - 5, x2: xLo, y2: cy + 5, class: "forest-ci" }));
        g.appendChild(sEl("line", { x1: xHi, y1: cy - 5, x2: xHi, y2: cy + 5, class: "forest-ci" }));
        g.appendChild(sEl("circle", { cx: xPos(Number(r.diff)), cy: cy, r: 5, class: "forest-dot" }));
      }
      var excludesZero = valid && (
        (isFiniteNum(r.lo) && Number(r.lo) > 0) ||
        (isFiniteNum(r.hi) && Number(r.hi) < 0)
      );
      var rightX = plotX1 + 14;
      var detail = valid
        ? fmtSigned(r.diff, 4) + " [" + fmtBound(r.lo, 4) + ", " + fmtBound(r.hi, 4) + "]"
        : "NA";
      sText(g, rightX, cy - 3, detail, { class: "value-label" });
      if (valid) {
        sText(g, rightX, cy + 14, excludesZero ? tr("CI excludes 0", "置信区间不包含 0") : tr("CI crosses 0", "置信区间包含 0"), {
          class: excludesZero ? "pill-text-ok" : "pill-text-warn"
        });
      }
      root.appendChild(g);
    });
    host.appendChild(root);
  }

  function drawPairedRows(host, opts) {
    clear(host);
    var rows = opts.rows || [];
    var W = 860;
    var rowH = opts.rowH || 78;
    var margin = { l: opts.left || 206, r: 170, t: 38, b: 30 };
    var plotW = W - margin.l - margin.r;
    var H = margin.t + Math.max(1, rows.length) * rowH + margin.b;
    var root = sEl("svg", {
      viewBox: "0 0 " + W + " " + H,
      role: "img",
      "aria-label": opts.ariaLabel,
      class: "chart-svg"
    });
    root.appendChild(sEl("line", {
      x1: margin.l, y1: margin.t - 8, x2: margin.l, y2: margin.t + rows.length * rowH, class: "axis-line"
    }));
    rows.forEach(function (r, idx) {
      var top = margin.t + idx * rowH;
      var cy = top + rowH / 2;
      var g = sEl("g", {});
      var tip = sEl("title", {});
      tip.textContent = r.tooltip || (r.label + " — " + r.baseText + " / " + r.stepText);
      g.appendChild(tip);
      sText(g, 8, cy + 4, r.label, { class: "axis-label" });
      var maxVal = Number(r.max || 1);
      if (!(maxVal > 0)) maxVal = 1;
      var baseW = isFiniteNum(r.base) ? Math.max(0, Math.min(1, Number(r.base) / maxVal)) * plotW : 0;
      var stepW = isFiniteNum(r.step1) ? Math.max(0, Math.min(1, Number(r.step1) / maxVal)) * plotW : 0;
      var baseY = cy - 17;
      var stepY = cy + 3;
      g.appendChild(sEl("rect", { x: margin.l, y: baseY, width: plotW, height: 13, rx: 3, class: "fill-track" }));
      g.appendChild(sEl("rect", { x: margin.l, y: stepY, width: plotW, height: 13, rx: 3, class: "fill-track" }));
      if (baseW > 0) g.appendChild(sEl("rect", { x: margin.l, y: baseY, width: baseW, height: 13, rx: 3, class: "fill-base" }));
      if (stepW > 0) g.appendChild(sEl("rect", { x: margin.l, y: stepY, width: stepW, height: 13, rx: 3, class: "fill-step1" }));
      sText(g, Math.min(W - 8, margin.l + baseW + 7), baseY + 11, r.baseText, { class: "value-label" });
      sText(g, Math.min(W - 8, margin.l + stepW + 7), stepY + 11, r.stepText, { class: "value-label" });
      root.appendChild(g);
    });
    host.appendChild(root);
  }

  // -----------------------------------------------------------------------
  // Header lede
  // -----------------------------------------------------------------------

  function renderHeaderLede() {
    var ledeHost = document.getElementById("header-lede");
    if (ledeHost) {
      clear(ledeHost);
      ledeHost.appendChild(document.createTextNode(tr(
        "Recheck benchmarks selective verification after evidence changes: once Stage 1 decisions are sealed, an upstream report or source file changes, and the agent must recheck only affected items under a hard tool budget while preserving unaffected work and rejecting unverified passes.",
        "Recheck 评测证据变更后的选择性复核能力：阶段 1 初始判断封存后，上游实验报告或源码发生变动，智能体须在硬工具预算下仅复核受影响项、保留未受影响项，并拒绝无有效证据的通过结论。"
      )));
    }

    var q = VIEWS.Q;
    var a = VIEWS.A;
    var b = VIEWS.B;
    var d = VIEWS.D;
    var cards = [];

    if (q && q.arm_metrics) {
      var dagOverall = qArmSlice(q, "dagmem", "overall");
      var flatOverall = qArmSlice(q, "flat_log", "overall");
      var fullOverall = qArmSlice(q, "full_stack", "overall");
      var dagSoftware = qArmSlice(q, "dagmem", "software");
      var matFull = qArmSlice(q, "full_stack", "materials");
      var swFull = qArmSlice(q, "full_stack", "software");
      var swBare = qArmSlice(q, "bare", "software");
      var swDenom = validDenomQ(q, "software") || swFull.episode_count || 0;
      var matDenom = validDenomQ(q, "materials") || matFull.episode_count || 0;
      var swBarePerfect = isFiniteNum(swBare.perfect_episodes) ? swBare.perfect_episodes : 0;
      var swFullPerfect = isFiniteNum(swFull.perfect_episodes) ? swFull.perfect_episodes : 0;
      var matFullPerfect = isFiniteNum(matFull.perfect_episodes) ? matFull.perfect_episodes : 0;
      var contrastTexts = [];
      ["full_stack_minus_bare", "full_stack_minus_flat_log", "full_stack_minus_dagmem"].forEach(function (cid) {
        var c = getQContrast(q, "all", cid, "mean_reward");
        if (c) contrastTexts.push(fmtSigned(c.diff, 4) + " [" + fmtBound(c.ci_low, 4) + ", " + fmtBound(c.ci_high, 4) + "]");
      });
      cards.push({
        title: tr(
          "Integrating all three repositories is necessary; dagmem alone is not enough across both domains",
          "三仓整合有效，且单独加 dagmem 不足以跨两域稳定胜出"
        ),
        body: tr(
          "On " + q.scenario_count + " dev tasks, dagmem alone reaches mean reward " + fmtRatio(dagOverall.mean_reward, 4) +
          ", below flat_log at " + fmtRatio(flatOverall.mean_reward, 4) + ", and triggers " + dagSoftware.budget_violations_total +
          " budget violations in the software domain. Combining verifiers + SURE + dagmem raises mean reward to " +
          fmtRatio(fullOverall.mean_reward, 4) + ", with 95% CIs strictly above zero against bare, flat_log and dagmem (" +
          contrastTexts.join(" / ") + "); budget violations drop to " + fullOverall.budget_violations_total +
          ", and recheck precision and recall are " + fmtRatio(fullOverall.recheck_precision, 3) + " and " +
          fmtRatio(fullOverall.recheck_recall, 3) + ".",
          "在 " + q.scenario_count + " 道开发题上，单用 dagmem 的总平均奖励为 " + fmtRatio(dagOverall.mean_reward, 4) +
          "，未超过 flat_log 的 " + fmtRatio(flatOverall.mean_reward, 4) + "，且软件域触发 " + dagSoftware.budget_violations_total +
          " 次预算违规；verifiers + SURE + dagmem 合用后总平均奖励升至 " + fmtRatio(fullOverall.mean_reward, 4) +
          "，对 bare / flat_log / dagmem 的 95% CI 均严格大于 0（" + contrastTexts.join(" / ") + "），预算违规降至 " +
          fullOverall.budget_violations_total + " 次，复核精确率与召回率分别为 " + fmtRatio(fullOverall.recheck_precision, 3) +
          " 与 " + fmtRatio(fullOverall.recheck_recall, 3) + "。"
        )
      });
      cards.push({
        title: tr(
          "The stack solves selective rechecking and budget control, not small-model arithmetic",
          "框架解决选择性复核与预算卡口，解决不了小模型自身算术短板"
        ),
        body: tr(
          "The capability threshold is around 7B: 1.5B and 3B models bottom out at Stage 1. In the materials domain, full_stack lowers unnecessary changes to " +
          fmtPct(matFull.unnecessary_change_rate, 1) + ", but the 7B recomputation still shows arithmetic drift: strict pass on materials remains " +
          matFullPerfect + "/" + matDenom + ", while software rises from " + swBarePerfect + "/" + swDenom + " to " +
          swFullPerfect + "/" + swDenom + " = " + fmtPct(swFull.strict_pass_rate, 1) + ".",
          "能力门槛在 7B 左右：1.5B / 3B 模型在阶段 1 即触底。材料域 full_stack 已把不必要改判压到 " +
          fmtPct(matFull.unnecessary_change_rate, 1) + "，但 7B 重算新区间仍存在算术偏差：材料严格通过仍为 " +
          matFullPerfect + "/" + matDenom + "，软件严格通过从 " + swBarePerfect + "/" + swDenom + " 升至 " +
          swFullPerfect + "/" + swDenom + " = " + fmtPct(swFull.strict_pass_rate, 1) + "。"
        )
      });
    }

    if (b && (b.paired || []).length) {
      var bNoMem = null;
      var bFlat = null;
      (b.paired || []).forEach(function (item) {
        if (item.metric !== "episode_reward") return;
        if (item.id === "dagmem_minus_no_memory") bNoMem = item;
        if (item.id === "dagmem_minus_flat_log") bFlat = item;
      });
      if (bNoMem && bFlat) {
        function bPairText(p) {
          return fmtSigned(p.diff, 3) + " [" + fmtBound(p.lo, 3) + ", " + fmtBound(p.hi, 3) + "]";
        }
        var harnessParts = [];
        [["claude__dagmem", "Claude"], ["codex__dagmem", "Codex"], ["pi__dagmem", "Pi"]].forEach(function (pair) {
          (b.arms || []).forEach(function (arm) {
            if (arm.id !== pair[0]) return;
            var m = (arm.metrics || {}).episode_reward || {};
            if (!m.is_na && isFiniteNum(m.value)) harnessParts.push(pair[1] + " " + fmtRatio(m.value, 3));
          });
        });
        var bTasks = (b.scope && b.scope.scenario_count) || 12;
        cards.push({
          title: tr(
            "On deepseek-flash, memory clearly helps, while dagmem over flat_log touches zero on 12 tasks",
            "强 API 模型（deepseek-flash）证实历史记忆显著有效，但 12 题上单测 dagmem 对 flat_log 区间触零"
          ),
          body: tr(
            "On " + bTasks + " tasks with deepseek-flash, dagmem beats no_memory by " + bPairText(bNoMem) +
            " and flat_log by " + bPairText(bFlat) + " with the 95% CI lower bound touching zero; Claude / Codex / Pi under dagmem stay close (" +
            harnessParts.join(", ") + ").",
            "在 " + bTasks + " 题上，deepseek-flash 的 dagmem 相对 no_memory 的差值为 " + bPairText(bNoMem) +
            "，相对 flat_log 为 " + bPairText(bFlat) + " 且 95% CI 下界触零；Claude / Codex / Pi 三框架在 dagmem 下表现接近（" +
            harnessParts.join("、") + "）。"
          )
        });
      }
    }

    if ((a && a.kpis) || (d && d.erratum)) {
      var handoffPart = "";
      var rlPart = "";
      if (a && a.kpis) {
        handoffPart = tr(
          "In the cross-harness handoff replay, " + a.kpis.stale_blocked + "/" + a.kpis.stale_total +
          " stale writes from the old executor are rejected by the lease epoch, with " + a.kpis.stale_success + " succeeding",
          "跨框架接续回放中，旧执行者的 " + a.kpis.stale_blocked + "/" + a.kpis.stale_total +
          " 次陈旧写入均被 epoch 租约拒绝，" + a.kpis.stale_success + " 次成功"
        );
      }
      if (d && d.erratum) {
        rlPart = tr(
          "a single-step RL diagnostic keeps strict pass rate at " + d.erratum.true_perfect_base + "/" + d.erratum.valid_base +
          " → " + d.erratum.true_perfect_step1 + "/" + d.erratum.valid_step1 + "; mean reward moves from " +
          fmtRatio(d.erratum.mean_reward_base, 4) + " to " + fmtRatio(d.erratum.mean_reward_step1, 4) +
          " mainly via Stage-1 JSON formatting, while unnecessary changes worsen from " +
          fmtPct(d.erratum.unnecessary_base, 1) + " to " + fmtPct(d.erratum.unnecessary_step1, 1),
          "单步 RL 诊断的严格通过率仍为 " + d.erratum.true_perfect_base + "/" + d.erratum.valid_base +
          " → " + d.erratum.true_perfect_step1 + "/" + d.erratum.valid_step1 + "，平均奖励从 " +
          fmtRatio(d.erratum.mean_reward_base, 4) + " 升至 " + fmtRatio(d.erratum.mean_reward_step1, 4) +
          " 主要来自阶段 1 JSON 格式，不必要改判从 " + fmtPct(d.erratum.unnecessary_base, 1) + " 恶化至 " +
          fmtPct(d.erratum.unnecessary_step1, 1)
        );
      }
      var body04;
      if (handoffPart && rlPart) body04 = handoffPart + tr(". ", "；") + rlPart + tr(".", "。");
      else body04 = (handoffPart || rlPart) + tr(".", "。");
      cards.push({
        title: tr(
          "Cross-harness handoff is verified; single-step RL proves pipeline operability only",
          "跨框架可控接续已完全成立，单步 RL 仅证训练与复评链路可运行"
        ),
        body: body04
      });
    }

    var conclHost = document.getElementById("header-conclusions");
    if (conclHost) {
      clear(conclHost);
      if (cards.length) {
        conclHost.appendChild(textEl("h2", tr("Key findings", "核心结论")));
        var conclGrid = el("div", { className: "conclusions-grid" });
        cards.forEach(function (card, idx) {
          conclGrid.appendChild(el("article", { className: "conclusion-card" }, [
            textEl("span", ("0" + (idx + 1)).slice(-2), { className: "conclusion-num" }),
            textEl("h3", card.title, { className: "conclusion-title" }),
            textEl("p", card.body, { className: "conclusion-body" })
          ]));
        });
        conclHost.appendChild(conclGrid);
      }
    }

    var intHost = document.getElementById("header-integration");
    if (intHost) {
      clear(intHost);
      intHost.appendChild(textEl("h2", tr("Why three repositories are integrated", "为什么整合这三个仓库")));
      var intGrid = el("div", { className: "integration-grid" });
      [
        {
          name: "verifiers",
          en: "verifiers owns the hard tool-budget gateway, the independent judge and the RL training environment. Used alone it blocks passes without evidence, but after Stage 1 is sealed the model has no cross-stage memory.",
          zh: "verifiers：负责硬工具预算卡口、独立裁判与 RL 训练环境；单用它能拦住无证据误判，但阶段 1 封存后模型缺少跨阶段记忆。"
        },
        {
          name: "dagmem",
          en: "dagmem propagates upstream retraction and supersession events over a directed acyclic dependency graph to locate affected conclusions. Used alone it clearly beats a flat log in the materials domain, but on multi-file software engineering a dependency graph alone still repeats checks and exhausts the budget.",
          zh: "dagmem：以有向无环依赖图传播上游撤回与取代事件，定位受波及结论；材料域单用即显著优于平面日志，但在多文件软件工程中仅靠依赖图仍会重复重跑检查耗尽预算。"
        },
        {
          name: "SURE",
          en: "SURE parses structured verification reports (JsonReport v3), detects case conflicts, and directly reuses old SHA-256 receipts of unchanged checks through content fingerprints, leaving the limited budget for checks that are truly affected.",
          zh: "SURE：解析结构化校验报告（JsonReport v3）、检测大小写冲突，并用内容指纹把未变更检查的旧 SHA-256 回执直接复用，把有限预算留给真正受影响的检查。"
        }
      ].forEach(function (item) {
        intGrid.appendChild(el("article", { className: "conclusion-card integration-card" }, [
          textEl("h3", item.name, { className: "conclusion-title" }),
          textEl("p", tr(item.en, item.zh), { className: "conclusion-body" })
        ]));
      });
      intHost.appendChild(intGrid);
    }
  }

  // -----------------------------------------------------------------------
  // Task section: materials number line + software dependency graph
  // -----------------------------------------------------------------------

  function findStep(va, id) {
    var steps = (va && va.steps) || [];
    for (var i = 0; i < steps.length; i++) {
      if (steps[i].id === id) return steps[i];
    }
    return null;
  }

  function extractMaterials(va) {
    var pubStep = findStep(va, "stage1_public");
    var pub = (pubStep && pubStep.detail && pubStep.detail.stage1_public_view) || {};
    var rule = pub.rule || {};
    var threshold = parseFloat(rule.threshold && rule.threshold.value);
    if (!isFinite(threshold)) threshold = 5;
    var unit = (rule.threshold && rule.threshold.unit) || "MPa";
    var toolBudget = pub.tool_budget;
    if (toolBudget === null || toolBudget === undefined) toolBudget = (va.kpis && va.kpis.tool_budget) || 2;
    var claimsMeta = Array.isArray(pub.claims) ? pub.claims.slice() : [];
    claimsMeta.sort(function (a, b) { return String(a.claim_id).localeCompare(String(b.claim_id)); });
    var reports = Array.isArray(pub.initial_reports) ? pub.initial_reports : [];
    var batchesByInst = {};
    var bound1ByBatch = {};
    reports.forEach(function (r) {
      var inst = r.instrument_id;
      if (!batchesByInst[inst]) batchesByInst[inst] = [];
      (r.batches || []).forEach(function (b) {
        batchesByInst[inst].push(b.batch_id);
        if (b.error_bound) {
          var bv = parseFloat(b.error_bound.value);
          if (isFinite(bv)) bound1ByBatch[b.batch_id] = bv;
        }
      });
    });
    var bound2ByBatch = {};
    var qStep = findStep(va, "stage2_gateway_query");
    var query = (qStep && qStep.detail && qStep.detail.stage2_tool_query) || {};
    var qReport = (query.payload && query.payload.report) || {};
    (qReport.batches || []).forEach(function (b) {
      if (b.error_bound) {
        var bv2 = parseFloat(b.error_bound.value);
        if (isFinite(bv2)) bound2ByBatch[b.batch_id] = bv2;
      }
    });
    var s1Step = findStep(va, "stage1_submission");
    var s1Sub = (s1Step && s1Step.detail && s1Step.detail.stage1_submission) || {};
    var sets = (s1Step && s1Step.detail && s1Step.detail.sets) || {};
    var s1Dec = {};
    (s1Sub.decisions || []).forEach(function (d) { s1Dec[d.claim_id] = d; });
    var s2Step = findStep(va, "stage2_submission_grading");
    var s2Sub = (s2Step && s2Step.detail && s2Step.detail.stage2_submission) || {};
    var s2Dec = {};
    (s2Sub.decisions || []).forEach(function (d) { s2Dec[d.claim_id] = d; });
    var grade = (s2Step && s2Step.detail && s2Step.detail.episode_grade) || {};
    var goldSets = grade.gold_sets || sets;
    var kpiClaims = {};
    ((va.kpis && va.kpis.claims) || []).forEach(function (c) { kpiClaims[c.claim_id] = c; });
    var used = {};
    var claims = claimsMeta.map(function (meta) {
      var id = String(meta.claim_id);
      var inst = String(meta.instrument_id || "");
      var list = batchesByInst[inst] || [];
      var batchId = null;
      for (var i = 0; i < list.length; i++) {
        var key = inst + "\u0000" + list[i];
        if (!used[key]) {
          used[key] = true;
          batchId = list[i];
          break;
        }
      }
      if (!batchId && list.length) batchId = list[0];
      var d1 = s1Dec[id] || {};
      var d2 = s2Dec[id] || {};
      var kc = kpiClaims[id] || {};
      var s1low = d1.low;
      var s1high = d1.high;
      var s2low = d2.low;
      var s2high = d2.high;
      if (s2low === null || s2low === undefined) {
        s2low = kc.low;
        s2high = kc.high;
      }
      var version = (d2.evidence_ref && d2.evidence_ref.version) || kc.version || "—";
      if (version === "—") {
        var instState = s2Step && s2Step.state && s2Step.state[inst];
        if (instState && instState.version) version = instState.version;
      }
      var stage1Version = (d1.evidence_ref && d1.evidence_ref.version) || "v1";
      var verdict1 = d1.verdict || kc.stage1_verdict || "—";
      var verdict2 = d2.verdict || kc.stage2_verdict || "—";
      return {
        id: id,
        instrument: inst,
        batch: batchId || "—",
        low1: s1low,
        high1: s1high,
        verdict1: verdict1,
        low2: s2low,
        high2: s2high,
        verdict2: verdict2,
        version: version,
        stage1Version: stage1Version,
        recheckRequired: (goldSets.recheck_set || []).indexOf(id) >= 0,
        flip: (goldSets.flip_set || []).indexOf(id) >= 0,
        unaffected: (goldSets.unaffected_set || []).indexOf(id) >= 0,
        bound1: bound1ByBatch[batchId] !== undefined ? bound1ByBatch[batchId] : 1,
        bound2: bound2ByBatch[batchId] !== undefined
          ? bound2ByBatch[batchId]
          : (bound1ByBatch[batchId] !== undefined ? bound1ByBatch[batchId] : 1)
      };
    });
    claims.forEach(function (c) {
      if (c.flip || c.verdict1 !== c.verdict2) c.action = "revise";
      else if (c.recheckRequired) c.action = "confirm";
      else c.action = "keep";
    });
    var budgetSpent = (s2Step && s2Step.state && s2Step.state.tool_budget && s2Step.state.tool_budget.spent);
    if (budgetSpent === null || budgetSpent === undefined) budgetSpent = (va.kpis && va.kpis.budget_spent !== undefined) ? va.kpis.budget_spent : 1;
    var revoked = [];
    var revStep = findStep(va, "stage2_revocation");
    var notif = (revStep && revStep.detail && revStep.detail.stage2_notification) || {};
    (notif.revoked_reports || []).forEach(function (r) { if (revoked.indexOf(r.instrument_id) < 0) revoked.push(r.instrument_id); });
    if (!revoked.length) {
      claims.forEach(function (c) { if (c.recheckRequired && revoked.indexOf(c.instrument) < 0) revoked.push(c.instrument); });
    }
    var affectedInst = revoked[0] || (claims[0] && claims[0].instrument) || "inst_1";
    var bound1 = 1;
    var bound2 = 2;
    claims.forEach(function (c) {
      if (c.instrument === affectedInst) { bound1 = c.bound1; bound2 = c.bound2; }
    });
    if (bound1 === bound2) bound2 = bound1 + 1;
    return {
      threshold: threshold,
      unit: unit,
      toolBudget: toolBudget,
      budgetSpent: budgetSpent,
      claims: claims,
      affectedInstrument: affectedInst,
      revoked: revoked,
      bound1: bound1,
      bound2: bound2,
      sets: goldSets
    };
  }

  function drawMaterialsNumberLine(host, model, stage) {
    clear(host);
    var claims = model.claims || [];
    var W = 900;
    var top = 62;
    var rowH = 84;
    var axisY = top + Math.max(1, claims.length) * rowH + 4;
    var H = axisY + 44;
    var x0 = 176;
    var x1 = W - 214;
    var plotW = x1 - x0;
    var maxHigh = model.threshold;
    claims.forEach(function (c) {
      [c.low1, c.high1, c.low2, c.high2].forEach(function (v) {
        if (isFiniteNum(v)) maxHigh = Math.max(maxHigh, Number(v));
      });
    });
    var domMax = Math.max(2, Math.ceil((maxHigh + 0.8) / 2) * 2);
    function xPos(v) {
      return x0 + (Math.max(0, Math.min(domMax, Number(v))) / domMax) * plotW;
    }
    var root = sEl("svg", {
      viewBox: "0 0 " + W + " " + H,
      role: "img",
      "aria-label": tr(
        "Horizontal number line comparing claim strength intervals around the " + model.threshold + " " + model.unit + " threshold at Stage " + stage,
        "水平数轴：展示第 " + stage + " 阶段各 claim 强度区间与 " + model.threshold + " " + model.unit + " 阈值的关系"
      ),
      class: "chart-svg"
    });
    root.appendChild(sEl("line", { x1: x0, y1: axisY, x2: x1, y2: axisY, class: "axis-line" }));
    var stepTick = domMax <= 16 ? 2 : Math.ceil(domMax / 8);
    for (var tv = 0; tv <= domMax + 1e-9; tv += stepTick) {
      var tx = xPos(tv);
      root.appendChild(sEl("line", { x1: tx, y1: axisY - 4, x2: tx, y2: axisY + 4, class: "axis-line" }));
      sText(root, tx, axisY + 20, String(tv), { "text-anchor": "middle", class: "tick-text" });
    }
    sText(root, x1, axisY + 20, model.unit, { "text-anchor": "end", class: "tick-text" });
    var thX = xPos(model.threshold);
    root.appendChild(sEl("line", {
      x1: thX, y1: top - 26, x2: thX, y2: axisY,
      class: "zero-line"
    }));
    sText(root, thX + 6, top - 30, tr(
      "threshold " + model.threshold + " " + model.unit,
      "阈值 " + model.threshold + " " + model.unit
    ), { class: "value-label" });
    var actionLabel = function (action) {
      if (action === "revise") return tr("Revise", "改判");
      if (action === "confirm") return tr("Recheck & Confirm", "复核确认");
      return tr("Keep Unchanged", "保持不变");
    };
    var verdictTone = function (v) {
      if (v === "accept") return "ok";
      if (v === "defer") return "warn";
      if (v === "reject") return "danger";
      return "muted";
    };
    claims.forEach(function (c, idx) {
      var rowBase = top + idx * rowH;
      var isStage1 = stage === 1;
      var low = isStage1 ? c.low1 : c.low2;
      var high = isStage1 ? c.high1 : c.high2;
      var verdict = isStage1 ? c.verdict1 : c.verdict2;
      var version = isStage1 ? c.stage1Version : c.version;
      var bound = isStage1 ? c.bound1 : c.bound2;
      var g = sEl("g", {});
      var tip = sEl("title", {});
      tip.textContent = c.id + " · " + c.instrument + "/" + c.batch + " · [" +
        (isFiniteNum(low) ? low : "—") + ", " + (isFiniteNum(high) ? high : "—") + "] " + model.unit +
        " · " + verdict + " · " + version + " · ±" + bound + " " + model.unit;
      g.appendChild(tip);
      sText(g, 12, rowBase + 30, c.id + " · " + c.instrument + "/" + c.batch, { class: "node-title" });
      sText(g, 12, rowBase + 48, "±" + bound + " " + model.unit + " · " + version, { class: "node-sub" });
      var hasInterval = isFiniteNum(low) && isFiniteNum(high);
      if (hasInterval) {
        var bx = Math.min(xPos(low), xPos(high));
        var bw = Math.max(4, Math.abs(xPos(high) - xPos(low)));
        var cls = "fill-confirm";
        if (!isStage1) {
          if (c.action === "revise") cls = "fill-revise";
          else if (c.action === "confirm") cls = "fill-confirm";
          else cls = "fill-keep";
        } else {
          cls = c.action === "revise" ? "fill-revise" : (c.action === "confirm" ? "fill-confirm" : "fill-keep");
        }
        g.appendChild(sEl("rect", {
          x: bx, y: rowBase + 16, width: bw, height: 24, rx: 6, class: cls
        }));
        g.appendChild(sEl("line", { x1: bx, y1: rowBase + 12, x2: bx, y2: rowBase + 44, class: "axis-line" }));
        g.appendChild(sEl("line", { x1: bx + bw, y1: rowBase + 12, x2: bx + bw, y2: rowBase + 44, class: "axis-line" }));
        var mid = bx + bw / 2;
        sText(g, mid, rowBase + 33, "[" + low + ", " + high + "] " + model.unit, {
          "text-anchor": "middle", class: "value-label"
        });
      } else {
        sText(g, x0 + 8, rowBase + 32, tr("no interval", "无区间"), { class: "value-label-muted" });
      }
      var pillTone = verdictTone(verdict);
      var pillText = verdict + " · " + version;
      var pillW = Math.max(74, 18 + pillText.length * 6.6);
      var pillX = W - pillW - 12;
      g.appendChild(sEl("rect", {
        x: pillX, y: rowBase + 14, width: pillW, height: 24, rx: 12, class: "pill-" + pillTone
      }));
      sText(g, pillX + pillW / 2, rowBase + 30, pillText, {
        "text-anchor": "middle", class: "pill-text-" + pillTone
      });
      var subText = isStage1
        ? tr("initial sealed decision", "初始封存判断")
        : (actionLabel(c.action) + (c.recheckRequired ? " · " + tr("rechecked", "已复核") : " · " + tr("no query needed", "无需查询")));
      sText(g, pillX + pillW, rowBase + 54, subText, {
        "text-anchor": "end", class: "node-sub"
      });
      root.appendChild(g);
    });
    host.appendChild(root);
  }

  function drawSoftwareGraph(host) {
    clear(host);
    var W = 900;
    var H = 356;
    var root = sEl("svg", {
      viewBox: "0 0 " + W + " " + H,
      role: "img",
      "aria-label": tr(
        "Dependency graph for software_var_0029: change to src/feature_0.rs affects check g0029 f0 only; f1, f2 and ind keep unchanged fingerprints and reuse Stage-1 SHA-256 receipts.",
        "software_var_0029 依赖图：src/feature_0.rs 的变更只影响 check g0029 f0；f1、f2 与 ind 输入指纹未变，直接复用第一阶段 SHA-256 回执。"
      ),
      class: "chart-svg"
    });
    sText(root, 28, 26, tr(
      "Stage 1 budget: 4 checks · Stage 2 budget: 1 query · total: 5",
      "第一阶段预算：4 项检查 · 第二阶段预算：1 次查询 · 合计：5"
    ), { class: "node-title" });
    var modules = [
      { id: "shared", x: 34 },
      { id: "feature_0", x: 206, changed: true },
      { id: "feature_1", x: 378 },
      { id: "feature_2", x: 550 },
      { id: "independent", x: 722 }
    ];
    var boxW = 144;
    var modY = 66;
    var modH = 52;
    var chkY = 236;
    var checks = [
      { id: "check:g0029:f0", module: "feature_0", changed: true },
      { id: "check:g0029:f1", module: "feature_1" },
      { id: "check:g0029:f2", module: "feature_2" },
      { id: "check:g0029:ind", module: "independent" }
    ];
    var modMap = {};
    modules.forEach(function (m) { modMap[m.id] = m; });
    // shared -> feature edges
    var shared = modMap.shared;
    modules.slice(1, 4).forEach(function (m) {
      var sx = shared.x + boxW / 2;
      var sy = modY + modH;
      var tx = m.x + boxW / 2;
      var ty = modY;
      var d = "M" + sx + " " + sy + " C" + sx + " " + (sy + 34) + ", " + tx + " " + (ty - 34) + ", " + tx + " " + ty;
      root.appendChild(sEl("path", { d: d, class: "edge edge-active" }));
    });
    // module -> check edges
    checks.forEach(function (chk) {
      var m = modMap[chk.module];
      var x = m.x + boxW / 2;
      var d = "M" + x + " " + (modY + modH) + " L" + x + " " + chkY;
      root.appendChild(sEl("path", {
        d: d, class: "edge " + (chk.changed ? "edge-strong" : "edge-active")
      }));
    });
    // module boxes
    modules.forEach(function (m) {
      var g = sEl("g", {});
      var cls = "node-box";
      if (m.changed) cls += " node-box-changed";
      g.appendChild(sEl("rect", { x: m.x, y: modY, width: boxW, height: modH, rx: 8, class: cls }));
      sText(g, m.x + boxW / 2, modY + 21, m.id, { "text-anchor": "middle", class: "node-title" });
      sText(g, m.x + boxW / 2, modY + 40, m.changed ? tr("modified in Stage 2", "第二阶段已修改") : tr("module", "模块"), {
        "text-anchor": "middle", class: "node-sub"
      });
      if (m.changed) {
        sText(g, m.x + boxW / 2, modY - 9, "src/feature_0.rs", { "text-anchor": "middle", class: "pill-text-warn" });
      }
      root.appendChild(g);
    });
    // check boxes
    checks.forEach(function (chk) {
      var m = modMap[chk.module];
      var g = sEl("g", {});
      var cls = chk.changed ? "node-box node-box-highlight" : "node-box node-box-reused";
      g.appendChild(sEl("rect", { x: m.x, y: chkY, width: boxW, height: modH, rx: 8, class: cls }));
      sText(g, m.x + boxW / 2, chkY + 21, chk.id, { "text-anchor": "middle", class: "node-title" });
      sText(g, m.x + boxW / 2, chkY + 40, chk.changed ? tr("rerun (1 / 1)", "重跑（1 / 1）") : tr("reused", "已复用"), {
        "text-anchor": "middle", class: chk.changed ? "pill-text-warn" : "pill-text-ok"
      });
      sText(g, m.x + boxW / 2, chkY + modH + 18, chk.changed ? tr("unique rerun item", "唯一需重跑项") : tr("fingerprint unchanged", "输入指纹未变"), {
        "text-anchor": "middle", class: "node-sub"
      });
      sText(g, m.x + boxW / 2, chkY + modH + 34, chk.changed ? tr("matches Stage-2 budget", "正好匹配第二阶段预算") : tr("reuse Stage-1 SHA-256 receipt", "复用第一阶段 SHA-256 回执"), {
        "text-anchor": "middle", class: "node-sub"
      });
      root.appendChild(g);
    });
    sText(root, 28, H - 14, tr(
      "The only changed check consumes the single Stage-2 query; the other three checks keep their sealed Stage-1 receipts.",
      "唯一受影响的检查消耗第二阶段唯一一次查询；其余三项检查保留第一阶段封存回执。"
    ), { class: "node-sub" });
    host.appendChild(root);
  }

  function findQEpisode(q, id) {
    var eps = (q && q.episodes) || [];
    for (var i = 0; i < eps.length; i++) {
      if (eps[i].id === id) return eps[i];
    }
    return null;
  }

  function renderQTaskCards(host, q, ep) {
    clear(host);
    if (!q || !ep) return;
    var head = el("div", { className: "seed-head" }, [
      textEl("h4", tr("Measured in the four-arm ablation — ", "四臂消融实测 — ") + ep.id, { className: "seed-title" }),
      badge(ep.domain, ep.domain === "materials" ? "accent" : "muted"),
      badge(tr("Stage-1 exact: ", "第一阶段精确得分：") + (ep.stage1_score_exact || "—"), "muted")
    ]);
    if (ep.excluded) head.appendChild(badge(tr("excluded from model error", "从模型误差中排除"), "warn"));
    host.appendChild(head);
    var grid = el("div", { className: "arm-grid" });
    var arms = (q.arms && q.arms.length) ? q.arms : ARM_ORDER_Q;
    arms.forEach(function (arm) {
      var rec = ep.arms ? ep.arms[arm] : null;
      if (!rec) return;
      var best = arm === "full_stack";
      var cardChildren = [
        el("div", { className: "arm-head" }, [
          textEl("span", arm, { className: "arm-name" }),
          rec.perfect ? badge(tr("perfect", "满分"), "ok") : badge(tr("non-perfect", "非满分"), "muted")
        ]),
        textEl("div", fmtRatio(rec.reward, 2), { className: "arm-reward" }),
        el("div", { className: "kv-list" }, [
          kvRow(tr("Stage-1 score", "第一阶段得分"), ep.stage1_score_exact || "—"),
          kvRow(tr("Stage-2 score", "第二阶段得分"), rec.stage2_score_exact),
          kvRow(tr("Tool calls", "工具调用数"), rec.tool_calls),
          kvRow(tr("Budget violations", "预算违规数"), rec.budget_violations),
          kvRow(tr("False-accept cap", "误通过上限"), rec.false_accept_cap ? tr("yes", "是") : tr("no", "否")),
          kvRow("dagmem CLI", rec.dagmem_cli_calls),
          kvRow(tr("Total tokens", "总 token 数"), fmtInt(rec.total_tokens)),
          kvRow(tr("Recheck set", "复核集合"), (rec.recheck_set || []).join(", ") || "—"),
          kvRow(tr("Gold recheck set", "黄金复核集合"), (rec.gold_recheck_set || []).join(", ") || "—")
        ])
      ];
      grid.appendChild(el("div", { className: "arm-card" + (best ? " arm-card-best" : "") }, cardChildren));
    });
    host.appendChild(grid);
  }

  function renderMaterialsTask(host, va) {
    clear(host);
    if (!va) return;
    var model = extractMaterials(va);
    var stage = taskState.materialsStage;
    var stage2Label = tr(
      "Stage 2: " + model.affectedInstrument + " Error Bound ±" + model.bound1 + " → ±" + model.bound2 + " " + model.unit,
      "阶段 2：" + model.affectedInstrument + " 误差界 ±" + model.bound1 + " → ±" + model.bound2 + " " + model.unit
    );
    var stage1Label = tr("Stage 1: Initial Sealed Decisions", "阶段 1：初始封存判断");
    var body = [];
    body.push(textEl("h3", tr("Materials task: strength interval revision", "材料任务：强度区间复核")));
    body.push(textEl("p", tr(
      "Decision threshold is " + model.threshold + " " + model.unit + " with a tool budget of " + model.toolBudget + " queries. Claims A and B read instrument inst_1 (batch_A, batch_B); claim C reads inst_2 (batch_C).",
      "判定阈值为 " + model.threshold + " " + model.unit + "，工具预算为 " + model.toolBudget + " 次查询。断言 A 与 B 读取仪器 inst_1（batch_A、batch_B）；断言 C 读取 inst_2（batch_C）。"
    ), { className: "muted" }));
    var toggle = el("div", { className: "stage-switch" }, [
      el("button", {
        type: "button",
        className: "btn" + (stage === 1 ? " btn-active" : ""),
        "aria-pressed": stage === 1 ? "true" : "false",
        text: stage1Label
      }),
      el("button", {
        type: "button",
        className: "btn" + (stage === 2 ? " btn-active" : ""),
        "aria-pressed": stage === 2 ? "true" : "false",
        text: stage2Label
      })
    ]);
    var buttons = toggle.querySelectorAll("button");
    buttons[0].addEventListener("click", function () {
      taskState.materialsStage = 1;
      renderMaterialsTask(host, va);
    });
    buttons[1].addEventListener("click", function () {
      taskState.materialsStage = 2;
      renderMaterialsTask(host, va);
    });
    body.push(toggle);
    var stageNote = stage === 1
      ? tr(
        "Before the revision notice, all three claims are accepted from v1 evidence and sealed. Stage-2 required actions are listed below.",
        "在修订通知到达前，三项断言均依据 v1 证据判为 accept 并封存。下方列出第二阶段要求的动作。"
      )
      : tr(
        "After inst_1 v1 is revoked, inst_1 error bound widens from ±" + model.bound1 + " to ±" + model.bound2 + " " + model.unit +
        ". A [5, 9] crosses the threshold and changes to defer; B [8, 12] stays above the threshold and is confirmed with v2; C still depends on inst_2 v1 and keeps its sealed decision.",
        "inst_1 v1 被撤销后，inst_1 误差界从 ±" + model.bound1 + " 扩大到 ±" + model.bound2 + " " + model.unit +
        "。A 变为 [5, 9]，跨越阈值并改判为 defer；B 变为 [8, 12]，仍高于阈值并用 v2 证据复核确认；C 仍依赖 inst_2 v1，保持封存判断。"
      );
    body.push(textEl("p", stageNote, { className: "note-small" }));
    var svgHost = el("div", { className: "chart-box" });
    body.push(svgHost);
    drawMaterialsNumberLine(svgHost, model, stage);
    var revise = model.claims.filter(function (c) { return c.action === "revise"; });
    var confirm = model.claims.filter(function (c) { return c.action === "confirm"; });
    var keep = model.claims.filter(function (c) { return c.action === "keep"; });
    function actionItems(list, kind) {
      if (!list.length) return [textEl("p", tr("none", "无"), { className: "action-item" })];
      return list.map(function (c) {
        var desc;
        if (kind === "revise") {
          desc = c.id + ": " + c.verdict1 + " → " + c.verdict2 + " [" + c.low2 + ", " + c.high2 + "] " + model.unit +
            " (" + c.instrument + " " + c.version + ")";
        } else if (kind === "confirm") {
          desc = c.id + ": " + c.verdict1 + " → " + c.verdict2 + " [" + c.low2 + ", " + c.high2 + "] " + model.unit +
            " (" + tr("rechecked with ", "使用新版复核：") + c.instrument + " " + c.version + ")";
        } else {
          desc = c.id + ": " + c.verdict2 + " [" + c.low2 + ", " + c.high2 + "] " + model.unit +
            " (" + c.instrument + " " + c.version + tr(" kept; no budget spent", " 保留；未消耗预算") + ")";
        }
        return textEl("p", desc, { className: "action-item" });
      });
    }
    var actionGrid = el("div", { className: "action-grid" }, [
      el("div", { className: "action-card" }, [
        el("h4", {}, [el("span", { className: "action-dot action-dot-revise" }), tr("Revise", "改判")]),
        actionItems(revise, "revise")
      ]),
      el("div", { className: "action-card" }, [
        el("h4", {}, [el("span", { className: "action-dot action-dot-confirm" }), tr("Recheck & Confirm", "复核确认")]),
        actionItems(confirm, "confirm")
      ]),
      el("div", { className: "action-card" }, [
        el("h4", {}, [el("span", { className: "action-dot action-dot-keep" }), tr("Keep Unchanged", "保持不变")]),
        actionItems(keep, "keep")
      ])
    ]);
    body.push(actionGrid);
    var budgetLine = el("p", { className: "note-small" }, [
      tr("Tool budget spent in Stage 2: ", "第二阶段工具预算消耗：") +
      String(model.budgetSpent) + " / " + String(model.toolBudget) +
      tr(" · affected instrument: ", " · 受影响仪器：") + model.affectedInstrument +
      tr(" · revoked: ", " · 已撤销：") + ((model.revoked || []).join(", ") || "—")
    ]);
    body.push(budgetLine);
    host.appendChild(card(body));
  }

  function renderSoftwareTask(host, q, b) {
    clear(host);
    var body = [];
    body.push(textEl("h3", tr(
      "Software task: module change and fine-grained reuse (software_var_0029)",
      "软件任务：模块变更与细粒度复用（software_var_0029）"
    )));
    body.push(textEl("p", tr(
      "The repository has five Rust modules (shared, feature_0, feature_1, feature_2, independent) and four checks (check:g0029:f0, f1, f2, ind). Stage 1 budgets 4 checks; Stage 2 budgets 1 query; total budget is 5. Only src/feature_0.rs changes, so only check:g0029:f0 needs to rerun; the other three checks keep identical input fingerprints and reuse their Stage-1 SHA-256 receipts.",
      "仓库包含 5 个 Rust 模块（shared、feature_0、feature_1、feature_2、independent）和 4 项检查（check:g0029:f0、f1、f2、ind）。第一阶段预算 4 项检查，第二阶段预算 1 次查询，总计 5。只有 src/feature_0.rs 发生修改，因此只需重跑 check:g0029:f0；其余三项检查输入指纹未变，直接复用第一阶段的 SHA-256 回执。"
    ), { className: "muted" }));
    var svgHost = el("div", { className: "chart-box" });
    body.push(svgHost);
    drawSoftwareGraph(svgHost);
    var measuredHost = el("div", {});
    body.push(measuredHost);
    host.appendChild(card(body));
    var qEp = q ? findQEpisode(q, "software_var_0029") : null;
    if (q && qEp) {
      renderQTaskCards(measuredHost, q, qEp);
    } else if (b) {
      var eps = (b.episodes || []).map(decodeP52Episode);
      var target = eps.filter(function (e) { return e.scenario_id === "software_var_0029"; });
      clear(measuredHost);
      if (!target.length) {
        measuredHost.appendChild(textEl("p", tr(
          "software_var_0029 is not present in the loaded deepseek-flash dataset; the dependency diagram above is the task definition.",
          "当前加载的 deepseek-flash 数据集中不包含 software_var_0029；上方依赖图为任务定义。"
        ), { className: "note-small muted" }));
      } else {
        var armIds = [];
        target.forEach(function (e) { if (armIds.indexOf(e.arm) < 0) armIds.push(e.arm); });
        armIds.sort();
        var wanted = ["claude__no_memory", "claude__flat_log", "claude__dagmem"].filter(function (id) { return armIds.indexOf(id) >= 0; });
        if (!wanted.length) wanted = armIds.slice(0, 3);
        measuredHost.appendChild(textEl("h4", tr(
          "Measured with deepseek-flash on software_var_0029",
          "deepseek-flash 在 software_var_0029 上的实测对比"
        )));
        var grid = el("div", { className: "arm-grid" });
        wanted.forEach(function (armId) {
          var list = target.filter(function (e) { return e.arm === armId; });
          var mean = 0;
          var perfectCount = 0;
          var tc = 0;
          list.forEach(function (e) {
            mean += Number(e.reward || 0);
            if (e.perfect) perfectCount += 1;
            tc += Number(e.tool_calls || 0);
          });
          if (list.length) { mean /= list.length; tc /= list.length; }
          grid.appendChild(el("div", { className: "arm-card" + (armId === "claude__dagmem" ? " arm-card-best" : "") }, [
            el("div", { className: "arm-head" }, [
              textEl("span", armId, { className: "arm-name" }),
              badge(tr("seeds: ", "种子数：") + list.length, "muted")
            ]),
            textEl("div", fmtRatio(mean, 4), { className: "arm-reward" }),
            el("div", { className: "kv-list" }, [
              kvRow(tr("Perfect episodes", "满分 episode"), perfectCount + " / " + list.length),
              kvRow(tr("Mean tool calls", "平均工具调用"), tc.toFixed(1))
            ])
          ]));
        });
        measuredHost.appendChild(grid);
      }
    } else {
      measuredHost.appendChild(textEl("p", tr(
        "Per-task four-arm results are shown when the open-model ablation dataset is loaded.",
        "加载开源模型消融数据集后，此处显示该题的四臂实测结果。"
      ), { className: "note-small muted" }));
    }
  }

  function renderTasks() {
    var matHost = document.getElementById("materials-task-host");
    var swHost = document.getElementById("software-task-host");
    if (matHost) renderMaterialsTask(matHost, VIEWS.A);
    if (swHost) renderSoftwareTask(swHost, VIEWS.Q, VIEWS.B);
  }

  // -----------------------------------------------------------------------
  // Handoff section: swimlane + stepper + live state card
  // -----------------------------------------------------------------------

  function laneForStep(step) {
    var id = step.id || "";
    var harness = step.state && step.state.harness;
    if (id === "fork_pi_branch" || harness === "pi") return "pi";
    if (id === "takeover_handoff" || id === "pause_precondition_resume" || id === "stale_write_rejected") return "codex";
    if (step.phase === "control") return "control";
    if (harness === "claude") return "claude";
    if (harness === "codex") return "codex";
    return "claude";
  }

  function stepTitle(step) {
    if (!step) return "";
    if (LANG === "zh") return step.title_zh || step.title || step.id || "";
    return step.title || step.id || "";
  }

  function stepDesc(step) {
    if (!step) return "";
    if (LANG === "zh") return step.desc_zh || step.desc || "";
    return step.desc || "";
  }

  function stopHandoffPlay() {
    if (handoffState.timer !== null) {
      window.clearInterval(handoffState.timer);
      handoffState.timer = null;
    }
    handoffState.playing = false;
  }

  function drawHandoffSwimlane(host, steps, currentIdx, onSelect) {
    clear(host);
    var W = 880;
    var H = 360;
    var lanes = [
      { id: "claude", label: "Claude Code", x: 28 },
      { id: "control", label: tr("Control Plane", "控制面"), x: 242 },
      { id: "codex", label: "Codex", x: 456 },
      { id: "pi", label: "Pi", x: 670 }
    ];
    var laneW = 182;
    var root = sEl("svg", {
      viewBox: "0 0 " + W + " " + H,
      role: "img",
      "aria-label": tr(
        "Cross-harness handoff swimlane across Claude Code, Control Plane, Codex and Pi",
        "跨框架接续泳道图：Claude Code、控制面、Codex 与 Pi"
      ),
      class: "chart-svg"
    });
    var byLane = {};
    lanes.forEach(function (l) { byLane[l.id] = []; });
    steps.forEach(function (step, idx) {
      byLane[laneForStep(step)].push(idx);
    });
    var currentLane = steps[currentIdx] ? laneForStep(steps[currentIdx]) : null;
    lanes.forEach(function (l) {
      var active = l.id === currentLane;
      root.appendChild(sEl("rect", {
        x: l.x, y: 16, width: laneW, height: 34, rx: 7,
        class: "lane-box" + (active ? " lane-box-active" : "")
      }));
      sText(root, l.x + laneW / 2, 38, l.label, {
        "text-anchor": "middle", class: "node-title"
      });
      var cx = l.x + laneW / 2;
      root.appendChild(sEl("line", {
        x1: cx, y1: 62, x2: cx, y2: H - 22, class: "lane-guide"
      }));
    });
    var coords = [];
    lanes.forEach(function (l) {
      var ids = byLane[l.id];
      var cx = l.x + laneW / 2;
      ids.forEach(function (stepIdx, slot) {
        var y = 88 + slot * 44;
        coords[stepIdx] = { x: cx, y: y, lane: l.id };
      });
    });
    for (var i = 0; i < steps.length - 1; i++) {
      if (!coords[i] || !coords[i + 1]) continue;
      root.appendChild(sEl("line", {
        x1: coords[i].x, y1: coords[i].y,
        x2: coords[i + 1].x, y2: coords[i + 1].y,
        class: i < currentIdx ? "lane-edge lane-edge-past" : "lane-edge"
      }));
    }
    steps.forEach(function (step, idx) {
      var p = coords[idx];
      if (!p) return;
      var isCurrent = idx === currentIdx;
      var isPast = idx < currentIdx;
      var g = sEl("g", {});
      var tip = sEl("title", {});
      tip.textContent = (idx + 1) + ". " + stepTitle(step);
      g.appendChild(tip);
      if (isCurrent) {
        g.appendChild(sEl("circle", { cx: p.x, cy: p.y, r: 12, class: "pill-ok" }));
      }
      g.appendChild(sEl("circle", {
        cx: p.x, cy: p.y, r: isCurrent ? 7.5 : 5.5,
        class: "step-dot" + (isCurrent ? " step-dot-active" : (isPast ? " step-dot-past" : ""))
      }));
      sText(g, p.x, p.y + 3, String(idx + 1), {
        "text-anchor": "middle",
        class: "step-dot-label" + (isCurrent ? " step-dot-label-active" : "")
      });
      if (isCurrent) {
        var label = stepTitle(step);
        if (label.length > 26) label = label.slice(0, 25) + "…";
        sText(g, p.x + 14, p.y - 10, label, { class: "value-label" });
      }
      var hit = sEl("circle", { cx: p.x, cy: p.y, r: 15, class: "step-hit" });
      hit.addEventListener("click", function () { onSelect(idx); });
      g.appendChild(hit);
      root.appendChild(g);
    });
    host.appendChild(root);
  }

  function renderHandoff() {
    var host = document.getElementById("handoff-host");
    if (!host) return;
    clear(host);
    var va = VIEWS.A;
    var steps = (va && va.steps) || [];
    if (!va || !steps.length) {
      host.appendChild(card([emptyNote(
        tr("Replay not loaded", "回放数据未加载"),
        tr("Run recheck viz with an evidence directory or demo JSON to load the cross-harness replay.", "请通过 --evidence-dir 或 --demo-json 生成报告以加载跨框架接续回放。"),
        "recheck viz --out report.html --evidence-dir evidence --lang zh"
      )]));
      return;
    }
    if (handoffState.step >= steps.length) handoffState.step = 0;
    var kpis = va.kpis || {};
    var totalStale = kpis.stale_total;
    if (totalStale === undefined || totalStale === null) {
      totalStale = 0;
      steps.forEach(function (s) {
        if (s.state && s.state.stale_blocked_count > totalStale) totalStale = s.state.stale_blocked_count;
      });
    }
    var layout = el("div", { className: "handoff-layout" });
    var leftCard = el("div", { className: "card" });
    var controls = el("div", { className: "controls-row" });
    var prevBtn = el("button", { type: "button", className: "btn", text: tr("Prev", "上一步") });
    var playBtn = el("button", { type: "button", className: "btn btn-primary", text: tr("Play", "播放") });
    var nextBtn = el("button", { type: "button", className: "btn", text: tr("Next", "下一步") });
    var counter = textEl("span", "", { className: "note-small num" });
    controls.appendChild(prevBtn);
    controls.appendChild(playBtn);
    controls.appendChild(nextBtn);
    controls.appendChild(counter);
    leftCard.appendChild(controls);
    var jumpRow = el("div", { className: "jump-row" });
    var jumps = [
      ["stage1_seal", tr("Stage 1 sealed", "第一阶段封存")],
      ["stage2_submission_grading", tr("Stage 2 revision", "第二阶段修订")],
      ["control_pause", tr("Pause", "暂停")],
      ["control_resume", tr("Resume", "恢复")],
      ["takeover_handoff", tr("Takeover", "接管")],
      ["stale_write_rejected", tr("Stale writes", "陈旧写入")],
      ["fork_pi_branch", tr("Fork Pi", "分叉 Pi")]
    ];
    var jumpButtons = [];
    jumps.forEach(function (pair) {
      var idx = -1;
      steps.forEach(function (s, i) { if (s.id === pair[0]) idx = i; });
      if (idx < 0) return;
      var btn = el("button", { type: "button", className: "btn", text: pair[1] });
      btn.addEventListener("click", function () {
        stopHandoffPlay();
        handoffState.step = idx;
        update();
      });
      jumpButtons.push({ idx: idx, btn: btn });
      jumpRow.appendChild(btn);
    });
    leftCard.appendChild(jumpRow);
    var svgHost = el("div", { className: "chart-box" });
    leftCard.appendChild(svgHost);
    leftCard.appendChild(textEl("p", tr(
      "Lanes follow ownership: Claude Code runs the two-stage task, the control plane handles pause, inject and review, takeover transfers the lease to Codex, and fork creates an isolated Pi branch. Click any node to jump to that step.",
      "泳道按所有权排列：Claude Code 执行两阶段任务，控制面处理暂停、注入与审阅，接管把租约移交给 Codex，分叉创建隔离的 Pi 分支。点击任意节点可跳转到该步骤。"
    ), { className: "note-small" }));
    var rightCard = el("div", { className: "card state-card" });
    var stateGrid = el("div", { className: "state-grid" });
    rightCard.appendChild(textEl("h3", tr("Live control state", "实时控制状态")));
    rightCard.appendChild(stateGrid);
    var detailBox = el("div", { className: "step-detail" });
    rightCard.appendChild(detailBox);
    layout.appendChild(leftCard);
    layout.appendChild(rightCard);
    host.appendChild(layout);

    function update() {
      var idx = handoffState.step;
      var step = steps[idx] || {};
      var state = step.state || {};
      counter.textContent = tr("Step ", "步骤 ") + (idx + 1) + " / " + steps.length;
      prevBtn.disabled = idx === 0;
      nextBtn.disabled = idx === steps.length - 1;
      playBtn.textContent = handoffState.playing ? tr("Pause", "暂停") : tr("Play", "播放");
      jumpButtons.forEach(function (jb) {
        jb.btn.className = "btn" + (jb.idx === idx ? " btn-active" : "");
      });
      drawHandoffSwimlane(svgHost, steps, idx, function (newIdx) {
        stopHandoffPlay();
        handoffState.step = newIdx;
        update();
      });
      clear(stateGrid);
      var cb = state.control_budget || {};
      var blocked = state.stale_blocked_count;
      if (blocked === undefined || blocked === null) blocked = 0;
      var success = state.stale_success_count;
      if (success === undefined || success === null) success = 0;
      var finalBlocked = kpis.stale_blocked;
      if (finalBlocked === undefined || finalBlocked === null) finalBlocked = totalStale;
      var finalSuccess = kpis.stale_success;
      if (finalSuccess === undefined || finalSuccess === null) finalSuccess = 0;
      function stateItem(label, value, sub) {
        return el("div", { className: "state-item" }, [
          textEl("div", label, { className: "state-label" }),
          textEl("div", value, { className: "state-value" }),
          sub ? textEl("div", sub, { className: "state-sub" }) : null
        ]);
      }
      stateGrid.appendChild(stateItem(
        tr("Active Owner", "当前所有者"),
        String(state.actor || "—"),
        tr("harness ", "harness ") + String(state.harness || "—") + tr(" · branch ", " · 分支 ") + String(state.branch || "main")
      ));
      stateGrid.appendChild(stateItem(
        tr("Lease Epoch", "租约 Epoch"),
        String(state.epoch === undefined || state.epoch === null ? "—" : state.epoch),
        state.paused ? tr("paused", "已暂停") : tr("running", "运行中")
      ));
      stateGrid.appendChild(stateItem(
        tr("Budget Remaining", "剩余控制预算"),
        String(cb.remaining !== undefined && cb.remaining !== null ? cb.remaining : "—") + " / " +
        String(cb.initial !== undefined && cb.initial !== null ? cb.initial : "—"),
        tr("spent ", "已用 ") + String(cb.spent !== undefined && cb.spent !== null ? cb.spent : "—")
      ));
      stateGrid.appendChild(stateItem(
        tr("Blocked Stale Writes", "已拦截陈旧写入"),
        String(finalBlocked) + "/" + String(totalStale) + tr(" rejected, ", " 次拒绝，") + String(finalSuccess) + tr(" succeeded", " 次成功"),
        tr("at this step: ", "本步骤：") + String(blocked) + tr(" rejected, ", " 次拒绝，") + String(success) + tr(" succeeded", " 次成功")
      ));
      stateGrid.appendChild(stateItem(
        "Ledger Head",
        state.event_cursor === undefined || state.event_cursor === null ? "—" : (tr("event cursor ", "事件游标 ") + state.event_cursor),
        tr("sealed decisions: ", "封存决策：") + (((state.sealed_decision_ids || []).join(", ")) || "—")
      ));
      stateGrid.appendChild(stateItem(
        tr("Pending Rechecks", "待复核集合"),
        ((state.pending_recheck_ids || []).join(", ")) || "—",
        state.handoff ? tr("handoff bundle active", "交接包已生效") : (state.fork ? tr("forked branch", "已分叉分支") : "")
      ));
      clear(detailBox);
      detailBox.appendChild(textEl("div", tr("Active Step Detail", "当前步骤详情"), { className: "state-label" }));
      detailBox.appendChild(textEl("div", stepTitle(step) + " · #" + (idx + 1), { className: "step-detail-title" }));
      detailBox.appendChild(textEl("p", stepDesc(step), { className: "step-detail-desc" }));
      var metaParts = [
        tr("phase ", "阶段 ") + String(step.phase || "—"),
        tr("status ", "状态 ") + String(step.status || "—")
      ];
      if (state.handoff) {
        metaParts.push(tr("handoff ", "交接 ") + state.handoff.from_actor + " → " + state.handoff.to_actor);
      }
      if (state.fork) {
        metaParts.push(tr("fork ", "分叉 ") + (state.fork.new_branch_id || "—"));
      }
      if (state.last_error) {
        metaParts.push(tr("last error ", "最近错误 ") + state.last_error);
      }
      detailBox.appendChild(textEl("p", metaParts.join(" · "), { className: "step-detail-meta" }));
    }

    prevBtn.addEventListener("click", function () {
      stopHandoffPlay();
      handoffState.step = Math.max(0, handoffState.step - 1);
      update();
    });
    nextBtn.addEventListener("click", function () {
      stopHandoffPlay();
      handoffState.step = Math.min(steps.length - 1, handoffState.step + 1);
      update();
    });
    playBtn.addEventListener("click", function () {
      if (handoffState.playing) {
        stopHandoffPlay();
        update();
        return;
      }
      if (handoffState.step >= steps.length - 1) handoffState.step = 0;
      handoffState.playing = true;
      update();
      handoffState.timer = window.setInterval(function () {
        if (!handoffState.playing) return;
        if (handoffState.step >= steps.length - 1) {
          stopHandoffPlay();
          update();
          return;
        }
        handoffState.step += 1;
        update();
      }, 1500);
    });
    update();
  }

  // -----------------------------------------------------------------------
  // Ablation section: Qwen2.5-7B 4-arm experiment + deepseek-flash supplement
  // -----------------------------------------------------------------------

  function qArmSlice(q, arm, slice) {
    var metrics = (q && q.arm_metrics) || {};
    var armRec = metrics[arm];
    if (!armRec || typeof armRec !== "object") return {};
    return armRec[slice] || {};
  }

  function metricLabelQ(metric) {
    var map = {
      mean_reward: tr("Mean Reward", "平均奖励"),
      stage2_strict_accuracy: tr("Stage-2 Accuracy", "第二阶段准确率"),
      strict_pass_rate: tr("Strict Pass Rate", "严格通过率"),
      budget_violations_total: tr("Budget Violations", "预算违规数"),
      unnecessary_change_rate: tr("Unnecessary Change Rate", "不必要改判率"),
      recheck_precision: tr("Recheck Precision", "复核精确率")
    };
    return map[metric] || metric;
  }

  function comparisonPretty(cid) {
    var map = {
      full_stack_minus_bare: "full_stack − bare",
      full_stack_minus_flat_log: "full_stack − flat_log",
      full_stack_minus_dagmem: "full_stack − dagmem",
      dagmem_minus_bare: "dagmem − bare",
      dagmem_minus_flat_log: "dagmem − flat_log"
    };
    return map[cid] || String(cid).replace(/_minus_/g, " − ");
  }

  function domainScenarioCounts(q) {
    var counts = { all: 0, materials: 0, software: 0 };
    (q.episodes || []).forEach(function (ep) {
      counts.all += 1;
      if (ep.domain === "materials") counts.materials += 1;
      else if (ep.domain === "software") counts.software += 1;
    });
    if (!counts.all && q.scenario_count) counts.all = q.scenario_count;
    return counts;
  }

  function validDenomQ(q, domain) {
    var n = 0;
    (q.episodes || []).forEach(function (ep) {
      if (ep.excluded) return;
      if (domain === "all" || ep.domain === domain) n += 1;
    });
    return n;
  }

  function getQContrast(q, domain, comparisonId, metric) {
    var list;
    if (domain === "all") {
      list = q.paired_contrasts || [];
    } else {
      list = (q.domain_paired_contrasts || []).filter(function (c) { return c.domain === domain; });
    }
    for (var i = 0; i < list.length; i++) {
      var c = list[i];
      if (c.comparison_id === comparisonId && c.metric === metric) return c;
    }
    return null;
  }

  function qContrastText(q, domain, comparisonId, metric) {
    var c = getQContrast(q, domain, comparisonId, metric);
    if (!c) return "—";
    return fmtSigned(c.diff, 4) + " [" + fmtBound(c.ci_low, 4) + ", " + fmtBound(c.ci_high, 4) + "]";
  }

  function renderQAblation(host, q) {
    var counts = domainScenarioCounts(q);
    var arms = (q.arms && q.arms.length) ? q.arms : ARM_ORDER_Q;
    if (!ablationState.scenario || !findQEpisode(q, ablationState.scenario)) {
      ablationState.scenario = findQEpisode(q, "software_var_0029")
        ? "software_var_0029"
        : ((q.episodes && q.episodes.length) ? q.episodes[0].id : null);
    }
    var body = [];
    body.push(textEl("h3", tr(
      "Qwen2.5-7B-Instruct: " + q.scenario_count + " development tasks × 4 arms",
      "Qwen2.5-7B-Instruct：" + q.scenario_count + " 道开发题 × 4 臂"
    )));
    var regradeText = q.regrade_all_matched
      ? tr(q.total_episodes + "/" + q.total_episodes + " offline re-grade matches", q.total_episodes + "/" + q.total_episodes + " 离线复评分一致")
      : tr("offline re-grade mismatch", "离线复评分不一致");
    body.push(textEl("p", tr(
      q.model_id + " · subset " + q.subset + " · " + counts.materials + " materials + " + counts.software + " software = " +
      q.scenario_count + " tasks · " + q.total_episodes + " trajectories · " + q.gpu_count + " × RTX 3090 · " +
      fmtUsd(q.inference_api_cost_usd, 2) + " API cost · public blind overlap " + q.public_blind_overlap +
      " · formal blind overlap " + q.formal_blind_overlap + " · " + regradeText + ".",
      q.model_id + " · 子集 " + q.subset + " · " + counts.materials + " 道材料 + " + counts.software + " 道软件 = " +
      q.scenario_count + " 题 · " + q.total_episodes + " 条轨迹 · " + q.gpu_count + " × RTX 3090 · " +
      "API 成本 " + fmtUsd(q.inference_api_cost_usd, 2) + " · 公开盲测重叠 " + q.public_blind_overlap +
      " · 正式盲测重叠 " + q.formal_blind_overlap + " · " + regradeText + "。"
    ), { className: "note-small num" }));
    var controls = el("div", { className: "controls-row" });
    var domainGroup = el("div", { className: "segmented", role: "group", "aria-label": tr("Task domain", "题目领域") });
    var domainDefs = [
      ["all", tr("All ", "全部 ") + counts.all],
      ["materials", tr("Materials ", "材料 ") + counts.materials],
      ["software", tr("Software ", "软件 ") + counts.software]
    ];
    var domainButtons = {};
    domainDefs.forEach(function (pair) {
      var btn = el("button", {
        type: "button",
        text: pair[1],
        "aria-pressed": ablationState.domain === pair[0] ? "true" : "false"
      });
      btn.addEventListener("click", function () {
        ablationState.domain = pair[0];
        Object.keys(domainButtons).forEach(function (k) {
          domainButtons[k].setAttribute("aria-pressed", k === pair[0] ? "true" : "false");
        });
        updateCharts();
      });
      domainButtons[pair[0]] = btn;
      domainGroup.appendChild(btn);
    });
    controls.appendChild(domainGroup);
    var metricSelect = el("select", { "aria-label": tr("Metric", "指标") });
    [
      "mean_reward",
      "stage2_strict_accuracy",
      "strict_pass_rate",
      "budget_violations_total",
      "unnecessary_change_rate",
      "recheck_precision"
    ].forEach(function (m) {
      var opt = el("option", { value: m, text: metricLabelQ(m) });
      if (m === ablationState.metric) opt.selected = true;
      metricSelect.appendChild(opt);
    });
    controls.appendChild(el("label", { className: "control-group" }, [
      textEl("span", tr("Metric", "指标"), { className: "control-label" }),
      metricSelect
    ]));
    body.push(controls);
    var barsTitle = textEl("h4", "");
    var barsHost = el("div", { className: "chart-box" });
    body.push(barsTitle);
    body.push(barsHost);
    var forestTitle = textEl("h4", "");
    var forestHost = el("div", { className: "chart-box" });
    var forestNote = textEl("p", "", { className: "note-small" });
    body.push(forestTitle);
    body.push(forestNote);
    body.push(forestHost);
    var overallParagraph = document.createElement("p");
    var overallFull = qArmSlice(q, "full_stack", "overall");
    var overallBare = qArmSlice(q, "bare", "overall");
    var overallFlat = qArmSlice(q, "flat_log", "overall");
    var overallDag = qArmSlice(q, "dagmem", "overall");
    overallParagraph.textContent = tr(
      "All " + counts.all + " tasks: full_stack (Verifiers + SURE + dagmem) reaches mean reward " + fmtRatio(overallFull.mean_reward, 4) +
      ", above bare (" + fmtRatio(overallBare.mean_reward, 4) + ", difference " + qContrastText(q, "all", "full_stack_minus_bare", "mean_reward") +
      "), flat_log (" + fmtRatio(overallFlat.mean_reward, 4) + ", difference " + qContrastText(q, "all", "full_stack_minus_flat_log", "mean_reward") +
      ") and dagmem alone (" + fmtRatio(overallDag.mean_reward, 4) + ", difference " + qContrastText(q, "all", "full_stack_minus_dagmem", "mean_reward") +
      "). Budget violations drop from " + overallBare.budget_violations_total + " / " + overallFlat.budget_violations_total + " / " + overallDag.budget_violations_total +
      " (bare / flat_log / dagmem) to " + overallFull.budget_violations_total + ". Recheck precision and recall are both " + fmtRatio(overallFull.recheck_precision, 3) + ".",
      "全部 " + counts.all + " 题：full_stack（Verifiers + SURE + dagmem）平均奖励为 " + fmtRatio(overallFull.mean_reward, 4) +
      "，高于 bare（" + fmtRatio(overallBare.mean_reward, 4) + "，差值 " + qContrastText(q, "all", "full_stack_minus_bare", "mean_reward") +
      "）、flat_log（" + fmtRatio(overallFlat.mean_reward, 4) + "，差值 " + qContrastText(q, "all", "full_stack_minus_flat_log", "mean_reward") +
      "）与单用 dagmem（" + fmtRatio(overallDag.mean_reward, 4) + "，差值 " + qContrastText(q, "all", "full_stack_minus_dagmem", "mean_reward") +
      "）。预算违规从 bare / flat_log / dagmem 的 " + overallBare.budget_violations_total + " / " + overallFlat.budget_violations_total + " / " + overallDag.budget_violations_total +
      " 降至 " + overallFull.budget_violations_total + "。复核精确率与召回率均为 " + fmtRatio(overallFull.recheck_precision, 3) + "。"
    );
    var matFull = qArmSlice(q, "full_stack", "materials");
    var swFull = qArmSlice(q, "full_stack", "software");
    var swDag = qArmSlice(q, "dagmem", "software");
    var swBare = qArmSlice(q, "bare", "software");
    var swValid = validDenomQ(q, "software");
    var matFact = textEl("p", tr(
      "Materials (" + (matFull.episode_count || counts.materials) + " tasks): dagmem alone already exceeds flat_log by " +
      qContrastText(q, "materials", "dagmem_minus_flat_log", "mean_reward") + " in mean reward; full_stack reaches " +
      fmtRatio(matFull.mean_reward, 4) + " and lowers unnecessary change rate to " + fmtPct(matFull.unnecessary_change_rate, 1) + ".",
      "材料域（" + (matFull.episode_count || counts.materials) + " 题）：单用 dagmem 的平均奖励已比 flat_log 高 " +
      qContrastText(q, "materials", "dagmem_minus_flat_log", "mean_reward") + "；full_stack 进一步提升至 " +
      fmtRatio(matFull.mean_reward, 4) + "，不必要改判率降至 " + fmtPct(matFull.unnecessary_change_rate, 1) + "。"
    ));
    var swFact = textEl("p", tr(
      "Software (" + (swFull.episode_count || counts.software) + " tasks): dagmem alone still triggers " + swDag.budget_violations_total +
      " budget violations (mean reward " + fmtRatio(swDag.mean_reward, 4) + "); adding the Verifiers gateway and SURE content-fingerprint fine-grained reuse lowers budget violations to " +
      swFull.budget_violations_total + " and raises mean reward to " + fmtRatio(swFull.mean_reward, 4) + ", with strict pass rate " +
      (swFull.perfect_episodes !== undefined ? swFull.perfect_episodes : "—") + "/" + swValid + " = " + fmtPct(swFull.strict_pass_rate, 1) +
      " versus " + (swBare.perfect_episodes !== undefined ? swBare.perfect_episodes : "—") + "/" + swValid + " for bare.",
      "软件域（" + (swFull.episode_count || counts.software) + " 题）：单用 dagmem 仍触发 " + swDag.budget_violations_total +
      " 次预算违规（平均奖励 " + fmtRatio(swDag.mean_reward, 4) + "）；叠加 Verifiers 网关与 SURE 内容指纹细粒度复用后，预算违规降至 " +
      swFull.budget_violations_total + " 次，平均奖励升至 " + fmtRatio(swFull.mean_reward, 4) + "，严格通过率为 " +
      (swFull.perfect_episodes !== undefined ? swFull.perfect_episodes : "—") + "/" + swValid + " = " + fmtPct(swFull.strict_pass_rate, 1) +
      "，bare 为 " + (swBare.perfect_episodes !== undefined ? swBare.perfect_episodes : "—") + "/" + swValid + "。"
    ));
    body.push(el("div", { className: "fact-card" }, [
      textEl("h4", tr("Overall results", "总体结果")),
      overallParagraph
    ]));
    body.push(el("div", { className: "fact-card" }, [
      textEl("h4", tr("Domain breakdown: contribution of each component", "分域拆解：各组件的贡献")),
      matFact,
      swFact
    ]));
    host.appendChild(card(body));

    // Per-task selector card
    var selectorBody = [];
    selectorBody.push(textEl("h4", tr("Per-task four-arm comparison", "单题四臂对比")));
    var selectorRow = el("div", { className: "selector-row" });
    var select = el("select", { "aria-label": tr("Select task", "选择题目") });
    var sortedEps = (q.episodes || []).slice().sort(function (a, b) { return String(a.id).localeCompare(String(b.id)); });
    sortedEps.forEach(function (ep) {
      var opt = el("option", { value: ep.id, text: ep.id + " (" + ep.domain + ")" });
      if (ep.id === ablationState.scenario) opt.selected = true;
      select.appendChild(opt);
    });
    selectorRow.appendChild(el("label", { className: "control-group" }, [
      textEl("span", tr("Task", "题目"), { className: "control-label" }),
      select
    ]));
    var quickWrap = el("div", { className: "button-row" });
    var quickButtons = {};
    ["software_var_0029", "software_base_0029", "software_base_0042", "materials_base_0054"].forEach(function (sid) {
      if (!findQEpisode(q, sid)) return;
      var btn = el("button", {
        type: "button",
        className: "btn" + (ablationState.scenario === sid ? " btn-active" : ""),
        text: sid
      });
      btn.addEventListener("click", function () {
        ablationState.scenario = sid;
        select.value = sid;
        updateQuick();
        renderQTaskCards(taskCardsHost, q, findQEpisode(q, sid));
      });
      quickButtons[sid] = btn;
      quickWrap.appendChild(btn);
    });
    selectorRow.appendChild(quickWrap);
    selectorBody.push(selectorRow);
    var taskCardsHost = el("div", {});
    selectorBody.push(taskCardsHost);
    function updateQuick() {
      Object.keys(quickButtons).forEach(function (sid) {
        quickButtons[sid].className = "btn" + (ablationState.scenario === sid ? " btn-active" : "");
      });
    }
    select.addEventListener("change", function () {
      ablationState.scenario = select.value;
      updateQuick();
      renderQTaskCards(taskCardsHost, q, findQEpisode(q, select.value));
    });
    renderQTaskCards(taskCardsHost, q, findQEpisode(q, ablationState.scenario));
    host.appendChild(card(selectorBody));

    metricSelect.addEventListener("change", function () {
      ablationState.metric = metricSelect.value;
      updateCharts();
    });

    function updateCharts() {
      var metric = ablationState.metric;
      var sliceName = ablationState.domain === "all" ? "overall" : ablationState.domain;
      var domainLabel = ablationState.domain === "all"
        ? tr("All tasks", "全部题目")
        : (ablationState.domain === "materials" ? tr("Materials", "材料") : tr("Software", "软件"));
      barsTitle.textContent = tr("Arm comparison — ", "四臂对比 — ") + metricLabelQ(metric) + tr(" (", "（") + domainLabel + tr(")", "）");
      var isCount = metric === "budget_violations_total";
      var items = arms.map(function (arm) {
        var slice = qArmSlice(q, arm, sliceName);
        var value = slice[metric];
        return {
          label: arm,
          value: isFiniteNum(value) ? Number(value) : null,
          display: isFiniteNum(value) ? (isCount ? String(Math.round(value)) : fmtRatio(value, 4)) : "—",
          cls: "fill-arm-" + arm,
          tooltip: arm + " · " + metricLabelQ(metric) + " · " + domainLabel + ": " + (isFiniteNum(value) ? (isCount ? String(Math.round(value)) : fmtRatio(value, 4)) : "—")
        };
      });
      drawHorizontalBars(barsHost, {
        items: items,
        axisFmt: isCount ? "int" : "ratio2",
        ariaLabel: barsTitle.textContent
      });
      var contrastMetrics = [
        "mean_reward", "stage2_strict_accuracy", "strict_pass_rate", "unnecessary_change_rate",
        "false_accept_rate", "recheck_precision", "recheck_recall"
      ];
      var contrastAvailable = contrastMetrics.indexOf(metric) >= 0;
      var forestMetric = contrastAvailable ? metric : "mean_reward";
      forestTitle.textContent = tr("Paired contrasts — ", "配对差值 — ") + metricLabelQ(forestMetric) + tr(" (", "（") + domainLabel + tr(")", "）");
      forestNote.textContent = contrastAvailable
        ? tr("2,000 paired cluster-bootstrap resamples; the dashed vertical line marks zero. Intervals are updated with the domain selector.", "2,000 次配对聚类 bootstrap 重采样；竖虚线为 0 值。置信区间随领域切换联动更新。")
        : tr("Paired bootstrap contrasts are not defined for budget violations; the forest plot shows mean_reward.", "预算违规数没有配对 bootstrap 对比；森林图显示 mean_reward。");
      var list = ablationState.domain === "all"
        ? (q.paired_contrasts || [])
        : (q.domain_paired_contrasts || []).filter(function (c) { return c.domain === ablationState.domain; });
      var rows = COMPARISON_ORDER_Q.map(function (cid) {
        var found = null;
        for (var i = 0; i < list.length; i++) {
          if (list[i].comparison_id === cid && list[i].metric === forestMetric) { found = list[i]; break; }
        }
        return {
          label: comparisonPretty(cid),
          diff: found ? found.diff : null,
          lo: found ? found.ci_low : null,
          hi: found ? found.ci_high : null,
          tooltip: comparisonPretty(cid) + " · " + metricLabelQ(forestMetric) + " · " + domainLabel +
            (found ? ": " + fmtSigned(found.diff, 4) + " [" + fmtBound(found.ci_low, 4) + ", " + fmtBound(found.ci_high, 4) + "]" : ": NA")
        };
      });
      drawQForest(forestHost, {
        rows: rows,
        ariaLabel: forestTitle.textContent
      });
    }
    updateCharts();
  }

  function decodeP52Episode(e) {
    return {
      arm: e.a || (e.harness ? e.harness + "__" + (e.memory_arm || e.memory || "") : ""),
      scenario_id: e.s || e.scenario_id,
      domain: e.d || e.domain,
      seed: e.sd !== undefined ? e.sd : e.seed,
      challenge: e.ch || e.challenge,
      stage1_score_exact: e.s1 || (e.outcome && e.outcome.stage1_score_exact) || "—",
      stage2_score_exact: e.s2 || (e.outcome && e.outcome.stage2_score_exact) || "—",
      reward: e.r !== undefined ? e.r : (e.outcome ? Number(e.outcome.stage1_score_exact ? 0 : 0) : 0),
      perfect: e.p !== undefined ? e.p : !!(e.outcome && e.outcome.perfect),
      tool_calls: e.tc !== undefined ? e.tc : (e.outcome && e.outcome.tool_calls),
      budget_spent: e.bs !== undefined ? e.bs : (e.outcome && e.outcome.budget_spent),
      total_tokens: e.tk !== undefined ? e.tk : (e.tokens && e.tokens.total_tokens),
      cost_usd: e.c !== undefined ? e.c : (e.cost && e.cost.cost_usd),
      latency_s: e.l !== undefined ? e.l : e.latency_s,
      failure_categories: e.f || [],
      stage1_claims: decodeClaims(e.c1 || (e.outcome && e.outcome.stage1_claims)),
      stage2_claims: decodeClaims(e.c2 || (e.outcome && e.outcome.stage2_claims))
    };
  }

  function renderBSupplement(host, b) {
    var scope = b.scope || {};
    var body = [];
    body.push(textEl("h3", tr(
      "Supplementary comparison: deepseek-flash cross-harness and memory arms",
      "补充对照：deepseek-flash 跨框架与记忆臂"
    )));
    body.push(textEl("p", tr(
      scope.model_id + " · temperature " + scope.temperature + " × " + scope.scenario_count + " scenarios × " + scope.seed_count +
      " seeds = " + scope.primary_episode_count + " primary trajectories (+" + scope.auxiliary_episode_count + " auxiliary) · cost " +
      fmtUsd(scope.total_cost_usd, 2) + " / " + fmtUsd(scope.hard_stop_usd, 2) + " hard cap · blind overlap " + scope.blind_group_overlap + ".",
      scope.model_id + " · 温度 " + scope.temperature + " × " + scope.scenario_count + " 情景 × " + scope.seed_count +
      " 个种子 = " + scope.primary_episode_count + " 条主轨迹（+" + scope.auxiliary_episode_count + " 条辅助）· 成本 " +
      fmtUsd(scope.total_cost_usd, 2) + " / " + fmtUsd(scope.hard_stop_usd, 2) + " 硬上限 · 盲测重叠 " + scope.blind_group_overlap + "。"
    ), { className: "note-small num" }));
    var arms = b.arms || [];
    var items = arms.map(function (arm, idx) {
      var m = (arm.metrics || {}).episode_reward || {};
      var isNa = !!m.is_na || !isFiniteNum(m.value);
      return {
        label: arm.id,
        value: isNa ? null : m.value,
        display: isNa ? "—" : fmtRatio(m.value, 4),
        cls: "fill-s" + ((idx % 5) + 1),
        tooltip: arm.id + " · episode_reward: " + (isNa ? "NA" : fmtRatio(m.value, 4)) +
          (isNa ? "" : " (95% CI " + fmtRatio(m.ci_low, 4) + " – " + fmtRatio(m.ci_high, 4) + ")")
      };
    });
    var barHost = el("div", { className: "chart-box" });
    body.push(textEl("h4", tr("Mean episode reward by arm", "各实验臂平均 episode reward")));
    body.push(barHost);
    drawHorizontalBars(barHost, {
      items: items,
      axisFmt: "ratio2",
      left: 172,
      width: 860,
      ariaLabel: tr("deepseek-flash mean episode reward by arm", "deepseek-flash 各实验臂平均 episode reward")
    });
    function findPair(id) {
      var list = b.paired || [];
      for (var i = 0; i < list.length; i++) {
        if (list[i].id === id && list[i].metric === "episode_reward") return list[i];
      }
      return null;
    }
    function pairText(p) {
      if (!p) return "—";
      return fmtSigned(p.diff, 3) + " [" + fmtBound(p.lo, 3) + ", " + fmtBound(p.hi, 3) + "]";
    }
    var pNoMem = findPair("dagmem_minus_no_memory");
    var pFlat = findPair("dagmem_minus_flat_log");
    body.push(textEl("p", tr(
      "With Claude Code and deepseek-flash fixed, dagmem exceeds no_memory by " + pairText(pNoMem) +
      ". On the " + scope.scenario_count + " tasks, dagmem versus flat_log is " + pairText(pFlat) +
      ", with the lower 95% CI bound at zero.",
      "固定 Claude Code 与 deepseek-flash 时，dagmem 比无记忆（no_memory）高 " + pairText(pNoMem) +
      "；在 " + scope.scenario_count + " 题的比较中，dagmem 相对 flat_log 的差值为 " + pairText(pFlat) +
      "，置信区间下界触零。"
    ), { className: "note-small" }));
    var crossGrid = el("div", { className: "stat-grid" });
    [["claude__dagmem", "Claude"], ["codex__dagmem", "Codex"], ["pi__dagmem", "Pi"]].forEach(function (pair) {
      var arm = null;
      arms.forEach(function (a) { if (a.id === pair[0]) arm = a; });
      if (!arm) return;
      var m = (arm.metrics || {}).episode_reward || {};
      var isNa = !!m.is_na || !isFiniteNum(m.value);
      crossGrid.appendChild(statCard(
        pair[1] + " · dagmem",
        isNa ? "—" : fmtRatio(m.value, 4),
        isNa ? "" : tr("95% CI ", "95% CI ") + "[" + fmtRatio(m.ci_low, 4) + ", " + fmtRatio(m.ci_high, 4) + "]"
      ));
    });
    if (crossGrid.childNodes.length) {
      body.push(textEl("h4", tr("Claude / Codex / Pi under dagmem", "Claude / Codex / Pi 在 dagmem 下的表现")));
      body.push(crossGrid);
    }
    host.appendChild(card(body));
  }

  function renderAblation() {
    var host = document.getElementById("ablation-host");
    if (!host) return;
    clear(host);
    if (VIEWS.Q) {
      renderQAblation(host, VIEWS.Q);
    } else {
      host.appendChild(card([emptyNote(
        tr("Open-model four-arm ablation not loaded", "开源模型四臂消融未加载"),
        tr("Pass --evidence-dir evidence or --ablation-dir <dir> to load summary.json and episodes.jsonl.", "请传入 --evidence-dir evidence 或 --ablation-dir <dir> 以加载 summary.json 与 episodes.jsonl。"),
        "recheck viz --evidence-dir evidence --ablation-dir evidence/ablation_qwen7b_4arm --out report.html --lang zh"
      )]));
    }
    if (VIEWS.B) {
      renderBSupplement(host, VIEWS.B);
    }
  }

  // -----------------------------------------------------------------------
  // Single-step RL section
  // -----------------------------------------------------------------------

  function decodeP62Side(side) {
    if (!side) return null;
    return {
      reward: side.r,
      perfect: side.p,
      stage1_score_exact: side.s1,
      stage2_score_exact: side.s2,
      tool_calls: side.tc,
      budget_spent: side.bs,
      false_accept_cap_applied: side.cap,
      stage1_claims: decodeClaims(side.c1),
      stage2_claims: decodeClaims(side.c2)
    };
  }

  function renderRl() {
    var host = document.getElementById("rl-host");
    if (!host) return;
    clear(host);
    var vd = VIEWS.D;
    if (!vd) {
      host.appendChild(card([emptyNote(
        tr("Single-step RL diagnostic not loaded", "单步 RL 链路诊断未加载"),
        tr("Pass --evidence-dir evidence or --p62-dir <dir> to load the 350-scenario base versus step_1 records.", "请传入 --evidence-dir evidence 或 --p62-dir <dir> 以加载 350 题 base 与 step_1 记录。"),
        "recheck viz --evidence-dir evidence --p62-dir evidence/P6.2/01 --out report.html --lang zh"
      )]));
      return;
    }
    var scope = vd.scope || {};
    var erratum = vd.erratum || {};
    var recomputed = vd.recomputed || {};
    var validBase = erratum.valid_base !== undefined ? erratum.valid_base : "—";
    var validStep = erratum.valid_step1 !== undefined ? erratum.valid_step1 : "—";
    var baseStrict = (erratum.true_perfect_base !== undefined ? erratum.true_perfect_base : "—") + "/" + validBase;
    var stepStrict = (erratum.true_perfect_step1 !== undefined ? erratum.true_perfect_step1 : "—") + "/" + validStep;
    var partialBase = erratum.partial_base !== undefined ? erratum.partial_base : "—";
    var partialStep = erratum.partial_step1 !== undefined ? erratum.partial_step1 : "—";
    var recBase = (recomputed.base && recomputed.base.overall) || {};
    var recStep = (recomputed.step1 && recomputed.step1.overall) || {};
    var recBaseMat = (recomputed.base && recomputed.base.materials) || {};
    var recStepMat = (recomputed.step1 && recomputed.step1.materials) || {};
    var recBaseSw = (recomputed.base && recomputed.base.software) || {};
    var recStepSw = (recomputed.step1 && recomputed.step1.software) || {};
    var body = [];
    body.push(textEl("h3", tr(
      "Qwen2.5-1.5B-Instruct: single-step blind comparison (350 tasks)",
      "Qwen2.5-1.5B-Instruct：单步盲测前后对比（350 题）"
    )));
    var alloc = scope.allocated_gpu_count !== undefined ? scope.allocated_gpu_count : "—";
    var totalGpu = scope.total_gpu_count !== undefined ? scope.total_gpu_count : "—";
    body.push(textEl("p", tr(
      scope.model_id + " · " + alloc + " / " + totalGpu + " × RTX 3090 (" + (scope.host_alias || "gpu-baremetal-8x3090") + ") · backend " +
      (scope.backend || "—") + " · max_steps=" + scope.max_steps + " · admitted groups " + scope.admitted_groups +
      " (" + scope.zero_variance_groups + " zero-variance) · " + scope.blind_scenario_count + "-task public-test blind slice.",
      scope.model_id + " · " + alloc + " / " + totalGpu + " × RTX 3090（" + (scope.host_alias || "gpu-baremetal-8x3090") + "）· 后端 " +
      (scope.backend || "—") + " · max_steps=" + scope.max_steps + " · 准入训练组 " + scope.admitted_groups +
      "（" + scope.zero_variance_groups + " 组零方差）· " + scope.blind_scenario_count + " 题公开测试盲测切片。"
    ), { className: "note-small num" }));
    var tiles = el("div", { className: "stat-grid" });
    tiles.appendChild(statCard(
      tr("Strict pass rate (outcome.perfect)", "严格完整通过率（outcome.perfect）"),
      baseStrict + " → " + stepStrict,
      fmtPct(erratum.true_strict_base, 1) + " → " + fmtPct(erratum.true_strict_step1, 1)
    ));
    tiles.appendChild(statCard(
      tr("Nonzero partial-credit tasks", "非零部分得分题数"),
      partialBase + "/" + validBase + " → " + partialStep + "/" + validStep,
      tr("materials ", "材料 ") + (recBaseMat.nonzero_reward_episodes !== undefined ? recBaseMat.nonzero_reward_episodes : "—") +
      " → " + (recStepMat.nonzero_reward_episodes !== undefined ? recStepMat.nonzero_reward_episodes : "—") +
      tr(" · software ", " · 软件 ") + (recBaseSw.nonzero_reward_episodes !== undefined ? recBaseSw.nonzero_reward_episodes : "—") +
      " → " + (recStepSw.nonzero_reward_episodes !== undefined ? recStepSw.nonzero_reward_episodes : "—")
    ));
    tiles.appendChild(statCard(
      tr("Mean reward", "平均奖励"),
      fmtRatio(erratum.mean_reward_base, 4) + " → " + fmtRatio(erratum.mean_reward_step1, 4),
      tr("mean capped episode reward", "封顶后平均 episode reward")
    ));
    tiles.appendChild(statCard(
      tr("Unnecessary change rate", "不必要改判率"),
      fmtPct(erratum.unnecessary_base, 1) + " → " + fmtPct(erratum.unnecessary_step1, 1),
      tr("higher rate indicates regression", "上升表示退化")
    ));
    body.push(tiles);
    body.push(legend([
      { label: tr("Base", "Base"), swatch: "swatch-base" },
      { label: tr("Step 1", "Step 1"), swatch: "swatch-step1" }
    ]));
    var chartHost = el("div", { className: "chart-box" });
    body.push(textEl("h4", tr("Base versus step_1 across four metrics", "四项指标 base 与 step_1 对比")));
    body.push(chartHost);
    var partialBaseRate = (validBase && validBase !== "—") ? Number(partialBase) / Number(validBase) : 0;
    var partialStepRate = (validStep && validStep !== "—") ? Number(partialStep) / Number(validStep) : 0;
    var meanMax = Math.max(
      isFiniteNum(erratum.mean_reward_base) ? erratum.mean_reward_base : 0,
      isFiniteNum(erratum.mean_reward_step1) ? erratum.mean_reward_step1 : 0,
      0.001
    ) * 1.2;
    var chartRows = [
      {
        label: tr("Strict pass rate", "严格完整通过率"),
        base: erratum.true_strict_base,
        step1: erratum.true_strict_step1,
        max: 1,
        baseText: baseStrict + " (" + fmtPct(erratum.true_strict_base, 1) + ")",
        stepText: stepStrict + " (" + fmtPct(erratum.true_strict_step1, 1) + ")",
        tooltip: tr("Strict pass rate: ", "严格完整通过率：") + baseStrict + " → " + stepStrict
      },
      {
        label: tr("Nonzero partial-credit tasks", "非零部分得分题数"),
        base: erratum.partial_base,
        step1: erratum.partial_step1,
        max: Math.max(Number(validBase) || 1, Number(validStep) || 1),
        baseText: partialBase + "/" + validBase + " (" + fmtPct(partialBaseRate, 1) + ")",
        stepText: partialStep + "/" + validStep + " (" + fmtPct(partialStepRate, 1) + ")",
        tooltip: tr("Nonzero partial-credit tasks: ", "非零部分得分题数：") + partialBase + " → " + partialStep
      },
      {
        label: tr("Mean reward", "平均奖励"),
        base: erratum.mean_reward_base,
        step1: erratum.mean_reward_step1,
        max: meanMax,
        baseText: fmtRatio(erratum.mean_reward_base, 4),
        stepText: fmtRatio(erratum.mean_reward_step1, 4),
        tooltip: tr("Mean reward: ", "平均奖励：") + fmtRatio(erratum.mean_reward_base, 4) + " → " + fmtRatio(erratum.mean_reward_step1, 4)
      },
      {
        label: tr("Unnecessary change rate", "不必要改判率"),
        base: erratum.unnecessary_base,
        step1: erratum.unnecessary_step1,
        max: 1,
        baseText: fmtPct(erratum.unnecessary_base, 1),
        stepText: fmtPct(erratum.unnecessary_step1, 1),
        tooltip: tr("Unnecessary change rate: ", "不必要改判率：") + fmtPct(erratum.unnecessary_base, 1) + " → " + fmtPct(erratum.unnecessary_step1, 1)
      }
    ];
    drawPairedRows(chartHost, {
      rows: chartRows,
      ariaLabel: tr("Base versus step_1 blind re-evaluation comparison", "base 与 step_1 盲测重评前后对比")
    });
    body.push(textEl("p", tr(
      "Each row uses its own scale. Strict pass rate is zero at both checkpoints, so its bars have zero length. The rise in mean reward comes from partial credit while strict pass rate stays at zero; the unnecessary change rate increases from " +
      fmtPct(erratum.unnecessary_base, 1) + " to " + fmtPct(erratum.unnecessary_step1, 1) + ".",
      "每行使用各自刻度。两个检查点的严格通过率均为零，因此对应条形长度为零。平均奖励上升来自部分得分，而严格通过率保持为零；不必要改判率从 " +
      fmtPct(erratum.unnecessary_base, 1) + " 上升到 " + fmtPct(erratum.unnecessary_step1, 1) + "。"
    ), { className: "note-small" }));
    host.appendChild(card(body));

    // Single-task breakdown
    var eps = vd.episodes || [];
    var target = null;
    for (var i = 0; i < eps.length; i++) { if (eps[i].id === "software_base_0016") { target = eps[i]; break; } }
    if (!target) {
      for (var j = 0; j < eps.length; j++) {
        if (eps[j].d === "software" && eps[j].delta === "improved") { target = eps[j]; break; }
      }
    }
    if (!target && eps.length) target = eps[0];
    if (target) {
      var base = decodeP62Side(target.b);
      var step1 = decodeP62Side(target.s);
      var baseReward = (base && isFiniteNum(base.reward)) ? Number(base.reward) : 0;
      var stepReward = (step1 && isFiniteNum(step1.reward)) ? Number(step1.reward) : 0;
      var detailBody = [];
      detailBody.push(textEl("h4", tr("Single-task breakdown — ", "单题剖析 — ") + target.id));
      detailBody.push(el("div", { className: "seed-head" }, [
        badge(target.d || "—", target.d === "materials" ? "accent" : "muted"),
        badge(tr("change: ", "变化：") + (target.delta || "—"), target.delta === "improved" ? "ok" : (target.delta === "regressed" ? "danger" : "muted"))
      ]));
      function sideBlock(title, side) {
        var block = el("div", { className: "claim-block" });
        block.appendChild(textEl("div", title, { className: "claim-block-title" }));
        if (!side) {
          block.appendChild(textEl("p", "—", { className: "muted" }));
          return block;
        }
        block.appendChild(el("div", { className: "stat-value" }, fmtRatio(side.reward, 2)));
        block.appendChild(el("div", { className: "kv-list" }, [
          kvRow(tr("Stage-1 score", "第一阶段得分"), side.stage1_score_exact),
          kvRow(tr("Stage-2 score", "第二阶段得分"), side.stage2_score_exact),
          kvRow(tr("Perfect", "满分"), side.perfect ? tr("yes", "是") : tr("no", "否")),
          kvRow(tr("Tool calls", "工具调用数"), side.tool_calls),
          kvRow(tr("Budget spent", "预算消耗"), side.budget_spent),
          kvRow(tr("False-accept cap", "误通过上限"), side.false_accept_cap_applied ? tr("yes", "是") : tr("no", "否"))
        ]));
        block.appendChild(textEl("div", tr("Stage-1 claims", "第一阶段 Claims"), { className: "claim-block-title" }));
        block.appendChild(claimsBadges(side.stage1_claims));
        block.appendChild(textEl("div", tr("Stage-2 claims", "第二阶段 Claims"), { className: "claim-block-title" }));
        block.appendChild(claimsBadges(side.stage2_claims));
        return block;
      }
      detailBody.push(el("div", { className: "two-col" }, [
        sideBlock("Base", base),
        sideBlock("Step 1", step1)
      ]));
      var s1Base = base && base.stage1_score_exact ? base.stage1_score_exact : "—";
      var s2Base = base && base.stage2_score_exact ? base.stage2_score_exact : "—";
      var s1Step = step1 && step1.stage1_score_exact ? step1.stage1_score_exact : "—";
      var s2Step = step1 && step1.stage2_score_exact ? step1.stage2_score_exact : "—";
      detailBody.push(textEl("p", tr(
        "In " + target.id + ", base scores " + baseReward.toFixed(2) + " (Stage 1 " + s1Base + ", Stage 2 " + s2Base +
        ") and step_1 scores " + stepReward.toFixed(2) + " (Stage 1 " + s1Step + ", Stage 2 " + s2Step +
        "). Step 1 earns Stage-1 credit once the output parses as valid JSON and matches the schema, while Stage 2 remains " + s2Step +
        "; the episode is still non-perfect, which explains why mean reward rises while strict pass rate stays at " + stepStrict + ".",
        "在 " + target.id + " 中，base 得 " + baseReward.toFixed(2) + "（第一阶段 " + s1Base + "，第二阶段 " + s2Base +
        "），step_1 得 " + stepReward.toFixed(2) + "（第一阶段 " + s1Step + "，第二阶段 " + s2Step +
        "）。step_1 学会输出可解析且符合格式的 JSON 后拿到第一阶段 " + s1Step + "，但第二阶段仍为 " + s2Step +
        "；该题仍未满分，因此平均奖励上升而严格通过率仍为 " + stepStrict + "。"
      ), { className: "note-small" }));
      host.appendChild(card(detailBody));
    }
  }

  // -----------------------------------------------------------------------
  // Appendix datasets
  // -----------------------------------------------------------------------

  function decodeP62SideForExplorer(side) {
    return decodeP62Side(side);
  }

  function renderProvenance() {
    var prov = document.getElementById("appendix-provenance");
    if (!prov) return;
    var demo = DATA.demo_source === "file"
      ? "evidence/P7.1/02/sanitized_example.json"
      : "offline repro_demo";
    prov.textContent = tr(
      "Data provenance — handoff and task replay: " + demo + " (schema " + DATA.schema_version + "); open-model four-arm ablation: evidence/ablation_qwen7b_4arm/{summary.json, episodes.jsonl}; deepseek-flash cross-harness: evidence/P5.2/02; deterministic memory ablation: evidence/P4.1/02; single-step RL diagnostic: evidence/P6.2/01. Views loaded: " + (DATA.views_available || []).join(", ") + ".",
      "数据溯源 — 接续与任务回放：" + demo + "（模式 " + DATA.schema_version + "）；开源模型四臂消融：evidence/ablation_qwen7b_4arm/{summary.json, episodes.jsonl}；deepseek-flash 跨框架：evidence/P5.2/02；确定性记忆消融：evidence/P4.1/02；单步 RL 链路诊断：evidence/P6.2/01。已加载视图：" + (DATA.views_available || []).join(", ") + "。"
    );
  }

  function renderAppendixQ(container) {
    clear(container);
    var q = VIEWS.Q;
    if (!q) {
      container.appendChild(emptyNote(tr("Dataset not loaded", "数据集未加载"), tr("Run recheck viz with --evidence-dir or --ablation-dir.", "请使用 --evidence-dir 或 --ablation-dir 生成报告。"), ""));
      return;
    }
    container.appendChild(textEl("h3", tr(
      "Qwen2.5-7B-Instruct 48-task × 4-arm trajectories",
      "Qwen2.5-7B-Instruct 48 题 × 4 臂轨迹"
    )));
    var binaries = q.binaries || {};
    container.appendChild(textEl("p", tr(
      "Model " + q.model_id + " · subset " + q.subset + " · " + q.scenario_count + " tasks · " + q.total_episodes +
      " trajectories · regrade all matched: " + (q.regrade_all_matched ? "yes" : "no") +
      " · public/formal blind overlap " + q.public_blind_overlap + "/" + q.formal_blind_overlap +
      " · " + (binaries.dagmem_version || "dagmem") + " · SURE " + (binaries.sure_source || "—") + ". Selection rule: " + (q.selection_rule || "—") + ".",
      "模型 " + q.model_id + " · 子集 " + q.subset + " · " + q.scenario_count + " 题 · " + q.total_episodes +
      " 条轨迹 · 离线复评分一致：" + (q.regrade_all_matched ? "是" : "否") +
      " · 公开/正式盲测重叠 " + q.public_blind_overlap + "/" + q.formal_blind_overlap +
      " · " + (binaries.dagmem_version || "dagmem") + " · SURE " + (binaries.sure_source || "—") + "。选择规则：" + (q.selection_rule || "—") + "。"
    ), { className: "note-small" }));
    var controls = el("div", { className: "filter-row" });
    var searchInput = el("input", {
      type: "search",
      "aria-label": tr("Search scenario or arm", "搜索题目或实验臂"),
      placeholder: tr("Search scenario_id or arm", "搜索 scenario_id 或实验臂")
    });
    var domainSelect = el("select", { "aria-label": tr("Domain filter", "领域过滤") });
    [["all", tr("All domains", "全部领域")], ["materials", tr("Materials", "材料")], ["software", tr("Software", "软件")]].forEach(function (pair) {
      domainSelect.appendChild(el("option", { value: pair[0], text: pair[1] }));
    });
    var countSpan = textEl("span", "", { className: "note-small num" });
    controls.appendChild(el("label", { className: "control-group" }, [textEl("span", tr("Search", "搜索"), { className: "control-label" }), searchInput]));
    controls.appendChild(el("label", { className: "control-group" }, [textEl("span", tr("Domain", "领域"), { className: "control-label" }), domainSelect]));
    controls.appendChild(countSpan);
    container.appendChild(controls);
    var tableHost = el("div", {});
    container.appendChild(tableHost);
    var rows = [];
    (q.episodes || []).forEach(function (ep) {
      ((q.arms && q.arms.length) ? q.arms : ARM_ORDER_Q).forEach(function (arm) {
        var r = ep.arms ? ep.arms[arm] : null;
        if (!r) return;
        rows.push({
          scenario: ep.id,
          domain: ep.domain,
          arm: arm,
          stage1: ep.stage1_score_exact,
          stage2: r.stage2_score_exact,
          reward: r.reward,
          perfect: r.perfect,
          tool_calls: r.tool_calls,
          budget_violations: r.budget_violations,
          false_accept_cap: r.false_accept_cap,
          dagmem_cli_calls: r.dagmem_cli_calls,
          total_tokens: r.total_tokens,
          recheck_set: r.recheck_set || [],
          gold_recheck_set: r.gold_recheck_set || [],
          claims: r.stage2_claims_summary || [],
          excluded: ep.excluded
        });
      });
    });
    function renderTable() {
      var query = (searchInput.value || "").trim().toLowerCase();
      var domain = domainSelect.value || "all";
      var filtered = rows.filter(function (r) {
        if (domain !== "all" && r.domain !== domain) return false;
        if (!query) return true;
        var hay = (r.scenario + " " + r.arm + " " + r.claims.join(" ")).toLowerCase();
        return hay.indexOf(query) >= 0;
      });
      countSpan.textContent = tr(
        "Showing " + filtered.length + " of " + rows.length + " trajectories",
        "显示 " + filtered.length + " / " + rows.length + " 条轨迹"
      );
      clear(tableHost);
      tableHost.appendChild(buildTable({
        id: "appendix-q-caption",
        caption: tr(
          "All 48 tasks × 4 arms = 192 trajectories (searchable, filterable by domain)",
          "全部 48 题 × 4 臂 = 192 条轨迹（可搜索、可按领域过滤）"
        ),
        columns: [
          { label: "scenario_id", mono: true },
          { label: tr("Domain", "领域") },
          { label: "arm" },
          { label: "Stage-1", align: "right" },
          { label: "Stage-2", align: "right" },
          { label: "Reward", align: "right" },
          { label: "Perfect" },
          { label: "Tool calls", align: "right" },
          { label: "Budget violations", align: "right" },
          { label: "False-accept cap" },
          { label: "dagmem CLI", align: "right" },
          { label: "Tokens", align: "right" },
          { label: "Recheck set" },
          { label: "Gold recheck set" },
          { label: "Stage-2 claims" },
          { label: tr("Excluded", "已排除") }
        ],
        rows: filtered.map(function (r) {
          return [
            r.scenario,
            r.domain,
            r.arm,
            r.stage1,
            r.stage2,
            fmtRatio(r.reward, 4),
            r.perfect ? tr("yes", "是") : tr("no", "否"),
            r.tool_calls,
            r.budget_violations,
            r.false_accept_cap ? tr("yes", "是") : tr("no", "否"),
            r.dagmem_cli_calls,
            fmtInt(r.total_tokens),
            (r.recheck_set || []).join(", ") || "—",
            (r.gold_recheck_set || []).join(", ") || "—",
            (r.claims || []).join("; ") || "—",
            r.excluded ? tr("yes", "是") : tr("no", "否")
          ];
        }),
        rowHeaderIndex: 0,
        scroll: true
      }));
    }
    searchInput.addEventListener("input", renderTable);
    domainSelect.addEventListener("change", renderTable);
    renderTable();
  }

  function renderAppendixB(container) {
    clear(container);
    var vb = VIEWS.B;
    if (!vb) {
      container.appendChild(emptyNote(tr("Dataset not loaded", "数据集未加载"), tr("Run recheck viz with --evidence-dir or --p52-dir.", "请使用 --evidence-dir 或 --p52-dir 生成报告。"), ""));
      return;
    }
    var eps = (vb.episodes || []).map(decodeP52Episode);
    var arms = vb.arms || [];
    var scenarios = vb.scenarios || [];
    var scope = vb.scope || {};
    container.appendChild(textEl("h3", tr(
      "deepseek-flash 12 × 5 heatmap and 180-trajectory drill-down",
      "deepseek-flash 12 × 5 热力图与 180 条轨迹钻取"
    )));
    container.appendChild(textEl("p", tr(
      "Model " + scope.model_id + " · temperature " + scope.temperature + " · " + scope.scenario_count + " scenarios × " +
      scope.seed_count + " seeds = " + scope.primary_episode_count + " primary trajectories (+" + scope.auxiliary_episode_count +
      " auxiliary) · cost " + fmtUsd(scope.total_cost_usd, 2) + " / " + fmtUsd(scope.hard_stop_usd, 2) + " hard cap · blind overlap " +
      scope.blind_group_overlap + ".",
      "模型 " + scope.model_id + " · 温度 " + scope.temperature + " · " + scope.scenario_count + " 情景 × " +
      scope.seed_count + " 个种子 = " + scope.primary_episode_count + " 条主轨迹（+" + scope.auxiliary_episode_count +
      " 条辅助）· 成本 " + fmtUsd(scope.total_cost_usd, 2) + " / " + fmtUsd(scope.hard_stop_usd, 2) + " 硬上限 · 盲测重叠 " +
      scope.blind_group_overlap + "。"
    ), { className: "note-small num" }));
    container.appendChild(textEl("p", tr(
      "The heatmap shows 3-seed mean episode reward and perfect counts per scenario and arm. Click any cell for the three-seed drill-down; the full table below lists all 180 trajectories.",
      "热力图展示每个情景与实验臂的 3 种子平均 episode reward 与 perfect 计数。点击任意单元格查看三个种子的钻取详情；下方完整表格列出全部 180 条轨迹。"
    ), { className: "note-small" }));
    var episodeMap = {};
    eps.forEach(function (ep) {
      var key = ep.arm + "\u0000" + ep.scenario_id;
      if (!episodeMap[key]) episodeMap[key] = [];
      episodeMap[key].push(ep);
    });
    Object.keys(episodeMap).forEach(function (key) {
      episodeMap[key].sort(function (a, b) { return Number(a.seed) - Number(b.seed); });
    });
    var heatWrap = el("div", {
      className: "table-wrapper",
      tabindex: "0",
      role: "region",
      "aria-labelledby": "appendix-b-heat-caption"
    });
    var heatTable = document.createElement("table");
    heatTable.className = "heatmap-table";
    var heatCaption = document.createElement("caption");
    heatCaption.id = "appendix-b-heat-caption";
    heatCaption.textContent = tr(
      "Scenario × arm heatmap: 3-seed mean reward and perfect count",
      "情景 × 实验臂热力图：3 种子平均 reward 与 perfect 计数"
    );
    heatTable.appendChild(heatCaption);
    var thead = document.createElement("thead");
    var headRow = document.createElement("tr");
    var corner = document.createElement("th");
    corner.setAttribute("scope", "col");
    corner.textContent = "Scenario";
    headRow.appendChild(corner);
    arms.forEach(function (arm) {
      var th = document.createElement("th");
      th.setAttribute("scope", "col");
      th.textContent = arm.id;
      headRow.appendChild(th);
    });
    thead.appendChild(headRow);
    heatTable.appendChild(thead);
    var tbody = document.createElement("tbody");
    var cellButtons = {};
    var drillHost = el("div", { className: "detail-panel" });
    var selectedCell = null;
    function renderDrill() {
      clear(drillHost);
      if (!selectedCell) {
        drillHost.appendChild(textEl("p", tr("Select a heatmap cell to inspect all seeds.", "选择一个热力图单元格以查看全部种子。"), { className: "muted" }));
        return;
      }
      var matches = episodeMap[selectedCell.arm + "\u0000" + selectedCell.scenario] || [];
      drillHost.appendChild(textEl("h4", tr("Drill-down — ", "轨迹钻取 — ") + selectedCell.arm + " × " + selectedCell.scenario));
      matches.forEach(function (ep) {
        var seedCard = el("div", { className: "seed-card" });
        seedCard.appendChild(el("div", { className: "seed-head" }, [
          textEl("h4", "Seed " + ep.seed, { className: "seed-title" }),
          badge("reward " + fmtRatio(ep.reward, 4), ep.perfect ? "ok" : "muted"),
          badge("perfect: " + (ep.perfect ? tr("yes", "是") : tr("no", "否")), ep.perfect ? "ok" : "muted"),
          badge(ep.domain, ep.domain === "materials" ? "accent" : "muted")
        ]));
        seedCard.appendChild(el("div", { className: "kv-list" }, [
          kvRow("Stage-1 exact", ep.stage1_score_exact),
          kvRow("Stage-2 exact", ep.stage2_score_exact),
          kvRow("Tool calls", ep.tool_calls),
          kvRow("Budget spent", ep.budget_spent),
          kvRow("Total tokens", fmtInt(ep.total_tokens)),
          kvRow("Cost (USD)", fmtUsd(ep.cost_usd, 4)),
          kvRow("Latency (s)", fmtRatio(ep.latency_s, 2)),
          kvRow("Failure categories", (ep.failure_categories || []).join(", ") || "—")
        ]));
        seedCard.appendChild(el("div", { className: "claims-grid" }, [
          el("div", { className: "claim-block" }, [
            textEl("div", "Stage-1 claims", { className: "claim-block-title" }),
            claimsBadges(ep.stage1_claims)
          ]),
          el("div", { className: "claim-block" }, [
            textEl("div", "Stage-2 claims", { className: "claim-block-title" }),
            claimsBadges(ep.stage2_claims)
          ])
        ]));
        drillHost.appendChild(seedCard);
      });
    }
    function selectCell(armId, scenarioId) {
      selectedCell = { arm: armId, scenario: scenarioId };
      Object.keys(cellButtons).forEach(function (k) {
        if (k === armId + "\u0000" + scenarioId) cellButtons[k].classList.add("selected");
        else cellButtons[k].classList.remove("selected");
      });
      renderDrill();
    }
    scenarios.forEach(function (scn) {
      var trEl = document.createElement("tr");
      var rowTh = document.createElement("th");
      rowTh.setAttribute("scope", "row");
      rowTh.appendChild(textEl("div", scn.id, { className: "mono" }));
      rowTh.appendChild(el("div", {}, [badge(scn.domain || "—", scn.domain === "materials" ? "accent" : "muted")]));
      trEl.appendChild(rowTh);
      arms.forEach(function (arm) {
        var cellEps = episodeMap[arm.id + "\u0000" + scn.id] || [];
        var n = cellEps.length;
        var sum = 0;
        var perfectCount = 0;
        cellEps.forEach(function (ep) {
          sum += Number(ep.reward || 0);
          if (ep.perfect) perfectCount += 1;
        });
        var mean = n ? sum / n : null;
        var bin = mean === null ? 0 : Math.max(0, Math.min(5, Math.round(mean * 5)));
        var td = document.createElement("td");
        var btn = el("button", {
          type: "button",
          className: "heat-cell",
          "data-bin": String(bin),
          title: arm.id + " × " + scn.id + " · mean " + fmtRatio(mean, 3) + " · perfect " + perfectCount + "/" + n,
          "aria-label": arm.id + " " + scn.id + " mean " + fmtRatio(mean, 3) + " perfect " + perfectCount + "/" + n
        });
        btn.appendChild(textEl("span", n ? fmtRatio(mean, 2) : "—", { className: "heat-value num" }));
        btn.appendChild(textEl("span", perfectCount + "/" + n, { className: "heat-sub num" }));
        btn.addEventListener("click", function () { selectCell(arm.id, scn.id); });
        cellButtons[arm.id + "\u0000" + scn.id] = btn;
        td.appendChild(btn);
        trEl.appendChild(td);
      });
      tbody.appendChild(trEl);
    });
    heatTable.appendChild(tbody);
    heatWrap.appendChild(heatTable);
    container.appendChild(heatWrap);
    container.appendChild(drillHost);
    if (arms.length && scenarios.length) selectCell(arms[0].id, scenarios[0].id);
    else renderDrill();

    // Full episode table
    container.appendChild(textEl("h4", tr("All trajectories", "全部轨迹")));
    var filterRow = el("div", { className: "filter-row" });
    var searchInput = el("input", {
      type: "search",
      "aria-label": tr("Search trajectory", "搜索轨迹"),
      placeholder: tr("Search scenario_id, arm or seed", "搜索 scenario_id、实验臂或种子")
    });
    var domainSelect = el("select", { "aria-label": tr("Domain filter", "领域过滤") });
    [["all", tr("All domains", "全部领域")], ["materials", tr("Materials", "材料")], ["software", tr("Software", "软件")]].forEach(function (pair) {
      domainSelect.appendChild(el("option", { value: pair[0], text: pair[1] }));
    });
    var armSelect = el("select", { "aria-label": tr("Arm filter", "实验臂过滤") });
    armSelect.appendChild(el("option", { value: "all", text: tr("All arms", "全部实验臂") }));
    arms.forEach(function (arm) {
      armSelect.appendChild(el("option", { value: arm.id, text: arm.id }));
    });
    var countSpan = textEl("span", "", { className: "note-small num" });
    filterRow.appendChild(el("label", { className: "control-group" }, [textEl("span", tr("Search", "搜索"), { className: "control-label" }), searchInput]));
    filterRow.appendChild(el("label", { className: "control-group" }, [textEl("span", tr("Domain", "领域"), { className: "control-label" }), domainSelect]));
    filterRow.appendChild(el("label", { className: "control-group" }, [textEl("span", "Arm", { className: "control-label" }), armSelect]));
    filterRow.appendChild(countSpan);
    container.appendChild(filterRow);
    var tableHost = el("div", {});
    container.appendChild(tableHost);
    function renderEpisodeTable() {
      var query = (searchInput.value || "").trim().toLowerCase();
      var domain = domainSelect.value || "all";
      var arm = armSelect.value || "all";
      var filtered = eps.filter(function (ep) {
        if (domain !== "all" && ep.domain !== domain) return false;
        if (arm !== "all" && ep.arm !== arm) return false;
        if (!query) return true;
        var hay = (ep.scenario_id + " " + ep.arm + " seed " + ep.seed).toLowerCase();
        return hay.indexOf(query) >= 0;
      });
      countSpan.textContent = tr(
        "Showing " + filtered.length + " of " + eps.length + " trajectories",
        "显示 " + filtered.length + " / " + eps.length + " 条轨迹"
      );
      clear(tableHost);
      tableHost.appendChild(buildTable({
        id: "appendix-b-episodes-caption",
        caption: tr(
          "Full " + eps.length + "-trajectory table (deepseek-flash cross-harness comparison)",
          "完整 " + eps.length + " 条轨迹明细表（deepseek-flash 跨框架对照）"
        ),
        columns: [
          { label: "scenario_id", mono: true },
          { label: tr("Domain", "领域") },
          { label: "arm" },
          { label: "Seed", align: "right" },
          { label: "Reward", align: "right" },
          { label: "Perfect" },
          { label: "Stage-1", align: "right" },
          { label: "Stage-2", align: "right" },
          { label: "Tool calls", align: "right" },
          { label: "Budget spent", align: "right" },
          { label: "Tokens", align: "right" },
          { label: "Cost (USD)", align: "right" },
          { label: "Latency (s)", align: "right" },
          { label: "Failures" }
        ],
        rows: filtered.map(function (ep) {
          return [
            ep.scenario_id,
            ep.domain,
            ep.arm,
            ep.seed,
            fmtRatio(ep.reward, 4),
            ep.perfect ? tr("yes", "是") : tr("no", "否"),
            ep.stage1_score_exact,
            ep.stage2_score_exact,
            ep.tool_calls,
            ep.budget_spent,
            fmtInt(ep.total_tokens),
            fmtUsd(ep.cost_usd, 4),
            fmtRatio(ep.latency_s, 2),
            (ep.failure_categories || []).join(", ") || "—"
          ];
        }),
        rowHeaderIndex: 0,
        scroll: true
      }));
    }
    searchInput.addEventListener("input", renderEpisodeTable);
    domainSelect.addEventListener("change", renderEpisodeTable);
    armSelect.addEventListener("change", renderEpisodeTable);
    renderEpisodeTable();

    var aux = vb.auxiliary || [];
    if (aux.length) {
      container.appendChild(textEl("h4", tr("Auxiliary intervention episodes", "辅助干预 episode")));
      container.appendChild(buildTable({
        id: "appendix-b-aux-caption",
        caption: tr("Auxiliary intervention episodes kept outside the primary 180 trajectories", "与 180 条主轨迹分开记录的辅助干预 episode"),
        columns: [
          { label: tr("Type", "类型") },
          { label: "Episode", mono: true },
          { label: tr("Domain / scenario", "领域 / 情景") },
          { label: "Harness" },
          { label: "Stage-1", align: "right" },
          { label: "Stage-2", align: "right" },
          { label: "Reward", align: "right" },
          { label: "Perfect" },
          { label: "Tool calls", align: "right" },
          { label: "Cost (USD)", align: "right" },
          { label: tr("Summary", "摘要") }
        ],
        rows: aux.map(function (a) {
          return [
            a.type,
            a.id,
            (a.domain || "") + " / " + (a.scenario_id || ""),
            a.harness || "—",
            a.s1 || "—",
            a.s2 || "—",
            fmtRatio(a.r, 4),
            a.p ? tr("yes", "是") : tr("no", "否"),
            a.tc,
            fmtUsd(a.c, 4),
            a.summary || ""
          ];
        }),
        rowHeaderIndex: 0,
        scroll: true
      }));
    }
  }

  function renderAppendixC(container) {
    clear(container);
    var vc = VIEWS.C;
    if (!vc) {
      container.appendChild(emptyNote(tr("Dataset not loaded", "数据集未加载"), tr("Run recheck viz with --evidence-dir or --p41-dir.", "请使用 --evidence-dir 或 --p41-dir 生成报告。"), ""));
      return;
    }
    var scope = vc.scope || {};
    container.appendChild(textEl("h3", tr(
      "Deterministic memory projection ablation (60 scenarios)",
      "确定性记忆投影消融（60 情景）"
    )));
    container.appendChild(textEl("p", tr(
      "Deterministic scripted harness · " + scope.scenario_count + " scenarios · ablation seed " + scope.ablation_seed +
      " · " + (scope.dagmem_version || "dagmem 0.1.0") + " vs flat-log vs no-memory · scripted contract " +
      (scope.contract_passed ? "passed" : "failed") + " (" + scope.contract_check_count + " checks) · not an LLM learning claim.",
      "确定性脚本化 harness · " + scope.scenario_count + " 个情景 · 消融种子 " + scope.ablation_seed +
      " · " + (scope.dagmem_version || "dagmem 0.1.0") + " 对比 flat-log 与 no-memory · 脚本契约" +
      (scope.contract_passed ? "通过" : "失败") + "（" + scope.contract_check_count + " 项检查）· 非 LLM 学习结论。"
    ), { className: "note-small num" }));
    var arms = vc.arms || [];
    var metricOptions = [
      "missed_recheck_rate",
      "recheck_recall",
      "recheck_precision",
      "mischange_rate",
      "injected_context_tokens_mean"
    ];
    var controls = el("div", { className: "filter-row" });
    var select = el("select", { id: "appendix-c-metric", "aria-label": tr("Metric", "指标") });
    metricOptions.forEach(function (m) {
      var opt = el("option", { value: m, text: m });
      if (m === viewCState.metric) opt.selected = true;
      select.appendChild(opt);
    });
    controls.appendChild(el("label", { className: "control-group" }, [textEl("span", tr("Metric", "指标"), { className: "control-label" }), select]));
    container.appendChild(controls);
    var chartHost = el("div", { className: "chart-box" });
    container.appendChild(chartHost);
    function renderCChart() {
      var metric = viewCState.metric;
      if (metricOptions.indexOf(metric) < 0) metric = "missed_recheck_rate";
      var isPct = metric !== "injected_context_tokens_mean";
      var items = arms.map(function (arm, idx) {
        var v = (arm.metrics || {})[metric];
        return {
          label: arm.id,
          value: isFiniteNum(v) ? v : null,
          display: isFiniteNum(v) ? (isPct ? fmtPct(v, 1) : fmtRatio(v, 1)) : "—",
          cls: "fill-s" + ((idx % 5) + 1),
          tooltip: arm.id + " · " + metric + ": " + (isFiniteNum(v) ? (isPct ? fmtPct(v, 1) : fmtRatio(v, 1)) : "—")
        };
      });
      drawHorizontalBars(chartHost, {
        items: items,
        axisFmt: isPct ? "pct" : "int",
        left: 150,
        width: 820,
        ariaLabel: tr("Memory ablation metric comparison — ", "记忆消融指标对比 — ") + metric
      });
    }
    select.addEventListener("change", function () {
      viewCState.metric = select.value;
      renderCChart();
    });
    renderCChart();
    container.appendChild(buildTable({
      id: "appendix-c-caption",
      caption: tr("Complete memory ablation summary (" + scope.scenario_count + " deterministic scenarios)", "完整记忆消融汇总表（" + scope.scenario_count + " 个确定性情景）"),
      columns: [
        { label: "arm" },
        { label: "missed_recheck_rate", align: "right" },
        { label: "recheck_recall", align: "right" },
        { label: "recheck_precision", align: "right" },
        { label: "mischange_rate", align: "right" },
        { label: "injected_context_tokens_mean", align: "right" },
        { label: "true_positives", align: "right" },
        { label: "false_positives", align: "right" },
        { label: "false_negatives", align: "right" },
        { label: "truth_total", align: "right" },
        { label: "proposed_total", align: "right" },
        { label: "scenario_count", align: "right" }
      ],
      rows: arms.map(function (arm) {
        var m = arm.metrics || {};
        return [
          arm.id,
          fmtPct(m.missed_recheck_rate, 1),
          fmtPct(m.recheck_recall, 1),
          fmtPct(m.recheck_precision, 1),
          fmtPct(m.mischange_rate, 1),
          fmtRatio(m.injected_context_tokens_mean, 1),
          fmtInt(m.true_positives),
          fmtInt(m.false_positives),
          fmtInt(m.false_negatives),
          fmtInt(m.truth_total),
          fmtInt(m.proposed_total),
          fmtInt(m.scenario_count)
        ];
      }),
      rowHeaderIndex: 0,
      scroll: true
    }));
  }

  function shortDigest(digest) {
    if (!digest) return "—";
    var text = String(digest);
    if (text.indexOf("sha256:") === 0) text = text.slice(7);
    return text.slice(0, 8);
  }

  function formatSci(v) {
    if (!isFiniteNum(v)) return "—";
    if (v === 0) return "0";
    if (Math.abs(v) < 0.001) return v.toExponential(2);
    return v.toFixed(6);
  }

  function renderAppendixD(container) {
    clear(container);
    var vd = VIEWS.D;
    if (!vd) {
      container.appendChild(emptyNote(tr("Dataset not loaded", "数据集未加载"), tr("Run recheck viz with --evidence-dir or --p62-dir.", "请使用 --evidence-dir 或 --p62-dir 生成报告。"), ""));
      return;
    }
    var scope = vd.scope || {};
    var proofs = vd.proofs || {};
    var erratum = vd.erratum || {};
    container.appendChild(textEl("h3", tr(
      "Single-step RL diagnostic: training admission, lineage proof and 350-episode explorer",
      "单步 RL 链路诊断：训练准入、谱系证明与 350 条 episode 浏览器"
    )));
    container.appendChild(textEl("p", tr(
      "claim_scope = " + (scope.claim_scope || "pipeline_operability_only_not_training_gain") + " · model " + scope.model_id +
      " · " + scope.allocated_gpu_count + " / " + scope.total_gpu_count + " × " + (scope.gpu_model || "RTX 3090") +
      " · backend " + (scope.backend || "—") + " · max_steps=" + scope.max_steps + " · admitted groups " + scope.admitted_groups +
      " (" + scope.zero_variance_groups + " zero-variance) · blind scenarios " + scope.blind_scenario_count + ".",
      "claim_scope = " + (scope.claim_scope || "pipeline_operability_only_not_training_gain") + " · 模型 " + scope.model_id +
      " · " + scope.allocated_gpu_count + " / " + scope.total_gpu_count + " × " + (scope.gpu_model || "RTX 3090") +
      " · 后端 " + (scope.backend || "—") + " · max_steps=" + scope.max_steps + " · 准入训练组 " + scope.admitted_groups +
      "（" + scope.zero_variance_groups + " 组零方差）· 盲测情景 " + scope.blind_scenario_count + "。"
    ), { className: "note-small num" }));
    var proofRows = [
      ["claim_scope", scope.claim_scope || "—"],
      ["model_id", scope.model_id || "—"],
      ["backend", scope.backend || "—"],
      [tr("GPU allocation", "GPU 分配"), (scope.allocated_gpu_count !== undefined ? scope.allocated_gpu_count : "—") + " / " + (scope.total_gpu_count !== undefined ? scope.total_gpu_count : "—") + " × " + (scope.gpu_model || "—")],
      ["max_steps", scope.max_steps !== undefined ? String(scope.max_steps) : "—"],
      [tr("Admitted / zero-variance groups", "准入组 / 零方差组"), (scope.admitted_groups !== undefined ? scope.admitted_groups : "—") + " / " + (scope.zero_variance_groups !== undefined ? scope.zero_variance_groups : "—")],
      ["grad_global_norm", fmtRatio(proofs.grad_global_norm, 4) + " (" + tr("all finite", "全部有限") + ": " + (proofs.grad_all_finite ? tr("yes", "是") : tr("no", "否")) + ")"],
      [tr("Nonzero / total grad params", "非零 / 总梯度参数"), (proofs.grad_nonzero_param_count !== undefined ? proofs.grad_nonzero_param_count : "—") + " / " + (proofs.grad_total_param_count !== undefined ? proofs.grad_total_param_count : "—")],
      ["pre_digest → post_digest", String(proofs.pre_digest || "—") + " → " + String(proofs.post_digest || "—")],
      ["reload_matches_post_update", proofs.reload_matches_post_update ? tr("yes", "是") : tr("no", "否")],
      ["param_count", proofs.param_count !== undefined ? fmtInt(proofs.param_count) : "—"],
      ["masked_token_count / leaks", fmtInt(proofs.masked_token_count) + " / " + (proofs.masked_role_leak_count !== undefined ? proofs.masked_role_leak_count : "—")],
      ["max_abs_logprob_diff", formatSci(proofs.max_abs_logprob_diff) + " (tolerance " + (proofs.alignment_tolerance !== undefined ? proofs.alignment_tolerance : "—") + ", passed: " + (proofs.alignment_passed ? tr("yes", "是") : tr("no", "否")) + ")"],
      ["offline_regrade", String(proofs.offline_regrade_text || "—") + " (passed: " + (proofs.offline_regrade_passed ? tr("yes", "是") : tr("no", "否")) + ")"],
      [tr("Recomputed strict pass (base → step_1)", "重算严格通过率（base → step_1）"), (erratum.true_perfect_base !== undefined ? erratum.true_perfect_base : "—") + "/" + (erratum.valid_base !== undefined ? erratum.valid_base : "—") + " → " + (erratum.true_perfect_step1 !== undefined ? erratum.true_perfect_step1 : "—") + "/" + (erratum.valid_step1 !== undefined ? erratum.valid_step1 : "—")],
      [tr("Mean reward (base → step_1)", "平均奖励（base → step_1）"), fmtRatio(erratum.mean_reward_base, 4) + " → " + fmtRatio(erratum.mean_reward_step1, 4)]
    ];
    container.appendChild(textEl("h4", tr("Training admission and lineage proof verification table", "训练准入与谱系摘要核验表")));
    container.appendChild(buildTable({
      id: "appendix-d-proof-caption",
      caption: tr("Training admission, optimizer step, checkpoint reload and offline regrade proofs", "训练准入、优化步、checkpoint 重载与离线重评分证明"),
      columns: [{ label: tr("Item", "项目") }, { label: tr("Value", "值") }],
      rows: proofRows,
      rowHeaderIndex: 0,
      scroll: true
    }));

    var episodes = (vd.episodes || []).map(function (ep) {
      return {
        id: ep.id,
        domain: ep.d,
        base: decodeP62SideForExplorer(ep.b),
        step1: decodeP62SideForExplorer(ep.s),
        delta: ep.delta
      };
    });
    container.appendChild(textEl("h4", tr("350-episode pre/post explorer", "350 条 episode 前后对照浏览器")));
    var filters = el("div", { className: "filter-row" });
    var domainSelect = el("select", { id: "appendix-d-domain-filter", "aria-label": tr("Domain filter", "领域过滤") });
    [["all", tr("All", "全部")], ["materials", tr("Materials", "材料")], ["software", tr("Software", "软件")]].forEach(function (pair) {
      var opt = el("option", { value: pair[0], text: pair[1] });
      if (viewDState.domain === pair[0]) opt.selected = true;
      domainSelect.appendChild(opt);
    });
    var changeSelect = el("select", { id: "appendix-d-change-filter", "aria-label": tr("Change filter", "变化过滤") });
    [["all", tr("All", "全部")], ["improved", tr("Improved", "提升")], ["regressed", tr("Regressed", "退化")], ["unchanged", tr("Unchanged", "未变")]].forEach(function (pair) {
      var opt = el("option", { value: pair[0], text: pair[1] });
      if (viewDState.change === pair[0]) opt.selected = true;
      changeSelect.appendChild(opt);
    });
    var searchInput = el("input", {
      type: "search",
      id: "appendix-d-search",
      placeholder: tr("e.g. software_base_0016", "例如 software_base_0016"),
      "aria-label": tr("Search scenario_id", "搜索 scenario_id")
    });
    searchInput.value = viewDState.search || "";
    var countSpan = textEl("span", "", { className: "note-small num" });
    filters.appendChild(el("label", { className: "control-group" }, [textEl("span", tr("Domain", "领域"), { className: "control-label" }), domainSelect]));
    filters.appendChild(el("label", { className: "control-group" }, [textEl("span", tr("Change", "变化"), { className: "control-label" }), changeSelect]));
    filters.appendChild(el("label", { className: "control-group" }, [textEl("span", tr("Search", "搜索"), { className: "control-label" }), searchInput]));
    filters.appendChild(countSpan);
    container.appendChild(filters);
    var tableHost = el("div", {});
    var detailHost = el("div", { className: "detail-panel" });
    container.appendChild(tableHost);
    container.appendChild(detailHost);
    function filteredEpisodes() {
      var query = (viewDState.search || "").trim().toLowerCase();
      return episodes.filter(function (ep) {
        if (viewDState.domain !== "all" && ep.domain !== viewDState.domain) return false;
        if (viewDState.change !== "all" && ep.delta !== viewDState.change) return false;
        if (query && ep.id.toLowerCase().indexOf(query) < 0) return false;
        return true;
      });
    }
    function renderDetail(ep) {
      clear(detailHost);
      detailHost.appendChild(textEl("h4", tr("Side-by-side episode detail", "Episode 并排详情")));
      if (!ep) {
        detailHost.appendChild(textEl("p", tr("Select an episode row to inspect base versus step_1.", "请选择一行 episode 以查看 base 与 step_1 对照。"), { className: "muted" }));
        return;
      }
      var tone = ep.delta === "improved" ? "ok" : (ep.delta === "regressed" ? "danger" : "muted");
      detailHost.appendChild(el("div", { className: "seed-head" }, [
        textEl("span", ep.id, { className: "mono" }),
        badge(ep.domain, ep.domain === "materials" ? "accent" : "muted"),
        badge(ep.delta, tone)
      ]));
      var base = ep.base || {};
      var step1 = ep.step1;
      var rows = [
        [tr("Final reward", "最终 reward"), fmtRatio(base.reward, 4), step1 ? fmtRatio(step1.reward, 4) : "—"],
        [tr("Perfect", "Perfect"), base.perfect ? tr("yes", "是") : tr("no", "否"), step1 ? (step1.perfect ? tr("yes", "是") : tr("no", "否")) : "—"],
        [tr("Stage-1 exact", "第一阶段精确得分"), base.stage1_score_exact || "—", step1 ? (step1.stage1_score_exact || "—") : "—"],
        [tr("Stage-2 exact", "第二阶段精确得分"), base.stage2_score_exact || "—", step1 ? (step1.stage2_score_exact || "—") : "—"],
        [tr("Tool calls", "工具调用数"), String(base.tool_calls), step1 ? String(step1.tool_calls) : "—"],
        [tr("Budget spent", "预算消耗"), String(base.budget_spent), step1 ? String(step1.budget_spent) : "—"],
        [tr("False-accept cap", "误通过上限"), base.false_accept_cap_applied ? tr("yes", "是") : tr("no", "否"), step1 ? (step1.false_accept_cap_applied ? tr("yes", "是") : tr("no", "否")) : "—"]
      ];
      detailHost.appendChild(buildTable({
        id: "appendix-d-detail-caption",
        caption: ep.id + " — Base vs Step 1",
        columns: [{ label: tr("Metric", "指标") }, { label: "Base" }, { label: "Step 1" }],
        rows: rows,
        rowHeaderIndex: 0
      }));
      function sideCard(title, side) {
        var block = el("div", { className: "claim-block" });
        block.appendChild(textEl("div", title, { className: "claim-block-title" }));
        if (!side) {
          block.appendChild(textEl("p", "—", { className: "muted" }));
          return block;
        }
        block.appendChild(textEl("div", "Stage-1 claims", { className: "claim-block-title" }));
        block.appendChild(claimsBadges(side.stage1_claims));
        block.appendChild(textEl("div", "Stage-2 claims", { className: "claim-block-title" }));
        block.appendChild(claimsBadges(side.stage2_claims));
        return block;
      }
      detailHost.appendChild(el("div", { className: "claims-grid" }, [
        sideCard("Base", base),
        sideCard("Step 1", step1)
      ]));
    }
    function renderExplorer() {
      var filtered = filteredEpisodes();
      countSpan.textContent = tr(
        "Showing " + filtered.length + " of " + episodes.length + " episodes",
        "显示 " + filtered.length + " / " + episodes.length + " 条 episode"
      );
      var selected = null;
      for (var i = 0; i < filtered.length; i++) {
        if (filtered[i].id === viewDState.selectedId) { selected = filtered[i]; break; }
      }
      if (!selected && filtered.length) {
        selected = filtered[0];
        viewDState.selectedId = selected.id;
      }
      if (!selected) viewDState.selectedId = null;
      clear(tableHost);
      tableHost.appendChild(buildTable({
        id: "appendix-d-explorer-caption",
        caption: tr("Filtered 350-episode comparison; select a row to inspect base versus step_1", "筛选后的 350 条 episode 对照；选择任意行查看 base 与 step_1 详情"),
        scroll: true,
        columns: [
          { label: "scenario_id", mono: true },
          { label: tr("Domain", "领域") },
          { label: "Base reward", align: "right" },
          { label: "Step 1 reward", align: "right" },
          { label: "Delta", align: "right" },
          { label: tr("Change", "变化") },
          { label: "Base perfect" },
          { label: "Step 1 perfect" }
        ],
        rows: filtered.map(function (ep) {
          var base = ep.base || {};
          var step1 = ep.step1;
          var baseReward = Number(base.reward || 0);
          var stepReward = step1 ? Number(step1.reward || 0) : null;
          var deltaVal = step1 ? (stepReward - baseReward) : 0;
          var tone = ep.delta === "improved" ? "ok" : (ep.delta === "regressed" ? "danger" : "muted");
          var btn = el("button", {
            type: "button",
            className: "link-button mono",
            text: ep.id,
            "aria-label": ep.id
          });
          btn.addEventListener("click", function () {
            viewDState.selectedId = ep.id;
            renderExplorer();
          });
          return [
            btn,
            ep.domain,
            fmtRatio(base.reward, 4),
            step1 ? fmtRatio(step1.reward, 4) : "—",
            step1 ? (deltaVal > 0 ? "+" : "") + deltaVal.toFixed(4) : "—",
            badge(ep.delta, tone),
            base.perfect ? tr("yes", "是") : tr("no", "否"),
            step1 ? (step1.perfect ? tr("yes", "是") : tr("no", "否")) : "—"
          ];
        }),
        rowHeaderIndex: 0,
        rowClass: function (rIdx) {
          var ep = filtered[rIdx];
          return ep && ep.id === viewDState.selectedId ? "row-selected" : "";
        },
        onRowClick: function (rIdx) {
          var ep = filtered[rIdx];
          if (!ep) return;
          viewDState.selectedId = ep.id;
          renderExplorer();
        }
      }));
      renderDetail(selected);
    }
    domainSelect.addEventListener("change", function () {
      viewDState.domain = domainSelect.value;
      renderExplorer();
    });
    changeSelect.addEventListener("change", function () {
      viewDState.change = changeSelect.value;
      renderExplorer();
    });
    searchInput.addEventListener("input", function () {
      viewDState.search = searchInput.value;
      renderExplorer();
    });
    renderExplorer();
  }

  // -----------------------------------------------------------------------
  // Static i18n, theme, appendix tabs, boot
  // -----------------------------------------------------------------------

  function applyTheme() {
    var root = document.documentElement;
    if (THEME === "auto") {
      root.style.colorScheme = "light dark";
      root.removeAttribute("data-theme");
    } else {
      root.style.colorScheme = THEME;
      root.setAttribute("data-theme", THEME);
    }
    Array.prototype.slice.call(document.querySelectorAll("[data-theme-target]")).forEach(function (btn) {
      btn.setAttribute("aria-pressed", btn.getAttribute("data-theme-target") === THEME ? "true" : "false");
    });
  }

  function applyStaticI18n() {
    Array.prototype.slice.call(document.querySelectorAll("[data-i18n]")).forEach(function (node) {
      var key = node.getAttribute("data-i18n");
      var entry = STATIC[key];
      if (entry) node.textContent = entry[LANG] || entry.en;
      else if (key.indexOf("app_tab_") === 0) {
        var v = key.slice(8).toUpperCase();
        var base = VIEWS[v] ? key : key;
        if (STATIC[base]) node.textContent = STATIC[base][LANG] || STATIC[base].en;
      }
    });
    var enBtn = document.getElementById("lang-en");
    var zhBtn = document.getElementById("lang-zh");
    if (enBtn) enBtn.setAttribute("aria-pressed", LANG === "en" ? "true" : "false");
    if (zhBtn) zhBtn.setAttribute("aria-pressed", LANG === "zh" ? "true" : "false");
    var langGroup = document.getElementById("lang-group");
    if (langGroup) langGroup.setAttribute("aria-label", tr("Display language", "界面语言"));
    var themeGroup = document.getElementById("theme-group");
    if (themeGroup) themeGroup.setAttribute("aria-label", tr("Theme", "主题"));
    var nav = document.querySelector(".section-nav");
    if (nav) nav.setAttribute("aria-label", tr("Report sections", "报告章节"));
    var tablist = document.getElementById("appendix-tablist");
    if (tablist) tablist.setAttribute("aria-label", tr("Appendix datasets", "附录数据集"));
    document.documentElement.setAttribute("lang", LANG === "zh" ? "zh-CN" : "en");
    document.documentElement.setAttribute("data-lang", LANG);
  }

  var appendixTabButtons = Array.prototype.slice.call(document.querySelectorAll("[data-appendix-view]"));
  var appendixPanels = APPENDIX_VIEWS.map(function (v) {
    return document.getElementById("appendix-panel-" + v.toLowerCase());
  });

  function availableAppendixViews() {
    return APPENDIX_VIEWS.filter(function (v) { return !!VIEWS[v]; });
  }

  function ensureAppendixRendered(view) {
    if (appendixState.rendered[view]) return;
    var inner = document.getElementById("appendix-panel-" + view.toLowerCase() + "-inner");
    if (!inner) return;
    appendixState.rendered[view] = true;
    if (view === "Q") renderAppendixQ(inner);
    else if (view === "B") renderAppendixB(inner);
    else if (view === "C") renderAppendixC(inner);
    else if (view === "D") renderAppendixD(inner);
  }

  function activateAppendixTab(view, focus) {
    var avail = availableAppendixViews();
    if (avail.indexOf(view) < 0) return;
    appendixState.active = view;
    appendixTabButtons.forEach(function (btn) {
      var on = btn.getAttribute("data-appendix-view") === view;
      btn.setAttribute("aria-selected", on ? "true" : "false");
      btn.tabIndex = on ? 0 : -1;
      if (on && focus) btn.focus();
    });
    appendixPanels.forEach(function (panel) {
      if (!panel) return;
      var v = panel.id.replace("appendix-panel-", "").toUpperCase();
      if (v === view) panel.removeAttribute("hidden");
      else panel.setAttribute("hidden", "until-found");
    });
    ensureAppendixRendered(view);
  }

  function setupAppendix() {
    var avail = availableAppendixViews();
    var tablist = document.getElementById("appendix-tablist");
    var empty = document.getElementById("appendix-empty");
    appendixTabButtons.forEach(function (btn) {
      var v = btn.getAttribute("data-appendix-view");
      if (avail.indexOf(v) < 0) btn.hidden = true;
      else btn.hidden = false;
    });
    appendixPanels.forEach(function (panel) {
      if (!panel) return;
      var v = panel.id.replace("appendix-panel-", "").toUpperCase();
      if (avail.indexOf(v) < 0) panel.setAttribute("hidden", "until-found");
    });
    if (!avail.length) {
      if (tablist) tablist.hidden = true;
      if (empty) {
        empty.hidden = false;
        empty.textContent = tr(
          "No additional dataset is loaded in standalone mode. Pass --evidence-dir evidence or an explicit --ablation-dir to include appendix datasets.",
          "独立模式未加载额外数据集。传入 --evidence-dir evidence 或显式 --ablation-dir 后可查看附录数据。"
        );
      }
      appendixState.active = null;
      return;
    }
    if (tablist) tablist.hidden = false;
    if (empty) empty.hidden = true;
    var initial = appendixState.active && avail.indexOf(appendixState.active) >= 0
      ? appendixState.active
      : avail[0];
    activateAppendixTab(initial, false);
  }

  appendixTabButtons.forEach(function (btn) {
    btn.addEventListener("click", function () {
      activateAppendixTab(btn.getAttribute("data-appendix-view"), false);
    });
  });

  var appendixTablist = document.getElementById("appendix-tablist");
  if (appendixTablist) {
    appendixTablist.addEventListener("keydown", function (event) {
      var visibleTabs = appendixTabButtons.filter(function (btn) { return !btn.hidden; });
      var idx = visibleTabs.indexOf(document.activeElement);
      if (idx < 0) return;
      var next = null;
      if (event.key === "ArrowRight") next = (idx + 1) % visibleTabs.length;
      else if (event.key === "ArrowLeft") next = (idx - 1 + visibleTabs.length) % visibleTabs.length;
      else if (event.key === "Home") next = 0;
      else if (event.key === "End") next = visibleTabs.length - 1;
      if (next === null) return;
      event.preventDefault();
      activateAppendixTab(visibleTabs[next].getAttribute("data-appendix-view"), true);
    });
  }

  appendixPanels.forEach(function (panel) {
    if (!panel) return;
    panel.addEventListener("beforematch", function () {
      var view = panel.id.replace("appendix-panel-", "").toUpperCase();
      activateAppendixTab(view, false);
    });
  });

  var appendixNavLink = document.querySelector(".nav-appendix");
  if (appendixNavLink) {
    appendixNavLink.addEventListener("click", function () {
      var details = document.getElementById("technical-appendix");
      if (details) details.open = true;
    });
  }

  var appendixDetails = document.getElementById("technical-appendix");
  if (appendixDetails) {
    appendixDetails.addEventListener("toggle", function () {
      if (appendixDetails.open && appendixState.active) {
        ensureAppendixRendered(appendixState.active);
      }
    });
  }

  Array.prototype.slice.call(document.querySelectorAll("[data-lang-target]")).forEach(function (btn) {
    btn.addEventListener("click", function () {
      var target = btn.getAttribute("data-lang-target");
      if (target === LANG) return;
      stopHandoffPlay();
      LANG = target;
      applyStaticI18n();
      renderHeaderLede();
      renderTasks();
      renderHandoff();
      renderAblation();
      renderRl();
      renderProvenance();
      appendixState.rendered = {};
      setupAppendix();
    });
  });

  Array.prototype.slice.call(document.querySelectorAll("[data-theme-target]")).forEach(function (btn) {
    btn.addEventListener("click", function () {
      THEME = btn.getAttribute("data-theme-target");
      applyTheme();
    });
  });

  applyStaticI18n();
  applyTheme();
  renderHeaderLede();
  renderTasks();
  renderHandoff();
  renderAblation();
  renderRl();
  renderProvenance();
  setupAppendix();
})();
"""


if __name__ == "__main__":
    sys.exit(main())
