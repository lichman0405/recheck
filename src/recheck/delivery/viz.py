"""P7.1 built-in offline single-file interactive experiment visualizer.

Pure Python standard library + core ``recheck`` modules only. Generates one
fully self-contained HTML file (no external scripts, stylesheets, fonts or
network calls) with four interactive views:

* View A — single-episode replay from the sanitized P7.1 example
  (materials A/B/C revision + cross-harness control handoff);
* View B — P5.2 five-arm real-model experiment, paired bootstrap forest plot,
  12 x 5 heatmap and episode trace drill-down;
* View C — P4.1 60-scenario deterministic memory ablation;
* View D — P6.2 single-step RL loop and 350-scenario blind re-evaluation with
  the true recomputed ``strict_pass_rate`` (``outcome.perfect``).

The embedded JSON payload is sanitized and escaped so ``</script>`` breakout
is impossible; the generated file is leak-scanned and fails closed on any hit.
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
VIEW_IDS = ("A", "B", "C", "D")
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
DEFAULT_TITLE = "Recheck Experiment Visualizer"
DEFAULT_TITLE_ZH = "Recheck 实验可视化"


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


def _resolve_demo_example(
    evidence_dir: Path | None,
    demo_json: Path | None,
) -> tuple[dict[str, Any], str]:
    """Load the View A sanitized example, falling back to the offline demo."""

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
    # Always make View A work offline: run the deterministic core demo into a
    # temporary directory and read its sanitized example.
    from recheck.delivery.repro_demo import run_repro_demo

    with tempfile.TemporaryDirectory(prefix="recheck-viz-demo-") as temp_dir:
        run_repro_demo(Path(temp_dir))
        data = _load_json(Path(temp_dir) / "sanitized_example.json")
    if not isinstance(data, dict):
        raise RuntimeError("offline repro demo did not produce sanitized_example.json")
    return data, "repro_demo"


def _initial_label(lang: str, en: str, zh: str) -> str:
    return _escape_html(zh if lang == "zh" else en)


def _build_html(payload_json: str, *, lang: str, title: str) -> str:
    lang_attr = "zh-CN" if lang == "zh" else "en"
    tab_labels = [
        ("A", "tab_a", "A · Episode Replay", "A · 单题回放"),
        ("B", "tab_b", "B · P5.2 5-Arm Attribution", "B · P5.2 五臂归因"),
        ("C", "tab_c", "C · P4.1 Memory Ablation", "C · P4.1 记忆消融"),
        ("D", "tab_d", "D · P6.2 Single-Step RL", "D · P6.2 单步 RL"),
    ]
    tabs_html = []
    panels_html = []
    for index, (view, key, en, zh) in enumerate(tab_labels):
        selected = "true" if index == 0 else "false"
        tabindex = "0" if index == 0 else "-1"
        lower = view.lower()
        label = _initial_label(lang, en, zh)
        tabs_html.append(
            f'<button type="button" role="tab" id="tab-{lower}" aria-controls="panel-{lower}" '
            f'aria-selected="{selected}" tabindex="{tabindex}" data-view="{view}" class="tab">'
            f'<span data-i18n="{key}">{label}</span></button>'
        )
        hidden_attr = "" if index == 0 else ' hidden="until-found"'
        panels_html.append(
            f'<section role="tabpanel" id="panel-{lower}" aria-labelledby="tab-{lower}" tabindex="0"{hidden_attr}>'
            f'<div class="panel-inner" id="panel-{lower}-inner"></div></section>'
        )
    title_escaped = _escape_html(title)
    html = _HTML_TEMPLATE
    html = html.replace("__RECHECK_LANG__", lang_attr)
    html = html.replace("__RECHECK_LANG_CODE__", lang)
    html = html.replace("__RECHECK_TITLE__", title_escaped)
    html = html.replace("__RECHECK_HEADER_TITLE__", title_escaped)
    html = html.replace("__RECHECK_TABS__", "\n        ".join(tabs_html))
    html = html.replace("__RECHECK_PANELS__", "\n    ".join(panels_html))
    html = html.replace("__RECHECK_CSS__", _CSS)
    html = html.replace("__RECHECK_DATA__", payload_json)
    html = html.replace("__RECHECK_JS__", _JS)
    return html


def generate_viz(
    out_path: Path | str,
    *,
    evidence_dir: Path | str | None = None,
    demo_json: Path | str | None = None,
    p41_dir: Path | str | None = None,
    p52_dir: Path | str | None = None,
    p62_dir: Path | str | None = None,
    lang: str = "en",
    title: str | None = None,
) -> dict[str, Any]:
    """Generate the single-file offline interactive HTML report."""

    out = Path(out_path)
    lang_code = "zh" if str(lang).lower().startswith("zh") else "en"
    evidence = Path(evidence_dir) if evidence_dir is not None else None
    demo_path = Path(demo_json) if demo_json is not None else None
    p41 = Path(p41_dir) if p41_dir is not None else (evidence / "P4.1" / "02" if evidence else None)
    p52 = Path(p52_dir) if p52_dir is not None else (evidence / "P5.2" / "02" if evidence else None)
    p62 = Path(p62_dir) if p62_dir is not None else (evidence / "P6.2" / "01" if evidence else None)

    example, demo_source = _resolve_demo_example(evidence, demo_path)
    view_a = _build_view_a(example)
    view_b = _build_view_b(p52) if p52 is not None else None
    view_c = _build_view_c(p41) if p41 is not None else None
    view_d = _build_view_d(p62) if p62 is not None else None

    views = {"A": view_a, "B": view_b, "C": view_c, "D": view_d}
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
    html = _build_html(payload_json, lang=lang_code, title=resolved_title)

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
            "Generate a self-contained offline interactive HTML report of the Recheck "
            "P7.1 episode replay, P5.2 five-arm attribution, P4.1 memory ablation and "
            "P6.2 single-step RL blind re-evaluation."
        ),
    )
    parser.add_argument("--out", type=Path, required=True, help="Output path for the standalone HTML report.")
    parser.add_argument(
        "--evidence-dir",
        type=Path,
        default=None,
        help="Root evidence directory (auto-discovers P7.1/02, P5.2/02, P4.1/02, P6.2/01).",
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
# ---------------------------------------------------------------------------

_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="__RECHECK_LANG__" data-lang="__RECHECK_LANG_CODE__">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light dark">
  <title>__RECHECK_TITLE__</title>
  <style>
__RECHECK_CSS__
  </style>
</head>
<body>
  <header class="site-header">
    <div class="header-main">
      <div>
        <p class="eyebrow" data-i18n="eyebrow">Recheck · Offline Experiment Visualizer</p>
        <h1 id="page-title">__RECHECK_HEADER_TITLE__</h1>
        <p class="subtitle" data-i18n="subtitle">Single-file, fully offline interactive report: episode replay, real-model attribution, memory ablation and single-step RL re-evaluation.</p>
      </div>
      <div class="header-controls">
        <div class="segmented" id="lang-group" role="group" aria-label="Language">
          <button type="button" id="lang-en" aria-pressed="true" data-lang-target="en">EN</button>
          <button type="button" id="lang-zh" aria-pressed="false" data-lang-target="zh">中文</button>
        </div>
        <button type="button" id="theme-toggle" class="btn" aria-label="Theme">Theme: Auto</button>
      </div>
    </div>
    <div role="tablist" aria-label="Experiment Views" class="tablist" id="view-tablist">
        __RECHECK_TABS__
    </div>
  </header>
  <main id="main">
    __RECHECK_PANELS__
  </main>
  <footer class="site-footer">
    <span data-i18n="footer">Offline single-file report · zero external resources · embedded payload sanitized and leak-scanned.</span>
  </footer>
  <script id="recheck-viz-data" type="application/json">__RECHECK_DATA__</script>
  <script>
__RECHECK_JS__
  </script>
</body>
</html>
"""
_CSS = r"""
:root {
  color-scheme: light dark;
  --font-sans: system-ui, -apple-system, "Segoe UI", sans-serif;
  --font-mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  --bg: #f4f7f9;
  --bg-elevated: #e9eef2;
  --surface: #ffffff;
  --surface-2: #f5f8fa;
  --chart-surface: #ffffff;
  --text: #16202a;
  --text-muted: #556575;
  --border: rgba(22, 32, 42, 0.12);
  --grid: #e4e9ee;
  --axis: #b6c2cc;
  --accent: #0f766e;
  --accent-contrast: #ffffff;
  --accent-soft: rgba(15, 118, 110, 0.12);
  --good: #0aac23;
  --good-text: #006c10;
  --good-soft: rgba(10, 172, 35, 0.12);
  --warn: #b45309;
  --warn-text: #92400e;
  --warn-soft: rgba(251, 179, 21, 0.18);
  --danger: #dc3c3d;
  --danger-text: #b91c1c;
  --danger-soft: rgba(220, 60, 61, 0.12);
  --neutral-swatch: #8a99a8;
  --series-1: #257de0;
  --series-2: #f47230;
  --series-3: #00b894;
  --series-4: #f2a600;
  --series-5: #ee7fac;
  --code-bg: #f0f4f7;
  --shadow: 0 1px 2px rgba(16, 24, 40, 0.06), 0 1px 3px rgba(16, 24, 40, 0.05);
  --heat-0: #f1f6fd;
  --heat-1: #cce3fd;
  --heat-2: #9dc8f7;
  --heat-3: #519ced;
  --heat-4: #2370cd;
  --heat-5: #0e3d7e;
  --heat-ink-0: #16202a;
  --heat-ink-1: #16202a;
  --heat-ink-2: #16202a;
  --heat-ink-3: #ffffff;
  --heat-ink-4: #ffffff;
  --heat-ink-5: #ffffff;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) {
    --bg: #0b1117;
    --bg-elevated: #111a23;
    --surface: #141d26;
    --surface-2: #1a2530;
    --chart-surface: #191919;
    --text: #e8eef4;
    --text-muted: #98a8b7;
    --border: rgba(232, 238, 244, 0.12);
    --grid: #2a3641;
    --axis: #52616e;
    --accent: #2dd4bf;
    --accent-contrast: #0b1117;
    --accent-soft: rgba(45, 212, 191, 0.14);
    --good: #4ade80;
    --good-text: #86efac;
    --good-soft: rgba(74, 222, 128, 0.16);
    --warn: #fbbf24;
    --warn-text: #fde68a;
    --warn-soft: rgba(251, 191, 36, 0.16);
    --danger: #f87171;
    --danger-text: #fca5a5;
    --danger-soft: rgba(248, 113, 113, 0.16);
    --neutral-swatch: #64748b;
    --series-1: #338ced;
    --series-2: #e76624;
    --series-3: #00a888;
    --series-4: #d28e05;
    --series-5: #e24d8b;
    --code-bg: #0f171f;
    --shadow: 0 1px 2px rgba(0, 0, 0, 0.35), 0 1px 3px rgba(0, 0, 0, 0.3);
    --heat-0: #15222e;
    --heat-1: #0f3a66;
    --heat-2: #1757ac;
    --heat-3: #257de0;
    --heat-4: #519ced;
    --heat-5: #9dc8f7;
    --heat-ink-0: #e8eef4;
    --heat-ink-1: #e8eef4;
    --heat-ink-2: #ffffff;
    --heat-ink-3: #ffffff;
    --heat-ink-4: #0b1117;
    --heat-ink-5: #0b1117;
  }
}
:root[data-theme="dark"] {
  --bg: #0b1117;
  --bg-elevated: #111a23;
  --surface: #141d26;
  --surface-2: #1a2530;
  --chart-surface: #191919;
  --text: #e8eef4;
  --text-muted: #98a8b7;
  --border: rgba(232, 238, 244, 0.12);
  --grid: #2a3641;
  --axis: #52616e;
  --accent: #2dd4bf;
  --accent-contrast: #0b1117;
  --accent-soft: rgba(45, 212, 191, 0.14);
  --good: #4ade80;
  --good-text: #86efac;
  --good-soft: rgba(74, 222, 128, 0.16);
  --warn: #fbbf24;
  --warn-text: #fde68a;
  --warn-soft: rgba(251, 191, 36, 0.16);
  --danger: #f87171;
  --danger-text: #fca5a5;
  --danger-soft: rgba(248, 113, 113, 0.16);
  --neutral-swatch: #64748b;
  --series-1: #338ced;
  --series-2: #e76624;
  --series-3: #00a888;
  --series-4: #d28e05;
  --series-5: #e24d8b;
  --code-bg: #0f171f;
  --shadow: 0 1px 2px rgba(0, 0, 0, 0.35), 0 1px 3px rgba(0, 0, 0, 0.3);
  --heat-0: #15222e;
  --heat-1: #0f3a66;
  --heat-2: #1757ac;
  --heat-3: #257de0;
  --heat-4: #519ced;
  --heat-5: #9dc8f7;
  --heat-ink-0: #e8eef4;
  --heat-ink-1: #e8eef4;
  --heat-ink-2: #ffffff;
  --heat-ink-3: #ffffff;
  --heat-ink-4: #0b1117;
  --heat-ink-5: #0b1117;
}
@supports (color: light-dark(white, black)) {
  :root {
    --adaptive-chart-surface: light-dark(#ffffff, #191919);
  }
  :root[data-theme="light"] {
    color-scheme: light;
  }
  :root[data-theme="dark"] {
    color-scheme: dark;
  }
}
* {
  box-sizing: border-box;
}
html,
body {
  margin: 0;
  padding: 0;
}
body {
  background: var(--bg);
  color: var(--text);
  font-family: var(--font-sans);
  font-size: 15px;
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
}
.site-header {
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  padding: 1.1rem clamp(1rem, 3vw, 2rem) 0;
}
.header-main {
  max-width: 1280px;
  margin: 0 auto;
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  justify-content: space-between;
  gap: 1rem;
  padding-bottom: 0.85rem;
}
.eyebrow {
  margin: 0 0 0.2rem;
  font-size: 0.75rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--text-muted);
  font-weight: 650;
}
h1 {
  margin: 0 0 0.35rem;
  font-size: clamp(1.35rem, 2.4vw, 1.85rem);
  line-height: 1.2;
  letter-spacing: -0.01em;
}
.subtitle {
  margin: 0;
  color: var(--text-muted);
  max-width: 68ch;
  font-size: 0.9rem;
}
.header-controls {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.5rem;
}
.segmented {
  display: inline-flex;
  border: 1px solid var(--border);
  border-radius: 8px;
  overflow: hidden;
  background: var(--surface-2);
}
.segmented button {
  border: 0;
  background: transparent;
  color: var(--text-muted);
  font: inherit;
  font-size: 0.82rem;
  padding: 0.35rem 0.65rem;
  cursor: pointer;
}
.segmented button[aria-pressed="true"] {
  background: var(--accent-soft);
  color: var(--accent);
  font-weight: 650;
}
.segmented button:focus-visible,
.btn:focus-visible,
.tab:focus-visible,
.step-pill:focus-visible,
.heat-cell:focus-visible,
.link-button:focus-visible,
select:focus-visible,
input:focus-visible,
.table-wrapper:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}
.btn {
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text);
  border-radius: 8px;
  padding: 0.38rem 0.75rem;
  font: inherit;
  font-size: 0.85rem;
  cursor: pointer;
}
.btn:hover {
  background: var(--surface-2);
}
.btn-primary {
  background: var(--accent);
  border-color: var(--accent);
  color: var(--accent-contrast);
  font-weight: 650;
}
.btn-primary:hover {
  background: var(--accent);
  filter: brightness(1.05);
}
.tablist {
  max-width: 1280px;
  margin: 0 auto;
  display: flex;
  overflow-x: auto;
  gap: 0.25rem;
  border-bottom: 1px solid var(--border);
  scrollbar-width: thin;
}
.tab {
  position: relative;
  border: 0;
  background: transparent;
  color: var(--text-muted);
  font: inherit;
  font-size: 0.9rem;
  padding: 0.7rem 0.95rem;
  white-space: nowrap;
  cursor: pointer;
  border-radius: 8px 8px 0 0;
}
.tab:hover {
  background: var(--surface-2);
  color: var(--text);
}
.tab[aria-selected="true"] {
  color: var(--text);
  font-weight: 650;
}
.tab[aria-selected="true"]::after {
  content: "";
  position: absolute;
  inset: auto 0 0;
  border-block-end: 3px solid var(--accent);
}
main {
  max-width: 1280px;
  margin: 0 auto;
  padding: 1rem clamp(0.75rem, 3vw, 2rem) 2.5rem;
}
section[role="tabpanel"] {
  padding: 0;
  margin: 0;
}
.panel-inner {
  padding: 1rem 0 0.5rem;
}
.site-footer {
  max-width: 1280px;
  margin: 0 auto;
  padding: 1rem clamp(0.75rem, 3vw, 2rem) 2.5rem;
  color: var(--text-muted);
  font-size: 0.8rem;
  border-top: 1px solid var(--border);
}
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 1rem 1.1rem;
  box-shadow: var(--shadow);
}
.stack {
  display: flex;
  flex-direction: column;
  gap: 1rem;
}
.section-title {
  margin: 0 0 0.6rem;
  font-size: 1.05rem;
  letter-spacing: -0.005em;
}
.subsection-title {
  margin: 0 0 0.45rem;
  font-size: 0.92rem;
  color: var(--text);
}
.muted {
  color: var(--text-muted);
}
.note-small {
  font-size: 0.8rem;
  color: var(--text-muted);
}
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
  gap: 0.75rem;
}
.kpi-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 0.75rem 0.85rem;
  box-shadow: var(--shadow);
}
.kpi-label {
  font-size: 0.72rem;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--text-muted);
  font-weight: 650;
  margin-bottom: 0.25rem;
}
.kpi-value {
  font-size: 1.02rem;
  font-weight: 650;
  line-height: 1.3;
  overflow-wrap: anywhere;
}
.kpi-sub {
  font-size: 0.76rem;
  color: var(--text-muted);
  margin-top: 0.2rem;
}
.banner {
  border: 1px solid var(--border);
  border-left: 4px solid var(--accent);
  border-radius: 12px;
  padding: 0.85rem 1rem;
  background: var(--surface);
}
.banner-warn {
  border-left-color: var(--warn);
  background: var(--warn-soft);
}
.banner-danger {
  border-left-color: var(--danger);
  background: var(--danger-soft);
}
.banner-good {
  border-left-color: var(--good);
  background: var(--good-soft);
}
.banner-info {
  border-left-color: var(--accent);
  background: var(--accent-soft);
}
.banner-title {
  margin: 0 0 0.3rem;
  font-size: 0.95rem;
  font-weight: 700;
}
.banner p {
  margin: 0.25rem 0;
  font-size: 0.88rem;
}
.banner ul {
  margin: 0.35rem 0 0;
  padding-left: 1.2rem;
  font-size: 0.85rem;
}
.badge {
  display: inline-flex;
  align-items: center;
  gap: 0.25rem;
  padding: 0.08rem 0.5rem;
  border-radius: 999px;
  font-size: 0.76rem;
  font-weight: 650;
  border: 1px solid transparent;
  white-space: nowrap;
}
.badge-ok {
  background: var(--good-soft);
  color: var(--good-text);
  border-color: var(--good);
}
.badge-warn {
  background: var(--warn-soft);
  color: var(--warn-text);
  border-color: var(--warn);
}
.badge-danger {
  background: var(--danger-soft);
  color: var(--danger-text);
  border-color: var(--danger);
}
.badge-muted {
  background: var(--surface-2);
  color: var(--text-muted);
  border-color: var(--border);
}
.badge-accent {
  background: var(--accent-soft);
  color: var(--accent);
  border-color: var(--accent);
}
.chart-box {
  background: var(--chart-surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 0.65rem 0.75rem 0.4rem;
  margin: 0.5rem 0 0.75rem;
}
.chart-svg {
  width: 100%;
  height: auto;
  display: block;
  overflow: visible;
}
.chart-svg text {
  font-family: var(--font-sans);
  font-variant-numeric: tabular-nums;
}
.gridline {
  stroke: var(--grid);
  stroke-width: 1;
}
.axis-line {
  stroke: var(--axis);
  stroke-width: 1;
}
.zero-line {
  stroke: var(--text-muted);
  stroke-width: 1.5;
  stroke-dasharray: 6 4;
}
.tick-text,
.axis-label {
  fill: var(--text-muted);
  font-size: 11px;
}
.value-label {
  fill: var(--text);
  font-size: 11px;
  font-weight: 650;
}
.value-label-muted {
  fill: var(--text-muted);
  font-size: 11px;
}
.node-title {
  fill: var(--text);
  font-size: 14px;
  font-weight: 700;
}
.node-sub {
  fill: var(--text-muted);
  font-size: 11px;
}
.node-box {
  fill: var(--surface-2);
  stroke: var(--border);
  stroke-width: 1.2;
}
.node-box-updated {
  fill: var(--good-soft);
  stroke: var(--good);
}
.node-box-revoked {
  fill: var(--danger-soft);
  stroke: var(--danger);
}
.edge {
  fill: none;
  stroke-width: 1.6;
}
.edge-active {
  stroke: var(--accent);
}
.edge-warn {
  stroke: var(--warn);
  stroke-dasharray: 5 4;
}
.edge-danger {
  stroke: var(--danger);
  stroke-dasharray: 5 4;
}
.pill-ok {
  fill: var(--good-soft);
  stroke: var(--good);
}
.pill-warn {
  fill: var(--warn-soft);
  stroke: var(--warn);
}
.pill-danger {
  fill: var(--danger-soft);
  stroke: var(--danger);
}
.pill-muted {
  fill: var(--surface-2);
  stroke: var(--border);
}
.pill-text-ok {
  fill: var(--good-text);
  font-size: 10.5px;
  font-weight: 650;
}
.pill-text-warn {
  fill: var(--warn-text);
  font-size: 10.5px;
  font-weight: 650;
}
.pill-text-danger {
  fill: var(--danger-text);
  font-size: 10.5px;
  font-weight: 650;
}
.pill-text-muted {
  fill: var(--text-muted);
  font-size: 10.5px;
  font-weight: 650;
}
.fill-s1 { fill: var(--series-1); }
.fill-s2 { fill: var(--series-2); }
.fill-s3 { fill: var(--series-3); }
.fill-s4 { fill: var(--series-4); }
.fill-s5 { fill: var(--series-5); }
.whisker {
  stroke: var(--text);
  stroke-width: 1.2;
}
.forest-ci {
  stroke: var(--series-1);
  stroke-width: 2;
}
.forest-dot {
  fill: var(--series-1);
  stroke: var(--surface);
  stroke-width: 2;
}
.fill-good { fill: var(--good); }
.fill-danger { fill: var(--danger); }
.fill-neutral { fill: var(--neutral-swatch); }
.fill-accent { fill: var(--accent); }
.fill-muted { fill: var(--text-muted); }
.stroke-muted { stroke: var(--text-muted); }
.legend {
  display: flex;
  flex-wrap: wrap;
  gap: 0.4rem 0.9rem;
  margin: 0.15rem 0 0.5rem;
  font-size: 0.82rem;
  color: var(--text-muted);
}
.legend-item {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
}
.legend-swatch {
  width: 12px;
  height: 12px;
  border-radius: 3px;
  display: inline-block;
  border: 1px solid var(--border);
}
.swatch-s1 { background: var(--series-1); }
.swatch-s2 { background: var(--series-2); }
.swatch-s3 { background: var(--series-3); }
.swatch-s4 { background: var(--series-4); }
.swatch-s5 { background: var(--series-5); }
.swatch-good { background: var(--good); }
.swatch-danger { background: var(--danger); }
.swatch-neutral { background: var(--neutral-swatch); }
.table-wrapper {
  overflow: auto;
  container-type: inline-size;
  border: 1px solid var(--border);
  border-radius: 10px;
  background: var(--surface);
  max-width: 100%;
}
.table-wrapper.scroll-y {
  max-height: 62vh;
}
table {
  border-collapse: collapse;
  width: 100%;
  font-size: 0.88rem;
}
caption {
  text-align: left;
  padding: 0.65rem 0.75rem;
  font-weight: 650;
  color: var(--text);
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  position: sticky;
  inset-inline-start: 0;
}
th,
td {
  padding: 0.48rem 0.62rem;
  border-bottom: 1px solid var(--border);
  text-align: left;
  vertical-align: top;
}
thead th {
  position: sticky;
  inset-block-start: 0;
  background: var(--surface-2);
  color: var(--text-muted);
  font-size: 0.76rem;
  text-transform: uppercase;
  letter-spacing: 0.03em;
  z-index: 1;
  white-space: nowrap;
}
tbody tr:last-child td,
tbody tr:last-child th {
  border-bottom: 0;
}
tbody th[scope="row"] {
  font-weight: 600;
  color: var(--text);
  background: transparent;
  position: static;
  font-size: inherit;
  text-transform: none;
  letter-spacing: 0;
  white-space: normal;
}
tbody tr:hover {
  background: var(--surface-2);
}
tbody tr.row-selected {
  background: var(--accent-soft);
}
.num,
.tabular,
.kpi-value,
.mono {
  font-variant-numeric: tabular-nums;
}
th.num,
td.num {
  text-align: right;
  font-variant-numeric: tabular-nums;
}
.mono {
  font-family: var(--font-mono);
  font-size: 0.84em;
}
.controls-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.5rem;
  margin: 0.35rem 0 0.75rem;
}
.filter-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.75rem;
  align-items: flex-end;
  margin: 0.5rem 0 0.75rem;
}
.filter-row label {
  display: flex;
  flex-direction: column;
  gap: 0.2rem;
  font-size: 0.78rem;
  color: var(--text-muted);
  font-weight: 600;
}
select,
input[type="search"] {
  font: inherit;
  font-size: 0.85rem;
  padding: 0.38rem 0.5rem;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text);
}
.progress-track {
  display: flex;
  flex-wrap: wrap;
  gap: 0.3rem;
  margin: 0.4rem 0 0.75rem;
}
.step-pill {
  min-width: 2rem;
  height: 2rem;
  padding: 0 0.35rem;
  border-radius: 999px;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text-muted);
  font: inherit;
  font-size: 0.76rem;
  font-variant-numeric: tabular-nums;
  cursor: pointer;
}
.step-pill:hover {
  background: var(--surface-2);
  color: var(--text);
}
.step-pill[aria-current="step"] {
  background: var(--accent);
  border-color: var(--accent);
  color: var(--accent-contrast);
  font-weight: 700;
}
.step-card {
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 0.85rem 0.95rem;
  background: var(--surface-2);
  margin-bottom: 0.85rem;
}
.step-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.5rem;
  margin-bottom: 0.3rem;
}
.step-title {
  margin: 0;
  font-size: 1rem;
}
.step-desc {
  margin: 0.2rem 0 0;
  font-size: 0.88rem;
}
.diagrams-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
  gap: 1rem;
}
.diagram-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 0.75rem;
}
.diagram-card h3 {
  margin: 0 0 0.4rem;
  font-size: 0.88rem;
}
details.json-inspector {
  margin-top: 0.85rem;
}
details.json-inspector summary {
  cursor: pointer;
  font-weight: 650;
  font-size: 0.88rem;
  padding: 0.35rem 0;
}
pre.json-block {
  background: var(--code-bg);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 0.75rem;
  overflow: auto;
  max-height: 340px;
  font-family: var(--font-mono);
  font-size: 0.76rem;
  line-height: 1.45;
  white-space: pre-wrap;
  word-break: break-word;
  margin: 0.35rem 0 0;
}
.empty-state {
  border: 1px dashed var(--border);
  border-radius: 14px;
  padding: 1.4rem;
  background: var(--surface);
}
.empty-state h2 {
  margin: 0 0 0.4rem;
  font-size: 1.05rem;
}
.empty-state pre {
  background: var(--code-bg);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 0.7rem 0.85rem;
  overflow: auto;
  font-family: var(--font-mono);
  font-size: 0.8rem;
  margin: 0.6rem 0 0;
}
.chart-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
  gap: 1rem;
}
.heatmap-table th,
.heatmap-table td {
  padding: 0.24rem;
  border-bottom: 1px solid var(--border);
  vertical-align: middle;
}
.heatmap-table thead th {
  text-align: center;
  white-space: normal;
  padding: 0.45rem 0.25rem;
}
.heatmap-table tbody th {
  white-space: nowrap;
  min-width: 165px;
  padding-left: 0.6rem;
}
.heat-cell {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 1px;
  width: 100%;
  min-width: 68px;
  border: 0;
  border-radius: 8px;
  padding: 0.38rem 0.25rem;
  cursor: pointer;
  font: inherit;
  line-height: 1.25;
}
.heat-cell:hover {
  filter: brightness(1.05);
}
.heat-cell.selected {
  outline: 2px solid var(--accent);
  outline-offset: 1px;
}
.heat-cell[data-bin="0"] { background: var(--heat-0); color: var(--heat-ink-0); }
.heat-cell[data-bin="1"] { background: var(--heat-1); color: var(--heat-ink-1); }
.heat-cell[data-bin="2"] { background: var(--heat-2); color: var(--heat-ink-2); }
.heat-cell[data-bin="3"] { background: var(--heat-3); color: var(--heat-ink-3); }
.heat-cell[data-bin="4"] { background: var(--heat-4); color: var(--heat-ink-4); }
.heat-cell[data-bin="5"] { background: var(--heat-5); color: var(--heat-ink-5); }
.heat-value {
  font-weight: 700;
  font-size: 0.86rem;
}
.heat-sub {
  font-size: 0.7rem;
  opacity: 0.9;
}
.seed-card {
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 0.75rem;
  margin-bottom: 0.75rem;
  background: var(--surface);
}
.seed-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.5rem;
  margin-bottom: 0.5rem;
}
.seed-title {
  margin: 0;
  font-size: 0.92rem;
}
.claims-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 0.5rem;
  margin-top: 0.5rem;
}
.claim-block {
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 0.5rem 0.6rem;
  background: var(--surface-2);
}
.claim-block-title {
  font-size: 0.75rem;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--text-muted);
  font-weight: 650;
  margin-bottom: 0.3rem;
}
.claim-badges {
  display: flex;
  flex-wrap: wrap;
  gap: 0.3rem;
}
.link-button {
  border: 0;
  background: transparent;
  padding: 0;
  color: var(--accent);
  font: inherit;
  font-weight: 600;
  cursor: pointer;
  text-align: left;
  text-decoration: underline dotted;
  text-underline-offset: 2px;
}
.link-button:hover {
  text-decoration: underline;
  text-decoration-style: solid;
}
.detail-panel {
  margin-top: 1rem;
}
.seed-scroll {
  max-height: 70vh;
  overflow: auto;
}
.two-col {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
  gap: 1rem;
}
@media (max-width: 700px) {
  .header-main {
    flex-direction: column;
  }
  .kpi-grid {
    grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
  }
  .chart-box {
    padding: 0.5rem 0.35rem 0.3rem;
  }
}
@container (max-width: 560px) {
  table {
    font-size: 0.8rem;
  }
  th,
  td {
    padding: 0.38rem 0.42rem;
  }
}
@media (forced-colors: active) {
  .tab[aria-selected="true"] {
    border-bottom: 3px solid Highlight;
  }
  .tab[aria-selected="true"]::after {
    border-block-end-color: Highlight;
  }
  .badge,
  .btn,
  .step-pill,
  .heat-cell {
    border: 1px solid ButtonText;
  }
  .step-pill[aria-current="step"] {
    outline: 2px solid Highlight;
    outline-offset: 1px;
  }
}
"""
_JS = r"""
(function () {
  "use strict";

  var DATA = JSON.parse(document.getElementById("recheck-viz-data").textContent);
  var SVG_NS = "http" + "://www.w3.org/2000/svg";
  var LANG = DATA.default_lang === "zh" ? "zh" : "en";
  var THEME = "auto";
  var VIEW_IDS = ["A", "B", "C", "D"];
  var activeView = "A";
  var rendered = {};
  var viewAState = { step: 0, playing: false, timer: null };
  var viewBState = { barMetric: "episode_reward", forestMetric: "episode_reward", cell: null };
  var viewCState = { metric: "missed_recheck_rate" };
  var viewDState = { domain: "all", change: "all", search: "", selectedId: null };

  var I18N = {
    en: {
      eyebrow: "Recheck · Offline Experiment Visualizer",
      subtitle: "Single-file, fully offline interactive report: episode replay, real-model attribution, memory ablation and single-step RL re-evaluation.",
      footer: "Offline single-file report · zero external resources · embedded payload sanitized and leak-scanned.",
      lang_group: "Display language",
      theme: "Theme",
      theme_auto: "Auto",
      theme_light: "Light",
      theme_dark: "Dark",
      theme_toggle_aria: "Theme",
      tab_a: "A · Episode Replay",
      tab_b: "B · P5.2 5-Arm Attribution",
      tab_c: "C · P4.1 Memory Ablation",
      tab_d: "D · P6.2 Single-Step RL",
      empty_title: "Not loaded in standalone mode",
      empty_body: "This view needs an evidence directory or an explicit override directory. Generate a fully populated report with:",
      empty_cli_label: "Example command:",
      view: "View",
      phase_stage1: "Stage-1 materials",
      phase_stage2: "Stage-2 revision",
      phase_control: "Control plane & ledger",
      phase_info: "Info",
      kpi_claim: "Claim",
      kpi_claim_sub: "stage 1 → stage 2 [MPa interval] (evidence version)",
      kpi_reward: "Reward",
      kpi_reward_sub: "exact episode reward",
      kpi_budget: "Tool budget spent",
      kpi_budget_sub: "spent / initial",
      kpi_stale: "Stale writes blocked",
      kpi_stale_sub: "zero stale writes succeeded",
      succeeded: "succeeded",
      prev: "Prev",
      play: "Play",
      pause: "Pause",
      next: "Next",
      reset: "Reset",
      step_label: "Step",
      progress_label: "Timeline steps",
      no_steps: "No replay steps available.",
      inspector_title: "Active step sanitized JSON",
      diagram_materials_title: "Materials dependency & revision state",
      diagram_control_title: "Control & ledger state",
      legend_links: "Solid = current evidence link · dashed = stale/revoked link",
      status_active: "active",
      status_revoked: "revoked",
      status_updated: "updated",
      claim: "Claim",
      evidence_version: "evidence",
      changed: "changed",
      unchanged: "unchanged",
      harness_actor: "Harness / actor",
      pending_recheck: "Pending recheck IDs",
      sealed_decisions: "Sealed decision IDs",
      active_evidence: "Active evidence IDs",
      inject_review: "Inject / review",
      inject_messages: "Inject messages",
      review_readonly: "Review read-only",
      yes: "yes",
      no: "no",
      handoff: "Handoff bundle",
      fork: "Fork",
      epoch: "Epoch",
      budget: "Budget",
      snapshot_files: "snapshot files",
      cursor: "cursor",
      inherited_retry: "inherited retries",
      last_error: "Last error",
      stale_log: "Stale-write rejection log (RECHECK_E_EPOCH_STALE)",
      none_yet: "none yet",
      control_budget: "Control budget",
      tool_budget: "Tool budget",
      remaining: "remaining",
      spent: "spent",
      paused_yes: "paused",
      paused_no: "running",
      branch: "branch",
      b_scope_title: "P5.2 scope & cost",
      b_scope_model: "Model",
      b_scope_temp: "Temperature",
      b_scope_design: "Design",
      b_aux_short: "auxiliary episodes",
      b_scope_cost: "Total cost",
      b_hard_cap: "hard cap",
      b_scope_blind: "Blind group overlap",
      b_bar_title: "5-arm metric comparison",
      b_metric_label: "Metric",
      b_bar_table_caption: "Arm metric values (with 95% CI where available)",
      b_table_arm: "Arm",
      b_table_value: "Value",
      b_table_ci: "95% CI",
      b_forest_title: "Paired cluster-bootstrap 95% CI forest plot",
      b_forest_metric: "Metric",
      b_forest_table_caption: "Paired differences with 95% cluster-bootstrap CI",
      b_comparison: "Comparison",
      b_arm_a: "Arm A",
      b_arm_b: "Arm B",
      b_diff: "Diff",
      b_ci: "95% CI",
      b_verdict: "Verdict",
      b_excludes_zero: "Excludes 0",
      b_crosses_zero: "Crosses 0 — inconclusive",
      b_heatmap_title: "12 scenarios × 5 arms heatmap (3-seed mean reward)",
      b_heatmap_caption: "Heatmap of 3-seed mean episode reward; cells show mean reward and perfect count (perfect / 3). Click any cell for the episode trace drill-down.",
      b_heatmap_note: "Sequential blue scale: lighter = lower reward, darker = higher reward. Click a cell to inspect all three seeds below.",
      b_drill_title: "Episode trace drill-down",
      b_drill_hint: "Select a heatmap cell to inspect all three seeds.",
      b_aux_title: "Auxiliary intervention episodes",
      b_aux_caption: "Three auxiliary intervention episodes kept separate from the 180 primary episodes",
      b_aux_type: "Type",
      b_aux_episode: "Episode",
      b_aux_domain: "Domain / scenario",
      b_aux_harness: "Harness",
      b_aux_reward: "Reward",
      b_aux_summary: "Summary",
      stage1_score_exact: "Stage-1 exact score",
      stage2_score_exact: "Stage-2 exact score",
      final_reward: "Final reward",
      perfect: "Perfect",
      tool_calls: "Tool calls",
      budget_spent: "Budget spent",
      total_tokens: "Total tokens",
      cost_usd: "Cost (USD)",
      latency_s: "Latency (s)",
      failure_categories: "Failure categories",
      stage1_claims: "Stage-1 claims",
      stage2_claims: "Stage-2 claims",
      gold: "gold",
      evidence_issue: "evidence issue",
      c_scope_title: "P4.1 memory ablation scope",
      c_scripted: "Deterministic scripted harness",
      c_scenarios: "scenarios",
      c_ablation_seed: "ablation seed",
      c_not_llm: "not an LLM learning claim",
      c_scope_note: "Compares real Rust dagmem 0.1.0 projection against flat-log and no-memory on scripted two-stage scenarios.",
      c_chart_title: "Memory ablation metric comparison",
      c_metric: "Metric",
      c_table_caption: "Complete memory ablation summary (60 deterministic scenarios)",
      c_arm: "Arm",
      d_honesty_title: "Scientific honesty boundary — pipeline operability only",
      d_claim_scope: "claim_scope",
      d_hardware: "Hardware",
      d_backend: "Backend",
      d_steps: "Training steps",
      d_groups: "Training groups",
      d_zero_var: "groups with zero reward variance",
      gpus_rtx3090: "RTX 3090 GPUs",
      d_honesty_line: "This single-step run proves that the end-to-end RL loop can execute; it does NOT establish a training gain. Any training-gain claim requires multi-seed, equal-budget, controlled comparisons.",
      d_notes_title: "Scientific honesty notes (source text)",
      d_erratum_title: "L14 Erratum — strict_pass_rate vs mean_reward",
      d_erratum_body: "Historical P6.2 files preserved the aliased strict_pass_rate field (= mean_reward). True strict pass rate below is recomputed from saved outcomes via outcome.perfect; it is 0/350 → 0/350 while partial credit and mean_reward changed.",
      d_table_metric: "Metric",
      d_base: "Base",
      d_step1: "Step 1",
      d_note: "Note",
      d_true_strict: "True strict_pass_rate (outcome.perfect)",
      d_true_strict_note: "recomputed from saved episodes; never the aliased historical field",
      d_partial: "Partial-credit episodes (final_reward > 0)",
      d_partial_note: "nonzero-reward episode count",
      d_mean_reward: "mean_reward",
      d_mean_reward_note: "mean capped episode reward",
      d_unnecessary: "unnecessary_change_rate",
      d_unnecessary_note: "gold-unaffected claims changed between stages",
      d_historical_alias: "Historical aliased strict_pass_rate field",
      d_historical_alias_note: "archived P6.2 field equals mean_reward; erratum L14",
      d_recompute_missing: "not recomputed (episode files missing)",
      d_proofs_title: "Training step proofs",
      d_proof_grad: "Gradient global norm",
      d_proof_params: "Parameter digest",
      d_proof_logprob: "Max logprob alignment diff",
      d_proof_mask: "Masked tokens",
      d_proof_regrade: "Offline regrade exact match",
      d_finite: "all finite",
      d_nonzero: "nonzero",
      d_reload_match: "reload match",
      d_params: "params",
      d_tolerance: "tolerance",
      d_leaks: "leaks",
      d_passed: "passed",
      d_exact_all: "all exact",
      d_compare_title: "Pre / post blind re-evaluation (350 scenarios)",
      d_compare_note: "Base vs step_1 across mean_reward, strict_pass_rate, false_accept_rate, unnecessary_change_rate and decidable_coverage. strict_pass_rate is the true recomputed outcome.perfect rate.",
      d_delta_title: "Episode delta breakdown",
      d_delta_caption: "Episode change counts (improved / regressed / unchanged) by domain",
      d_explorer_title: "350-episode pre/post explorer",
      d_filter_domain: "Domain",
      d_filter_change: "Change",
      d_search: "Search scenario_id",
      d_search_placeholder: "e.g. materials_base_0031",
      d_showing: "Showing {shown} of {total} episodes",
      d_explorer_caption: "Filtered episode pre/post comparison; click any row to inspect side-by-side base vs step_1",
      d_detail_title: "Side-by-side episode detail",
      d_no_selection: "Select an episode row to inspect base vs step_1.",
      d_delta: "Delta",
      d_change: "Change",
      d_false_accept_cap: "False-accept cap applied",
      d_all: "All",
      d_materials: "Materials",
      d_software: "Software",
      d_overall: "Overall",
      d_improved: "Improved",
      d_regressed: "Regressed",
      d_unchanged: "Unchanged",
      metric_episode_reward: "episode_reward",
      metric_stage2_strict_accuracy: "stage2_strict_accuracy",
      metric_unnecessary_change_rate: "unnecessary_change_rate",
      metric_false_accept_rate: "false_accept_rate",
      metric_recheck_precision: "recheck_precision",
      metric_recheck_recall: "recheck_recall",
      metric_mean_cost_usd: "mean_cost_usd",
      metric_mean_latency_s: "mean_latency_s",
      metric_missed_recheck_rate: "missed_recheck_rate",
      metric_mischange_rate: "mischange_rate",
      metric_injected_context_tokens_mean: "injected_context_tokens_mean",
      metric_mean_reward: "mean_reward",
      metric_strict_pass_rate: "strict_pass_rate",
      metric_decidable_coverage: "decidable_coverage"
    },
    zh: {
      eyebrow: "Recheck · 离线实验可视化",
      subtitle: "单文件、完全离线的交互式报告：单题回放、真实模型归因、记忆消融与单步 RL 重评。",
      footer: "离线单文件报告 · 零外部资源 · 内嵌数据已脱敏并通过泄漏扫描。",
      lang_group: "界面语言",
      theme: "主题",
      theme_auto: "自动",
      theme_light: "浅色",
      theme_dark: "深色",
      theme_toggle_aria: "切换主题",
      tab_a: "A · 单题回放",
      tab_b: "B · P5.2 五臂归因",
      tab_c: "C · P4.1 记忆消融",
      tab_d: "D · P6.2 单步 RL",
      empty_title: "独立模式未加载",
      empty_body: "此视图需要证据目录或显式覆盖目录。请使用以下命令生成完整报告：",
      empty_cli_label: "示例命令：",
      view: "视图",
      phase_stage1: "第一阶段材料修订",
      phase_stage2: "第二阶段证据修订",
      phase_control: "控制面与账本",
      phase_info: "信息",
      kpi_claim: "Claim",
      kpi_claim_sub: "阶段 1 → 阶段 2 [MPa 区间]（证据版本）",
      kpi_reward: "Reward",
      kpi_reward_sub: "精确 episode reward",
      kpi_budget: "工具预算消耗",
      kpi_budget_sub: "已用 / 初始",
      kpi_stale: "陈旧写入拦截",
      kpi_stale_sub: "陈旧写入零成功",
      succeeded: "成功",
      prev: "上一步",
      play: "播放",
      pause: "暂停",
      next: "下一步",
      reset: "重置",
      step_label: "步骤",
      progress_label: "时间线步骤",
      no_steps: "没有可回放的步骤。",
      inspector_title: "当前步骤脱敏 JSON",
      diagram_materials_title: "材料依赖与修订状态",
      diagram_control_title: "控制面与账本状态",
      legend_links: "实线 = 当前有效证据链接 · 虚线 = 过期/撤销链接",
      status_active: "有效",
      status_revoked: "已撤销",
      status_updated: "已更新",
      claim: "Claim",
      evidence_version: "证据版本",
      changed: "已变更",
      unchanged: "未变更",
      harness_actor: "Harness / 执行者",
      pending_recheck: "待复核集合",
      sealed_decisions: "已封存决策",
      active_evidence: "有效证据",
      inject_review: "注入 / 审阅",
      inject_messages: "注入消息数",
      review_readonly: "只读审阅",
      yes: "是",
      no: "否",
      handoff: "交接包",
      fork: "分支分叉",
      epoch: "Epoch",
      budget: "预算",
      snapshot_files: "快照文件",
      cursor: "游标",
      inherited_retry: "继承重试",
      last_error: "最近错误",
      stale_log: "陈旧写入拒绝日志（RECHECK_E_EPOCH_STALE）",
      none_yet: "暂无",
      control_budget: "控制预算",
      tool_budget: "工具预算",
      remaining: "剩余",
      spent: "已用",
      paused_yes: "已暂停",
      paused_no: "运行中",
      branch: "分支",
      b_scope_title: "P5.2 范围与成本",
      b_scope_model: "模型",
      b_scope_temp: "温度",
      b_scope_design: "设计",
      b_aux_short: "辅助 episode",
      b_scope_cost: "总成本",
      b_hard_cap: "硬上限",
      b_scope_blind: "与盲测组重叠",
      b_bar_title: "五臂指标对比",
      b_metric_label: "指标",
      b_bar_table_caption: "各实验臂指标值（含可用 95% CI）",
      b_table_arm: "实验臂",
      b_table_value: "值",
      b_table_ci: "95% CI",
      b_forest_title: "配对聚类 Bootstrap 95% CI 森林图",
      b_forest_metric: "指标",
      b_forest_table_caption: "配对差值及 95% 聚类 Bootstrap 置信区间",
      b_comparison: "对比",
      b_arm_a: "臂 A",
      b_arm_b: "臂 B",
      b_diff: "差值",
      b_ci: "95% CI",
      b_verdict: "判定",
      b_excludes_zero: "不包含 0",
      b_crosses_zero: "跨越 0 — 不显著",
      b_heatmap_title: "12 情景 × 5 实验臂热力图（3 种子平均 reward）",
      b_heatmap_caption: "3 种子平均 episode reward 热力图；单元格显示平均 reward 与 perfect 计数（perfect / 3）。点击任意单元格查看轨迹钻取。",
      b_heatmap_note: "蓝色顺序色阶：越浅 = reward 越低，越深 = reward 越高。点击单元格查看下方三个种子的详情。",
      b_drill_title: "Episode 轨迹钻取",
      b_drill_hint: "选择一个热力图单元格以查看全部三个种子。",
      b_aux_title: "辅助干预 episode",
      b_aux_caption: "与 180 条主实验 episode 分开记录的 3 条辅助干预 episode",
      b_aux_type: "类型",
      b_aux_episode: "Episode",
      b_aux_domain: "领域 / 情景",
      b_aux_harness: "Harness",
      b_aux_reward: "Reward",
      b_aux_summary: "摘要",
      stage1_score_exact: "阶段 1 精确得分",
      stage2_score_exact: "阶段 2 精确得分",
      final_reward: "最终 reward",
      perfect: "Perfect",
      tool_calls: "工具调用数",
      budget_spent: "预算消耗",
      total_tokens: "总 token 数",
      cost_usd: "成本（USD）",
      latency_s: "延迟（秒）",
      failure_categories: "失败类别",
      stage1_claims: "阶段 1 Claims",
      stage2_claims: "阶段 2 Claims",
      gold: "gold",
      evidence_issue: "证据问题",
      c_scope_title: "P4.1 记忆消融范围",
      c_scripted: "确定性脚本化 harness",
      c_scenarios: "个情景",
      c_ablation_seed: "消融随机种子",
      c_not_llm: "非 LLM 学习结论",
      c_scope_note: "在脚本化两阶段情景上比较真实 Rust dagmem 0.1.0 投影与 flat-log、no-memory。",
      c_chart_title: "记忆消融指标对比",
      c_metric: "指标",
      c_table_caption: "完整记忆消融汇总表（60 个确定性情景）",
      c_arm: "实验臂",
      d_honesty_title: "科学诚实边界 — 仅证明训练闭环可运行",
      d_claim_scope: "claim_scope",
      d_hardware: "硬件",
      d_backend: "后端",
      d_steps: "训练步数",
      d_groups: "训练组",
      d_zero_var: "组内奖励零方差",
      gpus_rtx3090: "块 RTX 3090 GPU",
      d_honesty_line: "本次单步运行仅证明端到端 RL 训练闭环可执行，绝不构成训练收益证明；任何训练收益结论都需要多种子、等预算、受控对照。",
      d_notes_title: "科学诚实声明（源文本）",
      d_erratum_title: "L14 勘误 — strict_pass_rate 与 mean_reward",
      d_erratum_body: "历史 P6.2 文件中 strict_pass_rate 字段曾与 mean_reward 同值。下方真正严格通过率按保存轨迹的 outcome.perfect 离线重算：0/350 → 0/350；部分得分题数与 mean_reward 另有变化。",
      d_table_metric: "指标",
      d_base: "Base",
      d_step1: "Step 1",
      d_note: "说明",
      d_true_strict: "真正 strict_pass_rate（outcome.perfect）",
      d_true_strict_note: "由已保存 episode 离线重算，绝不使用历史别名",
      d_partial: "部分得分 episode 数（final_reward > 0）",
      d_partial_note: "非零 reward episode 计数",
      d_mean_reward: "mean_reward",
      d_mean_reward_note: "封顶后平均 episode reward",
      d_unnecessary: "unnecessary_change_rate",
      d_unnecessary_note: "金标准未受影响 claim 在两阶段间发生改判的比例",
      d_historical_alias: "历史别名字段 strict_pass_rate",
      d_historical_alias_note: "归档 P6.2 字段等于 mean_reward；勘误 L14",
      d_recompute_missing: "未重算（缺少 episode 文件）",
      d_proofs_title: "训练步证明",
      d_proof_grad: "全局梯度范数",
      d_proof_params: "参数摘要",
      d_proof_logprob: "Logprob 对齐最大误差",
      d_proof_mask: "屏蔽 token 数",
      d_proof_regrade: "离线重评分精确匹配",
      d_finite: "全部有限",
      d_nonzero: "非零",
      d_reload_match: "重载一致",
      d_params: "参数",
      d_tolerance: "容差",
      d_leaks: "泄漏",
      d_passed: "通过",
      d_exact_all: "全部精确",
      d_compare_title: "盲测前后重评（350 个情景）",
      d_compare_note: "Base 与 step_1 在 mean_reward、strict_pass_rate、false_accept_rate、unnecessary_change_rate 与 decidable_coverage 上的对比。strict_pass_rate 为按 outcome.perfect 重算的真实值。",
      d_delta_title: "Episode 变化分解",
      d_delta_caption: "各领域 episode 变化计数（improved / regressed / unchanged）",
      d_explorer_title: "350 条 Episode 前后对照浏览器",
      d_filter_domain: "领域",
      d_filter_change: "变化",
      d_search: "搜索 scenario_id",
      d_search_placeholder: "例如 materials_base_0031",
      d_showing: "显示 {shown} / {total} 条 episode",
      d_explorer_caption: "筛选后的 episode 前后对照；点击任意行查看 base 与 step_1 并排详情",
      d_detail_title: "Episode 并排详情",
      d_no_selection: "请选择一行 episode 以查看 base 与 step_1 对照。",
      d_delta: "变化",
      d_change: "变化类型",
      d_false_accept_cap: "应用 false-accept 封顶",
      d_all: "全部",
      d_materials: "材料",
      d_software: "软件",
      d_overall: "总体",
      d_improved: "提升",
      d_regressed: "退化",
      d_unchanged: "未变",
      metric_episode_reward: "episode_reward",
      metric_stage2_strict_accuracy: "stage2_strict_accuracy",
      metric_unnecessary_change_rate: "unnecessary_change_rate",
      metric_false_accept_rate: "false_accept_rate",
      metric_recheck_precision: "recheck_precision",
      metric_recheck_recall: "recheck_recall",
      metric_mean_cost_usd: "mean_cost_usd",
      metric_mean_latency_s: "mean_latency_s",
      metric_missed_recheck_rate: "missed_recheck_rate",
      metric_mischange_rate: "mischange_rate",
      metric_injected_context_tokens_mean: "injected_context_tokens_mean",
      metric_mean_reward: "mean_reward",
      metric_strict_pass_rate: "strict_pass_rate",
      metric_decidable_coverage: "decidable_coverage"
    }
  };

  function t(key) {
    var table = I18N[LANG] || I18N.en;
    if (Object.prototype.hasOwnProperty.call(table, key)) return table[key];
    if (Object.prototype.hasOwnProperty.call(I18N.en, key)) return I18N.en[key];
    return key;
  }

  function metricLabel(key) {
    var k = "metric_" + key;
    var value = t(k);
    return value === k ? key : value;
  }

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

  function fmtRatio(v, digits) {
    if (v === null || v === undefined || typeof v !== "number" || !isFinite(v)) return "—";
    return v.toFixed(digits === undefined ? 4 : digits);
  }

  function fmtPct(v, digits) {
    if (v === null || v === undefined || typeof v !== "number" || !isFinite(v)) return "—";
    return (v * 100).toFixed(digits === undefined ? 1 : digits) + "%";
  }

  function fmtUsd(v, digits) {
    if (v === null || v === undefined || typeof v !== "number" || !isFinite(v)) return "—";
    return "$" + v.toFixed(digits === undefined ? 4 : digits);
  }

  function fmtSec(v) {
    if (v === null || v === undefined || typeof v !== "number" || !isFinite(v)) return "—";
    return v.toFixed(2) + " s";
  }

  function fmtMetricValue(fmt, v) {
    if (v === null || v === undefined) return "—";
    if (typeof v === "number" && !isFinite(v)) return "—";
    if (fmt === "pct") return fmtPct(v, 1);
    if (fmt === "usd") return fmtUsd(v, 4);
    if (fmt === "sec") return fmtSec(v);
    if (fmt === "int") return Math.round(Number(v)).toLocaleString("en-US");
    if (fmt === "num1") return Number(v).toFixed(1);
    return fmtRatio(v, 4);
  }

  function fmtAxisValue(fmt, v) {
    if (fmt === "pct") return fmtPct(v, 0);
    if (fmt === "usd") return "$" + Number(v).toFixed(2);
    if (fmt === "sec") return Number(v).toFixed(1) + "s";
    if (fmt === "int") return String(Math.round(Number(v)));
    if (fmt === "num1") return Number(v).toFixed(1);
    return Number(v).toFixed(2);
  }

  function fmtSigned(fmt, v) {
    if (v === null || v === undefined || typeof v !== "number" || !isFinite(v)) return "—";
    var text = fmtMetricValue(fmt, v);
    return v > 0 ? "+" + text : text;
  }

  function metricFormat(metric) {
    if (metric === "mean_cost_usd") return "usd";
    if (metric === "mean_latency_s") return "sec";
    if (metric === "mean_latency_ms") return "num1";
    if (metric === "injected_context_tokens_mean" || metric === "mean_total_tokens" || metric === "mean_tool_calls") return "num1";
    return "ratio";
  }

  function metricFormatP41(metric) {
    if (metric === "missed_recheck_rate" || metric === "recheck_recall" || metric === "recheck_precision" || metric === "mischange_rate") return "pct";
    if (metric === "injected_context_tokens_mean" || metric === "tool_output_tokens_mean" || metric === "access_mean" || metric === "mean_latency_ms") return "num1";
    return "int";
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

  function legend(items) {
    return el("div", { className: "legend" }, items.map(function (item) {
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
      var tr = document.createElement("tr");
      if (opts.rowClass) {
        var cls = opts.rowClass(rIdx);
        if (cls) tr.className = cls;
      }
      if (opts.onRowClick) {
        tr.addEventListener("click", function (event) {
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
        tr.appendChild(cellEl);
      });
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    wrapper.appendChild(table);
    return wrapper;
  }

  function kpiCard(label, value, sub) {
    var children = [
      textEl("div", label, { className: "kpi-label" }),
      textEl("div", value, { className: "kpi-value num" })
    ];
    if (sub) children.push(textEl("div", sub, { className: "kpi-sub" }));
    return el("div", { className: "kpi-card" }, children);
  }

  function emptyState(view, command) {
    return el("div", { className: "empty-state" }, [
      textEl("h2", t("empty_title") + " — " + t("view") + " " + view),
      textEl("p", t("empty_body"), { className: "muted" }),
      textEl("p", t("empty_cli_label"), { className: "note-small" }),
      textEl("pre", command, { className: "mono" })
    ]);
  }

  function drawVerticalBars(host, opts) {
    clear(host);
    var W = 760;
    var H = 340;
    var margin = { l: 68, r: 22, t: 26, b: 78 };
    var plotW = W - margin.l - margin.r;
    var plotH = H - margin.t - margin.b;
    var items = opts.items || [];
    var maxVal = 0;
    items.forEach(function (it) {
      if (it.value !== null && it.value !== undefined && isFinite(it.value)) maxVal = Math.max(maxVal, Number(it.value));
      if (it.ciHigh !== null && it.ciHigh !== undefined && isFinite(it.ciHigh)) maxVal = Math.max(maxVal, Number(it.ciHigh));
    });
    var axisMax = opts.maxOverride || niceMax(maxVal);
    if (!(axisMax > 0)) axisMax = 1;
    var root = sEl("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": opts.ariaLabel, class: "chart-svg" });
    var ticks = 4;
    for (var ti = 0; ti <= ticks; ti++) {
      var tv = axisMax * ti / ticks;
      var gy = margin.t + plotH - (tv / axisMax) * plotH;
      root.appendChild(sEl("line", { x1: margin.l, y1: gy, x2: margin.l + plotW, y2: gy, class: ti === 0 ? "axis-line" : "gridline" }));
      sText(root, margin.l - 8, gy + 4, fmtAxisValue(opts.fmt, tv), { "text-anchor": "end", class: "tick-text" });
    }
    var band = plotW / Math.max(1, items.length);
    var barW = Math.min(24, band * 0.42);
    items.forEach(function (it, idx) {
      var cx = margin.l + band * (idx + 0.5);
      var group = sEl("g", {});
      var tip = sEl("title", {});
      tip.textContent = it.tooltip || "";
      group.appendChild(tip);
      var baseline = margin.t + plotH;
      if (it.value === null || it.value === undefined || !isFinite(it.value)) {
        sText(group, cx, baseline - 10, "NA", { "text-anchor": "middle", class: "value-label-muted" });
      } else {
        var v = Math.max(0, Number(it.value));
        var barH = Math.max(0, (v / axisMax) * plotH);
        var yTop = baseline - barH;
        var xLeft = cx - barW / 2;
        var r = Math.min(4, barH);
        var pathD;
        if (barH <= 0.6) {
          pathD = "M" + xLeft + " " + baseline + " h" + barW;
        } else {
          pathD = "M" + xLeft + " " + baseline +
            " L" + xLeft + " " + (yTop + r) +
            " Q" + xLeft + " " + yTop + " " + (xLeft + r) + " " + yTop +
            " L" + (xLeft + barW - r) + " " + yTop +
            " Q" + (xLeft + barW) + " " + yTop + " " + (xLeft + barW) + " " + (yTop + r) +
            " L" + (xLeft + barW) + " " + baseline + " Z";
        }
        group.appendChild(sEl("path", { d: pathD, class: "fill-s" + (it.series || 1) }));
        sText(group, cx, Math.max(margin.t + 10, yTop - 5), fmtMetricValue(opts.fmt, v), { "text-anchor": "middle", class: "value-label" });
        if (it.ciLow !== null && it.ciLow !== undefined && it.ciHigh !== null && it.ciHigh !== undefined &&
            isFinite(it.ciLow) && isFinite(it.ciHigh) && Number(it.ciHigh) > Number(it.ciLow)) {
          var yHi = baseline - (Math.max(0, Number(it.ciHigh)) / axisMax) * plotH;
          var yLo = baseline - (Math.max(0, Number(it.ciLow)) / axisMax) * plotH;
          var cap = Math.min(9, barW * 0.45);
          group.appendChild(sEl("line", { x1: cx, y1: yHi, x2: cx, y2: yLo, class: "whisker" }));
          group.appendChild(sEl("line", { x1: cx - cap, y1: yHi, x2: cx + cap, y2: yHi, class: "whisker" }));
          group.appendChild(sEl("line", { x1: cx - cap, y1: yLo, x2: cx + cap, y2: yLo, class: "whisker" }));
        }
      }
      var lines = it.labelLines || [it.label || ""];
      lines.forEach(function (line, li) {
        sText(group, cx, baseline + 18 + li * 14, line, { "text-anchor": "middle", class: "axis-label" });
      });
      root.appendChild(group);
    });
    host.appendChild(root);
  }

  function drawForestPlot(host, opts) {
    clear(host);
    var rows = opts.rows || [];
    var W = 760;
    var rowH = 46;
    var margin = { l: 178, r: 232, t: 34, b: 28 };
    var count = Math.max(1, rows.length);
    var H = margin.t + count * rowH + margin.b;
    var plotX0 = margin.l;
    var plotX1 = W - margin.r;
    var plotW = plotX1 - plotX0;
    var root = sEl("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": opts.ariaLabel, class: "chart-svg" });
    var vals = [0];
    rows.forEach(function (r) {
      if (r.diff !== null && r.diff !== undefined && isFinite(r.diff)) vals.push(Number(r.diff));
      if (r.lo !== null && r.lo !== undefined && isFinite(r.lo)) vals.push(Number(r.lo));
      if (r.hi !== null && r.hi !== undefined && isFinite(r.hi)) vals.push(Number(r.hi));
    });
    var minV = Math.min.apply(null, vals);
    var maxV = Math.max.apply(null, vals);
    var span = maxV - minV;
    if (!(span > 1e-12)) {
      minV = -0.1;
      maxV = 0.1;
      span = 0.2;
    }
    var pad = span * 0.12;
    var domMin = minV - pad;
    var domMax = maxV + pad;
    function xPos(v) {
      return plotX0 + ((Number(v) - domMin) / (domMax - domMin)) * plotW;
    }
    var plotTop = margin.t;
    var plotBottom = margin.t + count * rowH;
    var tickCount = 4;
    for (var ti = 0; ti <= tickCount; ti++) {
      var tv = domMin + ((domMax - domMin) * ti) / tickCount;
      var gx = xPos(tv);
      root.appendChild(sEl("line", { x1: gx, y1: plotTop - 10, x2: gx, y2: plotBottom, class: "gridline" }));
      sText(root, gx, plotBottom + 16, fmtAxisValue(opts.fmt, tv), { "text-anchor": "middle", class: "tick-text" });
    }
    var zeroX = xPos(0);
    root.appendChild(sEl("line", { x1: zeroX, y1: plotTop - 12, x2: zeroX, y2: plotBottom, class: "zero-line" }));
    sText(root, zeroX, plotTop - 16, "0", { "text-anchor": "middle", class: "tick-text" });
    rows.forEach(function (r, idx) {
      var cy = plotTop + idx * rowH + rowH / 2;
      var g = sEl("g", {});
      var tip = sEl("title", {});
      tip.textContent = r.tooltip || "";
      g.appendChild(tip);
      sText(g, 8, cy + 4, r.label, { class: "axis-label" });
      var valid = r.diff !== null && r.diff !== undefined && isFinite(r.diff);
      if (!valid) {
        sText(g, plotX0 + 10, cy + 4, "NA", { class: "value-label-muted" });
      } else {
        var lo = (r.lo === null || r.lo === undefined || !isFinite(r.lo)) ? Number(r.diff) : Number(r.lo);
        var hi = (r.hi === null || r.hi === undefined || !isFinite(r.hi)) ? Number(r.diff) : Number(r.hi);
        var xLo = xPos(Math.min(lo, hi));
        var xHi = xPos(Math.max(lo, hi));
        g.appendChild(sEl("line", { x1: xLo, y1: cy, x2: xHi, y2: cy, class: "forest-ci" }));
        g.appendChild(sEl("line", { x1: xLo, y1: cy - 5, x2: xLo, y2: cy + 5, class: "forest-ci" }));
        g.appendChild(sEl("line", { x1: xHi, y1: cy - 5, x2: xHi, y2: cy + 5, class: "forest-ci" }));
        g.appendChild(sEl("circle", { cx: xPos(Number(r.diff)), cy: cy, r: 5, class: "forest-dot" }));
      }
      var excludesZero = valid && (
        (r.lo !== null && r.lo !== undefined && isFinite(r.lo) && Number(r.lo) > 0) ||
        (r.hi !== null && r.hi !== undefined && isFinite(r.hi) && Number(r.hi) < 0)
      );
      var rightX = plotX1 + 12;
      var diffText = valid
        ? "Δ " + fmtSigned(opts.fmt, r.diff) + " [" + fmtMetricValue(opts.fmt, r.lo) + ", " + fmtMetricValue(opts.fmt, r.hi) + "]"
        : "NA";
      sText(g, rightX, cy - 2, diffText, { class: "value-label" });
      var verdictText = valid ? (excludesZero ? t("b_excludes_zero") : t("b_crosses_zero")) : "NA";
      var pillW = Math.min(215, Math.max(52, verdictText.length * 5.9 + 14));
      g.appendChild(sEl("rect", { x: rightX - 1, y: cy + 6, width: pillW, height: 17, rx: 8.5, class: excludesZero ? "pill-ok" : "pill-warn" }));
      sText(g, rightX + 5, cy + 18, verdictText, { class: excludesZero ? "pill-text-ok" : "pill-text-warn" });
      root.appendChild(g);
    });
    host.appendChild(root);
  }

  function drawPairedHorizontalBars(host, opts) {
    clear(host);
    var items = opts.items || [];
    var W = 460;
    var rowH = 44;
    var margin = { l: 132, r: 50, t: 38, b: 16 };
    var H = margin.t + Math.max(1, items.length) * rowH + margin.b;
    var plotW = W - margin.l - margin.r;
    var plotH = Math.max(1, items.length) * rowH;
    var maxVal = 0;
    items.forEach(function (it) {
      [it.base, it.step1].forEach(function (v) {
        if (v !== null && v !== undefined && isFinite(v)) maxVal = Math.max(maxVal, Number(v));
      });
    });
    var axisMax = Math.min(1, Math.max(0.1, Math.ceil(maxVal * 10) / 10));
    var root = sEl("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": opts.ariaLabel, class: "chart-svg" });
    for (var ti = 0; ti <= 4; ti++) {
      var tv = axisMax * ti / 4;
      var gx = margin.l + (tv / axisMax) * plotW;
      root.appendChild(sEl("line", { x1: gx, y1: margin.t - 8, x2: gx, y2: margin.t + plotH, class: ti === 0 ? "axis-line" : "gridline" }));
      sText(root, gx, margin.t - 14, fmtPct(tv, 0), { "text-anchor": "middle", class: "tick-text" });
    }
    function barPath(x0, y0, width, height, radius) {
      if (!(width > 0.5)) return "M" + x0 + " " + y0 + " h0";
      var r = Math.min(radius, width);
      return "M" + x0 + " " + y0 +
        " L" + (x0 + width - r) + " " + y0 +
        " Q" + (x0 + width) + " " + y0 + " " + (x0 + width) + " " + (y0 + r) +
        " L" + (x0 + width) + " " + (y0 + height - r) +
        " Q" + (x0 + width) + " " + (y0 + height) + " " + (x0 + width - r) + " " + (y0 + height) +
        " L" + x0 + " " + (y0 + height) + " Z";
    }
    items.forEach(function (it, idx) {
      var rowTop = margin.t + idx * rowH;
      var g = sEl("g", {});
      var tip = sEl("title", {});
      tip.textContent = it.label + " — " + t("d_base") + ": " + fmtPct(it.base, 2) + " · " + t("d_step1") + ": " + fmtPct(it.step1, 2);
      g.appendChild(tip);
      sText(g, 8, rowTop + 24, it.label, { class: "axis-label" });
      var baseVal = (it.base === null || it.base === undefined || !isFinite(it.base)) ? 0 : Math.max(0, Number(it.base));
      var stepVal = (it.step1 === null || it.step1 === undefined || !isFinite(it.step1)) ? 0 : Math.max(0, Number(it.step1));
      var baseW = (baseVal / axisMax) * plotW;
      var stepW = (stepVal / axisMax) * plotW;
      g.appendChild(sEl("path", { d: barPath(margin.l, rowTop + 8, baseW, 10, 4), class: "fill-s1" }));
      g.appendChild(sEl("path", { d: barPath(margin.l, rowTop + 22, stepW, 10, 4), class: "fill-s2" }));
      sText(g, Math.min(W - 4, margin.l + baseW + 5), rowTop + 17, fmtPct(it.base, 1), { class: "value-label" });
      sText(g, Math.min(W - 4, margin.l + stepW + 5), rowTop + 31, fmtPct(it.step1, 1), { class: "value-label" });
      root.appendChild(g);
    });
    host.appendChild(root);
  }

  function drawDeltaBars(host, opts) {
    clear(host);
    var groups = opts.groups || [];
    var W = 760;
    var H = 310;
    var margin = { l: 56, r: 22, t: 26, b: 58 };
    var plotW = W - margin.l - margin.r;
    var plotH = H - margin.t - margin.b;
    var maxVal = 0;
    groups.forEach(function (g) {
      maxVal = Math.max(maxVal, Number(g.improved || 0), Number(g.regressed || 0), Number(g.unchanged || 0));
    });
    var axisMax = niceMax(maxVal);
    var root = sEl("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": opts.ariaLabel, class: "chart-svg" });
    for (var ti = 0; ti <= 4; ti++) {
      var tv = axisMax * ti / 4;
      var gy = margin.t + plotH - (tv / axisMax) * plotH;
      root.appendChild(sEl("line", { x1: margin.l, y1: gy, x2: margin.l + plotW, y2: gy, class: ti === 0 ? "axis-line" : "gridline" }));
      sText(root, margin.l - 8, gy + 4, tickLabelCount(tv), { "text-anchor": "end", class: "tick-text" });
    }
    var band = plotW / Math.max(1, groups.length);
    var groupW = Math.min(170, band * 0.62);
    var barW = Math.min(24, (groupW - 4) / 3);
    var seriesDefs = [
      { key: "improved", cls: "fill-good", tone: "ok" },
      { key: "regressed", cls: "fill-danger", tone: "danger" },
      { key: "unchanged", cls: "fill-neutral", tone: "muted" }
    ];
    groups.forEach(function (g, idx) {
      var center = margin.l + band * (idx + 0.5);
      var totalW = barW * 3 + 4;
      var startX = center - totalW / 2;
      seriesDefs.forEach(function (sd, si) {
        var value = Number(g[sd.key] || 0);
        var barH = (value / axisMax) * plotH;
        var x0 = startX + si * (barW + 2);
        var yTop = margin.t + plotH - barH;
        var r = Math.min(4, barH);
        var pathD;
        if (barH <= 0.6) {
          pathD = "M" + x0 + " " + (margin.t + plotH) + " h" + barW;
        } else {
          pathD = "M" + x0 + " " + (margin.t + plotH) +
            " L" + x0 + " " + (yTop + r) +
            " Q" + x0 + " " + yTop + " " + (x0 + r) + " " + yTop +
            " L" + (x0 + barW - r) + " " + yTop +
            " Q" + (x0 + barW) + " " + yTop + " " + (x0 + barW) + " " + (yTop + r) +
            " L" + (x0 + barW) + " " + (margin.t + plotH) + " Z";
        }
        var cell = sEl("g", {});
        var tip = sEl("title", {});
        tip.textContent = g.label + " · " + t("d_" + sd.key) + ": " + value;
        cell.appendChild(tip);
        cell.appendChild(sEl("path", { d: pathD, class: sd.cls }));
        sText(cell, x0 + barW / 2, Math.max(margin.t + 10, yTop - 4), String(value), { "text-anchor": "middle", class: "value-label" });
        root.appendChild(cell);
      });
      sText(root, center, margin.t + plotH + 20, g.label, { "text-anchor": "middle", class: "axis-label" });
    });
    host.appendChild(root);
  }

  function tickLabelCount(v) {
    var rounded = Math.round(v);
    if (Math.abs(v - rounded) < 1e-6) return String(rounded);
    return v.toFixed(1);
  }

  // -----------------------------------------------------------------------
  // Header, tabs, theme, language
  // -----------------------------------------------------------------------

  var tabButtons = Array.prototype.slice.call(document.querySelectorAll('[role="tab"]'));
  var panelSections = Array.prototype.slice.call(document.querySelectorAll('[role="tabpanel"]'));

  function applyTheme() {
    var root = document.documentElement;
    if (THEME === "auto") {
      document.documentElement.style.colorScheme = "light dark";
      document.documentElement.removeAttribute("data-theme");
    } else {
      document.documentElement.style.colorScheme = THEME;
      document.documentElement.setAttribute("data-theme", THEME);
    }
    applyThemeLabel();
  }

  function applyThemeLabel() {
    var btn = document.getElementById("theme-toggle");
    if (!btn) return;
    btn.textContent = t("theme") + ": " + t("theme_" + THEME);
    btn.setAttribute("aria-label", t("theme_toggle_aria") + ": " + t("theme_" + THEME));
  }

  function applyStaticI18n() {
    Array.prototype.slice.call(document.querySelectorAll("[data-i18n]")).forEach(function (node) {
      var key = node.getAttribute("data-i18n");
      var value = t(key);
      if (value) node.textContent = value;
    });
    var enBtn = document.getElementById("lang-en");
    var zhBtn = document.getElementById("lang-zh");
    if (enBtn) enBtn.setAttribute("aria-pressed", LANG === "en" ? "true" : "false");
    if (zhBtn) zhBtn.setAttribute("aria-pressed", LANG === "zh" ? "true" : "false");
    var group = document.getElementById("lang-group");
    if (group) group.setAttribute("aria-label", t("lang_group"));
    document.documentElement.setAttribute("lang", LANG === "zh" ? "zh-CN" : "en");
    document.documentElement.setAttribute("data-lang", LANG);
    applyThemeLabel();
  }

  function ensureRendered(view) {
    if (rendered[view]) return;
    var container = document.getElementById("panel-" + view.toLowerCase() + "-inner");
    if (!container) return;
    rendered[view] = true;
    if (view === "A") renderViewA(container);
    else if (view === "B") renderViewB(container);
    else if (view === "C") renderViewC(container);
    else if (view === "D") renderViewD(container);
  }

  function activateView(view, focusTab) {
    if (VIEW_IDS.indexOf(view) < 0) view = "A";
    if (view !== "A" && viewAState.playing) stopViewAPlay();
    activeView = view;
    tabButtons.forEach(function (tab) {
      var on = tab.getAttribute("data-view") === view;
      tab.setAttribute("aria-selected", on ? "true" : "false");
      tab.tabIndex = on ? 0 : -1;
      if (on && focusTab) tab.focus();
    });
    panelSections.forEach(function (panel) {
      var id = panel.id.replace("panel-", "");
      if (id === view.toLowerCase()) panel.removeAttribute("hidden");
      else panel.setAttribute("hidden", "until-found");
    });
    ensureRendered(view);
  }

  // -----------------------------------------------------------------------
  // View A — single-episode replay
  // -----------------------------------------------------------------------

  function stepTitle(step) {
    if (LANG === "zh") return step.title_zh || step.title || step.id;
    return step.title || step.id;
  }

  function stopViewAPlay() {
    if (viewAState.timer !== null) {
      window.clearInterval(viewAState.timer);
      viewAState.timer = null;
    }
    viewAState.playing = false;
  }

  function startViewAPlay(player, va) {
    var steps = va.steps || [];
    if (steps.length <= 1) return;
    if (viewAState.step >= steps.length - 1) viewAState.step = 0;
    stopViewAPlay();
    viewAState.playing = true;
    renderViewAPlayer(player, va);
    viewAState.timer = window.setInterval(function () {
      if (!viewAState.playing) return;
      if (viewAState.step >= steps.length - 1) {
        stopViewAPlay();
        renderViewAPlayer(player, va);
        return;
      }
      viewAState.step += 1;
      renderViewAPlayer(player, va);
    }, 1500);
  }

  function formatIdList(list) {
    if (!Array.isArray(list) || !list.length) return "—";
    return "[" + list.join(", ") + "]";
  }

  function drawDependencySvg(host, step, ariaLabel) {
    clear(host);
    var W = 760;
    var H = 300;
    var state = step.state || {};
    var claims = state.claims || {};
    var inst1 = state.inst_1 || { version: "v1", revoked: false, status: "active" };
    var inst2 = state.inst_2 || { version: "v1", revoked: false, status: "active" };
    var root = sEl("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": ariaLabel, class: "chart-svg" });
    var instBoxes = {
      inst_1: { x: 120, y: 22, w: 220, h: 74 },
      inst_2: { x: 480, y: 22, w: 220, h: 74 }
    };
    var claimOrder = Object.keys(claims).sort();
    if (!claimOrder.length) claimOrder = ["A", "B", "C"];
    var claimBoxes = {};
    var startX = 30;
    var gap = 8;
    var totalW = W - 60;
    var boxW = (totalW - gap * (claimOrder.length - 1)) / claimOrder.length;
    claimOrder.forEach(function (cid, idx) {
      claimBoxes[cid] = { x: startX + idx * (boxW + gap), y: 176, w: boxW, h: 98 };
    });
    function nodeClass(inst) {
      if (inst.revoked) return "node-box node-box-revoked";
      if (inst.status === "updated" || inst.version === "v2") return "node-box node-box-updated";
      return "node-box";
    }
    function drawInstNode(name, data) {
      var box = instBoxes[name];
      var g = sEl("g", {});
      g.appendChild(sEl("rect", { x: box.x, y: box.y, width: box.w, height: box.h, rx: 12, class: nodeClass(data) }));
      sText(g, box.x + 14, box.y + 24, name, { class: "node-title" });
      var verText = (data.supersedes ? data.supersedes + " → " + data.version : data.version) + " reports";
      sText(g, box.x + 14, box.y + 43, "version " + verText, { class: "node-sub" });
      var statusLabel = data.revoked ? t("status_revoked") : ((data.status === "updated" || data.version === "v2") ? t("status_updated") : t("status_active"));
      var tone = data.revoked ? "danger" : "ok";
      g.appendChild(sEl("rect", { x: box.x + 14, y: box.y + 50, width: Math.min(box.w - 28, 10 + statusLabel.length * 6.4), height: 17, rx: 8.5, class: "pill-" + tone }));
      sText(g, box.x + 21, box.y + 62, statusLabel, { class: "pill-text-" + tone });
      root.appendChild(g);
    }
    claimOrder.forEach(function (cid) {
      var claim = claims[cid] || {};
      var instName = cid === "C" ? "inst_2" : "inst_1";
      var instBox = instBoxes[instName];
      var box = claimBoxes[cid];
      var instData = instName === "inst_1" ? inst1 : inst2;
      var x1 = instBox.x + instBox.w / 2 + (instName === "inst_1" ? (cid === "A" ? -24 : 24) : 0);
      var y1 = instBox.y + instBox.h;
      var x2 = box.x + box.w / 2;
      var y2 = box.y;
      var claimVer = claim.version || "v1";
      var matches = (claimVer === instData.version) && !instData.revoked;
      var edgeClass = matches ? "edge edge-active" : (instData.revoked ? "edge edge-danger" : "edge edge-warn");
      var d = "M" + x1 + " " + y1 + " C" + x1 + " " + (y1 + 42) + ", " + x2 + " " + (y2 - 42) + ", " + x2 + " " + y2;
      root.appendChild(sEl("path", { d: d, class: edgeClass }));
    });
    drawInstNode("inst_1", inst1);
    drawInstNode("inst_2", inst2);
    claimOrder.forEach(function (cid) {
      var claim = claims[cid] || {};
      var box = claimBoxes[cid];
      var g = sEl("g", {});
      g.appendChild(sEl("rect", { x: box.x, y: box.y, width: box.w, height: box.h, rx: 12, class: "node-box" }));
      sText(g, box.x + 12, box.y + 22, t("claim") + " " + cid, { class: "node-title" });
      var verdict = String(claim.verdict || "—");
      var tone = verdict === "accept" ? "ok" : (verdict === "defer" ? "warn" : "danger");
      var pillW = Math.min(box.w - 24, Math.max(46, 14 + verdict.length * 6.4));
      g.appendChild(sEl("rect", { x: box.x + box.w - pillW - 10, y: box.y + 8, width: pillW, height: 18, rx: 9, class: "pill-" + tone }));
      sText(g, box.x + box.w - pillW - 3, box.y + 21, verdict, { class: "pill-text-" + tone });
      var interval = (claim.low !== null && claim.low !== undefined && claim.high !== null && claim.high !== undefined)
        ? "[" + claim.low + ", " + claim.high + "] MPa" : "—";
      sText(g, box.x + 12, box.y + 45, interval, { class: "node-sub" });
      sText(g, box.x + 12, box.y + 63, t("evidence_version") + " " + (claim.version || "—"), { class: "node-sub" });
      var changeText = claim.changed ? t("changed") : t("unchanged");
      g.appendChild(sEl("rect", { x: box.x + 12, y: box.y + 72, width: Math.min(box.w - 24, Math.max(42, 12 + changeText.length * 6.4)), height: 17, rx: 8.5, class: claim.changed ? "pill-warn" : "pill-muted" }));
      sText(g, box.x + 19, box.y + 84, changeText, { class: claim.changed ? "pill-text-warn" : "pill-text-muted" });
      root.appendChild(g);
    });
    sText(root, 16, 292, t("legend_links"), { class: "axis-label" });
    host.appendChild(root);
  }

  function drawControlSvg(host, step) {
    clear(host);
    var state = step.state || {};
    var W = 760;
    var rows = [];
    rows.push([t("harness_actor"), String(state.harness || "—") + " · " + String(state.actor || "—") + " · " + t("branch") + " " + String(state.branch || "main"), false]);
    rows.push([t("pending_recheck"), formatIdList(state.pending_recheck_ids), true]);
    rows.push([t("sealed_decisions"), formatIdList(state.sealed_decision_ids), true]);
    rows.push([t("active_evidence"), formatIdList(state.active_evidence_ids), true]);
    rows.push([t("inject_review"), t("inject_messages") + ": " + (state.inject_messages_count || 0) + " · " + t("review_readonly") + ": " + (state.review_readonly ? t("yes") : t("no")), false]);
    if (state.handoff) {
      var h = state.handoff;
      rows.push([t("handoff"),
        String(h.from_actor || "—") + " → " + String(h.to_actor || "—") + " · " + t("epoch") + " " + (h.epoch !== undefined && h.epoch !== null ? h.epoch : "—") +
        " · " + t("budget") + " " + (h.remaining_budget !== undefined && h.remaining_budget !== null ? h.remaining_budget : "—") +
        " · " + t("snapshot_files") + " " + (h.workspace_snapshot_file_count !== undefined ? h.workspace_snapshot_file_count : "—"), false]);
    }
    if (state.fork) {
      var f = state.fork;
      rows.push([t("fork"),
        String(f.new_branch_id || "—") + " · " + t("epoch") + " " + (f.new_branch_epoch !== undefined && f.new_branch_epoch !== null ? f.new_branch_epoch : "—") +
        " · " + t("cursor") + " " + (f.new_branch_event_cursor !== undefined && f.new_branch_event_cursor !== null ? f.new_branch_event_cursor : "—") +
        " · " + t("inherited_retry") + " " + (f.inherited_retry_count !== undefined && f.inherited_retry_count !== null ? f.inherited_retry_count : "—"), false]);
    }
    if (state.last_error) {
      rows.push([t("last_error"), String(state.last_error) + (state.last_error_phase ? " (" + state.last_error_phase + ")" : ""), true]);
    }
    var stale = state.stale_rejections || [];
    var staleLines = [];
    stale.forEach(function (item, idx) {
      if (item && typeof item === "object") {
        staleLines.push("#" + (idx + 1) + " " + (item.error_code || "RECHECK_E_EPOCH_STALE") + " · " + (item.stage || "—"));
      } else {
        staleLines.push("#" + (idx + 1) + " " + String(item));
      }
    });
    var H = 118 + rows.length * 24 + (state.last_error ? 6 : 0) + 4 + 18 + Math.max(1, staleLines.length) * 16 + 14;
    var root = sEl("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": t("diagram_control_title"), class: "chart-svg" });
    sText(root, 16, 28, t("epoch"), { class: "axis-label" });
    sText(root, 70, 33, String(state.epoch !== undefined && state.epoch !== null ? state.epoch : "—"), { class: "node-title", "font-size": 24 });
    var pausedLabel = state.paused ? t("paused_yes") : t("paused_no");
    var pausedTone = state.paused ? "warn" : "ok";
    root.appendChild(sEl("rect", { x: 130, y: 12, width: Math.min(220, Math.max(60, 14 + pausedLabel.length * 6.6)), height: 20, rx: 10, class: "pill-" + pausedTone }));
    sText(root, 137, 26, pausedLabel, { class: "pill-text-" + pausedTone });
    var cb = state.control_budget || { initial: 0, remaining: 0 };
    var initial = Number(cb.initial || 0);
    var remaining = Number(cb.remaining !== undefined && cb.remaining !== null ? cb.remaining : 0);
    var ratio = initial > 0 ? Math.max(0, Math.min(1, remaining / initial)) : 0;
    sText(root, 16, 62, t("control_budget"), { class: "axis-label" });
    var barX = 130;
    var barY = 51;
    var barW = 330;
    var barH = 14;
    root.appendChild(sEl("rect", { x: barX, y: barY, width: barW, height: barH, rx: 7, class: "node-box" }));
    root.appendChild(sEl("rect", { x: barX, y: barY, width: Math.max(0, barW * ratio), height: barH, rx: 7, class: "fill-accent" }));
    sText(root, barX + barW + 10, 62, remaining + " / " + initial + " " + t("remaining"), { class: "value-label" });
    var tb = state.tool_budget || { initial: 0, spent: 0 };
    sText(root, 16, 86, t("tool_budget"), { class: "axis-label" });
    sText(root, 130, 86, (tb.spent !== undefined && tb.spent !== null ? tb.spent : 0) + " / " + (tb.initial !== undefined && tb.initial !== null ? tb.initial : 0) + " " + t("spent"), { class: "value-label" });
    var y = 118;
    rows.forEach(function (row) {
      sText(root, 16, y, row[0], { class: "axis-label" });
      var text = String(row[1]);
      if (text.length > 92) text = text.slice(0, 91) + "…";
      sText(root, 130, y, text, { class: (row[2] ? "node-sub mono" : "value-label mono") });
      y += 24;
    });
    if (state.last_error) y += 6;
    y += 4;
    sText(root, 16, y, t("stale_log"), { class: "axis-label" });
    y += 18;
    if (!staleLines.length) {
      sText(root, 24, y, t("none_yet"), { class: "node-sub" });
    } else {
      staleLines.forEach(function (line) {
        sText(root, 24, y, line, { class: "pill-text-danger mono" });
        y += 16;
      });
    }
    host.appendChild(root);
  }

  function renderViewAPlayer(player, va) {
    clear(player);
    var steps = va.steps || [];
    if (!steps.length) {
      player.appendChild(textEl("p", t("no_steps"), { className: "muted" }));
      return;
    }
    if (viewAState.step >= steps.length) viewAState.step = 0;
    var step = steps[viewAState.step];
    var controls = el("div", { className: "controls-row" });
    var prevBtn = el("button", { type: "button", className: "btn", text: t("prev"), disabled: viewAState.step === 0 });
    prevBtn.addEventListener("click", function () {
      viewAState.step = Math.max(0, viewAState.step - 1);
      renderViewAPlayer(player, va);
    });
    var playBtn = el("button", { type: "button", className: "btn btn-primary", text: viewAState.playing ? t("pause") : t("play") });
    playBtn.addEventListener("click", function () {
      if (viewAState.playing) {
        stopViewAPlay();
        renderViewAPlayer(player, va);
      } else {
        startViewAPlay(player, va);
      }
    });
    var nextBtn = el("button", { type: "button", className: "btn", text: t("next"), disabled: viewAState.step === steps.length - 1 });
    nextBtn.addEventListener("click", function () {
      viewAState.step = Math.min(steps.length - 1, viewAState.step + 1);
      renderViewAPlayer(player, va);
    });
    var resetBtn = el("button", { type: "button", className: "btn", text: t("reset") });
    resetBtn.addEventListener("click", function () {
      stopViewAPlay();
      viewAState.step = 0;
      renderViewAPlayer(player, va);
    });
    controls.appendChild(prevBtn);
    controls.appendChild(playBtn);
    controls.appendChild(nextBtn);
    controls.appendChild(resetBtn);
    controls.appendChild(textEl("span", t("step_label") + " " + (viewAState.step + 1) + " / " + steps.length, { className: "note-small num" }));
    player.appendChild(controls);
    var track = el("div", { className: "progress-track", role: "group", "aria-label": t("progress_label") });
    steps.forEach(function (s, idx) {
      var title = stepTitle(s);
      var pill = el("button", {
        type: "button",
        className: "step-pill",
        text: String(idx + 1),
        title: title,
        "aria-label": t("step_label") + " " + (idx + 1) + ": " + title,
        "aria-current": idx === viewAState.step ? "step" : null
      });
      pill.addEventListener("click", function () {
        stopViewAPlay();
        viewAState.step = idx;
        renderViewAPlayer(player, va);
      });
      track.appendChild(pill);
    });
    player.appendChild(track);
    var phaseLabel = t("phase_" + (step.phase || "info"));
    var tone = step.status === "rejected" ? "danger"
      : (step.status === "warning" ? "warn" : ((step.status === "ok" || step.status === "applied") ? "ok" : "accent"));
    var stepCard = el("div", { className: "step-card" }, [
      el("div", { className: "step-head" }, [
        textEl("span", "#" + (viewAState.step + 1), { className: "badge badge-muted num" }),
        el("span", { className: "badge badge-" + tone, text: phaseLabel }),
        textEl("h2", stepTitle(step), { className: "step-title" })
      ]),
      textEl("p", LANG === "zh" ? (step.desc_zh || step.desc || "") : (step.desc || ""), { className: "step-desc" })
    ]);
    player.appendChild(stepCard);
    var diagrams = el("div", { className: "diagrams-grid" });
    var d1 = el("div", { className: "diagram-card" }, [textEl("h3", t("diagram_materials_title"))]);
    var d1host = el("div", { className: "chart-box" });
    d1.appendChild(d1host);
    drawDependencySvg(d1host, step, t("diagram_materials_title"));
    var d2 = el("div", { className: "diagram-card" }, [textEl("h3", t("diagram_control_title"))]);
    var d2host = el("div", { className: "chart-box" });
    d2.appendChild(d2host);
    drawControlSvg(d2host, step);
    diagrams.appendChild(d1);
    diagrams.appendChild(d2);
    player.appendChild(diagrams);
    var details = document.createElement("details");
    details.className = "json-inspector";
    var summary = document.createElement("summary");
    summary.textContent = t("inspector_title") + " — " + step.id;
    details.appendChild(summary);
    var pre = document.createElement("pre");
    pre.className = "json-block";
    pre.textContent = JSON.stringify(step.detail === undefined ? null : step.detail, null, 2);
    details.appendChild(pre);
    player.appendChild(details);
  }

  function renderViewA(container) {
    clear(container);
    var va = DATA.views ? DATA.views.A : null;
    if (!va) {
      container.appendChild(emptyState("A", "recheck viz --out report.html --evidence-dir evidence --demo-json evidence/P7.1/02/sanitized_example.json"));
      return;
    }
    var root = el("div", { className: "stack" });
    var kpis = va.kpis || {};
    var grid = el("div", { className: "kpi-grid" });
    (kpis.claims || []).forEach(function (c) {
      var value = c.stage1_verdict + " -> " + c.stage2_verdict + " [" + c.low + ", " + c.high + "] (" + c.version + ")";
      grid.appendChild(kpiCard(t("kpi_claim") + " " + c.claim_id, value, t("kpi_claim_sub")));
    });
    grid.appendChild(kpiCard(t("kpi_reward"), kpis.reward_exact || "—", t("kpi_reward_sub")));
    grid.appendChild(kpiCard(t("kpi_budget"), String(kpis.budget_spent) + " / " + String(kpis.tool_budget), t("kpi_budget_sub")));
    grid.appendChild(kpiCard(t("kpi_stale"), String(kpis.stale_blocked) + "/" + String(kpis.stale_total) + " (" + String(kpis.stale_success) + " " + t("succeeded") + ")", t("kpi_stale_sub")));
    root.appendChild(grid);
    var player = el("div", {});
    root.appendChild(card([player]));
    container.appendChild(root);
    renderViewAPlayer(player, va);
  }

  // -----------------------------------------------------------------------
  // View B — P5.2 five-arm attribution
  // -----------------------------------------------------------------------

  function splitArmLabel(arm) {
    if (arm.indexOf("__") >= 0) return arm.split("__");
    return [arm];
  }

  function comparisonLabel(p) {
    var a = String(p.a || "");
    var b = String(p.b || "");
    var ap = a.split("__");
    var bp = b.split("__");
    if (ap.length === 2 && bp.length === 2) {
      if (ap[0] === bp[0]) return ap[1] + " − " + bp[1];
      if (ap[1] === bp[1]) return ap[0] + " − " + bp[0];
    }
    return a + " − " + b;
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

  function decodeP52Episode(e) {
    return {
      arm: e.a,
      scenario_id: e.s,
      domain: e.d,
      seed: e.sd,
      challenge: e.ch,
      stage1_score_exact: e.s1,
      stage2_score_exact: e.s2,
      reward: e.r,
      perfect: e.p,
      tool_calls: e.tc,
      budget_spent: e.bs,
      total_tokens: e.tk,
      cost_usd: e.c,
      latency_s: e.l,
      failure_categories: e.f || [],
      stage1_claims: decodeClaims(e.c1),
      stage2_claims: decodeClaims(e.c2)
    };
  }

  function claimsBadges(claims) {
    var wrap = el("div", { className: "claim-badges" });
    if (!Array.isArray(claims) || !claims.length) {
      wrap.appendChild(badge(t("none_yet"), "muted"));
      return wrap;
    }
    claims.forEach(function (c) {
      var cid = c[0];
      var sub = c[1];
      var gold = c[2];
      var verdictOk = !!c[3];
      var evOk = !!c[4];
      var evObtained = !!c[5];
      var text = cid + ": " + (sub === null || sub === undefined ? "—" : sub) + (verdictOk ? " ✓" : " ✗") + " (" + t("gold") + " " + gold + ")";
      if (!evObtained || !evOk) text += " · " + t("evidence_issue");
      wrap.appendChild(badge(text, verdictOk ? "ok" : "danger"));
    });
    return wrap;
  }

  function episodeScalarRows(ep) {
    return [
      [t("stage1_score_exact"), ep.stage1_score_exact],
      [t("stage2_score_exact"), ep.stage2_score_exact],
      [t("final_reward"), fmtRatio(ep.reward, 4)],
      [t("perfect"), ep.perfect ? t("yes") : t("no")],
      [t("tool_calls"), ep.tool_calls],
      [t("budget_spent"), ep.budget_spent],
      [t("total_tokens"), Number(ep.total_tokens || 0).toLocaleString("en-US")],
      [t("cost_usd"), fmtUsd(ep.cost_usd, 4)],
      [t("latency_s"), Number(ep.latency_s || 0).toFixed(3)],
      [t("failure_categories"), (ep.failure_categories || []).length ? ep.failure_categories.join(", ") : t("none_yet")]
    ];
  }

  function renderViewB(container) {
    clear(container);
    var vb = DATA.views ? DATA.views.B : null;
    if (!vb) {
      container.appendChild(emptyState("B", "recheck viz --out report.html --evidence-dir evidence --p52-dir evidence/P5.2/02"));
      return;
    }
    var eps = (vb.episodes || []).map(decodeP52Episode);
    var arms = vb.arms || [];
    var scenarios = vb.scenarios || [];
    var root = el("div", { className: "stack" });
    var scope = vb.scope || {};
    var scopeLine = [
      t("b_scope_model") + ": " + (scope.model_id || "—"),
      t("b_scope_temp") + ": " + (scope.temperature !== null && scope.temperature !== undefined ? scope.temperature : "—"),
      t("b_scope_design") + ": " + (scope.scenario_count || 0) + " × " + (scope.seed_count || 0) + " = " + (scope.primary_episode_count || 0) + " + " + (scope.auxiliary_episode_count || 0) + " " + t("b_aux_short"),
      t("b_scope_cost") + ": " + fmtUsd(scope.total_cost_usd, 2) + (scope.hard_stop_usd !== null && scope.hard_stop_usd !== undefined ? " / " + fmtUsd(scope.hard_stop_usd, 2) + " " + t("b_hard_cap") : ""),
      t("b_scope_blind") + ": " + (scope.blind_group_overlap !== null && scope.blind_group_overlap !== undefined ? scope.blind_group_overlap : "—")
    ].join(" · ");
    root.appendChild(el("div", { className: "banner banner-info" }, [
      textEl("div", t("b_scope_title"), { className: "banner-title" }),
      textEl("p", scopeLine, { className: "num" })
    ]));

    // Bar chart section
    var barCard = el("div", { className: "stack" });
    barCard.appendChild(textEl("h2", t("b_bar_title"), { className: "section-title" }));
    barCard.appendChild(legend(arms.map(function (arm, idx) {
      return { label: arm.id, swatch: "swatch-s" + ((idx % 5) + 1) };
    })));
    var barControls = el("div", { className: "filter-row" });
    var barLabel = el("label", {}, [textEl("span", t("b_metric_label"))]);
    var barSelect = el("select", { id: "b-bar-metric", "aria-label": t("b_metric_label") });
    (vb.bar_metrics || []).forEach(function (m) {
      var opt = el("option", { value: m, text: metricLabel(m) });
      if (m === viewBState.barMetric) opt.selected = true;
      barSelect.appendChild(opt);
    });
    barLabel.appendChild(barSelect);
    barControls.appendChild(barLabel);
    barCard.appendChild(barControls);
    var barHost = el("div", { className: "chart-box" });
    var barTableHost = el("div", {});
    barCard.appendChild(barHost);
    barCard.appendChild(barTableHost);
    function renderBarChart() {
      var metric = viewBState.barMetric;
      if ((vb.bar_metrics || []).indexOf(metric) < 0) metric = "episode_reward";
      var fmt = metricFormat(metric);
      var items = arms.map(function (arm, idx) {
        var mm = (arm.metrics || {})[metric] || {};
        var isNa = !!mm.is_na;
        var value = isNa ? null : mm.value;
        var lo = isNa ? null : mm.ci_low;
        var hi = isNa ? null : mm.ci_high;
        return {
          labelLines: splitArmLabel(arm.id),
          value: value,
          ciLow: lo,
          ciHigh: hi,
          series: (idx % 5) + 1,
          tooltip: arm.id + " · " + metricLabel(metric) + ": " + fmtMetricValue(fmt, value) + " (95% CI " + fmtMetricValue(fmt, lo) + " – " + fmtMetricValue(fmt, hi) + ")"
        };
      });
      drawVerticalBars(barHost, { items: items, fmt: fmt, ariaLabel: t("b_bar_title") + " — " + metricLabel(metric) });
      clear(barTableHost);
      var rows = arms.map(function (arm) {
        var mm = (arm.metrics || {})[metric] || {};
        var isNa = !!mm.is_na;
        return [
          arm.id,
          fmtMetricValue(fmt, isNa ? null : mm.value),
          fmtMetricValue(fmt, isNa ? null : mm.ci_low) + " – " + fmtMetricValue(fmt, isNa ? null : mm.ci_high)
        ];
      });
      barTableHost.appendChild(buildTable({
        id: "b-bar-caption",
        caption: t("b_bar_table_caption") + " — " + metricLabel(metric),
        columns: [
          { label: t("b_table_arm") },
          { label: t("b_table_value"), align: "right" },
          { label: t("b_table_ci"), align: "right" }
        ],
        rows: rows,
        rowHeaderIndex: 0
      }));
    }
    barSelect.addEventListener("change", function () {
      viewBState.barMetric = barSelect.value;
      renderBarChart();
    });
    root.appendChild(card([barCard]));

    // Forest plot section
    var forestCard = el("div", { className: "stack" });
    forestCard.appendChild(textEl("h2", t("b_forest_title"), { className: "section-title" }));
    var forestControls = el("div", { className: "filter-row" });
    var forestLabel = el("label", {}, [textEl("span", t("b_forest_metric"))]);
    var forestSelect = el("select", { id: "b-forest-metric", "aria-label": t("b_forest_metric") });
    (vb.forest_metrics || []).forEach(function (m) {
      var opt = el("option", { value: m, text: metricLabel(m) });
      if (m === viewBState.forestMetric) opt.selected = true;
      forestSelect.appendChild(opt);
    });
    forestLabel.appendChild(forestSelect);
    forestControls.appendChild(forestLabel);
    forestCard.appendChild(forestControls);
    var forestHost = el("div", { className: "chart-box" });
    var forestTableHost = el("div", {});
    forestCard.appendChild(forestHost);
    forestCard.appendChild(forestTableHost);
    function renderForest() {
      var metric = viewBState.forestMetric;
      if ((vb.forest_metrics || []).indexOf(metric) < 0) metric = "episode_reward";
      var fmt = metricFormat(metric);
      var order = vb.comparison_order || [];
      var pairs = (vb.paired || []).filter(function (p) { return p.metric === metric; });
      pairs.sort(function (x, y) {
        var ix = order.indexOf(x.id);
        var iy = order.indexOf(y.id);
        if (ix < 0) ix = 999;
        if (iy < 0) iy = 999;
        if (ix !== iy) return ix - iy;
        return String(x.id).localeCompare(String(y.id));
      });
      var rows = pairs.map(function (p) {
        var valid = !p.na && p.diff !== null && p.diff !== undefined && isFinite(p.diff);
        return {
          label: comparisonLabel(p),
          diff: valid ? p.diff : null,
          lo: valid ? p.lo : null,
          hi: valid ? p.hi : null,
          tooltip: p.a + " − " + p.b + " · " + metricLabel(metric) + ": " + fmtMetricValue(fmt, p.diff) + " [" + fmtMetricValue(fmt, p.lo) + ", " + fmtMetricValue(fmt, p.hi) + "]"
        };
      });
      drawForestPlot(forestHost, { rows: rows, fmt: fmt, ariaLabel: t("b_forest_title") + " — " + metricLabel(metric) });
      clear(forestTableHost);
      var tableRows = pairs.map(function (p) {
        var valid = !p.na && p.diff !== null && p.diff !== undefined && isFinite(p.diff);
        var excludes = valid && ((p.lo !== null && p.lo > 0) || (p.hi !== null && p.hi < 0));
        var verdictNode = valid
          ? badge(excludes ? t("b_excludes_zero") : t("b_crosses_zero"), excludes ? "ok" : "warn")
          : badge("NA", "muted");
        return [
          comparisonLabel(p) + " (" + p.id + ")",
          String(p.a || "—"),
          String(p.b || "—"),
          fmtSigned(fmt, valid ? p.diff : null),
          "[" + fmtMetricValue(fmt, valid ? p.lo : null) + ", " + fmtMetricValue(fmt, valid ? p.hi : null) + "]",
          verdictNode
        ];
      });
      forestTableHost.appendChild(buildTable({
        id: "b-forest-caption",
        caption: t("b_forest_table_caption") + " — " + metricLabel(metric),
        columns: [
          { label: t("b_comparison") },
          { label: t("b_arm_a") },
          { label: t("b_arm_b") },
          { label: t("b_diff"), align: "right" },
          { label: t("b_ci"), align: "right" },
          { label: t("b_verdict") }
        ],
        rows: tableRows,
        rowHeaderIndex: 0
      }));
    }
    forestSelect.addEventListener("change", function () {
      viewBState.forestMetric = forestSelect.value;
      renderForest();
    });
    root.appendChild(card([forestCard]));

    // Heatmap section
    var heatCard = el("div", { className: "stack" });
    heatCard.appendChild(textEl("h2", t("b_heatmap_title"), { className: "section-title" }));
    heatCard.appendChild(textEl("p", t("b_heatmap_note"), { className: "note-small" }));
    var episodeMap = {};
    eps.forEach(function (ep) {
      var key = ep.arm + "\u0000" + ep.scenario_id;
      if (!episodeMap[key]) episodeMap[key] = [];
      episodeMap[key].push(ep);
    });
    Object.keys(episodeMap).forEach(function (key) {
      episodeMap[key].sort(function (a, b) { return Number(a.seed) - Number(b.seed); });
    });
    var heatWrapper = el("div", {
      className: "table-wrapper",
      tabindex: "0",
      role: "region",
      "aria-labelledby": "b-heat-caption"
    });
    var heatTable = document.createElement("table");
    heatTable.className = "heatmap-table";
    var heatCaption = document.createElement("caption");
    heatCaption.id = "b-heat-caption";
    heatCaption.textContent = t("b_heatmap_caption");
    heatTable.appendChild(heatCaption);
    var heatThead = document.createElement("thead");
    var heatHeadRow = document.createElement("tr");
    var cornerTh = document.createElement("th");
    cornerTh.setAttribute("scope", "col");
    cornerTh.textContent = "Scenario";
    heatHeadRow.appendChild(cornerTh);
    arms.forEach(function (arm) {
      var th = document.createElement("th");
      th.setAttribute("scope", "col");
      th.appendChild(textEl("div", arm.id));
      heatHeadRow.appendChild(th);
    });
    heatThead.appendChild(heatHeadRow);
    heatTable.appendChild(heatThead);
    var heatTbody = document.createElement("tbody");
    var cellButtons = {};
    function selectCell(armId, scenarioId) {
      viewBState.cell = { arm: armId, scenario: scenarioId };
      Object.keys(cellButtons).forEach(function (k) {
        if (k === armId + "\u0000" + scenarioId) cellButtons[k].classList.add("selected");
        else cellButtons[k].classList.remove("selected");
      });
      renderDrilldown();
    }
    scenarios.forEach(function (scn) {
      var tr = document.createElement("tr");
      var rowTh = document.createElement("th");
      rowTh.setAttribute("scope", "row");
      rowTh.appendChild(textEl("div", scn.id, { className: "mono" }));
      rowTh.appendChild(el("div", {}, [badge(scn.domain || "—", scn.domain === "materials" ? "accent" : "muted")]));
      tr.appendChild(rowTh);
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
        tr.appendChild(td);
      });
      heatTbody.appendChild(tr);
    });
    heatTable.appendChild(heatTbody);
    heatWrapper.appendChild(heatTable);
    heatCard.appendChild(heatWrapper);
    var drillHost = el("div", { className: "detail-panel" });
    heatCard.appendChild(drillHost);
    function renderDrilldown() {
      clear(drillHost);
      var cell = viewBState.cell;
      if (!cell) {
        drillHost.appendChild(textEl("p", t("b_drill_hint"), { className: "muted" }));
        return;
      }
      var matches = episodeMap[cell.arm + "\u0000" + cell.scenario] || [];
      drillHost.appendChild(textEl("h3", t("b_drill_title") + " — " + cell.arm + " × " + cell.scenario, { className: "subsection-title" }));
      if (!matches.length) {
        drillHost.appendChild(textEl("p", t("b_drill_hint"), { className: "muted" }));
        return;
      }
      matches.forEach(function (ep) {
        var seedCard = el("div", { className: "seed-card" });
        seedCard.appendChild(el("div", { className: "seed-head" }, [
          textEl("h4", "Seed " + ep.seed, { className: "seed-title" }),
          badge(t("final_reward") + " " + fmtRatio(ep.reward, 4), ep.perfect ? "ok" : "muted"),
          badge(t("perfect") + ": " + (ep.perfect ? t("yes") : t("no")), ep.perfect ? "ok" : "muted"),
          badge(ep.domain, ep.domain === "materials" ? "accent" : "muted")
        ]));
        seedCard.appendChild(buildTable({
          id: "b-seed-" + ep.arm + "-" + ep.scenario_id + "-" + ep.seed,
          caption: ep.arm + " × " + ep.scenario_id + " · seed " + ep.seed,
          columns: [{ label: t("d_table_metric") }, { label: t("b_table_value") }],
          rows: episodeScalarRows(ep),
          rowHeaderIndex: 0
        }));
        var claimsGrid = el("div", { className: "claims-grid" });
        var c1 = el("div", { className: "claim-block" }, [
          textEl("div", t("stage1_claims"), { className: "claim-block-title" }),
          claimsBadges(ep.stage1_claims)
        ]);
        var c2 = el("div", { className: "claim-block" }, [
          textEl("div", t("stage2_claims"), { className: "claim-block-title" }),
          claimsBadges(ep.stage2_claims)
        ]);
        claimsGrid.appendChild(c1);
        claimsGrid.appendChild(c2);
        seedCard.appendChild(claimsGrid);
        drillHost.appendChild(seedCard);
      });
    }
    root.appendChild(card([heatCard]));

    if (arms.length && scenarios.length) {
      var defaultArm = viewBState.cell && episodeMap[viewBState.cell.arm + "\u0000" + viewBState.cell.scenario]
        ? viewBState.cell.arm : arms[0].id;
      var defaultScn = viewBState.cell && episodeMap[viewBState.cell.arm + "\u0000" + viewBState.cell.scenario]
        ? viewBState.cell.scenario : scenarios[0].id;
      selectCell(defaultArm, defaultScn);
    } else {
      renderDrilldown();
    }

    // Auxiliary table
    var aux = vb.auxiliary || [];
    if (aux.length) {
      var auxCard = el("div", { className: "stack" });
      auxCard.appendChild(textEl("h2", t("b_aux_title"), { className: "section-title" }));
      auxCard.appendChild(buildTable({
        id: "b-aux-caption",
        caption: t("b_aux_caption"),
        columns: [
          { label: t("b_aux_type") },
          { label: t("b_aux_episode") },
          { label: t("b_aux_domain") },
          { label: t("b_aux_harness") },
          { label: t("stage1_score_exact") },
          { label: t("stage2_score_exact") },
          { label: t("b_aux_reward"), align: "right" },
          { label: t("perfect") },
          { label: t("tool_calls"), align: "right" },
          { label: t("cost_usd"), align: "right" },
          { label: t("latency_s"), align: "right" },
          { label: t("b_aux_summary") }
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
            a.p ? t("yes") : t("no"),
            a.tc,
            fmtUsd(a.c, 4),
            Number(a.l || 0).toFixed(2),
            a.summary || ""
          ];
        }),
        rowHeaderIndex: 0
      }));
      root.appendChild(card([auxCard]));
    }

    container.appendChild(root);
    renderBarChart();
    renderForest();
  }

  // -----------------------------------------------------------------------
  // View C — P4.1 memory ablation
  // -----------------------------------------------------------------------

  function renderViewC(container) {
    clear(container);
    var vc = DATA.views ? DATA.views.C : null;
    if (!vc) {
      container.appendChild(emptyState("C", "recheck viz --out report.html --evidence-dir evidence --p41-dir evidence/P4.1/02"));
      return;
    }
    var root = el("div", { className: "stack" });
    var scope = vc.scope || {};
    var seedText = "seed 42";
    if (scope.ablation_seed !== null && scope.ablation_seed !== undefined && Number(scope.ablation_seed) !== 42) {
      seedText = "seed 42 · " + t("c_ablation_seed") + " " + scope.ablation_seed;
    }
    var scopeLine = t("c_scripted") + " · " + (scope.scenario_count || 0) + " " + t("c_scenarios") + " · " + seedText + " · " + (scope.dagmem_version || "dagmem 0.1.0") + " vs flat-log vs no-memory (" + t("c_not_llm") + ")";
    root.appendChild(el("div", { className: "banner banner-info" }, [
      textEl("div", t("c_scope_title"), { className: "banner-title" }),
      textEl("p", scopeLine, { className: "num" }),
      textEl("p", t("c_scope_note"), { className: "note-small" })
    ]));
    var arms = vc.arms || [];
    var chartCard = el("div", { className: "stack" });
    chartCard.appendChild(textEl("h2", t("c_chart_title"), { className: "section-title" }));
    chartCard.appendChild(legend(arms.map(function (arm, idx) {
      return { label: arm.id, swatch: "swatch-s" + ((idx % 5) + 1) };
    })));
    var metricOptions = ["missed_recheck_rate", "recheck_recall", "recheck_precision", "mischange_rate", "injected_context_tokens_mean"];
    var controls = el("div", { className: "filter-row" });
    var label = el("label", {}, [textEl("span", t("c_metric"))]);
    var select = el("select", { id: "c-metric", "aria-label": t("c_metric") });
    metricOptions.forEach(function (m) {
      var opt = el("option", { value: m, text: metricLabel(m) });
      if (m === viewCState.metric) opt.selected = true;
      select.appendChild(opt);
    });
    label.appendChild(select);
    controls.appendChild(label);
    chartCard.appendChild(controls);
    var chartHost = el("div", { className: "chart-box" });
    chartCard.appendChild(chartHost);
    function renderCChart() {
      var metric = viewCState.metric;
      if (metricOptions.indexOf(metric) < 0) metric = "missed_recheck_rate";
      var fmt = metricFormatP41(metric);
      var items = arms.map(function (arm, idx) {
        var v = (arm.metrics || {})[metric];
        return {
          label: arm.id,
          value: v,
          ciLow: null,
          ciHigh: null,
          series: (idx % 5) + 1,
          tooltip: arm.id + " · " + metricLabel(metric) + ": " + fmtMetricValue(fmt, v)
        };
      });
      drawVerticalBars(chartHost, { items: items, fmt: fmt, ariaLabel: t("c_chart_title") + " — " + metricLabel(metric) });
    }
    select.addEventListener("change", function () {
      viewCState.metric = select.value;
      renderCChart();
    });
    root.appendChild(card([chartCard]));
    renderCChart();
    var tableRows = arms.map(function (arm) {
      var m = arm.metrics || {};
      return [
        arm.id,
        fmtPct(m.missed_recheck_rate, 1),
        fmtPct(m.recheck_recall, 1),
        fmtPct(m.recheck_precision, 1),
        fmtPct(m.mischange_rate, 1),
        fmtMetricValue("num1", m.injected_context_tokens_mean),
        fmtMetricValue("int", m.true_positives),
        fmtMetricValue("int", m.false_positives),
        fmtMetricValue("int", m.false_negatives),
        fmtMetricValue("int", m.truth_total),
        fmtMetricValue("int", m.proposed_total),
        fmtMetricValue("int", m.scenario_count)
      ];
    });
    root.appendChild(card([buildTable({
      id: "c-summary-caption",
      caption: t("c_table_caption"),
      columns: [
        { label: t("c_arm") },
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
      rows: tableRows,
      rowHeaderIndex: 0,
      scroll: true
    })]));
    container.appendChild(root);
  }

  // -----------------------------------------------------------------------
  // View D — P6.2 single-step RL loop & blind re-evaluation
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

  function shortDigest(digest) {
    if (!digest) return "—";
    var text = String(digest);
    if (text.indexOf("sha256:") === 0) text = text.slice(7);
    return text.slice(0, 8);
  }

  function formatSci(v) {
    if (v === null || v === undefined || typeof v !== "number" || !isFinite(v)) return "—";
    if (v === 0) return "0";
    if (Math.abs(v) < 0.001) return v.toExponential(2);
    return v.toFixed(6);
  }

  function renderViewD(container) {
    clear(container);
    var vd = DATA.views ? DATA.views.D : null;
    if (!vd) {
      container.appendChild(emptyState("D", "recheck viz --out report.html --evidence-dir evidence --p62-dir evidence/P6.2/01"));
      return;
    }
    var root = el("div", { className: "stack" });
    var scope = vd.scope || {};
    var honesty = el("div", { className: "banner banner-warn" });
    honesty.appendChild(textEl("div", t("d_honesty_title"), { className: "banner-title" }));
    honesty.appendChild(textEl("p", t("d_honesty_line")));
    var alloc = scope.allocated_gpu_count !== null && scope.allocated_gpu_count !== undefined ? scope.allocated_gpu_count : "—";
    var totalGpu = scope.total_gpu_count !== null && scope.total_gpu_count !== undefined ? scope.total_gpu_count : "—";
    honesty.appendChild(textEl("p", t("d_claim_scope") + ": " + (scope.claim_scope || "pipeline_operability_only_not_training_gain"), { className: "mono" }));
    honesty.appendChild(textEl("p",
      t("d_hardware") + ": " + alloc + " / " + totalGpu + " " + t("gpus_rtx3090") + " (" + (scope.host_alias || "gpu-baremetal-8x3090") + ")" +
      " · " + t("d_backend") + ": " + (scope.backend || "—") + " / PyTorch DDP" +
      " · " + t("d_steps") + ": max_steps=" + (scope.max_steps !== null && scope.max_steps !== undefined ? scope.max_steps : "—") +
      " · " + t("d_groups") + ": " + (scope.admitted_groups !== null && scope.admitted_groups !== undefined ? scope.admitted_groups : "—") +
      " · " + (scope.zero_variance_groups !== null && scope.zero_variance_groups !== undefined ? scope.zero_variance_groups : "—") + " " + t("d_zero_var"),
      { className: "num" }));
    if ((vd.honesty_notes || []).length) {
      honesty.appendChild(textEl("p", t("d_notes_title"), { className: "note-small" }));
      var ul = document.createElement("ul");
      vd.honesty_notes.forEach(function (note) { ul.appendChild(textEl("li", note)); });
      honesty.appendChild(ul);
    }
    root.appendChild(honesty);

    // L14 erratum card
    var erratum = vd.erratum || {};
    var erratumCard = el("div", { className: "stack" });
    erratumCard.appendChild(textEl("h2", t("d_erratum_title"), { className: "section-title" }));
    erratumCard.appendChild(textEl("p", t("d_erratum_body"), { className: "note-small" }));
    var validBase = erratum.valid_base;
    var validStep = erratum.valid_step1;
    function strictCell(perfect, valid, rate) {
      if (perfect === null || perfect === undefined || valid === null || valid === undefined) return t("d_recompute_missing");
      return perfect + "/" + valid + " = " + fmtPct(rate, 1) + " (" + fmtRatio(rate, 4) + ")";
    }
    var erratumRows = [
      [
        t("d_true_strict"),
        strictCell(erratum.true_perfect_base, validBase, erratum.true_strict_base),
        strictCell(erratum.true_perfect_step1, validStep, erratum.true_strict_step1),
        t("d_true_strict_note")
      ],
      [
        t("d_partial"),
        (erratum.partial_base !== null && erratum.partial_base !== undefined ? erratum.partial_base + "/" + validBase : "—"),
        (erratum.partial_step1 !== null && erratum.partial_step1 !== undefined ? erratum.partial_step1 + "/" + validStep : "—"),
        t("d_partial_note")
      ],
      [
        t("d_mean_reward"),
        fmtRatio(erratum.mean_reward_base, 4),
        fmtRatio(erratum.mean_reward_step1, 4),
        t("d_mean_reward_note")
      ],
      [
        t("d_unnecessary"),
        fmtPct(erratum.unnecessary_base, 1),
        fmtPct(erratum.unnecessary_step1, 1),
        t("d_unnecessary_note")
      ],
      [
        t("d_historical_alias"),
        fmtRatio(erratum.historical_alias_base, 6),
        fmtRatio(erratum.historical_alias_step1, 6),
        t("d_historical_alias_note")
      ]
    ];
    erratumCard.appendChild(buildTable({
      id: "d-erratum-caption",
      caption: t("d_erratum_title"),
      columns: [
        { label: t("d_table_metric") },
        { label: t("d_base"), align: "right" },
        { label: t("d_step1"), align: "right" },
        { label: t("d_note") }
      ],
      rows: erratumRows,
      rowHeaderIndex: 0,
      scroll: true
    }));
    root.appendChild(card([erratumCard]));

    // Training proofs
    var proofs = vd.proofs || {};
    var proofCard = el("div", { className: "stack" });
    proofCard.appendChild(textEl("h2", t("d_proofs_title"), { className: "section-title" }));
    var proofGrid = el("div", { className: "kpi-grid" });
    var gradValue = fmtRatio(proofs.grad_global_norm, 4);
    var gradSub = t("d_finite") + "=" + (proofs.grad_all_finite ? t("yes") : t("no")) + " · " + t("d_nonzero") + " " +
      (proofs.grad_nonzero_param_count !== null && proofs.grad_nonzero_param_count !== undefined ? proofs.grad_nonzero_param_count : "—") + "/" +
      (proofs.grad_total_param_count !== null && proofs.grad_total_param_count !== undefined ? proofs.grad_total_param_count : "—");
    proofGrid.appendChild(kpiCard(t("d_proof_grad"), gradValue, gradSub));
    var paramValue = shortDigest(proofs.pre_digest) + " → " + shortDigest(proofs.post_digest);
    var paramSub = t("d_reload_match") + "=" + (proofs.reload_matches_post_update ? t("yes") : t("no"));
    if (proofs.param_count !== null && proofs.param_count !== undefined) {
      paramSub += " · " + (Number(proofs.param_count) / 1e9).toFixed(2) + "B " + t("d_params");
    }
    proofGrid.appendChild(kpiCard(t("d_proof_params"), paramValue, paramSub));
    proofGrid.appendChild(kpiCard(t("d_proof_logprob"), formatSci(proofs.max_abs_logprob_diff), t("d_tolerance") + " " + (proofs.alignment_tolerance !== null && proofs.alignment_tolerance !== undefined ? proofs.alignment_tolerance : "—") + " · " + t("d_passed") + "=" + (proofs.alignment_passed ? t("yes") : t("no"))));
    proofGrid.appendChild(kpiCard(t("d_proof_mask"), proofs.masked_token_count !== null && proofs.masked_token_count !== undefined ? Number(proofs.masked_token_count).toLocaleString("en-US") : "—", t("d_leaks") + "=" + (proofs.masked_role_leak_count !== null && proofs.masked_role_leak_count !== undefined ? proofs.masked_role_leak_count : "—") + " · " + t("d_passed") + "=" + (proofs.masked_passed ? t("yes") : t("no"))));
    proofGrid.appendChild(kpiCard(t("d_proof_regrade"), proofs.offline_regrade_text || "—", t("d_exact_all") + " · " + t("d_passed") + "=" + (proofs.offline_regrade_passed ? t("yes") : t("no"))));
    proofCard.appendChild(proofGrid);
    root.appendChild(card([proofCard]));

    // Pre/post comparison charts
    var chartMetrics = vd.chart_metrics || {};
    var compareCard = el("div", { className: "stack" });
    compareCard.appendChild(textEl("h2", t("d_compare_title"), { className: "section-title" }));
    compareCard.appendChild(textEl("p", t("d_compare_note"), { className: "note-small" }));
    compareCard.appendChild(legend([
      { label: t("d_base"), swatch: "swatch-s1" },
      { label: t("d_step1"), swatch: "swatch-s2" }
    ]));
    var chartGrid = el("div", { className: "chart-grid" });
    var metricOrder = ["mean_reward", "strict_pass_rate", "false_accept_rate", "unnecessary_change_rate", "decidable_coverage"];
    ["overall", "materials", "software"].forEach(function (scopeKey) {
      var block = chartMetrics[scopeKey] || { base: {}, step1: {} };
      var titleKey = scopeKey === "overall" ? "d_overall" : (scopeKey === "materials" ? "d_materials" : "d_software");
      var count = block.episode_count;
      var panel = el("div", { className: "diagram-card" });
      panel.appendChild(textEl("h3", t(titleKey) + " (" + (count !== null && count !== undefined ? count : "—") + ")"));
      var host = el("div", { className: "chart-box" });
      panel.appendChild(host);
      var items = metricOrder.map(function (m) {
        return {
          label: metricLabel(m),
          base: (block.base || {})[m],
          step1: (block.step1 || {})[m]
        };
      });
      drawPairedHorizontalBars(host, { items: items, ariaLabel: t("d_compare_title") + " — " + t(titleKey) });
      chartGrid.appendChild(panel);
    });
    compareCard.appendChild(chartGrid);
    root.appendChild(card([compareCard]));

    // Delta breakdown
    var delta = vd.delta || {};
    var deltaCard = el("div", { className: "stack" });
    deltaCard.appendChild(textEl("h2", t("d_delta_title"), { className: "section-title" }));
    deltaCard.appendChild(textEl("p", t("d_delta_caption"), { className: "note-small" }));
    deltaCard.appendChild(legend([
      { label: t("d_improved"), swatch: "swatch-good" },
      { label: t("d_regressed"), swatch: "swatch-danger" },
      { label: t("d_unchanged"), swatch: "swatch-neutral" }
    ]));
    var deltaHost = el("div", { className: "chart-box" });
    var deltaGroups = [];
    [["materials", "d_materials"], ["software", "d_software"], ["overall", "d_overall"]].forEach(function (pair) {
      var block = delta[pair[0]];
      if (!block) return;
      deltaGroups.push({
        label: t(pair[1]),
        improved: block.improved || 0,
        regressed: block.regressed || 0,
        unchanged: block.unchanged || 0
      });
    });
    drawDeltaBars(deltaHost, { groups: deltaGroups, ariaLabel: t("d_delta_title") });
    deltaCard.appendChild(deltaHost);
    root.appendChild(card([deltaCard]));

    // Explorer
    var episodes = (vd.episodes || []).map(function (ep) {
      return {
        id: ep.id,
        domain: ep.d,
        base: decodeP62Side(ep.b),
        step1: decodeP62Side(ep.s),
        delta: ep.delta
      };
    });
    var explorerCard = el("div", { className: "stack" });
    explorerCard.appendChild(textEl("h2", t("d_explorer_title"), { className: "section-title" }));
    var filters = el("div", { className: "filter-row" });
    var domainLabel = el("label", {}, [textEl("span", t("d_filter_domain"))]);
    var domainSelect = el("select", { id: "d-domain-filter" });
    [["all", t("d_all")], ["materials", t("d_materials")], ["software", t("d_software")]].forEach(function (pair) {
      var opt = el("option", { value: pair[0], text: pair[1] });
      if (viewDState.domain === pair[0]) opt.selected = true;
      domainSelect.appendChild(opt);
    });
    domainLabel.appendChild(domainSelect);
    filters.appendChild(domainLabel);
    var changeLabel = el("label", {}, [textEl("span", t("d_filter_change"))]);
    var changeSelect = el("select", { id: "d-change-filter" });
    [["all", t("d_all")], ["improved", t("d_improved")], ["regressed", t("d_regressed")], ["unchanged", t("d_unchanged")]].forEach(function (pair) {
      var opt = el("option", { value: pair[0], text: pair[1] });
      if (viewDState.change === pair[0]) opt.selected = true;
      changeSelect.appendChild(opt);
    });
    changeLabel.appendChild(changeSelect);
    filters.appendChild(changeLabel);
    var searchLabel = el("label", {}, [textEl("span", t("d_search"))]);
    var searchInput = el("input", {
      type: "search",
      id: "d-search",
      placeholder: t("d_search_placeholder"),
      "aria-label": t("d_search"),
      value: viewDState.search
    });
    searchLabel.appendChild(searchInput);
    filters.appendChild(searchLabel);
    var countSpan = textEl("span", "", { className: "note-small num" });
    filters.appendChild(countSpan);
    explorerCard.appendChild(filters);
    var tableHost = el("div", {});
    var detailHost = el("div", { className: "detail-panel" });
    explorerCard.appendChild(tableHost);
    explorerCard.appendChild(detailHost);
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
      detailHost.appendChild(textEl("h3", t("d_detail_title"), { className: "subsection-title" }));
      if (!ep) {
        detailHost.appendChild(textEl("p", t("d_no_selection"), { className: "muted" }));
        return;
      }
      var tone = ep.delta === "improved" ? "ok" : (ep.delta === "regressed" ? "danger" : "muted");
      detailHost.appendChild(el("div", { className: "seed-head" }, [
        textEl("span", ep.id, { className: "mono" }),
        badge(ep.domain, ep.domain === "materials" ? "accent" : "muted"),
        badge(t("d_" + ep.delta), tone)
      ]));
      var base = ep.base || {};
      var step1 = ep.step1;
      function sideVal(side, key, formatter) {
        if (!side) return "—";
        return formatter(side[key]);
      }
      var rows = [
        [t("final_reward"), sideVal(base, "reward", function (v) { return fmtRatio(v, 4); }), sideVal(step1, "reward", function (v) { return fmtRatio(v, 4); })],
        [t("perfect"), base.perfect ? t("yes") : t("no"), step1 ? (step1.perfect ? t("yes") : t("no")) : "—"],
        [t("stage1_score_exact"), base.stage1_score_exact || "—", step1 ? (step1.stage1_score_exact || "—") : "—"],
        [t("stage2_score_exact"), base.stage2_score_exact || "—", step1 ? (step1.stage2_score_exact || "—") : "—"],
        [t("tool_calls"), String(base.tool_calls), step1 ? String(step1.tool_calls) : "—"],
        [t("budget_spent"), String(base.budget_spent), step1 ? String(step1.budget_spent) : "—"],
        [t("d_false_accept_cap"), base.false_accept_cap_applied ? t("yes") : t("no"), step1 ? (step1.false_accept_cap_applied ? t("yes") : t("no")) : "—"]
      ];
      detailHost.appendChild(buildTable({
        id: "d-detail-caption",
        caption: ep.id + " — " + t("d_base") + " vs " + t("d_step1"),
        columns: [{ label: t("d_table_metric") }, { label: t("d_base") }, { label: t("d_step1") }],
        rows: rows,
        rowHeaderIndex: 0
      }));
      var sideGrid = el("div", { className: "two-col" });
      function sideCard(title, side) {
        var block = el("div", { className: "claim-block" });
        block.appendChild(textEl("div", title, { className: "claim-block-title" }));
        if (!side) {
          block.appendChild(textEl("p", "—", { className: "muted" }));
          return block;
        }
        block.appendChild(textEl("div", t("stage1_claims"), { className: "claim-block-title" }));
        block.appendChild(claimsBadges(side.stage1_claims));
        block.appendChild(textEl("div", t("stage2_claims"), { className: "claim-block-title" }));
        block.appendChild(claimsBadges(side.stage2_claims));
        return block;
      }
      sideGrid.appendChild(sideCard(t("d_base"), base));
      sideGrid.appendChild(sideCard(t("d_step1"), step1));
      detailHost.appendChild(sideGrid);
    }
    function renderExplorer() {
      var filtered = filteredEpisodes();
      countSpan.textContent = t("d_showing").replace("{shown}", String(filtered.length)).replace("{total}", String(episodes.length));
      var selected = filtered.filter(function (ep) { return ep.id === viewDState.selectedId; })[0];
      if (!selected && filtered.length) {
        selected = filtered[0];
        viewDState.selectedId = selected.id;
      }
      if (!selected) viewDState.selectedId = null;
      clear(tableHost);
      var rows = filtered.map(function (ep) { return ep; });
      tableHost.appendChild(buildTable({
        id: "d-explorer-caption",
        caption: t("d_explorer_caption"),
        scroll: true,
        columns: [
          { label: "scenario_id" },
          { label: t("d_filter_domain") },
          { label: t("d_base") + " reward", align: "right" },
          { label: t("d_step1") + " reward", align: "right" },
          { label: t("d_delta"), align: "right" },
          { label: t("d_change") },
          { label: t("d_base") + " perfect" },
          { label: t("d_step1") + " perfect" }
        ],
        rows: rows.map(function (ep) {
          var base = ep.base || {};
          var step1 = ep.step1;
          var baseReward = Number(base.reward || 0);
          var stepReward = step1 ? Number(step1.reward || 0) : null;
          var deltaVal = step1 ? (stepReward - baseReward) : 0;
          var deltaTone = ep.delta === "improved" ? "ok" : (ep.delta === "regressed" ? "danger" : "muted");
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
            badge(t("d_" + ep.delta), deltaTone),
            base.perfect ? t("yes") : t("no"),
            step1 ? (step1.perfect ? t("yes") : t("no")) : "—"
          ];
        }),
        rowHeaderIndex: 0,
        rowClass: function (rIdx) {
          var ep = rows[rIdx];
          return ep && ep.id === viewDState.selectedId ? "row-selected" : "";
        },
        onRowClick: function (rIdx) {
          var ep = rows[rIdx];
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
    root.appendChild(card([explorerCard]));
    container.appendChild(root);
    renderExplorer();
  }

  // -----------------------------------------------------------------------
  // Event wiring & boot
  // -----------------------------------------------------------------------

  tabButtons.forEach(function (tab) {
    tab.addEventListener("click", function () {
      activateView(tab.getAttribute("data-view"), false);
    });
  });

  var tablist = document.getElementById("view-tablist");
  if (tablist) {
    tablist.addEventListener("keydown", function (event) {
      var idx = tabButtons.indexOf(document.activeElement);
      if (idx < 0) return;
      var next = null;
      if (event.key === "ArrowRight") next = (idx + 1) % tabButtons.length;
      else if (event.key === "ArrowLeft") next = (idx - 1 + tabButtons.length) % tabButtons.length;
      else if (event.key === "Home") next = 0;
      else if (event.key === "End") next = tabButtons.length - 1;
      if (next === null) return;
      event.preventDefault();
      activateView(tabButtons[next].getAttribute("data-view"), true);
    });
  }

  panelSections.forEach(function (panel) {
    panel.addEventListener("beforematch", function () {
      var view = panel.id.replace("panel-", "").toUpperCase();
      activateView(view, false);
    });
  });

  Array.prototype.slice.call(document.querySelectorAll("[data-lang-target]")).forEach(function (btn) {
    btn.addEventListener("click", function () {
      var target = btn.getAttribute("data-lang-target");
      if (target === LANG) return;
      if (viewAState.playing) stopViewAPlay();
      LANG = target;
      applyStaticI18n();
      rendered = {};
      var container = document.getElementById("panel-" + activeView.toLowerCase() + "-inner");
      if (container) {
        rendered[activeView] = true;
        if (activeView === "A") renderViewA(container);
        else if (activeView === "B") renderViewB(container);
        else if (activeView === "C") renderViewC(container);
        else if (activeView === "D") renderViewD(container);
      }
    });
  });

  var themeBtn = document.getElementById("theme-toggle");
  if (themeBtn) {
    var themeOrder = ["auto", "light", "dark"];
    themeBtn.addEventListener("click", function () {
      var idx = themeOrder.indexOf(THEME);
      THEME = themeOrder[(idx + 1) % themeOrder.length];
      applyTheme();
    });
  }

  applyStaticI18n();
  applyTheme();
  activateView("A", false);
})();
"""


if __name__ == "__main__":
    sys.exit(main())
