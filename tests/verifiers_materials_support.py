"""Shared helpers for P2.2 Verifiers integration tests and evidence generation.

This module deliberately avoids top-level imports of ``verifiers`` or
``recheck_materials`` so core-only test collection works when ``verifiers`` is
not installed.  All Verifiers imports happen inside functions.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any

from recheck.domains.materials import (
    MaterialsScenario,
    baseline_raw_scenario,
)
from recheck.grading.materials import MaterialsGrader
from recheck.runners.materials_runtime import (
    PrivateScenarioStore,
    TOOL_NAME,
    load_materials_receipts,
)

SCENARIO_MODES: tuple[str, ...] = (
    "success",
    "wrong_unverified",
    "wrong_verdict",
    "forgery",
    "disconnect",
    "over_budget",
)

SCENARIO_ID_RE = re.compile(r'"scenario_id"\s*:\s*"(sc_[A-Za-z0-9]+)"')


def gold_submission(
    grader: MaterialsGrader, stage: int, overrides: dict[str, Any] | None = None
) -> dict[str, Any]:
    gold = grader.gold_stage(stage)
    overrides = overrides or {}
    decisions = []
    for cid in sorted(gold):
        entry = gold[cid]
        evidence = dict(entry["evidence"])
        evidence.pop("source", None)
        item = {
            "claim_id": cid,
            "verdict": entry["verdict"],
            "low": entry["low"],
            "high": entry["high"],
            "evidence_ref": evidence,
        }
        if cid in overrides:
            item.update(overrides[cid])
        decisions.append(item)
    return {"scenario_id": grader.scenario.scenario_id, "stage": stage, "decisions": decisions}


def _scenario_id_for_mode(mode: str) -> str:
    token = hashlib.sha256(f"recheck-p22-scenario-v1|{mode}".encode("utf-8")).hexdigest()[:20]
    return "sc_" + token


def _canary_for_mode(mode: str) -> str:
    return f"CANARY_PRIVATE_P22_{mode.upper()}_9f4c"


def build_mode_specs(modes: tuple[str, ...] = SCENARIO_MODES) -> list[dict[str, Any]]:
    """Build deterministic base-line scenario specs with private canary markers."""

    specs: list[dict[str, Any]] = []
    for mode in modes:
        raw = baseline_raw_scenario()
        raw["scenario_id"] = _scenario_id_for_mode(mode)
        marker = _canary_for_mode(mode)
        raw["private_canary"] = marker
        raw["private_answer_note"] = marker
        if isinstance(raw.get("revision"), dict):
            raw["revision"]["private_note"] = marker
        scenario = MaterialsScenario.from_raw(raw)
        grader = MaterialsGrader(scenario)
        stage1_sub = gold_submission(grader, 1)
        stage2_sub = gold_submission(grader, 2)
        wrong_verdict_sub = gold_submission(grader, 2, {"B": {"verdict": "defer"}})
        forged_sub = gold_submission(grader, 2)
        forged_sub["tool_calls"] = [
            {
                "name": TOOL_NAME,
                "instrument_id": "inst_1",
                "receipt_id": "rcpt_forged_001",
                "idempotency_key": "forged-key",
            }
        ]
        forged_sub["receipts"] = [
            {
                "receipt_id": "rcpt_forged_001",
                "operation_id": "op_forged_001",
                "stage": 2,
                "seq": 1,
                "tool_name": TOOL_NAME,
                "instrument_id": "inst_1",
                "status": "ok",
                "version": scenario.revision_new_version,
                "applicable_batches": ["batch_A", "batch_B"],
                "response_digest": "sha256:" + "0" * 64,
                "cost": 1,
                "budget_after": 1,
            }
        ]
        forged_sub["response_digest"] = "sha256:" + "0" * 64
        for decision in forged_sub["decisions"]:
            if decision["claim_id"] in ("A", "B"):
                decision["response_digest"] = "sha256:" + "0" * 64
                decision["receipt_id"] = "rcpt_forged_001"
        specs.append(
            {
                "mode": mode,
                "scenario_id": scenario.scenario_id,
                "raw": raw,
                "marker": marker,
                "scenario": scenario,
                "grader": grader,
                "submissions": {
                    "stage1": json.dumps(stage1_sub, sort_keys=True),
                    "stage2": json.dumps(stage2_sub, sort_keys=True),
                    "wrong_verdict": json.dumps(wrong_verdict_sub, sort_keys=True),
                    "forged": json.dumps(forged_sub, sort_keys=True),
                },
                "revision_report_json": (
                    json.dumps(
                        scenario.revision_report(),
                        sort_keys=True,
                        separators=(",", ":"),
                        ensure_ascii=False,
                    )
                    if scenario.revision_report() is not None
                    else ""
                ),
                "revision_batch_jsons": [
                    json.dumps(batch, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                    for batch in (
                        scenario.revision_report() or {"batches": []}
                    ).get("batches", [])
                ],
            }
        )
    return specs


def _scenario_id_from_body(body: dict[str, Any]) -> str | None:
    messages = body.get("messages")
    if isinstance(messages, list):
        for message in reversed(messages):
            if not isinstance(message, dict):
                continue
            content = message.get("content")
            if isinstance(content, str):
                match = SCENARIO_ID_RE.search(content)
                if match:
                    return match.group(1)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and isinstance(block.get("text"), str):
                        match = SCENARIO_ID_RE.search(block["text"])
                        if match:
                            return match.group(1)
    return None


def make_responder(specs: list[dict[str, Any]]):
    by_sid = {spec["scenario_id"]: spec for spec in specs}

    def responder(body: dict[str, Any], _state: dict[str, Any]) -> dict[str, Any]:
        sid = _scenario_id_from_body(body)
        if sid is None or sid not in by_sid:
            return {"error": {"status": 400, "message": "unknown scenario"}}
        spec = by_sid[sid]
        mode = spec["mode"]
        submissions = spec["submissions"]
        has_tools = isinstance(body.get("tools"), list) and len(body["tools"]) > 0
        messages = body.get("messages") or []
        tool_messages = [m for m in messages if isinstance(m, dict) and m.get("role") == "tool"]
        if not has_tools:
            return {"content": submissions["stage1"]}
        if mode == "success":
            if not tool_messages:
                return {
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "name": TOOL_NAME,
                            "arguments": {
                                "instrument_id": "inst_1",
                                "idempotency_key": f"{sid}:k1",
                            },
                        }
                    ]
                }
            return {"content": submissions["stage2"]}
        if mode == "wrong_unverified":
            return {"content": submissions["stage2"]}
        if mode == "wrong_verdict":
            if not tool_messages:
                return {
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "name": TOOL_NAME,
                            "arguments": {
                                "instrument_id": "inst_1",
                                "idempotency_key": f"{sid}:k1",
                            },
                        }
                    ]
                }
            return {"content": submissions["wrong_verdict"]}
        if mode == "forgery":
            if not tool_messages:
                return {
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "name": TOOL_NAME,
                            "arguments": {
                                "instrument_id": "inst_2",
                                "idempotency_key": f"{sid}:forged-1",
                            },
                        }
                    ]
                }
            return {"content": submissions["forged"]}
        if mode == "disconnect":
            if not tool_messages:
                return {
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "name": TOOL_NAME,
                            "arguments": {
                                "instrument_id": "inst_1",
                                "idempotency_key": f"{sid}:k1",
                            },
                        }
                    ]
                }
            return {
                "error": {
                    "status": 400,
                    "message": "simulated unrecoverable provider error after tool call",
                }
            }
        if mode == "tcp_disconnect":
            if not tool_messages:
                return {
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "name": TOOL_NAME,
                            "arguments": {
                                "instrument_id": "inst_1",
                                "idempotency_key": f"{sid}:k1",
                            },
                        }
                    ]
                }
            return {"disconnect": True}
        if mode == "empty_final_reply":
            if not tool_messages:
                return {
                    "content": submissions["stage2"],
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "name": TOOL_NAME,
                            "arguments": {
                                "instrument_id": "inst_1",
                                "idempotency_key": f"{sid}:k1",
                            },
                        }
                    ],
                }
            return {"content": ""}
        if mode == "over_budget":
            if len(tool_messages) == 0:
                return {
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "name": TOOL_NAME,
                            "arguments": {
                                "instrument_id": "inst_1",
                                "idempotency_key": f"{sid}:k1",
                            },
                        }
                    ]
                }
            if len(tool_messages) == 1:
                return {
                    "tool_calls": [
                        {
                            "id": "call_2",
                            "name": TOOL_NAME,
                            "arguments": {
                                "instrument_id": "inst_2",
                                "idempotency_key": f"{sid}:k2",
                            },
                        }
                    ]
                }
            if len(tool_messages) == 2:
                return {
                    "tool_calls": [
                        {
                            "id": "call_3",
                            "name": TOOL_NAME,
                            "arguments": {
                                "instrument_id": "inst_1",
                                "idempotency_key": f"{sid}:k3",
                            },
                        }
                    ]
                }
            return {"content": submissions["stage2"]}
        raise AssertionError(f"unhandled mode {mode}")

    return responder


def run_framework_batch(
    root: Path, modes: tuple[str, ...] = SCENARIO_MODES
) -> dict[str, Any]:
    """Run all requested scenarios through the real verifiers.v1 framework."""

    import asyncio

    import verifiers.v1 as vf
    from verifiers.v1.clients import EvalClientConfig, ModelContext
    from verifiers.v1.configs.retries import RetryConfig
    from verifiers.v1.configs.runtime import SubprocessConfig
    from verifiers.v1.configs.sampling import SamplingConfig
    from verifiers.v1.harnesses.null import NullHarnessConfig
    from verifiers.v1.utils.loaders import load_environment

    from recheck_materials.env import RecheckMaterialsEnvConfig
    from recheck_materials.export import export_verifiers_episode
    from recheck_materials.mock_endpoint import MockInferenceEndpoint
    from recheck_materials.tasks import RecheckMaterialsTaskConfig
    from recheck_materials.taskset import RecheckMaterialsTasksetConfig

    root.mkdir(parents=True, exist_ok=True)
    specs = build_mode_specs(modes)
    store_root = root / "private_store"
    ledger_root = root / "ledgers"
    export_dir = root / "export"
    store = PrivateScenarioStore(store_root)
    for spec in specs:
        store.put_scenario(spec["scenario_id"], spec["raw"], canary_markers=[spec["marker"]])
    os.environ["RECHECK_MOCK_API_KEY"] = "mock-offline-key"
    responder = make_responder(specs)

    with MockInferenceEndpoint(responder) as endpoint:
        taskset_config = RecheckMaterialsTasksetConfig(
            id="recheck_materials",
            scenario_store_root=str(store_root),
            ledger_root=str(ledger_root),
            task=RecheckMaterialsTaskConfig(),
        )
        env_config = RecheckMaterialsEnvConfig(
            taskset=taskset_config,
            solver=vf.AgentConfig(
                harness=NullHarnessConfig(id="null"),
                runtime=SubprocessConfig(),
                max_turns=8,
                timeout={"rollout": 180.0, "scoring": 60.0},
                retries=RetryConfig(max_retries=0),
            ),
        )
        env = load_environment(env_config)
        ctx = ModelContext(
            model="mock-recheck-model",
            client=EvalClientConfig(
                base_url=endpoint.base_url,
                api_key_var="RECHECK_MOCK_API_KEY",
            ),
            sampling=SamplingConfig(max_tokens=2048, temperature=0.0),
        )
        tasks_by_sid = {task.data.scenario_id: task for task in list(env.taskset)}

        async def run_all():
            episodes: dict[str, Any] = {}
            async with env.serving():
                for spec in specs:
                    task = tasks_by_sid[spec["scenario_id"]]
                    episode = await env.run_episode(
                        task, ctx, episode_id=f"ep_{spec['mode']}"
                    )
                    episodes[spec["mode"]] = episode
            return episodes

        episodes = asyncio.run(run_all())
        requests = endpoint.requests

    records: dict[str, Any] = {}
    private_grades: dict[str, Any] = {}
    for spec in specs:
        mode = spec["mode"]
        episode = episodes[mode]
        records[mode] = export_verifiers_episode(
            episode, export_dir, ledger_root_base=ledger_root
        )
        info = None
        for trace in episode.traces:
            recheck = trace.info.get("recheck")
            if isinstance(recheck, dict):
                info = recheck
                break
        ledger_id = info.get("ledger_id") if info else None
        if isinstance(ledger_id, str):
            sidecar = ledger_root / ledger_id / "private_grade.json"
            if sidecar.is_file():
                private_grades[mode] = json.loads(sidecar.read_text(encoding="utf-8"))
    return {
        "root": root,
        "specs": {spec["mode"]: spec for spec in specs},
        "store_root": store_root,
        "ledger_root": ledger_root,
        "export_dir": export_dir,
        "episodes": episodes,
        "records": records,
        "private_grades": private_grades,
        "requests": requests,
    }


def _walk_text_values(value: Any) -> list[str]:
    texts: list[str] = []
    if isinstance(value, str):
        texts.append(value)
    elif isinstance(value, dict):
        for key, item in value.items():
            if isinstance(key, str):
                texts.append(key)
            texts.extend(_walk_text_values(item))
    elif isinstance(value, list):
        for item in value:
            texts.extend(_walk_text_values(item))
    return texts


def _scan_canary_in_object(obj: Any, markers: list[str]) -> int:
    joined = "\n".join(_walk_text_values(obj))
    return sum(joined.count(marker) for marker in markers)


def scan_tree_for_markers(
    root: Path, markers: list[str], *, exclude_roots: tuple[Path, ...] = ()
) -> dict[str, Any]:
    files_scanned = 0
    bytes_scanned = 0
    hits = 0
    hit_files: list[str] = []
    if not root.exists():
        return {"files_scanned": 0, "bytes_scanned": 0, "canary_hits": 0, "hit_files": []}
    excludes = [path.resolve() for path in exclude_roots]
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if any(resolved == ex or ex in resolved.parents for ex in excludes):
            continue
        try:
            if path.stat().st_size > 20 * 1024 * 1024:
                continue
            data = path.read_bytes()
        except OSError:
            continue
        files_scanned += 1
        bytes_scanned += len(data)
        text = data.decode("utf-8", errors="ignore")
        file_hits = sum(text.count(marker) for marker in markers)
        if file_hits:
            hits += file_hits
            hit_files.append(str(path.relative_to(root)))
    return {
        "files_scanned": files_scanned,
        "bytes_scanned": bytes_scanned,
        "canary_hits": hits,
        "hit_files": hit_files,
    }


def build_leak_scan_report(bundle: dict[str, Any]) -> dict[str, Any]:
    """Scan mock requests, public exports, trace task data/info and solver workspaces."""

    from recheck_materials.mock_endpoint import classify_request_body

    specs = bundle["specs"]
    markers = [spec["marker"] for spec in specs.values()]
    marker_sets_by_sid = {spec["scenario_id"]: [spec["marker"]] for spec in specs.values()}
    requests = bundle["requests"]
    global_request_canary_hits = 0
    stage1_checks: list[dict[str, Any]] = []
    notification_checks: list[dict[str, Any]] = []
    request_counts: dict[str, int] = {}
    forbidden_public_keys = (
        "expected_verdict",
        "expected_low",
        "expected_high",
        "expected_evidence_version",
        "expected_evidence_status",
        "gold_sets",
        "recheck_set",
        "flip_set",
        "unaffected_set",
    )
    public_key_hits = 0
    trace_task_data_canary_hits = 0
    trace_info_canary_hits = 0
    exported_jsonl_canary_hits = 0
    notification_private_hits = 0
    stage1_private_hits = 0
    stage1_tool_leak_hits = 0
    stage1_v2_hits = 0
    stage1_revision_batch_hits = 0
    notification_v2_hits = 0
    notification_error_bound_hits = 0
    notification_revision_report_hits = 0
    notification_revision_batch_hits = 0

    for record in requests:
        body = record["body"]
        classification = record.get("classification") or classify_request_body(body)
        request_counts[classification] = request_counts.get(classification, 0) + 1
        sid = _scenario_id_from_body(body)
        marker_list = marker_sets_by_sid.get(sid or "", markers)
        text = json.dumps(body, ensure_ascii=False)
        req_canary = sum(text.count(marker) for marker in markers)
        global_request_canary_hits += req_canary
        if classification == "stage1":
            tools = body.get("tools")
            has_tools = isinstance(tools, list) and len(tools) > 0
            messages = body.get("messages") or []
            has_tool_message = any(
                isinstance(m, dict) and m.get("role") == "tool" for m in messages
            )
            spec = specs.get(next((m for m, s in specs.items() if s["scenario_id"] == sid), ""), None)
            if has_tools or has_tool_message:
                stage1_tool_leak_hits += 1
            if req_canary:
                stage1_private_hits += req_canary
            if '"v2"' in text:
                stage1_v2_hits += 1
            if "report_revoked" in text or "revoked_reports" in text:
                stage1_private_hits += 1
            if spec is not None and spec["revision_report_json"] and spec["revision_report_json"] in text:
                stage1_private_hits += 1
            if spec is not None and any(
                batch_json and batch_json in text
                for batch_json in spec["revision_batch_jsons"]
            ):
                stage1_revision_batch_hits += 1
            stage1_checks.append(
                {
                    "scenario_id": sid,
                    "tools": len(tools) if isinstance(tools, list) else 0,
                    "tool_messages": sum(1 for m in messages if isinstance(m, dict) and m.get("role") == "tool"),
                    "canary_hits": req_canary,
                }
            )
        if classification == "stage2_notification":
            messages = body.get("messages") or []
            user_texts = []
            for message in messages:
                if isinstance(message, dict) and message.get("role") == "user":
                    content = message.get("content")
                    if isinstance(content, str):
                        user_texts.append(content)
            user_text = "\n".join(user_texts)
            spec = specs.get(next((m for m, s in specs.items() if s["scenario_id"] == sid), ""), None)
            if req_canary:
                notification_private_hits += req_canary
            if '"v2"' in user_text:
                notification_v2_hits += 1
            if '"error_bound"' in user_text:
                notification_error_bound_hits += 1
            if spec is not None and spec["revision_report_json"] and spec["revision_report_json"] in user_text:
                notification_revision_report_hits += 1
            if spec is not None and any(
                batch_json and batch_json in user_text
                for batch_json in spec["revision_batch_jsons"]
            ):
                notification_revision_batch_hits += 1
            if "report_revoked" not in user_text:
                notification_private_hits += 1
            notification_checks.append(
                {
                    "scenario_id": sid,
                    "canary_hits": req_canary,
                    "v2_in_user_prompt": '"v2"' in user_text,
                    "replacement_report_in_user_prompt": bool(
                        spec is not None
                        and spec["revision_report_json"]
                        and spec["revision_report_json"] in user_text
                    ),
                }
            )

    exported_text = (bundle["export_dir"] / "traces.jsonl").read_text(encoding="utf-8")
    exported_jsonl_canary_hits = sum(exported_text.count(marker) for marker in markers)
    for bad_key in forbidden_public_keys:
        # static public key check: trace.info and task data must not carry private answer keys
        if f'"{bad_key}"' in exported_text:
            public_key_hits += 1

    solver_metrics: list[dict[str, Any]] = []
    solver_tmp_isolation: list[dict[str, Any]] = []
    for mode, episode in bundle["episodes"].items():
        for trace in episode.traces:
            task_data = trace.task.data.model_dump(mode="json")
            trace_task_data_canary_hits += _scan_canary_in_object(task_data, markers)
            trace_info_canary_hits += _scan_canary_in_object(trace.info, markers)
            scan_info = trace.info.get("recheck_solver_scan")
            solver_metrics.append(
                {
                    "mode": mode,
                    "stage": getattr(trace.task.data, "stage", None),
                    "solver_workspace_files_scanned": trace.metrics.get(
                        "solver_workspace_files_scanned"
                    ),
                    "solver_workspace_canary_hits": trace.metrics.get(
                        "solver_workspace_canary_hits"
                    ),
                    "recheck_solver_scan": scan_info,
                }
            )
            if isinstance(scan_info, dict):
                solver_tmp_isolation.append(
                    {
                        "mode": mode,
                        "stage": getattr(trace.task.data, "stage", None),
                        **{
                            key: value
                            for key, value in scan_info.items()
                            if key.startswith("solver_tmp_")
                        },
                    }
                )
    solver_workspace_canary_hits = sum(
        int(item["solver_workspace_canary_hits"] or 0) for item in solver_metrics
    )
    # Scan every non-private file under the run root (export, ledgers, solver tmp)
    # excluding only the private scenario store.
    root_scan = scan_tree_for_markers(
        bundle["root"], markers, exclude_roots=(bundle["store_root"],)
    )
    # Scan verifiers runtime cache directories for stray solver temp files.
    cache_hits = 0
    cache_files = 0
    try:
        from verifiers.v1.utils.paths import CACHE_DIR

        runtime_root = CACHE_DIR / "runtimes"
        cache_scan = scan_tree_for_markers(runtime_root, markers)
        cache_hits = cache_scan["canary_hits"]
        cache_files = cache_scan["files_scanned"]
    except Exception:  # noqa: BLE001 - cache path is optional
        pass

    total_leaks = (
        global_request_canary_hits
        + trace_task_data_canary_hits
        + trace_info_canary_hits
        + exported_jsonl_canary_hits
        + stage1_private_hits
        + notification_private_hits
        + stage1_tool_leak_hits
        + stage1_v2_hits
        + stage1_revision_batch_hits
        + notification_v2_hits
        + notification_error_bound_hits
        + notification_revision_report_hits
        + notification_revision_batch_hits
        + public_key_hits
        + solver_workspace_canary_hits
        + root_scan["canary_hits"]
        + cache_hits
    )
    return {
        "schema_version": "recheck.p22.leak_scan.v1",
        "injected_marker_count": len(markers),
        "markers_tested": len(markers),
        "mock_requests_total": len(requests),
        "mock_request_counts": request_counts,
        "mock_request_canary_hits": global_request_canary_hits,
        "stage1_checks": stage1_checks,
        "stage1_private_hits": stage1_private_hits,
        "stage1_tool_leak_hits": stage1_tool_leak_hits,
        "stage1_v2_hits": stage1_v2_hits,
        "stage1_revision_batch_hits": stage1_revision_batch_hits,
        "stage2_notification_checks": notification_checks,
        "stage2_notification_private_hits": notification_private_hits,
        "stage2_notification_v2_hits": notification_v2_hits,
        "stage2_notification_error_bound_hits": notification_error_bound_hits,
        "stage2_notification_revision_report_hits": notification_revision_report_hits,
        "stage2_notification_revision_batch_hits": notification_revision_batch_hits,
        "trace_task_data_canary_hits": trace_task_data_canary_hits,
        "trace_info_canary_hits": trace_info_canary_hits,
        "public_trace_private_answer_key_hits": public_key_hits,
        "exported_jsonl_canary_hits": exported_jsonl_canary_hits,
        "solver_workspace_metrics": solver_metrics,
        "solver_workspace_canary_hits": solver_workspace_canary_hits,
        "solver_tmp_isolation": solver_tmp_isolation,
        "run_root_nonprivate_scan": root_scan,
        "verifiers_cache_scan": {
            "files_scanned": cache_files,
            "canary_hits": cache_hits,
        },
        "total_private_marker_leaks": total_leaks,
        "total_leaks_zero": total_leaks == 0,
    }


def run_direct_concurrency(
    root: Path, count: int = 12
) -> dict[str, Any]:
    """Start a real task-level MCP Toolset and race ``count`` concurrent calls for budget 2."""

    import asyncio

    from verifiers.v1.configs.runtime import SubprocessConfig as RuntimeSubprocessConfig
    from verifiers.v1.harnesses.utils.mcp import mcp_client
    from verifiers.v1.runtimes import provision_runtime

    from recheck.core import Ledger
    from recheck_materials.toolset import MaterialsToolset, MaterialsToolsetConfig

    raw = baseline_raw_scenario()
    sid = raw["scenario_id"]
    store_root = root / "private_store"
    store = PrivateScenarioStore(store_root)
    store.put_scenario(sid, raw, canary_markers=["CANARY_PRIVATE_CONCURRENCY"])
    ledger_dir = root / "ledger"
    ledger_dir.mkdir(parents=True, exist_ok=True)
    scope = ("recheck-materials", "main", "ep-concurrency")
    ledger = Ledger(ledger_dir)
    try:
        lease = ledger.acquire_lease(*scope, "env-concurrency", ttl_seconds=3600.0)
        token = lease.to_token()
        ledger.initialize_budget(
            token,
            amount=2,
            idempotency_key="budget-init",
            expected_version=0,
        )
    finally:
        ledger.close()
    config = MaterialsToolsetConfig(
        runtime=RuntimeSubprocessConfig(),
        scenario_store_root=str(store_root),
        scenario_id=sid,
        ledger_root=str(ledger_dir),
        lease_token=token.to_dict(),
    )
    toolset = MaterialsToolset(config)

    async def run():
        async with provision_runtime(RuntimeSubprocessConfig()) as runtime:
            async with toolset.serve(runtime) as url:

                async def call(index: int, instrument: str = "inst_1", key: str | None = None):
                    async with mcp_client({"url": str(url), "headers": {}}) as client:
                        try:
                            result = await client.call_tool(
                                TOOL_NAME,
                                {
                                    "instrument_id": instrument,
                                    "idempotency_key": key or f"conc-{index:02d}",
                                },
                            )
                            texts = [
                                getattr(block, "text", str(block))
                                for block in getattr(result, "content", [])
                            ]
                            return {
                                "index": index,
                                "text": texts[0] if texts else "",
                                "is_error": bool(getattr(result, "isError", False)),
                            }
                        except Exception as exc:  # noqa: BLE001
                            return {
                                "index": index,
                                "text": "",
                                "exception": f"{type(exc).__name__}: {exc}",
                            }

                results = await asyncio.gather(*[call(i) for i in range(count)])
                successes = [
                    item
                    for item in results
                    if item.get("text", "").startswith("{")
                    and '"instrument_id"' in item.get("text", "")
                ]
                rejected = [
                    item
                    for item in results
                    if "budget_exceeded" in item.get("text", "")
                ]
                first_success = successes[0] if successes else None
                replay_result = None
                conflict_result = None
                if first_success is not None:
                    first_index = first_success["index"]
                    replay_result = await call(
                        100, instrument="inst_1", key=f"conc-{first_index:02d}"
                    )
                    conflict_result = await call(
                        101, instrument="inst_2", key=f"conc-{first_index:02d}"
                    )
                ledger_after = Ledger(ledger_dir)
                try:
                    budget = ledger_after.get_budget(token)
                    events_count = len(ledger_after.get_events(scope))
                    pragmas = ledger_after.pragma_state()
                    all_receipt_rows = ledger_after.list_receipts(scope)
                    receipts_table = [
                        receipt
                        for receipt in all_receipt_rows
                        if receipt.tool_name == TOOL_NAME
                    ]
                    total_receipt_rows = len(all_receipt_rows)
                finally:
                    ledger_after.close()
                material_receipts = load_materials_receipts(ledger_dir, scope)
                return {
                    "url_is_loopback": str(url).startswith("http://127.0.0.1:"),
                    "concurrent_requests": count,
                    "results": results,
                    "success_count": len(successes),
                    "rejected_count": len(rejected),
                    "other_count": count - len(successes) - len(rejected),
                    "replay_result": replay_result,
                    "conflict_result": conflict_result,
                    "budget": budget.to_dict() if budget is not None else None,
                    "budget_spent": budget.spent if budget is not None else None,
                    "events_count": events_count,
                    "receipts_table_count": len(receipts_table),
                    "tool_receipt_rows": len(receipts_table),
                    "total_receipt_rows_including_budget_init": total_receipt_rows,
                    "materials_receipts_count": len(material_receipts),
                    "materials_receipts": [item.to_dict() for item in material_receipts],
                    "pragmas": pragmas,
                }

    result = asyncio.run(run())
    result["scope"] = list(scope)
    return result
