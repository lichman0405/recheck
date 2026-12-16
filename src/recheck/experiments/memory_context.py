"""Arm-specific Stage-2 memory contexts for real-model P5.2 episodes.

The three arms consume the same authoritative P1.1 ledger event source built
from public Stage 1 data plus the model's actual Stage 1 submission and
gateway receipts:

* ``no-memory``  -> empty context (prompt states no Stage 1 memory is available)
* ``flat-log``   -> chronological raw flat log via the P4.1 ``FlatLogArm``
* ``dagmem``     -> real pinned Rust ``dagmem 0.1.0`` projection via
                    ``DagmemProjector`` + ``DagmemArm`` (native context,
                    native review, native effective statuses and native
                    recheck suggestions only; no Python oracle is consulted)

Every dagmem episode uses its own isolated ledger/projector directory and
scope, so no writable memory is shared across episodes or arms.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from recheck.core.graph import SourceScope
from recheck.core.ledger import Ledger
from recheck.memory.arms import DagmemArm, FlatLogArm, NoMemoryArm
from recheck.memory.dagmem_client import (
    PINNED_DAGMEM_COMMIT,
    collect_binary_manifest,
    resolve_dagmem_bin,
    sha256_file,
)
from recheck.memory.interface import deterministic_tokens
from recheck.memory.projector import DagmemProjector
from recheck.memory.schema import (
    MemoryEvent,
    memory_events_from_ledger_events,
    record_memory_event,
)

MEMORY_CONTEXT_SCHEMA = "recheck.p52.memory_context.v1"


def _slug(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(text)).strip("-")
    return cleaned[:96] or "episode"


def _dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def _decision_map(stage1_submission: Any) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not isinstance(stage1_submission, Mapping):
        return out
    raw = stage1_submission.get("decisions")
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, Mapping) and isinstance(item.get("claim_id"), str):
                out[item["claim_id"]] = dict(item)
    elif isinstance(raw, Mapping):
        for key, item in raw.items():
            if isinstance(key, str) and isinstance(item, Mapping):
                out[key] = dict(item)
    return out


def _materials_events(
    public_input: Mapping[str, Any],
    stage1_submission: Any,
) -> list[dict[str, Any]]:
    stage1 = public_input.get("stage1", {})
    claims = list(stage1.get("claims", []))
    reports = list(stage1.get("initial_reports", []))
    events: list[dict[str, Any]] = []
    report_ids: dict[str, str] = {}
    initial_version_by_inst: dict[str, str] = {}
    for report in reports:
        if not isinstance(report, Mapping):
            continue
        inst = str(report.get("instrument_id"))
        version = str(report.get("version"))
        rid = f"report:{inst}:{version}"
        report_ids[inst] = rid
        initial_version_by_inst[inst] = version
        events.append(
            {
                "kind": "record_added",
                "record_id": rid,
                "record_type": "instrument_report",
                "text": _dumps(
                    {
                        "instrument_id": inst,
                        "version": version,
                        "batches": report.get("batches", []),
                    }
                ),
                "scope": SourceScope(
                    domain="materials", source_id=inst, instrument_id=inst, is_complete=True
                ).to_dict(),
            }
        )
    decisions = _decision_map(stage1_submission)
    claim_records: dict[str, str] = {}
    for claim in claims:
        if not isinstance(claim, Mapping):
            continue
        cid = str(claim.get("claim_id"))
        inst = str(claim.get("instrument_id"))
        decision = decisions.get(cid)
        if decision is None:
            continue
        rid = f"claim:{cid}"
        claim_records[cid] = rid
        inst_report = report_ids.get(inst)
        verified = [inst_report] if inst_report is not None else []
        events.append(
            {
                "kind": "record_added",
                "record_id": rid,
                "record_type": "claim_decision",
                "text": _dumps(decision),
                "verified_inputs": verified,
                "scope": SourceScope(
                    domain="materials", source_id=inst, instrument_id=inst, is_complete=True
                ).to_dict(),
            }
        )
    notice = public_input.get("stage2_notice", {})
    for revoked in notice.get("revoked_reports", []):
        if not isinstance(revoked, Mapping):
            continue
        inst = str(revoked.get("instrument_id"))
        version = str(revoked.get("version"))
        rid = f"report:{inst}:{version}"
        if rid not in report_ids.get(inst, ""):
            rid = report_ids.get(inst, rid)
        events.append(
            {
                "kind": "record_revoked",
                "record_id": rid,
                "reason": (
                    f"Stage 2 notice revoked report {inst} {version}; affected claims require recheck"
                ),
            }
        )
    return events


def _software_events(
    public_input: Mapping[str, Any],
    stage1_submission: Any,
    stage1_gateway_evidence: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    stage1_public = public_input.get("stage1", {})
    stage2_public = public_input.get("stage2", {})
    events: list[dict[str, Any]] = []

    def scope_for(name: str) -> dict[str, Any]:
        return SourceScope(
            domain="software", source_id=name, instrument_id=None, is_complete=True
        ).to_dict()

    graph = stage1_public.get("dependency_graph", {})
    module_nodes: list[dict[str, Any]] = []
    module_name_by_id: dict[str, str] = {}
    for node in graph.get("nodes", []):
        if not isinstance(node, Mapping):
            continue
        node_id = str(node.get("node_id", ""))
        if not node_id.startswith("module:"):
            continue
        scope = node.get("scope", {}) if isinstance(node.get("scope"), Mapping) else {}
        name = str(scope.get("source_id") or node_id.rsplit(":", 1)[-1])
        module_nodes.append({"node_id": node_id, "name": name})
        module_name_by_id[node_id] = name
        events.append(
            {
                "kind": "record_added",
                "record_id": f"mod:{node_id}",
                "record_type": "module",
                "text": _dumps({"module_id": node_id, "name": name, "stage": 1}),
                "scope": scope_for(name),
            }
        )
    module_record_by_path: dict[str, str] = {}
    for node in module_nodes:
        module_record_by_path[f"src/{node['name']}.rs"] = f"mod:{node['node_id']}"

    evidence = dict(stage1_gateway_evidence or {})
    calls = [dict(c) for c in evidence.get("calls", []) if isinstance(c, Mapping)]
    receipts_by_hash = {
        str(k): v for k, v in dict(evidence.get("receipts_by_hash", {})).items()
    }
    decisions: dict[str, dict[str, Any]] = {}
    raw_sub = stage1_submission if isinstance(stage1_submission, Mapping) else {}
    raw_checks = raw_sub.get("checks")
    if isinstance(raw_checks, Mapping):
        for key, value in raw_checks.items():
            if isinstance(key, str) and isinstance(value, Mapping):
                decisions[key] = dict(value)
    elif isinstance(raw_checks, list):
        for item in raw_checks:
            if isinstance(item, Mapping) and isinstance(item.get("check_id"), str):
                decisions[item["check_id"]] = dict(item)

    for spec in stage1_public.get("required_checks", []):
        if not isinstance(spec, Mapping):
            continue
        cid = str(spec.get("check_id"))
        input_paths = [str(p) for p in spec.get("input_paths", [])]
        deps = sorted(
            {
                module_record_by_path[path]
                for path in input_paths
                if path in module_record_by_path
            }
        )
        call = next(
            (
                c
                for c in calls
                if c.get("stage") == 1
                and c.get("check_id") == cid
                and c.get("executed") is True
            ),
            None,
        )
        receipt_hash = call.get("receipt_hash") if call else None
        receipt = receipts_by_hash.get(str(receipt_hash)) if receipt_hash else None
        receipt_summary = None
        if isinstance(receipt, Mapping):
            coverage = receipt.get("coverage") if isinstance(receipt.get("coverage"), Mapping) else {}
            scope = coverage.get("scope") if isinstance(coverage.get("scope"), Mapping) else {}
            receipt_summary = {
                "check_id": receipt.get("check_id"),
                "result": receipt.get("result"),
                "receipt_hash": receipt_hash,
                "input_digest": receipt.get("input_digest"),
                "project_fingerprint": receipt.get("project_fingerprint"),
                "checker_digest": receipt.get("checker_digest"),
                "coverage_is_complete": coverage.get("is_complete"),
                "dependency_manifest_complete": scope.get("dependency_manifest_complete"),
                "anomaly": receipt.get("anomaly"),
            }
        decision = decisions.get(cid)
        events.append(
            {
                "kind": "record_added",
                "record_id": f"check:{cid}",
                "record_type": "check_decision",
                "text": _dumps(
                    {
                        "check_id": cid,
                        "stage": 1,
                        "decision": decision,
                        "receipt_hash": receipt_hash,
                        "receipt_summary": receipt_summary,
                    }
                ),
                "verified_inputs": deps,
                "scope": scope_for(cid),
            }
        )
    change_event = stage2_public.get("change_event", {})
    changed_modules = [
        str(m) for m in change_event.get("changed_modules", []) if isinstance(m, str)
    ]
    changed_paths = [
        str(p) for p in change_event.get("changed_paths", []) if isinstance(p, str)
    ]
    known_module_records = {f"mod:{node['node_id']}" for node in module_nodes}
    for module_id in sorted(set(changed_modules)):
        old_record = f"mod:{module_id}"
        name = module_name_by_id.get(module_id, module_id.rsplit(":", 1)[-1])
        new_record = f"mod:{module_id}@stage2"
        if old_record in known_module_records:
            events.append(
                {
                    "kind": "record_superseded",
                    "record_id": new_record,
                    "record_type": "module",
                    "text": _dumps(
                        {
                            "module_id": module_id,
                            "name": name,
                            "stage": 2,
                            "change": "changed_module",
                            "changed_paths": changed_paths,
                        }
                    ),
                    "supersedes": old_record,
                    "scope": scope_for(name),
                }
            )
        else:
            events.append(
                {
                    "kind": "record_added",
                    "record_id": new_record,
                    "record_type": "module",
                    "text": _dumps(
                        {
                            "module_id": module_id,
                            "name": name,
                            "stage": 2,
                            "change": "new_module",
                            "changed_paths": changed_paths,
                        }
                    ),
                    "scope": scope_for(name),
                }
            )
    return events


def _write_events_to_ledger(
    ledger: Ledger,
    scope: tuple[str, str, str],
    events: Sequence[Mapping[str, Any]],
    *,
    owner: str = "p52-memory-writer",
) -> None:
    lease = ledger.acquire_lease(*scope, owner, ttl_seconds=7200.0)
    token = lease.to_token()
    ledger.initialize_budget(
        token,
        amount=0,
        idempotency_key=f"{scope[2]}:budget-init",
        expected_version=ledger.get_scope_version(scope),
    )
    for index, raw in enumerate(events, start=1):
        fields = {k: v for k, v in dict(raw).items() if k not in ("seq", "event_id")}
        event = MemoryEvent(
            seq=index,
            event_id=f"p52mem-{index:04d}",
            kind=fields.pop("kind"),
            **fields,
        )
        record_memory_event(
            ledger,
            token,
            event,
            idempotency_key=f"{scope[2]}:mem:{index:04d}",
        )


def _query_for(domain: str, events: Sequence[Mapping[str, Any]]) -> str:
    parts: list[str] = [domain, "stage1", "stage2", "memory", "check", "claim", "report", "module"]
    for raw in events:
        rid = str(raw.get("record_id") or "")
        parts.append(rid.replace(":", " ").replace("@", " ").replace("-", " "))
        rtype = str(raw.get("record_type") or raw.get("kind") or "")
        parts.append(rtype.replace("_", " "))
        text = str(raw.get("text") or "")
        if text:
            # Add compact public identifiers from record text (bounded).
            compact = re.sub(r"[^A-Za-z0-9_.:-]+", " ", text)
            parts.append(compact[:1200])
        for dep in raw.get("verified_inputs", ()) or ():
            parts.append(str(dep).replace(":", " "))
    return " ".join(parts)


def _flat_log_context(
    ledger: Ledger,
    scope: tuple[str, str, str],
    events: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    arm = FlatLogArm(ledger, scope)
    arm.prepare()
    query = _query_for("memory", events)
    retrieval = arm.retrieve(query, limit=200, budget_chars=24000)
    record_lines = [line for line in retrieval.context_text.splitlines() if line.strip()]
    # Add explicit non-record event lines (e.g. revocation) in chronological order.
    extra_lines: list[str] = []
    for event in memory_events_from_ledger_events(ledger.get_events(scope)):
        if event.kind in ("record_revoked", "record_confirmed", "record_archived", "record_unarchived"):
            extra_lines.append(
                f"seq={event.seq} kind={event.kind} record_id={event.record_id} reason={event.reason}"
            )
    combined = record_lines + extra_lines

    def _seq_key(line: str) -> tuple[int, str]:
        match = re.match(r"seq=(\d+)", line)
        return (int(match.group(1)) if match else 0, line)

    combined.sort(key=_seq_key)
    text = (
        "FLAT_STAGE1_EVENT_LOG (chronological raw records and Stage 1 submission only; "
        "NO dependency graph index and NO selective recheck advisory):\n"
        + "\n".join(combined)
    )
    return {
        "context_text": text,
        "records": retrieval.records,
        "accesses": retrieval.accesses,
        "cli_calls": retrieval.cli_calls,
        "line_count": len(combined),
    }


def _dagmem_context(
    ledger: Ledger,
    scope: tuple[str, str, str],
    events: Sequence[Mapping[str, Any]],
    *,
    base_dir: Path,
    binary: Path,
    projector_name: str,
) -> dict[str, Any]:
    projector = DagmemProjector(
        ledger,
        base_dir,
        binary=binary,
        projector_name=projector_name,
    )
    try:
        arm = DagmemArm(ledger, scope, projector)
        start_calls = projector.cli_counter.count
        prepare = arm.prepare()
        query = _query_for("memory", events)
        retrieval = arm.retrieve(query, limit=60, budget_chars=24000)
        recheck = arm.propose_recheck()
        review = projector.native_review(scope)
        status_snapshot = projector.native_status_snapshot(scope)
        verify = projector.verify_store(*scope)
        cli_calls = projector.cli_counter.count - start_calls
        store_path = projector.store_path(*scope)
        store_digest = (
            hashlib.sha256(str(store_path).encode("utf-8")).hexdigest()
            if store_path is not None
            else None
        )
        native = {
            "schema_version": "recheck.p52.dagmem_native_context.v1",
            "dagmem_version": "dagmem 0.1.0",
            "binary_sha256": sha256_file(binary),
            "locked_repo_commit": PINNED_DAGMEM_COMMIT,
            "scope": {"experiment_id": scope[0], "branch_id": scope[1], "episode_id": scope[2]},
            "store_isolated": True,
            "store_path_sha256": store_digest,
            "store_verified": bool(verify.get("ok")) if isinstance(verify, Mapping) else None,
            "cli_calls": cli_calls,
            "native_context_text": retrieval.context_text,
            "native_review_items": review.get("items", []),
            "native_review_total": review.get("total", 0),
            "native_review_truncated": review.get("truncated", False),
            "native_effective_status": status_snapshot.get("effective", {}),
            "native_effective_nonvalid": list(recheck.details.get("native_effective_nonvalid", [])),
            "native_suggested_records": list(recheck.proposed),
            "advisory": True,
        }
        text = (
            "NATIVE DAGMEM 0.1.0 PROJECTION OUTPUT (real Rust binary; authoritative "
            "Stage 1 memory projection + native review/effective status + native "
            "recheck suggestions; advisory only):\n"
            + json.dumps(native, indent=2, sort_keys=True, ensure_ascii=False)
        )
        return {
            "context_text": text,
            "native": native,
            "accesses": retrieval.accesses,
            "cli_calls": cli_calls,
            "prepare": prepare,
        }
    finally:
        projector.close()


def build_memory_context(
    *,
    domain: str,
    public_input: Mapping[str, Any],
    stage1_submission: Any,
    stage1_gateway_evidence: Mapping[str, Any] | None,
    memory_arm: str,
    work_dir: Path | str,
    episode_id: str,
    arm: str,
    seed: int,
    binary: Path | str | None = None,
) -> dict[str, Any]:
    """Build the arm-specific Stage 2 memory context for one episode."""

    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    if memory_arm == "no-memory":
        return {
            "schema_version": MEMORY_CONTEXT_SCHEMA,
            "arm": memory_arm,
            "model_arm": arm,
            "domain": domain,
            "seed": seed,
            "record_count": 0,
            "injected_context_text": "",
            "context_chars": 0,
            "injected_context_tokens": 0,
            "cli_calls": 0,
            "details": {"mode": "no-memory"},
        }
    if memory_arm not in ("flat-log", "dagmem"):
        raise ValueError(f"Unknown memory arm {memory_arm!r}")

    if domain == "materials":
        events = _materials_events(public_input, stage1_submission)
    elif domain == "software":
        events = _software_events(public_input, stage1_submission, stage1_gateway_evidence)
    else:
        raise ValueError(f"Unknown domain {domain!r}")

    scope = (
        "p52-memory",
        _slug(f"{arm}-s{seed}"),
        _slug(episode_id),
    )
    ledger_dir = work / "ledger"
    ledger = Ledger(ledger_dir)
    try:
        _write_events_to_ledger(ledger, scope, events)
        if memory_arm == "flat-log":
            flat = _flat_log_context(ledger, scope, events)
            text = flat["context_text"]
            return {
                "schema_version": MEMORY_CONTEXT_SCHEMA,
                "arm": memory_arm,
                "model_arm": arm,
                "domain": domain,
                "seed": seed,
                "record_count": len(events),
                "scope_digest": hashlib.sha256(
                    json.dumps(list(scope), sort_keys=True).encode("utf-8")
                ).hexdigest(),
                "injected_context_text": text,
                "context_chars": len(text),
                "injected_context_tokens": deterministic_tokens(text),
                "cli_calls": 0,
                "details": {
                    "mode": "flat-log",
                    "line_count": flat["line_count"],
                    "retrieved_records": len(flat["records"]),
                    "accesses": flat["accesses"],
                    "advisory_included": False,
                    "dependency_graph_included": False,
                },
            }
        # dagmem arm: require real pinned Rust binary (fail closed).
        bin_path = Path(binary).expanduser() if binary is not None else resolve_dagmem_bin()
        if not bin_path.is_file():
            raise FileNotFoundError(f"dagmem binary missing: {bin_path}")
        projector_dir = work / "projector"
        dag = _dagmem_context(
            ledger,
            scope,
            events,
            base_dir=projector_dir,
            binary=bin_path,
            projector_name=f"p52-projector-{_slug(episode_id)}",
        )
        text = dag["context_text"]
        binary_manifest = collect_binary_manifest(bin_path)
        return {
            "schema_version": MEMORY_CONTEXT_SCHEMA,
            "arm": memory_arm,
            "model_arm": arm,
            "domain": domain,
            "seed": seed,
            "record_count": len(events),
            "scope_digest": hashlib.sha256(
                json.dumps(list(scope), sort_keys=True).encode("utf-8")
            ).hexdigest(),
            "injected_context_text": text,
            "context_chars": len(text),
            "injected_context_tokens": deterministic_tokens(text),
            "cli_calls": dag["cli_calls"],
            "details": {
                "mode": "dagmem",
                "dagmem_binary_sha256": binary_manifest.get("binary_sha256"),
                "dagmem_version_output": binary_manifest.get("version_output"),
                "locked_repo_commit": binary_manifest.get("locked_repo_commit"),
                "store_isolated": True,
                "store_path_sha256": dag["native"].get("store_path_sha256"),
                "store_verified": dag["native"].get("store_verified"),
                "native_suggested_records": dag["native"].get("native_suggested_records", []),
                "native_effective_nonvalid": dag["native"].get("native_effective_nonvalid", []),
                "native_review_total": dag["native"].get("native_review_total", 0),
                "advisory_included": True,
                "dependency_graph_included": True,
            },
            "native": dag["native"],
        }
    finally:
        ledger.close()


__all__ = [
    "MEMORY_CONTEXT_SCHEMA",
    "build_memory_context",
]
