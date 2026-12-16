"""Ledger-backed materials runtime helpers, Trace export, and cold-start rescoring.

Only the core ``recheck`` package and the Python standard library are imported
here.  The verifiers integration lives in the separate ``recheck_materials``
plugin package, so this module can run in a cold-start process without any
Verifiers runtime, MCP server, or mock inference endpoint alive.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
from typing import Any

from recheck.core.ledger import Ledger
from recheck.domains.materials.exact import MaterialsValidationError
from recheck.domains.materials.models import ToolReceipt
from recheck.domains.materials.scenario import MaterialsScenario
from recheck.grading.materials import EpisodeGrade, MaterialsGrader, StageGrade
from recheck.protocol.canonical import canonical_hash, canonical_json_str

TOOL_NAME = "fetch_instrument_report"
PRIVATE_SCENARIO_SCHEMA = "recheck.private_scenario.v1"
RECEIPTS_MANIFEST_SCHEMA = "recheck.materials.receipts.v1"
TRACE_EXPORT_SCHEMA = "recheck.verifiers.trace_export.v1"
TRACE_INFO_SCHEMA = "recheck.materials.trace_info.v1"

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def _require_safe_id(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value or not _SAFE_ID_RE.match(value):
        raise MaterialsValidationError(f"{name} must be a safe non-empty identifier")
    return value


class ReceiptIntegrityError(RuntimeError):
    """Raised when saved receipts fail authentication/integrity validation."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(detail or reason)
        self.reason = reason
        self.detail = detail


# ---------------------------------------------------------------------------
# Private scenario store (server / scoring side only)
# ---------------------------------------------------------------------------


class PrivateScenarioStore:
    """Server/scoring-side private store addressed by opaque ``scenario_id``.

    Layout::

        <root>/scenarios/<scenario_id>.json

    Each file holds the private raw scenario (including its private future
    revision) plus optional synthetic canary markers.  Public task data and
    prompts only ever carry the opaque ``scenario_id``; the scenario data is
    never copied into ``TaskData``.
    """

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)

    @property
    def scenarios_dir(self) -> Path:
        return self.root / "scenarios"

    def _path(self, scenario_id: str) -> Path:
        safe = _require_safe_id(scenario_id, "scenario_id")
        return self.scenarios_dir / f"{safe}.json"

    def put_scenario(
        self,
        scenario_id: str,
        raw: Mapping[str, Any],
        *,
        canary_markers: Sequence[str] = (),
    ) -> Path:
        safe = _require_safe_id(scenario_id, "scenario_id")
        if not isinstance(raw, Mapping):
            raise MaterialsValidationError("raw scenario must be a mapping")
        if raw.get("scenario_id") != safe:
            raise MaterialsValidationError("raw scenario_id must match store key")
        markers = [str(marker) for marker in canary_markers if str(marker)]
        document = {
            "schema_version": PRIVATE_SCENARIO_SCHEMA,
            "scenario_id": safe,
            "raw": dict(raw),
            "canary_markers": markers,
        }
        path = self._path(safe)
        path.parent.mkdir(parents=True, exist_ok=True)
        encoded = canonical_json_str(document).encode("utf-8")
        tmp = path.with_suffix(".json.tmp")
        tmp.write_bytes(encoded)
        tmp.replace(path)
        return path

    def _load_document(self, scenario_id: str) -> dict[str, Any]:
        path = self._path(scenario_id)
        if not path.is_file():
            raise MaterialsValidationError(f"private scenario not found: {scenario_id}")
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise MaterialsValidationError(f"cannot read private scenario {scenario_id}: {exc}") from exc
        if not isinstance(document, dict) or document.get("schema_version") != PRIVATE_SCENARIO_SCHEMA:
            raise MaterialsValidationError("invalid private scenario document")
        if document.get("scenario_id") != scenario_id:
            raise MaterialsValidationError("private scenario id mismatch")
        return document

    def get_raw(self, scenario_id: str) -> dict[str, Any]:
        document = self._load_document(scenario_id)
        raw = document.get("raw")
        if not isinstance(raw, dict):
            raise MaterialsValidationError("private scenario raw payload must be an object")
        return raw

    def get_scenario(self, scenario_id: str) -> MaterialsScenario:
        return MaterialsScenario.from_raw(self.get_raw(scenario_id))

    def get_canary_markers(self, scenario_id: str) -> tuple[str, ...]:
        document = self._load_document(scenario_id)
        markers = document.get("canary_markers") or []
        if not isinstance(markers, list):
            return ()
        return tuple(str(marker) for marker in markers)

    def list_scenario_ids(self) -> list[str]:
        directory = self.scenarios_dir
        if not directory.is_dir():
            return []
        ids = []
        for path in directory.iterdir():
            if path.is_file() and path.suffix == ".json" and _SAFE_ID_RE.match(path.stem):
                ids.append(path.stem)
        return sorted(ids)

    def exists(self, scenario_id: str) -> bool:
        try:
            return self._path(scenario_id).is_file()
        except MaterialsValidationError:
            return False


# ---------------------------------------------------------------------------
# Submission parsing (shared by online sealing/finalize and offline rescore)
# ---------------------------------------------------------------------------


def extract_json_object(text: Any) -> dict[str, Any] | None:
    """Extract the first JSON object from a model reply.

    The mock/real model is asked to answer with one JSON object.  This helper
    tolerates code fences and surrounding prose while rejecting non-object
    JSON values (arrays, scalars).
    """

    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped:
        return None
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    try:
        parsed = json.loads(stripped)
    except (ValueError, TypeError):
        parsed = None
    if isinstance(parsed, dict):
        return parsed
    decoder = json.JSONDecoder()
    for index, char in enumerate(stripped):
        if char != "{":
            continue
        try:
            candidate, _end = decoder.raw_decode(stripped[index:])
        except ValueError:
            continue
        if isinstance(candidate, dict):
            return candidate
    return None


def submission_from_trace_reply(
    reply: Any, scenario_id: str, stage: int
) -> dict[str, Any]:
    """Parse a public stage submission from a trace reply, with deterministic fallback."""

    parsed = extract_json_object(reply)
    if parsed is not None:
        return parsed
    return {
        "scenario_id": scenario_id,
        "stage": stage,
        "decisions": [],
        "parse_error": "no_json_object_found",
    }


def _assistant_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part["text"]
            for part in content
            if isinstance(part, Mapping) and isinstance(part.get("text"), str)
        )
    return ""


def extract_last_assistant_content(trace_record: Mapping[str, Any]) -> str:
    """Read the trace's final reply using the exact ``verifiers.v1.Trace.last_reply`` rule.

    ``root_reply`` takes precedence whenever it is a string.  Otherwise the
    first sampled assistant node found while walking ``nodes`` in reverse is
    authoritative: its text is returned immediately, even when it is empty, and
    earlier turns are never consulted as a fallback.
    """

    root_reply = trace_record.get("root_reply")
    if isinstance(root_reply, str):
        return root_reply.strip()
    nodes = trace_record.get("nodes")
    if isinstance(nodes, list):
        for node in reversed(nodes):
            if not isinstance(node, Mapping) or node.get("sampled") is not True:
                continue
            message = node.get("message")
            if not isinstance(message, Mapping) or message.get("role") != "assistant":
                continue
            return _assistant_content_text(message.get("content")).strip()
    return ""


def paths_overlap(path_a: Path | str, path_b: Path | str) -> bool:
    """Whether two paths are equal or one contains the other."""

    resolved_a = Path(path_a).resolve()
    resolved_b = Path(path_b).resolve()
    return (
        resolved_a == resolved_b
        or resolved_a in resolved_b.parents
        or resolved_b in resolved_a.parents
    )


def create_isolated_solver_tmp_dir(
    ledger_id: str,
    forbidden_roots: Sequence[Path | str] = (),
) -> Path:
    """Create a fresh solver TMPDIR unrelated to ledger/private-store trees.

    The candidate base must not itself overlap any forbidden root, so the
    created directory can never share an ancestor/descendant relationship (or
    even a parent directory) with privileged ledger or private scenario data.
    """

    forbidden = [Path(root).resolve() for root in forbidden_roots if root]
    candidates: list[str | None] = [None, "/tmp", "/var/tmp"]
    seen: set[Path] = set()
    for base in candidates:
        try:
            base_path = Path(tempfile.gettempdir() if base is None else base)
            resolved_base = base_path.resolve()
            if resolved_base in seen or not resolved_base.is_dir():
                continue
        except OSError:
            continue
        if any(resolved_base == root or root in resolved_base.parents for root in forbidden):
            continue
        seen.add(resolved_base)
        try:
            candidate = Path(
                tempfile.mkdtemp(prefix=f"recheck-solver-{ledger_id}-", dir=base)
            )
        except OSError:
            continue
        if not any(paths_overlap(candidate, root) for root in forbidden) and all(
            candidate.parent != root for root in forbidden
        ):
            return candidate
        shutil.rmtree(candidate, ignore_errors=True)
    raise RuntimeError("unable to create isolated solver temp directory")


def _trace_stage_from_record(trace_record: Mapping[str, Any]) -> int | None:
    task = trace_record.get("task")
    if not isinstance(task, Mapping):
        return None
    data = task.get("data")
    if not isinstance(data, Mapping):
        return None
    stage = data.get("stage")
    if isinstance(stage, bool) or not isinstance(stage, int):
        return None
    return stage


# ---------------------------------------------------------------------------
# Ledger receipt loading and public summaries
# ---------------------------------------------------------------------------


def _materials_receipt_from_event(event: Any) -> ToolReceipt | None:
    payload = event.payload
    if not isinstance(payload, Mapping):
        return None
    if payload.get("ledger_action") != "receipt_applied":
        return None
    receipt = payload.get("receipt")
    request_payload = payload.get("request_payload")
    if not isinstance(receipt, Mapping) or not isinstance(request_payload, Mapping):
        return None
    if receipt.get("tool_name") != TOOL_NAME or receipt.get("status") != "applied":
        return None
    query = request_payload.get("materials_query")
    if not isinstance(query, Mapping):
        return None
    budget = payload.get("budget")
    budget_initial = int(budget["initial"]) if isinstance(budget, Mapping) and "initial" in budget else 0
    budget_after = int(receipt.get("budget_remaining", 0))
    cost = int(receipt.get("cost", 0))
    if cost != 1 or budget_initial <= 0:
        return None
    seq = budget_initial - budget_after
    if seq < 1:
        return None
    return ToolReceipt(
        receipt_id=str(receipt["receipt_id"]),
        operation_id=str(receipt["operation_id"]),
        stage=2,
        seq=seq,
        tool_name=TOOL_NAME,
        instrument_id=str(query["instrument_id"]),
        status=str(query["status"]),
        version=query.get("version"),
        applicable_batches=tuple(query.get("applicable_batches") or ()),
        response_digest=str(query["response_digest"]),
        cost=cost,
        budget_after=budget_after,
        error_code=receipt.get("error_code"),
    )


def load_materials_receipts(
    ledger_root: Path | str, scope: tuple[str, str, str]
) -> list[ToolReceipt]:
    """Load immutable materials receipts from the P1.1 ledger state for a scope."""

    ledger = Ledger(Path(ledger_root))
    try:
        events = ledger.get_events(scope)
        table_receipts = {
            receipt.receipt_id: receipt
            for receipt in ledger.list_receipts(scope)
            if receipt.tool_name == TOOL_NAME and receipt.status == "applied"
        }
    finally:
        ledger.close()
    receipts: list[ToolReceipt] = []
    seen_ids: set[str] = set()
    for event in events:
        receipt = _materials_receipt_from_event(event)
        if receipt is None:
            continue
        if receipt.receipt_id in seen_ids:
            raise ReceiptIntegrityError(
                "duplicate_ledger_receipt", f"duplicate receipt id {receipt.receipt_id}"
            )
        seen_ids.add(receipt.receipt_id)
        if receipt.receipt_id not in table_receipts:
            raise ReceiptIntegrityError(
                "ledger_receipt_table_mismatch",
                f"event receipt {receipt.receipt_id} missing from receipts table",
            )
        receipts.append(receipt)
    if seen_ids != set(table_receipts):
        raise ReceiptIntegrityError(
            "ledger_receipt_table_mismatch",
            "receipts table has rows not represented by ledger events",
        )
    receipts.sort(key=lambda item: (item.seq, item.receipt_id))
    return receipts


def receipt_refs(receipts: Sequence[ToolReceipt]) -> list[dict[str, Any]]:
    """Public receipt references (no private answers or future revision data)."""

    refs: list[dict[str, Any]] = []
    for receipt in receipts:
        ref = receipt.to_dict()
        ref["receipt_fingerprint"] = canonical_hash(receipt.to_dict())
        refs.append(ref)
    return refs


def receipt_manifest_document(
    scenario_id: str, episode_id: str, receipts: Sequence[ToolReceipt]
) -> dict[str, Any]:
    return {
        "schema_version": RECEIPTS_MANIFEST_SCHEMA,
        "scenario_id": scenario_id,
        "episode_id": episode_id,
        "receipts": receipt_refs(receipts),
    }


def _coerce_manifest_receipts(
    document: Mapping[str, Any], *, scenario_id: str
) -> list[ToolReceipt]:
    if document.get("schema_version") != RECEIPTS_MANIFEST_SCHEMA:
        raise ReceiptIntegrityError("receipt_manifest_schema", "unexpected receipts manifest schema")
    if document.get("scenario_id") != scenario_id:
        raise ReceiptIntegrityError("receipt_manifest_scenario_mismatch", "manifest scenario_id mismatch")
    entries = document.get("receipts")
    if not isinstance(entries, list):
        raise ReceiptIntegrityError("receipt_manifest_malformed", "manifest receipts must be a list")
    receipts: list[ToolReceipt] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise ReceiptIntegrityError("receipt_manifest_malformed", "receipt entry must be an object")
        data = dict(entry)
        fingerprint = data.pop("receipt_fingerprint", None)
        if not isinstance(fingerprint, str) or canonical_hash(data) != fingerprint:
            raise ReceiptIntegrityError(
                "receipt_fingerprint_mismatch",
                "saved receipt content does not match its recorded fingerprint",
            )
        try:
            receipt = ToolReceipt(
                receipt_id=data["receipt_id"],
                operation_id=data["operation_id"],
                stage=data["stage"],
                seq=data["seq"],
                tool_name=data["tool_name"],
                instrument_id=data["instrument_id"],
                status=data["status"],
                version=data.get("version"),
                applicable_batches=tuple(data.get("applicable_batches") or ()),
                response_digest=data["response_digest"],
                cost=data["cost"],
                budget_after=data["budget_after"],
                error_code=data.get("error_code"),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ReceiptIntegrityError("receipt_manifest_malformed", str(exc)) from exc
        receipts.append(receipt)
    return receipts


def stage_public_summary(stage_grade: StageGrade | Mapping[str, Any]) -> dict[str, Any]:
    data = stage_grade.to_dict() if isinstance(stage_grade, StageGrade) else dict(stage_grade)
    keys = (
        "status",
        "excluded_from_model_error",
        "checker_error_count",
        "checker_error",
        "total_claims",
        "correct_count",
        "raw_score",
        "score",
        "raw_score_exact",
        "score_exact",
        "false_accept_count",
        "false_accept_cap_applied",
        "false_accept_cap",
        "tool_calls",
        "budget_spent",
        "redundant_queries",
    )
    return {key: data.get(key) for key in keys}


def build_public_recheck_info(
    *,
    scenario_id: str,
    trace_stage: int | None,
    ledger_id: str,
    ledger_scope: tuple[str, str, str],
    status: str,
    scorable: bool,
    reason: str | None,
    excluded_from_model_error: bool,
    reward: float | None,
    reward_exact: str | None,
    stage1: Mapping[str, Any] | None,
    stage2: Mapping[str, Any] | None,
    metrics: Mapping[str, Any],
    refs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build the public per-trace ``trace.info['recheck']`` document.

    Deliberately contains only opaque ids, public receipt references and public
    aggregate metrics/summaries — never expected answers, gold sets or private
    revision/canary data.
    """

    return {
        "schema_version": TRACE_INFO_SCHEMA,
        "scenario_id": scenario_id,
        "trace_stage": trace_stage,
        "ledger_id": ledger_id,
        "ledger_scope": list(ledger_scope),
        "status": status,
        "scorable": scorable,
        "reason": reason,
        "excluded_from_model_error": excluded_from_model_error,
        "reward": reward,
        "reward_exact": reward_exact,
        "stage1": dict(stage1) if stage1 is not None else None,
        "stage2": dict(stage2) if stage2 is not None else None,
        "metrics": dict(metrics),
        "receipt_refs": [dict(ref) for ref in refs],
    }


# ---------------------------------------------------------------------------
# Scorability classification (shared online/offline from public trace fields)
# ---------------------------------------------------------------------------


def classify_scorable(trace_summaries: Sequence[Mapping[str, Any]]) -> tuple[bool, str | None]:
    """Classify whether an episode's public traces can be graded.

    ``trace_summaries`` are mappings with ``stage``, ``ok`` and public ``errors``.
    The returned reason is derived only from public trace metadata so online
    finalization and cold-start rescoring reach the exact same verdict.
    """

    by_stage: dict[int, list[Mapping[str, Any]]] = {}
    for trace in trace_summaries:
        stage = trace.get("stage")
        if not isinstance(stage, int) or isinstance(stage, bool) or stage not in (1, 2):
            continue
        by_stage.setdefault(stage, []).append(trace)
    for stage in (1, 2):
        for trace in by_stage.get(stage, []):
            if trace.get("ok") is True:
                continue
            errors = trace.get("errors")
            error_type = "UnknownError"
            error_stage = None
            if isinstance(errors, list) and errors:
                last = errors[-1]
                if isinstance(last, Mapping):
                    if isinstance(last.get("type"), str) and last["type"]:
                        error_type = last["type"]
                    if isinstance(last.get("stage"), str) and last["stage"]:
                        error_stage = last["stage"]
            reason = f"trace_error:stage{stage}:{error_type}"
            if error_stage:
                reason = f"{reason}@{error_stage}"
            return False, reason
    if 1 not in by_stage:
        return False, "missing_stage:1"
    if 2 not in by_stage:
        return False, "missing_stage:2"
    return True, None


def trace_summary_from_verifiers_trace(trace: Any) -> dict[str, Any]:
    """Convert a live verifiers Trace object to the shared public summary."""

    data = trace.task.data
    stage = getattr(data, "stage", None)
    if isinstance(stage, bool) or not isinstance(stage, int):
        stage = None
    errors = []
    for error in getattr(trace, "errors", []) or []:
        errors.append(
            {
                "type": getattr(error, "type", None),
                "stage": getattr(error, "stage", None),
            }
        )
    return {"stage": stage, "ok": bool(getattr(trace, "ok", False)), "errors": errors}


def trace_summaries_from_episode_record(
    episode_record: Mapping[str, Any]
) -> list[dict[str, Any]]:
    traces = episode_record.get("traces")
    if not isinstance(traces, list):
        return []
    summaries: list[dict[str, Any]] = []
    for trace in traces:
        if not isinstance(trace, Mapping):
            continue
        summaries.append(
            {
                "stage": _trace_stage_from_record(trace),
                "ok": trace.get("ok") is True,
                "errors": [
                    {"type": err.get("type"), "stage": err.get("stage")}
                    for err in (trace.get("errors") or [])
                    if isinstance(err, Mapping)
                ],
            }
        )
    return summaries


# ---------------------------------------------------------------------------
# Export and cold-start rescoring
# ---------------------------------------------------------------------------


def _write_json_bytes(path: Path, payload: dict[str, Any]) -> tuple[bytes, str]:
    data = canonical_json_str(payload).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return data, hashlib.sha256(data).hexdigest()


def _copy_ledger_database(source_root: Path, destination: Path) -> str | None:
    """Copy a ledger sqlite database into the export directory.

    Uses sqlite3's backup API so WAL contents are included and the exported
    database is self-contained.
    """

    source_db = source_root / "ledger.sqlite3"
    if not source_db.is_file():
        return None
    destination.parent.mkdir(parents=True, exist_ok=True)
    source = sqlite3.connect(str(source_db))
    try:
        target = sqlite3.connect(str(destination))
        try:
            source.backup(target)
        finally:
            target.close()
    finally:
        source.close()
    return hashlib.sha256(destination.read_bytes()).hexdigest()


def export_episode_record(
    export_dir: Path | str,
    episode_record: Mapping[str, Any],
    *,
    scenario_id: str,
    episode_id: str,
    ledger_source_dir: Path | str | None,
    ledger_scope: tuple[str, str, str] | None,
) -> dict[str, Any]:
    """Export one public Episode record plus saved receipts and ledger copy.

    The public trace stays unchanged; receipt references are already in
    ``trace.info['recheck']``.  The exported JSONL line carries episode metadata,
    the public trace record, saved receipt manifest path/digest and ledger path.
    """

    out_dir = Path(export_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    source = Path(ledger_source_dir) if ledger_source_dir is not None else None
    receipts: list[ToolReceipt] = []
    if source is not None and (source / "ledger.sqlite3").is_file() and ledger_scope is not None:
        receipts = load_materials_receipts(source, ledger_scope)
    manifest_doc = receipt_manifest_document(scenario_id, episode_id, receipts)
    manifest_rel = Path("receipts") / f"{episode_id}.json"
    manifest_path = out_dir / manifest_rel
    _data, manifest_sha = _write_json_bytes(manifest_path, manifest_doc)

    ledger_rel: str | None = None
    ledger_sha: str | None = None
    if source is not None and (source / "ledger.sqlite3").is_file():
        ledger_rel_path = Path("ledgers") / episode_id / "ledger.sqlite3"
        ledger_sha = _copy_ledger_database(source, out_dir / ledger_rel_path)
        if ledger_sha is not None:
            ledger_rel = ledger_rel_path.as_posix()

    record = {
        "schema_version": TRACE_EXPORT_SCHEMA,
        "episode_id": episode_id,
        "scenario_id": scenario_id,
        "episode_meta": {
            "id": episode_record.get("id"),
            "attempt": episode_record.get("attempt"),
            "ok": episode_record.get("ok"),
            "env": episode_record.get("env"),
            "errors": episode_record.get("errors", []),
        },
        "episode": dict(episode_record),
        "receipts_manifest": manifest_rel.as_posix(),
        "receipts_manifest_sha256": manifest_sha,
        "ledger_path": ledger_rel,
        "ledger_path_sha256": ledger_sha,
        "ledger_scope": list(ledger_scope) if ledger_scope is not None else None,
    }
    traces_path = out_dir / "traces.jsonl"
    with traces_path.open("a", encoding="utf-8") as handle:
        handle.write(canonical_json_str(record))
        handle.write("\n")
    return record


def _read_manifest(
    export_dir: Path,
    record: Mapping[str, Any],
) -> list[ToolReceipt]:
    manifest_rel = record.get("receipts_manifest")
    scenario_id = record.get("scenario_id")
    if not isinstance(manifest_rel, str) or not isinstance(scenario_id, str):
        raise ReceiptIntegrityError("receipt_manifest_malformed", "record missing manifest/scenario id")
    manifest_path = (export_dir / manifest_rel).resolve()
    if export_dir.resolve() not in manifest_path.parents:
        raise ReceiptIntegrityError("receipt_manifest_path", "manifest path escapes export directory")
    if not manifest_path.is_file():
        raise ReceiptIntegrityError("receipts_missing", "saved receipts manifest file is missing")
    expected_sha = record.get("receipts_manifest_sha256")
    actual_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if not isinstance(expected_sha, str) or expected_sha != actual_sha:
        raise ReceiptIntegrityError(
            "receipt_manifest_sha256_mismatch",
            "saved receipts manifest file digest does not match exported metadata",
        )
    try:
        document = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReceiptIntegrityError("receipt_manifest_malformed", str(exc)) from exc
    if not isinstance(document, Mapping):
        raise ReceiptIntegrityError("receipt_manifest_malformed", "manifest is not an object")
    receipts = _coerce_manifest_receipts(document, scenario_id=scenario_id)
    # Cross-check the public receipt refs recorded in trace.info against the manifest.
    trace_ref_fingerprints: set[tuple[str, str]] = set()
    trace_refs_seen = False
    episode_record = record.get("episode")
    traces = episode_record.get("traces") if isinstance(episode_record, Mapping) else None
    if isinstance(traces, list):
        for trace in traces:
            info = trace.get("info") if isinstance(trace, Mapping) else None
            recheck = info.get("recheck") if isinstance(info, Mapping) else None
            if isinstance(recheck, Mapping) and isinstance(recheck.get("receipt_refs"), list):
                trace_refs_seen = True
                for ref in recheck["receipt_refs"]:
                    if (
                        isinstance(ref, Mapping)
                        and isinstance(ref.get("receipt_id"), str)
                        and isinstance(ref.get("receipt_fingerprint"), str)
                    ):
                        trace_ref_fingerprints.add(
                            (ref["receipt_id"], ref["receipt_fingerprint"])
                        )
    manifest_fingerprints = {
        (ref["receipt_id"], ref["receipt_fingerprint"])
        for ref in receipt_refs(receipts)
    }
    if trace_refs_seen and trace_ref_fingerprints != manifest_fingerprints:
        raise ReceiptIntegrityError(
            "receipt_ref_mismatch",
            "trace receipt references do not match saved receipt manifest",
        )
    # When an exported ledger copy is declared, it must be a complete, intact
    # copy strictly inside the export directory and agree with the manifest.
    ledger_rel = record.get("ledger_path")
    ledger_scope = record.get("ledger_scope")
    if ledger_rel is not None and ledger_rel != "":
        if not isinstance(ledger_rel, str):
            raise ReceiptIntegrityError(
                "ledger_copy_path", "exported ledger path must be a relative string"
            )
        export_root = export_dir.resolve()
        ledger_path = (export_dir / ledger_rel).resolve()
        if export_root not in ledger_path.parents:
            raise ReceiptIntegrityError(
                "ledger_copy_path", "exported ledger path escapes export directory"
            )
        if not ledger_path.is_file():
            raise ReceiptIntegrityError(
                "ledger_copy_missing", "exported ledger copy file is missing"
            )
        expected_ledger_sha = record.get("ledger_path_sha256")
        actual_ledger_sha = hashlib.sha256(ledger_path.read_bytes()).hexdigest()
        if (
            not isinstance(expected_ledger_sha, str)
            or not expected_ledger_sha
            or expected_ledger_sha != actual_ledger_sha
        ):
            raise ReceiptIntegrityError(
                "ledger_copy_sha256_mismatch",
                "exported ledger copy digest does not match exported metadata",
            )
        if not (
            isinstance(ledger_scope, list)
            and len(ledger_scope) == 3
            and all(isinstance(item, str) and item for item in ledger_scope)
        ):
            raise ReceiptIntegrityError(
                "ledger_scope_invalid",
                "exported ledger scope must be three non-empty strings",
            )
        ledger_root = ledger_path.parent
        try:
            ledger_receipts = load_materials_receipts(
                ledger_root, tuple(ledger_scope)  # type: ignore[arg-type]
            )
        except Exception as exc:  # noqa: BLE001 - integrity failure maps to detection
            raise ReceiptIntegrityError("ledger_copy_unreadable", str(exc)) from exc
        if receipt_refs(ledger_receipts) != receipt_refs(receipts):
            raise ReceiptIntegrityError(
                "ledger_receipts_mismatch",
                "exported ledger copy disagrees with saved receipt manifest",
            )
    return receipts


def _offline_error_result(
    episode_id: Any,
    scenario_id: Any,
    *,
    status: str,
    reason: str,
    detail: str = "",
    trace_summaries: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "episode_id": episode_id,
        "scenario_id": scenario_id,
        "scorable": False,
        "status": status,
        "reason": reason,
        "detail": detail,
        "excluded_from_model_error": True,
        "reward": None,
        "reward_exact": None,
        "stage1": None,
        "stage2": None,
        "metrics": {},
        "receipt_refs": [],
        "grade": None,
        "trace_summaries": list(trace_summaries or []),
        "trusted_old_reward": False,
    }


def rescore_export(
    export_dir: Path | str, private_store_root: Path | str
) -> list[dict[str, Any]]:
    """Cold-start rescore every record in ``export_dir/traces.jsonl``.

    Reads only the exported public trace records, saved receipts manifests (and
    ledger copies when present), and the private scenario library.  Trace-recorded
    old rewards are never trusted: if receipts are missing or tampered, the
    result is an explicit ``rescoring_error`` with no reward.
    """

    export_path = Path(export_dir)
    store = PrivateScenarioStore(private_store_root)
    traces_path = export_path / "traces.jsonl"
    if not traces_path.is_file():
        raise FileNotFoundError(f"missing exported traces file: {traces_path}")
    results: list[dict[str, Any]] = []
    # JSONL records are delimited strictly by the physical LF byte; only an
    # optional trailing CR is stripped.  str.splitlines() would also split on
    # Unicode line separators (U+2028, U+2029, U+0085) inside valid JSON strings.
    for raw_line in traces_path.read_bytes().split(b"\n"):
        if raw_line.endswith(b"\r"):
            raw_line = raw_line[:-1]
        if not raw_line.strip():
            continue
        line = raw_line.decode("utf-8")
        record = json.loads(line)
        episode_id = record.get("episode_id")
        scenario_id = record.get("scenario_id")
        episode_record = record.get("episode")
        if not isinstance(episode_record, Mapping):
            results.append(
                _offline_error_result(
                    episode_id,
                    scenario_id,
                    status="rescoring_error",
                    reason="episode_record_malformed",
                )
            )
            continue
        summaries = trace_summaries_from_episode_record(episode_record)
        scorable, unscorable_reason = classify_scorable(summaries)
        if not scorable:
            results.append(
                _offline_error_result(
                    episode_id,
                    scenario_id,
                    status="unscorable",
                    reason=unscorable_reason or "unscorable",
                    trace_summaries=summaries,
                )
            )
            continue
        try:
            receipts = _read_manifest(export_path, record)
        except ReceiptIntegrityError as exc:
            results.append(
                _offline_error_result(
                    episode_id,
                    scenario_id,
                    status="rescoring_error",
                    reason=exc.reason,
                    detail=str(exc),
                    trace_summaries=summaries,
                )
            )
            continue
        if not isinstance(scenario_id, str) or not store.exists(scenario_id):
            results.append(
                _offline_error_result(
                    episode_id,
                    scenario_id,
                    status="rescoring_error",
                    reason="private_scenario_missing",
                    trace_summaries=summaries,
                )
            )
            continue
        try:
            scenario = store.get_scenario(scenario_id)
        except Exception as exc:  # noqa: BLE001 - scenario load failure is a rescoring error
            results.append(
                _offline_error_result(
                    episode_id,
                    scenario_id,
                    status="rescoring_error",
                    reason="private_scenario_invalid",
                    detail=str(exc),
                    trace_summaries=summaries,
                )
            )
            continue
        traces = episode_record.get("traces")
        stage_replies: dict[int, str] = {}
        if isinstance(traces, list):
            for trace in traces:
                if not isinstance(trace, Mapping):
                    continue
                stage = _trace_stage_from_record(trace)
                if stage in (1, 2):
                    stage_replies[stage] = extract_last_assistant_content(trace)
        if 1 not in stage_replies or 2 not in stage_replies:
            results.append(
                _offline_error_result(
                    episode_id,
                    scenario_id,
                    status="unscorable",
                    reason="missing_stage:1" if 1 not in stage_replies else "missing_stage:2",
                    trace_summaries=summaries,
                )
            )
            continue
        stage1_sub = submission_from_trace_reply(stage_replies[1], scenario_id, 1)
        stage2_sub = submission_from_trace_reply(stage_replies[2], scenario_id, 2)
        grade = MaterialsGrader(scenario).grade_episode(stage1_sub, stage2_sub, receipts)
        grade_dict = grade.to_dict()
        refs = receipt_refs(receipts)
        results.append(
            {
                "episode_id": episode_id,
                "scenario_id": scenario_id,
                "scorable": True,
                "status": grade.status,
                "reason": None,
                "excluded_from_model_error": grade.excluded_from_model_error,
                "reward": grade.reward,
                "reward_exact": grade.reward_exact,
                "stage1": stage_public_summary(grade.stage1),
                "stage2": stage_public_summary(grade.stage2),
                "metrics": dict(grade.metrics),
                "receipt_refs": refs,
                "grade": grade_dict,
                "trace_summaries": summaries,
                "trusted_old_reward": False,
            }
        )
    return results


__all__ = [
    "PRIVATE_SCENARIO_SCHEMA",
    "RECEIPTS_MANIFEST_SCHEMA",
    "TRACE_EXPORT_SCHEMA",
    "TRACE_INFO_SCHEMA",
    "TOOL_NAME",
    "PrivateScenarioStore",
    "ReceiptIntegrityError",
    "build_public_recheck_info",
    "classify_scorable",
    "create_isolated_solver_tmp_dir",
    "export_episode_record",
    "extract_json_object",
    "extract_last_assistant_content",
    "load_materials_receipts",
    "paths_overlap",
    "receipt_manifest_document",
    "receipt_refs",
    "rescore_export",
    "stage_public_summary",
    "submission_from_trace_reply",
    "trace_summaries_from_episode_record",
    "trace_summary_from_verifiers_trace",
]
