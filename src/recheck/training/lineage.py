"""End-to-end training data lineage graph, revocation propagation and release gate.

Stored in SQLite WAL.  Nodes (all immutable except status transitions caused by
revocation):

* ``EvidenceNode``     evidence item -> raw event id / content hash
* ``TrajectoryNode``   trajectory -> evidence ids / raw event ids / receipts
* ``BatchNode``        training batch -> groups + trajectories + digests
* ``CheckpointNode``   checkpoint DAG node -> parent + batches + param digest

Invariant checks:
* only admitted groups may enter a batch; quarantined/un-admitted groups reject;
* already-revoked evidence rejects batch registration;
* checkpoint cycles and unknown parents/batches are rejected;
* frozen/revoked batches cannot be appended to any new checkpoint.

Revoking an upstream evidence item freezes every affected batch and marks both
directly-trained checkpoints and ALL transitive descendant checkpoints as
``blocked_tainted`` while leaving clean sibling branches eligible.  The hard
release gate returns ``RECHECK_E_LINEAGE_TAINTED`` with exact provenance back to
the revoked evidence and raw event ids.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import datetime as dt
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Iterable, Iterator, Mapping, Sequence

from recheck.protocol.canonical import (
    canonical_hash,
    canonical_json_str,
    format_utc_rfc3339,
    sha256_prefixed,
)
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode

_SHA256_PREFIX_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

ADMISSION_STATUSES = ("admitted", "quarantined")
EVIDENCE_STATUSES = ("active", "revoked")
BATCH_STATUSES = ("active", "frozen_revoked")
CHECKPOINT_RELEASE_STATUSES = ("eligible", "blocked_tainted")


def _now() -> str:
    return format_utc_rfc3339(dt.datetime.now(dt.timezone.utc))


def _validate_hash(value: Any, *, field_name: str) -> str:
    if isinstance(value, str):
        if _SHA256_PREFIX_RE.match(value):
            return value
        if _HEX64_RE.match(value):
            return f"sha256:{value}"
    raise ProtocolError(
        ProtocolErrorCode.INVALID_HASH_FORMAT,
        f"{field_name} must match sha256:<64 lowercase hex>",
        details={"field": field_name, "value": value},
    )


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProtocolError(
            ProtocolErrorCode.INVALID_VALUE,
            f"{field_name} must be a non-empty string",
            details={"field": field_name, "value": value},
        )
    return value


def _require_step(value: Any, field_name: str = "step") -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ProtocolError(
            ProtocolErrorCode.INVALID_VALUE,
            f"{field_name} must be a non-negative integer",
            details={"field": field_name, "value": value},
        )
    return value


def _normalize_str_tuple(value: Any, field_name: str, *, allow_empty: bool = False) -> tuple[str, ...]:
    if value is None:
        value = ()
    if isinstance(value, str) or not isinstance(value, Iterable):
        raise ProtocolError(
            ProtocolErrorCode.INVALID_VALUE,
            f"{field_name} must be a sequence of non-empty strings",
            details={"field": field_name},
        )
    items: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                f"{field_name} entries must be non-empty strings",
                details={"field": field_name, "value": item},
            )
        items.append(item)
    if not items and not allow_empty:
        raise ProtocolError(
            ProtocolErrorCode.INVALID_VALUE,
            f"{field_name} must not be empty",
            details={"field": field_name},
        )
    return tuple(sorted(set(items)))


# ---------------------------------------------------------------------------
# Node dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvidenceNode:
    evidence_id: str
    version: str
    raw_event_id: str
    content_hash: str
    domain: str
    status: str = "active"

    def __post_init__(self) -> None:
        if not isinstance(self.version, str):
            object.__setattr__(self, "version", str(self.version))

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "version": self.version,
            "raw_event_id": self.raw_event_id,
            "content_hash": self.content_hash,
            "domain": self.domain,
            "status": self.status,
        }


@dataclass(frozen=True)
class TrajectoryNode:
    trajectory_id: str
    group_id: str
    scenario_id: str
    family_id: str
    evidence_ids: tuple[str, ...] | Sequence[str]
    raw_event_ids: tuple[str, ...] | Sequence[str]
    receipt_hashes: tuple[str, ...] | Sequence[str]
    policy_version: str
    status: str = "active"

    def __post_init__(self) -> None:
        for attr in ("evidence_ids", "raw_event_ids", "receipt_hashes"):
            value = getattr(self, attr)
            if isinstance(value, str):
                continue
            try:
                object.__setattr__(self, attr, tuple(value))
            except TypeError:
                pass

    def to_dict(self) -> dict[str, Any]:
        return {
            "trajectory_id": self.trajectory_id,
            "group_id": self.group_id,
            "scenario_id": self.scenario_id,
            "family_id": self.family_id,
            "evidence_ids": list(self.evidence_ids),
            "raw_event_ids": list(self.raw_event_ids),
            "receipt_hashes": list(self.receipt_hashes),
            "policy_version": self.policy_version,
            "status": self.status,
        }


@dataclass(frozen=True)
class BatchNode:
    batch_id: str
    step: int
    group_ids: tuple[str, ...] | Sequence[str]
    trajectory_ids: tuple[str, ...] | Sequence[str]
    batch_digest: str
    config_digest: str
    lock_digest: str
    status: str = "active"

    def __post_init__(self) -> None:
        for attr in ("group_ids", "trajectory_ids"):
            value = getattr(self, attr)
            if isinstance(value, str):
                continue
            try:
                object.__setattr__(self, attr, tuple(value))
            except TypeError:
                pass

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "step": self.step,
            "group_ids": list(self.group_ids),
            "trajectory_ids": list(self.trajectory_ids),
            "batch_digest": self.batch_digest,
            "config_digest": self.config_digest,
            "lock_digest": self.lock_digest,
            "status": self.status,
        }


@dataclass(frozen=True)
class CheckpointNode:
    checkpoint_id: str
    parent_checkpoint_id: str | None
    batch_ids: tuple[str, ...] | Sequence[str]
    step: int
    param_digest: str
    release_status: str = "eligible"

    def __post_init__(self) -> None:
        value = self.batch_ids
        if not isinstance(value, str):
            try:
                object.__setattr__(self, "batch_ids", tuple(value))
            except TypeError:
                pass

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "parent_checkpoint_id": self.parent_checkpoint_id,
            "batch_ids": list(self.batch_ids),
            "step": self.step,
            "param_digest": self.param_digest,
            "release_status": self.release_status,
        }


@dataclass(frozen=True)
class RevocationImpact:
    evidence_id: str
    revocation_event_id: str
    reason: str
    affected_trajectories: tuple[str, ...]
    affected_groups: tuple[str, ...]
    affected_batches: tuple[str, ...]
    affected_checkpoints: tuple[str, ...]
    unaffected_batches: tuple[str, ...]
    unaffected_checkpoints: tuple[str, ...]
    clean_retrain_base_checkpoints: tuple[str, ...]
    affected_raw_event_ids: tuple[str, ...] = ()
    proved_clean_eligible_checkpoints: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "recheck.training.revocation_impact.v1",
            "evidence_id": self.evidence_id,
            "revocation_event_id": self.revocation_event_id,
            "reason": self.reason,
            "affected_trajectories": list(self.affected_trajectories),
            "affected_groups": list(self.affected_groups),
            "affected_batches": list(self.affected_batches),
            "affected_checkpoints": list(self.affected_checkpoints),
            "unaffected_batches": list(self.unaffected_batches),
            "unaffected_checkpoints": list(self.unaffected_checkpoints),
            "clean_retrain_base_checkpoints": list(self.clean_retrain_base_checkpoints),
            "affected_raw_event_ids": list(self.affected_raw_event_ids),
            "proved_clean_eligible_checkpoints": list(self.proved_clean_eligible_checkpoints),
        }


@dataclass(frozen=True)
class ReleaseVerdict:
    checkpoint_id: str
    release_allowed: bool
    status: str
    error_code: str | None
    tainted_evidence_ids: tuple[str, ...]
    tainted_batch_ids: tuple[str, ...]
    tainted_ancestor_checkpoints: tuple[str, ...]
    recommended_clean_base_checkpoint: str | None
    provenance: tuple[dict[str, Any], ...] = ()
    lineage_trace_digest: str | None = None
    verdict_digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "recheck.training.release_verdict.v1",
            "checkpoint_id": self.checkpoint_id,
            "release_allowed": self.release_allowed,
            "status": self.status,
            "error_code": self.error_code,
            "tainted_evidence_ids": list(self.tainted_evidence_ids),
            "tainted_batch_ids": list(self.tainted_batch_ids),
            "tainted_ancestor_checkpoints": list(self.tainted_ancestor_checkpoints),
            "recommended_clean_base_checkpoint": self.recommended_clean_base_checkpoint,
            "provenance": [dict(item) for item in self.provenance],
            "lineage_trace_digest": self.lineage_trace_digest,
            "verdict_digest": self.verdict_digest,
        }


def compute_batch_digest(
    *,
    step: int,
    group_ids: Sequence[str],
    trajectory_ids: Sequence[str],
    config_digest: str,
    lock_digest: str,
) -> str:
    """Canonical digest helper for batch nodes."""
    body = {
        "step": step,
        "group_ids": sorted(group_ids),
        "trajectory_ids": sorted(trajectory_ids),
        "config_digest": config_digest,
        "lock_digest": lock_digest,
    }
    return canonical_hash(body)


# ---------------------------------------------------------------------------
# SQLite WAL store
# ---------------------------------------------------------------------------

SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS schema_meta (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS evidence_nodes (
        evidence_id TEXT PRIMARY KEY,
        version TEXT NOT NULL,
        raw_event_id TEXT NOT NULL,
        content_hash TEXT NOT NULL,
        domain TEXT NOT NULL,
        status TEXT NOT NULL,
        payload_json TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS trajectory_nodes (
        trajectory_id TEXT PRIMARY KEY,
        group_id TEXT NOT NULL,
        scenario_id TEXT NOT NULL,
        family_id TEXT NOT NULL,
        evidence_ids_json TEXT NOT NULL,
        raw_event_ids_json TEXT NOT NULL,
        receipt_hashes_json TEXT NOT NULL,
        policy_version TEXT NOT NULL,
        status TEXT NOT NULL,
        payload_json TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS batch_nodes (
        batch_id TEXT PRIMARY KEY,
        step INTEGER NOT NULL,
        group_ids_json TEXT NOT NULL,
        trajectory_ids_json TEXT NOT NULL,
        batch_digest TEXT NOT NULL,
        config_digest TEXT NOT NULL,
        lock_digest TEXT NOT NULL,
        status TEXT NOT NULL,
        payload_json TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS checkpoint_nodes (
        checkpoint_id TEXT PRIMARY KEY,
        parent_checkpoint_id TEXT,
        batch_ids_json TEXT NOT NULL,
        step INTEGER NOT NULL,
        param_digest TEXT NOT NULL,
        release_status TEXT NOT NULL,
        payload_json TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS admission_groups (
        group_id TEXT PRIMARY KEY,
        status TEXT NOT NULL,
        family_id TEXT,
        decision_digest TEXT,
        payload_json TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS revocations (
        revocation_event_id TEXT PRIMARY KEY,
        evidence_id TEXT NOT NULL,
        reason TEXT NOT NULL,
        impact_json TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_trajectory_group ON trajectory_nodes (group_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_checkpoint_parent ON checkpoint_nodes (parent_checkpoint_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_revocation_evidence ON revocations (evidence_id)
    """,
)


class TrainingLineageStore:
    """SQLite WAL canonical content-hashed training lineage store."""

    SCHEMA_VERSION = "recheck.training.lineage_store.v1"

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), isolation_level=None, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        with self._tx():
            for statement in SCHEMA_STATEMENTS:
                self._conn.execute(statement)
            self._conn.execute(
                "INSERT OR IGNORE INTO schema_meta (key, value) VALUES (?, ?)",
                ("schema_version", self.SCHEMA_VERSION),
            )
        self._revocation_cache: dict[str, RevocationImpact] = {}

    @contextmanager
    def _tx(self) -> Iterator[None]:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield
            self._conn.execute("COMMIT")
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise

    def close(self) -> None:
        try:
            self._conn.close()
        except sqlite3.Error:
            pass

    def __enter__(self) -> "TrainingLineageStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- row conversion -----------------------------------------------------

    @staticmethod
    def _row_to_evidence(row: sqlite3.Row) -> EvidenceNode:
        return EvidenceNode(
            evidence_id=row["evidence_id"],
            version=row["version"],
            raw_event_id=row["raw_event_id"],
            content_hash=row["content_hash"],
            domain=row["domain"],
            status=row["status"],
        )

    @staticmethod
    def _row_to_trajectory(row: sqlite3.Row) -> TrajectoryNode:
        return TrajectoryNode(
            trajectory_id=row["trajectory_id"],
            group_id=row["group_id"],
            scenario_id=row["scenario_id"],
            family_id=row["family_id"],
            evidence_ids=tuple(json.loads(row["evidence_ids_json"])),
            raw_event_ids=tuple(json.loads(row["raw_event_ids_json"])),
            receipt_hashes=tuple(json.loads(row["receipt_hashes_json"])),
            policy_version=row["policy_version"],
            status=row["status"],
        )

    @staticmethod
    def _row_to_batch(row: sqlite3.Row) -> BatchNode:
        return BatchNode(
            batch_id=row["batch_id"],
            step=int(row["step"]),
            group_ids=tuple(json.loads(row["group_ids_json"])),
            trajectory_ids=tuple(json.loads(row["trajectory_ids_json"])),
            batch_digest=row["batch_digest"],
            config_digest=row["config_digest"],
            lock_digest=row["lock_digest"],
            status=row["status"],
        )

    @staticmethod
    def _row_to_checkpoint(row: sqlite3.Row) -> CheckpointNode:
        return CheckpointNode(
            checkpoint_id=row["checkpoint_id"],
            parent_checkpoint_id=row["parent_checkpoint_id"],
            batch_ids=tuple(json.loads(row["batch_ids_json"])),
            step=int(row["step"]),
            param_digest=row["param_digest"],
            release_status=row["release_status"],
        )

    # -- admission status recording ----------------------------------------

    def record_admission_decision(self, decision: Any) -> dict[str, Any]:
        """Persist an admitted/quarantined group decision for batch gating."""
        if isinstance(decision, Mapping):
            group_id = decision.get("group_id")
            admitted = decision.get("admitted")
            family_id = decision.get("family_id")
            digest = decision.get("decision_digest")
            payload = dict(decision)
        else:
            group_id = getattr(decision, "group_id", None)
            admitted = getattr(decision, "admitted", None)
            family_id = getattr(decision, "family_id", None)
            digest = getattr(decision, "decision_digest", None)
            payload = decision.to_dict() if hasattr(decision, "to_dict") else {}
        group_id = _require_non_empty_str(group_id, "decision.group_id")
        if not isinstance(admitted, bool):
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                "admission decision admitted must be bool",
            )
        status = "admitted" if admitted else "quarantined"
        digest_norm = digest if isinstance(digest, str) and digest else None
        with self._tx():
            row = self._conn.execute(
                "SELECT * FROM admission_groups WHERE group_id = ?", (group_id,)
            ).fetchone()
            if row is not None:
                if row["status"] == status and row["decision_digest"] == digest_norm:
                    return json.loads(row["payload_json"])
                raise ProtocolError(
                    ProtocolErrorCode.LINEAGE_CONFLICT,
                    f"conflicting admission status for group {group_id!r}: "
                    f"{row['status']} vs {status}",
                    details={"group_id": group_id, "existing": row["status"], "new": status},
                )
            self._conn.execute(
                "INSERT INTO admission_groups "
                "(group_id, status, family_id, decision_digest, payload_json, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    group_id,
                    status,
                    family_id,
                    digest_norm,
                    canonical_json_str(payload),
                    _now(),
                ),
            )
        return payload

    def record_admission_report(self, report: Any) -> int:
        decisions = getattr(report, "decisions", report)
        count = 0
        for decision in decisions:
            self.record_admission_decision(decision)
            count += 1
        return count

    def get_admission_status(self, group_id: str) -> str | None:
        row = self._conn.execute(
            "SELECT status FROM admission_groups WHERE group_id = ?", (group_id,)
        ).fetchone()
        return row["status"] if row is not None else None

    # -- registration -------------------------------------------------------

    def register_evidence(self, node: EvidenceNode) -> EvidenceNode:
        if not isinstance(node, EvidenceNode):
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                "register_evidence requires an EvidenceNode",
            )
        evidence_id = _require_non_empty_str(node.evidence_id, "evidence_id")
        version = _require_non_empty_str(node.version, "version")
        raw_event_id = _require_non_empty_str(node.raw_event_id, "raw_event_id")
        content_hash = _validate_hash(node.content_hash, field_name="content_hash")
        domain = _require_non_empty_str(node.domain, "domain")
        if node.status not in EVIDENCE_STATUSES:
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                f"evidence status must be one of {EVIDENCE_STATUSES}",
                details={"status": node.status},
            )
        normalized = EvidenceNode(
            evidence_id=evidence_id,
            version=version,
            raw_event_id=raw_event_id,
            content_hash=content_hash,
            domain=domain,
            status=node.status,
        )
        with self._tx():
            row = self._conn.execute(
                "SELECT * FROM evidence_nodes WHERE evidence_id = ?", (evidence_id,)
            ).fetchone()
            if row is not None:
                existing = self._row_to_evidence(row)
                if existing == normalized:
                    return existing
                raise ProtocolError(
                    ProtocolErrorCode.LINEAGE_CONFLICT,
                    f"evidence {evidence_id!r} already registered with different content",
                    details={"evidence_id": evidence_id},
                )
            self._conn.execute(
                "INSERT INTO evidence_nodes "
                "(evidence_id, version, raw_event_id, content_hash, domain, status, "
                "payload_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    evidence_id,
                    version,
                    raw_event_id,
                    content_hash,
                    domain,
                    node.status,
                    canonical_json_str(normalized.to_dict()),
                    _now(),
                ),
            )
        return normalized

    def register_trajectory(self, node: TrajectoryNode) -> TrajectoryNode:
        if not isinstance(node, TrajectoryNode):
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                "register_trajectory requires a TrajectoryNode",
            )
        trajectory_id = _require_non_empty_str(node.trajectory_id, "trajectory_id")
        group_id = _require_non_empty_str(node.group_id, "group_id")
        scenario_id = _require_non_empty_str(node.scenario_id, "scenario_id")
        family_id = _require_non_empty_str(node.family_id, "family_id")
        policy_version = _require_non_empty_str(node.policy_version, "policy_version")
        evidence_ids = _normalize_str_tuple(node.evidence_ids, "evidence_ids")
        raw_event_ids = _normalize_str_tuple(node.raw_event_ids, "raw_event_ids")
        receipt_hashes_raw = _normalize_str_tuple(
            node.receipt_hashes, "receipt_hashes", allow_empty=True
        )
        receipt_hashes = tuple(
            _validate_hash(value, field_name="receipt_hashes") for value in receipt_hashes_raw
        )
        normalized = TrajectoryNode(
            trajectory_id=trajectory_id,
            group_id=group_id,
            scenario_id=scenario_id,
            family_id=family_id,
            evidence_ids=evidence_ids,
            raw_event_ids=raw_event_ids,
            receipt_hashes=receipt_hashes,
            policy_version=policy_version,
            status=node.status if node.status in ("active",) else "active",
        )
        with self._tx():
            missing = []
            for evidence_id in evidence_ids:
                ev_row = self._conn.execute(
                    "SELECT evidence_id FROM evidence_nodes WHERE evidence_id = ?",
                    (evidence_id,),
                ).fetchone()
                if ev_row is None:
                    missing.append(evidence_id)
            if missing:
                raise ProtocolError(
                    ProtocolErrorCode.LINEAGE_UNKNOWN_NODE,
                    f"trajectory {trajectory_id!r} references unknown evidence: {missing}",
                    details={"trajectory_id": trajectory_id, "missing_evidence_ids": missing},
                )
            row = self._conn.execute(
                "SELECT * FROM trajectory_nodes WHERE trajectory_id = ?", (trajectory_id,)
            ).fetchone()
            if row is not None:
                existing = self._row_to_trajectory(row)
                if existing == normalized:
                    return existing
                raise ProtocolError(
                    ProtocolErrorCode.LINEAGE_CONFLICT,
                    f"trajectory {trajectory_id!r} already registered with different content",
                    details={"trajectory_id": trajectory_id},
                )
            self._conn.execute(
                "INSERT INTO trajectory_nodes "
                "(trajectory_id, group_id, scenario_id, family_id, evidence_ids_json, "
                "raw_event_ids_json, receipt_hashes_json, policy_version, status, "
                "payload_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    trajectory_id,
                    group_id,
                    scenario_id,
                    family_id,
                    canonical_json_str(list(evidence_ids)),
                    canonical_json_str(list(raw_event_ids)),
                    canonical_json_str(list(receipt_hashes)),
                    policy_version,
                    normalized.status,
                    canonical_json_str(normalized.to_dict()),
                    _now(),
                ),
            )
        return normalized

    def register_batch(
        self,
        batch: BatchNode,
        *,
        admitted_groups: Iterable[str] | None = None,
        quarantined_groups: Iterable[str] | None = None,
        require_admission_record: bool = True,
        admission_report: Any | None = None,
    ) -> BatchNode:
        if not isinstance(batch, BatchNode):
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                "register_batch requires a BatchNode",
            )
        if admission_report is not None:
            self.record_admission_report(admission_report)
        batch_id = _require_non_empty_str(batch.batch_id, "batch_id")
        step = _require_step(batch.step)
        group_ids = _normalize_str_tuple(batch.group_ids, "group_ids")
        trajectory_ids = _normalize_str_tuple(batch.trajectory_ids, "trajectory_ids")
        batch_digest = _validate_hash(batch.batch_digest, field_name="batch_digest")
        config_digest = _validate_hash(batch.config_digest, field_name="config_digest")
        lock_digest = _validate_hash(batch.lock_digest, field_name="lock_digest")
        if batch.status not in BATCH_STATUSES:
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                f"batch status must be one of {BATCH_STATUSES}",
            )
        normalized = BatchNode(
            batch_id=batch_id,
            step=step,
            group_ids=group_ids,
            trajectory_ids=trajectory_ids,
            batch_digest=batch_digest,
            config_digest=config_digest,
            lock_digest=lock_digest,
            status=batch.status,
        )

        explicit_admitted = set(admitted_groups or ())
        explicit_quarantined = set(quarantined_groups or ())
        for group_id in explicit_admitted | explicit_quarantined:
            _require_non_empty_str(group_id, "group_id")
        overlap = explicit_admitted & explicit_quarantined
        if overlap:
            raise ProtocolError(
                ProtocolErrorCode.LINEAGE_CONFLICT,
                f"groups cannot be both admitted and quarantined: {sorted(overlap)}",
            )

        with self._tx():
            # 1. Admission gating (explicit or persisted decisions).
            if explicit_admitted or explicit_quarantined:
                for group_id in explicit_quarantined:
                    row = self._conn.execute(
                        "SELECT status FROM admission_groups WHERE group_id = ?",
                        (group_id,),
                    ).fetchone()
                    if row is not None and row["status"] == "admitted":
                        raise ProtocolError(
                            ProtocolErrorCode.LINEAGE_CONFLICT,
                            f"group {group_id!r} was previously admitted; cannot mark quarantined",
                        )
                    if row is None:
                        self._conn.execute(
                            "INSERT INTO admission_groups "
                            "(group_id, status, family_id, decision_digest, payload_json, updated_at) "
                            "VALUES (?, ?, ?, ?, ?, ?)",
                            (
                                group_id,
                                "quarantined",
                                None,
                                None,
                                canonical_json_str(
                                    {"group_id": group_id, "admitted": False, "explicit": True}
                                ),
                                _now(),
                            ),
                        )
                for group_id in explicit_admitted:
                    row = self._conn.execute(
                        "SELECT status FROM admission_groups WHERE group_id = ?",
                        (group_id,),
                    ).fetchone()
                    if row is not None and row["status"] == "quarantined":
                        raise ProtocolError(
                            ProtocolErrorCode.LINEAGE_BATCH_REJECTED,
                            f"batch contains quarantined group {group_id!r}",
                            details={"group_id": group_id},
                        )
                    if row is None:
                        self._conn.execute(
                            "INSERT INTO admission_groups "
                            "(group_id, status, family_id, decision_digest, payload_json, updated_at) "
                            "VALUES (?, ?, ?, ?, ?, ?)",
                            (
                                group_id,
                                "admitted",
                                None,
                                None,
                                canonical_json_str(
                                    {"group_id": group_id, "admitted": True, "explicit": True}
                                ),
                                _now(),
                            ),
                        )

            quarantined_in_batch: list[str] = []
            unadmitted_in_batch: list[str] = []
            for group_id in group_ids:
                if group_id in explicit_quarantined:
                    quarantined_in_batch.append(group_id)
                    continue
                row = self._conn.execute(
                    "SELECT status FROM admission_groups WHERE group_id = ?", (group_id,)
                ).fetchone()
                if row is None:
                    if require_admission_record and group_id not in explicit_admitted:
                        unadmitted_in_batch.append(group_id)
                elif row["status"] == "quarantined":
                    quarantined_in_batch.append(group_id)
            if quarantined_in_batch:
                raise ProtocolError(
                    ProtocolErrorCode.LINEAGE_BATCH_REJECTED,
                    f"batch {batch_id!r} contains quarantined group(s): "
                    f"{sorted(set(quarantined_in_batch))}",
                    details={"quarantined_groups": sorted(set(quarantined_in_batch))},
                )
            if unadmitted_in_batch:
                raise ProtocolError(
                    ProtocolErrorCode.LINEAGE_BATCH_REJECTED,
                    f"batch {batch_id!r} contains un-admitted group(s): "
                    f"{sorted(set(unadmitted_in_batch))}",
                    details={"unadmitted_groups": sorted(set(unadmitted_in_batch))},
                )

            # 2. Trajectory existence / group consistency.
            missing_trajectories: list[str] = []
            revoked_evidence: set[str] = set()
            trajectory_rows: list[TrajectoryNode] = []
            for trajectory_id in trajectory_ids:
                row = self._conn.execute(
                    "SELECT * FROM trajectory_nodes WHERE trajectory_id = ?", (trajectory_id,)
                ).fetchone()
                if row is None:
                    missing_trajectories.append(trajectory_id)
                    continue
                trajectory = self._row_to_trajectory(row)
                if trajectory.group_id not in group_ids:
                    raise ProtocolError(
                        ProtocolErrorCode.LINEAGE_BATCH_REJECTED,
                        f"trajectory {trajectory_id!r} belongs to group "
                        f"{trajectory.group_id!r} not listed in batch group_ids",
                        details={
                            "trajectory_id": trajectory_id,
                            "trajectory_group_id": trajectory.group_id,
                        },
                    )
                trajectory_rows.append(trajectory)
                for evidence_id in trajectory.evidence_ids:
                    ev_row = self._conn.execute(
                        "SELECT status FROM evidence_nodes WHERE evidence_id = ?",
                        (evidence_id,),
                    ).fetchone()
                    if ev_row is None:
                        missing_trajectories.append(evidence_id)
                        continue
                    if ev_row["status"] != "active":
                        revoked_evidence.add(evidence_id)
            if missing_trajectories:
                raise ProtocolError(
                    ProtocolErrorCode.LINEAGE_UNKNOWN_NODE,
                    f"batch {batch_id!r} references unknown nodes: {sorted(set(missing_trajectories))}",
                    details={"missing_nodes": sorted(set(missing_trajectories))},
                )
            if revoked_evidence:
                raise ProtocolError(
                    ProtocolErrorCode.LINEAGE_BATCH_REJECTED,
                    f"batch {batch_id!r} contains already-revoked evidence: "
                    f"{sorted(revoked_evidence)}",
                    details={"revoked_evidence_ids": sorted(revoked_evidence)},
                )

            # 3. Idempotency / conflict.
            row = self._conn.execute(
                "SELECT * FROM batch_nodes WHERE batch_id = ?", (batch_id,)
            ).fetchone()
            if row is not None:
                existing = self._row_to_batch(row)
                comparable_existing = BatchNode(
                    batch_id=existing.batch_id,
                    step=existing.step,
                    group_ids=existing.group_ids,
                    trajectory_ids=existing.trajectory_ids,
                    batch_digest=existing.batch_digest,
                    config_digest=existing.config_digest,
                    lock_digest=existing.lock_digest,
                    status=normalized.status,
                )
                if comparable_existing == normalized:
                    return existing
                raise ProtocolError(
                    ProtocolErrorCode.LINEAGE_CONFLICT,
                    f"batch {batch_id!r} already registered with different content",
                    details={"batch_id": batch_id},
                )

            self._conn.execute(
                "INSERT INTO batch_nodes "
                "(batch_id, step, group_ids_json, trajectory_ids_json, batch_digest, "
                "config_digest, lock_digest, status, payload_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    batch_id,
                    step,
                    canonical_json_str(list(group_ids)),
                    canonical_json_str(list(trajectory_ids)),
                    batch_digest,
                    config_digest,
                    lock_digest,
                    normalized.status,
                    canonical_json_str(normalized.to_dict()),
                    _now(),
                ),
            )
        return normalized

    def register_checkpoint(self, checkpoint: CheckpointNode) -> CheckpointNode:
        if not isinstance(checkpoint, CheckpointNode):
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                "register_checkpoint requires a CheckpointNode",
            )
        checkpoint_id = _require_non_empty_str(checkpoint.checkpoint_id, "checkpoint_id")
        parent = checkpoint.parent_checkpoint_id
        if parent is not None:
            parent = _require_non_empty_str(parent, "parent_checkpoint_id")
        batch_ids = _normalize_str_tuple(checkpoint.batch_ids, "batch_ids", allow_empty=True)
        step = _require_step(checkpoint.step)
        param_digest = _validate_hash(checkpoint.param_digest, field_name="param_digest")

        with self._tx():
            if parent is not None and parent == checkpoint_id:
                raise ProtocolError(
                    ProtocolErrorCode.LINEAGE_CYCLE,
                    f"checkpoint {checkpoint_id!r} cannot be its own parent",
                    details={"checkpoint_id": checkpoint_id},
                )
            # Ancestor traversal + cycle check.
            if parent is not None:
                walk: str | None = parent
                seen: set[str] = set()
                while walk is not None:
                    if walk == checkpoint_id:
                        raise ProtocolError(
                            ProtocolErrorCode.LINEAGE_CYCLE,
                            f"checkpoint DAG cycle detected introducing edge "
                            f"{parent!r} -> {checkpoint_id!r}",
                            details={"checkpoint_id": checkpoint_id, "parent_checkpoint_id": parent},
                        )
                    if walk in seen:
                        raise ProtocolError(
                            ProtocolErrorCode.LINEAGE_CYCLE,
                            f"existing checkpoint graph cycle detected at {walk!r}",
                            details={"checkpoint_id": checkpoint_id},
                        )
                    seen.add(walk)
                    row = self._conn.execute(
                        "SELECT parent_checkpoint_id FROM checkpoint_nodes WHERE checkpoint_id = ?",
                        (walk,),
                    ).fetchone()
                    if row is None:
                        raise ProtocolError(
                            ProtocolErrorCode.LINEAGE_UNKNOWN_NODE,
                            f"unknown parent checkpoint {walk!r}",
                            details={"parent_checkpoint_id": walk},
                        )
                    walk = row["parent_checkpoint_id"]

            # Idempotent re-registration of an existing unchanged checkpoint
            # returns its current (possibly tainted) persisted state even if its
            # batches have since been frozen by revocation.
            existing_row = self._conn.execute(
                "SELECT * FROM checkpoint_nodes WHERE checkpoint_id = ?", (checkpoint_id,)
            ).fetchone()
            if existing_row is not None:
                existing = self._row_to_checkpoint(existing_row)
                if (
                    existing.parent_checkpoint_id == parent
                    and existing.batch_ids == batch_ids
                    and existing.step == step
                    and existing.param_digest == param_digest
                ):
                    return existing
                raise ProtocolError(
                    ProtocolErrorCode.LINEAGE_CONFLICT,
                    f"checkpoint {checkpoint_id!r} already registered with different content",
                    details={"checkpoint_id": checkpoint_id},
                )

            # Batch existence / frozen check.
            frozen_batches: list[str] = []
            missing_batches: list[str] = []
            tainted = False
            for batch_id in batch_ids:
                row = self._conn.execute(
                    "SELECT * FROM batch_nodes WHERE batch_id = ?", (batch_id,)
                ).fetchone()
                if row is None:
                    missing_batches.append(batch_id)
                    continue
                batch = self._row_to_batch(row)
                if batch.status != "active":
                    frozen_batches.append(batch_id)
                    tainted = True
                    continue
                for trajectory_id in batch.trajectory_ids:
                    trow = self._conn.execute(
                        "SELECT * FROM trajectory_nodes WHERE trajectory_id = ?",
                        (trajectory_id,),
                    ).fetchone()
                    if trow is None:
                        missing_batches.append(trajectory_id)
                        continue
                    trajectory = self._row_to_trajectory(trow)
                    for evidence_id in trajectory.evidence_ids:
                        erow = self._conn.execute(
                            "SELECT status FROM evidence_nodes WHERE evidence_id = ?",
                            (evidence_id,),
                        ).fetchone()
                        if erow is None:
                            missing_batches.append(evidence_id)
                        elif erow["status"] != "active":
                            tainted = True
            if missing_batches:
                raise ProtocolError(
                    ProtocolErrorCode.LINEAGE_UNKNOWN_NODE,
                    f"checkpoint {checkpoint_id!r} references unknown batches/nodes: "
                    f"{sorted(set(missing_batches))}",
                    details={"missing": sorted(set(missing_batches))},
                )
            if frozen_batches:
                raise ProtocolError(
                    ProtocolErrorCode.LINEAGE_BATCH_FROZEN,
                    f"checkpoint {checkpoint_id!r} cannot append frozen/revoked batch(es): "
                    f"{sorted(frozen_batches)}",
                    details={"frozen_batch_ids": sorted(frozen_batches)},
                )
            if tainted:
                raise ProtocolError(
                    ProtocolErrorCode.LINEAGE_BATCH_FROZEN,
                    f"checkpoint {checkpoint_id!r} cannot append batch referencing revoked evidence",
                    details={"checkpoint_id": checkpoint_id},
                )

            parent_status: str | None = None
            if parent is not None:
                prow = self._conn.execute(
                    "SELECT release_status FROM checkpoint_nodes WHERE checkpoint_id = ?",
                    (parent,),
                ).fetchone()
                assert prow is not None
                parent_status = prow["release_status"]
            computed_status = (
                "blocked_tainted"
                if tainted or parent_status == "blocked_tainted"
                else "eligible"
            )
            normalized = CheckpointNode(
                checkpoint_id=checkpoint_id,
                parent_checkpoint_id=parent,
                batch_ids=batch_ids,
                step=step,
                param_digest=param_digest,
                release_status=computed_status,
            )

            self._conn.execute(
                "INSERT INTO checkpoint_nodes "
                "(checkpoint_id, parent_checkpoint_id, batch_ids_json, step, param_digest, "
                "release_status, payload_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    checkpoint_id,
                    parent,
                    canonical_json_str(list(batch_ids)),
                    step,
                    param_digest,
                    computed_status,
                    canonical_json_str(normalized.to_dict()),
                    _now(),
                ),
            )
        return normalized

    # -- getters ------------------------------------------------------------

    def get_evidence(self, evidence_id: str) -> EvidenceNode | None:
        row = self._conn.execute(
            "SELECT * FROM evidence_nodes WHERE evidence_id = ?", (evidence_id,)
        ).fetchone()
        return self._row_to_evidence(row) if row is not None else None

    def get_trajectory(self, trajectory_id: str) -> TrajectoryNode | None:
        row = self._conn.execute(
            "SELECT * FROM trajectory_nodes WHERE trajectory_id = ?", (trajectory_id,)
        ).fetchone()
        return self._row_to_trajectory(row) if row is not None else None

    def get_batch(self, batch_id: str) -> BatchNode | None:
        row = self._conn.execute(
            "SELECT * FROM batch_nodes WHERE batch_id = ?", (batch_id,)
        ).fetchone()
        return self._row_to_batch(row) if row is not None else None

    def get_checkpoint(self, checkpoint_id: str) -> CheckpointNode | None:
        row = self._conn.execute(
            "SELECT * FROM checkpoint_nodes WHERE checkpoint_id = ?", (checkpoint_id,)
        ).fetchone()
        return self._row_to_checkpoint(row) if row is not None else None

    def _all_evidence(self) -> list[EvidenceNode]:
        rows = self._conn.execute(
            "SELECT * FROM evidence_nodes ORDER BY evidence_id"
        ).fetchall()
        return [self._row_to_evidence(row) for row in rows]

    def _all_trajectories(self) -> list[TrajectoryNode]:
        rows = self._conn.execute(
            "SELECT * FROM trajectory_nodes ORDER BY trajectory_id"
        ).fetchall()
        return [self._row_to_trajectory(row) for row in rows]

    def _all_batches(self) -> list[BatchNode]:
        rows = self._conn.execute(
            "SELECT * FROM batch_nodes ORDER BY step, batch_id"
        ).fetchall()
        return [self._row_to_batch(row) for row in rows]

    def _all_checkpoints(self) -> list[CheckpointNode]:
        rows = self._conn.execute(
            "SELECT * FROM checkpoint_nodes ORDER BY step, checkpoint_id"
        ).fetchall()
        return [self._row_to_checkpoint(row) for row in rows]

    # -- backward tracing ---------------------------------------------------

    def _trajectory_evidence_items(self, trajectory: TrajectoryNode) -> list[EvidenceNode]:
        items: list[EvidenceNode] = []
        for evidence_id in trajectory.evidence_ids:
            row = self._conn.execute(
                "SELECT * FROM evidence_nodes WHERE evidence_id = ?", (evidence_id,)
            ).fetchone()
            if row is not None:
                items.append(self._row_to_evidence(row))
        return items

    def trace_batch_to_raw_events(self, batch_id: str) -> dict[str, Any]:
        batch = self.get_batch(batch_id)
        if batch is None:
            raise ProtocolError(
                ProtocolErrorCode.LINEAGE_UNKNOWN_NODE,
                f"unknown batch {batch_id!r}",
                details={"batch_id": batch_id},
            )
        batch_trajectories: list[TrajectoryNode] = []
        for trajectory_id in batch.trajectory_ids:
            trajectory = self.get_trajectory(trajectory_id)
            if trajectory is None:
                raise ProtocolError(
                    ProtocolErrorCode.LINEAGE_UNKNOWN_NODE,
                    f"batch {batch_id!r} references unknown trajectory {trajectory_id!r}",
                )
            batch_trajectories.append(trajectory)
        batch_trajectories.sort(key=lambda t: t.trajectory_id)
        group_ids = sorted(set(batch.group_ids) | {t.group_id for t in batch_trajectories})
        evidence_by_id: dict[str, EvidenceNode] = {}
        raw_event_ids: set[str] = set()
        trajectories_payload: list[dict[str, Any]] = []
        groups_payload: list[dict[str, Any]] = []
        for trajectory in batch_trajectories:
            evidence_items = self._trajectory_evidence_items(trajectory)
            for item in evidence_items:
                evidence_by_id[item.evidence_id] = item
                raw_event_ids.add(item.raw_event_id)
            raw_event_ids.update(trajectory.raw_event_ids)
            trajectories_payload.append(trajectory.to_dict())
        for group_id in group_ids:
            group_trajs = [
                t for t in batch_trajectories if t.group_id == group_id
            ]
            groups_payload.append(
                {
                    "group_id": group_id,
                    "trajectories": [t.to_dict() for t in group_trajs],
                    "trajectory_ids": [t.trajectory_id for t in group_trajs],
                }
            )
        evidence_items = [evidence_by_id[k].to_dict() for k in sorted(evidence_by_id)]
        body = {
            "schema_version": "recheck.training.lineage_trace.v1",
            "batch_id": batch.batch_id,
            "batch": batch.to_dict(),
            "groups": groups_payload,
            "trajectories": trajectories_payload,
            "evidence_items": evidence_items,
            "raw_event_ids": sorted(raw_event_ids),
        }
        body["provenance_digest"] = canonical_hash(body)
        return body

    def _checkpoint_chain(self, checkpoint: CheckpointNode) -> list[CheckpointNode]:
        chain: list[CheckpointNode] = [checkpoint]
        seen: set[str] = {checkpoint.checkpoint_id}
        walk = checkpoint.parent_checkpoint_id
        while walk is not None:
            if walk in seen:
                raise ProtocolError(
                    ProtocolErrorCode.LINEAGE_CYCLE,
                    f"checkpoint chain cycle detected at {walk!r}",
                )
            seen.add(walk)
            node = self.get_checkpoint(walk)
            if node is None:
                raise ProtocolError(
                    ProtocolErrorCode.LINEAGE_UNKNOWN_NODE,
                    f"unknown ancestor checkpoint {walk!r}",
                )
            chain.append(node)
            walk = node.parent_checkpoint_id
        chain.reverse()
        return chain

    def trace_checkpoint_to_raw_events(self, checkpoint_id: str) -> dict[str, Any]:
        checkpoint = self.get_checkpoint(checkpoint_id)
        if checkpoint is None:
            raise ProtocolError(
                ProtocolErrorCode.LINEAGE_UNKNOWN_NODE,
                f"unknown checkpoint {checkpoint_id!r}",
                details={"checkpoint_id": checkpoint_id},
            )
        chain = self._checkpoint_chain(checkpoint)
        ancestor_checkpoints = chain[:-1]
        batch_ids: list[str] = []
        seen_batches: set[str] = set()
        for cp in chain:
            for batch_id in cp.batch_ids:
                if batch_id not in seen_batches:
                    seen_batches.add(batch_id)
                    batch_ids.append(batch_id)
        batches_payload: list[dict[str, Any]] = []
        trajectory_by_id: dict[str, dict[str, Any]] = {}
        evidence_by_id: dict[str, dict[str, Any]] = {}
        group_by_id: dict[str, dict[str, Any]] = {}
        raw_event_ids: set[str] = set()
        for batch_id in batch_ids:
            trace = self.trace_batch_to_raw_events(batch_id)
            batches_payload.append(trace["batch"])
            raw_event_ids.update(trace["raw_event_ids"])
            for trajectory in trace["trajectories"]:
                trajectory_by_id[trajectory["trajectory_id"]] = trajectory
            for evidence in trace["evidence_items"]:
                evidence_by_id[evidence["evidence_id"]] = evidence
            for group in trace["groups"]:
                gid = group["group_id"]
                existing = group_by_id.get(gid)
                if existing is None:
                    group_by_id[gid] = {
                        "group_id": gid,
                        "trajectory_ids": list(group["trajectory_ids"]),
                        "trajectories": list(group["trajectories"]),
                    }
                else:
                    merged_ids = sorted(
                        set(existing["trajectory_ids"]) | set(group["trajectory_ids"])
                    )
                    merged_trajs = {
                        t["trajectory_id"]: t
                        for t in existing["trajectories"] + group["trajectories"]
                    }
                    existing["trajectory_ids"] = merged_ids
                    existing["trajectories"] = [
                        merged_trajs[tid] for tid in sorted(merged_trajs)
                    ]
        body = {
            "schema_version": "recheck.training.checkpoint_lineage_trace.v1",
            "checkpoint_id": checkpoint.checkpoint_id,
            "checkpoint": checkpoint.to_dict(),
            "ancestor_checkpoints": [cp.to_dict() for cp in ancestor_checkpoints],
            "ancestor_checkpoint_ids": [cp.checkpoint_id for cp in ancestor_checkpoints],
            "lineage_order": [cp.checkpoint_id for cp in chain],
            "batches": sorted(batches_payload, key=lambda b: (b["step"], b["batch_id"])),
            "groups": [group_by_id[gid] for gid in sorted(group_by_id)],
            "trajectories": [
                trajectory_by_id[tid] for tid in sorted(trajectory_by_id)
            ],
            "evidence_items": [
                evidence_by_id[eid] for eid in sorted(evidence_by_id)
            ],
            "raw_event_ids": sorted(raw_event_ids),
        }
        body["provenance_digest"] = canonical_hash(body)
        return body

    # -- revocation ---------------------------------------------------------

    def revoke_evidence(
        self, evidence_id: str, *, reason: str, revocation_event_id: str
    ) -> RevocationImpact:
        evidence_id = _require_non_empty_str(evidence_id, "evidence_id")
        reason = _require_non_empty_str(reason, "reason")
        revocation_event_id = _require_non_empty_str(
            revocation_event_id, "revocation_event_id"
        )
        with self._tx():
            existing_event = self._conn.execute(
                "SELECT * FROM revocations WHERE revocation_event_id = ?",
                (revocation_event_id,),
            ).fetchone()
            if existing_event is not None:
                if (
                    existing_event["evidence_id"] == evidence_id
                    and existing_event["reason"] == reason
                ):
                    return self._impact_from_dict(json.loads(existing_event["impact_json"]))
                raise ProtocolError(
                    ProtocolErrorCode.LINEAGE_REVOCATION_CONFLICT,
                    f"revocation event {revocation_event_id!r} already used with different "
                    "evidence_id/reason",
                    details={
                        "revocation_event_id": revocation_event_id,
                        "existing_evidence_id": existing_event["evidence_id"],
                        "existing_reason": existing_event["reason"],
                    },
                )
            ev_row = self._conn.execute(
                "SELECT * FROM evidence_nodes WHERE evidence_id = ?", (evidence_id,)
            ).fetchone()
            if ev_row is None:
                raise ProtocolError(
                    ProtocolErrorCode.LINEAGE_UNKNOWN_NODE,
                    f"unknown evidence {evidence_id!r}",
                    details={"evidence_id": evidence_id},
                )
            evidence = self._row_to_evidence(ev_row)
            if evidence.status == "revoked":
                raise ProtocolError(
                    ProtocolErrorCode.LINEAGE_REVOCATION_CONFLICT,
                    f"evidence {evidence_id!r} is already revoked by a different event/reason",
                    details={"evidence_id": evidence_id},
                )
            self._conn.execute(
                "UPDATE evidence_nodes SET status = 'revoked' WHERE evidence_id = ?",
                (evidence_id,),
            )

            all_trajectories = self._all_trajectories()
            affected_trajectories = sorted(
                trajectory.trajectory_id
                for trajectory in all_trajectories
                if evidence_id in trajectory.evidence_ids
                or evidence.raw_event_id in trajectory.raw_event_ids
            )
            affected_traj_set = set(affected_trajectories)
            affected_groups = sorted(
                {
                    trajectory.group_id
                    for trajectory in all_trajectories
                    if trajectory.trajectory_id in affected_traj_set
                }
            )
            affected_group_set = set(affected_groups)

            all_batches = self._all_batches()
            affected_batches = sorted(
                batch.batch_id
                for batch in all_batches
                if any(tid in affected_traj_set for tid in batch.trajectory_ids)
                or any(gid in affected_group_set for gid in batch.group_ids)
            )
            newly_frozen = []
            for batch in all_batches:
                if batch.batch_id in affected_batches and batch.status != "frozen_revoked":
                    newly_frozen.append(batch.batch_id)
            for batch_id in newly_frozen:
                self._conn.execute(
                    "UPDATE batch_nodes SET status = 'frozen_revoked' WHERE batch_id = ?",
                    (batch_id,),
                )
            affected_batch_set = set(affected_batches)

            all_checkpoints = self._all_checkpoints()
            by_id = {cp.checkpoint_id: cp for cp in all_checkpoints}
            children: dict[str, list[str]] = {}
            for cp in all_checkpoints:
                if cp.parent_checkpoint_id is not None:
                    children.setdefault(cp.parent_checkpoint_id, []).append(cp.checkpoint_id)
            direct_affected = sorted(
                cp.checkpoint_id
                for cp in all_checkpoints
                if any(bid in affected_batch_set for bid in cp.batch_ids)
            )
            affected_checkpoint_set: set[str] = set()
            queue = list(direct_affected)
            while queue:
                cp_id = queue.pop()
                if cp_id in affected_checkpoint_set:
                    continue
                affected_checkpoint_set.add(cp_id)
                queue.extend(children.get(cp_id, []))
            affected_checkpoints = sorted(affected_checkpoint_set)
            for cp_id in affected_checkpoints:
                self._conn.execute(
                    "UPDATE checkpoint_nodes SET release_status = 'blocked_tainted' "
                    "WHERE checkpoint_id = ?",
                    (cp_id,),
                )

            unaffected_batches = sorted(
                batch.batch_id
                for batch in all_batches
                if batch.batch_id not in affected_batch_set
            )
            unaffected_checkpoints = sorted(
                cp.checkpoint_id
                for cp in all_checkpoints
                if cp.checkpoint_id not in affected_checkpoint_set
            )
            # Nearest untainted ancestor checkpoint(s) for clean retraining.
            clean_bases: set[str] = set()
            for cp_id in affected_checkpoints:
                cp = by_id[cp_id]
                walk = cp.parent_checkpoint_id
                seen_walk: set[str] = set()
                while walk is not None and walk not in seen_walk:
                    seen_walk.add(walk)
                    parent_cp = by_id.get(walk)
                    if (
                        walk not in affected_checkpoint_set
                        and parent_cp is not None
                        and parent_cp.release_status != "blocked_tainted"
                    ):
                        clean_bases.add(walk)
                        break
                    walk = parent_cp.parent_checkpoint_id if parent_cp else None
            clean_retrain_base_checkpoints = sorted(clean_bases)
            eligible_clean = sorted(
                cp_id
                for cp_id in unaffected_checkpoints
                if (node := by_id.get(cp_id)) is not None
                and node.release_status == "eligible"
                and cp_id not in affected_checkpoint_set
            )

            impact = RevocationImpact(
                evidence_id=evidence_id,
                revocation_event_id=revocation_event_id,
                reason=reason,
                affected_trajectories=tuple(affected_trajectories),
                affected_groups=tuple(affected_groups),
                affected_batches=tuple(affected_batches),
                affected_checkpoints=tuple(affected_checkpoints),
                unaffected_batches=tuple(unaffected_batches),
                unaffected_checkpoints=tuple(unaffected_checkpoints),
                clean_retrain_base_checkpoints=tuple(clean_retrain_base_checkpoints),
                affected_raw_event_ids=(evidence.raw_event_id,),
                proved_clean_eligible_checkpoints=tuple(eligible_clean),
            )
            self._conn.execute(
                "INSERT INTO revocations "
                "(revocation_event_id, evidence_id, reason, impact_json, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    revocation_event_id,
                    evidence_id,
                    reason,
                    canonical_json_str(impact.to_dict()),
                    _now(),
                ),
            )
        self._revocation_cache[revocation_event_id] = impact
        return impact

    @staticmethod
    def _impact_from_dict(data: Mapping[str, Any]) -> RevocationImpact:
        return RevocationImpact(
            evidence_id=str(data["evidence_id"]),
            revocation_event_id=str(data["revocation_event_id"]),
            reason=str(data["reason"]),
            affected_trajectories=tuple(data.get("affected_trajectories", ())),
            affected_groups=tuple(data.get("affected_groups", ())),
            affected_batches=tuple(data.get("affected_batches", ())),
            affected_checkpoints=tuple(data.get("affected_checkpoints", ())),
            unaffected_batches=tuple(data.get("unaffected_batches", ())),
            unaffected_checkpoints=tuple(data.get("unaffected_checkpoints", ())),
            clean_retrain_base_checkpoints=tuple(
                data.get("clean_retrain_base_checkpoints", ())
            ),
            affected_raw_event_ids=tuple(data.get("affected_raw_event_ids", ())),
            proved_clean_eligible_checkpoints=tuple(
                data.get("proved_clean_eligible_checkpoints", ())
            ),
        )

    def get_revocation_impact(self, revocation_event_id: str) -> RevocationImpact | None:
        row = self._conn.execute(
            "SELECT impact_json FROM revocations WHERE revocation_event_id = ?",
            (revocation_event_id,),
        ).fetchone()
        if row is None:
            return None
        return self._impact_from_dict(json.loads(row["impact_json"]))

    # -- release gate -------------------------------------------------------

    def _batch_reachable_trajectories(self, batch: BatchNode) -> list[TrajectoryNode]:
        """Return trajectories reachable from a batch by id OR by shared group."""
        by_id: dict[str, TrajectoryNode] = {}
        for trajectory_id in batch.trajectory_ids:
            trajectory = self.get_trajectory(trajectory_id)
            if trajectory is not None:
                by_id[trajectory.trajectory_id] = trajectory
        group_ids = set(batch.group_ids)
        if group_ids:
            for trajectory in self._all_trajectories():
                if trajectory.group_id in group_ids:
                    by_id[trajectory.trajectory_id] = trajectory
        return [by_id[tid] for tid in sorted(by_id)]

    def _revoked_evidence_by_raw_event(self) -> dict[str, list[EvidenceNode]]:
        rows = self._conn.execute(
            "SELECT * FROM evidence_nodes WHERE status != 'active' ORDER BY evidence_id"
        ).fetchall()
        index: dict[str, list[EvidenceNode]] = {}
        for row in rows:
            evidence = self._row_to_evidence(row)
            index.setdefault(evidence.raw_event_id, []).append(evidence)
        return index

    def _trajectory_tainted_evidence(
        self,
        trajectory: TrajectoryNode,
        revoked_by_raw_event: Mapping[str, Sequence[EvidenceNode]],
    ) -> set[str]:
        tainted: set[str] = set()
        for evidence_id in trajectory.evidence_ids:
            evidence = self.get_evidence(evidence_id)
            if evidence is None or evidence.status != "active":
                tainted.add(evidence_id)
        for raw_event_id in trajectory.raw_event_ids:
            for evidence in revoked_by_raw_event.get(raw_event_id, ()):
                tainted.add(evidence.evidence_id)
        return tainted

    def _batch_evidence_ids(self, batch: BatchNode) -> set[str]:
        evidence_ids: set[str] = set()
        for trajectory in self._batch_reachable_trajectories(batch):
            evidence_ids.update(trajectory.evidence_ids)
        return evidence_ids

    def _batch_tainted_evidence(
        self,
        batch: BatchNode,
        revoked_by_raw_event: Mapping[str, Sequence[EvidenceNode]] | None = None,
    ) -> set[str]:
        if revoked_by_raw_event is None:
            revoked_by_raw_event = self._revoked_evidence_by_raw_event()
        tainted_evidence: set[str] = set()
        for trajectory in self._batch_reachable_trajectories(batch):
            tainted_evidence.update(
                self._trajectory_tainted_evidence(trajectory, revoked_by_raw_event)
            )
        return tainted_evidence

    def _batch_is_tainted(self, batch: BatchNode) -> tuple[bool, set[str]]:
        tainted_evidence = self._batch_tainted_evidence(batch)
        return (batch.status != "active" or bool(tainted_evidence), tainted_evidence)

    def evaluate_checkpoint_release(self, checkpoint_id: str) -> ReleaseVerdict:
        checkpoint = self.get_checkpoint(checkpoint_id)
        if checkpoint is None:
            raise ProtocolError(
                ProtocolErrorCode.LINEAGE_UNKNOWN_NODE,
                f"unknown checkpoint {checkpoint_id!r}",
                details={"checkpoint_id": checkpoint_id},
            )
        chain = self._checkpoint_chain(checkpoint)
        tainted_batch_ids: set[str] = set()
        tainted_evidence_ids: set[str] = set()
        tainted_ancestors: set[str] = set()
        checkpoint_tainted: dict[str, bool] = {}
        ancestor_tainted = False
        for cp in chain:
            direct_tainted = cp.release_status == "blocked_tainted"
            for batch_id in cp.batch_ids:
                batch = self.get_batch(batch_id)
                if batch is None:
                    direct_tainted = True
                    tainted_batch_ids.add(batch_id)
                    continue
                is_tainted, evidence_ids = self._batch_is_tainted(batch)
                if is_tainted:
                    direct_tainted = True
                    tainted_batch_ids.add(batch_id)
                    tainted_evidence_ids.update(evidence_ids)
            cp_tainted = direct_tainted or ancestor_tainted
            checkpoint_tainted[cp.checkpoint_id] = cp_tainted
            if cp.checkpoint_id != checkpoint.checkpoint_id and cp_tainted:
                tainted_ancestors.add(cp.checkpoint_id)
            ancestor_tainted = cp_tainted
        blocked = bool(
            checkpoint_tainted.get(checkpoint.checkpoint_id, False)
            or checkpoint.release_status == "blocked_tainted"
            or tainted_batch_ids
            or tainted_evidence_ids
        )
        trace = self.trace_checkpoint_to_raw_events(checkpoint.checkpoint_id)

        provenance: list[dict[str, Any]] = []
        for evidence_id in sorted(tainted_evidence_ids):
            evidence = self.get_evidence(evidence_id)
            if evidence is None:
                provenance.append(
                    {
                        "evidence_id": evidence_id,
                        "status": "missing",
                        "raw_event_id": None,
                    }
                )
                continue
            referencing_batches: set[str] = set()
            referencing_groups: set[str] = set()
            referencing_trajectories: set[str] = set()
            provenance_raw_event_ids: set[str] = set(trace["raw_event_ids"])
            provenance_raw_event_ids.add(evidence.raw_event_id)
            for cp in chain:
                for batch_id in cp.batch_ids:
                    batch = self.get_batch(batch_id)
                    if batch is None:
                        continue
                    for trajectory in self._batch_reachable_trajectories(batch):
                        references = evidence_id in trajectory.evidence_ids or (
                            evidence.raw_event_id in trajectory.raw_event_ids
                        )
                        if not references:
                            continue
                        referencing_batches.add(batch_id)
                        referencing_groups.update(batch.group_ids)
                        referencing_trajectories.add(trajectory.trajectory_id)
                        referencing_groups.add(trajectory.group_id)
                        provenance_raw_event_ids.update(trajectory.raw_event_ids)
            provenance.append(
                {
                    "evidence_id": evidence.evidence_id,
                    "version": evidence.version,
                    "raw_event_id": evidence.raw_event_id,
                    "content_hash": evidence.content_hash,
                    "domain": evidence.domain,
                    "status": evidence.status,
                    "chain": {
                        "checkpoint_id": checkpoint.checkpoint_id,
                        "lineage_order": trace["lineage_order"],
                        "batch_ids": sorted(referencing_batches),
                        "group_ids": sorted(referencing_groups),
                        "trajectory_ids": sorted(referencing_trajectories),
                        "raw_event_ids": sorted(provenance_raw_event_ids),
                    },
                }
            )

        recommended_clean_base: str | None = None
        if blocked:
            walk = checkpoint.parent_checkpoint_id
            while walk is not None:
                node = self.get_checkpoint(walk)
                if node is None:
                    break
                node_tainted = checkpoint_tainted.get(node.checkpoint_id, False) or (
                    node.release_status == "blocked_tainted"
                )
                if not node_tainted:
                    recommended_clean_base = node.checkpoint_id
                    break
                walk = node.parent_checkpoint_id

        error_code = (
            ProtocolErrorCode.LINEAGE_TAINTED.value if blocked else None
        )
        verdict_body = {
            "schema_version": "recheck.training.release_verdict.v1",
            "checkpoint_id": checkpoint.checkpoint_id,
            "release_allowed": not blocked,
            "status": "blocked" if blocked else "allowed",
            "error_code": error_code,
            "tainted_evidence_ids": sorted(tainted_evidence_ids),
            "tainted_batch_ids": sorted(tainted_batch_ids),
            "tainted_ancestor_checkpoints": sorted(tainted_ancestors),
            "recommended_clean_base_checkpoint": recommended_clean_base,
            "provenance": provenance,
            "lineage_trace_digest": trace["provenance_digest"],
        }
        verdict_digest = canonical_hash(verdict_body)
        return ReleaseVerdict(
            checkpoint_id=checkpoint.checkpoint_id,
            release_allowed=not blocked,
            status="blocked" if blocked else "allowed",
            error_code=error_code,
            tainted_evidence_ids=tuple(sorted(tainted_evidence_ids)),
            tainted_batch_ids=tuple(sorted(tainted_batch_ids)),
            tainted_ancestor_checkpoints=tuple(sorted(tainted_ancestors)),
            recommended_clean_base_checkpoint=recommended_clean_base,
            provenance=tuple(provenance),
            lineage_trace_digest=trace["provenance_digest"],
            verdict_digest=verdict_digest,
        )

    def assert_checkpoint_releasable(self, checkpoint_id: str) -> ReleaseVerdict:
        verdict = self.evaluate_checkpoint_release(checkpoint_id)
        if not verdict.release_allowed:
            raise ProtocolError(
                ProtocolErrorCode.LINEAGE_TAINTED,
                f"checkpoint {checkpoint_id!r} is blocked by revoked upstream evidence: "
                f"{list(verdict.tainted_evidence_ids)}",
                details=verdict.to_dict(),
            )
        return verdict

    # -- graph export -------------------------------------------------------

    def export_graph(self) -> dict[str, Any]:
        evidence = self._all_evidence()
        trajectories = self._all_trajectories()
        batches = self._all_batches()
        checkpoints = self._all_checkpoints()
        adm_rows = self._conn.execute(
            "SELECT group_id, status, family_id, decision_digest FROM admission_groups "
            "ORDER BY group_id"
        ).fetchall()
        rev_rows = self._conn.execute(
            "SELECT revocation_event_id, evidence_id, reason, impact_json, created_at "
            "FROM revocations ORDER BY revocation_event_id"
        ).fetchall()
        edges: list[dict[str, str]] = []
        for trajectory in trajectories:
            for evidence_id in trajectory.evidence_ids:
                edges.append(
                    {
                        "kind": "trajectory_depends_on_evidence",
                        "source": trajectory.trajectory_id,
                        "target": evidence_id,
                    }
                )
        for batch in batches:
            for trajectory_id in batch.trajectory_ids:
                edges.append(
                    {
                        "kind": "batch_contains_trajectory",
                        "source": batch.batch_id,
                        "target": trajectory_id,
                    }
                )
            for group_id in batch.group_ids:
                edges.append(
                    {
                        "kind": "batch_contains_group",
                        "source": batch.batch_id,
                        "target": group_id,
                    }
                )
        for cp in checkpoints:
            if cp.parent_checkpoint_id is not None:
                edges.append(
                    {
                        "kind": "checkpoint_parent",
                        "source": cp.checkpoint_id,
                        "target": cp.parent_checkpoint_id,
                    }
                )
            for batch_id in cp.batch_ids:
                edges.append(
                    {
                        "kind": "checkpoint_trained_on_batch",
                        "source": cp.checkpoint_id,
                        "target": batch_id,
                    }
                )
        edges.sort(key=lambda e: (e["kind"], e["source"], e["target"]))
        body = {
            "schema_version": "recheck.training.lineage_graph.v1",
            "evidence": [node.to_dict() for node in evidence],
            "trajectories": [node.to_dict() for node in trajectories],
            "batches": [node.to_dict() for node in batches],
            "checkpoints": [node.to_dict() for node in checkpoints],
            "admission_groups": [
                {
                    "group_id": row["group_id"],
                    "status": row["status"],
                    "family_id": row["family_id"],
                    "decision_digest": row["decision_digest"],
                }
                for row in adm_rows
            ],
            "revocations": [
                {
                    "revocation_event_id": row["revocation_event_id"],
                    "evidence_id": row["evidence_id"],
                    "reason": row["reason"],
                    "impact": json.loads(row["impact_json"]),
                    "created_at": row["created_at"],
                }
                for row in rev_rows
            ],
            "edges": edges,
        }
        body["graph_digest"] = canonical_hash(body)
        return body


__all__ = [
    "BatchNode",
    "CheckpointNode",
    "EvidenceNode",
    "ReleaseVerdict",
    "RevocationImpact",
    "TrajectoryNode",
    "TrainingLineageStore",
    "compute_batch_digest",
]
