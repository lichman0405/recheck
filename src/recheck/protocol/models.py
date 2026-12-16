"""Frozen v1.0.0 core protocol models and external report envelope."""

from __future__ import annotations

import datetime as dt
import math
import re
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    field_validator,
    model_validator,
)

from recheck.protocol.canonical import (
    canonical_hash,
    canonical_json_str,
    ensure_finite_json,
    format_utc_rfc3339,
    normalize_utc_datetime,
    validate_git_sha40,
    validate_path_str,
    validate_sha256_prefixed,
)
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode

CURRENT_PROTOCOL_MAJOR = 1
CURRENT_PROTOCOL_MINOR = 0
CURRENT_PROTOCOL_PATCH = 0
CURRENT_PROTOCOL_VERSION = "1.0.0"

SEMVER_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

UtcDatetime = Annotated[
    dt.datetime,
    PlainSerializer(format_utc_rfc3339, return_type=str, when_used="json"),
]


def _reject_bool_for_int(v: Any) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError("must be an integer (booleans are not allowed)")
    return v


def _reject_bool_or_non_finite_float(v: Any) -> float | None:
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError("must be a finite number (booleans are not allowed)")
    fval = float(v)
    if not math.isfinite(fval):
        raise ValueError("must be finite (NaN/Infinity forbidden)")
    return fval


def _validate_non_empty_str(v: Any) -> str:
    if not isinstance(v, str) or not v.strip():
        raise ValueError("must be a non-empty string")
    return v


class StrictProtocolModel(BaseModel):
    """Base model for all 7 core models and all structured sub-models.

    Strictly forbids unknown fields (`extra="forbid"`), rejects NaN/Infinity,
    and serializes deterministically.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
        str_strip_whitespace=False,
        use_enum_values=True,
    )

    def to_canonical_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def to_canonical_json(self) -> str:
        return canonical_json_str(self.to_canonical_dict())


class VersionedCoreModel(StrictProtocolModel):
    """Base class for the 7 top-level versioned core protocol models."""

    schema_version: Literal["1.0.0"]


# ---------------------------------------------------------------------------
# 1. Event
# ---------------------------------------------------------------------------

EventKind = Literal[
    "evidence_recorded",
    "evidence_revoked",
    "evidence_superseded",
    "observation_recorded",
    "claim_revised",
    "decision_submitted",
    "decision_sealed",
    "receipt_recorded",
    "intervention_requested",
    "intervention_applied",
    "handoff_created",
    "run_manifest_recorded",
    "stage_sealed",
    "recheck_scheduled",
]


class Event(VersionedCoreModel):
    """Append-only authoritative ledger event."""

    experiment_id: str = Field(min_length=1)
    branch_id: str = Field(min_length=1)
    episode_id: str = Field(min_length=1)
    seq: int = Field(ge=1)
    event_id: str = Field(min_length=1)
    actor: str = Field(min_length=1)
    epoch: int = Field(ge=0)
    kind: EventKind
    idempotency_key: str = Field(min_length=1)
    expected_version: int = Field(ge=0)
    payload_hash: str
    payload_ref: str = Field(min_length=1)
    created_at: UtcDatetime
    payload: dict[str, Any] | None = None

    @field_validator("seq", "epoch", "expected_version", mode="before")
    @classmethod
    def _check_ints(cls, v: Any) -> int:
        return _reject_bool_for_int(v)

    @field_validator(
        "experiment_id",
        "branch_id",
        "episode_id",
        "event_id",
        "actor",
        "idempotency_key",
        mode="before",
    )
    @classmethod
    def _check_non_empty(cls, v: Any) -> str:
        return _validate_non_empty_str(v)

    @field_validator("payload_hash")
    @classmethod
    def _check_payload_hash(cls, v: str) -> str:
        return validate_sha256_prefixed(v, field_name="payload_hash")

    @field_validator("payload_ref")
    @classmethod
    def _check_payload_ref(cls, v: str) -> str:
        return validate_path_str(v, field_name="payload_ref")

    @field_validator("created_at", mode="before")
    @classmethod
    def _check_created_at(cls, v: Any) -> dt.datetime:
        return normalize_utc_datetime(v, field_name="created_at")

    @field_validator("payload")
    @classmethod
    def _check_payload_finite(cls, v: dict[str, Any] | None) -> dict[str, Any] | None:
        if v is None:
            return None
        ensure_finite_json(v, path="$.payload")
        return v

    @model_validator(mode="after")
    def _verify_inline_payload_hash(self) -> Event:
        if self.payload is not None:
            computed = canonical_hash(self.payload)
            if computed != self.payload_hash:
                raise ProtocolError(
                    ProtocolErrorCode.PAYLOAD_HASH_MISMATCH,
                    f"Event payload_hash mismatch: expected {computed}, got {self.payload_hash}",
                    details={"expected": computed, "actual": self.payload_hash},
                )
        return self


# ---------------------------------------------------------------------------
# 2. Evidence
# ---------------------------------------------------------------------------


class EvidenceScope(StrictProtocolModel):
    """Structured scope describing which items/modules a piece of evidence covers."""

    domain: Literal["materials", "software"]
    instrument_id: str | None = None
    batches: tuple[str, ...] = ()
    module_paths: tuple[str, ...] = ()
    is_complete: bool = True

    @field_validator("module_paths")
    @classmethod
    def _check_module_paths(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(validate_path_str(p, field_name="scope.module_paths") for p in v)


class Evidence(VersionedCoreModel):
    """Versioned evidence record with independent visibility and validity status."""

    evidence_id: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    version: int = Field(ge=1)
    scope: EvidenceScope
    content_hash: str
    acquisition_method: Literal[
        "initial_bundle",
        "tool_query",
        "checker_receipt",
        "human_correction",
        "projection",
    ]
    valid_from: UtcDatetime
    valid_until: UtcDatetime | None = None
    visibility: Literal["active", "archived"] = "active"
    validity_status: Literal["valid", "revoked", "superseded", "unavailable"] = "valid"
    artifact_path: str | None = None
    created_at: UtcDatetime

    @field_validator("version", mode="before")
    @classmethod
    def _check_version(cls, v: Any) -> int:
        return _reject_bool_for_int(v)

    @field_validator("evidence_id", "source_id", mode="before")
    @classmethod
    def _check_ids(cls, v: Any) -> str:
        return _validate_non_empty_str(v)

    @field_validator("content_hash")
    @classmethod
    def _check_content_hash(cls, v: str) -> str:
        return validate_sha256_prefixed(v, field_name="content_hash")

    @field_validator("artifact_path")
    @classmethod
    def _check_artifact_path(cls, v: str | None) -> str | None:
        if v is None:
            return None
        return validate_path_str(v, field_name="artifact_path")

    @field_validator("valid_from", "created_at", mode="before")
    @classmethod
    def _check_required_ts(cls, v: Any) -> dt.datetime:
        return normalize_utc_datetime(v, field_name="timestamp")

    @field_validator("valid_until", mode="before")
    @classmethod
    def _check_optional_ts(cls, v: Any) -> dt.datetime | None:
        if v is None:
            return None
        return normalize_utc_datetime(v, field_name="valid_until")

    @model_validator(mode="after")
    def _check_validity_window(self) -> Evidence:
        if self.valid_until is not None and self.valid_until < self.valid_from:
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                "Evidence valid_until must be >= valid_from",
            )
        return self


# ---------------------------------------------------------------------------
# 3. ClaimRevision
# ---------------------------------------------------------------------------


class EvidenceRef(StrictProtocolModel):
    """Typed dependency edge from a claim revision to a specific evidence version."""

    evidence_id: str = Field(min_length=1)
    evidence_version: int = Field(ge=1)
    edge_kind: Literal["observed", "declared", "verified"]

    @field_validator("evidence_version", mode="before")
    @classmethod
    def _check_version(cls, v: Any) -> int:
        return _reject_bool_for_int(v)


class ClaimValues(StrictProtocolModel):
    """Structured quantitative values attached to a claim revision."""

    mean_diff_mpa: float | None = None
    error_bound_mpa: float | None = None
    interval_low: float | None = None
    interval_high: float | None = None
    unit: str | None = None
    metrics: dict[str, float | int | str | bool] = Field(default_factory=dict)

    @field_validator("mean_diff_mpa", "error_bound_mpa", "interval_low", "interval_high", mode="before")
    @classmethod
    def _check_floats(cls, v: Any) -> float | None:
        return _reject_bool_or_non_finite_float(v)

    @field_validator("metrics")
    @classmethod
    def _check_metrics(cls, v: dict[str, float | int | str | bool]) -> dict[str, float | int | str | bool]:
        ensure_finite_json(v, path="$.values.metrics")
        return v

    @model_validator(mode="after")
    def _check_interval_order(self) -> ClaimValues:
        if (
            self.interval_low is not None
            and self.interval_high is not None
            and self.interval_low > self.interval_high
        ):
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                "ClaimValues interval_low must be <= interval_high",
            )
        if self.error_bound_mpa is not None and self.error_bound_mpa < 0:
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                "ClaimValues error_bound_mpa must be >= 0",
            )
        return self


class ClaimRevision(VersionedCoreModel):
    """Versioned claim with assertion, values, typed evidence refs, and independent recheck state."""

    claim_id: str = Field(min_length=1)
    revision: int = Field(ge=1)
    assertion: str = Field(min_length=1)
    values: ClaimValues
    evidence_refs: tuple[EvidenceRef, ...] = ()
    method_version: str = Field(min_length=1)
    visibility: Literal["active", "archived"] = "active"
    recheck_reasons: tuple[str, ...] = ()
    supersedes_revision: int | None = Field(default=None, ge=1)
    created_at: UtcDatetime

    @field_validator("revision", mode="before")
    @classmethod
    def _check_rev(cls, v: Any) -> int:
        return _reject_bool_for_int(v)

    @field_validator("supersedes_revision", mode="before")
    @classmethod
    def _check_supersedes(cls, v: Any) -> int | None:
        if v is None:
            return None
        return _reject_bool_for_int(v)

    @field_validator("claim_id", "assertion", "method_version", mode="before")
    @classmethod
    def _check_strs(cls, v: Any) -> str:
        return _validate_non_empty_str(v)

    @field_validator("created_at", mode="before")
    @classmethod
    def _check_ts(cls, v: Any) -> dt.datetime:
        return normalize_utc_datetime(v, field_name="created_at")

    @model_validator(mode="after")
    def _check_supersedes_lt_revision(self) -> ClaimRevision:
        if self.supersedes_revision is not None and self.supersedes_revision >= self.revision:
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                "supersedes_revision must be strictly less than revision",
            )
        return self


# ---------------------------------------------------------------------------
# 4. Decision
# ---------------------------------------------------------------------------


class Decision(VersionedCoreModel):
    """Verdict bound to a claim revision, evidence versions, and grading rule version."""

    decision_id: str = Field(min_length=1)
    claim_id: str = Field(min_length=1)
    claim_revision: int = Field(ge=1)
    stage: Literal["stage_1", "stage_2", "recheck"]
    verdict: Literal["accept", "reject", "defer"]
    rationale: str = Field(min_length=1)
    numeric_low: float | None = None
    numeric_high: float | None = None
    evidence_versions: dict[str, int]
    grading_rule_version: str = Field(min_length=1)
    created_at: UtcDatetime

    @field_validator("claim_revision", mode="before")
    @classmethod
    def _check_claim_rev(cls, v: Any) -> int:
        return _reject_bool_for_int(v)

    @field_validator("numeric_low", "numeric_high", mode="before")
    @classmethod
    def _check_nums(cls, v: Any) -> float | None:
        return _reject_bool_or_non_finite_float(v)

    @field_validator("evidence_versions")
    @classmethod
    def _check_ev_versions(cls, v: dict[str, int]) -> dict[str, int]:
        for k, ver in v.items():
            if not isinstance(k, str) or not k.strip():
                raise ValueError("evidence_versions keys must be non-empty strings")
            iv = _reject_bool_for_int(ver)
            if iv < 1:
                raise ValueError("evidence version must be >= 1")
        return v

    @field_validator("created_at", mode="before")
    @classmethod
    def _check_ts(cls, v: Any) -> dt.datetime:
        return normalize_utc_datetime(v, field_name="created_at")

    @model_validator(mode="after")
    def _check_bounds(self) -> Decision:
        if (
            self.numeric_low is not None
            and self.numeric_high is not None
            and self.numeric_low > self.numeric_high
        ):
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                "Decision numeric_low must be <= numeric_high",
            )
        return self


# ---------------------------------------------------------------------------
# 5. Receipt
# ---------------------------------------------------------------------------


class Receipt(VersionedCoreModel):
    """Idempotent execution receipt for a controlled tool or checker operation."""

    receipt_id: str = Field(min_length=1)
    operation_id: str = Field(min_length=1)
    idempotency_key: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    actor: str = Field(min_length=1)
    epoch: int = Field(ge=0)
    status: Literal["received", "applied", "failed", "outcome_unknown"]
    cost: int = Field(ge=0)
    budget_remaining: int = Field(ge=0)
    input_hash: str
    output_hash: str | None = None
    output_ref: str | None = None
    error_code: str | None = None
    created_at: UtcDatetime
    applied_at: UtcDatetime | None = None

    @field_validator("epoch", "cost", "budget_remaining", mode="before")
    @classmethod
    def _check_ints(cls, v: Any) -> int:
        return _reject_bool_for_int(v)

    @field_validator("input_hash")
    @classmethod
    def _check_input_hash(cls, v: str) -> str:
        return validate_sha256_prefixed(v, field_name="input_hash")

    @field_validator("output_hash")
    @classmethod
    def _check_output_hash(cls, v: str | None) -> str | None:
        if v is None:
            return None
        return validate_sha256_prefixed(v, field_name="output_hash")

    @field_validator("output_ref")
    @classmethod
    def _check_output_ref(cls, v: str | None) -> str | None:
        if v is None:
            return None
        return validate_path_str(v, field_name="output_ref")

    @field_validator("created_at", mode="before")
    @classmethod
    def _check_created_at(cls, v: Any) -> dt.datetime:
        return normalize_utc_datetime(v, field_name="created_at")

    @field_validator("applied_at", mode="before")
    @classmethod
    def _check_applied_at(cls, v: Any) -> dt.datetime | None:
        if v is None:
            return None
        return normalize_utc_datetime(v, field_name="applied_at")


# ---------------------------------------------------------------------------
# 6. Handoff
# ---------------------------------------------------------------------------


class PendingOperationRef(StrictProtocolModel):
    """In-flight or outcome-unknown operation carried across handoff boundaries."""

    operation_id: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    status: Literal["dispatched", "outcome_unknown"]
    reserved_cost: int = Field(ge=0)

    @field_validator("reserved_cost", mode="before")
    @classmethod
    def _check_cost(cls, v: Any) -> int:
        return _reject_bool_for_int(v)


class Handoff(VersionedCoreModel):
    """Portable cross-harness handoff package."""

    handoff_id: str = Field(min_length=1)
    experiment_id: str = Field(min_length=1)
    branch_id: str = Field(min_length=1)
    episode_id: str = Field(min_length=1)
    from_actor: str = Field(min_length=1)
    to_actor: str = Field(min_length=1)
    epoch: int = Field(ge=0)
    event_cursor: int = Field(ge=0)
    goal: str = Field(min_length=1)
    active_evidence_ids: tuple[str, ...] = ()
    pending_recheck_ids: tuple[str, ...] = ()
    sealed_decision_ids: tuple[str, ...] = ()
    remaining_budget: int = Field(ge=0)
    retry_count: int = Field(default=0, ge=0)
    workspace_snapshot_ref: str | None = None
    workspace_diff_ref: str | None = None
    pending_operations: tuple[PendingOperationRef, ...] = ()
    observation_scope: Literal["full", "partial"] = "full"
    degraded_mode: bool = False
    lost_uncommitted_note: str | None = None
    created_at: UtcDatetime

    @field_validator("epoch", "event_cursor", "remaining_budget", "retry_count", mode="before")
    @classmethod
    def _check_ints(cls, v: Any) -> int:
        return _reject_bool_for_int(v)

    @field_validator("workspace_snapshot_ref", "workspace_diff_ref")
    @classmethod
    def _check_paths(cls, v: str | None) -> str | None:
        if v is None:
            return None
        return validate_path_str(v, field_name="workspace_ref")

    @field_validator("created_at", mode="before")
    @classmethod
    def _check_ts(cls, v: Any) -> dt.datetime:
        return normalize_utc_datetime(v, field_name="created_at")


# ---------------------------------------------------------------------------
# 7. RunManifest
# ---------------------------------------------------------------------------


class RepoCommits(StrictProtocolModel):
    """Full 40-char Git SHAs recorded for reproducibility."""

    recheck: str
    verifiers: str | None = None
    SURE: str | None = None
    dagmem: str | None = None

    @field_validator("recheck")
    @classmethod
    def _check_recheck_sha(cls, v: str) -> str:
        return validate_git_sha40(v, field_name="repo_commits.recheck")

    @field_validator("verifiers", "SURE", "dagmem")
    @classmethod
    def _check_optional_shas(cls, v: str | None) -> str | None:
        if v is None:
            return None
        return validate_git_sha40(v, field_name="repo_commits")


class ModelInfo(StrictProtocolModel):
    provider: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    revision: str | None = None
    renderer: str | None = None


class HarnessInfo(StrictProtocolModel):
    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    observation_scope: Literal["full", "partial"] = "full"


class RuntimeCapabilities(StrictProtocolModel):
    python_version: str = Field(min_length=1)
    uv_version: str = Field(min_length=1)
    container_runtime: str | None = None
    realtime_steering: bool = False
    offline_only: bool = True


class RunManifest(VersionedCoreModel):
    """Frozen provenance manifest for an experiment or evaluation run."""

    run_id: str = Field(min_length=1)
    experiment_id: str = Field(min_length=1)
    protocol_version: str = CURRENT_PROTOCOL_VERSION
    repo_commits: RepoCommits
    rust_binary_digests: dict[str, str] = Field(default_factory=dict)
    lockfile_digest: str
    generator_version: str = Field(min_length=1)
    dataset_digest: str
    split_algorithm_version: str = Field(min_length=1)
    split_manifest_digest: str
    domain_checker_versions: dict[str, str] = Field(default_factory=dict)
    model_info: ModelInfo
    harness_info: HarnessInfo
    runtime_capabilities: RuntimeCapabilities
    workspace_paths: tuple[str, ...] = ()
    created_at: UtcDatetime

    @field_validator("lockfile_digest", "dataset_digest", "split_manifest_digest")
    @classmethod
    def _check_digests(cls, v: str) -> str:
        return validate_sha256_prefixed(v, field_name="digest")

    @field_validator("rust_binary_digests")
    @classmethod
    def _check_rust_digests(cls, v: dict[str, str]) -> dict[str, str]:
        for key, digest in v.items():
            validate_sha256_prefixed(digest, field_name=f"rust_binary_digests.{key}")
        return v

    @field_validator("workspace_paths")
    @classmethod
    def _check_workspace_paths(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(validate_path_str(p, field_name="workspace_paths") for p in v)

    @field_validator("created_at", mode="before")
    @classmethod
    def _check_ts(cls, v: Any) -> dt.datetime:
        return normalize_utc_datetime(v, field_name="created_at")


CORE_MODEL_MAP: dict[str, type[VersionedCoreModel]] = {
    "Event": Event,
    "Evidence": Evidence,
    "ClaimRevision": ClaimRevision,
    "Decision": Decision,
    "Receipt": Receipt,
    "Handoff": Handoff,
    "RunManifest": RunManifest,
}


# ---------------------------------------------------------------------------
# External Report Envelope (retains unknown fields, isolates them from verdict)
# ---------------------------------------------------------------------------


class ExternalReportEnvelope(StrictProtocolModel):
    """Envelope for external tool JSON reports (e.g. SURE JsonReport v3).

    Unknown fields are preserved losslessly in `unknown_fields` and are NEVER
    included in `verdict_eligible_fields()`.
    """

    source_tool: str = Field(min_length=1)
    report_schema_version: int = Field(ge=1)
    known_fields: dict[str, Any]
    unknown_fields: dict[str, Any] = Field(default_factory=dict)
    raw_content_hash: str
    artifact_path: str | None = None

    @field_validator("report_schema_version", mode="before")
    @classmethod
    def _check_int(cls, v: Any) -> int:
        return _reject_bool_for_int(v)

    @field_validator("raw_content_hash")
    @classmethod
    def _check_hash(cls, v: str) -> str:
        return validate_sha256_prefixed(v, field_name="raw_content_hash")

    @field_validator("artifact_path")
    @classmethod
    def _check_path(cls, v: str | None) -> str | None:
        if v is None:
            return None
        return validate_path_str(v, field_name="artifact_path")

    def verdict_eligible_fields(self) -> dict[str, Any]:
        """Return ONLY validated known fields; unknown fields are excluded from verdict logic."""
        return dict(self.known_fields)


def parse_external_report(
    raw: dict[str, Any],
    *,
    source_tool: str,
    expected_major_schema_version: int,
    required_fields: tuple[str, ...],
    optional_known_fields: tuple[str, ...] = (),
    artifact_path: str | None = None,
) -> ExternalReportEnvelope:
    """Parse an external tool JSON report while preserving unknown fields separately.

    Rejects missing required fields and unknown major schema versions.
    """
    if not isinstance(raw, dict):
        raise ProtocolError(
            ProtocolErrorCode.EXTERNAL_REPORT_INVALID,
            "External report payload must be a JSON object",
        )
    ensure_finite_json(raw, path="$")

    if "schema_version" not in raw:
        raise ProtocolError(
            ProtocolErrorCode.MISSING_REQUIRED_FIELD,
            "External report missing required field 'schema_version'",
            details={"missing_field": "schema_version"},
        )
    sv = raw["schema_version"]
    if isinstance(sv, bool) or not isinstance(sv, int):
        raise ProtocolError(
            ProtocolErrorCode.INVALID_SCHEMA_VERSION,
            f"External report schema_version must be an integer, got {sv!r}",
        )
    if sv != expected_major_schema_version:
        raise ProtocolError(
            ProtocolErrorCode.UNKNOWN_MAJOR_VERSION,
            f"Unsupported external report schema_version={sv}; expected {expected_major_schema_version}",
            details={"expected": expected_major_schema_version, "actual": sv},
        )

    missing = [field for field in required_fields if field not in raw]
    if missing:
        raise ProtocolError(
            ProtocolErrorCode.MISSING_REQUIRED_FIELD,
            f"External report missing required field(s): {', '.join(missing)}",
            details={"missing_fields": missing},
        )

    allowed_known = set(required_fields) | set(optional_known_fields) | {"schema_version"}
    known_fields: dict[str, Any] = {}
    unknown_fields: dict[str, Any] = {}
    for key, val in raw.items():
        if key in allowed_known:
            known_fields[key] = val
        else:
            unknown_fields[key] = val

    return ExternalReportEnvelope(
        source_tool=source_tool,
        report_schema_version=sv,
        known_fields=known_fields,
        unknown_fields=unknown_fields,
        raw_content_hash=canonical_hash(raw),
        artifact_path=artifact_path,
    )
