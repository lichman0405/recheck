"""Strict ``SURE`` JsonReport v3 contract adapter.

Required fields and schema major version are enforced: a missing required field
or an unknown major version aborts automatic judgement for that report (the
caller records an explicit abort reason and never auto-releases).  Unknown
fields are preserved losslessly and separately; they are **never** verdict
eligible.

``claim_checks`` is optional: absence means no claim results were obtained.
SURE's current claim checker only produces confirmed / cannot confirm /
unverifiable assessments (``Not checked`` is mapped to unverifiable).  A
refutation is only ever accepted from independent conflicting evidence, never
from a claim assessment label alone.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Literal

from recheck.protocol.canonical import canonical_hash, ensure_finite_json, sha256_prefixed
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode

SURE_REPORT_MAJOR = 3

REQUIRED_FIELDS: tuple[str, ...] = (
    "schema_version",
    "project_fingerprint",
    "aggregate",
    "ready_for_hand_off",
    "must_caveat_requirements",
    "capability",
    "findings",
    "not_checked",
    "totals",
)
OPTIONAL_FIELDS: tuple[str, ...] = ("claim_checks", "caveat", "coverage_caveat")
KNOWN_FIELDS: frozenset[str] = frozenset(REQUIRED_FIELDS) | frozenset(OPTIONAL_FIELDS)

AGGREGATE_FIELDS = frozenset({"severity", "headline", "is_green"})
CAPABILITY_FIELDS = frozenset({"tier", "summary", "blind_spots", "evidence"})
CAPABILITY_EVIDENCE_FIELDS = frozenset(
    {"harnesses", "events", "window", "elsewhere", "truncated", "unreadable"}
)
CAPABILITY_WINDOW_FIELDS = frozenset({"oldest", "newest"})
FINDING_FIELDS = frozenset(
    {
        "id",
        "title",
        "what",
        "impact",
        "severity",
        "status",
        "next_action",
        "is_model_only",
        "evidence_anchors",
    }
)
ANCHOR_FIELDS = frozenset({"location", "locator", "subject"})
NOT_CHECKED_FIELDS = frozenset({"id", "title", "reason", "is_critical"})
CLAIM_CHECK_FIELDS = frozenset({"id", "claim_text", "claim_type", "assessment", "reason"})
TOTALS_FIELDS = frozenset({"checked", "skipped", "could_not_run", "open_findings"})

BLOCKING_SEVERITIES = frozenset({"must_fix", "must fix", "blocks_hand_off"})
CLOSED_FINDING_STATUSES = frozenset({"resolved", "fixed", "closed", "dismissed"})

NormalizedClaimAssessment = Literal["confirmed", "cannot_confirm", "unverifiable", "refuted"]


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_obj(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ProtocolError(
            ProtocolErrorCode.EXTERNAL_REPORT_INVALID,
            f"SURE report field {path} must be an object",
            details={"path": path, "type": type(value).__name__},
        )
    return value


def _require_str(value: Any, path: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        raise ProtocolError(
            ProtocolErrorCode.EXTERNAL_REPORT_INVALID,
            f"SURE report field {path} must be a {'string' if allow_empty else 'non-empty string'}",
            details={"path": path, "type": type(value).__name__},
        )
    return value


def _require_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise ProtocolError(
            ProtocolErrorCode.EXTERNAL_REPORT_INVALID,
            f"SURE report field {path} must be a boolean",
            details={"path": path, "type": type(value).__name__},
        )
    return value


def _require_int(value: Any, path: str, *, minimum: int = 0) -> int:
    if not _is_int(value) or value < minimum:
        raise ProtocolError(
            ProtocolErrorCode.EXTERNAL_REPORT_INVALID,
            f"SURE report field {path} must be an integer >= {minimum}",
            details={"path": path, "value": value},
        )
    return int(value)


def _require_list(value: Any, path: str) -> list[Any]:
    if not isinstance(value, list):
        raise ProtocolError(
            ProtocolErrorCode.EXTERNAL_REPORT_INVALID,
            f"SURE report field {path} must be a list",
            details={"path": path, "type": type(value).__name__},
        )
    return value


def _require_keys(obj: dict[str, Any], required: frozenset[str], path: str) -> None:
    missing = sorted(required - set(obj.keys()))
    if missing:
        raise ProtocolError(
            ProtocolErrorCode.MISSING_REQUIRED_FIELD,
            f"SURE report object {path} missing required field(s): {', '.join(missing)}",
            details={"path": path, "missing_fields": missing},
        )


def _capture_unknown(obj: dict[str, Any], known: frozenset[str], path: str, out: list[str]) -> None:
    for key in sorted(obj.keys()):
        if key not in known:
            out.append(f"{path}.{key}" if path else key)


@dataclass(frozen=True)
class SureAggregate:
    severity: str
    headline: str
    is_green: bool

    def to_dict(self) -> dict[str, Any]:
        return {"severity": self.severity, "headline": self.headline, "is_green": self.is_green}


@dataclass(frozen=True)
class SureCapability:
    tier: int
    summary: str
    blind_spots: tuple[str, ...]
    evidence: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "tier": self.tier,
            "summary": self.summary,
            "blind_spots": list(self.blind_spots),
        }
        if self.evidence is not None:
            payload["evidence"] = deepcopy(self.evidence)
        return payload


@dataclass(frozen=True)
class SureFinding:
    id: str
    title: str
    what: str
    impact: str
    severity: str
    status: str
    next_action: str
    is_model_only: bool
    evidence_anchors: tuple[dict[str, Any], ...] = ()

    @property
    def is_blocking(self) -> bool:
        return (
            self.severity.strip().lower() in BLOCKING_SEVERITIES
            and self.status.strip().lower() not in CLOSED_FINDING_STATUSES
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "what": self.what,
            "impact": self.impact,
            "severity": self.severity,
            "status": self.status,
            "next_action": self.next_action,
            "is_model_only": self.is_model_only,
            "evidence_anchors": [deepcopy(a) for a in self.evidence_anchors],
        }


@dataclass(frozen=True)
class SureNotChecked:
    id: str
    title: str
    reason: str
    is_critical: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "reason": self.reason,
            "is_critical": self.is_critical,
        }


@dataclass(frozen=True)
class SureClaimCheck:
    id: str
    claim_text: str
    claim_type: str
    assessment: str
    reason: str
    normalized_assessment: NormalizedClaimAssessment
    ignored_sure_refutation: bool = False
    unknown_assessment: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "claim_text": self.claim_text,
            "claim_type": self.claim_type,
            "assessment": self.assessment,
            "normalized_assessment": self.normalized_assessment,
            "reason": self.reason,
            "ignored_sure_refutation": self.ignored_sure_refutation,
            "unknown_assessment": self.unknown_assessment,
        }


@dataclass(frozen=True)
class SureTotals:
    checked: int
    skipped: int
    could_not_run: int
    open_findings: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "checked": self.checked,
            "skipped": self.skipped,
            "could_not_run": self.could_not_run,
            "open_findings": self.open_findings,
        }


def _normalize_claim_assessment(raw: str) -> tuple[NormalizedClaimAssessment, bool, bool]:
    """Return (normalized, ignored_sure_refutation, unknown_assessment)."""
    key = raw.strip().lower().replace("-", "_").replace(" ", "_")
    if key in ("confirmed", "confirm"):
        return "confirmed", False, False
    if key in ("cannot_confirm", "cant_confirm", "unconfirmed"):
        return "cannot_confirm", False, False
    if key in ("not_checked", "not_checkable", "unverifiable", "cannot_verify"):
        return "unverifiable", False, False
    if key in ("contradicted", "refuted"):
        # Current SURE check_claim does not produce refutations; a refutation
        # must come from independent conflicting evidence.  Never accept this
        # label as a refutation on its own.
        return "cannot_confirm", True, False
    return "unverifiable", False, True


@dataclass(frozen=True)
class ParsedSureReport:
    schema_version: int
    project_fingerprint: str
    aggregate: SureAggregate
    ready_for_hand_off: bool
    must_caveat_requirements: bool
    capability: SureCapability
    findings: tuple[SureFinding, ...]
    not_checked: tuple[SureNotChecked, ...]
    totals: SureTotals
    claim_checks: tuple[SureClaimCheck, ...] | None
    caveat: str | None
    coverage_caveat: str | None
    raw_report: dict[str, Any]
    raw_content_hash: str
    unknown_fields: dict[str, Any] = field(default_factory=dict)
    unknown_nested_fields: tuple[str, ...] = ()
    stage_fingerprint_digest: str | None = None

    @property
    def claim_checks_available(self) -> bool:
        return self.claim_checks is not None

    @property
    def critical_not_checked(self) -> tuple[SureNotChecked, ...]:
        return tuple(item for item in self.not_checked if item.is_critical)

    @property
    def blocking_findings(self) -> tuple[SureFinding, ...]:
        return tuple(f for f in self.findings if f.is_blocking)

    @property
    def effective_ready_for_hand_off(self) -> bool:
        """SURE's hand-off answer constrained by its own blocking findings.

        An unknown field cannot change this value.
        """
        return bool(self.ready_for_hand_off and not self.blocking_findings)

    def verdict_eligible_fields(self) -> dict[str, Any]:
        """Only validated known fields; ``unknown_fields`` are excluded."""
        return {
            "schema_version": self.schema_version,
            "project_fingerprint": self.project_fingerprint,
            "aggregate": self.aggregate.to_dict(),
            "ready_for_hand_off": self.ready_for_hand_off,
            "must_caveat_requirements": self.must_caveat_requirements,
            "capability": self.capability.to_dict(),
            "findings": [f.to_dict() for f in self.findings],
            "not_checked": [n.to_dict() for n in self.not_checked],
            "totals": self.totals.to_dict(),
            "claim_checks": [c.to_dict() for c in self.claim_checks] if self.claim_checks is not None else None,
            "caveat": self.caveat,
            "coverage_caveat": self.coverage_caveat,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self.verdict_eligible_fields()
        payload["raw_content_hash"] = self.raw_content_hash
        payload["unknown_fields"] = deepcopy(self.unknown_fields)
        payload["unknown_nested_fields"] = list(self.unknown_nested_fields)
        payload["raw_report"] = deepcopy(self.raw_report)
        payload["claim_checks_available"] = self.claim_checks_available
        payload["stage_fingerprint_digest"] = self.stage_fingerprint_digest
        return payload


def _extract_stage_fingerprint_digest(raw_envelope: dict[str, Any] | None) -> str | None:
    if not isinstance(raw_envelope, dict):
        return None
    details = raw_envelope.get("details")
    if not isinstance(details, dict):
        return None
    stages = details.get("stages")
    if not isinstance(stages, list):
        return None
    import re

    for stage in stages:
        if isinstance(stage, dict) and stage.get("stage") == "fingerprint":
            detail = stage.get("detail")
            if isinstance(detail, str):
                match = re.search(r"fingerprint\s+([0-9a-f]{64})", detail)
                if match:
                    return match.group(1)
    return None


def parse_json_report_v3(
    raw: Any,
    *,
    raw_envelope: dict[str, Any] | None = None,
) -> ParsedSureReport:
    """Parse and validate a SURE ``JsonReport`` schema_version 3 object.

    Raises ``ProtocolError`` with ``MISSING_REQUIRED_FIELD`` for missing
    required fields, ``UNKNOWN_MAJOR_VERSION`` for any other schema major,
    ``INVALID_SCHEMA_VERSION`` for a non-integer version, and
    ``EXTERNAL_REPORT_INVALID`` for structural violations.
    """
    if not isinstance(raw, dict):
        raise ProtocolError(
            ProtocolErrorCode.EXTERNAL_REPORT_INVALID,
            "SURE JsonReport must be a JSON object",
            details={"type": type(raw).__name__},
        )
    try:
        ensure_finite_json(raw, path="$")
    except ProtocolError as exc:
        raise ProtocolError(
            ProtocolErrorCode.EXTERNAL_REPORT_INVALID,
            f"SURE JsonReport contains a non-finite number: {exc.message}",
        ) from exc

    if "schema_version" not in raw:
        raise ProtocolError(
            ProtocolErrorCode.MISSING_REQUIRED_FIELD,
            "SURE JsonReport missing required field 'schema_version'",
            details={"missing_fields": ["schema_version"]},
        )
    schema_version = raw["schema_version"]
    if not _is_int(schema_version):
        raise ProtocolError(
            ProtocolErrorCode.INVALID_SCHEMA_VERSION,
            f"SURE JsonReport schema_version must be an integer, got {schema_version!r}",
            details={"schema_version": schema_version},
        )
    if schema_version != SURE_REPORT_MAJOR:
        raise ProtocolError(
            ProtocolErrorCode.UNKNOWN_MAJOR_VERSION,
            f"Unsupported SURE JsonReport schema_version={schema_version}; expected {SURE_REPORT_MAJOR}",
            details={"expected": SURE_REPORT_MAJOR, "actual": schema_version},
        )

    missing = [name for name in REQUIRED_FIELDS if name not in raw]
    if missing:
        raise ProtocolError(
            ProtocolErrorCode.MISSING_REQUIRED_FIELD,
            f"SURE JsonReport missing required field(s): {', '.join(missing)}",
            details={"missing_fields": missing},
        )

    unknown_fields: dict[str, Any] = {}
    for key, value in raw.items():
        if key not in KNOWN_FIELDS:
            unknown_fields[key] = deepcopy(value)

    nested_unknown: list[str] = []

    project_fingerprint = _require_str(raw["project_fingerprint"], "project_fingerprint")
    ready_for_hand_off = _require_bool(raw["ready_for_hand_off"], "ready_for_hand_off")
    must_caveat_requirements = _require_bool(raw["must_caveat_requirements"], "must_caveat_requirements")

    agg_raw = _require_obj(raw["aggregate"], "aggregate")
    _require_keys(agg_raw, AGGREGATE_FIELDS, "aggregate")
    _capture_unknown(agg_raw, AGGREGATE_FIELDS, "aggregate", nested_unknown)
    aggregate = SureAggregate(
        severity=_require_str(agg_raw["severity"], "aggregate.severity"),
        headline=_require_str(agg_raw["headline"], "aggregate.headline", allow_empty=True),
        is_green=_require_bool(agg_raw["is_green"], "aggregate.is_green"),
    )

    cap_raw = _require_obj(raw["capability"], "capability")
    _require_keys(cap_raw, CAPABILITY_FIELDS - {"evidence"}, "capability")
    _capture_unknown(cap_raw, CAPABILITY_FIELDS, "capability", nested_unknown)
    blind_spots_raw = _require_list(cap_raw["blind_spots"], "capability.blind_spots")
    blind_spots = tuple(
        _require_str(item, f"capability.blind_spots[{idx}]")
        for idx, item in enumerate(blind_spots_raw)
    )
    cap_evidence: dict[str, Any] | None = None
    if "evidence" in cap_raw and cap_raw["evidence"] is not None:
        ev_raw = _require_obj(cap_raw["evidence"], "capability.evidence")
        _capture_unknown(ev_raw, CAPABILITY_EVIDENCE_FIELDS, "capability.evidence", nested_unknown)
        for required_key in ("events", "elsewhere", "truncated", "unreadable"):
            if required_key not in ev_raw:
                raise ProtocolError(
                    ProtocolErrorCode.MISSING_REQUIRED_FIELD,
                    f"SURE report capability.evidence missing required field {required_key!r}",
                    details={"path": f"capability.evidence.{required_key}"},
                )
        _require_int(ev_raw["events"], "capability.evidence.events")
        _require_int(ev_raw["elsewhere"], "capability.evidence.elsewhere")
        _require_bool(ev_raw["truncated"], "capability.evidence.truncated")
        _require_bool(ev_raw["unreadable"], "capability.evidence.unreadable")
        harnesses_raw = ev_raw.get("harnesses", [])
        harnesses = _require_list(harnesses_raw, "capability.evidence.harnesses")
        if not all(isinstance(h, str) for h in harnesses):
            raise ProtocolError(
                ProtocolErrorCode.EXTERNAL_REPORT_INVALID,
                "capability.evidence.harnesses must contain strings",
            )
        window_raw = ev_raw.get("window")
        if window_raw is not None:
            window_obj = _require_obj(window_raw, "capability.evidence.window")
            _require_keys(window_obj, CAPABILITY_WINDOW_FIELDS, "capability.evidence.window")
            _capture_unknown(
                window_obj,
                CAPABILITY_WINDOW_FIELDS,
                "capability.evidence.window",
                nested_unknown,
            )
            _require_str(window_obj["oldest"], "capability.evidence.window.oldest")
            _require_str(window_obj["newest"], "capability.evidence.window.newest")
        cap_evidence = deepcopy(ev_raw)
    capability = SureCapability(
        tier=_require_int(cap_raw["tier"], "capability.tier"),
        summary=_require_str(cap_raw["summary"], "capability.summary", allow_empty=True),
        blind_spots=blind_spots,
        evidence=cap_evidence,
    )

    findings_raw = _require_list(raw["findings"], "findings")
    findings: list[SureFinding] = []
    for idx, item in enumerate(findings_raw):
        path = f"findings[{idx}]"
        finding_obj = _require_obj(item, path)
        _require_keys(finding_obj, FINDING_FIELDS, path)
        _capture_unknown(finding_obj, FINDING_FIELDS, path, nested_unknown)
        anchors_raw = _require_list(finding_obj["evidence_anchors"], f"{path}.evidence_anchors")
        anchors: list[dict[str, Any]] = []
        for a_idx, anchor in enumerate(anchors_raw):
            anchor_path = f"{path}.evidence_anchors[{a_idx}]"
            anchor_obj = _require_obj(anchor, anchor_path)
            _require_keys(anchor_obj, ANCHOR_FIELDS, anchor_path)
            _capture_unknown(anchor_obj, ANCHOR_FIELDS, anchor_path, nested_unknown)
            anchors.append(
                {
                    "location": _require_str(anchor_obj["location"], f"{anchor_path}.location", allow_empty=True),
                    "locator": _require_str(anchor_obj["locator"], f"{anchor_path}.locator", allow_empty=True),
                    "subject": _require_str(anchor_obj["subject"], f"{anchor_path}.subject"),
                }
            )
        findings.append(
            SureFinding(
                id=_require_str(finding_obj["id"], f"{path}.id"),
                title=_require_str(finding_obj["title"], f"{path}.title", allow_empty=True),
                what=_require_str(finding_obj["what"], f"{path}.what", allow_empty=True),
                impact=_require_str(finding_obj["impact"], f"{path}.impact", allow_empty=True),
                severity=_require_str(finding_obj["severity"], f"{path}.severity"),
                status=_require_str(finding_obj["status"], f"{path}.status"),
                next_action=_require_str(finding_obj["next_action"], f"{path}.next_action", allow_empty=True),
                is_model_only=_require_bool(finding_obj["is_model_only"], f"{path}.is_model_only"),
                evidence_anchors=tuple(anchors),
            )
        )

    not_checked_raw = _require_list(raw["not_checked"], "not_checked")
    not_checked: list[SureNotChecked] = []
    for idx, item in enumerate(not_checked_raw):
        path = f"not_checked[{idx}]"
        nc_obj = _require_obj(item, path)
        _require_keys(nc_obj, NOT_CHECKED_FIELDS, path)
        _capture_unknown(nc_obj, NOT_CHECKED_FIELDS, path, nested_unknown)
        not_checked.append(
            SureNotChecked(
                id=_require_str(nc_obj["id"], f"{path}.id"),
                title=_require_str(nc_obj["title"], f"{path}.title", allow_empty=True),
                reason=_require_str(nc_obj["reason"], f"{path}.reason", allow_empty=True),
                is_critical=_require_bool(nc_obj["is_critical"], f"{path}.is_critical"),
            )
        )

    totals_raw = _require_obj(raw["totals"], "totals")
    _require_keys(totals_raw, TOTALS_FIELDS, "totals")
    _capture_unknown(totals_raw, TOTALS_FIELDS, "totals", nested_unknown)
    totals = SureTotals(
        checked=_require_int(totals_raw["checked"], "totals.checked"),
        skipped=_require_int(totals_raw["skipped"], "totals.skipped"),
        could_not_run=_require_int(totals_raw["could_not_run"], "totals.could_not_run"),
        open_findings=_require_int(totals_raw["open_findings"], "totals.open_findings"),
    )

    claim_checks: tuple[SureClaimCheck, ...] | None = None
    if "claim_checks" in raw:
        cc_list = _require_list(raw["claim_checks"], "claim_checks")
        parsed_claims: list[SureClaimCheck] = []
        for idx, item in enumerate(cc_list):
            path = f"claim_checks[{idx}]"
            cc_obj = _require_obj(item, path)
            _require_keys(cc_obj, CLAIM_CHECK_FIELDS, path)
            _capture_unknown(cc_obj, CLAIM_CHECK_FIELDS, path, nested_unknown)
            assessment = _require_str(cc_obj["assessment"], f"{path}.assessment")
            normalized, ignored_ref, unknown_assess = _normalize_claim_assessment(assessment)
            parsed_claims.append(
                SureClaimCheck(
                    id=_require_str(cc_obj["id"], f"{path}.id"),
                    claim_text=_require_str(cc_obj["claim_text"], f"{path}.claim_text", allow_empty=True),
                    claim_type=_require_str(cc_obj["claim_type"], f"{path}.claim_type", allow_empty=True),
                    assessment=assessment,
                    reason=_require_str(cc_obj["reason"], f"{path}.reason", allow_empty=True),
                    normalized_assessment=normalized,
                    ignored_sure_refutation=ignored_ref,
                    unknown_assessment=unknown_assess,
                )
            )
        claim_checks = tuple(parsed_claims)

    caveat_raw = raw.get("caveat")
    if caveat_raw is not None and not isinstance(caveat_raw, str):
        raise ProtocolError(
            ProtocolErrorCode.EXTERNAL_REPORT_INVALID,
            "SURE report field caveat must be a string or null",
        )
    coverage_caveat_raw = raw.get("coverage_caveat")
    if coverage_caveat_raw is not None and not isinstance(coverage_caveat_raw, str):
        raise ProtocolError(
            ProtocolErrorCode.EXTERNAL_REPORT_INVALID,
            "SURE report field coverage_caveat must be a string or null",
        )

    raw_copy = deepcopy(raw)
    try:
        raw_hash = canonical_hash(raw_copy)
    except Exception as exc:  # noqa: BLE001
        raise ProtocolError(
            ProtocolErrorCode.EXTERNAL_REPORT_INVALID,
            f"SURE report could not be canonicalised: {exc}",
        ) from exc

    return ParsedSureReport(
        schema_version=SURE_REPORT_MAJOR,
        project_fingerprint=project_fingerprint,
        aggregate=aggregate,
        ready_for_hand_off=ready_for_hand_off,
        must_caveat_requirements=must_caveat_requirements,
        capability=capability,
        findings=tuple(findings),
        not_checked=tuple(not_checked),
        totals=totals,
        claim_checks=claim_checks,
        caveat=caveat_raw,
        coverage_caveat=coverage_caveat_raw,
        raw_report=raw_copy,
        raw_content_hash=raw_hash,
        unknown_fields=unknown_fields,
        unknown_nested_fields=tuple(nested_unknown),
        stage_fingerprint_digest=_extract_stage_fingerprint_digest(raw_envelope),
    )


def assess_claim_with_independent_evidence(
    claim: SureClaimCheck,
    *,
    independent_conflict_evidence: tuple[dict[str, Any], ...] | list[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Evaluate one claim, accepting refutation only from independent evidence.

    SURE's ``claim_checks`` assessment can confirm, fail to confirm, or report
    unverifiable.  A ``contradicted`` label from a claim_check is deliberately
    ignored as a refutation: refutation must arrive as independent conflicting
    evidence (for example a failing fixed-check receipt or other domain evidence
    pointing at the same claim).
    """
    conflicts = [item for item in independent_conflict_evidence if bool(item)]
    if conflicts:
        return {
            "id": claim.id,
            "outcome": "refuted",
            "source": "independent_conflict_evidence",
            "sure_assessment": claim.assessment,
            "normalized_sure_assessment": claim.normalized_assessment,
            "independent_conflict_count": len(conflicts),
            "independent_conflict_evidence": deepcopy(conflicts),
            "ignored_sure_refutation": claim.ignored_sure_refutation,
        }
    outcome: NormalizedClaimAssessment = claim.normalized_assessment
    if outcome == "refuted":  # defensive: never produced by normalization
        outcome = "cannot_confirm"
    return {
        "id": claim.id,
        "outcome": outcome,
        "source": "sure_claim_check" if outcome == "confirmed" else "insufficient_evidence",
        "sure_assessment": claim.assessment,
        "normalized_sure_assessment": claim.normalized_assessment,
        "independent_conflict_count": 0,
        "independent_conflict_evidence": [],
        "ignored_sure_refutation": claim.ignored_sure_refutation,
    }


def evaluate_claims(
    report: ParsedSureReport,
    *,
    independent_conflicts_by_claim: dict[str, tuple[dict[str, Any], ...] | list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Summarise claim results; absent ``claim_checks`` means no claim results."""
    conflicts = independent_conflicts_by_claim or {}
    if report.claim_checks is None:
        return {
            "claim_checks_available": False,
            "reason": "claim_checks_absent: no claim results obtained",
            "assessments": [],
        }
    assessments = [
        assess_claim_with_independent_evidence(
            claim, independent_conflict_evidence=conflicts.get(claim.id, ())
        )
        for claim in report.claim_checks
    ]
    return {
        "claim_checks_available": True,
        "reason": None,
        "assessments": assessments,
    }


def extract_report_from_envelope(envelope: Any) -> dict[str, Any]:
    """Extract ``details.report`` from a SURE CLI JSON frame."""
    if not isinstance(envelope, dict):
        raise ProtocolError(
            ProtocolErrorCode.SURE_CLI_ERROR,
            "SURE CLI output envelope must be a JSON object",
        )
    details = envelope.get("details")
    if not isinstance(details, dict):
        raise ProtocolError(
            ProtocolErrorCode.SURE_CLI_ERROR,
            "SURE CLI frame missing details object",
        )
    report = details.get("report")
    if not isinstance(report, dict):
        raise ProtocolError(
            ProtocolErrorCode.SURE_CLI_ERROR,
            "SURE CLI frame missing details.report object",
        )
    return report
