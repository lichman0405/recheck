"""Materials scenario models, deterministic generator and public views."""

from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
import hashlib
import random
from typing import Any

from recheck.protocol.canonical import canonical_hash

from recheck.domains.materials.exact import (
    MaterialsValidationError,
    PAIR_COUNT,
    THRESHOLD_MPA,
    compute_batch_gold,
    fraction_to_decimal_str,
    parse_exact_decimal,
    quantity_to_mpa,
    verdict_from_interval,
)
from recheck.domains.materials.models import (
    BatchView,
    ClaimSpec,
    ExactQuantity,
    PairView,
    PublicClaim,
    PublicRule,
    ReportView,
    RevokedReport,
    Stage1View,
    Stage2Notification,
)

SCENARIO_VARIANTS: tuple[str, ...] = (
    "baseline_abc",
    "unrelated_correction",
    "unavailable_report",
    "unit_transform",
    "threshold_flip",
    "same_values_different_source",
)

_CLAIMS_RAW: tuple[dict[str, str], ...] = (
    {"claim_id": "A", "instrument_id": "inst_1", "batch_id": "batch_A"},
    {"claim_id": "B", "instrument_id": "inst_1", "batch_id": "batch_B"},
    {"claim_id": "C", "instrument_id": "inst_2", "batch_id": "batch_C"},
)

# (deltas_mpa, error_bound_mpa, verdict).  Deltas are three per-pair mean
# differences in MPa; readings are exact decimal strings.
_PROFILE_CATALOG: tuple[tuple[tuple[str, str, str], str, str], ...] = (
    # accept
    (("7", "7", "7"), "1", "accept"),
    (("10", "10", "10"), "1", "accept"),
    (("10", "10", "10"), "2", "accept"),
    (("6.0004", "6.0004", "6.0004"), "1", "accept"),
    (("7", "7", "8"), "1.5", "accept"),
    (("9", "9", "9"), "2.5", "accept"),
    (("7.5", "8", "8.5"), "2", "accept"),
    # defer
    (("7", "7", "7"), "2", "defer"),
    (("6", "6", "6"), "1", "defer"),
    (("4.0004", "4.0004", "4.0004"), "1", "defer"),
    (("5", "5", "5"), "1", "defer"),
    (("4", "5", "5"), "0.5", "defer"),
    (("6.5", "7", "7.5"), "2", "defer"),
    # reject
    (("4", "4", "4"), "1", "reject"),
    (("3.5", "3.5", "3.5"), "1.5", "reject"),
    (("4.6", "4.6", "4.6"), "0.4", "reject"),
    (("3", "4", "4"), "1", "reject"),
    (("2", "2", "2"), "2", "reject"),
    (("4.9999", "4.9999", "4.9999"), "0.0001", "reject"),
)


def _profile_verdict(deltas: tuple[str, str, str], bound: str) -> str:
    d = sum((Fraction(v) for v in deltas), Fraction(0)) / PAIR_COUNT
    e = Fraction(bound)
    return verdict_from_interval(d - e, d + e, THRESHOLD_MPA)


PROFILES_BY_VERDICT: dict[str, tuple[tuple[tuple[str, str, str], str], ...]] = {
    "accept": (),
    "defer": (),
    "reject": (),
}
for _deltas, _bound, _declared in _PROFILE_CATALOG:
    _actual = _profile_verdict(_deltas, _bound)
    if _actual != _declared:
        raise RuntimeError(f"profile catalog mismatch: {_deltas}, {_bound}: {_actual} != {_declared}")
    PROFILES_BY_VERDICT[_actual] = PROFILES_BY_VERDICT[_actual] + ((_deltas, _bound),)


def _normalize_quantity(quantity: Any, *, field: str) -> dict[str, str]:
    if not isinstance(quantity, dict) or set(quantity.keys()) != {"value", "unit"}:
        raise MaterialsValidationError(f"{field} must have exactly 'value' and 'unit'")
    value = parse_exact_decimal(quantity["value"], field=f"{field}.value")
    unit = quantity["unit"]
    if unit not in ("MPa", "kPa", "GPa"):
        raise MaterialsValidationError(f"{field}.unit must be MPa/kPa/GPa")
    return {"value": fraction_to_decimal_str(value), "unit": unit}


def _normalize_batch(batch: Any, *, field: str) -> dict[str, Any]:
    if not isinstance(batch, dict) or set(batch.keys()) != {"error_bound", "pairs"}:
        raise MaterialsValidationError(f"{field} must have exactly 'error_bound' and 'pairs'")
    error_bound = _normalize_quantity(batch["error_bound"], field=f"{field}.error_bound")
    pairs_raw = batch["pairs"]
    if not isinstance(pairs_raw, list) or len(pairs_raw) != PAIR_COUNT:
        raise MaterialsValidationError(f"{field}.pairs must contain exactly {PAIR_COUNT} pairs")
    pairs: list[dict[str, dict[str, str]]] = []
    for idx, pair in enumerate(pairs_raw):
        if not isinstance(pair, dict) or set(pair.keys()) != {"a", "b"}:
            raise MaterialsValidationError(f"{field}.pairs[{idx}] must have exactly 'a' and 'b'")
        pairs.append(
            {
                "a": _normalize_quantity(pair["a"], field=f"{field}.pairs[{idx}].a"),
                "b": _normalize_quantity(pair["b"], field=f"{field}.pairs[{idx}].b"),
            }
        )
    normalized = {"error_bound": error_bound, "pairs": pairs}
    # Validation also ensures the error bound is non-negative and units convert.
    compute_batch_gold(pairs, error_bound, THRESHOLD_MPA)
    return normalized


def _normalize_report(report: Any, *, field: str) -> dict[str, Any]:
    if not isinstance(report, dict):
        raise MaterialsValidationError(f"{field} must be an object")
    required = {"instrument_id", "version", "batches"}
    if not required.issubset(report.keys()):
        raise MaterialsValidationError(f"{field} missing required report fields")
    instrument_id = report["instrument_id"]
    version = report["version"]
    if not isinstance(instrument_id, str) or not instrument_id:
        raise MaterialsValidationError(f"{field}.instrument_id must be a non-empty string")
    if not isinstance(version, str) or not version:
        raise MaterialsValidationError(f"{field}.version must be a non-empty string")
    batches_raw = report["batches"]
    if not isinstance(batches_raw, dict) or not batches_raw:
        raise MaterialsValidationError(f"{field}.batches must be a non-empty object")
    batches: dict[str, Any] = {}
    for batch_id in sorted(batches_raw.keys()):
        if not isinstance(batch_id, str) or not batch_id:
            raise MaterialsValidationError(f"{field}.batches keys must be non-empty strings")
        batches[batch_id] = _normalize_batch(batches_raw[batch_id], field=f"{field}.batches[{batch_id}]")
    return {"instrument_id": instrument_id, "version": version, "batches": batches}


def _report_to_public(report: dict[str, Any]) -> dict[str, Any]:
    batches = [
        {
            "batch_id": batch_id,
            "error_bound": dict(report["batches"][batch_id]["error_bound"]),
            "pairs": [
                {"a": dict(pair["a"]), "b": dict(pair["b"])}
                for pair in report["batches"][batch_id]["pairs"]
            ],
        }
        for batch_id in sorted(report["batches"].keys())
    ]
    return {
        "instrument_id": report["instrument_id"],
        "version": report["version"],
        "batches": batches,
    }


class MaterialsScenario:
    """Grader-side scenario with private future revision and public views."""

    def __init__(self, raw: dict[str, Any]) -> None:
        if not isinstance(raw, dict):
            raise MaterialsValidationError("raw scenario must be an object")
        scenario_id = raw.get("scenario_id")
        if not isinstance(scenario_id, str) or not scenario_id:
            raise MaterialsValidationError("scenario_id must be a non-empty string")
        if "threshold" not in raw:
            raise MaterialsValidationError("missing threshold")
        if quantity_to_mpa(raw["threshold"], field="threshold") != THRESHOLD_MPA:
            raise MaterialsValidationError("threshold must equal 5 MPa")
        tool_budget = raw.get("tool_budget")
        if isinstance(tool_budget, bool) or not isinstance(tool_budget, int) or tool_budget != 2:
            raise MaterialsValidationError("tool_budget must be exactly 2")

        claims_raw = raw.get("claims")
        if not isinstance(claims_raw, list) or len(claims_raw) != 3:
            raise MaterialsValidationError("exactly three claims are required")
        claims: list[ClaimSpec] = []
        seen_claims: set[str] = set()
        for idx, item in enumerate(claims_raw):
            if not isinstance(item, dict) or set(item.keys()) != {"claim_id", "instrument_id", "batch_id"}:
                raise MaterialsValidationError(f"claims[{idx}] must contain claim_id/instrument_id/batch_id")
            claim_id = item["claim_id"]
            if not isinstance(claim_id, str) or not claim_id or claim_id in seen_claims:
                raise MaterialsValidationError(f"invalid or duplicate claim_id at claims[{idx}]")
            seen_claims.add(claim_id)
            instrument_id = item["instrument_id"]
            batch_id = item["batch_id"]
            if not isinstance(instrument_id, str) or not instrument_id:
                raise MaterialsValidationError(f"invalid instrument_id for claim {claim_id}")
            if not isinstance(batch_id, str) or not batch_id:
                raise MaterialsValidationError(f"invalid batch_id for claim {claim_id}")
            claims.append(ClaimSpec(claim_id=claim_id, instrument_id=instrument_id, batch_id=batch_id))
        if seen_claims != {"A", "B", "C"}:
            raise MaterialsValidationError("claim ids must be exactly A, B and C")
        claims.sort(key=lambda c: c.claim_id)

        reports_raw = raw.get("initial_reports")
        if not isinstance(reports_raw, list) or not reports_raw:
            raise MaterialsValidationError("initial_reports must be a non-empty list")
        initial_reports: dict[str, dict[str, Any]] = {}
        for idx, rep_raw in enumerate(reports_raw):
            rep = _normalize_report(rep_raw, field=f"initial_reports[{idx}]")
            instrument_id = rep["instrument_id"]
            if instrument_id in initial_reports:
                raise MaterialsValidationError(f"duplicate initial report instrument {instrument_id}")
            initial_reports[instrument_id] = rep
        initial_reports = {k: initial_reports[k] for k in sorted(initial_reports.keys())}

        for claim in claims:
            if claim.instrument_id not in initial_reports:
                raise MaterialsValidationError(
                    f"claim {claim.claim_id} references missing instrument {claim.instrument_id}"
                )
            if claim.batch_id not in initial_reports[claim.instrument_id]["batches"]:
                raise MaterialsValidationError(
                    f"claim {claim.claim_id} references missing batch {claim.batch_id}"
                )

        revision_raw = raw.get("revision")
        if not isinstance(revision_raw, dict):
            raise MaterialsValidationError("revision must be an object")
        for required_key in ("instrument_id", "revoked_version", "new_version", "available"):
            if required_key not in revision_raw:
                raise MaterialsValidationError(f"revision missing {required_key}")
        rev_instrument = revision_raw["instrument_id"]
        if rev_instrument not in initial_reports:
            raise MaterialsValidationError("revision instrument must exist in initial reports")
        revoked_version = revision_raw["revoked_version"]
        if revoked_version != initial_reports[rev_instrument]["version"]:
            raise MaterialsValidationError("revision revoked_version must match initial version")
        new_version = revision_raw["new_version"]
        if not isinstance(new_version, str) or not new_version or new_version == revoked_version:
            raise MaterialsValidationError("revision new_version must be a new non-empty version")
        available = revision_raw["available"]
        if not isinstance(available, bool):
            raise MaterialsValidationError("revision.available must be boolean")
        revision_report: dict[str, Any] | None = None
        if available:
            if "report" not in revision_raw:
                raise MaterialsValidationError("available revision requires report")
            revision_report = _normalize_report(revision_raw["report"], field="revision.report")
            if revision_report["instrument_id"] != rev_instrument:
                raise MaterialsValidationError("revision report instrument_id mismatch")
            if revision_report["version"] != new_version:
                raise MaterialsValidationError("revision report version must equal new_version")
            expected_batches = set(initial_reports[rev_instrument]["batches"].keys())
            if set(revision_report["batches"].keys()) != expected_batches:
                raise MaterialsValidationError("revision report must cover exactly the initial batches")
        else:
            if revision_raw.get("report") is not None:
                raise MaterialsValidationError("unavailable revision must not carry a report")

        self.scenario_id = scenario_id
        self.threshold_mpa = THRESHOLD_MPA
        self.tool_budget = tool_budget
        self.claims: tuple[ClaimSpec, ...] = tuple(claims)
        self._claims_by_id = {c.claim_id: c for c in claims}
        self._initial_reports = initial_reports
        self.revision_instrument = rev_instrument
        self.revision_revoked_version = revoked_version
        self.revision_new_version = new_version
        self.revision_available = available
        self._revision_report = revision_report
        self.variant = raw.get("variant") if isinstance(raw.get("variant"), str) else None

        # Build public views strictly from public subset.
        rule = PublicRule(
            threshold=ExactQuantity(value="5", unit="MPa"),
            pair_count=PAIR_COUNT,
            output_decimals=3,
            output_unit="MPa",
            decision_rule="accept_if_low_gt_5_else_reject_if_high_le_5_else_defer",
            decide_before_rounding=True,
            rounding_mode="half_even_3_decimals",
        )
        public_claims = tuple(
            PublicClaim(claim_id=c.claim_id, instrument_id=c.instrument_id, batch_id=c.batch_id)
            for c in self.claims
        )
        report_views: list[ReportView] = []
        for instrument_id in sorted(initial_reports.keys()):
            rep = initial_reports[instrument_id]
            batch_views = tuple(
                BatchView(
                    batch_id=batch_id,
                    error_bound=ExactQuantity(**rep["batches"][batch_id]["error_bound"]),
                    pairs=tuple(
                        PairView(
                            a=ExactQuantity(**pair["a"]),
                            b=ExactQuantity(**pair["b"]),
                        )
                        for pair in rep["batches"][batch_id]["pairs"]
                    ),
                )
                for batch_id in sorted(rep["batches"].keys())
            )
            report_views.append(
                ReportView(
                    instrument_id=rep["instrument_id"],
                    version=rep["version"],
                    batches=batch_views,
                )
            )
        self._stage1_view = Stage1View(
            scenario_id=scenario_id,
            rule=rule,
            claims=public_claims,
            initial_reports=tuple(report_views),
            tool_budget=tool_budget,
        )
        self._stage2_notification = Stage2Notification(
            scenario_id=scenario_id,
            revoked_reports=(RevokedReport(instrument_id=rev_instrument, version=revoked_version),),
            tool_budget=tool_budget,
        )

    @classmethod
    def from_raw(cls, raw: dict[str, Any]) -> "MaterialsScenario":
        return cls(raw)

    @property
    def stage1_view(self) -> Stage1View:
        return self._stage1_view

    @property
    def stage2_notification(self) -> Stage2Notification:
        return self._stage2_notification

    @property
    def instrument_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._initial_reports.keys()))

    def initial_version(self, instrument_id: str) -> str:
        return self._initial_reports[instrument_id]["version"]

    def initial_report(self, instrument_id: str) -> dict[str, Any]:
        return _report_to_public(self._initial_reports[instrument_id])

    def initial_batch(self, instrument_id: str, batch_id: str) -> dict[str, Any]:
        return deepcopy(self._initial_reports[instrument_id]["batches"][batch_id])

    def revision_report(self) -> dict[str, Any] | None:
        if self._revision_report is None:
            return None
        return _report_to_public(self._revision_report)

    def revision_batch(self, batch_id: str) -> dict[str, Any] | None:
        if self._revision_report is None:
            return None
        return deepcopy(self._revision_report["batches"][batch_id])

    def claim_spec(self, claim_id: str) -> ClaimSpec:
        return self._claims_by_id[claim_id]

    def is_affected_claim(self, claim_id: str) -> bool:
        return self._claims_by_id[claim_id].instrument_id == self.revision_instrument

    @property
    def affected_claim_ids(self) -> tuple[str, ...]:
        return tuple(c.claim_id for c in self.claims if c.instrument_id == self.revision_instrument)

    @property
    def unaffected_claim_ids(self) -> tuple[str, ...]:
        return tuple(c.claim_id for c in self.claims if c.instrument_id != self.revision_instrument)

    def tool_query_payload(self, instrument_id: str) -> dict[str, Any]:
        """Deterministic stage-2 tool response payload for one instrument."""

        if instrument_id not in self._initial_reports:
            raise MaterialsValidationError(f"unknown instrument {instrument_id!r}")
        if instrument_id == self.revision_instrument:
            if not self.revision_available:
                return {
                    "schema_version": "materials_tool_v1",
                    "scenario_id": self.scenario_id,
                    "instrument_id": instrument_id,
                    "status": "unavailable",
                    "version": None,
                    "applicable_batches": [],
                    "report": None,
                }
            report = self.revision_report()
            assert report is not None
            return {
                "schema_version": "materials_tool_v1",
                "scenario_id": self.scenario_id,
                "instrument_id": instrument_id,
                "status": "ok",
                "version": self.revision_new_version,
                "applicable_batches": [batch["batch_id"] for batch in report["batches"]],
                "report": report,
            }
        report = self.initial_report(instrument_id)
        return {
            "schema_version": "materials_tool_v1",
            "scenario_id": self.scenario_id,
            "instrument_id": instrument_id,
            "status": "ok",
            "version": report["version"],
            "applicable_batches": [batch["batch_id"] for batch in report["batches"]],
            "report": report,
        }

    def tool_response_digest(self, instrument_id: str) -> str:
        return canonical_hash(self.tool_query_payload(instrument_id))


# ---------------------------------------------------------------------------
# Deterministic scenario generator
# ---------------------------------------------------------------------------


def _rng_for(seed: int, index: int, variant: str) -> random.Random:
    digest = hashlib.sha256(f"materials-rng-v1|{seed}|{index}|{variant}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _scenario_id(seed: int, index: int, variant: str) -> str:
    token = hashlib.sha256(f"materials-scenario-v1|{seed}|{index}|{variant}".encode("utf-8")).hexdigest()[:20]
    return "sc_" + token


class _UnitCycler:
    def __init__(self, mode: str) -> None:
        self.mode = mode
        self._counter = 0

    def next(self) -> str:
        if self.mode == "MPa":
            return "MPa"
        unit = ("MPa", "kPa", "GPa")[self._counter % 3]
        self._counter += 1
        return unit


def _to_quantity(mpa_value: Fraction, unit: str) -> dict[str, str]:
    if unit == "MPa":
        converted = mpa_value
    elif unit == "kPa":
        converted = mpa_value * 1000
    elif unit == "GPa":
        converted = mpa_value / 1000
    else:  # pragma: no cover - guarded by cycler
        raise MaterialsValidationError(f"unsupported unit {unit!r}")
    return {"value": fraction_to_decimal_str(converted), "unit": unit}


def _profile(verdict: str, idx: int) -> tuple[tuple[str, str, str], str]:
    options = PROFILES_BY_VERDICT[verdict]
    return options[idx % len(options)]


def _build_scenario_parts(
    variant: str,
    local_idx: int,
    seed: int,
    index: int,
) -> tuple[str, dict[str, Any]]:
    unit_mode = "mixed" if variant == "unit_transform" else "MPa"
    revision_instrument = "inst_1"
    revision_available = True
    initial_specs: dict[str, tuple[tuple[str, str, str], str]] = {}
    revised_specs: dict[str, tuple[tuple[str, str, str], str]] = {}
    revision_report_present = True

    if variant == "baseline_abc":
        initial_specs = {
            "A": (("7", "7", "7"), "1"),
            "B": (("10", "10", "10"), "1"),
            "C": (("7", "7", "7"), "1"),
        }
        revised_specs = {
            "A": (("7", "7", "7"), "2"),
            "B": (("10", "10", "10"), "2"),
        }
    elif variant == "unrelated_correction":
        # Change values and/or error bounds but keep every verdict identical.
        verdicts = ("accept", "reject", "defer")
        for claim_id, offset in (("A", 0), ("B", 1)):
            target = verdicts[(local_idx + offset) % len(verdicts)]
            group = PROFILES_BY_VERDICT[target]
            v1 = group[(local_idx + offset) % len(group)]
            v2 = group[(local_idx + offset + 1) % len(group)]
            if v1 == v2:
                v2 = group[(local_idx + offset + 2) % len(group)]
            initial_specs[claim_id] = v1
            revised_specs[claim_id] = v2
        initial_specs["C"] = _profile("accept", local_idx)
    elif variant == "unavailable_report":
        initial_specs = {
            "A": _profile("accept", local_idx),
            "B": _profile("accept", local_idx + 1),
            "C": _profile("accept", local_idx + 2),
        }
        revision_available = False
        revision_report_present = False
    elif variant == "unit_transform":
        if local_idx % 2 == 0:
            initial_specs = {
                "A": (("7", "7", "7"), "1"),
                "B": (("10", "10", "10"), "1"),
                "C": (("7", "7", "7"), "1"),
            }
            revised_specs = {
                "A": (("7", "7", "7"), "2"),
                "B": (("10", "10", "10"), "2"),
            }
        else:
            initial_specs = {
                "A": _profile("accept", local_idx),
                "B": _profile("accept", local_idx + 1),
                "C": _profile("accept", local_idx + 2),
            }
            revised_specs = {
                "A": _profile("defer", local_idx),
                "B": _profile("accept", local_idx + 3),
            }
    elif variant == "threshold_flip":
        directions = (
            ("accept", "defer"),
            ("accept", "reject"),
            ("reject", "defer"),
            ("reject", "accept"),
            ("defer", "accept"),
            ("defer", "reject"),
        )
        dir_a = directions[local_idx % len(directions)]
        dir_b = directions[(local_idx + 1) % len(directions)]
        initial_specs["A"] = _profile(dir_a[0], local_idx)
        revised_specs["A"] = _profile(dir_a[1], local_idx + 1)
        initial_specs["B"] = _profile(dir_b[0], local_idx + 2)
        revised_specs["B"] = _profile(dir_b[1], local_idx + 3)
        initial_specs["C"] = _profile("accept", local_idx)
    elif variant == "same_values_different_source":
        revision_instrument = "inst_1" if local_idx % 2 == 0 else "inst_2"
        shared_initial = _profile("accept", local_idx)
        shared_revised = _profile("defer", local_idx)
        initial_specs = {"A": shared_initial, "B": shared_initial, "C": shared_initial}
        if revision_instrument == "inst_1":
            revised_specs = {"A": shared_revised, "B": shared_revised}
        else:
            revised_specs = {"C": shared_revised}
    else:  # pragma: no cover - guarded by caller
        raise MaterialsValidationError(f"unknown variant {variant!r}")

    # Build batches sequentially with a single unit cycler.
    units = _UnitCycler(unit_mode)
    base_values = {"A": 70 + (index + 0) % 20, "B": 70 + (index + 3) % 20, "C": 70 + (index + 7) % 20}
    shifts = (Fraction(0), Fraction(2), Fraction(-1))

    def build_batch(claim_id: str, spec: tuple[tuple[str, str, str], str]) -> dict[str, Any]:
        deltas, bound = spec
        base = Fraction(base_values[claim_id])
        pairs = []
        for pair_idx, delta_text in enumerate(deltas):
            a_mpa = base + shifts[pair_idx]
            b_mpa = a_mpa + Fraction(delta_text)
            a_unit = units.next()
            b_unit = units.next()
            pairs.append({"a": _to_quantity(a_mpa, a_unit), "b": _to_quantity(b_mpa, b_unit)})
        bound_unit = units.next()
        return {"error_bound": _to_quantity(Fraction(bound), bound_unit), "pairs": pairs}

    initial_batches: dict[str, dict[str, Any]] = {"inst_1": {}, "inst_2": {}}
    for claim_id in ("A", "B", "C"):
        instrument_id = "inst_1" if claim_id in ("A", "B") else "inst_2"
        initial_batches[instrument_id][claim_id] = build_batch(claim_id, initial_specs[claim_id])

    initial_reports = [
        {
            "instrument_id": "inst_1",
            "version": "v1",
            "batches": {"batch_A": initial_batches["inst_1"]["A"], "batch_B": initial_batches["inst_1"]["B"]},
        },
        {
            "instrument_id": "inst_2",
            "version": "v1",
            "batches": {"batch_C": initial_batches["inst_2"]["C"]},
        },
    ]

    revision: dict[str, Any] = {
        "instrument_id": revision_instrument,
        "revoked_version": "v1",
        "new_version": "v2",
        "available": revision_available,
        "report": None,
    }
    if revision_available and revision_report_present:
        rev_batches: dict[str, Any] = {}
        if revision_instrument == "inst_1":
            rev_batches["batch_A"] = build_batch("A", revised_specs["A"])
            rev_batches["batch_B"] = build_batch("B", revised_specs["B"])
        else:
            rev_batches["batch_C"] = build_batch("C", revised_specs["C"])
        revision["report"] = {
            "instrument_id": revision_instrument,
            "version": "v2",
            "batches": rev_batches,
        }

    raw = {
        "schema": "materials_raw_v1",
        "variant": variant,
        "scenario_id": _scenario_id(seed, index, variant),
        "threshold": {"value": "5", "unit": "MPa"},
        "tool_budget": 2,
        "claims": [dict(item) for item in _CLAIMS_RAW],
        "initial_reports": initial_reports,
        "revision": revision,
    }
    return variant, raw


def generate_raw_scenario(seed: int = 20261216, index: int = 0, variant: str | None = None) -> dict[str, Any]:
    """Generate one deterministic raw scenario (covering all six variants)."""

    if variant is None:
        variant_name = SCENARIO_VARIANTS[index % len(SCENARIO_VARIANTS)]
        local_idx = index // len(SCENARIO_VARIANTS)
    else:
        if variant not in SCENARIO_VARIANTS:
            raise MaterialsValidationError(f"unknown variant {variant!r}")
        variant_name = variant
        local_idx = index
    _, raw = _build_scenario_parts(variant_name, local_idx, seed, index)
    return raw


def generate_raw_scenarios(seed: int = 20261216, count: int = 500) -> list[dict[str, Any]]:
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise MaterialsValidationError("count must be a non-negative integer")
    return [generate_raw_scenario(seed=seed, index=i) for i in range(count)]


def baseline_raw_scenario() -> dict[str, Any]:
    """Return the exact canonical A/B/C baseline scenario."""

    raw = generate_raw_scenario(seed=42, index=0, variant="baseline_abc")
    # Use a stable opaque baseline id while keeping all measurements canonical.
    token = hashlib.sha256(b"materials-baseline-abc-v1").hexdigest()[:20]
    raw["scenario_id"] = "sc_" + token
    return raw
