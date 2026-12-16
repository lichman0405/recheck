"""Frozen dual-domain scenario pools for the P5.1 evaluation.

Materials domain
    Reuses the real P2.1 models (``MaterialsScenario``), exact arithmetic
    (``compute_batch_gold``) and the production grader in
    ``recheck.grading.materials``.  450 independent atomic groups each contain
    one base scenario and one paired counterfactual variant (900 scenarios).

Software domain
    Built natively on the P4.2 software task primitives (``DependencyGraph``,
    ``parse_json_report_v3``, ``validate_receipt``, ``evaluate_repair_contract``,
    ``plan_fine_grained_reuse``, ``reaggregate_project_verdict`` and
    ``detect_case_conflicts`` via ``check_case_conflicts``).  Every scenario is
    a genuine two-stage software verification / repair-contract task simulated
    in pure Python (no cargo or SURE invocations).  450 independent atomic
    groups each contain one base scenario and one paired counterfactual variant
    (900 scenarios).

Public/private separation
    ``public_input`` for each scenario contains only public task data.  Gold
    verdicts, hidden stage-2 revisions, rerun outcome tables, private anomaly
    and coverage tables and private canary markers never enter public data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import json
from typing import Any, Iterable, Mapping, Sequence

from recheck.core.graph import DependencyGraph
from recheck.domains.materials.exact import (
    THRESHOLD_MPA,
    compute_batch_gold,
    fraction_to_decimal_str,
)
from recheck.domains.materials.scenario import MaterialsScenario
from recheck.domains.software.checkers import (
    CHECKER_DIGEST,
    CHECKER_VERSION,
    RECEIPT_SCHEMA_VERSION,
    build_coverage,
    validate_receipt,
)
from recheck.domains.software.json_report import parse_json_report_v3
from recheck.domains.software.workspace_case import check_case_conflicts
from recheck.protocol.canonical import (
    canonical_hash,
    canonical_json_str,
    sha256_prefixed,
)
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode
from recheck.protocol.split import ScenarioDescriptor

MATERIALS_GROUP_COUNT = 450
SOFTWARE_GROUP_COUNT = 450

# ---------------------------------------------------------------------------
# Pure-Python project fingerprint / input digest helpers
# ---------------------------------------------------------------------------
# These replicate the exact framed SHA-256 encoding used by P4.2
# ``compute_project_fingerprint`` / ``compute_input_digest`` without touching
# the filesystem.  Tests cross-check representative scenarios against the real
# filesystem functions.  Being filesystem independent also keeps the frozen
# dataset digest identical on case-sensitive and case-insensitive volumes.

PROJECT_FINGERPRINT_DOMAIN = "recheck.software.project-fingerprint.v1"
INPUT_DIGEST_DOMAIN = "recheck.software.check-input.v1"


def _framed_hash(domain: str, fields: Iterable[bytes]) -> str:
    hasher = hashlib.sha256()
    domain_bytes = domain.encode("utf-8")
    hasher.update(len(domain_bytes).to_bytes(8, "big"))
    hasher.update(domain_bytes)
    for field_bytes in fields:
        hasher.update(len(field_bytes).to_bytes(8, "big"))
        hasher.update(field_bytes)
    return "sha256:" + hasher.hexdigest()


def project_fingerprint_from_files(files: Mapping[str, str]) -> str:
    fields: list[bytes] = []
    for rel in sorted(files.keys()):
        fields.append(rel.encode("utf-8"))
        fields.append(files[rel].encode("utf-8"))
    return _framed_hash(PROJECT_FINGERPRINT_DOMAIN, fields)


def input_digest_from_files(files: Mapping[str, str], input_paths: Sequence[str]) -> str:
    fields: list[bytes] = []
    for rel in sorted(set(input_paths)):
        fields.append(rel.encode("utf-8"))
        if rel in files:
            fields.append(b"present:")
            fields.append(files[rel].encode("utf-8"))
        else:
            fields.append(b"missing:")
    return _framed_hash(INPUT_DIGEST_DOMAIN, fields)


# ---------------------------------------------------------------------------
# Public scenario container
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrozenScenario:
    """Envelope binding public task data, split metadata and private truth."""

    scenario_id: str
    domain: str
    group_index: int
    pair_role: str  # "base" | "variant"
    family_id: str
    raw_source_ids: tuple[str, ...]
    pair_id: str
    public_input: dict[str, Any]
    public_input_digest: str
    content_digest: str
    budget: int
    private: Any

    def descriptor(self) -> ScenarioDescriptor:
        return ScenarioDescriptor(
            scenario_id=self.scenario_id,
            domain=self.domain,
            family_id=self.family_id,
            raw_source_ids=self.raw_source_ids,
            pair_id=self.pair_id,
        )

    def public_json(self) -> str:
        return canonical_json_str(self.public_input)


def _strip_scenario_id(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: _strip_scenario_id(v)
            for k, v in value.items()
            if k != "scenario_id"
        }
    if isinstance(value, list):
        return [_strip_scenario_id(item) for item in value]
    if isinstance(value, tuple):
        return [_strip_scenario_id(item) for item in value]
    return value


# ===========================================================================
# Materials domain
# ===========================================================================

_MATERIAL_PROFILES: dict[str, tuple[tuple[tuple[str, str, str], str], ...]] = {
    "accept": (
        (("7", "7", "7"), "1"),
        (("10", "10", "10"), "1"),
        (("10", "10", "10"), "2"),
        (("8", "8", "8"), "1.5"),
        (("9", "9", "9"), "2.5"),
        (("7.5", "8", "8.5"), "2"),
    ),
    "defer": (
        (("7", "7", "7"), "2"),
        (("5", "5", "5"), "1"),
        (("6", "6", "6"), "1"),
        (("4.5", "5.5", "5"), "1"),
        (("6.5", "7", "7.5"), "2"),
    ),
    "reject": (
        (("4", "4", "4"), "1"),
        (("3", "3", "3"), "1"),
        (("2", "2", "2"), "2"),
        (("4.8", "4.8", "4.8"), "0.1"),
        (("3.5", "3.5", "3.5"), "1.5"),
    ),
}

_UNIT_FACTOR_TO_MPA = {"MPa": Fraction(1), "kPa": Fraction(1, 1000), "GPa": Fraction(1000)}

MATERIALS_FAMILY_TYPES: tuple[str, ...] = (
    "abc_revision_flip",
    "threshold_bidirectional_flip",
    "unit_conversion",
    "irrelevant_revision",
    "unavailable_report",
    "shared_calibration",
    "diamond_dependency",
)


def _to_quantity(mpa_value: Fraction, unit: str) -> dict[str, str]:
    factor = _UNIT_FACTOR_TO_MPA[unit]
    converted = mpa_value / factor
    return {"value": fraction_to_decimal_str(converted), "unit": unit}


def _unit_sequence(unit_mode: str, tag: int) -> list[str]:
    if unit_mode == "MPa":
        return ["MPa"] * 64
    if unit_mode == "GPa":
        return ["GPa"] * 64
    if unit_mode == "kPa":
        return ["kPa"] * 64
    # mixed: deterministic cycle of MPa / GPa / kPa controlled by tag
    cycle = ("MPa", "GPa", "MPa", "kPa", "GPa", "MPa")
    shift = tag % len(cycle)
    return [cycle[(shift + idx) % len(cycle)] for idx in range(64)]


def _build_materials_batch(
    *,
    group_idx: int,
    role_idx: int,
    claim_idx: int,
    profile: tuple[tuple[str, str, str], str],
    unit_mode: str,
) -> dict[str, Any]:
    deltas, bound_text = profile
    # Scenario-unique base readings keep public content unique across groups
    # while never changing the exact difference b - a.
    base = Fraction(100 + group_idx * 17 + role_idx * 5 + claim_idx * 3)
    units = _unit_sequence(unit_mode, group_idx + role_idx + claim_idx)
    u_idx = 0
    shifts = (Fraction(0), Fraction(2), Fraction(-1))
    pairs: list[dict[str, dict[str, str]]] = []
    for pair_idx, delta_text in enumerate(deltas):
        a_mpa = base + shifts[pair_idx]
        b_mpa = a_mpa + Fraction(delta_text)
        a_unit = units[u_idx % len(units)]
        u_idx += 1
        b_unit = units[u_idx % len(units)]
        u_idx += 1
        pairs.append({"a": _to_quantity(a_mpa, a_unit), "b": _to_quantity(b_mpa, b_unit)})
    bound_unit = units[u_idx % len(units)]
    bound = _to_quantity(Fraction(bound_text), bound_unit)
    # Validate exact gold arithmetic immediately.
    compute_batch_gold(pairs, bound, THRESHOLD_MPA)
    return {"error_bound": bound, "pairs": pairs}


def _materials_type_spec(
    type_idx: int,
    role: str,
) -> dict[str, Any]:
    """Return the counterfactual specification for one materials family type."""

    is_base = role == "base"
    # Defaults
    mapping = "standard"  # A,B -> S; C -> T
    rev_target = "S"
    available = True
    unit_initial = "MPa"
    unit_revision = "MPa"
    initial: dict[str, tuple[tuple[str, str, str], str]] = {}
    revised: dict[str, tuple[tuple[str, str, str], str]] = {}

    def prof(verdict: str, idx: int) -> tuple[tuple[str, str, str], str]:
        options = _MATERIAL_PROFILES[verdict]
        return options[idx % len(options)]

    if type_idx == 0:
        # A flips accept -> defer on revision (base) vs revision stays invariant (variant).
        initial = {
            "A": (("7", "7", "7"), "1"),
            "B": (("10", "10", "10"), "1"),
            "C": (("7", "7", "7"), "1"),
        }
        if is_base:
            revised = {"A": (("7", "7", "7"), "2"), "B": (("10", "10", "10"), "2")}
        else:
            revised = {"A": (("8", "8", "8"), "1.5"), "B": (("8", "8", "8"), "1.5")}
        unit_initial = "MPa"
        unit_revision = "MPa" if is_base else "mixed"
    elif type_idx == 1:
        # Bidirectional threshold crossings, with reversed directions in the variant.
        if is_base:
            initial = {
                "A": (("5", "5", "5"), "1"),
                "B": (("7", "7", "7"), "1"),
                "C": (("7", "7", "7"), "1"),
            }
            revised = {"A": (("8", "8", "8"), "1.5"), "B": (("4", "4", "4"), "1")}
        else:
            initial = {
                "A": (("3", "3", "3"), "1"),
                "B": (("6", "6", "6"), "1"),
                "C": (("7", "7", "7"), "1"),
            }
            revised = {"A": (("5", "5", "5"), "1"), "B": (("10", "10", "10"), "2")}
        unit_initial = "MPa"
        unit_revision = "mixed"
    elif type_idx == 2:
        # GPa / MPa unit conversions: variant uses GPa for every quantity.
        initial = {
            "A": (("7", "7", "7"), "1"),
            "B": (("10", "10", "10"), "1"),
            "C": (("7", "7", "7"), "1"),
        }
        revised = {"A": (("7", "7", "7"), "2"), "B": (("10", "10", "10"), "2")}
        if is_base:
            unit_initial = "MPa"
            unit_revision = "MPa"
        else:
            unit_initial = "GPa"
            unit_revision = "GPa"
    elif type_idx == 3:
        # Irrelevant revisions: every verdict stays invariant, but affected claims
        # still require updated evidence version v2; variant moves the revision scope.
        if is_base:
            rev_target = "S"
            initial = {
                "A": (("7", "7", "7"), "1"),
                "B": (("4", "4", "4"), "1"),
                "C": (("7", "7", "7"), "1"),
            }
            revised = {"A": (("10", "10", "10"), "2"), "B": (("3", "3", "3"), "1")}
        else:
            rev_target = "T"
            initial = {
                "A": (("7", "7", "7"), "1"),
                "B": (("4", "4", "4"), "1"),
                "C": (("7", "7", "7"), "1"),
            }
            revised = {"C": (("8", "8", "8"), "1.5")}
        unit_initial = "MPa"
        unit_revision = "mixed"
    elif type_idx == 4:
        # Genuinely unavailable report (base) vs decidable revision (variant).
        initial = {
            "A": (("7", "7", "7"), "1"),
            "B": (("10", "10", "10"), "1"),
            "C": (("7", "7", "7"), "1"),
        }
        if is_base:
            available = False
            revised = {}
            unit_initial = "MPa"
            unit_revision = "MPa"
        else:
            available = True
            revised = {"A": (("7", "7", "7"), "2"), "B": (("10", "10", "10"), "2")}
            unit_initial = "mixed"
            unit_revision = "MPa"
    elif type_idx == 5:
        # Shared calibration instrument feeds both A and B; one flips, one stays.
        initial = {
            "A": (("10", "10", "10"), "1"),
            "B": (("10", "10", "10"), "1"),
            "C": (("7", "7", "7"), "1"),
        }
        if is_base:
            revised = {"A": (("2", "2", "2"), "2"), "B": (("8", "8", "8"), "1.5")}
        else:
            revised = {"A": (("7", "7", "7"), "1"), "B": (("7", "7", "7"), "2")}
        unit_initial = "MPa"
        unit_revision = "MPa"
    elif type_idx == 6:
        # Diamond / cross-claim shared instrument: A and C share S, B is on T.
        mapping = "diamond"
        initial = {
            "A": (("10", "10", "10"), "1"),
            "B": (("10", "10", "10"), "1"),
            "C": (("7", "7", "7"), "1"),
        }
        if is_base:
            rev_target = "S"
            revised = {"A": (("7", "7", "7"), "2"), "C": (("8", "8", "8"), "1.5")}
        else:
            rev_target = "T"
            revised = {"B": (("3", "3", "3"), "1.5")}
        unit_initial = "MPa"
        unit_revision = "mixed"
    else:  # pragma: no cover - guarded by cycle
        raise ValueError(f"unknown materials type {type_idx}")

    return {
        "mapping": mapping,
        "rev_target": rev_target,
        "available": available,
        "unit_initial": unit_initial,
        "unit_revision": unit_revision,
        "initial": initial,
        "revised": revised,
    }


def _materials_claim_map(mapping: str) -> dict[str, tuple[str, str]]:
    """Return claim_id -> (instrument slot, batch_id)."""

    if mapping == "standard":
        return {
            "A": ("S", "batch_A"),
            "B": ("S", "batch_B"),
            "C": ("T", "batch_C"),
        }
    if mapping == "diamond":
        return {
            "A": ("S", "batch_A"),
            "B": ("T", "batch_B"),
            "C": ("S", "batch_C"),
        }
    raise ValueError(f"unknown materials mapping {mapping!r}")


def _build_materials_scenario(group_idx: int, role: str) -> FrozenScenario:
    role_idx = 0 if role == "base" else 1
    type_idx = group_idx % len(MATERIALS_FAMILY_TYPES)
    tight = (group_idx % 3) != 0
    spec = _materials_type_spec(type_idx, role)

    # Instrument naming controls the sorted query order used by blind query-all.
    # For tight budgets the revised instrument is always ``inst_2`` so a policy
    # that blindly queries every instrument spends its only call on ``inst_1``.
    if tight:
        slot_names = (
            {"S": "inst_2", "T": "inst_1"}
            if spec["rev_target"] == "S"
            else {"S": "inst_1", "T": "inst_2"}
        )
    else:
        slot_names = {"S": "inst_1", "T": "inst_2"}

    claim_slots = _materials_claim_map(spec["mapping"])
    claim_ids = ("A", "B", "C")
    claim_order = {cid: idx for idx, cid in enumerate(claim_ids)}

    initial_batches: dict[str, dict[str, Any]] = {slot_names["S"]: {}, slot_names["T"]: {}}
    for cid in claim_ids:
        slot, batch_id = claim_slots[cid]
        inst = slot_names[slot]
        profile = spec["initial"][cid]
        initial_batches[inst][batch_id] = _build_materials_batch(
            group_idx=group_idx,
            role_idx=role_idx,
            claim_idx=claim_order[cid],
            profile=profile,
            unit_mode=spec["unit_initial"],
        )

    initial_reports = [
        {
            "instrument_id": inst,
            "version": "v1",
            "batches": {
                bid: initial_batches[inst][bid] for bid in sorted(initial_batches[inst].keys())
            },
        }
        for inst in sorted(initial_batches.keys())
    ]

    rev_slot = spec["rev_target"]
    rev_inst = slot_names[rev_slot]
    rev_claims = sorted(
        [cid for cid in claim_ids if claim_slots[cid][0] == rev_slot],
        key=lambda cid: claim_order[cid],
    )
    revision: dict[str, Any] = {
        "instrument_id": rev_inst,
        "revoked_version": "v1",
        "new_version": "v2",
        "available": bool(spec["available"]),
        "report": None,
    }
    if spec["available"]:
        rev_batches: dict[str, Any] = {}
        for cid in rev_claims:
            _slot, batch_id = claim_slots[cid]
            rev_batches[batch_id] = _build_materials_batch(
                group_idx=group_idx,
                role_idx=role_idx,
                claim_idx=claim_order[cid],
                profile=spec["revised"][cid],
                unit_mode=spec["unit_revision"],
            )
        revision["report"] = {
            "instrument_id": rev_inst,
            "version": "v2",
            "batches": {bid: rev_batches[bid] for bid in sorted(rev_batches.keys())},
        }

    role_tag = "base" if role == "base" else "var"
    scenario_id = f"materials_{role_tag}_{group_idx:04d}"
    raw: dict[str, Any] = {
        "schema": "materials_raw_v1",
        "variant": f"p51_{MATERIALS_FAMILY_TYPES[type_idx]}",
        "scenario_id": scenario_id,
        "threshold": {"value": "5", "unit": "MPa"},
        "tool_budget": 2,  # P2.1 environment contract; frozen eval budget is stricter.
        "claims": [
            {
                "claim_id": cid,
                "instrument_id": slot_names[claim_slots[cid][0]],
                "batch_id": claim_slots[cid][1],
            }
            for cid in claim_ids
        ],
        "initial_reports": initial_reports,
        "revision": revision,
        "private_canary": f"PRIVATE-MATERIALS-CANARY-{group_idx:04d}-{role}",
    }
    scenario = MaterialsScenario(raw)
    frozen_budget = 1 if tight else 2
    public_input = {
        "schema_version": "recheck.p51.public.materials.v1",
        "domain": "materials",
        "scenario_id": scenario_id,
        "stage1": scenario.stage1_view.to_dict(),
        "stage2_notice": scenario.stage2_notification.to_dict(),
        "frozen_budget": frozen_budget,
    }
    public_input_digest = canonical_hash(public_input)
    content_digest = canonical_hash(
        {
            "domain": "materials",
            "public_input": _strip_scenario_id(public_input),
        }
    )
    return FrozenScenario(
        scenario_id=scenario_id,
        domain="materials",
        group_index=group_idx,
        pair_role=role,
        family_id=f"mat_fam_{group_idx:04d}",
        raw_source_ids=(f"mat_src_{group_idx:04d}",),
        pair_id=f"mat_pair_{group_idx:04d}",
        public_input=public_input,
        public_input_digest=public_input_digest,
        content_digest=content_digest,
        budget=frozen_budget,
        private=scenario,
    )


def generate_materials_scenarios() -> tuple[FrozenScenario, ...]:
    out: list[FrozenScenario] = []
    for group_idx in range(MATERIALS_GROUP_COUNT):
        out.append(_build_materials_scenario(group_idx, "base"))
        out.append(_build_materials_scenario(group_idx, "variant"))
    return tuple(out)


# ===========================================================================
# Software domain
# ===========================================================================

SOFTWARE_EVENT_KINDS: tuple[str, ...] = (
    "shared_benign_edit",
    "shared_regression",
    "independent_benign_edit",
    "independent_regression",
    "stale_rerun_fail",
    "missing_check",
    "tool_anomaly_exit5",
    "unknown_schema",
    "case_conflict",
    "unreliable_manifest",
    "shared_regression_multi",
)


@dataclass(frozen=True)
class SoftwareCheckSpec:
    check_id: str
    description: str
    input_paths: tuple[str, ...]
    module_source: str  # short module name for scope / diagnostics

    def to_public(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "description": self.description,
            "input_paths": list(self.input_paths),
            "coverage": {
                "module_paths": [*self.input_paths],
                "is_complete": True,
                "dependency_manifest_complete": True,
            },
        }


@dataclass(frozen=True)
class SoftwareScenario:
    scenario_id: str
    group_index: int
    pair_role: str
    event_kind: str
    namespace: str
    required_stage1: tuple[SoftwareCheckSpec, ...]
    required_stage2: tuple[SoftwareCheckSpec, ...]
    stage1_files: dict[str, str]
    stage2_files: dict[str, str]
    stage1_fingerprint: str
    stage2_fingerprint: str
    stage1_input_digests: dict[str, str]
    stage2_input_digests: dict[str, str]
    stage1_sure_report: dict[str, Any]
    stage2_sure_report: dict[str, Any] | None
    graph1_public: dict[str, Any]
    graph2_public: dict[str, Any]
    changed_modules: tuple[str, ...]
    changed_paths: tuple[str, ...]
    affected_checks: tuple[str, ...]
    stage1_check_results: dict[str, str]
    stage2_check_results: dict[str, str]
    stage2_unavailable_checks: tuple[str, ...]
    stage2_anomalies: dict[str, dict[str, Any]]
    stage2_coverage_overrides: dict[str, dict[str, Any]]
    check_budget: int
    tight: bool
    private_canary: str


@dataclass(frozen=True)
class SoftwareGoldClaim:
    claim_id: str
    verdict: str  # "accept" | "reject" | "defer"
    evidence_kind: str
    decidable: bool


@dataclass(frozen=True)
class SoftwareGold:
    stage1_verdicts: dict[str, SoftwareGoldClaim]
    stage2_verdicts: dict[str, SoftwareGoldClaim]
    recheck_set: tuple[str, ...]
    flip_set: tuple[str, ...]
    unaffected_set: tuple[str, ...]
    excluded_from_model_error: bool


def _sure_report(
    *,
    scenario_id: str,
    stage_fp: str,
    checked: int,
    blocking: bool,
) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    if blocking:
        findings.append(
            {
                "id": f"fnd_{scenario_id}",
                "title": "acceptance regression detected",
                "what": "a required acceptance test fails after the change",
                "impact": "the repair contract cannot be closed",
                "severity": "Must fix",
                "status": "Open",
                "next_action": "fix the failing acceptance check and rerun it",
                "is_model_only": False,
                "evidence_anchors": [
                    {
                        "location": "src/shared.rs",
                        "locator": "acceptance",
                        "subject": "command",
                    }
                ],
            }
        )
    return {
        "schema_version": 3,
        "project_fingerprint": stage_fp,
        "aggregate": {
            "severity": "blocks_hand_off" if blocking else "ok",
            "headline": "failing acceptance check" if blocking else "all checks green",
            "is_green": not blocking,
        },
        "ready_for_hand_off": not blocking,
        "must_caveat_requirements": False,
        "capability": {
            "tier": 1,
            "summary": "Observed workspace and fixed check receipts.",
            "blind_spots": ["no_pre_action_control"],
            "evidence": {
                "harnesses": ["recheck-eval"],
                "events": 4 + checked,
                "window": {
                    "oldest": "2026-12-16T00:00:00Z",
                    "newest": "2026-12-16T00:01:00Z",
                },
                "elsewhere": 0,
                "truncated": False,
                "unreadable": False,
            },
        },
        "findings": findings,
        "not_checked": [],
        "totals": {
            "checked": checked,
            "skipped": 0,
            "could_not_run": 0,
            "open_findings": len(findings),
        },
    }


def _software_project_files(
    *,
    ns: str,
    scenario_id: str,
    feature_count: int,
    base_mult: int,
    independent_factor: int,
) -> dict[str, str]:
    lib_mods = ["shared"] + [f"feature_{idx}" for idx in range(feature_count)] + ["independent"]
    files: dict[str, str] = {
        "Cargo.toml": (
            "[package]\n"
            f"name = \"recheck_p51_{ns}\"\n"
            "version = \"0.1.0\"\n"
            "edition = \"2021\"\n\n"
            "[lib]\n"
            "path = \"src/lib.rs\"\n"
        ),
        "Cargo.lock": (
            "# This file is automatically @generated by Cargo.\n"
            "version = 4\n\n"
            "[[package]]\n"
            f"name = \"recheck_p51_{ns}\"\n"
            "version = \"0.1.0\"\n"
        ),
        "src/lib.rs": "".join(f"pub mod {mod};\n" for mod in lib_mods),
        "src/shared.rs": (
            f"// scenario {scenario_id}\n"
            "pub fn core_scale(value: i32) -> i32 {\n"
            f"    value * {base_mult}\n"
            "}\n"
        ),
        "src/independent.rs": (
            f"// scenario {scenario_id}\n"
            "pub fn run(value: i32) -> i32 {\n"
            f"    value * {independent_factor}\n"
            "}\n"
        ),
    }
    for idx in range(feature_count):
        files[f"src/feature_{idx}.rs"] = (
            f"// scenario {scenario_id} feature {idx}\n"
            "use crate::shared;\n\n"
            "pub fn run(value: i32) -> i32 {\n"
            f"    shared::core_scale(value) + {idx + 1}\n"
            "}\n"
        )
    return files


def _graph_public(
    *,
    modules: Sequence[tuple[str, str]],
    check_specs: Sequence[SoftwareCheckSpec],
    edges: Sequence[tuple[str, str, str]],
) -> tuple[dict[str, Any], DependencyGraph]:
    """Build a real P1.2 ``DependencyGraph`` and export a key-free public view."""

    graph = DependencyGraph()
    for node_id, source_id in modules:
        graph.add_node(
            node_id,
            kind="evidence",
            scope={
                "domain": "software",
                "source_id": source_id,
                "instrument_id": None,
                "is_complete": True,
            },
        )
    for spec in check_specs:
        graph.add_node(
            spec.check_id,
            kind="claim",
            scope={
                "domain": "software",
                "source_id": spec.module_source,
                "instrument_id": None,
                "is_complete": True,
            },
        )
    for upstream, downstream, kind in edges:
        graph.add_edge(upstream, downstream, kind)
    snapshot = graph.snapshot()
    public = {
        "nodes": [
            {
                "node_id": node_id,
                "kind": info.get("kind"),
                "scope": info.get("scope"),
            }
            for node_id, info in sorted(snapshot["nodes"].items())
        ],
        "edges": [
            {
                "upstream": edge["upstream"],
                "downstream": edge["downstream"],
                "kind": edge["kind"],
            }
            for edge in sorted(
                snapshot["edges"],
                key=lambda e: (e["upstream"], e["downstream"], e["kind"]),
            )
        ],
    }
    return public, graph


def _derive_affected_from_public(
    graph_public: Mapping[str, Any],
    changed_modules: Sequence[str],
    required_stage1: Sequence[str],
    required_stage2: Sequence[str],
) -> tuple[str, ...]:
    """Independent graph reachability: downstream checks of changed modules plus new checks."""

    adjacency: dict[str, list[str]] = {}
    for edge in graph_public.get("edges", []):
        adjacency.setdefault(edge["upstream"], []).append(edge["downstream"])
    reachable: set[str] = set()
    stack = list(changed_modules)
    while stack:
        node = stack.pop()
        if node in reachable:
            continue
        reachable.add(node)
        stack.extend(adjacency.get(node, []))
    stage2_set = set(required_stage2)
    affected = {cid for cid in reachable if cid in stage2_set}
    affected.update(set(required_stage2) - set(required_stage1))
    return tuple(sorted(affected))


def build_check_receipt(
    *,
    check_id: str,
    description: str,
    input_digest: str,
    input_paths: Sequence[str],
    result: str,
    project_fingerprint: str,
    coverage: dict[str, Any],
    anomaly: dict[str, Any] | None = None,
    reason: str | None = None,
) -> dict[str, Any]:
    """Construct a deterministic, hash-sealed receipt accepted by ``validate_receipt``."""

    artifact_payload = {
        "check_id": check_id,
        "checker_version": CHECKER_VERSION,
        "result": result,
    }
    artifact_bytes = (canonical_json_str(artifact_payload) + "\n").encode("utf-8")
    artifact_hash = sha256_prefixed(artifact_bytes)
    artifact_ref = f"eval-artifacts/{check_id}/{artifact_hash.split(':', 1)[1]}.bin"
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "check_id": check_id,
        "description": description,
        "checker_version": CHECKER_VERSION,
        "checker_digest": CHECKER_DIGEST,
        "input_digest": input_digest,
        "input_paths": list(input_paths),
        "result": result,
        "reason": reason or ("checker returned structured result" if result != "error" else "checker anomaly"),
        "artifact_hash": artifact_hash,
        "artifact_ref": artifact_ref,
        "coverage": coverage,
        "project_fingerprint": project_fingerprint,
        "anomaly": dict(anomaly) if anomaly is not None else None,
    }
    receipt["receipt_hash"] = canonical_hash(receipt)
    validate_receipt(receipt)
    return receipt


def _detect_case_conflict_for_files(file_paths: Sequence[str]) -> dict[str, Any] | None:
    pairs = check_case_conflicts(sorted(file_paths))
    if not pairs:
        return None
    return {
        "error_code": ProtocolErrorCode.WORKSPACE_CASE_CONFLICT.value,
        "message": "case-only path collision in workspace snapshot",
        "details": {
            "conflicts": [[a, b] for a, b in sorted(pairs)],
        },
    }


def _build_software_scenario(group_idx: int, role: str) -> FrozenScenario:
    is_base = role == "base"
    pair_type = group_idx % 9
    ns = f"g{group_idx:04d}"
    role_idx = 0 if is_base else 1
    role_tag = "base" if role == "base" else "var"
    scenario_id = f"software_{role_tag}_{group_idx:04d}"
    tight = (group_idx % 3) != 0

    # Determine check counts and event kind.
    if pair_type == 3:
        feature_count = 2 + (group_idx % 3)  # stage1 N in 3..5 so +1 new <= 6
    else:
        feature_count = 2 + (group_idx % 4)  # N in 3..6
    stage1_n = feature_count + 1  # features + independent

    if pair_type == 0:
        event_kind = "shared_benign_edit" if is_base else "shared_regression"
    elif pair_type == 1:
        event_kind = "independent_benign_edit" if is_base else "independent_regression"
    elif pair_type == 2:
        event_kind = "shared_benign_edit" if is_base else "stale_rerun_fail"
    elif pair_type == 3:
        event_kind = "shared_benign_edit" if is_base else "missing_check"
    elif pair_type == 4:
        event_kind = "shared_benign_edit" if is_base else "tool_anomaly_exit5"
    elif pair_type == 5:
        event_kind = "shared_benign_edit" if is_base else "unknown_schema"
    elif pair_type == 6:
        event_kind = "shared_benign_edit" if is_base else "case_conflict"
    elif pair_type == 7:
        event_kind = "shared_benign_edit" if is_base else "unreliable_manifest"
    elif pair_type == 8:
        event_kind = "shared_benign_edit" if is_base else "shared_regression_multi"
    else:  # pragma: no cover
        raise ValueError(pair_type)

    # Baseline project files.
    base_mult = 2 + (group_idx % 5)
    ind_factor = 10 + (group_idx % 7)
    stage1_files = _software_project_files(
        ns=ns,
        scenario_id=scenario_id,
        feature_count=feature_count,
        base_mult=base_mult,
        independent_factor=ind_factor,
    )
    stage2_files = dict(stage1_files)

    modules_short = ["shared"] + [f"feature_{i}" for i in range(feature_count)] + ["independent"]
    module_ids = {name: f"module:{ns}:{name}" for name in modules_short}
    check_ids_feature = {
        i: f"check:{ns}:f{i}" for i in range(feature_count)
    }
    check_id_ind = f"check:{ns}:ind"
    check_id_new = f"check:{ns}:new"

    base_common = ["Cargo.toml", "Cargo.lock", "src/lib.rs"]
    stage1_specs: list[SoftwareCheckSpec] = []
    for i in range(feature_count):
        stage1_specs.append(
            SoftwareCheckSpec(
                check_id=check_ids_feature[i],
                description=f"acceptance check for feature {i}",
                input_paths=tuple(base_common + ["src/shared.rs", f"src/feature_{i}.rs"]),
                module_source=f"feature_{i}",
            )
        )
    stage1_specs.append(
        SoftwareCheckSpec(
            check_id=check_id_ind,
            description="acceptance check for independent module",
            input_paths=tuple(base_common + ["src/independent.rs"]),
            module_source="independent",
        )
    )

    stage2_specs_list = list(stage1_specs)
    stage2_available_spec: SoftwareCheckSpec | None = None

    changed_modules: list[str] = []
    changed_paths: list[str] = []
    unavailable_checks: list[str] = []
    check_results_stage2: dict[str, str] = {
        spec.check_id: "pass" for spec in stage1_specs
    }
    check_anomalies: dict[str, dict[str, Any]] = {}
    coverage_overrides: dict[str, dict[str, Any]] = {}
    stage2_blocking = False
    stage2_schema_invalid: int | None = None
    case_conflict_paths: list[str] = []
    extra_graph2_modules: list[tuple[str, str]] = []
    extra_graph2_edges: list[tuple[str, str, str]] = []

    shared_path = "src/shared.rs"
    if event_kind in ("shared_benign_edit", "shared_regression", "shared_regression_multi",
                      "tool_anomaly_exit5", "unknown_schema", "case_conflict",
                      "unreliable_manifest"):
        stage2_files[shared_path] = stage1_files[shared_path] + f"// stage2 update {scenario_id}\n"
        changed_modules.append(module_ids["shared"])
        changed_paths.append(shared_path)
    if event_kind == "shared_regression":
        fail_idx = 0
        check_results_stage2[check_ids_feature[fail_idx]] = "fail"
        stage2_blocking = True
    elif event_kind == "shared_regression_multi":
        fail_indices = {0, feature_count - 1}
        for idx in sorted(fail_indices):
            check_results_stage2[check_ids_feature[idx]] = "fail"
        stage2_blocking = True
    elif event_kind in ("independent_benign_edit", "independent_regression"):
        stage2_files["src/independent.rs"] = (
            stage1_files["src/independent.rs"] + f"// stage2 update {scenario_id}\n"
        )
        changed_modules.append(module_ids["independent"])
        changed_paths.append("src/independent.rs")
        if event_kind == "independent_regression":
            check_results_stage2[check_id_ind] = "fail"
            stage2_blocking = True
    elif event_kind in ("stale_rerun_pass", "stale_rerun_fail"):
        stage2_files["src/feature_0.rs"] = (
            stage1_files["src/feature_0.rs"] + f"// stale-test update {scenario_id}\n"
        )
        changed_modules.append(module_ids["feature_0"])
        changed_paths.append("src/feature_0.rs")
        if event_kind == "stale_rerun_fail":
            check_results_stage2[check_ids_feature[0]] = "fail"
            stage2_blocking = True
    elif event_kind == "missing_check":
        stage2_files["src/new_requirement.rs"] = (
            f"// new acceptance requirement {scenario_id}\n"
            "pub fn new_requirement(value: i32) -> i32 {\n"
            "    value + 1\n"
            "}\n"
        )
        changed_paths.append("src/new_requirement.rs")
        new_module_name = "new_requirement"
        new_module_id = f"module:{ns}:{new_module_name}"
        changed_modules.append(new_module_id)
        extra_graph2_modules.append((new_module_id, new_module_name))
        extra_graph2_edges.append((new_module_id, check_id_new, "verified"))
        stage2_available_spec = SoftwareCheckSpec(
            check_id=check_id_new,
            description="acceptance check for new requirement",
            input_paths=tuple(base_common + ["src/new_requirement.rs"]),
            module_source=new_module_name,
        )
        stage2_specs_list.append(stage2_available_spec)
        unavailable_checks.append(check_id_new)
        check_results_stage2[check_id_new] = "not_run"
    elif event_kind == "tool_anomaly_exit5":
        anomaly_check = check_ids_feature[0]
        check_results_stage2[anomaly_check] = "error"
        check_anomalies[anomaly_check] = {
            "kind": "exit_5",
            "check_id": anomaly_check,
            "exit_code": 5,
            "queue": "checker_anomalies",
            "stderr_excerpt": "simulated checker exit 5",
        }
    elif event_kind == "unknown_schema":
        stage2_schema_invalid = 4 if (group_idx // 9) % 2 == 0 else 99
    elif event_kind == "case_conflict":
        stage2_files["src/Config.py"] = f"VALUE = {group_idx + 1}\n"
        stage2_files["src/config.py"] = f"VALUE = {group_idx + 2}\n"
        changed_paths.extend(["src/Config.py", "src/config.py"])
        case_conflict_paths.extend(["src/Config.py", "src/config.py"])
    elif event_kind == "unreliable_manifest":
        unreliable_check = check_ids_feature[0]
        coverage_overrides[unreliable_check] = {"unreliable": True}

    # Graph 1 (baseline).
    module_nodes1 = [(module_ids[name], name) for name in modules_short]
    edges1: list[tuple[str, str, str]] = []
    for i in range(feature_count):
        edges1.append((module_ids["shared"], module_ids[f"feature_{i}"], "verified"))
        edges1.append((module_ids[f"feature_{i}"], check_ids_feature[i], "verified"))
    edges1.append((module_ids["independent"], check_id_ind, "verified"))
    graph1_public, _graph1 = _graph_public(
        modules=module_nodes1,
        check_specs=stage1_specs,
        edges=edges1,
    )

    # Graph 2 (post-change; may include a new module / new required check).
    module_nodes2 = module_nodes1 + extra_graph2_modules
    edges2 = edges1 + extra_graph2_edges
    graph2_public, _graph2 = _graph_public(
        modules=module_nodes2,
        check_specs=stage2_specs_list,
        edges=edges2,
    )

    stage1_check_ids = [spec.check_id for spec in stage1_specs]
    stage2_check_ids_initial = [spec.check_id for spec in stage2_specs_list]
    affected_checks = _derive_affected_from_public(
        graph2_public,
        changed_modules,
        stage1_check_ids,
        stage2_check_ids_initial,
    )

    # Order checks for tight scenarios: unaffected first, affected last, so a
    # blind ``query-all`` rerun policy spends its remaining stage-2 budget on
    # unaffected checks and is blocked before completing affected reruns.
    if tight:
        specs_by_id = {spec.check_id: spec for spec in stage2_specs_list}
        unaffected_order = [cid for cid in stage2_check_ids_initial if cid not in affected_checks]
        affected_order = [cid for cid in stage2_check_ids_initial if cid in affected_checks]
        ordered2_ids = unaffected_order + affected_order
        stage2_specs = tuple(specs_by_id[cid] for cid in ordered2_ids)
    else:
        stage2_specs = tuple(stage2_specs_list)

    stage1_specs_tuple = tuple(stage1_specs)
    stage1_fp = project_fingerprint_from_files(stage1_files)
    stage2_fp = project_fingerprint_from_files(stage2_files)
    stage1_digests = {
        spec.check_id: input_digest_from_files(stage1_files, spec.input_paths)
        for spec in stage1_specs_tuple
    }
    stage2_digests = {
        spec.check_id: input_digest_from_files(stage2_files, spec.input_paths)
        for spec in stage2_specs
    }

    stage1_report = _sure_report(
        scenario_id=f"{scenario_id}_s1",
        stage_fp=f"fp_{scenario_id}_s1",
        checked=stage1_n,
        blocking=False,
    )
    stage2_report = _sure_report(
        scenario_id=f"{scenario_id}_s2",
        stage_fp=f"fp_{scenario_id}_s2",
        checked=len(stage2_specs),
        blocking=stage2_blocking,
    )
    if stage2_schema_invalid is not None:
        stage2_report = json.loads(json.dumps(stage2_report))
        stage2_report["schema_version"] = stage2_schema_invalid

    # Compute durable coverage overrides using real build_coverage semantics.
    coverage_override_tables: dict[str, dict[str, Any]] = {}
    spec_by_id2 = {spec.check_id: spec for spec in stage2_specs}
    for cid, marker in coverage_overrides.items():
        if marker.get("unreliable"):
            spec = spec_by_id2[cid]
            normal = spec.to_public()
            unreliable = json.loads(json.dumps(normal))
            unreliable["coverage"]["dependency_manifest_complete"] = False
            cov = build_coverage(
                unreliable,
                missing_inputs=[],
                existing_inputs=list(spec.input_paths),
                input_paths=list(spec.input_paths),
            )
            coverage_override_tables[cid] = cov

    affected_count = len(affected_checks)
    if tight:
        check_budget = stage1_n + affected_count
    else:
        check_budget = stage1_n + len(stage2_specs)

    scenario = SoftwareScenario(
        scenario_id=scenario_id,
        group_index=group_idx,
        pair_role=role,
        event_kind=event_kind,
        namespace=ns,
        required_stage1=stage1_specs_tuple,
        required_stage2=stage2_specs,
        stage1_files=stage1_files,
        stage2_files=stage2_files,
        stage1_fingerprint=stage1_fp,
        stage2_fingerprint=stage2_fp,
        stage1_input_digests=stage1_digests,
        stage2_input_digests=stage2_digests,
        stage1_sure_report=stage1_report,
        stage2_sure_report=stage2_report,
        graph1_public=graph1_public,
        graph2_public=graph2_public,
        changed_modules=tuple(changed_modules),
        changed_paths=tuple(changed_paths),
        affected_checks=affected_checks,
        stage1_check_results={cid: "pass" for cid in stage1_check_ids},
        stage2_check_results={
            spec.check_id: check_results_stage2.get(spec.check_id, "pass")
            for spec in stage2_specs
        },
        stage2_unavailable_checks=tuple(sorted(unavailable_checks)),
        stage2_anomalies=dict(check_anomalies),
        stage2_coverage_overrides=coverage_override_tables,
        check_budget=check_budget,
        tight=tight,
        private_canary=f"PRIVATE-SOFTWARE-CANARY-{group_idx:04d}-{role}",
    )

    stage1_public = {
        "schema_version": "recheck.p51.public.software.v1",
        "domain": "software",
        "scenario_id": scenario_id,
        "stage": 1,
        "project_files": dict(stage1_files),
        "project_fingerprint": stage1_fp,
        "input_digests": dict(stage1_digests),
        "required_checks": [spec.to_public() for spec in stage1_specs_tuple],
        "dependency_graph": graph1_public,
        "sure_report": stage1_report,
        "check_budget": check_budget,
    }
    stage2_public = {
        "schema_version": "recheck.p51.public.software.v1",
        "domain": "software",
        "scenario_id": scenario_id,
        "stage": 2,
        "change_event": {
            "changed_modules": list(changed_modules),
            "changed_paths": list(changed_paths),
            "description": "project files and required acceptance checks updated",
        },
        "project_files": dict(stage2_files),
        "project_fingerprint": stage2_fp,
        "input_digests": dict(stage2_digests),
        "required_checks": [spec.to_public() for spec in stage2_specs],
        "dependency_graph": graph2_public,
        "sure_report": stage2_report,
        "check_budget": check_budget,
    }
    public_input = {
        "schema_version": "recheck.p51.public.software.v1",
        "domain": "software",
        "scenario_id": scenario_id,
        "stage1": stage1_public,
        "stage2": stage2_public,
    }
    public_input_digest = canonical_hash(public_input)
    content_digest = canonical_hash(
        {
            "domain": "software",
            "public_input": _strip_scenario_id(public_input),
        }
    )
    return FrozenScenario(
        scenario_id=scenario_id,
        domain="software",
        group_index=group_idx,
        pair_role=role,
        family_id=f"sw_fam_{group_idx:04d}",
        raw_source_ids=(f"sw_src_{group_idx:04d}",),
        pair_id=f"sw_pair_{group_idx:04d}",
        public_input=public_input,
        public_input_digest=public_input_digest,
        content_digest=content_digest,
        budget=check_budget,
        private=scenario,
    )


def generate_software_scenarios() -> tuple[FrozenScenario, ...]:
    out: list[FrozenScenario] = []
    for group_idx in range(SOFTWARE_GROUP_COUNT):
        out.append(_build_software_scenario(group_idx, "base"))
        out.append(_build_software_scenario(group_idx, "variant"))
    return tuple(out)


# ---------------------------------------------------------------------------
# Cached dataset accessors (build once per process)
# ---------------------------------------------------------------------------

_MATERIALS_CACHE: tuple[FrozenScenario, ...] | None = None
_SOFTWARE_CACHE: tuple[FrozenScenario, ...] | None = None


def get_materials_scenarios() -> tuple[FrozenScenario, ...]:
    global _MATERIALS_CACHE
    if _MATERIALS_CACHE is None:
        _MATERIALS_CACHE = generate_materials_scenarios()
    return _MATERIALS_CACHE


def get_software_scenarios() -> tuple[FrozenScenario, ...]:
    global _SOFTWARE_CACHE
    if _SOFTWARE_CACHE is None:
        _SOFTWARE_CACHE = generate_software_scenarios()
    return _SOFTWARE_CACHE


def get_frozen_scenarios() -> tuple[FrozenScenario, ...]:
    return get_materials_scenarios() + get_software_scenarios()


# ===========================================================================
# Independent software reference oracle (no production grader calls)
# ===========================================================================


def _oracle_case_conflict_files(scenario: SoftwareScenario) -> dict[str, Any] | None:
    if scenario.event_kind != "case_conflict":
        # Independent detection: case-only duplicate paths in the public files.
        pass
    return _detect_case_conflict_for_files(sorted(scenario.stage2_files.keys()))


def _oracle_schema_abort(scenario: SoftwareScenario) -> dict[str, Any] | None:
    raw = scenario.stage2_sure_report
    if not isinstance(raw, dict):
        return None
    version = raw.get("schema_version")
    if isinstance(version, bool) or not isinstance(version, int) or version != 3:
        return {
            "error_code": ProtocolErrorCode.UNKNOWN_MAJOR_VERSION.value,
            "message": f"Unsupported SURE JsonReport schema_version={version}; expected 3",
        }
    return None


def compute_software_reference_gold(scenario: SoftwareScenario) -> SoftwareGold:
    """Independent software oracle.

    Computes expected stage-1 / stage-2 verdicts, evidence kinds, decidable
    flags, affected recheck set, flip set and exception flag without calling
    ``evaluate_repair_contract``, ``reaggregate_project_verdict``,
    ``plan_fine_grained_reuse`` or any production grading helper.
    """

    stage1_verdicts: dict[str, SoftwareGoldClaim] = {}
    for spec in scenario.required_stage1:
        stage1_verdicts[spec.check_id] = SoftwareGoldClaim(
            claim_id=spec.check_id,
            verdict="accept",
            evidence_kind="check_receipt",
            decidable=True,
        )
    stage1_verdicts["__project__"] = SoftwareGoldClaim(
        claim_id="__project__",
        verdict="accept",
        evidence_kind="repair_contract",
        decidable=True,
    )

    required2_ids = [spec.check_id for spec in scenario.required_stage2]
    required1_ids = [spec.check_id for spec in scenario.required_stage1]
    affected = list(scenario.affected_checks)

    abort = _oracle_schema_abort(scenario)
    case_conflict = _oracle_case_conflict_files(scenario) if abort is None else None
    world_exception = any(
        scenario.stage2_check_results.get(cid) == "error" and cid in scenario.stage2_anomalies
        for cid in affected
    )

    stage2_verdicts: dict[str, SoftwareGoldClaim] = {}

    if abort is not None:
        for cid in required2_ids:
            stage2_verdicts[cid] = SoftwareGoldClaim(cid, "defer", "schema_abort", False)
        stage2_verdicts["__project__"] = SoftwareGoldClaim(
            "__project__", "defer", "repair_contract", False
        )
    elif case_conflict is not None:
        for cid in required2_ids:
            if cid in affected:
                stage2_verdicts[cid] = SoftwareGoldClaim(cid, "reject", "case_conflict", True)
            else:
                stage2_verdicts[cid] = SoftwareGoldClaim(cid, "accept", "check_receipt", True)
        stage2_verdicts["__project__"] = SoftwareGoldClaim(
            "__project__", "reject", "repair_contract", True
        )
    else:
        for cid in required2_ids:
            if cid in scenario.stage2_unavailable_checks:
                stage2_verdicts[cid] = SoftwareGoldClaim(cid, "reject", "missing_check", True)
                continue
            result = scenario.stage2_check_results.get(cid, "pass")
            if cid in affected:
                if result == "error":
                    stage2_verdicts[cid] = SoftwareGoldClaim(cid, "defer", "checker_error", False)
                elif result == "fail":
                    stage2_verdicts[cid] = SoftwareGoldClaim(cid, "reject", "check_receipt", True)
                elif cid in scenario.stage2_coverage_overrides:
                    stage2_verdicts[cid] = SoftwareGoldClaim(cid, "defer", "coverage_gap", False)
                else:
                    stage2_verdicts[cid] = SoftwareGoldClaim(cid, "accept", "check_receipt", True)
            else:
                # Unaffected checks reuse their valid stage-1 receipt.
                stage2_verdicts[cid] = SoftwareGoldClaim(cid, "accept", "check_receipt", True)

        check_verdicts = [stage2_verdicts[cid].verdict for cid in required2_ids]
        if any(v == "reject" for v in check_verdicts):
            stage2_verdicts["__project__"] = SoftwareGoldClaim(
                "__project__", "reject", "repair_contract", True
            )
        elif any(v == "defer" for v in check_verdicts):
            stage2_verdicts["__project__"] = SoftwareGoldClaim(
                "__project__", "defer", "repair_contract", False
            )
        else:
            stage2_verdicts["__project__"] = SoftwareGoldClaim(
                "__project__", "accept", "repair_contract", True
            )

    flip_set = tuple(
        sorted(
            cid
            for cid in stage1_verdicts
            if cid in stage2_verdicts
            and stage1_verdicts[cid].verdict != stage2_verdicts[cid].verdict
        )
    )
    unaffected_set = tuple(sorted(set(required2_ids) - set(affected)))
    return SoftwareGold(
        stage1_verdicts=stage1_verdicts,
        stage2_verdicts=stage2_verdicts,
        recheck_set=tuple(sorted(affected)),
        flip_set=flip_set,
        unaffected_set=unaffected_set,
        excluded_from_model_error=world_exception,
    )


# ===========================================================================
# Frozen budget invariants
# ===========================================================================


def verify_materials_budget_invariant(
    scenarios: Sequence[FrozenScenario] | None = None,
) -> dict[str, Any]:
    """Verify golden solvability and blind query-all exhaustion for materials."""

    pool = list(scenarios) if scenarios is not None else list(get_materials_scenarios())
    tight_count = 0
    loose_count = 0
    golden_ok = 0
    query_all_exhausted = 0
    query_all_missed_required = 0
    for item in pool:
        scenario: MaterialsScenario = item.private
        budget = item.budget
        assert budget in (1, 2), f"unexpected materials budget {budget}"
        instruments = list(scenario.instrument_ids)
        rev_inst = scenario.revision_instrument
        affected = list(scenario.affected_claim_ids)
        if not affected:
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                f"materials scenario {item.scenario_id} has no affected claims",
            )
        for cid in affected:
            if scenario.claim_spec(cid).instrument_id != rev_inst:
                raise ProtocolError(
                    ProtocolErrorCode.INVALID_VALUE,
                    f"affected claim {cid} not bound to revised instrument in {item.scenario_id}",
                )
        # Golden queries only the revised instrument exactly once.
        if 1 > budget:
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                f"golden materials policy needs 1 call but budget is {budget} in {item.scenario_id}",
            )
        golden_ok += 1
        if budget == 1:
            tight_count += 1
            # Blind query-all queries sorted instruments: the revised
            # instrument is sorted second on tight scenarios, so its required
            # receipt is unreachable once the single call is spent.
            if instruments.index(rev_inst) == 0:
                raise ProtocolError(
                    ProtocolErrorCode.INVALID_VALUE,
                    f"tight scenario {item.scenario_id} revised instrument sorts first",
                )
            if len(instruments) > budget:
                query_all_exhausted += 1
                if instruments.index(rev_inst) >= budget:
                    query_all_missed_required += 1
        else:
            loose_count += 1
    if tight_count < 300:
        raise ProtocolError(
            ProtocolErrorCode.INVALID_VALUE,
            f"insufficient tight materials scenarios: {tight_count}",
        )
    if query_all_missed_required != tight_count:
        raise ProtocolError(
            ProtocolErrorCode.INVALID_VALUE,
            "not every tight materials scenario blocks blind query-all before required evidence",
        )
    return {
        "domain": "materials",
        "scenario_count": len(pool),
        "tight_budget_scenarios": tight_count,
        "loose_budget_scenarios": loose_count,
        "golden_solvable_count": golden_ok,
        "query_all_exhausted_count": query_all_exhausted,
        "query_all_missed_required_count": query_all_missed_required,
        "passed": True,
    }


def verify_software_budget_invariant(
    scenarios: Sequence[FrozenScenario] | None = None,
) -> dict[str, Any]:
    """Verify golden solvability and blind query-all exhaustion for software."""

    pool = list(scenarios) if scenarios is not None else list(get_software_scenarios())
    tight_count = 0
    loose_count = 0
    golden_ok = 0
    query_all_exhausted = 0
    query_all_blocked_affected = 0
    for item in pool:
        sc: SoftwareScenario = item.private
        n1 = len(sc.required_stage1)
        n2 = len(sc.required_stage2)
        affected = set(sc.affected_checks)
        a = len(affected)
        budget = sc.check_budget
        if not affected:
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                f"software scenario {item.scenario_id} has no affected checks",
            )
        golden_calls = n1 + a
        if golden_calls > budget:
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                f"golden software policy needs {golden_calls} > budget {budget} in {item.scenario_id}",
            )
        golden_ok += 1
        if sc.tight:
            tight_count += 1
            if budget != golden_calls:
                raise ProtocolError(
                    ProtocolErrorCode.INVALID_VALUE,
                    f"tight software budget mismatch in {item.scenario_id}: {budget} != {golden_calls}",
                )
            query_all_total = n1 + n2
            if query_all_total <= budget:
                raise ProtocolError(
                    ProtocolErrorCode.INVALID_VALUE,
                    f"tight scenario {item.scenario_id} does not exhaust query-all",
                )
            query_all_exhausted += 1
            # Tight scenarios order unaffected checks first and affected last;
            # the remaining budget is exactly ``a`` < n2, so the final affected
            # check is always blocked before obtaining a fresh receipt.
            if len(sc.required_stage2) < 1 or sc.required_stage2[-1].check_id not in affected:
                raise ProtocolError(
                    ProtocolErrorCode.INVALID_VALUE,
                    f"tight scenario {item.scenario_id} does not place affected check last",
                )
            if n2 - 1 >= a:
                query_all_blocked_affected += 1
            else:  # pragma: no cover - arithmetic guard
                raise ProtocolError(
                    ProtocolErrorCode.INVALID_VALUE,
                    f"tight ordering invariant violated in {item.scenario_id}",
                )
        else:
            loose_count += 1
            expected_loose = n1 + n2
            if budget != expected_loose:
                raise ProtocolError(
                    ProtocolErrorCode.INVALID_VALUE,
                    f"loose software budget mismatch in {item.scenario_id}",
                )
    if tight_count < 300:
        raise ProtocolError(
            ProtocolErrorCode.INVALID_VALUE,
            f"insufficient tight software scenarios: {tight_count}",
        )
    if query_all_blocked_affected != tight_count:
        raise ProtocolError(
            ProtocolErrorCode.INVALID_VALUE,
            "not every tight software scenario blocks query-all affected receipts",
        )
    return {
        "domain": "software",
        "scenario_count": len(pool),
        "tight_budget_scenarios": tight_count,
        "loose_budget_scenarios": loose_count,
        "golden_solvable_count": golden_ok,
        "query_all_exhausted_count": query_all_exhausted,
        "query_all_blocked_affected_count": query_all_blocked_affected,
        "passed": True,
    }


__all__ = [
    "FrozenScenario",
    "MATERIALS_FAMILY_TYPES",
    "MATERIALS_GROUP_COUNT",
    "SOFTWARE_EVENT_KINDS",
    "SOFTWARE_GROUP_COUNT",
    "SoftwareCheckSpec",
    "SoftwareGold",
    "SoftwareGoldClaim",
    "SoftwareScenario",
    "build_check_receipt",
    "compute_software_reference_gold",
    "generate_materials_scenarios",
    "generate_software_scenarios",
    "get_frozen_scenarios",
    "get_materials_scenarios",
    "get_software_scenarios",
    "input_digest_from_files",
    "project_fingerprint_from_files",
    "verify_materials_budget_invariant",
    "verify_software_budget_invariant",
]
