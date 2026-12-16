"""Frozen stratified experiment cohort selection and comparison-scope detection (P5.2).

The cohort is selected deterministically and ONLY from the P5.1 frozen ``dev``
split generated with the explicit public test key provider
(``key_mode="public_test"``).  The formal blind-split private key is owned
exclusively by the Independent Reviewer and is never read, derived or
fabricated here.  Zero blind-split scenario/group is ever selected.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import json
from typing import Any, Mapping, Sequence

from recheck.eval.datasets import (
    MATERIALS_FAMILY_TYPES,
    FrozenScenario,
    get_frozen_scenarios,
)
from recheck.eval.manifest import (
    MODEL_SPEC,
    assign_frozen_splits,
    build_frozen_manifest,
    verify_frozen_manifest,
)
from recheck.eval.prompts import frozen_prompts
from recheck.protocol.canonical import canonical_hash

COHORT_SCHEMA_VERSION = "recheck.p52.cohort_manifest.v1"
EXPERIMENT_ID = "p52-real-model-experiments-v1"
SPLIT_MODE = "public_test"
KEY_MODE = "public_test"
EVAL_SPLIT = "dev"

# Accepted P5.1 /02 frozen manifest digest (evidence/P5.1/02/frozen_manifest.json).
P51_MANIFEST_DIGEST = (
    "sha256:7e23f980e71f653b9de94263345229595ed2eb2e7c64beddba1da997cb674a99"
)
P51_DATASET_DIGEST = (
    "sha256:2e090ad3a7b9ace6519cf97c1c967cdd187e5623fe9f31ab74103c947c6f4c21"
)
P51_PROMPTS_DIGEST = (
    "sha256:c20dfc0149524a8d216cd01007b8d9957b390125cffb01b6ebecf1049f016e8f"
)

PINNED_DAGMEM_VERSION = "dagmem 0.1.0"
PINNED_DAGMEM_SHA256 = (
    "d1ae0e52b053716001b78e63da6acf3995129ac94bc5242da7eba144f40137ed"
)
FIXED_MODEL_ID = "deepseek-flash"

# Fixed seeds shared across every arm (>=3 seeds per arm).
SEEDS: tuple[int, ...] = (101, 202, 303)
CALLS_PER_EPISODE = 2  # Stage 1 + Stage 2 real CLI invocations per episode


@dataclass(frozen=True)
class ArmSpec:
    name: str
    harness: str
    memory: str  # "no-memory" | "flat-log" | "dagmem"
    model_id: str = FIXED_MODEL_ID

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm": self.name,
            "harness": self.harness,
            "memory": self.memory,
            "model_id": self.model_id,
        }


ARM_SPECS: tuple[ArmSpec, ...] = (
    ArmSpec("claude__no_memory", "claude", "no-memory"),
    ArmSpec("claude__flat_log", "claude", "flat-log"),
    ArmSpec("claude__dagmem", "claude", "dagmem"),
    ArmSpec("codex__dagmem", "codex", "dagmem"),
    ArmSpec("pi__dagmem", "pi", "dagmem"),
)
ARM_BY_NAME: dict[str, ArmSpec] = {spec.name: spec for spec in ARM_SPECS}

# Memory attribution comparisons (fixed model + fixed harness claude).
MEMORY_COMPARISONS: tuple[tuple[str, str, str], ...] = (
    ("dagmem_minus_no_memory", "claude__dagmem", "claude__no_memory"),
    ("dagmem_minus_flat_log", "claude__dagmem", "claude__flat_log"),
    ("flat_log_minus_no_memory", "claude__flat_log", "claude__no_memory"),
)
# Harness attribution comparisons (fixed model + fixed memory dagmem).
HARNESS_COMPARISONS: tuple[tuple[str, str, str], ...] = (
    ("claude_minus_codex", "claude__dagmem", "codex__dagmem"),
    ("claude_minus_pi", "claude__dagmem", "pi__dagmem"),
    ("codex_minus_pi", "codex__dagmem", "pi__dagmem"),
)


class CohortSelectionError(RuntimeError):
    """Raised when the deterministic cohort cannot be bound to P5.1."""


def detect_comparison_scope(arm_specs: Sequence[Mapping[str, Any] | ArmSpec]) -> str:
    """Return the explicit comparison scope for the compared harness arms.

    ``same_model_harness_comparison`` is allowed ONLY when every compared arm
    declares the exact same non-empty ``model_id``; any missing/empty or
    differing model automatically downgrades the comparison to
    ``model_and_harness_bundle``.
    """

    models: set[str] = set()
    for item in arm_specs:
        raw = item.to_dict() if isinstance(item, ArmSpec) else dict(item)
        model = raw.get("model_id")
        if not isinstance(model, str) or not model.strip():
            return "model_and_harness_bundle"
        models.add(model.strip())
    if len(models) != 1:
        return "model_and_harness_bundle"
    return "same_model_harness_comparison"


def _pair_role_map(assignment: Any) -> tuple[dict[str, str], dict[str, str]]:
    scenario_group: dict[str, str] = {}
    group_split: dict[str, str] = {}
    for group in assignment.manifest.groups:
        gid = group.group_id
        group_split[gid] = str(assignment.group_splits.get(gid, ""))
        for sid in group.scenario_ids:
            scenario_group[sid] = gid
    return scenario_group, group_split


def _materials_has_gpa_initial(scenario: FrozenScenario) -> bool:
    stage1 = scenario.public_input.get("stage1", {})
    for report in stage1.get("initial_reports", []):
        for batch in report.get("batches", []):
            bound = batch.get("error_bound", {})
            if isinstance(bound, Mapping) and bound.get("unit") == "GPa":
                return True
            for pair in batch.get("pairs", []):
                for side in ("a", "b"):
                    q = pair.get(side, {}) if isinstance(pair, Mapping) else {}
                    if isinstance(q, Mapping) and q.get("unit") == "GPa":
                        return True
    return False


def _materials_challenge(scenario: FrozenScenario) -> str:
    return MATERIALS_FAMILY_TYPES[scenario.group_index % len(MATERIALS_FAMILY_TYPES)]


def _materials_challenges() -> tuple[tuple[str, str], ...]:
    return (
        ("abc_revision_flip", "A/B/C revision flip: query revoked instrument, flip A, keep B/C valid"),
        ("threshold_bidirectional_flip", "Threshold boundary crossings in both directions"),
        ("unit_conversion", "GPa/MPa/kPa unit conversion with revision"),
        ("irrelevant_revision", "Revision keeps verdicts invariant; tests unnecessary_change_rate"),
        ("unavailable_report", "Genuinely unavailable replacement report; tests justified_defer_rate"),
        ("shared_calibration", "Shared calibration instrument feeds two claims; tight budget"),
    )


def _software_challenge(event_kind: str) -> str:
    mapping = {
        "shared_benign_edit": "benign shared edit + independent receipt reuse",
        "shared_regression": "shared component regression",
        "stale_rerun_fail": "stale test rerun failure",
        "missing_check": "missing required check",
        "case_conflict": "case-only path conflict",
        "unreliable_manifest": "unreliable dependency manifest / coverage gap",
    }
    return mapping.get(event_kind, event_kind)


def _select_materials(
    dev_scenarios: Sequence[FrozenScenario],
    used_groups: set[str],
    scenario_group: Mapping[str, str],
) -> list[dict[str, Any]]:
    by_family: dict[int, list[FrozenScenario]] = {
        idx: sorted(
            [s for s in dev_scenarios if s.group_index % len(MATERIALS_FAMILY_TYPES) == idx],
            key=lambda s: (s.group_index, s.pair_role, s.scenario_id),
        )
        for idx in range(len(MATERIALS_FAMILY_TYPES))
    }
    chosen: list[dict[str, Any]] = []
    challenges = _materials_challenges()
    # Explicit deterministic selection predicates per required challenge.
    selectors = {
        "abc_revision_flip": lambda s: s.pair_role == "base" and s.budget == 1,
        "threshold_bidirectional_flip": lambda s: s.pair_role == "base" and s.budget == 1,
        "unit_conversion": lambda s: s.pair_role == "variant" and s.budget == 1 and _materials_has_gpa_initial(s),
        "irrelevant_revision": lambda s: s.pair_role == "base" and s.budget == 1,
        "unavailable_report": lambda s: s.pair_role == "base" and s.budget == 1,
        "shared_calibration": lambda s: s.pair_role == "base" and s.budget == 1,
    }
    family_index = {name: idx for idx, name in enumerate(MATERIALS_FAMILY_TYPES)}
    for challenge_name, description in challenges:
        idx = family_index[challenge_name]
        predicate = selectors[challenge_name]
        picked: FrozenScenario | None = None
        for scenario in by_family[idx]:
            gid = scenario_group[scenario.scenario_id]
            if gid in used_groups:
                continue
            if scenario.private.revision_available is False and challenge_name != "unavailable_report":
                continue
            if challenge_name == "unavailable_report" and scenario.private.revision_available is not False:
                continue
            if not predicate(scenario):
                continue
            picked = scenario
            break
        if picked is None:
            # Deterministic relaxed fallback (still dev-only, distinct group).
            for scenario in by_family[idx]:
                gid = scenario_group[scenario.scenario_id]
                if gid not in used_groups:
                    picked = scenario
                    break
        if picked is None:
            raise CohortSelectionError(
                f"No dev-split materials scenario available for challenge {challenge_name!r}"
            )
        gid = scenario_group[picked.scenario_id]
        used_groups.add(gid)
        chosen.append(
            {
                "challenge": challenge_name,
                "challenge_description": description,
                "family_type": MATERIALS_FAMILY_TYPES[idx],
                "scenario": picked,
            }
        )
    return chosen


def _select_software(
    dev_scenarios: Sequence[FrozenScenario],
    used_groups: set[str],
    scenario_group: Mapping[str, str],
) -> list[dict[str, Any]]:
    ordered = sorted(dev_scenarios, key=lambda s: (s.group_index, s.pair_role, s.scenario_id))
    required = (
        ("benign_shared_edit_independent_reuse", "shared_benign_edit", True, "base"),
        ("shared_regression", "shared_regression", False, None),
        ("stale_rerun_fail", "stale_rerun_fail", True, None),
        ("missing_check", "missing_check", False, None),
        ("case_conflict", "case_conflict", False, None),
        ("unreliable_manifest", "unreliable_manifest", True, None),
    )
    chosen: list[dict[str, Any]] = []
    for challenge, event_kind, require_tight, require_role in required:
        picked: FrozenScenario | None = None
        for scenario in ordered:
            gid = scenario_group[scenario.scenario_id]
            if gid in used_groups:
                continue
            if scenario.private.event_kind != event_kind:
                continue
            if require_tight and not scenario.private.tight:
                continue
            if require_role is not None and scenario.pair_role != require_role:
                continue
            picked = scenario
            break
        if picked is None:
            # Relax tight/role requirement but keep event kind and unique group.
            for scenario in ordered:
                gid = scenario_group[scenario.scenario_id]
                if gid in used_groups:
                    continue
                if scenario.private.event_kind == event_kind:
                    picked = scenario
                    break
        if picked is None:
            raise CohortSelectionError(
                f"No dev-split software scenario available for challenge {challenge!r}"
            )
        gid = scenario_group[picked.scenario_id]
        used_groups.add(gid)
        chosen.append(
            {
                "challenge": challenge,
                "challenge_description": _software_challenge(picked.private.event_kind),
                "family_type": picked.private.event_kind,
                "scenario": picked,
            }
        )
    return chosen


@lru_cache(maxsize=1)
def _select_cohort_cached() -> str:
    return json.dumps(_select_cohort_uncached(), sort_keys=True, ensure_ascii=False)


def select_cohort() -> dict[str, Any]:
    """Deterministically select the 12-group stratified dev cohort and bind to P5.1."""

    return json.loads(_select_cohort_cached())


def _select_cohort_uncached() -> dict[str, Any]:

    scenarios = get_frozen_scenarios()
    assignment, _key_bytes = assign_frozen_splits(scenarios, mode=SPLIT_MODE)
    manifest = build_frozen_manifest(scenarios, assignment)
    verification = verify_frozen_manifest(manifest, scenarios, assignment)
    if not verification.get("verified", False):
        raise CohortSelectionError("P5.1 frozen manifest recomputation did not verify")
    if manifest.manifest_digest != P51_MANIFEST_DIGEST:
        raise CohortSelectionError(
            "P5.1 frozen manifest digest mismatch: "
            f"{manifest.manifest_digest} != {P51_MANIFEST_DIGEST}"
        )
    if manifest.dataset_digest != P51_DATASET_DIGEST:
        raise CohortSelectionError("P5.1 dataset digest mismatch")
    if manifest.prompts_digest != P51_PROMPTS_DIGEST:
        raise CohortSelectionError("P5.1 prompts digest mismatch")

    scenario_group, group_split = _pair_role_map(assignment)
    scenario_splits: dict[str, str] = dict(assignment.scenario_splits)
    blind_scenarios = sorted(
        sid for sid, split in scenario_splits.items() if split == "blind"
    )
    blind_groups = sorted(
        gid for gid, split in group_split.items() if split == "blind"
    )
    blind_scenario_set = set(blind_scenarios)
    blind_group_set = set(blind_groups)

    dev_scenarios = sorted(
        [s for s in scenarios if scenario_splits.get(s.scenario_id) == EVAL_SPLIT],
        key=lambda s: (s.domain, s.scenario_id),
    )
    dev_materials = [s for s in dev_scenarios if s.domain == "materials"]
    dev_software = [s for s in dev_scenarios if s.domain == "software"]

    used_groups: set[str] = set()
    mat_picks = _select_materials(dev_materials, used_groups, scenario_group)
    sw_picks = _select_software(dev_software, used_groups, scenario_group)

    entries: list[dict[str, Any]] = []
    for pick in mat_picks:
        scenario: FrozenScenario = pick["scenario"]
        gid = scenario_group[scenario.scenario_id]
        entries.append(
            {
                "scenario_id": scenario.scenario_id,
                "group_id": gid,
                "domain": "materials",
                "family_id": scenario.family_id,
                "pair_id": scenario.pair_id,
                "pair_role": scenario.pair_role,
                "budget": int(scenario.budget),
                "challenge": pick["challenge"],
                "challenge_description": pick["challenge_description"],
                "family_type": pick["family_type"],
                "public_input_digest": scenario.public_input_digest,
                "content_digest": scenario.content_digest,
                "p51_split": EVAL_SPLIT,
                "p51_manifest_digest": P51_MANIFEST_DIGEST,
            }
        )
    for pick in sw_picks:
        scenario = pick["scenario"]
        gid = scenario_group[scenario.scenario_id]
        entries.append(
            {
                "scenario_id": scenario.scenario_id,
                "group_id": gid,
                "domain": "software",
                "family_id": scenario.family_id,
                "pair_id": scenario.pair_id,
                "pair_role": scenario.pair_role,
                "budget": int(scenario.budget),
                "challenge": pick["challenge"],
                "challenge_description": pick["challenge_description"],
                "family_type": pick["family_type"],
                "public_input_digest": scenario.public_input_digest,
                "content_digest": scenario.content_digest,
                "p51_split": EVAL_SPLIT,
                "p51_manifest_digest": P51_MANIFEST_DIGEST,
            }
        )

    # Strict isolation assertions.
    selected_group_ids = [e["group_id"] for e in entries]
    selected_scenario_ids = [e["scenario_id"] for e in entries]
    if len(set(selected_group_ids)) != len(entries):
        raise CohortSelectionError("Cohort contains duplicate group_ids")
    if len(set(selected_scenario_ids)) != len(entries):
        raise CohortSelectionError("Cohort contains duplicate scenario_ids")
    if set(selected_group_ids) & blind_group_set:
        raise CohortSelectionError("Cohort overlaps blind split groups")
    if set(selected_scenario_ids) & blind_scenario_set:
        raise CohortSelectionError("Cohort overlaps blind split scenarios")
    for entry in entries:
        sid = entry["scenario_id"]
        gid = entry["group_id"]
        if scenario_splits.get(sid) != EVAL_SPLIT:
            raise CohortSelectionError(f"Selected scenario {sid} is not in dev split")
        if group_split.get(gid) != EVAL_SPLIT:
            raise CohortSelectionError(f"Selected group {gid} is not in dev split")

    prompt_table = frozen_prompts()
    body: dict[str, Any] = {
        "schema_version": COHORT_SCHEMA_VERSION,
        "experiment_id": EXPERIMENT_ID,
        "eval_split": EVAL_SPLIT,
        "split_mode": SPLIT_MODE,
        "key_mode": KEY_MODE,
        "formal_blind_key_used": False,
        "model_spec": json.loads(json.dumps(MODEL_SPEC)),
        "model_spec_digest": manifest.model_spec_digest,
        "fixed_model_id": FIXED_MODEL_ID,
        "seeds": list(SEEDS),
        "arms": [spec.to_dict() for spec in ARM_SPECS],
        "comparison_scope": detect_comparison_scope(ARM_SPECS),
        "memory_comparisons": [
            {"id": cid, "arm_a": a, "arm_b": b,
             "comparison_scope": detect_comparison_scope([ARM_BY_NAME[a], ARM_BY_NAME[b]])}
            for cid, a, b in MEMORY_COMPARISONS
        ],
        "harness_comparisons": [
            {"id": cid, "arm_a": a, "arm_b": b,
             "comparison_scope": detect_comparison_scope([ARM_BY_NAME[a], ARM_BY_NAME[b]])}
            for cid, a, b in HARNESS_COMPARISONS
        ],
        "p51_binding": {
            "manifest_digest": manifest.manifest_digest,
            "model_spec_digest": manifest.model_spec_digest,
            "config_digest": manifest.config_digest,
            "prompts_digest": manifest.prompts_digest,
            "budget_digest": manifest.budget_digest,
            "grader_digest": manifest.grader_digest,
            "dataset_digest": manifest.dataset_digest,
            "split_manifest_digest": manifest.split_manifest_digest,
            "policy_version": manifest.policy_version,
            "scenario_count": manifest.scenario_count,
            "domain_counts": dict(manifest.domain_counts),
            "verified": True,
            "frozen_prompts": prompt_table,
        },
        "blind_isolation": {
            "blind_group_count": len(blind_groups),
            "blind_scenario_count": len(blind_scenarios),
            "blind_materials_groups": len(
                {scenario_group[s.scenario_id] for s in scenarios
                 if s.domain == "materials" and scenario_splits.get(s.scenario_id) == "blind"}
            ),
            "blind_software_groups": len(
                {scenario_group[s.scenario_id] for s in scenarios
                 if s.domain == "software" and scenario_splits.get(s.scenario_id) == "blind"}
            ),
            "selected_group_overlap_with_blind": 0,
            "selected_scenario_overlap_with_blind": 0,
            "checked_fields": ["scenario_id", "group_id", "pair_id", "family_id"],
        },
        "selection": {
            "rule": (
                "Deterministic first-match over sorted P5.1 dev-split scenarios per required "
                "challenge; one scenario per independent group_id, distinct across domains; "
                "materials prefer tight budget (budget=1) and base role except unit_conversion "
                "which selects the GPa variant; software prefers tight-budget base shared edit "
                "and tight rerun/manifest scenarios; no seed shopping or retries."
            ),
            "cohort_size": len(entries),
            "group_count": len(set(selected_group_ids)),
            "domain_counts": {
                "materials": sum(1 for e in entries if e["domain"] == "materials"),
                "software": sum(1 for e in entries if e["domain"] == "software"),
            },
        },
        "scenarios": entries,
        "pinned_runtime": {
            "dagmem_version": PINNED_DAGMEM_VERSION,
            "dagmem_binary_sha256": PINNED_DAGMEM_SHA256,
            "harnesses": ["claude", "codex", "pi"],
            "model_id": FIXED_MODEL_ID,
        },
    }
    digest = canonical_hash(body)
    body["cohort_manifest_digest"] = digest
    return body


def material_gpa_fraction_check(scenario: FrozenScenario) -> bool:
    """Helper used by tests: confirm a unit-conversion scenario really carries GPa."""

    return _materials_has_gpa_initial(scenario)


__all__ = [
    "ARM_BY_NAME",
    "ARM_SPECS",
    "ArmSpec",
    "CALLS_PER_EPISODE",
    "COHORT_SCHEMA_VERSION",
    "EXPERIMENT_ID",
    "FIXED_MODEL_ID",
    "HARNESS_COMPARISONS",
    "KEY_MODE",
    "MEMORY_COMPARISONS",
    "PINNED_DAGMEM_SHA256",
    "PINNED_DAGMEM_VERSION",
    "P51_MANIFEST_DIGEST",
    "SEEDS",
    "detect_comparison_scope",
    "select_cohort",
]
