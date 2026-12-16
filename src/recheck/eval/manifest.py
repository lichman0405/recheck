"""Frozen evaluation manifest, split isolation verification and tamper detection.

The frozen manifest records canonical SHA-256 digests of:

1. ``model_spec`` (frozen model contract for P5.2),
2. ``config_digest`` (ratios, false-accept cap, tolerances, scoring rules),
3. ``prompts_digest`` (frozen system/user prompts),
4. ``budget_digest`` (frozen per-scenario and aggregate budget map),
5. ``grader_digest`` (exact source bytes of frozen grader modules + policy version),
6. ``dataset_digest`` and ``sample_digests`` (sorted per-scenario manifest),
7. ``split_manifest_digest`` (key-free ``SplitManifest`` digest),
8. ``manifest_digest`` (canonical digest over all fields above).

No secret key material is ever written to the manifest.  Formal blind splits
must be computed through ``FormalKeyFileProvider`` reading only
``RECHECK_GRADER_SPLIT_KEY_FILE``; fallback to ``PUBLIC_TEST_SPLIT_KEY`` is
forbidden by ``recheck.protocol.split``.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from recheck.eval.datasets import FrozenScenario, get_frozen_scenarios
from recheck.eval.prompts import frozen_prompts
from recheck.protocol.canonical import canonical_hash, canonical_json_str, sha256_prefixed
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode
from recheck.protocol.split import (
    DEFAULT_SPLIT_RATIOS,
    SPLIT_ALGORITHM_VERSION,
    FormalKeyFileProvider,
    PublicTestKeyProvider,
    SplitAssignmentResult,
    SplitRatios,
    assign_splits,
    build_atomic_groups,
    build_split_manifest,
)

FROZEN_MANIFEST_SCHEMA_VERSION = "recheck.p51.frozen_manifest.v1"
GRADING_POLICY_VERSION = "recheck-p51-grading-v1"

MODEL_SPEC: dict[str, Any] = {
    "schema_version": "recheck.p51.model_spec.v1",
    "model_id": "deepseek-flash",
    "provider_model_name": "deepseek-flash",
    "temperature": 0.0,
    "top_p": 1.0,
    "max_tokens": 4096,
    "tool_calling": True,
    "deterministic_seed_policy": "fixed",
    "notes": "Frozen model contract for P5.2 real-model experiments; P5.1 scripts do not call any model.",
}

FROZEN_CONFIG: dict[str, Any] = {
    "schema_version": "recheck.p51.config.v1",
    "split_algorithm_version": SPLIT_ALGORITHM_VERSION,
    "split_ratios_bps": {"train": 6000, "dev": 2000, "blind": 2000},
    "false_accept_cap": 0.25,
    "uncapped_comparison": True,
    "materials": {
        "tolerance": 0.001,
        "output_decimals": 3,
        "threshold_mpa": 5,
        "strict_pass_rule": "verdict_and_interval_and_evidence_ref_and_genuine_receipt",
    },
    "software": {
        "strict_pass_rule": "verdict_and_evidence_and_recomputed_repair_contract",
        "reuse_rule": "complete_reliable_coverage_matching_input_and_checker_digest_not_dependency_affected",
    },
    "budget_rules": {
        "materials": {"tight_per_scenario": 1, "loose_per_scenario": 2},
        "software": {
            "tight_per_scenario": "stage1_required_checks + affected_stage2_checks",
            "loose_per_scenario": "stage1_required_checks + stage2_required_checks",
        },
    },
    "blind_thresholds_per_domain": {
        "min_independent_blind_groups": 60,
        "min_blind_scenarios": 120,
        "min_blind_pairs": 60,
    },
    "metrics": {
        "zero_denominator_policy": "NA",
        "exception_policy": "checker_errors_excluded_from_model_error_denominators_and_logged_to_anomaly_queue",
    },
}

FROZEN_GRADER_MODULES: tuple[str, ...] = (
    "domains/materials/exact.py",
    "domains/software/checkers.py",
    "domains/software/json_report.py",
    "domains/software/repair_contract.py",
    "eval/grading.py",
    "grading/materials.py",
)


def frozen_config() -> dict[str, Any]:
    return json.loads(json.dumps(FROZEN_CONFIG))


def default_grader_sources() -> dict[str, bytes]:
    package_root = Path(__file__).resolve().parents[1]
    sources: dict[str, bytes] = {}
    for rel in FROZEN_GRADER_MODULES:
        path = package_root / Path(*rel.split("/"))
        if not path.is_file():
            raise ProtocolError(
                ProtocolErrorCode.OBJECT_NOT_FOUND,
                f"Frozen grader module missing: {rel}",
                details={"module": rel},
            )
        sources[rel] = path.read_bytes()
    return sources


def compute_grader_digest(grader_sources: Mapping[str, bytes] | None = None) -> str:
    sources = default_grader_sources() if grader_sources is None else dict(grader_sources)
    hasher = hashlib.sha256()
    policy_bytes = GRADING_POLICY_VERSION.encode("utf-8")
    hasher.update(len(policy_bytes).to_bytes(8, "big"))
    hasher.update(policy_bytes)
    for rel in sorted(sources.keys()):
        data = bytes(sources[rel])
        rel_bytes = rel.encode("utf-8")
        hasher.update(len(rel_bytes).to_bytes(8, "big"))
        hasher.update(rel_bytes)
        hasher.update(len(data).to_bytes(8, "big"))
        hasher.update(data)
    return "sha256:" + hasher.hexdigest()


def frozen_budget_payload(scenarios: Sequence[FrozenScenario]) -> dict[str, Any]:
    per_scenario = {
        s.scenario_id: int(s.budget) for s in sorted(scenarios, key=lambda x: x.scenario_id)
    }
    by_domain: dict[str, dict[str, int]] = {}
    for domain in ("materials", "software"):
        subset = [s for s in scenarios if s.domain == domain]
        by_domain[domain] = {
            "scenario_count": len(subset),
            "total_budget": sum(int(s.budget) for s in subset),
            "min_budget": min((int(s.budget) for s in subset), default=0),
            "max_budget": max((int(s.budget) for s in subset), default=0),
        }
    return {
        "schema_version": "recheck.p51.budget.v1",
        "per_scenario": per_scenario,
        "aggregate": by_domain,
    }


def _group_id_map(scenarios: Sequence[FrozenScenario]) -> dict[str, str]:
    groups = build_atomic_groups([s.descriptor() for s in scenarios])
    out: dict[str, str] = {}
    for group in groups:
        for sid in group.scenario_ids:
            out[sid] = group.group_id
    return out


def _compute_sample_digests(
    scenarios: Sequence[FrozenScenario],
    group_ids: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    if group_ids is None:
        group_ids = _group_id_map(scenarios)
    samples: list[dict[str, Any]] = []
    for s in sorted(scenarios, key=lambda x: (x.domain, x.scenario_id)):
        if s.scenario_id not in group_ids:
            raise ProtocolError(
                ProtocolErrorCode.SPLIT_CONFIG_INVALID,
                f"Scenario missing from split groups: {s.scenario_id}",
                details={"scenario_id": s.scenario_id},
            )
        samples.append(
            {
                "scenario_id": s.scenario_id,
                "domain": s.domain,
                "group_id": group_ids[s.scenario_id],
                "family_id": s.family_id,
                "pair_id": s.pair_id,
                "pair_role": s.pair_role,
                "public_input_digest": s.public_input_digest,
            }
        )
    return samples


@dataclass(frozen=True)
class FrozenEvalManifest:
    schema_version: str
    model_spec: dict[str, Any]
    model_spec_digest: str
    config_digest: str
    prompts_digest: str
    budget_digest: str
    grader_digest: str
    dataset_digest: str
    sample_digests: tuple[dict[str, Any], ...]
    split_key_mode: str
    split_algorithm_version: str
    split_ratios_bps: dict[str, int]
    split_manifest_digest: str
    policy_version: str
    scenario_count: int
    domain_counts: dict[str, int]
    manifest_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "model_spec": json.loads(json.dumps(self.model_spec)),
            "model_spec_digest": self.model_spec_digest,
            "config_digest": self.config_digest,
            "prompts_digest": self.prompts_digest,
            "budget_digest": self.budget_digest,
            "grader_digest": self.grader_digest,
            "dataset_digest": self.dataset_digest,
            "sample_digests": [dict(x) for x in self.sample_digests],
            "split_key_mode": self.split_key_mode,
            "split_algorithm_version": self.split_algorithm_version,
            "split_ratios_bps": dict(self.split_ratios_bps),
            "split_manifest_digest": self.split_manifest_digest,
            "policy_version": self.policy_version,
            "scenario_count": self.scenario_count,
            "domain_counts": dict(self.domain_counts),
            "manifest_digest": self.manifest_digest,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FrozenEvalManifest":
        return cls(
            schema_version=str(data["schema_version"]),
            model_spec=dict(data["model_spec"]),
            model_spec_digest=str(data["model_spec_digest"]),
            config_digest=str(data["config_digest"]),
            prompts_digest=str(data["prompts_digest"]),
            budget_digest=str(data["budget_digest"]),
            grader_digest=str(data["grader_digest"]),
            dataset_digest=str(data["dataset_digest"]),
            sample_digests=tuple(dict(x) for x in data["sample_digests"]),
            split_key_mode=str(data["split_key_mode"]),
            split_algorithm_version=str(data["split_algorithm_version"]),
            split_ratios_bps=dict(data["split_ratios_bps"]),
            split_manifest_digest=str(data["split_manifest_digest"]),
            policy_version=str(data["policy_version"]),
            scenario_count=int(data["scenario_count"]),
            domain_counts=dict(data["domain_counts"]),
            manifest_digest=str(data["manifest_digest"]),
        )


def _unsigned_manifest_body(manifest: FrozenEvalManifest) -> dict[str, Any]:
    body = manifest.to_dict()
    body.pop("manifest_digest", None)
    return body


def build_frozen_manifest(
    scenarios: Sequence[FrozenScenario] | None,
    split_assignment: SplitAssignmentResult,
    *,
    model_spec: Mapping[str, Any] | None = None,
) -> FrozenEvalManifest:
    if scenarios is None:
        scenarios = get_frozen_scenarios()
    spec = json.loads(json.dumps(MODEL_SPEC if model_spec is None else dict(model_spec)))
    split_manifest = split_assignment.manifest
    group_ids = {
        sid: group.group_id for group in split_manifest.groups for sid in group.scenario_ids
    }
    samples = _compute_sample_digests(scenarios, group_ids)
    ratio_dict = split_manifest.ratios_bps.to_canonical_dict()
    ratios = {
        "train": int(ratio_dict["train_bps"]),
        "dev": int(ratio_dict["dev_bps"]),
        "blind": int(ratio_dict["blind_bps"]),
    }
    domain_counts = {
        "materials": sum(1 for s in scenarios if s.domain == "materials"),
        "software": sum(1 for s in scenarios if s.domain == "software"),
    }
    body_fields = dict(
        schema_version=FROZEN_MANIFEST_SCHEMA_VERSION,
        model_spec=spec,
        model_spec_digest=canonical_hash(spec),
        config_digest=canonical_hash(frozen_config()),
        prompts_digest=canonical_hash(frozen_prompts()),
        budget_digest=canonical_hash(frozen_budget_payload(scenarios)),
        grader_digest=compute_grader_digest(),
        dataset_digest=canonical_hash(samples),
        sample_digests=tuple(samples),
        split_key_mode=split_manifest.key_mode,
        split_algorithm_version=split_manifest.algorithm_version,
        split_ratios_bps=ratios,
        split_manifest_digest=split_manifest.manifest_digest,
        policy_version=GRADING_POLICY_VERSION,
        scenario_count=len(scenarios),
        domain_counts=domain_counts,
    )
    provisional = FrozenEvalManifest(manifest_digest="sha256:" + "0" * 64, **body_fields)
    digest = canonical_hash(_unsigned_manifest_body(provisional))
    return FrozenEvalManifest(manifest_digest=digest, **body_fields)


def _mismatch(field: str, *, expected: Any, actual: Any) -> None:
    raise ProtocolError(
        ProtocolErrorCode.OBJECT_HASH_MISMATCH,
        f"Frozen evaluation manifest verification failed for {field}",
        details={"field": field, "expected": expected, "actual": actual},
    )


def verify_frozen_manifest(
    manifest: FrozenEvalManifest | Mapping[str, Any],
    scenarios: Sequence[FrozenScenario] | None = None,
    split_assignment: SplitAssignmentResult | None = None,
    *,
    model_spec: Mapping[str, Any] | None = None,
    config: Mapping[str, Any] | None = None,
    prompts: Mapping[str, Any] | None = None,
    budget_payload: Mapping[str, Any] | None = None,
    grader_sources: Mapping[str, bytes] | None = None,
    sample_digests: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Recompute every frozen digest and reject any tampered artifact."""

    if not isinstance(manifest, FrozenEvalManifest):
        manifest = FrozenEvalManifest.from_dict(manifest)
    if scenarios is None:
        scenarios = get_frozen_scenarios()

    # 1. Self digest over the stored body.
    recomputed_self = canonical_hash(_unsigned_manifest_body(manifest))
    if recomputed_self != manifest.manifest_digest:
        _mismatch("manifest_digest", expected=recomputed_self, actual=manifest.manifest_digest)

    # 2. Model spec.
    expected_spec = MODEL_SPEC if model_spec is None else dict(model_spec)
    if model_spec is None and manifest.model_spec != MODEL_SPEC:
        _mismatch("model_spec", expected=MODEL_SPEC, actual=manifest.model_spec)
    expected_model_digest = canonical_hash(expected_spec)
    if expected_model_digest != manifest.model_spec_digest:
        _mismatch(
            "model_spec_digest",
            expected=expected_model_digest,
            actual=manifest.model_spec_digest,
        )

    # 3. Config.
    expected_config = frozen_config() if config is None else dict(config)
    expected_config_digest = canonical_hash(expected_config)
    if expected_config_digest != manifest.config_digest:
        _mismatch(
            "config_digest", expected=expected_config_digest, actual=manifest.config_digest
        )

    # 4. Prompts.
    expected_prompts = frozen_prompts() if prompts is None else dict(prompts)
    expected_prompts_digest = canonical_hash(expected_prompts)
    if expected_prompts_digest != manifest.prompts_digest:
        _mismatch(
            "prompts_digest",
            expected=expected_prompts_digest,
            actual=manifest.prompts_digest,
        )

    # 5. Budgets.
    expected_budget = (
        frozen_budget_payload(scenarios)
        if budget_payload is None
        else dict(budget_payload)
    )
    expected_budget_digest = canonical_hash(expected_budget)
    if expected_budget_digest != manifest.budget_digest:
        _mismatch(
            "budget_digest", expected=expected_budget_digest, actual=manifest.budget_digest
        )

    # 6. Grader sources.
    expected_grader_digest = compute_grader_digest(grader_sources)
    if expected_grader_digest != manifest.grader_digest:
        _mismatch(
            "grader_digest",
            expected=expected_grader_digest,
            actual=manifest.grader_digest,
        )

    # 7. Sample digests and dataset digest.
    stored_samples = [dict(x) for x in manifest.sample_digests]
    if sample_digests is not None:
        expected_samples = [dict(x) for x in sample_digests]
    else:
        expected_samples = _compute_sample_digests(scenarios)
    reconstructed_stored = sorted(
        stored_samples, key=lambda x: (str(x.get("domain")), str(x.get("scenario_id")))
    )
    expected_sorted = sorted(
        expected_samples, key=lambda x: (str(x.get("domain")), str(x.get("scenario_id")))
    )
    if reconstructed_stored != expected_sorted:
        _mismatch("sample_digests", expected=len(expected_sorted), actual=len(reconstructed_stored))
    expected_dataset_digest = canonical_hash(expected_sorted)
    if expected_dataset_digest != manifest.dataset_digest:
        _mismatch(
            "dataset_digest",
            expected=expected_dataset_digest,
            actual=manifest.dataset_digest,
        )
    if len(expected_sorted) != manifest.scenario_count:
        _mismatch(
            "scenario_count", expected=len(expected_sorted), actual=manifest.scenario_count
        )

    # 8. Split manifest digest (recomputed key-free from scenarios and key_mode).
    try:
        ratios = SplitRatios(
            train_bps=int(manifest.split_ratios_bps["train"]),
            dev_bps=int(manifest.split_ratios_bps["dev"]),
            blind_bps=int(manifest.split_ratios_bps["blind"]),
        )
    except Exception as exc:  # noqa: BLE001
        raise ProtocolError(
            ProtocolErrorCode.OBJECT_HASH_MISMATCH,
            f"Frozen evaluation manifest split ratios invalid: {exc}",
        ) from exc
    key_mode = manifest.split_key_mode
    if key_mode not in ("public_test", "formal_grader"):
        _mismatch("split_key_mode", expected="public_test|formal_grader", actual=key_mode)
    recomputed_split = build_split_manifest(
        [s.descriptor() for s in scenarios],
        key_mode=key_mode,  # type: ignore[arg-type]
        ratios=ratios,
    )
    if recomputed_split.manifest_digest != manifest.split_manifest_digest:
        _mismatch(
            "split_manifest_digest",
            expected=recomputed_split.manifest_digest,
            actual=manifest.split_manifest_digest,
        )
    if split_assignment is not None:
        if split_assignment.manifest.manifest_digest != manifest.split_manifest_digest:
            _mismatch(
                "split_assignment_manifest_digest",
                expected=manifest.split_manifest_digest,
                actual=split_assignment.manifest.manifest_digest,
            )
    return {
        "verified": True,
        "manifest_digest": manifest.manifest_digest,
        "checked_artifacts": [
            "manifest_digest",
            "model_spec_digest",
            "config_digest",
            "prompts_digest",
            "budget_digest",
            "grader_digest",
            "sample_digests",
            "dataset_digest",
            "split_manifest_digest",
        ],
    }


# ---------------------------------------------------------------------------
# Cross-split reuse verifier
# ---------------------------------------------------------------------------


def _contamination(kind: str, value: str, splits: Sequence[str]) -> None:
    raise ProtocolError(
        ProtocolErrorCode.SPLIT_CONFIG_INVALID,
        f"Cross-split contamination detected for {kind}={value!r} across splits {sorted(splits)}",
        details={"kind": kind, "value": value, "splits": sorted(splits)},
    )


def verify_zero_cross_split_reuse(
    scenarios: Sequence[FrozenScenario],
    assignment: SplitAssignmentResult,
    *,
    content_digests: Mapping[str, str] | None = None,
    min_blind_groups: int = 60,
    min_blind_scenarios: int = 120,
    min_blind_pairs: int = 60,
) -> dict[str, Any]:
    """Verify zero cross-split reuse and per-domain blind-count thresholds."""

    scenario_splits = dict(assignment.scenario_splits)
    split_by_id: dict[str, str] = {}
    for s in scenarios:
        if s.scenario_id not in scenario_splits:
            raise ProtocolError(
                ProtocolErrorCode.SPLIT_CONFIG_INVALID,
                f"Scenario missing from split assignment: {s.scenario_id}",
                details={"scenario_id": s.scenario_id},
            )
        split_by_id[s.scenario_id] = scenario_splits[s.scenario_id]

    group_ids = {
        sid: group.group_id
        for group in assignment.manifest.groups
        for sid in group.scenario_ids
    }
    # Every scenario inside a manifest group must receive the same split.
    group_to_splits: dict[str, set[str]] = {}
    for s in scenarios:
        gid = group_ids.get(s.scenario_id)
        if gid is None:
            raise ProtocolError(
                ProtocolErrorCode.SPLIT_CONFIG_INVALID,
                f"Scenario missing from manifest groups: {s.scenario_id}",
            )
        group_to_splits.setdefault(gid, set()).add(split_by_id[s.scenario_id])
    for gid, splits in group_to_splits.items():
        if len(splits) > 1:
            _contamination("group_id", gid, splits)

    def check_disjoint(kind: str, entity_splits: dict[str, set[str]]) -> None:
        for value, splits in entity_splits.items():
            if len(splits) > 1:
                _contamination(kind, value, splits)

    maps: dict[str, dict[str, set[str]]] = {
        "scenario_id": {},
        "group_id": {},
        "family_id": {},
        "raw_source_id": {},
        "pair_id": {},
        "content_digest": {},
    }
    for s in scenarios:
        split = split_by_id[s.scenario_id]
        maps["scenario_id"].setdefault(s.scenario_id, set()).add(split)
        maps["group_id"].setdefault(group_ids[s.scenario_id], set()).add(split)
        maps["family_id"].setdefault(s.family_id, set()).add(split)
        for src in s.raw_source_ids:
            maps["raw_source_id"].setdefault(src, set()).add(split)
        if s.pair_id is not None:
            maps["pair_id"].setdefault(s.pair_id, set()).add(split)
        if content_digests is not None:
            digest = content_digests.get(s.scenario_id)
        else:
            digest = getattr(s, "content_digest", None) or getattr(
                s, "public_input_digest", None
            )
        if digest:
            maps["content_digest"].setdefault(str(digest), set()).add(split)

    for kind, entity_splits in maps.items():
        check_disjoint(kind, entity_splits)

    # Base / variant pairs must share the split assignment.
    pair_groups: dict[str, list[FrozenScenario]] = {}
    for s in scenarios:
        if s.pair_id is not None:
            pair_groups.setdefault(s.pair_id, []).append(s)
    for pair_id, members in pair_groups.items():
        splits = {split_by_id[m.scenario_id] for m in members}
        if len(splits) > 1:
            _contamination("pair_id", pair_id, splits)
        if any(m.pair_role == "base" for m in members) and any(
            m.pair_role == "variant" for m in members
        ):
            base_splits = {split_by_id[m.scenario_id] for m in members if m.pair_role == "base"}
            variant_splits = {
                split_by_id[m.scenario_id] for m in members if m.pair_role == "variant"
            }
            if base_splits != variant_splits:
                _contamination("pair_role_split", pair_id, base_splits | variant_splits)

    domain_counts: dict[str, dict[str, Any]] = {}
    domains_present = {s.domain for s in scenarios}
    for domain in ("materials", "software"):
        if domain not in domains_present:
            continue
        subset = [s for s in scenarios if s.domain == domain]
        blind = [s for s in subset if split_by_id[s.scenario_id] == "blind"]
        blind_group_ids = {group_ids[s.scenario_id] for s in blind}
        blind_pair_ids: set[str] = set()
        for pair_id, members in pair_groups.items():
            if not members or not all(m.domain == domain for m in members):
                continue
            if all(split_by_id[m.scenario_id] == "blind" for m in members) and len(members) >= 2:
                blind_pair_ids.add(pair_id)
        counts = {
            "scenario_count": len(subset),
            "train_scenarios": sum(
                1 for s in subset if split_by_id[s.scenario_id] == "train"
            ),
            "dev_scenarios": sum(1 for s in subset if split_by_id[s.scenario_id] == "dev"),
            "blind_scenarios": len(blind),
            "independent_blind_groups": len(blind_group_ids),
            "blind_pairs": len(blind_pair_ids),
        }
        if (
            counts["independent_blind_groups"] < min_blind_groups
            or counts["blind_scenarios"] < min_blind_scenarios
            or counts["blind_pairs"] < min_blind_pairs
        ):
            raise ProtocolError(
                ProtocolErrorCode.SPLIT_CONFIG_INVALID,
                f"Insufficient blind split coverage for domain {domain}",
                details={
                    "domain": domain,
                    **counts,
                    "required": {
                        "min_blind_groups": min_blind_groups,
                        "min_blind_scenarios": min_blind_scenarios,
                        "min_blind_pairs": min_blind_pairs,
                    },
                },
            )
        domain_counts[domain] = counts

    return {
        "passed": True,
        "algorithm_version": assignment.manifest.algorithm_version,
        "key_mode": assignment.manifest.key_mode,
        "ratios_bps": assignment.manifest.ratios_bps.to_canonical_dict(),
        "group_count": len(set(group_ids.values())),
        "scenario_count": len(scenarios),
        "disjoint_entity_counts": {k: len(v) for k, v in maps.items()},
        "domain_counts": domain_counts,
        "checked_fields": [
            "scenario_id",
            "group_id",
            "family_id",
            "raw_source_id",
            "pair_id",
            "pair_role_split",
            "content_digest",
        ],
    }


def resolve_split_provider(mode: str, *, env: Mapping[str, str] | None = None) -> Any:
    """Return the explicit provider for a mode; never allows fallback for formal_blind."""

    if mode == "public_test":
        return PublicTestKeyProvider()
    if mode == "formal_blind":
        # Reads ONLY RECHECK_GRADER_SPLIT_KEY_FILE; no CLI key argument is accepted.
        return FormalKeyFileProvider(env_var="RECHECK_GRADER_SPLIT_KEY_FILE", env=env)
    raise ProtocolError(
        ProtocolErrorCode.SPLIT_CONFIG_INVALID,
        f"Unsupported split mode {mode!r}; expected 'public_test' or 'formal_blind'",
    )


def assign_frozen_splits(
    scenarios: Sequence[FrozenScenario] | None,
    *,
    mode: str,
    env: Mapping[str, str] | None = None,
    require_formal: bool | None = None,
) -> tuple[SplitAssignmentResult, bytes]:
    """Assign splits for the selected mode and return (assignment, key_bytes_for_scan_only)."""

    if scenarios is None:
        scenarios = get_frozen_scenarios()
    if mode == "public_test":
        provider = PublicTestKeyProvider()
        formal_required = False if require_formal is None else bool(require_formal)
    elif mode == "formal_blind":
        provider = FormalKeyFileProvider(env_var="RECHECK_GRADER_SPLIT_KEY_FILE", env=env)
        formal_required = True if require_formal is None else bool(require_formal)
    else:
        raise ProtocolError(
            ProtocolErrorCode.SPLIT_CONFIG_INVALID,
            f"Unsupported split mode {mode!r}",
        )
    assignment = assign_splits(
        [s.descriptor() for s in scenarios],
        key_provider=provider,
        ratios=DEFAULT_SPLIT_RATIOS,
        require_formal=formal_required,
    )
    expected_mode = "public_test" if mode == "public_test" else "formal_grader"
    if assignment.manifest.key_mode != expected_mode:
        raise ProtocolError(
            ProtocolErrorCode.SPLIT_CONFIG_INVALID,
            f"Split key_mode mismatch: {assignment.manifest.key_mode} != {expected_mode}",
        )
    key_bytes = provider.load_key_bytes()
    return assignment, key_bytes


__all__ = [
    "FROZEN_CONFIG",
    "FROZEN_GRADER_MODULES",
    "FROZEN_MANIFEST_SCHEMA_VERSION",
    "GRADING_POLICY_VERSION",
    "MODEL_SPEC",
    "FrozenEvalManifest",
    "assign_frozen_splits",
    "build_frozen_manifest",
    "compute_grader_digest",
    "default_grader_sources",
    "frozen_budget_payload",
    "frozen_config",
    "resolve_split_provider",
    "verify_frozen_manifest",
    "verify_zero_cross_split_reuse",
]
