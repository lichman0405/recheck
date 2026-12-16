"""Strict group-level training admission gate with whole-group quarantine.

Every rollout group is evaluated BEFORE anything is written to disk.  If ANY
sample in the group violates ANY invariant, the entire group is rejected
(``admitted=False``) and quarantined with structured reason codes covering the
nine illegal group classes required by P6.1:

1. ``nan_or_non_finite_reward``
2. ``reward_score_overflow``
3. ``missing_or_zero_padded_logprob``
4. ``mask_misalignment``
5. ``mixed_policy_version``
6. ``human_takeover_or_intervention``
7. ``pending_or_unresolved_tool_op``
8. ``version_drift``
9. ``cross_split_contamination``

A genuine deterministic token (``behavior_logprobs[i] == 0.0`` with
``logprob_present[i] is True`` and ``logprob_source == "behavior_policy"``) is
distinct from a zero-padded missing logprob (``logprob_present[i] is False``
even if the value is ``0.0``) and is ADMITTED.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

from recheck.protocol.canonical import canonical_hash, canonical_json_str
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode
from recheck.protocol.split import SplitAssignmentResult

# ---------------------------------------------------------------------------
# Reason codes
# ---------------------------------------------------------------------------


class RejectionCode(StrEnum):
    """The nine frozen group-level rejection reason codes."""

    NAN_OR_NON_FINITE_REWARD = "nan_or_non_finite_reward"
    REWARD_SCORE_OVERFLOW = "reward_score_overflow"
    MISSING_OR_ZERO_PADDED_LOGPROB = "missing_or_zero_padded_logprob"
    MASK_MISALIGNMENT = "mask_misalignment"
    MIXED_POLICY_VERSION = "mixed_policy_version"
    HUMAN_TAKEOVER_OR_INTERVENTION = "human_takeover_or_intervention"
    PENDING_OR_UNRESOLVED_TOOL_OP = "pending_or_unresolved_tool_op"
    VERSION_DRIFT = "version_drift"
    CROSS_SPLIT_CONTAMINATION = "cross_split_contamination"


ALL_REJECTION_CODES: tuple[str, ...] = tuple(code.value for code in RejectionCode)

_SHA256_PREFIX_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RejectionReason:
    """One structured reason why a sample/group violated admission invariants."""

    code: str
    message: str
    sample_id: str | None = None
    subcode: str = ""
    field: str | None = None
    index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "subcode": self.subcode,
            "sample_id": self.sample_id,
            "field": self.field,
            "index": self.index,
            "message": self.message,
        }


@dataclass(frozen=True)
class RewardComponent:
    """One reward component with its weight (weighted product = value * weight)."""

    name: str
    value: Any = None
    weight: Any = 1.0
    source_receipt_id: str | None = None


@dataclass(frozen=True)
class GenerationTurn:
    """Policy metadata for one generation turn within a rollout sample."""

    turn_index: int = 0
    policy_version: Any = None
    policy_checkpoint_id: Any = None
    model_id: Any = None
    renderer_version: Any = None


@dataclass(frozen=True)
class TokenSampleStream:
    """Raw-precision token sampling stream for a rollout."""

    token_ids: Any = ()
    loss_mask: Any = ()
    behavior_logprobs: Any = ()
    token_roles: Any = ()
    logprob_present: Any = ()
    logprob_source: Any = "behavior_policy"
    precision_source: Any = "raw_stream"
    sampled_positions: Any = None


@dataclass(frozen=True)
class ToolOperation:
    """Immutable tool operation receipt reference."""

    operation_id: Any = ""
    status: Any = ""
    receipt_id: Any = None
    receipt_digest: Any = None
    expected_receipt_digest: Any = None
    receipt_payload: Any = None
    receipt_immutable: Any = True


@dataclass(frozen=True)
class RolloutSample:
    """One native-policy-sampled rollout in a training group."""

    sample_id: str
    group_id: str
    scenario_id: str
    family_id: str
    branch_id: str
    memory_store_id: str
    split: Any = "train"
    raw_source_ids: Any = ()
    pair_id: Any = None
    shared_writable_memory: Any = False
    task_data_hash: Any = None
    task_config_hash: Any = None
    grading_policy_version: Any = None
    grader_digest: Any = None
    manifest_digest: Any = None
    tool_versions: Any = None
    policy_version: Any = None
    policy_checkpoint_id: Any = None
    model_id: Any = None
    renderer_version: Any = None
    turns: Any = ()
    token_stream: TokenSampleStream | None = None
    reward_components: Any = ()
    final_reward: Any = None
    reward_receipt_value: Any = None
    human_takeover: Any = False
    operator_intervened: Any = False
    harness_handoff: Any = False
    observation_scope: Any = "full"
    external_session: Any = False
    rl_eligible: Any = True
    trajectory_source: Any = "native_policy_sampling"
    pending_operations: Any = ()
    tool_operations: Any = ()
    # Lineage hints carried through (not admission-gating by themselves).
    evidence_ids: Any = ()
    raw_event_ids: Any = ()
    receipt_hashes: Any = ()


@dataclass(frozen=True)
class RolloutGroup:
    """Group of rollouts compared against one another for the same task snapshot."""

    group_id: str
    samples: Any
    family_id: str | None = None


@dataclass(frozen=True)
class ExpectedRunIdentity:
    """Frozen training run identity used to detect version drift and policy mixing."""

    policy_version: str
    policy_checkpoint_id: str
    model_id: str
    renderer_version: str
    task_data_hash: str
    task_config_hash: str
    grading_policy_version: str
    grader_digest: str
    manifest_digest: str
    tool_versions: Mapping[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_version": self.policy_version,
            "policy_checkpoint_id": self.policy_checkpoint_id,
            "model_id": self.model_id,
            "renderer_version": self.renderer_version,
            "task_data_hash": self.task_data_hash,
            "task_config_hash": self.task_config_hash,
            "grading_policy_version": self.grading_policy_version,
            "grader_digest": self.grader_digest,
            "manifest_digest": self.manifest_digest,
            "tool_versions": dict(self.tool_versions),
        }


@dataclass(frozen=True)
class SplitEntityRegistry:
    """Frozen train/dev/blind entity registry supporting any SplitAssignmentResult."""

    scenario_splits: Mapping[str, str] = field(default_factory=dict)
    group_splits: Mapping[str, str] = field(default_factory=dict)
    family_splits: Mapping[str, str] = field(default_factory=dict)
    raw_source_splits: Mapping[str, str] = field(default_factory=dict)
    pair_splits: Mapping[str, str] = field(default_factory=dict)
    conflicting_entities: tuple[str, ...] = ()
    # Optional entity -> frozen split-group membership bindings. Populated by
    # ``build_split_registry_from_assignment`` so cross-group splicing of
    # entities from different SplitGroupEntry records is rejected. Manually
    # constructed registries may leave these empty (backward compatible).
    scenario_to_group: Mapping[str, str] = field(default_factory=dict)
    group_families: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    group_raw_sources: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    group_pairs: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for attr in (
            "scenario_splits",
            "group_splits",
            "family_splits",
            "raw_source_splits",
            "pair_splits",
            "scenario_to_group",
        ):
            value = getattr(self, attr)
            object.__setattr__(self, attr, dict(value))
        for attr in ("group_families", "group_raw_sources", "group_pairs"):
            value = getattr(self, attr)
            object.__setattr__(
                self, attr, {key: tuple(members) for key, members in value.items()}
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_splits": dict(self.scenario_splits),
            "group_splits": dict(self.group_splits),
            "family_splits": dict(self.family_splits),
            "raw_source_splits": dict(self.raw_source_splits),
            "pair_splits": dict(self.pair_splits),
            "conflicting_entities": list(self.conflicting_entities),
            "scenario_to_group": dict(self.scenario_to_group),
            "group_families": {
                key: list(value) for key, value in self.group_families.items()
            },
            "group_raw_sources": {
                key: list(value) for key, value in self.group_raw_sources.items()
            },
            "group_pairs": {
                key: list(value) for key, value in self.group_pairs.items()
            },
        }


def _aggregate_split_map(
    pairs: Iterable[tuple[str, str]], conflicts: set[str], kind: str
) -> dict[str, str]:
    collected: dict[str, set[str]] = {}
    for entity, split in pairs:
        if not isinstance(entity, str) or not entity:
            continue
        if not isinstance(split, str) or split not in ("train", "dev", "blind"):
            continue
        collected.setdefault(entity, set()).add(split)
    result: dict[str, str] = {}
    for entity, splits in collected.items():
        if len(splits) == 1:
            result[entity] = next(iter(splits))
        else:
            # Conservative: any entity appearing in multiple splits is non-train.
            result[entity] = "blind"
            conflicts.add(f"{kind}:{entity}")
    return result


def build_split_registry_from_assignment(
    assignment: SplitAssignmentResult,
) -> SplitEntityRegistry:
    """Build a complete entity registry from any ``SplitAssignmentResult``."""
    manifest = assignment.manifest
    group_pairs: list[tuple[str, str]] = []
    scenario_pairs: list[tuple[str, str]] = []
    family_pairs: list[tuple[str, str]] = []
    raw_pairs: list[tuple[str, str]] = []
    pair_pairs: list[tuple[str, str]] = []
    conflicts: set[str] = set()
    scenario_to_group: dict[str, str] = {}
    conflicting_scenarios: set[str] = set()
    group_families: dict[str, set[str]] = {}
    group_raw_sources: dict[str, set[str]] = {}
    group_pair_bindings: dict[str, set[str]] = {}

    for group in manifest.groups:
        gid = group.group_id
        split = assignment.group_splits.get(gid)
        scenario_splits_in_group = {
            assignment.scenario_splits[sid]
            for sid in group.scenario_ids
            if sid in assignment.scenario_splits
        }
        if split is None and len(scenario_splits_in_group) == 1:
            split = next(iter(scenario_splits_in_group))
        if split is None:
            continue
        group_pairs.append((gid, split))
        for sid in group.scenario_ids:
            existing_group = scenario_to_group.get(sid)
            if existing_group is not None and existing_group != gid:
                conflicts.add(f"binding:scenario_to_group:{sid}")
                conflicting_scenarios.add(sid)
            elif sid not in conflicting_scenarios:
                scenario_to_group[sid] = gid
            group_scenario_split = assignment.scenario_splits.get(sid)
            if group_scenario_split is None:
                scenario_pairs.append((sid, split))
            elif group_scenario_split != split:
                scenario_pairs.append((sid, split))
                scenario_pairs.append((sid, group_scenario_split))
            else:
                scenario_pairs.append((sid, split))
        group_families.setdefault(gid, set()).update(group.family_ids)
        group_raw_sources.setdefault(gid, set()).update(group.raw_source_ids)
        group_pair_bindings.setdefault(gid, set()).update(group.pair_ids)
        for fam in group.family_ids:
            family_pairs.append((fam, split))
        for src in group.raw_source_ids:
            raw_pairs.append((src, split))
        for pid in group.pair_ids:
            pair_pairs.append((pid, split))
    for sid in conflicting_scenarios:
        scenario_to_group[sid] = "__conflicting_group__"

    # Include any scenario explicitly present in scenario_splits but not in manifest.
    for sid, split in assignment.scenario_splits.items():
        scenario_pairs.append((sid, split))

    return SplitEntityRegistry(
        scenario_splits=_aggregate_split_map(scenario_pairs, conflicts, "scenario"),
        group_splits=_aggregate_split_map(group_pairs, conflicts, "group"),
        family_splits=_aggregate_split_map(family_pairs, conflicts, "family"),
        raw_source_splits=_aggregate_split_map(raw_pairs, conflicts, "raw_source"),
        pair_splits=_aggregate_split_map(pair_pairs, conflicts, "pair"),
        conflicting_entities=tuple(sorted(conflicts)),
        scenario_to_group=scenario_to_group,
        group_families={gid: tuple(sorted(values)) for gid, values in group_families.items()},
        group_raw_sources={
            gid: tuple(sorted(values)) for gid, values in group_raw_sources.items()
        },
        group_pairs={
            gid: tuple(sorted(values)) for gid, values in group_pair_bindings.items()
        },
    )


def _merge_registries(a: SplitEntityRegistry, b: SplitEntityRegistry) -> SplitEntityRegistry:
    conflicts = set(a.conflicting_entities) | set(b.conflicting_entities)

    def merge_maps(name: str) -> dict[str, str]:
        ma: Mapping[str, str] = getattr(a, name)
        mb: Mapping[str, str] = getattr(b, name)
        out: dict[str, str] = {}
        for key in set(ma) | set(mb):
            if key in ma and key in mb and ma[key] != mb[key]:
                out[key] = "blind"
                conflicts.add(f"{name}:{key}")
            else:
                out[key] = ma[key] if key in ma else mb[key]
        return out

    def merge_binding_scalars(name: str) -> dict[str, str]:
        ma: Mapping[str, str] = getattr(a, name)
        mb: Mapping[str, str] = getattr(b, name)
        out: dict[str, str] = {}
        for key in set(ma) | set(mb):
            if key in ma and key in mb and ma[key] != mb[key]:
                out[key] = "__conflicting_group__"
                conflicts.add(f"binding:{name}:{key}")
            else:
                out[key] = ma[key] if key in ma else mb[key]
        return out

    def merge_binding_members(name: str) -> dict[str, tuple[str, ...]]:
        ma: Mapping[str, tuple[str, ...]] = getattr(a, name)
        mb: Mapping[str, tuple[str, ...]] = getattr(b, name)
        out: dict[str, tuple[str, ...]] = {}
        for key in set(ma) | set(mb):
            if key in ma and key in mb:
                va, vb = tuple(ma[key]), tuple(mb[key])
                if va != vb:
                    conflicts.add(f"binding:{name}:{key}")
                    out[key] = tuple(sorted(set(va) & set(vb)))
                else:
                    out[key] = va
            else:
                out[key] = tuple(ma[key] if key in ma else mb[key])
        return out

    return SplitEntityRegistry(
        scenario_splits=merge_maps("scenario_splits"),
        group_splits=merge_maps("group_splits"),
        family_splits=merge_maps("family_splits"),
        raw_source_splits=merge_maps("raw_source_splits"),
        pair_splits=merge_maps("pair_splits"),
        conflicting_entities=tuple(sorted(conflicts)),
        scenario_to_group=merge_binding_scalars("scenario_to_group"),
        group_families=merge_binding_members("group_families"),
        group_raw_sources=merge_binding_members("group_raw_sources"),
        group_pairs=merge_binding_members("group_pairs"),
    )


@dataclass
class AdmissionConfig:
    """Configuration for strict group-level training admission."""

    expected_identity: ExpectedRunIdentity
    split_assignment: SplitAssignmentResult | None = None
    split_registry: SplitEntityRegistry | None = None
    allowed_splits: tuple[str, ...] = ("train",)
    reward_min: float = 0.0
    reward_max: float = 1.0
    reward_tolerance: float = 1e-9
    reward_tolerance_abs: float = 1e-9  # alias for clarity
    required_sampled_role: str = "assistant_sampled"
    excluded_roles: tuple[str, ...] = ("system", "user", "tool", "template", "reviewer")
    allowed_precision_sources: tuple[str, ...] = ("raw_stream",)
    allowed_logprob_sources: tuple[str, ...] = ("behavior_policy",)
    allowed_trajectory_sources: tuple[str, ...] = ("native_policy_sampling",)
    required_observation_scope: str = "full"
    terminal_tool_statuses: tuple[str, ...] = ("completed", "applied", "ok")
    monitored_families: tuple[str, ...] = ()
    require_isolated_branches: bool = True
    expected_group_size: int | None = None

    @classmethod
    def from_training_config(
        cls,
        loaded_training_config: Any,
        expected_identity: ExpectedRunIdentity,
        *,
        split_assignment: SplitAssignmentResult | None = None,
        split_registry: SplitEntityRegistry | None = None,
        monitored_families: Sequence[str] = (),
    ) -> "AdmissionConfig":
        data = (
            loaded_training_config.data
            if hasattr(loaded_training_config, "data")
            else dict(loaded_training_config)
        )
        train = data["train"]
        return cls(
            expected_identity=expected_identity,
            split_assignment=split_assignment,
            split_registry=split_registry,
            allowed_splits=tuple(train["allowed_splits"]),
            reward_min=float(train["reward_min"]),
            reward_max=float(train["reward_max"]),
            reward_tolerance=float(train["reward_tolerance"]),
            reward_tolerance_abs=float(train["reward_tolerance"]),
            required_sampled_role=str(train["required_sampled_role"]),
            excluded_roles=tuple(train["mask_roles_excluded"]),
            allowed_precision_sources=(str(train["precision_source"]),),
            allowed_logprob_sources=("behavior_policy",),
            allowed_trajectory_sources=(str(train["trajectory_source"]),),
            required_observation_scope=str(train["observation_scope_required"]),
            monitored_families=tuple(monitored_families),
            require_isolated_branches=bool(train["isolated_branch_per_rollout"]),
            expected_group_size=int(train["group_size"]),
        )


@dataclass(frozen=True)
class GroupAdmissionDecision:
    """Whole-group admission decision with every failing sample + reason."""

    group_id: str
    admitted: bool
    sample_ids: tuple[str, ...]
    failing_sample_ids: tuple[str, ...]
    dropped_sample_ids: tuple[str, ...]
    reasons: tuple[RejectionReason, ...]
    reason_codes: tuple[str, ...]
    family_id: str
    decision_digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_id": self.group_id,
            "family_id": self.family_id,
            "admitted": self.admitted,
            "sample_ids": list(self.sample_ids),
            "failing_sample_ids": list(self.failing_sample_ids),
            "dropped_sample_ids": list(self.dropped_sample_ids),
            "reason_codes": list(self.reason_codes),
            "reasons": [reason.to_dict() for reason in self.reasons],
            "decision_digest": self.decision_digest,
        }


def _decision_body(decision: GroupAdmissionDecision) -> dict[str, Any]:
    body = decision.to_dict()
    body.pop("decision_digest", None)
    return body


def _finalize_decision(
    *,
    group_id: str,
    admitted: bool,
    sample_ids: tuple[str, ...],
    failing_sample_ids: tuple[str, ...],
    dropped_sample_ids: tuple[str, ...],
    reasons: tuple[RejectionReason, ...],
    reason_codes: tuple[str, ...],
    family_id: str,
) -> GroupAdmissionDecision:
    provisional = GroupAdmissionDecision(
        group_id=group_id,
        admitted=admitted,
        sample_ids=sample_ids,
        failing_sample_ids=failing_sample_ids,
        dropped_sample_ids=dropped_sample_ids,
        reasons=reasons,
        reason_codes=reason_codes,
        family_id=family_id,
        decision_digest="",
    )
    digest = canonical_hash(_decision_body(provisional))
    return GroupAdmissionDecision(
        group_id=provisional.group_id,
        admitted=provisional.admitted,
        sample_ids=provisional.sample_ids,
        failing_sample_ids=provisional.failing_sample_ids,
        dropped_sample_ids=provisional.dropped_sample_ids,
        reasons=provisional.reasons,
        reason_codes=provisional.reason_codes,
        family_id=provisional.family_id,
        decision_digest=digest,
    )


@dataclass(frozen=True)
class FamilyRejectionStats:
    family_id: str
    total_groups: int
    admitted_groups: int
    rejected_groups: int
    rejection_rate: dict[str, Any]
    reasons_count: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "family_id": self.family_id,
            "total_groups": self.total_groups,
            "admitted_groups": self.admitted_groups,
            "rejected_groups": self.rejected_groups,
            "rejection_rate": dict(self.rejection_rate),
            "reasons_count": dict(self.reasons_count),
        }


@dataclass(frozen=True)
class AdmissionReport:
    decisions: tuple[GroupAdmissionDecision, ...]
    total_groups: int
    admitted_groups: int
    rejected_groups: int
    family_rejection_rates: dict[str, dict[str, Any]]
    reason_counts: dict[str, int]
    reason_occurrences: dict[str, int] = field(default_factory=dict)
    report_digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "recheck.training.admission_report.v1",
            "total_groups": self.total_groups,
            "admitted_groups": self.admitted_groups,
            "rejected_groups": self.rejected_groups,
            "family_rejection_rates": self.family_rejection_rates,
            "reason_counts": self.reason_counts,
            "reason_occurrences": self.reason_occurrences,
            "decisions": [decision.to_dict() for decision in self.decisions],
            "report_digest": self.report_digest,
        }

    def quarantine_records(self) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for decision in self.decisions:
            if decision.admitted:
                continue
            record = decision.to_dict()
            record["schema_version"] = "recheck.training.quarantine_record.v1"
            record["record_type"] = "quarantined_group"
            records.append(record)
        return records

    def admitted_decisions(self) -> tuple[GroupAdmissionDecision, ...]:
        return tuple(decision for decision in self.decisions if decision.admitted)

    def family_rejection_rate(self, family_id: str) -> dict[str, Any]:
        stats = self.family_rejection_rates.get(family_id)
        if stats is None:
            return _metric_value(
                f"rejection_rate[{family_id}]",
                0,
                0,
                "rejected_groups / total_groups for family (zero-denominator => NA)",
            )
        return dict(stats["rejection_rate"])


def _metric_value(name: str, numerator: int | float, denominator: int | float, formula: str) -> dict[str, Any]:
    if denominator == 0:
        return {
            "name": name,
            "value": None,
            "display": "NA",
            "numerator": numerator,
            "denominator": denominator,
            "is_na": True,
            "formula": formula,
        }
    value = float(numerator) / float(denominator)
    return {
        "name": name,
        "value": value,
        "display": f"{value:.6f}".rstrip("0").rstrip("."),
        "numerator": numerator,
        "denominator": denominator,
        "is_na": False,
        "formula": formula,
    }


# ---------------------------------------------------------------------------
# Low-level validation helpers
# ---------------------------------------------------------------------------


class GroupAdmissionGate:
    """Evaluate rollout groups with whole-group quarantine on any violation."""

    def __init__(self, config: AdmissionConfig) -> None:
        if not isinstance(config, AdmissionConfig):
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                "GroupAdmissionGate requires an AdmissionConfig",
            )
        self.config = config
        self.registry = self._resolve_registry(config)

    @staticmethod
    def _resolve_registry(config: AdmissionConfig) -> SplitEntityRegistry | None:
        registries: list[SplitEntityRegistry] = []
        if config.split_assignment is not None:
            if not isinstance(config.split_assignment, SplitAssignmentResult):
                # Duck-typed support for compatible assignment results.
                if not hasattr(config.split_assignment, "manifest"):
                    raise ProtocolError(
                        ProtocolErrorCode.INVALID_VALUE,
                        "split_assignment must be a SplitAssignmentResult",
                    )
            registries.append(build_split_registry_from_assignment(config.split_assignment))
        if config.split_registry is not None:
            if not isinstance(config.split_registry, SplitEntityRegistry):
                raise ProtocolError(
                    ProtocolErrorCode.INVALID_VALUE,
                    "split_registry must be a SplitEntityRegistry",
                )
            registries.append(config.split_registry)
        if not registries:
            return None
        merged = registries[0]
        for other in registries[1:]:
            merged = _merge_registries(merged, other)
        return merged

    # -- reason factory -----------------------------------------------------

    @staticmethod
    def _reason(
        code: RejectionCode,
        sample_id: str | None,
        message: str,
        *,
        subcode: str = "",
        field: str | None = None,
        index: int | None = None,
    ) -> RejectionReason:
        return RejectionReason(
            code=code.value,
            sample_id=sample_id,
            message=message,
            subcode=subcode,
            field=field,
            index=index,
        )

    # -- reward -------------------------------------------------------------

    @staticmethod
    def _numeric_finite(value: Any) -> tuple[float | None, str | None]:
        """Return (float_value, error_kind); booleans/None/non-numeric rejected."""
        if value is None:
            return None, "missing"
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None, "non_numeric"
        number = float(value)
        if not math.isfinite(number):
            return None, "non_finite"
        return number, None

    @staticmethod
    def _component_attr(component: Any, name: str, default: Any = None) -> Any:
        if isinstance(component, Mapping):
            return component.get(name, default)
        return getattr(component, name, default)

    def _check_reward(self, sample: RolloutSample, sid: str) -> list[RejectionReason]:
        reasons: list[RejectionReason] = []
        cfg = self.config
        components = sample.reward_components
        if not isinstance(components, (list, tuple)):
            reasons.append(
                self._reason(
                    RejectionCode.REWARD_SCORE_OVERFLOW,
                    sid,
                    "reward_components must be a list/tuple of RewardComponent",
                    subcode="invalid_reward_components",
                    field="reward_components",
                )
            )
            components_list: list[Any] = []
        else:
            components_list = list(components)
        if not components_list:
            reasons.append(
                self._reason(
                    RejectionCode.REWARD_SCORE_OVERFLOW,
                    sid,
                    "missing reward components; reward cannot be recomputed",
                    subcode="missing_reward_components",
                    field="reward_components",
                )
            )

        running = 0.0
        all_components_valid = False
        if components_list:
            all_components_valid = True
        for idx, component in enumerate(components_list):
            comp_name = self._component_attr(component, "name", f"component_{idx}")
            raw_value = self._component_attr(component, "value", None)
            raw_weight = self._component_attr(component, "weight", None)

            value_num, value_err = self._numeric_finite(raw_value)
            if value_err is not None:
                all_components_valid = False
                reasons.append(
                    self._reason(
                        RejectionCode.NAN_OR_NON_FINITE_REWARD,
                        sid,
                        f"reward component {comp_name!r} value is {value_err}: {raw_value!r}",
                        subcode=f"component_value_{value_err}",
                        field=f"reward_components[{idx}].value",
                        index=idx,
                    )
                )
            weight_num, weight_err = self._numeric_finite(raw_weight)
            if weight_err is not None:
                all_components_valid = False
                reasons.append(
                    self._reason(
                        RejectionCode.NAN_OR_NON_FINITE_REWARD,
                        sid,
                        f"reward component {comp_name!r} weight is {weight_err}: {raw_weight!r}",
                        subcode=f"component_weight_{weight_err}",
                        field=f"reward_components[{idx}].weight",
                        index=idx,
                    )
                )
            if value_num is None or weight_num is None:
                continue

            if value_num < cfg.reward_min or value_num > cfg.reward_max:
                all_components_valid = False
                reasons.append(
                    self._reason(
                        RejectionCode.REWARD_SCORE_OVERFLOW,
                        sid,
                        f"reward component {comp_name!r} value {value_num!r} outside "
                        f"[{cfg.reward_min}, {cfg.reward_max}]",
                        subcode="component_value_out_of_range",
                        field=f"reward_components[{idx}].value",
                        index=idx,
                    )
                )
            if weight_num < 0.0 or weight_num > 1.0:
                all_components_valid = False
                reasons.append(
                    self._reason(
                        RejectionCode.REWARD_SCORE_OVERFLOW,
                        sid,
                        f"reward component {comp_name!r} weight {weight_num!r} outside "
                        "[0.0, 1.0]",
                        subcode="component_weight_out_of_range",
                        field=f"reward_components[{idx}].weight",
                        index=idx,
                    )
                )

            product = value_num * weight_num
            if not math.isfinite(product):
                all_components_valid = False
                reasons.append(
                    self._reason(
                        RejectionCode.NAN_OR_NON_FINITE_REWARD,
                        sid,
                        f"weighted product for component {comp_name!r} is non-finite: {product!r}",
                        subcode="weighted_product_non_finite",
                        field=f"reward_components[{idx}]",
                        index=idx,
                    )
                )
                if math.isfinite(value_num) and math.isfinite(weight_num):
                    reasons.append(
                        self._reason(
                            RejectionCode.REWARD_SCORE_OVERFLOW,
                            sid,
                            f"weighted product for component {comp_name!r} overflowed: {product!r}",
                            subcode="weighted_product_overflow",
                            field=f"reward_components[{idx}]",
                            index=idx,
                        )
                    )
                continue
            if product < cfg.reward_min or product > cfg.reward_max:
                reasons.append(
                    self._reason(
                        RejectionCode.REWARD_SCORE_OVERFLOW,
                        sid,
                        f"weighted product {product!r} for component {comp_name!r} outside "
                        f"[{cfg.reward_min}, {cfg.reward_max}]",
                        subcode="weighted_product_out_of_range",
                        field=f"reward_components[{idx}]",
                        index=idx,
                    )
                )
            running = running + product
            if not math.isfinite(running):
                all_components_valid = False
                reasons.append(
                    self._reason(
                        RejectionCode.NAN_OR_NON_FINITE_REWARD,
                        sid,
                        f"running reward sum became non-finite: {running!r}",
                        subcode="running_sum_non_finite",
                        field="reward_components",
                        index=idx,
                    )
                )
                if math.isfinite(product):
                    reasons.append(
                        self._reason(
                            RejectionCode.REWARD_SCORE_OVERFLOW,
                            sid,
                            f"aggregate reward overflowed at component {idx}: {running!r}",
                            subcode="aggregate_overflow",
                            field="reward_components",
                            index=idx,
                        )
                    )
                all_components_valid = False
                break
            if running < cfg.reward_min or running > cfg.reward_max:
                all_components_valid = False
                reasons.append(
                    self._reason(
                        RejectionCode.REWARD_SCORE_OVERFLOW,
                        sid,
                        f"aggregate reward {running!r} outside [{cfg.reward_min}, {cfg.reward_max}]",
                        subcode="aggregate_out_of_range",
                        field="reward_components",
                        index=idx,
                    )
                )

        recomputed = running if all_components_valid else None
        raw_final = sample.final_reward
        if raw_final is None:
            reasons.append(
                self._reason(
                    RejectionCode.REWARD_SCORE_OVERFLOW,
                    sid,
                    "final_reward is missing",
                    subcode="missing_reward",
                    field="final_reward",
                )
            )
        else:
            final_num, final_err = self._numeric_finite(raw_final)
            if final_err is not None:
                reasons.append(
                    self._reason(
                        RejectionCode.NAN_OR_NON_FINITE_REWARD,
                        sid,
                        f"final_reward is {final_err}: {raw_final!r}",
                        subcode=f"final_reward_{final_err}",
                        field="final_reward",
                    )
                )
            else:
                assert final_num is not None
                if final_num < cfg.reward_min or final_num > cfg.reward_max:
                    reasons.append(
                        self._reason(
                            RejectionCode.REWARD_SCORE_OVERFLOW,
                            sid,
                            f"final_reward {final_num!r} outside [{cfg.reward_min}, {cfg.reward_max}]",
                            subcode="final_reward_out_of_range",
                            field="final_reward",
                        )
                    )
                if recomputed is not None:
                    tolerance = max(cfg.reward_tolerance, cfg.reward_tolerance_abs)
                    if abs(final_num - recomputed) > tolerance:
                        reasons.append(
                            self._reason(
                                RejectionCode.REWARD_SCORE_OVERFLOW,
                                sid,
                                f"declared final_reward {final_num!r} != recomputed {recomputed!r} "
                                f"(tolerance {tolerance})",
                                subcode="recomputed_reward_mismatch",
                                field="final_reward",
                            )
                        )

        # Optional exact reward printed on the grading receipt.
        raw_receipt = sample.reward_receipt_value
        if raw_receipt is not None:
            receipt_num, receipt_err = self._numeric_finite(raw_receipt)
            if receipt_err is not None:
                reasons.append(
                    self._reason(
                        RejectionCode.NAN_OR_NON_FINITE_REWARD,
                        sid,
                        f"reward receipt value is {receipt_err}: {raw_receipt!r}",
                        subcode=f"receipt_reward_{receipt_err}",
                        field="reward_receipt_value",
                    )
                )
            else:
                assert receipt_num is not None
                if receipt_num < cfg.reward_min or receipt_num > cfg.reward_max:
                    reasons.append(
                        self._reason(
                            RejectionCode.REWARD_SCORE_OVERFLOW,
                            sid,
                            f"reward receipt value {receipt_num!r} outside range",
                            subcode="receipt_reward_out_of_range",
                            field="reward_receipt_value",
                        )
                    )
                tolerance = max(cfg.reward_tolerance, cfg.reward_tolerance_abs)
                if recomputed is not None and abs(receipt_num - recomputed) > tolerance:
                    reasons.append(
                        self._reason(
                            RejectionCode.REWARD_SCORE_OVERFLOW,
                            sid,
                            f"receipt reward {receipt_num!r} != recomputed {recomputed!r}",
                            subcode="receipt_reward_mismatch",
                            field="reward_receipt_value",
                        )
                    )
        return reasons

    # -- token stream / mask / logprobs ------------------------------------

    def _check_token_stream(self, sample: RolloutSample, sid: str) -> list[RejectionReason]:
        reasons: list[RejectionReason] = []
        cfg = self.config
        stream = sample.token_stream
        if stream is None:
            reasons.append(
                self._reason(
                    RejectionCode.MASK_MISALIGNMENT,
                    sid,
                    "token stream is missing",
                    subcode="missing_token_stream",
                    field="token_stream",
                )
            )
            reasons.append(
                self._reason(
                    RejectionCode.MISSING_OR_ZERO_PADDED_LOGPROB,
                    sid,
                    "token stream / behavior logprobs are missing",
                    subcode="missing_token_stream",
                    field="token_stream",
                )
            )
            return reasons

        if not isinstance(stream, TokenSampleStream):
            # Allow duck-typed objects/mappings with the same fields.
            def _get(name: str, default: Any = None) -> Any:
                if isinstance(stream, Mapping):
                    return stream.get(name, default)
                return getattr(stream, name, default)

            fields = {
                name: _get(name)
                for name in (
                    "token_ids",
                    "loss_mask",
                    "behavior_logprobs",
                    "token_roles",
                    "logprob_present",
                    "logprob_source",
                    "precision_source",
                    "sampled_positions",
                )
            }
        else:
            fields = {
                "token_ids": stream.token_ids,
                "loss_mask": stream.loss_mask,
                "behavior_logprobs": stream.behavior_logprobs,
                "token_roles": stream.token_roles,
                "logprob_present": stream.logprob_present,
                "logprob_source": stream.logprob_source,
                "precision_source": stream.precision_source,
                "sampled_positions": stream.sampled_positions,
            }

        precision_source = fields["precision_source"]
        if precision_source not in cfg.allowed_precision_sources:
            reasons.append(
                self._reason(
                    RejectionCode.MISSING_OR_ZERO_PADDED_LOGPROB,
                    sid,
                    f"precision_source must be one of {list(cfg.allowed_precision_sources)}, "
                    f"got {precision_source!r}; rounded audit JSON must never be used for training",
                    subcode="non_raw_precision_source",
                    field="precision_source",
                )
            )
        logprob_source = fields["logprob_source"]
        if logprob_source not in cfg.allowed_logprob_sources:
            reasons.append(
                self._reason(
                    RejectionCode.MISSING_OR_ZERO_PADDED_LOGPROB,
                    sid,
                    f"logprob_source must be one of {list(cfg.allowed_logprob_sources)}, "
                    f"got {logprob_source!r}",
                    subcode="logprob_source_not_behavior_policy",
                    field="logprob_source",
                )
            )

        seq_names = (
            "token_ids",
            "loss_mask",
            "behavior_logprobs",
            "token_roles",
            "logprob_present",
        )
        seqs: dict[str, list[Any]] = {}
        sequence_ok = True
        for name in seq_names:
            value = fields[name]
            if not isinstance(value, (list, tuple)):
                reasons.append(
                    self._reason(
                        RejectionCode.MASK_MISALIGNMENT,
                        sid,
                        f"{name} must be a list/tuple, got {type(value).__name__}",
                        subcode="stream_field_not_sequence",
                        field=name,
                    )
                )
                sequence_ok = False
            else:
                seqs[name] = list(value)
        if not sequence_ok:
            return reasons

        lengths = {name: len(seqs[name]) for name in seq_names}
        if len(set(lengths.values())) != 1:
            reasons.append(
                self._reason(
                    RejectionCode.MASK_MISALIGNMENT,
                    sid,
                    f"stream lengths misaligned: {lengths}",
                    subcode="length_mismatch",
                    field="token_stream",
                )
            )
            return reasons
        n = len(seqs["token_ids"])
        if n == 0:
            reasons.append(
                self._reason(
                    RejectionCode.MASK_MISALIGNMENT,
                    sid,
                    "token stream is empty (zero-length token_ids/mask/logprobs)",
                    subcode="empty_stream",
                    field="token_ids",
                )
            )
            return reasons

        token_ids = seqs["token_ids"]
        loss_mask = seqs["loss_mask"]
        behavior_logprobs = seqs["behavior_logprobs"]
        token_roles = seqs["token_roles"]
        logprob_present = seqs["logprob_present"]

        for idx, tid in enumerate(token_ids):
            if isinstance(tid, bool) or not isinstance(tid, int) or tid < 0:
                reasons.append(
                    self._reason(
                        RejectionCode.MASK_MISALIGNMENT,
                        sid,
                        f"token_ids[{idx}] must be a non-negative integer, got {tid!r}",
                        subcode="invalid_token_id",
                        field="token_ids",
                        index=idx,
                    )
                )
                break

        for idx, role in enumerate(token_roles):
            if not isinstance(role, str) or not role:
                reasons.append(
                    self._reason(
                        RejectionCode.MASK_MISALIGNMENT,
                        sid,
                        f"token_roles[{idx}] must be a non-empty string, got {role!r}",
                        subcode="invalid_token_role",
                        field="token_roles",
                        index=idx,
                    )
                )

        mask_valid = True
        sampled_indices: list[int] = []
        for idx, mask in enumerate(loss_mask):
            if isinstance(mask, bool) or not isinstance(mask, int) or mask not in (0, 1):
                reasons.append(
                    self._reason(
                        RejectionCode.MASK_MISALIGNMENT,
                        sid,
                        f"loss_mask[{idx}] must be integer 0 or 1 (booleans forbidden), got {mask!r}",
                        subcode="invalid_loss_mask",
                        field="loss_mask",
                        index=idx,
                    )
                )
                mask_valid = False
            elif mask == 1:
                sampled_indices.append(idx)

        if mask_valid:
            if not sampled_indices:
                reasons.append(
                    self._reason(
                        RejectionCode.MASK_MISALIGNMENT,
                        sid,
                        "loss_mask is all zero; at least one sampled assistant token is required",
                        subcode="all_zero_mask",
                        field="loss_mask",
                    )
                )
            for idx in sampled_indices:
                role = token_roles[idx]
                if role != cfg.required_sampled_role:
                    subcode = (
                        f"mask_leak_{role}"
                        if role in cfg.excluded_roles
                        else "mask_not_assistant_sampled"
                    )
                    reasons.append(
                        self._reason(
                            RejectionCode.MASK_MISALIGNMENT,
                            sid,
                            f"loss_mask[{idx}]==1 but token_roles[{idx}]={role!r}; only "
                            f"{cfg.required_sampled_role!r} tokens may receive loss",
                            subcode=subcode,
                            field="loss_mask",
                            index=idx,
                        )
                    )
            for idx, role in enumerate(token_roles):
                if role == cfg.required_sampled_role and loss_mask[idx] != 1:
                    reasons.append(
                        self._reason(
                            RejectionCode.MASK_MISALIGNMENT,
                            sid,
                            f"token_roles[{idx}]=={cfg.required_sampled_role!r} but "
                            f"loss_mask[{idx}]={loss_mask[idx]!r} (offset/mask misalignment)",
                            subcode="assistant_sampled_not_masked",
                            field="loss_mask",
                            index=idx,
                        )
                    )
            sampled_positions = fields["sampled_positions"]
            if sampled_positions is not None:
                if not isinstance(sampled_positions, (list, tuple)) or any(
                    isinstance(pos, bool) or not isinstance(pos, int)
                    for pos in sampled_positions
                ):
                    reasons.append(
                        self._reason(
                            RejectionCode.MASK_MISALIGNMENT,
                            sid,
                            "sampled_positions metadata must be a list of integers",
                            subcode="sampled_positions_invalid",
                            field="sampled_positions",
                        )
                    )
                elif list(sampled_positions) != sampled_indices:
                    reasons.append(
                        self._reason(
                            RejectionCode.MASK_MISALIGNMENT,
                            sid,
                            f"sampled_positions metadata {list(sampled_positions)!r} disagrees "
                            f"with loss_mask sampled positions {sampled_indices!r}",
                            subcode="sampled_positions_mismatch",
                            field="sampled_positions",
                        )
                    )

        for idx, present in enumerate(logprob_present):
            if not isinstance(present, bool):
                reasons.append(
                    self._reason(
                        RejectionCode.MISSING_OR_ZERO_PADDED_LOGPROB,
                        sid,
                        f"logprob_present[{idx}] must be a bool, got {present!r}",
                        subcode="logprob_present_not_bool",
                        field="logprob_present",
                        index=idx,
                    )
                )

        # Validate every sampled (loss_mask == 1) position's behavior logprob.
        candidate_indices: list[int] = []
        if mask_valid:
            candidate_indices = sampled_indices
        else:
            candidate_indices = [
                idx
                for idx, mask in enumerate(loss_mask)
                if isinstance(mask, int) and not isinstance(mask, bool) and mask == 1
            ]
        for idx in candidate_indices:
            present = logprob_present[idx]
            raw_value = behavior_logprobs[idx]
            if not isinstance(present, bool):
                # Already reported as logprob_present_not_bool; also counts as missing.
                reasons.append(
                    self._reason(
                        RejectionCode.MISSING_OR_ZERO_PADDED_LOGPROB,
                        sid,
                        f"sampled position {idx} has non-bool logprob_present={present!r}",
                        subcode="logprob_missing",
                        field="logprob_present",
                        index=idx,
                    )
                )
                continue
            if present is False:
                is_zero_fill = (
                    isinstance(raw_value, (int, float))
                    and not isinstance(raw_value, bool)
                    and math.isfinite(float(raw_value))
                    and float(raw_value) == 0.0
                )
                reasons.append(
                    self._reason(
                        RejectionCode.MISSING_OR_ZERO_PADDED_LOGPROB,
                        sid,
                        (
                            f"sampled position {idx} has logprob_present=False with value 0.0 "
                            "(zero-padded replacement is forbidden)"
                            if is_zero_fill
                            else f"sampled position {idx} has logprob_present=False (missing logprob)"
                        ),
                        subcode="zero_padded_logprob" if is_zero_fill else "logprob_missing",
                        field="logprob_present",
                        index=idx,
                    )
                )
                continue
            # present is True
            if raw_value is None or isinstance(raw_value, bool) or not isinstance(
                raw_value, (int, float)
            ):
                reasons.append(
                    self._reason(
                        RejectionCode.MISSING_OR_ZERO_PADDED_LOGPROB,
                        sid,
                        f"sampled position {idx} behavior_logprob invalid: {raw_value!r}",
                        subcode="logprob_value_invalid",
                        field="behavior_logprobs",
                        index=idx,
                    )
                )
                continue
            value = float(raw_value)
            if not math.isfinite(value):
                reasons.append(
                    self._reason(
                        RejectionCode.MISSING_OR_ZERO_PADDED_LOGPROB,
                        sid,
                        f"sampled position {idx} behavior_logprob non-finite: {raw_value!r}",
                        subcode="logprob_non_finite",
                        field="behavior_logprobs",
                        index=idx,
                    )
                )
            elif value > 0.0:
                reasons.append(
                    self._reason(
                        RejectionCode.MISSING_OR_ZERO_PADDED_LOGPROB,
                        sid,
                        f"sampled position {idx} behavior_logprob positive (> 0.0): {raw_value!r}",
                        subcode="positive_logprob",
                        field="behavior_logprobs",
                        index=idx,
                    )
                )
            # value <= 0.0, including genuine deterministic 0.0 with present=True
            # and source=behavior_policy, is admitted.
        return reasons

    # -- policy version -----------------------------------------------------

    _POLICY_FIELDS = (
        "policy_version",
        "policy_checkpoint_id",
        "model_id",
        "renderer_version",
    )

    def _check_policy(self, sample: RolloutSample, sid: str) -> list[RejectionReason]:
        reasons: list[RejectionReason] = []
        identity = self.config.expected_identity
        sample_values: dict[str, Any] = {}
        for field_name in self._POLICY_FIELDS:
            value = getattr(sample, field_name, None)
            expected = getattr(identity, field_name, None)
            sample_values[field_name] = value
            if not isinstance(value, str) or not value:
                reasons.append(
                    self._reason(
                        RejectionCode.MIXED_POLICY_VERSION,
                        sid,
                        f"sample {field_name} is missing/invalid: {value!r}",
                        subcode=f"missing_{field_name}",
                        field=field_name,
                    )
                )
            elif not isinstance(expected, str) or not expected:
                reasons.append(
                    self._reason(
                        RejectionCode.MIXED_POLICY_VERSION,
                        sid,
                        f"expected run identity {field_name} is not configured",
                        subcode=f"expected_missing_{field_name}",
                        field=field_name,
                    )
                )
            elif value != expected:
                reasons.append(
                    self._reason(
                        RejectionCode.MIXED_POLICY_VERSION,
                        sid,
                        f"sample {field_name}={value!r} != expected active policy "
                        f"{expected!r}",
                        subcode=f"expected_{field_name}_mismatch",
                        field=field_name,
                    )
                )

        turns = sample.turns
        if turns is None:
            turns_list: list[Any] = []
        elif isinstance(turns, (list, tuple)):
            turns_list = list(turns)
        else:
            reasons.append(
                self._reason(
                    RejectionCode.MIXED_POLICY_VERSION,
                    sid,
                    "turns metadata must be a list/tuple of GenerationTurn",
                    subcode="invalid_turns_metadata",
                    field="turns",
                )
            )
            turns_list = []
        for turn_idx, turn in enumerate(turns_list):
            for field_name in self._POLICY_FIELDS:
                if isinstance(turn, Mapping):
                    turn_value = turn.get(field_name)
                else:
                    turn_value = getattr(turn, field_name, None)
                sample_value = sample_values[field_name]
                if turn_value != sample_value:
                    reasons.append(
                        self._reason(
                            RejectionCode.MIXED_POLICY_VERSION,
                            sid,
                            f"generation turn {turn_idx} {field_name}={turn_value!r} differs "
                            f"from sample {field_name}={sample_value!r}",
                            subcode=f"turn_{field_name}_mismatch",
                            field=f"turns[{turn_idx}].{field_name}",
                            index=turn_idx,
                        )
                    )
                expected = getattr(identity, field_name, None)
                if turn_value != expected:
                    reasons.append(
                        self._reason(
                            RejectionCode.MIXED_POLICY_VERSION,
                            sid,
                            f"generation turn {turn_idx} {field_name}={turn_value!r} != "
                            f"expected active policy {expected!r}",
                            subcode=f"turn_expected_{field_name}_mismatch",
                            field=f"turns[{turn_idx}].{field_name}",
                            index=turn_idx,
                        )
                    )
        return reasons

    # -- human / intervention ----------------------------------------------

    def _check_human(self, sample: RolloutSample, sid: str) -> list[RejectionReason]:
        reasons: list[RejectionReason] = []
        flags = (
            ("human_takeover", sample.human_takeover),
            ("operator_intervened", sample.operator_intervened),
            ("harness_handoff", sample.harness_handoff),
            ("external_session", sample.external_session),
        )
        for name, value in flags:
            if value is not False:
                reasons.append(
                    self._reason(
                        RejectionCode.HUMAN_TAKEOVER_OR_INTERVENTION,
                        sid,
                        f"{name} must be False for online RL, got {value!r}",
                        subcode=name,
                        field=name,
                    )
                )
        scope = sample.observation_scope
        if scope != self.config.required_observation_scope:
            reasons.append(
                self._reason(
                    RejectionCode.HUMAN_TAKEOVER_OR_INTERVENTION,
                    sid,
                    f"observation_scope must be "
                    f"{self.config.required_observation_scope!r}, got {scope!r}",
                    subcode="partial_or_invalid_observation_scope",
                    field="observation_scope",
                )
            )
        if sample.rl_eligible is not True:
            reasons.append(
                self._reason(
                    RejectionCode.HUMAN_TAKEOVER_OR_INTERVENTION,
                    sid,
                    f"rl_eligible must be True, got {sample.rl_eligible!r}",
                    subcode="rl_ineligible",
                    field="rl_eligible",
                )
            )
        if sample.trajectory_source not in self.config.allowed_trajectory_sources:
            reasons.append(
                self._reason(
                    RejectionCode.HUMAN_TAKEOVER_OR_INTERVENTION,
                    sid,
                    f"trajectory_source must be one of "
                    f"{list(self.config.allowed_trajectory_sources)}, got "
                    f"{sample.trajectory_source!r}",
                    subcode="non_native_trajectory_source",
                    field="trajectory_source",
                )
            )
        return reasons

    # -- tool operations ----------------------------------------------------

    @staticmethod
    def _normalize_digest(value: Any) -> str | None:
        if not isinstance(value, str) or not value:
            return None
        if _SHA256_PREFIX_RE.match(value):
            return value
        if _HEX64_RE.match(value):
            return f"sha256:{value}"
        return None

    def _check_tools(self, sample: RolloutSample, sid: str) -> list[RejectionReason]:
        reasons: list[RejectionReason] = []
        pending = sample.pending_operations
        if pending is None:
            pending_list: list[Any] = []
        elif isinstance(pending, (list, tuple, set, frozenset)):
            pending_list = list(pending)
        else:
            reasons.append(
                self._reason(
                    RejectionCode.PENDING_OR_UNRESOLVED_TOOL_OP,
                    sid,
                    f"pending_operations must be a sequence, got {type(pending).__name__}",
                    subcode="invalid_pending_operations",
                    field="pending_operations",
                )
            )
            pending_list = []
        if pending_list:
            reasons.append(
                self._reason(
                    RejectionCode.PENDING_OR_UNRESOLVED_TOOL_OP,
                    sid,
                    f"sample has pending unresolved operations: {pending_list!r}",
                    subcode="pending_operations_nonempty",
                    field="pending_operations",
                )
            )

        operations = sample.tool_operations
        if operations is None:
            ops_list: list[Any] = []
        elif isinstance(operations, (list, tuple)):
            ops_list = list(operations)
        else:
            reasons.append(
                self._reason(
                    RejectionCode.PENDING_OR_UNRESOLVED_TOOL_OP,
                    sid,
                    f"tool_operations must be a list/tuple, got {type(operations).__name__}",
                    subcode="invalid_tool_operations",
                    field="tool_operations",
                )
            )
            ops_list = []
        seen_operation_ids: set[str] = set()
        for idx, op in enumerate(ops_list):
            if isinstance(op, Mapping):
                op_id = op.get("operation_id")
                status = op.get("status")
                receipt_id = op.get("receipt_id")
                receipt_digest = op.get("receipt_digest")
                expected_digest = op.get("expected_receipt_digest")
                receipt_payload = op.get("receipt_payload")
                immutable = op.get("receipt_immutable", True)
                payload_provided = "receipt_payload" in op
            else:
                op_id = getattr(op, "operation_id", None)
                status = getattr(op, "status", None)
                receipt_id = getattr(op, "receipt_id", None)
                receipt_digest = getattr(op, "receipt_digest", None)
                expected_digest = getattr(op, "expected_receipt_digest", None)
                receipt_payload = getattr(op, "receipt_payload", None)
                immutable = getattr(op, "receipt_immutable", True)
                payload_provided = receipt_payload is not None

            if not isinstance(op_id, str) or not op_id.strip():
                reasons.append(
                    self._reason(
                        RejectionCode.PENDING_OR_UNRESOLVED_TOOL_OP,
                        sid,
                        f"tool_operations[{idx}] missing non-empty operation_id",
                        subcode="tool_missing_operation_id",
                        field=f"tool_operations[{idx}].operation_id",
                        index=idx,
                    )
                )
            elif op_id in seen_operation_ids:
                reasons.append(
                    self._reason(
                        RejectionCode.PENDING_OR_UNRESOLVED_TOOL_OP,
                        sid,
                        f"duplicate tool operation_id {op_id!r}",
                        subcode="duplicate_operation_id",
                        field=f"tool_operations[{idx}].operation_id",
                        index=idx,
                    )
                )
            else:
                seen_operation_ids.add(op_id)

            if status not in self.config.terminal_tool_statuses:
                reasons.append(
                    self._reason(
                        RejectionCode.PENDING_OR_UNRESOLVED_TOOL_OP,
                        sid,
                        f"tool operation {op_id!r} has unresolved/invalid status {status!r}",
                        subcode=f"tool_status_{status if isinstance(status, str) else 'invalid'}",
                        field=f"tool_operations[{idx}].status",
                        index=idx,
                    )
                )
            if not isinstance(receipt_id, str) or not receipt_id.strip():
                reasons.append(
                    self._reason(
                        RejectionCode.PENDING_OR_UNRESOLVED_TOOL_OP,
                        sid,
                        f"tool operation {op_id!r} missing immutable receipt_id",
                        subcode="tool_missing_receipt_id",
                        field=f"tool_operations[{idx}].receipt_id",
                        index=idx,
                    )
                )
            normalized_receipt = self._normalize_digest(receipt_digest)
            if normalized_receipt is None:
                reasons.append(
                    self._reason(
                        RejectionCode.PENDING_OR_UNRESOLVED_TOOL_OP,
                        sid,
                        f"tool operation {op_id!r} has missing/invalid receipt_digest "
                        f"{receipt_digest!r}",
                        subcode="tool_invalid_receipt_digest",
                        field=f"tool_operations[{idx}].receipt_digest",
                        index=idx,
                    )
                )
            if immutable is not True:
                reasons.append(
                    self._reason(
                        RejectionCode.PENDING_OR_UNRESOLVED_TOOL_OP,
                        sid,
                        f"tool operation {op_id!r} receipt_immutable must be True, got {immutable!r}",
                        subcode="tool_receipt_not_immutable",
                        field=f"tool_operations[{idx}].receipt_immutable",
                        index=idx,
                    )
                )
            if expected_digest is not None:
                normalized_expected = self._normalize_digest(expected_digest)
                if normalized_expected is None:
                    reasons.append(
                        self._reason(
                            RejectionCode.PENDING_OR_UNRESOLVED_TOOL_OP,
                            sid,
                            f"tool operation {op_id!r} expected_receipt_digest invalid",
                            subcode="tool_invalid_expected_digest",
                            field=f"tool_operations[{idx}].expected_receipt_digest",
                            index=idx,
                        )
                    )
                elif normalized_receipt is not None and normalized_receipt != normalized_expected:
                    reasons.append(
                        self._reason(
                            RejectionCode.PENDING_OR_UNRESOLVED_TOOL_OP,
                            sid,
                            f"tool operation {op_id!r} receipt digest mismatch: "
                            f"{normalized_receipt} != {normalized_expected}",
                            subcode="tool_receipt_digest_mismatch",
                            field=f"tool_operations[{idx}].receipt_digest",
                            index=idx,
                        )
                    )
            if payload_provided and receipt_payload is not None:
                try:
                    computed = canonical_hash(receipt_payload)
                except Exception as exc:  # noqa: BLE001
                    reasons.append(
                        self._reason(
                            RejectionCode.PENDING_OR_UNRESOLVED_TOOL_OP,
                            sid,
                            f"tool operation {op_id!r} receipt payload cannot be hashed: {exc}",
                            subcode="tool_receipt_payload_invalid",
                            field=f"tool_operations[{idx}].receipt_payload",
                            index=idx,
                        )
                    )
                else:
                    if normalized_receipt is not None and normalized_receipt != computed:
                        reasons.append(
                            self._reason(
                                RejectionCode.PENDING_OR_UNRESOLVED_TOOL_OP,
                                sid,
                                f"tool operation {op_id!r} receipt_digest does not match "
                                f"canonical receipt payload hash {computed}",
                                subcode="tool_receipt_digest_mismatch",
                                field=f"tool_operations[{idx}].receipt_digest",
                                index=idx,
                            )
                        )
        return reasons

    # -- version drift ------------------------------------------------------

    def _check_version_drift(self, sample: RolloutSample, sid: str) -> list[RejectionReason]:
        reasons: list[RejectionReason] = []
        identity = self.config.expected_identity
        for field_name in (
            "task_data_hash",
            "task_config_hash",
            "grading_policy_version",
            "grader_digest",
            "manifest_digest",
        ):
            expected = getattr(identity, field_name, None)
            actual = getattr(sample, field_name, None)
            if not isinstance(expected, str) or not expected:
                reasons.append(
                    self._reason(
                        RejectionCode.VERSION_DRIFT,
                        sid,
                        f"expected run identity {field_name} is not configured",
                        subcode=f"expected_missing_{field_name}",
                        field=field_name,
                    )
                )
            elif not isinstance(actual, str) or not actual:
                reasons.append(
                    self._reason(
                        RejectionCode.VERSION_DRIFT,
                        sid,
                        f"sample {field_name} is missing",
                        subcode=f"missing_{field_name}",
                        field=field_name,
                    )
                )
            elif actual != expected:
                reasons.append(
                    self._reason(
                        RejectionCode.VERSION_DRIFT,
                        sid,
                        f"sample {field_name}={actual!r} != expected {expected!r}",
                        subcode=f"{field_name}_mismatch",
                        field=field_name,
                    )
                )
        expected_tools = identity.tool_versions
        actual_tools = sample.tool_versions
        if not isinstance(expected_tools, Mapping) or not expected_tools:
            reasons.append(
                self._reason(
                    RejectionCode.VERSION_DRIFT,
                    sid,
                    "expected tool_versions identity is missing/empty",
                    subcode="expected_missing_tool_versions",
                    field="tool_versions",
                )
            )
        if not isinstance(actual_tools, Mapping) or not actual_tools:
            reasons.append(
                self._reason(
                    RejectionCode.VERSION_DRIFT,
                    sid,
                    "sample tool_versions is missing/empty",
                    subcode="missing_tool_versions",
                    field="tool_versions",
                )
            )
        elif isinstance(expected_tools, Mapping):
            if dict(actual_tools) != dict(expected_tools):
                missing = sorted(set(expected_tools) - set(actual_tools))
                extra = sorted(set(actual_tools) - set(expected_tools))
                changed = sorted(
                    key
                    for key in set(expected_tools) & set(actual_tools)
                    if actual_tools[key] != expected_tools[key]
                )
                reasons.append(
                    self._reason(
                        RejectionCode.VERSION_DRIFT,
                        sid,
                        f"tool_versions drift: missing={missing}, extra={extra}, changed={changed}",
                        subcode="tool_versions_mismatch",
                        field="tool_versions",
                    )
                )
        return reasons

    # -- cross split / isolation -------------------------------------------

    def _check_cross_split(
        self,
        sample: RolloutSample,
        sid: str,
        registry: SplitEntityRegistry | None,
        allowed_splits: tuple[str, ...],
    ) -> list[RejectionReason]:
        reasons: list[RejectionReason] = []
        declared_split = sample.split
        if declared_split not in allowed_splits:
            reasons.append(
                self._reason(
                    RejectionCode.CROSS_SPLIT_CONTAMINATION,
                    sid,
                    f"sample declares split={declared_split!r}; only {list(allowed_splits)} "
                    "may enter training",
                    subcode="declared_split_not_train",
                    field="split",
                )
            )

        if sample.shared_writable_memory is not False:
            reasons.append(
                self._reason(
                    RejectionCode.CROSS_SPLIT_CONTAMINATION,
                    sid,
                    f"shared_writable_memory must be False, got "
                    f"{sample.shared_writable_memory!r}",
                    subcode="shared_writable_memory",
                    field="shared_writable_memory",
                )
            )
        branch_id = sample.branch_id
        if not isinstance(branch_id, str) or not branch_id.strip():
            reasons.append(
                self._reason(
                    RejectionCode.CROSS_SPLIT_CONTAMINATION,
                    sid,
                    "branch_id is required for isolated per-rollout branch copies",
                    subcode="missing_branch_id",
                    field="branch_id",
                )
            )
        memory_store_id = sample.memory_store_id
        if not isinstance(memory_store_id, str) or not memory_store_id.strip():
            reasons.append(
                self._reason(
                    RejectionCode.CROSS_SPLIT_CONTAMINATION,
                    sid,
                    "memory_store_id is required for isolated per-rollout memory",
                    subcode="missing_memory_store_id",
                    field="memory_store_id",
                )
            )

        if registry is None:
            reasons.append(
                self._reason(
                    RejectionCode.CROSS_SPLIT_CONTAMINATION,
                    sid,
                    "no frozen split registry/assignment configured; refusing admission",
                    subcode="missing_split_registry",
                    field="split",
                )
            )
            return reasons

        scenario_id = sample.scenario_id
        if not isinstance(scenario_id, str) or not scenario_id:
            reasons.append(
                self._reason(
                    RejectionCode.CROSS_SPLIT_CONTAMINATION,
                    sid,
                    f"scenario_id invalid: {scenario_id!r}",
                    subcode="invalid_scenario_id",
                    field="scenario_id",
                )
            )
        else:
            scenario_split = registry.scenario_splits.get(scenario_id)
            if scenario_split is None:
                reasons.append(
                    self._reason(
                        RejectionCode.CROSS_SPLIT_CONTAMINATION,
                        sid,
                        f"scenario_id {scenario_id!r} is not registered in the frozen split",
                        subcode="unknown_scenario_id",
                        field="scenario_id",
                    )
                )
            elif scenario_split not in allowed_splits:
                reasons.append(
                    self._reason(
                        RejectionCode.CROSS_SPLIT_CONTAMINATION,
                        sid,
                        f"scenario_id {scenario_id!r} is assigned to split {scenario_split!r}, "
                        "not train",
                        subcode="scenario_split_not_train",
                        field="scenario_id",
                    )
                )

        group_id = sample.group_id
        if not isinstance(group_id, str) or not group_id:
            reasons.append(
                self._reason(
                    RejectionCode.CROSS_SPLIT_CONTAMINATION,
                    sid,
                    f"group_id invalid: {group_id!r}",
                    subcode="invalid_group_id",
                    field="group_id",
                )
            )
        else:
            group_split = registry.group_splits.get(group_id)
            if group_split is None:
                reasons.append(
                    self._reason(
                        RejectionCode.CROSS_SPLIT_CONTAMINATION,
                        sid,
                        f"group_id {group_id!r} is not registered in the frozen split",
                        subcode="unknown_group_id",
                        field="group_id",
                    )
                )
            elif group_split not in allowed_splits:
                reasons.append(
                    self._reason(
                        RejectionCode.CROSS_SPLIT_CONTAMINATION,
                        sid,
                        f"group_id {group_id!r} appears in split {group_split!r}, not train",
                        subcode="group_split_not_train",
                        field="group_id",
                    )
                )

        family_id = sample.family_id
        if not isinstance(family_id, str) or not family_id:
            reasons.append(
                self._reason(
                    RejectionCode.CROSS_SPLIT_CONTAMINATION,
                    sid,
                    f"family_id invalid: {family_id!r}",
                    subcode="invalid_family_id",
                    field="family_id",
                )
            )
        else:
            family_split = registry.family_splits.get(family_id)
            if family_split is None:
                reasons.append(
                    self._reason(
                        RejectionCode.CROSS_SPLIT_CONTAMINATION,
                        sid,
                        f"family_id {family_id!r} is not registered in the frozen split",
                        subcode="unknown_family_id",
                        field="family_id",
                    )
                )
            elif family_split not in allowed_splits:
                reasons.append(
                    self._reason(
                        RejectionCode.CROSS_SPLIT_CONTAMINATION,
                        sid,
                        f"family_id {family_id!r} appears in split {family_split!r}, not train",
                        subcode="family_split_not_train",
                        field="family_id",
                    )
                )

        raw_sources = sample.raw_source_ids
        if not isinstance(raw_sources, (list, tuple)) or not raw_sources:
            reasons.append(
                self._reason(
                    RejectionCode.CROSS_SPLIT_CONTAMINATION,
                    sid,
                    "raw_source_ids must be a non-empty list/tuple of source identifiers",
                    subcode="missing_raw_source_ids",
                    field="raw_source_ids",
                )
            )
        else:
            for source_id in raw_sources:
                if not isinstance(source_id, str) or not source_id:
                    reasons.append(
                        self._reason(
                            RejectionCode.CROSS_SPLIT_CONTAMINATION,
                            sid,
                            f"invalid raw_source_id: {source_id!r}",
                            subcode="invalid_raw_source_id",
                            field="raw_source_ids",
                        )
                    )
                    continue
                source_split = registry.raw_source_splits.get(source_id)
                if source_split is None:
                    reasons.append(
                        self._reason(
                            RejectionCode.CROSS_SPLIT_CONTAMINATION,
                            sid,
                            f"raw_source_id {source_id!r} is not registered in the frozen split",
                            subcode="unknown_raw_source_id",
                            field="raw_source_ids",
                        )
                    )
                elif source_split not in allowed_splits:
                    reasons.append(
                        self._reason(
                            RejectionCode.CROSS_SPLIT_CONTAMINATION,
                            sid,
                            f"raw_source_id {source_id!r} appears in split {source_split!r}, "
                            "not train",
                            subcode="raw_source_split_not_train",
                            field="raw_source_ids",
                        )
                    )

        pair_id = sample.pair_id
        if pair_id is not None:
            if not isinstance(pair_id, str) or not pair_id:
                reasons.append(
                    self._reason(
                        RejectionCode.CROSS_SPLIT_CONTAMINATION,
                        sid,
                        f"pair_id invalid: {pair_id!r}",
                        subcode="invalid_pair_id",
                        field="pair_id",
                    )
                )
            else:
                pair_split = registry.pair_splits.get(pair_id)
                if pair_split is None:
                    reasons.append(
                        self._reason(
                            RejectionCode.CROSS_SPLIT_CONTAMINATION,
                            sid,
                            f"pair_id {pair_id!r} is not registered in the frozen split",
                            subcode="unknown_pair_id",
                            field="pair_id",
                        )
                    )
                elif pair_split not in allowed_splits:
                    reasons.append(
                        self._reason(
                            RejectionCode.CROSS_SPLIT_CONTAMINATION,
                            sid,
                            f"pair_id {pair_id!r} appears in split {pair_split!r}, not train",
                            subcode="pair_split_not_train",
                            field="pair_id",
                        )
                    )

        # Frozen SplitGroupEntry membership bindings: entities must belong to
        # the declared group, not merely share the same split label.
        if isinstance(group_id, str) and group_id:
            if (
                isinstance(scenario_id, str)
                and scenario_id in registry.scenario_to_group
                and registry.scenario_to_group[scenario_id] != group_id
            ):
                reasons.append(
                    self._reason(
                        RejectionCode.CROSS_SPLIT_CONTAMINATION,
                        sid,
                        f"scenario_id {scenario_id!r} belongs to frozen group "
                        f"{registry.scenario_to_group[scenario_id]!r}, "
                        f"not declared group_id {group_id!r}",
                        subcode="entity_group_binding_mismatch",
                        field="scenario_id",
                    )
                )
            if group_id in registry.group_families:
                allowed_families = registry.group_families[group_id]
                if isinstance(family_id, str) and family_id not in allowed_families:
                    reasons.append(
                        self._reason(
                            RejectionCode.CROSS_SPLIT_CONTAMINATION,
                            sid,
                            f"family_id {family_id!r} is not a member of frozen group "
                            f"{group_id!r}: {list(allowed_families)}",
                            subcode="entity_group_binding_mismatch",
                            field="family_id",
                        )
                    )
            if group_id in registry.group_raw_sources:
                allowed_sources = registry.group_raw_sources[group_id]
                if isinstance(raw_sources, (list, tuple)):
                    for source_id in raw_sources:
                        if not isinstance(source_id, str) or not source_id:
                            continue
                        if source_id not in allowed_sources:
                            reasons.append(
                                self._reason(
                                    RejectionCode.CROSS_SPLIT_CONTAMINATION,
                                    sid,
                                    f"raw_source_id {source_id!r} is not a member of frozen "
                                    f"group {group_id!r}: {list(allowed_sources)}",
                                    subcode="entity_group_binding_mismatch",
                                    field="raw_source_ids",
                                )
                            )
            if (
                pair_id is not None
                and group_id in registry.group_pairs
                and isinstance(pair_id, str)
                and pair_id not in registry.group_pairs[group_id]
            ):
                reasons.append(
                    self._reason(
                        RejectionCode.CROSS_SPLIT_CONTAMINATION,
                        sid,
                        f"pair_id {pair_id!r} is not a member of frozen group "
                        f"{group_id!r}: {list(registry.group_pairs[group_id])}",
                        subcode="entity_group_binding_mismatch",
                        field="pair_id",
                    )
                )
        return reasons

    # -- group-level invariants --------------------------------------------

    def _check_group_structure(
        self,
        group: RolloutGroup,
        samples: list[RolloutSample],
        sample_ids: list[str],
    ) -> list[RejectionReason]:
        reasons: list[RejectionReason] = []
        group_id = getattr(group, "group_id", None)
        if not isinstance(group_id, str) or not group_id:
            reasons.append(
                self._reason(
                    RejectionCode.CROSS_SPLIT_CONTAMINATION,
                    None,
                    f"RolloutGroup.group_id invalid: {group_id!r}",
                    subcode="invalid_group_id",
                    field="group_id",
                )
            )
        if not samples:
            reasons.append(
                self._reason(
                    RejectionCode.CROSS_SPLIT_CONTAMINATION,
                    None,
                    "rollout group has no samples",
                    subcode="empty_group",
                    field="samples",
                )
            )
            return reasons

        seen_ids: set[str] = set()
        for idx, sample in enumerate(samples):
            sid = sample_ids[idx]
            if not sid:
                reasons.append(
                    self._reason(
                        RejectionCode.CROSS_SPLIT_CONTAMINATION,
                        None,
                        f"sample at index {idx} has missing/invalid sample_id",
                        subcode="missing_sample_id",
                        field=f"samples[{idx}].sample_id",
                        index=idx,
                    )
                )
            elif sid in seen_ids:
                reasons.append(
                    self._reason(
                        RejectionCode.CROSS_SPLIT_CONTAMINATION,
                        sid,
                        f"duplicate sample_id {sid!r} inside group",
                        subcode="duplicate_sample_id",
                        field="sample_id",
                    )
                )
            else:
                seen_ids.add(sid)
            sample_group_id = getattr(sample, "group_id", None)
            if isinstance(group_id, str) and sample_group_id != group_id:
                reasons.append(
                    self._reason(
                        RejectionCode.CROSS_SPLIT_CONTAMINATION,
                        sid or None,
                        f"sample group_id={sample_group_id!r} != group.group_id={group_id!r}",
                        subcode="group_id_mismatch",
                        field="group_id",
                    )
                )

        first = samples[0]
        first_scenario = getattr(first, "scenario_id", None)
        first_family = getattr(first, "family_id", None)
        for idx, sample in enumerate(samples[1:], start=1):
            sid = sample_ids[idx] or None
            if getattr(sample, "scenario_id", None) != first_scenario:
                reasons.append(
                    self._reason(
                        RejectionCode.CROSS_SPLIT_CONTAMINATION,
                        sid,
                        "samples in one rollout group must share the same scenario_id "
                        f"({getattr(sample, 'scenario_id', None)!r} != {first_scenario!r})",
                        subcode="group_mixed_scenario",
                        field="scenario_id",
                    )
                )
            if getattr(sample, "family_id", None) != first_family:
                reasons.append(
                    self._reason(
                        RejectionCode.CROSS_SPLIT_CONTAMINATION,
                        sid,
                        "samples in one rollout group must share the same family_id "
                        f"({getattr(sample, 'family_id', None)!r} != {first_family!r})",
                        subcode="group_mixed_family",
                        field="family_id",
                    )
                )

        if self.config.require_isolated_branches:
            branch_map: dict[str, list[str]] = {}
            memory_map: dict[str, list[str]] = {}
            for idx, sample in enumerate(samples):
                sid = sample_ids[idx] or f"<sample_{idx}>"
                branch = getattr(sample, "branch_id", None)
                if isinstance(branch, str) and branch:
                    branch_map.setdefault(branch, []).append(sid)
                memory = getattr(sample, "memory_store_id", None)
                if isinstance(memory, str) and memory:
                    memory_map.setdefault(memory, []).append(sid)
            for branch, owner_ids in sorted(branch_map.items()):
                if len(owner_ids) > 1:
                    for owner in owner_ids:
                        reasons.append(
                            self._reason(
                                RejectionCode.CROSS_SPLIT_CONTAMINATION,
                                owner,
                                f"rollouts share writable branch_id {branch!r} inside group: "
                                f"{owner_ids}",
                                subcode="shared_branch_id",
                                field="branch_id",
                            )
                        )
            for memory, owner_ids in sorted(memory_map.items()):
                if len(owner_ids) > 1:
                    for owner in owner_ids:
                        reasons.append(
                            self._reason(
                                RejectionCode.CROSS_SPLIT_CONTAMINATION,
                                owner,
                                f"rollouts share writable memory_store_id {memory!r} "
                                f"inside group: {owner_ids}",
                                subcode="shared_memory_store_id",
                                field="memory_store_id",
                            )
                        )
        return reasons

    # -- public API ---------------------------------------------------------

    def evaluate_group(self, group: RolloutGroup) -> GroupAdmissionDecision:
        cfg = self.config
        registry = self.registry
        group_id = getattr(group, "group_id", "")
        if not isinstance(group_id, str):
            group_id = str(group_id)
        raw_samples = getattr(group, "samples", None)
        if not isinstance(raw_samples, (list, tuple)):
            samples: list[RolloutSample] = []
        else:
            samples = list(raw_samples)
        sample_ids: list[str] = []
        for idx, sample in enumerate(samples):
            sid = getattr(sample, "sample_id", "")
            sample_ids.append(sid if isinstance(sid, str) else str(sid))

        family_id = getattr(group, "family_id", None)
        if not isinstance(family_id, str) or not family_id:
            if samples:
                first_family = getattr(samples[0], "family_id", None)
                family_id = first_family if isinstance(first_family, str) and first_family else "unknown"
            else:
                family_id = "unknown"

        reasons: list[RejectionReason] = []
        reasons.extend(self._check_group_structure(group, samples, sample_ids))

        for idx, sample in enumerate(samples):
            sid = sample_ids[idx]
            reasons.extend(self._check_reward(sample, sid))
            reasons.extend(self._check_token_stream(sample, sid))
            reasons.extend(self._check_policy(sample, sid))
            reasons.extend(self._check_human(sample, sid))
            reasons.extend(self._check_tools(sample, sid))
            reasons.extend(self._check_version_drift(sample, sid))
            reasons.extend(
                self._check_cross_split(sample, sid, registry, cfg.allowed_splits)
            )

        if cfg.expected_group_size is not None and len(samples) != cfg.expected_group_size:
            reasons.append(
                self._reason(
                    RejectionCode.CROSS_SPLIT_CONTAMINATION,
                    None,
                    f"group has {len(samples)} samples; expected group_size="
                    f"{cfg.expected_group_size}",
                    subcode="group_size_mismatch",
                    field="samples",
                )
            )

        # Deterministic ordering.
        def _reason_key(reason: RejectionReason) -> tuple[Any, ...]:
            return (
                reason.sample_id or "",
                reason.code,
                reason.subcode,
                reason.field or "",
                -1 if reason.index is None else reason.index,
                reason.message,
            )

        reasons_sorted = tuple(sorted(reasons, key=_reason_key))
        admitted = not reasons_sorted
        if admitted:
            failing: tuple[str, ...] = ()
            dropped: tuple[str, ...] = ()
            codes: tuple[str, ...] = ()
        else:
            failing = tuple(
                sorted({reason.sample_id for reason in reasons_sorted if reason.sample_id})
            )
            dropped = tuple(sample_ids)
            codes = tuple(sorted({reason.code for reason in reasons_sorted}))

        return _finalize_decision(
            group_id=group_id,
            admitted=admitted,
            sample_ids=tuple(sample_ids),
            failing_sample_ids=failing,
            dropped_sample_ids=dropped,
            reasons=reasons_sorted,
            reason_codes=codes,
            family_id=family_id,
        )

    def evaluate_groups(self, groups: Iterable[RolloutGroup]) -> AdmissionReport:
        decisions = tuple(self.evaluate_group(group) for group in groups)
        decision_dicts = [decision.to_dict() for decision in decisions]

        family_groups: dict[str, list[GroupAdmissionDecision]] = {}
        for decision in decisions:
            family_groups.setdefault(decision.family_id, []).append(decision)
        for family in self.config.monitored_families:
            family_groups.setdefault(family, [])

        family_reports: dict[str, dict[str, Any]] = {}
        for family, fam_decisions in sorted(family_groups.items()):
            total = len(fam_decisions)
            admitted_n = sum(1 for d in fam_decisions if d.admitted)
            rejected_n = total - admitted_n
            reason_counts: dict[str, int] = {}
            for decision in fam_decisions:
                if decision.admitted:
                    continue
                for code in decision.reason_codes:
                    reason_counts[code] = reason_counts.get(code, 0) + 1
            stats = FamilyRejectionStats(
                family_id=family,
                total_groups=total,
                admitted_groups=admitted_n,
                rejected_groups=rejected_n,
                rejection_rate=_metric_value(
                    f"rejection_rate[{family}]",
                    rejected_n,
                    total,
                    "rejected_groups / total_groups for family (zero-denominator => NA)",
                ),
                reasons_count=dict(sorted(reason_counts.items())),
            )
            family_reports[family] = stats.to_dict()

        reason_counts_global: dict[str, int] = {}
        reason_occurrences: dict[str, int] = {}
        for decision in decisions:
            if decision.admitted:
                continue
            for code in decision.reason_codes:
                reason_counts_global[code] = reason_counts_global.get(code, 0) + 1
            for reason in decision.reasons:
                reason_occurrences[reason.code] = (
                    reason_occurrences.get(reason.code, 0) + 1
                )

        body = {
            "total_groups": len(decisions),
            "admitted_groups": sum(1 for d in decisions if d.admitted),
            "rejected_groups": sum(1 for d in decisions if not d.admitted),
            "family_rejection_rates": family_reports,
            "reason_counts": dict(sorted(reason_counts_global.items())),
            "reason_occurrences": dict(sorted(reason_occurrences.items())),
            "decisions": decision_dicts,
        }
        digest = canonical_hash(body)
        return AdmissionReport(
            decisions=decisions,
            total_groups=body["total_groups"],
            admitted_groups=body["admitted_groups"],
            rejected_groups=body["rejected_groups"],
            family_rejection_rates=family_reports,
            reason_counts=body["reason_counts"],
            reason_occurrences=body["reason_occurrences"],
            report_digest=digest,
        )


# ---------------------------------------------------------------------------
# Immutable quarantine log / admitted batch manifest writers
# ---------------------------------------------------------------------------


def write_quarantine_jsonl(
    path: Path | str,
    report: AdmissionReport | Iterable[GroupAdmissionDecision],
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write rejected groups to an immutable quarantine JSONL log."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not overwrite:
        raise FileExistsError(f"quarantine log already exists (immutable): {target}")
    if isinstance(report, AdmissionReport):
        records = report.quarantine_records()
        source_digest = report.report_digest
    else:
        records = []
        for decision in report:
            if decision.admitted:
                continue
            record = decision.to_dict()
            record["schema_version"] = "recheck.training.quarantine_record.v1"
            record["record_type"] = "quarantined_group"
            records.append(record)
        source_digest = canonical_hash(records)
    lines = [canonical_json_str(record) for record in records]
    content = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_bytes(content)
    tmp.replace(target)
    return {
        "path": str(target),
        "record_count": len(records),
        "sha256": "sha256:" + hashlib.sha256(content).hexdigest(),
        "source_digest": source_digest,
    }


def write_admitted_batch_manifest(
    path: Path | str,
    report: AdmissionReport,
    *,
    batch_id: str,
    config_digest: str | None = None,
    lock_digest: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    overwrite: bool = True,
) -> dict[str, Any]:
    """Write a clean admitted batch manifest containing ONLY admitted groups."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not overwrite:
        raise FileExistsError(f"admitted batch manifest already exists: {target}")
    admitted = sorted(report.admitted_decisions(), key=lambda d: d.group_id)
    groups_payload = [
        {
            "group_id": decision.group_id,
            "family_id": decision.family_id,
            "sample_ids": list(decision.sample_ids),
            "decision_digest": decision.decision_digest,
        }
        for decision in admitted
    ]
    body = {
        "schema_version": "recheck.training.admitted_batch_manifest.v1",
        "batch_id": batch_id,
        "admission_report_digest": report.report_digest,
        "config_digest": config_digest,
        "lock_digest": lock_digest,
        "excluded_quarantined_group_count": report.rejected_groups,
        "admitted_group_count": len(admitted),
        "groups": groups_payload,
        "metadata": dict(metadata or {}),
    }
    body["batch_digest"] = canonical_hash(body)
    target.write_text(
        json.dumps(body, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return body


def evaluate_group_admission(group: RolloutGroup, config: AdmissionConfig) -> GroupAdmissionDecision:
    return GroupAdmissionGate(config).evaluate_group(group)


def evaluate_groups_admission(
    groups: Iterable[RolloutGroup], config: AdmissionConfig
) -> AdmissionReport:
    return GroupAdmissionGate(config).evaluate_groups(groups)


__all__ = [
    "ALL_REJECTION_CODES",
    "AdmissionConfig",
    "AdmissionReport",
    "ExpectedRunIdentity",
    "FamilyRejectionStats",
    "GenerationTurn",
    "GroupAdmissionDecision",
    "GroupAdmissionGate",
    "RejectionCode",
    "RejectionReason",
    "RewardComponent",
    "RolloutGroup",
    "RolloutSample",
    "SplitEntityRegistry",
    "TokenSampleStream",
    "ToolOperation",
    "build_split_registry_from_assignment",
    "evaluate_group_admission",
    "evaluate_groups_admission",
    "write_admitted_batch_manifest",
    "write_quarantine_jsonl",
]
