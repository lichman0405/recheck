"""P6.1 audit runner: lock/config validation, admission suite and lineage revocation.

Run via::

    python -m recheck.training.p61_audit --out-dir <dir>

The suite uses the real P5.1 frozen scenario pool with the explicit
``PublicTestKeyProvider`` (``key_mode="public_test"``) to build a
``SplitAssignmentResult``.  No formal blind key is ever read or fabricated.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

from recheck.eval.datasets import FrozenScenario, get_frozen_scenarios
from recheck.eval.manifest import build_frozen_manifest
from recheck.protocol.canonical import canonical_hash, canonical_json_str
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode
from recheck.protocol.split import (
    PublicTestKeyProvider,
    SplitAssignmentResult,
    assign_splits,
)
from recheck.training.admission import (
    AdmissionConfig,
    AdmissionReport,
    ExpectedRunIdentity,
    GenerationTurn,
    GroupAdmissionGate,
    RejectionCode,
    RewardComponent,
    RolloutGroup,
    RolloutSample,
    TokenSampleStream,
    ToolOperation,
    build_split_registry_from_assignment,
    write_admitted_batch_manifest,
    write_quarantine_jsonl,
)
from recheck.training.lineage import (
    BatchNode,
    CheckpointNode,
    EvidenceNode,
    TrajectoryNode,
    TrainingLineageStore,
    compute_batch_digest,
)
from recheck.training.lock import (
    TRAINING_CONFIG_PATH,
    check_installed_verifiers_compatibility,
    load_and_validate_training_config,
    verify_training_stack_lock,
)

ROLES_TEMPLATE: tuple[str, ...] = (
    "system",
    "user",
    "template",
    "assistant_sampled",
    "assistant_sampled",
    "assistant_sampled",
    "tool",
    "tool",
    "reviewer",
    "assistant_sampled",
)
SAMPLED_POSITIONS: tuple[int, ...] = (3, 4, 5, 9)
DEFAULT_SAMPLED_LOGPROBS: tuple[float, ...] = (-0.5, -0.25, -1.2, -0.3)
TOOL_VERSIONS_FIXED: dict[str, str] = {
    "mcp_toolset": "recheck-mcp-v1",
    "dagmem": "0.1.0",
    "sure": "0.1.2",
    "verifier_harness": "recheck-harness-v1",
}


# ---------------------------------------------------------------------------
# Context construction (real frozen pool + PublicTestKeyProvider split)
# ---------------------------------------------------------------------------


def build_audit_context() -> dict[str, Any]:
    scenarios = get_frozen_scenarios()
    assignment = assign_splits(
        [scenario.descriptor() for scenario in scenarios],
        key_provider=PublicTestKeyProvider(),
        require_formal=False,
    )
    manifest = build_frozen_manifest(scenarios, assignment)
    identity = ExpectedRunIdentity(
        policy_version="recheck-policy-v1",
        policy_checkpoint_id="Qwen/Qwen2.5-1.5B-Instruct@base",
        model_id="Qwen/Qwen2.5-1.5B-Instruct",
        renderer_version="prime-rl-renderer-qwen2.5-v1",
        task_data_hash=manifest.dataset_digest,
        task_config_hash=manifest.config_digest,
        grading_policy_version=manifest.policy_version,
        grader_digest=manifest.grader_digest,
        manifest_digest=manifest.manifest_digest,
        tool_versions=dict(TOOL_VERSIONS_FIXED),
    )
    scenarios_by_id = {scenario.scenario_id: scenario for scenario in scenarios}
    group_by_id = {group.group_id: group for group in assignment.manifest.groups}

    def cases_for_split(split_name: str, limit: int) -> list[tuple[str, FrozenScenario]]:
        ids = sorted(
            gid for gid, sp in assignment.group_splits.items() if sp == split_name
        )
        result: list[tuple[str, FrozenScenario]] = []
        for gid in ids:
            group = group_by_id.get(gid)
            if group is None:
                continue
            members = [scenarios_by_id[sid] for sid in group.scenario_ids if sid in scenarios_by_id]
            if not members:
                continue
            members.sort(key=lambda s: s.scenario_id)
            result.append((gid, members[0]))
            if len(result) >= limit:
                break
        return result

    train = cases_for_split("train", 120)
    dev = cases_for_split("dev", 12)
    blind = cases_for_split("blind", 12)
    # Interleave materials/software train cases for variety.
    mat_train = [item for item in train if item[1].domain == "materials"]
    sw_train = [item for item in train if item[1].domain == "software"]
    interleaved: list[tuple[str, FrozenScenario]] = []
    for idx in range(max(len(mat_train), len(sw_train))):
        if idx < len(mat_train):
            interleaved.append(mat_train[idx])
        if idx < len(sw_train):
            interleaved.append(sw_train[idx])
    return {
        "scenarios": scenarios,
        "assignment": assignment,
        "manifest": manifest,
        "identity": identity,
        "registry": build_split_registry_from_assignment(assignment),
        "train_cases": interleaved,
        "dev_cases": dev,
        "blind_cases": blind,
    }


# ---------------------------------------------------------------------------
# Sample / group builders
# ---------------------------------------------------------------------------


def _make_token_stream(genuine_zero: bool = False) -> TokenSampleStream:
    logprobs: list[float | None] = [None] * len(ROLES_TEMPLATE)
    present: list[bool] = [False] * len(ROLES_TEMPLATE)
    for position, value in zip(SAMPLED_POSITIONS, DEFAULT_SAMPLED_LOGPROBS):
        logprobs[position] = value
        present[position] = True
    if genuine_zero:
        logprobs[SAMPLED_POSITIONS[0]] = 0.0
    return TokenSampleStream(
        token_ids=tuple(100 + idx for idx in range(len(ROLES_TEMPLATE))),
        loss_mask=tuple(1 if role == "assistant_sampled" else 0 for role in ROLES_TEMPLATE),
        behavior_logprobs=tuple(logprobs),
        token_roles=ROLES_TEMPLATE,
        logprob_present=tuple(present),
        logprob_source="behavior_policy",
        precision_source="raw_stream",
        sampled_positions=SAMPLED_POSITIONS,
    )


def _make_receipt_op(sample_id: str, idx: int) -> ToolOperation:
    payload = {
        "operation_id": f"op_{sample_id}_{idx}",
        "status": "ok",
        "output_sha256": canonical_hash({"sample": sample_id, "idx": idx, "output": "ok"}),
    }
    digest = canonical_hash(payload)
    return ToolOperation(
        operation_id=payload["operation_id"],
        status="completed",
        receipt_id=f"rcpt_{sample_id}_{idx}",
        receipt_digest=digest,
        expected_receipt_digest=digest,
        receipt_payload=payload,
        receipt_immutable=True,
    )


def make_sample(
    *,
    identity: ExpectedRunIdentity,
    group_id: str,
    scenario: FrozenScenario,
    sample_index: int,
    sample_prefix: str = "s",
    genuine_zero: bool = False,
    evidence_ids: Sequence[str] = (),
    raw_event_ids: Sequence[str] = (),
    receipt_hashes: Sequence[str] = (),
) -> RolloutSample:
    sample_id = f"{sample_prefix}_{group_id[-8:]}_{sample_index}"
    stage1 = (0.75, 0.5, 1.0, 0.25)[sample_index % 4]
    stage2 = (0.5, 1.0, 0.75, 0.5)[sample_index % 4]
    components = (
        RewardComponent(name="stage1_strict_pass", value=stage1, weight=0.5),
        RewardComponent(name="stage2_strict_pass", value=stage2, weight=0.5),
    )
    final_reward = stage1 * 0.5 + stage2 * 0.5
    op = _make_receipt_op(sample_id, 0)
    turns = tuple(
        GenerationTurn(
            turn_index=turn_idx,
            policy_version=identity.policy_version,
            policy_checkpoint_id=identity.policy_checkpoint_id,
            model_id=identity.model_id,
            renderer_version=identity.renderer_version,
        )
        for turn_idx in (0, 1)
    )
    return RolloutSample(
        sample_id=sample_id,
        group_id=group_id,
        scenario_id=scenario.scenario_id,
        family_id=scenario.family_id,
        branch_id=f"{group_id}:branch:{sample_index}",
        memory_store_id=f"{group_id}:mem:{sample_index}",
        split="train",
        raw_source_ids=tuple(scenario.raw_source_ids),
        pair_id=scenario.pair_id,
        shared_writable_memory=False,
        task_data_hash=identity.task_data_hash,
        task_config_hash=identity.task_config_hash,
        grading_policy_version=identity.grading_policy_version,
        grader_digest=identity.grader_digest,
        manifest_digest=identity.manifest_digest,
        tool_versions=dict(identity.tool_versions),
        policy_version=identity.policy_version,
        policy_checkpoint_id=identity.policy_checkpoint_id,
        model_id=identity.model_id,
        renderer_version=identity.renderer_version,
        turns=turns,
        token_stream=_make_token_stream(genuine_zero=genuine_zero),
        reward_components=components,
        final_reward=final_reward,
        reward_receipt_value=None,
        human_takeover=False,
        operator_intervened=False,
        harness_handoff=False,
        observation_scope="full",
        external_session=False,
        rl_eligible=True,
        trajectory_source="native_policy_sampling",
        pending_operations=(),
        tool_operations=(op,),
        evidence_ids=tuple(evidence_ids),
        raw_event_ids=tuple(raw_event_ids),
        receipt_hashes=tuple(receipt_hashes) or (op.receipt_digest,),
    )


def build_valid_group(
    *,
    identity: ExpectedRunIdentity,
    group_id: str,
    scenario: FrozenScenario,
    sample_prefix: str = "s",
    genuine_zero: bool = False,
) -> RolloutGroup:
    samples = tuple(
        make_sample(
            identity=identity,
            group_id=group_id,
            scenario=scenario,
            sample_index=idx,
            sample_prefix=sample_prefix,
            genuine_zero=genuine_zero,
        )
        for idx in range(4)
    )
    return RolloutGroup(group_id=group_id, samples=samples, family_id=scenario.family_id)


def _mutate_sample(
    group: RolloutGroup, index: int, **changes: Any
) -> RolloutGroup:
    samples = list(group.samples)
    samples[index] = replace(samples[index], **changes)
    return replace(group, samples=tuple(samples))


def _mutate_all_samples(group: RolloutGroup, **changes: Any) -> RolloutGroup:
    return replace(
        group,
        samples=tuple(replace(sample, **changes) for sample in group.samples),
    )


def _mutate_stream(
    group: RolloutGroup, index: int, **changes: Any
) -> RolloutGroup:
    samples = list(group.samples)
    sample = samples[index]
    assert sample.token_stream is not None
    samples[index] = replace(sample, token_stream=replace(sample.token_stream, **changes))
    return replace(group, samples=tuple(samples))


def _mutate_stream_all(group: RolloutGroup, **changes: Any) -> RolloutGroup:
    new_samples = []
    for sample in group.samples:
        assert sample.token_stream is not None
        new_samples.append(
            replace(sample, token_stream=replace(sample.token_stream, **changes))
        )
    return replace(group, samples=tuple(new_samples))


def _set_mask_bit(stream: TokenSampleStream, index: int, value: int) -> TokenSampleStream:
    mask = list(stream.loss_mask)
    roles = list(stream.token_roles)
    present = list(stream.logprob_present)
    logprobs = list(stream.behavior_logprobs)
    mask[index] = value
    if value == 1 and not present[index]:
        present[index] = True
        if roles[index] == "assistant_sampled":
            logprobs[index] = -0.1
        else:
            # Keep logprob valid so the only violated invariant is the mask leak.
            logprobs[index] = -0.1
    positions = tuple(idx for idx, bit in enumerate(mask) if bit == 1)
    return replace(
        stream,
        loss_mask=tuple(mask),
        logprob_present=tuple(present),
        behavior_logprobs=tuple(logprobs),
        sampled_positions=positions,
    )


def _mask_leak_group(group: RolloutGroup, index: int) -> RolloutGroup:
    samples = list(group.samples)
    sample = samples[0]
    assert sample.token_stream is not None
    samples[0] = replace(
        sample,
        token_stream=_set_mask_bit(sample.token_stream, index, 1),
    )
    return replace(group, samples=tuple(samples))


def _with_reward(
    group: RolloutGroup,
    index: int,
    components: Any,
    final_reward: Any,
) -> RolloutGroup:
    return _mutate_sample(
        group, index, reward_components=components, final_reward=final_reward
    )


# ---------------------------------------------------------------------------
# Scenario suite
# ---------------------------------------------------------------------------


def build_admission_dataset(context: Mapping[str, Any]) -> dict[str, Any]:
    identity: ExpectedRunIdentity = context["identity"]
    train_cases: list[tuple[str, FrozenScenario]] = context["train_cases"]
    dev_cases: list[tuple[str, FrozenScenario]] = context["dev_cases"]
    blind_cases: list[tuple[str, FrozenScenario]] = context["blind_cases"]

    cursor = 0

    def next_train_case() -> tuple[str, FrozenScenario]:
        nonlocal cursor
        item = train_cases[cursor]
        cursor += 1
        return item

    valid_specs: list[dict[str, Any]] = []
    monotonic = 0
    for want_domain in ("materials", "software", "materials", "software", "materials", "software"):
        # Advance until we find a case of the requested domain.
        start = cursor
        chosen = None
        while cursor < len(train_cases):
            case = train_cases[cursor]
            cursor += 1
            if case[1].domain == want_domain:
                chosen = case
                break
        if chosen is None:
            cursor = start
            chosen = next_train_case()
        monotonic += 1
        genuine_zero = monotonic == 3  # third valid group exercises genuine log(1.0)=0.0
        valid_specs.append(
            {
                "name": f"valid_{want_domain}_{monotonic}",
                "group_id": chosen[0],
                "scenario": chosen[1],
                "genuine_zero": genuine_zero,
            }
        )
    valid_groups: list[RolloutGroup] = []
    for idx, spec in enumerate(valid_specs):
        valid_groups.append(
            build_valid_group(
                identity=identity,
                group_id=spec["group_id"],
                scenario=spec["scenario"],
                sample_prefix=f"valid{idx}",
                genuine_zero=spec["genuine_zero"],
            )
        )

    illegal_groups: list[dict[str, Any]] = []

    def add_case(
        case_name: str,
        expected_codes: Sequence[str],
        group: RolloutGroup,
        scenario: FrozenScenario,
    ) -> None:
        illegal_groups.append(
            {
                "case": case_name,
                "expected_codes": tuple(expected_codes),
                "group": group,
                "family_id": scenario.family_id,
            }
        )

    def base_invalid_case() -> tuple[RolloutGroup, FrozenScenario]:
        gid, scenario = next_train_case()
        return (
            build_valid_group(
                identity=identity,
                group_id=gid,
                scenario=scenario,
                sample_prefix=f"bad_{len(illegal_groups)}",
            ),
            scenario,
        )

    # --- 1. NaN / non-finite / invalid reward -----------------------------
    g, scen = base_invalid_case()
    comps = list(g.samples[0].reward_components)
    comps[0] = RewardComponent(name="stage1_strict_pass", value=float("nan"), weight=0.5)
    add_case(
        "nan_reward_component",
        (RejectionCode.NAN_OR_NON_FINITE_REWARD.value,),
        _with_reward(g, 0, tuple(comps), g.samples[0].final_reward),
        scen,
    )
    g, scen = base_invalid_case()
    add_case(
        "pos_inf_final_reward",
        (RejectionCode.NAN_OR_NON_FINITE_REWARD.value,),
        _mutate_sample(g, 0, final_reward=float("inf")),
        scen,
    )
    g, scen = base_invalid_case()
    add_case(
        "neg_inf_final_reward",
        (RejectionCode.NAN_OR_NON_FINITE_REWARD.value,),
        _mutate_sample(g, 0, final_reward=float("-inf")),
        scen,
    )
    g, scen = base_invalid_case()
    comps = list(g.samples[1].reward_components)
    comps[0] = RewardComponent(name="stage1_strict_pass", value=0.5, weight=float("-inf"))
    add_case(
        "neg_inf_reward_weight",
        (RejectionCode.NAN_OR_NON_FINITE_REWARD.value,),
        _with_reward(g, 1, tuple(comps), g.samples[1].final_reward),
        scen,
    )
    g, scen = base_invalid_case()
    comps = list(g.samples[0].reward_components)
    comps[0] = RewardComponent(name="stage1_strict_pass", value=True, weight=0.5)  # type: ignore[arg-type]
    add_case(
        "bool_reward_component",
        (RejectionCode.NAN_OR_NON_FINITE_REWARD.value,),
        _with_reward(g, 0, tuple(comps), g.samples[0].final_reward),
        scen,
    )
    g, scen = base_invalid_case()
    comps = list(g.samples[0].reward_components)
    comps[0] = RewardComponent(name="stage1_strict_pass", value="0.75", weight=0.5)  # type: ignore[arg-type]
    add_case(
        "non_numeric_reward_component",
        (RejectionCode.NAN_OR_NON_FINITE_REWARD.value,),
        _with_reward(g, 0, tuple(comps), g.samples[0].final_reward),
        scen,
    )
    g, scen = base_invalid_case()
    comps = list(g.samples[0].reward_components)
    comps[0] = RewardComponent(name="stage1_strict_pass", value=None, weight=0.5)  # type: ignore[arg-type]
    add_case(
        "none_reward_component",
        (RejectionCode.NAN_OR_NON_FINITE_REWARD.value,),
        _with_reward(g, 0, tuple(comps), g.samples[0].final_reward),
        scen,
    )
    g, scen = base_invalid_case()
    comps = list(g.samples[0].reward_components)
    comps[0] = RewardComponent(name="stage1_strict_pass", value=1e308, weight=2.0)
    add_case(
        "weighted_product_overflow_inf",
        (
            RejectionCode.NAN_OR_NON_FINITE_REWARD.value,
            RejectionCode.REWARD_SCORE_OVERFLOW.value,
        ),
        _with_reward(g, 0, tuple(comps), g.samples[0].final_reward),
        scen,
    )

    # --- 2. Reward score overflow / missing / mismatch --------------------
    g, scen = base_invalid_case()
    add_case(
        "final_reward_negative",
        (RejectionCode.REWARD_SCORE_OVERFLOW.value,),
        _mutate_sample(g, 0, final_reward=-0.01),
        scen,
    )
    g, scen = base_invalid_case()
    add_case(
        "final_reward_gt_one",
        (RejectionCode.REWARD_SCORE_OVERFLOW.value,),
        _mutate_sample(g, 0, final_reward=1.01),
        scen,
    )
    g, scen = base_invalid_case()
    comps = list(g.samples[0].reward_components)
    comps[0] = RewardComponent(name="stage1_strict_pass", value=0.9, weight=1.5)
    add_case(
        "weighted_product_gt_one",
        (RejectionCode.REWARD_SCORE_OVERFLOW.value,),
        _with_reward(g, 0, tuple(comps), 1.35),
        scen,
    )
    g, scen = base_invalid_case()
    comps = (
        RewardComponent(name="a", value=1.0, weight=1.0),
        RewardComponent(name="b", value=1.0, weight=1.0),
        RewardComponent(name="c", value=1.0, weight=1.0),
    )
    add_case(
        "aggregate_reward_overflow",
        (RejectionCode.REWARD_SCORE_OVERFLOW.value,),
        _with_reward(g, 0, comps, 3.0),
        scen,
    )
    g, scen = base_invalid_case()
    add_case(
        "missing_final_reward",
        (RejectionCode.REWARD_SCORE_OVERFLOW.value,),
        _mutate_sample(g, 0, final_reward=None),
        scen,
    )
    g, scen = base_invalid_case()
    add_case(
        "missing_reward_components",
        (RejectionCode.REWARD_SCORE_OVERFLOW.value,),
        _with_reward(g, 0, (), 0.5),
        scen,
    )
    g, scen = base_invalid_case()
    add_case(
        "recomputed_reward_mismatch",
        (RejectionCode.REWARD_SCORE_OVERFLOW.value,),
        _mutate_sample(g, 0, final_reward=0.95),
        scen,
    )
    g, scen = base_invalid_case()
    comps = list(g.samples[0].reward_components)
    comps[0] = RewardComponent(name="stage1_strict_pass", value=0.75, weight=0.5)
    add_case(
        "reward_receipt_mismatch",
        (RejectionCode.REWARD_SCORE_OVERFLOW.value,),
        _mutate_sample(g, 0, reward_receipt_value=0.99),
        scen,
    )

    # --- 3. Missing / zero-padded logprob + precision source --------------
    g, scen = base_invalid_case()
    sample = g.samples[0]
    assert sample.token_stream is not None
    logprobs = list(sample.token_stream.behavior_logprobs)
    logprobs[SAMPLED_POSITIONS[0]] = None
    add_case(
        "missing_logprob_none",
        (RejectionCode.MISSING_OR_ZERO_PADDED_LOGPROB.value,),
        _mutate_stream(g, 0, behavior_logprobs=tuple(logprobs)),
        scen,
    )
    g, scen = base_invalid_case()
    sample = g.samples[0]
    assert sample.token_stream is not None
    logprobs = list(sample.token_stream.behavior_logprobs)
    present = list(sample.token_stream.logprob_present)
    logprobs[SAMPLED_POSITIONS[0]] = 0.0
    present[SAMPLED_POSITIONS[0]] = False
    add_case(
        "zero_padded_logprob",
        (RejectionCode.MISSING_OR_ZERO_PADDED_LOGPROB.value,),
        _mutate_stream(
            g, 0, behavior_logprobs=tuple(logprobs), logprob_present=tuple(present)
        ),
        scen,
    )
    g, scen = base_invalid_case()
    add_case(
        "logprob_source_zero_pad",
        (RejectionCode.MISSING_OR_ZERO_PADDED_LOGPROB.value,),
        _mutate_stream(g, 0, logprob_source="zero_pad"),
        scen,
    )
    g, scen = base_invalid_case()
    sample = g.samples[0]
    assert sample.token_stream is not None
    logprobs = list(sample.token_stream.behavior_logprobs)
    logprobs[SAMPLED_POSITIONS[0]] = 0.1
    add_case(
        "positive_logprob",
        (RejectionCode.MISSING_OR_ZERO_PADDED_LOGPROB.value,),
        _mutate_stream(g, 0, behavior_logprobs=tuple(logprobs)),
        scen,
    )
    g, scen = base_invalid_case()
    sample = g.samples[0]
    assert sample.token_stream is not None
    logprobs = list(sample.token_stream.behavior_logprobs)
    logprobs[SAMPLED_POSITIONS[0]] = float("nan")
    add_case(
        "non_finite_logprob",
        (RejectionCode.MISSING_OR_ZERO_PADDED_LOGPROB.value,),
        _mutate_stream(g, 0, behavior_logprobs=tuple(logprobs)),
        scen,
    )
    g, scen = base_invalid_case()
    add_case(
        "lossy_audit_json_precision",
        (RejectionCode.MISSING_OR_ZERO_PADDED_LOGPROB.value,),
        _mutate_stream(g, 0, precision_source="rounded_audit_json"),
        scen,
    )

    # --- 4. Mask misalignment ---------------------------------------------
    g, scen = base_invalid_case()
    sample = g.samples[0]
    assert sample.token_stream is not None
    add_case(
        "mask_length_mismatch",
        (RejectionCode.MASK_MISALIGNMENT.value,),
        _mutate_stream(g, 0, token_roles=tuple(sample.token_stream.token_roles[:-1])),
        scen,
    )
    for role_name, role_index in (
        ("user", 1),
        ("system", 0),
        ("template", 2),
        ("tool", 6),
        ("reviewer", 8),
    ):
        g, scen = base_invalid_case()
        add_case(
            f"mask_leak_{role_name}",
            (RejectionCode.MASK_MISALIGNMENT.value,),
            _mask_leak_group(g, role_index),
            scen,
        )
    g, scen = base_invalid_case()
    sample = g.samples[0]
    assert sample.token_stream is not None
    n = len(sample.token_stream.token_roles)
    add_case(
        "all_zero_loss_mask",
        (RejectionCode.MASK_MISALIGNMENT.value,),
        _mutate_stream(
            g,
            0,
            loss_mask=tuple(0 for _ in range(n)),
            sampled_positions=(),
        ),
        scen,
    )
    g, scen = base_invalid_case()
    sample = g.samples[0]
    assert sample.token_stream is not None
    bool_mask = list(sample.token_stream.loss_mask)
    bool_mask[SAMPLED_POSITIONS[0]] = True  # type: ignore[assignment]
    add_case(
        "bool_loss_mask",
        (RejectionCode.MASK_MISALIGNMENT.value,),
        _mutate_stream(g, 0, loss_mask=tuple(bool_mask), sampled_positions=None),
        scen,
    )
    g, scen = base_invalid_case()
    add_case(
        "sampled_positions_offset_mismatch",
        (RejectionCode.MASK_MISALIGNMENT.value,),
        _mutate_stream(g, 0, sampled_positions=(4, 5, 6, 10)),
        scen,
    )
    g, scen = base_invalid_case()
    sample = g.samples[0]
    assert sample.token_stream is not None
    shifted_mask = list(sample.token_stream.loss_mask)
    shifted_mask[SAMPLED_POSITIONS[0]] = 0
    add_case(
        "assistant_sampled_unmasked",
        (RejectionCode.MASK_MISALIGNMENT.value,),
        _mutate_stream(
            g,
            0,
            loss_mask=tuple(shifted_mask),
            sampled_positions=SAMPLED_POSITIONS[1:],
        ),
        scen,
    )

    # --- 5. Mixed policy version ------------------------------------------
    g, scen = base_invalid_case()
    add_case(
        "group_mixed_policy_version",
        (RejectionCode.MIXED_POLICY_VERSION.value,),
        _mutate_sample(g, 0, policy_version="recheck-policy-v2"),
        scen,
    )
    g, scen = base_invalid_case()
    sample = g.samples[0]
    bad_turns = (
        GenerationTurn(
            turn_index=0,
            policy_version=identity.policy_version,
            policy_checkpoint_id=identity.policy_checkpoint_id,
            model_id=identity.model_id,
            renderer_version=identity.renderer_version,
        ),
        GenerationTurn(
            turn_index=1,
            policy_version="recheck-policy-v2",
            policy_checkpoint_id=identity.policy_checkpoint_id,
            model_id=identity.model_id,
            renderer_version=identity.renderer_version,
        ),
    )
    add_case(
        "turn_mixed_policy_version",
        (RejectionCode.MIXED_POLICY_VERSION.value,),
        _mutate_sample(g, 0, turns=bad_turns),
        scen,
    )
    g, scen = base_invalid_case()
    add_case(
        "policy_checkpoint_mismatch",
        (RejectionCode.MIXED_POLICY_VERSION.value,),
        _mutate_sample(g, 0, policy_checkpoint_id="Qwen/Qwen2.5-1.5B-Instruct@step-other"),
        scen,
    )
    g, scen = base_invalid_case()
    add_case(
        "policy_model_mismatch",
        (RejectionCode.MIXED_POLICY_VERSION.value,),
        _mutate_sample(g, 0, model_id="Qwen/Qwen3-1.7B"),
        scen,
    )
    g, scen = base_invalid_case()
    add_case(
        "renderer_version_mismatch",
        (RejectionCode.MIXED_POLICY_VERSION.value,),
        _mutate_sample(g, 0, renderer_version="prime-rl-renderer-v2"),
        scen,
    )

    # --- 6. Human takeover / intervention ---------------------------------
    for case_name, field_name, bad_value in (
        ("human_takeover", "human_takeover", True),
        ("operator_intervened", "operator_intervened", True),
        ("harness_handoff", "harness_handoff", True),
        ("partial_observation_scope", "observation_scope", "partial"),
        ("external_session", "external_session", True),
        ("rl_ineligible", "rl_eligible", False),
        ("external_trajectory_source", "trajectory_source", "external_harness_session"),
    ):
        g, scen = base_invalid_case()
        add_case(
            case_name,
            (RejectionCode.HUMAN_TAKEOVER_OR_INTERVENTION.value,),
            _mutate_sample(g, 0, **{field_name: bad_value}),
            scen,
        )

    # --- 7. Pending / unresolved tool operations --------------------------
    g, scen = base_invalid_case()
    add_case(
        "pending_operations_nonempty",
        (RejectionCode.PENDING_OR_UNRESOLVED_TOOL_OP.value,),
        _mutate_sample(g, 0, pending_operations=("op_unresolved",)),
        scen,
    )
    for status in ("pending", "dispatched", "outcome_unknown", "checker_error"):
        g, scen = base_invalid_case()
        op = g.samples[0].tool_operations[0]
        add_case(
            f"tool_status_{status}",
            (RejectionCode.PENDING_OR_UNRESOLVED_TOOL_OP.value,),
            _mutate_sample(g, 0, tool_operations=(replace(op, status=status),)),
            scen,
        )
    for case_name, changes in (
        ("tool_missing_receipt_id", {"receipt_id": None}),
        ("tool_missing_receipt_digest", {"receipt_digest": None}),
        ("tool_invalid_receipt_digest", {"receipt_digest": "not-a-digest"}),
        ("tool_receipt_immutable_false", {"receipt_immutable": False}),
        ("tool_expected_digest_mismatch", {"expected_receipt_digest": "sha256:" + "0" * 64}),
        ("tool_payload_digest_mismatch", {"receipt_payload": {"tampered": True}}),
    ):
        g, scen = base_invalid_case()
        op = g.samples[0].tool_operations[0]
        add_case(
            case_name,
            (RejectionCode.PENDING_OR_UNRESOLVED_TOOL_OP.value,),
            _mutate_sample(g, 0, tool_operations=(replace(op, **changes),)),
            scen,
        )

    # --- 8. Version drift --------------------------------------------------
    for case_name, field_name, bad_value in (
        ("task_data_hash_mismatch", "task_data_hash", "sha256:" + "1" * 64),
        ("task_config_hash_missing", "task_config_hash", None),
        ("grading_policy_version_drift", "grading_policy_version", "recheck-p51-grading-v2"),
        ("grader_digest_drift", "grader_digest", "sha256:" + "2" * 64),
        ("manifest_digest_missing", "manifest_digest", None),
    ):
        g, scen = base_invalid_case()
        add_case(
            case_name,
            (RejectionCode.VERSION_DRIFT.value,),
            _mutate_sample(g, 0, **{field_name: bad_value}),
            scen,
        )
    g, scen = base_invalid_case()
    tools = dict(g.samples[0].tool_versions)
    tools["dagmem"] = "0.2.0"
    add_case(
        "tool_version_drift",
        (RejectionCode.VERSION_DRIFT.value,),
        _mutate_sample(g, 0, tool_versions=tools),
        scen,
    )
    g, scen = base_invalid_case()
    tools = dict(g.samples[0].tool_versions)
    tools.pop("sure")
    add_case(
        "tool_version_missing",
        (RejectionCode.VERSION_DRIFT.value,),
        _mutate_sample(g, 0, tool_versions=tools),
        scen,
    )

    # --- 9. Cross-split contamination / shared writable memory -----------
    dev_gid, dev_scenario = dev_cases[0]
    gid, _ = next_train_case()
    g_dev = build_valid_group(
        identity=identity,
        group_id=dev_gid,
        scenario=dev_scenario,
        sample_prefix="dev",
    )
    add_case(
        "dev_split_false_declaration",
        (RejectionCode.CROSS_SPLIT_CONTAMINATION.value,),
        g_dev,  # samples declare split="train" but frozen assignment is dev
        dev_scenario,
    )
    blind_gid, blind_scenario = blind_cases[0]
    g_blind = build_valid_group(
        identity=identity,
        group_id=blind_gid,
        scenario=blind_scenario,
        sample_prefix="blind",
    )
    add_case(
        "blind_split_false_declaration",
        (RejectionCode.CROSS_SPLIT_CONTAMINATION.value,),
        g_blind,
        blind_scenario,
    )
    g, scen = base_invalid_case()
    add_case(
        "declared_split_dev_on_train_scenario",
        (RejectionCode.CROSS_SPLIT_CONTAMINATION.value,),
        _mutate_all_samples(g, split="dev"),
        scen,
    )
    g, scen = base_invalid_case()
    add_case(
        "unknown_scenario_id",
        (RejectionCode.CROSS_SPLIT_CONTAMINATION.value,),
        _mutate_all_samples(g, scenario_id="unknown_scenario_p61"),
        scen,
    )
    dev_family = dev_cases[1][1].family_id
    g, scen = base_invalid_case()
    add_case(
        "shared_family_id_from_dev",
        (RejectionCode.CROSS_SPLIT_CONTAMINATION.value,),
        _mutate_all_samples(g, family_id=dev_family),
        scen,
    )
    dev_source = dev_cases[2][1].raw_source_ids[0]
    g, scen = base_invalid_case()
    add_case(
        "shared_raw_source_id_from_dev",
        (RejectionCode.CROSS_SPLIT_CONTAMINATION.value,),
        _mutate_all_samples(g, raw_source_ids=(dev_source,)),
        scen,
    )
    dev_pair = dev_cases[3][1].pair_id
    g, scen = base_invalid_case()
    add_case(
        "shared_pair_id_from_dev",
        (RejectionCode.CROSS_SPLIT_CONTAMINATION.value,),
        _mutate_all_samples(g, pair_id=dev_pair),
        scen,
    )
    dev_group_for_leak = dev_cases[4][0]
    g, scen = base_invalid_case()
    group_leak = replace(
        _mutate_all_samples(g, group_id=dev_group_for_leak),
        group_id=dev_group_for_leak,
    )
    add_case(
        "group_id_from_dev",
        (RejectionCode.CROSS_SPLIT_CONTAMINATION.value,),
        group_leak,
        scen,
    )
    blind_source = blind_cases[1][1].raw_source_ids[0]
    g, scen = base_invalid_case()
    add_case(
        "shared_raw_source_id_from_blind",
        (RejectionCode.CROSS_SPLIT_CONTAMINATION.value,),
        _mutate_all_samples(g, raw_source_ids=(blind_source,)),
        scen,
    )
    g, scen = base_invalid_case()
    add_case(
        "shared_writable_memory_true",
        (RejectionCode.CROSS_SPLIT_CONTAMINATION.value,),
        _mutate_sample(g, 0, shared_writable_memory=True),
        scen,
    )
    g, scen = base_invalid_case()
    samples = list(g.samples)
    samples[1] = replace(samples[1], branch_id=samples[0].branch_id)
    add_case(
        "duplicate_branch_id_in_group",
        (RejectionCode.CROSS_SPLIT_CONTAMINATION.value,),
        replace(g, samples=tuple(samples)),
        scen,
    )
    g, scen = base_invalid_case()
    samples = list(g.samples)
    samples[1] = replace(samples[1], memory_store_id=samples[0].memory_store_id)
    add_case(
        "duplicate_memory_store_id_in_group",
        (RejectionCode.CROSS_SPLIT_CONTAMINATION.value,),
        replace(g, samples=tuple(samples)),
        scen,
    )
    g, scen = base_invalid_case()
    other_case_scenario = train_cases[min(cursor + 1, len(train_cases) - 1)][1]
    samples = list(g.samples)
    samples[1] = replace(samples[1], scenario_id=other_case_scenario.scenario_id)
    add_case(
        "group_mixed_scenario",
        (RejectionCode.CROSS_SPLIT_CONTAMINATION.value,),
        replace(g, samples=tuple(samples)),
        scen,
    )

    # --- Whole-group drop with multiple failing samples -------------------
    g, scen = base_invalid_case()
    comps = list(g.samples[0].reward_components)
    comps[0] = RewardComponent(name="stage1_strict_pass", value=float("nan"), weight=0.5)
    g = _with_reward(g, 0, tuple(comps), g.samples[0].final_reward)
    sample = g.samples[2]
    assert sample.token_stream is not None
    logprobs = list(sample.token_stream.behavior_logprobs)
    logprobs[SAMPLED_POSITIONS[0]] = 0.2
    g = _mutate_stream(g, 2, behavior_logprobs=tuple(logprobs))
    add_case(
        "multi_bad_sample_group",
        (
            RejectionCode.NAN_OR_NON_FINITE_REWARD.value,
            RejectionCode.MISSING_OR_ZERO_PADDED_LOGPROB.value,
        ),
        g,
        scen,
    )

    return {
        "valid_groups": valid_groups,
        "valid_specs": valid_specs,
        "illegal_groups": illegal_groups,
        "families": sorted(
            {
                spec["scenario"].family_id for spec in valid_specs
            }
            | {entry["family_id"] for entry in illegal_groups}
        ),
    }


def run_admission_suite(context: Mapping[str, Any], dataset: Mapping[str, Any]) -> dict[str, Any]:
    identity: ExpectedRunIdentity = context["identity"]
    config = AdmissionConfig.from_training_config(
        load_and_validate_training_config(),
        identity,
        split_assignment=context["assignment"],
        monitored_families=("monitored_family_with_zero_groups",),
    )
    gate = GroupAdmissionGate(config)
    valid_groups: list[RolloutGroup] = dataset["valid_groups"]
    illegal_entries: list[dict[str, Any]] = dataset["illegal_groups"]

    valid_decisions = [gate.evaluate_group(group) for group in valid_groups]
    illegal_decisions = [gate.evaluate_group(entry["group"]) for entry in illegal_entries]
    all_decisions = tuple(valid_decisions + illegal_decisions)

    # Build a combined report so family/reason counts cover the whole dataset.
    report = gate.evaluate_groups(list(valid_groups) + [e["group"] for e in illegal_entries])

    case_results: dict[str, Any] = {}
    illegal_passed = 0
    for entry, decision in zip(illegal_entries, illegal_decisions):
        expected = tuple(entry["expected_codes"])
        passed = (not decision.admitted) and all(
            code in decision.reason_codes for code in expected
        )
        if passed:
            illegal_passed += 1
        case_results[entry["case"]] = {
            "expected_reason_codes": list(expected),
            "group_id": entry["group"].group_id,
            "family_id": entry["family_id"],
            "admitted": decision.admitted,
            "reason_codes": list(decision.reason_codes),
            "failing_sample_ids": list(decision.failing_sample_ids),
            "dropped_sample_count": len(decision.dropped_sample_ids),
            "subcodes": sorted({reason.subcode for reason in decision.reasons}),
            "passed": passed,
        }

    valid_admitted = sum(1 for decision in valid_decisions if decision.admitted)
    genuine_zero_control = None
    for spec, decision in zip(dataset["valid_specs"], valid_decisions):
        if spec["genuine_zero"]:
            genuine_zero_control = {
                "group_id": spec["group_id"],
                "admitted": decision.admitted,
                "reason_codes": list(decision.reason_codes),
                "genuine_zero_logprob_admitted": decision.admitted,
            }
    multi_bad = case_results["multi_bad_sample_group"]
    multi_bad_decision = next(
        decision
        for entry, decision in zip(illegal_entries, illegal_decisions)
        if entry["case"] == "multi_bad_sample_group"
    )
    multi_bad_expected_failing = sorted(
        {multi_bad_decision.sample_ids[0], multi_bad_decision.sample_ids[2]}
    )

    per_class_counts: dict[str, int] = {}
    for entry, decision in zip(illegal_entries, illegal_decisions):
        for code in entry["expected_codes"]:
            per_class_counts[code] = per_class_counts.get(code, 0) + 1
    quarantined_per_class: dict[str, int] = {}
    for entry, decision in zip(illegal_entries, illegal_decisions):
        if decision.admitted:
            continue
        for code in entry["expected_codes"]:
            if code in decision.reason_codes:
                quarantined_per_class[code] = quarantined_per_class.get(code, 0) + 1

    checks = {
        "all_valid_groups_admitted": valid_admitted == len(valid_groups),
        "all_illegal_groups_quarantined": illegal_passed == len(illegal_entries),
        "illegal_total": len(illegal_entries),
        "illegal_passed": illegal_passed,
        "valid_total": len(valid_groups),
        "valid_admitted": valid_admitted,
        "genuine_zero_logprob_control": genuine_zero_control,
        "whole_group_drop_multi_bad": {
            "group_id": multi_bad["group_id"],
            "admitted": multi_bad["admitted"],
            "dropped_sample_count": multi_bad["dropped_sample_count"],
            "failing_sample_ids": multi_bad["failing_sample_ids"],
            "expected_failing_sample_ids": multi_bad_expected_failing,
            "passed": (
                not multi_bad["admitted"]
                and multi_bad["dropped_sample_count"] == 4
                and multi_bad["failing_sample_ids"] == multi_bad_expected_failing
                and set(multi_bad["reason_codes"])
                == {
                    RejectionCode.NAN_OR_NON_FINITE_REWARD.value,
                    RejectionCode.MISSING_OR_ZERO_PADDED_LOGPROB.value,
                }
            ),
        },
        "illegal_per_class": {
            code: {
                "cases": per_class_counts.get(code, 0),
                "quarantined_with_code": quarantined_per_class.get(code, 0),
                "passed": quarantined_per_class.get(code, 0)
                == per_class_counts.get(code, 0),
            }
            for code in sorted(per_class_counts)
        },
        "all_nine_classes_covered": sorted(per_class_counts)
        == sorted(code.value for code in RejectionCode),
        "zero_denominator_family_NA": (
            report.family_rejection_rates["monitored_family_with_zero_groups"][
                "rejection_rate"
            ]["is_na"]
            is True
            and report.family_rejection_rates["monitored_family_with_zero_groups"][
                "rejection_rate"
            ]["display"]
            == "NA"
        ),
        "case_results": case_results,
    }
    checks["passed"] = bool(
        checks["all_valid_groups_admitted"]
        and checks["all_illegal_groups_quarantined"]
        and checks["whole_group_drop_multi_bad"]["passed"]
        and checks["all_nine_classes_covered"]
        and checks["zero_denominator_family_NA"]
        and all(item["passed"] for item in checks["illegal_per_class"].values())
    )
    return {"config": config, "gate": gate, "report": report, "checks": checks}


# ---------------------------------------------------------------------------
# Lineage DAG + revocation simulation
# ---------------------------------------------------------------------------


def run_lineage_suite(
    context: Mapping[str, Any],
    admission_result: Mapping[str, Any],
    db_path: Path,
) -> dict[str, Any]:
    identity: ExpectedRunIdentity = context["identity"]
    config = admission_result["config"]
    report: AdmissionReport = admission_result["report"]
    valid_groups: list[RolloutGroup] = context["valid_groups"]

    store = TrainingLineageStore(db_path)
    store.record_admission_report(report)

    ev_specs = [
        ("ev_shared_1", "1", "evt-raw-shared-1", "materials", {"measurement": "shared-instrument-1"}),
        ("ev_clean_1", "1", "evt-raw-clean-1", "materials", {"measurement": "clean-1"}),
        ("ev_clean_2", "1", "evt-raw-clean-2", "software", {"check": "clean-2"}),
        ("ev_clean_3", "1", "evt-raw-clean-3", "materials", {"measurement": "clean-3"}),
        ("ev_clean_only", "1", "evt-raw-clean-only", "software", {"check": "clean-only"}),
    ]
    for evidence_id, version, raw_event_id, domain, payload in ev_specs:
        store.register_evidence(
            EvidenceNode(
                evidence_id=evidence_id,
                version=version,
                raw_event_id=raw_event_id,
                content_hash=canonical_hash(payload),
                domain=domain,
                status="active",
            )
        )

    g1, g2, g3, g4 = (group.group_id for group in valid_groups[:4])

    def register_trajectory(
        trajectory_id: str,
        group_id: str,
        scenario_id: str,
        family_id: str,
        evidence_ids: Sequence[str],
        raw_event_ids: Sequence[str],
        receipt_hashes: Sequence[str],
    ) -> None:
        store.register_trajectory(
            TrajectoryNode(
                trajectory_id=trajectory_id,
                group_id=group_id,
                scenario_id=scenario_id,
                family_id=family_id,
                evidence_ids=tuple(evidence_ids),
                raw_event_ids=tuple(raw_event_ids),
                receipt_hashes=tuple(receipt_hashes),
                policy_version=identity.policy_version,
            )
        )

    def scenario_family_for(group: RolloutGroup) -> tuple[str, str]:
        sample = group.samples[0]
        return sample.scenario_id, sample.family_id

    s1, f1 = scenario_family_for(valid_groups[0])
    s2, f2 = scenario_family_for(valid_groups[1])
    s3, f3 = scenario_family_for(valid_groups[2])
    s4, f4 = scenario_family_for(valid_groups[3])
    register_trajectory(
        "traj_step1",
        g1,
        s1,
        f1,
        ("ev_shared_1", "ev_clean_1"),
        ("evt-raw-shared-1", "evt-raw-clean-1"),
        (canonical_hash({"receipt": "step1"}),),
    )
    register_trajectory(
        "traj_step2",
        g2,
        s2,
        f2,
        ("ev_clean_2",),
        ("evt-raw-clean-2",),
        (canonical_hash({"receipt": "step2"}),),
    )
    register_trajectory(
        "traj_step3",
        g3,
        s3,
        f3,
        ("ev_clean_3",),
        ("evt-raw-clean-3",),
        (canonical_hash({"receipt": "step3"}),),
    )
    register_trajectory(
        "traj_clean",
        g4,
        s4,
        f4,
        ("ev_clean_only",),
        ("evt-raw-clean-only",),
        (canonical_hash({"receipt": "clean"}),),
    )

    config_digest = load_and_validate_training_config().digest
    lock_digest = canonical_hash(verify_training_stack_lock()["lock"])

    def register_batch(
        batch_id: str,
        step: int,
        group_ids: Sequence[str],
        trajectory_ids: Sequence[str],
    ) -> BatchNode:
        digest = compute_batch_digest(
            step=step,
            group_ids=group_ids,
            trajectory_ids=trajectory_ids,
            config_digest=config_digest,
            lock_digest=lock_digest,
        )
        return store.register_batch(
            BatchNode(
                batch_id=batch_id,
                step=step,
                group_ids=tuple(group_ids),
                trajectory_ids=tuple(trajectory_ids),
                batch_digest=digest,
                config_digest=config_digest,
                lock_digest=lock_digest,
            )
        )

    register_batch("batch_1", 1, (g1,), ("traj_step1",))
    register_batch("batch_2", 2, (g2,), ("traj_step2",))
    register_batch("batch_3", 3, (g3,), ("traj_step3",))
    register_batch("batch_clean", 1, (g4,), ("traj_clean",))

    def register_checkpoint(
        checkpoint_id: str,
        parent: str | None,
        batch_ids: Sequence[str],
        step: int,
        tag: str,
    ) -> CheckpointNode:
        return store.register_checkpoint(
            CheckpointNode(
                checkpoint_id=checkpoint_id,
                parent_checkpoint_id=parent,
                batch_ids=tuple(batch_ids),
                step=step,
                param_digest=canonical_hash({"checkpoint": tag, "model": identity.model_id}),
            )
        )

    register_checkpoint("base_ckpt", None, (), 0, "base")
    register_checkpoint("ckpt_step1", "base_ckpt", ("batch_1",), 1, "step1")
    register_checkpoint("ckpt_step2", "ckpt_step1", ("batch_2",), 2, "step2")
    register_checkpoint("ckpt_step3", "ckpt_step2", ("batch_3",), 3, "step3")
    register_checkpoint("ckpt_clean_branch", "base_ckpt", ("batch_clean",), 1, "clean")

    pre_release = {
        ckpt: store.evaluate_checkpoint_release(ckpt).to_dict()
        for ckpt in (
            "base_ckpt",
            "ckpt_step1",
            "ckpt_step2",
            "ckpt_step3",
            "ckpt_clean_branch",
        )
    }
    graph_before = store.export_graph()
    trace_step3_before = store.trace_checkpoint_to_raw_events("ckpt_step3")

    impact = store.revoke_evidence(
        "ev_shared_1",
        reason="upstream materials instrument report revised; old evidence revoked",
        revocation_event_id="rev_ev_shared_1_001",
    )
    repeat_impact = store.revoke_evidence(
        "ev_shared_1",
        reason="upstream materials instrument report revised; old evidence revoked",
        revocation_event_id="rev_ev_shared_1_001",
    )
    idempotent_repeat = repeat_impact.to_dict() == impact.to_dict()
    conflict_rejected = False
    conflict_error_code = None
    try:
        store.revoke_evidence(
            "ev_clean_1",
            reason="conflicting reuse of revocation_event_id",
            revocation_event_id="rev_ev_shared_1_001",
        )
    except ProtocolError as exc:
        conflict_rejected = True
        conflict_error_code = exc.code.value

    post_release = {
        ckpt: store.evaluate_checkpoint_release(ckpt).to_dict()
        for ckpt in (
            "base_ckpt",
            "ckpt_step1",
            "ckpt_step2",
            "ckpt_step3",
            "ckpt_clean_branch",
        )
    }
    clean_assert_ok = True
    try:
        store.assert_checkpoint_releasable("ckpt_clean_branch")
    except ProtocolError:
        clean_assert_ok = False
    blocked_assert_error_code = None
    try:
        store.assert_checkpoint_releasable("ckpt_step3")
    except ProtocolError as exc:
        blocked_assert_error_code = exc.code.value

    # Attempting to reuse frozen batch_1 in a new checkpoint must fail.
    reused_batch_rejected = False
    reused_batch_error_code = None
    try:
        register_checkpoint("ckpt_illegal_reuse", "ckpt_clean_branch", ("batch_1",), 4, "illegal")
    except ProtocolError as exc:
        reused_batch_rejected = True
        reused_batch_error_code = exc.code.value

    graph_after = store.export_graph()
    trace_step3_after = store.trace_checkpoint_to_raw_events("ckpt_step3")

    checks = {
        "pre_revocation_all_releasable": all(
            verdict["release_allowed"] for verdict in pre_release.values()
        ),
        "trace_step3_before_raw_events": trace_step3_before["raw_event_ids"],
        "trace_step3_contains_shared_raw_event": "evt-raw-shared-1"
        in trace_step3_before["raw_event_ids"],
        "impact_affected_batches_exact": list(impact.affected_batches) == ["batch_1"],
        "impact_affected_checkpoints_exact": list(impact.affected_checkpoints)
        == ["ckpt_step1", "ckpt_step2", "ckpt_step3"],
        "impact_affected_groups_exact": list(impact.affected_groups) == [g1],
        "impact_affected_trajectories_exact": list(impact.affected_trajectories)
        == ["traj_step1"],
        "impact_unaffected_batches_exact": list(impact.unaffected_batches)
        == ["batch_2", "batch_3", "batch_clean"],
        "impact_unaffected_checkpoints_exact": list(impact.unaffected_checkpoints)
        == ["base_ckpt", "ckpt_clean_branch"],
        "clean_retrain_base_exact": list(impact.clean_retrain_base_checkpoints)
        == ["base_ckpt"],
        "release_step1_blocked": post_release["ckpt_step1"]["status"] == "blocked"
        and post_release["ckpt_step1"]["error_code"]
        == ProtocolErrorCode.LINEAGE_TAINTED.value,
        "release_step2_blocked_transitive": post_release["ckpt_step2"]["status"] == "blocked"
        and post_release["ckpt_step2"]["error_code"]
        == ProtocolErrorCode.LINEAGE_TAINTED.value,
        "release_step3_blocked_transitive": post_release["ckpt_step3"]["status"] == "blocked"
        and post_release["ckpt_step3"]["error_code"]
        == ProtocolErrorCode.LINEAGE_TAINTED.value,
        "release_step1_recommends_base": post_release["ckpt_step1"][
            "recommended_clean_base_checkpoint"
        ]
        == "base_ckpt",
        "release_step3_recommends_base": post_release["ckpt_step3"][
            "recommended_clean_base_checkpoint"
        ]
        == "base_ckpt",
        "release_step3_provenance_back_to_shared_evidence": any(
            item.get("evidence_id") == "ev_shared_1"
            and item.get("raw_event_id") == "evt-raw-shared-1"
            for item in post_release["ckpt_step3"]["provenance"]
        ),
        "release_clean_branch_allowed": post_release["ckpt_clean_branch"][
            "release_allowed"
        ]
        is True
        and post_release["ckpt_clean_branch"]["status"] == "allowed"
        and post_release["ckpt_clean_branch"]["error_code"] is None,
        "release_base_allowed": post_release["base_ckpt"]["release_allowed"] is True,
        "assert_clean_releasable_ok": clean_assert_ok,
        "assert_step3_blocked_with_code": blocked_assert_error_code
        == ProtocolErrorCode.LINEAGE_TAINTED.value,
        "frozen_batch_reuse_rejected": reused_batch_rejected
        and reused_batch_error_code == ProtocolErrorCode.LINEAGE_BATCH_FROZEN.value,
        "revocation_idempotent_repeat": idempotent_repeat,
        "revocation_conflict_rejected": conflict_rejected
        and conflict_error_code == ProtocolErrorCode.LINEAGE_REVOCATION_CONFLICT.value,
        "frozen_batch_1_status": store.get_batch("batch_1").status == "frozen_revoked",
        "batch_2_remains_active": store.get_batch("batch_2").status == "active",
        "batch_3_remains_active": store.get_batch("batch_3").status == "active",
        "batch_clean_remains_active": store.get_batch("batch_clean").status == "active",
        "trace_step3_after_contains_shared_raw_event": "evt-raw-shared-1"
        in trace_step3_after["raw_event_ids"],
    }
    checks["passed"] = all(
        value is True
        for key, value in checks.items()
        if isinstance(value, bool)
    ) and checks["trace_step3_contains_shared_raw_event"] and checks[
        "trace_step3_after_contains_shared_raw_event"
    ]

    result = {
        "checks": checks,
        "revocation_impact": impact.to_dict(),
        "idempotent_repeat_same_impact": idempotent_repeat,
        "pre_release": pre_release,
        "post_release": post_release,
        "lineage_graph_after": graph_after,
        "lineage_graph_digest": graph_after["graph_digest"],
        "trace_step3_before": {
            "provenance_digest": trace_step3_before["provenance_digest"],
            "raw_event_ids": trace_step3_before["raw_event_ids"],
            "lineage_order": trace_step3_before["lineage_order"],
            "checkpoint_count": 1 + len(trace_step3_before["ancestor_checkpoints"]),
            "batch_ids": [b["batch_id"] for b in trace_step3_before["batches"]],
            "evidence_ids": [e["evidence_id"] for e in trace_step3_before["evidence_items"]],
        },
        "trace_step3_after": {
            "provenance_digest": trace_step3_after["provenance_digest"],
            "raw_event_ids": trace_step3_after["raw_event_ids"],
        },
        "tainted_step3_provenance": post_release["ckpt_step3"]["provenance"],
        "group_ids_used": {"g1": g1, "g2": g2, "g3": g3, "g4": g4},
        "db_path": str(db_path),
        "graph_before_digest": graph_before["graph_digest"],
        "graph_before": {
            "batches": [
                {"batch_id": b["batch_id"], "status": b["status"]}
                for b in graph_before["batches"]
            ],
            "checkpoints": [
                {"checkpoint_id": c["checkpoint_id"], "release_status": c["release_status"]}
                for c in graph_before["checkpoints"]
            ],
        },
    }
    store.close()
    return result


# ---------------------------------------------------------------------------
# Top-level audit runner
# ---------------------------------------------------------------------------


def run_p61_audit(out_dir: Path | str | None = None) -> dict[str, Any]:
    out_path = Path(out_dir) if out_dir is not None else None
    lock_verification = verify_training_stack_lock()
    loaded_config = load_and_validate_training_config()
    context = build_audit_context()
    dataset = build_admission_dataset(context)
    admission_result = run_admission_suite(context, dataset)
    report: AdmissionReport = admission_result["report"]

    context_with_groups = dict(context)
    context_with_groups["valid_groups"] = dataset["valid_groups"]

    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
        lineage_db = out_path / "lineage.sqlite3"
        if lineage_db.exists():
            lineage_db.unlink()
        for suffix in ("-wal", "-shm"):
            sidecar = Path(str(lineage_db) + suffix)
            if sidecar.exists():
                sidecar.unlink()
    else:
        tmp_dir = Path(tempfile.mkdtemp(prefix="recheck-p61-lineage-"))
        lineage_db = tmp_dir / "lineage.sqlite3"

    lineage_result = run_lineage_suite(context_with_groups, admission_result, lineage_db)
    lineage_result.pop("db_path", None)

    compatibility = check_installed_verifiers_compatibility()
    result = {
        "schema_version": "recheck.p61.audit.v1",
        "stack_lock_verification": lock_verification,
        "training_config": {
            "config_id": loaded_config.config_id,
            "digest": loaded_config.digest,
            "source_path": str(TRAINING_CONFIG_PATH.name),
            "data": loaded_config.data,
        },
        "installed_verifiers_compatibility": compatibility,
        "split_context": {
            "key_mode": context["assignment"].manifest.key_mode,
            "algorithm_version": context["assignment"].manifest.algorithm_version,
            "split_manifest_digest": context["assignment"].manifest.manifest_digest,
            "group_splits_counts": {
                split: sum(
                    1 for value in context["assignment"].group_splits.values() if value == split
                )
                for split in ("train", "dev", "blind")
            },
            "public_test_key_provider_used": True,
            "formal_key_used": False,
        },
        "expected_identity": context["identity"].to_dict(),
        "admission": {
            "report": report.to_dict(),
            "checks": admission_result["checks"],
        },
        "lineage": lineage_result,
    }
    result["all_gates_passed"] = bool(
        lock_verification.get("verified") is True
        and admission_result["checks"]["passed"] is True
        and lineage_result["checks"]["passed"] is True
    )

    if out_path is not None:
        # stack_lock.json
        stack_payload = dict(lock_verification)
        stack_payload["compatibility_evidence"] = {
            "inspected_read_only_on": "2026-12-16",
            "prime_rl_main_sha": result["stack_lock_verification"]["lock"]["prime_rl_commit"],
            "prime_rl_version": result["stack_lock_verification"]["lock"]["prime_rl_version"],
            "prime_rl_verifiers_requirement": result["stack_lock_verification"]["lock"][
                "prime_rl_verifiers_requirement"
            ],
            "prime_rl_verifiers_submodule_commit": result["stack_lock_verification"]["lock"][
                "prime_rl_verifiers_submodule_commit"
            ],
            "recheck_verifiers_pin": result["stack_lock_verification"]["lock"][
                "verifiers_commit"
            ],
            "verifiers_pin_descendant_of_submodule": result["stack_lock_verification"]["lock"][
                "verifiers_pin_descendant_of_submodule"
            ],
            "verifiers_pin_ahead_by_commits": 29,
            "verifiers_wheel_sha256": result["stack_lock_verification"]["lock"][
                "verifiers_wheel_sha256"
            ],
            "harbor_extra_pinned": result["stack_lock_verification"]["lock"][
                "harbor_extra_pinned"
            ],
            "prime_rl_python_requirement": result["stack_lock_verification"]["lock"][
                "prime_rl_python_requirement"
            ],
        }
        (out_path / "stack_lock.json").write_text(
            json.dumps(stack_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        # frozen config copy
        (out_path / "prime_rl_recheck_v1.toml").write_text(
            TRAINING_CONFIG_PATH.read_text(encoding="utf-8"), encoding="utf-8"
        )
        # admission_report.json
        admission_payload = report.to_dict()
        admission_payload["checks"] = admission_result["checks"]
        admission_payload["split_context"] = result["split_context"]
        admission_payload["expected_identity"] = result["expected_identity"]
        admission_payload["training_config_digest"] = loaded_config.digest
        admission_payload["stack_lock_verified"] = lock_verification.get("verified")
        (out_path / "admission_report.json").write_text(
            json.dumps(admission_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        # quarantine.jsonl (immutable)
        quarantine_path = out_path / "quarantine.jsonl"
        if quarantine_path.exists():
            quarantine_path.unlink()
        quarantine_meta = write_quarantine_jsonl(quarantine_path, report, overwrite=True)
        # admitted batch manifest
        admitted_manifest = write_admitted_batch_manifest(
            out_path / "admitted_batch_manifest.json",
            report,
            batch_id="admitted_clean_batch_p61",
            config_digest=loaded_config.digest,
            lock_digest=canonical_hash(lock_verification["lock"]),
            overwrite=True,
        )
        result["quarantine_log"] = {
            k: v for k, v in quarantine_meta.items() if k != "path"
        }
        result["admitted_batch_manifest_digest"] = admitted_manifest["batch_digest"]
        # lineage graph
        (out_path / "lineage_graph.json").write_text(
            json.dumps(
                lineage_result["lineage_graph_after"],
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        # revocation impact
        revocation_payload = {
            "schema_version": "recheck.training.revocation_impact_report.v1",
            "impact": lineage_result["revocation_impact"],
            "idempotent_repeat_same_impact": lineage_result["idempotent_repeat_same_impact"],
            "post_release": lineage_result["post_release"],
            "tainted_step3_provenance": lineage_result["tainted_step3_provenance"],
            "trace_step3_before": lineage_result["trace_step3_before"],
            "trace_step3_after": lineage_result["trace_step3_after"],
            "checks": lineage_result["checks"],
        }
        (out_path / "revocation_impact.json").write_text(
            json.dumps(
                revocation_payload, indent=2, sort_keys=True, ensure_ascii=False
            )
            + "\n",
            encoding="utf-8",
        )
        # Cleanup SQLite DB? Keep? Evidence artifact list doesn't include SQLite;
        # remove DB/WAL sidecars after export to avoid unneeded artifacts.
        for suffix in ("", "-wal", "-shm"):
            candidate = Path(str(lineage_db) + suffix)
            if candidate.exists():
                candidate.unlink()
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the P6.1 audit suite")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    result = run_p61_audit(args.out_dir)
    summary = {
        "all_gates_passed": result["all_gates_passed"],
        "admission_passed": result["admission"]["checks"]["passed"],
        "admitted_groups": result["admission"]["report"]["admitted_groups"],
        "rejected_groups": result["admission"]["report"]["rejected_groups"],
        "lineage_passed": result["lineage"]["checks"]["passed"],
    }
    print(json.dumps(summary, sort_keys=True))
    return 0 if result["all_gates_passed"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
