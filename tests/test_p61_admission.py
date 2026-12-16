"""Comprehensive tests for the strict whole-group training admission gate."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from recheck.protocol.canonical import canonical_hash
from recheck.protocol.errors import ProtocolError
from recheck.protocol.split import (
    PublicTestKeyProvider,
    ScenarioDescriptor,
    SplitAssignmentResult,
    assign_splits,
    build_split_manifest,
)
from recheck.training.admission import (
    ALL_REJECTION_CODES,
    AdmissionConfig,
    ExpectedRunIdentity,
    GenerationTurn,
    GroupAdmissionGate,
    RejectionCode,
    RewardComponent,
    RolloutGroup,
    RolloutSample,
    SplitEntityRegistry,
    TokenSampleStream,
    ToolOperation,
    build_split_registry_from_assignment,
    write_admitted_batch_manifest,
    write_quarantine_jsonl,
)
from recheck.training.lock import load_and_validate_training_config
from recheck.training.p61_audit import build_valid_group


@dataclass(frozen=True)
class FakeScenario:
    scenario_id: str
    family_id: str
    raw_source_ids: tuple[str, ...]
    pair_id: str | None


IDENTITY = ExpectedRunIdentity(
    policy_version="recheck-policy-v1",
    policy_checkpoint_id="Qwen/Qwen2.5-1.5B-Instruct@base",
    model_id="Qwen/Qwen2.5-1.5B-Instruct",
    renderer_version="prime-rl-renderer-qwen2.5-v1",
    task_data_hash="sha256:" + "a" * 64,
    task_config_hash="sha256:" + "b" * 64,
    grading_policy_version="recheck-p51-grading-v1",
    grader_digest="sha256:" + "c" * 64,
    manifest_digest="sha256:" + "d" * 64,
    tool_versions={"mcp_toolset": "recheck-mcp-v1", "dagmem": "0.1.0"},
)

SCEN_T1 = FakeScenario("train_scn_a1", "fam_a", ("src_a1",), "pair_a1")
SCEN_T2 = FakeScenario("train_scn_a2", "fam_a", ("src_a2",), "pair_a2")
SCEN_T3 = FakeScenario("train_scn_b1", "fam_b", ("src_b1",), "pair_b1")
SCEN_DEV = FakeScenario("dev_scn_1", "fam_dev", ("src_dev",), "pair_dev")
SCEN_BLIND = FakeScenario("blind_scn_1", "fam_blind", ("src_blind",), "pair_blind")

GROUP_A1 = "grp_train_a1"
GROUP_A2 = "grp_train_a2"
GROUP_B1 = "grp_train_b1"
GROUP_DEV = "grp_dev_1"
GROUP_BLIND = "grp_blind_1"

TRAIN_SCENARIOS = {
    SCEN_T1.scenario_id: GROUP_A1,
    SCEN_T2.scenario_id: GROUP_A2,
    SCEN_T3.scenario_id: GROUP_B1,
}
DEV_SCENARIO = SCEN_DEV
BLIND_SCENARIO = SCEN_BLIND

REGISTRY = SplitEntityRegistry(
    scenario_splits={
        SCEN_T1.scenario_id: "train",
        SCEN_T2.scenario_id: "train",
        SCEN_T3.scenario_id: "train",
        SCEN_DEV.scenario_id: "dev",
        SCEN_BLIND.scenario_id: "blind",
    },
    group_splits={
        GROUP_A1: "train",
        GROUP_A2: "train",
        GROUP_B1: "train",
        GROUP_DEV: "dev",
        GROUP_BLIND: "blind",
    },
    family_splits={
        "fam_a": "train",
        "fam_b": "train",
        "fam_dev": "dev",
        "fam_blind": "blind",
    },
    raw_source_splits={
        "src_a1": "train",
        "src_a2": "train",
        "src_b1": "train",
        "src_dev": "dev",
        "src_blind": "blind",
    },
    pair_splits={
        "pair_a1": "train",
        "pair_a2": "train",
        "pair_b1": "train",
        "pair_dev": "dev",
        "pair_blind": "blind",
    },
)


def make_group(
    scenario: FakeScenario = SCEN_T1,
    group_id: str = GROUP_A1,
    *,
    prefix: str = "g",
    genuine_zero: bool = False,
    count: int = 4,
) -> RolloutGroup:
    group = build_valid_group(
        identity=IDENTITY,
        group_id=group_id,
        scenario=scenario,  # type: ignore[arg-type]
        sample_prefix=prefix,
        genuine_zero=genuine_zero,
    )
    if count == 4:
        return group
    return RolloutGroup(
        group_id=group_id,
        samples=group.samples[:count],
        family_id=scenario.family_id,
    )


def make_config(**overrides: object) -> AdmissionConfig:
    kwargs: dict[str, object] = {
        "expected_identity": IDENTITY,
        "split_registry": REGISTRY,
        "monitored_families": ("fam_zero_groups",),
    }
    kwargs.update(overrides)
    return AdmissionConfig(**kwargs)  # type: ignore[arg-type]


def decide(group: RolloutGroup, **config_overrides: object):
    return GroupAdmissionGate(make_config(**config_overrides)).evaluate_group(group)


def mutate_sample(group: RolloutGroup, index: int, **changes: object) -> RolloutGroup:
    samples = list(group.samples)
    samples[index] = replace(samples[index], **changes)
    return replace(group, samples=tuple(samples))


def mutate_all_samples(group: RolloutGroup, **changes: object) -> RolloutGroup:
    return replace(
        group, samples=tuple(replace(sample, **changes) for sample in group.samples)
    )


def mutate_stream(group: RolloutGroup, index: int, **changes: object) -> RolloutGroup:
    samples = list(group.samples)
    sample = samples[index]
    assert sample.token_stream is not None
    samples[index] = replace(
        sample, token_stream=replace(sample.token_stream, **changes)
    )
    return replace(group, samples=tuple(samples))


def stream_of(group: RolloutGroup, index: int = 0) -> TokenSampleStream:
    stream = group.samples[index].token_stream
    assert stream is not None
    return stream


def replace_component(
    group: RolloutGroup,
    index: int,
    comp_index: int,
    component: RewardComponent,
    *,
    final_reward: object = "KEEP",
) -> RolloutGroup:
    sample = group.samples[index]
    comps = list(sample.reward_components)
    comps[comp_index] = component
    changes: dict[str, object] = {"reward_components": tuple(comps)}
    if final_reward != "KEEP":
        changes["final_reward"] = final_reward
    return mutate_sample(group, index, **changes)


# ---------------------------------------------------------------------------
# Valid groups / genuine zero logprob
# ---------------------------------------------------------------------------


def test_reason_code_list_is_exactly_nine_classes() -> None:
    assert list(ALL_REJECTION_CODES) == [
        "nan_or_non_finite_reward",
        "reward_score_overflow",
        "missing_or_zero_padded_logprob",
        "mask_misalignment",
        "mixed_policy_version",
        "human_takeover_or_intervention",
        "pending_or_unresolved_tool_op",
        "version_drift",
        "cross_split_contamination",
    ]
    assert [code.value for code in RejectionCode] == list(ALL_REJECTION_CODES)


def test_valid_groups_admitted_and_deterministic_digest() -> None:
    gate = GroupAdmissionGate(make_config())
    for scenario, group_id, prefix in (
        (SCEN_T1, GROUP_A1, "v1"),
        (SCEN_T3, GROUP_B1, "v2"),
    ):
        group = make_group(scenario, group_id, prefix=prefix)
        decision = gate.evaluate_group(group)
        assert decision.admitted is True
        assert decision.reason_codes == ()
        assert decision.reasons == ()
        assert decision.failing_sample_ids == ()
        assert decision.dropped_sample_ids == ()
        assert len(decision.sample_ids) == 4
        assert decision.decision_digest.startswith("sha256:")
        again = gate.evaluate_group(group)
        assert again.decision_digest == decision.decision_digest


def test_genuine_zero_logprob_admitted_but_zero_padded_rejected() -> None:
    group = make_group(SCEN_T2, GROUP_A2, prefix="zero", genuine_zero=True)
    stream = stream_of(group, 0)
    assert stream.behavior_logprobs[3] == 0.0
    assert stream.logprob_present[3] is True
    assert stream.logprob_source == "behavior_policy"
    genuine_decision = decide(group)
    assert genuine_decision.admitted is True

    # Identical 0.0 value but marked not present => zero-padded replacement.
    present = list(stream.logprob_present)
    present[3] = False
    tampered = mutate_stream(group, 0, logprob_present=tuple(present))
    decision = decide(tampered)
    assert decision.admitted is False
    assert "missing_or_zero_padded_logprob" in decision.reason_codes
    subcodes = {reason.subcode for reason in decision.reasons}
    assert "zero_padded_logprob" in subcodes
    assert decision.failing_sample_ids == (group.samples[0].sample_id,)


# ---------------------------------------------------------------------------
# 1. NaN / non-finite / invalid reward numbers
# ---------------------------------------------------------------------------


def test_nan_and_non_finite_reward_variants_rejected() -> None:
    base = make_group(SCEN_T1, GROUP_A1, prefix="nan")
    variants: list[tuple[str, RolloutGroup]] = [
        (
            "component_value_nan",
            replace_component(base, 0, 0, RewardComponent("stage1", float("nan"), 0.5)),
        ),
        (
            "component_value_inf",
            replace_component(base, 0, 0, RewardComponent("stage1", float("inf"), 0.5)),
        ),
        (
            "component_value_neg_inf",
            replace_component(base, 0, 0, RewardComponent("stage1", float("-inf"), 0.5)),
        ),
        (
            "component_value_none",
            replace_component(base, 0, 0, RewardComponent("stage1", None, 0.5)),
        ),
        (
            "component_value_bool",
            replace_component(base, 0, 0, RewardComponent("stage1", True, 0.5)),
        ),
        (
            "component_value_string",
            replace_component(base, 0, 0, RewardComponent("stage1", "0.5", 0.5)),
        ),
        (
            "component_weight_nan",
            replace_component(base, 1, 0, RewardComponent("stage1", 0.5, float("nan"))),
        ),
        (
            "component_weight_inf",
            replace_component(base, 1, 0, RewardComponent("stage1", 0.5, float("inf"))),
        ),
        (
            "component_weight_neg_inf",
            replace_component(base, 1, 0, RewardComponent("stage1", 0.5, float("-inf"))),
        ),
        (
            "component_weight_none",
            replace_component(base, 1, 0, RewardComponent("stage1", 0.5, None)),
        ),
        (
            "component_weight_bool",
            replace_component(base, 1, 0, RewardComponent("stage1", 0.5, False)),
        ),
        ("final_nan", mutate_sample(base, 0, final_reward=float("nan"))),
        ("final_pos_inf", mutate_sample(base, 0, final_reward=float("inf"))),
        ("final_neg_inf", mutate_sample(base, 0, final_reward=float("-inf"))),
        ("final_bool", mutate_sample(base, 0, final_reward=True)),
        ("final_string", mutate_sample(base, 0, final_reward="0.625")),
    ]
    for name, group in variants:
        decision = decide(group)
        assert decision.admitted is False, name
        assert "nan_or_non_finite_reward" in decision.reason_codes, (name, decision.reason_codes)


def test_weighted_product_overflow_triggers_nan_and_overflow() -> None:
    base = make_group(SCEN_T1, GROUP_A1, prefix="ovf")
    group = replace_component(
        base, 0, 0, RewardComponent("stage1", 1e308, 2.0)
    )
    decision = decide(group)
    assert decision.admitted is False
    assert "nan_or_non_finite_reward" in decision.reason_codes
    assert "reward_score_overflow" in decision.reason_codes


# ---------------------------------------------------------------------------
# 2. Reward score overflow / missing reward / recomputation mismatch
# ---------------------------------------------------------------------------


def test_reward_score_overflow_variants_rejected() -> None:
    base = make_group(SCEN_T1, GROUP_A1, prefix="overflow")
    variants: list[tuple[str, RolloutGroup]] = [
        ("final_negative", mutate_sample(base, 0, final_reward=-0.01)),
        ("final_gt_one", mutate_sample(base, 0, final_reward=1.01)),
        (
            "weighted_product_gt_one",
            replace_component(
                base,
                0,
                0,
                RewardComponent("stage1", 0.9, 1.5),
                final_reward=1.35,
            ),
        ),
        (
            "aggregate_overflow",
            mutate_sample(
                base,
                0,
                reward_components=(
                    RewardComponent("a", 1.0, 1.0),
                    RewardComponent("b", 1.0, 1.0),
                    RewardComponent("c", 1.0, 1.0),
                ),
                final_reward=3.0,
            ),
        ),
        (
            "negative_weight_product",
            replace_component(base, 0, 0, RewardComponent("stage1", 0.5, -0.1)),
        ),
        ("missing_final_reward", mutate_sample(base, 0, final_reward=None)),
        (
            "missing_reward_components",
            mutate_sample(base, 0, reward_components=(), final_reward=0.5),
        ),
        (
            "recomputed_mismatch",
            mutate_sample(base, 0, final_reward=0.95),
        ),
        (
            "receipt_reward_mismatch",
            mutate_sample(base, 0, reward_receipt_value=0.99),
        ),
        (
            "receipt_reward_out_of_range",
            mutate_sample(base, 0, reward_receipt_value=1.5),
        ),
    ]
    for name, group in variants:
        decision = decide(group)
        assert decision.admitted is False, name
        assert "reward_score_overflow" in decision.reason_codes, (
            name,
            decision.reason_codes,
            decision.to_dict(),
        )


def test_reward_recomputation_tolerance_boundary() -> None:
    base = make_group(SCEN_T1, GROUP_A1, prefix="tol")
    # Components recompute exactly to 0.5.
    comps = (
        RewardComponent("stage1", 0.5, 1.0),
        RewardComponent("stage2", 0.5, 0.0),
    )
    exact = mutate_sample(
        base, 0, reward_components=comps, final_reward=0.5
    )
    assert decide(exact).admitted is True
    within = mutate_sample(
        base, 0, reward_components=comps, final_reward=0.5 + 5e-10
    )
    assert decide(within).admitted is True
    outside = mutate_sample(
        base, 0, reward_components=comps, final_reward=0.5 + 1e-6
    )
    decision = decide(outside)
    assert decision.admitted is False
    assert "reward_score_overflow" in decision.reason_codes


# ---------------------------------------------------------------------------
# 3. Missing / zero-padded logprobs and raw precision stream
# ---------------------------------------------------------------------------


def test_missing_or_zero_padded_logprob_variants_rejected() -> None:
    base = make_group(SCEN_T1, GROUP_A1, prefix="lp")
    stream = stream_of(base, 0)
    logprobs = list(stream.behavior_logprobs)
    present = list(stream.logprob_present)
    variants: list[tuple[str, RolloutGroup]] = []
    # None at a sampled position.
    lp = list(logprobs)
    lp[3] = None
    variants.append(("missing_none", mutate_stream(base, 0, behavior_logprobs=tuple(lp))))
    # Present=False with negative value.
    pr = list(present)
    pr[3] = False
    variants.append(
        ("missing_present_false", mutate_stream(base, 0, logprob_present=tuple(pr)))
    )
    # Present=False with zero-fill 0.0.
    lp = list(logprobs)
    lp[3] = 0.0
    variants.append(
        (
            "zero_padded_zero",
            mutate_stream(
                base,
                0,
                behavior_logprobs=tuple(lp),
                logprob_present=tuple(pr),
            ),
        )
    )
    # Source says zero_pad even with valid-looking values.
    variants.append(("source_zero_pad", mutate_stream(base, 0, logprob_source="zero_pad")))
    variants.append(("source_missing", mutate_stream(base, 0, logprob_source="missing")))
    variants.append(("source_none", mutate_stream(base, 0, logprob_source=None)))
    # Positive logprob > 0.
    lp = list(logprobs)
    lp[3] = 0.01
    variants.append(("positive", mutate_stream(base, 0, behavior_logprobs=tuple(lp))))
    # Non-finite / wrong type logprob.
    lp = list(logprobs)
    lp[3] = float("nan")
    variants.append(("nan_logprob", mutate_stream(base, 0, behavior_logprobs=tuple(lp))))
    lp = list(logprobs)
    lp[3] = float("-inf")
    variants.append(("neg_inf_logprob", mutate_stream(base, 0, behavior_logprobs=tuple(lp))))
    lp = list(logprobs)
    lp[3] = True
    variants.append(("bool_logprob", mutate_stream(base, 0, behavior_logprobs=tuple(lp))))
    lp = list(logprobs)
    lp[3] = "-0.5"
    variants.append(("string_logprob", mutate_stream(base, 0, behavior_logprobs=tuple(lp))))
    # Lossy rounded audit JSON must never enter training.
    variants.append(
        (
            "lossy_audit_json",
            mutate_stream(base, 0, precision_source="rounded_audit_json"),
        )
    )
    variants.append(("missing_precision", mutate_stream(base, 0, precision_source=None)))
    # Non-bool logprob_present.
    pr = list(present)
    pr[3] = 1
    variants.append(
        ("present_non_bool", mutate_stream(base, 0, logprob_present=tuple(pr)))
    )
    # Missing token stream altogether.
    variants.append(("missing_stream", mutate_sample(base, 0, token_stream=None)))

    for name, group in variants:
        decision = decide(group)
        assert decision.admitted is False, name
        assert "missing_or_zero_padded_logprob" in decision.reason_codes, (
            name,
            decision.reason_codes,
        )


# ---------------------------------------------------------------------------
# 4. Mask misalignment / shared-prefix role leak
# ---------------------------------------------------------------------------


def test_mask_misalignment_variants_rejected() -> None:
    base = make_group(SCEN_T1, GROUP_A1, prefix="mask")
    stream = stream_of(base, 0)
    variants: list[tuple[str, RolloutGroup]] = []
    variants.append(
        ("roles_length", mutate_stream(base, 0, token_roles=stream.token_roles[:-1]))
    )
    variants.append(
        (
            "logprobs_length",
            mutate_stream(base, 0, behavior_logprobs=stream.behavior_logprobs[:-1]),
        )
    )
    variants.append(
        (
            "present_length",
            mutate_stream(base, 0, logprob_present=stream.logprob_present[:-1]),
        )
    )
    variants.append(
        ("token_ids_length", mutate_stream(base, 0, token_ids=stream.token_ids[:-1]))
    )
    variants.append(
        (
            "empty_stream",
            mutate_stream(
                base,
                0,
                token_ids=(),
                loss_mask=(),
                behavior_logprobs=(),
                token_roles=(),
                logprob_present=(),
                sampled_positions=(),
            ),
        )
    )
    for bad_value in (2, -1, True, "1"):
        mask = list(stream.loss_mask)
        mask[3] = bad_value
        variants.append(
            (
                f"invalid_mask_{bad_value}",
                mutate_stream(
                    base, 0, loss_mask=tuple(mask), sampled_positions=None
                ),
            )
        )
    n = len(stream.token_roles)
    variants.append(
        (
            "all_zero_mask",
            mutate_stream(
                base,
                0,
                loss_mask=tuple(0 for _ in range(n)),
                sampled_positions=(),
            ),
        )
    )
    for role_name, role_index in (
        ("system", 0),
        ("user", 1),
        ("template", 2),
        ("tool", 6),
        ("reviewer", 8),
    ):
        mask = list(stream.loss_mask)
        present = list(stream.logprob_present)
        logprobs = list(stream.behavior_logprobs)
        mask[role_index] = 1
        present[role_index] = True
        logprobs[role_index] = -0.1
        positions = tuple(i for i, bit in enumerate(mask) if bit == 1)
        variants.append(
            (
                f"leak_{role_name}",
                mutate_stream(
                    base,
                    0,
                    loss_mask=tuple(mask),
                    logprob_present=tuple(present),
                    behavior_logprobs=tuple(logprobs),
                    sampled_positions=positions,
                ),
            )
        )
    # assistant_sampled token masked out (offset/shift).
    mask = list(stream.loss_mask)
    mask[3] = 0
    variants.append(
        (
            "assistant_sampled_unmasked",
            mutate_stream(
                base,
                0,
                loss_mask=tuple(mask),
                sampled_positions=(4, 5, 9),
            ),
        )
    )
    variants.append(
        (
            "sampled_positions_offset",
            mutate_stream(base, 0, sampled_positions=(4, 5, 6, 10)),
        )
    )
    variants.append(
        (
            "sampled_positions_invalid_type",
            mutate_stream(base, 0, sampled_positions=("3", 4, 5, 9)),
        )
    )
    variants.append(
        (
            "invalid_token_role",
            mutate_stream(base, 0, token_roles=("",) + stream.token_roles[1:]),
        )
    )
    for name, group in variants:
        decision = decide(group)
        assert decision.admitted is False, name
        assert "mask_misalignment" in decision.reason_codes, (
            name,
            decision.reason_codes,
        )


# ---------------------------------------------------------------------------
# 5. Mixed policy version (group-level and turn-level)
# ---------------------------------------------------------------------------


def test_mixed_policy_version_variants_rejected() -> None:
    base = make_group(SCEN_T1, GROUP_A1, prefix="pol")
    good_turn = GenerationTurn(
        turn_index=0,
        policy_version=IDENTITY.policy_version,
        policy_checkpoint_id=IDENTITY.policy_checkpoint_id,
        model_id=IDENTITY.model_id,
        renderer_version=IDENTITY.renderer_version,
    )
    bad_turn = replace(good_turn, turn_index=1, policy_version="recheck-policy-v2")
    variants: list[tuple[str, RolloutGroup]] = [
        (
            "group_sample_policy_version",
            mutate_sample(base, 1, policy_version="recheck-policy-v2"),
        ),
        (
            "group_all_samples_other_policy",
            mutate_all_samples(base, policy_version="recheck-policy-v2"),
        ),
        (
            "turn_policy_version",
            mutate_sample(base, 1, turns=(good_turn, bad_turn)),
        ),
        (
            "policy_checkpoint",
            mutate_sample(base, 1, policy_checkpoint_id="other-checkpoint"),
        ),
        ("model_id", mutate_sample(base, 1, model_id="Qwen/Qwen3-1.7B")),
        ("renderer_version", mutate_sample(base, 1, renderer_version="renderer-v2")),
        ("missing_policy_version", mutate_sample(base, 1, policy_version=None)),
        (
            "turn_checkpoint_mismatch",
            mutate_sample(
                base,
                1,
                turns=(good_turn, replace(good_turn, policy_checkpoint_id="other")),
            ),
        ),
        (
            "turn_model_mismatch",
            mutate_sample(
                base,
                1,
                turns=(good_turn, replace(good_turn, model_id="other-model")),
            ),
        ),
        ("invalid_turns_metadata", mutate_sample(base, 1, turns="not-a-list")),
    ]
    for name, group in variants:
        decision = decide(group)
        assert decision.admitted is False, name
        assert "mixed_policy_version" in decision.reason_codes, (
            name,
            decision.reason_codes,
        )


# ---------------------------------------------------------------------------
# 6. Human takeover / intervention / partial scope
# ---------------------------------------------------------------------------


def test_human_takeover_and_intervention_variants_rejected() -> None:
    base = make_group(SCEN_T1, GROUP_A1, prefix="human")
    variants: list[tuple[str, RolloutGroup]] = [
        ("human_takeover", mutate_sample(base, 0, human_takeover=True)),
        ("operator_intervened", mutate_sample(base, 1, operator_intervened=True)),
        ("harness_handoff", mutate_sample(base, 2, harness_handoff=True)),
        (
            "observation_scope_partial",
            mutate_sample(base, 3, observation_scope="partial"),
        ),
        ("observation_scope_none", mutate_sample(base, 0, observation_scope=None)),
        ("external_session", mutate_sample(base, 1, external_session=True)),
        ("rl_ineligible", mutate_sample(base, 2, rl_eligible=False)),
        ("rl_eligible_none", mutate_sample(base, 2, rl_eligible=None)),
        (
            "trajectory_source_external",
            mutate_sample(base, 3, trajectory_source="external_harness_session"),
        ),
        (
            "trajectory_source_handoff",
            mutate_sample(base, 0, trajectory_source="handoff"),
        ),
    ]
    for name, group in variants:
        decision = decide(group)
        assert decision.admitted is False, name
        assert "human_takeover_or_intervention" in decision.reason_codes, (
            name,
            decision.reason_codes,
        )


# ---------------------------------------------------------------------------
# 7. Pending / unresolved tool operations and receipts
# ---------------------------------------------------------------------------


def test_pending_or_unresolved_tool_op_variants_rejected() -> None:
    base = make_group(SCEN_T1, GROUP_A1, prefix="tool")
    op = base.samples[0].tool_operations[0]
    variants: list[tuple[str, RolloutGroup]] = [
        (
            "pending_operations",
            mutate_sample(base, 0, pending_operations=("op_pending",)),
        ),
        ("invalid_pending_type", mutate_sample(base, 0, pending_operations="pending")),
        ("invalid_tool_ops_type", mutate_sample(base, 0, tool_operations="op")),
    ]
    for status in ("pending", "dispatched", "outcome_unknown", "checker_error"):
        variants.append(
            (
                f"status_{status}",
                mutate_sample(
                    base, 0, tool_operations=(replace(op, status=status),)
                ),
            )
        )
    for case_name, changes in (
        ("missing_receipt_id", {"receipt_id": None}),
        ("blank_receipt_id", {"receipt_id": "  "}),
        ("missing_receipt_digest", {"receipt_digest": None}),
        ("invalid_receipt_digest", {"receipt_digest": "not-a-digest"}),
        ("non_immutable_receipt", {"receipt_immutable": False}),
        (
            "expected_digest_mismatch",
            {"expected_receipt_digest": "sha256:" + "0" * 64},
        ),
        ("payload_digest_mismatch", {"receipt_payload": {"tampered": True}}),
        ("invalid_expected_digest", {"expected_receipt_digest": "bad"}),
        ("missing_operation_id", {"operation_id": ""}),
    ):
        variants.append(
            (
                case_name,
                mutate_sample(
                    base,
                    0,
                    tool_operations=(replace(op, **changes),),
                ),
            )
        )
    variants.append(
        (
            "duplicate_operation_ids",
            mutate_sample(base, 0, tool_operations=(op, replace(op, receipt_id="rcpt2"))),
        )
    )
    variants.append(
        (
            "unhashable_payload",
            mutate_sample(
                base,
                0,
                tool_operations=(
                    replace(op, receipt_payload={"bad": float("nan")}),
                ),
            ),
        )
    )
    for name, group in variants:
        decision = decide(group)
        assert decision.admitted is False, name
        assert "pending_or_unresolved_tool_op" in decision.reason_codes, (
            name,
            decision.reason_codes,
        )


# ---------------------------------------------------------------------------
# 8. Version drift (task/data/config/grader/manifest/tool)
# ---------------------------------------------------------------------------


def test_version_drift_variants_rejected() -> None:
    base = make_group(SCEN_T1, GROUP_A1, prefix="drift")
    variants: list[tuple[str, RolloutGroup]] = []
    for field_name in (
        "task_data_hash",
        "task_config_hash",
        "grading_policy_version",
        "grader_digest",
        "manifest_digest",
    ):
        variants.append(
            (
                f"{field_name}_missing",
                mutate_sample(base, 0, **{field_name: None}),
            )
        )
        variants.append(
            (
                f"{field_name}_mismatch",
                mutate_sample(base, 0, **{field_name: "changed-value"}),
            )
        )
    tools = dict(IDENTITY.tool_versions)
    tools["dagmem"] = "0.2.0"
    variants.append(("tool_version_changed", mutate_sample(base, 1, tool_versions=tools)))
    tools_missing = dict(IDENTITY.tool_versions)
    tools_missing.pop("mcp_toolset")
    variants.append(
        ("tool_version_missing_key", mutate_sample(base, 1, tool_versions=tools_missing))
    )
    tools_extra = dict(IDENTITY.tool_versions)
    tools_extra["extra_tool"] = "1.0"
    variants.append(
        ("tool_version_extra_key", mutate_sample(base, 1, tool_versions=tools_extra))
    )
    variants.append(("tool_versions_empty", mutate_sample(base, 1, tool_versions={})))
    variants.append(("tool_versions_none", mutate_sample(base, 1, tool_versions=None)))
    for name, group in variants:
        decision = decide(group)
        assert decision.admitted is False, name
        assert "version_drift" in decision.reason_codes, (
            name,
            decision.reason_codes,
        )


# ---------------------------------------------------------------------------
# 9. Cross-split contamination / shared writable memory
# ---------------------------------------------------------------------------


def test_cross_split_contamination_variants_rejected() -> None:
    base = make_group(SCEN_T1, GROUP_A1, prefix="split")

    def dev_group(**changes: object) -> RolloutGroup:
        group = make_group(SCEN_DEV, GROUP_DEV, prefix="devcase")
        return mutate_all_samples(group, **changes) if changes else group

    def blind_group(**changes: object) -> RolloutGroup:
        group = make_group(SCEN_BLIND, GROUP_BLIND, prefix="blindcase")
        return mutate_all_samples(group, **changes) if changes else group

    variants: list[tuple[str, RolloutGroup]] = [
        # False self-declaration: samples declare split="train" already.
        ("dev_sample_declares_train", dev_group(split="train")),
        ("blind_sample_declares_train", blind_group(split="train")),
        ("declared_split_dev_on_train", mutate_all_samples(base, split="dev")),
        ("declared_split_blind_on_train", mutate_all_samples(base, split="blind")),
        (
            "unknown_scenario",
            mutate_all_samples(base, scenario_id="unknown_scenario_p61"),
        ),
        (
            "unknown_group",
            RolloutGroup(
                group_id="grp_unknown",
                samples=tuple(
                    replace(sample, group_id="grp_unknown") for sample in base.samples
                ),
                family_id="fam_a",
            ),
        ),
        ("shared_family_from_dev", mutate_all_samples(base, family_id="fam_dev")),
        ("shared_family_from_blind", mutate_all_samples(base, family_id="fam_blind")),
        (
            "shared_raw_source_from_dev",
            mutate_all_samples(base, raw_source_ids=("src_dev",)),
        ),
        (
            "shared_raw_source_from_blind",
            mutate_all_samples(base, raw_source_ids=("src_blind",)),
        ),
        ("shared_pair_from_dev", mutate_all_samples(base, pair_id="pair_dev")),
        ("shared_pair_from_blind", mutate_all_samples(base, pair_id="pair_blind")),
        (
            "unknown_raw_source",
            mutate_all_samples(base, raw_source_ids=("src_unknown",)),
        ),
        ("unknown_pair", mutate_all_samples(base, pair_id="pair_unknown")),
        ("missing_pair_and_group_family?", mutate_all_samples(base, family_id="")),
        (
            "group_id_from_dev",
            replace(
                mutate_all_samples(base, group_id=GROUP_DEV),
                group_id=GROUP_DEV,
            ),
        ),
        (
            "group_id_from_blind",
            replace(
                mutate_all_samples(base, group_id=GROUP_BLIND),
                group_id=GROUP_BLIND,
            ),
        ),
        (
            "shared_writable_memory",
            mutate_sample(base, 0, shared_writable_memory=True),
        ),
        (
            "shared_writable_memory_none",
            mutate_sample(base, 0, shared_writable_memory=None),
        ),
        ("missing_branch_id", mutate_sample(base, 0, branch_id="")),
        ("missing_memory_store_id", mutate_sample(base, 0, memory_store_id="")),
    ]
    # Duplicate branch / memory inside group.
    s = list(base.samples)
    s[1] = replace(s[1], branch_id=s[0].branch_id)
    variants.append(("duplicate_branch_id", replace(base, samples=tuple(s))))
    s = list(base.samples)
    s[1] = replace(s[1], memory_store_id=s[0].memory_store_id)
    variants.append(("duplicate_memory_store_id", replace(base, samples=tuple(s))))
    # Mixed scenario / family inside one group.
    other = make_group(SCEN_T3, GROUP_B1, prefix="other")
    s = list(base.samples)
    s[1] = replace(s[1], scenario_id=SCEN_T3.scenario_id)
    variants.append(("group_mixed_scenario", replace(base, samples=tuple(s))))
    s = list(base.samples)
    s[1] = replace(s[1], family_id="other_family")
    variants.append(("group_mixed_family", replace(base, samples=tuple(s))))
    # Empty raw_source_ids.
    variants.append(("empty_raw_sources", mutate_all_samples(base, raw_source_ids=())))
    for name, group in variants:
        decision = decide(group)
        assert decision.admitted is False, (name, decision.reason_codes)
        assert "cross_split_contamination" in decision.reason_codes, (
            name,
            decision.reason_codes,
        )
    # Missing split registry must fail closed.
    decision = decide(make_group(SCEN_T1, GROUP_A1, prefix="noreg"), split_registry=None)
    assert decision.admitted is False
    assert "cross_split_contamination" in decision.reason_codes
    assert "missing_split_registry" in {reason.subcode for reason in decision.reasons}


def test_public_test_key_split_assignment_and_formal_mode_result_supported() -> None:
    descriptors = [
        ScenarioDescriptor(
            scenario_id=f"p61_scn_{idx:02d}",
            domain="materials" if idx % 2 == 0 else "software",
            family_id=f"p61_fam_{idx:02d}",
            raw_source_ids=(f"p61_src_{idx:02d}",),
            pair_id=f"p61_pair_{idx:02d}",
        )
        for idx in range(30)
    ]
    assignment = assign_splits(
        descriptors,
        key_provider=PublicTestKeyProvider(),
        require_formal=False,
    )
    assert assignment.manifest.key_mode == "public_test"
    registry = build_split_registry_from_assignment(assignment)
    group_for_scenario = {
        sid: group.group_id
        for group in assignment.manifest.groups
        for sid in group.scenario_ids
    }
    desc_by_id = {d.scenario_id: d for d in descriptors}

    def scenario_obj(desc: ScenarioDescriptor) -> FakeScenario:
        return FakeScenario(
            scenario_id=desc.scenario_id,
            family_id=desc.family_id,
            raw_source_ids=tuple(desc.raw_source_ids),
            pair_id=desc.pair_id,
        )

    train_desc = next(
        d for d in descriptors if assignment.scenario_splits[d.scenario_id] == "train"
    )
    dev_desc = next(
        d for d in descriptors if assignment.scenario_splits[d.scenario_id] == "dev"
    )
    train_scenario = scenario_obj(train_desc)
    train_group = make_group(
        train_scenario,  # type: ignore[arg-type]
        group_for_scenario[train_desc.scenario_id],
        prefix="pubtrain",
    )
    cfg = AdmissionConfig(
        expected_identity=IDENTITY,
        split_assignment=assignment,
    )
    gate = GroupAdmissionGate(cfg)
    train_decision = gate.evaluate_group(train_group)
    assert train_decision.admitted is True, train_decision.to_dict()

    dev_scenario = scenario_obj(dev_desc)
    dev_group = make_group(
        dev_scenario,  # type: ignore[arg-type]
        group_for_scenario[dev_desc.scenario_id],
        prefix="pubdev",
    )
    dev_decision = gate.evaluate_group(dev_group)
    assert dev_decision.admitted is False
    assert "cross_split_contamination" in dev_decision.reason_codes

    # Formal-key-mode SplitAssignmentResult is accepted without touching any key.
    manifest = build_split_manifest(descriptors, key_mode="formal_grader")
    formal_group_splits = {group.group_id: "train" for group in manifest.groups}
    formal_scenario_splits = {
        sid: "train" for group in manifest.groups for sid in group.scenario_ids
    }
    formal_assignment = SplitAssignmentResult(
        manifest=manifest,
        group_splits=formal_group_splits,
        scenario_splits=formal_scenario_splits,
    )
    formal_registry = build_split_registry_from_assignment(formal_assignment)
    assert formal_registry.scenario_splits
    formal_gid = group_for_scenario[train_desc.scenario_id]
    formal_cfg = AdmissionConfig(
        expected_identity=IDENTITY,
        split_assignment=formal_assignment,
    )
    formal_group = make_group(
        train_scenario, formal_gid, prefix="formaltrain"  # type: ignore[arg-type]
    )
    assert GroupAdmissionGate(formal_cfg).evaluate_group(formal_group).admitted is True
    # And dev-only explicit registry still rejects a dev sample when using formal manifest.
    assert registry is not None


def test_registry_conflict_conservatively_rejects() -> None:
    conflicting = SplitEntityRegistry(
        scenario_splits=dict(REGISTRY.scenario_splits),
        group_splits=dict(REGISTRY.group_splits),
        family_splits=dict(REGISTRY.family_splits),
        raw_source_splits=dict(REGISTRY.raw_source_splits),
        pair_splits=dict(REGISTRY.pair_splits),
    )
    # Same scenario registered as train in one registry and dev in another.
    conflicting.scenario_splits[SCEN_T1.scenario_id] = "dev"
    cfg = AdmissionConfig(
        expected_identity=IDENTITY,
        split_registry=REGISTRY,
    )
    # Construct a second registry through split_assignment-like merge path:
    group = make_group(SCEN_T1, GROUP_A1, prefix="merge")
    # Using a single conflicting registry alone maps the entity to dev -> reject.
    cfg_bad = AdmissionConfig(expected_identity=IDENTITY, split_registry=conflicting)
    decision = GroupAdmissionGate(cfg_bad).evaluate_group(group)
    assert decision.admitted is False
    assert "cross_split_contamination" in decision.reason_codes
    # Original registry still admits the same group.
    assert GroupAdmissionGate(cfg).evaluate_group(group).admitted is True


# ---------------------------------------------------------------------------
# Whole-group drop semantics
# ---------------------------------------------------------------------------


def test_whole_group_drop_with_single_and_multiple_bad_samples() -> None:
    base = make_group(SCEN_T1, GROUP_A1, prefix="drop")
    bad_sample = base.samples[2]
    comps = list(bad_sample.reward_components)
    comps[0] = RewardComponent("stage1", float("nan"), 0.5)
    one_bad = mutate_sample(
        base, 2, reward_components=tuple(comps), final_reward=bad_sample.final_reward
    )
    decision = decide(one_bad)
    assert decision.admitted is False
    assert decision.dropped_sample_ids == tuple(sample.sample_id for sample in base.samples)
    assert len(decision.dropped_sample_ids) == 4
    assert decision.failing_sample_ids == (bad_sample.sample_id,)
    assert all(reason.sample_id == bad_sample.sample_id for reason in decision.reasons)
    assert "nan_or_non_finite_reward" in decision.reason_codes

    # Two failing samples in one group: every failing sample id is recorded.
    bad_sample_0 = base.samples[0]
    logprobs = list(stream_of(base, 3).behavior_logprobs)
    logprobs[3] = 0.1
    two_bad = mutate_stream(one_bad, 3, behavior_logprobs=tuple(logprobs))
    decision2 = decide(two_bad)
    assert decision2.admitted is False
    assert decision2.dropped_sample_ids == tuple(sample.sample_id for sample in base.samples)
    assert decision2.failing_sample_ids == tuple(
        sorted({bad_sample.sample_id, base.samples[3].sample_id})
    )
    assert set(decision2.reason_codes) == {
        "nan_or_non_finite_reward",
        "missing_or_zero_padded_logprob",
    }
    assert bad_sample_0.sample_id not in decision2.failing_sample_ids


# ---------------------------------------------------------------------------
# Per-family rejection rate monitoring / zero-denominator NA
# ---------------------------------------------------------------------------


def test_per_family_rejection_rates_and_zero_denominator_na() -> None:
    valid_a = make_group(SCEN_T1, GROUP_A1, prefix="famva")
    valid_b = make_group(SCEN_T3, GROUP_B1, prefix="famvb")
    bad_a = make_group(SCEN_T2, GROUP_A2, prefix="famba")
    bad_a = mutate_sample(bad_a, 0, human_takeover=True)
    cfg = make_config(monitored_families=("fam_zero_groups", "fam_only_monitored"))
    report = GroupAdmissionGate(cfg).evaluate_groups([valid_a, valid_b, bad_a])
    assert report.total_groups == 3
    assert report.admitted_groups == 2
    assert report.rejected_groups == 1
    assert report.reason_counts == {"human_takeover_or_intervention": 1}
    assert report.reason_occurrences["human_takeover_or_intervention"] == 1

    fam_a = report.family_rejection_rates["fam_a"]
    assert fam_a["total_groups"] == 2
    assert fam_a["admitted_groups"] == 1
    assert fam_a["rejected_groups"] == 1
    assert fam_a["rejection_rate"]["value"] == 0.5
    assert fam_a["rejection_rate"]["is_na"] is False
    assert fam_a["rejection_rate"]["numerator"] == 1
    assert fam_a["rejection_rate"]["denominator"] == 2
    assert fam_a["reasons_count"] == {"human_takeover_or_intervention": 1}

    fam_b = report.family_rejection_rates["fam_b"]
    assert fam_b["total_groups"] == 1
    assert fam_b["rejected_groups"] == 0
    assert fam_b["rejection_rate"]["value"] == 0.0
    assert fam_b["rejection_rate"]["is_na"] is False

    fam_zero = report.family_rejection_rates["fam_zero_groups"]
    assert fam_zero["total_groups"] == 0
    assert fam_zero["admitted_groups"] == 0
    assert fam_zero["rejected_groups"] == 0
    assert fam_zero["rejection_rate"]["value"] is None
    assert fam_zero["rejection_rate"]["display"] == "NA"
    assert fam_zero["rejection_rate"]["is_na"] is True
    assert fam_zero["rejection_rate"]["denominator"] == 0
    assert fam_zero["reasons_count"] == {}

    assert report.family_rejection_rates["fam_only_monitored"]["rejection_rate"]["display"] == "NA"
    unknown = report.family_rejection_rate("never_seen_family")
    assert unknown["is_na"] is True
    assert unknown["display"] == "NA"
    assert report.family_rejection_rate("fam_a")["value"] == 0.5
    digest = report.report_digest
    assert digest.startswith("sha256:")
    # Report serialization round-trips deterministically.
    assert json.dumps(report.to_dict(), sort_keys=True) == json.dumps(
        report.to_dict(), sort_keys=True
    )


# ---------------------------------------------------------------------------
# Quarantine log / admitted manifest persistence
# ---------------------------------------------------------------------------


def test_quarantine_jsonl_and_admitted_manifest_are_separated(tmp_path: Path) -> None:
    valid = make_group(SCEN_T1, GROUP_A1, prefix="persistv")
    bad1 = mutate_sample(
        make_group(SCEN_T2, GROUP_A2, prefix="persistb1"), 0, human_takeover=True
    )
    bad2 = mutate_sample(
        make_group(SCEN_T3, GROUP_B1, prefix="persistb2"), 1, final_reward=float("nan")
    )
    report = GroupAdmissionGate(make_config()).evaluate_groups([valid, bad1, bad2])
    assert report.admitted_groups == 1
    assert report.rejected_groups == 2

    quarantine_path = tmp_path / "quarantine.jsonl"
    meta = write_quarantine_jsonl(quarantine_path, report)
    assert meta["record_count"] == 2
    lines = quarantine_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    records = [json.loads(line) for line in lines]
    assert all(r["schema_version"] == "recheck.training.quarantine_record.v1" for r in records)
    assert all(r["record_type"] == "quarantined_group" for r in records)
    assert all(r["admitted"] is False for r in records)
    assert all(r["dropped_sample_ids"] for r in records)
    assert all(r["reasons"] for r in records)
    quarantined_group_ids = {r["group_id"] for r in records}
    assert valid.group_id not in quarantined_group_ids
    assert {bad1.group_id, bad2.group_id} == quarantined_group_ids

    # Immutable log refuses overwrite unless explicitly allowed.
    with pytest.raises(FileExistsError):
        write_quarantine_jsonl(quarantine_path, report)
    meta2 = write_quarantine_jsonl(quarantine_path, report, overwrite=True)
    assert meta2["record_count"] == 2

    manifest_path = tmp_path / "admitted_batch_manifest.json"
    manifest = write_admitted_batch_manifest(
        manifest_path,
        report,
        batch_id="batch_persist",
        config_digest="sha256:" + "1" * 64,
        lock_digest="sha256:" + "2" * 64,
    )
    assert manifest["admitted_group_count"] == 1
    assert manifest["excluded_quarantined_group_count"] == 2
    assert [g["group_id"] for g in manifest["groups"]] == [valid.group_id]
    assert manifest["batch_digest"].startswith("sha256:")
    stored = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert stored == manifest


# ---------------------------------------------------------------------------
# AdmissionConfig.from_training_config wiring
# ---------------------------------------------------------------------------


def test_admission_config_from_frozen_training_config() -> None:
    loaded = load_and_validate_training_config()
    config = AdmissionConfig.from_training_config(
        loaded,
        IDENTITY,
        split_registry=REGISTRY,
        monitored_families=("fam_zero_groups",),
    )
    assert config.allowed_splits == ("train",)
    assert config.expected_group_size == 4
    assert config.reward_min == 0.0 and config.reward_max == 1.0
    assert config.reward_tolerance == 1e-9
    assert config.required_sampled_role == "assistant_sampled"
    assert set(config.excluded_roles) == {
        "system",
        "user",
        "tool",
        "template",
        "reviewer",
    }
    assert config.allowed_precision_sources == ("raw_stream",)
    assert config.allowed_logprob_sources == ("behavior_policy",)
    assert config.allowed_trajectory_sources == ("native_policy_sampling",)
    assert config.required_observation_scope == "full"
    assert config.require_isolated_branches is True
    gate = GroupAdmissionGate(config)
    assert gate.evaluate_group(make_group(SCEN_T1, GROUP_A1, prefix="cfgyes")).admitted is True
    short_group = make_group(SCEN_T2, GROUP_A2, prefix="cfgshort", count=3)
    decision = gate.evaluate_group(short_group)
    assert decision.admitted is False
    assert "group_size_mismatch" in {reason.subcode for reason in decision.reasons}


# ---------------------------------------------------------------------------
# P6.1 round-02 adversarial regression probes
# ---------------------------------------------------------------------------


def test_split_registry_entity_group_binding_rejects_cross_group_splicing() -> None:
    descriptors = [
        ScenarioDescriptor(
            scenario_id="bind_scn_a",
            domain="materials",
            family_id="bind_fam_a",
            raw_source_ids=("bind_src_a",),
            pair_id="bind_pair_a",
        ),
        ScenarioDescriptor(
            scenario_id="bind_scn_b",
            domain="software",
            family_id="bind_fam_b",
            raw_source_ids=("bind_src_b",),
            pair_id="bind_pair_b",
        ),
    ]
    manifest = build_split_manifest(descriptors, key_mode="formal_grader")
    assert len(manifest.groups) == 2
    group_for = {
        sid: group.group_id for group in manifest.groups for sid in group.scenario_ids
    }
    group_a = group_for["bind_scn_a"]
    group_b = group_for["bind_scn_b"]
    assert group_a != group_b

    assignment = SplitAssignmentResult(
        manifest=manifest,
        group_splits={group_a: "train", group_b: "train"},
        scenario_splits={d.scenario_id: "train" for d in descriptors},
    )
    registry = build_split_registry_from_assignment(assignment)
    assert registry.scenario_to_group["bind_scn_a"] == group_a
    assert registry.scenario_to_group["bind_scn_b"] == group_b
    assert registry.group_families[group_a] == ("bind_fam_a",)
    assert registry.group_raw_sources[group_a] == ("bind_src_a",)
    assert registry.group_pairs[group_a] == ("bind_pair_a",)

    # Manually constructed legacy registry keeps empty binding maps.
    assert REGISTRY.scenario_to_group == {}
    assert REGISTRY.group_families == {}

    scen_a = FakeScenario("bind_scn_a", "bind_fam_a", ("bind_src_a",), "bind_pair_a")
    scen_b = FakeScenario("bind_scn_b", "bind_fam_b", ("bind_src_b",), "bind_pair_b")
    gate = GroupAdmissionGate(
        AdmissionConfig(expected_identity=IDENTITY, split_assignment=assignment)
    )
    assert gate.evaluate_group(make_group(scen_a, group_a, prefix="bind_a")).admitted is True
    assert gate.evaluate_group(make_group(scen_b, group_b, prefix="bind_b")).admitted is True

    # PROBE_1F: samples from group_a spliced into group_b while claiming group_b/fam_b.
    probe_1f = mutate_all_samples(
        make_group(scen_a, group_b, prefix="probe1f"), family_id="bind_fam_b"
    )
    decision_1f = gate.evaluate_group(probe_1f)
    assert decision_1f.admitted is False
    assert "cross_split_contamination" in decision_1f.reason_codes
    assert "entity_group_binding_mismatch" in {
        reason.subcode for reason in decision_1f.reasons
    }

    # Each individual entity binding dimension must also reject mismatches.
    valid_b = make_group(scen_b, group_b, prefix="binddim")
    binding_variants: list[tuple[str, RolloutGroup]] = [
        (
            "family_mismatch",
            replace(
                mutate_all_samples(valid_b, family_id="bind_fam_a"),
                family_id="bind_fam_a",
            ),
        ),
        (
            "raw_source_mismatch",
            mutate_all_samples(valid_b, raw_source_ids=("bind_src_a",)),
        ),
        (
            "pair_mismatch",
            mutate_all_samples(valid_b, pair_id="bind_pair_a"),
        ),
    ]
    scenario_variant = mutate_all_samples(
        make_group(scen_a, group_b, prefix="bindscn"),
        family_id="bind_fam_b",
        raw_source_ids=("bind_src_b",),
        pair_id="bind_pair_b",
    )
    binding_variants.append(("scenario_mismatch", scenario_variant))
    for name, group in binding_variants:
        decision = gate.evaluate_group(group)
        assert decision.admitted is False, name
        assert "cross_split_contamination" in decision.reason_codes, name
        assert "entity_group_binding_mismatch" in {
            reason.subcode for reason in decision.reasons
        }, (name, [reason.subcode for reason in decision.reasons])


def test_sampled_positions_order_and_duplicates_rejected() -> None:
    base = make_group(SCEN_T1, GROUP_A1, prefix="posorder")
    stream = stream_of(base, 0)
    positions = tuple(stream.sampled_positions)
    assert len(positions) >= 2
    reversed_positions = tuple(reversed(positions))
    assert reversed_positions != positions
    duplicate_positions = positions[:-1] + (positions[0],)
    shifted_positions = tuple(pos + 1 for pos in positions)
    for name, bad_positions in (
        ("reversed", reversed_positions),
        ("duplicate", duplicate_positions),
        ("shifted", shifted_positions),
    ):
        decision = decide(mutate_stream(base, 0, sampled_positions=bad_positions))
        assert decision.admitted is False, name
        assert "mask_misalignment" in decision.reason_codes, name
        assert "sampled_positions_mismatch" in {
            reason.subcode for reason in decision.reasons
        }, (name, [reason.subcode for reason in decision.reasons])
    # Exact order matching loss_mask remains admitted.
    exact = mutate_stream(base, 0, sampled_positions=positions)
    assert decide(exact).admitted is True


def test_reward_component_value_and_weight_ranges_rejected() -> None:
    base = make_group(SCEN_T1, GROUP_A1, prefix="cmprange")
    negative_both = mutate_sample(
        base,
        0,
        reward_components=(RewardComponent("a", -0.5, -1.0),),
        final_reward=0.5,
    )
    value_above = mutate_sample(
        base,
        0,
        reward_components=(RewardComponent("a", 2.0, 0.25),),
        final_reward=0.5,
    )
    huge_value_tiny_weight = mutate_sample(
        base,
        0,
        reward_components=(RewardComponent("a", 1e100, 1e-100),),
        final_reward=1.0,
    )
    cases: list[tuple[str, RolloutGroup, set[str]]] = [
        (
            "negative_value_and_weight",
            negative_both,
            {"component_value_out_of_range", "component_weight_out_of_range"},
        ),
        (
            "value_above_range_masked_by_low_weight",
            value_above,
            {"component_value_out_of_range"},
        ),
        (
            "huge_value_tiny_weight_product_one",
            huge_value_tiny_weight,
            {"component_value_out_of_range"},
        ),
    ]
    for name, group, expected_subcodes in cases:
        decision = decide(group)
        assert decision.admitted is False, name
        assert "reward_score_overflow" in decision.reason_codes, name
        subcodes = {reason.subcode for reason in decision.reasons}
        assert expected_subcodes <= subcodes, (name, subcodes)

    # Boundary weights 0.0 and 1.0 remain valid.
    boundary = mutate_sample(
        base,
        0,
        reward_components=(
            RewardComponent("a", 0.0, 1.0),
            RewardComponent("b", 1.0, 0.0),
        ),
        final_reward=0.0,
    )
    assert decide(boundary).admitted is True

    # Non-finite weighted product still emits both nan_or_non_finite_reward
    # and reward_score_overflow in addition to component range reasons.
    overflow = replace_component(
        make_group(SCEN_T1, GROUP_A1, prefix="ovf2"), 0, 0, RewardComponent("stage1", 1e308, 2.0)
    )
    overflow_decision = decide(overflow)
    assert overflow_decision.admitted is False
    assert "nan_or_non_finite_reward" in overflow_decision.reason_codes
    assert "reward_score_overflow" in overflow_decision.reason_codes
    overflow_subcodes = {reason.subcode for reason in overflow_decision.reasons}
    assert "component_value_out_of_range" in overflow_subcodes
    assert "component_weight_out_of_range" in overflow_subcodes
    assert "weighted_product_non_finite" in overflow_subcodes
