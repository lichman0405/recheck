# Training Admission & Data Lineage (P6.1)

`recheck.training` implements the P6.1 training-stack lock, frozen training
config, strict whole-group admission gate and end-to-end data lineage with
upstream revocation propagation and a hard checkpoint release gate.

## 1. Stack Lock (`recheck.training.lock`)

Pinned metadata (inspected read-only from real upstream on 2026-12-16):

| Item | Value |
|---|---|
| prime-rl repo | `https://github.com/PrimeIntellect-ai/prime-rl` |
| prime-rl main commit | `ff2c42a4d7de570812395237faf840e39b420535` |
| prime-rl version | `0.12.0` (`requires-python ~=3.12.0`) |
| prime-rl verifiers requirement | `verifiers[harbor]>=0.5.1` |
| prime-rl `deps/verifiers` gitlink | `0f8c7f7fdee1863b30fff837f3871caae5c0a02c` |
| Recheck Verifiers pin | `38dedcf463855636bc79bbcc25d0101cf45a6b84` (`0.5.2.dev29`) |
| Verifiers wheel SHA-256 | `182d43c2a183e61c00e229392b5f33935ac90b3038bbd093669597853caae7bf` |
| Compatibility | pin is a descendant of the gitlink (`ahead_by=29, behind_by=0`); `0.5.2.dev29` satisfies `>=0.5.1`; `harbor==0.24.0` extra present |

```python
from recheck.training.lock import (
    TrainingStackLock,
    PINNED_TRAINING_STACK_LOCK,
    verify_training_stack_lock,
    load_and_validate_training_config,
    check_installed_verifiers_compatibility,
)
verify_training_stack_lock()                   # raises on tamper / bad config digest
cfg = load_and_validate_training_config()      # frozen TOML, strict schema + canonical digest
compat = check_installed_verifiers_compatibility()  # live check inside @pytest.mark.verifiers
```

`check_installed_verifiers_compatibility()` uses only standard-library
metadata APIs (and lazily imports `verifiers.v1` only if installed), so core
offline environments without `verifiers`/`prime-rl` still import the module
cleanly.

The frozen training config lives at
`src/recheck/training/configs/prime_rl_recheck_v1.toml`. It pins an 8× RTX 3090
single-step RL smoke run (`target_host_alias = "gpu-baremetal-8x3090"`) with an
open-weight Qwen model, `group_size = 4`,
`shared_writable_memory = false`, `allowed_splits = ["train"]`,
assistant-only loss masking (`mask_roles_excluded = ["system", "user", "tool",
"template", "reviewer"]`), raw-precision behavior logprob stream
(`precision_source = "raw_stream"`, JSON traces audit-only), reward range
`[0.0, 1.0]`, `reward_tolerance = 1e-9`, and
`whole_group_drop_on_any_invalid = true`. Unknown keys, wrong types, changed
parameters or a tampered canonical digest raise
`RECHECK_E_TRAINING_CONFIG_INVALID`.

## 2. Strict Group Admission (`recheck.training.admission`)

`GroupAdmissionGate(config).evaluate_groups(groups)` returns an
`AdmissionReport`. If ANY sample in a `RolloutGroup` violates ANY invariant,
the entire group is quarantined (`admitted=False`), recording every failing
sample id and structured `RejectionReason` entries. Valid groups are admitted.

The nine frozen reason codes:

1. `nan_or_non_finite_reward` — NaN/±Inf/None/non-numeric/bool in component
   value, weight, weighted product, running sum or final reward.
2. `reward_score_overflow` — final reward, component value or weighted
   product/aggregate outside `[reward_min, reward_max]`, component weight
   outside `[0.0, 1.0]`, missing reward/components, or declared vs recomputed
   mismatch beyond `reward_tolerance` (`1e-9`).
3. `missing_or_zero_padded_logprob` — every sampled (`loss_mask == 1`) token
   needs finite real `behavior_logprob <= 0.0`, `logprob_present[i] is True`
   and `logprob_source == "behavior_policy"`. A genuine deterministic token
   with `0.0` + `present=True` is admitted; `0.0` with `present=False`
   (zero-padding) is rejected. `precision_source` must be `"raw_stream"`.
4. `mask_misalignment` — all stream sequences equal length > 0; mask strictly
   integer `0/1` (booleans forbidden); at least one sampled token; every
   `loss_mask == 1` token is `assistant_sampled` (rejects system/user/tool/
   template/reviewer/shared-prefix leaks); `assistant_sampled` tokens and
   `sampled_positions` metadata must align with the mask (sequence order must
   match exactly; out-of-order, duplicated or shifted positions are rejected).
5. `mixed_policy_version` — all samples in a group and all generation turns
   must share the expected `policy_version`, `policy_checkpoint_id`, `model_id`
   and `renderer_version`.
6. `human_takeover_or_intervention` — rejects `human_takeover`,
   `operator_intervened`, `harness_handoff`, `external_session`,
   `observation_scope != "full"`, `rl_eligible != True`, or non-native
   `trajectory_source`.
7. `pending_or_unresolved_tool_op` — rejects non-empty `pending_operations`,
   non-completed statuses (`pending`, `dispatched`, `outcome_unknown`,
   `checker_error`, unknown), missing/invalid/non-immutable receipts, and
   receipt digest/payload mismatches.
8. `version_drift` — every sample must match `ExpectedRunIdentity` for
   `task_data_hash`, `task_config_hash`, `grading_policy_version`,
   `grader_digest`, `manifest_digest` and the exact `tool_versions` mapping.
9. `cross_split_contamination` — samples are cross-checked against a
   `SplitAssignmentResult` (any key mode, including reviewer formal splits via
   `build_split_registry_from_assignment`) or an explicit
   `SplitEntityRegistry`. Unknown or non-`train` scenario/group/family/raw
   source/pair entities are rejected; when built from a frozen manifest,
   scenario/family/raw-source/pair membership is additionally bound to the
   exact `SplitGroupEntry` of the declared group (`entity_group_binding_mismatch`
   rejects cross-group splicing); self-declaring `split="train"` is never
   trusted; shared writable memory, duplicate `branch_id`/`memory_store_id`
   within a group, missing branch/memory ids, and group scenario/family mixing
   are rejected.

`AdmissionReport.family_rejection_rates` reports
`{total_groups, admitted_groups, rejected_groups, rejection_rate,
reasons_count}` per family; zero-denominator families yield the structured
`MetricValue` with `value=None, display="NA", is_na=True`. Use
`write_quarantine_jsonl(...)` for the immutable quarantine log and
`write_admitted_batch_manifest(...)` for the clean admitted-only manifest.

## 3. Lineage, Revocation & Release Gate (`recheck.training.lineage`)

`TrainingLineageStore(path)` stores content-hashed `EvidenceNode ->
TrajectoryNode -> BatchNode -> CheckpointNode` lineage in SQLite WAL.

* Record admission decisions (`record_admission_decision` /
  `record_admission_report`) or pass `admitted_groups` / `quarantined_groups`
  to `register_batch`. Batches with quarantined or un-admitted groups are
  rejected (`RECHECK_E_LINEAGE_BATCH_REJECTED`), as is any batch referencing
  already-revoked evidence.
* `register_checkpoint` rejects unknown parents/batches, cycles
  (`RECHECK_E_LINEAGE_CYCLE`), and frozen/revoked batches
  (`RECHECK_E_LINEAGE_BATCH_FROZEN`). New checkpoints descending from a tainted
  parent become `blocked_tainted` automatically.
* `trace_batch_to_raw_events(batch_id)` and
  `trace_checkpoint_to_raw_events(checkpoint_id)` return deterministic backward
  provenance (`checkpoint -> ancestor_checkpoints -> batches -> groups ->
  trajectories -> evidence_items -> raw_event_ids`) plus a canonical
  `provenance_digest`.
* `revoke_evidence(evidence_id, reason=..., revocation_event_id=...)` marks
  evidence `revoked` (idempotent on identical params; conflicting params raise
  `RECHECK_E_LINEAGE_REVOCATION_CONFLICT`), freezes affected batches, marks
  directly affected checkpoints AND all transitive descendant checkpoints as
  `blocked_tainted`, leaves clean sibling branches `eligible`, and reports
  `clean_retrain_base_checkpoints`.
* `evaluate_checkpoint_release(checkpoint_id)` returns a `ReleaseVerdict`
  (`release_allowed`, `status`, `error_code`, tainted ids, provenance and
  recommended clean base). Batch taint and provenance cover trajectories
  reachable both by explicit id and by shared `group_id`, and match revoked
  evidence via either `evidence_ids` or `raw_event_ids`. Ancestor taint is
  propagated hop-by-hop along the checkpoint chain. Tainted checkpoints return
  `error_code="RECHECK_E_LINEAGE_TAINTED"`; `assert_checkpoint_releasable`
  raises `ProtocolError` with that code.

## 4. Audit Runner

```bash
python -m recheck.training.p61_audit --out-dir <dir>
```

Runs the full P6.1 suite against the real P5.1 frozen scenario pool using
`PublicTestKeyProvider` (`key_mode="public_test"`; never reads or fabricates a
formal blind key) and writes `stack_lock.json`,
`prime_rl_recheck_v1.toml`, `admission_report.json`, `quarantine.jsonl`,
`admitted_batch_manifest.json`, `lineage_graph.json` and
`revocation_impact.json`.
