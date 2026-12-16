# Recheck Takeover Control & Portable Snapshots · P3.1 (v1)

This document is the normative contract for `recheck.control`: the independent
control plane that persists every user/operator intervention as a control
receipt on the P1.1 SQLite WAL `Ledger` + content-addressed `ObjectStore`,
enforces strict lease/epoch/budget/retry semantics, produces portable workspace
snapshots/handoffs, and simulates the cross-harness handoff matrix.

## 1. Modules and public API

| Module | Responsibility |
|---|---|
| `recheck.control.models` | Strict models: `HarnessCapabilities`, `ControlReceipt`, `RunIdentity`, `WorkspaceFileEntry`, `WorkspaceSnapshot`, `WorkspaceDiffEntry`, `WorkspaceDiff`, `CorruptionAudit` |
| `recheck.control.harness` | `DeterministicHarnessRegistry`, `default_capability`, `SimulatedHarnessAdapter` (claude / codex / pi) |
| `recheck.control.workspace` | Independent workspace interface (`Workspace`) for manifests, diffs, safe atomic apply, path-escape/case-collision checks |
| `recheck.control.store` | Persistent control tables inside the P1.1 `ledger.sqlite3` WAL database |
| `recheck.control.controller` | `ControlController` (alias `Controller`), `ActorSession`, `ReviewSession`, `RecoveryResult`, `WorkspaceCommit`, `PreparedToolCall` |
| `recheck.control.simulation` | Deterministic 9 directed handoffs x 4 fault classes = 36 matrix runner |

Python API entry points on `ControlController(root, registry=..., workspace_root=..., ledger=...)`:

- `initialize_scope(experiment_id, branch_id, episode_id, *, actor, harness, goal, budget, workspace_files=None, identity=None, task_data_hash=None, task_config_hash=None, grading_policy_version=None, tool_versions=None, run_identity=None, lease_ttl_seconds=None) -> ActorSession`
- `pause(scope, *, actor, idempotency_key, reason="") -> ControlReceipt`
- `inspect(scope, *, actor="control:inspect", idempotency_key=None) -> dict`
- `inject(scope, *, actor, idempotency_key, message_id, message, target_actor=None, lease_ttl_seconds=None) -> ControlReceipt`
- `review(scope, *, actor, idempotency_key, reviewer=None, cursor=None) -> ReviewSession` (`session.receipt` is the persisted `ControlReceipt`)
- `takeover(scope, *, actor, target_actor, target_harness, idempotency_key, reason="", lease_ttl_seconds=None) -> ControlReceipt`
- `resume(scope, *, actor, harness, idempotency_key, identity=None, task_data_hash=None, task_config_hash=None, grading_policy_version=None, tool_versions=None, run_identity=None, lease_ttl_seconds=None) -> ControlReceipt`
- `fork(scope, *, actor, new_branch_id, cursor, idempotency_key, new_actor=None, harness=None, lease_ttl_seconds=None) -> ControlReceipt`
- `actor_session(scope, actor=None, *, harness=None) -> ActorSession`
- `load_handoff(handoff_id) -> Handoff`, `verify_snapshot(ref_or_digest) -> WorkspaceSnapshot`, `verify_diff(ref_or_digest) -> WorkspaceDiff`, `apply_snapshot_to_dir(ref_or_digest, target_dir)`, `recover_handoff(scope, handoff_id=None, *, actor=None, harness=None, lease_ttl_seconds=None) -> RecoveryResult`
- `receipt_transitions(command_id) -> list[dict]`

`ActorSession` gateway methods: `write_file`, `delete_file`, `read_file`,
`list_files`, `prepare_tool_call` (pre-dispatch draft; no ledger mutation),
`dispatch_prepared`, `dispatch_tool` (accepts `depends_on=[operation_id...]`),
`resolve_operation`, `verify_operation`, `record_receipt`, `commit_workspace`,
`merge_workspace` (alias of `commit_workspace`, both enforce the current
lease/epoch), `update_task_state`, `increment_retry_count` / `record_retry`,
`inspect`. Every ledger/workspace mutation from a stale or revoked session is
rejected with `RECHECK_E_EPOCH_STALE` (or `RECHECK_E_LEASE_*`).

## 2. CLI

Every control state change is persisted under `--root` (the P1.1 ledger root).
A fresh CLI process observes the same persisted state.

```bash
recheck control init      --root R --experiment E --branch B --episode P --actor A --harness claude --goal G --budget N [--files-json JSON] [--identity-json JSON]
recheck control pause     --root R --experiment E --branch B --episode P --actor U --idempotency-key K [--reason TEXT]
recheck control inspect   --root R --experiment E --branch B --episode P [--actor A] [--idempotency-key K]
recheck control inject    --root R --experiment E --branch B --episode P --actor U --idempotency-key K --message-id M --message TEXT [--target-actor A] [--no-realtime-inject]
recheck control review    --root R --experiment E --branch B --episode P --actor A --idempotency-key K [--reviewer NAME] [--cursor N]
recheck control takeover  --root R --experiment E --branch B --episode P --actor U --target-actor A2 --target-harness codex --idempotency-key K [--reason TEXT]
recheck control resume    --root R --experiment E --branch B --episode P --actor A --harness H --idempotency-key K [--identity-json JSON | --task-data-hash ... --task-config-hash ... --grading-policy-version ... --tool-versions-json JSON --run-identity ...]
recheck control fork      --root R --experiment E --branch B --episode P --actor U --new-branch B2 --cursor N --idempotency-key K [--new-actor A2] [--harness H]
```

`--no-realtime-inject` selects the deterministic no-realtime harness profile.
All commands print JSON; applied receipts exit 0, failed receipts exit 1,
protocol/argument errors exit 2.

## 3. Persistent control storage and receipts

Control tables are created additively inside the same `ledger.sqlite3` WAL
database used by P1.1; all content artifacts (handoff JSON, workspace snapshot
manifests, diffs, file contents) are archived atomically through the P1.1
`ObjectStore` and registered in the ledger `objects` table through control
events (so `Ledger.recover()` does not report them as orphans and
`Ledger.assert_view_consistent()` stays valid).

Tables: `control_scopes`, `control_commands`, `control_command_transitions`,
`control_handoffs`, `control_checkpoints`, `control_inject_messages`,
`control_corruption_audit`.

Every control command generates a persisted `ControlReceipt` with fields:

`command_id`, `idempotency_key`, `command` (`pause|inspect|inject|review|takeover|resume|fork`),
`status` (`received|applied|failed`), `effective_seq`, `epoch_before`,
`epoch_after`, `actor`, `target_actor`, `degraded_mode`,
`lost_uncommitted_note`, `lost_uncommitted` (structured list), `error_code`,
`detail`, `received_at`, `applied_at`.

- Idempotency: the unique key is `(experiment_id, branch_id, episode_id, idempotency_key)`
  with a canonical request fingerprint. Replaying the same key with identical
  parameters returns the original persisted receipt verbatim (`command_id` and
  `effective_seq` identical, no new events/charges). Reusing a key with
  different parameters raises `RECHECK_E_IDEMPOTENCY_KEY_CONFLICT` with zero side effects.
- Transitions: every accepted command persists a `received` transition before
  applying; finalization persists `applied` or `failed` with the effective
  ledger `seq`. `control_receipt_transitions` in `inspect` /
  `receipt_transitions(command_id)` exposes the full `received -> applied|failed`
  history. For realtime `inject`, the `received` row is committed in its own
  SQLite transaction before harness delivery and updated to `applied` with the
  actual applied event `seq` after acknowledgement.

## 4. Capability declarations and simulated harnesses

`HarnessCapabilities` (strict, frozen, extra-forbid) declares per harness:
`harness` (`claude|codex|pi`), `cli_version`, `auth_status`
(`authenticated|unauthenticated`), `endpoint`, `mcp_support`,
`container_support`, `supports_realtime_inject`, `supports_process_snapshot`,
and `observation_scope` (`full|partial`). `preflight_report()` reports all
checks; preflight fails with `RECHECK_E_HARNESS_UNAUTHENTICATED` for
unauthenticated profiles and `RECHECK_E_HARNESS_UNAVAILABLE` for missing
CLI/endpoint or unknown harness.

`DeterministicHarnessRegistry(realtime_inject=True|False, overrides=...)`
provides deterministic simulated capability declarations for `claude`, `codex`
and `pi`, including both realtime-inject and no-realtime-inject configurations.
`SimulatedHarnessAdapter` mirrors session lifecycle, message delivery and
`message_id` dedupe; inject message records are persisted in
`control_inject_messages` and hydrated into a fresh adapter on restart.

## 5. Command semantics

### 5.1 Epoch / lease discipline

| Command | Increments epoch | Revokes old writer | New lease | Ledger events appended |
|---|---|---|---|---|
| `pause` | yes (+1) | yes | no (paused) | reconcile + pause event |
| `takeover` | yes (+1) | yes | target actor | reconcile + handoff event |
| `inject` (realtime) | **no** | no | unchanged | request + applied events |
| `inject` (degraded, no realtime) | yes (+1) | yes | same/new actor, new session segment | request + handoff + applied events |
| `resume` | yes (+1) | n/a (was paused/revoked) | actor | resume event |
| `review` | **no** | no | unchanged | none |
| `inspect` | **no** | no | unchanged | none |
| `fork` (source) | **no** | no | new branch epoch 1 | new branch scope init events only |

Any write using a previous epoch token is rejected with `RECHECK_E_EPOCH_STALE`
before any state change; stale write success count is strictly zero.

### 5.2 `pause`
Atomically (single `BEGIN IMMEDIATE` transaction): persist receipt, detect and
cancel uncommitted workspace drafts (reset isolated workspace to committed
snapshot; structured list + note recorded), reconcile all `dispatched`
operations to `outcome_unknown` without releasing reservations, increment epoch
and revoke the active lease, mark scope paused, record a checkpoint for the
committed snapshot, and append a control event. Old tokens are blocked from all
paid tool actions, ledger writes, workspace writes and merges. Repeating pause
with a new idempotency key persists a `failed` receipt.

### 5.3 `inspect`
Read-only authoritative view. Persists its own `inspect` receipt (as required
for every control command) but modifies no ledger event, scope version, lease,
budget, operation or workspace state. Returned fields include `epoch`,
`active_writer`, `paused`, `budget` (`initial/spent/reserved/remaining/available`),
`remaining_budget`, `spent_budget`, `reserved_budget`, `retry_count`,
`event_cursor`, `active_evidence_ids`, `pending_recheck_ids`,
`sealed_decision_ids`, `pending_operations`, `latest_handoff`,
`control_receipts`, `control_receipt_transitions`, identity, workspace refs,
capability matrix, `inject_messages`, `corruption_audit`, and `inspect_receipt`.

### 5.4 `inject`
- Realtime (`supports_realtime_inject=True`): tx1 persists `received` receipt +
  `intervention_requested` event; deterministic harness delivers the message to
  the active session and dedupes by `message_id`; tx2 persists
  `intervention_applied` event, `control_inject_messages` row and final
  `applied` receipt whose `effective_seq` is the applied event seq. Epoch and
  lease are unchanged. Replay by idempotency key returns the original receipt;
  same `message_id` with a different key and the same `content_hash` returns
  `applied` with `detail.deduplicated_by_message_id=true` and does not deliver
  twice. Same `message_id` with a *different* `content_hash` is rejected as an
  idempotency conflict (persisted `status="failed"` receipt with
  `error_code=RECHECK_E_IDEMPOTENCY_KEY_CONFLICT`, `effective_seq=null`) and
  changes no epoch, lease or delivered message.
- Degraded (`supports_realtime_inject=False`): stops the old session segment,
  increments epoch, revokes old lease, starts a new session/workspace from the
  committed snapshot, reconciles in-flight operations to `outcome_unknown`, and
  creates a `Handoff` with `degraded_mode=true` and `lost_uncommitted_note`
  naming the degraded reason and lost draft files. The control receipt records
  `degraded_mode=true`, `degraded_reason="harness_lacks_realtime_inject"`,
  `lost_uncommitted_note`, and the structured `lost_uncommitted` list.
  Committed state, remaining/spent/reserved budget, `retry_count` and pending
  operations are preserved verbatim. Message-id deduplication and conflict
  rejection (same `message_id` + different `content_hash` -> failed receipt
  with `RECHECK_E_IDEMPOTENCY_KEY_CONFLICT`, no epoch/lease/message changes)
  apply identically on this degraded path.

### 5.5 `review`
Starts a read-only `ReviewSession` from a committed snapshot and event cursor
(historical cursor selects the latest checkpoint at or before that cursor). The
command receipt is persisted with `effective_seq=cursor` but review never
increments epoch, never takes/revokes the lease, and appends no ledger event;
the main executor's token and expected version remain valid and it continues
writing normally. `ReviewSession.submit_decision`, `deduct_budget`,
`record_receipt`, `dispatch_tool`, `begin_operation`, `resolve_operation`,
`verify_operation`, `merge_workspace`, `commit_workspace`, `write_file`,
`delete_file`, `update_task_state`, `increment_retry_count`,
`prepare_tool_call` all raise `RECHECK_E_CONTROL_READ_ONLY` with zero state
changes. Read-only helpers: `read_events`, `read_snapshot_manifest`,
`list_committed_files`, `read_committed_file`, `inspect`.

### 5.6 `takeover`
Preflights target harness capabilities (failure persists a `failed` receipt
with unchanged epoch/lease). On success: cancels uncommitted drafts (recorded),
reconciles dispatched operations to `outcome_unknown`, grants a new lease
(epoch +1) to `target_actor`, creates a new isolated workspace restored from the
committed snapshot, and builds a portable `Handoff` containing goal, active
evidence, pending rechecks, sealed decisions, remaining budget, retry count,
workspace snapshot ref, workspace diff ref, pending operations, event cursor,
epoch, observation scope, degraded flag and lost-uncommitted note. The handoff
is strictly validated through the frozen P0.2 `Handoff` model and Draft 2020-12
JSON Schema, archived in `ObjectStore`, and recorded with a ledger event.
`control_handoffs` retains every handoff. Old writer's late ledger writes,
paid tool calls, workspace writes, commits and merges all receive
`RECHECK_E_EPOCH_STALE`.

### 5.7 `resume`
Before restoring, strictly compares the stored run identity (`task_data_hash`,
`task_config_hash`, `grading_policy_version`, `tool_versions`, `run_identity`)
against the supplied full `RunIdentity` or individual keyword fields. Any
mismatch persists a `failed` receipt with
`error_code=RECHECK_E_RESUME_PRECONDITION_MISMATCH` and `detail.mismatches`,
leaving scope paused, epoch/lease/budget/retry/pending untouched. Success
preflights harness capabilities, grants a new lease (epoch +1), opens a new
workspace/session segment from the committed snapshot, and appends a resume
event. Spent/remaining budget, reserved budget, `retry_count` and pending
operations are never reset (including after controller restart).

### 5.8 `fork`
Reconstructs committed state at `cursor` (`0 <= cursor <= current event
cursor`) from ledger events (budget snapshots, control state, per-operation
snapshots) and the latest consistent checkpoint at or before `cursor`, creates
a new independent branch ledger scope `(experiment_id, new_branch_id,
episode_id)` with its own lease (epoch 1), budget, workspace copy and control
state, and clones unresolved operations into the branch scope preserving their
`operation_id`, tool, status and reservation (`--new-branch` must be unused;
wrong cursor or existing branch persists a `failed` receipt). New branch budget:
`initial = inherited_remaining_available + sum(pending_reserved_cost)`,
`spent = 0`, `reserved = sum(pending_reserved_cost)`, so its
`remaining/available` equals the source's at `cursor` and all inherited pending
reservations are honored. The fork receipt is recorded on the source scope
(effective_seq = source event cursor, source epoch unchanged) with full detail.
Writes in either branch are completely isolated (scopes, budgets, workspaces,
control state, operations); pending operation resolution in one branch does not
affect the other.

## 6. Portable workspace snapshots, diffs and corruption fallback

`Workspace` is the independent workspace interface. It produces:

- `WorkspaceSnapshot` (`schema_version = recheck.workspace.snapshot.v1`):
  sorted entries with `path` (POSIX relative), `size_bytes`,
  `sha256` (`sha256:<hex>`), `object_ref` (`objects/<aa>/<62hex>`).
- `WorkspaceDiff` (`schema_version = recheck.workspace.diff.v1`): sorted
  `added|modified|deleted` entries relative to the scope's initial baseline
  snapshot, with content metadata for added/modified paths.

On every committed workspace commit, snapshot manifest, diff manifest and all
file content objects are archived atomically via `ObjectStore.put_bytes()` and
registered in the ledger `objects` table in the same control event transaction.
A checkpoint (`control_checkpoints`) referencing the committed snapshot is
recorded so fallback is always possible. `Handoff.workspace_snapshot_ref` and
`workspace_diff_ref` point to archived `objects/<aa>/<62hex>` manifests.

Safety before apply:
- Path escape (absolute paths, drive letters, `..`/`.` components, empty
  components, backslashes, NUL, symlinks, resolved paths outside root) raises
  `RECHECK_E_WORKSPACE_PATH_ESCAPE`.
- Case-only collisions anywhere in the path tree (same directory differing only
  by case, e.g. `Dir/file.txt` vs `dir/other.txt`) raise
  `RECHECK_E_WORKSPACE_CASE_CONFLICT`.
- All manifest paths, case rules, object hashes, byte sizes and content hashes
  are verified before any target file is touched; staging happens in the target
  parent directory and is swapped atomically (same-volume safe).

Corruption detection:
- `verify_snapshot_ref` re-verifies the manifest object digest, JSON parsing,
  strict model/schema, path/case safety, and every file content object digest
  and size; any failure raises `RECHECK_E_WORKSPACE_SNAPSHOT_CORRUPT`.
- `load_handoff` re-verifies the handoff object digest, JSON parsing, frozen
  P0.2 `Handoff` schema and id; when `scope` is supplied (and inside
  `recover_handoff`) it strictly requires the stored row scope and the
  deserialized `Handoff` `(experiment_id, branch_id, episode_id)` to equal the
  target scope, otherwise it raises `RECHECK_E_HANDOFF_CORRUPT`. Cross-scope
  handoffs are rejected immediately and never applied or used as fallback.
- Corrupt snapshots are never applied.
- `verify_diff_ref` re-verifies the diff object digest, JSON parsing and strict
  `WorkspaceDiff` model; `recover_handoff` checks `Handoff.workspace_diff_ref`
  whenever it is non-empty and reports corruption
  (`corruption_kind="workspace_diff"`) with audit + fallback on failure.

`recover_handoff(scope, handoff_id=None, *, actor=None, harness=None)`:
1. Strictly validates that both the stored handoff row and the deserialized
   `Handoff` object belong to the exact target `(experiment_id, branch_id,
   episode_id)`; any mismatch immediately raises `RECHECK_E_HANDOFF_CORRUPT`
   without touching the target scope.
2. Verifies the handoff object, the referenced workspace snapshot, and (when
   present) the referenced `workspace_diff_ref`.
3. On corruption, records a persistent `control_corruption_audit` row and a
   ledger audit event (`control_action="corruption_detected"`,
   `corruption_kind="workspace_snapshot"|"handoff_object"|"workspace_diff"`,
   rejected ref, fallback checkpoint id/cursor, new epoch, preserved
   budget/retry/pending).
4. Walks checkpoints newest-first and chooses the latest checkpoint whose
   snapshot verifies (falling back to baseline if needed); never applies the
   corrupt snapshot.
5. In the same fallback transaction, repairs control-plane references:
   `committed_snapshot_ref`/`committed_snapshot_digest` become the actually
   applied consistent snapshot, a fresh `committed_diff_ref`/
   `committed_diff_digest` is computed and archived relative to a still-valid
   baseline (or the fallback snapshot itself), and a recovery checkpoint is
   registered. The recovered segment can immediately run `pause`, `takeover`,
   `resume`, `commit_workspace` and `inject`.
6. Opens a new execution segment on a fresh isolated workspace restored from
   the chosen consistent checkpoint, increments epoch, grants a new lease, and
   preserves spent/reserved/remaining budget, `retry_count` and pending
   operations verbatim.
7. If the handoff/snapshot/diff are valid, restores from the handoff snapshot
   and reuses an active matching lease or opens a new segment.

## 7. Simulated handoff matrix

`recheck.control.simulation.run_handoff_fault_scenario(root, from_harness,
to_harness, fault)` and `run_full_matrix(root)` execute all 9 directed
handoffs (`{claude,codex,pi} x {claude,codex,pi}`) x 4 fault classes:

1. `pre_dispatch`: actor prepares a tool call + uncommitted draft -> takeover;
   draft/prepared call cancelled, zero budget loss, handoff workspace matches
   committed snapshot, successor completes follow-up work and commits.
2. `post_dispatch_lost_receipt`: `begin_operation` reserves budget, response
   lost -> takeover marks `outcome_unknown`, keeps reservation, includes
   `PendingOperationRef` in Handoff; dependent action blocked until
   `verify_operation` by `operation_id` settles or releases, then completes.
3. `stale_writer_late_arrival`: after takeover epoch+1, old token/epoch late
   receipt, dispatch, resolve, write, commit and merge attempts are 100%
   rejected with `RECHECK_E_EPOCH_STALE`; ledger/budget/events unchanged; new
   writer commits normally.
4. `corrupt_snapshot`: handoff-referenced snapshot object tampered -> detected,
   rejected, audited, fallback to earlier consistent checkpoint, budget spent/
   reserved/remaining, retry count and pending operations preserved, new
   segment continues execution.

## 8. Additive error codes

`RECHECK_E_CONTROL_INVALID_STATE`, `RECHECK_E_CONTROL_READ_ONLY`,
`RECHECK_E_WORKSPACE_PATH_ESCAPE`, `RECHECK_E_WORKSPACE_CASE_CONFLICT`,
`RECHECK_E_WORKSPACE_SNAPSHOT_CORRUPT`, `RECHECK_E_HANDOFF_CORRUPT`,
`RECHECK_E_HARNESS_UNAVAILABLE`, `RECHECK_E_HARNESS_UNAUTHENTICATED`,
`RECHECK_E_RESUME_PRECONDITION_MISMATCH`, `RECHECK_E_DEPENDENCY_BLOCKED`.
All earlier frozen protocol/ledger/graph error codes and P0.2 models/schemas
are unchanged.

## 9. Limitations

- Harnesses in P3.1 are deterministic local simulated adapters declaring the
  unified capability structure (CLI version/auth/endpoint/MCP/container/
  realtime-steering/process-snapshot); no real Claude Code, Codex or Pi process
  is launched (that is P3.2).
- `supports_process_snapshot` is declared and surfaced by the capability
  preflight/matrix, but P3.1 always uses the portable handoff/snapshot path.
- Filesystem tests run on the local POSIX volume; cross-volume behavior is
  handled by staging inside the target parent directory so atomic rename never
  crosses volumes, and case conflicts are detected logically before writes.
