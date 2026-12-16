# Recheck Core Ledger & Recovery · P1.1

The core package (`recheck.core`) implements the local authoritative event ledger
used by later material/software tasks. It is pure Python 3.12 standard library
(`sqlite3`, `hashlib`, `os`, `tempfile`, `threading`) plus the frozen P0.2
protocol models and the existing dependencies.

## 1. Directory layout

A `Ledger(root)` owns:

- `root/ledger.sqlite3`: SQLite database in WAL mode.
- `root/objects/<aa>/<62hex>`: content-addressed object archive (`aa` = first
  two hex characters of the SHA-256 digest, remaining 62 hex characters).

Every connection sets:

- `PRAGMA journal_mode=WAL`
- `PRAGMA synchronous=FULL`
- `PRAGMA foreign_keys=ON`
- `PRAGMA busy_timeout=<busy_timeout_ms>` (default 30000 ms)

All mutating transactions use `BEGIN IMMEDIATE`, serializing writers across
processes. Reads use deferred transactions for snapshot consistency.

## 2. Frozen protocol reuse

- Every appended `Event` and registered `Receipt` is validated through
  `parse_core_model` (strict `extra="forbid"`, finite numbers, UTC timestamps,
  inline `payload_hash` verification) and persisted as canonical JSON.
- Request/operation fingerprints use `canonical_hash`.
- Errors are raised as `ProtocolError` with `ProtocolErrorCode`.
  P1.1 adds additive ledger error codes to `ProtocolErrorCode`; every P0 code
  and all P0 protocol schemas are unchanged:
  - `RECHECK_E_IDEMPOTENCY_KEY_CONFLICT`
  - `RECHECK_E_LEASE_NOT_HELD`, `RECHECK_E_LEASE_EXPIRED`, `RECHECK_E_LEASE_HELD`, `RECHECK_E_EPOCH_STALE`
  - `RECHECK_E_VERSION_CONFLICT`
  - `RECHECK_E_BUDGET_NOT_INITIALIZED`, `RECHECK_E_BUDGET_ALREADY_INITIALIZED`, `RECHECK_E_BUDGET_EXCEEDED`
  - `RECHECK_E_OPERATION_EXISTS`, `RECHECK_E_OPERATION_NOT_FOUND`, `RECHECK_E_INVALID_TRANSITION`
  - `RECHECK_E_VERIFICATION_REQUIRED`
  - `RECHECK_E_OBJECT_NOT_FOUND`, `RECHECK_E_OBJECT_HASH_MISMATCH`
  - `RECHECK_E_OUTBOX_CURSOR_INVALID`, `RECHECK_E_LEDGER_CORRUPT`

## 3. Atomic transaction invariants

Each write method executes a single `BEGIN IMMEDIATE` transaction that:

1. Validates the presented `LeaseToken` (holder, token, epoch, expiry) against
   the scope's current lease. Non-holders, stale epochs, and expired leases are
   rejected before any state change.
2. Checks the idempotency key scoped by `(experiment_id, branch_id, episode_id)`:
   - same key + same canonical request fingerprint returns the originally stored
     receipt/event response (`replayed=True`) without charging, appending an
     event, writing outbox, or advancing version;
   - same key + different fingerprint (different `input_hash`, payload,
     `payload_bytes`, cost, tool, actor, operation id, status, output fields,
     etc.) raises `RECHECK_E_IDEMPOTENCY_KEY_CONFLICT` and modifies nothing.
3. Validates `expected_version` against the scope's current version
   (`RECHECK_E_VERSION_CONFLICT` on mismatch).
4. Applies conditional budget updates (`spent`, `reserved`) using SQL guards and
   table `CHECK (spent + reserved <= initial_budget)`.
5. Registers/updates the `Receipt` (and `OperationRecord` when applicable).
6. Appends the validated `Event` (`seq = expected_version + 1`) and one outbox
   row (`recheck.events.v1`) in the same transaction, and advances the scope
   version.
7. For `record_receipt` / `begin_operation` calls carrying `payload_bytes`, only
   computes the in-memory `ObjectRef` fingerprint/digest before the transaction.
   The object is archived with `ObjectStore.put_bytes()` inside the transaction
   only after lease/epoch, idempotency (non-replay), `expected_version`, budget,
   and protocol validation have all passed, immediately before
   `after_object_archive_before_commit` and `COMMIT`. Rejected calls (stale
   epoch, expired lease, version conflict, budget exceeded, idempotency
   conflict, validation error) and idempotent replays perform zero disk writes
   under `objects/`.

## 4. Leases

- `acquire_lease(exp, branch, ep, owner, ttl_seconds, force=False)`: exclusive
  acquire; rejects with `RECHECK_E_LEASE_HELD` if an active lease exists unless
  `force=True` (or `takeover_lease`). `ttl_seconds` must be a positive finite
  number; non-finite values (`NaN`, `Inf`, `-Inf`) raise
  `RECHECK_E_NON_FINITE_NUMBER`, and other non-positive/invalid values raise
  `RECHECK_E_INVALID_VALUE`. Every acquire after release/expiry/takeover
  increments `epoch` and issues a new random token.
- `renew_lease(token, ttl_seconds)`: validates holder/epoch/expiry and
  `ttl_seconds` (same positive-finite rule) and extends `expires_at` without
  changing epoch.
- `release_lease(token)`: validates holder (`owner`), token string, and epoch,
  then marks the lease revoked. A mismatched owner raises
  `RECHECK_E_LEASE_NOT_HELD` and leaves the active lease untouched.
- Any write using a previous epoch's token is rejected with
  `RECHECK_E_EPOCH_STALE`; forged/revoked/non-holder tokens raise
  `RECHECK_E_LEASE_NOT_HELD`; expired leases raise `RECHECK_E_LEASE_EXPIRED`.

## 5. Content-addressed object store

`ObjectStore.put_bytes(data)`:

1. Writes bytes to a temporary file under `<objects>/.tmp` and `fsync`s it.
2. Re-reads the temp file and verifies SHA-256 equals the expected content hash.
3. Atomically `os.replace`s into `<objects>/<aa>/<62hex>` and `fsync`s the target
   directory and objects root.
4. `ObjectRef.rel_path` is `objects/<aa>/<62hex>`; ledger commit registers the
   digest in the `objects` table inside the event transaction with
   `payload_ref = rel_path`.

If a process exits after object archive but before SQLite commit, the database
transaction rolls back and the file is an unreferenced orphan. `Ledger.recover()`
reports `orphan_objects`, `missing_objects` (committed digest but no file),
`corrupted_objects` (hash mismatch), and leftover `temp_files`. Orphans do not
affect the ledger or state view; re-submitting the same object adopts it.
`ObjectStore.get_bytes` always re-verifies the content hash.

## 6. Budget and operations

- `initialize_budget(token, amount=..., idempotency_key=..., expected_version=0)`
  creates the scope budget (idempotent replay supported; duplicate different key
  rejected).
- `reserve_budget` / `settle_budget` / `release_budget` are explicit wrappers
  over the external-operation protocol.
- External operation two-phase protocol:
  - `begin_operation(token, operation_id=..., idempotency_key=..., tool_name=...,
    input_hash=..., cost=..., expected_version=...)` records intent
    (`status="dispatched"`, reservation `reserved += cost`, receipt status
    `received`) plus event/outbox atomically.
  - `resolve_operation(..., status="applied"|"failed")` settles
    (`reserved -> spent`) or releases (`reserved -= cost`) the reservation and
    updates receipt/operation/event/outbox atomically.
  - `run_operation(...)` is a single-attempt helper: begin intent, invoke
    `execute()`, record result. Re-invoking `run_operation` for an existing
    intent raises `RECHECK_E_INVALID_TRANSITION` and never re-executes the
    external call.

### Crash recovery of external calls

`Ledger.recover()` transitions every `dispatched` operation to
`outcome_unknown` (append event + outbox, receipt status `outcome_unknown`) and
keeps its budget reservation in place. For an `outcome_unknown` operation:

- `resolve_operation` and `release_budget` raise
  `RECHECK_E_VERIFICATION_REQUIRED`.
- `verify_operation(token, operation_id=..., executed=True|False,
  idempotency_key=..., expected_version=..., executor_evidence=...)`:
  - `executed=True`: settles the existing reservation (`reserved -> spent`) with
    no extra deduction, status `applied`;
  - `executed=False`: releases the reservation, status `failed` with
    `error_code="verified_not_executed"`; a retry may then be dispatched with a
    new `operation_id` (reusing the old `operation_id` raises
    `RECHECK_E_OPERATION_EXISTS`).

## 7. State view rebuild

`online_state_view()` reads materialized tables (`scopes`, `budgets`, `receipts`,
`operations`, `events`, `objects`).

`rebuild_state_view()` reads **only** the `events` table, validates every Event,
and replays event payload snapshots (`ledger_action`, `receipt`, `operation`,
`budget`, `object_digest`) through pure reducer `recheck.core.view`.

`assert_view_consistent()` compares the canonical JSON bytes and SHA-256 of both
views and raises `RECHECK_E_LEDGER_CORRUPT` on any divergence.

## 8. Transactional outbox and projection watermarks

- Every committed event writes an outbox row in the same transaction (topic
  `recheck.events.v1`, canonical Event JSON).
- `fetch_outbox(after_cursor=0, limit=...)` returns ordered entries by
  `outbox_id > cursor`.
- `consume_outbox(projector, reducer=None, batch_size=None)` applies pending
  events in one `BEGIN IMMEDIATE` transaction, records applied event ids
  (`projection_applied`, unique per `(projector, event_id)`), updates
  `projection_watermarks(last_outbox_id, last_event_id, applied_count)` and
  `projection_state`. Default reducer is the same event reducer used by
  `rebuild_state_view`, so the projected state canonical digest equals the
  rebuilt view digest. Re-running is a no-op (idempotent cursor).
- `acknowledge_outbox(projector, outbox_id, state=...)` supports external/at-least-once
  consumers: duplicate acknowledgement returns `applied=False`, out-of-order
  cursor advances raise `RECHECK_E_OUTBOX_CURSOR_INVALID`.

## 9. Deterministic fault hooks (test-only)

Write methods accept optional `fault_hook: Callable[[str], None]`. The default is
`None` (no effect). Hook points invoked at exact boundaries:

- `after_object_archive_before_commit` (inside the SQLite transaction after all
  writes and object archive, immediately before `COMMIT`)
- `after_commit_before_return` (after `COMMIT`, before returning to caller)
- `after_commit_before_projection` (outbox pending, before any projection)
- `after_intent_commit_before_dispatch` (external operation intent committed,
  before `execute()`)
- `after_external_dispatch_before_response` (`execute()` returned side effect,
  before result persistence)
- `after_outbox_apply_before_commit` (inside projection transaction before
  `COMMIT`)

The P1.1 test suite uses real subprocesses with `os._exit(137)` at these exact
points (never ordinary exceptions) and verifies recovery, no duplicate side
effects, reservation retention, verification gating, and view digest equality.
