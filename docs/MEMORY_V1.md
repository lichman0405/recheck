# Recheck Memory Layer & Real dagmem Projection · P4.1

This document is the normative contract for `recheck.memory`.

## 1. Single source of truth & event schema

The P1.1 `Ledger` is the sole authoritative event source. Memory events are
appended as `receipt_recorded` ledger events carrying:

```json
{
  "memory_event_schema": "recheck-memory-event-v1",
  "memory_event": {
    "kind": "record_added | record_superseded | record_revoked | record_confirmed | record_archived | record_unarchived",
    "record_id": "...",
    "record_type": "evidence | claim | note | ...",
    "text": "...",
    "inputs": ["declared model/memory inputs"],
    "verified_inputs": ["domain-verified inputs"],
    "supersedes": "old_record_id or null",
    "scope": {"domain", "source_id", "instrument_id", "is_complete"},
    "reason": "..."
  }
}
```

`record_added`/`record_superseded` create a new logical record version;
`record_superseded` also marks the old version superseded at that ledger seq.
Revocation and confirmation are ordered status events; archive/unarchive only
change visibility. Decoded events carry the authoritative ledger `seq` and
`event_id`.

## 2. Real dagmem CLI boundary

`DagmemClient` invokes the real Rust binary named by `RECHECK_DAGMEM_BIN`
(`--store <dir> --json ...`) with no Python fallback. Missing or non-executable
binaries raise `RECHECK_E_DAGMEM_UNAVAILABLE`. CLI exit code 2 errors are parsed
from `{"error":{"code","message"}}` into `DagmemCliError` with the original code
and exit code. Binary manifests record the binary SHA-256, `--version` output,
the locked repository SHA (`a2cf0aa5f1e177bf14074e2d7c5a74477ec915a4`) and the
observed repository HEAD.

## 3. Projector (`DagmemProjector`)

- Each `(experiment_id, branch_id)` owns an independent dagmem store directory
  and a projector write session; branch writes/revocations/confirmations never
  leak across branches.
- The projector SQLite state is a derived cache containing:
  - `event_mappings`: `event_id <-> dagmem_record_id` (plus status-event and
    target ids for status events);
  - `visibility` / `visibility_history`: independent `active` / `archived`
    table, never encoded in dagmem status;
  - `scope_watermarks` / `branch_stores.projected_seq`: projected sequence
    watermarks;
  - `records`, `applied_commits`, `inflight`, `query_sessions`.
- Projection is driven by the P1.1 transactional outbox
  (`fetch_outbox` / `acknowledge_outbox`). A non-memory ledger event advances
  the scope watermark and is acknowledged.
- Writes use a dedicated strict projector session that performs no reads; the
  projected body is `{"text", "recheck_event_id"}`. Because no observed/seen
  reads exist, dagmem text auto-promotion cannot inject false dependencies
  from shared template sentences.
- Reads use a separate read-check-off query session.

### 3.1 Watermark lag guard

Before any query (`collection_snapshot`, `search`, `context`, `trace_logical`,
`native_review`, `recheck_report`) the projector compares the per-scope and
per-branch `projected_seq` with `ledger.get_scope_version(scope)`. If
`projected_seq < ledger_seq`, reads fail with `RECHECK_E_PROJECTION_LAG` until
`project_pending()` catches up.

### 3.2 Crash replay

Before a dagmem side-effecting call the projector commits an `inflight` marker.
After the dagmem call it commits the mapping/records/visibility/watermark and
clears the marker, then acknowledges the ledger outbox.

- Crash after dagmem write, before local state commit: replay sees the inflight
  marker, inspects `dagmem log` for an orphan `put`/`status set` commit not in
  `applied_commits`, adopts its record/status-event id without re-issuing the
  write, and completes local state + acknowledgement.
- Crash after local state commit, before ledger acknowledgement: replay sees
  the existing mapping, skips the dagmem side effect, and only acknowledges.
- Crash before the dagmem call: replay sees the marker, finds no orphan commit,
  and applies normally.

## 4. Visibility vs validity/recheck

`visibility` (`active`/`archived`) is orthogonal to validity and recheck state.
Archiving changes only default retrieval (`search`/`context`) and never calls
dagmem `status set`. Archived records remain readable via dependency traversal
(`trace_logical`); revoking an archived upstream still marks downstream active
records as needing recheck; `unarchive` recomputes/reads validity from the
current event state rather than freezing a stale value.

## 5. Independent verification semantics

`recheck.memory.independence.evaluate_independent_state` implements required
recheck evaluation over memory events, independent of dagmem:

- verified dependency edges (`verified_inputs`) propagate invalidation
  (`upstream_revoked` / `upstream_superseded`) transitively through archived
  nodes; causal sequence is the max of upstream validity seq and path edge seq;
- declared `inputs` (model/memory claims) and native dagmem output are advisory
  and never establish or shrink the required recheck range;
- coverage-deficient nodes (`non-evidence` without a verified incoming edge,
  `incomplete_scope`, or `missing_scope`) conservatively expand recheck
  (`coverage_gap`, `via="scope"`) to overlapping-scope invalidating records
  using the P1.2 scope overlap rule;
- confirmation clears reasons with `seq <= confirmed_seq`; later revocations
  re-trigger recheck;
- reasons are deduplicated by `(kind, upstream, via, cause_status)` keeping the
  max seq, and sorted by `(seq, kind, upstream, via, cause_status)`.

Native dagmem `review` / `export` effective statuses are recorded separately as
advisory suggestions (`native_suggested`, `native_missed`,
`native_extra_unvalidated`).

## 6. Memory arms and ablation

`MemoryArm` exposes `prepare()`, `retrieve(query, limit, budget_chars)` and
`propose_recheck()`:

- `no-memory`: empty context/recheck, zero accesses/tokens.
- `flat-log`: append-only flat log, linear scan, one-hop direct-revoke scan,
  raw log-line context injection.
- `dagmem`: real projector + native dagmem `context`/`search`/`review`/`export`
  calls, required recheck from the independent evaluator with native advisory
  outputs recorded.

All arms read the same P1.1 event source and same active/archived visibility,
with identical query/context budgets. Token cost rule `TOKEN_RULE_V1`:
`deterministic_tokens(text) = 0 if empty else ceil(len(text) / 4)` over Unicode
code points; tool-output tokens count raw backend output text and injected
context tokens count agent-injected context text. Ground truth is generated by
the decoupled blind oracle `tests/memory_reference.py`.

## 7. Error codes (additive)

- `RECHECK_E_PROJECTION_LAG`
- `RECHECK_E_DAGMEM_UNAVAILABLE`
- `RECHECK_E_DAGMEM_CLI_ERROR`
- `RECHECK_E_MEMORY_EVENT_INVALID`
- `RECHECK_E_MEMORY_UNKNOWN_RECORD`
- `RECHECK_E_PROJECTION_STATE_CORRUPT`

## 8. Test isolation

`tests/conftest.py` registers the `dagmem` pytest marker without modifying
`pyproject.toml`. Tests marked `@pytest.mark.dagmem` fail immediately (never
skip) when `RECHECK_DAGMEM_BIN` is missing or non-executable. All other memory
core tests run offline without the Rust binary using an in-process stub backend
that is never used for evidence generation.
