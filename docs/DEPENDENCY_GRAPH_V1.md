# Recheck Dependency Graph & Evidence Revision · P1.2

This document is the normative contract for `recheck.core.graph`
(`src/recheck/core/graph.py`). It defines three dependency edge kinds, three
orthogonal node states, deterministic event-order-sensitive recheck semantics,
conservative scope expansion, cycle rejection, cursor-addressed history
replay, and the P1.1 ledger adapter.

All core rules are pure functions over ordered graph events:

- `new_graph_state()` returns an empty raw reducer state.
- `validate_graph_event(event)` validates and normalizes one event.
- `apply_graph_event(state, event)` is a pure reducer returning a new state; it
  never mutates the input state and raises `ProtocolError` on any rejection.
- `compute_graph_snapshot(state)` derives the full snapshot from a state.
- `rebuild_graph_snapshot(events, cursor=None)` replays a prefix and returns
  the snapshot.
- `graph_snapshot_digest(snapshot)` returns `sha256:<64-hex>` over the
  canonical JSON of the snapshot.

`DependencyGraph` is a validated event accumulator and thin facade over these
pure functions. Every write method validates and applies exactly one event
atomically; any rejected write leaves both the event stream and snapshot
byte-for-byte unchanged.

## 1. Graph model

### 1.1 Nodes

A node has:

| Field | Meaning |
|---|---|
| `node_id` | non-empty unique string |
| `kind` | non-empty string; exactly `"evidence"` denotes a primary source record, any other value (conventionally `"claim"`) denotes a derived conclusion |
| `scope` | `SourceScope` or `null` |
| `visibility` | `"active"` or `"archived"` (orthogonal to validity) |
| `validity` | one of the validity statuses below |
| `supersedes` | id of the older node this node replaces, or `null` |
| `superseded_by` | ordered list of newer node ids that replaced this node |

`visibility` and `validity` are never merged into a single `effective` field.

`SourceScope` is a strict object with exactly these keys:

```json
{
  "domain": "materials",
  "source_id": "srcA",
  "instrument_id": "inst1",
  "is_complete": true
}
```

- `domain`: non-empty string (required).
- `source_id`, `instrument_id`: `null` or non-empty string.
- `is_complete`: boolean (`true`/`false`; integers are rejected).
- Unknown scope keys are rejected (`ProtocolError`, `RECHECK_E_INVALID_VALUE`).

### 1.2 Three edge kinds

Edges are directed **upstream -> downstream** (`upstream` is depended on by
`downstream`). An edge is an immutable record `{upstream, downstream, kind, seq}`
where `seq` is the sequence number of the `edge_added` event.

| `kind` | Semantics | Propagates invalidation? |
|---|---|---|
| `observed` | access/looked-at record only | **No** |
| `declared` | claimed adoption/dependency (model-proposed) | **Yes** |
| `verified` | domain-verified dependency | **Yes** |

- `observed` edges never trigger downstream recheck. They become propagating
  only if a separate `declared` or `verified` edge is added for the pair.
- `declared` and `verified` edges both propagate invalidation.
- A duplicate edge triple `(upstream, downstream, kind)` is rejected with
  `RECHECK_E_DUPLICATE_EDGE`. The same ordered pair may carry multiple
  distinct kinds; propagation still yields one reason per upstream node.
- Model-proposed `declared` edges and `observed` edges cannot shrink the
  independent scope-based recheck range: adding either kind is monotone
  non-shrinking for `recheck_nodes`; see §5.

### 1.3 Three orthogonal independent states

1. **Visibility** (`visibility`): `"active"` | `"archived"`.
   - Archiving changes only `default_visible_nodes` and `visible_nodes()`.
   - Archived nodes remain in `snapshot["nodes"]`, remain readable by id
     (`get_node`), remain readable along dependency edges, and are traversed
     normally by propagation and scope expansion.
   - Revoking an archived upstream, or propagating through archived
     intermediate nodes, still marks downstream nodes as needing recheck.
   - Unarchiving changes visibility back to `"active"`; validity and
     `recheck_reasons` are always computed from current upstream state and the
     event history, so they remain exact before and after archive/unarchive.
   - `default_visible_nodes` = sorted list of nodes with `visibility == "active"`
     (validity is deliberately **not** filtered here).

2. **Validity** (`validity`):
   `"valid"` | `"revoked"` | `"superseded"` | `"insufficient_evidence"` |
   `"refuted"` | `"checker_error"` | `"uncovered"`.
   - Initial node validity may be `valid` or any of the other statuses except
     `"superseded"`.
   - `set_validity` accepts any status except `"superseded"`. Every status
     event records a new `validity_seq` and appends
     `{"seq": seq, "validity": status}` to `validity_history`, even if the
     status value is unchanged (a repeated revocation is a new event).
   - `"superseded"` is produced only by `node_superseded` / `supersede(old, new)`.
   - Validity does not change visibility; both coexist independently.

3. **Recheck state** (`recheck_reasons`, derived `needs_recheck`):
   - `recheck_reasons` is a deterministically ordered list of reason objects.
   - `needs_recheck` is exactly `len(recheck_reasons) > 0`.
   - `coverage_gaps` is a separate per-node sorted list of static coverage
     limitation codes (see §4); it does not by itself set `needs_recheck`.
   - A node may simultaneously be `validity == "valid"` and
     `needs_recheck == true` (for example, a claim whose upstream was revoked).

### 1.4 Version replacement (`supersedes`)

- `supersede(old_id, new_id)` / event `node_superseded` requires both nodes to
  exist, `old_id != new_id`, `old.superseded_by` to be empty, and
  `new.supersedes` to be `null`. It also rejects a supersedes cycle with
  `RECHECK_E_DEPENDENCY_CYCLE`.
- Applying the event sets `old.validity = "superseded"`,
  `old.validity_seq = seq`, appends a `"superseded"` entry to
  `old.validity_history`, appends `new_id` to `old.superseded_by`, and sets
  `new.supersedes = old_id`. Old version history and its node entry are never
  removed.
- The supersede event is an invalidation event for the old node and triggers
  downstream recheck (`upstream_superseded`) and scope rules like any other
  invalidation.
- A newer version may later be superseded by an even newer version (chain);
  each version retains its complete `validity_history`.

## 2. Event stream and reducer

Events are `GraphEvent(seq, kind, payload)`. `seq` starts at 1 and is strictly
contiguous (`seq == previous + 1`). The event cursor is the last applied `seq`;
cursor 0 is the empty graph. Payloads are finite JSON objects with exact keys
(unknown/missing keys rejected).

| `kind` | Exact payload keys | Effect |
|---|---|---|
| `node_added` | `node_id`, `kind`, `scope`, `validity` | Create node with `visibility="active"`, `supersedes=null`, `superseded_by=[]`, `created_seq=validity_seq=scope_seq=seq`, `confirmed_seq=0`, history `[{seq, validity}]`. Reject duplicate node id with `RECHECK_E_DUPLICATE_NODE`. |
| `node_archived` | `node_id` | `visibility = "archived"` (idempotent). |
| `node_unarchived` | `node_id` | `visibility = "active"` (idempotent). |
| `scope_set` | `node_id`, `scope` | Replace scope and set `scope_seq = seq`. |
| `edge_added` | `upstream`, `downstream`, `kind` | Validate nodes, kind, self-loop, duplicate triple, and cycle; append edge `{upstream, downstream, kind, seq}`. |
| `validity_set` | `node_id`, `validity` | Set validity (not `"superseded"`), `validity_seq = seq`, append history entry. |
| `node_superseded` | `node_id` (old), `superseded_by` (new) | Version replacement as in §1.4. |
| `node_confirmed` | `node_id` | Set `confirmed_seq = seq` (the confirmation barrier; does not alter validity or visibility). |

Unknown node ids in any node-referencing event raise `RECHECK_E_UNKNOWN_NODE`.
Unknown event kinds or malformed payloads raise `RECHECK_E_INVALID_GRAPH_EVENT`.
Invalid scope values or self-supersede raise `RECHECK_E_INVALID_VALUE`.
Invalid supersede transitions raise `RECHECK_E_INVALID_TRANSITION`.

### 2.1 DAG integrity and cycle rejection

On `edge_added(upstream, downstream, kind)`:

1. Reject self-loop (`upstream == downstream`) with
   `RECHECK_E_DEPENDENCY_CYCLE`.
2. Reject duplicate exact triple with `RECHECK_E_DUPLICATE_EDGE`.
3. Reject if there is already any directed path from `downstream` to
   `upstream` in the existing graph with `RECHECK_E_DEPENDENCY_CYCLE`.

Cycle detection considers **all existing edges of every kind** (`observed`,
`declared`, `verified`), **all nodes** active or archived, and multi-hop paths.
Rejection is atomic: graph state, event stream, cursor, snapshot, and digest
are unchanged (the pure reducer raises without mutating input state).

## 3. Snapshot schema and ordering

`compute_graph_snapshot` returns:

```json
{
  "schema": "recheck-dependency-graph-v1",
  "cursor": 12,
  "nodes": { "<node_id>": { ...node snapshot... } },
  "edges": [ {"upstream": "...", "downstream": "...", "kind": "verified", "seq": 3} ],
  "default_visible_nodes": ["..."],
  "recheck_nodes": ["..."],
  "coverage_gap_nodes": ["..."]
}
```

Ordering (deterministic):

- `nodes` keys are sorted ascending by `node_id` in the canonical JSON.
- `edges` sorted by `(upstream, downstream, kind)`.
- `default_visible_nodes`: sorted active node ids.
- `recheck_nodes`: sorted node ids with `needs_recheck == true`.
- `coverage_gap_nodes`: sorted node ids with non-empty `coverage_gaps`.
- Each `recheck_reasons` list is sorted ascending by
  `(seq, kind, upstream, via, cause_status)`.
- `coverage_gaps` sorted lexicographically.

Node snapshot fields:

```json
{
  "node_id": "D",
  "kind": "claim",
  "visibility": "active",
  "validity": "valid",
  "scope": {"domain": "materials", "source_id": "srcA", "instrument_id": "inst1", "is_complete": true},
  "supersedes": null,
  "superseded_by": [],
  "needs_recheck": true,
  "recheck_reasons": [
    {
      "kind": "upstream_revoked",
      "upstream": "U",
      "seq": 7,
      "via": "dependency",
      "cause_status": "revoked"
    }
  ],
  "coverage_gaps": [],
  "confirmed_seq": 0,
  "validity_seq": 4,
  "scope_seq": 1,
  "created_seq": 1,
  "validity_history": [{"seq": 1, "validity": "valid"}]
}
```

`graph_snapshot_digest(snapshot)` =
`sha256:<hex>` of `canonical_json_str(snapshot)` UTF-8 bytes, where canonical
JSON is sorted keys, compact separators, UTF-8, `ensure_ascii=False`.

## 4. Coverage gaps

For each node `D` (computed from current graph metadata, independent of
recheck reasons):

| Gap code | Condition |
|---|---|
| `missing_scope` | `D.scope is null` |
| `incomplete_scope` | `D.scope is not null` and `D.scope.is_complete is false` |
| `missing_reliable_dependency` | `D.kind != "evidence"` and there is **no** incoming edge of kind `verified` from any upstream node (archived upstreams count) |

`coverage_gaps[D]` is the sorted list of applicable codes. `kind == "evidence"`
is treated as a primary source that does not require upstream dependency edges.
`observed` and `declared` incoming edges do not satisfy
`missing_reliable_dependency`.

## 5. Scope overlap and propagation semantics

### 5.1 Scope overlap

`scopes_overlap(a, b)`:

1. If `a is null` or `b is null`: `true` (missing scope is unbounded and matches
   every invalidated node, regardless of domain).
2. If `a.domain != b.domain`: `false`.
3. If `not a.is_complete` or `not b.is_complete`: `true` (incomplete scope is
   broadened to the whole domain).
4. Both complete and same domain:
   - Consider only key axes (`source_id`, `instrument_id`) that are non-null
     on **both** sides ("comparable axes").
   - `true` if both have non-null `source_id` and they are equal;
   - `true` if both have non-null `instrument_id` and they are equal;
   - `false` only if at least one comparable axis exists and **all** comparable
     axes differ (disjointness is proven);
   - `true` if no comparable axis exists (for example, one side has only
     `source_id` and the other only `instrument_id`, or either scope has both
     key axes `null`) — overlap cannot be disproven, so the conservative result
     is overlap.

### 5.2 Invalidating statuses

Every validity except `"valid"` is invalidating:
`revoked`, `superseded`, `insufficient_evidence`, `refuted`, `checker_error`,
`uncovered`. The corresponding dependency reason kind is
`upstream_<status>`:

| Upstream validity | `kind` for dependency reason |
|---|---|
| `revoked` | `upstream_revoked` |
| `superseded` | `upstream_superseded` |
| `insufficient_evidence` | `upstream_insufficient_evidence` |
| `refuted` | `upstream_refuted` |
| `checker_error` | `upstream_checker_error` |
| `uncovered` | `upstream_uncovered` |

### 5.3 Snapshot reason derivation (exact definition)

For every node `U` whose **current** validity is invalidating:

**A. Dependency propagation**

- Walk edges of kind `declared` or `verified` only (direction upstream to
  downstream), ignoring visibility (archived nodes and archived intermediates
  are traversed normally) and ignoring `observed` edges.
- For every downstream node `D != U` reachable from `U` by at least one
  propagating edge, define
  `path_edge_max(U, D)` = the maximum, over all directed paths from `U` to
  `D` using propagating edges, of the maximum `edge.seq` along that path.
- `causal_seq = max(U.validity_seq, path_edge_max(U, D))`.
- Add candidate reason:

```json
{
  "kind": "upstream_<U.validity>",
  "upstream": "U",
  "seq": causal_seq,
  "via": "dependency",
  "cause_status": "<U.validity>"
}
```

There is exactly one such candidate per `(U, D)` regardless of how many paths
or edges connect them (diamonds never duplicate reasons or edges).

**B. Conservative scope expansion**

- For every node `D != U` with non-empty `coverage_gaps[D]` and
  `scopes_overlap(D.scope, U.scope)`:
  - There is **no** edge-based insulation exemption for coverage-deficient
    nodes. A node is exempt from this scope expansion only when
    `coverage_gaps[D] == []`, i.e. it has a complete scope, is not missing its
    scope, and (for non-evidence nodes) has a domain-`verified` incoming
    dependency edge. Such a node is already skipped above because its
    coverage-gap list is empty.
  - Adding a model-proposed `declared` edge or an `observed` edge can never
    remove a coverage gap and therefore can never shrink `recheck_nodes`; in
    particular, a new `ClaimRevision` with only a `declared` (or `observed`)
    dependency still has `missing_reliable_dependency` and remains subject to
    conservative scope expansion from an invalidated old version. Adding any
    `declared` or `observed` edge to any graph satisfies
    `recheck_nodes(G + edge) ⊇ recheck_nodes(G)`.
  - Add candidate reason:

```json
{
  "kind": "coverage_gap",
  "upstream": "U",
  "seq": causal_seq,
  "via": "scope",
  "cause_status": "<U.validity>"
}
```

where `causal_seq = max(U.validity_seq, U.scope_seq, D.scope_seq)`.

**C. Per-node resolution and confirmation barrier**

For each node `D`:

1. Collect all candidate reasons from step A and B.
2. Deduplicate by identity `(kind, upstream, via, cause_status)`, keeping the
   candidate with the largest `seq`.
3. **Filter out** every candidate with `seq <= D.confirmed_seq`.
4. Sort ascending by `(seq, kind, upstream, via, cause_status)`.
5. `needs_recheck = len(recheck_reasons) > 0`.

Consequences:

- `revoke -> confirm -> revoke`: the first revocation has `validity_seq = s1`;
  confirmation sets `confirmed_seq = c > s1`, clearing all reasons; a second
  revocation of the same node is a new event with `validity_seq = s2 > c`, so
  reasons reappear with `seq = s2`. State cannot be guessed from the final set
  of validity values alone.
- Adding a new propagating edge/path or changing a scope after confirmation
  produces a causal sequence newer than `confirmed_seq`, re-triggering recheck.
- Restoring an upstream to `"valid"` removes its candidates (current status is
  valid); a later invalidation triggers again.
- Confirmation clears all currently known reasons for that node (multi-parent
  or multi-upstream), but a later new event on any upstream triggers again.

## 6. Historical query by event cursor

`DependencyGraph.query_at(cursor)` returns the snapshot after applying the
first `cursor` events (`cursor` in `0..N`; 0 is the empty script):

- `snapshot["cursor"] == cursor`.
- `query_at(N) == snapshot()`.
- Out-of-range or non-integer/boolean cursors raise
  `RECHECK_E_INVALID_VALUE`.
- Historical queries never mutate the current snapshot or event stream.
- `query_at_digest(cursor)` returns the snapshot digest at that cursor.
- `rebuild_graph_snapshot(events, cursor)` provides the same result from a
  bare ordered event stream.

## 7. P1.2 protocol error codes (additive)

Added to `ProtocolErrorCode`; all P0 and P1.1 codes are unchanged:

- `RECHECK_E_DEPENDENCY_CYCLE`
- `RECHECK_E_UNKNOWN_NODE`
- `RECHECK_E_DUPLICATE_NODE`
- `RECHECK_E_DUPLICATE_EDGE`
- `RECHECK_E_INVALID_GRAPH_EVENT`

All rejections raise the frozen `ProtocolError` type.

## 8. P1.1 ledger and outbox integration

Graph events can be stored as P1.1 ledger events without modifying P1.1
semantics:

- `encode_graph_event_for_ledger(graph_event)` returns
  `{"graph_event_schema": "recheck-dependency-graph-event-v1", "graph_event":
  graph_event.to_dict()}`. Pass this dict as the `payload=` argument of
  `Ledger.record_receipt` (typically `cost=0`).
- `decode_graph_event_from_ledger(ledger_event)` extracts the `GraphEvent` from
  `event.payload["request_payload"]`, returning `None` for unrelated ledger
  events (for example budget initialization rows).
- `graph_from_ledger_events(ledger_events)` filters and replays the events into
  a `DependencyGraph`; graph event `seq` values remain contiguous 1..N.
- The same decode function works with events read from the transaction outbox
  (`fetch_outbox`) or consumed via a custom `consume_outbox` reducer.

## 9. Conformance and differential testing

`tests/graph_reference.py` contains an independent naive reference model that
shares no propagation/index/snapshot code with `recheck.core.graph`: it replays
event history into plain dictionaries and brute-force enumerates paths from
scratch. The fixed-seed generator (`seed=20261216`, 500 graphs) covers
multi-parent, diamond, archive/unarchive, version replacement with new claim
revisions, revoke-confirm-revoke, mixed `observed`/`declared`/`verified` edges,
missing/incomplete scopes, complete scopes with disjoint/partially-absent key
axes, and coverage gaps. Tests require 500/500 zero differences item-by-item
for `visibility`, `validity`, `needs_recheck`, `recheck_reasons`,
`coverage_gaps`, and `default_visible_nodes`, plus cursor-by-cursor replay
equality for every cursor `0..N`. They also assert the monotonicity property
that adding any `declared` or `observed` edge never removes a node from
`recheck_nodes`.
