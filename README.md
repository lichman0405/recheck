# Recheck

Recheck is a reproducible, evidence-revision agent benchmark and training environment.

## Requirements

- Python 3.12
- `uv`

## Reproducible Setup (Offline-Capable)

```bash
uv sync --frozen --offline
uv run recheck doctor
uv run recheck doctor --json
uv run pytest
```

If setting up on a fresh machine without a populated `uv` cache:

```bash
uv sync --frozen
uv run recheck doctor
uv run pytest
```

## Core Ledger (P1.1)

`recheck.core` provides a SQLite WAL authoritative event ledger with
content-addressed objects, transactional outbox, leases/epochs, idempotency
keys, budgets, external-operation intent/result records, crash recovery, and
state-view rebuild from events. See `docs/LEDGER_V1.md` for the full contract
and fault-injection points.

```bash
uv run --offline pytest -ra -v
```

## Dependency Graph & Evidence Revision (P1.2)

`recheck.core.graph` implements the event-sourced dependency graph with
`observed` / `declared` / `verified` edge kinds, orthogonal `visibility`,
`validity` (including version `supersedes`), and event-order-sensitive
`recheck_reasons`, conservative scope expansion with coverage gaps, cycle
rejection, cursor-addressed historical replay (`query_at`), an independent
naive reference test (500 fixed-seed random graphs), and P1.1 ledger/outbox
replay integration. See `docs/DEPENDENCY_GRAPH_V1.md` for the normative
contract.

## Pinned Upstream Baselines

`recheck doctor` checks the following optional sibling repositories (if present) against their pinned `main` commits without making any network or cloud calls:

- `verifiers`: `38dedcf463855636bc79bbcc25d0101cf45a6b84`
- `SURE`: `5e43d1e0e0ed9234debe7a4d35ff8f0c9338f3e7`
- `dagmem`: `a2cf0aa5f1e177bf14074e2d7c5a74477ec915a4`
