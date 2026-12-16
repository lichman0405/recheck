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

## Materials Environment & Independent Grader (P2.1)

`recheck.domains.materials` provides the deterministic two-stage A/B/C
materials environment and six-variant generator (baseline, unrelated
correction, unavailable report, exact MPa/kPa/GPa unit transform,
bidirectional threshold flips, and same-values/different-source). It exposes a
strictly public `Stage1View`, an explicit stage-1 seal -> stage-2 revocation
handshake, a hard-budget controlled tool gateway with immutable receipts, and
an exact `fractions.Fraction` calculator with decide-before-rounding
half-even output. `recheck.grading.materials` is the private grader reading
submissions plus runner receipts (never self-reported tool calls), enforcing
per-claim verdict/numeric/evidence/receipt checks, `false_accept` caps,
separate cost/auxiliary metrics, and checker-error exclusion from model error.
See `docs/MATERIALS_ENV_V1.md` for the frozen contract and the 500-scenario
independent differential replay:

```bash
uv run --offline python tests/materials_differential_runner.py \
  --seed 20261216 --count 500 --output /tmp/materials_differential_500.json
uv run --offline pytest -ra -v
```

## Verifiers Native Runner (P2.2)

The locked Verifiers build (`38dedcf463855636bc79bbcc25d0101cf45a6b84`,
wheel `verifiers-0.5.2.dev29-py3-none-any.whl`, SHA-256
`182d43c2a183e61c00e229392b5f33935ac90b3038bbd093669597853caae7bf`) is
integrated natively through the top-level plugin package `recheck_materials`
(`__all__ = ["RecheckMaterialsEnv", "RecheckMaterialsTaskset"]`). It provides:

- a `verifiers.v1.Taskset` / `Task` with strictly public Stage-1 and Stage-2
  `TaskData` (opaque `scenario_id` only; private scenarios stay in a
  server/scoring-side store);
- a task-level MCP `Toolset` exposing `fetch_instrument_report` whose budget,
  idempotency and immutable receipts live atomically in the P1.1 SQLite WAL
  `EventLedger` (never Verifiers' shared last-write-wins `state`);
- a custom `verifiers.v1.Env` orchestrating Stage-1 seal → Stage-2 notice +
  controlled tool rollout → `MaterialsGrader` finalization from persisted
  receipts;
- JSONL Trace export with saved receipt manifests/ledger copies and
  `python -m recheck.runners.offline` cold-start rescoring;
- `recheck.verifiers_lock` metadata/wheel-SHA verification helpers.

Core modules and `recheck doctor` still work without `verifiers` installed.
See `docs/VERIFIERS_RUNNER_V1.md` for the complete contract.

```bash
# Core-only environment (no verifiers installed)
uv sync --frozen --offline --python 3.12
uv run --offline recheck doctor --json
uv run --offline pytest -m "not verifiers" -ra

# Locked Verifiers environment (wheel verified offline)
# uv venv --python 3.12 /tmp/venv
# uv pip install --offline "$RECHECK_VERIFIERS_WHEEL" -e . pytest pytest-asyncio
# /tmp/venv/bin/python -m pytest -ra
```
