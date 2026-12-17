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

## Takeover Control & Portable Snapshots (P3.1)

`recheck.control` implements the independent takeover control plane persisted
on the P1.1 SQLite WAL `Ledger` + `ObjectStore`:

- seven control commands with persisted structured receipts, idempotent
  replay/conflict detection, and `received -> applied|failed` transitions:
  `pause`, `inspect`, `inject`, `review`, `takeover`, `resume`, `fork`;
- Python API (`ControlController`) and `recheck control <command>` CLI;
- unified `HarnessCapabilities` declarations for deterministic simulated
  `claude` / `codex` / `pi` adapters, including both realtime-inject and
  no-realtime-inject profiles;
- strict lease/epoch/budget/retry semantics: `pause` / `takeover` / degraded
  `inject` increment epoch and revoke old writers; realtime `inject` stays in
  session without epoch change and dedupes by `message_id` / idempotency key;
  read-only `review` and `inspect` never steal the lease or increment epoch;
  `resume` checks task data/config hashes, grading policy version, tool
  versions and run identity and never resets budget/retry; `fork` creates an
  isolated branch from an event cursor with inherited committed state, budget,
  retry count and pending operations;
- portable content-hash workspace snapshots/diffs archived in `ObjectStore`
  and embedded in strictly P0.2-schema-validated `Handoff` packages, with path
  escape / case-collision protection and corrupt snapshot/handoff detection,
  audit events, and consistent-checkpoint fallback that preserves budget,
  retry count and pending operations;
- deterministic 9 directed handoffs x 4 fault classes = 36-case matrix tests
  (`tests/test_handoff_matrix.py`) plus cross-process persistence tests.

See `docs/TAKEOVER_CONTROL_V1.md` for the normative contract.

```bash
uv run --offline pytest -m "not verifiers" -ra
uv run --offline recheck control --help
```

## Real Harness Integration (P3.2)

`recheck.harness` provides real Claude Code / Codex / Pi integration:

- `RealHarnessRegistry` probes real CLI versions, authentication availability,
  redacted endpoint identifiers (`https://[REDACTED_HOST]/...`), MCP, container,
  real-time steering, process-snapshot and observation-scope capabilities, and
  fails closed with `RECHECK_E_HARNESS_UNAVAILABLE` /
  `RECHECK_E_HARNESS_UNAUTHENTICATED`;
- `RealHarnessAdapter` runs real `claude -p`, `codex exec`, `pi -p` CLIs with
  nested Claude env scrubbed, `stdin=DEVNULL`, isolated workspaces, timeout and
  control-driven process-group termination, parsing structured output into
  strictly redacted traces;
- `ControlEnforcedGateway` is a loopback HTTP + standalone client + stdio MCP
  adapter that enforces `(scope, epoch, session_id, actor, lease_token)` on the
  P1.1 ledger, issues/verifies HMAC-SHA256 server-signed tokens (cross-checked
  against controller-side `observation_scope`), bypasses system/env proxies for
  loopback calls, atomically deducts budget, writes `operation_id`, `Receipt`
  and `Evidence` observation records with the report's actual integer version
  (`v2` -> `2`), and rejects stale/tampered tokens with
  `RECHECK_E_LEASE_STALE_EPOCH`/`RECHECK_E_OBSERVATION_SCOPE_FORBIDDEN`/
  `RECHECK_E_INVALID_VALUE` and zero ledger change;
- `ExternalSession` forces external free sessions to
  `observation_scope="partial"` and rejects any `full` claim with
  `RECHECK_E_OBSERVATION_SCOPE_FORBIDDEN`;
- `tests/p32_live_runner.py` drives all 9 directed real-harness handoffs,
  inject/pause/review control actions, partial observation and the desensitized
  replayable example; inference uses only public format validation and keeps
  every attempt trace, invoking the independent grader exactly once after both
  submissions are sealed; offline unit/contract tests use local executable
  shims and loopback gateways with zero skips.

See `docs/HARNESS_LIVE_V1.md` for the full contract.

```bash
uv run --offline python -m recheck.harness.capabilities --json
uv run --offline pytest -m "not verifiers" -ra
# Live (requires authenticated real CLIs + model endpoint):
# .venv/bin/python tests/p32_live_runner.py --out-dir evidence/P3.2/01 --work-dir /tmp/p32-work
```

## Real dagmem Projection & Memory Ablation (P4.1)

`recheck.memory` provides the unified memory interface with three controlled
arms (`no-memory`, `flat-log`, `dagmem`). The projector drives the real locked
Rust `dagmem` binary (`RECHECK_DAGMEM_BIN`, commit
`a2cf0aa5f1e177bf14074e2d7c5a74477ec915a4`) from the P1.1 transactional
outbox, maintains an independent `active`/`archived` visibility table,
branch-isolated stores, event<->record mappings, a watermark lag guard
(`RECHECK_E_PROJECTION_LAG`) and crash-replay reconciliation via `dagmem log`.
See `docs/MEMORY_V1.md` for the normative contract.

```bash
# Core offline tests (no Rust binary / no Verifiers required)
uv run --offline pytest -m "not verifiers and not dagmem" -ra
# Real binary contract, edge cases, rebuild and ablation tests
uv run --offline pytest -m dagmem -ra
# Evidence runner (real RECHECK_DAGMEM_BIN required)
uv run --offline python tests/p41_evidence_runner.py \
  --out-dir /tmp/p41-evidence --work-dir /tmp/p41-work
```

`@pytest.mark.dagmem` tests fail instead of skipping when the binary is absent.

## Training Admission & Data Lineage (P6.1)

`recheck.training` pins the `prime-rl` + compatible `verifiers` training stack,
freezes the `prime_rl_recheck_v1.toml` training configuration, enforces strict
whole-group admission with nine structured quarantine reason codes and
per-family rejection-rate monitoring, and provides a SQLite WAL lineage store
with backward trace to raw events, upstream evidence revocation propagation
and a hard checkpoint release gate (`RECHECK_E_LINEAGE_TAINTED`). See
`docs/TRAINING_ADMISSION_V1.md` and run:

```bash
uv run --offline python -m recheck.training.p61_audit --out-dir <dir>
```

## Real Single-Step RL Training Loop (P6.2)

`recheck.training.rl_loop` provides the P6.2 real single-step GRPO training
loop and deterministic greedy blind re-evaluation CLI.  Core imports remain
100% offline with no hard `torch`/`transformers`/`verifiers` dependency; GPU
imports are lazy inside `TorchPolicyBackend`.  It runs the real frozen
materials & software scenarios through a minimal tool harness with stage
isolation, hard budgets and immutable receipts; captures raw-precision
behavior-logprob streams; admits whole groups through the P6.1 gate; proves
logprob/position alignment and masked-token exclusion; performs a clipped
policy-gradient update with distributed gradient reduction; saves/reloads
`ckpt_p62_step1` and registers full lineage.  `eval-blind` emits exact P5.1
metrics overall and by domain plus re-gradable per-episode JSONL, and supports
`--scenario-ids-file` for arbitrary held-out slices without a formal key.  See
`docs/TRAINING_RL_LOOP_V1.md`.

```bash
uv run --offline pytest tests/test_p62_rl_loop.py -ra
# Real 4x RTX 3090 run (Phase 2):
# torchrun --nproc_per_node=4 --standalone -m recheck.training.rl_loop train-step \
#   --out-dir <dir> --backend torch --local-files-only --gpu-count 4
# torchrun --nproc_per_node=4 --standalone -m recheck.training.rl_loop eval-blind \
#   --out-dir <dir> --backend torch --local-files-only --checkpoint base --gpu-count 4
```
