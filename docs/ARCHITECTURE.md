# Recheck Architecture & Specification Map

> **Language**: English (this file) | [简体中文](ARCHITECTURE.zh-CN.md) | [README](../README.md) | [User Guide](USER_GUIDE.md) | [CLI Reference](CLI_REFERENCE.md) | [Examples](../examples/README.md)

This document maps the layers of Recheck, the invariants that hold across
layers, the source tree, and the 14 normative `docs/*_V1.md` specifications.

## 1. System Architecture

```text
+-----------------------------------------------------------------------------------+
|                           DELIVERY & REPRODUCIBILITY                              |
|  recheck.delivery.repro_demo | recheck.delivery.viz | package | leak scan | examples/ |
+-----------------------------------------------------------------------------------+
                                    ^
+-----------------------------------------------------------------------------------+
|                    TRAINING ADMISSION, LINEAGE & RL LOOP                          |
|  recheck.training.lock      (prime-rl + verifiers stack lock, frozen config)      |
|  recheck.training.admission (strict whole-group gate, 9 quarantine reason codes)  |
|  recheck.training.lineage   (SQLite WAL lineage, revocation propagation, release) |
|  recheck.training.rl_loop   (P6.2 single-step loop + eval-blind + strict metrics) |
+-----------------------------------------------------------------------------------+
                                    ^
+-----------------------------------------------------------------------------------+
|                    FROZEN EVAL & EXPERIMENTS                                      |
|  recheck.eval.datasets  (1,800 dual-domain scenarios, 900 groups)                 |
|  recheck.eval.manifest  (recheck-split-v1 60/20/20, split isolation, formal key)  |
|  recheck.eval.grading   (materials + software grading adapters, receipt trust)    |
|  recheck.eval.metrics   (structured metrics, zero-denominator NA, exceptions)     |
|  recheck.eval.anticheat (6 policies, false-accept cap, criteria)                  |
|  recheck.experiments.*  (cohort, budget guard, gateway, runner, p52_analysis)     |
+-----------------------------------------------------------------------------------+
                                    ^
+-----------------------------------------------------------------------------------+
|              TAKEOVER CONTROL, HARNESSES & MEMORY                                 |
|  recheck.control.*      (pause/inspect/inject/review/takeover/resume/fork,        |
|                          receipts, snapshots/diffs, simulated harnesses)          |
|  recheck.harness.*      (capabilities, real claude/codex/pi adapters, loopback    |
|                          control-enforced gateway, stdio MCP, redaction)          |
|  recheck.memory.*       (no-memory / flat-log / real dagmem projection & arms)    |
+-----------------------------------------------------------------------------------+
                                    ^
+-----------------------------------------------------------------------------------+
|                    DOMAINS & INDEPENDENT GRADERS                                  |
|  recheck.domains.materials (Stage1View, seal->release, budgeted tool gateway,     |
|                              exact Fraction arithmetic, 6 variants)               |
|  recheck.grading.materials (private independent grader, receipts only)            |
|  recheck.domains.software  (SURE JsonReport v3, fixed-check receipts, repair      |
|                              contract, fine-grained reuse, case-sensitivity)      |
|  recheck_materials         (Verifiers native Taskset/Task/Env/MCP Toolset plugin)  |
|  recheck.runners.*         (materials runtime, Trace export, offline cold rescore)|
+-----------------------------------------------------------------------------------+
                                    ^
+-----------------------------------------------------------------------------------+
|                    CORE: SQLITE WAL LEDGER & DEPENDENCY GRAPH                     |
|  recheck.core.ledger    (events, content-addressed objects, outbox, leases,       |
|                          epochs, idempotency, hard budgets, recovery, views)      |
|  recheck.core.graph     (evidence-sourced dependency graph: observed/declared/    |
|                          verified edges, visibility x validity x recheck,         |
|                          cursor replay, conservative scope expansion)             |
+-----------------------------------------------------------------------------------+
                                    ^
+-----------------------------------------------------------------------------------+
|                    PROTOCOL & SPLIT (FROZEN v1.0.0)                               |
|  recheck.protocol.*     (strict pydantic models, JSON Schemas, canonical JSON,    |
|                          recheck-split-v1 HMAC-SHA256 split, fail-closed keys)    |
+-----------------------------------------------------------------------------------+
```

Data flows upward: every higher layer consumes immutable protocol models and
ledger/graph primitives; lower layers never import optional integrations or
upper-layer experiment code.

The delivery layer also provides `recheck.delivery.viz` (`recheck viz` /
`python -m recheck.delivery.viz`): a pure-standard-library + core-`recheck`
renderer that reads the sanitized P7.1 example and optional P5.2 / P4.1 / P6.2
artifacts read-only and emits one self-contained offline HTML file (inline CSS,
inline SVG, inline JavaScript, sanitized script-escaped JSON, zero external
URLs). View D recomputes true P6.2 `strict_pass_rate` from `outcome.perfect`
through `_recompute_p62_episode_pass_stats` rather than the historical aliased
field, and generation fails closed if the output leak scan is non-zero.

## 2. Core Design Invariants

1. **Stage isolation and sealing.** Stage 1 exposes only `Stage1View`. Stage 2
   is released only after a matching immutable `Stage1Seal`; the sealed
   submission hash and view hash bind the handshake. Future revisions, hidden
   answers, and private truth never appear in public inputs.
2. **Immutable runner receipts.** Graders trust only receipts produced by the
   runner-side tool/check gateway, never self-reported tool calls, receipts,
   recheck sets, or evidence IDs embedded in a model submission. Fabricated
   attempts are rejected and counted.
3. **Atomic SQLite WAL budgets.** Budget initialization, reservation, deduction,
   idempotent receipt replay, lease/epoch checks, and outbox writes execute in
   atomic SQLite WAL transactions. Over-budget attempts fail with
   `RECHECK_E_BUDGET_EXCEEDED` and add zero events.
4. **Fail closed on missing keys and optional binaries.** Missing
   `RECHECK_GRADER_SPLIT_KEY_FILE` for `formal_blind` raises
   `RECHECK_E_MISSING_FORMAL_SPLIT_KEY` with no fallback to the public test key.
   Missing `RECHECK_DAGMEM_BIN`, `RECHECK_SURE_BIN`, or the locked Verifiers
   wheel fails explicitly (never skips) when optional integration paths are
   requested.
5. **Orthogonal visibility, validity, and recheck state.** Dependency-graph
   nodes track three independent dimensions: `visibility`
   (`active`/`archived`), `validity` (including version `supersedes`), and
   derived `needs_recheck`/`recheck_reasons`. Archiving hides a node from
   default visibility but does not erase its propagation semantics.
6. **Epoch fencing and lease ownership.** Takeover/resume/pause advance the
   epoch and revoke or grant leases. Any action carrying a stale epoch or lease
   is rejected with `RECHECK_E_EPOCH_STALE` and leaves zero state change.
7. **Event-sourced determinism.** Ledger state views, dependency-graph
   snapshots, and historical cursors are pure functions of the ordered event
   stream; rebuilding from events must match the online view byte-for-byte and
   by canonical digest.
8. **Split isolation.** `recheck-split-v1` groups scenarios into 60/20/20
   train/dev/blind splits by atomic group; cross-split reuse verification and
   public/private non-leakage checks are enforced by the frozen manifest.

## 3. Source Tree Map

```text
src/
├── recheck/
│   ├── cli.py                      # `recheck` CLI: doctor, schema export, validate, demo, viz, control
│   ├── doctor.py                   # offline environment/pin diagnostics
│   ├── pins.py                     # pinned upstream repo SHAs
│   ├── verifiers_lock.py           # locked Verifiers wheel metadata/verification
│   ├── protocol/                   # core.py models, schemas, canonical JSON, errors, split, writer
│   ├── core/                       # ledger.py, graph.py, objects.py, outbox.py, lease.py, view.py, models.py
│   ├── domains/
│   │   ├── materials/              # scenario.py, exact.py, environment.py, models.py
│   │   └── software/               # json_report.py, checkers.py, repair_contract.py,
│   │                               # sure_cli.py, workspace_case.py, control_reuse.py, fixtures.py
│   ├── grading/materials.py        # private independent materials grader
│   ├── control/                    # controller.py, harness.py, simulation.py, store.py, workspace.py, models.py
│   ├── harness/                    # capabilities.py, adapter.py, gateway.py, gateway_client.py,
│   │                               # mcp_adapter.py, external.py, flow.py, redaction.py
│   ├── memory/                     # dagmem_client.py, projector.py, interface.py, arms.py,
│   │                               # ablation.py, contracts.py, scenarios.py, schema.py, independence.py
│   ├── eval/                       # datasets.py, manifest.py, grading.py, metrics.py,
│   │                               # anticheat.py, prompts.py, frozen_suite.py
│   ├── experiments/                # cohort.py, budget.py, gateway.py, gateway_client.py,
│   │                               # prompts.py, memory_context.py, runner.py, p52_analysis.py
│   ├── runners/                    # materials_runtime.py, offline.py
│   ├── training/                   # lock.py, admission.py, lineage.py, p61_audit.py, rl_loop.py,
│   │   └── configs/prime_rl_recheck_v1.toml
│   ├── delivery/                   # repro_demo.py, viz.py, package.py, sanitize.py
│   └── docs (repository docs/)     # 14 normative *_V1.md specs (see index below)
├── recheck_materials/              # Verifiers native plugin package (RecheckMaterialsEnv/Taskset)
examples/                           # runnable core-only offline scripts
tests/                              # pytest suites; markers: verifiers, dagmem, sure
```

## 4. Specification Index (`docs/*_V1.md`)

Read these normative contracts when you need the exact rules or data schemas.

| # | Specification | When to read it |
|---|---|---|
| 1 | [PROTOCOL_V1.md](PROTOCOL_V1.md) | You need the frozen v1.0.0 model fields, strict validation, canonical hashing, JSONL writer, or `recheck-split-v1` rules. |
| 2 | [LEDGER_V1.md](LEDGER_V1.md) | You are using `Ledger` APIs, fault recovery, leases/epochs, budget semantics, outbox, or state-view rebuild. |
| 3 | [DEPENDENCY_GRAPH_V1.md](DEPENDENCY_GRAPH_V1.md) | You are modeling evidence revisions, edge kinds, visibility/validity/recheck rules, or cursor-addressed history. |
| 4 | [MATERIALS_ENV_V1.md](MATERIALS_ENV_V1.md) | You are authoring materials scenarios, sealing stages, calling the tool gateway, or understanding exact grader scoring. |
| 5 | [VERIFIERS_RUNNER_V1.md](VERIFIERS_RUNNER_V1.md) | You are integrating the locked Verifiers build, native plugin, MCP toolset, Trace export, or offline cold rescore. |
| 6 | [TAKEOVER_CONTROL_V1.md](TAKEOVER_CONTROL_V1.md) | You are using control commands, receipts, portable snapshots/diffs, handoff validation, or the simulated harness matrix. |
| 7 | [HARNESS_LIVE_V1.md](HARNESS_LIVE_V1.md) | You are running real `claude`/`codex`/`pi` CLIs, capability preflight, the loopback gateway, MCP adapter, or redaction. |
| 8 | [MEMORY_V1.md](MEMORY_V1.md) | You are using the memory interface, real `dagmem` projection, watermark lag guard, or three-arm ablation. |
| 9 | [SOFTWARE_TASK_V1.md](SOFTWARE_TASK_V1.md) | You are working with SURE JsonReport v3, fixed-check receipts, repair contracts, reuse planning, or case sensitivity. |
| 10 | [FROZEN_EVAL_V1.md](FROZEN_EVAL_V1.md) | You are running frozen datasets/splits, metrics, anti-cheat policies, false-accept caps, or the eval manifest. |
| 11 | [EXPERIMENTS_V1.md](EXPERIMENTS_V1.md) | You are running real-model experiment sweeps, budget guards, paired bootstrap analysis, or offline recomputation. |
| 12 | [TRAINING_ADMISSION_V1.md](TRAINING_ADMISSION_V1.md) | You are validating the training stack lock, group admission/quarantine, data lineage, or release gates. |
| 13 | [TRAINING_RL_LOOP_V1.md](TRAINING_RL_LOOP_V1.md) | You are running the P6.2 train-step/eval-blind loop, alignment/mask proofs, checkpoint reload, or interpreting P6.2 metrics. |
| 14 | [DELIVERY_V1.md](DELIVERY_V1.md) | You are reproducing the P7.1 demo, rendering the offline interactive `recheck viz` report, building the delivery package, or running leak scans. |
