# Recheck Real-Model Experiments & Attribution · P5.2 (v1)

This document is the contract for `recheck.experiments` (P5.2).  It reuses the
verified P3.2 real harness adapters, P3.1 control plane, P4.1 real `dagmem`
projector/arms, and P5.1 frozen datasets/graders/metrics without adding any
third-party dependency.

## 1. Modules

| Module | Responsibility |
|---|---|
| `recheck.experiments.cohort` | Deterministic 12-group stratified cohort from the P5.1 frozen **dev** split (`PublicTestKeyProvider`, `key_mode="public_test"`), P5.1 manifest binding, fixed arms/seeds, explicit `comparison_scope` detection |
| `recheck.experiments.prompts` | Deterministic materials/software Stage 1 and Stage 2 prompt builders (public task data + arm memory context only) |
| `recheck.experiments.budget` | Pre-run cost estimate, thread-safe hard-stop `BudgetGuard`, token normalization, provider-reported vs transparent rate-card USD cost accounting |
| `recheck.experiments.gateway` | Per-episode loopback controlled gateway: `GET /public`, `POST /tool/query` (materials), `POST /tool/run_check` (software), HMAC-SHA256 signed session tokens, hard budget enforcement, immutable receipts |
| `recheck.experiments.gateway_client` | Standalone stdlib-only workspace client (proxy-bypassing `ProxyHandler({})`) copied as `.recheck_gateway_client.py` |
| `recheck.experiments.memory_context` | Shared Stage 1 ledger event source and three memory arms: `no-memory` (empty), `flat-log` (chronological raw log via P4.1 `FlatLogArm`), `dagmem` (real pinned Rust `dagmem 0.1.0` via `DagmemProjector`/`DagmemArm`, isolated per-episode ledger/store, native outputs only) |
| `recheck.experiments.runner` | Real-model two-stage episode runner (Stage 1 -> seal -> Stage 2 -> grade ONCE post-seal), bounded parallel sweep, three real auxiliary trajectories, budget/artifacts |
| `recheck.experiments.p52_analysis` | Full P5.1 metrics + token/latency/CLI metrics, paired cluster bootstrap 95% CIs over 12 original scenarios, seed/domain breakdowns, auxiliary scores table, failure analysis, offline `--recompute` CLI |

## 2. Cohort and attribution design

* Cohort: 12 distinct `group_id`s (6 materials + 6 software) selected
  deterministically from the P5.1 frozen dev split, verified against the P5.1
  frozen manifest digest
  `sha256:7e23f980e71f653b9de94263345229595ed2eb2e7c64beddba1da997cb674a99`.
  Zero blind-split scenario/group overlap; the formal blind private key is
  never read or fabricated.
* Fixed model: `deepseek-flash`; fixed seeds: `101, 202, 303`.
* Arms (5 unique `<harness>__<memory>`):
  * Memory attribution (fixed model + `claude`): `claude__no_memory`,
    `claude__flat_log`, `claude__dagmem`.
  * Harness attribution (fixed model + `dagmem`): `claude__dagmem`,
    `codex__dagmem`, `pi__dagmem`.
* `comparison_scope` is `same_model_harness_comparison` ONLY when every
  compared arm shares the exact same non-empty `model_id`; otherwise it is
  automatically downgraded to `model_and_harness_bundle` (unit-tested both
  ways).
* Stage 2 common public payload withholds `dependency_graph` for software and
  initial report values for materials; those arrive only through the arm
  memory context (`no_memory` = none, `flat_log` = chronological raw Stage 1
  log, `dagmem` = real native Rust dagmem projection/review/effective status).

## 3. Hard budget and cost accounting

* Per-scenario hard budgets are enforced inside the loopback gateway from
  runner-side receipts (materials frozen budget 1/2; software shared check
  budget = stage1 required + affected checks on tight scenarios).
* Global hard stop: before dispatching any new CLI call, abort with
  `status="hard_budget_stopped"` if
  `spent + reserved + estimated_cost_per_call_usd > hard_stop_budget_usd`
  (or cumulative spend has reached the cap).
* Pre-run estimate:
  `num_episodes * calls_per_episode * estimated_cost_per_call_usd`.
* Cost source: provider-reported numeric USD cost when emitted by a CLI,
  otherwise a transparent rate-card estimate from normalized observed tokens
  (rates: input $0.50/M, cache read $0.10/M, cache creation $0.50/M, output
  $2.00/M). Both `rate_estimate_usd` and `provider_reported_usd` are recorded.

## 4. Grading and statistics

* Grading runs ONCE after both stages are sealed using the frozen P5.1
  production graders (`grade_materials_episode_outcome`,
  `grade_software_episode` + `software_episode_outcome`) from immutable
  runner-generated receipts.
* Paired cluster bootstrap (2000 replicates, seed 20261216) resamples the 12
  original scenarios as clusters; per-arm 95% CI, across-seed mean/std/min/max,
  and paired differences (`arm_a - arm_b`) use the same deterministic resample
  sequence. Zero-denominator replicates are excluded and reported as
  `valid_replicates`; if none are valid the CI is `[null, null]` with NA
  values, never a crash.
* Auxiliary trajectories (`operator_inject`, `cross_harness_takeover`,
  `partial_external_session`) always carry `rl_eligible=false` and are scored
  in a separate `auxiliary_scores` table, never merged into primary arm
  averages.
* Offline recomputation:
  `python -m recheck.experiments.p52_analysis --recompute --episodes <jsonl> --auxiliary <jsonl> --out-dir <dir>`
  regenerates deterministic CSV/JSON tables byte-identically.

## 5. CLI

```bash
python -m recheck.experiments.runner --out-dir evidence/P5.2/01 --work-dir "${TMPDIR:-/tmp}/p52-work" --max-workers 6
python -m recheck.experiments.runner --out-dir "${TMPDIR:-/tmp}/dry" --work-dir "${TMPDIR:-/tmp}/dry-work" --dry-run
```
