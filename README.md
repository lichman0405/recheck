# Recheck

> **Language & Guides**: English (this file) | [Simplified Chinese (README.zh-CN.md)](README.zh-CN.md) | [User Guide](docs/USER_GUIDE.md) ([ZH](docs/USER_GUIDE.zh-CN.md)) | [Architecture](docs/ARCHITECTURE.md) ([ZH](docs/ARCHITECTURE.zh-CN.md)) | [CLI Reference](docs/CLI_REFERENCE.md) ([ZH](docs/CLI_REFERENCE.zh-CN.md)) | [Examples](examples/README.md)

Recheck is a reproducible, evidence-revision agent benchmark and training
environment. One evidence revision is the unit of study: given a task whose
initial decisions depend on versioned evidence, the agent must discover which
decisions require rechecking after a revision, revise only the affected ones,
and preserve work that remains valid — all under a hard tool budget, with
immutable receipts, a self-consistent event ledger, cross-harness handoff, and
blind evaluation.

This README is the authoritative release-candidate guide for **P7.1**. Every
command in the clean-directory Quickstart below runs offline with only the
frozen core dependencies (`pydantic`, `jsonschema`, `pytest`) — no network
access and no optional `verifiers`, `dagmem`, `SURE` or `torch` installation.

> **Release status and scientific honesty**
>
> - The repository is a **release candidate**; no push, publish or external
>   release action has been taken. Release and publication decisions belong to
>   the user.
> - **P6.2 single-step RL (`max_steps=1`) only proves pipeline operability**
>   (`single_step_claim_scope = "pipeline_operability_only_not_training_gain"`).
>   It does **not** establish a training gain. Any training-gain claim requires
>   multi-seed, equal-budget, controlled comparisons.
> - All public evidence uses the `public_test` split key. The formal blind split
>   key is held exclusively by the independent reviewer and never appears in the
>   repository, evidence, logs or solver environment.

## Key Findings & Three-Repo Integration

1. **Integrating all three repositories is necessary; `dagmem` alone is not enough across both domains.** On 48 development tasks with Qwen2.5-7B-Instruct, `dagmem` alone reaches mean reward `0.3679`, below `flat_log` (`0.3804`), and triggers 35 budget violations in the software domain. Combining `verifiers + SURE + dagmem` raises mean reward to `0.4716` with 95% CIs strictly above zero against `bare`, `flat_log` and `dagmem`, cuts budget violations to 2, and reaches recheck precision and recall of `1.000`.
2. **The stack solves selective rechecking and budget control, not small-model arithmetic.** The capability threshold is around 7B (1.5B and 3B models bottom out at Stage 1). In the materials domain `full_stack` lowers the unnecessary change rate to `0.0%`, but the 7B recomputation still has arithmetic drift: strict pass on materials remains `0/24`, while software rises from `0/23` to `9/23 = 39.1%`.
3. **On `deepseek-flash`, memory clearly helps, while `dagmem` over `flat_log` touches zero on 12 tasks.** Paired differences are `+0.141 [+0.083, +0.191]` for `dagmem` versus `no_memory` and `+0.024 [0.000, +0.056]` for `dagmem` versus `flat_log`; Claude, Codex and Pi perform close to one another under `dagmem`.
4. **Cross-harness handoff is verified; single-step RL proves pipeline operability only.** In the handoff replay, all `5/5` stale writes from the old executor are rejected by the lease epoch (`0` succeeded). The single-step RL diagnostic keeps strict pass rate at `0/350 → 0/350`; mean reward moves from `0.0081` to `0.1442` mainly through Stage 1 JSON formatting, while unnecessary changes worsen from `15.4%` to `66.7%`.

The three repositories divide the work: `verifiers` provides the hard tool-budget gateway, independent judge and RL training environment, blocking passes without evidence but lacking cross-stage memory after Stage 1 is sealed; `dagmem` propagates upstream retraction and supersession over a directed acyclic dependency graph, clearly beating a flat log in the materials domain but still repeating checks and exhausting the budget in multi-file software engineering; `SURE` parses structured verification reports (JsonReport v3), detects case conflicts, and reuses old SHA-256 receipts for unchanged checks via content fingerprints so the limited budget goes to truly affected checks.

## Requirements

- Python `3.12`
- [`uv`](https://docs.astral.sh/uv/) (verified with `uv 0.11.20`; P0.1 also
  verified `uv 0.10.9`)

No other system service, database server, GPU or network connection is needed
for the core offline reproduction.

## Quickstart: Clean-Directory Offline Reproduction

Run these commands from a completely clean checkout of this repository, e.g.:

```bash
git clone --no-local <path-to-recheck> recheck-clean
cd recheck-clean
```

Then, verbatim:

```bash
# 1. Offline frozen install into a fresh Python 3.12 virtual environment
uv sync --frozen --offline --python 3.12

# 1b. Standard frozen sync (when the uv cache is warm or network is available)
uv sync --frozen --python 3.12

# 2. Local-only diagnostics (JSON; no network or cloud calls)
uv run --offline recheck doctor --json

# 3. Single-command offline end-to-end walkthrough (all four core flows)
uv run --offline python -m recheck.delivery.repro_demo --out-dir "${TMPDIR:-/tmp}/recheck-p71-demo"

# 4. Same walkthrough through the `recheck` CLI entry point
uv run --offline recheck demo --out-dir "${TMPDIR:-/tmp}/recheck-p71-demo-cli"

# 4b. Standalone offline interactive HTML report (single file, zero external URLs)
uv run --offline recheck viz --out "${TMPDIR:-/tmp}/recheck-viz.html"

# 5. Full core offline test suite (expects 0 failed and 0 skipped)
uv run --offline pytest -m "not verifiers and not dagmem and not sure" -ra
```

Expected results:

- `uv sync --frozen --offline --python 3.12` exits `0` using only the locked
  cache.
- `recheck doctor --json` exits `0` and reports `"overall_status": "ok_isolated"`
  when the optional sibling repositories (`verifiers`, `SURE`, `dagmem`) are
  absent, with `"network_calls_made": 0`; it never calls a cloud provider.
- Both demo commands exit `0` and write deterministic
  `sanitized_example.json` and `repro_summary.json` into the given `--out-dir`.
  The same `--out-dir` may be reused; deterministic canonical digests are
  identical across repeated runs.
- `recheck viz --out PATH` exits `0` and writes one self-contained offline HTML
  file (zero external scripts, stylesheets, fonts or network URLs) whose stdout
  summary reports `"leak_count": 0`; repeated runs with the same inputs are
  byte-identical.
- The core pytest command exits `0` with `0 failed` and `0 skipped`; optional
  integration tests marked `verifiers`, `dagmem` or `sure` are deselected
  (never skipped or silently passed).

### What the Offline Demo Covers

`recheck.delivery.repro_demo` (also exposed as `recheck demo`) runs four
deterministic core-only flows and records canonical digests:

1. **Offline two-stage A/B/C materials revision** — synthetic baseline scenario
   (`Stage1View` initial accept for A/B/C, Stage-1 seal, Stage-2 revocation of
   `inst_1` v1, controlled query of `inst_1` returning v2, revised bounds:
   A `[5, 9]` becomes `defer`, B `[8, 12]` stays `accept` with updated v2
   reference, C `[6, 8]` keeps v1 reference and `accept`). Gold sets are
   `recheck_set={A,B}`, `flip_set={A}`, `unaffected_set={C}`; an independent
   exact-arithmetic oracle inside the demo agrees with the production grader;
   the graded episode is perfect (`reward_exact = "1/1"`).
2. **Deterministic event replay** — a fresh SQLite WAL `Ledger` records budget
   initialization plus two receipts, replays the second receipt 25 times
   idempotently (zero added events, same receipt), rejects an over-budget
   attempt with `RECHECK_E_BUDGET_EXCEEDED`, then verifies
   `online_state_view()` equals `rebuild_state_view()` byte-for-byte and by
   canonical digest, including after closing and reopening the store.
3. **Evidence revision and dependency recheck** — a multi-parent diamond
   dependency graph exercises revoke, confirm, re-revoke (newer event sequence),
   archived-node propagation and unarchive recomputation; every historical
   cursor is replayed byte-for-byte via `query_at`/`query_at_digest`; the same
   graph events recorded in the ledger rebuild an identical graph through
   ledger and outbox replay.
4. **Multi-harness control-plane handoff** — simulated Claude Code → Codex → Pi
   flows across `pause`, `inspect`, `inject` (paused inject fails closed; a
   realtime inject after resume applies with unchanged epoch and `message_id`
   dedupe), `review` (read-only, rejects writes, never steals lease), `takeover`
   (epoch +1, schema-valid `Handoff`, verified workspace snapshot/diff,
   preserved budget), `resume` (strict identity preflight: mismatch rejected,
   valid resume applied), and `fork` (isolated Pi branch inheriting budget,
   retry count and task state). Every stale writer action is rejected with
   `RECHECK_E_EPOCH_STALE`; zero stale writes succeed; sanitized portable
   handoff bundle is recorded in `sanitized_example.json`.

### Delivery Packaging (Maintainer / Reviewer Aid)

`recheck.delivery.package` consolidates accepted evidence into a machine-readable
run manifest, verbatim results tables, limitations and a leak scan:

```bash
uv run --offline python -m recheck.delivery.package package \
  --evidence-dir <workspace>/evidence \
  --out-dir <delivery-dir> \
  --repo-dir <recheck-repo> \
  --oversight-events <workspace>/oversight/events.jsonl
```

It writes `run_manifest.json`, `results_table.json`, `results_table.csv`,
`results_table.md`, `limitations_and_known_issues.md` and `leak_scan.json`. A standalone scan can be
run with:

```bash
uv run --offline python -m recheck.delivery.package leak-scan \
  --scan-dir <directory> --out <directory>/leak_scan.json
```

### Interactive Experiment Visualizer (`recheck viz`)

`recheck viz` (also `python -m recheck.delivery.viz`) generates a single-file,
fully offline interactive HTML report written for external technical readers.
The page is a single-column narrative with a sticky section navigation bar,
live `EN / ZH` and `Auto / Light / Dark` controls, and inline SVG charts
rendered dynamically from the embedded payload:

1. **Two concrete tasks** — an interactive materials number line (threshold
   `5 MPa`, tool budget `2`; Stage 1 sealed accepts for A/B/C versus Stage 2
   after the `inst_1` error bound widens from `±1` to `±2 MPa`: A revises to
   `defer`, B is rechecked and confirmed with v2, C is kept unchanged with v1)
   and a software dependency graph for `software_var_0029` (five Rust modules,
   four checks, Stage-1 budget 4 / Stage-2 budget 1 / total 5; only
   `src/feature_0.rs` and `check:g0029:f0` rerun, while the other checks reuse
   their Stage-1 SHA-256 receipts) followed by the measured four-arm cards.
2. **Cross-harness handoff and lease protection** — a 15-step swimlane replay
   (`Claude Code → Control Plane → Codex → Pi`) with `Prev / Next / Play` and
   key-step jump controls plus a live state card (active owner, lease epoch,
   budget remaining, blocked stale writes `5/5 rejected, 0 succeeded`, ledger
   head and active step detail).
3. **Controlled ablation: Verifiers + SURE + dagmem** — the open-model
   `Qwen/Qwen2.5-7B-Instruct` 48-task × 4-arm ablation (`bare`, `flat_log`,
   `dagmem`, `full_stack`; 192 trajectories; 4 × RTX 3090; `$0` inference API
   cost; 0 overlap with public/formal blind splits; 192/192 offline re-grade
   matches) with domain and metric selectors, inline SVG horizontal bars, a
   paired cluster-bootstrap 95% CI forest plot updated by the domain selector,
   measured fact cards, a per-task four-arm selector over all 48 tasks, and the
   `deepseek-flash` 12-scenario × 5-arm supplementary comparison.
4. **Single-step RL pipeline diagnostic** — a first-sentence boundary statement
   that the run verifies pipeline operability only, base versus `step_1`
   comparison tiles and SVG chart (`strict_pass_rate` `0/350 → 0/350`, nonzero
   partial-credit `19/350 → 114/350`, mean reward `0.0081 → 0.1442`,
   unnecessary change rate `15.4% → 66.7%`), and a `software_base_0016`
   single-task breakdown.
5. **Technical Appendix (`<details>`)** — a collapsed appendix with an ARIA
   `tablist` (`ArrowLeft`/`ArrowRight`/`Home`/`End`, `hidden="until-found"`
   panels): searchable/filterable 192-trajectory table for the open-model
   ablation, `deepseek-flash` 12 × 5 heatmap and 180-trajectory drill-down,
   60-scenario deterministic memory ablation, and the 350-episode RL explorer
   with the training admission/lineage proof table.

```bash
# Standalone: task and handoff replays load from the offline demo; ablation and
# appendix datasets show honest empty states with exact commands.
uv run --offline recheck viz --out "${TMPDIR:-/tmp}/recheck-viz.html"

# Full report: auto-discovers evidence/ablation_qwen7b_4arm together with
# evidence/P7.1/02, P5.2/02, P4.1/02 and P6.2/01.
uv run --offline recheck viz --evidence-dir <workspace>/evidence \
  --out "${TMPDIR:-/tmp}/recheck-viz-full.html" --lang zh

# Explicit ablation directory or custom colleague output directories.
uv run --offline recheck viz --out report.html \
  --ablation-dir evidence/ablation_qwen7b_4arm \
  --p52-dir <experiments-or-p52-analysis-dir> \
  --p62-dir <training.rl_loop-out-dir> --p41-dir <p41-evidence-dir> \
  --demo-json path/to/sanitized_example.json --lang en --title "My Report"
```

Flags: `--out PATH` (required), `--evidence-dir DIR`, `--demo-json PATH`,
`--p41-dir DIR`, `--p52-dir DIR`, `--p62-dir DIR`, `--ablation-dir PATH`,
`--lang {en,zh}` (default `en`), `--title TEXT`. When `--evidence-dir` is given
without `--ablation-dir`, `<evidence_dir>/ablation_qwen7b_4arm` is discovered
automatically when `summary.json` and `episodes.jsonl` are present. The
embedded JSON payload is sanitized and script-escaped (`<`, `</`,
`U+2028`/`U+2029`); all DOM nodes are built with `createElement`/`textContent`
(no `innerHTML`), and the HTML has zero external scripts, stylesheets, fonts or
URLs. Generation runs `run_leak_scan` and fails closed if `leak_count != 0`;
repeated runs with identical inputs are byte-identical.


## Documentation & Examples

| Document | What it covers |
|---|---|
| [README.md](README.md) | English quickstart, capabilities, honesty boundaries |
| [README.zh-CN.md](README.zh-CN.md) | Complete Simplified Chinese guide |
| [docs/USER_GUIDE.md](docs/USER_GUIDE.md) ([ZH](docs/USER_GUIDE.zh-CN.md)) | Task-oriented scenarios: install, evaluate a policy, author scenarios, run experiments, control plane, optional integrations, troubleshooting |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) ([ZH](docs/ARCHITECTURE.zh-CN.md)) | System layers, design invariants, source tree map, index of all 14 `docs/*_V1.md` specifications |
| [docs/CLI_REFERENCE.md](docs/CLI_REFERENCE.md) ([ZH](docs/CLI_REFERENCE.zh-CN.md)) | Every CLI command/flag, module entry point, environment variable and exit code |
| [examples/README.md](examples/README.md) | Runnable core-only offline examples and exact run commands |
| [examples/01_custom_materials_scenario.py](examples/01_custom_materials_scenario.py) | Build and grade a custom two-stage materials scenario (mixed MPa/kPa units, seal, gateway, grader) |
| [examples/02_evaluate_custom_solver.py](examples/02_evaluate_custom_solver.py) | Plug two custom solvers into a frozen-pool slice; shows true `strict_pass_rate` vs `mean_reward` |
| [examples/03_ledger_graph_and_handoff.py](examples/03_ledger_graph_and_handoff.py) | Ledger budget/idempotency/view rebuild, dependency graph replay, control handoff and fork |
| [docs/DELIVERY_V1.md](docs/DELIVERY_V1.md) | P7.1 delivery demo/viz/package/leak-scan contract |

Run an example from a clean offline checkout:

```bash
uv run --offline python examples/01_custom_materials_scenario.py --json
uv run --offline python examples/02_evaluate_custom_solver.py --json
uv run --offline python examples/03_ledger_graph_and_handoff.py --json
```

## Core Capabilities and Normative Contracts

### Frozen Protocol, Schema and Split (P0.2)

`recheck.protocol` defines versioned strict models (`Event`, `Evidence`,
`ClaimRevision`, `Decision`, `Receipt`, `Handoff`, `RunManifest`,
`SplitManifest`, `ExternalReportEnvelope`), canonical JSON/hashing, frozen JSON
Schemas under `src/recheck/protocol/schemas/`, compatibility/migration rules,
a validated JSONL writer that preserves Unicode line separators, and the
`recheck-split-v1` 60/20/20 grouping/freeze algorithm with reviewer-held formal
blind keys (fail-closed when missing; never falls back to the public test key).
See `docs/PROTOCOL_V1.md`.

### Event Ledger and Crash Recovery (P1.1)

`recheck.core` provides a SQLite WAL authoritative event ledger with
content-addressed objects, a transactional outbox, leases and epochs,
idempotency keys, hard budgets, intent/result records for external operations,
crash recovery, and state-view rebuild from events. See `docs/LEDGER_V1.md`.

### Dependency Graph and Evidence Revision (P1.2)

`recheck.core.graph` implements the event-sourced dependency graph with
`observed` / `declared` / `verified` edge kinds, orthogonal `visibility`
(`active`/`archived`), `validity` (including version `supersedes`), event-order
sensitive `recheck_reasons`, conservative scope expansion with coverage gaps,
cycle rejection, cursor-addressed historical replay (`query_at`), and a 500
fixed-seed random graph differential against an independent naive reference.
See `docs/DEPENDENCY_GRAPH_V1.md`.

### Materials Environment and Independent Grader (P2.1)

`recheck.domains.materials` provides the deterministic two-stage A/B/C
materials environment and six-variant generator (baseline, unrelated
correction, unavailable report, exact MPa/kPa/GPa unit transform, bidirectional
threshold flips, same-values/different-source). It exposes a strictly public
`Stage1View`, an explicit Stage-1 seal → Stage-2 revocation handshake, a
hard-budget controlled tool gateway with immutable receipts, and an exact
`fractions.Fraction` calculator with decide-before-rounding half-even output.
`recheck.grading.materials` is the private grader reading submissions plus
runner receipts (never self-reported tool calls), enforcing per-claim
verdict/numeric/evidence/receipt checks, `false_accept` caps, separate
cost/auxiliary metrics, and checker-error exclusion from model error. See
`docs/MATERIALS_ENV_V1.md`. The 500-scenario independent differential runner
is reproducible offline:

```bash
uv run --offline python tests/materials_differential_runner.py \
  --seed 20261216 --count 500 --output "${TMPDIR:-/tmp}/materials_differential_500.json"
```

### Verifiers Native Runner (P2.2)

The locked Verifiers build (`38dedcf463855636bc79bbcc25d0101cf45a6b84`, wheel
`verifiers-0.5.2.dev29-py3-none-any.whl`, SHA-256
`182d43c2a183e61c00e229392b5f33935ac90b3038bbd093669597853caae7bf`) is
integrated natively through the top-level plugin package `recheck_materials`
(`__all__ = ["RecheckMaterialsEnv", "RecheckMaterialsTaskset"]`). It provides a
`verifiers.v1.Taskset`/`Task` with strictly public Stage-1/Stage-2 `TaskData`,
an MCP `Toolset` whose budget/idempotency/receipts live atomically in the P1.1
SQLite WAL `EventLedger` (never Verifiers' shared last-write-wins `state`), a
custom `verifiers.v1.Env`, JSONL Trace export with receipt manifests/ledger
copies, cold-start offline rescoring (`python -m recheck.runners.offline`), and
wheel-SHA verification helpers (`recheck.verifiers_lock`). Core modules and
`recheck doctor` continue to work when `verifiers` is not installed. See
`docs/VERIFIERS_RUNNER_V1.md`.

### Takeover Control and Portable Snapshots (P3.1)

`recheck.control` implements the independent takeover control plane persisted
on the P1.1 SQLite WAL `Ledger` + `ObjectStore`: seven control commands
(`pause`, `inspect`, `inject`, `review`, `takeover`, `resume`, `fork`) with
persisted structured receipts, idempotent replay/conflict detection,
`received -> applied|failed` transitions, a unified `HarnessCapabilities`
declaration for deterministic simulated `claude`/`codex`/`pi` adapters (with
realtime and no-realtime profiles), strict lease/epoch/budget/retry semantics,
portable content-hash snapshots/diffs embedded in schema-validated `Handoff`
packages, path-escape/case-collision/corruption detection, and a deterministic
9 directed handoffs × 4 fault classes = 36-case matrix. Python API
(`ControlController`) and CLI (`recheck control <command>`). See
`docs/TAKEOVER_CONTROL_V1.md`.

```bash
uv run --offline recheck control --help
```

### Real Harness Integration (P3.2)

`recheck.harness` provides real Claude Code / Codex / Pi integration:
`RealHarnessRegistry` capability/auth probes with redacted endpoints and
fail-closed error codes; `RealHarnessAdapter` running real `claude -p`,
`codex exec`, `pi -p` CLIs in isolated workspaces with scrubbed environment,
timeouts and process-group termination; `ControlEnforcedGateway` (loopback HTTP
+ standalone client + stdio MCP adapter, proxy-bypassing) enforcing
`(scope, epoch, session_id, actor, lease_token)` with server-signed HMAC-SHA256
tokens, cross-checked observation scope, atomic budget deduction, receipt and
`Evidence` observation records (actual integer report version, e.g. `v2 -> 2`)
and zero-state-change stale/tampered rejection; and `ExternalSession` forced to
`observation_scope="partial"`. Live runs require authenticated real CLIs and a
model endpoint; the sanitized replayable example is re-gradable offline. See
`docs/HARNESS_LIVE_V1.md`.

```bash
uv run --offline python -m recheck.harness.capabilities --json
```

### Real dagmem Projection and Memory Ablation (P4.1)

`recheck.memory` provides a unified memory interface with three controlled arms
(`no-memory`, `flat-log`, `dagmem`). The projector drives the real locked Rust
`dagmem` binary (environment variable `RECHECK_DAGMEM_BIN`, commit
`a2cf0aa5f1e177bf14074e2d7c5a74477ec915a4`, version output `dagmem 0.1.0`,
binary SHA-256
`d1ae0e52b053716001b78e63da6acf3995129ac94bc5242da7eba144f40137ed`) from the
P1.1 transactional outbox, maintaining an independent `active`/`archived`
visibility table, branch-isolated stores, event↔record mappings, a watermark lag
guard (`RECHECK_E_PROJECTION_LAG`) and crash-replay reconciliation via
`dagmem log`. `@pytest.mark.dagmem` tests fail (never skip) when the binary is
absent. See `docs/MEMORY_V1.md`.

### Real SURE Software Task (P4.2)

`recheck.domains.software` integrates the real locked Rust `SURE` binary
(environment variable `RECHECK_SURE_BIN`, commit
`5e43d1e0e0ed9234debe7a4d35ff8f0c9338f3e7`, version output `SURE 0.1.2`,
binary SHA-256
`3c9306d1962f4a8f06c5caf8567ed1d3fd5c505b4edf1a1f0492c77e5b67c6f5`). It
parses and preserves `JsonReport` v3 (unknown fields retained separately and
never used as verdict evidence; missing required fields / unknown major
versions abort automatic verdicts), distinguishes execution status from domain
verdicts, evaluates fixed-check receipts and repair contracts, plans
fine-grained reuse after project-fingerprint changes, probes work-volume case
sensitivity, and refuses conflicting cross-volume snapshot restores. See
`docs/SOFTWARE_TASK_V1.md`.

### Frozen Evaluation Suite and Anti-Cheat (P5.1)

`recheck.eval` implements the dual-domain frozen scenario pool (1,800 scenarios:
900 materials + 900 software across 900 atomic groups), `recheck-split-v1`
60/20/20 split with public/private non-leakage, independent software reference
oracle agreement, strict metric/zero-denominator handling, checker-exception
accounting, false-accept reward caps, anti-cheat policies (`always_defer`,
`copy_stage1`, `query_all`, `forged_ref`, `wrong_evidence_version`) and
per-split reporting. See `docs/FROZEN_EVAL_V1.md`.

### Controlled Real-Model Experiments and Attribution (P5.2)

`recheck.experiments` provides the controlled real-model experiment runner,
hard budget guard, frozen prompt accounting, per-arm metrics with seed
breakdowns, paired cluster-bootstrap comparisons and auxiliary intervention
episodes. See `docs/EXPERIMENTS_V1.md`.

### Open-Model Four-Arm Ablation (Qwen2.5-7B-Instruct, 48 Tasks)

`evidence/ablation_qwen7b_4arm/` records a controlled four-arm ablation on 24
materials + 24 software tasks from the dev split (48 tasks × 4 arms = 192
trajectories; 4 × RTX 3090; `$0` inference API cost; 0 overlap with public and
formal blind splits; 192/192 offline re-grade matches). Arms are `bare`,
`flat_log`, `dagmem` (real Rust `dagmem 0.1.0`) and `full_stack` (Verifiers
gateway + SURE `parse_json_report_v3` / `check_case_conflicts` /
`plan_fine_grained_reuse` + `dagmem`). Paired cluster-bootstrap 95% CIs use
2,000 resamples.

| Arm | Mean reward (48) | Budget violations (48) | Strict pass rate (48) | Recheck precision / recall |
|---|---|---|---|---|
| `bare` | `0.3037` | `33` | `0.0000` | `0.800 / 0.954` |
| `flat_log` | `0.3804` | `26` | `0.1489` | `0.890 / 0.963` |
| `dagmem` | `0.3679` | `35` | `0.0851` | `0.899 / 0.982` |
| `full_stack` | `0.4716` | `2` | `0.1915` | `1.000 / 1.000` |

Paired mean-reward differences (95% paired cluster-bootstrap CI):

- `full_stack − bare`: `+0.1679 [+0.0967, +0.2314]`
- `full_stack − flat_log`: `+0.0912 [+0.0214, +0.1527]`
- `full_stack − dagmem`: `+0.1038 [+0.0580, +0.1531]`

Domain breakdown: on materials (24 tasks), `dagmem − flat_log` is
`+0.0694 [+0.0399, +0.0972]` and `full_stack` reaches mean reward `0.3559`
with `0.0%` unnecessary change rate; on software (24 tasks), `dagmem` alone
still triggers `35` budget violations (mean reward `0.4039`), while
`full_stack` lowers budget violations to `2`, reaches mean reward `0.5924`,
and strict pass rate `9/23 = 39.1%` versus `0/23` for `bare`.

### Training Admission and Data Lineage (P6.1)

`recheck.training` pins the `prime-rl` + compatible `verifiers` training stack
(`prime_rl_recheck_v1.toml`), enforces strict whole-group admission with nine
structured quarantine reason codes and per-family rejection-rate monitoring,
and provides a SQLite WAL lineage store with backward trace to raw events,
upstream evidence revocation propagation and a hard checkpoint release gate
(`RECHECK_E_LINEAGE_TAINTED`). See `docs/TRAINING_ADMISSION_V1.md`.

```bash
uv run --offline python -m recheck.training.p61_audit --out-dir <dir>
```

### Real Single-Step RL Training Loop (P6.2)

`recheck.training.rl_loop` provides the real single-step GRPO training loop and
deterministic greedy blind re-evaluation CLI. Core imports remain 100% offline
with no hard `torch`/`transformers`/`verifiers` dependency; GPU imports are
lazy inside `TorchPolicyBackend`. It runs frozen materials and software
scenarios through a minimal tool harness with stage isolation, hard budgets and
immutable receipts; captures raw-precision behavior-logprob streams; admits
whole groups through the P6.1 gate; proves logprob/position alignment and
masked-token exclusion; performs a clipped policy-gradient update with
distributed gradient reduction; saves/reloads `ckpt_p62_step1` and registers
full lineage. `eval-blind` emits exact P5.1 metrics overall and by domain plus
re-gradable per-episode JSONL, and supports `--scenario-ids-file` for arbitrary
held-out slices without a formal key. See `docs/TRAINING_RL_LOOP_V1.md`.

```bash
uv run --offline pytest tests/test_p62_rl_loop.py -ra
# Real 4x RTX 3090 run (optional GPU environment):
# torchrun --nproc_per_node=4 --standalone -m recheck.training.rl_loop train-step \
#   --out-dir <dir> --backend torch --local-files-only --gpu-count 4
# torchrun --nproc_per_node=4 --standalone -m recheck.training.rl_loop eval-blind \
#   --out-dir <dir> --backend torch --local-files-only --checkpoint base --gpu-count 4
```


### P6.2 Metric Distinction (Post-P7.1 Erratum)

The historical files under `evidence/P6.2/01/` (`results.json`,
`blind_comparison.json`, `eval_base_report.json`, `eval_step1_report.json`) are
preserved unmodified and predate a post-P7.1 fix. In those files the
`strict_pass_rate` field was aliased to `episode_reward` (see `L14` in
`limitations_and_known_issues.md`). Exact offline recomputation over all 700
saved episodes in `evidence/P6.2/01/eval_base_episodes.jsonl` and
`evidence/P6.2/01/eval_step1_episodes.jsonl` establishes:

- True `outcome.perfect` `strict_pass_rate`: `0/350 -> 0/350` (`0.0 -> 0.0`).
- Partial-credit (`final_reward > 0`) episodes: `19/350 -> 114/350`.
- `mean_reward`: `0.0081 -> 0.1442` (`0.008095238095238096 -> 0.14416666666666667`).

`recheck.training.rl_loop._p62_summary_metric_block` now computes
`strict_pass_rate` strictly from `outcome.perfect`, and the P7.1 delivery
results table reports the recomputed `strict_pass_rate` and nonzero-reward
counts separately from the verbatim `mean_reward` values.

## Optional Integrations

The clean core install deliberately excludes these optional artifacts; each is
resolved only by the corresponding marked tests/runners and fails closed when
missing.

| Integration | Pinned artifact | Verification command (after providing the artifact) |
|---|---|---|
| Verifiers `0.5.2.dev29` | commit `38dedcf463855636bc79bbcc25d0101cf45a6b84`; wheel `verifiers-0.5.2.dev29-py3-none-any.whl` SHA-256 `182d43c2a183e61c00e229392b5f33935ac90b3038bbd093669597853caae7bf` | install the locked wheel offline, then `.venv/bin/python -m pytest -ra` |
| Real `dagmem 0.1.0` | commit `a2cf0aa5f1e177bf14074e2d7c5a74477ec915a4`; binary SHA-256 `d1ae0e52b053716001b78e63da6acf3995129ac94bc5242da7eba144f40137ed` | `RECHECK_DAGMEM_BIN=<binary> uv run --offline pytest -m dagmem -ra` |
| Real `SURE 0.1.2` | commit `5e43d1e0e0ed9234debe7a4d35ff8f0c9338f3e7`; binary SHA-256 `3c9306d1962f4a8f06c5caf8567ed1d3fd5c505b4edf1a1f0492c77e5b67c6f5` | `RECHECK_SURE_BIN=<binary> uv run --offline pytest -m sure -ra` |
| Full stack | locked wheel + both Rust binaries | `.venv/bin/python -m pytest -ra` |
| P6.2 GPU loop | PyTorch CUDA + `torchrun` + `Qwen/Qwen2.5-1.5B-Instruct` local weights | commands under `Real Single-Step RL Training Loop (P6.2)` |

For the full stack, create an isolated environment and install the verified
wheel offline (replace placeholders with local paths):

```bash
uv venv --python 3.12 .venv-full
uv pip install --python .venv-full/bin/python --offline "$RECHECK_VERIFIERS_WHEEL" -e . pytest pytest-asyncio
RECHECK_DAGMEM_BIN=<dagmem-binary> RECHECK_SURE_BIN=<sure-binary> \
  .venv-full/bin/python -m pytest -ra
```

## Reproducibility and Release Boundaries

### Pinned Upstream Baselines

`recheck doctor` checks optional sibling repositories (if present) against their
pinned `main` commits without making any network or cloud calls and reports
`match`, `missing` or `mismatch` (with worktree cleanliness):

- `verifiers`: `38dedcf463855636bc79bbcc25d0101cf45a6b84` (wheel `0.5.2.dev29`, SHA-256 `182d43c2a183e61c00e229392b5f33935ac90b3038bbd093669597853caae7bf`)
- `SURE`: `5e43d1e0e0ed9234debe7a4d35ff8f0c9338f3e7` (`SURE 0.1.2`)
- `dagmem`: `a2cf0aa5f1e177bf14074e2d7c5a74477ec915a4` (`dagmem 0.1.0`)

Additional locked artifacts verified by the P6.1/P6.2 evidence:

- `prime-rl` main `ff2c42a4d7de570812395237faf840e39b420535` (version `0.12.0`; its
  `deps/verifiers` gitlink `0f8c7f7fdee1863b30fff837f3871caae5c0a02c` is 29
  commits behind the locked Verifiers pin)
- `uv.lock` SHA-256 `242afcccb368447c36155a68bffe2ff02726fb46a8262e2037aed121576b830e`
- `pyproject.toml` SHA-256 `f9f79dd6ad7749c16d1880d4db56b5301886bd18f0b0a84806d8bc510b5b5dd7`
- Frozen training config `src/recheck/training/configs/prime_rl_recheck_v1.toml`:
  raw SHA-256 `0d986475399f34cfa2b5bafad859eff6118e1522bc66df04d02b8e1409338ae1`,
  canonical digest `sha256:98272c0a7fe4c742a08a9cabe9973b7d477765d855252dfbb8272c846198250f`

### Formal Blind-Split Key Isolation

The split algorithm (`recheck-split-v1`) requires an HMAC-SHA256 key. Public
development and evidence workflows use the clearly labelled `public_test` key.
The formal blind split key is supplied only by the independent reviewer, is never
stored in the repository, CLI arguments, logs, manifests, evidence packages or
solver environment, and missing formal keys fail closed — there is no fallback
to the test key. Formal blind inputs and answers remain isolated with the
reviewer.

### Training-Gain Claim Scope

P6.2 executed one real optimizer step on 4 of 8 RTX 3090 GPUs
(`gpu-baremetal-8x3090`, PyTorch DDP, 4 training groups, 3 groups with zero
reward variance). It demonstrates **pipeline operability only**, not training
gain. No claim of model improvement is made. A training-gain claim requires
multi-seed, equal-budget, controlled comparisons with pre-registered metrics and
independent blind evaluation. See `limitations_and_known_issues.md` in the
P7.1 delivery package for the complete list of scope boundaries and known
issues.

### Release Action

Repositories are versioned by local commits only. Nothing is pushed or
published by the project tooling. Release and publication decisions belong to
the user, and a release candidate must pass all P0–P7.1
gates plus independent reviewer reproduction on the same candidate SHA.
