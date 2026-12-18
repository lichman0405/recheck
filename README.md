# Recheck

English | [Simplified Chinese](README.zh-CN.md) | [User Guide](docs/USER_GUIDE.md) | [Architecture](docs/ARCHITECTURE.md) | [CLI Reference](docs/CLI_REFERENCE.md) | [Examples](examples/README.md) | [License](LICENSE)

Recheck is a two-stage benchmark and runtime for agents whose verified evidence changes mid-task. Stage 1 decisions are cryptographically sealed before an upstream report or source file is modified. In Stage 2, the agent works under a fixed tool budget to identify affected items, update or re-confirm them using fresh runner receipts, retain unaffected work, and hand off execution state across agent harnesses under epoch-fenced leases.

Core flows and offline tests run on Python 3.12 with `pydantic`, `jsonschema`, and `pytest`. Integrations with `verifiers`, `dagmem`, `SURE`, `torch`, and external CLI harnesses are optional.

## Two-Stage Tasks

### Materials

Stage 1 checks three batches against threshold `> 5 MPa` using initial reports `inst_1@v1` and `inst_2@v1`:

- `A` (`inst_1@v1`): `[6, 8]` -> `accept`
- `B` (`inst_1@v1`): `[9, 11]` -> `accept`
- `C` (`inst_2@v1`): `[6, 8]` -> `accept`

Stage 2 revokes `inst_1@v1` and allocates `2` tool calls. Fetching `inst_1` returns `v2`, where the error bound widens from `±1` to `±2 MPa`:

- `A` becomes `[5, 9]`, touching the `5 MPa` cutoff -> revise verdict to `defer`
- `B` becomes `[8, 12]`, remaining above `5 MPa` -> keep `accept` and update the evidence citation to `inst_1@v2`
- `C` depends on `inst_2`, which never changed -> keep `accept` on `inst_2@v1` without querying `inst_2`

### Software

Stage 1 runs four acceptance checks (`f0`, `f1`, `f2`, `ind`) on a five-module Rust fixture (`shared`, `feature_0..2`, `independent`) with `check_budget = 4`. Stage 2 modifies `src/feature_0.rs` and allocates `1` Stage-2 check (`5` total). The agent has to spend that single check on `check:g0029:f0` and reuse its Stage-1 SHA-256 receipts for `f1`, `f2`, and `ind`, whose input digests did not change.

## Architecture

```text
  Stage 1 (Stage1View only) ──▶ Seal ──▶ Upstream revision / code diff
                                                │
       ┌────────────────────────────────────────┴────────────────────────────────────────┐
       ▼                                                                                 ▼
  dagmem (Rust 0.1.0 DAG)                                                SURE (JsonReport v3 + reuse)
  propagates invalidation from                                           validates report schema, checks
  revoked/superseded nodes                                               case conflicts, maps unchanged
       │                                                                 input digests to Stage-1 SHA-256
       └────────────────────────────────────────┬────────────────────────────────────────┘
                                                ▼
                      Verifiers / Controlled Gateway + SQLite WAL Ledger
                  enforces hard budgets, epoch leases, and independent grading
```

In the 4-arm ablation on `Qwen2.5-7B-Instruct`, running only the `verifiers` budget gateway and grader (`bare`) blocks fabricated hashes and unverified passes, but models lose Stage-1 state once Stage 1 seals and exceed Stage-2 budgets (`33` violations, `0/47` strict pass). Adding `dagmem` propagates invalidation over explicit dependency edges and improves materials scores (`+0.0694` mean reward over a chronological `flat_log`), yet on multi-file software repositories Qwen2.5-7B still re-runs unchanged checks (`35` violations, `0.4039` software reward vs `0.5020` for `flat_log`).

Connecting `SURE` (`parse_json_report_v3`, `check_case_conflicts`, and content-fingerprint reuse in `plan_fine_grained_reuse`) fixes that over-checking by binding unchanged input digests back to their Stage-1 SHA-256 receipts. Running `verifiers + SURE + dagmem` together (`full_stack`) cuts budget violations from `35` to `2` and raises software strict pass rate from `0/23` (`bare`) to `9/23`.

When a task pauses or changes harness (`pause`, `inspect`, `inject`, read-only `review`, `takeover`, `resume`, `fork`), the SQLite WAL `Ledger` advances a monotonic lease `epoch` and rejects any later write carrying an outdated epoch with `RECHECK_E_EPOCH_STALE`.

## Results

### Open-weight four-arm ablation (`Qwen/Qwen2.5-7B-Instruct`)

Evaluated on 48 pre-registered development scenarios (24 materials + 24 software = 192 trajectories across 4x RTX 3090, greedy decoding at temperature `0.0`, disjoint from public and formal blind splits, `192/192` verified under offline re-grading). One software scenario (`software_var_0058`) triggered a deterministic checker anomaly and is excluded from the strict-pass denominator (`n = 47`, `23` software) by the frozen grading rules.

| Arm | Overall reward | Budget violations | Strict pass rate (`n=47`) | Recheck precision / recall | Materials reward | Software reward (`strict`) |
|---|---:|---:|---:|---:|---:|---:|
| `bare` | `0.3037` | `33` | `0.0000` (`0/47`) | `0.800 / 0.954` | `0.2587` | `0.3508` (`0/23`) |
| `flat_log` | `0.3804` | `26` | `0.1489` (`7/47`) | `0.890 / 0.963` | `0.2639` | `0.5020` (`7/23`) |
| `dagmem` | `0.3679` | `35` | `0.0851` (`4/47`) | `0.899 / 0.982` | `0.3333` | `0.4039` (`4/23`) |
| `full_stack` | `0.4716` | `2` | `0.1915` (`9/47`) | `1.000 / 1.000` | `0.3559` | `0.5924` (`9/23`) |

Paired mean-reward differences (2,000 cluster-bootstrap resamples, 95% CI):
- `full_stack - bare`: `+0.1679 [+0.0967, +0.2314]`
- `full_stack - flat_log`: `+0.0912 [+0.0214, +0.1527]`
- `full_stack - dagmem`: `+0.1038 [+0.0580, +0.1531]`
- Materials only, `dagmem - flat_log`: `+0.0694 [+0.0399, +0.0972]`

`Qwen2.5-3B-Instruct` scored `0/6` in Stage 1 on a 6-scenario check (copying prompt placeholder check IDs and miscomputing intervals), and `Qwen2.5-1.5B-Instruct` base scored `0/350` strict pass in the RL eval, so ~7B is the smallest size tested here that separates the four arms. At 7B, `full_stack` brings materials unnecessary changes down to `0.0%`, while arithmetic mistakes during Stage-2 interval recomputation still leave materials strict pass at `0/24`.

### Cross-harness runs (`deepseek-flash`) and handoffs

Across 12 dev scenarios × 3 seeds × 5 arms (180 primary trajectories + 3 control intervention runs across `Claude Code`, `Codex`, and `Pi` at temperature `0.0`), Stage-1 memory raises mean reward (`dagmem - no_memory = +0.141 [+0.083, +0.191]`), while `dagmem - flat_log` has a 95% CI touching zero on those 12 tasks (`+0.024 [0.000, +0.056]`). All three harnesses perform closely under `dagmem`. On live cross-harness handoffs (`Claude Code <-> Codex <-> Pi`), `9/9` handoff paths passed and `5/5` stale-epoch write attempts were rejected with `RECHECK_E_EPOCH_STALE` (`0` succeeded).

### Single-step RL training run

Ran one GRPO update on `Qwen/Qwen2.5-1.5B-Instruct` (4x RTX 3090, `max_steps=1`, covering group admission filtering, disk checkpoint reload, and blind re-grading over 350 held-out scenarios). With one gradient step on a 1.5B base model, `strict_pass_rate` (`outcome.perfect`) stayed at `0/350 -> 0/350`; partial-credit scenarios (`final_reward > 0`) moved from `19/350` to `114/350` (`mean_reward` `0.0081 -> 0.1442`) from learning Stage-1 JSON formatting, while unnecessary changes rose from `15.4%` to `66.7%`.

## Quickstart

Requires Python `3.12` and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone <repo-url> recheck
cd recheck

# Install core dependencies (add --offline if your uv cache is warm)
uv sync --frozen --python 3.12

# Verify local setup and inspect optional upstream binary status
uv run recheck doctor --json

# Offline 4-flow walkthrough (writes sanitized_example.json & repro_summary.json)
uv run recheck demo --out-dir "${TMPDIR:-/tmp}/recheck-demo"

# Single-file offline interactive HTML report (standalone demo mode)
uv run recheck viz --out "${TMPDIR:-/tmp}/recheck-viz.html"

# Core test suite (deselects optional integration markers)
uv run pytest -m "not verifiers and not dagmem and not sure" -ra

# Standalone examples
uv run python examples/01_custom_materials_scenario.py --json
uv run python examples/02_evaluate_custom_solver.py --json
uv run python examples/03_ledger_graph_and_handoff.py --json
```

Passing `--evidence-dir DIR` or `--ablation-dir DIR` to `recheck viz` embeds task diagrams, 95% bootstrap forest plots, handoff timelines, RL diagnostics, and searchable episode tables into one standalone HTML file (`EN / ZH` toggle and `Auto / Light / Dark` themes; flags in [docs/CLI_REFERENCE.md](docs/CLI_REFERENCE.md)).

## Layout, Docs & Optional Integrations

```text
recheck/
├── README.md / README.zh-CN.md
├── LICENSE
├── pyproject.toml / uv.lock
├── docs/
│   ├── USER_GUIDE.md / USER_GUIDE.zh-CN.md
│   ├── ARCHITECTURE.md / ARCHITECTURE.zh-CN.md
│   └── CLI_REFERENCE.md / CLI_REFERENCE.zh-CN.md
├── examples/
│   ├── README.md
│   ├── 01_custom_materials_scenario.py
│   ├── 02_evaluate_custom_solver.py
│   └── 03_ledger_graph_and_handoff.py
├── src/
│   ├── recheck/             # protocol, core ledger/graph, domains, grading, control,
│   │                        # harness, memory, eval, experiments, runners, training, delivery
│   └── recheck_materials/   # Verifiers environment plugin
└── tests/                   # markers: verifiers, dagmem, sure
```

- [User Guide](docs/USER_GUIDE.md) ([ZH](docs/USER_GUIDE.zh-CN.md)): setup, evaluating custom policies on the 1,800-scenario pool, authoring scenarios, control-plane usage, optional integrations, and troubleshooting.
- [Architecture](docs/ARCHITECTURE.md) ([ZH](docs/ARCHITECTURE.zh-CN.md)): module layers, cross-layer invariants, and source map.
- [CLI & Env Reference](docs/CLI_REFERENCE.md) ([ZH](docs/CLI_REFERENCE.zh-CN.md)): every `recheck` subcommand, `python -m` entrypoint, flag, environment variable, and exit code.
- [Examples](examples/README.md): offline scripts for materials grading, solver evaluation, and ledger/graph/handoff replay.

Optional sibling repositories for integration tests (`verifiers` `38dedcf4`, `SURE` `5e43d1e0`, `dagmem` `a2cf0aa5`) are documented in [User Guide](docs/USER_GUIDE.md). The 1,800-scenario pool uses 60/20/20 train/dev/blind splits (`recheck-split-v1`), defaulting to `public_test` and reading formal blind keys from `RECHECK_GRADER_SPLIT_KEY_FILE`.

Licensed under the [MIT License](LICENSE).
