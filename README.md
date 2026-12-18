# Recheck

> **English** | [Simplified Chinese](README.zh-CN.md) | [User Guide](docs/USER_GUIDE.md) | [Architecture](docs/ARCHITECTURE.md) | [CLI Reference](docs/CLI_REFERENCE.md) | [Examples](examples/README.md) | [License](LICENSE)

Recheck is a reproducible benchmark and training environment for
**evidence-revision agents**. One evidence revision is the unit of study:
given a task whose initial decisions depend on versioned evidence, an agent
must discover which decisions need rechecking after a revision, revise only the
affected decisions, and preserve work that is still valid — under a hard tool
budget, with immutable receipts, a self-consistent event ledger, cross-harness
handoff, and blind evaluation. The core offline workflow needs only Python 3.12
plus the locked `uv` environment (`pydantic`, `jsonschema`, `pytest`).

## Key Findings & Why Three Repositories Are Integrated

1. **Integrating all three repositories is necessary; `dagmem` alone is not enough across both domains.** On 48 development tasks with `Qwen/Qwen2.5-7B-Instruct`, `dagmem` alone reaches mean reward `0.3679`, below `flat_log` (`0.3804`), and triggers 35 budget violations in the software domain. Combining `verifiers + SURE + dagmem` raises mean reward to `0.4716` with 95% CIs strictly above zero against `bare`, `flat_log` and `dagmem`, cuts budget violations to 2, and reaches recheck precision and recall of `1.000`.
2. **The stack solves selective rechecking and budget control, not small-model arithmetic.** The capability threshold is around 7B (1.5B and 3B models bottom out at Stage 1). In the materials domain `full_stack` lowers the unnecessary change rate to `0.0%`, but the 7B recomputation still has arithmetic drift: strict pass on materials remains `0/24`, while software rises from `0/23` to `9/23 = 39.1%`.
3. **On `deepseek-flash`, memory clearly helps, while `dagmem` over `flat_log` touches zero on 12 tasks.** Paired differences are `+0.141 [+0.083, +0.191]` for `dagmem` versus `no_memory` and `+0.024 [0.000, +0.056]` for `dagmem` versus `flat_log`; Claude, Codex and Pi perform close to one another under `dagmem`.
4. **Cross-harness handoff is verified; single-step RL proves pipeline operability only.** In the handoff replay, all `5/5` stale writes from the old executor are rejected by the lease epoch (`0` succeeded). The single-step RL diagnostic keeps strict pass rate at `0/350 → 0/350`; mean reward moves from `0.0081` to `0.1442` mainly through Stage 1 JSON formatting, while unnecessary changes worsen from `15.4%` to `66.7%`.

The three repositories divide the work:

- **`verifiers`** provides the hard tool-budget gateway, independent judge and RL training environment. It blocks passes without evidence, but lacks cross-stage memory after Stage 1 is sealed.
- **`dagmem`** propagates upstream retraction and supersession over a directed acyclic dependency graph. It clearly beats a flat log in the materials domain, but still repeats checks and exhausts the budget in multi-file software engineering.
- **`SURE`** parses structured verification reports (JsonReport v3), detects case conflicts, and reuses old SHA-256 receipts for unchanged checks via content fingerprints, so the limited budget goes to truly affected checks.

## Key Experimental Results

### `Qwen/Qwen2.5-7B-Instruct`: 48 tasks × 4 arms

`evidence/ablation_qwen7b_4arm/` records 24 materials + 24 software tasks
(48 tasks × 4 arms = 192 trajectories; 4 × RTX 3090; `$0` inference API cost;
0 overlap with public and formal blind splits; 192/192 offline re-grade
matches). Arms: `bare`, `flat_log`, `dagmem` (real Rust `dagmem 0.1.0`), and
`full_stack` (Verifiers gateway + SURE `parse_json_report_v3` /
`check_case_conflicts` / `plan_fine_grained_reuse` + `dagmem`).

| Arm | Mean reward | Budget violations | Strict pass rate | Recheck precision / recall |
|---|---|---|---|---|
| `bare` | `0.3037` | `33` | `0.0000` | `0.800 / 0.954` |
| `flat_log` | `0.3804` | `26` | `0.1489` | `0.890 / 0.963` |
| `dagmem` | `0.3679` | `35` | `0.0851` | `0.899 / 0.982` |
| `full_stack` | `0.4716` | `2` | `0.1915` | `1.000 / 1.000` |

Paired mean-reward differences (95% paired cluster-bootstrap CI, 2,000
resamples):

- `full_stack − bare`: `+0.1679 [+0.0967, +0.2314]`
- `full_stack − flat_log`: `+0.0912 [+0.0214, +0.1527]`
- `full_stack − dagmem`: `+0.1038 [+0.0580, +0.1531]`

Domain breakdown: on materials (24 tasks), `dagmem − flat_log` is
`+0.0694 [+0.0399, +0.0972]` and `full_stack` reaches mean reward `0.3559`
with `0.0%` unnecessary change rate; on software (24 tasks), `dagmem` alone
triggers `35` budget violations (mean reward `0.4039`), while `full_stack`
lowers budget violations to `2`, reaches mean reward `0.5924`, and strict pass
rate `9/23 = 39.1%` versus `0/23` for `bare`.

### `deepseek-flash`: 12 tasks × 5 arms

`evidence/P5.2/02/` covers one model (`deepseek-flash`, temperature `0.0`,
seeds `[101, 202, 303]`) on 12 dev scenarios across 5 arms
(`claude__no_memory`, `claude__flat_log`, `claude__dagmem`, `codex__dagmem`,
`pi__dagmem`; 180 primary episodes + 3 auxiliary intervention episodes; total
cost `$21.491483`, below the `$45` hard stop). Memory helps clearly, while the
difference between `dagmem` and `flat_log` touches zero on this small slice:

- `dagmem − no_memory`: `+0.141 [+0.083, +0.191]`
- `dagmem − flat_log`: `+0.024 [0.000, +0.056]`
- Claude, Codex and Pi under `dagmem` perform close to one another; the
  comparison does not justify claiming `dagmem` beats `flat_log` on other
  models or harnesses.

### Handoff Verification and Single-Step RL Honest Scope

- **Cross-harness handoff:** all `9/9` real handoff runs pass, and all `5/5`
  stale writes from the old executor are rejected with `RECHECK_E_EPOCH_STALE`
  (`0` succeeded).
- **Single-step RL diagnostic:** `single_step_claim_scope = "pipeline_operability_only_not_training_gain"`.
  It verifies the training and re-evaluation pipeline only — **not** a training
  gain. Strict pass rate (`strict_pass_rate`, from `outcome.perfect`) stays
  `0/350 → 0/350`, partial credit (`final_reward > 0`) moves `19/350 → 114/350`,
  mean reward (`mean_reward`) moves `0.0081 → 0.1442`, and unnecessary change
  rate worsens `15.4% → 66.7%`. Any
  training-gain claim requires multi-seed, equal-budget, controlled comparisons
  with independent blind evaluation.

## Quickstart: 3-Minute Offline Reproduction

Requirements: Python `3.12` and [`uv`](https://docs.astral.sh/uv/). No network,
GPU, database server or optional integration is needed for the core offline
reproduction. From a clean checkout:

```bash
git clone --no-local <path-to-recheck> recheck-clean
cd recheck-clean

# 1. Frozen offline install into a fresh Python 3.12 environment
uv sync --frozen --offline --python 3.12
# When the uv cache is warm or network is available:
# uv sync --frozen --python 3.12

# 2. Local-only diagnostics (JSON; zero network calls)
uv run --offline recheck doctor --json

# 3. Offline end-to-end demo (4 core flows, deterministic JSON output)
uv run --offline recheck demo --out-dir "${TMPDIR:-/tmp}/recheck-demo"
# Equivalent module entry point:
# uv run --offline python -m recheck.delivery.repro_demo --out-dir "${TMPDIR:-/tmp}/recheck-demo"

# 4. Single-file offline interactive HTML report (zero external URLs)
uv run --offline recheck viz --out "${TMPDIR:-/tmp}/recheck-viz.html"

# 5. Core offline test suite (expects 0 failed, 0 skipped)
uv run --offline pytest -m "not verifiers and not dagmem and not sure" -ra

# 6. Three runnable core-only examples
uv run --offline python examples/01_custom_materials_scenario.py --json
uv run --offline python examples/02_evaluate_custom_solver.py --json
uv run --offline python examples/03_ledger_graph_and_handoff.py --json
```

`recheck viz` accepts `--evidence-dir DIR` to auto-discover experiment
artifacts (including `<evidence_dir>/ablation_qwen7b_4arm` with `summary.json`
and `episodes.jsonl`), and `--ablation-dir DIR` to point at an ablation
directory explicitly; `--lang {en,zh}`, `--title TEXT`, `--demo-json`, `--p41-dir`,
`--p52-dir` and `--p62-dir` are also available. See
[docs/CLI_REFERENCE.md](docs/CLI_REFERENCE.md).

Expected: `uv sync --frozen --offline --python 3.12` exits `0`; `recheck doctor
--json` exits `0` with `"overall_status": "ok_isolated"` and
`"network_calls_made": 0` when optional sibling repos are absent; `recheck demo`
writes deterministic `sanitized_example.json` and `repro_summary.json`; `recheck
viz` writes a self-contained HTML file with `"leak_count": 0`; the core pytest
command exits `0` with `0 failed` and `0 skipped` (optional integration tests
are deselected, never silently skipped).

## Directory, Documentation & Locked Upstreams

```text
recheck/
├── README.md / README.zh-CN.md
├── LICENSE
├── pyproject.toml / uv.lock
├── docs/                  # 6 core bilingual guides
├── examples/              # 3 runnable offline scripts + README
├── src/
│   ├── recheck/           # protocol, core, domains, grading, control, harness,
│   │                      # memory, eval, experiments, runners, training, delivery
│   └── recheck_materials/ # Verifiers native plugin package
└── tests/                 # markers: verifiers, dagmem, sure
```

| Document | Contents |
|---|---|
| [docs/USER_GUIDE.md](docs/USER_GUIDE.md) ([ZH](docs/USER_GUIDE.zh-CN.md)) | Task-oriented scenarios: install, evaluate a policy, author scenarios, run experiments, control plane, optional integrations, troubleshooting |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) ([ZH](docs/ARCHITECTURE.zh-CN.md)) | System layers, core design invariants, source tree map |
| [docs/CLI_REFERENCE.md](docs/CLI_REFERENCE.md) ([ZH](docs/CLI_REFERENCE.zh-CN.md)) | Every CLI command/flag, module entry point, environment variable and exit code |
| [examples/README.md](examples/README.md) | Runnable core-only offline examples and exact run commands |
| [examples/01_custom_materials_scenario.py](examples/01_custom_materials_scenario.py) | Build and grade a custom two-stage materials scenario |
| [examples/02_evaluate_custom_solver.py](examples/02_evaluate_custom_solver.py) | Evaluate two custom solvers on a frozen-pool slice |
| [examples/03_ledger_graph_and_handoff.py](examples/03_ledger_graph_and_handoff.py) | Ledger, dependency graph replay, control handoff and fork |

Pinned upstream repositories (checked offline by `recheck doctor`):

| Repository | Pinned commit | Locked artifact |
|---|---|---|
| `verifiers` | `38dedcf463855636bc79bbcc25d0101cf45a6b84` | wheel `0.5.2.dev29`, SHA-256 `182d43c2a183e61c00e229392b5f33935ac90b3038bbd093669597853caae7bf` |
| `SURE` | `5e43d1e0e0ed9234debe7a4d35ff8f0c9338f3e7` | binary `SURE 0.1.2`, SHA-256 `3c9306d1962f4a8f06c5caf8567ed1d3fd5c505b4edf1a1f0492c77e5b67c6f5` |
| `dagmem` | `a2cf0aa5f1e177bf14074e2d7c5a74477ec915a4` | binary `dagmem 0.1.0`, SHA-256 `d1ae0e52b053716001b78e63da6acf3995129ac94bc5242da7eba144f40137ed` |

These optional artifacts are not included in the clean offline install; marked
tests fail closed when an artifact is missing and are deselected by the core
pytest command. See [docs/USER_GUIDE.md](docs/USER_GUIDE.md) for enabling them.

**Scientific honesty and blind-split isolation.** All public development and
evidence workflows use the clearly labelled `public_test` split key. The formal
blind split key is held exclusively by the independent reviewer, is never
stored in the repository, CLI arguments, logs, manifests, evidence packages or
solver environment, and missing formal keys fail closed with
`RECHECK_E_MISSING_FORMAL_SPLIT_KEY` — there is no fallback to the test key.
Single-step RL results prove pipeline operability only, not training gain.
Release and publication decisions belong to the user; the project tooling only
makes local commits and never pushes or publishes.
