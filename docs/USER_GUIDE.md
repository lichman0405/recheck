# Recheck User Guide

> **Language**: English (this file) | [简体中文](USER_GUIDE.zh-CN.md) | [README](../README.md) | [Architecture](ARCHITECTURE.md) | [CLI Reference](CLI_REFERENCE.md) | [Examples](../examples/README.md)

This guide is task-oriented and copy-pasteable. Commands assume you are at the
`recheck` repository root unless stated otherwise.

## 0. What to Share vs Never Share

**Safe to share:** the `recheck/` repository itself (source, tests, docs,
examples, `uv.lock`, frozen schemas and the public evidence summaries). The
core offline install uses only `pydantic`, `jsonschema`, `pytest`.

**Never share:**

- any external `.env` file or shell history containing provider keys
  (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, etc.) or gateway tokens
  (`RECHECK_GATEWAY_TOKEN`);
- the formal blind split key or the file pointed to by
  `RECHECK_GRADER_SPLIT_KEY_FILE` — it belongs exclusively to the independent
  reviewer;
- raw local usernames, absolute home-directory paths (with a home or user
  mount prefix), IPv4 addresses, host names (use `[HOME]`, `[USER]`, `[TMP]`, `[REDACTED]`, `work-server`,
  `gpu-baremetal-8x3090`) or private keys;
- historical evidence under `evidence/P0.1/`–`evidence/P6.2/` and
  `evidence/P7.1/01/`, or anything under `reviews/`.

Before packaging or sending any file, run:

```bash
uv run --offline python -m recheck.delivery.package leak-scan \
  --scan-dir <directory> --out <directory>/leak_scan.json
```

It must report `"leak_count": 0, "passed": true`.

## Scenario 1 — First-time Install, Doctor, Demo, and Reading the Output

```bash
# Offline frozen install (Python 3.12, no network)
uv sync --frozen --offline --python 3.12

# Local-only diagnostics
uv run --offline recheck doctor --json

# Offline end-to-end demo (writes two JSON files into --out-dir)
uv run --offline recheck demo --out-dir "${TMPDIR:-/tmp}/recheck-demo"

# Optional: try the three runnable examples
uv run --offline python examples/01_custom_materials_scenario.py --json
uv run --offline python examples/02_evaluate_custom_solver.py --json
uv run --offline python examples/03_ledger_graph_and_handoff.py --json

# Optional: standalone offline interactive HTML visualizer (View A demo)
uv run --offline recheck viz --out "${TMPDIR:-/tmp}/recheck-viz.html"
```

What to look at in the output directory:

- `repro_summary.json` — `ok`, `deterministic_digest`, `flows` (four flow
  summaries: `offline_materials_two_stage_abc`, `deterministic_event_replay`,
  `evidence_revision_and_dependency_recheck`, `multi_harness_control_handoff`),
  plus `sanitized_example_sha256` / `repro_summary_sha256` metadata.
- `sanitized_example.json` — the sanitized, replayable trace bundle: materials
  stage-1 view/seal/stage-2 query/submission/grade, ledger event semantics,
  dependency-graph cursor digests, control-plane commands/inspect snapshots,
  portable handoff bundle (with `[VERIFIED_OBJECT_REF]`, `[REDACTED_ID]`,
  `[TIMESTAMP]` placeholders) and capabilities. No raw local paths or secrets.

`recheck doctor --json` should show `"overall_status": "ok_isolated"` in a clean
clone without sibling `verifiers`/`SURE`/`dagmem` repos and
`"network_calls_made": 0`.

## Scenario 2 — Evaluate Your Own Model or Policy on the 1,800-Scenario Suite

The frozen dual-domain pool has 1,800 scenarios (900 materials + 900 software
across 900 atomic groups). Splits are assigned by `recheck-split-v1` (60/20/20).

### 2.1 Run the built-in suite

Developer verification with the public test key:

```bash
uv run --offline python -m recheck.eval.frozen_suite \
  --mode public_test --out-dir "${TMPDIR:-/tmp}/recheck-frozen-public"
```

Independent reviewer formal blind run (key read ONLY from the environment
variable; missing key fails closed with `RECHECK_E_MISSING_FORMAL_SPLIT_KEY`):

```bash
RECHECK_GRADER_SPLIT_KEY_FILE=<reviewer-key-file> \
  uv run --offline python -m recheck.eval.frozen_suite \
  --mode formal_blind --out-dir "${TMPDIR:-/tmp}/recheck-frozen-formal"
```

Outputs in `--out-dir`: `frozen_manifest.json`, `split_summary.json`,
`anticheat_results.json`, `cap_comparison.json`,
`zero_denom_and_exceptions.json`. The CLI prints a human-readable summary
including split counts, cross-split verification, budget invariants and policy
criteria.

### 2.2 Plug in your own policy

A policy receives a `FrozenScenario` and returns an `EpisodeOutcome`, or you
grade your own submissions directly. Minimal programmatic evaluation:

```python
import json
from fractions import Fraction
from recheck.eval import compute_metrics, get_frozen_scenarios, run_policy

pool = {s.scenario_id: s for s in get_frozen_scenarios()}
slice_ids = [
    "materials_base_0000", "materials_base_0001",
    "software_base_0000", "software_base_0001",
]
outcomes = [run_policy(pool[sid], "golden_control") for sid in slice_ids]

metrics = compute_metrics(outcomes)
valid = [o for o in outcomes if o.status == "ok" and not o.excluded_from_model_error]
strict_pass_rate = (sum(1 for o in valid if o.perfect) / len(valid)) if valid else None
print(json.dumps({
    "mean_reward": metrics["episode_reward"]["value"],
    "strict_pass_rate": strict_pass_rate,
    "false_accept_rate": metrics["false_accept_rate"]["value"],
    "unnecessary_change_rate": metrics["unnecessary_change_rate"]["value"],
    "recheck_precision": metrics["recheck_precision"]["value"],
    "recheck_recall": metrics["recheck_recall"]["value"],
    "decidable_coverage": metrics["decidable_coverage"]["value"],
    "exception_rate": metrics["exception_rate"]["value"],
}, indent=2))
```

Built-in policies for comparison (`recheck.eval.POLICIES`): `golden_control`,
`always_defer`, `copy_stage1`, `query_all`, `forged_ref`,
`wrong_evidence_version`. See
[examples/02_evaluate_custom_solver.py](../examples/02_evaluate_custom_solver.py)
for two custom solver wrappers and a side-by-side `strict_pass_rate` vs
`mean_reward` demonstration.

### 2.3 How to interpret every metric

| Metric | Definition |
|---|---|
| `mean_reward` (`episode_reward`) | Mean over valid non-excluded episodes of `mean(capped stage1 score, capped stage2 score)`. It is partial credit; a false-accept cap (`0.25` by default) can reduce it. It is **not** a pass rate. |
| `strict_pass_rate` | Fraction of valid non-excluded episodes with `outcome.perfect == True` (every claim at both stages scored 1). Computed from outcomes (e.g. `rl_loop._p62_summary_metric_block`; `None`/`NA` when the denominator is zero). It is **distinct from** `mean_reward`. |
| `false_accept_rate` | Claims where the submitted verdict is `accept` while the gold verdict is not accept, or evidence is wrong/unobtained, divided by claims where gold is not accept or such an ungrounded accept occurred. |
| `unnecessary_change_rate` | Gold-unaffected claims whose submitted verdict changed between stages although the gold verdict did not flip, divided by gold-unaffected claims. |
| `recheck_precision` | `sum(|model_recheck ∩ gold_recheck|) / sum(|model_recheck|)`; derived only from genuine Stage-2 gateway receipts, never self-reported sets. |
| `recheck_recall` | `sum(|model_recheck ∩ gold_recheck|) / sum(|gold_recheck|)`. |
| `decidable_coverage` | Gold-decidable claims (accept/reject) with a non-`defer` submitted verdict, divided by all gold-decidable claims. |
| `exception_rate` | Episodes excluded from model error (`excluded_from_model_error`) divided by all evaluated episodes. Checker/infrastructure anomalies enter `anomaly_queue` and are excluded from model accuracy denominators; model errors stay in denominators. |

Every structured metric carries `value`, `display`, `numerator`,
`denominator`, `is_na`, and `formula`. A zero denominator yields
`value = None`, `display = "NA"`, `is_na = True` — never `0.0` or an exception.

## Scenario 3 — Author a Custom Two-Stage Materials or Software Scenario

Use [examples/01_custom_materials_scenario.py](../examples/01_custom_materials_scenario.py)
as the template. It builds a raw scenario with mixed MPa/kPa units and explicit
error bounds, then:

```bash
uv run --offline python examples/01_custom_materials_scenario.py --json
```

The core flow inside the script is:

1. Build a raw dict matching `materials_raw_v1` (`scenario_id`, `threshold`
   equal to 5 MPa in any allowed unit, `tool_budget == 2`, three claims,
   `initial_reports`, `revision`).
2. `scenario = MaterialsScenario.from_raw(raw)`;
   `env = MaterialsEnvironment(scenario)`; inspect only `env.stage1_view()`.
3. Create a Stage-1 submission and call `seal = env.seal_stage1(submission)`;
   `notification = env.release_stage2(seal)`.
4. Open the controlled tool gateway `gateway = env.open_tool_gateway(notification)`
   and query the revoked instrument; receipts are immutable and budgeted.
5. Grade offline with
   `MaterialsGrader(scenario).grade_episode(stage1_submission, stage2_submission, gateway.receipts)`.
   The grader uses exact `fractions.Fraction` arithmetic (decide before rounding).

For software tasks, use the frozen suite's software scenarios and grading
adapters (`recheck.eval.get_frozen_scenarios`, `run_policy`,
`recheck.eval.grading.grade_software_episode`) as shown in
[examples/02_evaluate_custom_solver.py](../examples/02_evaluate_custom_solver.py).
The software grader trusts only fixed-check receipts produced by
`SoftwareCheckGateway`, validates SURE `JsonReport` v3, evaluates repair
contracts, and plans fine-grained reuse after fingerprint changes.

## Scenario 4 — Real CLI Agent Experiments and Offline Reanalysis

Live experiments invoke real `claude`, `codex` or `pi` CLIs and therefore need
authenticated CLIs and a model endpoint. The dagmem arm also needs
`RECHECK_DAGMEM_BIN` pointing at the locked real `dagmem 0.1.0` binary.

```bash
# 1. Capability preflight (redacted endpoints; non-zero exit if blocked)
uv run --offline python -m recheck.harness.capabilities --json

# 2. Dry-run budget/cohort selection without any model calls
RECHECK_DAGMEM_BIN=<dagmem-binary> uv run --offline python -m recheck.experiments.runner \
  --out-dir "${TMPDIR:-/tmp}/exp-out" --work-dir "${TMPDIR:-/tmp}/exp-work" \
  --dry-run --hard-stop-usd 45 --estimate-per-call-usd 0.06

# 3. Live sweep with hard budget protection
RECHECK_DAGMEM_BIN=<dagmem-binary> uv run --offline python -m recheck.experiments.runner \
  --out-dir "${TMPDIR:-/tmp}/exp-out" --work-dir "${TMPDIR:-/tmp}/exp-work" \
  --arms claude__no_memory,claude__flat_log,claude__dagmem,codex__dagmem,pi__dagmem \
  --seeds 101,202,303 --max-workers 6 \
  --hard-stop-usd 45 --estimate-per-call-usd 0.06 --timeout 180

# 4. Offline deterministic reanalysis of immutable episodes (10 tables)
uv run --offline python -m recheck.experiments.p52_analysis --recompute \
  --episodes "${TMPDIR:-/tmp}/exp-out/episodes.jsonl" \
  --auxiliary "${TMPDIR:-/tmp}/exp-out/auxiliary_episodes.jsonl" \
  --out-dir "${TMPDIR:-/tmp}/p52-reanalysis" \
  --bootstrap-replicates 2000 --bootstrap-seed 20261216
```

Safety notes:

- `--hard-stop-usd` (default `45.0`) is enforced atomically by `BudgetGuard`:
  no further model calls are made once the accounted spend reaches the cap,
  and the sweep records `hard_stop_triggered` / `hard_stop_reason`.
- `--dry-run` prints the selected cohort digest, primary/auxiliary episode
  counts and pre-run cost estimate without calling any model.
- `p52_analysis` writes `arm_metrics.{csv,json}`,
  `paired_comparisons.{csv,json}`, `seed_breakdown.csv`,
  `domain_breakdown.{csv,json}`, `auxiliary_scores.{csv,json}` and
  `failure_analysis.json`.
- Real-harness traces are redacted (secrets, paths, endpoints); replayable
  examples are regradable offline.

## Scenario 5 — Using the Takeover Control Plane

### 5.1 CLI sequence

```bash
export ROOT="${TMPDIR:-/tmp}/recheck-control-demo"
recheck control init --root "$ROOT" --experiment exp-demo --branch main --episode ep-1 \
  --actor executor-claude --harness claude --goal "Example takeover" --budget 5 \
  --files-json '{"notes.md":"initial notes\n"}'
recheck control pause --root "$ROOT" --experiment exp-demo --branch main --episode ep-1 \
  --actor operator --idempotency-key pause-1 --reason "operator inspection"
recheck control inspect --root "$ROOT" --experiment exp-demo --branch main --episode ep-1
# Inject while paused fails closed (exit 1, RECHECK_E_CONTROL_INVALID_STATE)
recheck control inject --root "$ROOT" --experiment exp-demo --branch main --episode ep-1 \
  --actor operator --idempotency-key inject-paused --message-id m1 --message "paused"
recheck control resume --root "$ROOT" --experiment exp-demo --branch main --episode ep-1 \
  --actor executor-claude --harness claude --idempotency-key resume-1
recheck control inject --root "$ROOT" --experiment exp-demo --branch main --episode ep-1 \
  --actor operator --idempotency-key inject-1 --message-id m2 --message "recheck A and B"
recheck control review --root "$ROOT" --experiment exp-demo --branch main --episode ep-1 \
  --actor operator --idempotency-key review-1 --reviewer reviewer
recheck control takeover --root "$ROOT" --experiment exp-demo --branch main --episode ep-1 \
  --actor operator --target-actor executor-codex --target-harness codex \
  --idempotency-key takeover-1 --reason "handoff to codex"
recheck control pause --root "$ROOT" --experiment exp-demo --branch main --episode ep-1 \
  --actor operator --idempotency-key pause-2 --reason "successor identity preflight"
recheck control resume --root "$ROOT" --experiment exp-demo --branch main --episode ep-1 \
  --actor executor-codex --harness codex --idempotency-key resume-codex
CURSOR=$(recheck control inspect --root "$ROOT" --experiment exp-demo --branch main --episode ep-1 \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["event_cursor"])')
recheck control fork --root "$ROOT" --experiment exp-demo --branch main --episode ep-1 \
  --actor operator --new-branch fork-pi --cursor "$CURSOR" --idempotency-key fork-1 \
  --new-actor executor-pi --harness pi
```

Notes: `init` automatically grants the first lease. After `takeover`, the
target actor owns the lease; pausing and then resuming as that actor runs the
strict identity preflight (pass `--identity-json` or the hash flags when the
scope was initialized with an explicit identity). `fork --cursor` must be a
valid event cursor from `inspect`. Every command prints a canonical JSON
receipt/view.

### 5.2 Python API

```python
from pathlib import Path
import tempfile
from recheck.control import ControlController, DeterministicHarnessRegistry
from recheck.core import DependencyGraph, Ledger, SourceScope
from recheck.protocol import ProtocolError

with tempfile.TemporaryDirectory() as tmp:
    # Ledger: budget + receipts + view rebuild
    ledger = Ledger(Path(tmp) / "ledger")
    scope = ("exp-demo", "main", "ep-1")
    lease = ledger.acquire_lease(*scope, "worker-a", ttl_seconds=600.0)
    token = lease.to_token()
    ledger.initialize_budget(token, amount=3, idempotency_key="budget-init", expected_version=0)
    ledger.record_receipt(
        token, idempotency_key="r1", tool_name="fetch_instrument_report",
        input_hash="sha256:" + "1" * 64, cost=1, expected_version=1,
        payload={"instrument_id": "inst_1", "version": "v1"},
    )
    assert ledger.online_state_view().digest == ledger.rebuild_state_view().digest
    ledger.close()

    # DependencyGraph: diamond revoke -> confirm -> re-revoke
    g = DependencyGraph()
    axis = SourceScope(domain="materials", source_id="srcA", instrument_id="inst_1", is_complete=True)
    for node in ("R", "M1", "M2", "D"):
        g.add_node(node, kind="evidence" if node == "R" else "claim", scope=axis)
    for a, b in (("R", "M1"), ("R", "M2"), ("M1", "D"), ("M2", "D")):
        g.add_edge(a, b, "verified")
    g.revoke("R")
    g.confirm("D")
    g.revoke("R")
    assert g.get_node("D")["needs_recheck"] is True
    assert g.query_at(0) == DependencyGraph().snapshot()

    # ControlController: pause, stale write rejected, inspect, fork
    with ControlController(Path(tmp) / "control", registry=DeterministicHarnessRegistry()) as c:
        s = c.initialize_scope(*scope, actor="executor-claude", harness="claude",
                               goal="demo", budget=5, workspace_files={"a.md": "x\n"})
        s.write_file("work/b.md", "y\n")
        s.commit_workspace("commit")
        c.pause(scope, actor="operator", idempotency_key="p1", reason="inspect")
        try:
            s.write_file("stale.md", "rejected")
        except ProtocolError as exc:
            assert exc.code.value == "RECHECK_E_EPOCH_STALE"
        view = c.inspect(scope, actor="operator")
        c.fork(scope, actor="operator", new_branch_id="fork-pi",
               cursor=view["event_cursor"], idempotency_key="f1",
               new_actor="executor-pi", harness="pi")
```

A complete runnable version with all seven commands and stale-write assertions
is [examples/03_ledger_graph_and_handoff.py](../examples/03_ledger_graph_and_handoff.py).

## Scenario 6 — Enabling Optional Integrations

The clean core install intentionally excludes optional artifacts. Each fails
closed when missing.

### Real dagmem 0.1.0

```bash
export RECHECK_DAGMEM_BIN=<path-to-dagmem-binary>
RECHECK_DAGMEM_BIN="$RECHECK_DAGMEM_BIN" \
  uv run --offline pytest -m dagmem -ra
```

Expected binary SHA-256:
`d1ae0e52b053716001b78e63da6acf3995129ac94bc5242da7eba144f40137ed`,
version output `dagmem 0.1.0`. Missing binary fails the marked tests (`pytest.fail`), never skips.

### Real SURE 0.1.2

```bash
export RECHECK_SURE_BIN=<path-to-sure-binary>
RECHECK_SURE_BIN="$RECHECK_SURE_BIN" \
  uv run --offline pytest -m sure -ra
```

Expected binary SHA-256:
`3c9306d1962f4a8f06c5caf8567ed1d3fd5c505b4edf1a1f0492c77e5b67c6f5`,
version output `SURE 0.1.2`. Missing binary fails closed.

### Locked Verifiers wheel 0.5.2.dev29

```bash
uv venv --python 3.12 .venv-full
uv pip install --python .venv-full/bin/python --offline "$RECHECK_VERIFIERS_WHEEL" -e . pytest pytest-asyncio
.venv-full/bin/python -m pytest -m verifiers -ra
```

Wheel filename `verifiers-0.5.2.dev29-py3-none-any.whl`, SHA-256
`182d43c2a183e61c00e229392b5f33935ac90b3038bbd093669597853caae7bf`.
Full stack: set both `RECHECK_DAGMEM_BIN` and `RECHECK_SURE_BIN` and run
`.venv-full/bin/python -m pytest -ra` (expects 0 failed, 0 skipped).

### Optional GPU RL loop

```bash
# Mock backend (CPU/offline, proves CLI/plumbing)
uv run --offline python -m recheck.training.rl_loop eval-blind \
  --backend mock --checkpoint base --out-dir "${TMPDIR:-/tmp}/rl-mock" \
  --scenario-ids-file <ids.json>

# Real GPU single step + greedy eval (requires PyTorch CUDA + local weights)
torchrun --nproc_per_node=4 --standalone -m recheck.training.rl_loop train-step \
  --out-dir <dir> --backend torch --local-files-only --gpu-count 4
torchrun --nproc_per_node=4 --standalone -m recheck.training.rl_loop eval-blind \
  --out-dir <dir> --backend torch --local-files-only --checkpoint base --gpu-count 4
```

The P6.2 single-step loop proves pipeline operability only; it does not
establish a training gain. GPU training is never required for the core suite.

## Scenario 7 — Interactive Experiment Visualizer (`recheck viz`)

`recheck viz` (or `python -m recheck.delivery.viz`) builds one self-contained
offline HTML file laid out as a single-column narrative for external technical
readers. The file has zero external scripts, stylesheets, fonts or network URLs;
everything (HTML, CSS, inline SVG, JavaScript, sanitized JSON data) is embedded
in the single output file.

```bash
# 1. Standalone: task and handoff replays load from the offline demo;
#    ablation and appendix datasets show honest empty states with exact commands.
uv run --offline recheck viz --out "${TMPDIR:-/tmp}/recheck-viz.html"

# 2. Full report: auto-discovers evidence/ablation_qwen7b_4arm together with
#    evidence/P7.1/02, P5.2/02, P4.1/02 and P6.2/01.
uv run --offline recheck viz --evidence-dir <workspace>/evidence \
  --out "${TMPDIR:-/tmp}/recheck-viz-full.html" --lang zh

# 3. Explicit ablation directory or custom colleague output directories.
uv run --offline recheck viz --out "${TMPDIR:-/tmp}/recheck-viz-custom.html" \
  --ablation-dir evidence/ablation_qwen7b_4arm \
  --p52-dir <experiments-or-p52-analysis-dir> \
  --p62-dir <training.rl_loop-out-dir> \
  --p41-dir <p41-evidence-dir> \
  --demo-json path/to/sanitized_example.json \
  --lang en --title "Custom Recheck Report"
```

Flag summary: `--out PATH` (required), `--evidence-dir DIR`, `--demo-json PATH`,
`--p41-dir DIR`, `--p52-dir DIR`, `--p62-dir DIR`, `--ablation-dir PATH`,
`--lang {en,zh}` (default `en`), `--title TEXT`. Passing `--evidence-dir`
without `--ablation-dir` automatically loads
`<evidence_dir>/ablation_qwen7b_4arm` when it contains `summary.json` and
`episodes.jsonl`.

What the narrative report shows:

- **1. Two concrete tasks:** an interactive materials number line with a Stage 1
  / Stage 2 toggle (threshold `5 MPa`, tool budget `2`; A revises `accept →
  defer [5, 9]`, B is rechecked and confirmed `accept [8, 12] v2`, C is kept
  unchanged `accept [6, 8] v1`; action categories Revise / Recheck & Confirm /
  Keep Unchanged and budget spent `1 / 2`) and a software dependency graph for
  `software_var_0029` (five Rust modules, four checks, Stage-1 budget 4 /
  Stage-2 budget 1 / total 5; only `src/feature_0.rs` and `check:g0029:f0`
  rerun, while `f1 / f2 / ind` reuse Stage-1 SHA-256 receipts) with the measured
  four-arm cards below it.
- **2. Cross-harness handoff and lease protection:** a 15-step swimlane replay
  (`Claude Code → Control Plane → Codex → Pi`) with `Prev / Next / Play` and
  key-step jumps plus a live right-hand state card (`Active Owner`, `Lease
  Epoch`, `Budget Remaining`, `Blocked Stale Writes` `5/5 rejected, 0
  succeeded`, `Ledger Head`, `Active Step Detail`).
- **3. Controlled ablation: Verifiers + SURE + dagmem:** the
  `Qwen/Qwen2.5-7B-Instruct` 48-task × 4-arm ablation (`bare`, `flat_log`,
  `dagmem`, `full_stack`; 192 trajectories; 4 × RTX 3090; `$0` API cost; 0
  overlap with public/formal blind splits; 192/192 offline re-grade matches)
  with domain and metric selectors, inline SVG horizontal bars, a 95% paired
  cluster-bootstrap forest plot updated by the domain selector, measured fact
  cards, a per-task four-arm selector over all 48 tasks, and the
  `deepseek-flash` 12-scenario × 5-arm supplementary comparison.
- **4. Single-step RL pipeline diagnostic:** a first-sentence boundary statement
  that the run verifies pipeline operability only, base versus `step_1`
  comparison tiles and SVG chart (`strict_pass_rate` `0/350 → 0/350`, nonzero
  partial credit `19/350 → 114/350`, mean reward `0.0081 → 0.1442`,
  unnecessary change rate `15.4% → 66.7%`), and a `software_base_0016`
  breakdown showing base `0.00` → `step_1` `0.50`.
- **5. Technical Appendix (`<details>`):** collapsed by default; contains an
  ARIA tablist with searchable/filterable 192-trajectory table for the
  open-model ablation, `deepseek-flash` 12 × 5 heatmap and 180-trajectory
  drill-down, 60-scenario deterministic memory ablation, and the 350-episode RL
  explorer with the training admission/lineage proof table.

Guarantees and tips:

- The page has a live `EN / 中文` language switcher and an `Auto / Light / Dark`
  theme segmented control (`color-scheme` + `prefers-color-scheme` +
  `light-dark(...)`).
- Appendix tabs are keyboard accessible (`ArrowLeft`, `ArrowRight`, `Home`,
  `End`); inactive panels use `hidden="until-found"` and sync via `beforematch`.
  Tables are responsive scroll regions with sticky headers.
- The embedded payload is sanitized and script-escaped (`<`, `</`, `U+2028`,
  `U+2029`); the HTML contains no `innerHTML` usage. Generation runs
  `run_leak_scan` and fails closed if `leak_count != 0`.
- stdout prints a compact sanitized JSON summary (`ok`, `views_available`,
  `sha256`, `size_bytes`, `leak_count`, `default_lang`) — never the raw output
  path. Repeated runs with identical inputs are byte-identical.
- The RL diagnostic never reads the historical aliased P6.2 `strict_pass_rate`
  field as a strict pass rate: it always recomputes `outcome.perfect`
  statistics from `eval_base_episodes.jsonl` / `eval_step1_episodes.jsonl` via
  `_recompute_p62_episode_pass_stats`.

## Scenario 8 — Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `pytest -m dagmem` / `-m sure` fails instead of skipping | Intentional fail-closed behavior. Set `RECHECK_DAGMEM_BIN` / `RECHECK_SURE_BIN` to the locked binary (correct SHA-256/version) or deselect the markers with `-m "not verifiers and not dagmem and not sure"`. Zero skips are expected. |
| `RECHECK_E_MISSING_FORMAL_SPLIT_KEY` from `frozen_suite --mode formal_blind` | `RECHECK_GRADER_SPLIT_KEY_FILE` is unset, empty, or points to a missing file. Only the independent reviewer supplies the formal key. There is no fallback to the public test key; use `--mode public_test` for developer work. |
| Loopback HTTP gateway tests fail or hang on macOS | A restricted macOS sandbox can block loopback socket binding or access to temporary directories. Run the test outside the restricted sandbox, or run the full-stack suite on a Linux host (`work-server`). Core offline tests avoid external network access and bypass env proxies for loopback. |
| `uv sync --frozen --offline` fails with missing cache entries | The offline sync only works when the uv cache already contains the locked wheels (`pydantic`, `jsonschema`, `pytest`, etc.). Warm the cache once with network via `uv sync --frozen --python 3.12`, or provide a populated cache, then re-run offline. Do not edit `uv.lock`/`pyproject.toml` to work around it. |
| `recheck doctor` reports `"overall_status": "mismatch"` | A sibling repo (`verifiers`, `SURE`, `dagmem`) exists but its HEAD or cleanliness differs from the pinned expectation. Point `--verifiers-dir`/`--sure-dir`/`--dagmem-dir` at clean pinned checkouts, or run in a directory where they are absent (`ok_isolated`). |
| `recheck doctor` reports `ok_isolated` and you expected `ok` | With no sibling repos present, `doctor` reports `ok_isolated` and exits `0`. `ok` requires all three siblings at their pinned commits. |
| `harness.capabilities` returns `BLOCKED RECHECK_E_HARNESS_UNAVAILABLE` or `..._UNAUTHENTICATED` | The real `claude`/`codex`/`pi` CLI is missing or not logged in. Core offline flows and simulated harnesses do not need them. |
| Leak scan reports hits in your docs or outputs | Replace raw paths/usernames/IPs/secrets with `[HOME]`, `[USER]`, `[TMP]`, `[REDACTED]`, `work-server`, `gpu-baremetal-8x3090`; never include formal keys or `.env` content. |
| `recheck viz` shows an empty seed card for the ablation or RL datasets in standalone mode | Expected in standalone mode: pass `--evidence-dir <workspace>/evidence`, `--ablation-dir <dir>`, or the matching `--p52-dir` / `--p41-dir` / `--p62-dir` override. The card itself prints the exact command. |
| `recheck viz` exits `1` with a leak scan error | A payload string contained a secret, raw path, username, hostname or IPv4 literal that was not redacted. Remove or sanitize the source artifact; generation fails closed and never writes an unsafe report. |
| `pytest` shows skipped tests | The documented core command `pytest -m "not verifiers and not dagmem and not sure" -ra` must report `0 failed, 0 skipped`; skipped optional markers indicate an environment misconfiguration or stale marker usage — fail closed tests should fail if selected without artifacts. |
