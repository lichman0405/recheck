# Recheck CLI & Environment Variable Reference

> **Language**: English (this file) | [简体中文](CLI_REFERENCE.zh-CN.md) | [README](../README.md) | [User Guide](USER_GUIDE.md) | [Architecture](ARCHITECTURE.md)

Every command, flag, module entry point, environment variable and exit code
below is verified against the `argparse` definitions and source code in this
repository. Commands assume you are at the `recheck` repository root and that
`uv run --offline ...` uses the frozen local environment.

## 1. `recheck` CLI (`recheck.cli`)

### 1.1 Global

```bash
recheck --version
```

Prints `recheck <version>` (`0.1.0` in this release candidate) and exits `0`.

### 1.2 `recheck doctor`

Offline-only diagnostics: checks pinned sibling repositories, local tools,
containers, harness CLIs, accelerators and provider environment configuration.
It never calls a network or cloud provider (`network_calls_made` is always `0`).

```bash
recheck doctor [--json | --format human|json] [--workspace-root PATH]
               [--verifiers-dir PATH] [--sure-dir PATH] [--dagmem-dir PATH]
```

| Flag | Meaning |
|---|---|
| `--json` | Emit machine-readable JSON (alias for `--format json`). |
| `--format {human,json}` | Output format; default human-readable text. |
| `--workspace-root PATH` | Parent directory containing optional sibling repos `verifiers`, `SURE`, `dagmem`. |
| `--verifiers-dir PATH` | Explicit path to the `verifiers` repository (overrides workspace lookup). |
| `--sure-dir PATH` | Explicit path to the `SURE` repository. |
| `--dagmem-dir PATH` | Explicit path to the `dagmem` repository. |

Exit codes: `0` when `overall_status` is `ok` or `ok_isolated`; `1` on any
pinned-repository `mismatch`. JSON output includes `overall_status`,
`network_calls_made`, `repositories`, `tools`, `harnesses`, `containers`,
`model_capabilities` and `exit_code`.

### 1.3 `recheck schema export`

Writes the frozen Draft 2020-12 JSON Schemas deterministically and prints a
`{filename: sha256}` digest map.

```bash
recheck schema export [--out-dir DIR]
```

Without `--out-dir`, schemas are written to the package schemas directory
(`src/recheck/protocol/schemas/`). Exit code `0`.

### 1.4 `recheck validate`

Validates a JSON file against a frozen v1.0.0 core protocol model and prints
the canonical JSON on success.

```bash
recheck validate MODEL FILE
```

`MODEL` must be one of: `ClaimRevision`, `Decision`, `Event`, `Evidence`,
`Handoff`, `Receipt`, `RunManifest`.

Exit codes: `0` valid (prints canonical JSON); `1` file read/JSON/validation
error (prints `{"ok": false, ...}`); `2` invalid CLI arguments.

### 1.5 `recheck demo`

Runs the P7.1 clean-directory offline reproduction demo (4 core flows) and
writes `sanitized_example.json` and `repro_summary.json` into `--out-dir`.

```bash
recheck demo --out-dir DIR
```

Exit code `0` when `ok` is true, otherwise `1`.

### 1.6 `recheck viz`

Generates a single-file, fully offline interactive narrative HTML report
(`python -m recheck.delivery.viz` is equivalent). The page is a single-column
narrative report with sections for two concrete tasks, cross-harness handoff,
the open-model four-arm ablation, the single-step RL diagnostic, and a
collapsed technical appendix with an ARIA tablist. With no evidence directory,
the task and handoff replay always work by running the offline demo in a
temporary directory; the ablation, deepseek-flash, memory-ablation and RL
datasets render honest empty-state notes with the exact command to use.

```bash
recheck viz --out PATH [--evidence-dir DIR] [--demo-json PATH]
            [--p41-dir DIR] [--p52-dir DIR] [--p62-dir DIR]
            [--ablation-dir DIR] [--lang {en,zh}] [--title TEXT]
```

| Flag | Meaning |
|---|---|
| `--out PATH` | Required output path for the standalone HTML report. |
| `--evidence-dir DIR` | Root evidence directory; auto-discovers `P7.1/02/sanitized_example.json` (or `P7.1/01`), `P5.2/02`, `P4.1/02`, `P6.2/01` and `ablation_qwen7b_4arm` (`summary.json` + `episodes.jsonl`). |
| `--demo-json PATH` | Explicit `sanitized_example.json` for the task replay (overrides auto-discovery; if absent, `run_repro_demo` runs in a temporary directory). |
| `--p41-dir DIR` | Override the P4.1 directory containing `results.json`. |
| `--p52-dir DIR` | Override the P5.2 directory (`results.json`, `arm_metrics.csv`, `paired_comparisons.csv`, `episodes.jsonl`, `auxiliary_episodes.jsonl`; works with any custom `experiments.runner` / `p52_analysis` output directory). |
| `--p62-dir DIR` | Override the P6.2 directory (`results.json`, `blind_comparison.json`, `train_step_report.json`, `eval_base_episodes.jsonl`, `eval_step1_episodes.jsonl`; works with any custom `training.rl_loop` output directory). |
| `--ablation-dir DIR` | Explicit open-model four-arm ablation directory containing `summary.json` and `episodes.jsonl`. When omitted and `--evidence-dir` is given, `<evidence_dir>/ablation_qwen7b_4arm` is discovered automatically. |
| `--lang {en,zh}` | Initial display language (default `en`); the HTML page also has a live language switcher. |
| `--title TEXT` | Custom HTML `<title>` and header title. |

The embedded JSON payload is sanitized with `sanitize_obj` and script-escaped
(`</`, `<`, `U+2028`, `U+2029`) so script-tag breakout is impossible; all DOM
nodes are built with `createElement`/`textContent` (no `innerHTML`), and the
HTML has zero external scripts, stylesheets, fonts or URLs. The four-arm
ablation is embedded in a compact per-scenario form (48 tasks × 4 arms = 192
trajectories without raw model replies). The generated file is leak-scanned
with `run_leak_scan` and generation fails closed (exit `1`) if `leak_count != 0`.
Output is deterministic (byte-identical for identical inputs). Prints a compact
sanitized JSON summary (`ok`, `views_available`, `sha256`, `size_bytes`,
`leak_count`, `default_lang`; never the raw output path). The RL diagnostic
always recomputes the true P6.2 `strict_pass_rate` from `outcome.perfect` via
`_recompute_p62_episode_pass_stats` (`0/350 -> 0/350`) and never uses the
historical aliased field.

Exit codes: `0` HTML written and leak scan passed; `1` leak scan failed or
generation error (sanitized JSON error printed); `2` invalid CLI arguments.

### 1.7 `recheck control`

Takeover control plane backed by the SQLite WAL `Ledger` + `ObjectStore`.
Every subcommand requires the common scope flags
`--root DIR --experiment ID --branch ID --episode ID` and accepts
`--no-realtime-inject` (configure simulated harnesses without realtime inject).

```bash
recheck control init     --root DIR --experiment ID --branch ID --episode ID \
  --actor ACTOR --harness {claude,codex,pi} --goal TEXT --budget N \
  [--files-json JSON] [--identity-json JSON] [--no-realtime-inject]

recheck control pause    ... --actor ACTOR --idempotency-key KEY [--reason TEXT]
recheck control inspect  ... [--actor ACTOR] [--idempotency-key KEY]
recheck control inject   ... --actor ACTOR --idempotency-key KEY \
  --message-id ID --message TEXT [--target-actor ACTOR]
recheck control review   ... --actor ACTOR --idempotency-key KEY \
  [--reviewer NAME] [--cursor N]
recheck control takeover ... --actor ACTOR --target-actor ACTOR \
  --target-harness {claude,codex,pi} --idempotency-key KEY [--reason TEXT]
recheck control resume   ... --actor ACTOR --harness {claude,codex,pi} \
  --idempotency-key KEY [--identity-json JSON] [--task-data-hash H]
  [--task-config-hash H] [--grading-policy-version V]
  [--tool-versions-json JSON] [--run-identity TEXT]
recheck control fork     ... --actor ACTOR --new-branch BRANCH --cursor N \
  --idempotency-key KEY [--new-actor ACTOR] [--harness {claude,codex,pi}]
```

| Subcommand | Key flags |
|---|---|
| `init` | `--actor`, `--harness` (`claude`/`codex`/`pi`), `--goal`, `--budget`, `--files-json` (JSON object mapping relative paths to file contents), `--identity-json` (JSON object of `RunIdentity` preconditions). |
| `pause` | `--actor`, `--idempotency-key`, `--reason`. Increments epoch, revokes lease, cancels uncommitted workspace drafts. |
| `inspect` | `--actor` (default `control:inspect`), `--idempotency-key`. Read-only authoritative state view. |
| `inject` | `--actor`, `--idempotency-key`, `--message-id`, `--message`, `--target-actor`. Fails closed while paused; realtime inject after resume is deduplicated by `message_id`. |
| `review` | `--actor`, `--idempotency-key`, `--reviewer`, `--cursor`. Read-only review session; rejects writes and never steals the lease. |
| `takeover` | `--actor`, `--target-actor`, `--target-harness`, `--idempotency-key`, `--reason`. Epoch +1, schema-valid `Handoff`, verified snapshot/diff, preserved budget. |
| `resume` | `--actor`, `--harness`, `--idempotency-key`, `--identity-json`, `--task-data-hash`, `--task-config-hash`, `--grading-policy-version`, `--tool-versions-json`, `--run-identity`. Strict identity preflight. |
| `fork` | `--actor`, `--new-branch`, `--cursor`, `--idempotency-key`, `--new-actor`, `--harness`. Isolated branch inheriting budget, retry count and task state. |

Exit codes: `0` command applied / inspect succeeded; `1` control receipt
returned `status != "applied"`; `2` `ProtocolError`, OS, value or JSON parse
error (JSON error object printed).

## 2. Python Module Entry Points

### 2.1 `python -m recheck.delivery.repro_demo`

```bash
python -m recheck.delivery.repro_demo --out-dir DIR
```

Same four core flows as `recheck demo`. Prints the public JSON result and exits
`0` on `ok`, otherwise `1`.

### 2.2 `python -m recheck.delivery.viz`

```bash
python -m recheck.delivery.viz --out PATH [--evidence-dir DIR] [--demo-json PATH] \
  [--p41-dir DIR] [--p52-dir DIR] [--p62-dir DIR] [--ablation-dir DIR] \
  [--lang {en,zh}] [--title TEXT]
```

Equivalent to `recheck viz`: same flags, guarantees, compact JSON summary and
exit codes. Importable helper: `from recheck.delivery import generate_viz`.

### 2.3 `python -m recheck.delivery.package`

Builds the P7.1 delivery artifact set or runs a standalone leak scan.

```bash
python -m recheck.delivery.package package \
  --evidence-dir DIR --out-dir DIR \
  [--repo-dir DIR] [--oversight-events PATH] [--candidate-sha SHA] \
  [--non-strict] [--extra-scan PATH ...]

python -m recheck.delivery.package leak-scan \
  --scan-dir DIR --out PATH [--exclude NAME ...]
```

| Subcommand | Flags |
|---|---|
| `package` | `--evidence-dir` (required), `--out-dir` (required), `--repo-dir`, `--oversight-events`, `--candidate-sha`, `--non-strict` (do not raise on missing metrics/integrity/oversight), `--extra-scan` (repeatable extra file to include in leak scan). Writes `run_manifest.json`, `results_table.{json,csv,md}`, `limitations_and_known_issues.md` and `leak_scan.json`. |
| `leak-scan` | `--scan-dir` (required), `--out` (required), `--exclude NAME` (repeatable; `SHA256SUMS` is always excluded). Prints a short JSON summary. |

If `--out-dir` is passed without a subcommand, `package` is assumed. Exit code
`0` when packaging succeeds / leak scan passes (`leak_count == 0`), otherwise `1`.

### 2.4 `python -m recheck.eval.frozen_suite`

Runs the P5.1 frozen dual-domain evaluation suite and writes
`frozen_manifest.json`, `split_summary.json`, `anticheat_results.json`,
`cap_comparison.json` and `zero_denom_and_exceptions.json` into `--out-dir`.

```bash
python -m recheck.eval.frozen_suite --mode {public_test,formal_blind} --out-dir DIR
python -m recheck.eval.frozen_suite --formal-blind --out-dir DIR
```

| Flag | Meaning |
|---|---|
| `--mode {public_test,formal_blind}` | Split key mode. `public_test` is developer verification; `formal_blind` is reviewer-only and reads the key solely from `RECHECK_GRADER_SPLIT_KEY_FILE`. |
| `--formal-blind` | Alias for `--mode formal_blind`; conflicts with `--mode public_test`. |
| `--out-dir DIR` | Required output directory. |

No key bytes are accepted on the CLI. Exit codes: `0` success; `2` a
`ProtocolError` (for example `RECHECK_E_MISSING_FORMAL_SPLIT_KEY` when the
formal key env var/file is absent; never falls back to the test key).

### 2.5 `python -m recheck.harness.capabilities`

Preflights the real `claude`, `codex` and `pi` CLIs and reports capabilities,
redacted endpoints, auth status and fail-closed error codes.

```bash
python -m recheck.harness.capabilities [--json]
```

Exit codes: `0` all harnesses OK (`all_ok` true); `1` at least one harness
blocked (prints `BLOCKED <error_code>` or JSON `errors`/`harnesses`).

### 2.6 `python -m recheck.experiments.runner`

Runs the P5.2 real-model two-stage experiment sweep with hard budget guard and
paired analysis.

```bash
python -m recheck.experiments.runner --out-dir DIR --work-dir DIR \
  [--arms A,B,...] [--seeds 101,202,303] [--scenario-ids ID,...] \
  [--max-workers N] [--hard-stop-usd USD] [--estimate-per-call-usd USD] \
  [--timeout SEC] [--bootstrap-replicates N] [--bootstrap-seed N] \
  [--no-auxiliary] [--no-preflight] [--no-analysis] [--dry-run]
```

| Flag | Default / meaning |
|---|---|
| `--out-dir`, `--work-dir` | Required output and working directories. |
| `--arms` | Comma-separated arms; default all 5: `claude__no_memory`, `claude__flat_log`, `claude__dagmem`, `codex__dagmem`, `pi__dagmem`. |
| `--seeds` | Comma-separated seeds; default `101,202,303`. |
| `--scenario-ids` | Comma-separated subset of the 12-scenario dev cohort. |
| `--max-workers` | Default `6`. |
| `--hard-stop-usd` | Hard budget stop in USD; default `45.0`. No further calls are made once reached. |
| `--estimate-per-call-usd` | Estimated cost per call for pre-run budget estimate; default `0.06`. |
| `--timeout` | Per-call CLI timeout seconds; default `180.0`. |
| `--bootstrap-replicates` | Paired cluster-bootstrap replicates for analysis. |
| `--bootstrap-seed` | Bootstrap seed. |
| `--no-auxiliary` | Skip the 3 auxiliary intervention episodes. |
| `--no-preflight` | Skip real harness preflight. |
| `--no-analysis` | Skip post-sweep analysis table generation. |
| `--dry-run` | Select cohort/environment and print budget estimate without model calls. |

Live runs require authenticated `claude`/`codex`/`pi` CLIs and a model
endpoint; dagmem arms require `RECHECK_DAGMEM_BIN` matching the pinned SHA-256
and version `0.1.0`.

### 2.7 `python -m recheck.experiments.p52_analysis`

Recomputes P5.2 arm metrics, paired cluster-bootstrap confidence intervals and
all 10 deterministic tables offline from immutable episode files.

```bash
python -m recheck.experiments.p52_analysis --recompute \
  --episodes PATH --auxiliary PATH --out-dir DIR \
  [--bootstrap-replicates N] [--bootstrap-seed N]
```

`--episodes` and `--auxiliary` are required paths to `episodes.jsonl` and
`auxiliary_episodes.jsonl`; `--out-dir` is required. `--recompute` is the
documented flag for deterministic recomputation from immutable episodes.
Exit code `0`.

### 2.8 `python -m recheck.runners.offline`

Cold-start offline rescoring of a Verifiers Trace export (no `verifiers`
runtime, MCP server or network needed or imported).

```bash
python -m recheck.runners.offline \
  --export-dir DIR --private-store DIR [--output PATH]
```

Exit code `0`; prints a JSON summary with `total`, `scorable`, `unscorable`,
`rescoring_errors` and `verifiers_imported`.

### 2.9 `python -m recheck.training.p61_audit`

Runs the P6.1 audit suite: training lock/config validation, admission suite and
lineage revocation propagation. With `--out-dir`, writes the audit artifacts.

```bash
python -m recheck.training.p61_audit --out-dir DIR
```

Prints a JSON summary (`all_gates_passed`, `admission_passed`,
`admitted_groups`, `rejected_groups`, `lineage_passed`). Exit code `0` when
all gates pass, otherwise `1`.

### 2.10 `python -m recheck.training.rl_loop`

P6.2 real single-step RL training loop and deterministic greedy blind
re-evaluation. GPU imports are lazy; `--backend mock` runs the full CLI path
offline without PyTorch.

```bash
python -m recheck.training.rl_loop train-step \
  --out-dir DIR [--backend {torch,mock}] [--model-id ID] [--model-path PATH] \
  [--device DEV] [--local-files-only] [--gpu-count N] \
  [--max-candidate-groups N] [--temperature F] [--max-seq-len N] \
  [--max-new-tokens N] [--max-turns-per-stage N] [--clip-eps F] \
  [--alignment-tolerance F] [--seed N] [--mock-checkpoint PATH]

python -m recheck.training.rl_loop eval-blind \
  --out-dir DIR [--checkpoint {base,step_1}] [--checkpoint-path PATH] \
  [--train-out-dir DIR] [--scenario-ids-file PATH] \
  [--backend {torch,mock}] [--model-id ID] [--model-path PATH] \
  [--device DEV] [--local-files-only] [--gpu-count N] \
  [--max-seq-len N] [--max-new-tokens N] [--max-turns-per-stage N] \
  [--seed N]
```

| Flag / behavior | Meaning |
|---|---|
| `train-step --out-dir` | Required; writes `train_step_report.json`, checkpoints and lineage artifacts. |
| `--backend {torch,mock}` | Default `torch`; `mock` is single-process only and safe offline. |
| `--gpu-count` | Requested/allocated GPU count recorded in the report. |
| `--max-candidate-groups` | Candidate train groups scanned by the whole-group admission gate. |
| `--mock-checkpoint` | Save/load location for mock checkpoint artifacts. |
| `eval-blind --out-dir` | Required; writes `episodes.jsonl`, `episodes/<scenario_id>.json`, `eval_blind_report.json`. |
| `eval-blind --checkpoint` | `base` (default) or `step_1`; `step_1` requires `--train-out-dir` or `--checkpoint-path`. |
| `--scenario-ids-file` | JSON list of non-empty unique scenario ids for a held-out slice; avoids needing a formal key. |
| `--train-out-dir` | Training output dir containing `checkpoints/ckpt_p62_step1`. |

For real multi-GPU runs prepend
`torchrun --nproc_per_node=4 --standalone` and pass `--local-files-only`.
The report separates `strict_pass_rate` (true `outcome.perfect` rate, `NA` with
`value: null` when the denominator is zero) from `mean_reward`. Exit code `0`
on success; `SystemExit`/non-zero on incompatible arguments or runtime error.

## 3. Environment Variables

| Variable | Read by | Purpose and failure behavior |
|---|---|---|
| `RECHECK_GRADER_SPLIT_KEY_FILE` | `recheck.protocol.split` / `recheck.eval.frozen_suite` | Path to the reviewer-owned formal blind split key file. Required for `--mode formal_blind` / `--formal-blind`; missing/empty/non-file raises `RECHECK_E_MISSING_FORMAL_SPLIT_KEY` with zero fallback to the public test key. |
| `RECHECK_DAGMEM_BIN` | `recheck.memory.dagmem_client`, `recheck.experiments.runner` | Path to the locked real `dagmem 0.1.0` binary (SHA-256 `d1ae0e52b053716001b78e63da6acf3995129ac94bc5242da7eba144f40137ed`). Missing fails closed (`RECHECK_E_DAGMEM_UNAVAILABLE` or runner error); `@pytest.mark.dagmem` tests fail, never skip. |
| `RECHECK_SURE_BIN` | `recheck.domains.software.sure_cli` | Path to the locked real `SURE 0.1.2` binary (SHA-256 `3c9306d1962f4a8f06c5caf8567ed1d3fd5c505b4edf1a1f0492c77e5b67c6f5`). Missing fails closed (`RECHECK_E_SURE_UNAVAILABLE`); `@pytest.mark.sure` tests fail, never skip. |
| `RECHECK_VERIFIERS_WHEEL` | Evidence runner scripts under `tests/p*_evidence_runner.py` | Path to the locked offline Verifiers wheel `verifiers-0.5.2.dev29-py3-none-any.whl` (SHA-256 `182d43c2a183e61c00e229392b5f33935ac90b3038bbd093669597853caae7bf`). Used by full-stack evidence installation scripts; missing causes the script to report an error rather than download. |
| `RECHECK_WORKSPACE_ROOT` | `recheck.doctor` | Default parent directory for optional sibling repos when `--workspace-root` is not given. |
| `RECHECK_VERIFIERS_DIR` | `recheck.doctor` | Override path to the `verifiers` repository. |
| `RECHECK_SURE_DIR` | `recheck.doctor` | Override path to the `SURE` repository. |
| `RECHECK_DAGMEM_DIR` | `recheck.doctor` | Override path to the `dagmem` repository. |
| `RECHECK_DAGMEM_REPO` | `recheck.memory.dagmem_client` | Optional repository-path override used for locating metadata. |
| `RECHECK_SURE_REPO` | `recheck.domains.software.sure_cli` | Optional repository-path override used for locating metadata. |
| `RECHECK_GATEWAY_URL` | `recheck.harness.gateway_client`, `recheck.experiments.gateway_client` | Internal loopback gateway URL injected into harness/solver subprocess environments during controlled experiments. Not a user setting. |
| `RECHECK_GATEWAY_TOKEN` | Gateway client | Internal signed/opaque gateway token injected into subprocess environments. Never log or persist. |
| `RECHECK_GATEWAY_IDENTITY_FILE` | `recheck.harness.gateway_client` | Optional identity file path override for the standalone gateway client. |
| `WORLD_SIZE`, `RANK`, `LOCAL_RANK` | `recheck.training.rl_loop` | Standard `torchrun` distributed variables; default `1`/`0`/rank. |
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `PRIME_API_KEY` | `recheck.doctor` (presence check only) | Reported as booleans under `model_capabilities.provider_env_configured`; `doctor` never calls any provider and never prints key values. |

## 4. Exit Code Summary

| Command | `0` | `1` | `2` |
|---|---|---|---|
| `recheck doctor` | `ok` / `ok_isolated` | pinned repo mismatch | argparse error |
| `recheck validate` | valid model | file/JSON/validation error | argparse error |
| `recheck demo` / `repro_demo` | `ok` | demo failed | argparse error |
| `recheck viz` / `delivery.viz` | HTML written, `leak_count == 0` | leak scan failed / generation error | argparse error |
| `recheck control ...` | applied / inspect OK | receipt status not `applied` | `ProtocolError` / OS / value / JSON error |
| `delivery.package package` | packaged | leak scan failed / ok false | argparse error |
| `delivery.package leak-scan` | `leak_count == 0` | hits found | argparse error |
| `eval.frozen_suite` | suite completed | — | `ProtocolError` (e.g. missing formal key) |
| `harness.capabilities` | all harnesses OK | one or more blocked | argparse error |
| `training.p61_audit` | `all_gates_passed` | gate failure | argparse error |
| `runners.offline` | rescored | — | argparse error |
| `experiments.p52_analysis` | tables generated | — | argparse error |
| `training.rl_loop` | command succeeded | runtime/gate failure | CLI conflict / argparse error |
