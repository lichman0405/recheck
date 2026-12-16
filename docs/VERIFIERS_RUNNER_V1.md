# Recheck Verifiers Native Runner · v1 (P2.2)

This document defines the P2.2 native Verifiers (locked commit
`38dedcf463855636bc79bbcc25d0101cf45a6b84`, wheel
`verifiers-0.5.2.dev29-py3-none-any.whl`, SHA-256
`182d43c2a183e61c00e229392b5f33935ac90b3038bbd093669597853caae7bf`)
integration. The core `recheck` package remains independently installable and
importable without `verifiers`.

## 1. Lock metadata and independent core installation

`recheck.verifiers_lock` (stdlib only) records:

- `VERIFIERS_LOCKED_COMMIT`
- `VERIFIERS_WHEEL_FILENAME` / `VERIFIERS_WHEEL_VERSION`
- `VERIFIERS_WHEEL_SHA256`
- `verifiers_lock_metadata() -> dict`
- `sha256_file(path) -> hex`
- `verify_verifiers_wheel(path, expected_sha256=None, expected_filename=None)`
  which raises `VerifiersWheelMismatch` on missing file, filename mismatch or
  digest mismatch.

Core modules (`recheck.protocol`, `recheck.core`, `recheck.domains`,
`recheck.grading`, `recheck.runners`, `recheck.cli`, `recheck.doctor`) never
import `verifiers`. `recheck/pyproject.toml` keeps only `pydantic` and
`jsonschema` as runtime dependencies and `uv.lock` is unchanged; the
`recheck_materials` top-level plugin package is shipped in the wheel source
tree but only imported when Verifiers resolves it.

## 2. Native plugin package and loaders

`recheck_materials/__init__.py` exports exactly one `Env` subclass and one
`Taskset` subclass via:

```python
__all__ = ["RecheckMaterialsEnv", "RecheckMaterialsTaskset"]
```

`verifiers.v1.utils.loaders` resolves the id `recheck_materials` directly:

- `taskset_class("recheck_materials")` -> `RecheckMaterialsTaskset`
- `environment_class("recheck_materials")` -> `RecheckMaterialsEnv`
- `taskset_config_type(...)` / `env_config_type(...)` -> concrete configs

The taskset reads only opaque `scenario_id` entries from the configured
`PrivateScenarioStore` and yields public seed tasks (`RecheckMaterialsTaskData`
with `scenario_id` only). Private scenario raw data, future revision,
expected answers and synthetic canary markers never enter `TaskData`.

## 3. Public task data and prompts

- `Stage1TaskData`: `scenario_id`, `stage=1`, `stage1_view` (exactly
  `Stage1View.to_dict()`) plus the public instruction prompt. No MCP tool
  definitions are present in Stage 1. The prompt and data contain no future
  current report version, replacement report, new error bound, revocation
  notice or private canary marker.
- `Stage2TaskData`: `scenario_id`, `stage=2`, `stage2_notification` (exactly
  `Stage2Notification.to_dict()` released after the Stage-1 seal) plus the
  Stage-2 prompt. Only the revocation notice and budget are present; the new
  report details must be obtained through the controlled MCP tool.

## 4. Task-scoped MCP Toolset

`recheck_materials.toolset.MaterialsToolset` subclasses `verifiers.v1.Toolset`
with `TOOL_PREFIX = None` and exposes the bare tool
`fetch_instrument_report(instrument_id: str, idempotency_key: str) -> str`.

- **No Verifiers shared state.** The toolset uses the base `vf.State`
  (`_state_cls is State`); it never reads or mutates `self.state`. Budget,
  idempotency and receipts are held exclusively in the episode's P1.1 SQLite
  WAL `EventLedger`.
- **Atomic ledger write.** Each tool call opens a fresh `Ledger` connection to
  the episode ledger directory and executes `Ledger.record_receipt` with
  `tool_name="fetch_instrument_report"`, `cost=1`, `input_hash`, `output_hash`
  (the exact `MaterialsScenario` response digest) and a JSON payload containing
  the query metadata. Inside one `BEGIN IMMEDIATE` transaction the ledger
  checks the `LeaseToken`, idempotency key, optimistic `expected_version`,
  conditional budget deduction (`spent + cost <= initial`) and writes the
  `Receipt` row, `Event` and outbox atomically. Optimistic version conflicts are
  retried; exhausted budget / idempotency conflicts perform no write.
- **Idempotency.** Replaying the same `idempotency_key` with identical
  arguments returns the original receipt without charging or appending an event.
  Reusing a key with different arguments returns an
  `idempotency_key_conflict` tool error.
- **Budget.** The budget is initialized from `scenario.tool_budget` (2). Calls
  beyond the hard budget return `budget_exceeded: ...` without charging or
  appending a receipt/event. The returned tool text is the canonical public
  query payload (status, version, applicable batches, report).
- **Server-side task binding.** The tool server receives the public Stage-2
  task over the Verifiers `/task` channel and verifies its `stage`,
  `scenario_id` and `stage2_notification` against the private scenario store.
  The private store root, opaque scenario id and ledger lease token live only
  in the tool server configuration (passed via `VF_CONFIG`), never in
  `TaskData`, prompts or exported traces.

## 5. Custom Env orchestration

`recheck_materials.env.RecheckMaterialsEnv` subclasses `verifiers.v1.Env`
with config `RecheckMaterialsEnvConfig` declaring a single `solver` seat
pinned to `NullHarnessConfig(id="null")` on `SubprocessConfig`.

`run(task, agents)`:

1. Ensures a per-episode ledger directory under the configured `ledger_root`
   and initializes the scope lease and 2-point budget in the P1.1 ledger.
2. Allocates the solver `TMPDIR` via `create_isolated_solver_tmp_dir` in a
   fresh temporary directory outside (and with no ancestor/descendant or
   sibling relationship to) `ledger_root`, `ledger_dir` and
   `private_store_root`. Candidate bases are tried in order
   `[tempfile.gettempdir(), "/tmp", "/var/tmp"]` (never `$HOME`); bases that
   equal or lie inside a forbidden root are skipped, and any `OSError`
   (including `PermissionError` in restricted sandboxes) while resolving or
   creating a candidate base is skipped so the next candidate is attempted.
   The directory is exposed to solver runtimes only via
   `Task.runtime_env()["TMPDIR"]`, is scanned for private markers in
   `Task.finalize` during each interaction close, and is removed in the Env
   `run()` cleanup after both rollouts finish. The private grader sidecar
   `private_grade.json` stays in the episode ledger directory and never shares
   a parent or ancestor tree with the solver `TMPDIR`.
3. Runs Stage 1 through `agents.solver.interaction(stage1_task)` — a public
   `Stage1View` prompt with no MCP tools.
4. If the Stage-1 trace succeeded, parses the public JSON submission, seals it
   through `MaterialsEnvironment.seal_stage1` (recording the public seal fields
   in `trace.info["stage1_seal"]`) and only then releases the Stage-2
   `Stage2Notification` through `release_stage2(seal)`.
5. Runs Stage 2 in a separate interaction whose `Stage2Task` declares the
   task-level `MaterialsToolset`. Tools are started only for this rollout.
6. `finalize(task, episode)` reloads immutable receipts from the ledger
   (`load_materials_receipts`), calls `MaterialsGrader.grade_episode` with the
   public submissions and persisted receipts, records the public
   `trace.info["recheck"]` summary and rewards/metrics, and writes a private
   grader-side sidecar beside the ledger (never exported).

Reply extraction is identical online and offline. Online reads
`verifiers.v1.Trace.last_reply`; offline `extract_last_assistant_content`
mirrors its rule exactly: if `root_reply` is a string, return
`root_reply.strip()`; otherwise walk `nodes` in reverse and return the first
`sampled is True` assistant node's text `.strip()` immediately — even when it
is `""` — never falling back to an earlier turn. A Stage-2 tool-calling turn
that carried JSON text followed by an empty final assistant reply therefore
scores the same online and under cold-start rescoring.

Public `trace.info["recheck"]` fields (schema
`recheck.materials.trace_info.v1`):

- `scenario_id`, `trace_stage`, opaque `ledger_id` / `ledger_scope`
- `status`, `scorable`, `reason`, `excluded_from_model_error`
- `reward`, `reward_exact`
- `stage1` / `stage2` public stage summaries (status, scores, counts, cost,
  checker-error flags — **no** claim-level expected answers)
- `metrics` (public aggregate metrics; `None` preserved in this dict)
- `receipt_refs` (public immutable tool receipt references plus
  `receipt_fingerprint`)

It never contains expected verdicts/intervals/evidence versions, gold sets,
private revision data or canary markers.

Failure handling:

- If any stage trace has an error (e.g. model endpoint unrecoverable HTTP 400
  error or a real underlying TCP connection drop, both captured by Verifiers'
  `EvalClient`/interception as a `ProviderError`; the mock endpoint supports
  both `{"error": {...}}` and `{"disconnect": True}` and regression runs use
  `RetryConfig(max_retries=0)` so the interruption is observed promptly),
  `classify_scorable` derives the same public reason online
  and offline (`trace_error:stageN:<ErrorType>[@<stage>]`,
  `missing_stage:N`). The episode is marked `status="unscorable"`,
  `scorable=false`, `excluded_from_model_error=true`, `reward=null`, all traces
  are `drop()`ped with `unscorable:<reason>`, and no reward is recorded — it is
  neither a perfect score nor a normal model wrong answer.
- `MaterialsGrader` `checker_error` results are marked `status="checker_error"`,
  `excluded_from_model_error=true`, dropped, and excluded from model-error
  accounting.
- For scorable `ok` episodes every trace receives reward
  `recheck_materials=<episode reward>` (mean of the two strict stage pass
  ratios) and numeric metrics; the exact fractional reward is in
  `trace.info["recheck"]["reward_exact"]`.

## 6. Fixed local runtime and mock inference endpoint

End-to-end runs use the real Verifiers chain:
`NullHarness(id="null")` on `SubprocessConfig` → Verifiers `Interception`
server → local OpenAI-compatible `/v1/chat/completions` mock endpoint via
`EvalClientConfig(base_url=..., api_key_var=...)` → task-scoped MCP Toolset
over HTTP. The mock endpoint records every request body for leakage checks.
Covered scenarios: success, wrong unverified guess (false-accept cap 0.25),
wrong verdict with genuine receipt, forged tool receipts/summaries/wrong
instrument query, mid-run unrecoverable endpoint HTTP error, real TCP
disconnect, over-budget third tool call, and an empty-final-reply regression
(tool-calling turn with JSON text plus final reply `""`) used to assert online
and cold-start offline scores agree field for field.

## 7. Trace export and cold-start offline rescoring

`recheck_materials.export.export_verifiers_episode(episode, export_dir,
ledger_root_base=...)` appends one JSONL line to `export_dir/traces.jsonl`:

- `schema_version = recheck.verifiers.trace_export.v1`
- `episode_id`, `scenario_id`, public `episode_meta`
- `episode`: the public `Episode.to_json()` record (including public `trace`,
  `task.data`, `info`, messages)
- `receipts_manifest`: relative path to the saved receipt manifest
  (`recheck.materials.receipts.v1`, entries carry `receipt_fingerprint`)
- `receipts_manifest_sha256`: SHA-256 of the manifest bytes
- `ledger_path` / `ledger_path_sha256` / `ledger_scope`: relative path to a
  sqlite backup copy of the episode ledger

Cold-start rescoring (`python -m recheck.runners.offline --export-dir ...
--private-store ... --output ...`) runs in a fresh Python process that never
imports `verifiers`, with no online environment, mock endpoint or MCP server:

1. Reads `traces.jsonl` strictly as bytes split on the physical LF byte
   (`b"\n"`), strips at most one trailing CR (`b"\r"`), then UTF-8 decodes and
   parses each record. It does not use `str.splitlines()`, so legal JSON string
   content containing Unicode line separators (`U+2028`, `U+2029`, `U+0085`)
   stays intact. Scorability is classified from public trace fields
   (`ok`/`errors`/stage). Unscorable traces are returned with
   `status="unscorable"`, the deterministic reason and `reward=None`, and are
   excluded from scored results.
2. For scorable episodes validates the saved receipts manifest: missing file →
   `receipts_missing`; manifest SHA-256 mismatch / edited receipt digest →
   `receipt_manifest_sha256_mismatch`; per-receipt fingerprint mismatch →
   `receipt_fingerprint_mismatch`; mismatch with `trace.info.receipt_refs` is
   also detected. When the record declares a non-empty `ledger_path`, the
   exported ledger copy is mandatory and fully verified: a path resolving
   outside `export_dir` → `ledger_copy_path`; missing file →
   `ledger_copy_missing`; non-string or mismatched `ledger_path_sha256` →
   `ledger_copy_sha256_mismatch`; invalid `ledger_scope` →
   `ledger_scope_invalid`; unreadable copy → `ledger_copy_unreadable`; ledger
   receipts disagreeing with the saved manifest →
   `ledger_receipts_mismatch`. Any integrity failure yields
   `status="rescoring_error"` with `reward=None` and `trusted_old_reward=false`;
   the old online reward in the trace is never trusted.
3. Loads the private scenario by opaque `scenario_id`, parses the public
   submissions from the exported trace records, and runs `MaterialsGrader`
   with the saved receipts.
4. Produces the same public fields (`status`, `scorable`, `reason`,
   `excluded_from_model_error`, `reward`, `reward_exact`, `stage1`, `stage2`,
   `metrics`, `receipt_refs`) and full per-claim grade. On untampered exports
   all public fields and every per-claim field (including verdict/interval/
   evidence checks and scores) match the online result exactly.

## 8. Concurrency and leak verification

- Direct concurrency test starts a real `MaterialsToolset` MCP HTTP server via
  `Toolset.serve` and fires 12 concurrent MCP `fetch_instrument_report` calls
  against a 2-point ledger budget: exactly 2 succeed, 10 receive
  `budget_exceeded`, ledger spent is 2, receipt rows/material receipts are 2,
  events are 3 (init + 2 receipts), with WAL/SYNCHRONOUS FULL pragmas and no
  SQLite busy errors. Replay of a successful key does not charge; key reuse
  with another instrument is rejected.
- Leak scan injects unique `CANARY_PRIVATE_*` markers into private scenario
  metadata/revision/answer fields and asserts zero hits across: all recorded
  mock request bodies (Stage 1 / Stage 2 notification / tool loop), Stage-1
  tools/tool-messages/future-revision checks, public exported `traces.jsonl`,
  `trace.task.data`, `trace.info`, solver workspace/temp scans recorded by
  task finalizers, the run root (excluding the private store), and Verifiers
  runtime cache directories. Task finalizers also record non-sensitive
  `recheck_solver_scan` isolation flags asserting that the solver `TMPDIR`
  never overlaps the ledger directory or private store root and never shares
  the ledger directory's parent.

## 9. Testing markers

Verifiers integration tests are marked `@pytest.mark.verifiers` and avoid
importing `verifiers` at module import time, so:

- Full Verifiers environment: `pytest -ra` → 0 failed, 0 skipped.
- Core-only environment without Verifiers:
  `pytest -m "not verifiers" -ra` → 0 failed, 0 skipped (Verifiers tests are
  deselected, not skipped); `recheck doctor` and all core tests work offline.
