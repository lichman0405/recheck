# Recheck Real Harness Live Integration · P3.2 (v1)

This document is the contract for `recheck.harness`: capability preflight,
real Claude Code / Codex / Pi CLI adapters, the loopback control-enforced
forensic tool gateway, external partial-observation enforcement, and the
desensitized replayable example. It builds on the frozen P0.2 protocol models
and the P1.1 ledger / P3.1 control plane without modifying them.

## 1. Modules

| Module | Responsibility |
|---|---|
| `recheck.harness.redaction` | Strict secret/token/URL/IP/port/home-directory/username redaction, endpoint sanitization, leak scanning |
| `recheck.harness.capabilities` | `RealHarnessRegistry`: real CLI version/auth/sanitized-endpoint/MCP/container/realtime/process-snapshot/scope preflight and `capability_matrix()` |
| `recheck.harness.adapter` | `RealHarnessAdapter`, `RunningHarnessProcess`, `HarnessRunResult`: isolated real CLI execution, non-interactive flags, env scrubbing, stdin DEVNULL, control-driven termination, JSON/JSONL parsing, redacted traces |
| `recheck.harness.gateway` | `GatewayIdentity`, `ControlEnforcedGateway`, `GatewayServer`: loopback HTTP controlled tool gateway writing P1.1 operations/receipts/evidence observations |
| `recheck.harness.gateway_client` | Standalone stdlib-only harness invocation entry copied into isolated workspaces |
| `recheck.harness.mcp_adapter` | Stdio MCP JSON-RPC adapter (`initialize`, `tools/list`, `tools/call`) forwarding to the loopback gateway |
| `recheck.harness.external` | `ExternalSession` / `validate_external_scope`: external free sessions are forcibly `observation_scope="partial"` |
| `recheck.harness.flow` | Prompt builders, authorized event append, gateway evidence reconstruction, workspace isolation checks, replayable example + offline regrade |

## 2. Capability preflight

`RealHarnessRegistry` probes each of `claude`, `codex`, `pi`:

- executable presence on `PATH`, `--version` exit/version line;
- authentication configuration presence (never printed: only the variable/file
  category name such as `ANTHROPIC_AUTH_TOKEN`, `OPENAI_API_KEY`,
  `codex_auth_file`, `pi_auth_file`);
- model endpoint recorded only as a redacted identifier
  (`https://[REDACTED_HOST]/...`); real hostname, port, path and userinfo are
  never emitted;
- MCP support via `mcp --help`;
- container support via local `docker info`;
- real-time steering (`supports_realtime_inject`): honestly `false` for the
  implemented one-shot `claude -p` / `codex exec` / `pi -p` adapters, so
  `inject` uses the P3.1 degraded restart path;
- process snapshot (`supports_process_snapshot`) via local `criu` presence;
- `observation_scope="full"` for controller-launched isolated harnesses,
  `"partial"` for external free sessions.

Failure is fail-closed with zero fabricated passes:

- missing executable / failed `--version` / missing endpoint ->
  `RECHECK_E_HARNESS_UNAVAILABLE`;
- missing authentication -> `RECHECK_E_HARNESS_UNAUTHENTICATED`;
- unknown harness -> `RECHECK_E_HARNESS_UNAVAILABLE`.

`RealHarnessRegistry` implements the `ControlController` registry protocol
(`capabilities`, `capability_matrix`, `preflight`), so `initialize_scope` and
`takeover` preflight real harnesses before leasing.

```bash
uv run --offline python -m recheck.harness.capabilities --json
```

## 3. Real CLI execution

`RealHarnessAdapter` runs an isolated temporary/copy workspace with
`stdin=subprocess.DEVNULL`, a timeout and a new process group:

- `claude -p --model deepseek-flash --output-format json -- ...`: removes
  `CLAUDECODE`, `CLAUDE_CODE_*` and `CLAUDE_*` anti-reentry variables from the
  child environment while preserving `ANTHROPIC_*` endpoint/auth variables;
- `codex exec --skip-git-repo-check --json --sandbox workspace-write -c
  approval_policy="never" -c sandbox_workspace_write.network_access=true
  --model deepseek-flash <prompt>` (read-only review uses `--sandbox read-only`);
  loopback gateway access is enabled inside the sandbox without disabling
  filesystem isolation;
- `pi -p --no-session --no-extensions --no-skills --no-prompt-templates
  --no-context-files --model deepseek-flash --mode json <prompt>` (read-only
  review uses `--tools read`).

Parsed results produce redacted traces containing command summary, prompt
summary/hash, output, tool calls, usage, duration and exit status. Lease/API
tokens, endpoint URLs/ports, home paths and usernames are scrubbed.

`RunningHarnessProcess.terminate_by_control()` terminates the process group
(SIGTERM then SIGKILL) and feeds `pause_active_harness(controller, scope,
process, ...)` which persists the `pause` receipt, advances epoch/revokes the
old lease, then kills the real process.

## 4. Control-enforced forensic gateway

`ControlEnforcedGateway` exposes `fetch_instrument_report` only:

- requests carry a server-signed (HMAC-SHA256 with a server-side secret)
  `GatewayIdentity` token binding `(experiment_id, branch_id, episode_id,
  epoch, session_id, actor, lease_token, observation_scope, external)`;
  unsigned, legacy or tampered tokens are rejected before any ledger access,
  and the gateway cross-checks the controller-side declared capability
  `observation_scope` so external/partial sessions can never be upgraded to
  `full`;
- the gateway performs a read-only lease/epoch/session/actor check and then
  uses `ActorSession.dispatch_tool` + `resolve_operation` so the P1.1 ledger
  atomically validates the lease/epoch and settles the budget;
- success writes a strict `Evidence` observation record (with
  `Evidence.version` parsed from the report's positive integer version such as
  `v2` -> `2`; unavailable reports with `version=null` are recorded as version
  `1` with `validity_status="unavailable"` and an explicit note) and appends an
  `observation_recorded` ledger event in a lease-checked transaction; the
  payload object is registered in the `ObjectStore`;
- returned data includes `operation_id`, `receipt_id`, applied `Receipt`,
  `evidence_id`, `observation_event_seq` and `budget_remaining`;
- any stale epoch/lease/session/actor/paused token is rejected with
  `RECHECK_E_LEASE_STALE_EPOCH` before any state change (budget, events,
  operations, receipts unchanged);
- budget exhaustion yields `RECHECK_E_BUDGET_EXCEEDED`; stage-2 access before
  stage-1 seal/release yields `RECHECK_E_CONTROL_INVALID_STATE`;
- the gateway listens on the loopback interface with an ephemeral port; the standalone
  stdlib client is copied into each isolated harness workspace as
  `.recheck_gateway_client.py` and explicitly disables proxies
  (`urllib.request.ProxyHandler({})`) so loopback gateway calls never route
  through system/environment `HTTP_PROXY`/`HTTPS_PROXY`, and
  `.recheck_gateway*` files are never part of committed workspace snapshots or
  evidence;
- an MCP stdio adapter (`recheck.harness.mcp_adapter`) exposes the same tool
  over JSON-RPC for external sessions.

## 5. External free-session partial observation

`ExternalSession` and `ExternalSessionDescriptor` can never declare
`observation_scope="full"`. Any attempt to construct, declare, derive
capabilities, mint a `GatewayIdentity`, forge/decode a gateway token, or attach
a handoff with `full` for an external free session raises
`RECHECK_E_OBSERVATION_SCOPE_FORBIDDEN`. Ledger observation events from
external sessions carry `observation_scope="partial"` and `external=true`;
handoffs built under a partial capability declaration carry
`Handoff.observation_scope="partial"`.

## 6. Live integration runner

`tests/p32_live_runner.py` is the standalone live entry point (not collected
by offline pytest):

```bash
.venv/bin/python tests/p32_live_runner.py --out-dir evidence/P3.2/01 --work-dir "${TMPDIR:-/tmp}/p32-work"
```

It requires the real `claude`, `codex`, `pi` CLIs plus preconfigured
`ANTHROPIC_*` / `OPENAI_*` / `CODEX_HOME` / `PI_CODING_AGENT_DIR` environment
(never reads `.env`, never writes keys/IPs/usernames/home paths). It produces:

- `capability_matrix.json`: real preflight matrix for all three harnesses;
- `handoffs_9/` + `handoffs_9.json`: all 9 directed handoffs (3 self + 6 cross)
  on the P2.1 baseline two-stage materials scenario. Each real source CLI
  produces Stage 1 decisions which are sealed and committed; the revision
  notice triggers a `takeover`/`recover_handoff`; the real target CLI performs
  at least one controlled gateway forensic query and produces Stage 2
  decisions; after both submissions are sealed, the P2.1 independent grader is
  invoked exactly once to emit an honest `final_verdict`. Pre/post handoff
  summaries, budget continuity (spent preserved, remaining never reset),
  operation IDs, ledger receipts/evidence, stale-epoch rejection with zero
  state change, complete per-attempt redacted traces and workspace isolation
  checks are recorded. Before sealing, the inference loop never calls or reads
  the private grader: retries occur only for public JSON/structure parse
  failures or a missing publicly required gateway call, with all attempt
  traces preserved. `passed` requires `final_verdict.status == "ok"` and
  honestly records the achieved `reward`/`perfect` without oracle-guided
  full-score chasing;
- `control_actions.json`: real `inject` (degraded restart with
  `degraded_mode=true`, lost uncommitted draft reporting and verified real
  response), real `pause` (persisted receipt + epoch advance + process-group
  termination + stale write/gateway rejection), and real read-only `review`
  (independent read-only workspace, unchanged epoch/lease/snapshot/event
  cursor, persisted receipt and redacted output);
- `partial_observation.json`: external session partial enforcement, forged
  full-token rejection, MCP stdio adapter + loopback gateway operation, and
  partial handoff;
- `replayable_example.json`: a complete desensitized cross-harness handoff
  example (event stream with payload hashes, validated Handoff, both redacted
  traces, ledger tool receipts/operations/evidence) plus independent offline
  regrade proof (also re-run in a fresh subprocess reading only the JSON file);
- `results.json`, `report.md`.

## 7. Additive error codes

`RECHECK_E_LEASE_STALE_EPOCH`, `RECHECK_E_OBSERVATION_SCOPE_FORBIDDEN`. All
frozen P0/P1/P2/P3.1 models, schemas and error codes are unchanged.
