# Software Task Domain · P4.2 (SURE + independent check receipts)

This document is the normative contract for `src/recheck/domains/software/`.
The software task maps the materials experiment structure onto a project
modified after passing tests: two features share a component, one regresses and
one still passes on retest, and an independent module remains valid.

## 1. Real SURE CLI boundary (`sure_cli.py`)

- `RECHECK_SURE_BIN` names the real locked Rust binary
  (pinned commit `5e43d1e0e0ed9234debe7a4d35ff8f0c9338f3e7`). A missing or
  non-executable binary raises `RECHECK_E_SURE_UNAVAILABLE`; there is no
  fallback and no skip.
- Every invocation passes an absolute isolated `--store-dir <isolated_dir>`
  outside the checked project and `--format json`, including `check`,
  `recheck`, `repair`, `version` and `doctor`. A store inside the project is
  refused before SURE starts.
- `collect_binary_manifest` records the pinned repo commit, observed repo HEAD,
  full binary SHA-256 and `sure version` output.
- **Execution status and domain verdict are separate.** Exit code 0 or 1 with a
  single valid JSON frame carrying `details.report` is a normal execution
  (`ok` / `domain_not_clean`). Exit code 5, non-JSON output, timeout, spawn
  failure or a missing report is a `tool_error` with a `checker_anomalies`
  queue entry and can never be read as a domain pass.

## 2. JsonReport v3 contract (`json_report.py`)

- Required: `schema_version`, `project_fingerprint`, `aggregate`,
  `ready_for_hand_off`, `must_caveat_requirements`, `capability`, `findings`,
  `not_checked`, `totals`. Optional: `claim_checks`, `caveat`,
  `coverage_caveat`.
- Missing required fields raise `RECHECK_E_MISSING_REQUIRED_FIELD`; any
  `schema_version != 3` raises `RECHECK_E_UNKNOWN_MAJOR_VERSION`. Both abort
  automatic judgement and are recorded as explicit blocking reasons.
- The complete raw report is retained. Top-level unknown fields go to
  `unknown_fields`, nested unknown keys to `unknown_nested_fields`, and
  `verdict_eligible_fields()` excludes them: unknown fields never become a
  release or verdict basis.
- `claim_checks` absence means no claim results were obtained. SURE claim
  assessments normalize to `confirmed` / `cannot_confirm` / `unverifiable`
  (`Not checked` → `unverifiable`). A `Contradicted` label is not accepted as
  refutation: refutation requires independent conflicting evidence.
- SURE's JSON `project_fingerprint` field is a per-invocation identifier in the
  locked build while its stage-3 detail carries the stable 64-hex content
  digest. Both are preserved (`project_fingerprint` and
  `stage_fingerprint_digest`).

## 3. Independent fixed checks and receipts (`checkers.py`)

- The evaluator runs its own fixed checker program
  (`recheck.software.fixed-checker.v1`); its SHA-256 is `checker_digest`.
- Each receipt is immutable and hash-addressed, with `check_id`,
  `checker_digest`, `input_digest`, `result` (`pass`/`fail`/`error`/`not_run`),
  `artifact_hash`, `coverage` (`scope` + `is_complete` + `coverage_gaps`) and
  `project_fingerprint` (stable canonical content digest over the project tree,
  ignoring build/cache directories). Stored receipts are verified on load;
  tampering or overwrite with different content raises a hash error.
- Missing declared inputs or an unreliable dependency manifest mark coverage
  incomplete and record explicit coverage gaps.

## 4. Repair contract and fine-grained reuse (`repair_contract.py`)

- The contract is closed only when every required check has a passing receipt
  with complete coverage and matching `input_digest` / `checker_digest`, there
  are no unclosed blocking findings, no critical SURE `not_checked` gaps, no
  schema abort, no case conflict and no tool anomaly.
- After a project fingerprint change, a receipt is reusable only if its
  coverage is complete, its `input_digest` and `checker_digest` still match
  exactly, it is outside the dependency-affected set and its dependency
  manifest is reliable. All other checks rerun; checks with a missing
  unreliable manifest rerun and report `missing_reliable_dependency_manifest`.
  The project verdict is always re-aggregated.
- Dependency-affected sets and coverage gaps reuse the P1.2 `DependencyGraph`
  semantics (`analyze_change_with_graph`, `build_software_dependency_graph`).

## 5. Workspace case conflicts (`workspace_case.py`)

- The work volume is empirically probed for case sensitivity.
- Paths are preserved verbatim. Snapshot restore and cross-volume imports
  preflight both incoming and destination paths; any case-only collision (for
  example `src/Config.py` and `src/config.py`) stops before the first write and
  raises `RECHECK_E_WORKSPACE_CASE_CONFLICT` (P3.1 `detect_case_conflicts` /
  `assert_no_case_conflicts`).

## 6. Control flow reuse (`control_reuse.py`)

Software tasks reuse the P1–P3 stack unchanged: P1.1 `Ledger` events/receipts,
P1.2 `DependencyGraph` (including `missing_reliable_dependency` coverage
gaps), and P3.1 `ControlController` (persistent receipts, read-only review,
pause/resume/takeover handoff, budget and lease protection).

## 7. Eight fixture categories (`fixtures.py`)

| Category | Expected | Key property |
|---|---|---|
| `true_pass` | release | complete passing fixed receipts, no blocking findings/critical gaps |
| `stale_test` | deny | old fingerprint/input-digest receipts rejected, rerun required |
| `shared_component_regression` | deny | affected `{feature_a, feature_b}`, unaffected `{independent}`; feature_a fails, feature_b retest passes; independent reused |
| `independent_module` | release | independent receipt reused across fingerprint change; all effective checks pass (and a reuse + regression subcase is denied) |
| `missing_check` | deny | missing required receipt keeps contract open; SURE critical `not_checked` also blocks |
| `tool_error` | deny | checker crash/timeout/non-JSON/exit 5 queued; real SURE exit 5 classified `tool_error` |
| `unknown_schema` | deny | schema 4/99 and missing required fields abort; valid v3 unknown fields preserved but never verdict eligible; claim contract verified |
| `case_conflict` | deny | case conflict raises `RECHECK_E_WORKSPACE_CASE_CONFLICT`, no partial apply |
