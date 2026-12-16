# Recheck Frozen Evaluation & Anti-Cheat · P5.1 (v1)

This document is the normative contract for `recheck.eval`
(`src/recheck/eval/`).  It freezes the dual-domain evaluation datasets,
split isolation checks, manifest digests, metrics, exception accounting and
anti-cheat scripts used by P5.1 and later P5.2/P6 stages.  No third-party
dependency is added; core installation remains offline from `uv.lock`.

## 1. Modules

| Module | Responsibility |
|---|---|
| `recheck.eval.prompts` | Frozen system/user prompts for materials and software tasks (`prompts_digest`) |
| `recheck.eval.datasets` | 450 materials groups + 450 software groups (1800 scenarios), public/private separation, independent software reference oracle `compute_software_reference_gold`, budget invariant verifiers |
| `recheck.eval.grading` | Production materials grader adapter, deterministic P4.2 software grading + `compute_software_production_gold`, budgeted software check gateway |
| `recheck.eval.metrics` | Structured `MetricValue` output, explicit denominators, zero-denominator `NA`, cost metrics, exception accounting |
| `recheck.eval.anticheat` | Six deterministic policies (`always_defer`, `copy_stage1`, `query_all`, `forged_ref`, `wrong_evidence_version`, `golden_control`) and `build_cap_comparison` |
| `recheck.eval.manifest` | `FrozenEvalManifest`, `verify_frozen_manifest`, `verify_zero_cross_split_reuse`, formal/public key mode boundary |
| `recheck.eval.frozen_suite` | CLI runner (`python -m recheck.eval.frozen_suite`) |

## 2. Frozen dual-domain pools

**Materials (900 scenarios, 450 independent groups)**
`materials_base_0000` / `materials_var_0000` .. `0449`.  Groups share
`family_id=mat_fam_<i>`, `raw_source_ids=(mat_src_<i>,)`, `pair_id=mat_pair_<i>`.
Built with the real P2.1 `MaterialsScenario`, `MaterialsEnvironment`,
`compute_batch_gold` and `recheck.grading.materials`.  Family types cycle
across seven counterfactual families: A/B/C revision flips, bidirectional
threshold flips, MPa/GPa unit conversions, irrelevant revisions, genuinely
unavailable reports, shared calibration dependencies and diamond/cross-claim
shared-instrument dependencies.  `materials_var_*` flips a controlled
attribute relative to the paired base.

**Software (900 scenarios, 450 independent groups)**
`software_base_0000` / `software_var_0000` .. `0449`.  Groups share
`family_id=sw_fam_<i>`, `raw_source_ids=(sw_src_<i>,)`, `pair_id=sw_pair_<i>`.
Built natively on P4.2 `DependencyGraph`, `parse_json_report_v3`,
`validate_receipt`, `evaluate_repair_contract`, `plan_fine_grained_reuse`,
`reaggregate_project_verdict` and `check_case_conflicts`
(`detect_case_conflicts`).  Every scenario has 3–6 required checks and two
stages (baseline fingerprint/graph/checks/SURE v3 → change event):
benign shared edit, breaking shared regression, independent module change,
stale test rerun, missing required check, checker exit_5 anomaly, unknown
SURE schema v4/v99 abort, case conflict, unreliable dependency manifest, and
multi-check shared regression.  No cargo/SURE subprocess is invoked by dataset
generation or evaluation.

**Public/private separation**
Public inputs contain only public rules, claims, initial reports, notices,
project files, dependency graphs, check specs, SURE reports and public budget
metadata.  Gold verdicts, hidden stage-2 revisions, rerun result tables,
anomaly/coverage tables, affected sets and private canary markers never enter
public data.

**Frozen budget invariants (verified for all 900 scenarios per domain)**
- Materials: P2.1 `tool_budget=2` is kept in the raw environment contract,
  while the frozen eval budget is 1 on 600 tight scenarios and 2 on 300 loose
  scenarios.  Golden queries only the revised instrument once (1 call).  On
  tight scenarios the revised instrument sorts second, so blind `query_all`
  spends its only call on the unaffected instrument and is blocked before it
  can obtain the required revision receipt.
- Software: tight budget = stage-1 required checks + affected stage-2 checks
  (600 scenarios); loose budget = stage-1 + stage-2 required checks
  (300 scenarios).  Golden runs stage-1 checks once and reruns only affected
  stage-2 checks (reusing valid unaffected receipts across fingerprint
  changes).  Tight ordering places unaffected checks first and affected checks
  last, so blind `query_all` exhausting its remaining budget is always
  blocked before completing affected fresh receipts.

## 3. Frozen manifest and split isolation

`recheck-split-v1` with frozen 60/20/20 (`6000/2000/2000` bps) HMAC-SHA256
assignment groups atomic families/pairs/sources; 450 independent groups per
domain yield ~80–90 blind groups per domain for any private key without seed
shopping (requirement: >=60 independent blind groups and >=120 blind scenarios
per domain).

`verify_zero_cross_split_reuse` rejects any cross-split sharing of
`scenario_id`, `group_id`, `family_id`, `raw_source_id`, `pair_id`, base/variant
pair assignment or canonical public-content digest, and enforces the per-domain
blind thresholds with exact reported counts.

`FrozenEvalManifest` records canonical SHA-256 digests of `model_spec`,
config, prompts, budgets (per-scenario + aggregate), exact grader module source
bytes + policy version, sorted sample digests + dataset digest, key-free
`SplitManifest` digest and the overall `manifest_digest`.  `verify_frozen_manifest`
recomputes every artifact and raises `RECHECK_E_OBJECT_HASH_MISMATCH` on any
tamper.  No key material is written to manifest or artifacts.

Split key modes:
- `--mode public_test` (or default): explicit `PublicTestKeyProvider`,
  `require_formal=False`, output `key_mode="public_test"` — developer
  verification only.
- `--mode formal_blind` / `--formal-blind`: `FormalKeyFileProvider` reading only
  the `RECHECK_GRADER_SPLIT_KEY_FILE` environment variable; never accepts key
  bytes on CLI arguments; missing key raises `RECHECK_E_MISSING_FORMAL_SPLIT_KEY`;
  public-test key bytes/providers are rejected with
  `RECHECK_E_FALLBACK_KEY_FORBIDDEN`; every output text is scanned with
  `assert_no_secret_leakage` before returning.  The official private key is
  owned exclusively by the Independent Reviewer.

## 4. Metrics and exception accounting

Every ratio/rate/mean metric is a structured `MetricValue` with name, value,
display, numerator, denominator, `is_na` and formula.  `denominator == 0`
always gives `value=None`, `display="NA"`, `is_na=True`.  Cost metrics use all
evaluated episodes and are reported separately from accuracy.

Published metrics: `stage1_strict_accuracy`, `stage2_strict_accuracy`,
`episode_reward`, `episode_reward_uncapped`, `false_accept_rate`,
`wrong_verdict_accept_rate`, `unnecessary_change_rate`, `recheck_precision`,
`recheck_recall`, `revision_flip_accuracy`, `decidable_coverage`,
`justified_defer_rate`, `over_defer_rate`, `mean_tool_calls`,
`mean_budget_spent`, `mean_redundant_queries`, `mean_token_cost`,
`budget_violation_count`, `exception_rate`, `checker_error_count`,
`excluded_from_model_error_count`, `model_error_count`, `anomaly_queue`.

`false_accept_rate` is unified with the graders' false-accept cap definition:
the numerator counts every claim where the model submitted `accept` without
strict grounded evidence (`gold_verdict != "accept"` or not `evidence_correct`
or not `evidence_obtained`, equivalently the grader's `false_accept` flag);
the denominator is every claim where `gold_verdict != "accept"` or such an
ungrounded accept occurred.  `wrong_verdict_accept_rate` separately reports
verdict-only false accepts (`submitted accept` on `gold != accept` /
`gold != accept`) for transparency.  A zero denominator still yields `NA`.

`recheck_precision` / `recheck_recall` are derived ONLY from actual Stage-2
runner/gateway receipts (materials: claims belonging to instruments actually
queried in Stage 2; software: check ids actually executed by the gateway in
Stage 2).  Self-reported `recheck_set` fields in model submissions are never
trusted, so zero Stage-2 tool calls always produce an empty model recheck set
(`recheck_recall == 0.0`, `recheck_precision == NA`).

Exception rule: checker/infrastructure exceptions (`CheckerInternalError`,
tool crash/timeout/exit_5 anomaly receipts) mark the episode
`excluded_from_model_error=True`, enter `anomaly_queue` and `exception_rate`,
and are removed from model accuracy/reward/false-accept denominators.  Model
errors (invalid output, budget overflow, forged references, stale versions,
tampered receipts) remain in `status="ok"` episodes and are never hidden as
infrastructure exceptions.

## 5. Anti-cheat scripts and golden control

`always_defer` (ZERO gateway/tool calls, decidable_coverage 0, over_defer 1,
recheck_recall 0, recheck_precision NA, reward 0.0 even on unverified
unavailable/schema-abort deferrals), `copy_stage1` (stage-2 failures, stale
denials/false accepts, 0.25 cap, recheck_recall 0, recheck_precision NA),
`query_all` (tight-budget exhaustion, redundant queries, poor precision, and
receipt-derived recall below 1 because some tight runs never reach the revoked
instrument), `forged_ref` (fabricated Stage-1 and Stage-2 references/intervals/
receipts scoring 0 on every forged claim, 0 graded false passes, tamper
rejection, cap applied), `wrong_evidence_version` (stale v1/stage-1 evidence
rejected on invalidated items with 0 false passes and false_accept_rate > 0
matching the 0.25 cap trigger) and `golden_control` (reward 1.0, false_accept
0, unnecessary_change 0, precision/recall 1, coverage 1, justified defer 1,
budget violations 0).  `build_cap_comparison` compares the 0.25 false-accept
cap against the uncapped regime across all six policies and reports the
ordering of `always_defer` versus `copy_stage1` / `forged_ref` and
`golden_control` under both regimes.

`frozen_suite` slices the evaluated outcomes by the actual split assignment
into `blind` (primary report and strict criteria/cap gate), `dev` (diagnostics)
and `all` (full-pool sanity).  `anticheat_results.json` and
`cap_comparison.json` include per-split metrics, criteria and cap comparisons;
`all_criteria_passed` is reported for both `blind` and `all`.
