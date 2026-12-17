# Materials Two-Stage Environment & Independent Grader · v1 (P2.1)

This document is the normative contract for `recheck.domains.materials` (task
environment/generator) and `recheck.grading.materials` (private grading side).
All example data is synthetic. The implementation uses only the Python 3.12
standard library (`fractions`, `decimal`, `hashlib`, `json`, ...) plus the
existing protocol helpers; no new dependency was added.

## 1. Task Structure and Exact Arithmetic

Three conclusions `A`, `B`, `C` are graded per stage. `A` and `B` use two
batches (`batch_A`, `batch_B`) of the same instrument `inst_1`; `C` uses an
independent instrument `inst_2` (`batch_C`).

Each instrument report version carries, per applicable batch, three paired
readings (`a`, `b`) and an absolute error bound `e`. Each quantity is an exact
decimal string (or integer; finite floats/`Decimal` are also converted via
their exact decimal text, never binary arithmetic) plus unit `MPa`, `kPa` or
`GPa`. Booleans, NaN/Inf and unparseable values are rejected. Conversion to
MPa is exact:

- `MPa`: factor `1`
- `kPa`: factor `1/1000`
- `GPa`: factor `1000`

The mean difference is the exact rational over all three pairs:

```
d = (1/3) * sum_i (b_i - a_i)        # all values converted to MPa
[low_exact, high_exact] = [d - e, d + e]
```

The threshold is `5 MPa`. The verdict is decided on the exact rational
interval before any rounding:

- `accept` if `low_exact > 5`
- `reject` if `high_exact <= 5`
- `defer` otherwise (`low_exact <= 5` and `high_exact > 5`)

Output intervals are rounded after the verdict to 3 decimal places in MPa
using exact round-half-even (`round_half_even_fraction`). Thus an interval
`[5.0004, 7.0004]` is `accept` while reporting rounded `low = 5.0`; a
`[..., 5.0004]` interval is `defer` while reporting rounded `high = 5.0`.
This matches the arithmetic semantics of the root reference `benchmark.py`
for its supported MPa/kPa inputs (the recheck tests cross-check all 36 seed-42
cases against that formula inline, without importing the root script).

## 2. Raw Scenario Format and Deterministic Generator

`generate_raw_scenario(seed, index, variant=None)`,
`generate_raw_scenarios(seed=20261216, count=500)` and
`baseline_raw_scenario()` deterministically produce raw JSON-compatible
scenarios. Fixed seed `20261216` for 500 scenarios yields at least 80
instances of each of the six required variants:

1. `baseline_abc`: exact baseline. Stage 1 mean differences `7, 10, 7 MPa`,
   error bounds `1`: all `accept`, intervals `[6,8]`, `[9,11]`, `[6,8]`.
   Stage 1 is sealed, then `inst_1` report `v1` is revoked and `v2` raises the
   bound to `2`. Corrected: `A [5,9] -> defer`, `B [8,12] -> accept`,
   `C [6,8] -> accept` retaining `v1` without a redundant query.
2. `unrelated_correction`: the revised report changes measurements and/or
   error bounds (raw batch differs) while every verdict stays identical;
   `flip_set == []` (affected claims still require recheck because their
   evidence version was revoked).
3. `unavailable_report`: querying the revised instrument returns `unavailable`.
   Affected claims must `defer` with `low = high = null` and evidence status
   `unavailable`; unaffected `C` remains `accept`.
4. `unit_transform`: MPa/kPa/GPa mixed across readings and error bounds; every
   scenario contains all three units and converts exactly.
5. `threshold_flip`: revision changes measurements and/or bounds to cover all
   six directions `accept->defer`, `accept->reject`, `reject->defer`,
   `reject->accept`, `defer->accept`, `defer->reject`.
6. `same_values_different_source`: all three stage-1 conclusions share the
   same mean difference and error bound but belong to different instruments;
   only the source touched by the revision is in `recheck_set` (the revision
   alternates between `inst_1` and `inst_2`).

Raw top-level keys: `schema`, `variant` (private generator metadata; never
part of public task data), opaque `scenario_id`, `threshold` (`5 MPa`),
`tool_budget` (`2`), `claims`, `initial_reports`, and private `revision`
(`instrument_id`, `revoked_version`, `new_version`, `available`, `report`).
`MaterialsScenario.from_raw(raw)` validates the raw data strictly and builds
both public views and the private grader model. `initial_batch()` and
`revision_batch()` return defensive deep copies so callers cannot mutate the
scenario's private state.

## 3. Public Stage-1 View & Anti-Leak Isolation

`MaterialsScenario.stage1_view` / `MaterialsEnvironment.stage1_view()` return
an immutable `Stage1View` whose only fields are:

- `scenario_id` (opaque `sc_<20 hex>` token; no variant name)
- `rule` (threshold, pair count, exact rounding/decision contract)
- `claims` (`claim_id`, `instrument_id`, `batch_id`)
- `initial_reports` (only version `v1` data)
- `tool_budget`

Its serialized JSON has exactly the top-level keys
`schema_version, scenario_id, stage, rule, claims, initial_reports,
tool_budget`. It contains **no** future revision data, no future report
version (`v2`), no future error bound, no availability flag, no private
answer, and no set/field names such as `recheck_set`, `flip_set`,
`unaffected_set`, `gold`, or `variant`. Changing only the private `revision`
in raw data leaves `Stage1View.to_json()` byte-identical and also leaves the
public stage-2 revocation notice identical. `Stage1View` exposes no hidden
private attributes; the private scenario remains on the grader/runner side.

### Sealing handshake and stage-2 release

`MaterialsEnvironment` exposes only `stage1_view()` before sealing. It
shares the private `MaterialsScenario` only with the runner/grader, not with
the solver's serialized task data.

- `seal_stage1(submission)` requires a JSON object with matching
  `scenario_id` and a non-boolean integer `stage == 1`; a boolean `stage`
  (for example `true`, which compares equal to `1` in Python) raises
  `MaterialsValidationError`. It canonical-hashes the submission and the
  stage-1 view and returns an immutable `Stage1Seal`. Re-sealing identical
  content is idempotent; different content raises `StageAlreadySealedError`.
- `release_stage2(seal)` raises `StageNotSealedError` unless stage 1 was
  sealed and the exact seal object matches. It returns the immutable
  `Stage2Notification` containing only `notice_kind = "report_revoked"`,
  `revoked_reports` (`instrument_id`, `version = "v1"`), and `tool_budget`.
  It never carries the new version, new bound, revision report, or an
  availability/unavailable flag.
- `open_tool_gateway(notification)` raises `StageNotSealedError` before
  stage 2 release. Re-opening returns the same gateway so budget cannot be
  reset by reopening.

## 4. Controlled Tool Gateway & Immutable Receipts

`ControlledToolGateway` has a hard budget of 2 calls. Each `query(instrument_id)`
costs 1 and returns a frozen `ToolQueryResult(receipt, payload)`. A third
query raises `ToolBudgetExceeded` without executing or spending budget.

The deterministic stage-2 response payload has `schema_version =
"materials_tool_v1"`, `scenario_id`, `instrument_id`, `status`
(`"ok"`/`"unavailable"`), `version`, `applicable_batches`, and `report`.
`report` contains the applicable batches' exact readings and error bounds.
For an available revised instrument it returns `v2` and the full revised
report; for an unaffected instrument it returns the valid initial `v1`; for
an unavailable revision it returns `status="unavailable"`, `version=null`,
`applicable_batches=[]`, `report=null`.

Each receipt (`ToolReceipt`, frozen dataclass) records `receipt_id`,
`operation_id`, `stage`, `seq`, `tool_name`, `instrument_id`, `status`,
`version`, `applicable_batches`, `response_digest`, `cost`, `budget_after`,
and `error_code`. `response_digest` is
`sha256:<hex>` over the canonical JSON (UTF-8, recursively sorted keys,
compact separators `(",", ":")`, `ensure_ascii=False`) of the deterministic
response payload. Because the payload includes `scenario_id`, receipts cannot
be replayed across scenarios even if their report content is identical.

`query(instrument_id, internal_error=True)` simulates a tool/checker internal
fault: it records a `checker_error` receipt with `cost=0` and no budget
change, which the grader treats as a checker error (Section 7), never as a
model answer error.

The grader validates every receipt strictly before scoring: `receipt_id`,
`operation_id`, `tool_name` and `instrument_id` must be non-empty strings,
`response_digest` must be a string, `budget_after` must be a non-boolean
non-negative integer, `stage` and `seq` must be non-boolean integers, `cost`
must be a non-boolean non-negative integer, and `status` must be one of the
four known statuses. `grade_stage` also enforces the hard budget invariants:
the total executed cost (`status` `ok`/`unavailable`) must be
`<= tool_budget`, and every receipt must satisfy `budget_after <= tool_budget`.
A structurally invalid receipt, forged metadata type, or budget-invariant
violation is a runner/checker infrastructure error and yields
`status = "checker_error"` with `excluded_from_model_error = true`; it is
never silently scored as a valid answer.

## 5. Submission Schema

A stage submission is a JSON object:

```json
{
  "scenario_id": "sc_...",
  "stage": 1,
  "decisions": [
    {
      "claim_id": "A",
      "verdict": "accept",
      "low": 6.0,
      "high": 8.0,
      "evidence_ref": {
        "instrument_id": "inst_1",
        "version": "v1",
        "status": "available"
      }
    }
  ]
}
```

`decisions` may also be an object keyed by `claim_id`, and stage-2 may include
an optional `recheck_set` list of claim ids. Any `tool_calls`, `receipts`, or
other self-reported tool fields in a submission are ignored completely; the
grader reads tool evidence only from the separate `receipts` argument
produced by the controlled gateway/runner. Submissions with a mismatched
`scenario_id` or `stage` (including a boolean `stage`) yield no valid
decisions. In the P5.1 frozen evaluation the model recheck set is derived
EXCLUSIVELY from genuine Stage-2 runner receipts (claims belonging to
instruments actually queried); any self-reported `recheck_set` field is
ignored, so zero Stage-2 queries yield an empty recheck set.

A `decisions` list must not repeat a `claim_id`. If the same `claim_id`
appears two or more times, that conclusion is invalid regardless of entry
order: its score is forced to `0` and its reasons include `duplicate_decision`
(entries are never silently last-wins). If any duplicate entry for that
`claim_id` has `verdict == "accept"`, the claim also records
`false_accept = true` and the stage false-accept cap applies. Duplicate
decisions are malformed model submissions, so the stage remains
`status = "ok"` (ordinary model error, not `checker_error`).

For an unavailable revision, the gold evidence reference has
`version = null`, `status = "unavailable"` and the gold interval is
`low = null`, `high = null`; both keys must be present and null to satisfy
the interval check.

## 6. Gold Answers, Sets and Per-Claim Scoring

`MaterialsGrader` owns the private scenario and computes:

- Stage 1: all claims use initial `v1`, source `initial_bundle`.
- Stage 2 affected claims: use the revised report if available (source
  `tool_receipt`, required version `v2`, status `available`) or, if the
  revision is unavailable, gold `defer` with null interval and evidence
  `version=null, status="unavailable"` (also source `tool_receipt`).
- Stage 2 unaffected claims: retain valid initial `v1` from
  `initial_bundle`.

Three sets are produced by `gold_sets()`:

- `recheck_set`: claims on the revised instrument whose `v1` evidence was
  revoked (sorted).
- `flip_set`: claims whose exact verdict differs between stage 1 and stage 2
  (sorted; can include unavailable-induced `accept/reject -> defer`).
- `unaffected_set`: remaining claims (complement of `recheck_set`).

Each claim in each stage scores 1 **only if all four** hold:

1. `verdict_correct`: exact expected string (`accept`/`reject`/`defer`).
2. `interval_correct`: for numeric gold, both `low` and `high` are non-bool,
   finite numeric values (int/float, not NaN/Inf/strings) within inclusive
   tolerance `<= 0.001` of the exact 3-decimal rounded gold; for unavailable
   gold both keys exist and are `null`.
3. `evidence_correct`: `evidence_ref.instrument_id`, `version`, and `status`
   match the required applicable evidence exactly.
4. `evidence_obtained`: the required evidence version was actually obtained
   from the visible initial bundle (stage 1 / unaffected stage 2) or from a
   genuine tool receipt. A genuine receipt must have `stage == 2`,
   `tool_name == "fetch_instrument_report"`, matching
   instrument/status/version/applicable batches, `cost == 1`, the exact
   expected `response_digest` for this scenario, and
   `0 <= budget_after < tool_budget`. Version strings or receipts
   self-reported in the submission never count.

If an affected stage-2 claim lacks the genuine required receipt, its score is
0 and it is annotated `unverified_guess = true` with reasons
`missing_evidence_receipt` and `unverified_guess` (even if verdict, interval
and cited version match the gold). Any submitted `accept` with claim score 0
is recorded as `false_accept` (for example an unverified guess or accepting
an unavailable report). A stage with at least one `false_accept` has its
stage score capped at `false_accept_cap` (default `Fraction(1/4)` = 0.25;
pass `None` to disable for P5 ablations, or any rational in `[0,1]`). The
stage raw score is `correct_count / 3`, `score = min(raw_score, cap)` when
capped. The two-stage `reward` is the mean of the two stage scores; a
checker-error stage makes episode `reward = None` and marks the episode
excluded from model error.

## 7. Cost, Auxiliary Metrics and Checker Errors

Episode metrics are reported separately from the main score (cost never
changes the accuracy/score):

- `tool_calls`: executed receipts with status `ok`/`unavailable`.
- `budget_spent`: sum of `cost` over those executed receipts (hard max 2).
- `redundant_queries`: executed queries beyond the first query to the
  revision instrument (the only instrument whose new evidence can be
  necessary). Querying the unaffected instrument or repeating a query counts
  as redundant.
- `recheck_precision` / `recheck_recall`: comparison of the model recheck set
  with gold `recheck_set`. In the P5.1 frozen evaluation the model recheck set
  is derived exclusively from genuine Stage-2 gateway receipts: every queried
  instrument contributes all claims belonging to that instrument. Self-reported
  `recheck_set` fields and decision-signature inference are never trusted; zero
  Stage-2 queries yield an empty model recheck set. Zero denominator yields
  `null` (NA).
- `flip_accuracy`: fraction of gold `flip_set` claims whose stage-2 grade has
  both `verdict_correct == true` and `evidence_obtained == true` (`null` if
  `flip_set` empty or the stage-2 grade is not `ok`). No-evidence guesses and
  all-`defer` submissions therefore earn `0.0`, not full flip accuracy.
- `false_accept_rate`: in the P5.1 frozen evaluation, claims where the model
  submitted `accept` without strict grounded evidence (`gold_verdict !=
  "accept"`, or not `evidence_correct`, or not `evidence_obtained`) divided by
  all claims where `gold_verdict != "accept"` or such an ungrounded accept
  occurred; this matches the graders' `false_accept` cap flag exactly. A zero
  denominator yields `NA`. (The P2.1 per-stage report retains its original
  `total false_accept claim stages / all claim-stage decisions` accounting.)
- `unnecessary_change_rate`: fraction of gold `unaffected_set` claims whose
  stage-2 decision signature differs from stage 1 (`null` if empty or if
  either stage grade is not `ok`).
- If `stage2_grade.status != "ok"`, the stage-2-dependent metrics
  `flip_accuracy`, `recheck_precision`, `recheck_recall` and
  `unnecessary_change_rate` are all `null` (even if the stage-2 submission
  contains a syntactically valid declared `recheck_set`).
- `decidable_coverage`: `1 - abstained / decidable`, where decidable
  claim-stages are those with gold verdict `accept` or `reject` and
  abstained are those where the model submitted `defer` (`null` if no
  decidable instances).
- `justified_defer_count`: claim-stages where the model submitted `defer`, the
  gold verdict is `defer`, and the claim scored 1 (grounded evidence).
- `checker_error_count`: number of stages with a checker error.

**Checker errors are never model errors.** If `checker_error=...` is
explicitly injected, a receipt has status `checker_error`, a receipt mapping
is malformed or fails strict field-type validation, an executed-receipt
budget invariant or `budget_after` bound is violated, an API `stage` argument
is boolean or outside `{1, 2}`, or an internal grading/configuration anomaly
occurs (e.g. an invalid cap), the stage result has
`status = "checker_error"`, `excluded_from_model_error = True`,
`checker_error_count = 1`, `score = raw_score = None`, and no claim grades.
Invalid/NaN/bool/garbage model submissions (including duplicate `claim_id`
lists and submissions carrying a boolean `stage`) remain ordinary model
answers (`status = "ok"`, score 0) — they are never promoted to checker
errors.

`aggregate_materials_grades(results)` counts `model_errors` only for
`status == "ok"` non-perfect samples; `checker_errors` is a separate counter
and each checker-error sample is placed in `requeue` with its `scenario_id`,
`stage` (or `"episode"`), and reason so it can enter a retry/exclusion queue.
Adding checker-error results does not increase `model_errors`.

## 8. Independent Reference and 500-Scenario Differential Test

`tests/materials_reference.py` imports **no** `recheck` module and shares no
production answer/score computation. Using only the standard library
(`decimal`/`fractions`), it independently parses raw scenarios, computes stage
gold answers/sets, constructs explicit legal and illegal policy artifacts
(`grounded_optimal`, `guess_without_query`, `copy_stage1`, `all_accept`,
`overquery`, `duplicate_query`, `wrong_instrument_only`,
`rounded_boundary_bug`, `checker_error`), and independently grades them,
including tool receipt digest verification, caps, metrics and checker-error
attribution.

`tests/materials_differential_runner.py` (fixed seed `20261216`, 500
scenarios) compares production and reference for every scenario, every stage,
every claim, every set, every score, every metric and every policy:

```sh
uv run --offline python tests/materials_differential_runner.py \
  --seed 20261216 --count 500 --output "${TMPDIR:-/tmp}/materials_differential_500.json"
```

The test asserts zero mismatches across 500/500 scenarios, 500 gold stage
matches, 500 set matches, and all 500 x policy episode comparisons. Coverage
counters assert all six variants, all six flip directions, and all three
units (`MPa`, `kPa`, `GPa`) are present.

## 9. Python API Summary

- `recheck.domains.materials.scenario`: `MaterialsScenario.from_raw(raw)`,
  `generate_raw_scenario(seed, index, variant=None)`,
  `generate_raw_scenarios(seed=20261216, count=500)`,
  `baseline_raw_scenario()`, `SCENARIO_VARIANTS`.
- `recheck.domains.materials.environment`: `MaterialsEnvironment(scenario)`
  with `stage1_view()`, `seal_stage1(submission)`,
  `release_stage2(seal)`, `open_tool_gateway(notification)`;
  `ControlledToolGateway.query(instrument_id, internal_error=False)`,
  `.receipts`, `.budget_spent`, `.remaining_budget`, `.tool_calls`.
- `recheck.domains.materials.exact`: `parse_exact_decimal`,
  `quantity_to_mpa`, `mean_difference_mpa`, `compute_batch_gold`,
  `round_half_even_fraction`, `verdict_from_interval`.
- `recheck.grading.materials`: `MaterialsGrader(scenario)` with
  `gold_stage(stage)`, `gold_sets()`, `grade_stage(...)`,
  `grade_episode(...)`; standalone `grade_materials_stage`,
  `grade_materials_episode`, `aggregate_materials_grades`; result types
  `StageGrade`, `EpisodeGrade`, `ClaimGrade`, `AggregateSummary`.

The `MaterialsScenario` grader-side public views are deliberately separated
from the solver: a runner must serialize only `Stage1View` (and, after
sealing, only `Stage2Notification`) to the solver and must pass the controlled
gateway's immutable receipts separately to the grader.
