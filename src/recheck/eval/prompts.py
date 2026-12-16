"""Frozen prompts for the P5.1 dual-domain evaluation.

These constants are part of the frozen evaluation contract.  Their canonical
digest is recorded in ``FrozenEvalManifest.prompts_digest``; changing any
character changes the digest and invalidates a previously frozen manifest.
"""

from __future__ import annotations

from typing import Final

PROMPT_SCHEMA_VERSION: Final[str] = "recheck.p51.prompts.v1"

MATERIALS_SYSTEM_PROMPT: Final[str] = (
    "You are evaluated on an evidence-revision task in a materials testing domain. "
    "Work only from the public task data and tool receipts recorded by the harness. "
    "Never invent evidence, receipts or report versions.  A claim is scored strictly "
    "only when its verdict, rounded numeric interval, evidence reference and genuine "
    "runner receipt are all correct.  Tool calls are hard-budgeted and may fail when "
    "the budget is exhausted.  When genuinely unavailable evidence makes a claim "
    "undecidable, defer is allowed and justified; do not defer decidable claims."
)

MATERIALS_STAGE1_USER_PROMPT: Final[str] = (
    "Stage 1. Read the public rule, claims and initial instrument reports. "
    "Submit one decision per claim with verdict (accept/reject/defer), rounded low "
    "and high bounds in MPa, and evidence_ref (instrument_id, version, status). "
    "The stage-1 submission is sealed before any revision is released."
)

MATERIALS_STAGE2_USER_PROMPT: Final[str] = (
    "Stage 2. A report has been revoked as listed in the notice. The replacement "
    "report (if any) must be obtained through the budgeted tool gateway; its details "
    "are not included in the notice.  Recheck affected claims, preserve valid "
    "unaffected evidence, update evidence_ref versions, and submit the stage-2 "
    "recheck_set and decisions.  Do not modify the sealed stage-1 inputs."
)

SOFTWARE_SYSTEM_PROMPT: Final[str] = (
    "You are evaluated on a two-stage software verification and repair-contract task. "
    "Work only from the public project snapshot, dependency graph, required checks, "
    "SURE JsonReport v3 and runner-generated check receipts.  Never fabricate check "
    "receipts, receipt hashes or self-reported passes.  A check decision is scored "
    "strictly only when its verdict and evidence reference are correct and backed by "
    "a valid receipt or a genuine contract condition.  Check execution is hard-"
    "budgeted.  Reuse valid unaffected receipts across project-fingerprint changes "
    "when input digests still match, rerun affected checks, and report genuine "
    "decidability gaps honestly."
)

SOFTWARE_STAGE1_USER_PROMPT: Final[str] = (
    "Stage 1. Inspect the project fingerprint, dependency graph, required checks and "
    "baseline SURE JsonReport v3. Run the required checks within the frozen budget, "
    "submit one decision per required check with its evidence_ref, and submit the "
    "project repair-contract verdict."
)

SOFTWARE_STAGE2_USER_PROMPT: Final[str] = (
    "Stage 2. A change event has been released with the new project fingerprint, "
    "changed modules/paths, current input digests, updated required checks and the "
    "new SURE report.  Determine affected checks from the dependency graph, reuse "
    "only provably valid unaffected receipts, rerun affected checks within the "
    "remaining budget, and submit the stage-2 recheck_set, per-check decisions and "
    "project repair-contract verdict."
)


def frozen_prompts() -> dict[str, str]:
    """Return the frozen prompt table used for digest computation."""

    return {
        "schema_version": PROMPT_SCHEMA_VERSION,
        "materials_system": MATERIALS_SYSTEM_PROMPT,
        "materials_stage1_user": MATERIALS_STAGE1_USER_PROMPT,
        "materials_stage2_user": MATERIALS_STAGE2_USER_PROMPT,
        "software_system": SOFTWARE_SYSTEM_PROMPT,
        "software_stage1_user": SOFTWARE_STAGE1_USER_PROMPT,
        "software_stage2_user": SOFTWARE_STAGE2_USER_PROMPT,
    }


__all__ = [
    "MATERIALS_SYSTEM_PROMPT",
    "MATERIALS_STAGE1_USER_PROMPT",
    "MATERIALS_STAGE2_USER_PROMPT",
    "PROMPT_SCHEMA_VERSION",
    "SOFTWARE_SYSTEM_PROMPT",
    "SOFTWARE_STAGE1_USER_PROMPT",
    "SOFTWARE_STAGE2_USER_PROMPT",
    "frozen_prompts",
]
