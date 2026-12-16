"""P5.1 frozen dual-domain evaluation, anti-cheat scripts, metrics and manifest."""

from recheck.eval.anticheat import (
    POLICIES,
    build_cap_comparison,
    evaluate_and_summarize,
    evaluate_policies,
    run_policy,
)
from recheck.eval.datasets import (
    FrozenScenario,
    SoftwareGold,
    SoftwareGoldClaim,
    SoftwareScenario,
    compute_software_reference_gold,
    get_frozen_scenarios,
    get_materials_scenarios,
    get_software_scenarios,
    verify_materials_budget_invariant,
    verify_software_budget_invariant,
)
from recheck.eval.grading import (
    compute_software_production_gold,
    grade_materials_episode_outcome,
    grade_software_episode,
)
from recheck.eval.manifest import (
    MODEL_SPEC,
    FrozenEvalManifest,
    assign_frozen_splits,
    build_frozen_manifest,
    verify_frozen_manifest,
    verify_zero_cross_split_reuse,
)
from recheck.eval.metrics import ClaimOutcome, EpisodeOutcome, compute_metrics
from recheck.eval.prompts import frozen_prompts

__all__ = [
    "ClaimOutcome",
    "EpisodeOutcome",
    "FrozenEvalManifest",
    "FrozenScenario",
    "MODEL_SPEC",
    "POLICIES",
    "SoftwareGold",
    "SoftwareGoldClaim",
    "SoftwareScenario",
    "assign_frozen_splits",
    "build_cap_comparison",
    "build_frozen_manifest",
    "compute_metrics",
    "compute_software_production_gold",
    "compute_software_reference_gold",
    "evaluate_and_summarize",
    "evaluate_policies",
    "frozen_prompts",
    "get_frozen_scenarios",
    "get_materials_scenarios",
    "get_software_scenarios",
    "grade_materials_episode_outcome",
    "grade_software_episode",
    "run_policy",
    "verify_frozen_manifest",
    "verify_materials_budget_invariant",
    "verify_software_budget_invariant",
    "verify_zero_cross_split_reuse",
]
