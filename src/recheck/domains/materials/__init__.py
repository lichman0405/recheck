"""Materials two-stage evidence-revision environment (P2.1).

The package exposes an immutable public :class:`Stage1View`, an explicit
sealing/release handshake in :class:`MaterialsEnvironment`, a budgeted
:class:`ControlledToolGateway` that records immutable receipts, and a
deterministic scenario generator covering six required variants.
"""

from recheck.domains.materials.environment import (
    ControlledToolGateway,
    MaterialsEnvironment,
    StageNotSealedError,
    ToolBudgetExceeded,
    ToolQueryResult,
)
from recheck.domains.materials.exact import (
    MaterialsValidationError,
    compute_batch_gold,
    fraction_to_decimal_str,
    mean_difference_mpa,
    parse_exact_decimal,
    quantity_to_mpa,
    round_half_even_fraction,
    verdict_from_interval,
)
from recheck.domains.materials.models import (
    BatchView,
    ClaimSpec,
    ExactQuantity,
    PairView,
    PublicClaim,
    PublicRule,
    ReportView,
    RevokedReport,
    Stage1Seal,
    Stage1View,
    Stage2Notification,
    ToolReceipt,
)
from recheck.domains.materials.scenario import (
    SCENARIO_VARIANTS,
    MaterialsScenario,
    baseline_raw_scenario,
    generate_raw_scenario,
    generate_raw_scenarios,
)

__all__ = [
    "BatchView",
    "ClaimSpec",
    "ControlledToolGateway",
    "ExactQuantity",
    "MaterialsEnvironment",
    "MaterialsScenario",
    "MaterialsValidationError",
    "PairView",
    "PublicClaim",
    "PublicRule",
    "ReportView",
    "RevokedReport",
    "SCENARIO_VARIANTS",
    "Stage1Seal",
    "Stage1View",
    "Stage2Notification",
    "StageNotSealedError",
    "ToolBudgetExceeded",
    "ToolQueryResult",
    "ToolReceipt",
    "baseline_raw_scenario",
    "compute_batch_gold",
    "fraction_to_decimal_str",
    "generate_raw_scenario",
    "generate_raw_scenarios",
    "mean_difference_mpa",
    "parse_exact_decimal",
    "quantity_to_mpa",
    "round_half_even_fraction",
    "verdict_from_interval",
]
