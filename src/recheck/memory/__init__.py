"""P4.1 unified memory layer: real dagmem projector, three arms, ablation."""

from recheck.memory.ablation import (
    ARM_NAMES,
    encode_scenario_into_ledger,
    render_markdown_table,
    run_ablation,
    score_proposals,
    write_summary_csv,
)
from recheck.memory.arms import DagmemArm, FlatLogArm, NoMemoryArm
from recheck.memory.contracts import run_cli_contract_suite
from recheck.memory.dagmem_client import (
    DAGMEM_ENV_VAR,
    PINNED_DAGMEM_COMMIT,
    DagmemBackend,
    DagmemCliError,
    DagmemClient,
    collect_binary_manifest,
    dagmem_version,
    resolve_dagmem_bin,
    sha256_file,
)
from recheck.memory.independence import (
    COVERAGE_GAP_CODES,
    REASON_KIND_BY_VALIDITY,
    IndependentState,
    evaluate_independent_state,
    independent_required_rechecks,
)
from recheck.memory.interface import (
    TOKEN_RULE_V1,
    ArmScenarioResult,
    MemoryArm,
    RecheckResult,
    RetrievalResult,
    deterministic_tokens,
)
from recheck.memory.projector import CliCounter, DagmemProjector, rebuild_projector
from recheck.memory.scenarios import (
    AblationScenario,
    CATEGORIES,
    SHARED_TEMPLATE,
    generate_scenarios,
)
from recheck.memory.schema import (
    MEMORY_EVENT_KINDS,
    MEMORY_EVENT_SCHEMA,
    MemoryEvent,
    decode_memory_event_from_ledger,
    encode_memory_event_for_ledger,
    memory_events_from_ledger_events,
    record_memory_event,
    validate_memory_event,
)

__all__ = [
    "ARM_NAMES",
    "CATEGORIES",
    "COVERAGE_GAP_CODES",
    "DAGMEM_ENV_VAR",
    "MEMORY_EVENT_KINDS",
    "MEMORY_EVENT_SCHEMA",
    "PINNED_DAGMEM_COMMIT",
    "REASON_KIND_BY_VALIDITY",
    "SHARED_TEMPLATE",
    "TOKEN_RULE_V1",
    "AblationScenario",
    "ArmScenarioResult",
    "CliCounter",
    "DagmemArm",
    "DagmemBackend",
    "DagmemCliError",
    "DagmemClient",
    "DagmemProjector",
    "FlatLogArm",
    "IndependentState",
    "MemoryArm",
    "MemoryEvent",
    "NoMemoryArm",
    "RecheckResult",
    "RetrievalResult",
    "collect_binary_manifest",
    "dagmem_version",
    "decode_memory_event_from_ledger",
    "deterministic_tokens",
    "encode_memory_event_for_ledger",
    "encode_scenario_into_ledger",
    "evaluate_independent_state",
    "generate_scenarios",
    "independent_required_rechecks",
    "memory_events_from_ledger_events",
    "rebuild_projector",
    "record_memory_event",
    "render_markdown_table",
    "resolve_dagmem_bin",
    "run_ablation",
    "run_cli_contract_suite",
    "score_proposals",
    "sha256_file",
    "validate_memory_event",
    "write_summary_csv",
]
