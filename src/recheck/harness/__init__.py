"""P3.2 real harness integration: preflight, adapters, controlled gateway, partial observation."""

from recheck.harness.adapter import (
    DEFAULT_MODEL,
    HarnessRunResult,
    RealHarnessAdapter,
    RunningHarnessProcess,
)
from recheck.harness.capabilities import (
    CommandResult,
    RealHarnessRegistry,
)
from recheck.harness.external import (
    ExternalSession,
    ExternalSessionDescriptor,
    validate_external_scope,
)
from recheck.harness.gateway import (
    IDENTITY_SCHEMA,
    TOOL_NAME,
    ControlEnforcedGateway,
    GatewayIdentity,
    GatewayServer,
    start_gateway,
)
from recheck.harness.redaction import (
    Redactor,
    redact_obj,
    redact_text,
    sanitize_endpoint,
    scan_for_leaks,
)

__all__ = [
    "CommandResult",
    "ControlEnforcedGateway",
    "DEFAULT_MODEL",
    "ExternalSession",
    "ExternalSessionDescriptor",
    "GatewayIdentity",
    "GatewayServer",
    "HarnessRunResult",
    "IDENTITY_SCHEMA",
    "RealHarnessAdapter",
    "RealHarnessRegistry",
    "Redactor",
    "RunningHarnessProcess",
    "TOOL_NAME",
    "redact_obj",
    "redact_text",
    "sanitize_endpoint",
    "scan_for_leaks",
    "start_gateway",
    "validate_external_scope",
]
