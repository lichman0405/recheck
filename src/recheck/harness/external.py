"""External free-session observation wrapper: observation_scope is forced to partial."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from recheck.control.controller import ControlController
from recheck.control.models import HarnessCapabilities
from recheck.harness.gateway import GatewayIdentity, sign_gateway_identity
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode


def validate_external_scope(value: Any) -> str:
    """Validate/force that any external free session declares ``partial`` scope.

    Passing anything other than ``"partial"`` (including ``"full"``, ``None`` or
    an unknown string) is rejected with ``RECHECK_E_OBSERVATION_SCOPE_FORBIDDEN``.
    """

    if value != "partial":
        raise ProtocolError(
            ProtocolErrorCode.OBSERVATION_SCOPE_FORBIDDEN,
            "External free sessions are observed only through the controlled tool gateway/MCP "
            "and MUST be marked observation_scope='partial'; claiming 'full' is forbidden",
            details={"requested_observation_scope": value, "allowed_observation_scope": "partial"},
        )
    return "partial"


@dataclass(frozen=True)
class ExternalSessionDescriptor:
    session_id: str
    harness: str
    actor: str | None
    observation_scope: str = "partial"
    external: bool = True
    observability_note: str = (
        "external process: only controlled gateway/MCP tool calls are observable; independent "
        "terminal edits and model calls are unobserved"
    )

    def __post_init__(self) -> None:
        validate_external_scope(self.observation_scope)
        if not isinstance(self.session_id, str) or not self.session_id.strip():
            raise ProtocolError(ProtocolErrorCode.INVALID_VALUE, "external session_id must be non-empty")
        if self.harness not in ("claude", "codex", "pi"):
            raise ProtocolError(ProtocolErrorCode.INVALID_VALUE, "external harness must be claude, codex or pi")
        if not self.external:
            raise ProtocolError(
                ProtocolErrorCode.OBSERVATION_SCOPE_FORBIDDEN,
                "ExternalSessionDescriptor must declare external=True",
            )

    @property
    def full_observation(self) -> bool:
        return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "recheck.external_session.v1",
            "session_id": self.session_id,
            "harness": self.harness,
            "actor": self.actor,
            "observation_scope": self.observation_scope,
            "full_observation": False,
            "external": True,
            "observability_note": self.observability_note,
        }


class ExternalSession:
    """Wrapper for an externally started free session attached via gateway/MCP.

    The wrapper can never be constructed or declared as ``observation_scope='full'``.
    """

    def __init__(
        self,
        session_id: str,
        harness: str,
        *,
        actor: str | None = None,
        observation_scope: str = "partial",
        claimed_observation_scope: str | None = None,
    ) -> None:
        self._scope = validate_external_scope(observation_scope)
        if claimed_observation_scope is not None:
            validate_external_scope(claimed_observation_scope)
        self.descriptor = ExternalSessionDescriptor(
            session_id=session_id,
            harness=harness,
            actor=actor,
            observation_scope=self._scope,
            external=True,
        )

    @property
    def observation_scope(self) -> str:
        return "partial"

    @property
    def full_observation(self) -> bool:
        return False

    def declare_observation_scope(self, value: Any) -> str:
        return validate_external_scope(value)

    def to_capabilities(self, base: HarnessCapabilities | Mapping[str, Any] | None = None) -> HarnessCapabilities:
        """Return capabilities forced to observation_scope='partial'."""

        if isinstance(base, HarnessCapabilities):
            raw = base.to_canonical_dict()
        elif isinstance(base, Mapping):
            raw = dict(base)
        else:
            raw = {
                "harness": self.descriptor.harness,
                "cli_version": "external",
                "auth_status": "authenticated",
                "endpoint": "external://[REDACTED_HOST]",
                "mcp_support": True,
                "container_support": False,
                "supports_realtime_inject": False,
                "supports_process_snapshot": False,
            }
        raw["harness"] = self.descriptor.harness
        if raw.get("observation_scope") not in (None, "partial"):
            raise ProtocolError(
                ProtocolErrorCode.OBSERVATION_SCOPE_FORBIDDEN,
                "External free session capabilities cannot declare observation_scope='full'",
                details={"requested_observation_scope": raw.get("observation_scope")},
            )
        raw["observation_scope"] = "partial"
        return HarnessCapabilities.model_validate(raw)

    def assert_capabilities_partial(self, caps: HarnessCapabilities) -> None:
        if caps.observation_scope != "partial":
            raise ProtocolError(
                ProtocolErrorCode.OBSERVATION_SCOPE_FORBIDDEN,
                "External free session handoff/capability must carry observation_scope='partial'",
                details={"actual_observation_scope": caps.observation_scope},
            )

    def mint_gateway_identity(
        self,
        controller: ControlController,
        scope: Any,
        *,
        actor: str | None = None,
        harness: str | None = None,
    ) -> GatewayIdentity:
        """Mint a gateway capability bound to the active lease, forced partial/external."""

        resolved_actor = actor or self.descriptor.actor
        if resolved_actor is None:
            row = controller.store.get_scope(controller._scope(scope))
            if row is None or row.get("paused"):
                raise ProtocolError(
                    ProtocolErrorCode.CONTROL_INVALID_STATE,
                    "No active writer available for external session gateway identity",
                )
            resolved_actor = row.get("current_actor")
        if not resolved_actor:
            raise ProtocolError(
                ProtocolErrorCode.CONTROL_INVALID_STATE,
                "No active writer available for external session gateway identity",
            )
        session = controller.actor_session(scope, resolved_actor, harness=harness or self.descriptor.harness)
        identity = GatewayIdentity(
            experiment_id=session.scope[0],
            branch_id=session.scope[1],
            episode_id=session.scope[2],
            epoch=session.token.epoch,
            session_id=session.session_id,
            actor=session.actor,
            lease_token=session.token.token,
            observation_scope="partial",
            external=True,
        )
        return identity

    def gateway_token(
        self,
        controller: ControlController,
        scope: Any,
        *,
        actor: str | None = None,
        harness: str | None = None,
    ) -> str:
        """Mint a server-signed gateway token bound to partial/external claims."""

        identity = self.mint_gateway_identity(controller, scope, actor=actor, harness=harness)
        return sign_gateway_identity(controller, identity)

    def descriptor_dict(self) -> dict[str, Any]:
        return self.descriptor.to_dict()
