"""Loopback control-enforced forensic tool gateway for real harnesses (P3.2)."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import datetime as dt
import hashlib
import hmac
import json
import re
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Mapping

from recheck.control.controller import ActorSession, ControlController
from recheck.domains.materials.scenario import MaterialsScenario
from recheck.protocol.canonical import canonical_hash, canonical_json_str, format_utc_rfc3339
from recheck.protocol.compat import parse_core_model
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode

TOOL_NAME = "fetch_instrument_report"
IDENTITY_SCHEMA = "recheck.gateway.identity.v1"

_SIGNING_KEY_LOCK = threading.Lock()


def _gateway_signing_key(controller: Any) -> bytes:
    """Return a per-controller server-side HMAC key (never sent to clients)."""

    with _SIGNING_KEY_LOCK:
        key = getattr(controller, "_recheck_gateway_signing_key", None)
        if not isinstance(key, (bytes, bytearray)) or len(key) < 32:
            key = secrets.token_bytes(32)
            setattr(controller, "_recheck_gateway_signing_key", key)
        return bytes(key)


def _sign_payload(payload_b64: str, signing_key: bytes) -> str:
    mac = hmac.new(signing_key, payload_b64.encode("ascii"), hashlib.sha256).digest()
    return _b64encode(mac)


def encode_signed_identity(identity: "GatewayIdentity", signing_key: bytes) -> str:
    """Encode a gateway identity into an HMAC-SHA256 authenticated token."""

    payload_b64 = _b64encode(canonical_json_str(identity.to_dict()).encode("utf-8"))
    signature = _sign_payload(payload_b64, signing_key)
    return f"{payload_b64}.{signature}"


def sign_gateway_identity(controller: Any, identity: "GatewayIdentity") -> str:
    """Sign a gateway identity with the controller-scoped server secret."""

    return encode_signed_identity(identity, _gateway_signing_key(controller))


def _parse_evidence_version(tool_payload: Mapping[str, Any]) -> tuple[int, str | None]:
    """Resolve the positive integer Evidence.version for a tool response."""

    raw = tool_payload.get("version")
    status = str(tool_payload.get("status", "ok"))
    if raw is None:
        if status != "ok":
            return 1, (
                "report unavailable (payload version is None); Evidence.version recorded as 1 "
                "with validity_status='unavailable'"
            )
        raise ProtocolError(
            ProtocolErrorCode.INVALID_VALUE,
            "available tool report payload is missing a version",
        )
    if isinstance(raw, bool):
        raise ProtocolError(ProtocolErrorCode.INVALID_VALUE, "tool report version must not be boolean")
    if isinstance(raw, int):
        if raw >= 1:
            return raw, None
        raise ProtocolError(ProtocolErrorCode.INVALID_VALUE, "tool report version must be a positive integer")
    if isinstance(raw, str):
        match = re.fullmatch(r"[vV]?(\d+)", raw.strip())
        if match:
            parsed = int(match.group(1))
            if parsed >= 1:
                return parsed, None
    raise ProtocolError(
        ProtocolErrorCode.INVALID_VALUE,
        f"cannot parse positive integer version from tool report version {raw!r}",
        details={"version": raw if isinstance(raw, (str, int)) else type(raw).__name__},
    )

_STALE_CODES = {
    ProtocolErrorCode.EPOCH_STALE,
    ProtocolErrorCode.LEASE_NOT_HELD,
    ProtocolErrorCode.LEASE_EXPIRED,
}


def _b64encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _b64decode(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


@dataclass(frozen=True)
class GatewayIdentity:
    """Capability token presented by a harness/segment to the loopback gateway."""

    experiment_id: str
    branch_id: str
    episode_id: str
    epoch: int
    session_id: str
    actor: str
    lease_token: str
    observation_scope: str = "full"
    external: bool = False

    def __post_init__(self) -> None:
        for name in ("experiment_id", "branch_id", "episode_id", "session_id", "actor", "lease_token"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ProtocolError(
                    ProtocolErrorCode.INVALID_VALUE,
                    f"gateway identity {name} must be a non-empty string",
                )
        if isinstance(self.epoch, bool) or not isinstance(self.epoch, int) or self.epoch < 0:
            raise ProtocolError(ProtocolErrorCode.INVALID_VALUE, "gateway identity epoch must be a non-negative integer")
        if self.observation_scope not in ("full", "partial"):
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                "gateway identity observation_scope must be 'full' or 'partial'",
            )
        if self.external and self.observation_scope != "partial":
            raise ProtocolError(
                ProtocolErrorCode.OBSERVATION_SCOPE_FORBIDDEN,
                "External free sessions must have observation_scope='partial'; claiming 'full' is forbidden",
                details={"external": True, "observation_scope": self.observation_scope},
            )

    @property
    def scope(self) -> tuple[str, str, str]:
        return (self.experiment_id, self.branch_id, self.episode_id)

    def summary(self) -> dict[str, Any]:
        """Redacted identity summary (never includes the lease token)."""

        token_fp = canonical_hash({"lease_token": self.lease_token})[:24]
        return {
            "experiment_id": self.experiment_id,
            "branch_id": self.branch_id,
            "episode_id": self.episode_id,
            "epoch": self.epoch,
            "session_id": self.session_id,
            "actor": self.actor,
            "observation_scope": self.observation_scope,
            "external": self.external,
            "lease_token_fingerprint": token_fp,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": IDENTITY_SCHEMA,
            "experiment_id": self.experiment_id,
            "branch_id": self.branch_id,
            "episode_id": self.episode_id,
            "epoch": self.epoch,
            "session_id": self.session_id,
            "actor": self.actor,
            "lease_token": self.lease_token,
            "observation_scope": self.observation_scope,
            "external": self.external,
        }

    def encode(self, signing_key: bytes | None = None) -> str:
        """Serialize this identity as a server-signed gateway token.

        Unsigned client-serialized identities are never accepted by the
        controlled gateway; callers must use :meth:`ControlEnforcedGateway.issue_token`
        or pass the server-side signing key explicitly.
        """

        if signing_key is None:
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                "gateway identity tokens must be issued and signed by the controlled gateway",
                details={"reason": "server_signed_token_required"},
            )
        return encode_signed_identity(self, signing_key)

    @staticmethod
    def _parse_untrusted_payload(text: str) -> dict[str, Any]:
        """Parse token payload without trusting it (used for diagnostics only)."""

        value = text.strip()
        parts = value.split(".")
        if len(parts) == 2:
            value = parts[0]
        raw_bytes = _b64decode(value)
        payload = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("payload is not an object")
        return payload

    @classmethod
    def decode(cls, token: str | Mapping[str, Any]) -> "GatewayIdentity":
        """Structurally decode a token payload; signature verification is done by the gateway."""

        if isinstance(token, str):
            try:
                payload = cls._parse_untrusted_payload(token)
            except Exception as exc:
                raise ProtocolError(
                    ProtocolErrorCode.INVALID_VALUE,
                    "gateway identity token is malformed",
                    details={"reason": type(exc).__name__},
                ) from exc
        elif isinstance(token, Mapping):
            payload = dict(token)
        else:
            raise ProtocolError(ProtocolErrorCode.INVALID_VALUE, "gateway identity token must be a string")
        if not isinstance(payload, dict):
            raise ProtocolError(ProtocolErrorCode.INVALID_VALUE, "gateway identity payload must be an object")
        allowed = {
            "schema_version",
            "experiment_id",
            "branch_id",
            "episode_id",
            "epoch",
            "session_id",
            "actor",
            "lease_token",
            "observation_scope",
            "external",
        }
        unknown = sorted(set(payload) - allowed)
        if unknown:
            raise ProtocolError(
                ProtocolErrorCode.UNKNOWN_FIELD,
                "gateway identity contains unknown fields",
                details={"unknown_fields": unknown},
            )
        schema = payload.get("schema_version", IDENTITY_SCHEMA)
        if schema != IDENTITY_SCHEMA:
            raise ProtocolError(ProtocolErrorCode.INVALID_SCHEMA_VERSION, "unsupported gateway identity schema_version")
        try:
            external = payload.get("external", False)
            if not isinstance(external, bool):
                raise ValueError("external must be bool")
            return cls(
                experiment_id=payload["experiment_id"],
                branch_id=payload["branch_id"],
                episode_id=payload["episode_id"],
                epoch=payload["epoch"],
                session_id=payload["session_id"],
                actor=payload["actor"],
                lease_token=payload["lease_token"],
                observation_scope=payload.get("observation_scope", "full"),
                external=external,
            )
        except KeyError as exc:
            raise ProtocolError(
                ProtocolErrorCode.MISSING_REQUIRED_FIELD,
                f"gateway identity missing field {exc.args[0]!r}",
            ) from exc
        except ProtocolError:
            raise
        except Exception as exc:
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                f"gateway identity is invalid: {exc}",
            ) from exc


class ControlEnforcedGateway:
    """Server-side gateway enforcing lease/epoch, budget, receipts and observations."""

    def __init__(
        self,
        controller: ControlController,
        scenario: MaterialsScenario,
        *,
        stage2_released: bool | Callable[[], bool] = True,
        expected_scope: tuple[str, str, str] | None = None,
        tool_cost: int = 1,
        external_allowed: bool = True,
    ) -> None:
        self.controller = controller
        self.scenario = scenario
        self._stage2_released = stage2_released
        self.expected_scope = expected_scope
        self.tool_cost = int(tool_cost)
        self.external_allowed = bool(external_allowed)
        self.audit_log: list[dict[str, Any]] = []
        self._lock = threading.RLock()
        self._signing_key = _gateway_signing_key(controller)

    def issue_token(self, identity: GatewayIdentity | Mapping[str, Any]) -> str:
        """Sign an identity for this gateway; clients can never mint/modify claims."""

        if isinstance(identity, Mapping):
            identity = GatewayIdentity.decode(identity)
        if not isinstance(identity, GatewayIdentity):
            raise ProtocolError(ProtocolErrorCode.INVALID_VALUE, "identity must be a GatewayIdentity")
        self._check_scope_against_controller(identity, None)
        return encode_signed_identity(identity, self._signing_key)

    def _controller_declared_scope(self, harness: str | None) -> str | None:
        if not harness:
            return None
        try:
            caps = self.controller.registry.capabilities(harness)
        except ProtocolError:
            return None
        return getattr(caps, "observation_scope", None)

    def _check_scope_against_controller(self, identity: GatewayIdentity, harness: str | None) -> None:
        declared = self._controller_declared_scope(harness)
        if declared == "partial" and identity.observation_scope != "partial":
            raise ProtocolError(
                ProtocolErrorCode.OBSERVATION_SCOPE_FORBIDDEN,
                "Capability is declared observation_scope='partial'; a 'full' gateway identity is forbidden",
                details={
                    "declared_observation_scope": declared,
                    "requested_observation_scope": identity.observation_scope,
                    "harness": harness,
                    "identity": identity.summary(),
                },
            )
        if identity.external and identity.observation_scope != "partial":
            raise ProtocolError(
                ProtocolErrorCode.OBSERVATION_SCOPE_FORBIDDEN,
                "External free sessions must have observation_scope='partial'",
                details={"identity": identity.summary()},
            )

    def _verify_token(self, identity_token: str | Mapping[str, Any]) -> GatewayIdentity:
        """Verify server-side token integrity; rejects unsigned or tampered tokens."""

        if isinstance(identity_token, Mapping):
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                "gateway identity must be a server-signed token string",
                details={"reason": "unsigned_identity_rejected"},
            )
        if not isinstance(identity_token, str) or not identity_token.strip():
            raise ProtocolError(ProtocolErrorCode.INVALID_VALUE, "gateway identity token is missing")
        raw = identity_token.strip()
        parts = raw.split(".")
        if len(parts) != 2:
            # Legacy/forged unsigned payload: still surface an explicit scope violation when applicable.
            try:
                untrusted = GatewayIdentity._parse_untrusted_payload(raw)
            except Exception:
                untrusted = None
            if isinstance(untrusted, dict):
                declared_scope = untrusted.get("observation_scope", "full")
                if untrusted.get("external") is True and declared_scope != "partial":
                    raise ProtocolError(
                        ProtocolErrorCode.OBSERVATION_SCOPE_FORBIDDEN,
                        "External free sessions must have observation_scope='partial'; claiming 'full' is forbidden",
                        details={"reason": "unsigned_external_full_token_rejected"},
                    )
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                "gateway identity token is not a server-signed token",
                details={"reason": "unsigned_or_malformed_token"},
            )
        payload_b64, signature_b64 = parts
        try:
            payload = json.loads(_b64decode(payload_b64).decode("utf-8"))
        except Exception as exc:
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                "gateway identity token payload is malformed",
                details={"reason": type(exc).__name__},
            ) from exc
        if not isinstance(payload, dict):
            raise ProtocolError(ProtocolErrorCode.INVALID_VALUE, "gateway identity payload must be an object")
        # Explicit scope refusal even for tampered-but-well-shaped claims.
        if payload.get("external") is True and payload.get("observation_scope", "full") != "partial":
            raise ProtocolError(
                ProtocolErrorCode.OBSERVATION_SCOPE_FORBIDDEN,
                "External free sessions must have observation_scope='partial'; claiming 'full' is forbidden",
                details={"reason": "external_full_token_rejected"},
            )
        expected_sig = _sign_payload(payload_b64, self._signing_key)
        if not hmac.compare_digest(signature_b64, expected_sig):
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                "gateway identity token signature verification failed",
                details={"reason": "invalid_token_signature"},
            )
        return GatewayIdentity.decode(payload)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _stage_ready(self) -> bool:
        value = self._stage2_released
        return bool(value() if callable(value) else value)

    def _now_str(self) -> str:
        return format_utc_rfc3339(self.controller.ledger._now())

    def _audit(
        self,
        *,
        ok: bool,
        identity: GatewayIdentity | None,
        action: str,
        instrument_id: Any,
        error_code: str | None = None,
        reason: str | None = None,
        operation_id: str | None = None,
        receipt_id: str | None = None,
        observation_event_seq: int | None = None,
        budget_remaining: int | None = None,
    ) -> None:
        entry: dict[str, Any] = {
            "timestamp": self._now_str(),
            "ok": bool(ok),
            "action": action,
            "instrument_id": instrument_id if isinstance(instrument_id, str) else None,
            "identity": identity.summary() if identity is not None else None,
            "error_code": error_code,
            "reason": reason,
            "operation_id": operation_id,
            "receipt_id": receipt_id,
            "observation_event_seq": observation_event_seq,
            "budget_remaining": budget_remaining,
        }
        self.audit_log.append(entry)

    def _stale_error(
        self,
        identity: GatewayIdentity | None,
        *,
        reason: str,
        underlying: ProtocolError | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> ProtocolError:
        details: dict[str, Any] = {
            "reason": reason,
            "identity": identity.summary() if identity is not None else None,
        }
        if underlying is not None:
            details["underlying_error_code"] = underlying.code.value
            details["underlying_message"] = underlying.message
        if extra:
            details.update(dict(extra))
        return ProtocolError(
            ProtocolErrorCode.LEASE_STALE_EPOCH,
            f"Controlled gateway rejected stale lease/epoch: {reason}",
            details=details,
        )

    def _validate_identity(self, identity: GatewayIdentity) -> ActorSession:
        """Read-only lease/epoch/session check; raises LEASE_STALE_EPOCH."""

        if not identity.external and identity.observation_scope not in ("full", "partial"):
            raise ProtocolError(ProtocolErrorCode.INVALID_VALUE, "invalid observation_scope")
        if identity.external and identity.observation_scope != "partial":
            raise ProtocolError(
                ProtocolErrorCode.OBSERVATION_SCOPE_FORBIDDEN,
                "External free sessions must be observed as partial",
                details={"identity": identity.summary()},
            )
        if self.expected_scope is not None and identity.scope != self.expected_scope:
            raise self._stale_error(
                identity,
                reason="scope_mismatch",
                extra={"expected_scope": list(self.expected_scope)},
            )
        scope = identity.scope
        ledger = self.controller.ledger
        with ledger._read_tx() as conn:
            raw_row = self.controller.store._get_scope_conn(conn, scope)
            if raw_row is None:
                raise self._stale_error(identity, reason="scope_not_initialized")
            row = self.controller.store._decode_scope(raw_row)
            lease_row = self.controller._lease_row_conn(conn, scope)
            now = float(ledger._clock())
            if row["paused"]:
                raise self._stale_error(identity, reason="scope_paused")
            if lease_row is None:
                raise self._stale_error(identity, reason="no_lease")
            if int(lease_row["revoked"]) != 0:
                raise self._stale_error(identity, reason="lease_revoked")
            if now >= float(lease_row["expires_at"]):
                raise self._stale_error(identity, reason="lease_expired")
            if lease_row["owner"] != identity.actor:
                raise self._stale_error(
                    identity,
                    reason="actor_not_active_writer",
                    extra={"active_actor": lease_row["owner"]},
                )
            if int(lease_row["epoch"]) != identity.epoch:
                raise self._stale_error(
                    identity,
                    reason="epoch_mismatch",
                    extra={"active_epoch": int(lease_row["epoch"])},
                )
            if lease_row["token"] != identity.lease_token:
                raise self._stale_error(identity, reason="lease_token_mismatch")
            if row["session_id"] != identity.session_id:
                raise self._stale_error(
                    identity,
                    reason="session_mismatch",
                    extra={"active_session_id": row["session_id"]},
                )
        try:
            session = self.controller.actor_session(scope, identity.actor)
        except ProtocolError as exc:
            if exc.code in _STALE_CODES or exc.code == ProtocolErrorCode.CONTROL_INVALID_STATE:
                raise self._stale_error(identity, reason="actor_session_rejected", underlying=exc) from exc
            raise
        if session.token.token != identity.lease_token or session.token.epoch != identity.epoch:
            raise self._stale_error(identity, reason="actor_session_token_mismatch")
        # Cross-check controller-side declared observation scope for this session/harness.
        self._check_scope_against_controller(identity, session.harness)
        return session

    @staticmethod
    def _map_ledger_error(identity: GatewayIdentity, exc: ProtocolError) -> ProtocolError:
        if exc.code in _STALE_CODES or (
            exc.code == ProtocolErrorCode.CONTROL_INVALID_STATE
            and exc.message.lower().startswith(("scope is paused", "scope is not initialized"))
        ):
            return ProtocolError(
                ProtocolErrorCode.LEASE_STALE_EPOCH,
                f"Controlled gateway rejected stale lease/epoch: {exc.message}",
                details={
                    "reason": "ledger_rejected_stale_token",
                    "underlying_error_code": exc.code.value,
                    "underlying_message": exc.message,
                    "identity": identity.summary(),
                },
            )
        return exc

    # ------------------------------------------------------------------
    # Tool execution
    # ------------------------------------------------------------------

    def call_tool(self, identity_token: str | Mapping[str, Any], action: str, arguments: Mapping[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            identity: GatewayIdentity | None = None
            instrument_id = None
            try:
                identity = self._verify_token(identity_token)
                args = dict(arguments or {})
                if action != TOOL_NAME:
                    raise ProtocolError(
                        ProtocolErrorCode.INVALID_VALUE,
                        f"Unknown controlled gateway action {action!r}",
                        details={"action": action, "supported": [TOOL_NAME]},
                    )
                raw_instrument = args.get("instrument_id")
                if not isinstance(raw_instrument, str) or not raw_instrument.strip():
                    raise ProtocolError(ProtocolErrorCode.INVALID_VALUE, "instrument_id must be a non-empty string")
                instrument_id = raw_instrument.strip()
                if identity.external and not self.external_allowed:
                    raise ProtocolError(
                        ProtocolErrorCode.OBSERVATION_SCOPE_FORBIDDEN,
                        "External sessions are not permitted on this gateway",
                        details={"identity": identity.summary()},
                    )
                if instrument_id not in self.scenario.instrument_ids:
                    raise ProtocolError(
                        ProtocolErrorCode.INVALID_VALUE,
                        f"Unknown instrument {instrument_id!r}",
                        details={"instrument_id": instrument_id},
                    )
                if not self._stage_ready():
                    raise ProtocolError(
                        ProtocolErrorCode.CONTROL_INVALID_STATE,
                        "Stage 2 tool gateway is not released; stage 1 must be sealed first",
                        details={"reason": "stage2_not_released"},
                    )
                session = self._validate_identity(identity)
                operation_id = f"op_gw_{secrets.token_hex(8)}"
                request_payload = {
                    "action": action,
                    "instrument_id": instrument_id,
                    "actor": session.actor,
                    "session_id": session.session_id,
                    "epoch": session.token.epoch,
                    "observation_scope": identity.observation_scope,
                    "external": identity.external,
                }
                try:
                    dispatch = session.dispatch_tool(
                        operation_id,
                        TOOL_NAME,
                        self.tool_cost,
                        payload=request_payload,
                        idempotency_key=f"gateway-dispatch:{session.session_id}:{operation_id}",
                    )
                except ProtocolError as exc:
                    mapped = self._map_ledger_error(identity, exc)
                    self._audit(
                        ok=False,
                        identity=identity,
                        action=action,
                        instrument_id=instrument_id,
                        error_code=mapped.code.value,
                        reason="dispatch_rejected",
                    )
                    raise mapped from exc

                tool_payload = self.scenario.tool_query_payload(instrument_id)
                payload_bytes = canonical_json_str(tool_payload).encode("utf-8")
                digest = canonical_hash(tool_payload)
                payload_ref = self.controller.ledger.objects.ref_for_bytes(payload_bytes)
                try:
                    resolved = session.resolve_operation(
                        operation_id,
                        "applied",
                        output_hash=digest,
                        output_ref=payload_ref.rel_path,
                    )
                except ProtocolError as exc:
                    mapped = self._map_ledger_error(identity, exc)
                    self._audit(
                        ok=False,
                        identity=identity,
                        action=action,
                        instrument_id=instrument_id,
                        error_code=mapped.code.value,
                        reason="resolve_rejected",
                        operation_id=operation_id,
                        receipt_id=dispatch.receipt.receipt_id if dispatch.receipt is not None else None,
                    )
                    raise mapped from exc

                ledger = self.controller.ledger
                now_dt = ledger._now()
                now_str = format_utc_rfc3339(now_dt)
                status = str(tool_payload.get("status", "ok"))
                version = tool_payload.get("version")
                evidence_version, evidence_version_note = _parse_evidence_version(tool_payload)
                batches = list(tool_payload.get("applicable_batches") or [])
                evidence_raw = {
                    "schema_version": "1.0.0",
                    "evidence_id": f"ev_{operation_id}",
                    "source_id": instrument_id,
                    "version": evidence_version,
                    "scope": {
                        "domain": "materials",
                        "instrument_id": instrument_id,
                        "batches": batches,
                        "module_paths": (),
                        "is_complete": status == "ok",
                    },
                    "content_hash": digest,
                    "acquisition_method": "tool_query",
                    "valid_from": now_str,
                    "valid_until": None,
                    "visibility": "active",
                    "validity_status": "valid" if status == "ok" else "unavailable",
                    "artifact_path": payload_ref.rel_path,
                    "created_at": now_str,
                }
                evidence = parse_core_model("Evidence", evidence_raw)
                assert resolved.receipt is not None and resolved.operation is not None
                observation_payload = {
                    "control_action": "gateway_tool_observation",
                    "tool_name": TOOL_NAME,
                    "action": action,
                    "operation_id": operation_id,
                    "receipt_id": resolved.receipt.receipt_id,
                    "instrument_id": instrument_id,
                    "status": status,
                    "version": version,
                    "applicable_batches": batches,
                    "response_digest": digest,
                    "response_ref": payload_ref.rel_path,
                    "cost": self.tool_cost,
                    "budget_remaining": resolved.receipt.budget_remaining,
                    "evidence_id": evidence_raw["evidence_id"],
                    "evidence_version": evidence_version,
                    "evidence_version_note": evidence_version_note,
                    "evidence": evidence.to_canonical_dict(),
                    "observation_scope": identity.observation_scope,
                    "external": identity.external,
                    "actor": session.actor,
                    "harness": session.harness,
                    "epoch": session.token.epoch,
                    "session_id": session.session_id,
                    "observed_at": now_str,
                    "request": request_payload,
                }
                try:
                    with ledger._write_tx() as conn:
                        self.controller._check_active_scope_conn(conn, session)
                        current_version = ledger._get_version(conn, session.scope)
                        commit = ledger._append_control_event_in_tx(
                            conn,
                            session.scope,
                            actor=session.actor,
                            epoch=session.token.epoch,
                            kind="observation_recorded",
                            idempotency_key=f"gateway-observation:{operation_id}",
                            payload=observation_payload,
                            expected_version=current_version,
                            object_payloads=(payload_bytes,),
                            now=now_dt,
                        )
                except ProtocolError as exc:
                    mapped = self._map_ledger_error(identity, exc)
                    self._audit(
                        ok=False,
                        identity=identity,
                        action=action,
                        instrument_id=instrument_id,
                        error_code=mapped.code.value,
                        reason="observation_rejected",
                        operation_id=operation_id,
                        receipt_id=resolved.receipt.receipt_id,
                    )
                    raise mapped from exc
                response = {
                    "ok": True,
                    "action": action,
                    "instrument_id": instrument_id,
                    "status": status,
                    "version": version,
                    "applicable_batches": batches,
                    "report": tool_payload.get("report"),
                    "payload": tool_payload,
                    "operation_id": operation_id,
                    "receipt_id": resolved.receipt.receipt_id,
                    "receipt": resolved.receipt.to_canonical_dict(),
                    "evidence_id": evidence_raw["evidence_id"],
                    "evidence_version": evidence_version,
                    "evidence_version_note": evidence_version_note,
                    "evidence": evidence.to_canonical_dict(),
                    "observation_event_id": commit.event.event_id,
                    "observation_event_seq": commit.event.seq,
                    "response_digest": digest,
                    "budget_remaining": resolved.receipt.budget_remaining,
                    "observation_scope": identity.observation_scope,
                    "external": identity.external,
                }
                self._audit(
                    ok=True,
                    identity=identity,
                    action=action,
                    instrument_id=instrument_id,
                    operation_id=operation_id,
                    receipt_id=resolved.receipt.receipt_id,
                    observation_event_seq=commit.event.seq,
                    budget_remaining=resolved.receipt.budget_remaining,
                )
                return response
            except ProtocolError as exc:
                if not self.audit_log or self.audit_log[-1].get("timestamp") is None:
                    self._audit(
                        ok=False,
                        identity=identity,
                        action=action,
                        instrument_id=instrument_id,
                        error_code=exc.code.value,
                        reason="request_rejected",
                    )
                elif not (
                    self.audit_log[-1].get("error_code") == exc.code.value
                    and self.audit_log[-1].get("reason") in ("dispatch_rejected", "resolve_rejected", "observation_rejected")
                ):
                    self._audit(
                        ok=False,
                        identity=identity,
                        action=action,
                        instrument_id=instrument_id,
                        error_code=exc.code.value,
                        reason="request_rejected",
                    )
                raise


class _GatewayHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class GatewayServer:
    """Loopback HTTP server exposing :class:`ControlEnforcedGateway`."""

    def __init__(self, gateway: ControlEnforcedGateway, *, host: str = "127.0.0.1", port: int = 0) -> None:
        self.gateway = gateway
        self.host = host
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, status: int, payload: Mapping[str, Any]) -> None:
                body = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/health":
                    self._send_json(200, {"ok": True, "service": "recheck-controlled-gateway"})
                else:
                    self._send_json(404, {"ok": False, "error_code": "RECHECK_E_NOT_FOUND"})

            def do_POST(self) -> None:  # noqa: N802
                if self.path not in ("/v1/tools/call", "/v1/tool"):
                    self._send_json(404, {"ok": False, "error_code": "RECHECK_E_NOT_FOUND"})
                    return
                token = self.headers.get("X-Recheck-Identity", "")
                if not token:
                    auth = self.headers.get("Authorization", "")
                    if auth.lower().startswith("bearer "):
                        token = auth[7:].strip()
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    length = 0
                if length <= 0 or length > 1_000_000:
                    self._send_json(400, {"ok": False, "error_code": ProtocolErrorCode.INVALID_VALUE.value})
                    return
                try:
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                except Exception:
                    self._send_json(400, {"ok": False, "error_code": ProtocolErrorCode.INVALID_VALUE.value})
                    return
                if not isinstance(body, dict):
                    self._send_json(400, {"ok": False, "error_code": ProtocolErrorCode.INVALID_VALUE.value})
                    return
                action = body.get("action", "")
                arguments = body.get("arguments")
                if not isinstance(arguments, dict):
                    arguments = {}
                try:
                    response = outer.gateway.call_tool(token, str(action), arguments)
                    self._send_json(200, response)
                except ProtocolError as exc:
                    status = 400
                    if exc.code in (
                        ProtocolErrorCode.LEASE_STALE_EPOCH,
                        ProtocolErrorCode.CONTROL_INVALID_STATE,
                        ProtocolErrorCode.EPOCH_STALE,
                        ProtocolErrorCode.LEASE_NOT_HELD,
                        ProtocolErrorCode.LEASE_EXPIRED,
                    ):
                        status = 409
                    elif exc.code == ProtocolErrorCode.BUDGET_EXCEEDED:
                        status = 402
                    elif exc.code == ProtocolErrorCode.OBSERVATION_SCOPE_FORBIDDEN:
                        status = 403
                    payload = {"ok": False, **exc.to_dict()}
                    self._send_json(status, payload)
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error_code": ProtocolErrorCode.INVALID_VALUE.value, "reason": type(exc).__name__})

        self._httpd = _GatewayHTTPServer((host, port), Handler)
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> "GatewayServer":
        if self._thread is not None:
            return self
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="recheck-gateway", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._thread is not None:
            self._httpd.shutdown()
            self._thread.join(timeout=5.0)
            self._thread = None
        self._httpd.server_close()

    def __enter__(self) -> "GatewayServer":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def start_gateway(gateway: ControlEnforcedGateway, *, host: str = "127.0.0.1", port: int = 0) -> GatewayServer:
    return GatewayServer(gateway, host=host, port=port).start()
