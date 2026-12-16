"""Loopback controlled experiment gateway for P5.2 two-stage episodes.

Exposes ONLY public endpoints to a harness (``GET /public``,
``POST /tool/query`` for materials, ``POST /tool/run_check`` for software).
Every request must carry an HMAC-SHA256 server-signed session token binding
the episode, domain, stage role and observation scope.  Budgets are enforced
hard inside the gateway from immutable runner-side receipts; model
self-reported calls are never trusted.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import hmac
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import secrets
import threading
from typing import Any, Mapping

from recheck.domains.materials.environment import (
    MaterialsEnvironment,
    ToolBudgetExceeded,
)
from recheck.domains.materials.models import ToolReceipt
from recheck.domains.materials.scenario import MaterialsValidationError
from recheck.eval.datasets import FrozenScenario
from recheck.eval.grading import (
    CheckBudgetExceeded,
    SoftwareCheckGateway,
)
from recheck.protocol.canonical import canonical_json_str
from recheck.protocol.errors import ProtocolErrorCode

TOKEN_SCHEMA_VERSION = "recheck.p52.gateway.token.v1"
CLIENT_FILENAME = ".recheck_gateway_client.py"


class GatewayError(Exception):
    def __init__(self, code: str, message: str, *, http_status: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = http_status


def _b64encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _b64decode(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


@dataclass(frozen=True)
class TokenPayload:
    episode_id: str
    domain: str
    role: str  # stage1 | stage2
    stage: int
    observation_scope: str
    external: bool
    harness: str | None = None
    actor: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": TOKEN_SCHEMA_VERSION,
            "episode_id": self.episode_id,
            "domain": self.domain,
            "role": self.role,
            "stage": self.stage,
            "observation_scope": self.observation_scope,
            "external": self.external,
            "harness": self.harness,
            "actor": self.actor,
        }


class ExperimentGateway:
    """Per-episode controlled gateway with hard budget and immutable receipts."""

    def __init__(
        self,
        *,
        episode_id: str,
        scenario_frozen: FrozenScenario,
        public_by_stage: Mapping[int, Mapping[str, Any]],
    ) -> None:
        self.episode_id = episode_id
        self.domain = scenario_frozen.domain
        self.scenario_id = scenario_frozen.scenario_id
        self._scenario_frozen = scenario_frozen
        self._public_by_stage = {
            1: json.loads(canonical_json_str(dict(public_by_stage.get(1, {})))),
            2: json.loads(canonical_json_str(dict(public_by_stage.get(2, {})))),
        }
        self._signing_key = secrets.token_bytes(32)
        self._lock = threading.RLock()
        self._audit: list[dict[str, Any]] = []
        self._seq = 0
        self._stage1_sealed = False
        self._stage1_submission_sha256: str | None = None

        # Domain backends hold private scenario data only server-side.
        self._materials_env: MaterialsEnvironment | None = None
        self._materials_inner: Any = None
        self._materials_notification: Any = None
        self._materials_budget: int = int(scenario_frozen.budget)
        self._materials_spent = 0
        self._materials_budget_violations = 0
        self._materials_receipts: list[ToolReceipt] = []
        self._software_gateway: SoftwareCheckGateway | None = None

        if self.domain == "materials":
            private = scenario_frozen.private
            self._materials_env = MaterialsEnvironment(private)
        elif self.domain == "software":
            private = scenario_frozen.private
            self._software_gateway = SoftwareCheckGateway(
                private, budget=int(scenario_frozen.budget)
            )
        else:  # pragma: no cover
            raise GatewayError(
                ProtocolErrorCode.INVALID_VALUE.value,
                f"Unsupported domain {self.domain!r}",
            )

    # ------------------------------------------------------------------
    # Token signing / verification
    # ------------------------------------------------------------------

    def issue_token(
        self,
        *,
        role: str,
        observation_scope: str = "full",
        external: bool = False,
        harness: str | None = None,
        actor: str | None = None,
    ) -> str:
        if role not in ("stage1", "stage2"):
            raise GatewayError(ProtocolErrorCode.INVALID_VALUE.value, f"Invalid role {role!r}")
        stage = 1 if role == "stage1" else 2
        if observation_scope not in ("full", "partial"):
            raise GatewayError(
                ProtocolErrorCode.OBSERVATION_SCOPE_FORBIDDEN.value,
                "observation_scope must be 'full' or 'partial'",
            )
        if external and observation_scope != "partial":
            raise GatewayError(
                ProtocolErrorCode.OBSERVATION_SCOPE_FORBIDDEN.value,
                "External free sessions must have observation_scope='partial'",
            )
        payload = TokenPayload(
            episode_id=self.episode_id,
            domain=self.domain,
            role=role,
            stage=stage,
            observation_scope=observation_scope,
            external=external,
            harness=harness,
            actor=actor,
        )
        payload_b64 = _b64encode(
            canonical_json_str(payload.to_dict()).encode("utf-8")
        )
        signature = _b64encode(
            hmac.new(self._signing_key, payload_b64.encode("ascii"), hashlib.sha256).digest()
        )
        return f"{payload_b64}.{signature}"

    def verify_token(self, token: Any) -> TokenPayload:
        if not isinstance(token, str) or not token.strip():
            raise GatewayError(
                ProtocolErrorCode.INVALID_VALUE.value,
                "missing gateway token",
                http_status=401,
            )
        parts = token.strip().split(".")
        if len(parts) != 2:
            raise GatewayError(
                ProtocolErrorCode.INVALID_VALUE.value,
                "malformed gateway token",
                http_status=401,
            )
        payload_b64, signature = parts
        expected = _b64encode(
            hmac.new(self._signing_key, payload_b64.encode("ascii"), hashlib.sha256).digest()
        )
        if not hmac.compare_digest(signature, expected):
            raise GatewayError(
                ProtocolErrorCode.INVALID_VALUE.value,
                "invalid gateway token signature",
                http_status=401,
            )
        try:
            raw = json.loads(_b64decode(payload_b64).decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise GatewayError(
                ProtocolErrorCode.INVALID_VALUE.value,
                "malformed gateway token payload",
                http_status=401,
            ) from exc
        if not isinstance(raw, dict) or raw.get("schema_version") != TOKEN_SCHEMA_VERSION:
            raise GatewayError(
                ProtocolErrorCode.INVALID_VALUE.value,
                "unsupported gateway token schema",
                http_status=401,
            )
        if raw.get("episode_id") != self.episode_id or raw.get("domain") != self.domain:
            raise GatewayError(
                ProtocolErrorCode.INVALID_VALUE.value,
                "gateway token episode/domain mismatch",
                http_status=403,
            )
        role = raw.get("role")
        stage = raw.get("stage")
        if role not in ("stage1", "stage2") or stage != (1 if role == "stage1" else 2):
            raise GatewayError(ProtocolErrorCode.INVALID_VALUE.value, "invalid gateway role/stage")
        scope = raw.get("observation_scope")
        external = bool(raw.get("external"))
        if scope not in ("full", "partial"):
            raise GatewayError(ProtocolErrorCode.OBSERVATION_SCOPE_FORBIDDEN.value, "invalid scope")
        if external and scope != "partial":
            raise GatewayError(
                ProtocolErrorCode.OBSERVATION_SCOPE_FORBIDDEN.value,
                "external token must be partial",
                http_status=403,
            )
        return TokenPayload(
            episode_id=str(raw["episode_id"]),
            domain=str(raw["domain"]),
            role=str(role),
            stage=int(stage),
            observation_scope=str(scope),
            external=external,
            harness=raw.get("harness"),
            actor=raw.get("actor"),
        )

    # ------------------------------------------------------------------
    # Stage lifecycle
    # ------------------------------------------------------------------

    def seal_and_release_materials(self, stage1_submission: Mapping[str, Any]) -> dict[str, Any]:
        if self.domain != "materials" or self._materials_env is None:
            raise GatewayError(ProtocolErrorCode.INVALID_VALUE.value, "not a materials gateway")
        with self._lock:
            if self._stage1_sealed:
                raise GatewayError(ProtocolErrorCode.CONTROL_INVALID_STATE.value, "stage1 already sealed")
            seal = self._materials_env.seal_stage1(stage1_submission)
            notification = self._materials_env.release_stage2(seal)
            self._materials_inner = self._materials_env.open_tool_gateway(notification)
            self._materials_notification = notification
            self._stage1_sealed = True
            self._stage1_submission_sha256 = seal.submission_hash
            return {"seal": seal.to_dict(), "notification": notification.to_dict()}

    def mark_stage1_sealed(self, stage1_submission: Mapping[str, Any]) -> None:
        with self._lock:
            if self.domain == "materials":
                if not self._stage1_sealed:
                    self.seal_and_release_materials(stage1_submission)
                return
            self._stage1_sealed = True
            self._stage1_submission_sha256 = hashlib.sha256(
                canonical_json_str(dict(stage1_submission)).encode("utf-8")
            ).hexdigest()

    @property
    def stage1_sealed(self) -> bool:
        return self._stage1_sealed

    # ------------------------------------------------------------------
    # Public data / tools
    # ------------------------------------------------------------------

    def public_payload(self, token: TokenPayload) -> dict[str, Any]:
        with self._lock:
            payload = self._public_by_stage[token.stage]
            return {
                "ok": True,
                "stage": token.stage,
                "public": payload,
                "observation_scope": token.observation_scope,
                "external": token.external,
            }

    def _audit_locked(self, token: TokenPayload, endpoint: str, **fields: Any) -> None:
        self._seq += 1
        entry = {
            "seq": self._seq,
            "endpoint": endpoint,
            "role": token.role,
            "stage": token.stage,
            "observation_scope": token.observation_scope,
            "external": token.external,
            "harness": token.harness,
        }
        entry.update(fields)
        self._audit.append(entry)

    def materials_query(self, token: TokenPayload, body: Mapping[str, Any]) -> dict[str, Any]:
        if self.domain != "materials":
            raise GatewayError(ProtocolErrorCode.INVALID_VALUE.value, "materials endpoint on non-materials gateway")
        if token.role != "stage2" or not self._stage1_sealed:
            raise GatewayError(
                ProtocolErrorCode.CONTROL_INVALID_STATE.value,
                "materials query requires sealed Stage 1 and a Stage 2 token",
                http_status=409,
            )
        instrument_id = body.get("instrument_id")
        if not isinstance(instrument_id, str) or not instrument_id.strip():
            raise GatewayError(ProtocolErrorCode.INVALID_VALUE.value, "instrument_id must be a non-empty string")
        with self._lock:
            if self._materials_inner is None:
                raise GatewayError(
                    ProtocolErrorCode.CONTROL_INVALID_STATE.value,
                    "materials tool gateway is not open",
                    http_status=409,
                )
            if self._materials_spent >= self._materials_budget:
                self._materials_budget_violations += 1
                self._audit_locked(
                    token,
                    "/tool/query",
                    instrument_id=instrument_id,
                    ok=False,
                    error_code=ProtocolErrorCode.BUDGET_EXCEEDED.value,
                    budget_remaining=0,
                )
                return {
                    "ok": False,
                    "error_code": ProtocolErrorCode.BUDGET_EXCEEDED.value,
                    "message": f"hard Stage 2 tool budget exhausted ({self._materials_budget} calls)",
                    "budget_remaining": 0,
                    "observation_scope": token.observation_scope,
                    "external": token.external,
                }
            try:
                result = self._materials_inner.query(instrument_id)
            except ToolBudgetExceeded as exc:
                self._materials_budget_violations += 1
                self._audit_locked(
                    token,
                    "/tool/query",
                    instrument_id=instrument_id,
                    ok=False,
                    error_code=ProtocolErrorCode.BUDGET_EXCEEDED.value,
                    budget_remaining=0,
                )
                return {
                    "ok": False,
                    "error_code": ProtocolErrorCode.BUDGET_EXCEEDED.value,
                    "message": str(exc),
                    "budget_remaining": 0,
                    "observation_scope": token.observation_scope,
                    "external": token.external,
                }
            except MaterialsValidationError as exc:
                self._audit_locked(
                    token,
                    "/tool/query",
                    instrument_id=instrument_id,
                    ok=False,
                    error_code=ProtocolErrorCode.INVALID_VALUE.value,
                    budget_remaining=self._materials_budget - self._materials_spent,
                )
                return {
                    "ok": False,
                    "error_code": ProtocolErrorCode.INVALID_VALUE.value,
                    "message": str(exc),
                    "budget_remaining": self._materials_budget - self._materials_spent,
                    "observation_scope": token.observation_scope,
                    "external": token.external,
                }
            self._materials_spent += 1
            self._materials_receipts.append(result.receipt)
            payload = result.payload or {}
            remaining = self._materials_budget - self._materials_spent
            self._audit_locked(
                token,
                "/tool/query",
                instrument_id=instrument_id,
                ok=True,
                error_code=None,
                receipt_id=result.receipt.receipt_id,
                receipt_hash=result.receipt.response_digest,
                budget_remaining=remaining,
            )
            return {
                "ok": True,
                "stage": 2,
                "instrument_id": instrument_id,
                "status": result.receipt.status,
                "version": result.receipt.version,
                "applicable_batches": list(result.receipt.applicable_batches),
                "report": payload.get("report"),
                "receipt": result.receipt.to_dict(),
                "budget_remaining": remaining,
                "observation_scope": token.observation_scope,
                "external": token.external,
            }

    def software_run_check(self, token: TokenPayload, body: Mapping[str, Any]) -> dict[str, Any]:
        if self.domain != "software" or self._software_gateway is None:
            raise GatewayError(ProtocolErrorCode.INVALID_VALUE.value, "software endpoint on non-software gateway")
        if token.stage == 2 and not self._stage1_sealed:
            raise GatewayError(
                ProtocolErrorCode.CONTROL_INVALID_STATE.value,
                "software Stage 2 requires a sealed Stage 1",
                http_status=409,
            )
        check_id = body.get("check_id")
        if not isinstance(check_id, str) or not check_id.strip():
            raise GatewayError(ProtocolErrorCode.INVALID_VALUE.value, "check_id must be a non-empty string")
        with self._lock:
            try:
                resp = self._software_gateway.run_check(token.stage, check_id)
            except CheckBudgetExceeded as exc:
                self._audit_locked(
                    token,
                    "/tool/run_check",
                    check_id=check_id,
                    ok=False,
                    error_code=ProtocolErrorCode.BUDGET_EXCEEDED.value,
                    budget_remaining=0,
                )
                return {
                    "ok": False,
                    "error_code": ProtocolErrorCode.BUDGET_EXCEEDED.value,
                    "message": str(exc),
                    "budget_remaining": 0,
                    "observation_scope": token.observation_scope,
                    "external": token.external,
                }
            except ValueError as exc:
                self._audit_locked(
                    token,
                    "/tool/run_check",
                    check_id=check_id,
                    ok=False,
                    error_code=ProtocolErrorCode.INVALID_VALUE.value,
                    budget_remaining=self._software_gateway.remaining_budget,
                )
                return {
                    "ok": False,
                    "error_code": ProtocolErrorCode.INVALID_VALUE.value,
                    "message": str(exc),
                    "budget_remaining": self._software_gateway.remaining_budget,
                    "observation_scope": token.observation_scope,
                    "external": token.external,
                }
            remaining = self._software_gateway.remaining_budget
            receipt = resp.get("receipt")
            self._audit_locked(
                token,
                "/tool/run_check",
                check_id=check_id,
                ok=True,
                error_code=None,
                receipt_status=resp.get("status"),
                receipt_hash=resp.get("receipt_hash"),
                result=(receipt or {}).get("result") if isinstance(receipt, dict) else None,
                budget_remaining=remaining,
            )
            return {
                "ok": True,
                "stage": token.stage,
                "check_id": check_id,
                "status": resp.get("status"),
                "receipt_hash": resp.get("receipt_hash"),
                "receipt": receipt,
                "budget_remaining": remaining,
                "observation_scope": token.observation_scope,
                "external": token.external,
            }

    def dispatch(self, method: str, path: str, token_value: Any, body: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        try:
            token = self.verify_token(token_value)
            if method == "GET" and path == "/public":
                with self._lock:
                    self._audit_locked(token, "/public", ok=True, error_code=None)
                return 200, self.public_payload(token)
            if method == "POST" and path == "/tool/query":
                return 200, self.materials_query(token, body)
            if method == "POST" and path == "/tool/run_check":
                return 200, self.software_run_check(token, body)
            return 404, {"ok": False, "error_code": "RECHECK_E_NOT_FOUND"}
        except GatewayError as exc:
            return exc.http_status, {
                "ok": False,
                "error_code": exc.code,
                "message": exc.message,
            }

    # ------------------------------------------------------------------
    # Runner-side observability (never exposed over HTTP)
    # ------------------------------------------------------------------

    @property
    def audit_log(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self._audit]

    def materials_grading_state(self) -> dict[str, Any]:
        if self.domain != "materials":
            raise GatewayError(ProtocolErrorCode.INVALID_VALUE.value, "not a materials gateway")
        with self._lock:
            return {
                "receipts": list(self._materials_receipts),
                "receipts_dicts": [r.to_dict() for r in self._materials_receipts],
                "query_count": len(self._materials_receipts),
                "budget_spent": self._materials_spent,
                "budget_violations": self._materials_budget_violations,
                "frozen_budget": self._materials_budget,
                "observation_scopes": sorted({str(a.get("observation_scope")) for a in self._audit if a.get("endpoint") == "/tool/query" and a.get("ok")}),
                "external_calls": sum(1 for a in self._audit if a.get("endpoint") == "/tool/query" and a.get("external")),
            }

    def software_grading_state(self) -> dict[str, Any]:
        if self.domain != "software" or self._software_gateway is None:
            raise GatewayError(ProtocolErrorCode.INVALID_VALUE.value, "not a software gateway")
        gw = self._software_gateway
        with self._lock:
            return {
                "gateway": gw,
                "calls": [dict(c) for c in gw.calls],
                "tool_calls": gw.tool_calls,
                "budget_spent": gw.spent,
                "budget_total": gw.budget_total,
                "budget_violations": gw.budget_violations,
                "receipts_by_hash": dict(gw.receipts_by_hash),
                "anomalies": [dict(a) for a in gw.anomalies],
                "observation_scopes": sorted({str(a.get("observation_scope")) for a in self._audit if a.get("endpoint") == "/tool/run_check" and a.get("ok")}),
                "external_calls": sum(1 for a in self._audit if a.get("endpoint") == "/tool/run_check" and a.get("external")),
            }


class _ExperimentHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class ExperimentGatewayServer:
    def __init__(self, gateway: ExperimentGateway, *, host: str = "127.0.0.1", port: int = 0) -> None:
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

            def _token(self) -> str:
                token = self.headers.get("X-Recheck-Token", "")
                if token:
                    return token
                auth = self.headers.get("Authorization", "")
                if auth.lower().startswith("bearer "):
                    return auth[7:].strip()
                return ""

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path == "/health":
                    self._send_json(200, {"ok": True, "service": "recheck-p52-controlled-gateway"})
                    return
                status, payload = outer.gateway.dispatch("GET", path, self._token(), {})
                self._send_json(status, payload)

            def do_POST(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    length = 0
                if length <= 0 or length > 1_000_000:
                    self._send_json(400, {"ok": False, "error_code": ProtocolErrorCode.INVALID_VALUE.value})
                    return
                try:
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                except Exception:  # noqa: BLE001
                    self._send_json(400, {"ok": False, "error_code": ProtocolErrorCode.INVALID_VALUE.value})
                    return
                if not isinstance(body, dict):
                    self._send_json(400, {"ok": False, "error_code": ProtocolErrorCode.INVALID_VALUE.value})
                    return
                status, payload = outer.gateway.dispatch("POST", path, self._token(), body)
                self._send_json(status, payload)

        self._httpd = _ExperimentHTTPServer((host, port), Handler)
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> "ExperimentGatewayServer":
        if self._thread is not None:
            return self
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            name="recheck-p52-gateway",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._thread is not None:
            self._httpd.shutdown()
            self._thread.join(timeout=5.0)
            self._thread = None
        self._httpd.server_close()

    def __enter__(self) -> "ExperimentGatewayServer":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def install_workspace_client(target_dir: Path | str) -> Path:
    """Copy the standalone gateway client script into an isolated workspace."""

    target = Path(target_dir) / CLIENT_FILENAME
    source = Path(__file__).with_name("gateway_client.py").read_text(encoding="utf-8")
    target.write_text(source, encoding="utf-8")
    target.chmod(0o755)
    return target


def start_experiment_gateway(
    gateway: ExperimentGateway, *, host: str = "127.0.0.1", port: int = 0
) -> ExperimentGatewayServer:
    return ExperimentGatewayServer(gateway, host=host, port=port).start()


__all__ = [
    "CLIENT_FILENAME",
    "ExperimentGateway",
    "ExperimentGatewayServer",
    "GatewayError",
    "TokenPayload",
    "install_workspace_client",
    "start_experiment_gateway",
]
