"""Lease and epoch value types for the Recheck core ledger."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from recheck.protocol.errors import ProtocolError, ProtocolErrorCode


def _validate_scope_field(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProtocolError(
            ProtocolErrorCode.INVALID_VALUE,
            f"Lease field {name} must be a non-empty string",
            details={"field": name},
        )
    return value


@dataclass(frozen=True)
class LeaseToken:
    """Capability token presented on every mutating ledger call."""

    experiment_id: str
    branch_id: str
    episode_id: str
    owner: str
    token: str
    epoch: int

    def __post_init__(self) -> None:
        for name in ("experiment_id", "branch_id", "episode_id", "owner", "token"):
            _validate_scope_field(getattr(self, name), name)
        if isinstance(self.epoch, bool) or not isinstance(self.epoch, int) or self.epoch < 0:
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                "Lease epoch must be a non-negative integer",
                details={"field": "epoch"},
            )

    @property
    def scope(self) -> tuple[str, str, str]:
        return (self.experiment_id, self.branch_id, self.episode_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "branch_id": self.branch_id,
            "episode_id": self.episode_id,
            "owner": self.owner,
            "token": self.token,
            "epoch": self.epoch,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> LeaseToken:
        if not isinstance(raw, dict):
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                "LeaseToken payload must be a JSON object",
            )
        allowed = {"experiment_id", "branch_id", "episode_id", "owner", "token", "epoch"}
        unknown = set(raw) - allowed
        if unknown:
            raise ProtocolError(
                ProtocolErrorCode.UNKNOWN_FIELD,
                f"Unknown LeaseToken field(s): {sorted(unknown)}",
                details={"unknown_fields": sorted(unknown)},
            )
        missing = allowed - set(raw)
        if missing:
            raise ProtocolError(
                ProtocolErrorCode.MISSING_REQUIRED_FIELD,
                f"Missing LeaseToken field(s): {sorted(missing)}",
                details={"missing_fields": sorted(missing)},
            )
        return cls(
            experiment_id=raw["experiment_id"],
            branch_id=raw["branch_id"],
            episode_id=raw["episode_id"],
            owner=raw["owner"],
            token=raw["token"],
            epoch=raw["epoch"],
        )


@dataclass(frozen=True)
class Lease:
    """Active lease row including expiry metadata."""

    experiment_id: str
    branch_id: str
    episode_id: str
    owner: str
    token: str
    epoch: int
    acquired_at: float
    expires_at: float

    @property
    def scope(self) -> tuple[str, str, str]:
        return (self.experiment_id, self.branch_id, self.episode_id)

    def to_token(self) -> LeaseToken:
        return LeaseToken(
            experiment_id=self.experiment_id,
            branch_id=self.branch_id,
            episode_id=self.episode_id,
            owner=self.owner,
            token=self.token,
            epoch=self.epoch,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "branch_id": self.branch_id,
            "episode_id": self.episode_id,
            "owner": self.owner,
            "token": self.token,
            "epoch": self.epoch,
            "acquired_at": self.acquired_at,
            "expires_at": self.expires_at,
        }
