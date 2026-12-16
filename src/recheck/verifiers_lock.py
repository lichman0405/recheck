"""Pinned Verifiers build metadata and wheel verification helpers.

This module intentionally depends only on the Python standard library so that
``import recheck`` and ``recheck doctor`` keep working when ``verifiers`` is not
installed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
from typing import Final

VERIFIERS_LOCKED_COMMIT: Final[str] = "38dedcf463855636bc79bbcc25d0101cf45a6b84"
VERIFIERS_WHEEL_FILENAME: Final[str] = "verifiers-0.5.2.dev29-py3-none-any.whl"
VERIFIERS_WHEEL_SHA256: Final[str] = (
    "182d43c2a183e61c00e229392b5f33935ac90b3038bbd093669597853caae7bf"
)
VERIFIERS_WHEEL_VERSION: Final[str] = "0.5.2.dev29"
VERIFIERS_REPO_NAME: Final[str] = "verifiers"


@dataclass(frozen=True)
class VerifiersLock:
    """Machine-checkable Verifiers lock description."""

    repo: str
    commit: str
    wheel_filename: str
    wheel_sha256: str
    wheel_version: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def verifiers_lock_metadata() -> dict[str, str]:
    """Return the pinned Verifiers commit and wheel digest metadata."""

    return VerifiersLock(
        repo=VERIFIERS_REPO_NAME,
        commit=VERIFIERS_LOCKED_COMMIT,
        wheel_filename=VERIFIERS_WHEEL_FILENAME,
        wheel_sha256=VERIFIERS_WHEEL_SHA256,
        wheel_version=VERIFIERS_WHEEL_VERSION,
    ).to_dict()


def sha256_file(path: Path | str) -> str:
    """Return the lowercase hex SHA-256 of a file without loading it into memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class VerifiersWheelMismatch(ValueError):
    """Raised when a Verifiers wheel does not match the pinned digest/filename."""


def verify_verifiers_wheel(
    path: Path | str,
    *,
    expected_sha256: str | None = None,
    expected_filename: str | None = None,
) -> dict[str, str | bool]:
    """Verify a Verifiers wheel path against the pinned metadata.

    Returns a machine-readable dict on success and raises
    :class:`VerifiersWheelMismatch` on a missing file, filename mismatch or
    SHA-256 mismatch.  The expected values default to the pinned lock constants
    but can be overridden explicitly for tests.
    """

    wheel = Path(path)
    expected_digest = (expected_sha256 or VERIFIERS_WHEEL_SHA256).lower()
    expected_name = expected_filename or VERIFIERS_WHEEL_FILENAME
    if not wheel.is_file():
        raise VerifiersWheelMismatch(f"verifiers wheel not found: {wheel}")
    if wheel.name != expected_name:
        raise VerifiersWheelMismatch(
            f"verifiers wheel filename mismatch: expected {expected_name!r}, got {wheel.name!r}"
        )
    actual = sha256_file(wheel)
    if actual != expected_digest:
        raise VerifiersWheelMismatch(
            f"verifiers wheel SHA-256 mismatch: expected {expected_digest}, got {actual}"
        )
    return {
        "ok": True,
        "path": str(wheel),
        "filename": wheel.name,
        "sha256": actual,
        "commit": VERIFIERS_LOCKED_COMMIT,
    }


__all__ = [
    "VERIFIERS_LOCKED_COMMIT",
    "VERIFIERS_REPO_NAME",
    "VERIFIERS_WHEEL_FILENAME",
    "VERIFIERS_WHEEL_SHA256",
    "VERIFIERS_WHEEL_VERSION",
    "VerifiersLock",
    "VerifiersWheelMismatch",
    "sha256_file",
    "verifiers_lock_metadata",
    "verify_verifiers_wheel",
]
