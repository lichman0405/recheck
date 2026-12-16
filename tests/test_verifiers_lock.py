"""Core tests for the pinned Verifiers lock metadata and verification helper."""

from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess
import sys

import pytest

from recheck.pins import PINNED_UPSTREAM_REPOS
from recheck.verifiers_lock import (
    VERIFIERS_LOCKED_COMMIT,
    VERIFIERS_WHEEL_FILENAME,
    VERIFIERS_WHEEL_SHA256,
    VerifiersWheelMismatch,
    sha256_file,
    verifiers_lock_metadata,
    verify_verifiers_wheel,
)


def test_verifiers_lock_metadata_matches_pin_constant() -> None:
    metadata = verifiers_lock_metadata()
    assert metadata == {
        "repo": "verifiers",
        "commit": "38dedcf463855636bc79bbcc25d0101cf45a6b84",
        "wheel_filename": "verifiers-0.5.2.dev29-py3-none-any.whl",
        "wheel_sha256": "182d43c2a183e61c00e229392b5f33935ac90b3038bbd093669597853caae7bf",
        "wheel_version": "0.5.2.dev29",
    }
    assert VERIFIERS_LOCKED_COMMIT == PINNED_UPSTREAM_REPOS["verifiers"]
    assert len(VERIFIERS_WHEEL_SHA256) == 64


def test_verify_verifiers_wheel_accepts_matching_digest_and_rejects_mismatches(tmp_path: Path) -> None:
    wheel = tmp_path / VERIFIERS_WHEEL_FILENAME
    payload = b"synthetic-wheel-bytes"
    wheel.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    assert sha256_file(wheel) == digest

    ok = verify_verifiers_wheel(wheel, expected_sha256=digest)
    assert ok["ok"] is True
    assert ok["sha256"] == digest
    assert ok["filename"] == VERIFIERS_WHEEL_FILENAME

    with pytest.raises(VerifiersWheelMismatch):
        verify_verifiers_wheel(wheel, expected_sha256="0" * 64)

    wrong_name = tmp_path / "verifiers-wrong.whl"
    wrong_name.write_bytes(payload)
    with pytest.raises(VerifiersWheelMismatch):
        verify_verifiers_wheel(wrong_name, expected_sha256=digest)

    with pytest.raises(VerifiersWheelMismatch):
        verify_verifiers_wheel(tmp_path / "missing.whl", expected_sha256=digest)


def test_core_modules_import_without_verifiers() -> None:
    """Importing core modules must not load the optional verifiers package."""

    code = (
        "import sys\n"
        "import recheck, recheck.cli, recheck.doctor, recheck.core, recheck.domains, "
        "recheck.grading, recheck.protocol, recheck.runners, recheck.verifiers_lock\n"
        "loaded = [m for m in sys.modules if m == 'verifiers' or m.startswith('verifiers.')]\n"
        "print(','.join(sorted(loaded)))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == ""
    assert "verifiers" not in sys.modules
