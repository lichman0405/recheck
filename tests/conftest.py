"""Pytest configuration: register the P4.1 ``dagmem`` and P4.2 ``sure`` markers without editing pyproject."""

from __future__ import annotations

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "dagmem: integration tests that require the real Rust dagmem binary via RECHECK_DAGMEM_BIN "
        "(missing binary fails, never skips)",
    )
    config.addinivalue_line(
        "markers",
        "sure: integration tests that require the real Rust SURE binary via RECHECK_SURE_BIN "
        "(missing binary fails, never skips)",
    )


def require_dagmem_binary() -> "object":
    """Resolve the real dagmem binary or fail the test (never skip)."""
    from recheck.memory.dagmem_client import resolve_dagmem_bin
    from recheck.protocol.errors import ProtocolError

    try:
        return resolve_dagmem_bin(requirement="marked @pytest.mark.dagmem tests")
    except ProtocolError as exc:
        failure_message = str(exc)
    pytest.fail(failure_message, pytrace=False)


def require_sure_binary() -> "object":
    """Resolve the real SURE binary or fail the test (never skip)."""
    from recheck.domains.software.sure_cli import resolve_sure_bin
    from recheck.protocol.errors import ProtocolError

    try:
        return resolve_sure_bin(requirement="marked @pytest.mark.sure tests")
    except ProtocolError as exc:
        failure_message = str(exc)
    pytest.fail(failure_message, pytrace=False)
