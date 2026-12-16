"""Pinned upstream repository commits and baseline references."""

from __future__ import annotations

from typing import Final

PINNED_UPSTREAM_REPOS: Final[dict[str, str]] = {
    "verifiers": "38dedcf463855636bc79bbcc25d0101cf45a6b84",
    "SURE": "5e43d1e0e0ed9234debe7a4d35ff8f0c9338f3e7",
    "dagmem": "a2cf0aa5f1e177bf14074e2d7c5a74477ec915a4",
}

EXPECTED_PYTHON_MINOR: Final[tuple[int, int]] = (3, 12)
