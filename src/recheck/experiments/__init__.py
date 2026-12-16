"""P5.2 real-model experiments and attribution package.

Exports are intentionally light so offline analysis and unit tests can import
individual modules without touching any network, CLI binary or optional dagmem
binary.
"""

from __future__ import annotations

__all__ = [
    "cohort",
    "budget",
    "gateway",
    "memory_context",
    "prompts",
    "p52_analysis",
    "runner",
]
