"""P7.1 delivery helpers: clean-directory offline demo, viz and release packaging."""

from __future__ import annotations

from typing import Any

__all__: list[str] = ["generate_viz"]


def __getattr__(name: str) -> Any:
    if name == "generate_viz":
        from recheck.delivery.viz import generate_viz

        return generate_viz
    raise AttributeError(name)
