"""Atomic validated JSONL writer guaranteeing invalid or duplicate records are never written."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any, Generic, TypeVar

from recheck.protocol.compat import (
    DEFAULT_COMPAT_REGISTRY,
    ProtocolCompatibilityRegistry,
)
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode
from recheck.protocol.models import Event, VersionedCoreModel

TModel = TypeVar("TModel", bound=VersionedCoreModel)


class ValidatedJsonlStore(Generic[TModel]):
    """Strict append-only JSONL record store backed by atomic file replacement.

    Any validation error (missing required field, unknown field, unknown major
    version, unregistered minor version, naive timestamp, payload hash mismatch,
    or duplicate Event.event_id) raises `ProtocolError` BEFORE touching the
    target file, guaranteeing zero partial or illegal writes.
    """

    def __init__(
        self,
        path: Path,
        model_cls: type[TModel],
        *,
        registry: ProtocolCompatibilityRegistry | None = None,
    ) -> None:
        self.path = path
        self.model_cls = model_cls
        self.registry = DEFAULT_COMPAT_REGISTRY if registry is None else registry

    def read_all(self) -> list[TModel]:
        if not self.path.exists():
            return []
        text = self.path.read_text(encoding="utf-8")
        records: list[TModel] = []
        for idx, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ProtocolError(
                    ProtocolErrorCode.INVALID_VALUE,
                    f"Malformed JSON at line {idx} of {self.path}: {exc}",
                    details={"line": idx},
                ) from exc
            records.append(self.registry.parse(self.model_cls, raw))
        return records

    def append(self, raw_payload: dict[str, Any] | TModel) -> TModel:
        if isinstance(raw_payload, self.model_cls):
            validated = raw_payload
        elif isinstance(raw_payload, dict):
            validated = self.registry.parse(self.model_cls, raw_payload)
        else:
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                f"Expected dict or {self.model_cls.__name__}, got {type(raw_payload).__name__}",
            )

        existing_records = self.read_all()
        if isinstance(validated, Event):
            seen_ids = {rec.event_id for rec in existing_records if isinstance(rec, Event)}
            if validated.event_id in seen_ids:
                raise ProtocolError(
                    ProtocolErrorCode.DUPLICATE_EVENT,
                    f"Duplicate event_id rejected: {validated.event_id!r}",
                    details={"event_id": validated.event_id},
                )

        existing_bytes = self.path.read_bytes() if self.path.exists() else b""
        if existing_bytes and not existing_bytes.endswith(b"\n"):
            existing_bytes += b"\n"
        new_line = (validated.to_canonical_json() + "\n").encode("utf-8")

        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".recheck_tmp_", dir=str(self.path.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(existing_bytes)
                handle.write(new_line)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, self.path)
        except BaseException:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

        return validated
