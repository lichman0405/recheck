"""Atomic validated JSONL writer guaranteeing invalid or duplicate records are never written."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any, Generic, TypeVar

from pydantic import BaseModel

from recheck.protocol.compat import (
    DEFAULT_COMPAT_REGISTRY,
    ProtocolCompatibilityRegistry,
)
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode
from recheck.protocol.models import Event, VersionedCoreModel

TModel = TypeVar("TModel", bound=VersionedCoreModel)


def _extract_model_payload(obj: Any) -> Any:
    """Extract raw field state from a Pydantic model recursively, including bypassed attributes.

    Pydantic's `model_copy(update={...})` and `model_construct(...)` can bypass
    validators and place unvalidated or unknown attributes into `__dict__` or
    `__pydantic_extra__`, while `model_dump()` silently omits unknown keys on
    `extra="forbid"` models. Extracting from `__dict__` + `__pydantic_extra__`
    ensures every mutated, unvalidated, or extra field (including nested sub-models
    and mutated inline dicts) is subjected to full strict validation before write.
    """
    if isinstance(obj, BaseModel):
        data: dict[str, Any] = {}
        for key, val in obj.__dict__.items():
            data[key] = _extract_model_payload(val)
        extra = getattr(obj, "__pydantic_extra__", None)
        if isinstance(extra, dict):
            for key, val in extra.items():
                data[key] = _extract_model_payload(val)
        return data
    if isinstance(obj, dict):
        return {k: _extract_model_payload(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_extract_model_payload(item) for item in obj]
    return obj


class ValidatedJsonlStore(Generic[TModel]):
    """Strict append-only JSONL record store backed by atomic file replacement.

    Every write — whether supplied as a raw `dict` or a model instance (which may
    have been mutated via `model_copy`, `model_construct`, or in-place mutation of
    nested dicts such as `Event.payload`) — undergoes full strict validation on
    both its extracted state and its exact serialized JSON representation BEFORE
    the target file is created or modified.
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
        raw_bytes = self.path.read_bytes()
        records: list[TModel] = []
        # Split strictly on physical LF (compatible with CRLF) rather than str.splitlines(),
        # so valid JSON strings containing Unicode line separators (U+0085, U+2028, U+2029)
        # are never broken across records.
        for idx, raw_line in enumerate(raw_bytes.split(b"\n"), start=1):
            if raw_line.endswith(b"\r"):
                raw_line = raw_line[:-1]
            if not raw_line or not raw_line.strip(b" \t"):
                continue
            try:
                line_text = raw_line.decode("utf-8")
                raw = json.loads(line_text)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ProtocolError(
                    ProtocolErrorCode.INVALID_VALUE,
                    f"Malformed JSON at line {idx} of {self.path}: {exc}",
                    details={"line": idx},
                ) from exc
            records.append(self.registry.parse(self.model_cls, raw))
        return records

    def append(self, raw_payload: dict[str, Any] | TModel) -> TModel:
        if isinstance(raw_payload, self.model_cls):
            candidate = _extract_model_payload(raw_payload)
        elif isinstance(raw_payload, dict):
            candidate = raw_payload
        else:
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                f"Expected dict or {self.model_cls.__name__}, got {type(raw_payload).__name__}",
            )

        # 1. Full strict validation of the candidate payload (including nested sub-models & inline hashes).
        validated = self.registry.parse(self.model_cls, candidate)

        # 2. Serialize to exact canonical JSON line and re-validate the exact wire payload before disk write.
        canonical_text = validated.to_canonical_json()
        wire_obj = json.loads(canonical_text)
        validated = self.registry.parse(self.model_cls, wire_obj)

        # 3. Validate against existing store records (e.g., duplicate event_id rejection).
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
        new_line = (canonical_text + "\n").encode("utf-8")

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
