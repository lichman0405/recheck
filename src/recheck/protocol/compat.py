"""Version parsing, explicit minor-version compatibility registry, and strict model validation."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable, TypeVar

from pydantic import ValidationError

from recheck.protocol.canonical import ensure_finite_json
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode
from recheck.protocol.models import (
    CORE_MODEL_MAP,
    CURRENT_PROTOCOL_MAJOR,
    CURRENT_PROTOCOL_MINOR,
    CURRENT_PROTOCOL_VERSION,
    SEMVER_RE,
    VersionedCoreModel,
)

TModel = TypeVar("TModel", bound=VersionedCoreModel)
MigratorFn = Callable[[dict[str, Any]], dict[str, Any]]


def parse_semver(version: Any) -> tuple[int, int, int]:
    """Parse a strict `MAJOR.MINOR.PATCH` string."""
    if not isinstance(version, str) or not SEMVER_RE.match(version):
        raise ProtocolError(
            ProtocolErrorCode.INVALID_SCHEMA_VERSION,
            f"Invalid schema_version {version!r}; expected MAJOR.MINOR.PATCH",
            details={"schema_version": version},
        )
    major, minor, patch = (int(part) for part in version.split("."))
    return major, minor, patch


def _translate_pydantic_error(exc: ValidationError) -> ProtocolError:
    errors = exc.errors()
    for err in errors:
        ctx = err.get("ctx")
        if isinstance(ctx, dict) and isinstance(ctx.get("error"), ProtocolError):
            return ctx["error"]
    for err in errors:
        err_type = err.get("type", "")
        loc = ".".join(str(part) for part in err.get("loc", ()))
        if err_type == "extra_forbidden":
            return ProtocolError(
                ProtocolErrorCode.UNKNOWN_FIELD,
                f"Unknown field forbidden at '{loc}'",
                details={"loc": loc, "errors": errors},
            )
        if err_type == "missing":
            return ProtocolError(
                ProtocolErrorCode.MISSING_REQUIRED_FIELD,
                f"Missing required field '{loc}'",
                details={"loc": loc, "errors": errors},
            )
    return ProtocolError(
        ProtocolErrorCode.INVALID_VALUE,
        f"Protocol validation failed: {exc}",
        details={"errors": errors},
    )


class ProtocolCompatibilityRegistry:
    """Explicit registry for minor-version compatibility readers / migrations.

    Rules:
    - Current version (`1.0.0`): validated directly by strict Pydantic model (`extra="forbid"`).
    - Different major version (e.g. `2.0.0`): ALWAYS rejected (`UNKNOWN_MAJOR_VERSION`).
    - Different minor/patch within same major: ONLY accepted if an explicit
      compatibility reader is registered for `(model_name, source_version)`,
      whose output is then strictly validated against the current model.
    """

    def __init__(self) -> None:
        self._readers: dict[tuple[str, str], MigratorFn] = {}

    def register(self, model_name: str, source_version: str, reader: MigratorFn) -> None:
        if model_name not in CORE_MODEL_MAP:
            raise ProtocolError(
                ProtocolErrorCode.UNKNOWN_MODEL,
                f"Unknown core protocol model: {model_name!r}",
            )
        major, minor, _patch = parse_semver(source_version)
        if major != CURRENT_PROTOCOL_MAJOR:
            raise ProtocolError(
                ProtocolErrorCode.UNKNOWN_MAJOR_VERSION,
                f"Cannot register cross-major reader for {source_version}",
            )
        if source_version == CURRENT_PROTOCOL_VERSION:
            raise ProtocolError(
                ProtocolErrorCode.INVALID_SCHEMA_VERSION,
                f"Cannot register migration reader for current version {CURRENT_PROTOCOL_VERSION}",
            )
        self._readers[(model_name, source_version)] = reader

    def has_reader(self, model_name: str, source_version: str) -> bool:
        return (model_name, source_version) in self._readers

    def parse(self, model_cls: type[TModel], payload: Any) -> TModel:
        if not isinstance(payload, dict):
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                f"Expected JSON object for {model_cls.__name__}, got {type(payload).__name__}",
            )
        ensure_finite_json(payload, path="$")

        if "schema_version" not in payload:
            raise ProtocolError(
                ProtocolErrorCode.MISSING_REQUIRED_FIELD,
                f"Missing required field 'schema_version' in {model_cls.__name__}",
                details={"model": model_cls.__name__, "field": "schema_version"},
            )

        raw_version = payload["schema_version"]
        major, minor, patch = parse_semver(raw_version)
        if major != CURRENT_PROTOCOL_MAJOR:
            raise ProtocolError(
                ProtocolErrorCode.UNKNOWN_MAJOR_VERSION,
                f"Rejected {model_cls.__name__} with unknown major version {raw_version!r} "
                f"(supported major: {CURRENT_PROTOCOL_MAJOR})",
                details={"model": model_cls.__name__, "schema_version": raw_version},
            )

        candidate = deepcopy(payload)
        if raw_version != CURRENT_PROTOCOL_VERSION:
            key = (model_cls.__name__, raw_version)
            reader = self._readers.get(key)
            if reader is None:
                raise ProtocolError(
                    ProtocolErrorCode.UNSUPPORTED_MINOR_VERSION,
                    f"No registered compatibility reader for {model_cls.__name__} version {raw_version!r} "
                    f"(current: {CURRENT_PROTOCOL_VERSION})",
                    details={
                        "model": model_cls.__name__,
                        "schema_version": raw_version,
                        "current_version": CURRENT_PROTOCOL_VERSION,
                        "parsed_minor": minor,
                        "parsed_patch": patch,
                    },
                )
            migrated = reader(candidate)
            if not isinstance(migrated, dict):
                raise ProtocolError(
                    ProtocolErrorCode.INVALID_VALUE,
                    f"Compatibility reader for {key} must return a dict",
                )
            migrated["schema_version"] = CURRENT_PROTOCOL_VERSION
            candidate = migrated

        try:
            return model_cls.model_validate(candidate)
        except ProtocolError:
            raise
        except ValidationError as exc:
            raise _translate_pydantic_error(exc) from exc


DEFAULT_COMPAT_REGISTRY = ProtocolCompatibilityRegistry()


def parse_core_model(
    model_name_or_cls: str | type[TModel],
    payload: Any,
    *,
    registry: ProtocolCompatibilityRegistry | None = None,
) -> VersionedCoreModel:
    """Validate and parse any of the 7 frozen core protocol models."""
    active_registry = DEFAULT_COMPAT_REGISTRY if registry is None else registry
    if isinstance(model_name_or_cls, str):
        cls = CORE_MODEL_MAP.get(model_name_or_cls)
        if cls is None:
            raise ProtocolError(
                ProtocolErrorCode.UNKNOWN_MODEL,
                f"Unknown core protocol model: {model_name_or_cls!r}",
            )
        return active_registry.parse(cls, payload)
    return active_registry.parse(model_name_or_cls, payload)
