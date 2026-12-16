"""Deterministic JSON Schema (Draft 2020-12) generation, export, and validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from pydantic import BaseModel

from recheck.protocol.canonical import canonical_hash
from recheck.protocol.models import (
    CORE_MODEL_MAP,
    CURRENT_PROTOCOL_VERSION,
    ExternalReportEnvelope,
)
from recheck.protocol.split import SplitManifest

EXPORTED_SCHEMA_MODELS: dict[str, type[BaseModel]] = {
    **CORE_MODEL_MAP,
    "ExternalReportEnvelope": ExternalReportEnvelope,
    "SplitManifest": SplitManifest,
}

SCHEMA_DIR = Path(__file__).resolve().parent / "schemas"


def generate_model_schema(name: str) -> dict[str, Any]:
    """Generate a deterministic JSON Schema Draft 2020-12 document for a named model."""
    model_cls = EXPORTED_SCHEMA_MODELS[name]
    schema = model_cls.model_json_schema(mode="serialization")
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["$id"] = f"https://recheck.local/schemas/v{CURRENT_PROTOCOL_VERSION}/{name}.schema.json"
    schema["x-recheck-protocol-version"] = CURRENT_PROTOCOL_VERSION
    return schema


def generate_all_schemas() -> dict[str, dict[str, Any]]:
    """Generate JSON Schema documents for all 7 core models plus external report and split manifest."""
    return {name: generate_model_schema(name) for name in sorted(EXPORTED_SCHEMA_MODELS)}


def export_schemas(out_dir: Path | None = None) -> dict[str, str]:
    """Write all JSON Schemas to disk deterministically and return `{filename: sha256}`."""
    target = SCHEMA_DIR if out_dir is None else out_dir
    target.mkdir(parents=True, exist_ok=True)
    digests: dict[str, str] = {}
    for name, schema in generate_all_schemas().items():
        filename = f"{name}.schema.json"
        rendered = json.dumps(schema, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        (target / filename).write_text(rendered, encoding="utf-8")
        digests[filename] = canonical_hash(schema)
    return digests


def validate_against_schema(name: str, instance: dict[str, Any]) -> list[str]:
    """Validate a JSON dict against the frozen JSON Schema for `name`."""
    schema = generate_model_schema(name)
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(instance), key=lambda e: list(e.path))
    return [f"{'/'.join(str(p) for p in err.path) or '$'}: {err.message}" for err in errors]
