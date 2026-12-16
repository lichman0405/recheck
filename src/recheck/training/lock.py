"""Pinned ``prime-rl`` + compatible ``verifiers`` lock and frozen training config.

This module depends only on the Python standard library (``tomllib`` is part of
Python 3.11+), so importing :mod:`recheck.training.lock` and validating the
frozen training configuration works in the core offline installation without
``verifiers`` or ``prime-rl`` being installed.

Pinned upstream metadata was inspected read-only on 2026-12-16:

* ``PrimeIntellect-ai/prime-rl`` ``main`` =
  ``ff2c42a4d7de570812395237faf840e39b420535`` (project version ``0.12.0``,
  ``requires-python = "~=3.12.0"``, dependency ``verifiers[harbor]>=0.5.1``).
* That commit's ``deps/verifiers`` gitlink points at
  ``0f8c7f7fdee1863b30fff837f3871caae5c0a02c``.  Recheck's locked Verifiers
  pin ``38dedcf463855636bc79bbcc25d0101cf45a6b84`` (wheel
  ``verifiers-0.5.2.dev29-py3-none-any.whl``, SHA-256
  ``182d43c2a183e61c00e229392b5f33935ac90b3038bbd093669597853caae7bf``) is
  29 commits *ahead* of that gitlink (verified with GitHub compare API:
  ``status=ahead, ahead_by=29, behind_by=0``) and satisfies the declared
  ``verifiers[harbor]>=0.5.1`` constraint while exposing the ``harbor`` extra
  pinned to ``harbor==0.24.0``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import importlib.metadata
import importlib.util
import json
import math
from pathlib import Path
import re
import tomllib
from typing import Any, Final, Mapping

from recheck.protocol.errors import ProtocolError, ProtocolErrorCode

# ---------------------------------------------------------------------------
# Pinned constants
# ---------------------------------------------------------------------------

PINNED_PRIME_RL_REPO: Final[str] = "https://github.com/PrimeIntellect-ai/prime-rl"
PINNED_PRIME_RL_COMMIT: Final[str] = "ff2c42a4d7de570812395237faf840e39b420535"
PINNED_PRIME_RL_VERSION: Final[str] = "0.12.0"

PINNED_VERIFIERS_COMMIT: Final[str] = "38dedcf463855636bc79bbcc25d0101cf45a6b84"
PINNED_VERIFIERS_VERSION: Final[str] = "0.5.2.dev29"
PINNED_VERIFIERS_WHEEL_SHA256: Final[str] = (
    "182d43c2a183e61c00e229392b5f33935ac90b3038bbd093669597853caae7bf"
)
PINNED_PYTHON_VERSION: Final[str] = "3.12"

# Compatibility evidence recorded in the frozen config + lock.
PINNED_PRIME_RL_VERIFIERS_REQUIREMENT: Final[str] = "verifiers[harbor]>=0.5.1"
PINNED_PRIME_RL_VERIFIERS_SUBMODULE_COMMIT: Final[str] = (
    "0f8c7f7fdee1863b30fff837f3871caae5c0a02c"
)
PINNED_PRIME_RL_PYTHON_REQUIREMENT: Final[str] = "~=3.12.0"
PINNED_HARBOR_EXTRA_VERSION: Final[str] = "0.24.0"

TRAINING_CONFIG_ID: Final[str] = "prime_rl_recheck_v1"
TRAINING_CONFIG_SCHEMA_VERSION: Final[str] = "recheck.training.prime_rl_recheck.v1"
TRAINING_CONFIG_FILENAME: Final[str] = "prime_rl_recheck_v1.toml"
TRAINING_CONFIG_PATH: Final[Path] = Path(__file__).resolve().parent / "configs" / TRAINING_CONFIG_FILENAME

# Canonical SHA-256 of the parsed frozen TOML document (sorted compact JSON).
TRAINING_CONFIG_SHA256: Final[str] = (
    "sha256:98272c0a7fe4c742a08a9cabe9973b7d477765d855252dfbb8272c846198250f"
)

_GIT_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SHA256_PREFIX_RE = re.compile(r"^sha256:[0-9a-f]{64}$")

ALLOWED_OPEN_WEIGHT_MODELS: Final[tuple[str, ...]] = (
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen3-1.7B",
)
REQUIRED_EXCLUDED_ROLES: Final[tuple[str, ...]] = (
    "system",
    "user",
    "tool",
    "template",
    "reviewer",
)


# ---------------------------------------------------------------------------
# Canonicalization / small validators (stdlib only)
# ---------------------------------------------------------------------------


def _canonical_json(value: Any) -> str:
    def _check(obj: Any, path: str) -> Any:
        if obj is None or isinstance(obj, (bool, str)):
            return obj
        if isinstance(obj, int):
            return obj
        if isinstance(obj, float):
            if not math.isfinite(obj):
                raise ProtocolError(
                    ProtocolErrorCode.TRAINING_CONFIG_INVALID,
                    f"Non-finite number in training config at {path}",
                    details={"path": path},
                )
            return obj
        if isinstance(obj, (list, tuple)):
            return [_check(item, f"{path}[{idx}]") for idx, item in enumerate(obj)]
        if isinstance(obj, Mapping):
            out: dict[str, Any] = {}
            for key in sorted(obj.keys(), key=lambda k: str(k)):
                if not isinstance(key, str):
                    raise ProtocolError(
                        ProtocolErrorCode.TRAINING_CONFIG_INVALID,
                        f"Config keys must be strings at {path}",
                    )
                out[key] = _check(obj[key], f"{path}.{key}")
            return out
        raise ProtocolError(
            ProtocolErrorCode.TRAINING_CONFIG_INVALID,
            f"Unsupported config value type at {path}: {type(obj).__name__}",
        )

    return json.dumps(
        _check(value, "$"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def canonical_config_digest(data: Mapping[str, Any]) -> str:
    """Return the canonical ``sha256:`` digest of a parsed training config mapping."""
    if not isinstance(data, Mapping):
        raise ProtocolError(
            ProtocolErrorCode.TRAINING_CONFIG_INVALID,
            "Training config must be a mapping",
        )
    digest = hashlib.sha256(_canonical_json(data).encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


def _config_error(message: str, **details: Any) -> None:
    raise ProtocolError(
        ProtocolErrorCode.TRAINING_CONFIG_INVALID,
        message,
        details=dict(details),
    )


def _lock_error(message: str, **details: Any) -> None:
    raise ProtocolError(
        ProtocolErrorCode.TRAINING_LOCK_INVALID,
        message,
        details=dict(details),
    )


def _is_bool(value: Any) -> bool:
    return isinstance(value, bool)


def _require_bool(section: Mapping[str, Any], key: str, *, expected: bool, path: str) -> None:
    if key not in section:
        _config_error(f"Missing required config key {path}.{key}", field=f"{path}.{key}")
    value = section[key]
    if not isinstance(value, bool):
        _config_error(
            f"Config key {path}.{key} must be a boolean",
            field=f"{path}.{key}",
            actual_type=type(value).__name__,
        )
    if value is not expected:
        _config_error(
            f"Config key {path}.{key} must be {expected}",
            field=f"{path}.{key}",
            actual=value,
        )


def _require_int(
    section: Mapping[str, Any],
    key: str,
    *,
    path: str,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if key not in section:
        _config_error(f"Missing required config key {path}.{key}", field=f"{path}.{key}")
    value = section[key]
    if isinstance(value, bool) or not isinstance(value, int):
        _config_error(
            f"Config key {path}.{key} must be an integer (booleans forbidden)",
            field=f"{path}.{key}",
            actual_type=type(value).__name__,
        )
    if minimum is not None and value < minimum:
        _config_error(
            f"Config key {path}.{key} must be >= {minimum}",
            field=f"{path}.{key}",
            actual=value,
        )
    if maximum is not None and value > maximum:
        _config_error(
            f"Config key {path}.{key} must be <= {maximum}",
            field=f"{path}.{key}",
            actual=value,
        )
    return value


def _require_number(
    section: Mapping[str, Any],
    key: str,
    *,
    path: str,
    minimum: float | None = None,
    strict_minimum: bool = False,
    maximum: float | None = None,
) -> float:
    if key not in section:
        _config_error(f"Missing required config key {path}.{key}", field=f"{path}.{key}")
    value = section[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _config_error(
            f"Config key {path}.{key} must be a finite number",
            field=f"{path}.{key}",
            actual_type=type(value).__name__,
        )
    number = float(value)
    if not math.isfinite(number):
        _config_error(f"Config key {path}.{key} must be finite", field=f"{path}.{key}")
    if minimum is not None:
        if strict_minimum and not number > minimum:
            _config_error(
                f"Config key {path}.{key} must be > {minimum}",
                field=f"{path}.{key}",
                actual=number,
            )
        if not strict_minimum and number < minimum:
            _config_error(
                f"Config key {path}.{key} must be >= {minimum}",
                field=f"{path}.{key}",
                actual=number,
            )
    if maximum is not None and number > maximum:
        _config_error(
            f"Config key {path}.{key} must be <= {maximum}",
            field=f"{path}.{key}",
            actual=number,
        )
    return number


def _require_str(
    section: Mapping[str, Any],
    key: str,
    *,
    path: str,
    allowed: tuple[str, ...] | None = None,
) -> str:
    if key not in section:
        _config_error(f"Missing required config key {path}.{key}", field=f"{path}.{key}")
    value = section[key]
    if not isinstance(value, str) or not value.strip():
        _config_error(
            f"Config key {path}.{key} must be a non-empty string",
            field=f"{path}.{key}",
            actual_type=type(value).__name__,
        )
    if allowed is not None and value not in allowed:
        _config_error(
            f"Config key {path}.{key} must be one of {list(allowed)}",
            field=f"{path}.{key}",
            actual=value,
        )
    return value


def _check_exact_keys(
    section: Any,
    *,
    path: str,
    expected: tuple[str, ...],
) -> Mapping[str, Any]:
    if not isinstance(section, Mapping):
        _config_error(f"Config section {path} must be a table", field=path)
    observed = set(section.keys())
    required = set(expected)
    missing = sorted(required - observed)
    unknown = sorted(observed - required)
    if missing:
        _config_error(
            f"Config section {path} is missing required keys: {missing}",
            field=path,
            missing=missing,
        )
    if unknown:
        _config_error(
            f"Config section {path} contains unknown keys: {unknown}",
            field=path,
            unknown=unknown,
        )
    return section


def _validate_string_list(
    section: Mapping[str, Any],
    key: str,
    *,
    path: str,
    exact: tuple[str, ...] | None = None,
    non_empty: bool = True,
) -> list[str]:
    if key not in section:
        _config_error(f"Missing required config key {path}.{key}", field=f"{path}.{key}")
    value = section[key]
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        _config_error(
            f"Config key {path}.{key} must be a list of strings",
            field=f"{path}.{key}",
        )
    if non_empty and not value:
        _config_error(
            f"Config key {path}.{key} must not be empty",
            field=f"{path}.{key}",
        )
    if exact is not None and tuple(value) != exact:
        _config_error(
            f"Config key {path}.{key} must equal {list(exact)}",
            field=f"{path}.{key}",
            actual=value,
        )
    return list(value)


# ---------------------------------------------------------------------------
# Lock data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrainingStackLock:
    """Machine-checkable pin of the prime-rl + Verifiers training stack."""

    prime_rl_repo: str = PINNED_PRIME_RL_REPO
    prime_rl_commit: str = PINNED_PRIME_RL_COMMIT
    prime_rl_version: str = PINNED_PRIME_RL_VERSION
    verifiers_commit: str = PINNED_VERIFIERS_COMMIT
    verifiers_version: str = PINNED_VERIFIERS_VERSION
    verifiers_wheel_sha256: str = PINNED_VERIFIERS_WHEEL_SHA256
    python_version: str = PINNED_PYTHON_VERSION
    config_sha256: str = TRAINING_CONFIG_SHA256
    # Compatibility evidence (checked by verify_training_stack_lock).
    prime_rl_verifiers_requirement: str = PINNED_PRIME_RL_VERIFIERS_REQUIREMENT
    prime_rl_verifiers_submodule_commit: str = PINNED_PRIME_RL_VERIFIERS_SUBMODULE_COMMIT
    verifiers_pin_descendant_of_submodule: bool = True
    harbor_extra_pinned: str = PINNED_HARBOR_EXTRA_VERSION
    prime_rl_python_requirement: str = PINNED_PRIME_RL_PYTHON_REQUIREMENT

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


PINNED_TRAINING_STACK_LOCK: Final[TrainingStackLock] = TrainingStackLock()


def pinned_training_stack_lock() -> TrainingStackLock:
    """Return the immutable compile-time pinned training stack lock."""
    return PINNED_TRAINING_STACK_LOCK


def _validate_lock_shape(lock: TrainingStackLock) -> None:
    if not isinstance(lock, TrainingStackLock):
        _lock_error("lock must be a TrainingStackLock instance")
    if not lock.prime_rl_repo or not lock.prime_rl_repo.startswith("https://"):
        _lock_error("prime_rl_repo must be an https repository URL", value=lock.prime_rl_repo)
    for field_name in ("prime_rl_commit", "verifiers_commit", "prime_rl_verifiers_submodule_commit"):
        value = getattr(lock, field_name)
        if not isinstance(value, str) or not _GIT_SHA40_RE.match(value):
            _lock_error(
                f"{field_name} must be a 40-char lowercase Git SHA",
                field=field_name,
                value=value,
            )
    if not isinstance(lock.verifiers_wheel_sha256, str) or not _HEX64_RE.match(
        lock.verifiers_wheel_sha256
    ):
        _lock_error("verifiers_wheel_sha256 must be a 64-char lowercase hex digest")
    if not isinstance(lock.config_sha256, str) or not _SHA256_PREFIX_RE.match(lock.config_sha256):
        _lock_error("config_sha256 must match sha256:<64 lowercase hex>")
    if lock.python_version != PINNED_PYTHON_VERSION:
        _lock_error(
            "python_version must be the pinned Python minor",
            expected=PINNED_PYTHON_VERSION,
            actual=lock.python_version,
        )
    if not isinstance(lock.verifiers_pin_descendant_of_submodule, bool):
        _lock_error("verifiers_pin_descendant_of_submodule must be a boolean")


def _version_tuple(version: str) -> tuple[int, int, int, str]:
    match = re.match(r"^(\d+)\.(\d+)\.(\d+)(.*)$", version)
    if not match:
        _lock_error(f"Unparseable version: {version!r}")
    return int(match.group(1)), int(match.group(2)), int(match.group(3)), match.group(4)


def verifiers_version_satisfies_prime_rl_constraint(verifiers_version: str) -> bool:
    """Minimal PEP 440 check for prime-rl's declared ``verifiers[harbor]>=0.5.1``."""
    major, minor, patch, suffix = _version_tuple(verifiers_version)
    base = (major, minor, patch)
    if base > (0, 5, 1):
        return True
    if base < (0, 5, 1):
        return False
    return suffix == ""


def _parse_version_part(text: str) -> tuple[int, ...]:
    cleaned = text.strip()
    match = re.match(r"^(\d+)(?:\.(\d+))?(?:\.(\d+))?", cleaned)
    if not match:
        raise ValueError(f"unparseable version: {text!r}")
    return tuple(int(part) for part in match.groups() if part is not None)


def python_version_satisfies_requirement(
    requirement: str, version: tuple[int, int, int] = (3, 12, 0)
) -> bool:
    """Evaluate common PEP 440 specifier clauses without third-party packages."""
    if not isinstance(requirement, str) or not requirement.strip():
        return False
    for clause in requirement.split(","):
        clause = clause.strip()
        if not clause:
            continue
        match = re.match(r"^(~=|>=|<=|==|!=|>|<)\s*(.+)$", clause)
        if not match:
            return False
        op, raw_version = match.group(1), match.group(2)
        parsed = _parse_version_part(raw_version)
        target = tuple(version[: len(parsed)])
        if op == ">=":
            ok = target >= parsed
        elif op == "<=":
            ok = target <= parsed
        elif op == ">":
            ok = target > parsed
        elif op == "<":
            ok = target < parsed
        elif op == "==":
            ok = target == parsed
        elif op == "!=":
            ok = target != parsed
        else:  # ~=
            if len(parsed) >= 3:
                upper = (parsed[0], parsed[1] + 1, 0)
            else:
                upper = (parsed[0] + 1, 0, 0)
            ok = tuple(version) >= tuple(parsed) + (0,) * (3 - len(parsed)) and tuple(
                version[:2]
            ) < tuple(upper[:2])
        if not ok:
            return False
    return True


# ---------------------------------------------------------------------------
# Frozen training config loader / validator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoadedTrainingConfig:
    """Validated frozen training configuration plus its canonical digest."""

    data: dict[str, Any]
    digest: str
    config_id: str
    source_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "data": json.loads(json.dumps(self.data)),
            "digest": self.digest,
            "config_id": self.config_id,
            "source_path": self.source_path,
        }

    # Convenience accessors used by admission/lineage factories.
    @property
    def train(self) -> dict[str, Any]:
        return self.data["train"]

    @property
    def model(self) -> dict[str, Any]:
        return self.data["model"]

    @property
    def policy(self) -> dict[str, Any]:
        return self.data["policy"]

    @property
    def stack(self) -> dict[str, Any]:
        return self.data["stack"]


def _read_config_source(source: Path | str | Mapping[str, Any]) -> tuple[dict[str, Any], str | None]:
    if isinstance(source, Mapping):
        return json.loads(json.dumps(dict(source))), None
    if isinstance(source, Path):
        if not source.is_file():
            _config_error("Training config file does not exist", path=str(source))
        try:
            raw = source.read_text(encoding="utf-8")
        except OSError as exc:
            _config_error(f"Unable to read training config: {exc}", path=str(source))
        return _parse_toml(raw, str(source)), str(source)
    if isinstance(source, str):
        looks_like_path = "\n" not in source and (
            source.endswith(".toml") or Path(source).exists()
        )
        if looks_like_path:
            path = Path(source)
            if not path.is_file():
                _config_error("Training config file does not exist", path=source)
            raw = path.read_text(encoding="utf-8")
            return _parse_toml(raw, source), source
        return _parse_toml(source, "<string>"), None
    _config_error("Unsupported training config source type", actual_type=type(source).__name__)
    raise AssertionError("unreachable")


def _parse_toml(text: str, origin: str) -> dict[str, Any]:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        _config_error(f"Invalid TOML training config ({origin}): {exc}", origin=origin)
    if not isinstance(data, dict):
        _config_error("Parsed TOML training config is not a table", origin=origin)
    return data


def validate_training_config(data: Mapping[str, Any]) -> dict[str, Any]:
    """Strictly validate a parsed training config; return a deep-copied dict."""
    if not isinstance(data, Mapping):
        _config_error("Training config must be a TOML table / mapping")
    cleaned = json.loads(_canonical_json(data))
    _check_exact_keys(
        cleaned,
        path="$",
        expected=(
            "schema_version",
            "config_id",
            "target_stage",
            "stack",
            "compatibility",
            "hardware",
            "model",
            "policy",
            "train",
        ),
    )
    if cleaned["schema_version"] != TRAINING_CONFIG_SCHEMA_VERSION:
        _config_error(
            "Unsupported training config schema_version",
            expected=TRAINING_CONFIG_SCHEMA_VERSION,
            actual=cleaned["schema_version"],
        )
    if cleaned["config_id"] != TRAINING_CONFIG_ID:
        _config_error(
            "Unexpected training config_id",
            expected=TRAINING_CONFIG_ID,
            actual=cleaned["config_id"],
        )
    if cleaned["target_stage"] != "P6.2":
        _config_error(
            "Training config must target Stage P6.2",
            expected="P6.2",
            actual=cleaned["target_stage"],
        )

    stack = _check_exact_keys(
        cleaned["stack"],
        path="stack",
        expected=(
            "prime_rl_repo",
            "prime_rl_commit",
            "prime_rl_version",
            "verifiers_commit",
            "verifiers_version",
            "verifiers_wheel_sha256",
            "python_version",
        ),
    )
    expected_stack = {
        "prime_rl_repo": PINNED_PRIME_RL_REPO,
        "prime_rl_commit": PINNED_PRIME_RL_COMMIT,
        "prime_rl_version": PINNED_PRIME_RL_VERSION,
        "verifiers_commit": PINNED_VERIFIERS_COMMIT,
        "verifiers_version": PINNED_VERIFIERS_VERSION,
        "verifiers_wheel_sha256": PINNED_VERIFIERS_WHEEL_SHA256,
        "python_version": PINNED_PYTHON_VERSION,
    }
    for key, expected in expected_stack.items():
        if stack[key] != expected:
            _config_error(
                f"Training config stack.{key} does not match pinned lock",
                field=f"stack.{key}",
                expected=expected,
                actual=stack[key],
            )

    compat = _check_exact_keys(
        cleaned["compatibility"],
        path="compatibility",
        expected=(
            "prime_rl_verifiers_requirement",
            "prime_rl_verifiers_submodule_commit",
            "verifiers_pin_descendant_of_submodule",
            "harbor_extra_pinned",
            "prime_rl_python_requirement",
        ),
    )
    expected_compat = {
        "prime_rl_verifiers_requirement": PINNED_PRIME_RL_VERIFIERS_REQUIREMENT,
        "prime_rl_verifiers_submodule_commit": PINNED_PRIME_RL_VERIFIERS_SUBMODULE_COMMIT,
        "verifiers_pin_descendant_of_submodule": True,
        "harbor_extra_pinned": PINNED_HARBOR_EXTRA_VERSION,
        "prime_rl_python_requirement": PINNED_PRIME_RL_PYTHON_REQUIREMENT,
    }
    for key, expected in expected_compat.items():
        if compat[key] is not expected and compat[key] != expected:
            _config_error(
                f"Training config compatibility.{key} does not match pinned evidence",
                field=f"compatibility.{key}",
                expected=expected,
                actual=compat[key],
            )
    if not verifiers_version_satisfies_prime_rl_constraint(PINNED_VERIFIERS_VERSION):
        _config_error("Pinned verifiers version does not satisfy prime-rl constraint")

    hardware = _check_exact_keys(
        cleaned["hardware"],
        path="hardware",
        expected=(
            "target_host_alias",
            "gpu_count",
            "gpu_model",
            "gpu_vram_gb",
            "target_nodes",
        ),
    )
    _require_str(
        hardware,
        "target_host_alias",
        path="hardware",
        allowed=("gpu-baremetal-8x3090", "gpu-server"),
    )
    gpu_count = _require_int(hardware, "gpu_count", path="hardware", minimum=1)
    if gpu_count != 8:
        _config_error(
            "hardware.gpu_count must equal 8 for the P6.2 RTX 3090 target",
            field="hardware.gpu_count",
            actual=gpu_count,
        )
    gpu_model = _require_str(hardware, "gpu_model", path="hardware")
    if "RTX 3090" not in gpu_model:
        _config_error(
            "hardware.gpu_model must target RTX 3090",
            field="hardware.gpu_model",
            actual=gpu_model,
        )
    vram = _require_int(hardware, "gpu_vram_gb", path="hardware", minimum=24)
    if vram < 24:
        _config_error("hardware.gpu_vram_gb must be >= 24", actual=vram)
    nodes = _require_int(hardware, "target_nodes", path="hardware", minimum=1)
    if nodes != 1:
        _config_error("hardware.target_nodes must equal 1", actual=nodes)

    model = _check_exact_keys(
        cleaned["model"],
        path="model",
        expected=(
            "base_model",
            "open_weights",
            "policy_model_id",
            "renderer_version",
        ),
    )
    base_model = _require_str(
        model,
        "base_model",
        path="model",
        allowed=ALLOWED_OPEN_WEIGHT_MODELS,
    )
    _require_bool(model, "open_weights", expected=True, path="model")
    policy_model_id = _require_str(model, "policy_model_id", path="model")
    if policy_model_id != base_model:
        _config_error(
            "model.policy_model_id must equal model.base_model",
            field="model.policy_model_id",
            expected=base_model,
            actual=policy_model_id,
        )
    _require_str(model, "renderer_version", path="model")

    policy = _check_exact_keys(
        cleaned["policy"],
        path="policy",
        expected=("policy_version", "policy_checkpoint_id"),
    )
    _require_str(policy, "policy_version", path="policy")
    _require_str(policy, "policy_checkpoint_id", path="policy")

    train = _check_exact_keys(
        cleaned["train"],
        path="train",
        expected=(
            "mode",
            "max_steps",
            "seq_len",
            "batch_size",
            "group_size",
            "learning_rate",
            "shared_writable_memory",
            "isolated_branch_per_rollout",
            "allowed_splits",
            "trajectory_source",
            "read_raw_precision_stream",
            "json_traces_audit_only",
            "precision_source",
            "whole_group_drop_on_any_invalid",
            "reward_min",
            "reward_max",
            "reward_tolerance",
            "mask_roles_excluded",
            "required_sampled_role",
            "observation_scope_required",
            "require_immutable_tool_receipts",
            "require_tool_operations_resolved",
        ),
    )
    _require_str(train, "mode", path="train", allowed=("rl",))
    max_steps = _require_int(train, "max_steps", path="train", minimum=1)
    if max_steps != 1:
        _config_error(
            "train.max_steps must be 1 for the single-step RL smoke configuration",
            field="train.max_steps",
            actual=max_steps,
        )
    _require_int(train, "seq_len", path="train", minimum=64)
    _require_int(train, "batch_size", path="train", minimum=1)
    group_size = _require_int(train, "group_size", path="train", minimum=4)
    if group_size < 4:
        _config_error("train.group_size must be >= 4", actual=group_size)
    lr = _require_number(train, "learning_rate", path="train", minimum=0.0, strict_minimum=True)
    if lr > 1.0:
        _config_error("train.learning_rate is unreasonably large", actual=lr)
    _require_bool(train, "shared_writable_memory", expected=False, path="train")
    _require_bool(train, "isolated_branch_per_rollout", expected=True, path="train")
    _validate_string_list(train, "allowed_splits", path="train", exact=("train",))
    _require_str(
        train,
        "trajectory_source",
        path="train",
        allowed=("native_policy_sampling",),
    )
    _require_bool(train, "read_raw_precision_stream", expected=True, path="train")
    _require_bool(train, "json_traces_audit_only", expected=True, path="train")
    _require_str(train, "precision_source", path="train", allowed=("raw_stream",))
    _require_bool(train, "whole_group_drop_on_any_invalid", expected=True, path="train")
    reward_min = _require_number(train, "reward_min", path="train")
    reward_max = _require_number(train, "reward_max", path="train")
    if reward_min != 0.0 or reward_max != 1.0:
        _config_error(
            "train reward range must be exactly [0.0, 1.0]",
            reward_min=reward_min,
            reward_max=reward_max,
        )
    tolerance = _require_number(train, "reward_tolerance", path="train", strict_minimum=True, minimum=0.0)
    if tolerance != 1e-9:
        _config_error(
            "train.reward_tolerance must equal 1e-9",
            actual=tolerance,
        )
    _validate_string_list(
        train,
        "mask_roles_excluded",
        path="train",
        exact=REQUIRED_EXCLUDED_ROLES,
    )
    _require_str(
        train,
        "required_sampled_role",
        path="train",
        allowed=("assistant_sampled",),
    )
    _require_str(
        train,
        "observation_scope_required",
        path="train",
        allowed=("full",),
    )
    _require_bool(train, "require_immutable_tool_receipts", expected=True, path="train")
    _require_bool(train, "require_tool_operations_resolved", expected=True, path="train")
    if "assistant_sampled" in train["mask_roles_excluded"]:
        _config_error("assistant_sampled must never be excluded from the loss mask")
    return cleaned


def load_and_validate_training_config(
    source: Path | str | Mapping[str, Any] | None = None,
    *,
    expected_digest: str | None = None,
    require_pinned_digest: bool = True,
) -> LoadedTrainingConfig:
    """Load + strictly validate the frozen training config and compute its digest.

    ``source`` defaults to the packaged ``configs/prime_rl_recheck_v1.toml``.
    Any unknown key, wrong type, or tampered parameter raises
    ``RECHECK_E_TRAINING_CONFIG_INVALID``.  When ``require_pinned_digest`` is
    true (default) the canonical digest must equal the pinned
    :data:`TRAINING_CONFIG_SHA256`.
    """
    if source is None:
        source = TRAINING_CONFIG_PATH
    data, source_path = _read_config_source(source)
    cleaned = validate_training_config(data)
    digest = canonical_config_digest(cleaned)
    if require_pinned_digest and digest != TRAINING_CONFIG_SHA256:
        _config_error(
            "Training config canonical digest does not match pinned frozen digest",
            expected=TRAINING_CONFIG_SHA256,
            actual=digest,
        )
    if expected_digest is not None and digest != expected_digest:
        _config_error(
            "Training config digest does not match expected digest",
            expected=expected_digest,
            actual=digest,
        )
    return LoadedTrainingConfig(
        data=cleaned,
        digest=digest,
        config_id=TRAINING_CONFIG_ID,
        source_path=source_path,
    )


# ---------------------------------------------------------------------------
# Stack lock verification
# ---------------------------------------------------------------------------


def verify_training_stack_lock(
    lock: TrainingStackLock | Mapping[str, Any] | None = None,
    *,
    config_path: Path | str | None = None,
    require_pinned: bool = True,
) -> dict[str, Any]:
    """Verify the pinned training stack lock and its frozen training config.

    Returns a machine-readable verification report or raises
    ``RECHECK_E_TRAINING_LOCK_INVALID`` / ``RECHECK_E_TRAINING_CONFIG_INVALID``.
    """
    if lock is None:
        resolved = PINNED_TRAINING_STACK_LOCK
    elif isinstance(lock, TrainingStackLock):
        resolved = lock
    elif isinstance(lock, Mapping):
        try:
            resolved = TrainingStackLock(**dict(lock))
        except TypeError as exc:
            _lock_error(f"Invalid training stack lock fields: {exc}")
    else:
        _lock_error("lock must be a TrainingStackLock or mapping")

    _validate_lock_shape(resolved)
    if require_pinned:
        pinned = PINNED_TRAINING_STACK_LOCK
        for field_name in (
            "prime_rl_repo",
            "prime_rl_commit",
            "prime_rl_version",
            "verifiers_commit",
            "verifiers_version",
            "verifiers_wheel_sha256",
            "python_version",
            "config_sha256",
            "prime_rl_verifiers_requirement",
            "prime_rl_verifiers_submodule_commit",
            "verifiers_pin_descendant_of_submodule",
            "harbor_extra_pinned",
            "prime_rl_python_requirement",
        ):
            actual = getattr(resolved, field_name)
            expected = getattr(pinned, field_name)
            if actual != expected:
                _lock_error(
                    f"Training stack lock field {field_name} does not match pinned value",
                    field=field_name,
                    expected=expected,
                    actual=actual,
                )

    if not verifiers_version_satisfies_prime_rl_constraint(resolved.verifiers_version):
        _lock_error(
            "Locked verifiers version does not satisfy prime-rl requirement",
            verifiers_version=resolved.verifiers_version,
            requirement=resolved.prime_rl_verifiers_requirement,
        )

    if config_path is None:
        config = load_and_validate_training_config(
            expected_digest=resolved.config_sha256,
            require_pinned_digest=require_pinned,
        )
    else:
        config = load_and_validate_training_config(
            config_path,
            expected_digest=resolved.config_sha256,
            require_pinned_digest=require_pinned,
        )
    config_stack = config.data["stack"]
    stack_matches = (
        config_stack["prime_rl_repo"] == resolved.prime_rl_repo
        and config_stack["prime_rl_commit"] == resolved.prime_rl_commit
        and config_stack["prime_rl_version"] == resolved.prime_rl_version
        and config_stack["verifiers_commit"] == resolved.verifiers_commit
        and config_stack["verifiers_version"] == resolved.verifiers_version
        and config_stack["verifiers_wheel_sha256"] == resolved.verifiers_wheel_sha256
        and config_stack["python_version"] == resolved.python_version
    )
    if not stack_matches:
        _lock_error("Training config stack section does not match training stack lock")

    return {
        "verified": True,
        "lock": resolved.to_dict(),
        "config_digest": config.digest,
        "config_id": config.config_id,
        "config_path": config.source_path,
        "checks": [
            "lock_shape",
            "pinned_constants",
            "verifiers_constraint_compatibility",
            "config_schema_validation",
            "config_canonical_digest",
            "config_stack_matches_lock",
        ],
        "prime_rl_verifiers_requirement_satisfied": True,
    }


# ---------------------------------------------------------------------------
# Live Verifiers compatibility check (used in @pytest.mark.verifiers tests)
# ---------------------------------------------------------------------------


def check_installed_verifiers_compatibility() -> dict[str, Any]:
    """Check the *installed* ``verifiers`` package against the pinned lock.

    Uses only standard-library metadata APIs so this module stays importable
    without Verifiers installed.  In a core-only environment it returns
    ``{"installed": False, "compatible": False, ...}`` without importing
    ``verifiers``.
    """
    result: dict[str, Any] = {
        "installed": False,
        "compatible": False,
        "expected_version": PINNED_VERIFIERS_VERSION,
        "expected_commit": PINNED_VERIFIERS_COMMIT,
        "expected_wheel_sha256": PINNED_VERIFIERS_WHEEL_SHA256,
        "expected_python_version": PINNED_PYTHON_VERSION,
        "prime_rl_verifiers_requirement": PINNED_PRIME_RL_VERIFIERS_REQUIREMENT,
        "installed_version": None,
        "version_matches": False,
        "requires_python_satisfied": False,
        "harbor_extra_available": False,
        "harbor_extra_pin_matches": False,
        "v1_import_ok": False,
    }
    try:
        spec = importlib.util.find_spec("verifiers")
    except (ImportError, ValueError):
        spec = None
    if spec is None:
        result["reason"] = "verifiers_not_installed"
        return result

    result["installed"] = True
    try:
        dist = importlib.metadata.distribution("verifiers")
    except importlib.metadata.PackageNotFoundError:
        result["reason"] = "verifiers_distribution_metadata_missing"
        return result

    version = dist.version
    result["installed_version"] = version
    result["version_matches"] = version == PINNED_VERIFIERS_VERSION
    result["version_satisfies_prime_rl_requirement"] = (
        verifiers_version_satisfies_prime_rl_constraint(version)
    )
    metadata = dist.metadata
    requires_python = metadata.get("Requires-Python") or ""
    result["requires_python"] = requires_python
    result["requires_python_satisfied"] = python_version_satisfies_requirement(
        requires_python, (3, 12, 0)
    )
    extras = set(metadata.get_all("Provides-Extra") or [])
    result["harbor_extra_available"] = "harbor" in extras
    harbor_requires = [
        req
        for req in (metadata.get_all("Requires-Dist") or [])
        if "harbor" in req.lower() and "extra == 'harbor'" in req.replace('"', "'").lower()
    ]
    result["harbor_extra_pin_matches"] = any(
        f"harbor=={PINNED_HARBOR_EXTRA_VERSION}" in req.replace(" ", "")
        for req in harbor_requires
    )
    # A live import of the v1 API expected by prime-rl (lazy; only when installed).
    try:
        import verifiers.v1 as _vf_v1  # type: ignore[import-not-found]  # noqa: F401

        result["v1_import_ok"] = True
    except Exception as exc:  # noqa: BLE001
        result["v1_import_error"] = f"{type(exc).__name__}: {exc}"
    result["compatible"] = bool(
        result["version_matches"]
        and result["version_satisfies_prime_rl_requirement"]
        and result["requires_python_satisfied"]
        and result["harbor_extra_available"]
        and result["harbor_extra_pin_matches"]
        and result["v1_import_ok"]
    )
    result["reason"] = "ok" if result["compatible"] else "incompatible"
    return result


__all__ = [
    "ALLOWED_OPEN_WEIGHT_MODELS",
    "LoadedTrainingConfig",
    "PINNED_HARBOR_EXTRA_VERSION",
    "PINNED_PRIME_RL_COMMIT",
    "PINNED_PRIME_RL_PYTHON_REQUIREMENT",
    "PINNED_PRIME_RL_REPO",
    "PINNED_PRIME_RL_VERIFIERS_REQUIREMENT",
    "PINNED_PRIME_RL_VERIFIERS_SUBMODULE_COMMIT",
    "PINNED_PRIME_RL_VERSION",
    "PINNED_PYTHON_VERSION",
    "PINNED_TRAINING_STACK_LOCK",
    "PINNED_VERIFIERS_COMMIT",
    "PINNED_VERIFIERS_VERSION",
    "PINNED_VERIFIERS_WHEEL_SHA256",
    "REQUIRED_EXCLUDED_ROLES",
    "TRAINING_CONFIG_FILENAME",
    "TRAINING_CONFIG_ID",
    "TRAINING_CONFIG_PATH",
    "TRAINING_CONFIG_SCHEMA_VERSION",
    "TRAINING_CONFIG_SHA256",
    "TrainingStackLock",
    "canonical_config_digest",
    "check_installed_verifiers_compatibility",
    "load_and_validate_training_config",
    "pinned_training_stack_lock",
    "python_version_satisfies_requirement",
    "validate_training_config",
    "verifiers_version_satisfies_prime_rl_constraint",
    "verify_training_stack_lock",
]
