"""Tests for the pinned prime-rl + Verifiers lock and frozen training config."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from recheck.protocol.errors import ProtocolError, ProtocolErrorCode
from recheck.training.lock import (
    PINNED_HARBOR_EXTRA_VERSION,
    PINNED_PRIME_RL_COMMIT,
    PINNED_PRIME_RL_PYTHON_REQUIREMENT,
    PINNED_PRIME_RL_REPO,
    PINNED_PRIME_RL_VERIFIERS_REQUIREMENT,
    PINNED_PRIME_RL_VERIFIERS_SUBMODULE_COMMIT,
    PINNED_PRIME_RL_VERSION,
    PINNED_PYTHON_VERSION,
    PINNED_TRAINING_STACK_LOCK,
    PINNED_VERIFIERS_COMMIT,
    PINNED_VERIFIERS_VERSION,
    PINNED_VERIFIERS_WHEEL_SHA256,
    TRAINING_CONFIG_PATH,
    TRAINING_CONFIG_SHA256,
    TrainingStackLock,
    canonical_config_digest,
    check_installed_verifiers_compatibility,
    load_and_validate_training_config,
    python_version_satisfies_requirement,
    validate_training_config,
    verifiers_version_satisfies_prime_rl_constraint,
    verify_training_stack_lock,
)
from recheck.verifiers_lock import (
    VERIFIERS_LOCKED_COMMIT,
    VERIFIERS_WHEEL_SHA256,
    VERIFIERS_WHEEL_VERSION,
)


def _default_config() -> dict:
    return copy.deepcopy(load_and_validate_training_config().data)


def test_pinned_stack_lock_matches_verifiers_lock_module_and_metadata() -> None:
    lock = PINNED_TRAINING_STACK_LOCK
    assert lock.prime_rl_repo == PINNED_PRIME_RL_REPO == "https://github.com/PrimeIntellect-ai/prime-rl"
    assert lock.prime_rl_commit == PINNED_PRIME_RL_COMMIT == "ff2c42a4d7de570812395237faf840e39b420535"
    assert len(lock.prime_rl_commit) == 40
    assert lock.prime_rl_version == PINNED_PRIME_RL_VERSION == "0.12.0"
    assert lock.verifiers_commit == PINNED_VERIFIERS_COMMIT == VERIFIERS_LOCKED_COMMIT
    assert lock.verifiers_version == PINNED_VERIFIERS_VERSION == VERIFIERS_WHEEL_VERSION == "0.5.2.dev29"
    assert lock.verifiers_wheel_sha256 == PINNED_VERIFIERS_WHEEL_SHA256 == VERIFIERS_WHEEL_SHA256
    assert len(lock.verifiers_wheel_sha256) == 64
    assert lock.python_version == PINNED_PYTHON_VERSION == "3.12"
    assert lock.config_sha256 == TRAINING_CONFIG_SHA256
    assert lock.prime_rl_verifiers_requirement == PINNED_PRIME_RL_VERIFIERS_REQUIREMENT
    assert lock.prime_rl_verifiers_requirement == "verifiers[harbor]>=0.5.1"
    assert lock.prime_rl_verifiers_submodule_commit == PINNED_PRIME_RL_VERIFIERS_SUBMODULE_COMMIT
    assert len(lock.prime_rl_verifiers_submodule_commit) == 40
    assert lock.verifiers_pin_descendant_of_submodule is True
    assert lock.harbor_extra_pinned == PINNED_HARBOR_EXTRA_VERSION == "0.24.0"
    assert lock.prime_rl_python_requirement == PINNED_PRIME_RL_PYTHON_REQUIREMENT == "~=3.12.0"
    assert verifiers_version_satisfies_prime_rl_constraint("0.5.2.dev29") is True
    assert verifiers_version_satisfies_prime_rl_constraint("0.5.1") is True
    assert verifiers_version_satisfies_prime_rl_constraint("0.5.0") is False
    assert python_version_satisfies_requirement("<3.15,>=3.11", (3, 12, 0)) is True
    assert python_version_satisfies_requirement("~=3.12.0", (3, 12, 0)) is True
    assert python_version_satisfies_requirement("~=3.12.0", (3, 13, 0)) is False
    assert python_version_satisfies_requirement(">=3.11,<3.12", (3, 12, 0)) is False


def test_verify_training_stack_lock_default_and_mapping() -> None:
    result = verify_training_stack_lock()
    assert result["verified"] is True
    assert result["config_digest"] == TRAINING_CONFIG_SHA256
    assert result["lock"]["prime_rl_commit"] == PINNED_PRIME_RL_COMMIT
    assert result["lock"]["verifiers_commit"] == PINNED_VERIFIERS_COMMIT
    assert result["lock"]["verifiers_version"] == PINNED_VERIFIERS_VERSION
    assert result["prime_rl_verifiers_requirement_satisfied"] is True
    assert "config_canonical_digest" in result["checks"]
    # Mapping form is accepted and verified identically.
    result_from_mapping = verify_training_stack_lock(PINNED_TRAINING_STACK_LOCK.to_dict())
    assert result_from_mapping["verified"] is True
    assert result_from_mapping["config_digest"] == TRAINING_CONFIG_SHA256


@pytest.mark.parametrize(
    "field_name,bad_value",
    [
        ("prime_rl_repo", "https://github.com/example/fake-prime-rl"),
        ("prime_rl_commit", "0" * 40),
        ("prime_rl_version", "0.11.0"),
        ("verifiers_commit", "1" * 40),
        ("verifiers_version", "0.5.1"),
        ("verifiers_wheel_sha256", "f" * 64),
        ("python_version", "3.13"),
        ("config_sha256", "sha256:" + "0" * 64),
        ("prime_rl_verifiers_requirement", "verifiers>=99.0"),
        ("prime_rl_verifiers_submodule_commit", "2" * 40),
        ("verifiers_pin_descendant_of_submodule", False),
        ("harbor_extra_pinned", "0.23.0"),
        ("prime_rl_python_requirement", "~=3.13.0"),
    ],
)
def test_tampered_lock_fields_rejected(field_name: str, bad_value: object) -> None:
    tampered = PINNED_TRAINING_STACK_LOCK.to_dict()
    tampered[field_name] = bad_value
    with pytest.raises(ProtocolError) as exc_info:
        verify_training_stack_lock(tampered)
    assert exc_info.value.code in {
        ProtocolErrorCode.TRAINING_LOCK_INVALID,
        ProtocolErrorCode.TRAINING_CONFIG_INVALID,
        ProtocolErrorCode.INVALID_HASH_FORMAT,
    }


def test_lock_shape_rejects_malformed_values() -> None:
    with pytest.raises(ProtocolError) as exc_info:
        verify_training_stack_lock(
            TrainingStackLock(
                prime_rl_commit="not-a-sha",
                config_sha256="sha256:" + "0" * 64,
            )
        )
    assert exc_info.value.code == ProtocolErrorCode.TRAINING_LOCK_INVALID


def test_frozen_training_config_values_and_digest() -> None:
    loaded = load_and_validate_training_config()
    assert loaded.config_id == "prime_rl_recheck_v1"
    assert loaded.digest == TRAINING_CONFIG_SHA256
    assert loaded.digest == canonical_config_digest(loaded.data)
    assert len(loaded.digest) == 7 + 64
    train = loaded.train
    assert train["max_steps"] == 1
    assert train["group_size"] == 4 and train["group_size"] >= 4
    assert train["shared_writable_memory"] is False
    assert train["isolated_branch_per_rollout"] is True
    assert train["allowed_splits"] == ["train"]
    assert train["mask_roles_excluded"] == ["system", "user", "tool", "template", "reviewer"]
    assert train["required_sampled_role"] == "assistant_sampled"
    assert train["read_raw_precision_stream"] is True
    assert train["json_traces_audit_only"] is True
    assert train["precision_source"] == "raw_stream"
    assert train["whole_group_drop_on_any_invalid"] is True
    assert train["reward_min"] == 0.0 and train["reward_max"] == 1.0
    assert train["reward_tolerance"] == 1e-9
    assert train["trajectory_source"] == "native_policy_sampling"
    assert loaded.model["base_model"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert loaded.model["open_weights"] is True
    assert loaded.data["hardware"]["gpu_count"] == 8
    assert "RTX 3090" in loaded.data["hardware"]["gpu_model"]
    assert loaded.stack["prime_rl_commit"] == PINNED_PRIME_RL_COMMIT
    assert loaded.stack["verifiers_version"] == PINNED_VERIFIERS_VERSION
    assert TRAINING_CONFIG_PATH.is_file()


def _mutate(path: tuple[str, ...], value: object) -> dict:
    data = _default_config()
    cursor = data
    for key in path[:-1]:
        cursor = cursor[key]
    cursor[path[-1]] = value
    return data


@pytest.mark.parametrize(
    "path,value",
    [
        (("schema_version",), "recheck.training.v999"),
        (("config_id",), "other_config"),
        (("target_stage",), "P6.1"),
        (("stack", "prime_rl_commit"), "0" * 40),
        (("stack", "verifiers_version"), "0.5.1"),
        (("stack", "python_version"), "3.13"),
        (("compatibility", "prime_rl_verifiers_requirement"), "verifiers>=99"),
        (("compatibility", "verifiers_pin_descendant_of_submodule"), False),
        (("hardware", "gpu_count"), 4),
        (("hardware", "gpu_model"), "NVIDIA A100"),
        (("hardware", "gpu_vram_gb"), 16),
        (("hardware", "target_host_alias"), "other-host"),
        (("model", "open_weights"), False),
        (("model", "base_model"), "gpt-4o"),
        (("model", "policy_model_id"), "Qwen/Qwen3-1.7B"),
        (("policy", "policy_version"), ""),
        (("train", "mode"), "sft"),
        (("train", "max_steps"), 2),
        (("train", "group_size"), 3),
        (("train", "learning_rate"), 0.0),
        (("train", "shared_writable_memory"), True),
        (("train", "isolated_branch_per_rollout"), False),
        (("train", "allowed_splits"), ["train", "dev"]),
        (("train", "trajectory_source"), "external_session"),
        (("train", "read_raw_precision_stream"), False),
        (("train", "json_traces_audit_only"), False),
        (("train", "precision_source"), "rounded_audit_json"),
        (("train", "whole_group_drop_on_any_invalid"), False),
        (("train", "reward_max"), 2.0),
        (("train", "reward_min"), 0.1),
        (("train", "reward_tolerance"), 1e-6),
        (("train", "mask_roles_excluded"), ["system", "user", "tool", "template"]),
        (
            ("train", "mask_roles_excluded"),
            ["system", "user", "tool", "template", "reviewer", "assistant_sampled"],
        ),
        (("train", "required_sampled_role"), "assistant"),
        (("train", "observation_scope_required"), "partial"),
        (("train", "require_immutable_tool_receipts"), False),
        (("train", "require_tool_operations_resolved"), False),
    ],
)
def test_invalid_config_mutations_rejected(path: tuple[str, ...], value: object) -> None:
    mutated = _mutate(path, value)
    with pytest.raises(ProtocolError) as exc_info:
        validate_training_config(mutated)
    assert exc_info.value.code == ProtocolErrorCode.TRAINING_CONFIG_INVALID


def test_unknown_config_keys_rejected() -> None:
    data = _default_config()
    data["train"]["unexpected_key"] = 1
    with pytest.raises(ProtocolError) as exc1:
        validate_training_config(data)
    assert exc1.value.code == ProtocolErrorCode.TRAINING_CONFIG_INVALID

    data = _default_config()
    data["unexpected_section"] = {}
    with pytest.raises(ProtocolError) as exc2:
        validate_training_config(data)
    assert exc2.value.code == ProtocolErrorCode.TRAINING_CONFIG_INVALID


def test_config_file_tamper_and_reformat(tmp_path: Path) -> None:
    original = TRAINING_CONFIG_PATH.read_text(encoding="utf-8")
    # Reformatting (extra blank lines/comments) preserves canonical digest.
    reformatted = "# comment\n\n" + original.replace("\n", "\n\n", 1)
    reformatted_path = tmp_path / "reformatted.toml"
    reformatted_path.write_text(reformatted, encoding="utf-8")
    loaded = load_and_validate_training_config(reformatted_path)
    assert loaded.digest == TRAINING_CONFIG_SHA256

    # A valid-but-different parameter yields schema validation failure.
    invalid_path = tmp_path / "invalid.toml"
    invalid_path.write_text(original.replace("group_size = 4", "group_size = 3"), encoding="utf-8")
    with pytest.raises(ProtocolError) as exc1:
        load_and_validate_training_config(invalid_path)
    assert exc1.value.code == ProtocolErrorCode.TRAINING_CONFIG_INVALID

    # A schema-valid change (learning_rate) is still rejected by pinned digest.
    digest_tamper_path = tmp_path / "digest_tamper.toml"
    digest_tamper_path.write_text(
        original.replace("learning_rate = 1.0e-6", "learning_rate = 2.0e-6"),
        encoding="utf-8",
    )
    with pytest.raises(ProtocolError) as exc2:
        load_and_validate_training_config(digest_tamper_path)
    assert exc2.value.code == ProtocolErrorCode.TRAINING_CONFIG_INVALID

    # Malformed TOML rejected.
    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_text("this is not = [valid toml", encoding="utf-8")
    with pytest.raises(ProtocolError) as exc3:
        load_and_validate_training_config(bad_toml)
    assert exc3.value.code == ProtocolErrorCode.TRAINING_CONFIG_INVALID


def test_expected_digest_argument_rejects_mismatch() -> None:
    with pytest.raises(ProtocolError) as exc_info:
        load_and_validate_training_config(
            expected_digest="sha256:" + "0" * 64,
            require_pinned_digest=False,
        )
    assert exc_info.value.code == ProtocolErrorCode.TRAINING_CONFIG_INVALID


def test_core_training_modules_import_without_verifiers_or_prime_rl() -> None:
    code = (
        "import sys\n"
        "import recheck.training\n"
        "import recheck.training.lock as lock\n"
        "import recheck.training.admission\n"
        "import recheck.training.lineage\n"
        "import recheck.training.p61_audit\n"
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


def test_installed_verifiers_compatibility_not_installed_branch(monkeypatch: pytest.MonkeyPatch) -> None:
    import recheck.training.lock as lock_module

    monkeypatch.setattr(lock_module.importlib.util, "find_spec", lambda name: None)
    result = lock_module.check_installed_verifiers_compatibility()
    assert result["installed"] is False
    assert result["compatible"] is False
    assert result["reason"] == "verifiers_not_installed"
    assert result["version_matches"] is False


@pytest.mark.verifiers
def test_live_verifiers_compatibility_matches_lock() -> None:
    # Run in a child process so importing verifiers.v1 never pollutes the
    # shared pytest process (existing core import-isolation tests assert that
    # the parent process does not have verifiers loaded).
    import json

    code = (
        "import json\n"
        "from recheck.training.lock import check_installed_verifiers_compatibility\n"
        "print(json.dumps(check_installed_verifiers_compatibility(), sort_keys=True))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    result = json.loads(lines[-1])
    assert result["installed"] is True, result
    assert result["compatible"] is True, result
    assert result["installed_version"] == PINNED_VERIFIERS_VERSION
    assert result["version_matches"] is True
    assert result["version_satisfies_prime_rl_requirement"] is True
    assert result["requires_python_satisfied"] is True
    assert result["harbor_extra_available"] is True
    assert result["harbor_extra_pin_matches"] is True
    assert result["v1_import_ok"] is True
    assert result["reason"] == "ok"
    assert result["expected_commit"] == PINNED_VERIFIERS_COMMIT
    assert result["expected_wheel_sha256"] == PINNED_VERIFIERS_WHEEL_SHA256


def test_gpu_target_host_alias_is_accurate() -> None:
    loaded = load_and_validate_training_config()
    assert loaded.data["hardware"]["target_host_alias"] == "gpu-baremetal-8x3090"
    assert loaded.data["hardware"]["target_host_alias"] != "work-server"
    assert loaded.data["hardware"]["gpu_count"] == 8
    assert "RTX 3090" in loaded.data["hardware"]["gpu_model"]

    mutated = _mutate(("hardware", "target_host_alias"), "work-server")
    with pytest.raises(ProtocolError) as exc_info:
        validate_training_config(mutated)
    assert exc_info.value.code == ProtocolErrorCode.TRAINING_CONFIG_INVALID
