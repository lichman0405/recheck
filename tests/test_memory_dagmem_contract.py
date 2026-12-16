"""Real Rust dagmem CLI JSON contract tests (require RECHECK_DAGMEM_BIN)."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from conftest import require_dagmem_binary

from recheck.memory import (
    DagmemClient,
    collect_binary_manifest,
    run_cli_contract_suite,
)
from recheck.pins import PINNED_UPSTREAM_REPOS

pytestmark = pytest.mark.dagmem


def test_real_dagmem_binary_manifest_and_lock() -> None:
    binary = require_dagmem_binary()
    manifest = collect_binary_manifest(binary)
    assert len(manifest["binary_sha256"]) == 64
    assert manifest["version_output"].startswith("dagmem ")
    assert manifest["locked_repo_commit"] == PINNED_UPSTREAM_REPOS["dagmem"]
    if manifest["repo_head_commit"] is not None:
        assert manifest["repo_head_commit"] == PINNED_UPSTREAM_REPOS["dagmem"]
        assert manifest["repo_head_matches_lock"] is True


def test_real_dagmem_json_contract_suite(tmp_path: Path) -> None:
    binary = require_dagmem_binary()
    result = run_cli_contract_suite(binary, tmp_path)
    failed = [item for item in result["checks"] if not item["passed"]]
    assert not failed, f"contract checks failed: {failed}"
    assert result["passed"] is True
    assert result["check_count"] >= 16
    names = {item["name"] for item in result["checks"]}
    for required in (
        "init",
        "session_start",
        "put",
        "get",
        "search",
        "context",
        "status_set_and_show",
        "review",
        "impact",
        "trace",
        "branch_create_and_list",
        "reindex",
        "verify",
        "error_not_found_exit_2",
        "error_invalid_argument_exit_2",
        "error_already_exists_exit_2",
    ):
        assert required in names


def test_real_dagmem_missing_enumeration_and_exit_code_2(tmp_path: Path) -> None:
    binary = require_dagmem_binary()
    client = DagmemClient(binary, tmp_path / "store")
    client.init()
    session = client.session_start(
        harness="contract", model="m", branch="main", read_check="strict", project="p"
    )["session"]
    err = client.call_raw_error(["get", "--session", session, "--id", "b3:" + "f" * 64])
    assert err["exit_code"] == 2
    assert err["error"]["code"] == "not_found"
    assert isinstance(err["error"]["message"], str)
    bad = client.call_raw_error(
        ["status", "set", "--session", session, "--id", "b3:" + "f" * 64,
         "--status", "invalid", "--reason", "x"]
    )
    assert bad["exit_code"] == 2
    assert bad["error"]["code"] in ("invalid_argument", "not_found")
    # missing store initialization errors with exit code 2 rather than traceback
    uninitialized = DagmemClient(binary, tmp_path / "uninitialized_store")
    err2 = uninitialized.call_raw_error(["verify"])
    assert err2["exit_code"] == 2
    assert err2["error"]["code"] == "not_initialized"
