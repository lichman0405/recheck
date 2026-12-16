"""Comprehensive offline tests for frozen blind-split (`recheck-split-v1`) and private key interface."""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path
import random

import pytest

from recheck.cli import build_parser
from recheck.protocol import (
    DEFAULT_SPLIT_RATIOS,
    PUBLIC_TEST_SPLIT_KEY,
    SPLIT_ALGORITHM_VERSION,
    SPLIT_TOTAL_BPS,
    FormalCallbackKeyProvider,
    FormalKeyFileProvider,
    ProtocolError,
    ProtocolErrorCode,
    PublicTestKeyProvider,
    ScenarioDescriptor,
    SplitRatios,
    assert_no_secret_leakage,
    assign_bucket_from_uint64,
    assign_splits,
    build_atomic_groups,
    compute_group_split,
    encode_split_message,
    scan_for_secret_leakage,
    validate_against_schema,
)


def _reference_scenarios() -> list[ScenarioDescriptor]:
    """Fixed scenario set covering independent families, cross-family shared source,
    same-family cross-source, transitive chains, and paired variants."""
    return [
        # Group 1: single independent materials family
        ScenarioDescriptor(
            scenario_id="mat_indep_01",
            domain="materials",
            family_id="fam_mat_indep_01",
            raw_source_ids=("src_mat_01",),
        ),
        # Group 2: paired base + variant sharing family_id and pair_id
        ScenarioDescriptor(
            scenario_id="mat_pair_02_base",
            domain="materials",
            family_id="fam_mat_02",
            raw_source_ids=("src_mat_02",),
            pair_id="pair_mat_02",
        ),
        ScenarioDescriptor(
            scenario_id="mat_pair_02_var",
            domain="materials",
            family_id="fam_mat_02",
            raw_source_ids=("src_mat_02",),
            pair_id="pair_mat_02",
        ),
        # Group 3: CROSS-FAMILY SAME-SOURCE (different family_ids, shared raw_source_id)
        ScenarioDescriptor(
            scenario_id="mat_crossfam_a",
            domain="materials",
            family_id="fam_cross_alpha",
            raw_source_ids=("src_shared_instrument_9", "src_extra_a"),
        ),
        ScenarioDescriptor(
            scenario_id="mat_crossfam_b",
            domain="materials",
            family_id="fam_cross_beta",
            raw_source_ids=("src_shared_instrument_9", "src_extra_b"),
        ),
        # Group 4: SAME-FAMILY CROSS-SOURCE (same family_id, distinct raw_source_ids)
        ScenarioDescriptor(
            scenario_id="sw_samefam_a",
            domain="software",
            family_id="fam_sw_shared",
            raw_source_ids=("src_repo_x",),
        ),
        ScenarioDescriptor(
            scenario_id="sw_samefam_b",
            domain="software",
            family_id="fam_sw_shared",
            raw_source_ids=("src_repo_y",),
        ),
        # Group 5: 3-hop TRANSITIVE CLOSURE (s1 --source--> s2 --family--> s3 --pair--> s4)
        ScenarioDescriptor(
            scenario_id="sw_chain_1",
            domain="software",
            family_id="fam_chain_1",
            raw_source_ids=("src_chain_bridge",),
        ),
        ScenarioDescriptor(
            scenario_id="sw_chain_2",
            domain="software",
            family_id="fam_chain_mid",
            raw_source_ids=("src_chain_bridge",),
        ),
        ScenarioDescriptor(
            scenario_id="sw_chain_3",
            domain="software",
            family_id="fam_chain_mid",
            raw_source_ids=("src_chain_other",),
            pair_id="pair_chain_tail",
        ),
        ScenarioDescriptor(
            scenario_id="sw_chain_4",
            domain="software",
            family_id="fam_chain_tail",
            raw_source_ids=("src_chain_leaf",),
            pair_id="pair_chain_tail",
        ),
        # Additional independent groups so the fixed test vector exercises train, dev, and blind buckets.
        *[
            ScenarioDescriptor(
                scenario_id=f"mat_extra_{i:02d}",
                domain="materials",
                family_id=f"fam_mat_extra_{i:02d}",
                raw_source_ids=(f"src_mat_extra_{i:02d}",),
            )
            for i in range(1, 21)
        ],
    ]


def test_default_ratios_and_validation() -> None:
    assert DEFAULT_SPLIT_RATIOS.train_bps == 6000
    assert DEFAULT_SPLIT_RATIOS.dev_bps == 2000
    assert DEFAULT_SPLIT_RATIOS.blind_bps == 2000

    custom = SplitRatios(train_bps=7000, dev_bps=1500, blind_bps=1500)
    assert custom.train_bps + custom.dev_bps + custom.blind_bps == SPLIT_TOTAL_BPS

    with pytest.raises(ProtocolError) as exc_info:
        SplitRatios(train_bps=5000, dev_bps=2000, blind_bps=2000)
    assert exc_info.value.code == ProtocolErrorCode.SPLIT_CONFIG_INVALID

    with pytest.raises(ProtocolError) as exc_info:
        SplitRatios(train_bps=True, dev_bps=0, blind_bps=9999)  # type: ignore[arg-type]
    assert exc_info.value.code == ProtocolErrorCode.SPLIT_CONFIG_INVALID


def test_exact_integer_threshold_boundaries() -> None:
    scale = 1 << 64
    # For 60/20/20:
    # train_upper = 6000 * 2^64, dev_upper = 8000 * 2^64.
    # Exact boundary u where u * 10000 >= 6000 * 2^64:
    # ceil(0.6 * 2^64) = (6000 * scale + 9999) // 10000
    u_train_boundary = (6000 * scale + 9999) // 10000
    assert assign_bucket_from_uint64(0) == "train"
    assert assign_bucket_from_uint64(u_train_boundary - 1) == "train"
    assert assign_bucket_from_uint64(u_train_boundary) == "dev"

    u_dev_boundary = (8000 * scale + 9999) // 10000
    assert assign_bucket_from_uint64(u_dev_boundary - 1) == "dev"
    assert assign_bucket_from_uint64(u_dev_boundary) == "blind"
    assert assign_bucket_from_uint64(scale - 1) == "blind"

    # Degenerate ratios
    assert assign_bucket_from_uint64(scale - 1, SplitRatios(train_bps=10000, dev_bps=0, blind_bps=0)) == "train"
    assert assign_bucket_from_uint64(0, SplitRatios(train_bps=0, dev_bps=10000, blind_bps=0)) == "dev"
    assert assign_bucket_from_uint64(0, SplitRatios(train_bps=0, dev_bps=0, blind_bps=10000)) == "blind"


def test_transitive_closure_grouping_rules() -> None:
    scenarios = _reference_scenarios()
    groups = build_atomic_groups(scenarios)
    assert len(groups) == 25

    by_member = {sid: g for g in groups for sid in g.scenario_ids}

    # Paired variants in same group
    assert by_member["mat_pair_02_base"].group_id == by_member["mat_pair_02_var"].group_id

    # Cross-family same-source in same group
    assert by_member["mat_crossfam_a"].group_id == by_member["mat_crossfam_b"].group_id
    assert set(by_member["mat_crossfam_a"].family_ids) == {"fam_cross_alpha", "fam_cross_beta"}

    # Same-family cross-source in same group
    assert by_member["sw_samefam_a"].group_id == by_member["sw_samefam_b"].group_id
    assert set(by_member["sw_samefam_a"].raw_source_ids) == {"src_repo_x", "src_repo_y"}

    # 3-hop transitive closure all in same group
    chain_ids = {by_member[f"sw_chain_{i}"].group_id for i in range(1, 5)}
    assert len(chain_ids) == 1

    # Distinct unrelated groups remain distinct
    assert by_member["mat_indep_01"].group_id != by_member["mat_pair_02_base"].group_id
    assert by_member["mat_crossfam_a"].group_id != by_member["sw_samefam_a"].group_id


def test_order_invariance_under_permutations() -> None:
    scenarios = _reference_scenarios()
    provider = PublicTestKeyProvider()
    baseline = assign_splits(scenarios, key_provider=provider, require_formal=False)
    assert validate_against_schema("SplitManifest", baseline.manifest.to_canonical_dict()) == []

    rng = random.Random(20261216)
    for _ in range(20):
        shuffled = list(scenarios)
        rng.shuffle(shuffled)
        # Also reverse raw_source_ids order inside each descriptor
        shuffled_with_rev_sources = [
            ScenarioDescriptor(
                scenario_id=s.scenario_id,
                domain=s.domain,
                family_id=s.family_id,
                raw_source_ids=tuple(reversed(s.raw_source_ids)),
                pair_id=s.pair_id,
            )
            for s in shuffled
        ]
        result = assign_splits(shuffled_with_rev_sources, key_provider=provider, require_formal=False)
        assert result.manifest == baseline.manifest
        assert result.manifest.manifest_digest == baseline.manifest.manifest_digest
        assert result.group_splits == baseline.group_splits
        assert result.scenario_splits == baseline.scenario_splits


def test_fixed_vectors_with_public_test_key() -> None:
    """Verify exact deterministic HMAC-SHA256 vectors against an independent calculation."""
    scenarios = _reference_scenarios()
    provider = PublicTestKeyProvider()
    result = assign_splits(scenarios, key_provider=provider, require_formal=False)

    assert result.manifest.algorithm_version == SPLIT_ALGORITHM_VERSION
    assert result.manifest.key_mode == "public_test"

    # Cross-check every group against independent stdlib HMAC-SHA256 formula.
    for group in result.manifest.groups:
        msg = f"recheck-split-v1\x00group_id\x00{group.group_id}".encode("utf-8")
        assert encode_split_message(group.group_id) == msg
        mac = hmac.new(PUBLIC_TEST_SPLIT_KEY, msg, hashlib.sha256).digest()
        u = int.from_bytes(mac[:8], "big", signed=False)
        scaled = u * 10_000
        expected = "train" if scaled < 6000 * (1 << 64) else "dev" if scaled < 8000 * (1 << 64) else "blind"
        assert result.group_splits[group.group_id] == expected
        assert compute_group_split(group.group_id, PUBLIC_TEST_SPLIT_KEY) == expected
        for sid in group.scenario_ids:
            assert result.scenario_splits[sid] == expected

    # Lock concrete golden vector digest and scenario assignments for regression detection.
    assert set(result.group_splits.values()) == {"train", "dev", "blind"}
    assert result.manifest.manifest_digest == (
        "sha256:d1d02944b07135fee9052482f322ce57c4a26520e7099729bc500ac040d5fd28"
    )
    assert result.scenario_splits == {
        "mat_crossfam_a": "train",
        "mat_crossfam_b": "train",
        "mat_extra_01": "train",
        "mat_extra_02": "blind",
        "mat_extra_03": "train",
        "mat_extra_04": "train",
        "mat_extra_05": "blind",
        "mat_extra_06": "train",
        "mat_extra_07": "train",
        "mat_extra_08": "blind",
        "mat_extra_09": "blind",
        "mat_extra_10": "blind",
        "mat_extra_11": "train",
        "mat_extra_12": "train",
        "mat_extra_13": "dev",
        "mat_extra_14": "train",
        "mat_extra_15": "train",
        "mat_extra_16": "dev",
        "mat_extra_17": "dev",
        "mat_extra_18": "blind",
        "mat_extra_19": "blind",
        "mat_extra_20": "dev",
        "mat_indep_01": "train",
        "mat_pair_02_base": "train",
        "mat_pair_02_var": "train",
        "sw_chain_1": "train",
        "sw_chain_2": "train",
        "sw_chain_3": "train",
        "sw_chain_4": "train",
        "sw_samefam_a": "train",
        "sw_samefam_b": "train",
    }


def test_missing_formal_key_fails_and_never_falls_back(tmp_path: Path) -> None:
    scenarios = _reference_scenarios()

    # 1. None provider rejected
    with pytest.raises(ProtocolError) as exc_info:
        assign_splits(scenarios, key_provider=None, require_formal=True)
    assert exc_info.value.code == ProtocolErrorCode.MISSING_FORMAL_SPLIT_KEY

    # 2. PublicTestKeyProvider forbidden in formal mode
    with pytest.raises(ProtocolError) as exc_info:
        assign_splits(scenarios, key_provider=PublicTestKeyProvider(), require_formal=True)
    assert exc_info.value.code == ProtocolErrorCode.FALLBACK_KEY_FORBIDDEN

    # 3. Formal provider trying to sneak PUBLIC_TEST_SPLIT_KEY bytes -> forbidden
    with pytest.raises(ProtocolError) as exc_info:
        assign_splits(
            scenarios,
            key_provider=FormalCallbackKeyProvider(lambda: PUBLIC_TEST_SPLIT_KEY),
            require_formal=True,
        )
    assert exc_info.value.code == ProtocolErrorCode.FALLBACK_KEY_FORBIDDEN

    # 4. Missing env var
    with pytest.raises(ProtocolError) as exc_info:
        assign_splits(scenarios, key_provider=FormalKeyFileProvider(env={}), require_formal=True)
    assert exc_info.value.code == ProtocolErrorCode.MISSING_FORMAL_SPLIT_KEY

    # 5. Nonexistent key file
    with pytest.raises(ProtocolError) as exc_info:
        assign_splits(
            scenarios,
            key_provider=FormalKeyFileProvider(key_file=tmp_path / "does_not_exist.key"),
            require_formal=True,
        )
    assert exc_info.value.code == ProtocolErrorCode.MISSING_FORMAL_SPLIT_KEY

    # 6. Empty key file
    empty_file = tmp_path / "empty.key"
    empty_file.write_text("   \n", encoding="utf-8")
    with pytest.raises(ProtocolError) as exc_info:
        assign_splits(
            scenarios,
            key_provider=FormalKeyFileProvider(key_file=empty_file),
            require_formal=True,
        )
    assert exc_info.value.code == ProtocolErrorCode.MISSING_FORMAL_SPLIT_KEY

    # 7. Empty callback
    with pytest.raises(ProtocolError) as exc_info:
        assign_splits(scenarios, key_provider=FormalCallbackKeyProvider(lambda: None), require_formal=True)
    assert exc_info.value.code == ProtocolErrorCode.MISSING_FORMAL_SPLIT_KEY


def test_formal_grader_key_works_and_never_leaks(tmp_path: Path) -> None:
    scenarios = _reference_scenarios()
    secret_key = b"codex-grader-only-ephemeral-secret-key-9f8e7d6c5b4a"
    key_file = tmp_path / "grader_private.key"
    key_file.write_bytes(secret_key)

    provider = FormalKeyFileProvider(env={"RECHECK_GRADER_SPLIT_KEY_FILE": str(key_file)})
    result = assign_splits(scenarios, key_provider=provider, require_formal=True)
    assert result.manifest.key_mode == "formal_grader"

    # Verify zero secret leakage across manifest JSON, full result JSON, provider repr/str, and CLI parser.
    serialized_manifest = result.manifest.to_canonical_json()
    serialized_result = json.dumps(result.to_canonical_dict(), ensure_ascii=False)
    provider_text = f"{repr(provider)} {str(provider)}"

    assert_no_secret_leakage(serialized_manifest, secret_key, context="SplitManifest")
    assert_no_secret_leakage(serialized_result, secret_key, context="SplitAssignmentResult")
    assert_no_secret_leakage(provider_text, secret_key, context="FormalKeyFileProvider")

    # Sanity check that leakage scanner actually catches raw, hex, and base64 leaks.
    assert "utf8" in scan_for_secret_leakage(f"leaked={secret_key.decode()}", secret_key)
    assert "hex" in scan_for_secret_leakage(f"leaked={secret_key.hex()}", secret_key)
    with pytest.raises(ProtocolError) as exc_info:
        assert_no_secret_leakage(f"oops {secret_key.hex()}", secret_key)
    assert exc_info.value.code == ProtocolErrorCode.SECRET_LEAKAGE_DETECTED

    # Confirm CLI parser does not expose any split-key CLI option.
    help_text = build_parser().format_help()
    assert "split-key" not in help_text.lower()
    assert "private-key" not in help_text.lower()


def test_formal_file_and_callback_key_providers_are_byte_identical(tmp_path: Path) -> None:
    """Regression for Codex P0.2 review #2: file and callback formal providers must match verbatim."""
    scenarios = _reference_scenarios()
    valid_keys = [
        ("leading_space_32b", b" " + b"x" * 31),
        ("trailing_newline_32b", b"x" * 31 + b"\n"),
        ("leading_and_trailing_ws", b"\t " + b"k" * 28 + b"\r\n"),
        ("ordinary_ascii_key", b"codex-ordinary-formal-key-2026-v1"),
        ("arbitrary_binary_key", bytes(range(32))),
    ]

    for label, raw_key in valid_keys:
        key_file = tmp_path / f"{label}.key"
        key_file.write_bytes(raw_key)

        file_provider = FormalKeyFileProvider(key_file=key_file)
        cb_provider = FormalCallbackKeyProvider(key_file.read_bytes)

        loaded_file = file_provider.load_key_bytes()
        loaded_cb = cb_provider.load_key_bytes()
        assert loaded_file == raw_key
        assert loaded_cb == raw_key
        assert len(loaded_file) == len(loaded_cb) == len(raw_key)

        # Zero drift across 100 fixed groups (exact Codex counterexample metric).
        diffs = sum(
            compute_group_split("grp_" + format(i, "064x"), loaded_file)
            != compute_group_split("grp_" + format(i, "064x"), loaded_cb)
            for i in range(100)
        )
        assert diffs == 0, f"Drift detected for {label}: {diffs}/100"

        # Identical end-to-end assign_splits output.
        res_file = assign_splits(scenarios, key_provider=file_provider, require_formal=True)
        res_cb = assign_splits(scenarios, key_provider=cb_provider, require_formal=True)
        assert res_file == res_cb

    # Invalid / blank inputs must be rejected uniformly by BOTH providers.
    for label, bad_bytes in (("empty", b""), ("spaces_only", b"   "), ("newlines_tabs", b" \t\r\n ")):
        bad_file = tmp_path / f"bad_{label}.key"
        bad_file.write_bytes(bad_bytes)
        with pytest.raises(ProtocolError) as err_file:
            FormalKeyFileProvider(key_file=bad_file).load_key_bytes()
        assert err_file.value.code == ProtocolErrorCode.MISSING_FORMAL_SPLIT_KEY

        with pytest.raises(ProtocolError) as err_cb:
            FormalCallbackKeyProvider(bad_file.read_bytes).load_key_bytes()
        assert err_cb.value.code == ProtocolErrorCode.MISSING_FORMAL_SPLIT_KEY

    # Non-bytes callback return rejected uniformly.
    with pytest.raises(ProtocolError) as err_str:
        FormalCallbackKeyProvider(lambda: "not-bytes").load_key_bytes()  # type: ignore[arg-type,return-value]
    assert err_str.value.code == ProtocolErrorCode.MISSING_FORMAL_SPLIT_KEY

    # Public test key rejected uniformly in formal mode for BOTH file and callback providers.
    pub_file = tmp_path / "public_test.key"
    pub_file.write_bytes(PUBLIC_TEST_SPLIT_KEY)
    with pytest.raises(ProtocolError) as err_pub_file:
        assign_splits(scenarios, key_provider=FormalKeyFileProvider(key_file=pub_file), require_formal=True)
    assert err_pub_file.value.code == ProtocolErrorCode.FALLBACK_KEY_FORBIDDEN

    with pytest.raises(ProtocolError) as err_pub_cb:
        assign_splits(scenarios, key_provider=FormalCallbackKeyProvider(pub_file.read_bytes), require_formal=True)
    assert err_pub_cb.value.code == ProtocolErrorCode.FALLBACK_KEY_FORBIDDEN

