"""P5.1 frozen split isolation, cross-split contamination and key boundary tests."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import types

import pytest

from recheck.eval.datasets import get_frozen_scenarios, get_materials_scenarios, get_software_scenarios
from recheck.eval.frozen_suite import build_parser, main as frozen_suite_main
from recheck.eval.manifest import (
    assign_frozen_splits,
    build_frozen_manifest,
    verify_frozen_manifest,
    verify_zero_cross_split_reuse,
)
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode
from recheck.protocol.split import (
    DEFAULT_SPLIT_RATIOS,
    PUBLIC_TEST_SPLIT_KEY,
    FormalCallbackKeyProvider,
    FormalKeyFileProvider,
    PublicTestKeyProvider,
    assert_no_secret_leakage,
    assign_splits,
    scan_for_secret_leakage,
)

_BUNDLE_CACHE: dict[str, object] = {}


def _public_bundle():
    if "public" not in _BUNDLE_CACHE:
        scenarios = get_frozen_scenarios()
        assignment, _key = assign_frozen_splits(scenarios, mode="public_test")
        report = verify_zero_cross_split_reuse(scenarios, assignment)
        _BUNDLE_CACHE["public"] = (scenarios, assignment, report)
    return _BUNDLE_CACHE["public"]  # type: ignore[return-value]


def test_public_test_split_60_20_20_and_blind_thresholds() -> None:
    scenarios, assignment, report = _public_bundle()
    manifest = assignment.manifest
    assert manifest.algorithm_version == "recheck-split-v1"
    assert manifest.key_mode == "public_test"
    assert manifest.ratios_bps.train_bps == 6000
    assert manifest.ratios_bps.dev_bps == 2000
    assert manifest.ratios_bps.blind_bps == 2000
    assert report["passed"] is True
    assert report["group_count"] == 900
    assert report["scenario_count"] == 1800
    for domain in ("materials", "software"):
        counts = report["domain_counts"][domain]
        assert counts["scenario_count"] == 900
        assert counts["independent_blind_groups"] >= 60
        assert counts["blind_scenarios"] >= 120
        assert counts["blind_pairs"] >= 60
        assert counts["blind_scenarios"] == 2 * counts["independent_blind_groups"]
        # Every split contains scenarios from both domains.
        assert counts["train_scenarios"] > 0
        assert counts["dev_scenarios"] > 0
        assert counts["blind_scenarios"] > 0
    # Deterministic single assignment, no seed retry.
    assignment2, _ = assign_frozen_splits(scenarios, mode="public_test")
    assert assignment2.manifest.manifest_digest == manifest.manifest_digest
    assert assignment2.scenario_splits == assignment.scenario_splits

    # Base and paired variant always share a split.
    by_group: dict[tuple[str, int], list] = {}
    for item in scenarios:
        by_group.setdefault((item.domain, item.group_index), []).append(item)
    for members in by_group.values():
        base, variant = members
        assert assignment.scenario_splits[base.scenario_id] == assignment.scenario_splits[
            variant.scenario_id
        ]

    # Synthetic thresholds too high fail loudly with reported counts (no search).
    with pytest.raises(ProtocolError) as exc:
        verify_zero_cross_split_reuse(scenarios, assignment, min_blind_groups=999)
    assert exc.value.code == ProtocolErrorCode.SPLIT_CONFIG_INVALID
    assert "domain_counts" in str(exc.value.details) or "domain" in exc.value.details


def test_cross_split_contamination_detected_for_all_entity_kinds() -> None:
    scenarios = get_materials_scenarios()
    assignment, _ = assign_frozen_splits(scenarios, mode="public_test")

    class FakeScenario:
        def __init__(
            self,
            sid: str,
            domain: str,
            family_id: str,
            sources: tuple[str, ...],
            pair_id: str | None,
            pair_role: str = "base",
            content_digest: str = "sha256:" + "a" * 64,
        ) -> None:
            self.scenario_id = sid
            self.domain = domain
            self.family_id = family_id
            self.raw_source_ids = sources
            self.pair_id = pair_id
            self.pair_role = pair_role
            self.content_digest = content_digest

    def make_assignment(split_map: dict[str, str], group_members: list[list[str]]):
        groups = [
            types.SimpleNamespace(
                group_id="grp_" + ("%064x" % idx), scenario_ids=tuple(ids)
            )
            for idx, ids in enumerate(group_members)
        ]
        manifest = types.SimpleNamespace(
            groups=groups,
            algorithm_version="recheck-split-v1",
            key_mode="public_test",
            ratios_bps=DEFAULT_SPLIT_RATIOS,
            manifest_digest="sha256:" + "0" * 64,
        )
        return types.SimpleNamespace(
            manifest=manifest,
            group_splits={g.group_id: "train" for g in groups},
            scenario_splits=split_map,
        )

    base_kwargs = dict(
        domain="materials",
        family_id="fam_other",
        sources=("src_other",),
        pair_id=None,
        content_digest="sha256:" + "b" * 64,
    )

    # Shared family_id across train/blind.
    s1 = FakeScenario("s1", family_id="fam_shared", **{k: v for k, v in base_kwargs.items() if k != "family_id"})
    s2 = FakeScenario(
        "s2",
        domain="materials",
        family_id="fam_shared",
        sources=("src_other2",),
        pair_id=None,
        content_digest="sha256:" + "c" * 64,
    )
    a = make_assignment({"s1": "train", "s2": "blind"}, [["s1"], ["s2"]])
    with pytest.raises(ProtocolError) as exc:
        verify_zero_cross_split_reuse([s1, s2], a)
    assert exc.value.code == ProtocolErrorCode.SPLIT_CONFIG_INVALID
    assert exc.value.details["kind"] == "family_id"

    # Shared raw_source_id across splits.
    s1 = FakeScenario(
        "s3",
        domain="materials",
        family_id="fam_a",
        sources=("src_shared",),
        pair_id=None,
        content_digest="sha256:" + "c" * 64,
    )
    s2 = FakeScenario(
        "s4",
        domain="materials",
        family_id="fam_b",
        sources=("src_shared",),
        pair_id=None,
        content_digest="sha256:" + "d" * 64,
    )
    a = make_assignment({"s3": "train", "s4": "blind"}, [["s3"], ["s4"]])
    with pytest.raises(ProtocolError) as exc:
        verify_zero_cross_split_reuse([s1, s2], a)
    assert exc.value.code == ProtocolErrorCode.SPLIT_CONFIG_INVALID
    assert exc.value.details["kind"] == "raw_source_id"

    # Shared pair_id across splits.
    s1 = FakeScenario(
        "s5",
        domain="materials",
        family_id="fam_c",
        sources=("src_c",),
        pair_id="pair_shared",
        pair_role="base",
        content_digest="sha256:" + "d" * 64,
    )
    s2 = FakeScenario(
        "s6",
        domain="materials",
        family_id="fam_d",
        sources=("src_d",),
        pair_id="pair_shared",
        pair_role="variant",
        content_digest="sha256:" + "e" * 64,
    )
    a = make_assignment({"s5": "train", "s6": "blind"}, [["s5"], ["s6"]])
    with pytest.raises(ProtocolError) as exc:
        verify_zero_cross_split_reuse([s1, s2], a)
    assert exc.value.code == ProtocolErrorCode.SPLIT_CONFIG_INVALID
    assert exc.value.details["kind"] == "pair_id"

    # Duplicate canonical public content across splits (distinct family/source/pair).
    s1 = FakeScenario(
        "s7",
        domain="materials",
        family_id="fam_e",
        sources=("src_e",),
        pair_id=None,
        content_digest="sha256:" + "9" * 64,
    )
    s2 = FakeScenario(
        "s8",
        domain="materials",
        family_id="fam_f",
        sources=("src_f",),
        pair_id=None,
        content_digest="sha256:" + "9" * 64,
    )
    a = make_assignment({"s7": "train", "s8": "blind"}, [["s7"], ["s8"]])
    with pytest.raises(ProtocolError) as exc:
        verify_zero_cross_split_reuse([s1, s2], a, content_digests={"s7": "sha256:" + "9" * 64, "s8": "sha256:" + "9" * 64})
    assert exc.value.code == ProtocolErrorCode.SPLIT_CONFIG_INVALID
    assert exc.value.details["kind"] == "content_digest"

    # Scenarios in the same atomic group must share a split.
    a = make_assignment({"s7": "train", "s8": "blind"}, [["s7", "s8"]])
    with pytest.raises(ProtocolError) as exc:
        verify_zero_cross_split_reuse([s1, s2], a)
    assert exc.value.code == ProtocolErrorCode.SPLIT_CONFIG_INVALID
    assert exc.value.details["kind"] == "group_id"

    # Sanity: assignment for the real pool is clean.
    assert verify_zero_cross_split_reuse(scenarios, assignment)["passed"] is True


def test_formal_key_missing_and_public_key_fallback_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RECHECK_GRADER_SPLIT_KEY_FILE", raising=False)
    scenarios = get_materials_scenarios()

    # Missing env / missing file / blank file all fail loudly.
    for env in ({}, {"RECHECK_GRADER_SPLIT_KEY_FILE": ""}, {"RECHECK_GRADER_SPLIT_KEY_FILE": str(tmp_path / "missing.key")}):
        with pytest.raises(ProtocolError) as exc:
            assign_frozen_splits(scenarios, mode="formal_blind", env=env)
        assert exc.value.code == ProtocolErrorCode.MISSING_FORMAL_SPLIT_KEY

    # Explicit public provider cannot be used for a formal split.
    with pytest.raises(ProtocolError) as exc:
        assign_splits(
            [s.descriptor() for s in scenarios],
            key_provider=PublicTestKeyProvider(),
            require_formal=True,
        )
    assert exc.value.code == ProtocolErrorCode.FALLBACK_KEY_FORBIDDEN

    # Formal provider pointing at a file containing the public test key bytes
    # is explicitly rejected (no fallback).
    public_key_file = tmp_path / "public.key"
    public_key_file.write_bytes(PUBLIC_TEST_SPLIT_KEY)
    with pytest.raises(ProtocolError) as exc:
        assign_frozen_splits(
            scenarios,
            mode="formal_blind",
            env={"RECHECK_GRADER_SPLIT_KEY_FILE": str(public_key_file)},
        )
    assert exc.value.code == ProtocolErrorCode.FALLBACK_KEY_FORBIDDEN

    # CLI never accepts key material on the command line.
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--formal-blind", "--key-file", str(public_key_file), "--out-dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        frozen_suite_main(["--formal-blind", "--mode", "public_test", "--out-dir", str(tmp_path)])
    # Missing formal key via CLI exits code 2 with the frozen error code.
    assert frozen_suite_main(["--formal-blind", "--out-dir", str(tmp_path / "out")]) == 2


def test_formal_key_mechanism_and_zero_leakage(tmp_path: Path) -> None:
    scenarios = get_frozen_scenarios()
    # Ephemeral unit-test-only key bytes; never an official reviewer key and
    # never written into the repository or evidence.
    test_key = hashlib.sha256(b"p51-unit-test-only-ephemeral-formal-key").digest()
    key_file = tmp_path / "ephemeral_split.key"
    key_file.write_bytes(test_key)
    env = {"RECHECK_GRADER_SPLIT_KEY_FILE": str(key_file)}

    assignment, key_bytes = assign_frozen_splits(scenarios, mode="formal_blind", env=env)
    assert key_bytes == test_key
    assert assignment.manifest.key_mode == "formal_grader"
    report = verify_zero_cross_split_reuse(scenarios, assignment)
    assert report["passed"] is True
    assert report["domain_counts"]["materials"]["independent_blind_groups"] >= 60
    assert report["domain_counts"]["software"]["independent_blind_groups"] >= 60

    manifest = build_frozen_manifest(scenarios, assignment)
    assert manifest.split_key_mode == "formal_grader"
    verify_frozen_manifest(manifest, scenarios, assignment)

    manifest_text = json.dumps(manifest.to_dict(), sort_keys=True)
    split_text = json.dumps(report, sort_keys=True)
    for text in (manifest_text, split_text):
        assert scan_for_secret_leakage(text, test_key) == []
        assert_no_secret_leakage(text, test_key, context="formal-artifacts")
        assert test_key.hex() not in text
        assert base64.b64encode(test_key).decode("ascii") not in text

    # Leakage scanner itself catches hex/base64/utf8 forms.
    utf8_key = b"ephemeral-plain-key-text"
    for form in (utf8_key.decode(), utf8_key.hex(), base64.b64encode(utf8_key).decode()):
        with pytest.raises(ProtocolError) as exc:
            assert_no_secret_leakage(f"payload {form} tail", utf8_key)
        assert exc.value.code == ProtocolErrorCode.SECRET_LEAKAGE_DETECTED

    # FormalCallbackKeyProvider also works without fallback and rejects missing.
    cb_assignment = assign_splits(
        [s.descriptor() for s in scenarios],
        key_provider=FormalCallbackKeyProvider(lambda: test_key),
        require_formal=True,
    )
    assert cb_assignment.manifest.key_mode == "formal_grader"
    with pytest.raises(ProtocolError) as exc:
        assign_splits(
            [s.descriptor() for s in scenarios],
            key_provider=FormalCallbackKeyProvider(lambda: None),
            require_formal=True,
        )
    assert exc.value.code == ProtocolErrorCode.MISSING_FORMAL_SPLIT_KEY

    # FormalKeyFileProvider preserves raw binary key bytes exactly.
    odd_key = b" " + b"x" * 31
    odd_file = tmp_path / "odd.key"
    odd_file.write_bytes(odd_key)
    provider = FormalKeyFileProvider(
        env_var="RECHECK_GRADER_SPLIT_KEY_FILE",
        env={"RECHECK_GRADER_SPLIT_KEY_FILE": str(odd_file)},
    )
    assert provider.load_key_bytes() == odd_key
