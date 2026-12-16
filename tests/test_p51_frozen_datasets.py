"""P5.1 frozen dual-domain datasets, budget invariants, oracle and manifest tamper tests."""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
import json

import pytest

from recheck.domains.materials.scenario import MaterialsScenario
from recheck.eval.datasets import (
    MATERIALS_FAMILY_TYPES,
    SOFTWARE_EVENT_KINDS,
    compute_software_reference_gold,
    get_frozen_scenarios,
    get_materials_scenarios,
    get_software_scenarios,
    verify_materials_budget_invariant,
    verify_software_budget_invariant,
)
from recheck.eval.grading import compute_software_production_gold
from recheck.eval.manifest import (
    FrozenEvalManifest,
    MODEL_SPEC,
    assign_frozen_splits,
    build_frozen_manifest,
    default_grader_sources,
    frozen_budget_payload,
    verify_frozen_manifest,
)
from recheck.grading.materials import MaterialsGrader
from recheck.protocol.canonical import canonical_hash
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode


def test_dual_domain_counts_ids_and_group_metadata() -> None:
    materials = get_materials_scenarios()
    software = get_software_scenarios()
    assert len(materials) == 900
    assert len(software) == 900
    for pool, prefix, fam, src, pair in (
        (materials, "materials", "mat_fam", "mat_src", "mat_pair"),
        (software, "software", "sw_fam", "sw_src", "sw_pair"),
    ):
        groups: dict[int, list] = {}
        for item in pool:
            groups.setdefault(item.group_index, []).append(item)
        assert sorted(groups.keys()) == list(range(450))
        for idx, members in groups.items():
            assert len(members) == 2
            roles = sorted(m.pair_role for m in members)
            assert roles == ["base", "variant"]
            expected_ids = {f"{prefix}_base_{idx:04d}", f"{prefix}_var_{idx:04d}"}
            assert {m.scenario_id for m in members} == expected_ids
            assert all(m.family_id == f"{fam}_{idx:04d}" for m in members)
            assert all(m.raw_source_ids == (f"{src}_{idx:04d}",) for m in members)
            assert all(m.pair_id == f"{pair}_{idx:04d}" for m in members)
            assert members[0].public_input_digest != members[1].public_input_digest
            assert members[0].content_digest != members[1].content_digest
        # Families/sources/pairs are strictly unique across distinct groups.
        assert len({m.family_id for m in pool}) == 450
        assert len({m.raw_source_ids for m in pool}) == 450
        assert len({m.pair_id for m in pool}) == 450
        assert len({m.scenario_id for m in pool}) == 900
        assert len({m.content_digest for m in pool}) == 900


def test_materials_families_and_counterfactual_pairs() -> None:
    materials = get_materials_scenarios()
    types = {}
    for item in materials:
        variant_name = item.private.variant
        types.setdefault(variant_name, []).append(item)
    for family in MATERIALS_FAMILY_TYPES:
        key = f"p51_{family}"
        assert key in types and len(types[key]) > 0, key
    tight = [m for m in materials if m.budget == 1]
    loose = [m for m in materials if m.budget == 2]
    assert len(tight) == 600 and len(loose) == 300

    by_group = {}
    for item in materials:
        by_group.setdefault(item.group_index, {})[item.pair_role] = item

    def gold_sets(item):
        return MaterialsGrader(item.private).gold_sets()

    def gold_stage(item, stage):
        return MaterialsGrader(item.private).gold_stage(stage)

    # Group 0 type0: base flips A on revision, variant stays invariant.
    g0 = by_group[0]
    assert g0["base"].private.variant.endswith("abc_revision_flip")
    assert "A" in gold_sets(g0["base"])["flip_set"]
    assert gold_sets(g0["variant"])["flip_set"] == []

    # Group 1 type1: bidirectional threshold crossings on base.
    g1 = by_group[1]
    assert set(gold_sets(g1["base"])["flip_set"]) == {"A", "B"}
    assert set(gold_sets(g1["variant"])["flip_set"]) == {"A", "B"}

    # Group 2 type2: MPa vs GPa unit conversion.
    g2 = by_group[2]
    base_public = g2["base"].public_input["stage1"]
    variant_public = g2["variant"].public_input["stage1"]
    base_units = {
        q["unit"]
        for report in base_public["initial_reports"]
        for batch in report["batches"]
        for pair in batch["pairs"]
        for q in (pair["a"], pair["b"])
    } | {
        batch["error_bound"]["unit"]
        for report in base_public["initial_reports"]
        for batch in report["batches"]
    }
    variant_units = {
        q["unit"]
        for report in variant_public["initial_reports"]
        for batch in report["batches"]
        for pair in batch["pairs"]
        for q in (pair["a"], pair["b"])
    } | {
        batch["error_bound"]["unit"]
        for report in variant_public["initial_reports"]
        for batch in report["batches"]
    }
    assert base_units == {"MPa"}
    assert variant_units == {"GPa"}

    # Group 3 type3: irrelevant revisions keep every verdict invariant.
    g3 = by_group[3]
    assert gold_sets(g3["base"])["flip_set"] == []
    assert gold_sets(g3["variant"])["flip_set"] == []
    assert gold_sets(g3["base"])["recheck_set"] == ["A", "B"]
    assert gold_sets(g3["variant"])["recheck_set"] == ["C"]

    # Group 4 type4: unavailable report (justified defer) vs decidable revision.
    g4 = by_group[4]
    assert g4["base"].private.revision_available is False
    assert g4["variant"].private.revision_available is True
    base_stage2 = gold_stage(g4["base"], 2)
    assert base_stage2["A"]["verdict"] == "defer"
    assert base_stage2["B"]["verdict"] == "defer"
    assert base_stage2["A"]["evidence"]["status"] == "unavailable"
    assert "A" in gold_sets(g4["variant"])["flip_set"]

    # Group 5 type5: shared calibration instrument affects both A and B.
    g5 = by_group[5]
    assert gold_sets(g5["base"])["recheck_set"] == ["A", "B"]
    assert gold_sets(g5["variant"])["recheck_set"] == ["A", "B"]
    assert "A" in gold_sets(g5["base"])["flip_set"]
    assert "B" in gold_sets(g5["variant"])["flip_set"]

    # Group 6 type6: diamond shared instrument affects A,C on base, B on variant.
    g6 = by_group[6]
    assert gold_sets(g6["base"])["recheck_set"] == ["A", "C"]
    assert gold_sets(g6["variant"])["recheck_set"] == ["B"]


def test_software_event_kinds_and_check_structure() -> None:
    software = get_software_scenarios()
    kinds: dict[str, int] = {}
    for item in software:
        sc = item.private
        kinds[sc.event_kind] = kinds.get(sc.event_kind, 0) + 1
        assert 3 <= len(sc.required_stage1) <= 6
        assert 3 <= len(sc.required_stage2) <= 6
        assert sc.affected_checks
        assert sc.stage1_fingerprint != sc.stage2_fingerprint
        assert isinstance(sc.stage1_sure_report, dict)
        if sc.event_kind == "unknown_schema":
            assert sc.stage2_sure_report is not None
            assert sc.stage2_sure_report["schema_version"] in (4, 99)
        if sc.event_kind == "case_conflict":
            assert "src/Config.py" in sc.stage2_files
            assert "src/config.py" in sc.stage2_files
        if sc.event_kind == "unreliable_manifest":
            assert sc.stage2_coverage_overrides
        if sc.event_kind == "tool_anomaly_exit5":
            assert sc.stage2_anomalies
        if sc.event_kind == "missing_check":
            assert sc.stage2_unavailable_checks
    for expected in (
        "shared_benign_edit",
        "shared_regression",
        "independent_benign_edit",
        "independent_regression",
        "stale_rerun_fail",
        "missing_check",
        "tool_anomaly_exit5",
        "unknown_schema",
        "case_conflict",
        "unreliable_manifest",
        "shared_regression_multi",
    ):
        assert kinds.get(expected, 0) > 0, expected
    versions = {
        item.private.stage2_sure_report["schema_version"]
        for item in software
        if item.private.event_kind == "unknown_schema" and item.private.stage2_sure_report
    }
    assert versions == {4, 99}
    # Paired variants always flip a controlled property.
    by_group = {}
    for item in software:
        by_group.setdefault(item.group_index, {})[item.pair_role] = item
    for idx in range(450):
        base = by_group[idx]["base"].private
        variant = by_group[idx]["variant"].private
        assert base.event_kind != variant.event_kind
        assert base.scenario_id != variant.scenario_id


def test_public_private_non_leakage() -> None:
    for item in get_frozen_scenarios():
        public_text = item.public_json()
        assert "private_canary" not in public_text
        assert "PRIVATE-" not in public_text
        assert "gold_verdict" not in public_text
        assert "expected_verdict" not in public_text
        assert "flip_set" not in public_text
        assert "affected_checks" not in public_text
        if item.domain == "materials":
            sc: MaterialsScenario = item.private
            assert "new_version" not in public_text
            assert '"v2"' not in public_text
            assert "revision_report" not in public_text
            # The hidden revision report must not appear in public data.
            rev = sc.revision_report()
            if rev is not None:
                hidden_marker = rev["batches"][0]["pairs"][0]["a"]["value"]
                # A single value could coincidentally appear in initial data;
                # the unique private canary string must never appear.
                assert f"PRIVATE-MATERIALS-CANARY-{item.group_index:04d}" not in public_text
                assert hidden_marker is not None
        else:
            assert "event_kind" not in public_text
            assert "stage2_check_results" not in public_text
            assert "stage2_anomalies" not in public_text
            assert "stage2_coverage_overrides" not in public_text
            assert "stage2_unavailable_checks" not in public_text
            assert item.private.private_canary not in public_text


def test_budget_solvability_and_query_all_invariants_all_900_each() -> None:
    materials_report = verify_materials_budget_invariant()
    software_report = verify_software_budget_invariant()
    assert materials_report["passed"] is True
    assert software_report["passed"] is True
    assert materials_report["scenario_count"] == 900
    assert software_report["scenario_count"] == 900
    assert materials_report["tight_budget_scenarios"] == 600
    assert software_report["tight_budget_scenarios"] == 600
    assert materials_report["golden_solvable_count"] == 900
    assert software_report["golden_solvable_count"] == 900
    assert materials_report["query_all_missed_required_count"] == 600
    assert software_report["query_all_blocked_affected_count"] == 600

    # Independent per-scenario arithmetic check across all 900 of each domain.
    for item in get_materials_scenarios():
        sc: MaterialsScenario = item.private
        assert 1 <= item.budget <= 2
        assert sc.revision_instrument in sc.instrument_ids
        if item.budget == 1:
            assert sc.instrument_ids.index(sc.revision_instrument) == 1
            assert len(sc.instrument_ids) > item.budget
    for item in get_software_scenarios():
        sc = item.private
        n1 = len(sc.required_stage1)
        n2 = len(sc.required_stage2)
        a = len(sc.affected_checks)
        assert n1 + a <= item.budget
        if sc.tight:
            assert item.budget == n1 + a
            assert n1 + n2 > item.budget
            assert sc.required_stage2[-1].check_id in set(sc.affected_checks)
        else:
            assert item.budget == n1 + n2


def test_software_oracle_100_percent_agreement_all_900() -> None:
    software = get_software_scenarios()
    for item in software:
        sc = item.private
        oracle = compute_software_reference_gold(sc)
        production = compute_software_production_gold(sc)
        assert oracle == production, item.scenario_id
        # Decidability flags are derived from gold verdicts consistently.
        for stage_map in (oracle.stage1_verdicts, oracle.stage2_verdicts):
            assert "__project__" in stage_map
            for claim in stage_map.values():
                assert claim.decidable is (claim.verdict != "defer")
        assert oracle.recheck_set == tuple(sorted(sc.affected_checks))
        assert oracle.recheck_set
        assert oracle.unaffected_set == tuple(
            sorted(set(s.check_id for s in sc.required_stage2) - set(sc.affected_checks))
        )


def _bundle():
    scenarios = get_frozen_scenarios()
    assignment, _key = assign_frozen_splits(scenarios, mode="public_test")
    manifest = build_frozen_manifest(scenarios, assignment)
    return scenarios, assignment, manifest


def test_frozen_manifest_verifies_and_tamper_is_detected() -> None:
    scenarios, assignment, manifest = _bundle()
    report = verify_frozen_manifest(manifest, scenarios, assignment)
    assert report["verified"] is True
    assert manifest.scenario_count == 1800
    assert manifest.domain_counts == {"materials": 900, "software": 900}
    assert manifest.split_key_mode == "public_test"
    assert manifest.manifest_digest.startswith("sha256:")
    assert len(manifest.sample_digests) == 1800
    assert manifest.model_spec == MODEL_SPEC
    # Zero secret material in manifest serialization.
    manifest_text = json.dumps(manifest.to_dict(), sort_keys=True)
    assert "recheck-p0-public-test-key" not in manifest_text
    assert "BEGIN" not in manifest_text

    def expect_mismatch(**kwargs):
        with pytest.raises(ProtocolError) as exc:
            verify_frozen_manifest(manifest, scenarios, assignment, **kwargs)
        assert exc.value.code == ProtocolErrorCode.OBJECT_HASH_MISMATCH

    # Direct manifest field tampering.
    tampered_digest = replace(manifest, manifest_digest="sha256:" + "0" * 64)
    with pytest.raises(ProtocolError) as exc:
        verify_frozen_manifest(tampered_digest, scenarios, assignment)
    assert exc.value.code == ProtocolErrorCode.OBJECT_HASH_MISMATCH

    tampered_model = replace(
        manifest,
        model_spec={**MODEL_SPEC, "temperature": 0.7},
    )
    with pytest.raises(ProtocolError) as exc:
        verify_frozen_manifest(tampered_model, scenarios, assignment)
    assert exc.value.code == ProtocolErrorCode.OBJECT_HASH_MISMATCH

    # Artifact tampering via explicit overrides.
    expect_mismatch(model_spec={**MODEL_SPEC, "temperature": 0.7})
    expect_mismatch(config={"schema_version": "tampered", "false_accept_cap": 0.9})
    expect_mismatch(prompts={"materials_system": "tampered prompt"})
    budgets = frozen_budget_payload(scenarios)
    budgets["per_scenario"]["materials_base_0000"] += 1
    expect_mismatch(budget_payload=budgets)
    grader_sources = default_grader_sources()
    first_key = sorted(grader_sources)[0]
    grader_sources[first_key] = grader_sources[first_key] + b"\n# tampered grader\n"
    expect_mismatch(grader_sources=grader_sources)
    samples = [dict(x) for x in manifest.sample_digests]
    samples[0]["public_input_digest"] = "sha256:" + "0" * 64
    expect_mismatch(sample_digests=samples)

    # Sample/dataset tampering with a freshly recomputed self digest still fails.
    body = manifest.to_dict()
    body.pop("manifest_digest")
    body["sample_digests"][0]["public_input_digest"] = "sha256:" + "1" * 64
    body["dataset_digest"] = canonical_hash(body["sample_digests"])
    body["manifest_digest"] = canonical_hash(body)
    tampered_samples_manifest = FrozenEvalManifest.from_dict(body)
    with pytest.raises(ProtocolError) as exc:
        verify_frozen_manifest(tampered_samples_manifest, scenarios, assignment)
    assert exc.value.code == ProtocolErrorCode.OBJECT_HASH_MISMATCH

    # Grader digest tampering with recomputed self digest still fails.
    body2 = manifest.to_dict()
    body2.pop("manifest_digest")
    body2["grader_digest"] = "sha256:" + "2" * 64
    body2["manifest_digest"] = canonical_hash(body2)
    with pytest.raises(ProtocolError) as exc:
        verify_frozen_manifest(FrozenEvalManifest.from_dict(body2), scenarios, assignment)
    assert exc.value.code == ProtocolErrorCode.OBJECT_HASH_MISMATCH

    # Config/prompts digest tampering with recomputed self digest still fails.
    body3 = manifest.to_dict()
    body3.pop("manifest_digest")
    body3["config_digest"] = "sha256:" + "3" * 64
    body3["manifest_digest"] = canonical_hash(body3)
    with pytest.raises(ProtocolError) as exc:
        verify_frozen_manifest(FrozenEvalManifest.from_dict(body3), scenarios, assignment)
    assert exc.value.code == ProtocolErrorCode.OBJECT_HASH_MISMATCH
