"""Golden fixtures and comprehensive offline tests for Recheck v1.0.0 frozen protocol."""

from __future__ import annotations

from copy import deepcopy
import datetime as dt
import json
from pathlib import Path
from typing import Any

import pytest

from recheck.cli import main
from recheck.pins import PINNED_UPSTREAM_REPOS
from recheck.protocol import (
    CORE_MODEL_MAP,
    CURRENT_PROTOCOL_VERSION,
    EXPORTED_SCHEMA_MODELS,
    SCHEMA_DIR,
    ClaimRevision,
    Decision,
    Event,
    Evidence,
    Handoff,
    ProtocolCompatibilityRegistry,
    ProtocolError,
    ProtocolErrorCode,
    Receipt,
    RunManifest,
    ValidatedJsonlStore,
    canonical_hash,
    canonical_json_str,
    generate_all_schemas,
    parse_core_model,
    parse_external_report,
    sha256_prefixed,
    validate_against_schema,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
GOLDEN_MATERIALS_FILE = FIXTURES_DIR / "golden_materials_abc.json"


def _load_golden() -> dict[str, Any]:
    return json.loads(GOLDEN_MATERIALS_FILE.read_text(encoding="utf-8"))


def test_frozen_schemas_match_generated_and_forbid_additional_properties() -> None:
    generated = generate_all_schemas()
    assert set(generated.keys()) == set(EXPORTED_SCHEMA_MODELS.keys())
    assert set(CORE_MODEL_MAP.keys()).issubset(generated.keys())

    for name, expected_schema in generated.items():
        schema_path = SCHEMA_DIR / f"{name}.schema.json"
        assert schema_path.is_file(), f"Missing frozen schema file: {schema_path}"
        on_disk = json.loads(schema_path.read_text(encoding="utf-8"))
        assert on_disk == expected_schema, f"Schema drift detected for {name}"

        # Every core model and its structured sub-models must forbid additionalProperties.
        if name in CORE_MODEL_MAP:
            assert on_disk.get("additionalProperties") is False
            assert "schema_version" in on_disk.get("required", [])
            for def_name, def_schema in on_disk.get("$defs", {}).items():
                if def_schema.get("type") == "object":
                    assert def_schema.get("additionalProperties") is False, (
                        f"Sub-model {name}.$defs.{def_name} must forbid additionalProperties"
                    )


def test_golden_materials_abc_roundtrip_all_seven_models() -> None:
    golden = _load_golden()
    samples = golden["materials_abc_samples"]
    assert set(samples.keys()) == {"A", "B", "C"}

    # Verify the three materials samples A, B, C round-trip cleanly across Evidence, ClaimRevision, Decision, Event.
    for label in ("A", "B", "C"):
        sample = samples[label]
        for model_name in ("Evidence", "ClaimRevision", "Decision", "Event"):
            for raw in sample[model_name]:
                parsed = parse_core_model(model_name, raw)
                canonical_1 = parsed.to_canonical_json()
                reloaded = parse_core_model(model_name, json.loads(canonical_1))
                assert reloaded == parsed
                assert reloaded.to_canonical_json() == canonical_1
                schema_errors = validate_against_schema(model_name, reloaded.to_canonical_dict())
                assert schema_errors == [], f"{label}.{model_name} schema errors: {schema_errors}"

    # Verify stage-1 -> stage-2 A/B/C baseline semantics are faithfully represented in golden samples.
    dec_a = {d["stage"]: d["verdict"] for d in samples["A"]["Decision"]}
    dec_b = {d["stage"]: d["verdict"] for d in samples["B"]["Decision"]}
    dec_c = {d["stage"]: d["verdict"] for d in samples["C"]["Decision"]}
    assert dec_a == {"stage_1": "accept", "stage_2": "defer"}
    assert dec_b == {"stage_1": "accept", "stage_2": "accept"}
    assert dec_c == {"stage_1": "accept", "stage_2": "accept"}

    # Verify remaining 3 core models (Receipt, Handoff, RunManifest) round-trip cleanly too.
    for model_name in ("Receipt", "Handoff", "RunManifest"):
        raw = golden["shared_models"][model_name]
        parsed = parse_core_model(model_name, raw)
        canonical_1 = parsed.to_canonical_json()
        reloaded = parse_core_model(model_name, json.loads(canonical_1))
        assert reloaded == parsed
        assert reloaded.to_canonical_json() == canonical_1
        assert validate_against_schema(model_name, reloaded.to_canonical_dict()) == []


def test_timezone_normalization_and_naive_timestamp_rejection(tmp_path: Path) -> None:
    golden = _load_golden()
    event_raw = deepcopy(golden["materials_abc_samples"]["A"]["Event"][0])

    # Explicit +08:00 normalizes deterministically to UTC Z.
    event_raw["created_at"] = "2026-12-16T18:30:00+08:00"
    parsed = parse_core_model("Event", event_raw)
    assert isinstance(parsed, Event)
    assert parsed.to_canonical_dict()["created_at"] == "2026-12-16T10:30:00Z"

    # Naive timestamp without timezone offset MUST be rejected and write nothing.
    store_path = tmp_path / "events.jsonl"
    store = ValidatedJsonlStore(store_path, Event)
    naive_event = deepcopy(event_raw)
    naive_event["created_at"] = "2026-12-16T10:30:00"
    with pytest.raises(ProtocolError) as exc_info:
        store.append(naive_event)
    assert exc_info.value.code == ProtocolErrorCode.INVALID_TIMESTAMP_NAIVE
    assert not store_path.exists()


def test_strict_unknown_field_rejection_top_level_and_submodels(tmp_path: Path) -> None:
    golden = _load_golden()
    store_path = tmp_path / "strict.jsonl"
    event_store = ValidatedJsonlStore(store_path, Event)

    # Top-level unknown field on Event
    bad_event = deepcopy(golden["materials_abc_samples"]["A"]["Event"][0])
    bad_event["unexpected_extra"] = "nope"
    with pytest.raises(ProtocolError) as exc_info:
        event_store.append(bad_event)
    assert exc_info.value.code == ProtocolErrorCode.UNKNOWN_FIELD
    assert not store_path.exists()

    # Nested sub-model unknown fields across EvidenceScope, ClaimValues, EvidenceRef, PendingOperationRef, RunManifest
    bad_evidence = deepcopy(golden["materials_abc_samples"]["A"]["Evidence"][0])
    bad_evidence["scope"]["extra_scope_flag"] = True
    with pytest.raises(ProtocolError) as exc_info:
        parse_core_model("Evidence", bad_evidence)
    assert exc_info.value.code == ProtocolErrorCode.UNKNOWN_FIELD

    bad_claim = deepcopy(golden["materials_abc_samples"]["A"]["ClaimRevision"][0])
    bad_claim["values"]["rogue_metric"] = 123
    with pytest.raises(ProtocolError) as exc_info:
        parse_core_model("ClaimRevision", bad_claim)
    assert exc_info.value.code == ProtocolErrorCode.UNKNOWN_FIELD

    bad_claim_ref = deepcopy(golden["materials_abc_samples"]["A"]["ClaimRevision"][0])
    bad_claim_ref["evidence_refs"][0]["extra_edge_attr"] = "bad"
    with pytest.raises(ProtocolError) as exc_info:
        parse_core_model("ClaimRevision", bad_claim_ref)
    assert exc_info.value.code == ProtocolErrorCode.UNKNOWN_FIELD

    bad_handoff = deepcopy(golden["shared_models"]["Handoff"])
    bad_handoff["pending_operations"][0]["rogue_op_field"] = 1
    with pytest.raises(ProtocolError) as exc_info:
        parse_core_model("Handoff", bad_handoff)
    assert exc_info.value.code == ProtocolErrorCode.UNKNOWN_FIELD

    bad_manifest = deepcopy(golden["shared_models"]["RunManifest"])
    bad_manifest["repo_commits"]["unknown_repo"] = "a" * 40
    with pytest.raises(ProtocolError) as exc_info:
        parse_core_model("RunManifest", bad_manifest)
    assert exc_info.value.code == ProtocolErrorCode.UNKNOWN_FIELD


def test_missing_required_field_rejected_and_not_written(tmp_path: Path) -> None:
    golden = _load_golden()
    store_path = tmp_path / "events.jsonl"
    store = ValidatedJsonlStore(store_path, Event)

    for missing_field in ("schema_version", "event_id", "payload_hash", "created_at"):
        bad = deepcopy(golden["materials_abc_samples"]["A"]["Event"][0])
        del bad[missing_field]
        with pytest.raises(ProtocolError) as exc_info:
            store.append(bad)
        assert exc_info.value.code == ProtocolErrorCode.MISSING_REQUIRED_FIELD
        assert not store_path.exists()


def test_unknown_major_and_minor_version_compat_policy(tmp_path: Path) -> None:
    golden = _load_golden()
    base_decision = deepcopy(golden["materials_abc_samples"]["A"]["Decision"][0])
    store_path = tmp_path / "decisions.jsonl"
    store = ValidatedJsonlStore(store_path, Decision)

    # Unknown major version -> MUST fail with UNKNOWN_MAJOR_VERSION and write nothing.
    for bad_major in ("2.0.0", "0.9.0", "99.0.0"):
        bad = deepcopy(base_decision)
        bad["schema_version"] = bad_major
        with pytest.raises(ProtocolError) as exc_info:
            store.append(bad)
        assert exc_info.value.code == ProtocolErrorCode.UNKNOWN_MAJOR_VERSION
        assert not store_path.exists()

    # Unregistered minor version (same major) -> MUST fail with UNSUPPORTED_MINOR_VERSION and write nothing.
    unregistered_minor = deepcopy(base_decision)
    unregistered_minor["schema_version"] = "1.1.0"
    with pytest.raises(ProtocolError) as exc_info:
        store.append(unregistered_minor)
    assert exc_info.value.code == ProtocolErrorCode.UNSUPPORTED_MINOR_VERSION
    assert not store_path.exists()

    # Registered minor compatibility reader -> transforms into 1.0.0 and strictly validates.
    registry = ProtocolCompatibilityRegistry()

    def _migrate_decision_1_1_to_1_0(raw: dict[str, Any]) -> dict[str, Any]:
        migrated = deepcopy(raw)
        # Drop documented additive 1.1 field into rationale suffix during down-migration.
        note = migrated.pop("audit_note", None)
        if note:
            migrated["rationale"] = f"{migrated['rationale']} [migrated:{note}]"
        return migrated

    registry.register("Decision", "1.1.0", _migrate_decision_1_1_to_1_0)

    minor_valid = deepcopy(base_decision)
    minor_valid["schema_version"] = "1.1.0"
    minor_valid["audit_note"] = "v1.1 additive note"
    parsed = registry.parse(Decision, minor_valid)
    assert parsed.schema_version == CURRENT_PROTOCOL_VERSION
    assert "[migrated:v1.1 additive note]" in parsed.rationale

    # Even with a registered reader, an undocumented extra field MUST still fail strict validation!
    minor_illegal = deepcopy(minor_valid)
    minor_illegal["undocumented_extra"] = "sneaky"
    with pytest.raises(ProtocolError) as exc_info:
        registry.parse(Decision, minor_illegal)
    assert exc_info.value.code == ProtocolErrorCode.UNKNOWN_FIELD


def test_duplicate_event_rejected_without_modifying_store(tmp_path: Path) -> None:
    golden = _load_golden()
    store_path = tmp_path / "events.jsonl"
    store = ValidatedJsonlStore(store_path, Event)

    ev_a = golden["materials_abc_samples"]["A"]["Event"][0]
    first = store.append(ev_a)
    assert first.event_id == ev_a["event_id"]
    snapshot_before = store_path.read_bytes()

    # Exact duplicate event_id must fail and leave file byte-identical.
    with pytest.raises(ProtocolError) as exc_info:
        store.append(deepcopy(ev_a))
    assert exc_info.value.code == ProtocolErrorCode.DUPLICATE_EVENT
    assert store_path.read_bytes() == snapshot_before
    assert len(store.read_all()) == 1

    # Appending other invalid records onto an existing non-empty store MUST leave bytes untouched.
    for mutate, expected_code in (
        (lambda d: d.pop("actor"), ProtocolErrorCode.MISSING_REQUIRED_FIELD),
        (lambda d: d.__setitem__("rogue", 1), ProtocolErrorCode.UNKNOWN_FIELD),
        (lambda d: d.__setitem__("schema_version", "2.0.0"), ProtocolErrorCode.UNKNOWN_MAJOR_VERSION),
        (lambda d: d.__setitem__("schema_version", "1.2.0"), ProtocolErrorCode.UNSUPPORTED_MINOR_VERSION),
        (lambda d: d.__setitem__("created_at", "2026-12-16T10:00:00"), ProtocolErrorCode.INVALID_TIMESTAMP_NAIVE),
    ):
        cand = deepcopy(ev_a)
        cand["event_id"] = "evt_distinct_invalid"
        mutate(cand)
        with pytest.raises(ProtocolError) as err:
            store.append(cand)
        assert err.value.code == expected_code
        assert store_path.read_bytes() == snapshot_before
        assert len(store.read_all()) == 1


def test_non_finite_numbers_booleans_and_payload_hash_mismatch_rejected(tmp_path: Path) -> None:
    golden = _load_golden()
    store_path = tmp_path / "events.jsonl"
    store = ValidatedJsonlStore(store_path, Event)

    # Inline payload hash mismatch
    bad_hash_ev = deepcopy(golden["materials_abc_samples"]["A"]["Event"][0])
    bad_hash_ev["payload"]["tampered"] = True
    with pytest.raises(ProtocolError) as exc_info:
        store.append(bad_hash_ev)
    assert exc_info.value.code == ProtocolErrorCode.PAYLOAD_HASH_MISMATCH
    assert not store_path.exists()

    # Non-finite float
    bad_claim = deepcopy(golden["materials_abc_samples"]["A"]["ClaimRevision"][0])
    bad_claim["values"]["mean_diff_mpa"] = float("nan")
    with pytest.raises(ProtocolError) as exc_info:
        parse_core_model("ClaimRevision", bad_claim)
    assert exc_info.value.code == ProtocolErrorCode.NON_FINITE_NUMBER

    # Boolean passed for int field
    bad_bool_ev = deepcopy(golden["materials_abc_samples"]["A"]["Event"][0])
    bad_bool_ev["seq"] = True
    with pytest.raises(ProtocolError) as exc_info:
        store.append(bad_bool_ev)
    assert exc_info.value.code == ProtocolErrorCode.INVALID_VALUE
    assert not store_path.exists()


def test_chinese_paths_roundtrip(tmp_path: Path) -> None:
    golden = _load_golden()
    cn_dir = tmp_path / "材料实验_2026" / "校准修订记录"
    cn_store_path = cn_dir / "事件账本_中文路径.jsonl"
    store = ValidatedJsonlStore(cn_store_path, Event)

    ev_cn = deepcopy(golden["materials_abc_samples"]["A"]["Event"][0])
    ev_cn["event_id"] = "evt_cn_path_001"
    ev_cn["payload_ref"] = "数据/材料实验/仪器一号_校准报告_v2.json"
    ev_cn["payload"] = {"报告路径": "材料/批次甲/原始数据.csv", "平均差_MPa": 7.0}
    ev_cn["payload_hash"] = canonical_hash(ev_cn["payload"])

    written = store.append(ev_cn)
    assert cn_store_path.is_file()
    reloaded_list = store.read_all()
    assert len(reloaded_list) == 1
    assert reloaded_list[0] == written
    assert reloaded_list[0].payload_ref == "数据/材料实验/仪器一号_校准报告_v2.json"
    assert reloaded_list[0].payload == {"报告路径": "材料/批次甲/原始数据.csv", "平均差_MPa": 7.0}

    # Also test Chinese path fields inside Evidence, Receipt, Handoff, RunManifest.
    ev_doc = deepcopy(golden["materials_abc_samples"]["A"]["Evidence"][0])
    ev_doc["artifact_path"] = "归档/仪器一号/校准报告_第一版.json"
    ev_doc["scope"]["module_paths"] = ["核心模块/力学计算/屈服强度.py"]
    parsed_ev_doc = parse_core_model("Evidence", ev_doc)
    assert isinstance(parsed_ev_doc, Evidence)
    assert parsed_ev_doc.artifact_path == "归档/仪器一号/校准报告_第一版.json"
    assert parsed_ev_doc.scope.module_paths == ("核心模块/力学计算/屈服强度.py",)

    manifest_raw = deepcopy(golden["shared_models"]["RunManifest"])
    manifest_raw["workspace_paths"] = ["实验目录/材料基线/结果清单.json"]
    parsed_manifest = parse_core_model("RunManifest", manifest_raw)
    assert isinstance(parsed_manifest, RunManifest)
    assert parsed_manifest.workspace_paths == ("实验目录/材料基线/结果清单.json",)
    assert parsed_manifest.repo_commits.verifiers == PINNED_UPSTREAM_REPOS["verifiers"]


def test_external_report_preserves_unknown_fields_and_isolates_from_verdict() -> None:
    golden = _load_golden()
    raw_sure = deepcopy(golden["external_sure_v3_report"])

    required = (
        "project_fingerprint",
        "aggregate",
        "ready_for_hand_off",
        "must_caveat_requirements",
        "capability",
        "findings",
        "not_checked",
        "totals",
    )
    optional = ("caveat", "coverage_caveat", "claim_checks")

    envelope = parse_external_report(
        raw_sure,
        source_tool="SURE",
        expected_major_schema_version=3,
        required_fields=required,
        optional_known_fields=optional,
        artifact_path="报告/软件检查/sure_report_v3.json",
    )
    assert envelope.report_schema_version == 3
    assert "future_vendor_extension" in envelope.unknown_fields
    assert envelope.unknown_fields["future_vendor_extension"] == {"force_pass": True, "score": 1.0}
    assert envelope.raw_content_hash == canonical_hash(raw_sure)

    # Unknown fields MUST NOT leak into verdict_eligible_fields().
    verdict_surface = envelope.verdict_eligible_fields()
    assert "future_vendor_extension" not in verdict_surface
    assert verdict_surface["ready_for_hand_off"] is False
    assert validate_against_schema("ExternalReportEnvelope", envelope.to_canonical_dict()) == []

    # Unknown major version rejected
    bad_major = deepcopy(raw_sure)
    bad_major["schema_version"] = 4
    with pytest.raises(ProtocolError) as exc_info:
        parse_external_report(
            bad_major,
            source_tool="SURE",
            expected_major_schema_version=3,
            required_fields=required,
            optional_known_fields=optional,
        )
    assert exc_info.value.code == ProtocolErrorCode.UNKNOWN_MAJOR_VERSION

    # Missing required field rejected
    missing_req = deepcopy(raw_sure)
    del missing_req["project_fingerprint"]
    with pytest.raises(ProtocolError) as exc_info:
        parse_external_report(
            missing_req,
            source_tool="SURE",
            expected_major_schema_version=3,
            required_fields=required,
            optional_known_fields=optional,
        )
    assert exc_info.value.code == ProtocolErrorCode.MISSING_REQUIRED_FIELD


def test_cli_validate_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    golden = _load_golden()
    good_file = tmp_path / "good_decision.json"
    good_file.write_text(json.dumps(golden["materials_abc_samples"]["A"]["Decision"][0]), encoding="utf-8")

    rc_ok = main(["validate", "Decision", str(good_file)])
    assert rc_ok == 0
    out_ok = capsys.readouterr().out
    assert '"verdict":"accept"' in out_ok

    bad = deepcopy(golden["materials_abc_samples"]["A"]["Decision"][0])
    bad["rogue_field"] = 42
    bad_file = tmp_path / "bad_decision.json"
    bad_file.write_text(json.dumps(bad), encoding="utf-8")

    rc_bad = main(["validate", "Decision", str(bad_file)])
    assert rc_bad == 1
    err_payload = json.loads(capsys.readouterr().out)
    assert err_payload["ok"] is False
    assert err_payload["error_code"] == ProtocolErrorCode.UNKNOWN_FIELD.value


def test_writer_rejects_bypassed_or_mutated_model_instances_without_writing(tmp_path: Path) -> None:
    """Regression for Codex P0.2 review #1: model_copy, model_construct, nested bypass, and mutated payload."""
    golden = _load_golden()
    ev_raw_a = golden["materials_abc_samples"]["A"]["Event"][0]
    ev_raw_b = golden["materials_abc_samples"]["B"]["Event"][0]
    evidence_raw = golden["materials_abc_samples"]["A"]["Evidence"][0]

    def _make_invalid_event_instances() -> list[tuple[Event, ProtocolErrorCode]]:
        ev_valid = Event.model_validate(deepcopy(ev_raw_b))
        # 1. Codex exact counterexample: model_copy with seq=0
        bad_seq = ev_valid.model_copy(update={"seq": 0})
        # 2. model_copy injecting an unknown top-level field
        bad_extra = ev_valid.model_copy(update={"rogue_top_field": "sneaky"})
        # 3. model_copy injecting a naive datetime
        bad_naive = ev_valid.model_copy(update={"created_at": dt.datetime(2026, 12, 16, 10, 0, 0)})
        # 4. Post-construction in-place mutation of inline payload breaking payload_hash
        mutated_hash = Event.model_validate(deepcopy(ev_raw_b))
        assert mutated_hash.payload is not None
        mutated_hash.payload["tampered"] = True
        # 5. Post-construction in-place mutation of inline payload injecting NaN
        mutated_nan = Event.model_validate(deepcopy(ev_raw_b))
        assert mutated_nan.payload is not None
        mutated_nan.payload["nan_val"] = float("nan")
        # 6. model_construct missing required fields
        constructed_partial = Event.model_construct(schema_version="1.0.0", event_id="evt_partial_construct")
        return [
            (bad_seq, ProtocolErrorCode.INVALID_VALUE),
            (bad_extra, ProtocolErrorCode.UNKNOWN_FIELD),
            (bad_naive, ProtocolErrorCode.INVALID_TIMESTAMP_NAIVE),
            (mutated_hash, ProtocolErrorCode.PAYLOAD_HASH_MISMATCH),
            (mutated_nan, ProtocolErrorCode.NON_FINITE_NUMBER),
            (constructed_partial, ProtocolErrorCode.MISSING_REQUIRED_FIELD),
        ]

    # Case A: Non-existent store file — invalid model instances must NOT create the file.
    empty_path = tmp_path / "no_file_events.jsonl"
    empty_store = ValidatedJsonlStore(empty_path, Event)
    for bad_instance, expected_code in _make_invalid_event_instances():
        with pytest.raises(ProtocolError) as exc_info:
            empty_store.append(bad_instance)
        assert exc_info.value.code == expected_code
        assert not empty_path.exists()

    # Case B: Existing store file — invalid model instances must leave bytes untouched and existing records readable.
    existing_path = tmp_path / "existing_events.jsonl"
    existing_store = ValidatedJsonlStore(existing_path, Event)
    first = existing_store.append(Event.model_validate(deepcopy(ev_raw_a)))
    before_bytes = existing_path.read_bytes()

    for bad_instance, expected_code in _make_invalid_event_instances():
        with pytest.raises(ProtocolError) as exc_info:
            existing_store.append(bad_instance)
        assert exc_info.value.code == expected_code
        assert existing_path.read_bytes() == before_bytes
        readable = existing_store.read_all()
        assert readable == [first]

    # Case C: Nested sub-model bypass via model_copy on Evidence.scope (both no-file and existing-file).
    ev_doc = Evidence.model_validate(deepcopy(evidence_raw))
    bad_nested_domain = ev_doc.model_copy(update={"scope": ev_doc.scope.model_copy(update={"domain": "bogus"})})
    bad_nested_extra = ev_doc.model_copy(update={"scope": ev_doc.scope.model_copy(update={"extra_nested": 1})})

    ev_empty_path = tmp_path / "no_file_evidence.jsonl"
    ev_empty_store = ValidatedJsonlStore(ev_empty_path, Evidence)
    for bad_ev, expected_code in (
        (bad_nested_domain, ProtocolErrorCode.INVALID_VALUE),
        (bad_nested_extra, ProtocolErrorCode.UNKNOWN_FIELD),
    ):
        with pytest.raises(ProtocolError) as exc_info:
            ev_empty_store.append(bad_ev)
        assert exc_info.value.code == expected_code
        assert not ev_empty_path.exists()

    ev_existing_path = tmp_path / "existing_evidence.jsonl"
    ev_existing_store = ValidatedJsonlStore(ev_existing_path, Evidence)
    saved_doc = ev_existing_store.append(ev_doc)
    ev_before = ev_existing_path.read_bytes()
    for bad_ev, expected_code in (
        (bad_nested_domain, ProtocolErrorCode.INVALID_VALUE),
        (bad_nested_extra, ProtocolErrorCode.UNKNOWN_FIELD),
    ):
        with pytest.raises(ProtocolError) as exc_info:
            ev_existing_store.append(bad_ev)
        assert exc_info.value.code == expected_code
        assert ev_existing_path.read_bytes() == ev_before
        assert ev_existing_store.read_all() == [saved_doc]


def test_jsonl_roundtrip_preserves_unicode_line_separators_and_rejects_corrupt_lines(tmp_path: Path) -> None:
    """Regression for Codex P0.2 review #2: U+0085, U+2028, U+2029 must not break JSONL records."""
    golden = _load_golden()
    base_raw = golden["materials_abc_samples"]["A"]["Event"][0]

    for idx, ch in enumerate(("\u0085", "\u2028", "\u2029", "\n", "中")):
        store_path = tmp_path / f"unicode_case_{idx}.jsonl"
        store = ValidatedJsonlStore(store_path, Event)

        # Record 1: baseline golden event
        rec1 = store.append(deepcopy(base_raw))

        # Record 2: payload_ref AND actor AND inline payload containing the Unicode separator/char
        ev2 = deepcopy(base_raw)
        ev2["event_id"] = f"evt_u_{idx}_2"
        ev2["seq"] = 2
        ev2["expected_version"] = 1
        ev2["actor"] = f"agent:评审{ch}测试"
        ev2["payload_ref"] = f"实验/{ch}甲.json"
        ev2["payload"] = {"note": f"包含{ch}合法字符", "claim_id": "claim_A"}
        expected_hash = canonical_hash(ev2["payload"])
        ev2["payload_hash"] = expected_hash
        rec2 = store.append(ev2)

        # Re-open store from disk and verify exact round-trip of all values & canonical hash.
        reopened = ValidatedJsonlStore(store_path, Event)
        loaded_two = reopened.read_all()
        assert len(loaded_two) == 2
        assert loaded_two[0] == rec1
        assert loaded_two[1] == rec2
        assert loaded_two[1].payload_ref == f"实验/{ch}甲.json"
        assert loaded_two[1].actor == f"agent:评审{ch}测试"
        assert loaded_two[1].payload == {"note": f"包含{ch}合法字符", "claim_id": "claim_A"}
        assert loaded_two[1].payload_hash == expected_hash

        # Append a 3rd record through the reopened store and verify all 3 round-trip.
        ev3 = deepcopy(base_raw)
        ev3["event_id"] = f"evt_u_{idx}_3"
        ev3["seq"] = 3
        ev3["expected_version"] = 2
        rec3 = reopened.append(ev3)
        loaded_three = ValidatedJsonlStore(store_path, Event).read_all()
        assert loaded_three == [rec1, rec2, rec3]

    # CRLF physical line endings compatibility
    crlf_path = tmp_path / "crlf_events.jsonl"
    rec_a = Event.model_validate(deepcopy(base_raw))
    ev_u2028 = deepcopy(base_raw)
    ev_u2028["event_id"] = "evt_crlf_u2028"
    ev_u2028["payload_ref"] = "实验/\u2028甲.json"
    rec_b = Event.model_validate(ev_u2028)
    crlf_path.write_bytes(
        (rec_a.to_canonical_json() + "\r\n" + rec_b.to_canonical_json() + "\r\n").encode("utf-8")
    )
    assert ValidatedJsonlStore(crlf_path, Event).read_all() == [rec_a, rec_b]

    # Truly corrupted JSON line MUST still be rejected with RECHECK_E_INVALID_VALUE.
    corrupt_json_path = tmp_path / "corrupt_json.jsonl"
    corrupt_json_path.write_bytes((rec_a.to_canonical_json() + "\n{\"broken\": \n").encode("utf-8"))
    with pytest.raises(ProtocolError) as exc_json:
        ValidatedJsonlStore(corrupt_json_path, Event).read_all()
    assert exc_json.value.code == ProtocolErrorCode.INVALID_VALUE

    # Invalid UTF-8 bytes MUST still be rejected with RECHECK_E_INVALID_VALUE.
    corrupt_utf8_path = tmp_path / "corrupt_utf8.jsonl"
    corrupt_utf8_path.write_bytes((rec_a.to_canonical_json() + "\n").encode("utf-8") + b"\xff\xfe\n")
    with pytest.raises(ProtocolError) as exc_utf8:
        ValidatedJsonlStore(corrupt_utf8_path, Event).read_all()
    assert exc_utf8.value.code == ProtocolErrorCode.INVALID_VALUE


