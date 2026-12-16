# Recheck Protocol Specification · v1.0.0 (Frozen in P0.2)

## 1. Core Models (Strict)

All seven versioned core models and all structured sub-models strictly forbid unknown fields (`extra="forbid"`), forbid non-finite floats (`NaN`, `Infinity`, `-Infinity`), and reject booleans passed into numeric fields:

1. `Event`
2. `Evidence` (`EvidenceScope`)
3. `ClaimRevision` (`ClaimValues`, `EvidenceRef`)
4. `Decision`
5. `Receipt`
6. `Handoff` (`PendingOperationRef`)
7. `RunManifest` (`RepoCommits`, `ModelInfo`, `HarnessInfo`, `RuntimeCapabilities`)

JSON Schemas (Draft 2020-12) are frozen under `src/recheck/protocol/schemas/*.schema.json`.

## 2. Canonicalization, Timezone & Paths

- **Canonical JSON**: UTF-8 encoding, recursive Unicode codepoint sorted keys (`sort_keys=True`), compact separators `(",", ":")`, `ensure_ascii=False`, `allow_nan=False`.
- **Digests**: `sha256:<64 lowercase hex>` computed over canonical JSON UTF-8 bytes (`canonical_hash`). Inline `Event.payload` must match `Event.payload_hash`.
- **Timestamps**: Every timestamp must carry an explicit timezone offset (`Z` or `±HH:MM`). Naive timestamps are rejected with `RECHECK_E_INVALID_TIMESTAMP_NAIVE`. Accepted timestamps are normalized to UTC RFC3339 (`YYYY-MM-DDTHH:MM:SS(.ffffff)?Z`).
- **Paths**: Exact UTF-8 path preservation (including Chinese/Unicode file and directory paths); empty strings, NUL bytes, and invalid surrogates are rejected with `RECHECK_E_INVALID_PATH`.

## 3. Version Upgrade & Unknown Field Policy

- **Current version**: `1.0.0` (strictly validated directly).
- **Unknown major version** (e.g. `2.0.0`, `0.1.0`): ALWAYS rejected with `RECHECK_E_UNKNOWN_MAJOR_VERSION`.
- **Same major, different minor/patch** (e.g. `1.1.0`): ONLY accepted via an explicitly registered compatibility reader / migrator in `ProtocolCompatibilityRegistry`, whose output is normalized to `1.0.0` and then strictly validated with `extra="forbid"`. Unregistered minor versions are rejected with `RECHECK_E_UNSUPPORTED_MINOR_VERSION`.
- **Write protection**: `ValidatedJsonlStore` strictly validates every record (whether passed as a `dict` or a Pydantic model instance, catching `model_copy`/`model_construct` bypasses, nested sub-model mutations, and in-place `Event.payload` mutations) and re-validates the exact canonical wire JSON + duplicate `Event.event_id` (`RECHECK_E_DUPLICATE_EVENT`) BEFORE writing via atomic temporary file + `fsync` + `os.replace`. Rejected inputs leave storage untouched.
- **External reports (`ExternalReportEnvelope`)**: External tool reports (e.g. SURE `JsonReport v3`) reject missing required fields and unknown major `schema_version`, preserve unknown fields losslessly in `unknown_fields`, and expose only `verdict_eligible_fields()` (never `unknown_fields`) to verdict logic.

## 4. Frozen Error Codes

All protocol errors carry a deterministic `ProtocolErrorCode` (`RECHECK_E_*`), including `RECHECK_E_MISSING_REQUIRED_FIELD`, `RECHECK_E_UNKNOWN_FIELD`, `RECHECK_E_INVALID_SCHEMA_VERSION`, `RECHECK_E_UNKNOWN_MAJOR_VERSION`, `RECHECK_E_UNSUPPORTED_MINOR_VERSION`, `RECHECK_E_INVALID_TIMESTAMP_NAIVE`, `RECHECK_E_INVALID_TIMESTAMP_FORMAT`, `RECHECK_E_NON_FINITE_NUMBER`, `RECHECK_E_INVALID_VALUE`, `RECHECK_E_INVALID_HASH_FORMAT`, `RECHECK_E_PAYLOAD_HASH_MISMATCH`, `RECHECK_E_INVALID_PATH`, `RECHECK_E_DUPLICATE_EVENT`, `RECHECK_E_UNKNOWN_MODEL`, `RECHECK_E_EXTERNAL_REPORT_INVALID`, `RECHECK_E_SPLIT_CONFIG_INVALID`, `RECHECK_E_MISSING_FORMAL_SPLIT_KEY`, `RECHECK_E_FALLBACK_KEY_FORBIDDEN`, and `RECHECK_E_SECRET_LEAKAGE_DETECTED`.

## 5. Frozen Blind-Split Algorithm (`recheck-split-v1`)

- **Default ratios (configurable & frozen in manifest)**: `train = 6000 bps (60%)`, `dev = 2000 bps (20%)`, `blind = 2000 bps (20%)`, total `10000 bps`.
- **Transitive-closure atomic grouping**: Scenarios are grouped by connected components (Union-Find) across shared `family_id`, shared `raw_source_ids` (any common original data source, even across different families), and shared `pair_id` (paired variants).
- **Order-invariant `group_id`**: Each component's members are sorted by `(domain, scenario_id)` with sorted deduplicated `raw_source_ids`; `group_id = "grp_" + sha256(canonical_json(sorted_members)).hexdigest()`.
- **Frozen manifest**: `SplitManifest` records `algorithm_version`, `key_mode`, `ratios_bps`, sorted `groups`, and `manifest_digest` (`sha256` of key-free manifest body).
- **HMAC-SHA256 assignment**:
  - Message: `f"{algorithm_version}\x00group_id\x00{group_id}".encode("utf-8")`
  - Digest: `mac = HMAC-SHA256(key_bytes, message)`
  - Integer `u = int.from_bytes(mac[:8], "big", signed=False)` in `[0, 2^64 - 1]`
  - Exact integer boundaries on `scaled = u * 10000` with `SCALE = 2^64`:
    - `0 <= scaled < train_bps * SCALE` -> `train`
    - `train_bps * SCALE <= scaled < (train_bps + dev_bps) * SCALE` -> `dev`
    - `(train_bps + dev_bps) * SCALE <= scaled < 10000 * SCALE` -> `blind`
- **Private key contract**:
  - **Frozen binary encoding**: Both `FormalKeyFileProvider` and `FormalCallbackKeyProvider` read raw key bytes verbatim without `.strip()`. Leading/trailing whitespace bytes in non-blank keys (e.g. `b" " + b"x"*31`, `b"\nkey\t"`) are preserved identically by both providers (zero drift). Non-bytes, empty (`b""`), and ASCII-whitespace-only inputs (e.g. `b"   \n"`) are uniformly rejected with `RECHECK_E_MISSING_FORMAL_SPLIT_KEY`.
  - P0 verification uses `PublicTestKeyProvider` (`PUBLIC_TEST_SPLIT_KEY`) ONLY when `require_formal=False`.
  - Formal blind splits (`require_formal=True`, default) require a grader-side `FormalKeyFileProvider` or `FormalCallbackKeyProvider`. Missing formal keys fail with `RECHECK_E_MISSING_FORMAL_SPLIT_KEY`; passing or falling back to the public test key fails with `RECHECK_E_FALLBACK_KEY_FORBIDDEN`.
  - Split keys are never accepted via CLI arguments and must never appear in manifests, logs, evidence bundles, or solver environments.
