"""Frozen blind-split algorithm (`recheck-split-v1`) and grader private seed interface."""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
from pathlib import Path
from typing import Callable, Final, Literal, Mapping, Protocol, Sequence

from pydantic import Field, field_validator, model_validator

from recheck.protocol.canonical import canonical_hash, canonical_json_bytes, validate_sha256_prefixed
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode
from recheck.protocol.models import CURRENT_PROTOCOL_VERSION, StrictProtocolModel

SPLIT_ALGORITHM_VERSION: Final[str] = "recheck-split-v1"
SPLIT_TOTAL_BPS: Final[int] = 10_000
UINT64_SCALE: Final[int] = 1 << 64

# Public test key ONLY for P0 algorithm verification; formal blind splits MUST NOT use or fall back to it.
PUBLIC_TEST_SPLIT_KEY: Final[bytes] = b"recheck-p0-public-test-key-v1-not-for-formal-blind"

SplitName = Literal["train", "dev", "blind"]
KeyMode = Literal["public_test", "formal_grader"]


class SplitRatios(StrictProtocolModel):
    """Frozen split target ratios in integer basis points (sum must equal 10000)."""

    train_bps: int = Field(default=6000, ge=0, le=SPLIT_TOTAL_BPS)
    dev_bps: int = Field(default=2000, ge=0, le=SPLIT_TOTAL_BPS)
    blind_bps: int = Field(default=2000, ge=0, le=SPLIT_TOTAL_BPS)

    @field_validator("train_bps", "dev_bps", "blind_bps", mode="before")
    @classmethod
    def _reject_bool(cls, v: object) -> object:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ProtocolError(
                ProtocolErrorCode.SPLIT_CONFIG_INVALID,
                "Split ratios in basis points must be integers (booleans forbidden)",
            )
        return v

    @model_validator(mode="after")
    def _check_sum(self) -> SplitRatios:
        total = self.train_bps + self.dev_bps + self.blind_bps
        if total != SPLIT_TOTAL_BPS:
            raise ProtocolError(
                ProtocolErrorCode.SPLIT_CONFIG_INVALID,
                f"Split ratios must sum to {SPLIT_TOTAL_BPS} bps (got {total})",
                details={"train_bps": self.train_bps, "dev_bps": self.dev_bps, "blind_bps": self.blind_bps},
            )
        return self


DEFAULT_SPLIT_RATIOS: Final[SplitRatios] = SplitRatios(train_bps=6000, dev_bps=2000, blind_bps=2000)


class ScenarioDescriptor(StrictProtocolModel):
    """Scenario metadata required for leakage-free transitive-closure grouping."""

    scenario_id: str = Field(min_length=1)
    domain: Literal["materials", "software"]
    family_id: str = Field(min_length=1)
    raw_source_ids: tuple[str, ...] = Field(min_length=1)
    pair_id: str | None = None

    @field_validator("scenario_id", "family_id", mode="before")
    @classmethod
    def _non_empty(cls, v: object) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ProtocolError(
                ProtocolErrorCode.SPLIT_CONFIG_INVALID,
                "scenario_id and family_id must be non-empty strings",
            )
        return v

    @field_validator("pair_id", mode="before")
    @classmethod
    def _check_pair_id(cls, v: object) -> str | None:
        if v is None:
            return None
        if not isinstance(v, str) or not v.strip():
            raise ProtocolError(
                ProtocolErrorCode.SPLIT_CONFIG_INVALID,
                "pair_id must be None or a non-empty string",
            )
        return v

    @field_validator("raw_source_ids")
    @classmethod
    def _check_sources(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        if not v:
            raise ProtocolError(
                ProtocolErrorCode.SPLIT_CONFIG_INVALID,
                "raw_source_ids must contain at least one non-empty source identifier",
            )
        cleaned: list[str] = []
        for sid in v:
            if not isinstance(sid, str) or not sid.strip():
                raise ProtocolError(
                    ProtocolErrorCode.SPLIT_CONFIG_INVALID,
                    "Every raw_source_id must be a non-empty string",
                )
            cleaned.append(sid)
        return tuple(sorted(set(cleaned)))


class SplitGroupEntry(StrictProtocolModel):
    """Deterministic atomic group in the frozen split manifest (no secret key material)."""

    group_id: str = Field(min_length=1)
    scenario_ids: tuple[str, ...] = Field(min_length=1)
    domains: tuple[Literal["materials", "software"], ...] = Field(min_length=1)
    family_ids: tuple[str, ...] = Field(min_length=1)
    raw_source_ids: tuple[str, ...] = Field(min_length=1)
    pair_ids: tuple[str, ...] = ()


class SplitManifest(StrictProtocolModel):
    """Frozen, key-free manifest describing grouped scenarios and split parameters."""

    schema_version: Literal["1.0.0"]
    algorithm_version: Literal["recheck-split-v1"]
    key_mode: KeyMode
    ratios_bps: SplitRatios
    groups: tuple[SplitGroupEntry, ...]
    manifest_digest: str

    @field_validator("manifest_digest")
    @classmethod
    def _check_digest(cls, v: str) -> str:
        return validate_sha256_prefixed(v, field_name="manifest_digest")


class SplitAssignmentResult(StrictProtocolModel):
    """Result of applying `recheck-split-v1` to a frozen group manifest."""

    manifest: SplitManifest
    group_splits: dict[str, SplitName]
    scenario_splits: dict[str, SplitName]


def validate_raw_key_bytes(raw: object) -> bytes:
    """Validate split key bytes verbatim without stripping leading or trailing bytes.

    Frozen key encoding contract (`recheck-split-v1`):
    - Keys are raw binary bytes (`bytes` or `bytearray`), preserved byte-for-byte
      identically across file and callback providers (no `.strip()`).
    - Non-bytes, empty (`b""`), and ASCII-whitespace-only inputs (e.g. `b"   \\n"`)
      are uniformly rejected with `MISSING_FORMAL_SPLIT_KEY`.
    - Non-blank keys with leading or trailing whitespace bytes (e.g. `b" " + b"x"*31`)
      are valid raw binary keys and are never altered.
    """
    if not isinstance(raw, (bytes, bytearray)):
        raise ProtocolError(
            ProtocolErrorCode.MISSING_FORMAL_SPLIT_KEY,
            "Formal grader split key must be raw bytes",
        )
    key = bytes(raw)
    if len(key) == 0 or len(key.strip()) == 0:
        raise ProtocolError(
            ProtocolErrorCode.MISSING_FORMAL_SPLIT_KEY,
            "Formal grader split key must be non-empty binary bytes (empty or whitespace-only rejected)",
        )
    return key


class SplitKeyProvider(Protocol):
    """Grader-side interface supplying the HMAC-SHA256 split key without exposing it in manifests or CLI."""

    @property
    def mode(self) -> KeyMode: ...

    def load_key_bytes(self) -> bytes: ...


class PublicTestKeyProvider:
    """Explicit public test key provider for P0 algorithm verification ONLY."""

    @property
    def mode(self) -> KeyMode:
        return "public_test"

    def load_key_bytes(self) -> bytes:
        return PUBLIC_TEST_SPLIT_KEY

    def __repr__(self) -> str:
        return "PublicTestKeyProvider(mode='public_test')"

    __str__ = __repr__


class FormalKeyFileProvider:
    """Grader-side formal key provider reading key bytes from a protected file path or env pointer.

    NEVER falls back to PUBLIC_TEST_SPLIT_KEY when missing or empty.
    """

    def __init__(
        self,
        key_file: Path | None = None,
        *,
        env_var: str = "RECHECK_GRADER_SPLIT_KEY_FILE",
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._key_file = key_file
        self._env_var = env_var
        self._env = env

    @property
    def mode(self) -> KeyMode:
        return "formal_grader"

    def load_key_bytes(self) -> bytes:
        path = self._key_file
        if path is None:
            source_env = os.environ if self._env is None else self._env
            env_val = source_env.get(self._env_var, "").strip()
            if not env_val:
                raise ProtocolError(
                    ProtocolErrorCode.MISSING_FORMAL_SPLIT_KEY,
                    f"Formal grader split key missing: environment variable {self._env_var} is not set",
                    details={"env_var": self._env_var},
                )
            path = Path(env_val)

        if not path.is_file():
            raise ProtocolError(
                ProtocolErrorCode.MISSING_FORMAL_SPLIT_KEY,
                "Formal grader split key file does not exist",
                details={"env_var": self._env_var},
            )
        return validate_raw_key_bytes(path.read_bytes())

    def __repr__(self) -> str:
        return f"FormalKeyFileProvider(mode='formal_grader', env_var={self._env_var!r})"

    __str__ = __repr__


class FormalCallbackKeyProvider:
    """Grader-side formal key provider backed by a secure in-memory callback.

    NEVER falls back to PUBLIC_TEST_SPLIT_KEY when missing or empty.
    """

    def __init__(self, loader: Callable[[], bytes | None]) -> None:
        self._loader = loader

    @property
    def mode(self) -> KeyMode:
        return "formal_grader"

    def load_key_bytes(self) -> bytes:
        return validate_raw_key_bytes(self._loader())

    def __repr__(self) -> str:
        return "FormalCallbackKeyProvider(mode='formal_grader')"

    __str__ = __repr__


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def build_atomic_groups(scenarios: Sequence[ScenarioDescriptor]) -> tuple[SplitGroupEntry, ...]:
    """Group scenarios by the transitive closure of family_id, raw_source_ids, and pair_id.

    Output ordering and group IDs are strictly invariant to input order.
    """
    if not scenarios:
        raise ProtocolError(
            ProtocolErrorCode.SPLIT_CONFIG_INVALID,
            "Cannot build split groups from an empty scenario list",
        )

    seen_ids: set[str] = set()
    for item in scenarios:
        if item.scenario_id in seen_ids:
            raise ProtocolError(
                ProtocolErrorCode.SPLIT_CONFIG_INVALID,
                f"Duplicate scenario_id in split input: {item.scenario_id!r}",
                details={"scenario_id": item.scenario_id},
            )
        seen_ids.add(item.scenario_id)

    ordered = sorted(scenarios, key=lambda s: (s.domain, s.scenario_id))
    uf = _UnionFind(len(ordered))

    family_owner: dict[str, int] = {}
    source_owner: dict[str, int] = {}
    pair_owner: dict[str, int] = {}

    for idx, item in enumerate(ordered):
        if item.family_id in family_owner:
            uf.union(idx, family_owner[item.family_id])
        else:
            family_owner[item.family_id] = idx

        for src in item.raw_source_ids:
            if src in source_owner:
                uf.union(idx, source_owner[src])
            else:
                source_owner[src] = idx

        if item.pair_id is not None:
            if item.pair_id in pair_owner:
                uf.union(idx, pair_owner[item.pair_id])
            else:
                pair_owner[item.pair_id] = idx

    components: dict[int, list[ScenarioDescriptor]] = {}
    for idx, item in enumerate(ordered):
        root = uf.find(idx)
        components.setdefault(root, []).append(item)

    entries: list[SplitGroupEntry] = []
    for members in components.values():
        members_sorted = sorted(members, key=lambda s: (s.domain, s.scenario_id))
        canonical_members = [
            {
                "domain": m.domain,
                "family_id": m.family_id,
                "pair_id": m.pair_id,
                "raw_source_ids": list(m.raw_source_ids),
                "scenario_id": m.scenario_id,
            }
            for m in members_sorted
        ]
        group_id = "grp_" + hashlib.sha256(canonical_json_bytes(canonical_members)).hexdigest()
        entries.append(
            SplitGroupEntry(
                group_id=group_id,
                scenario_ids=tuple(m.scenario_id for m in members_sorted),
                domains=tuple(sorted({m.domain for m in members_sorted})),
                family_ids=tuple(sorted({m.family_id for m in members_sorted})),
                raw_source_ids=tuple(sorted({src for m in members_sorted for src in m.raw_source_ids})),
                pair_ids=tuple(sorted({m.pair_id for m in members_sorted if m.pair_id is not None})),
            )
        )

    entries.sort(key=lambda g: g.group_id)
    return tuple(entries)


def encode_split_message(group_id: str, *, algorithm_version: str = SPLIT_ALGORITHM_VERSION) -> bytes:
    """Versioned, unambiguous UTF-8 message encoding for HMAC-SHA256 split assignment."""
    if not group_id.startswith("grp_") or len(group_id) != 68:
        raise ProtocolError(
            ProtocolErrorCode.SPLIT_CONFIG_INVALID,
            f"Invalid canonical group_id format: {group_id!r}",
        )
    return f"{algorithm_version}\x00group_id\x00{group_id}".encode("utf-8")


def assign_bucket_from_uint64(u: int, ratios: SplitRatios = DEFAULT_SPLIT_RATIOS) -> SplitName:
    """Assign a 64-bit unsigned integer to train/dev/blind using exact integer thresholds.

    Boundaries (half-open intervals on `u * 10000` in `[0, 10000 * 2^64)`):
    - `[0, train_bps * 2^64)` -> `"train"`
    - `[train_bps * 2^64, (train_bps + dev_bps) * 2^64)` -> `"dev"`
    - `[(train_bps + dev_bps) * 2^64, 10000 * 2^64)` -> `"blind"`
    """
    if isinstance(u, bool) or not isinstance(u, int) or u < 0 or u >= UINT64_SCALE:
        raise ProtocolError(
            ProtocolErrorCode.SPLIT_CONFIG_INVALID,
            f"u must be a uint64 in [0, 2^64 - 1], got {u!r}",
        )
    scaled = u * SPLIT_TOTAL_BPS
    train_upper = ratios.train_bps * UINT64_SCALE
    dev_upper = (ratios.train_bps + ratios.dev_bps) * UINT64_SCALE
    if scaled < train_upper:
        return "train"
    if scaled < dev_upper:
        return "dev"
    return "blind"


def compute_group_split(
    group_id: str,
    key_bytes: bytes,
    *,
    ratios: SplitRatios = DEFAULT_SPLIT_RATIOS,
    algorithm_version: str = SPLIT_ALGORITHM_VERSION,
) -> SplitName:
    """Compute deterministic split assignment for a single group_id via HMAC-SHA256."""
    if not key_bytes:
        raise ProtocolError(
            ProtocolErrorCode.MISSING_FORMAL_SPLIT_KEY,
            "Split key bytes must be non-empty",
        )
    msg = encode_split_message(group_id, algorithm_version=algorithm_version)
    mac = hmac.new(key_bytes, msg, hashlib.sha256).digest()
    u = int.from_bytes(mac[:8], byteorder="big", signed=False)
    return assign_bucket_from_uint64(u, ratios)


def build_split_manifest(
    scenarios: Sequence[ScenarioDescriptor],
    *,
    key_mode: KeyMode,
    ratios: SplitRatios = DEFAULT_SPLIT_RATIOS,
) -> SplitManifest:
    """Construct the frozen, key-free split manifest and compute its canonical digest."""
    groups = build_atomic_groups(scenarios)
    unsigned_body = {
        "schema_version": CURRENT_PROTOCOL_VERSION,
        "algorithm_version": SPLIT_ALGORITHM_VERSION,
        "key_mode": key_mode,
        "ratios_bps": ratios.to_canonical_dict(),
        "groups": [g.to_canonical_dict() for g in groups],
    }
    digest = canonical_hash(unsigned_body)
    return SplitManifest(
        schema_version=CURRENT_PROTOCOL_VERSION,
        algorithm_version=SPLIT_ALGORITHM_VERSION,
        key_mode=key_mode,
        ratios_bps=ratios,
        groups=groups,
        manifest_digest=digest,
    )


def assign_splits(
    scenarios: Sequence[ScenarioDescriptor],
    *,
    key_provider: SplitKeyProvider | None,
    ratios: SplitRatios = DEFAULT_SPLIT_RATIOS,
    require_formal: bool = True,
) -> SplitAssignmentResult:
    """Freeze groups and assign train/dev/blind splits using HMAC-SHA256.

    When `require_formal=True` (the default), refuses `public_test` providers
    and fails loudly if the formal grader key is missing (zero fallback).
    """
    if key_provider is None:
        raise ProtocolError(
            ProtocolErrorCode.MISSING_FORMAL_SPLIT_KEY,
            "No split key provider supplied; refusing to fall back to public test key",
        )
    if require_formal and key_provider.mode != "formal_grader":
        raise ProtocolError(
            ProtocolErrorCode.FALLBACK_KEY_FORBIDDEN,
            "Formal blind split refuses non-formal/public_test key provider",
            details={"provided_mode": key_provider.mode},
        )

    key_bytes = validate_raw_key_bytes(key_provider.load_key_bytes())
    if require_formal and key_bytes == PUBLIC_TEST_SPLIT_KEY:
        raise ProtocolError(
            ProtocolErrorCode.FALLBACK_KEY_FORBIDDEN,
            "Formal blind split refuses the public test key bytes",
        )

    manifest = build_split_manifest(scenarios, key_mode=key_provider.mode, ratios=ratios)
    group_splits: dict[str, SplitName] = {}
    scenario_splits: dict[str, SplitName] = {}
    for group in manifest.groups:
        assigned = compute_group_split(group.group_id, key_bytes, ratios=ratios)
        group_splits[group.group_id] = assigned
        for sid in group.scenario_ids:
            scenario_splits[sid] = assigned

    return SplitAssignmentResult(
        manifest=manifest,
        group_splits=group_splits,
        scenario_splits=scenario_splits,
    )


def scan_for_secret_leakage(text: str, secret: bytes) -> list[str]:
    """Check whether raw UTF-8, hex, or base64 forms of a secret appear in text."""
    if not secret:
        return []
    leaks: list[str] = []
    candidates: list[tuple[str, str]] = [
        ("hex", secret.hex()),
        ("HEX", secret.hex().upper()),
        ("base64", base64.b64encode(secret).decode("ascii")),
    ]
    try:
        utf8_val = secret.decode("utf-8")
        if utf8_val:
            candidates.insert(0, ("utf8", utf8_val))
    except UnicodeDecodeError:
        pass

    for encoding_name, needle in candidates:
        if needle and needle in text:
            leaks.append(encoding_name)
    return leaks


def assert_no_secret_leakage(text: str, secret: bytes, *, context: str = "output") -> None:
    """Raise `SECRET_LEAKAGE_DETECTED` if any encoding of `secret` appears in `text`."""
    leaks = scan_for_secret_leakage(text, secret)
    if leaks:
        raise ProtocolError(
            ProtocolErrorCode.SECRET_LEAKAGE_DETECTED,
            f"Secret key material leaked in {context} (encodings: {', '.join(leaks)})",
            details={"context": context, "encodings": leaks},
        )
