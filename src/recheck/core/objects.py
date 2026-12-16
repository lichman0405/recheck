"""Content-addressed object store: temp -> fsync -> sha256 verify -> atomic replace -> dir fsync."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import tempfile
from typing import Any

from recheck.protocol.errors import ProtocolError, ProtocolErrorCode

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
PREFIXED_HEX_RE = re.compile(r"^sha256:([0-9a-f]{64})$")


def _parse_digest_hex(digest: str) -> str:
    if not isinstance(digest, str):
        raise ProtocolError(
            ProtocolErrorCode.INVALID_HASH_FORMAT,
            "Object digest must be a sha256:<64 lowercase hex> string",
        )
    match = PREFIXED_HEX_RE.match(digest)
    if match:
        return match.group(1)
    if HEX64_RE.match(digest):
        return digest
    raise ProtocolError(
        ProtocolErrorCode.INVALID_HASH_FORMAT,
        f"Invalid object digest: {digest!r}",
        details={"digest": digest},
    )


def _fsync_dir(path: Path) -> None:
    """Best-effort POSIX directory fsync (required to persist rename durability)."""
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@dataclass(frozen=True)
class ObjectRef:
    """Committed content-addressed object reference."""

    digest: str
    digest_hex: str
    rel_path: str
    size_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "digest": self.digest,
            "digest_hex": self.digest_hex,
            "rel_path": self.rel_path,
            "size_bytes": self.size_bytes,
        }


@dataclass(frozen=True)
class ScannedObject:
    digest: str
    digest_hex: str
    path: Path
    size_bytes: int
    valid: bool


@dataclass(frozen=True)
class ObjectScan:
    objects: dict[str, ScannedObject]
    temp_files: tuple[str, ...]


class ObjectStore:
    """Content-addressed files rooted at `<root>/<aa>/<62hex>`.

    `root` is normally `<ledger_root>/objects`; object relative paths are
    reported as `objects/<aa>/<62hex>`.
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def path_for_hex(self, digest_hex: str) -> Path:
        if not HEX64_RE.match(digest_hex):
            raise ProtocolError(
                ProtocolErrorCode.INVALID_HASH_FORMAT,
                f"Invalid object digest hex: {digest_hex!r}",
            )
        return self.root / digest_hex[:2] / digest_hex[2:]

    def path_for_digest(self, digest: str) -> Path:
        return self.path_for_hex(_parse_digest_hex(digest))

    def ref_for_bytes(self, data: bytes) -> ObjectRef:
        if not isinstance(data, (bytes, bytearray)):
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                f"Object data must be bytes, got {type(data).__name__}",
            )
        raw = bytes(data)
        digest_hex = hashlib.sha256(raw).hexdigest()
        return ObjectRef(
            digest=f"sha256:{digest_hex}",
            digest_hex=digest_hex,
            rel_path=f"objects/{digest_hex[:2]}/{digest_hex[2:]}",
            size_bytes=len(raw),
        )

    def put_bytes(self, data: bytes) -> ObjectRef:
        """Archive bytes durably and atomically; idempotent for identical content."""
        ref = self.ref_for_bytes(data)
        raw = bytes(data)
        self.root.mkdir(parents=True, exist_ok=True)
        tmp_dir = self.root / ".tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        target_dir = self.root / ref.digest_hex[:2]
        target_dir.mkdir(parents=True, exist_ok=True)
        final_path = target_dir / ref.digest_hex[2:]

        fd, tmp_name = tempfile.mkstemp(prefix="obj_", dir=str(tmp_dir))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(raw)
                handle.flush()
                os.fsync(handle.fileno())

            # Re-read the durable temp file and verify its SHA-256 before archiving.
            read_back = tmp_path.read_bytes()
            actual_hex = hashlib.sha256(read_back).hexdigest()
            if actual_hex != ref.digest_hex:
                raise ProtocolError(
                    ProtocolErrorCode.OBJECT_HASH_MISMATCH,
                    "Temporary object failed SHA-256 verification before archive",
                    details={"expected": ref.digest_hex, "actual": actual_hex},
                )

            if final_path.exists():
                try:
                    existing_hex = hashlib.sha256(final_path.read_bytes()).hexdigest()
                except OSError:
                    existing_hex = ""
                if existing_hex == ref.digest_hex:
                    tmp_path.unlink(missing_ok=True)
                    return ref
                # Corrupted pre-existing object is atomically repaired below.

            os.replace(tmp_path, final_path)
            _fsync_dir(target_dir)
            _fsync_dir(self.root)
            return ref
        except BaseException:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def exists(self, digest: str) -> bool:
        return self.path_for_digest(digest).is_file()

    def get_bytes(self, digest: str) -> bytes:
        digest_hex = _parse_digest_hex(digest)
        path = self.path_for_hex(digest_hex)
        try:
            raw = path.read_bytes()
        except FileNotFoundError as exc:
            raise ProtocolError(
                ProtocolErrorCode.OBJECT_NOT_FOUND,
                f"Object not found: {digest}",
                details={"digest": digest, "path": str(path)},
            ) from exc
        actual_hex = hashlib.sha256(raw).hexdigest()
        if actual_hex != digest_hex:
            raise ProtocolError(
                ProtocolErrorCode.OBJECT_HASH_MISMATCH,
                f"Object content hash mismatch for {digest}",
                details={"expected": digest_hex, "actual": actual_hex},
            )
        return raw

    def scan(self) -> ObjectScan:
        """Scan archive files and verify their content hashes."""
        found: dict[str, ScannedObject] = {}
        temp_files: list[str] = []
        if not self.root.exists():
            return ObjectScan(objects=found, temp_files=())
        tmp_dir = self.root / ".tmp"
        if tmp_dir.is_dir():
            for child in sorted(tmp_dir.iterdir()):
                if child.is_file():
                    temp_files.append(str(child))
        for shard in sorted(self.root.iterdir()):
            if not shard.is_dir() or shard.name == ".tmp" or not re.match(r"^[0-9a-f]{2}$", shard.name):
                continue
            for entry in sorted(shard.iterdir()):
                if not entry.is_file() or not re.match(r"^[0-9a-f]{62}$", entry.name):
                    continue
                digest_hex = shard.name + entry.name
                raw = entry.read_bytes()
                actual_hex = hashlib.sha256(raw).hexdigest()
                digest = f"sha256:{digest_hex}"
                found[digest] = ScannedObject(
                    digest=digest,
                    digest_hex=digest_hex,
                    path=entry,
                    size_bytes=len(raw),
                    valid=(actual_hex == digest_hex),
                )
        return ObjectScan(objects=found, temp_files=tuple(temp_files))
