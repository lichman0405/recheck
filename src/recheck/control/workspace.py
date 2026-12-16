"""Independent portable workspace interface: content-hash manifests, diffs, safe apply."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import tempfile
from typing import Any

from recheck.control.models import (
    UtcDatetime,
    WorkspaceDiff,
    WorkspaceDiffEntry,
    WorkspaceFileEntry,
    WorkspaceSnapshot,
)
from recheck.core.objects import ObjectRef, ObjectStore
from recheck.protocol.canonical import sha256_prefixed
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode

DRIVE_RE = re.compile(r"^[A-Za-z]:")


def validate_workspace_rel_path(path: Any) -> str:
    """Validate a portable relative POSIX workspace path, rejecting escapes."""
    if not isinstance(path, str) or not path:
        raise ProtocolError(
            ProtocolErrorCode.WORKSPACE_PATH_ESCAPE,
            f"Workspace path must be a non-empty relative string: {path!r}",
        )
    if "\x00" in path:
        raise ProtocolError(
            ProtocolErrorCode.WORKSPACE_PATH_ESCAPE,
            "Workspace path contains NUL byte",
            details={"path": path},
        )
    if "\\" in path:
        raise ProtocolError(
            ProtocolErrorCode.WORKSPACE_PATH_ESCAPE,
            "Backslash path separators are not portable; use POSIX '../' safe relative paths",
            details={"path": path},
        )
    if path.startswith("/") or DRIVE_RE.match(path):
        raise ProtocolError(
            ProtocolErrorCode.WORKSPACE_PATH_ESCAPE,
            f"Absolute or drive-qualified workspace path is forbidden: {path!r}",
            details={"path": path},
        )
    parts = path.split("/")
    if any(part == "" for part in parts):
        raise ProtocolError(
            ProtocolErrorCode.WORKSPACE_PATH_ESCAPE,
            f"Workspace path has an empty component: {path!r}",
            details={"path": path},
        )
    for part in parts:
        if part in (".", ".."):
            raise ProtocolError(
                ProtocolErrorCode.WORKSPACE_PATH_ESCAPE,
                f"Workspace path traversal component is forbidden: {path!r}",
                details={"path": path, "component": part},
            )
    return path


def detect_case_conflicts(paths: list[str]) -> list[tuple[str, str]]:
    """Return ordered (existing, incoming) path pairs that collide case-insensitively."""
    seen: dict[str, str] = {}
    conflicts: list[tuple[str, str]] = []
    for path in sorted(paths):
        validate_workspace_rel_path(path)
        parts = path.split("/")
        for idx in range(1, len(parts) + 1):
            prefix = "/".join(parts[:idx])
            folded = prefix.casefold()
            existing = seen.get(folded)
            if existing is not None and existing != prefix:
                conflicts.append((existing, prefix))
            else:
                seen[folded] = prefix
    # Deduplicate deterministic pairs.
    out: list[tuple[str, str]] = []
    for pair in conflicts:
        if pair not in out:
            out.append(pair)
    return out


def assert_no_case_conflicts(paths: list[str], *, context: str = "workspace") -> None:
    conflicts = detect_case_conflicts(paths)
    if conflicts:
        raise ProtocolError(
            ProtocolErrorCode.WORKSPACE_CASE_CONFLICT,
            f"Case-only path collision detected in {context}: {conflicts[0][0]!r} vs {conflicts[0][1]!r}",
            details={"conflicts": [list(p) for p in conflicts], "context": context},
        )


def ensure_under_root(root: Path, rel_path: str) -> Path:
    validate_workspace_rel_path(rel_path)
    root_resolved = root.resolve()
    candidate = root / Path(*rel_path.split("/"))
    try:
        resolved = candidate.resolve(strict=False)
    except OSError as exc:
        raise ProtocolError(
            ProtocolErrorCode.WORKSPACE_PATH_ESCAPE,
            f"Workspace path cannot be resolved: {rel_path!r}",
            details={"path": rel_path},
        ) from exc
    if resolved != root_resolved and root_resolved not in resolved.parents:
        raise ProtocolError(
            ProtocolErrorCode.WORKSPACE_PATH_ESCAPE,
            f"Workspace path escapes root: {rel_path!r}",
            details={"path": rel_path},
        )
    return candidate


def resolve_object_ref(ref_or_digest: str) -> str:
    """Normalize `objects/<aa>/<62hex>`, `sha256:<hex>`, or `<64hex>` to prefixed digest."""
    if not isinstance(ref_or_digest, str) or not ref_or_digest:
        raise ProtocolError(ProtocolErrorCode.WORKSPACE_SNAPSHOT_CORRUPT, "Empty object reference")
    if ref_or_digest.startswith("sha256:"):
        hex_part = ref_or_digest[len("sha256:") :]
        if re.match(r"^[0-9a-f]{64}$", hex_part):
            return f"sha256:{hex_part}"
    if re.match(r"^[0-9a-f]{64}$", ref_or_digest):
        return f"sha256:{ref_or_digest}"
    match = re.match(r"^objects/([0-9a-f]{2})/([0-9a-f]{62})$", ref_or_digest)
    if match:
        return f"sha256:{match.group(1)}{match.group(2)}"
    raise ProtocolError(
        ProtocolErrorCode.WORKSPACE_SNAPSHOT_CORRUPT,
        f"Unrecognized object reference: {ref_or_digest!r}",
        details={"ref": ref_or_digest},
    )


class Workspace:
    """Isolated on-disk workspace directory with portable manifest/diff support."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _walk_files(self) -> list[str]:
        if not self.root.exists():
            return []
        files: list[str] = []
        for dirpath, dirnames, filenames in os.walk(self.root, followlinks=False):
            dirnames.sort()
            filenames.sort()
            base = Path(dirpath)
            rel_dir = base.relative_to(self.root)
            for name in dirnames + filenames:
                full = base / name
                if full.is_symlink():
                    raise ProtocolError(
                        ProtocolErrorCode.WORKSPACE_PATH_ESCAPE,
                        f"Symlink in workspace is forbidden: {full}",
                    )
            for fname in filenames:
                rel = (rel_dir / fname).as_posix() if str(rel_dir) != "." else fname
                validate_workspace_rel_path(rel)
                files.append(rel)
        files.sort()
        assert_no_case_conflicts(files, context="workspace directory")
        return files

    def list_files(self) -> list[str]:
        return self._walk_files()

    def read_bytes(self, rel_path: str) -> bytes:
        target = ensure_under_root(self.root, rel_path)
        if not target.is_file():
            raise FileNotFoundError(rel_path)
        return target.read_bytes()

    def write_bytes(self, rel_path: str, data: bytes | str) -> None:
        raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        existing = self._walk_files()
        candidate_paths = sorted(set(existing) | {rel_path})
        assert_no_case_conflicts(candidate_paths, context="workspace write")
        target = ensure_under_root(self.root, rel_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".ws_", dir=str(target.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(raw)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, target)
        except BaseException:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def delete_file(self, rel_path: str) -> None:
        target = ensure_under_root(self.root, rel_path)
        if target.exists():
            target.unlink()
        parent = target.parent
        while parent != self.root and parent != parent.parent:
            try:
                parent.rmdir()
            except OSError:
                break
            parent = parent.parent

    def snapshot(
        self,
        store: ObjectStore,
        *,
        snapshot_id: str | None = None,
        created_at: dt.datetime | None = None,
    ) -> tuple[WorkspaceSnapshot, dict[str, bytes]]:
        """Build a content-hash snapshot manifest (does not archive it)."""
        files = self._walk_files()
        entries: list[WorkspaceFileEntry] = []
        contents: dict[str, bytes] = {}
        for rel in files:
            data = (self.root / Path(*rel.split("/"))).read_bytes()
            ref = store.ref_for_bytes(data)
            digest = sha256_prefixed(data)
            entries.append(
                WorkspaceFileEntry(
                    path=rel,
                    size_bytes=len(data),
                    sha256=digest,
                    object_ref=ref.rel_path,
                )
            )
            contents[digest] = data
        now = dt.datetime.now(dt.timezone.utc) if created_at is None else created_at
        snap = WorkspaceSnapshot(
            snapshot_id=snapshot_id or f"snap_{secrets.token_hex(12)}",
            entries=tuple(entries),
            created_at=now,
        )
        return snap, contents

    def reset_to_empty(self) -> None:
        if self.root.exists():
            for child in list(self.root.iterdir()):
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child)
                else:
                    child.unlink(missing_ok=True)
        else:
            self.root.mkdir(parents=True, exist_ok=True)

    def apply_snapshot(
        self,
        snapshot: WorkspaceSnapshot,
        store: ObjectStore,
        *,
        verify_contents: dict[str, bytes] | None = None,
    ) -> None:
        """Apply a snapshot atomically; verify all paths and bytes before touching target."""
        paths = [entry.path for entry in snapshot.entries]
        for path in paths:
            validate_workspace_rel_path(path)
        assert_no_case_conflicts(paths, context="snapshot apply")
        if len(set(paths)) != len(paths):
            raise ProtocolError(
                ProtocolErrorCode.WORKSPACE_SNAPSHOT_CORRUPT,
                "Snapshot contains duplicate paths",
                details={"paths": paths},
            )
        content_map: dict[str, bytes] = {}
        for entry in snapshot.entries:
            digest = entry.sha256
            if verify_contents is not None and digest in verify_contents:
                data = verify_contents[digest]
            else:
                try:
                    data = store.get_bytes(digest)
                except ProtocolError as exc:
                    raise ProtocolError(
                        ProtocolErrorCode.WORKSPACE_SNAPSHOT_CORRUPT,
                        f"Snapshot content object missing or corrupt for {entry.path!r}: {exc.code.value}",
                        details={"path": entry.path, "digest": digest, "cause": exc.to_dict()},
                    ) from exc
            if len(data) != entry.size_bytes or sha256_prefixed(data) != entry.sha256:
                raise ProtocolError(
                    ProtocolErrorCode.WORKSPACE_SNAPSHOT_CORRUPT,
                    f"Snapshot content hash/size mismatch for {entry.path!r}",
                    details={"path": entry.path, "expected_size": entry.size_bytes},
                )
            expected_ref = store.ref_for_bytes(data).rel_path
            if entry.object_ref != expected_ref:
                raise ProtocolError(
                    ProtocolErrorCode.WORKSPACE_SNAPSHOT_CORRUPT,
                    f"Snapshot object_ref mismatch for {entry.path!r}",
                    details={"path": entry.path, "expected": expected_ref, "actual": entry.object_ref},
                )
            content_map[entry.path] = data

        parent = self.root.parent
        parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".ws_apply_", dir=str(parent)))
        backup: Path | None = None
        try:
            for entry in snapshot.entries:
                target = ensure_under_root(staging, entry.path)
                target.parent.mkdir(parents=True, exist_ok=True)
                with open(target, "wb") as handle:
                    handle.write(content_map[entry.path])
                    handle.flush()
                    os.fsync(handle.fileno())
            if self.root.exists():
                backup = Path(tempfile.mkdtemp(prefix=".ws_old_", dir=str(parent)))
                backup.rmdir()
                os.replace(self.root, backup)
            os.replace(staging, self.root)
            staging = None  # type: ignore[assignment]
            if backup is not None:
                shutil.rmtree(backup, ignore_errors=True)
        except BaseException:
            if staging is not None and staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
            if backup is not None and backup.exists() and not self.root.exists():
                os.replace(backup, self.root)
            raise


def verify_snapshot_ref(
    ref_or_digest: str,
    store: ObjectStore,
    *,
    require_files: bool = True,
) -> tuple[WorkspaceSnapshot, dict[str, bytes]]:
    """Load, hash-verify, parse and content-verify a snapshot; never returns corrupt data."""
    digest = resolve_object_ref(ref_or_digest)
    try:
        raw = store.get_bytes(digest)
    except ProtocolError as exc:
        raise ProtocolError(
            ProtocolErrorCode.WORKSPACE_SNAPSHOT_CORRUPT,
            f"Workspace snapshot object missing or hash-corrupt: {exc.code.value}",
            details={"ref": ref_or_digest, "digest": digest, "cause": exc.to_dict()},
        ) from exc
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError(
            ProtocolErrorCode.WORKSPACE_SNAPSHOT_CORRUPT,
            f"Workspace snapshot JSON is corrupt: {exc}",
            details={"ref": ref_or_digest, "digest": digest},
        ) from exc
    if not isinstance(parsed, dict):
        raise ProtocolError(
            ProtocolErrorCode.WORKSPACE_SNAPSHOT_CORRUPT,
            "Workspace snapshot JSON must be an object",
        )
    try:
        snapshot = WorkspaceSnapshot.model_validate(parsed)
    except Exception as exc:  # pydantic ValidationError or ProtocolError
        raise ProtocolError(
            ProtocolErrorCode.WORKSPACE_SNAPSHOT_CORRUPT,
            f"Workspace snapshot schema validation failed: {exc}",
            details={"ref": ref_or_digest, "digest": digest},
        ) from exc
    paths = [entry.path for entry in snapshot.entries]
    for path in paths:
        validate_workspace_rel_path(path)
    assert_no_case_conflicts(paths, context="snapshot verify")
    if len(set(paths)) != len(paths):
        raise ProtocolError(
            ProtocolErrorCode.WORKSPACE_SNAPSHOT_CORRUPT,
            "Workspace snapshot contains duplicate paths",
        )
    contents: dict[str, bytes] = {}
    if require_files:
        for entry in snapshot.entries:
            try:
                data = store.get_bytes(entry.sha256)
            except ProtocolError as exc:
                raise ProtocolError(
                    ProtocolErrorCode.WORKSPACE_SNAPSHOT_CORRUPT,
                    f"Snapshot file content missing or hash-corrupt for {entry.path!r}",
                    details={"path": entry.path, "digest": entry.sha256, "cause": exc.to_dict()},
                ) from exc
            if len(data) != entry.size_bytes or sha256_prefixed(data) != entry.sha256:
                raise ProtocolError(
                    ProtocolErrorCode.WORKSPACE_SNAPSHOT_CORRUPT,
                    f"Snapshot file content digest mismatch for {entry.path!r}",
                    details={"path": entry.path, "digest": entry.sha256},
                )
            if entry.object_ref != store.ref_for_bytes(data).rel_path:
                raise ProtocolError(
                    ProtocolErrorCode.WORKSPACE_SNAPSHOT_CORRUPT,
                    f"Snapshot file object_ref mismatch for {entry.path!r}",
                    details={"path": entry.path},
                )
            contents[entry.sha256] = data
    return snapshot, contents


def verify_diff_ref(ref_or_digest: str, store: ObjectStore) -> WorkspaceDiff:
    digest = resolve_object_ref(ref_or_digest)
    try:
        raw = store.get_bytes(digest)
    except ProtocolError as exc:
        raise ProtocolError(
            ProtocolErrorCode.WORKSPACE_SNAPSHOT_CORRUPT,
            f"Workspace diff object missing or hash-corrupt: {exc.code.value}",
            details={"ref": ref_or_digest, "digest": digest},
        ) from exc
    try:
        parsed = json.loads(raw.decode("utf-8"))
        return WorkspaceDiff.model_validate(parsed)
    except Exception as exc:
        raise ProtocolError(
            ProtocolErrorCode.WORKSPACE_SNAPSHOT_CORRUPT,
            f"Workspace diff JSON is corrupt: {exc}",
            details={"ref": ref_or_digest, "digest": digest},
        ) from exc


def compute_diff(
    from_snapshot: WorkspaceSnapshot,
    to_snapshot: WorkspaceSnapshot,
    *,
    from_digest: str | None = None,
    to_digest: str | None = None,
    diff_id: str | None = None,
    created_at: dt.datetime | None = None,
) -> WorkspaceDiff:
    """Compute a sorted path-level diff manifest between two snapshots."""
    old = {entry.path: entry for entry in from_snapshot.entries}
    new = {entry.path: entry for entry in to_snapshot.entries}
    entries: list[WorkspaceDiffEntry] = []
    for path in sorted(set(old) | set(new)):
        if path not in old:
            e = new[path]
            entries.append(
                WorkspaceDiffEntry(
                    path=path,
                    change="added",
                    size_bytes=e.size_bytes,
                    sha256=e.sha256,
                    object_ref=e.object_ref,
                )
            )
        elif path not in new:
            entries.append(WorkspaceDiffEntry(path=path, change="deleted"))
        else:
            a, b = old[path], new[path]
            if a.sha256 != b.sha256 or a.size_bytes != b.size_bytes:
                entries.append(
                    WorkspaceDiffEntry(
                        path=path,
                        change="modified",
                        size_bytes=b.size_bytes,
                        sha256=b.sha256,
                        object_ref=b.object_ref,
                    )
                )
    now = dt.datetime.now(dt.timezone.utc) if created_at is None else created_at
    f_digest = from_digest or _snapshot_digest_placeholder(from_snapshot)
    t_digest = to_digest or _snapshot_digest_placeholder(to_snapshot)
    return WorkspaceDiff(
        diff_id=diff_id or f"diff_{secrets.token_hex(12)}",
        from_snapshot_digest=f_digest,
        to_snapshot_digest=t_digest,
        entries=tuple(entries),
        created_at=now,
    )


def _snapshot_digest_placeholder(snapshot: WorkspaceSnapshot) -> str:
    # Deterministic content hash fallback when caller did not pass archived object digest.
    raw = snapshot.to_canonical_json().encode("utf-8")
    return f"sha256:{hashlib.sha256(raw).hexdigest()}"


def snapshot_from_files(
    files: dict[str, bytes],
    store: ObjectStore,
    *,
    snapshot_id: str | None = None,
    created_at: dt.datetime | None = None,
) -> tuple[WorkspaceSnapshot, dict[str, bytes]]:
    """Build a snapshot manifest directly from an in-memory file map."""
    paths = sorted(files)
    for path in paths:
        validate_workspace_rel_path(path)
    assert_no_case_conflicts(paths, context="in-memory snapshot")
    entries: list[WorkspaceFileEntry] = []
    contents: dict[str, bytes] = {}
    for rel in paths:
        data = bytes(files[rel])
        ref = store.ref_for_bytes(data)
        digest = sha256_prefixed(data)
        entries.append(
            WorkspaceFileEntry(
                path=rel,
                size_bytes=len(data),
                sha256=digest,
                object_ref=ref.rel_path,
            )
        )
        contents[digest] = data
    now = dt.datetime.now(dt.timezone.utc) if created_at is None else created_at
    snap = WorkspaceSnapshot(
        snapshot_id=snapshot_id or f"snap_{secrets.token_hex(12)}",
        entries=tuple(entries),
        created_at=now,
    )
    return snap, contents
