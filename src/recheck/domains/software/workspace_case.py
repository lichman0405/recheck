"""Work-volume case-sensitivity probe and case-conflict-safe snapshot apply.

Paths are always preserved exactly as given (no lower-casing or normalisation).
A snapshot restore or cross-volume import whose paths collide case-insensitively
(such as ``src/Config.py`` and ``src/config.py``) stops before writing anything
and raises ``RECHECK_E_WORKSPACE_CASE_CONFLICT`` by reusing the P3.1 workspace
semantics.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Mapping

from recheck.control.workspace import (
    Workspace,
    assert_no_case_conflicts,
    detect_case_conflicts,
    validate_workspace_rel_path,
)
from recheck.protocol.canonical import sha256_prefixed
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode


def probe_work_volume_case_sensitivity(probe_root: Path | str) -> dict[str, object]:
    """Empirically probe whether the work volume is case-sensitive.

    Creates an isolated probe directory, writes a lower-case file and checks
    whether its upper-case spelling resolves to the same entry.  Original paths
    are left untouched; the probe directory is removed afterwards.
    """
    root = Path(probe_root)
    root.mkdir(parents=True, exist_ok=True)
    probe_dir = Path(tempfile.mkdtemp(prefix="case_probe_", dir=str(root)))
    try:
        lower = probe_dir / "recheck_case_probe_a.txt"
        upper = probe_dir / "RECHECK_CASE_PROBE_A.TXT"
        lower.write_bytes(b"probe")
        upper_resolves = upper.exists()
        same_file = False
        if upper_resolves:
            try:
                same_file = lower.samefile(upper)
            except OSError:
                same_file = False
        case_sensitive = not upper_resolves
        detection = "case_variant_absent" if case_sensitive else "case_variant_resolves"
        return {
            "case_sensitive": case_sensitive,
            "detected_by": detection,
            "upper_variant_resolves": upper_resolves,
            "same_file": same_file,
            "raw_paths_preserved": True,
            "probe_root": str(root),
        }
    finally:
        for child in sorted(probe_dir.iterdir()):
            try:
                child.unlink()
            except OSError:
                pass
        try:
            probe_dir.rmdir()
        except OSError:
            pass


def check_case_conflicts(paths: list[str], *, context: str = "software workspace") -> list[tuple[str, str]]:
    """Return case-only collision pairs; raises on path escapes."""
    for rel in paths:
        validate_workspace_rel_path(rel)
    return detect_case_conflicts(paths)


def assert_snapshot_paths_safe(paths: list[str], *, context: str = "software snapshot") -> None:
    """Reject a snapshot file set containing case-only collisions."""
    assert_no_case_conflicts(paths, context=context)


def safe_apply_snapshot(
    dest_root: Path | str,
    files: Mapping[str, bytes | str],
    *,
    source_case_sensitive: bool | None = None,
    target_case_sensitive: bool | None = None,
    context: str = "software snapshot restore",
) -> dict[str, object]:
    """Apply a file snapshot, refusing case conflicts before any write.

    Checks are performed over incoming paths and any existing files under
    ``dest_root`` before the first file is written.  On conflict a
    ``RECHECK_E_WORKSPACE_CASE_CONFLICT`` error is raised and the destination
    remains unchanged.
    """
    dest = Path(dest_root)
    incoming = sorted(files.keys())
    for rel in incoming:
        validate_workspace_rel_path(rel)
        if not isinstance(files[rel], (bytes, str)):
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                f"Snapshot content for {rel!r} must be bytes or str",
            )
    assert_no_case_conflicts(incoming, context=context)
    if dest.exists():
        existing_files: list[str] = []
        for path in sorted(dest.rglob("*")):
            if path.is_dir() or path.is_file() or path.is_symlink():
                existing_files.append(path.relative_to(dest).as_posix())
        assert_no_case_conflicts(existing_files + incoming, context=f"{context} destination")
    else:
        existing_files = []

    workspace = Workspace(dest)
    written: list[str] = []
    for rel in incoming:
        workspace.write_bytes(rel, files[rel])
        written.append(rel)
    return {
        "applied_paths": written,
        "original_paths_preserved": written == incoming,
        "source_case_sensitive": source_case_sensitive,
        "target_case_sensitive": target_case_sensitive,
        "destination": str(dest),
    }


def snapshot_manifest_with_case_check(
    project_dir: Path | str,
    *,
    context: str = "software snapshot",
) -> dict[str, object]:
    """Build a simple content manifest, refusing case conflicts in source paths."""
    root = Path(project_dir)
    rel_paths: list[str] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and not path.is_symlink():
            rel_paths.append(path.relative_to(root).as_posix())
    assert_no_case_conflicts(rel_paths, context=context)
    entries = []
    for rel in rel_paths:
        data = (root / Path(*rel.split("/"))).read_bytes()
        entries.append({"path": rel, "sha256": sha256_prefixed(data), "size_bytes": len(data)})
    return {
        "context": context,
        "paths": rel_paths,
        "entries": entries,
        "case_conflicts": [],
    }
