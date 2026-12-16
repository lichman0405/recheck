"""Independent fixed-check execution, immutable receipts and project fingerprints.

The evaluator runs its own fixed checker program (never SURE) to produce one
immutable receipt per acceptance condition.  A receipt records ``check_id``,
``checker_digest``, ``input_digest``, ``result`` (pass/fail/error/not_run),
``artifact_hash``, ``coverage`` (scope and ``is_complete``) and
``project_fingerprint``.

Project fingerprinting here is a stable canonical content digest over the
project tree.  SURE's own ``JsonReport`` exposes a per-invocation
``project_fingerprint`` identifier while its stable fingerprint digest only
appears in stage-3 detail text; both are preserved by the adapter, and this
stable digest is what check receipts bind to so reuse across invocations is
meaningful.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import tempfile
from typing import Any, Iterable, Mapping

from recheck.control.workspace import validate_workspace_rel_path
from recheck.protocol.canonical import canonical_hash, canonical_json_str, sha256_prefixed
from recheck.protocol.errors import ProtocolError, ProtocolErrorCode

CHECKER_VERSION = "recheck.software.fixed-checker.v1"
RECEIPT_SCHEMA_VERSION = "software-check-receipt-v1"
PROJECT_FINGERPRINT_DOMAIN = "recheck.software.project-fingerprint.v1"
INPUT_DIGEST_DOMAIN = "recheck.software.check-input.v1"

VALID_RESULTS = ("pass", "fail", "error", "not_run")

SHA256_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
RECEIPT_DIGEST_FIELDS = ("checker_digest", "input_digest", "artifact_hash", "project_fingerprint")


def validate_check_id(check_id: Any) -> str:
    """Validate that a check_id is a safe single path-segment identifier.

    Colons (e.g. ``check:feature_a``) are permitted; path separators, dot
    traversal segments, NUL bytes, whitespace padding and empty values are
    rejected so receipt/artifact stores can never escape their root.
    """
    if not isinstance(check_id, str) or not check_id:
        raise ProtocolError(
            ProtocolErrorCode.INVALID_VALUE,
            "Check id must be a non-empty string",
            details={"check_id": check_id},
        )
    if check_id != check_id.strip():
        raise ProtocolError(
            ProtocolErrorCode.INVALID_VALUE,
            "Check id must not contain leading or trailing whitespace",
            details={"check_id": check_id},
        )
    if "\x00" in check_id:
        raise ProtocolError(
            ProtocolErrorCode.INVALID_VALUE,
            "Check id must not contain NUL bytes",
            details={"check_id": check_id},
        )
    if "/" in check_id or "\\" in check_id:
        raise ProtocolError(
            ProtocolErrorCode.WORKSPACE_PATH_ESCAPE,
            "Check id must be a single path segment without separators",
            details={"check_id": check_id},
        )
    if check_id in (".", ".."):
        raise ProtocolError(
            ProtocolErrorCode.WORKSPACE_PATH_ESCAPE,
            "Check id must not be a dot traversal segment",
            details={"check_id": check_id},
        )
    return check_id


# Backwards-friendly private alias used by internal call sites and tests.
_validate_check_id = validate_check_id


def _ensure_strictly_inside(base: Path, candidate: Path, *, context: str) -> Path:
    base_resolved = base.resolve()
    try:
        candidate_resolved = candidate.resolve(strict=False)
    except OSError as exc:
        raise ProtocolError(
            ProtocolErrorCode.WORKSPACE_PATH_ESCAPE,
            f"Cannot resolve {context} path",
            details={"path": str(candidate)},
        ) from exc
    if base_resolved not in candidate_resolved.parents:
        raise ProtocolError(
            ProtocolErrorCode.WORKSPACE_PATH_ESCAPE,
            f"{context} path escapes its store root",
            details={"path": str(candidate)},
        )
    return candidate


def _coverage_is_inconsistent(coverage: Any) -> bool:
    if not isinstance(coverage, Mapping):
        return False
    if coverage.get("is_complete") is not True:
        return False
    gaps = coverage.get("coverage_gaps")
    missing = coverage.get("missing_inputs")
    scope = coverage.get("scope")
    dep = scope.get("dependency_manifest_complete") if isinstance(scope, Mapping) else None
    return bool(gaps) or bool(missing) or dep is False

IGNORED_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".bzr",
        ".jj",
        "node_modules",
        "vendor",
        ".venv",
        "venv",
        "target",
        "dist",
        "build",
        ".next",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".sure",
    }
)
IGNORED_FILES = frozenset({".DS_Store", "Thumbs.db", "desktop.ini"})

# Fixed checker program. Its SHA-256 is recorded as ``checker_digest`` on every
# receipt.  The program supports a deterministic project check (``cargo_test``)
# and controlled fault modes used by the tool-error fixture.
FIXED_CHECKER_PROGRAM = r'''
import hashlib
import json
import os
import subprocess
import sys
import time

CHECKER_VERSION = "recheck.software.fixed-checker.v1"

def emit(payload):
    sys.stdout.write(json.dumps(payload, sort_keys=True, separators=(",", ":")))
    sys.stdout.flush()

def main():
    spec_path = sys.argv[1]
    with open(spec_path, "r", encoding="utf-8") as handle:
        spec = json.load(handle)
    fault = spec.get("fault")
    if fault == "exit_5":
        sys.stderr.write("simulated checker tool failure (exit 5)\n")
        sys.stderr.flush()
        os._exit(5)
    if fault == "crash":
        raise RuntimeError("simulated checker crash")
    if fault == "non_json":
        sys.stdout.write("NOT-JSON {{ breaker")
        sys.stdout.flush()
        return
    if fault == "timeout":
        time.sleep(float(spec.get("sleep_seconds", 30.0)))
        emit({"check_id": spec["check_id"], "result": "pass", "details": {"late": True}})
        return
    mode = spec.get("mode", "cargo_test")
    if mode == "always_pass":
        emit({
            "check_id": spec["check_id"],
            "checker_version": CHECKER_VERSION,
            "result": "pass",
            "details": {"mode": "always_pass", "note": spec.get("note", "")},
        })
        return
    if mode == "always_fail":
        emit({
            "check_id": spec["check_id"],
            "checker_version": CHECKER_VERSION,
            "result": "fail",
            "details": {"mode": "always_fail", "note": spec.get("note", "")},
        })
        return
    if mode == "file_contains":
        project_dir = spec["project_dir"]
        rel = spec["file"]
        with open(os.path.join(project_dir, rel), "r", encoding="utf-8") as handle:
            text = handle.read()
        expected = spec["expected_substring"]
        present = expected in text
        emit({
            "check_id": spec["check_id"],
            "checker_version": CHECKER_VERSION,
            "result": "pass" if present else "fail",
            "details": {"mode": "file_contains", "file": rel, "expected_present": present},
        })
        return
    if mode == "cargo_test":
        project_dir = spec["project_dir"]
        test_name = spec["test_name"]
        env = dict(os.environ)
        target_dir = spec.get("target_dir")
        if target_dir:
            env["CARGO_TARGET_DIR"] = target_dir
        env.setdefault("CARGO_NET_OFFLINE", "true")
        env.setdefault("CARGO_TERM_COLOR", "never")
        cargo = spec.get("cargo", "cargo")
        proc = subprocess.run(
            [cargo, "test", "--offline", "--quiet", test_name, "--", "--exact"],
            cwd=project_dir,
            env=env,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=float(spec.get("checker_timeout_seconds", 120.0)),
            check=False,
        )
        combined = proc.stdout + proc.stderr
        passed = proc.returncode == 0 and "1 passed" in combined and "0 failed" in combined
        emit({
            "check_id": spec["check_id"],
            "checker_version": CHECKER_VERSION,
            "result": "pass" if passed else "fail",
            "details": {
                "mode": "cargo_test",
                "test_name": test_name,
                "returncode": proc.returncode,
                "output_excerpt": combined[-4000:],
                "output_sha256": hashlib.sha256(combined.encode("utf-8", "replace")).hexdigest(),
            },
        })
        return
    sys.stderr.write("unknown checker mode: %r\n" % (mode,))
    os._exit(3)

if __name__ == "__main__":
    main()
'''.lstrip("\n")

CHECKER_DIGEST = sha256_prefixed(FIXED_CHECKER_PROGRAM.encode("utf-8"))


def _framed_hash(domain: str, fields: Iterable[bytes]) -> str:
    hasher = hashlib.sha256()
    domain_bytes = domain.encode("utf-8")
    hasher.update(len(domain_bytes).to_bytes(8, "big"))
    hasher.update(domain_bytes)
    for field_bytes in fields:
        hasher.update(len(field_bytes).to_bytes(8, "big"))
        hasher.update(field_bytes)
    return "sha256:" + hasher.hexdigest()


def iter_project_files(project_dir: Path) -> list[str]:
    """Return deterministic relative POSIX paths of project files."""
    root = Path(project_dir)
    if not root.exists():
        return []
    files: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        base = Path(dirpath)
        rel_dir = base.relative_to(root)
        kept_dirs: list[str] = []
        for name in sorted(dirnames):
            full = base / name
            if full.is_symlink():
                continue
            if name in IGNORED_DIRS:
                continue
            kept_dirs.append(name)
        dirnames[:] = kept_dirs
        for name in sorted(filenames):
            if name in IGNORED_FILES:
                continue
            full = base / name
            if full.is_symlink() or not full.is_file():
                continue
            rel = (rel_dir / name).as_posix() if str(rel_dir) != "." else name
            files.append(rel)
    files.sort()
    return files


def compute_project_fingerprint(project_dir: Path | str) -> str:
    """Stable sha256 digest over the project tree (paths + contents)."""
    root = Path(project_dir)
    fields: list[bytes] = []
    for rel in iter_project_files(root):
        data = (root / Path(*rel.split("/"))).read_bytes()
        fields.append(rel.encode("utf-8"))
        fields.append(data)
    return _framed_hash(PROJECT_FINGERPRINT_DOMAIN, fields)


def compute_input_digest(
    project_dir: Path | str,
    input_paths: Iterable[str],
) -> tuple[str, list[str], list[str]]:
    """Compute a check's input digest over declared paths.

    Returns ``(digest, missing_paths, existing_paths)``.  Missing declared
    inputs are recorded explicitly and mark coverage incomplete.
    """
    root = Path(project_dir)
    fields: list[bytes] = []
    missing: list[str] = []
    existing: list[str] = []
    for rel in sorted(set(input_paths)):
        validate_workspace_rel_path(rel)
        full = root / Path(*rel.split("/"))
        fields.append(rel.encode("utf-8"))
        if full.is_file() and not full.is_symlink():
            data = full.read_bytes()
            existing.append(rel)
            fields.append(b"present:")
            fields.append(data)
        else:
            missing.append(rel)
            fields.append(b"missing:")
    return _framed_hash(INPUT_DIGEST_DOMAIN, fields), missing, existing


@dataclass
class ReceiptStore:
    """Write-once, hash-addressed store for immutable check receipts."""

    root: Path

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        (self.root / "receipts").mkdir(parents=True, exist_ok=True)
        (self.root / "artifacts").mkdir(parents=True, exist_ok=True)

    def receipt_path(self, check_id: str, receipt_hash_hex: str) -> Path:
        validate_check_id(check_id)
        if not isinstance(receipt_hash_hex, str) or SHA256_HEX_RE.match(receipt_hash_hex) is None:
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                "Receipt hash filename must be 64 lowercase hex characters",
                details={"receipt_hash_hex": receipt_hash_hex},
            )
        base = self.root / "receipts"
        candidate = base / check_id / f"{receipt_hash_hex}.json"
        return _ensure_strictly_inside(base, candidate, context="receipt")

    def put(self, receipt: Mapping[str, Any]) -> dict[str, Any]:
        data = dict(receipt)
        computed = canonical_hash({k: v for k, v in data.items() if k != "receipt_hash"})
        if "receipt_hash" in data:
            actual_hash = data["receipt_hash"]
            if not isinstance(actual_hash, str) or SHA256_DIGEST_RE.match(actual_hash) is None:
                raise ProtocolError(
                    ProtocolErrorCode.INVALID_VALUE,
                    "Receipt field 'receipt_hash' must be a lowercase sha256:<64-hex> digest",
                    details={"field": "receipt_hash"},
                )
            if actual_hash != computed:
                raise ProtocolError(
                    ProtocolErrorCode.SOFTWARE_CHECK_ERROR,
                    f"Receipt hash mismatch for {data.get('check_id')!r}",
                    details={"expected": computed, "actual": actual_hash},
                )
        validate_receipt(data)
        if "receipt_hash" not in data:
            data["receipt_hash"] = computed
        hex_part = computed.split(":", 1)[1]
        path = self.receipt_path(str(data["check_id"]), hex_part)
        path.parent.mkdir(parents=True, exist_ok=True)
        encoded = (canonical_json_str(data) + "\n").encode("utf-8")
        if path.exists():
            existing = path.read_bytes()
            if existing != encoded:
                raise ProtocolError(
                    ProtocolErrorCode.OBJECT_HASH_MISMATCH,
                    "Refusing to overwrite an immutable receipt with different content",
                    details={"path": str(path)},
                )
            return data
        tmp = path.parent / f".tmp_{secrets.token_hex(8)}"
        tmp.write_bytes(encoded)
        os.replace(tmp, path)
        return data

    def load(self, path: Path) -> dict[str, Any]:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
        validate_receipt(data)
        computed = canonical_hash({k: v for k, v in data.items() if k != "receipt_hash"})
        if data.get("receipt_hash") != computed:
            raise ProtocolError(
                ProtocolErrorCode.OBJECT_HASH_MISMATCH,
                "Stored receipt hash does not match its content",
                details={"path": str(path)},
            )
        hex_part = computed.split(":", 1)[1]
        if path.stem != hex_part:
            raise ProtocolError(
                ProtocolErrorCode.OBJECT_HASH_MISMATCH,
                "Stored receipt filename does not match its hash",
                details={"path": str(path), "expected_stem": hex_part},
            )
        return data

    def load_all(self) -> list[dict[str, Any]]:
        receipts: list[dict[str, Any]] = []
        base = self.root / "receipts"
        if not base.exists():
            return receipts
        for path in sorted(base.glob("*/*.json")):
            receipts.append(self.load(path))
        return receipts

    def for_check(self, check_id: str) -> list[dict[str, Any]]:
        validate_check_id(check_id)
        base = self.root / "receipts" / check_id
        receipts_root = self.root / "receipts"
        _ensure_strictly_inside(receipts_root, base, context="receipt directory")
        if not base.exists():
            return []
        return [self.load(p) for p in sorted(base.glob("*.json"))]

    def write_artifact(self, check_id: str, data: bytes, digest: str) -> str:
        validate_check_id(check_id)
        if not isinstance(digest, str) or SHA256_DIGEST_RE.match(digest) is None:
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                "Artifact digest must be a lowercase sha256:<64-hex> digest",
                details={"digest": digest},
            )
        hex_part = digest.split(":", 1)[1]
        rel = f"artifacts/{check_id}/{hex_part}.bin"
        artifacts_root = self.root / "artifacts"
        path = _ensure_strictly_inside(artifacts_root, artifacts_root / check_id / f"{hex_part}.bin", context="artifact")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            if path.read_bytes() != data:
                raise ProtocolError(
                    ProtocolErrorCode.OBJECT_HASH_MISMATCH,
                    "Artifact path already holds different bytes",
                    details={"path": str(path)},
                )
            return rel
        tmp = path.parent / f".tmp_{secrets.token_hex(8)}"
        tmp.write_bytes(data)
        os.replace(tmp, path)
        return rel


def validate_receipt(receipt: Mapping[str, Any]) -> None:
    required = (
        "schema_version",
        "check_id",
        "checker_digest",
        "input_digest",
        "result",
        "artifact_hash",
        "coverage",
        "project_fingerprint",
    )
    missing = [key for key in required if key not in receipt]
    if missing:
        raise ProtocolError(
            ProtocolErrorCode.MISSING_REQUIRED_FIELD,
            f"Check receipt missing required field(s): {', '.join(missing)}",
            details={"missing_fields": missing},
        )
    if receipt["schema_version"] != RECEIPT_SCHEMA_VERSION:
        raise ProtocolError(
            ProtocolErrorCode.INVALID_VALUE,
            f"Unsupported check receipt schema_version: {receipt['schema_version']!r}",
        )
    if receipt["result"] not in VALID_RESULTS:
        raise ProtocolError(
            ProtocolErrorCode.INVALID_VALUE,
            f"Invalid receipt result: {receipt['result']!r}",
        )
    validate_check_id(receipt["check_id"])
    for key in RECEIPT_DIGEST_FIELDS:
        value = receipt[key]
        if not isinstance(value, str) or SHA256_DIGEST_RE.match(value) is None:
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                f"Receipt field {key!r} must be a lowercase sha256:<64-hex> digest",
                details={"field": key},
            )
    if "receipt_hash" in receipt:
        receipt_hash = receipt["receipt_hash"]
        if not isinstance(receipt_hash, str) or SHA256_DIGEST_RE.match(receipt_hash) is None:
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                "Receipt field 'receipt_hash' must be a lowercase sha256:<64-hex> digest",
                details={"field": "receipt_hash"},
            )
        computed = canonical_hash({k: v for k, v in receipt.items() if k != "receipt_hash"})
        if receipt_hash != computed:
            raise ProtocolError(
                ProtocolErrorCode.OBJECT_HASH_MISMATCH,
                "Receipt hash does not match its content",
                details={"expected": computed, "actual": receipt_hash},
            )
    coverage = receipt["coverage"]
    if not isinstance(coverage, dict) or not isinstance(coverage.get("is_complete"), bool):
        raise ProtocolError(
            ProtocolErrorCode.INVALID_VALUE,
            "Receipt coverage must be an object with boolean is_complete",
        )
    coverage_gaps = coverage.get("coverage_gaps", [])
    if coverage_gaps is None:
        coverage_gaps = []
    if not isinstance(coverage_gaps, list):
        raise ProtocolError(
            ProtocolErrorCode.INVALID_VALUE,
            "Receipt coverage.coverage_gaps must be a list",
            details={"field": "coverage.coverage_gaps"},
        )
    missing_inputs = coverage.get("missing_inputs", [])
    if missing_inputs is None:
        missing_inputs = []
    if not isinstance(missing_inputs, list):
        raise ProtocolError(
            ProtocolErrorCode.INVALID_VALUE,
            "Receipt coverage.missing_inputs must be a list",
            details={"field": "coverage.missing_inputs"},
        )
    scope = coverage.get("scope")
    if scope is not None and not isinstance(scope, dict):
        raise ProtocolError(
            ProtocolErrorCode.INVALID_VALUE,
            "Receipt coverage.scope must be an object",
            details={"field": "coverage.scope"},
        )
    dep_complete = None
    if isinstance(scope, dict) and "dependency_manifest_complete" in scope:
        dep_complete = scope.get("dependency_manifest_complete")
        if not isinstance(dep_complete, bool):
            raise ProtocolError(
                ProtocolErrorCode.INVALID_VALUE,
                "Receipt coverage.scope.dependency_manifest_complete must be boolean",
                details={"field": "coverage.scope.dependency_manifest_complete"},
            )
    if coverage["is_complete"] is True and (coverage_gaps or missing_inputs or dep_complete is False):
        raise ProtocolError(
            ProtocolErrorCode.INVALID_VALUE,
            "Receipt coverage is marked complete but reports coverage gaps, missing inputs "
            "or an incomplete dependency manifest",
            details={
                "coverage_gaps": list(coverage_gaps),
                "missing_inputs": list(missing_inputs),
                "dependency_manifest_complete": dep_complete,
            },
        )


def build_coverage(
    spec: Mapping[str, Any],
    *,
    missing_inputs: list[str],
    existing_inputs: list[str],
    input_paths: list[str],
) -> dict[str, Any]:
    coverage_spec = spec.get("coverage") if isinstance(spec.get("coverage"), dict) else {}
    module_paths = list(coverage_spec.get("module_paths", input_paths))
    declared_complete = bool(coverage_spec.get("is_complete", True))
    dep_manifest_complete = bool(coverage_spec.get("dependency_manifest_complete", True))
    gaps: list[str] = []
    if not dep_manifest_complete:
        gaps.append("missing_reliable_dependency_manifest")
    if missing_inputs:
        gaps.append("missing_declared_input")
    for extra in coverage_spec.get("coverage_gaps", []) or []:
        if isinstance(extra, str) and extra not in gaps:
            gaps.append(extra)
    is_complete = declared_complete and not gaps and not missing_inputs
    return {
        "scope": {
            "domain": "software",
            "module_paths": module_paths,
            "is_complete": declared_complete,
            "dependency_manifest_complete": dep_manifest_complete,
        },
        "is_complete": is_complete,
        "coverage_gaps": gaps,
        "files_checked": existing_inputs,
        "missing_inputs": missing_inputs,
    }


@dataclass
class FixedCheckRunner:
    """Run fixed checker programs and store immutable receipts."""

    project_dir: Path
    store: ReceiptStore
    python_executable: str | None = None
    timeout_seconds: float = 120.0
    anomaly_queue: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.project_dir = Path(self.project_dir).resolve()
        self.python_executable = self.python_executable or sys.executable

    def _spec_digest(self, spec: Mapping[str, Any]) -> str:
        sanitized = {k: v for k, v in spec.items() if k not in ("target_dir",)}
        return canonical_hash(sanitized)

    def run(
        self,
        spec: Mapping[str, Any],
        *,
        project_fingerprint: str | None = None,
        input_digest: str | None = None,
        input_paths: list[str] | None = None,
        coverage_override: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        check_id = validate_check_id(spec.get("check_id"))
        declared_inputs = list(spec.get("input_paths", []) or [])
        resolved_input_paths = list(input_paths) if input_paths is not None else declared_inputs
        computed_input_digest, missing_inputs, existing_inputs = compute_input_digest(
            self.project_dir, resolved_input_paths
        )
        resolved_input_digest = input_digest if input_digest is not None else computed_input_digest
        coverage = (
            dict(coverage_override)
            if coverage_override is not None
            else build_coverage(
                spec,
                missing_inputs=missing_inputs,
                existing_inputs=existing_inputs,
                input_paths=resolved_input_paths,
            )
        )
        fingerprint = (
            project_fingerprint
            if project_fingerprint is not None
            else compute_project_fingerprint(self.project_dir)
        )

        skip_reason = spec.get("skip")
        if skip_reason is not None:
            artifact_bytes = canonical_json_str(
                {"check_id": check_id, "result": "not_run", "reason": str(skip_reason)}
            ).encode("utf-8")
            artifact_hash = sha256_prefixed(artifact_bytes)
            artifact_ref = self.store.write_artifact(check_id, artifact_bytes, artifact_hash)
            receipt = self._assemble_receipt(
                spec,
                check_id=check_id,
                project_fingerprint=fingerprint,
                input_digest=resolved_input_digest,
                input_paths=resolved_input_paths,
                result="not_run",
                artifact_hash=artifact_hash,
                artifact_ref=artifact_ref,
                coverage=coverage,
                anomaly=None,
                reason=str(skip_reason),
            )
            return self.store.put(receipt)

        tmp_dir = Path(tempfile.mkdtemp(prefix="recheck_checker_", dir=str(self.store.root)))
        spec_path = tmp_dir / "spec.json"
        run_spec = dict(spec)
        run_spec["project_dir"] = str(self.project_dir)
        shared_target = self.store.root / "cargo_target"
        shared_target.mkdir(parents=True, exist_ok=True)
        run_spec["target_dir"] = str(shared_target)
        spec_path.write_text(json.dumps(run_spec, sort_keys=True), encoding="utf-8")

        timeout = float(spec.get("timeout_seconds", self.timeout_seconds))
        env_keys = (
            "PATH",
            "HOME",
            "USER",
            "LANG",
            "LC_ALL",
            "TMPDIR",
            "CARGO_HOME",
            "RUSTUP_HOME",
            "UV_CACHE_DIR",
        )
        env = {key: os.environ[key] for key in env_keys if key in os.environ}
        env["CARGO_NET_OFFLINE"] = "true"
        env["CARGO_TERM_COLOR"] = "never"
        env["PYTHONHASHSEED"] = "0"

        timed_out = False
        exit_code: int | None = None
        stdout = ""
        stderr = ""
        try:
            proc = subprocess.run(
                [self.python_executable, "-I", "-c", FIXED_CHECKER_PROGRAM, str(spec_path)],
                cwd=str(tmp_dir),
                env=env,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout,
                check=False,
            )
            exit_code = proc.returncode
            stdout = proc.stdout
            stderr = proc.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            stdout = exc.stdout if isinstance(exc.stdout, str) else ""
            stderr = exc.stderr if isinstance(exc.stderr, str) else ""
        except OSError as exc:
            stderr = str(exc)

        result = "error"
        anomaly: dict[str, Any] | None = None
        artifact_bytes: bytes
        reason = ""
        parsed_output: dict[str, Any] | None = None

        if timed_out:
            anomaly = {
                "kind": "timeout",
                "check_id": check_id,
                "queue": "checker_anomalies",
                "timeout_seconds": timeout,
            }
            reason = "checker timed out"
        elif exit_code != 0:
            kind = "exit_5" if exit_code == 5 else f"crash_exit_{exit_code}"
            anomaly = {
                "kind": kind,
                "check_id": check_id,
                "exit_code": exit_code,
                "queue": "checker_anomalies",
                "stderr_excerpt": stderr[-1000:],
            }
            reason = f"checker process failed ({kind})"
        else:
            try:
                candidate = json.loads(stdout.strip()) if stdout.strip() else None
            except json.JSONDecodeError as exc:
                candidate = None
                anomaly = {
                    "kind": "non_json",
                    "check_id": check_id,
                    "queue": "checker_anomalies",
                    "detail": exc.msg,
                    "stdout_excerpt": stdout[:500],
                }
                reason = "checker produced non-JSON output"
            if anomaly is None:
                if not isinstance(candidate, dict):
                    anomaly = {
                        "kind": "non_json",
                        "check_id": check_id,
                        "queue": "checker_anomalies",
                        "detail": "JSON output is not an object",
                    }
                    reason = "checker produced non-object JSON output"
                elif candidate.get("check_id") != check_id or candidate.get("result") not in VALID_RESULTS:
                    anomaly = {
                        "kind": "malformed_result",
                        "check_id": check_id,
                        "queue": "checker_anomalies",
                    }
                    reason = "checker result payload violates the fixed contract"
                else:
                    parsed_output = candidate
                    result = str(candidate["result"])
                    reason = "checker returned structured result"

        if parsed_output is not None:
            artifact_bytes = (json.dumps(parsed_output, sort_keys=True, separators=(",", ":")) + "\n").encode(
                "utf-8"
            )
        else:
            artifact_bytes = (
                f"exit_code={exit_code}\ntimed_out={timed_out}\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}\n"
            ).encode("utf-8")
        if anomaly is not None:
            self.anomaly_queue.append(dict(anomaly))
        artifact_hash = sha256_prefixed(artifact_bytes)
        artifact_ref = self.store.write_artifact(check_id, artifact_bytes, artifact_hash)
        receipt = self._assemble_receipt(
            spec,
            check_id=check_id,
            project_fingerprint=fingerprint,
            input_digest=resolved_input_digest,
            input_paths=resolved_input_paths,
            result=result,
            artifact_hash=artifact_hash,
            artifact_ref=artifact_ref,
            coverage=coverage,
            anomaly=anomaly,
            reason=reason,
            extra_details={
                "exit_code": exit_code,
                "timed_out": timed_out,
                "spec_digest": self._spec_digest(spec),
            },
        )
        return self.store.put(receipt)

    def _assemble_receipt(
        self,
        spec: Mapping[str, Any],
        *,
        check_id: str,
        project_fingerprint: str,
        input_digest: str,
        input_paths: list[str],
        result: str,
        artifact_hash: str,
        artifact_ref: str,
        coverage: dict[str, Any],
        anomaly: dict[str, Any] | None,
        reason: str,
        extra_details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        receipt: dict[str, Any] = {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "check_id": check_id,
            "description": str(spec.get("description", "")),
            "checker_version": CHECKER_VERSION,
            "checker_digest": CHECKER_DIGEST,
            "input_digest": input_digest,
            "input_paths": list(input_paths),
            "result": result,
            "reason": reason,
            "artifact_hash": artifact_hash,
            "artifact_ref": artifact_ref,
            "coverage": coverage,
            "project_fingerprint": project_fingerprint,
            "anomaly": anomaly,
        }
        if extra_details:
            receipt["details"] = extra_details
        return receipt
