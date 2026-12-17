# Recheck Delivery Package · P7.1 (v1)

This document describes the release-candidate delivery tooling in
`recheck.delivery`:

- `recheck.delivery.repro_demo` (`python -m recheck.delivery.repro_demo`,
  `recheck demo --out-dir <dir>`): runs four deterministic, core-only offline
  flows (materials A/B/C two-stage revision with independent oracle; SQLite WAL
  event replay and view-rebuild digest parity; dependency graph revision with
  historical cursor replay and archived visibility orthogonality; simulated
  Claude Code → Codex → Pi control-plane handoff with epoch fencing, preserved
  budget, zero stale writes and a sanitized portable handoff bundle). Writes
  deterministic `sanitized_example.json` and `repro_summary.json`.
- `recheck.delivery.package` (`python -m recheck.delivery.package package ...`
  and `leak-scan ...`): builds `run_manifest.json`, `results_table.json`,
  `results_table.csv`, `results_table.md`, `limitations_and_known_issues.md` and
  `leak_scan.json`
  from the accepted P0.1–P6.2 evidence artifacts. Every results-table row
  records its exact source file and JSON key. The manifest cross-checks the
  candidate HEAD SHA, pinned upstream commits, Rust binary digests, Verifiers
  wheel digest, `uv.lock`, `pyproject.toml` and frozen training config digest
  against accepted evidence, and verifies each attempt's `SHA256SUMS`.

## Guarantees

- `repro_demo` imports only the Python standard library and core `recheck`
  modules; it never imports `verifiers`, `dagmem`, `SURE`, `torch` or
  `transformers`, and performs no network calls.
- Outputs are sanitized: `[HOME]`, `[USER]`, `[TMP]`, `[REDACTED]`,
  `work-server`, `gpu-baremetal-8x3090`. No secrets, credentials, raw paths,
  usernames, hostnames or IPv4 literals are emitted.
- `leak_scan.json` records scanned files, rules and zero hit records (hit
  records never embed matched secrets).
- Release/publish actions are never performed by tooling; the decision belongs
  to the user.
