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
- `recheck.delivery.viz` (`python -m recheck.delivery.viz`, `recheck viz --out <path>`):
  generates one self-contained offline interactive narrative HTML report for
  external technical readers: two concrete tasks (interactive materials number
  line and software dependency graph with measured four-arm cards),
  cross-harness handoff swimlane with live lease/budget/stale-write state, the
  `Qwen/Qwen2.5-7B-Instruct` 48-task × 4-arm controlled ablation (paired
  bootstrap forest plot, per-task selector) plus the `deepseek-flash`
  supplementary comparison, single-step RL pipeline diagnostic, and a collapsed
  technical appendix with an ARIA tablist covering the 192-trajectory ablation
  table, 12 × 5 heatmap / 180-trajectory drill-down, 60-scenario memory
  ablation and 350-episode RL explorer with proof table. Flags: `--out`
  (required), `--evidence-dir` (auto-discovers `P7.1/02`, `P5.2/02`, `P4.1/02`,
  `P6.2/01` and `ablation_qwen7b_4arm`), `--demo-json` (runs the offline demo if
  absent), `--p41-dir`, `--p52-dir`, `--p62-dir`, `--ablation-dir` (explicit
  `summary.json` + `episodes.jsonl` directory), `--lang {en,zh}`, `--title`.
  Datasets without data render honest empty-state notes with the exact CLI
  command. The RL diagnostic always recomputes true `strict_pass_rate` from
  `outcome.perfect` via `_recompute_p62_episode_pass_stats` (`0/350 -> 0/350`),
  never the historical aliased field.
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
- `viz` uses the same pure standard-library + core-`recheck` import set. The
  generated HTML is fully self-contained offline: zero external `http://` or
  `https://` script/link/font URLs, inline CSS and inline SVG, live `EN / 中文`
  switcher, `Auto / Light / Dark` theme toggle (`color-scheme` with
  `prefers-color-scheme` fallback), accessible keyboard tabs
  (`hidden="until-found"` + `beforematch`), responsive tables with
  `role="region"` wrappers and sticky headers, and zero-XSS DOM construction
  (`createElement`/`textContent` only, no `innerHTML`).
- `viz` sanitizes the entire embedded JSON payload with `sanitize_obj` and
  escapes it for `<script type="application/json">` embedding (`</`, `<`,
  `U+2028`, `U+2029`). It runs `run_leak_scan` on the generated HTML and fails
  closed if `leak_count != 0`; identical inputs produce byte-identical output.
  stdout prints a compact sanitized JSON summary (`ok`, `views_available`,
  `sha256`, `size_bytes`, `leak_count`, `default_lang`), never the raw path.
- Outputs are sanitized: `[HOME]`, `[USER]`, `[TMP]`, `[REDACTED]`,
  `work-server`, `gpu-baremetal-8x3090`. No secrets, credentials, raw paths,
  usernames, hostnames or IPv4 literals are emitted.
- `leak_scan.json` records scanned files, rules and zero hit records (hit
  records never embed matched secrets).
- Release/publish actions are never performed by tooling; the decision belongs
  to the user.
