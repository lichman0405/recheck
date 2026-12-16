# Recheck

Recheck is a reproducible, evidence-revision agent benchmark and training environment.

## Requirements

- Python 3.12
- `uv`

## Reproducible Setup (Offline-Capable)

```bash
uv sync --frozen --offline
uv run recheck doctor
uv run recheck doctor --json
uv run pytest
```

If setting up on a fresh machine without a populated `uv` cache:

```bash
uv sync --frozen
uv run recheck doctor
uv run pytest
```

## Pinned Upstream Baselines

`recheck doctor` checks the following optional sibling repositories (if present) against their pinned `main` commits without making any network or cloud calls:

- `verifiers`: `38dedcf463855636bc79bbcc25d0101cf45a6b84`
- `SURE`: `5e43d1e0e0ed9234debe7a4d35ff8f0c9338f3e7`
- `dagmem`: `a2cf0aa5f1e177bf14074e2d7c5a74477ec915a4`
