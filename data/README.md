# Data Policy

Keep competition-provided files in `data/raw/` unchanged.

Use:

- `data/external/` for public, self-collected, or synthetic data.
- `data/validation/` for internal validation samples.
- `data/processed/` for generated JSONL/CSV artifacts.

For every external dataset, record source URL, license, collection date, and
allowed usage in a companion note under `reports/data_sources/`.

