# Agent Instructions

## Current state

- Active deliverables: [docs/problem-statement.md](docs/problem-statement.md) and [docs/data-sources.md](docs/data-sources.md).
- Package scaffold: `src/rumpun/` with `uv` (`pyproject.toml`), no datasets ingested or models trained yet.
- Data workspace: [data/README.md](data/README.md) (all raw downloads stay in git-ignored `data/raw/`).
- Open next step: ingest and checksum public O*NET, ESCO, and SKKNI samples, then build the leakage-free split and lexical baseline.

## Where to look

| Question | File |
| --- | --- |
| What is the repository overview and setup? | [README.md](README.md) |
| What problem, baselines, metrics, and stop criteria apply? | [docs/problem-statement.md](docs/problem-statement.md) |
| Which public web datasets are approved and how are they filtered? | [docs/data-sources.md](docs/data-sources.md) |
| What is the planned code layout and milestone order? | [docs/architecture.md](docs/architecture.md) |
| Where do downloaded datasets and manifests live? | [data/README.md](data/README.md) |

## Repository rules

- Keep this repository 100% public-data only.
  Never add private, employer, or client job descriptions, competency dictionaries, or evaluation notes.
- Use `uv`, Polars, DuckDB, Ruff, and `ty` for Python work.
- Run all training and evaluation within local CPU limits (6 cores, 8 GiB RAM, no GPU required).
- Record dataset source URLs, retrieval dates, licenses, and SHA-256 checksums in `data/manifests/` before training any model.
- Write documentation in plain English with one sentence per line and hyphens instead of em dashes.
- Keep `README.md` and `data/README.md` short routers under 100 lines and place detailed notes in `docs/`.
