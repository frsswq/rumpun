# Agent Instructions

## Current state

- Active deliverables: [docs/problem-statement.md](docs/problem-statement.md), [docs/data-sources.md](docs/data-sources.md), and [docs/architecture.md](docs/architecture.md).
- Package scaffold: `src/rumpun/` with `uv` (`pyproject.toml`).
- Data workspace: [data/README.md](data/README.md) (all raw downloads stay in git-ignored `data/raw/`).
- Active step: Milestone 1 ingestion of O*NET, ESCO, the official ESCO-O*NET crosswalk, and `SkillSpan-ESCO`, followed by DuckDB normalization, diagnostic audits, and leakage-free group splits.

## Where to look

| Question | File |
| --- | --- |
| What is the repository overview and setup? | [README.md](README.md) |
| What problem, baselines, outside judges, and stop criteria apply? | [docs/problem-statement.md](docs/problem-statement.md) |
| Which public datasets and crosswalks are approved and how are they filtered? | [docs/data-sources.md](docs/data-sources.md) |
| What is the planned code layout and milestone order? | [docs/architecture.md](docs/architecture.md) |
| Where do downloaded datasets and manifests live? | [data/README.md](data/README.md) |

## Repository rules

- Keep this repository 100% public-data only.
  Never add private, employer, or client job descriptions, competency dictionaries, or evaluation notes.
- Use `uv`, Polars, DuckDB, Ruff, and `ty` for Python work.
- Run all heavy ingestion, training, and evaluation within the shared-machine cap (`<= 3` CPU cores, `<= 4 GiB` RAM, no GPU required).
- Record dataset source URLs, retrieval dates, licenses, and SHA-256 checksums in `data/manifests/` before training any model.
- Write documentation in plain English with one sentence per line and hyphens instead of em dashes.
- Keep `README.md` and `data/README.md` short routers under 100 lines and place detailed notes in `docs/`.
