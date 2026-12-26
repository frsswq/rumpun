# Rumpun

Rumpun is an open-source, CPU-friendly machine learning project for matching job descriptions to competencies, predicting proficiency levels, and measuring job-family similarity.
All datasets come from verified public web standards (SKKNI, ESCO, and O*NET) with zero private or client data.

## Current state

- Stage: problem definition and repository scaffold complete.
- Active specifications: [docs/problem-statement.md](docs/problem-statement.md) and [docs/data-sources.md](docs/data-sources.md).
- Code status: `src/rumpun/` initialized; data ingestion, baselines, and training pipelines are next.
- Open decision: confirm whether to start ingestion with O*NET + ESCO first or scrape a clean SKKNI sector slice in parallel.

## Where to look

| Question | File |
| --- | --- |
| How should an agent orient in this repo? | [AGENTS.md](AGENTS.md) |
| What is the problem, hypothesis, and evaluation protocol? | [docs/problem-statement.md](docs/problem-statement.md) |
| Which public web datasets are used and under what licenses? | [docs/data-sources.md](docs/data-sources.md) |
| What is the planned module layout and roadmap? | [docs/architecture.md](docs/architecture.md) |
| How is the local `data/` directory organized? | [data/README.md](data/README.md) |

## Setup

Install [uv](https://docs.astral.sh/uv/) and Python 3.12 or later:

```sh
uv sync --all-groups
uv run ruff check src
```
