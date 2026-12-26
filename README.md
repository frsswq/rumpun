# Rumpun

Rumpun is an open-source, CPU-friendly machine learning project for matching job descriptions to competencies, predicting proficiency levels, and measuring job-family similarity.
All datasets come from verified public standards and open research benchmarks (O*NET, ESCO + crosswalk, SkillSpan-ESCO, KBJI, and SKKNI/PON) with zero private or client data.

## Current state

- Stage: upgraded linked-graph specification complete; Milestone 1 ingestion is starting.
- Active specifications: [docs/problem-statement.md](docs/problem-statement.md) and [docs/data-sources.md](docs/data-sources.md).
- Code status: `src/rumpun/` scaffolded; Milestone 1 ingestion, diagnostics, and zero-leakage splits are next.
- External judges: `SkillSpan-ESCO` (`TECH`, `HOUSE`, `TECHWOLF`) and CPU-benchmarked `TechWolf/JobBERT-v2`/`v3` (no paid LLM tests in v1).

## Where to look

| Question | File |
| --- | --- |
| How should an agent orient in this repo? | [AGENTS.md](AGENTS.md) |
| What is the problem, hypotheses, outside judges, and acceptance gates? | [docs/problem-statement.md](docs/problem-statement.md) |
| Which public datasets and crosswalks are used and under what licenses? | [docs/data-sources.md](docs/data-sources.md) |
| What is the planned module layout and milestone order? | [docs/architecture.md](docs/architecture.md) |
| How is the local `data/` directory organized? | [data/README.md](data/README.md) |

## Setup

Install [uv](https://docs.astral.sh/uv/) and Python 3.12 or later:

```sh
uv sync --all-groups
uv run ruff check src
```
