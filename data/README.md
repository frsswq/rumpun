# Data Workspace

This folder holds local web downloads, cleaned tables, and checksum manifests.
Git ignores raw downloads and large processed files so the repository stays small and reproducible.

## Current state

- Active layout: `raw/` (unmodified downloads), `processed/` (cleaned Parquet and DuckDB tables), and `manifests/` (tracked provenance metadata).
- Current status: empty until Milestone 1 ingestion scripts run.
- Source catalog and quality filters live in [../docs/data-sources.md](../docs/data-sources.md).

## Directory layout

| Folder | Tracked in Git | Contents |
| --- | --- | --- |
| `data/raw/` | No | Unmodified downloads from SKKNI, ESCO, and O*NET. |
| `data/processed/` | No | Normalized Parquet files, DuckDB databases, and frozen train/val/test splits. |
| `data/manifests/` | Yes (JSON/MD only) | Source URLs, retrieval dates, licenses, row counts, and SHA-256 hashes. |

## Rules

- Never edit files inside `data/raw/`.
- Never place private or client HR files anywhere in `data/`.
- Every processed dataset build must record its input hashes in `data/manifests/`.
