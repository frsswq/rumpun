"""Command-line entry point for Rumpun pipelines."""

from __future__ import annotations

import argparse
from pathlib import Path

from rumpun.ingest.build_graph import build_milestone1
from rumpun.ingest.download import download_milestone1


def main(argv: list[str] | None = None) -> int:
    """Run Milestone 1 ingestion, normalization, and split pipelines."""
    parser = argparse.ArgumentParser(prog="rumpun", description="Rumpun ML data and benchmark CLI")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        help="Repository root containing data/ directory.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    dl_parser = sub.add_parser("download", help="Download and checksum Milestone 1 datasets")
    dl_parser.add_argument("--force", action="store_true", help="Re-download existing files")

    build_parser = sub.add_parser("build", help="Build DuckDB graph, splits, and diagnostics")
    build_parser.add_argument("--seed", type=int, default=42, help="Deterministic split seed")

    all_parser = sub.add_parser("all", help="Run download followed by build")
    all_parser.add_argument("--force", action="store_true", help="Re-download existing files")
    all_parser.add_argument("--seed", type=int, default=42, help="Deterministic split seed")

    args = parser.parse_args(argv)

    if args.command in ("download", "all"):
        records, json_path, md_path = download_milestone1(args.repo_root, force=args.force)
        print(f"Verified {len(records)} files -> {json_path} and {md_path}")

    if args.command in ("build", "all"):
        diagnostics = build_milestone1(args.repo_root, seed=args.seed)
        print(
            "Built DuckDB graph and splits -> "
            f"{diagnostics['duckdb_path']} "
            f"(ESCO occ={diagnostics['esco']['occupations_clean']}, "
            f"O*NET occ={diagnostics['onet']['occupations_clean']}, "
            f"crosswalk={diagnostics['crosswalk']['rows_matched_both']})"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
