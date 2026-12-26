"""Command-line entry point for Rumpun pipelines."""

from __future__ import annotations

import argparse
from pathlib import Path

from rumpun.eval.benchmark_m2 import run_milestone2_benchmark
from rumpun.eval.benchmark_m3 import run_milestone3_benchmark
from rumpun.ingest.build_graph import build_milestone1
from rumpun.ingest.download import download_milestone1
from rumpun.ingest.indonesian import build_milestone3, download_milestone3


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

    m2_parser = sub.add_parser(
        "benchmark-m2",
        help="Run Milestone 2 baseline ladder (lexical, ONNX E5, JobBERT-v2/v3, tabular)",
    )
    m2_parser.add_argument("--seed", type=int, default=42, help="Deterministic seed")
    m2_parser.add_argument("--max-threads", type=int, default=3, help="CPU thread cap (<=3)")
    m2_parser.add_argument(
        "--skip-jobbert-v3",
        action="store_true",
        help="Skip JobBERT-v3 for faster iteration",
    )

    m3_ing = sub.add_parser("ingest-m3", help="Download and build Indonesian KBJI/SKKNI/KKNI")
    m3_ing.add_argument("--force", action="store_true", help="Re-download existing files")
    m3_ing.add_argument("--seed", type=int, default=42, help="Deterministic split seed")

    m3_bm = sub.add_parser("benchmark-m3", help="Run Milestone 3 Indonesian transfer benchmark")
    m3_bm.add_argument("--seed", type=int, default=42, help="Deterministic seed")
    m3_bm.add_argument("--max-threads", type=int, default=3, help="CPU thread cap (<=3)")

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

    if args.command == "benchmark-m2":
        report = run_milestone2_benchmark(
            repo_root=args.repo_root,
            max_threads=args.max_threads,
            seed=args.seed,
            include_jobbert_v3=not args.skip_jobbert_v3,
        )
        print(
            "Completed Milestone 2 baseline benchmark -> data/manifests/milestone2_baselines.md "
            f"(wall={report['wall_clock_seconds']}s, peak_rss={report['peak_rss_gib_overall']} GiB)"
        )

    if args.command == "ingest-m3":
        records, manifest_path = download_milestone3(args.repo_root, force=args.force)
        diag = build_milestone3(args.repo_root, seed=args.seed)
        print(
            f"Verified {len(records)} Indonesian files -> {manifest_path}; "
            f"KBJI={diag['kbji']['rows_clean']}, "
            f"SKKNI units={diag['skkni_kkni']['skkni_units_unique']}, "
            f"KKNI quals={diag['skkni_kkni']['kkni_qualifications_clean']}"
        )

    if args.command == "benchmark-m3":
        report = run_milestone3_benchmark(
            repo_root=args.repo_root,
            max_threads=args.max_threads,
            seed=args.seed,
        )
        print(
            "Completed Milestone 3 Indonesian benchmark -> data/manifests/milestone3_indonesian.md "
            f"(wall={report['wall_clock_seconds']}s, peak_rss={report['peak_rss_gib']} GiB)"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
