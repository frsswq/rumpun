# Architecture and Roadmap

## Planned Module Layout

Keep modules small, deterministic, and testable on synthetic fixtures:

```text
src/rumpun/
  ingest/       # Download helpers, schema validators, crosswalk loaders, and SHA-256 manifest writers
  splits/       # Group-level and crosswalk-aligned splitters with automated zero-leakage assertions
  features/     # Polars/DuckDB graph features, lexical-overlap diagnostics, and cached ONNX embeddings
  models/       # BM25/TF-IDF, per-skill mean, JobBERT CPU runner, projection heads, and LightGBM rerankers
  eval/         # Retrieval (MRR, RP@K, nDCG@K), calibration (ECE), O*NET SE-floor, DOS, and bootstrap CIs
  cli.py        # Reproducible pipeline entry point for ingest, split, benchmark, and report
tests/
  test_ingest.py
  test_splits.py
  test_metrics.py
```

## Milestones

### Milestone 1: Verified Linked Graph, Diagnostics, and Splits
- Download and checksum O*NET, ESCO, the official ESCO-O*NET crosswalk, and `SkillSpan-ESCO` (`TECH`, `HOUSE`, `TECHWOLF`) into `data/raw/` with SHA-256 manifests in `data/manifests/`.
- Build normalized DuckDB and Parquet tables in `data/processed/` with automated referential-integrity assertions.
- Run Milestone 1 diagnostic audits: exact O*NET `standard_error` human-noise floor, crosswalk join coverage, `SkillSpan-ESCO` URI match rate, and occupation-to-skill lexical overlap.
- Generate frozen group-level and crosswalk-aligned train/val/test splits and assert zero occupation-family leakage.

### Milestone 2: Full Baseline Ladder and External Outside-Judge Harness
- Implement trivial and structural floors: BM25/TF-IDF retrieval, per-skill global mean for O*NET proficiency, and Task-1 competency-overlap DOS.
- Implement generic frozen multilingual ONNX embeddings + regularized linear/LightGBM baselines.
- Benchmark `TechWolf/JobBERT-v2` and `TechWolf/JobBERT-v3` directly on CPU (under the 3-core / 4 GiB cap) across internal splits and untouched `SkillSpan-ESCO` (`TECH`, `HOUSE`, `TECHWOLF`).
- Emit a reproducible Markdown and JSON benchmark report with 95% bootstrap CIs, peak RSS, and p50/p95 query latency.

### Milestone 3: Indonesian KBJI, SKKNI, and Peta Okupasi Transfer
- Ingest Indonesian `KBJI` (ISCO-08 aligned) and run zero-shot English-to-Indonesian retrieval checks against ESCO skills.
- Ingest and validate ratified `SKKNI` units plus official sectoral `Peta Okupasi Nasional (PON)` occupation-to-unit mappings.
- Measure cross-lingual transfer versus in-domain Indonesian training across unseen sectors.

### Milestone 4: CPU-Native Learned Models, Calibration, and Error Analysis
- Train hard-negative lightweight projection/bilinear heads over frozen ONNX embeddings and a LightGBM LambdaRank/binary reranker using taxonomy and co-occurrence features.
- Train residual proficiency models targeting O*NET within-skill ranking and evaluate exact `MAE / mean(standard_error)`.
- Calibrate output probabilities (`ECE <= 0.05`) and publish concrete failure-mode analysis (worst job families, sibling-skill confusions, and high-SE versus low-SE O*NET cases).

### Deferred to V2 (Post-Benchmark)
- Offline human-in-the-loop triage CLI (`rumpun map`) with selective prediction bands (`auto-accept`, `analyst-review`, `auto-reject`), evidence snippets, and coverage-versus-precision reporting.
