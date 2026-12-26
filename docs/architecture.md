# Architecture and Roadmap

## Planned Module Layout

Keep modules small, deterministic, and testable on synthetic fixtures:

```text
src/rumpun/
  ingest/       # Download helpers, schema validators, and manifest writers (onet, esco, skkni)
  splits/       # Leakage-free group splitters and split verification checks
  features/     # Polars/DuckDB feature builders and cached text embeddings
  models/       # Lexical baselines, linear/GBDT models, and fine-tuned ONNX matchers
  eval/         # Retrieval, calibration, proficiency, and DOS metrics with bootstrap CIs
  cli.py        # Single entry point for ingest, split, train, evaluate, and report
tests/
  test_splits.py
  test_metrics.py
  test_ingest.py
```

## Milestones

### Milestone 1: Verified Data and Splits
- Download and checksum O*NET and ESCO CSV/TSV releases into `data/raw/`.
- Build normalized DuckDB and Parquet tables in `data/processed/` with automated data-quality assertions.
- Generate frozen group-level train/val/test splits and assert zero occupation-family overlap.

### Milestone 2: Baselines and Benchmark Harness
- Implement BM25 / TF-IDF lexical retrieval baseline.
- Implement frozen multilingual embedding + ridge/logistic/LightGBM baselines for retrieval, essential/optional classification, and O*NET proficiency regression.
- Emit a single Markdown and JSON benchmark report with 95% bootstrap confidence intervals, latency, and peak RAM.

### Milestone 3: Indonesian SKKNI Corpus and Bilingual Generalization
- Ingest and validate a clean multi-sector SKKNI dataset from `skkni.kemnaker.go.id`.
- Evaluate cross-lingual transfer (trained on ESCO/O*NET, tested on Indonesian SKKNI) versus in-domain Indonesian training.

### Milestone 4: Fine-Tuned Matcher, Calibration, and Error Analysis
- Train a lightweight contrastive or reranking model exportable to ONNX for fast CPU inference.
- Calibrate output probabilities and publish a concrete failure-mode analysis (worst-performing job families and hard negative pairs).
