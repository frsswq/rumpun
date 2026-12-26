# Problem Statement

## 1. Problem

Organizations repeatedly solve three linked HR modeling tasks by hand or with brittle rules:

1. **Competency retrieval:** given a job title and job description, rank the relevant competencies from a structured dictionary.
2. **Proficiency estimation:** given a matched job-competency pair, predict its required proficiency level or essential-versus-optional status.
3. **Job-family similarity (Degree of Similarity):** given two positions, estimate how closely their work and required competencies overlap to group roles into job families.

Manual mapping is slow and inconsistent across analysts.
Rule-based lexical matching misses paraphrases, Indonesian-English bilingual phrasing, and domain synonyms.
Calling frontier LLMs on every job-competency pair is expensive, slow to reproduce, and poorly calibrated for numerical rankings and similarity scores.

## 2. Primary Question and Hypothesis

Can small, CPU-runnable machine learning models trained on public occupation-competency standards beat lexical baselines and match or approach LLM accuracy at a fraction of the latency and cost?

Specifically, we test three measurable hypotheses:

- **H1 (Retrieval):** a multilingual bi-encoder plus lightweight reranker improves Recall@10 and nDCG@10 over BM25/TF-IDF on unseen job families.
- **H2 (Proficiency):** combining text embeddings with structured occupation features (such as job-family hierarchy and task count) improves MAE and Spearman correlation for O*NET proficiency levels over linear text baselines.
- **H3 (Similarity):** learned job embeddings trained with contrastive or metric-learning objectives align better with ground-truth competency-overlap Degree of Similarity than raw cosine similarity of off-the-shelf embeddings.

A negative result on any hypothesis is a valid outcome if the evaluation is clean and reproducible.

## 3. Scope and Non-Goals

In scope:

- 100% public web datasets from authoritative national and international standards ([data-sources.md](data-sources.md)).
- End-to-end reproducible Python pipelines using `uv`, Polars, DuckDB, scikit-learn, and CPU-compatible neural/ONNX inference.
- Leakage-free splits, matched baselines, calibrated probability outputs, and error analysis.

Out of scope:

- Any private, employer, or client job descriptions, competency dictionaries, or org charts.
- Multi-GPU pretraining from scratch.
- Web application UI or SaaS deployment in v1.

## 4. Data Quality and Anti-Leakage Rules

All evaluations must obey four strict rules:

1. **Group-level splits:** split by occupation family (ISCO-08 minor group for ESCO, O*NET-SOC broad group for O*NET, and SKKNI sector/sub-sector for SKKNI) so near-duplicate job titles never appear in both train and test sets.
2. **Global deduplication:** normalize and deduplicate job descriptions and competency texts before splitting.
3. **Frozen test split:** use validation splits for feature engineering, threshold tuning, and model selection; read the test split only for locked milestone evaluations.
4. **Provenance:** every experiment logs dataset manifest hash, split hash, random seed, wall-clock runtime, peak RAM, and inference latency per 1,000 queries.

## 5. Baseline Ladder

Every complex model must justify itself against simpler baselines on the exact same split:

1. **Lexical baseline:** TF-IDF + cosine similarity and BM25.
2. **Tabular / linear baseline:** frozen pretrained multilingual sentence embeddings + regularized logistic regression / ridge / LightGBM.
3. **Fine-tuned small model:** CPU-distilled or LoRA/SetFit/contrastive bi-encoder + lightweight cross-encoder or GBDT reranker exported to ONNX.
4. **Optional reference ceiling:** zero-shot LLM baseline on a fixed cost-capped validation sample to quantify the accuracy-versus-cost Pareto frontier.

## 6. Metrics

Report mean and 95% bootstrap confidence intervals across seeds or occupation groups:

- **Competency retrieval:** Recall@5, Recall@10, MRR@10, nDCG@10.
- **Essential vs. optional classification (ESCO):** Macro-F1, PR-AUC, Expected Calibration Error (ECE).
- **Proficiency level prediction (O*NET):** MAE, RMSE, Spearman rank correlation.
- **Job-family similarity:** Spearman correlation with true competency-overlap DOS and Adjusted Rand Index (ARI) for recovered job families.
- **Efficiency:** training wall-clock time on CPU, peak memory (GiB), and median inference latency per job (ms).

## 7. Hardware Budget

Target workstation: 6 logical CPU cores, 7.8 GiB available WSL RAM, no NVIDIA GPU.
All v1 ingestion, feature generation, baseline training, and ONNX inference must run comfortably within this budget without swap thrashing.

## 8. V1 Acceptance Criteria

Milestone v1 is complete when:

1. Public data ingestion produces checksummed Parquet and DuckDB tables with documented row counts and drop reasons.
2. Group-level train/val/test splits pass automated zero-leakage tests.
3. Lexical and embedding+linear baselines run end-to-end with one command and write a reproducible benchmark report.
4. At least one learned model beats the lexical baseline with a 95% bootstrap interval above zero on validation nDCG@10 and passes error analysis on hard failure cases.
