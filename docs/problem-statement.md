# Problem Statement

## 1. Problem

Organizations repeatedly solve three linked HR modeling tasks by hand or with brittle keyword rules:

1. **Competency retrieval:** given a job title and job description, rank the relevant competencies from a structured dictionary.
2. **Proficiency estimation:** given a matched job-competency pair, predict its required proficiency level or essential-versus-optional status.
3. **Job-family similarity (Degree of Similarity):** given two positions, estimate how closely their work and required competencies overlap to group roles into job families.

Manual mapping is slow and inconsistent across analysts.
Rule-based lexical matching misses paraphrases, messy job-ad phrasing, Indonesian-English bilingual terms, and domain synonyms.
Calling frontier LLMs on every job-competency pair is expensive, slow to reproduce, and poorly calibrated for numerical rankings and similarity scores.

## 2. Primary Question and Hypotheses

Can small, CPU-runnable machine learning models trained on linked public labor-market standards match or approach dedicated HR neural encoders (`TechWolf/JobBERT-v2` and `JobBERT-v3`) on accuracy-per-millisecond, generalize to real unstructured job postings, and transfer across standards and languages (English to Indonesian)?

We test four falsifiable hypotheses:

- **H1 (Retrieval and Real-JD Transfer):** A hybrid retriever (lexical + frozen dense ONNX encoder) with hard-negative lightweight projection and a LightGBM reranker beats both BM25 and generic frozen embeddings on unseen job families and on untouched real job-posting benchmarks (`SkillSpan-ESCO`: `TECH`, `HOUSE`, `TECHWOLF`), while matching or approaching `JobBERT-v2` and `JobBERT-v3` within the CPU latency budget.
- **H2 (Proficiency Against the Human-Noise Floor):** Residual models over frozen text embeddings and non-leaking occupation features (such as task count, Detailed Work Activity diversity, and Job Zone signals) beat both the per-skill global mean baseline and a linear text baseline on within-skill and within-occupation Spearman correlation across unseen O*NET-SOC broad groups, and move MAE close to O*NET's published human-rater Standard Error (`SE`) floor.
- **H3 (Job-Family Similarity / DOS):** Learned job embeddings trained on the linked O*NET-ESCO graph align better with defined ground-truth competency-overlap Degree of Similarity (DOS) than both raw off-the-shelf text cosine and predicted-competency-overlap DOS from Task 1.
- **H4 (Cross-Taxonomy and Bilingual Transfer):** Linking O*NET, ESCO, and Indonesian KBJI through the official ESCO-O*NET crosswalk and shared ISCO-08 codes lets an English-trained model transfer zero-shot across standards and to Indonesian KBJI roles, and adding ratified SKKNI plus Peta Okupasi Nasional (PON) mappings improves Indonesian retrieval further.

A negative result on any hypothesis is a valid outcome if the evaluation is clean and reproducible.

## 3. Scope and Non-Goals

In scope:

- 100% public web standards and public research benchmarks ([data-sources.md](data-sources.md)).
- One unified relational graph linking O*NET, ESCO, the official ESCO-O*NET crosswalk, KBJI, SKKNI, and sectoral PON mappings.
- End-to-end reproducible CPU-only Python pipelines using `uv`, Polars, DuckDB, scikit-learn, LightGBM, and ONNX Runtime.
- Leakage-free group splits, external untouched job-posting test sets, strong baselines including `JobBERT-v2`/`v3`, calibrated probabilities, and error analysis against measured noise floors.

Out of scope for v1:

- Any private, employer, or client job descriptions, competency dictionaries, or org charts.
- Paid LLM API benchmarks or LLM-as-a-judge runs (dropped for v1 because `JobBERT-v2`/`v3` and `SkillSpan-ESCO` provide free, peer-reviewed external benchmarks).
- Multi-GPU pretraining or heavy full-transformer fine-tuning that exceeds local CPU and RAM limits.
- Interactive human-in-the-loop triage CLI, abstention workflows, and web UI (deferred to v2 after v1 models and benchmarks are proven).

## 4. Data Quality, Graph Integrity, and Anti-Leakage Rules

All evaluations must obey five strict rules:

1. **Group-level splits:** Split by occupation family (ISCO-08 3-digit minor group for ESCO and KBJI, O*NET-SOC broad group for O*NET, and sector/sub-sector for SKKNI) so near-duplicate job titles never appear in both train and test sets.
2. **Crosswalk-aligned folds:** When training or evaluating joint O*NET-ESCO models, assign crosswalk-linked occupations to the same split fold so linked English roles never leak across train and test.
3. **Global deduplication and lexical-overlap audit:** Normalize and deduplicate job descriptions and competency texts before splitting, and report exact token overlap between occupation descriptions and their linked skill labels.
4. **Untouched outside judges:** Keep `SkillSpan-ESCO` (`TECH`, `HOUSE`, `TECHWOLF`) and `JobBERT` evaluation sets strictly read-only as external test judges; never use them for training or hyperparameter tuning.
5. **Frozen test split and provenance:** Use validation splits for feature engineering, threshold tuning, and model selection, and record dataset manifest hashes, split hashes, random seeds, runtime, peak RAM, and query latency for every run.

## 5. Formal Definition of Ground-Truth DOS (Task 3)

Lock the ground-truth Degree of Similarity (DOS) definitions before training any similarity model:

- **ESCO DOS:** Weighted cosine similarity (primary) and weighted Jaccard similarity (secondary) over each occupation's ESCO skill vector, with weight `1.0` for `essential` skills and `0.5` for `optional` skills.
- **O*NET DOS:** Cosine similarity over each occupation's standardized `IM * LV` vector across filtered Skills, Knowledge, and Abilities ratings.

## 6. Baseline Ladder

Every learned model must justify itself against strong, concrete baselines on the exact same split:

1. **Trivial and structural floors:**
   - Retrieval: BM25 and TF-IDF cosine similarity.
   - O*NET proficiency: per-skill global mean baseline (predicting the training-set mean `LV` of each skill).
   - DOS similarity: overlap of the predicted competency profiles produced by Task 1.
2. **Generic frozen encoder + linear/tabular:** Frozen multilingual ONNX sentence embeddings + regularized logistic regression, ridge regression, or LightGBM.
3. **Published domain HR baseline (external SOTA):** `TechWolf/JobBERT-v2` (English) and `TechWolf/JobBERT-v3` (multilingual) benchmarked directly on CPU for accuracy, latency, and peak RAM.
4. **Learned CPU-native models:** Hybrid lexical-plus-dense candidate retrieval + hard-negative-trained lightweight projection or bilinear head + calibrated LightGBM LambdaRank/binary reranker using taxonomy and co-occurrence features, exported to ONNX.

## 7. Metrics and Outside Judges

Report mean and 95% bootstrap confidence intervals across occupation groups or documents:

- **Outside Judge 1 (Real unstructured job postings):** Exact community metrics (`MRR`, `RP@5`, `RP@10`) on untouched `SkillSpan-ESCO` (`TECH`, `HOUSE`, `TECHWOLF`), directly compared against `JobBERT-v2`/`v3` and generic encoders.
- **Outside Judge 2 (Cross-taxonomy and zero-shot Indonesian):** `Recall@10`, `MRR@10`, and `nDCG@10` on ESCO-to-O*NET crosswalk transfer and on zero-shot Indonesian `KBJI` job descriptions mapped through shared ISCO-08 codes.
- **Outside Judge 3 (Human-noise floor on O*NET proficiency):** Within-skill Spearman correlation, within-occupation Spearman correlation, overall MAE and RMSE, and the noise-normalized ratio `MAE / mean(O*NET standard_error)`.
- **Essential vs. optional classification (ESCO):** Macro-F1, PR-AUC, and Expected Calibration Error (`ECE`).
- **Job-family similarity (DOS):** Spearman correlation with defined ground-truth DOS and Adjusted Rand Index (`ARI`) for recovered job families.
- **Efficiency:** Training wall-clock time on CPU, peak resident memory (`RSS`, GiB), and p50/p95 inference latency per query (ms).

## 8. Hardware Budget

Verified target workstation: 6 logical CPU cores, 7.8 GiB RAM (~6.4 GiB free), no NVIDIA GPU.
Apply the shared-machine cap to all heavy ingestion, training, and benchmarking jobs: use at most 3 CPU cores (`nice -n 19 taskset -c 0-2`) and keep peak RAM at or below 4 GiB without swap thrashing.

## 9. V1 Acceptance Criteria

Milestone v1 is complete when all five gates pass on locked test splits:

1. **Verified linked graph:** Ingestion builds checksummed DuckDB and Parquet tables for O*NET, ESCO, the ESCO-O*NET crosswalk, and `SkillSpan-ESCO`, with documented row counts, drop reasons, crosswalk join coverage, and lexical-overlap diagnostics.
2. **Zero-leakage splits:** Group-level and crosswalk-aligned train/val/test splits pass automated leakage tests.
3. **Full baseline benchmark:** One deterministic command runs BM25, per-skill mean, generic ONNX embeddings, and `JobBERT-v2`/`v3` on CPU and writes a Markdown and JSON report with 95% bootstrap CIs and resource telemetry.
4. **Non-trivial learned wins:**
   - Retrieval: at least one learned CPU-native model beats both BM25 and generic frozen embeddings on `nDCG@10` and `RP@10` (95% bootstrap CI > 0) on unseen ISCO-08 groups and `SkillSpan-ESCO`, and reports its exact accuracy and speed comparison against `JobBERT-v2`/`v3` within `<= 50 ms/query` median CPU latency and `<= 4 GiB` peak RSS.
   - Calibration: held-out `ECE <= 0.05` on ESCO essential-versus-optional links.
   - Proficiency: beats both the per-skill global mean baseline and the linear text baseline on within-skill Spearman (95% bootstrap CI > 0) and reports `MAE / mean(O*NET standard_error)`.
   - Similarity: beats raw text cosine and reports its exact gap against Task-1 predicted-competency DOS on defined ground-truth DOS.
5. **Concrete error analysis:** Publishes worst-performing job families, sibling-skill hard negative errors, and low-SE versus high-SE O*NET error breakdowns.
