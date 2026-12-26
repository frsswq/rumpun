# Milestone 3 Indonesian Cross-Lingual and In-Domain Benchmark

Generated UTC: `2026-12-26T08:16:32Z` (seed `42`, max threads `3`).
Wall clock: `31.66s`; peak RSS: `0.788 GiB`.

## 3A. Zero-Shot Cross-Lingual Transfer: Indonesian `KBJI 2026` -> English `ESCO` Skills (`270` jobs, val ISCO-08 groups)

| Model | nDCG@10 (95% CI) | Recall@10 | RP@10 | MRR@10 | p50 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| `bm25` | 0.0533 [0.0399, 0.0692] | 0.0042 | 0.0633 | 0.1179 | 1.24 |
| `tfidf` | 0.0530 [0.0388, 0.0701] | 0.0043 | 0.0630 | 0.1089 | 2.23 |
| `e5_small_onnx` | 0.2524 [0.2233, 0.2797] | 0.0197 | 0.2678 | 0.5199 | 32.03 |
| `jobbert_v2_en_only_title` | 0.0825 [0.0599, 0.1059] | 0.0067 | 0.0922 | 0.1452 | 16.02 |
| `jobbert_v2_en_only_fulltext` | 0.0981 [0.0749, 0.1228] | 0.0073 | 0.1063 | 0.1852 | 444.98 |
| `jobbert_v3_multilingual_title` | 0.1529 [0.1302, 0.1765] | 0.0120 | 0.1763 | 0.3323 | 15.61 |
| `jobbert_v3_multilingual_fulltext` | 0.3302 [0.3032, 0.3607] | 0.0300 | 0.3748 | 0.5856 | 59.35 |

## 3B. Indonesian `KKNI` -> Ratified `SKKNI` Unit Retrieval (`245` unseen qualifications, `29,736` units)

| Model | nDCG@10 (95% CI) | Recall@10 | RP@10 | MRR@10 | p50 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| `bm25_id` | 0.1434 [0.1197, 0.1648] | 0.1132 | 0.1732 | 0.3245 | 1.26 |
| `tfidf_id` | 0.1489 [0.1243, 0.1757] | 0.1141 | 0.1696 | 0.3218 | 1.70 |
| `e5_small_onnx_zeroshot` | 0.0985 [0.0787, 0.1188] | 0.0597 | 0.0996 | 0.2326 | 15.00 |
| `jobbert_v2_en_only_zeroshot` | 0.0765 [0.0604, 0.0944] | 0.0515 | 0.0820 | 0.1917 | 75.31 |
| `jobbert_v3_multilingual_zeroshot` | 0.0977 [0.0804, 0.1177] | 0.0736 | 0.1133 | 0.2398 | 57.74 |
| `hybrid_rrf_zeroshot_bm25_e5` | 0.1426 [0.1200, 0.1651] | 0.0991 | 0.1571 | 0.3161 | 16.26 |
| `indomain_lgbm_reranker` | 0.1691 [0.1452, 0.1975] | 0.1248 | 0.1909 | 0.3962 | 20.13 |

## 3C. Essential (`inti`) vs. Optional (`pilihan`) - Zero-Shot vs. In-Domain

| Model | Macro-F1 (95% CI) | PR-AUC | ECE (95% CI) |
| --- | --- | ---: | --- |
| `zeroshot_en_esco_logistic` | 0.2762 [0.2646, 0.2885] | 0.3486 | 0.3601 [0.3465, 0.3728] |
| `zeroshot_en_esco_lgbm` | 0.3115 [0.2983, 0.3262] | 0.3135 | 0.3382 [0.3238, 0.3504] |
| `indomain_id_kkni_logistic` | 0.5231 [0.5079, 0.5397] | 0.3810 | 0.0568 [0.0433, 0.0688] |
| `indomain_id_kkni_lgbm` | 0.5102 [0.4947, 0.5256] | 0.3708 | 0.0425 [0.0338, 0.0563] |
