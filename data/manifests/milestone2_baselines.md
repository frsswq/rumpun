# Milestone 2 Baseline Benchmark Report

Generated UTC: `2026-12-26T07:35:38Z` (seed `42`, max threads `3`).
Wall clock: `1636.36s`; peak RSS overall: `2.063 GiB` (after ONNX E5-small: `1.553 GiB`).
Internal O*NET and ESCO metrics are reported on `val` splits (keeping `test` locked for v1 final checks).
`SkillSpan-ESCO` subsets are strictly zero-shot outside judges.

## 1A. ESCO Occupation-to-Skill Retrieval (`val`, 451 unseen occupations)

| Model | nDCG@10 (95% CI) | Recall@10 | RP@10 | MRR@10 | p50 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| `bm25` | 0.2112 [0.1958, 0.2272] | 0.0615 | 0.1979 | 0.5373 | 1.10 |
| `tfidf` | 0.2433 [0.2265, 0.2593] | 0.0701 | 0.2249 | 0.5797 | 2.09 |
| `e5_small_onnx` | 0.2669 [0.2488, 0.2852] | 0.0766 | 0.2526 | 0.6225 | 16.79 |
| `jobbert_v2_title` | 0.2808 [0.2649, 0.2976] | 0.0858 | 0.2830 | 0.6220 | 8.60 |
| `jobbert_v2_fulltext` | 0.2957 [0.2784, 0.3135] | 0.0915 | 0.2992 | 0.6440 | 62.27 |
| `jobbert_v3_title` | 0.2797 [0.2637, 0.2983] | 0.0817 | 0.2706 | 0.6476 | 10.26 |
| `jobbert_v3_fulltext` | 0.2792 [0.2645, 0.2959] | 0.0853 | 0.2762 | 0.6205 | 66.41 |

## 1B. Outside Judge - Real Job Postings (`SkillSpan-ESCO`, zero-shot)

### `tech_test_span`

| Model | MRR (95% CI) | RP@5 | RP@10 | p50 ms |
| --- | --- | ---: | ---: | ---: |
| `bm25` | 0.2606 [0.2227, 0.2970] | 0.3101 | 0.3913 | 1.23 |
| `tfidf` | 0.2416 [0.2051, 0.2757] | 0.3063 | 0.3621 | 2.15 |
| `e5_small_onnx` | 0.5063 [0.4682, 0.5455] | 0.6089 | 0.6884 | 2.88 |
| `jobbert_v2` | 0.6090 [0.5706, 0.6486] | 0.6901 | 0.7712 | 10.62 |
| `jobbert_v3` | 0.5478 [0.5060, 0.5894] | 0.6409 | 0.7183 | 12.61 |

### `house_test_span`

| Model | MRR (95% CI) | RP@5 | RP@10 | p50 ms |
| --- | --- | ---: | ---: | ---: |
| `bm25` | 0.1959 [0.1654, 0.2273] | 0.2534 | 0.3202 | 1.19 |
| `tfidf` | 0.1693 [0.1405, 0.1993] | 0.2308 | 0.2787 | 2.16 |
| `e5_small_onnx` | 0.4300 [0.3923, 0.4678] | 0.5552 | 0.6457 | 3.13 |
| `jobbert_v2` | 0.5333 [0.4908, 0.5759] | 0.6348 | 0.7281 | 10.22 |
| `jobbert_v3` | 0.5041 [0.4666, 0.5436] | 0.6022 | 0.6608 | 10.06 |

### `tech_test_sentence`

| Model | MRR (95% CI) | RP@5 | RP@10 | p50 ms |
| --- | --- | ---: | ---: | ---: |
| `bm25` | 0.2748 [0.2345, 0.3208] | 0.2739 | 0.3545 | 1.06 |
| `tfidf` | 0.2340 [0.1951, 0.2692] | 0.2487 | 0.3237 | 2.01 |
| `e5_small_onnx` | 0.3706 [0.3274, 0.4152] | 0.3583 | 0.4478 | 6.16 |
| `jobbert_v2` | 0.4315 [0.3870, 0.4738] | 0.4337 | 0.4875 | 21.67 |
| `jobbert_v3` | 0.3680 [0.3276, 0.4109] | 0.4067 | 0.4729 | 20.88 |

### `house_test_sentence`

| Model | MRR (95% CI) | RP@5 | RP@10 | p50 ms |
| --- | --- | ---: | ---: | ---: |
| `bm25` | 0.1740 [0.1391, 0.2115] | 0.1743 | 0.2510 | 1.06 |
| `tfidf` | 0.1423 [0.1143, 0.1757] | 0.1327 | 0.1928 | 2.28 |
| `e5_small_onnx` | 0.2669 [0.2246, 0.3113] | 0.2463 | 0.3534 | 9.35 |
| `jobbert_v2` | 0.2713 [0.2303, 0.3129] | 0.2848 | 0.3832 | 37.36 |
| `jobbert_v3` | 0.2085 [0.1739, 0.2412] | 0.2200 | 0.2913 | 43.49 |

### `techwolf_test_sentence`

| Model | MRR (95% CI) | RP@5 | RP@10 | p50 ms |
| --- | --- | ---: | ---: | ---: |
| `bm25` | 0.1803 [0.1464, 0.2170] | 0.1722 | 0.2318 | 1.13 |
| `tfidf` | 0.1797 [0.1442, 0.2190] | 0.1526 | 0.1889 | 2.03 |
| `e5_small_onnx` | 0.3100 [0.2731, 0.3490] | 0.3323 | 0.4105 | 6.30 |
| `jobbert_v2` | 0.3667 [0.3251, 0.4095] | 0.3658 | 0.4481 | 29.31 |
| `jobbert_v3` | 0.3107 [0.2699, 0.3548] | 0.3342 | 0.3718 | 30.07 |

## 2A. ESCO Essential vs. Optional Classification (`val`)

| Model | Macro-F1 (95% CI) | PR-AUC | ECE (95% CI) |
| --- | --- | ---: | --- |
| `logistic_e5_features` | 0.6337 [0.6266, 0.6408] | 0.7509 | 0.1293 [0.1224, 0.1365] |
| `lightgbm_e5_features` | 0.6346 [0.6270, 0.6412] | 0.7265 | 0.1396 [0.1323, 0.1469] |

## 2B. O*NET Proficiency (`LV`) Against Human-Rater SE Floor (`val`)

| Model | MAE | MAE / Mean SE | Within-Skill Spearman (95% CI) | Within-Occ Spearman | Pooled Spearman | Low-SE MAE | High-SE MAE |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `per_skill_mean_floor` | 0.6717 | 3.12x | 0.0000 [0.0000, 0.0000] | 0.6717 | 0.6354 | 0.5766 | 0.7451 |
| `tfidf_ridge` | 0.5391 | 2.50x | 0.7090 [0.6885, 0.7292] | 0.7841 | 0.7825 | 0.4378 | 0.6178 |
| `e5_small_ridge` | 0.5751 | 2.67x | 0.6736 [0.6503, 0.6974] | 0.7563 | 0.7494 | 0.4754 | 0.6523 |
| `e5_small_residual_lgbm` | 0.4382 | 2.04x | 0.6854 [0.6589, 0.7151] | 0.8433 | 0.8479 | 0.3388 | 0.5145 |

## 3. Job-Family Similarity (Defined Ground-Truth DOS, `val`)

### ESCO DOS (weighted cosine: essential=1.0, optional=0.5)

| Model | Pairwise Spearman | Per-Occupation Spearman (95% CI) | Family ARI |
| --- | ---: | --- | ---: |
| `tfidf_text_cosine` | 0.2453 | 0.2499 [0.2324, 0.2693] | 0.5166 |
| `task1_bm25_skill_overlap` | 0.3869 | 0.3415 [0.3226, 0.3618] | 0.5511 |
| `task1_e5_skill_overlap` | 0.4598 | 0.4210 [0.4047, 0.4385] | 0.5343 |
| `e5_small_text_cosine` | 0.4625 | 0.4194 [0.4006, 0.4392] | 0.5343 |
| `jobbert_v2_anchor_cosine` | 0.4102 | 0.3895 [0.3716, 0.4064] | 0.5377 |
| `jobbert_v3_anchor_cosine` | 0.3864 | 0.3699 [0.3528, 0.3873] | 0.5493 |

### O*NET DOS (cosine over standardized `IM * LV`)

| Model | Pairwise Spearman | Per-Occupation Spearman (95% CI) | Family ARI |
| --- | ---: | --- | ---: |
| `tfidf_text_cosine` | 0.4981 | 0.5107 [0.4709, 0.5445] | 0.3968 |
| `e5_small_text_cosine` | 0.3922 | 0.4237 [0.3895, 0.4547] | 0.4232 |
| `jobbert_v2_anchor_cosine` | 0.4750 | 0.4674 [0.4332, 0.4990] | 0.5326 |
| `jobbert_v3_anchor_cosine` | 0.3774 | 0.3836 [0.3513, 0.4146] | 0.4383 |
