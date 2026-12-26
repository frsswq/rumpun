# Milestone 1 Diagnostic Audit

Generated UTC: `2026-12-26T06:58:11Z` (seed `42`).
All DuckDB referential-integrity orphan checks returned `0`.

## 1. O*NET 31.0 Summary and Human-Rater Noise Floor

- Clean occupations: `1,016` across `460` SOC broad groups.
- Real-world alternate job titles: `54,269`; task statements: `18,838`; software skills: `31,821`.
- Ratings retained: `199,784` of `218,400` (dropped `5,159` suppressed, `13,457` not relevant).

| Scale | Rows with SE | Mean SE (noise floor) | Median SE | P90 SE | Target Std |
| --- | ---: | ---: | ---: | ---: | ---: |
| `LV` | 83,613 | 0.2168 | 0.1830 | 0.4264 | 1.0819 |
| `IM` | 100,653 | 0.1531 | 0.1637 | 0.2783 | 0.9132 |

## 2. ESCO v1.1.1 Summary and Lexical-Overlap Audit

- Clean occupations: `3,007` across `125` ISCO-08 minor groups.
- Clean skills: `13,896`; occupation-skill links: `123,788` (`64,891` essential, `58,897` optional).

| Link Type | Pairs | Mean Token Containment | Exact All-Token Match | >=50% Token Match | Zero Token Overlap |
| --- | ---: | ---: | ---: | ---: | ---: |
| `essential` | 64,891 | 0.2203 | 2.71% | 20.39% | 47.17% |
| `optional` | 58,897 | 0.1537 | 0.68% | 12.34% | 58.82% |

## 3. Official ESCO-O*NET Crosswalk Coverage

- Matched crosswalk links: `4,210` of `4,253` raw rows.
- ESCO occupation coverage: `2,609` (`86.76%`).
- O*NET occupation coverage: `940` (`92.52%`).
- Match types: `{'broadMatch': 2053, 'closeMatch': 1432, 'exactMatch': 498, 'narrowMatch': 227}`.

## 4. Outside Judge Alignment (`SkillSpan-ESCO` vs ESCO v1.1.1)

| Subset | Rows | Sentences | Rows with ESCO Label | Matched to v1.1.1 | Match Rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tech_val` | 293 | 101 | 153 | 153 | 100.00% |
| `tech_test` | 1,164 | 425 | 674 | 674 | 100.00% |
| `house_val` | 231 | 77 | 136 | 136 | 100.00% |
| `house_test` | 891 | 326 | 568 | 568 | 100.00% |
| `techwolf_test` | 588 | 326 | 588 | 588 | 100.00% |

## 5. Leakage-Free Splits and Crosswalk Graph Structure

- ESCO standalone split (3-digit ISCO minor groups): `{'train': 2105, 'test': 451, 'val': 451}` (hash `99af3c58d57c`).
- O*NET standalone split (SOC broad groups): `{'train': 712, 'test': 152, 'val': 152}` (hash `86be05729473`).
- Joint crosswalk split strategy: `esco_anchored_majority_alignment`.
- Connected components: `23` (largest component holds `99.43%` of ESCO and `96.56%` of O*NET).
- Joint ESCO split sizes: `{'train': 2105, 'test': 451, 'val': 451}`; joint O*NET split sizes: `{'test': 127, 'train': 762, 'val': 127}`.
- Crosswalk edges staying inside same split: `3,573`; crossing split boundary: `637` (`15.13%`).
