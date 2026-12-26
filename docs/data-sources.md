# Public Web Data Sources

Every dataset in Rumpun comes from an official public web source or an open academic benchmark.
No private, employer, or client HR data is allowed in this repository or in `data/`.

## Source Catalog

| Source | Publisher | Language | License | Role in Rumpun |
| --- | --- | --- | --- | --- |
| **O*NET Database** | U.S. Department of Labor (USDOL/ETA) | English | CC BY 4.0 | Occupations, ~60k real-world alternate titles, tasks, Detailed Work Activities (DWAs), Job Zones, and quantitative `IM`/`LV` ratings with human-rater `standard_error`. |
| **ESCO v1.1.1** | European Commission (via Tabiya mirror) | Multilingual (EN primary) | CC BY 4.0 | ~3k occupations, ~13.9k skills, essential-versus-optional links, skill hierarchy, and ISCO-08 occupation tree (matches crosswalk and `SkillSpan-ESCO` at 100%). |
| **ESCO-O*NET Crosswalk** | European Commission and USDOL | English | CC BY 4.0 | Official occupation mapping linking ESCO URIs to O*NET-SOC codes for crosswalk-aligned splits and cross-standard transfer. |
| **SkillSpan-ESCO Benchmarks** | Zhang et al. / Decorte et al. (TechWolf / Ghent) | English | Open research (verify repo license on ingest) | Real unstructured job-posting sentences labeled with ESCO skill URIs (`TECH`, `HOUSE`, `TECHWOLF`) used strictly as untouched outside judges. |
| **KBJI (ISCO-08 aligned)** | BPS / Kemnaker RI (plus open parsed CSVs) | Indonesian | Public government standard | Indonesian job titles and task descriptions aligned to ISCO-08 codes, enabling zero-shot English-to-Indonesian evaluation against ESCO. |
| **SKKNI + Peta Okupasi Nasional (PON)** | Ministry of Manpower (Kemnaker RI) and sectoral ministries | Indonesian | Public government standard | Ratified Indonesian competency units (`unit_code`, elements, KUK, assessment guides) paired with official occupation-to-unit maps (PON / KKNI). |

## 1. O*NET Database

- **Official download page:** `https://www.onetcenter.org/db_releases.html` (tab-delimited text zip; CC BY 4.0 attribution required).
- **Core tables used (O*NET 31.0 release):**
  - `Occupation Data.txt` (O*NET-SOC code, title, description)
  - `Job Titles.txt` (~54k real-world lay and industry job titles)
  - `Task Statements.txt` (detailed work tasks per occupation)
  - `Tasks to DWAs.txt` and `GWAs to IWAs to DWAs.txt` (cross-occupation Detailed Work Activities)
  - `Essential Skills.txt`, `Transferable Skills.txt`, `Knowledge.txt`, and `Abilities.txt` (numeric `IM` Importance and `LV` Level ratings plus `N`, `Standard Error`, `Lower CI Bound`, `Upper CI Bound`, `Recommend Suppress`, and `Not Relevant`)
  - `Job Zones.txt` and `Software Skills.txt` (structured occupation context)
- **Quality gate:**
  - Filter out suppressed or low-reliability ratings flagged in `Recommend Suppress = Y` or `Not Relevant = Y`.
  - Retain `n` and `standard_error` so evaluation reports the exact human-rater noise floor (`MAE / mean(standard_error)`).
  - Split strictly by O*NET-SOC broad occupation group and keep crosswalk-linked ESCO occupations in the same fold.

## 2. ESCO and Official ESCO-O*NET Crosswalk

- **Official ESCO download page:** `https://esco.ec.europa.eu/en/use-esco/download` (CSV package, English; CC BY 4.0 attribution required).
- **Official crosswalk page:** `https://esco.ec.europa.eu/en/use-esco/other-crosswalks` (ESCO-O*NET correspondence CSV).
- **Core tables used:**
  - `occupations_en.csv` (occupation URIs, preferred and alternate labels, descriptions, ISCO-08 group)
  - `skills_en.csv` (skill URIs, skill types, reusability levels, descriptions)
  - `occupationSkillRelations_en.csv` (`essential` versus `optional` ground-truth links)
  - `skillGroups_en.csv`, `skillSkillRelations_en.csv`, and `ISCOGroups_en.csv` (taxonomy edges for sibling hard negatives and hierarchy features)
  - `broaderRelationsOccPillar_en.csv` (occupation hierarchy)
- **Quality gate:**
  - Drop deprecated concepts and rows with missing descriptions.
  - Verify referential integrity between relation tables, occupation/skill tables, and the ESCO-O*NET crosswalk in DuckDB.
  - Measure and log exact lexical overlap between occupation text and linked skill labels.
  - Split strictly by 3-digit ISCO-08 minor group.

## 3. Real Job-Posting Outside Judges (SkillSpan-ESCO)

- **Official repository:** `https://github.com/jensjorisdecorte/Skill-Extraction-benchmark` (and companion Hugging Face eval sets under `https://huggingface.co/TechWolf`).
- **Subsets used:** `TECH`, `HOUSE`, and `TECHWOLF` (real job-posting sentences linked to official ESCO skill labels).
- **Quality gate:**
  - Treat all subsets as strictly read-only evaluation sets; never sample them into training or validation folds.
  - Verify ESCO URI alignment against the ingested ESCO release and log exact match rate and unmapped URI count (handling ESCO v1.1-to-v1.2 concept diffs explicitly).

## 4. Indonesian Standards: KBJI, SKKNI, and Peta Okupasi Nasional (PON)

- **KBJI (occupation side):** BPS/Kemnaker Indonesian occupation catalog aligned to ISCO-08 codes, giving Indonesian job titles and task descriptions that join directly to ESCO's ISCO-08 minor groups.
- **SKKNI (competency side):** `https://skkni.kemnaker.go.id/` providing ratified competency units (`sector_code`, `sector_name`, `unit_code`, `unit_title`, `unit_description`, `elements`, `performance_criteria` / KUK, `assessment_guide`).
- **Peta Okupasi Nasional (PON) / KKNI (occupation-to-unit links):** Official sectoral occupation maps (for example ICT/Kominfo and Cybersecurity/BSSN) that link Indonesian job roles directly to ratified SKKNI unit codes.
- **Quality gate:**
  - Keep only active, officially ratified SKKNI standards and exclude incomplete drafts (`RSKKNI`) from the primary benchmark.
  - Verify that every parsed SKKNI unit has non-empty `unit_code`, `unit_title`, and at least one element with performance criteria.
  - Verify that KBJI codes align with valid ISCO-08 prefixes and spot-check parsed SKKNI/PON mappings against source documents before freezing a manifest.

## Attribution Requirements

- **O*NET:** Attribute the U.S. Department of Labor, Employment and Training Administration (USDOL/ETA, O*NET Database, CC BY 4.0) and state all filters and transformations.
- **ESCO and Crosswalk:** Attribute the European Commission (ESCO classification and ESCO-O*NET crosswalk, CC BY 4.0) and state all filters and transformations.
- **SkillSpan-ESCO / JobBERT:** Cite Zhang et al. (2022) and Decorte et al. (2022, 2023, 2025) and record the exact repository commit SHA and license in `data/manifests/`.
- **KBJI / SKKNI / PON:** Record document numbers, ministerial decree references, source URLs, and retrieval dates.

## Ingestion Order

1. **Milestone 1:** Ingest O*NET, ESCO, the official ESCO-O*NET crosswalk, and `SkillSpan-ESCO` (`TECH`, `HOUSE`, `TECHWOLF`) into the unified DuckDB graph and run data-quality, noise-floor, and lexical-overlap diagnostics.
2. **Milestone 3:** Ingest Indonesian `KBJI` (for immediate zero-shot ISCO-08 transfer checks) plus a clean multi-sector `SKKNI` + `PON` corpus for in-domain Indonesian training and evaluation.
