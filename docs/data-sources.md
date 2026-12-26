# Public Web Data Sources

Every dataset in Rumpun comes from an official public web source.
No private, employer, or client HR data is allowed in this repository or in `data/`.

## Source Catalog

| Source | Publisher | Language | License | Role in Rumpun |
| --- | --- | --- | --- | --- |
| **SKKNI** | Ministry of Manpower (Kemnaker RI) | Indonesian | Public government standard | Authentic Indonesian competency units, elements, performance criteria (KUK), and sector hierarchy. |
| **ESCO v1.2+** | European Commission | Multilingual (EN primary) | CC BY 4.0 | Clean occupation-to-skill graph (essential vs. optional links) and ISCO-08 job-family tree. |
| **O*NET Database** | U.S. Department of Labor (USDOL/ETA) | English | CC BY 4.0 | Occupations, task statements, and numerical Importance and Level (0-7) skill ratings. |

## 1. SKKNI (Standar Kompetensi Kerja Nasional Indonesia)

- **Official portal:** `https://skkni.kemnaker.go.id/`
- **What it provides:** Official Indonesian competency documents across economic sectors (ICT, HR, Finance, Manufacturing, Logistics, Tourism, and more).
- **Target extracted fields:**
  - `sector_code` and `sector_name` (KBLI / sectoral grouping)
  - `unit_code` (for example `J.620900.001.01`)
  - `unit_title` and `unit_description`
  - `elements` (Elemen Kompetensi)
  - `performance_criteria` (Kriteria Unjuk Kerja / KUK)
  - `assessment_guide` (Panduan Penilaian)
- **Quality gate:**
  - Keep only active, officially ratified SKKNI standards (exclude incomplete drafts / RSKKNI from the primary benchmark).
  - Verify that each parsed unit contains non-empty `unit_code`, `unit_title`, and at least one element with performance criteria.
  - Spot-check a stratified random sample of parsed units against source PDFs before freezing a manifest.

## 2. ESCO (European Skills, Competences, Qualifications and Occupations)

- **Official download page:** `https://esco.ec.europa.eu/en/use-esco/download` (select CSV package, English; CC BY 4.0 attribution required).
- **Core tables used:**
  - `occupations_en.csv` (occupation URIs, preferred/alt labels, descriptions, ISCO-08 group)
  - `skills_en.csv` (skill URIs, types, reusability levels, descriptions)
  - `occupationSkillRelations_en.csv` (`essential` vs. `optional` ground-truth links)
  - `skillGroups_en.csv` and `skillSkillRelations_en.csv` (skill taxonomy)
- **Quality gate:**
  - Drop deprecated concepts and rows with missing descriptions.
  - Verify referential integrity between `occupationSkillRelations` and the occupation and skill tables in DuckDB.
  - Split strictly by 3-digit ISCO-08 minor group to prevent job-title leakage.

## 3. O*NET Database

- **Official download page:** `https://www.onetcenter.org/db_releases.html` (tab-delimited text or Excel release; CC BY 4.0 attribution required).
- **Core tables used:**
  - `Occupation Data` (O*NET-SOC code, title, description)
  - `Task Statements` (detailed work activities per occupation)
  - `Skills`, `Knowledge`, and `Abilities` (numeric `IM` Importance and `LV` Level ratings plus sample sizes and standard errors)
- **Quality gate:**
  - Filter out suppressed or low-reliability ratings flagged in O*NET's `Recommend Suppress` or `Not Relevant` columns.
  - Keep sample size and standard error columns so downstream error analysis can separate model error from noisy ground truth.
  - Split strictly by O*NET-SOC broad occupation group.

## Attribution Requirements

- **ESCO:** attribute the European Commission (ESCO classification, CC BY 4.0) and state any filtering or transformations.
- **O*NET:** attribute the U.S. Department of Labor, Employment and Training Administration (USDOL/ETA, O*NET Database, CC BY 4.0) and state any changes made.
- **SKKNI:** record document numbers, ministerial decree references, and retrieval dates from `skkni.kemnaker.go.id`.

## Ingestion Order

1. Start with **O*NET** and **ESCO** because they ship as clean, structured tabular releases and allow immediate end-to-end validation of the split, metric, and baseline pipeline.
2. Add a clean multi-sector **SKKNI** corpus (starting with 5-8 diverse sectors such as HR, ICT, Finance, Logistics, and Operations) to benchmark Indonesian and bilingual generalization.
