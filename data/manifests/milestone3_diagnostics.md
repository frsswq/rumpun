# Milestone 3 Indonesian Corpus Diagnostic Audit

Generated UTC: `2026-12-26T07:43:52Z` (seed `42`).
All DuckDB referential-integrity checks returned `0`.

## 1. KBJI 2026 (Indonesian Occupations -> ISCO-08 Bridge)

- Clean 6-digit KBJI occupations: `2,380` of `2,380` raw rows.
- Unique 4-digit ISCO-08 unit groups: `447` (3-digit minor groups: `130`).
- Linked directly to ESCO via shared 4-digit ISCO-08: `2,143` (`90.04%`) across `420` ISCO-08 groups.

## 2. Kemnaker SKKNI Units and KKNI Qualification Graph

- Ratified (`applied`) SKKNI decrees: `935` of `1,251` raw decrees (dropped `316` revoked/inactive).
- Unique ratified SKKNI competency units: `29,736`.
- Ratified KKNI decrees with linked units: `183` (dropped `20` inactive decrees).
- Clean KKNI qualification levels: `1,638` (`1,638` with explicit Indonesian job titles).
- KKNI-to-SKKNI links: `31,577` (`10,424` essential `inti`, `21,153` optional `pilihan`).

## 3. Leakage-Free Indonesian Split (Grouped by KKNI Decree)

- Split sizes (qualifications): `{'test': 246, 'train': 1147, 'val': 245}`.
- Split decree counts: `{'test': 28, 'val': 28, 'train': 127}`.
- Split hash: `65a58a33f03e`.
