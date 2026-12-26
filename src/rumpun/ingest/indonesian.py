"""Milestone 3 Indonesian dataset ingestion: KBJI 2026, Kemnaker SKKNI, and KKNI."""

from __future__ import annotations

import json
import re
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from rumpun.ingest.download import USER_AGENT, sha256_file
from rumpun.splits.group_splits import assign_group_splits, verify_zero_leakage

KBJI_COMMIT = "099d0634c46033afdad151d629fdcd0431cdc2cb"
_KBJI_BASE = f"https://raw.githubusercontent.com/alvinvigo/KBJI2026-KBLI2025/{KBJI_COMMIT}/output"
_KEMNAKER_BASE = "https://skkni-api.kemnaker.go.id/v1/public"
_WS_RE = re.compile(r"\s+")


def _clean_text(value: object) -> str:
    if value is None:
        return ""
    return _WS_RE.sub(" ", str(value).strip())


def _fetch_json(url: str, timeout: int = 30) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _fetch_paginated_kemnaker(
    endpoint: str,
    per_page: int = 50,
    delay_seconds: float = 0.15,
) -> list[dict[str, Any]]:
    """Politely fetch all pages from an official public Kemnaker catalog endpoint."""
    first_url = f"{_KEMNAKER_BASE}/{endpoint}?limit={per_page}&page=1"
    first = _fetch_json(first_url)
    items: list[dict[str, Any]] = list(first.get("data", []))
    last_page = int(first.get("meta", {}).get("pagination", {}).get("last_page", 1))

    for page in range(2, last_page + 1):
        time.sleep(delay_seconds)
        page_url = f"{_KEMNAKER_BASE}/{endpoint}?limit={per_page}&page={page}"
        payload = _fetch_json(page_url)
        items.extend(payload.get("data", []))
    return items


def download_milestone3(repo_root: Path, force: bool = False) -> tuple[list[dict[str, Any]], Path]:
    """Download KBJI 2026 CSVs and Kemnaker SKKNI/KKNI JSON catalogs with SHA-256 manifests."""
    raw_root = repo_root / "data" / "raw"
    manifests_dir = repo_root / "data" / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    now_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    # 1. KBJI 2026 (pinned GitHub mirror of official BPS + Kemnaker publication).
    for filename in ("kbji_2026_jabatan.csv", "kbji_2026_hierarki.csv"):
        url = f"{_KBJI_BASE}/{filename}"
        dest = raw_root / "kbji" / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        if force or not dest.exists() or dest.stat().st_size == 0:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp:
                dest.write_bytes(resp.read())
        records.append(
            {
                "dataset": "kbji_2026",
                "rel_path": f"kbji/{filename}",
                "url": url,
                "license": "BPS & Kemnaker RI non-commercial public standard (KBJI 2026)",
                "attribution": (
                    "Badan Pusat Statistik & Kementerian Ketenagakerjaan RI "
                    f"(via alvinvigo/KBJI2026-KBLI2025@{KBJI_COMMIT[:10]})"
                ),
                "bytes": dest.stat().st_size,
                "sha256": sha256_file(dest),
                "retrieved_utc": now_utc,
            }
        )

    # 2. Official Kemnaker public KKNI + SKKNI JSON catalogs.
    kemnaker_specs = (
        ("kkni_kemnaker", "kkni-documents", "skkni/kemnaker_kkni_documents.json", 50),
        ("skkni_kemnaker", "documents/with-units", "skkni/kemnaker_skkni_documents.json", 50),
    )
    for ds_name, endpoint, rel_path, per_page in kemnaker_specs:
        dest = raw_root / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        if force or not dest.exists() or dest.stat().st_size == 0:
            items = _fetch_paginated_kemnaker(endpoint, per_page=per_page)
            payload = {
                "source_url": f"{_KEMNAKER_BASE}/{endpoint}",
                "retrieved_utc": now_utc,
                "count": len(items),
                "data": items,
            }
            dest.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        records.append(
            {
                "dataset": ds_name,
                "rel_path": rel_path,
                "url": f"{_KEMNAKER_BASE}/{endpoint}",
                "license": "Public Indonesian government standard (Kemnaker RI)",
                "attribution": (
                    "Kementerian Ketenagakerjaan Republik Indonesia (skkni.kemnaker.go.id)"
                ),
                "bytes": dest.stat().st_size,
                "sha256": sha256_file(dest),
                "retrieved_utc": now_utc,
            }
        )

    json_path = manifests_dir / "milestone3_sources.json"
    json_path.write_text(
        json.dumps(
            {
                "milestone": "milestone_3_indonesian",
                "generated_utc": now_utc,
                "file_count": len(records),
                "files": records,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Milestone 3 Indonesian Source Manifest",
        "",
        f"Generated UTC: `{now_utc}`.",
        f"Total verified files: `{len(records)}`.",
        "",
        "| Dataset | Local Path (`data/raw/`) | Bytes | SHA-256 (prefix) | License |",
        "| --- | --- | ---: | --- | --- |",
    ]
    for item in records:
        lines.append(
            f"| `{item['dataset']}` | `{item['rel_path']}` | {item['bytes']:,} | "
            f"`{item['sha256'][:16]}` | {item['license']} |"
        )
    lines.append("")
    md_path = manifests_dir / "milestone3_sources.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return records, json_path


def parse_kbji_table(kbji_csv: Path) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Load and clean KBJI 2026 6-digit occupations aligned to ISCO-08 codes."""
    raw = pl.read_csv(
        kbji_csv,
        schema_overrides={
            "kode": pl.String,
            "kode_normalisasi": pl.String,
            "kode_golongan_pokok": pl.String,
            "kode_subgolongan_pokok": pl.String,
            "kode_golongan": pl.String,
            "kode_subgolongan": pl.String,
        },
    )
    cleaned = (
        raw.select(
            pl.col("kode").str.strip_chars().alias("kbji_code"),
            pl.col("kode_subgolongan").str.strip_chars().alias("isco_group"),
            pl.col("kode_golongan").str.strip_chars().alias("isco_minor_group"),
            pl.col("kode_golongan_pokok").str.strip_chars().alias("isco_major_group"),
            pl.col("nama_resmi")
            .map_elements(_clean_text, return_dtype=pl.String)
            .alias("title_id"),
            pl.col("uraian_resmi")
            .map_elements(_clean_text, return_dtype=pl.String)
            .alias("description_id"),
            pl.col("nama_golongan")
            .map_elements(_clean_text, return_dtype=pl.String)
            .alias("minor_group_name_id"),
            pl.col("nama_subgolongan")
            .map_elements(_clean_text, return_dtype=pl.String)
            .alias("unit_group_name_id"),
        )
        .filter(
            (pl.col("kbji_code") != "")
            & (pl.col("title_id") != "")
            & (pl.col("description_id") != "")
            & (pl.col("isco_group").str.len_chars() == 4)
        )
        .unique(subset=["kbji_code"], keep="first")
    )
    stats = {
        "rows_raw": raw.height,
        "rows_clean": cleaned.height,
        "unique_isco_4digit": int(cleaned["isco_group"].n_unique()),
        "unique_isco_3digit": int(cleaned["isco_minor_group"].n_unique()),
    }
    return cleaned, stats


def parse_skkni_and_kkni(
    skkni_json: Path,
    kkni_json: Path,
) -> tuple[dict[str, pl.DataFrame], dict[str, Any]]:
    """Parse ratified Kemnaker SKKNI units and KKNI occupation-to-unit graphs."""
    skkni_payload = json.loads(skkni_json.read_text(encoding="utf-8"))
    kkni_payload = json.loads(kkni_json.read_text(encoding="utf-8"))

    skkni_raw_docs = skkni_payload.get("data", [])
    kkni_raw_docs = kkni_payload.get("data", [])

    doc_rows: list[dict[str, Any]] = []
    unit_map: dict[str, dict[str, Any]] = {}
    skkni_dropped_inactive = 0

    for doc in skkni_raw_docs:
        avail = str(doc.get("availability") or "").strip().lower()
        status = str(doc.get("status") or "").strip().lower()
        if avail != "applied" or (status and status != "published"):
            skkni_dropped_inactive += 1
            continue
        doc_id = str(doc.get("id") or "").strip()
        sector = _clean_text(doc.get("sector"))
        kepmen = _clean_text(doc.get("number_kepmen") or doc.get("number"))
        pub_at = _clean_text(doc.get("published_at"))
        doc_rows.append(
            {
                "document_id": doc_id,
                "sector": sector,
                "number_kepmen": kepmen,
                "published_at": pub_at,
                "unit_count": len(doc.get("units") or []),
            }
        )
        for u in doc.get("units") or []:
            u_avail = str(u.get("availability") or "applied").strip().lower()
            if u_avail != "applied":
                continue
            code = _clean_text(u.get("code"))
            title = _clean_text(u.get("title"))
            if not code or not title:
                continue
            if code not in unit_map:
                unit_map[code] = {
                    "unit_code": code,
                    "unit_title": title,
                    "unit_title_en": _clean_text(u.get("title_en")),
                    "document_id": doc_id,
                    "sector": sector,
                    "kbli_prefix": code[:1].upper(),
                    "number_kepmen": kepmen,
                }

    # Parse ratified KKNI qualification levels, their Indonesian job positions, and linked units.
    kkni_rows: list[dict[str, Any]] = []
    rel_rows: list[dict[str, Any]] = []
    kkni_dropped_inactive = 0
    kkni_levels_no_units = 0

    for doc in kkni_raw_docs:
        avail = str(doc.get("availability") or "").strip().lower()
        if avail != "applied":
            kkni_dropped_inactive += 1
            continue
        doc_id = str(doc.get("id") or "").strip()
        doc_title = _clean_text(doc.get("title"))
        doc_scope = _clean_text(doc.get("scope"))
        doc_desc = _clean_text(doc.get("desc"))
        agency_name = _clean_text((doc.get("agency") or {}).get("name"))

        for lvl in doc.get("levels") or []:
            lvl_id = str(lvl.get("id") or "").strip()
            codification = _clean_text(lvl.get("codification"))
            level_num = lvl.get("level")
            packing_rules = _clean_text(lvl.get("packing_rules"))
            positions = [
                _clean_text(p.get("position"))
                for p in (lvl.get("positions") or [])
                if _clean_text(p.get("position"))
            ]
            # Deduplicate positions preserving order
            positions = list(dict.fromkeys(positions))

            linked_units: list[tuple[str, str]] = []
            for u_entry in lvl.get("units") or []:
                u_obj = u_entry.get("unit") or {}
                code = _clean_text(u_obj.get("code"))
                title = _clean_text(u_obj.get("title"))
                if not code or not title:
                    continue
                raw_status = str(u_entry.get("status") or "").strip().lower()
                if raw_status == "inti":
                    rel_type = "essential"
                elif raw_status == "pilihan":
                    rel_type = "optional"
                else:
                    continue
                # Ensure any ratified KKNI-referenced SKKNI unit exists in the SKKNI catalog.
                if code not in unit_map:
                    unit_map[code] = {
                        "unit_code": code,
                        "unit_title": title,
                        "unit_title_en": _clean_text(u_obj.get("title_en")),
                        "document_id": str(u_obj.get("document_id") or ""),
                        "sector": doc_title,
                        "kbli_prefix": code[:1].upper(),
                        "number_kepmen": _clean_text(doc.get("number")),
                    }
                linked_units.append((code, rel_type))

            if not linked_units:
                kkni_levels_no_units += 1
                continue

            # Build rich Indonesian query text from job positions + qualification title + scope.
            positions_str = "; ".join(positions)
            query_parts = [p for p in (positions_str, codification, doc_title, doc_scope) if p]
            query_text = ". ".join(query_parts)

            kkni_rows.append(
                {
                    "kkni_level_id": lvl_id,
                    "kkni_doc_id": doc_id,
                    "kkni_doc_title": doc_title,
                    "agency_name": agency_name,
                    "level": int(level_num) if isinstance(level_num, int) else 0,
                    "codification": codification,
                    "packing_rules": packing_rules,
                    "positions_text": positions_str,
                    "position_count": len(positions),
                    "query_text_id": query_text,
                    "doc_desc_id": doc_desc,
                }
            )
            for code, rel_type in linked_units:
                rel_rows.append(
                    {
                        "kkni_level_id": lvl_id,
                        "kkni_doc_id": doc_id,
                        "unit_code": code,
                        "relation_type": rel_type,
                    }
                )

    skkni_docs_df = (
        pl.DataFrame(doc_rows).unique(subset=["document_id"]) if doc_rows else pl.DataFrame()
    )
    skkni_units_df = (
        pl.DataFrame(list(unit_map.values())).unique(subset=["unit_code"]).sort("unit_code")
        if unit_map
        else pl.DataFrame()
    )
    kkni_df = (
        pl.DataFrame(kkni_rows).unique(subset=["kkni_level_id"]).sort("kkni_level_id")
        if kkni_rows
        else pl.DataFrame()
    )
    rel_df = (
        pl.DataFrame(rel_rows).unique(subset=["kkni_level_id", "unit_code", "relation_type"])
        if rel_rows
        else pl.DataFrame()
    )

    stats = {
        "skkni_docs_raw": len(skkni_raw_docs),
        "skkni_docs_dropped_inactive": skkni_dropped_inactive,
        "skkni_docs_applied": skkni_docs_df.height,
        "skkni_units_unique": skkni_units_df.height,
        "kkni_docs_raw": len(kkni_raw_docs),
        "kkni_docs_dropped_inactive": kkni_dropped_inactive,
        "kkni_levels_dropped_no_units": kkni_levels_no_units,
        "kkni_qualifications_clean": kkni_df.height,
        "kkni_docs_clean": int(kkni_df["kkni_doc_id"].n_unique()) if not kkni_df.is_empty() else 0,
        "kkni_with_named_positions": (
            kkni_df.filter(pl.col("position_count") > 0).height if not kkni_df.is_empty() else 0
        ),
        "kkni_unit_relations": rel_df.height,
        "kkni_essential_inti": (
            rel_df.filter(pl.col("relation_type") == "essential").height
            if not rel_df.is_empty()
            else 0
        ),
        "kkni_optional_pilihan": (
            rel_df.filter(pl.col("relation_type") == "optional").height
            if not rel_df.is_empty()
            else 0
        ),
    }
    tables = {
        "skkni_documents": skkni_docs_df,
        "skkni_units": skkni_units_df,
        "kkni_qualifications": kkni_df,
        "kkni_unit_relations": rel_df,
    }
    return tables, stats


def build_milestone3(repo_root: Path, seed: int = 42) -> dict[str, Any]:
    """Normalize Indonesian KBJI/SKKNI/KKNI into DuckDB, create leak-free splits, and audit."""
    raw_root = repo_root / "data" / "raw"
    processed_root = repo_root / "data" / "processed"
    manifests_root = repo_root / "data" / "manifests"
    parquet_dir = processed_root / "parquet"
    parquet_dir.mkdir(parents=True, exist_ok=True)
    manifests_root.mkdir(parents=True, exist_ok=True)

    kbji_df, kbji_stats = parse_kbji_table(raw_root / "kbji" / "kbji_2026_jabatan.csv")
    id_tables, skkni_stats = parse_skkni_and_kkni(
        raw_root / "skkni" / "kemnaker_skkni_documents.json",
        raw_root / "skkni" / "kemnaker_kkni_documents.json",
    )

    # Split KKNI qualifications strictly by kkni_doc_id (sector/decree level) -> zero leakage.
    kkni_splits = assign_group_splits(
        id_tables["kkni_qualifications"].select(["kkni_level_id", "kkni_doc_id", "codification"]),
        id_col="kkni_level_id",
        group_col="kkni_doc_id",
        seed=seed,
    )
    kkni_split_audit = verify_zero_leakage(
        kkni_splits,
        id_col="kkni_level_id",
        group_col="kkni_doc_id",
    )

    all_m3_tables: dict[str, pl.DataFrame] = {
        "kbji_occupations": kbji_df,
        **id_tables,
        "splits_kkni_indonesian": kkni_splits,
    }

    db_path = processed_root / "rumpun.duckdb"
    con = duckdb.connect(str(db_path))
    try:
        for name, frame in all_m3_tables.items():
            pq_path = parquet_dir / f"{name}.parquet"
            frame.write_parquet(pq_path)
            con.execute(
                f"CREATE OR REPLACE TABLE {name} AS "
                f"SELECT * FROM read_parquet('{pq_path.as_posix()}')"
            )

        # Audit KBJI <-> ESCO ISCO-08 4-digit join coverage if ESCO tables exist.
        tables_present = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        kbji_esco_bridge: dict[str, Any] = {}
        if {"esco_occupations", "esco_occ_skill_relations"} <= tables_present:
            row = con.execute(
                """
                WITH esco_isco AS (
                    SELECT DISTINCT o.isco_group
                    FROM esco_occupations o
                    JOIN esco_occ_skill_relations r USING (esco_uri)
                )
                SELECT
                    COUNT(*) AS kbji_total,
                    SUM(CASE WHEN e.isco_group IS NOT NULL THEN 1 ELSE 0 END) AS kbji_linked,
                    COUNT(DISTINCT CASE WHEN e.isco_group IS NOT NULL
                                         THEN k.isco_group END) AS shared_isco4
                FROM kbji_occupations k
                LEFT JOIN esco_isco e USING (isco_group)
                """
            ).fetchone()
            assert row is not None
            kbji_total, kbji_linked, shared_isco4 = int(row[0]), int(row[1]), int(row[2])
            kbji_esco_bridge = {
                "kbji_occupations_total": kbji_total,
                "kbji_occupations_linked_to_esco_isco4": kbji_linked,
                "kbji_esco_coverage_rate": round(kbji_linked / max(kbji_total, 1), 4),
                "shared_isco4_groups": shared_isco4,
            }

        # Referential integrity checks for KKNI -> SKKNI.
        orphan_checks = {
            "kkni_rel_missing_qual": (
                "SELECT COUNT(*) FROM kkni_unit_relations r "
                "LEFT JOIN kkni_qualifications q USING (kkni_level_id) "
                "WHERE q.kkni_level_id IS NULL"
            ),
            "kkni_rel_missing_unit": (
                "SELECT COUNT(*) FROM kkni_unit_relations r "
                "LEFT JOIN skkni_units u USING (unit_code) "
                "WHERE u.unit_code IS NULL"
            ),
        }
        integrity: dict[str, int] = {}
        for check_name, sql in orphan_checks.items():
            res = con.execute(sql).fetchone()
            cnt = int(res[0]) if res is not None else -1
            integrity[check_name] = cnt
            if cnt != 0:
                raise AssertionError(f"Milestone 3 integrity check {check_name} failed: {cnt}")
    finally:
        con.close()

    diagnostics = {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": seed,
        "integrity_checks": integrity,
        "kbji": kbji_stats,
        "kbji_esco_bridge": kbji_esco_bridge,
        "skkni_kkni": skkni_stats,
        "kkni_split_audit": kkni_split_audit,
    }
    (manifests_root / "milestone3_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8"
    )
    (manifests_root / "milestone3_diagnostics.md").write_text(
        _render_m3_diag_md(diagnostics), encoding="utf-8"
    )
    return diagnostics


def _render_m3_diag_md(d: dict[str, Any]) -> str:
    kb = d["kbji"]
    br = d["kbji_esco_bridge"]
    sk = d["skkni_kkni"]
    sp = d["kkni_split_audit"]

    lines = [
        "# Milestone 3 Indonesian Corpus Diagnostic Audit",
        "",
        f"Generated UTC: `{d['generated_utc']}` (seed `{d['seed']}`).",
        "All DuckDB referential-integrity checks returned `0`.",
        "",
        "## 1. KBJI 2026 (Indonesian Occupations -> ISCO-08 Bridge)",
        "",
        f"- Clean 6-digit KBJI occupations: `{kb['rows_clean']:,}` of "
        f"`{kb['rows_raw']:,}` raw rows.",
        f"- Unique 4-digit ISCO-08 unit groups: `{kb['unique_isco_4digit']:,}` "
        f"(3-digit minor groups: `{kb['unique_isco_3digit']:,}`).",
    ]
    if br:
        lines.append(
            f"- Linked directly to ESCO via shared 4-digit ISCO-08: "
            f"`{br['kbji_occupations_linked_to_esco_isco4']:,}` "
            f"(`{br['kbji_esco_coverage_rate']:.2%}`) across "
            f"`{br['shared_isco4_groups']:,}` ISCO-08 groups."
        )
    lines.extend(
        [
            "",
            "## 2. Kemnaker SKKNI Units and KKNI Qualification Graph",
            "",
            f"- Ratified (`applied`) SKKNI decrees: `{sk['skkni_docs_applied']:,}` of "
            f"`{sk['skkni_docs_raw']:,}` raw decrees "
            f"(dropped `{sk['skkni_docs_dropped_inactive']:,}` revoked/inactive).",
            f"- Unique ratified SKKNI competency units: `{sk['skkni_units_unique']:,}`.",
            f"- Ratified KKNI decrees with linked units: `{sk['kkni_docs_clean']:,}` "
            f"(dropped `{sk['kkni_docs_dropped_inactive']:,}` inactive decrees).",
            f"- Clean KKNI qualification levels: `{sk['kkni_qualifications_clean']:,}` "
            f"(`{sk['kkni_with_named_positions']:,}` with explicit Indonesian job titles).",
            f"- KKNI-to-SKKNI links: `{sk['kkni_unit_relations']:,}` "
            f"(`{sk['kkni_essential_inti']:,}` essential `inti`, "
            f"`{sk['kkni_optional_pilihan']:,}` optional `pilihan`).",
            "",
            "## 3. Leakage-Free Indonesian Split (Grouped by KKNI Decree)",
            "",
            f"- Split sizes (qualifications): `{sp['split_sizes']}`.",
            f"- Split decree counts: `{sp['split_groups']}`.",
            f"- Split hash: `{sp['split_sha256'][:12]}`.",
            "",
        ]
    )
    return "\n".join(lines)
