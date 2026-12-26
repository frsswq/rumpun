"""Normalize raw Milestone 1 public datasets into Parquet, DuckDB, splits, and diagnostics."""

from __future__ import annotations

import csv
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from rumpun.splits.group_splits import (
    assign_crosswalk_aligned_splits,
    assign_group_splits,
    normalize_text,
    verify_zero_leakage,
)

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_SKILLSPAN_NON_ESCO_LABELS = frozenset({"LABEL NOT PRESENT", "UNDERSPECIFIED", ""})

_ONET_RATING_FILES: tuple[tuple[str, str], ...] = (
    ("Essential Skills.txt", "essential_skill"),
    ("Transferable Skills.txt", "transferable_skill"),
    ("Knowledge.txt", "knowledge"),
    ("Abilities.txt", "ability"),
)


def _as_float(value: object) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    raise TypeError(f"Expected numeric aggregate, got {type(value).__name__}")


def tokenize_for_overlap(text: str | None) -> set[str]:
    """Extract lowercase alphanumeric tokens (>=2 chars) for lexical-overlap auditing."""
    if not text:
        return set()
    return set(_TOKEN_RE.findall(text.lower()))


def compute_token_containment(skill_label: str | None, occ_text: str | None) -> float:
    """Fraction of skill-label tokens present verbatim in the occupation text."""
    skill_tokens = tokenize_for_overlap(skill_label)
    if not skill_tokens:
        return 0.0
    occ_tokens = tokenize_for_overlap(occ_text)
    return len(skill_tokens & occ_tokens) / len(skill_tokens)


def find_onet_dir(raw_root: Path) -> Path:
    """Locate the extracted O*NET text directory containing Occupation Data.txt."""
    base = raw_root / "onet" / "db_31_0_text"
    for candidate in (base, base / "db_31_0_text"):
        if (candidate / "Occupation Data.txt").exists():
            return candidate
    matches = list(base.rglob("Occupation Data.txt"))
    if not matches:
        raise FileNotFoundError(f"Could not find Occupation Data.txt under {base}")
    return matches[0].parent


def parse_crosswalk_csv(path: Path) -> pl.DataFrame:
    """Parse the official ESCO-O*NET crosswalk CSV, skipping its metadata preamble."""
    rows: list[dict[str, str]] = []
    header: list[str] | None = None

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        for raw_row in reader:
            if not raw_row:
                continue
            if header is None:
                if raw_row[0].strip() == "O*NET Id":
                    header = [cell.strip() for cell in raw_row]
                continue
            if len(raw_row) < len(header):
                continue
            item = {header[i]: raw_row[i].strip() for i in range(len(header))}
            if not item.get("O*NET Id") or not item.get("ESCO or ISCO URI"):
                continue
            rows.append(
                {
                    "onetsoc_code": item["O*NET Id"],
                    "onet_title": item.get("O*NET Title", ""),
                    "esco_uri": item["ESCO or ISCO URI"],
                    "esco_title": item.get("ESCO or ISCO Title", ""),
                    "match_type": item.get("Type of Match", ""),
                }
            )

    if header is None:
        raise ValueError(f"Could not find 'O*NET Id' header row in {path}")
    return pl.DataFrame(rows).unique(subset=["onetsoc_code", "esco_uri", "match_type"])


def load_onet_tables(onet_dir: Path) -> tuple[dict[str, pl.DataFrame], dict[str, Any]]:
    """Load and clean O*NET 31.0 relational tables and compute filter/SE-floor stats."""
    occ_raw = pl.read_csv(
        onet_dir / "Occupation Data.txt",
        separator="\t",
        schema_overrides={"O*NET-SOC Code": pl.String},
    )
    occ = (
        occ_raw.rename(
            {
                "O*NET-SOC Code": "onetsoc_code",
                "Title": "title",
                "Description": "description",
            }
        )
        .with_columns(
            pl.col("onetsoc_code").str.strip_chars(),
            pl.col("title").str.strip_chars(),
            pl.col("description").str.strip_chars(),
            pl.col("onetsoc_code").str.slice(0, 6).alias("onet_broad_group"),
            pl.col("onetsoc_code").str.slice(0, 2).alias("onet_major_group"),
        )
        .filter(pl.col("description").is_not_null() & (pl.col("description") != ""))
        .unique(subset=["onetsoc_code"], keep="first")
    )

    job_titles = pl.read_csv(
        onet_dir / "Job Titles.txt",
        separator="\t",
        null_values=["n/a", ""],
        schema_overrides={"O*NET-SOC Code": pl.String, "Source(s)": pl.String},
    ).rename(
        {
            "O*NET-SOC Code": "onetsoc_code",
            "Job Title": "alternate_title",
            "Short Title": "short_title",
            "Source(s)": "sources",
        }
    )

    tasks = pl.read_csv(
        onet_dir / "Task Statements.txt",
        separator="\t",
        null_values=["n/a", ""],
        schema_overrides={"O*NET-SOC Code": pl.String, "Task ID": pl.Int64},
    ).rename(
        {
            "O*NET-SOC Code": "onetsoc_code",
            "Task ID": "task_id",
            "Task": "task",
            "Task Type": "task_type",
            "Incumbents Responding": "incumbents_responding",
            "Date": "date_updated",
            "Domain Source": "domain_source",
        }
    )

    tasks_to_dwas = pl.read_csv(
        onet_dir / "Tasks to DWAs.txt",
        separator="\t",
        null_values=["n/a", ""],
        schema_overrides={
            "O*NET-SOC Code": pl.String,
            "Task ID": pl.Int64,
            "DWA Element ID": pl.String,
        },
    ).rename(
        {
            "O*NET-SOC Code": "onetsoc_code",
            "Task ID": "task_id",
            "DWA Element ID": "dwa_id",
            "Date": "date_updated",
            "Domain Source": "domain_source",
        }
    )

    job_zones = pl.read_csv(
        onet_dir / "Job Zones.txt",
        separator="\t",
        null_values=["n/a", ""],
        schema_overrides={"O*NET-SOC Code": pl.String, "Job Zone": pl.Int64},
    ).rename(
        {
            "O*NET-SOC Code": "onetsoc_code",
            "Job Zone": "job_zone",
            "Date": "date_updated",
            "Domain Source": "domain_source",
        }
    )

    software_skills = pl.read_csv(
        onet_dir / "Software Skills.txt",
        separator="\t",
        null_values=["n/a", ""],
        schema_overrides={"O*NET-SOC Code": pl.String, "Element ID": pl.String},
    ).rename(
        {
            "O*NET-SOC Code": "onetsoc_code",
            "Workplace Example": "workplace_example",
            "Element ID": "element_id",
            "Element Name": "element_name",
            "Hot Technology": "hot_technology",
            "In Demand": "in_demand",
        }
    )

    rating_frames: list[pl.DataFrame] = []
    raw_rating_rows = 0
    dropped_suppressed = 0
    dropped_not_relevant = 0
    dropped_null_value = 0

    for filename, domain in _ONET_RATING_FILES:
        file_path = onet_dir / filename
        if not file_path.exists():
            continue
        raw = pl.read_csv(
            file_path,
            separator="\t",
            null_values=["n/a", ""],
            schema_overrides={
                "O*NET-SOC Code": pl.String,
                "Element ID": pl.String,
                "Element Name": pl.String,
                "Scale ID": pl.String,
                "Data Value": pl.Float64,
                "N": pl.Int64,
                "Standard Error": pl.Float64,
                "Lower CI Bound": pl.Float64,
                "Upper CI Bound": pl.Float64,
                "Recommend Suppress": pl.String,
                "Not Relevant": pl.String,
                "Date": pl.String,
                "Domain Source": pl.String,
            },
        )
        raw_rating_rows += raw.height
        suppressed_mask = (pl.col("Recommend Suppress") == "Y").fill_null(False)
        not_rel_mask = (pl.col("Not Relevant") == "Y").fill_null(False)
        null_val_mask = pl.col("Data Value").is_null()

        dropped_suppressed += raw.filter(suppressed_mask).height
        dropped_not_relevant += raw.filter(~suppressed_mask & not_rel_mask).height
        dropped_null_value += raw.filter(~suppressed_mask & ~not_rel_mask & null_val_mask).height

        cleaned = (
            raw.filter(~suppressed_mask & ~not_rel_mask & ~null_val_mask)
            .rename(
                {
                    "O*NET-SOC Code": "onetsoc_code",
                    "Element ID": "element_id",
                    "Element Name": "element_name",
                    "Scale ID": "scale_id",
                    "Data Value": "data_value",
                    "N": "sample_size",
                    "Standard Error": "standard_error",
                    "Lower CI Bound": "lower_ci_bound",
                    "Upper CI Bound": "upper_ci_bound",
                    "Recommend Suppress": "recommend_suppress",
                    "Not Relevant": "not_relevant",
                    "Date": "date_updated",
                    "Domain Source": "domain_source",
                }
            )
            .with_columns(pl.lit(domain).alias("competency_domain"))
        )
        rating_frames.append(cleaned)

    ratings = pl.concat(rating_frames) if rating_frames else pl.DataFrame()

    # Keep only ratings whose occupation exists in Occupation Data.
    valid_codes = occ.select("onetsoc_code")
    ratings = ratings.join(valid_codes, on="onetsoc_code", how="inner")

    # Compute exact human-rater Standard Error noise floor by scale and domain.
    se_summary: dict[str, Any] = {}
    for scale in ("LV", "IM"):
        sub = ratings.filter((pl.col("scale_id") == scale) & pl.col("standard_error").is_not_null())
        if sub.is_empty():
            continue
        se_vals = sub["standard_error"]
        val_vals = sub["data_value"]
        mean_se = _as_float(se_vals.mean())
        median_se = _as_float(se_vals.median())
        p90_se = _as_float(se_vals.quantile(0.90))
        raw_std = val_vals.std()
        std_val = 0.0 if raw_std is None else _as_float(raw_std)
        se_summary[scale] = {
            "rows_with_se": sub.height,
            "mean_standard_error": round(mean_se, 4),
            "median_standard_error": round(median_se, 4),
            "p90_standard_error": round(p90_se, 4),
            "target_std": round(std_val, 4),
            "unique_elements": int(sub["element_id"].n_unique()),
            "unique_occupations": int(sub["onetsoc_code"].n_unique()),
        }

    stats = {
        "occupations_raw": occ_raw.height,
        "occupations_clean": occ.height,
        "broad_groups": int(occ["onet_broad_group"].n_unique()),
        "alternate_titles": job_titles.height,
        "task_statements": tasks.height,
        "tasks_to_dwas": tasks_to_dwas.height,
        "job_zones": job_zones.height,
        "software_skills": software_skills.height,
        "ratings_raw": raw_rating_rows,
        "ratings_clean": ratings.height,
        "ratings_dropped_recommend_suppress": dropped_suppressed,
        "ratings_dropped_not_relevant": dropped_not_relevant,
        "ratings_dropped_null_value": dropped_null_value,
        "human_rater_se_floor": se_summary,
    }
    tables = {
        "onet_occupations": occ,
        "onet_job_titles": job_titles,
        "onet_tasks": tasks,
        "onet_tasks_to_dwas": tasks_to_dwas,
        "onet_job_zones": job_zones,
        "onet_software_skills": software_skills,
        "onet_ratings": ratings,
    }
    return tables, stats


def load_esco_tables(esco_dir: Path) -> tuple[dict[str, pl.DataFrame], dict[str, Any]]:
    """Load and filter ESCO v1.1.1 CSV tables and audit occupation-to-skill lexical overlap."""
    occ_raw = pl.read_csv(
        esco_dir / "occupations_en.csv",
        schema_overrides={"iscoGroup": pl.String, "code": pl.String},
    )
    occ_non_deprecated = occ_raw.filter(pl.col("status").fill_null("") != "deprecated")
    occ = (
        occ_non_deprecated.filter(
            pl.col("description").is_not_null() & (pl.col("description").str.strip_chars() != "")
        )
        .select(
            pl.col("conceptUri").str.strip_chars().alias("esco_uri"),
            pl.col("preferredLabel").str.strip_chars().alias("preferred_label"),
            pl.col("altLabels").fill_null("").alias("alt_labels"),
            pl.col("description").str.strip_chars().alias("description"),
            pl.col("iscoGroup").str.strip_chars().alias("isco_group"),
            pl.col("code").str.strip_chars().alias("esco_code"),
            pl.col("status").fill_null("").alias("status"),
        )
        .with_columns(
            pl.col("isco_group").str.slice(0, 3).alias("isco_minor_group"),
            pl.col("isco_group").str.slice(0, 1).alias("isco_major_group"),
        )
        .unique(subset=["esco_uri"], keep="first")
    )

    skills_raw = pl.read_csv(esco_dir / "skills_en.csv")
    skills_non_deprecated = skills_raw.filter(pl.col("status").fill_null("") != "deprecated")
    skills = (
        skills_non_deprecated.filter(
            pl.col("description").is_not_null() & (pl.col("description").str.strip_chars() != "")
        )
        .select(
            pl.col("conceptUri").str.strip_chars().alias("skill_uri"),
            pl.col("preferredLabel").str.strip_chars().alias("preferred_label"),
            pl.col("altLabels").fill_null("").alias("alt_labels"),
            pl.col("skillType").fill_null("").alias("skill_type"),
            pl.col("reuseLevel").fill_null("").alias("reuse_level"),
            pl.col("description").str.strip_chars().alias("description"),
            pl.col("status").fill_null("").alias("status"),
        )
        .unique(subset=["skill_uri"], keep="first")
    )

    rel_raw = pl.read_csv(esco_dir / "occupationSkillRelations.csv").select(
        pl.col("occupationUri").str.strip_chars().alias("esco_uri"),
        pl.col("skillUri").str.strip_chars().alias("skill_uri"),
        pl.col("relationType").str.strip_chars().alias("relation_type"),
        pl.col("skillType").fill_null("").str.strip_chars().alias("skill_type"),
    )
    rel = (
        rel_raw.join(occ.select("esco_uri"), on="esco_uri", how="inner")
        .join(skills.select("skill_uri"), on="skill_uri", how="inner")
        .unique(subset=["esco_uri", "skill_uri", "relation_type"])
    )

    skill_rel_raw = pl.read_csv(esco_dir / "skillSkillRelations.csv").select(
        pl.col("originalSkillUri").str.strip_chars().alias("original_skill_uri"),
        pl.col("relatedSkillUri").str.strip_chars().alias("related_skill_uri"),
        pl.col("relationType").str.strip_chars().alias("relation_type"),
        pl.col("originalSkillType").fill_null("").alias("original_skill_type"),
        pl.col("relatedSkillType").fill_null("").alias("related_skill_type"),
    )
    skill_rel = (
        skill_rel_raw.join(
            skills.select(pl.col("skill_uri").alias("original_skill_uri")),
            on="original_skill_uri",
            how="inner",
        )
        .join(
            skills.select(pl.col("skill_uri").alias("related_skill_uri")),
            on="related_skill_uri",
            how="inner",
        )
        .unique(subset=["original_skill_uri", "related_skill_uri", "relation_type"])
    )

    isco_groups = pl.read_csv(
        esco_dir / "ISCOGroups_en.csv",
        schema_overrides={"code": pl.String},
    ).select(
        pl.col("conceptUri").str.strip_chars().alias("isco_uri"),
        pl.col("code").str.strip_chars().alias("isco_code"),
        pl.col("preferredLabel").str.strip_chars().alias("preferred_label"),
        pl.col("description").fill_null("").alias("description"),
    )

    skill_groups = pl.read_csv(
        esco_dir / "skillGroups_en.csv",
        schema_overrides={"code": pl.String},
    ).select(
        pl.col("conceptUri").str.strip_chars().alias("skill_group_uri"),
        pl.col("code").fill_null("").str.strip_chars().alias("code"),
        pl.col("preferredLabel").str.strip_chars().alias("preferred_label"),
        pl.col("description").fill_null("").alias("description"),
    )

    broader_skill = pl.read_csv(esco_dir / "broaderRelationsSkillPillar.csv").select(
        pl.col("conceptType").alias("concept_type"),
        pl.col("conceptUri").str.strip_chars().alias("concept_uri"),
        pl.col("broaderType").alias("broader_type"),
        pl.col("broaderUri").str.strip_chars().alias("broader_uri"),
    )

    # Audit lexical overlap between ESCO occupation text and linked skill labels.
    occ_text_map = {
        str(r["esco_uri"]): f"{r['preferred_label']} {r['description']}"
        for r in occ.select(["esco_uri", "preferred_label", "description"]).iter_rows(named=True)
    }
    skill_label_map = {
        str(r["skill_uri"]): str(r["preferred_label"])
        for r in skills.select(["skill_uri", "preferred_label"]).iter_rows(named=True)
    }
    overlap_by_type: dict[str, list[float]] = {"essential": [], "optional": []}
    for row in rel.select(["esco_uri", "skill_uri", "relation_type"]).iter_rows(named=True):
        rtype = str(row["relation_type"])
        if rtype not in overlap_by_type:
            continue
        score = compute_token_containment(
            skill_label_map.get(str(row["skill_uri"])),
            occ_text_map.get(str(row["esco_uri"])),
        )
        overlap_by_type[rtype].append(score)

    lexical_audit: dict[str, Any] = {}
    for rtype, scores in overlap_by_type.items():
        if not scores:
            continue
        exact_full = sum(1 for s in scores if s >= 1.0)
        partial_half = sum(1 for s in scores if s >= 0.5)
        zero_overlap = sum(1 for s in scores if s == 0.0)
        lexical_audit[rtype] = {
            "pairs": len(scores),
            "mean_token_containment": round(sum(scores) / len(scores), 4),
            "exact_label_token_match_rate": round(exact_full / len(scores), 4),
            "half_or_more_token_match_rate": round(partial_half / len(scores), 4),
            "zero_token_overlap_rate": round(zero_overlap / len(scores), 4),
        }

    # Check exact normalized occupation description duplicates before splitting.
    dup_desc = (
        occ.with_columns(
            pl.col("description")
            .map_elements(normalize_text, return_dtype=pl.String)
            .alias("_norm_desc")
        )
        .group_by("_norm_desc")
        .len()
        .filter(pl.col("len") > 1)
    )

    stats = {
        "occupations_raw": occ_raw.height,
        "occupations_dropped_deprecated": occ_raw.height - occ_non_deprecated.height,
        "occupations_dropped_missing_description": occ_non_deprecated.height - occ.height,
        "occupations_clean": occ.height,
        "isco_minor_groups": int(occ["isco_minor_group"].n_unique()),
        "duplicate_normalized_descriptions": dup_desc.height,
        "skills_raw": skills_raw.height,
        "skills_dropped_deprecated": skills_raw.height - skills_non_deprecated.height,
        "skills_dropped_missing_description": skills_non_deprecated.height - skills.height,
        "skills_clean": skills.height,
        "occ_skill_relations_raw": rel_raw.height,
        "occ_skill_relations_clean": rel.height,
        "occ_skill_relations_dropped_orphan": rel_raw.height - rel.height,
        "essential_links": rel.filter(pl.col("relation_type") == "essential").height,
        "optional_links": rel.filter(pl.col("relation_type") == "optional").height,
        "skill_skill_relations_clean": skill_rel.height,
        "lexical_overlap_audit": lexical_audit,
    }
    tables = {
        "esco_occupations": occ,
        "esco_skills": skills,
        "esco_occ_skill_relations": rel,
        "esco_skill_skill_relations": skill_rel,
        "esco_isco_groups": isco_groups,
        "esco_skill_groups": skill_groups,
        "esco_broader_skill_relations": broader_skill,
    }
    return tables, stats


def load_skillspan_esco(
    skillspan_dir: Path,
    esco_skills: pl.DataFrame,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Load untouched SkillSpan-ESCO benchmarks and audit label alignment to ESCO v1.1.1."""
    label_to_uri: dict[str, str] = {}
    for row in esco_skills.select(["preferred_label", "skill_uri"]).iter_rows(named=True):
        label_to_uri[str(row["preferred_label"]).strip().lower()] = str(row["skill_uri"])

    subset_specs = (
        ("tech", "val", "tech_validation_annotations.csv", True),
        ("tech", "test", "tech_test_annotations.csv", True),
        ("house", "val", "house_validation_annotations.csv", True),
        ("house", "test", "house_test_annotations.csv", True),
        ("techwolf", "test", "techwolf_test_annotations.csv", False),
    )

    frames: list[pl.DataFrame] = []
    subset_stats: dict[str, Any] = {}

    for subset, split_name, filename, has_span in subset_specs:
        raw = pl.read_csv(skillspan_dir / filename)
        if has_span:
            df = raw.select(
                pl.lit(subset).alias("subset"),
                pl.lit(split_name).alias("upstream_split"),
                pl.col("sentence").cast(pl.String).fill_null("").alias("sentence"),
                pl.col("span").cast(pl.String).fill_null("").alias("span"),
                pl.col("sub_span").cast(pl.String).fill_null("").alias("sub_span"),
                pl.col("label").cast(pl.String).fill_null("").str.strip_chars().alias("raw_label"),
            )
        else:
            df = raw.select(
                pl.lit(subset).alias("subset"),
                pl.lit(split_name).alias("upstream_split"),
                pl.col("sentence").cast(pl.String).fill_null("").alias("sentence"),
                pl.lit("").alias("span"),
                pl.lit("").alias("sub_span"),
                pl.col("label").cast(pl.String).fill_null("").str.strip_chars().alias("raw_label"),
            )

        df = df.with_columns(
            (~pl.col("raw_label").is_in(list(_SKILLSPAN_NON_ESCO_LABELS))).alias("has_esco_label"),
            pl.col("raw_label")
            .str.to_lowercase()
            .map_elements(lambda lbl: label_to_uri.get(lbl), return_dtype=pl.String)
            .alias("matched_skill_uri"),
        )
        frames.append(df)

        with_esco = df.filter(pl.col("has_esco_label"))
        matched = with_esco.filter(pl.col("matched_skill_uri").is_not_null())
        unmatched_labels = sorted(
            with_esco.filter(pl.col("matched_skill_uri").is_null())["raw_label"].unique().to_list()
        )
        subset_stats[f"{subset}_{split_name}"] = {
            "total_rows": df.height,
            "unique_sentences": int(df["sentence"].n_unique()),
            "rows_with_esco_label": with_esco.height,
            "matched_to_esco_v1_1_1": matched.height,
            "match_rate": round(matched.height / max(with_esco.height, 1), 4),
            "unmatched_unique_labels": len(unmatched_labels),
            "unmatched_sample": unmatched_labels[:10],
        }

    combined = pl.concat(frames)
    return combined, subset_stats


def build_milestone1(repo_root: Path, seed: int = 42) -> dict[str, Any]:
    """Build DuckDB, Parquet tables, leakage-free splits, and Milestone 1 diagnostics."""
    raw_root = repo_root / "data" / "raw"
    processed_root = repo_root / "data" / "processed"
    manifests_root = repo_root / "data" / "manifests"
    processed_root.mkdir(parents=True, exist_ok=True)
    manifests_root.mkdir(parents=True, exist_ok=True)

    onet_dir = find_onet_dir(raw_root)
    esco_dir = raw_root / "esco" / "v1.1.1"
    crosswalk_path = raw_root / "crosswalk" / "esco_onet_occupations_crosswalk.csv"
    skillspan_dir = raw_root / "skillspan_esco"

    onet_tables, onet_stats = load_onet_tables(onet_dir)
    esco_tables, esco_stats = load_esco_tables(esco_dir)
    crosswalk_raw = parse_crosswalk_csv(crosswalk_path)

    # Audit crosswalk join coverage against cleaned O*NET and ESCO tables.
    esco_uris = esco_tables["esco_occupations"].select("esco_uri")
    onet_codes = onet_tables["onet_occupations"].select("onetsoc_code")
    crosswalk_matched = crosswalk_raw.join(esco_uris, on="esco_uri", how="inner").join(
        onet_codes, on="onetsoc_code", how="inner"
    )
    match_type_counts = {
        str(r["match_type"]): int(r["len"])
        for r in crosswalk_matched.group_by("match_type").len().iter_rows(named=True)
    }
    crosswalk_stats = {
        "rows_raw": crosswalk_raw.height,
        "rows_matched_both": crosswalk_matched.height,
        "esco_occupations_linked": int(crosswalk_matched["esco_uri"].n_unique()),
        "esco_coverage_rate": round(
            crosswalk_matched["esco_uri"].n_unique()
            / max(esco_tables["esco_occupations"].height, 1),
            4,
        ),
        "onet_occupations_linked": int(crosswalk_matched["onetsoc_code"].n_unique()),
        "onet_coverage_rate": round(
            crosswalk_matched["onetsoc_code"].n_unique()
            / max(onet_tables["onet_occupations"].height, 1),
            4,
        ),
        "match_type_counts": match_type_counts,
    }

    skillspan_df, skillspan_stats = load_skillspan_esco(
        skillspan_dir=skillspan_dir,
        esco_skills=esco_tables["esco_skills"],
    )

    # Generate standalone group splits and crosswalk-aligned joint splits.
    esco_standalone = assign_group_splits(
        esco_tables["esco_occupations"].select(["esco_uri", "isco_minor_group", "preferred_label"]),
        id_col="esco_uri",
        group_col="isco_minor_group",
        seed=seed,
    )
    onet_standalone = assign_group_splits(
        onet_tables["onet_occupations"].select(["onetsoc_code", "onet_broad_group", "title"]),
        id_col="onetsoc_code",
        group_col="onet_broad_group",
        seed=seed,
    )
    esco_standalone_audit = verify_zero_leakage(
        esco_standalone,
        id_col="esco_uri",
        group_col="isco_minor_group",
        text_cols=("preferred_label",),
    )
    onet_standalone_audit = verify_zero_leakage(
        onet_standalone,
        id_col="onetsoc_code",
        group_col="onet_broad_group",
        text_cols=("title",),
    )

    joint_result = assign_crosswalk_aligned_splits(
        esco_df=esco_tables["esco_occupations"].select(
            ["esco_uri", "isco_minor_group", "preferred_label"]
        ),
        onet_df=onet_tables["onet_occupations"].select(
            ["onetsoc_code", "onet_broad_group", "title"]
        ),
        crosswalk_df=crosswalk_matched,
        seed=seed,
    )
    esco_joint_audit = verify_zero_leakage(
        joint_result.esco_splits,
        id_col="esco_uri",
        group_col="isco_minor_group",
        text_cols=("preferred_label",),
    )
    onet_joint_audit = verify_zero_leakage(
        joint_result.onet_splits,
        id_col="onetsoc_code",
        group_col="onet_broad_group",
        text_cols=("title",),
    )

    all_tables: dict[str, pl.DataFrame] = {
        **onet_tables,
        **esco_tables,
        "crosswalk_esco_onet_raw": crosswalk_raw,
        "crosswalk_esco_onet": crosswalk_matched,
        "skillspan_esco_eval": skillspan_df,
        "splits_esco_standalone": esco_standalone,
        "splits_onet_standalone": onet_standalone,
        "splits_esco_joint": joint_result.esco_splits,
        "splits_onet_joint": joint_result.onet_splits,
    }

    # Write Parquet files and materialize into DuckDB with referential integrity checks.
    parquet_dir = processed_root / "parquet"
    parquet_dir.mkdir(parents=True, exist_ok=True)
    db_path = processed_root / "rumpun.duckdb"
    if db_path.exists():
        db_path.unlink()

    con = duckdb.connect(str(db_path))
    try:
        for name, frame in all_tables.items():
            pq_path = parquet_dir / f"{name}.parquet"
            frame.write_parquet(pq_path)
            con.execute(
                f"CREATE TABLE {name} AS SELECT * FROM read_parquet('{pq_path.as_posix()}')"
            )

        # Automated DuckDB SQL referential integrity assertions.
        orphan_checks = {
            "esco_rel_missing_occ": (
                "SELECT COUNT(*) FROM esco_occ_skill_relations r "
                "LEFT JOIN esco_occupations o USING (esco_uri) WHERE o.esco_uri IS NULL"
            ),
            "esco_rel_missing_skill": (
                "SELECT COUNT(*) FROM esco_occ_skill_relations r "
                "LEFT JOIN esco_skills s USING (skill_uri) WHERE s.skill_uri IS NULL"
            ),
            "onet_ratings_missing_occ": (
                "SELECT COUNT(*) FROM onet_ratings r "
                "LEFT JOIN onet_occupations o USING (onetsoc_code) WHERE o.onetsoc_code IS NULL"
            ),
            "crosswalk_missing_esco": (
                "SELECT COUNT(*) FROM crosswalk_esco_onet c "
                "LEFT JOIN esco_occupations o USING (esco_uri) WHERE o.esco_uri IS NULL"
            ),
            "crosswalk_missing_onet": (
                "SELECT COUNT(*) FROM crosswalk_esco_onet c "
                "LEFT JOIN onet_occupations o USING (onetsoc_code) WHERE o.onetsoc_code IS NULL"
            ),
        }
        integrity_results: dict[str, int] = {}
        for check_name, sql in orphan_checks.items():
            row = con.execute(sql).fetchone()
            count = int(row[0]) if row is not None else -1
            integrity_results[check_name] = count
            if count != 0:
                raise AssertionError(f"Referential integrity check {check_name} failed: {count}")
    finally:
        con.close()

    diagnostics = {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": seed,
        "duckdb_path": "data/processed/rumpun.duckdb",
        "table_row_counts": {name: frame.height for name, frame in all_tables.items()},
        "integrity_checks": integrity_results,
        "onet": onet_stats,
        "esco": esco_stats,
        "crosswalk": crosswalk_stats,
        "skillspan_esco": skillspan_stats,
        "splits": {
            "esco_standalone": esco_standalone_audit,
            "onet_standalone": onet_standalone_audit,
            "esco_joint": esco_joint_audit,
            "onet_joint": onet_joint_audit,
            "joint_crosswalk_diagnostics": joint_result.diagnostics,
        },
    }

    diag_json = manifests_root / "milestone1_diagnostics.json"
    diag_json.write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")

    diag_md = manifests_root / "milestone1_diagnostics.md"
    diag_md.write_text(_render_diagnostics_markdown(diagnostics), encoding="utf-8")
    return diagnostics


def _render_diagnostics_markdown(d: dict[str, Any]) -> str:
    onet = d["onet"]
    esco = d["esco"]
    cw = d["crosswalk"]
    ss = d["skillspan_esco"]
    sp = d["splits"]
    jd = sp["joint_crosswalk_diagnostics"]

    lines = [
        "# Milestone 1 Diagnostic Audit",
        "",
        f"Generated UTC: `{d['generated_utc']}` (seed `{d['seed']}`).",
        "All DuckDB referential-integrity orphan checks returned `0`.",
        "",
        "## 1. O*NET 31.0 Summary and Human-Rater Noise Floor",
        "",
        f"- Clean occupations: `{onet['occupations_clean']:,}` across "
        f"`{onet['broad_groups']:,}` SOC broad groups.",
        f"- Real-world alternate job titles: `{onet['alternate_titles']:,}`; "
        f"task statements: `{onet['task_statements']:,}`; "
        f"software skills: `{onet['software_skills']:,}`.",
        f"- Ratings retained: `{onet['ratings_clean']:,}` of `{onet['ratings_raw']:,}` "
        f"(dropped `{onet['ratings_dropped_recommend_suppress']:,}` suppressed, "
        f"`{onet['ratings_dropped_not_relevant']:,}` not relevant).",
        "",
        "| Scale | Rows with SE | Mean SE (noise floor) | Median SE | P90 SE | Target Std |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for scale, info in onet["human_rater_se_floor"].items():
        lines.append(
            f"| `{scale}` | {info['rows_with_se']:,} | {info['mean_standard_error']:.4f} | "
            f"{info['median_standard_error']:.4f} | {info['p90_standard_error']:.4f} | "
            f"{info['target_std']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 2. ESCO v1.1.1 Summary and Lexical-Overlap Audit",
            "",
            f"- Clean occupations: `{esco['occupations_clean']:,}` across "
            f"`{esco['isco_minor_groups']:,}` ISCO-08 minor groups.",
            f"- Clean skills: `{esco['skills_clean']:,}`; "
            f"occupation-skill links: `{esco['occ_skill_relations_clean']:,}` "
            f"(`{esco['essential_links']:,}` essential, `{esco['optional_links']:,}` optional).",
            "",
            "| Link Type | Pairs | Mean Token Containment | Exact All-Token Match | "
            ">=50% Token Match | Zero Token Overlap |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for rtype, info in esco["lexical_overlap_audit"].items():
        lines.append(
            f"| `{rtype}` | {info['pairs']:,} | {info['mean_token_containment']:.4f} | "
            f"{info['exact_label_token_match_rate']:.2%} | "
            f"{info['half_or_more_token_match_rate']:.2%} | "
            f"{info['zero_token_overlap_rate']:.2%} |"
        )

    lines.extend(
        [
            "",
            "## 3. Official ESCO-O*NET Crosswalk Coverage",
            "",
            f"- Matched crosswalk links: `{cw['rows_matched_both']:,}` of "
            f"`{cw['rows_raw']:,}` raw rows.",
            f"- ESCO occupation coverage: `{cw['esco_occupations_linked']:,}` "
            f"(`{cw['esco_coverage_rate']:.2%}`).",
            f"- O*NET occupation coverage: `{cw['onet_occupations_linked']:,}` "
            f"(`{cw['onet_coverage_rate']:.2%}`).",
            f"- Match types: `{cw['match_type_counts']}`.",
            "",
            "## 4. Outside Judge Alignment (`SkillSpan-ESCO` vs ESCO v1.1.1)",
            "",
            "| Subset | Rows | Sentences | Rows with ESCO Label | Matched to v1.1.1 | Match Rate |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for subset_key, info in ss.items():
        lines.append(
            f"| `{subset_key}` | {info['total_rows']:,} | {info['unique_sentences']:,} | "
            f"{info['rows_with_esco_label']:,} | {info['matched_to_esco_v1_1_1']:,} | "
            f"{info['match_rate']:.2%} |"
        )

    lines.extend(
        [
            "",
            "## 5. Leakage-Free Splits and Crosswalk Graph Structure",
            "",
            f"- ESCO standalone split (3-digit ISCO minor groups): "
            f"`{sp['esco_standalone']['split_sizes']}` "
            f"(hash `{sp['esco_standalone']['split_sha256'][:12]}`).",
            f"- O*NET standalone split (SOC broad groups): "
            f"`{sp['onet_standalone']['split_sizes']}` "
            f"(hash `{sp['onet_standalone']['split_sha256'][:12]}`).",
            f"- Joint crosswalk split strategy: `{jd['strategy']}`.",
            f"- Connected components: `{jd['num_connected_components']}` "
            f"(largest component holds `{jd['largest_component_esco_fraction']:.2%}` of ESCO "
            f"and `{jd['largest_component_onet_fraction']:.2%}` of O*NET).",
            f"- Joint ESCO split sizes: `{sp['esco_joint']['split_sizes']}`; "
            f"joint O*NET split sizes: `{sp['onet_joint']['split_sizes']}`.",
            f"- Crosswalk edges staying inside same split: `{jd['same_split_crosswalk_edges']:,}`; "
            f"crossing split boundary: `{jd['cross_split_crosswalk_edges']:,}` "
            f"(`{jd['cross_split_edge_rate']:.2%}`).",
            "",
        ]
    )
    return "\n".join(lines)
