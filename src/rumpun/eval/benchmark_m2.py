"""Milestone 2 reproducible baseline benchmark harness and report generator."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import polars as pl
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from rumpun.eval.metrics import (
    evaluate_classification,
    evaluate_dos_similarity,
    evaluate_proficiency,
    evaluate_retrieval_rankings,
    peak_rss_gib,
)
from rumpun.ingest.build_graph import compute_token_containment
from rumpun.models.encoders import JobBertEncoder, OnnxMultilingualEncoder, dense_retrieve
from rumpun.models.lexical import BM25Retriever, RetrievalOutput, TfidfRetriever
from rumpun.models.tabular import (
    fit_predict_essential_classifiers,
    fit_predict_per_skill_mean,
    fit_predict_per_skill_ridge_dense,
    fit_predict_per_skill_ridge_tfidf,
    fit_predict_proficiency_lgbm,
)


def _query_pl(con: duckdb.DuckDBPyConnection, sql: str) -> pl.DataFrame:
    """Execute a DuckDB query and return a Polars DataFrame without requiring pyarrow."""
    cur = con.execute(sql)
    desc = cur.description or []
    cols = [str(col[0]) for col in desc]
    rows = cur.fetchall()
    return pl.DataFrame(rows, schema=cols, orient="row")


def _cosine_matrix(emb: np.ndarray) -> np.ndarray:
    normed = normalize(emb.astype(np.float64), norm="l2", axis=1)
    return normed @ normed.T


def _build_esco_true_dos_matrix(
    occ_uris: list[str],
    rel_df: pl.DataFrame,
    skill_uris: list[str],
) -> np.ndarray:
    """Compute defined ground-truth ESCO DOS: weighted cosine (essential=1.0, optional=0.5)."""
    occ_idx = {u: i for i, u in enumerate(occ_uris)}
    skill_idx = {u: i for i, u in enumerate(skill_uris)}
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for r in rel_df.select(["esco_uri", "skill_uri", "relation_type"]).iter_rows(named=True):
        oi = occ_idx.get(str(r["esco_uri"]))
        si = skill_idx.get(str(r["skill_uri"]))
        if oi is None or si is None:
            continue
        w = 1.0 if r["relation_type"] == "essential" else 0.5
        rows.append(oi)
        cols.append(si)
        vals.append(w)
    mat = sparse.csr_matrix((vals, (rows, cols)), shape=(len(occ_uris), len(skill_uris)))
    mat = normalize(mat, norm="l2", axis=1)
    return (mat @ mat.T).toarray()


def _build_predicted_skill_dos_matrix(
    retrieval: RetrievalOutput,
    skill_uris: list[str],
    top_k: int = 50,
) -> np.ndarray:
    """Task-1 structural DOS baseline: cosine similarity over top-K predicted skill profiles."""
    skill_idx = {u: i for i, u in enumerate(skill_uris)}
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for oi, (ranked, scores) in enumerate(
        zip(retrieval.rankings, retrieval.top_scores, strict=True)
    ):
        for uri, sc in zip(ranked[:top_k], scores[:top_k], strict=True):
            if sc <= 0.0:
                continue
            si = skill_idx.get(uri)
            if si is not None:
                rows.append(oi)
                cols.append(si)
                vals.append(float(sc))
    mat = sparse.csr_matrix((vals, (rows, cols)), shape=(len(retrieval.rankings), len(skill_uris)))
    mat = normalize(mat, norm="l2", axis=1)
    return (mat @ mat.T).toarray()


def _build_onet_true_dos_matrix(
    occ_codes: list[str],
    ratings_df: pl.DataFrame,
) -> np.ndarray:
    """Compute defined ground-truth O*NET DOS: cosine over standardized IM * LV vectors."""
    sub = ratings_df.filter(
        pl.col("onetsoc_code").is_in(occ_codes) & pl.col("scale_id").is_in(["IM", "LV"])
    )
    piv = (
        sub.pivot(
            on="scale_id",
            index=["onetsoc_code", "element_id"],
            values="data_value",
            aggregate_function="first",
        )
        .filter(pl.col("IM").is_not_null() & pl.col("LV").is_not_null())
        .with_columns((pl.col("IM") * pl.col("LV")).alias("im_lv"))
    )
    elements = sorted(piv["element_id"].unique().to_list())
    occ_idx = {c: i for i, c in enumerate(occ_codes)}
    el_idx = {e: i for i, e in enumerate(elements)}
    mat = np.zeros((len(occ_codes), len(elements)), dtype=np.float64)
    for r in piv.select(["onetsoc_code", "element_id", "im_lv"]).iter_rows(named=True):
        mat[occ_idx[str(r["onetsoc_code"])], el_idx[str(r["element_id"])]] = float(r["im_lv"])

    # Standardize each element column across the evaluated occupations (zero mean, unit std).
    col_mean = mat.mean(axis=0, keepdims=True)
    col_std = mat.std(axis=0, keepdims=True)
    col_std = np.where(col_std > 1e-9, col_std, 1.0)
    z_mat = (mat - col_mean) / col_std
    return _cosine_matrix(z_mat)


def _group_skillspan_queries(
    ss_df: pl.DataFrame,
    subset: str,
    upstream_split: str,
    mode: str = "sentence",
) -> tuple[list[str], list[dict[str, float]]]:
    """Group untouched SkillSpan-ESCO gold labels by unique sentence or span."""
    sub = ss_df.filter(
        (pl.col("subset") == subset)
        & (pl.col("upstream_split") == upstream_split)
        & pl.col("matched_skill_uri").is_not_null()
    )
    grouped: dict[str, dict[str, float]] = defaultdict(dict)
    for r in sub.select(["sentence", "span", "matched_skill_uri"]).iter_rows(named=True):
        key_text = (
            str(r["span"]).strip()
            if mode == "span" and str(r["span"]).strip()
            else str(r["sentence"]).strip()
        )
        if not key_text:
            continue
        grouped[key_text][str(r["matched_skill_uri"])] = 1.0
    queries = list(grouped.keys())
    golds = [grouped[q] for q in queries]
    return queries, golds


def run_milestone2_benchmark(
    repo_root: Path,
    max_threads: int = 3,
    seed: int = 42,
    include_jobbert_v3: bool = True,
) -> dict[str, Any]:
    """Run the full Milestone 2 baseline ladder on internal val splits and SkillSpan-ESCO."""
    t_total = time.perf_counter()
    db_path = repo_root / "data" / "processed" / "rumpun.duckdb"
    cache_dir = repo_root / "data" / "processed" / "embeddings"
    manifests_dir = repo_root / "data" / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    if not db_path.exists():
        raise FileNotFoundError(f"DuckDB database not found at {db_path}. Run Milestone 1 first.")

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        esco_occ = _query_pl(
            con,
            """
            SELECT o.esco_uri, o.preferred_label, o.description, o.isco_minor_group, s.split
            FROM esco_occupations o
            JOIN splits_esco_standalone s USING (esco_uri)
            ORDER BY o.esco_uri
            """,
        )
        esco_skills = _query_pl(
            con,
            """
            SELECT skill_uri, preferred_label, description, skill_type, reuse_level
            FROM esco_skills
            ORDER BY skill_uri
            """,
        )
        esco_rel = _query_pl(
            con,
            "SELECT esco_uri, skill_uri, relation_type FROM esco_occ_skill_relations",
        )
        skillspan = _query_pl(con, "SELECT * FROM skillspan_esco_eval")

        onet_occ = _query_pl(
            con,
            """
            SELECT o.onetsoc_code, o.title, o.description, o.onet_broad_group, s.split,
                   COALESCE(jz.job_zone, 0) AS job_zone,
                   COALESCE(t.task_count, 0) AS task_count,
                   COALESCE(d.dwa_count, 0) AS dwa_count,
                   COALESCE(sw.software_count, 0) AS software_count,
                   COALESCE(t.task_concat, '') AS task_concat
            FROM onet_occupations o
            JOIN splits_onet_standalone s USING (onetsoc_code)
            LEFT JOIN onet_job_zones jz USING (onetsoc_code)
            LEFT JOIN (
                SELECT onetsoc_code, COUNT(*) AS task_count,
                       STRING_AGG(task, ' ') AS task_concat
                FROM onet_tasks GROUP BY onetsoc_code
            ) t USING (onetsoc_code)
            LEFT JOIN (
                SELECT onetsoc_code, COUNT(DISTINCT dwa_id) AS dwa_count
                FROM onet_tasks_to_dwas GROUP BY onetsoc_code
            ) d USING (onetsoc_code)
            LEFT JOIN (
                SELECT onetsoc_code, COUNT(*) AS software_count
                FROM onet_software_skills GROUP BY onetsoc_code
            ) sw USING (onetsoc_code)
            ORDER BY o.onetsoc_code
            """,
        )
        onet_ratings = _query_pl(con, "SELECT * FROM onet_ratings")
    finally:
        con.close()

    # Prepare ESCO corpus & val queries.
    skill_uris = esco_skills["skill_uri"].to_list()
    skill_labels = esco_skills["preferred_label"].to_list()
    skill_full_texts = [
        f"{lbl}: {desc}"
        for lbl, desc in zip(
            esco_skills["preferred_label"].to_list(),
            esco_skills["description"].to_list(),
            strict=True,
        )
    ]

    esco_val = esco_occ.filter(pl.col("split") == "val")
    esco_val_uris = esco_val["esco_uri"].to_list()
    esco_val_titles = esco_val["preferred_label"].to_list()
    esco_val_texts = [
        f"{lbl}. {desc}"
        for lbl, desc in zip(
            esco_val["preferred_label"].to_list(),
            esco_val["description"].to_list(),
            strict=True,
        )
    ]
    esco_val_groups = esco_val["isco_minor_group"].to_list()

    # Graded gold map for ESCO val retrieval (essential=1.0, optional=0.5).
    esco_gold_by_occ: dict[str, dict[str, float]] = defaultdict(dict)
    for r in esco_rel.iter_rows(named=True):
        esco_gold_by_occ[str(r["esco_uri"])][str(r["skill_uri"])] = (
            1.0 if r["relation_type"] == "essential" else 0.5
        )
    esco_val_golds = [esco_gold_by_occ.get(u, {}) for u in esco_val_uris]

    # Prepare untouched SkillSpan-ESCO outside-judge slices.
    ss_slices: dict[str, tuple[list[str], list[dict[str, float]]]] = {
        "tech_test_span": _group_skillspan_queries(skillspan, "tech", "test", mode="span"),
        "house_test_span": _group_skillspan_queries(skillspan, "house", "test", mode="span"),
        "tech_test_sentence": _group_skillspan_queries(skillspan, "tech", "test", mode="sentence"),
        "house_test_sentence": _group_skillspan_queries(
            skillspan, "house", "test", mode="sentence"
        ),
        "techwolf_test_sentence": _group_skillspan_queries(
            skillspan, "techwolf", "test", mode="sentence"
        ),
    }

    # --- 1. Lexical Baselines (BM25 + TF-IDF) ---
    retrieval_esco_val: dict[str, Any] = {}
    retrieval_skillspan: dict[str, dict[str, Any]] = {k: {} for k in ss_slices}

    bm25 = BM25Retriever().fit(skill_uris, skill_full_texts)
    tfidf = TfidfRetriever().fit(skill_uris, skill_full_texts)

    bm25_esco_out = bm25.retrieve(esco_val_texts, top_k=100)
    tfidf_esco_out = tfidf.retrieve(esco_val_texts, top_k=100)

    for name, out in (("bm25", bm25_esco_out), ("tfidf", tfidf_esco_out)):
        retrieval_esco_val[name] = {
            "metrics": evaluate_retrieval_rankings(
                out.rankings, esco_val_golds, n_boot=500, seed=seed
            ),
            "latency_p50_ms": out.latency_p50_ms,
            "latency_p95_ms": out.latency_p95_ms,
        }

    for slice_name, (queries, golds) in ss_slices.items():
        for name, retr in (("bm25", bm25), ("tfidf", tfidf)):
            out = retr.retrieve(queries, top_k=100)
            retrieval_skillspan[slice_name][name] = {
                "metrics": evaluate_retrieval_rankings(out.rankings, golds, n_boot=500, seed=seed),
                "latency_p50_ms": out.latency_p50_ms,
                "latency_p95_ms": out.latency_p95_ms,
            }

    # --- 2. Generic Multilingual ONNX Encoder (intfloat/multilingual-e5-small) ---
    e5 = OnnxMultilingualEncoder(
        model_id="intfloat/multilingual-e5-small",
        max_length=128,
        max_threads=max_threads,
        cache_dir=cache_dir,
    )
    e5_skills = e5.encode(skill_full_texts, role="passage", batch_size=64)
    esco_all_texts = [
        f"{lbl}. {desc}"
        for lbl, desc in zip(
            esco_occ["preferred_label"].to_list(),
            esco_occ["description"].to_list(),
            strict=True,
        )
    ]
    e5_esco_all = e5.encode(esco_all_texts, role="query", batch_size=64)
    val_mask = (esco_occ["split"] == "val").to_numpy()
    e5_esco_val_emb = e5_esco_all.embeddings[val_mask]
    e5_esco_out = dense_retrieve(
        e5_esco_val_emb,
        e5_skills.embeddings,
        skill_uris,
        top_k=100,
        encode_p50_ms=e5_esco_all.per_item_p50_ms,
        encode_p95_ms=e5_esco_all.per_item_p95_ms,
    )
    retrieval_esco_val["e5_small_onnx"] = {
        "metrics": evaluate_retrieval_rankings(
            e5_esco_out.rankings, esco_val_golds, n_boot=500, seed=seed
        ),
        "latency_p50_ms": e5_esco_out.latency_p50_ms,
        "latency_p95_ms": e5_esco_out.latency_p95_ms,
    }

    for slice_name, (queries, golds) in ss_slices.items():
        q_enc = e5.encode(queries, role="query", batch_size=64)
        out = dense_retrieve(
            q_enc.embeddings,
            e5_skills.embeddings,
            skill_uris,
            top_k=100,
            encode_p50_ms=q_enc.per_item_p50_ms,
            encode_p95_ms=q_enc.per_item_p95_ms,
        )
        retrieval_skillspan[slice_name]["e5_small_onnx"] = {
            "metrics": evaluate_retrieval_rankings(out.rankings, golds, n_boot=500, seed=seed),
            "latency_p50_ms": out.latency_p50_ms,
            "latency_p95_ms": out.latency_p95_ms,
        }

    # Encode O*NET occupations with E5 before releasing ONNX session.
    onet_all_texts = [
        f"{title}. {desc}"
        for title, desc in zip(
            onet_occ["title"].to_list(),
            onet_occ["description"].to_list(),
            strict=True,
        )
    ]
    e5_onet_all = e5.encode(onet_all_texts, role="query", batch_size=64)
    e5.close()
    rss_after_e5 = round(peak_rss_gib(), 3)

    # --- 3. Published Domain HR Baselines (JobBERT-v2 and JobBERT-v3 on CPU) ---
    jobbert_models = ["TechWolf/JobBERT-v2"]
    if include_jobbert_v3:
        jobbert_models.append("TechWolf/JobBERT-v3")

    jobbert_esco_val_embs: dict[str, np.ndarray] = {}
    jobbert_onet_val_embs: dict[str, np.ndarray] = {}
    onet_val_titles = onet_occ.filter(pl.col("split") == "val")["title"].to_list()

    for model_id in jobbert_models:
        slug = "jobbert_v2" if "v2" in model_id else "jobbert_v3"
        jb = JobBertEncoder(model_id=model_id, max_threads=max_threads, cache_dir=cache_dir)
        # JobBERT positive branch expects ESCO skill labels; anchor expects job titles/text.
        jb_skills = jb.encode(skill_labels, text_key="positive", batch_size=64)
        jb_esco_title_enc = jb.encode(esco_val_titles, text_key="anchor", batch_size=64)
        jb_esco_full_enc = jb.encode(esco_val_texts, text_key="anchor", batch_size=64)
        jobbert_esco_val_embs[slug] = jb_esco_title_enc.embeddings

        for variant_name, enc in (
            (f"{slug}_title", jb_esco_title_enc),
            (f"{slug}_fulltext", jb_esco_full_enc),
        ):
            out = dense_retrieve(
                enc.embeddings,
                jb_skills.embeddings,
                skill_uris,
                top_k=100,
                encode_p50_ms=enc.per_item_p50_ms,
                encode_p95_ms=enc.per_item_p95_ms,
            )
            retrieval_esco_val[variant_name] = {
                "metrics": evaluate_retrieval_rankings(
                    out.rankings, esco_val_golds, n_boot=500, seed=seed
                ),
                "latency_p50_ms": out.latency_p50_ms,
                "latency_p95_ms": out.latency_p95_ms,
            }

        for slice_name, (queries, golds) in ss_slices.items():
            q_enc = jb.encode(queries, text_key="anchor", batch_size=64)
            out = dense_retrieve(
                q_enc.embeddings,
                jb_skills.embeddings,
                skill_uris,
                top_k=100,
                encode_p50_ms=q_enc.per_item_p50_ms,
                encode_p95_ms=q_enc.per_item_p95_ms,
            )
            retrieval_skillspan[slice_name][slug] = {
                "metrics": evaluate_retrieval_rankings(out.rankings, golds, n_boot=500, seed=seed),
                "latency_p50_ms": out.latency_p50_ms,
                "latency_p95_ms": out.latency_p95_ms,
            }

        jb_onet_enc = jb.encode(onet_val_titles, text_key="anchor", batch_size=64)
        jobbert_onet_val_embs[slug] = jb_onet_enc.embeddings
        jb.close()

    # --- 4. Task 2A: ESCO Essential vs Optional Classification & Calibration (val) ---
    occ_uri_to_idx = {u: i for i, u in enumerate(esco_occ["esco_uri"].to_list())}
    skill_uri_to_idx = {u: i for i, u in enumerate(skill_uris)}
    occ_split_map = dict(esco_occ.select(["esco_uri", "split"]).iter_rows())
    occ_text_map = dict(zip(esco_occ["esco_uri"].to_list(), esco_all_texts, strict=True))
    skill_meta_map = {
        str(r["skill_uri"]): (
            str(r["preferred_label"]),
            1.0 if r["skill_type"] == "knowledge" else 0.0,
            {
                "transversal": 0.0,
                "cross-sector": 1.0,
                "sector-specific": 2.0,
                "occupation-specific": 3.0,
            }.get(str(r["reuse_level"]), -1.0),
        )
        for r in esco_skills.select(
            ["skill_uri", "preferred_label", "skill_type", "reuse_level"]
        ).iter_rows(named=True)
    }

    # Compute skill training-set degree and essential rate ONLY on train split (zero leakage).
    train_skill_total: dict[str, int] = defaultdict(int)
    train_skill_ess: dict[str, int] = defaultdict(int)
    for r in esco_rel.iter_rows(named=True):
        if occ_split_map.get(str(r["esco_uri"])) == "train":
            su = str(r["skill_uri"])
            train_skill_total[su] += 1
            if r["relation_type"] == "essential":
                train_skill_ess[su] += 1

    def _build_esco_pair_features(split_target: str) -> tuple[np.ndarray, np.ndarray]:
        feats: list[list[float]] = []
        labels: list[int] = []
        for r in esco_rel.iter_rows(named=True):
            ou = str(r["esco_uri"])
            if occ_split_map.get(ou) != split_target:
                continue
            su = str(r["skill_uri"])
            oi = occ_uri_to_idx[ou]
            si = skill_uri_to_idx[su]
            cos = float(np.dot(e5_esco_all.embeddings[oi], e5_skills.embeddings[si]))
            s_lbl, is_know, reuse_code = skill_meta_map[su]
            lex = compute_token_containment(s_lbl, occ_text_map[ou])
            tr_tot = train_skill_total.get(su, 0)
            tr_rate = (train_skill_ess.get(su, 0) + 1.0) / (tr_tot + 2.0)
            feats.append([cos, lex, is_know, reuse_code, float(np.log1p(tr_tot)), tr_rate])
            labels.append(1 if r["relation_type"] == "essential" else 0)
        return np.array(feats, dtype=np.float32), np.array(labels, dtype=np.int64)

    x_ess_tr, y_ess_tr = _build_esco_pair_features("train")
    x_ess_val, y_ess_val = _build_esco_pair_features("val")
    lr_probs, lgb_probs = fit_predict_essential_classifiers(
        x_ess_tr, y_ess_tr, x_ess_val, max_threads=max_threads, seed=seed
    )
    esco_essential_val = {
        "logistic_e5_features": evaluate_classification(y_ess_val, lr_probs, n_boot=300, seed=seed),
        "lightgbm_e5_features": evaluate_classification(
            y_ess_val, lgb_probs, n_boot=300, seed=seed
        ),
    }

    # --- 5. Task 2B: O*NET Proficiency LV on Unseen SOC Broad Groups (val) ---
    onet_split_map = dict(onet_occ.select(["onetsoc_code", "split"]).iter_rows())
    onet_lv = onet_ratings.filter(pl.col("scale_id") == "LV").with_columns(
        pl.col("onetsoc_code")
        .map_elements(lambda c: onet_split_map.get(c, ""), return_dtype=pl.String)
        .alias("split")
    )
    lv_tr = onet_lv.filter(pl.col("split") == "train")
    lv_val = onet_lv.filter(pl.col("split") == "val")

    tr_occs = lv_tr["onetsoc_code"].to_list()
    tr_els = lv_tr["element_id"].to_list()
    tr_y = lv_tr["data_value"].to_numpy().astype(np.float64)

    val_occs = lv_val["onetsoc_code"].to_list()
    val_els = lv_val["element_id"].to_list()
    val_y = lv_val["data_value"].to_numpy().astype(np.float64)
    val_se = lv_val["standard_error"].to_list()

    onet_text_rich = {
        str(r["onetsoc_code"]): f"{r['title']}. {r['description']} {r['task_concat']}"
        for r in onet_occ.select(["onetsoc_code", "title", "description", "task_concat"]).iter_rows(
            named=True
        )
    }
    onet_meta_map = {
        str(r["onetsoc_code"]): [
            float(r["job_zone"]),
            float(np.log1p(r["task_count"])),
            float(np.log1p(r["dwa_count"])),
            float(np.log1p(r["software_count"])),
        ]
        for r in onet_occ.select(
            ["onetsoc_code", "job_zone", "task_count", "dwa_count", "software_count"]
        ).iter_rows(named=True)
    }
    onet_emb_map = {
        code: e5_onet_all.embeddings[i] for i, code in enumerate(onet_occ["onetsoc_code"].to_list())
    }
    tr_occ_set = set(tr_occs)
    val_occ_set = set(val_occs)

    pred_mean = fit_predict_per_skill_mean(tr_els, tr_y, val_els)
    pred_tfidf = fit_predict_per_skill_ridge_tfidf(
        {k: onet_text_rich[k] for k in tr_occ_set},
        {k: onet_text_rich[k] for k in val_occ_set},
        tr_occs,
        tr_els,
        tr_y,
        val_occs,
        val_els,
    )
    pred_e5_ridge = fit_predict_per_skill_ridge_dense(
        {k: onet_emb_map[k] for k in tr_occ_set},
        {k: onet_emb_map[k] for k in val_occ_set},
        tr_occs,
        tr_els,
        tr_y,
        val_occs,
        val_els,
    )
    pred_e5_lgb = fit_predict_proficiency_lgbm(
        {k: onet_emb_map[k] for k in tr_occ_set},
        {k: onet_emb_map[k] for k in val_occ_set},
        {k: onet_meta_map[k] for k in tr_occ_set},
        {k: onet_meta_map[k] for k in val_occ_set},
        tr_occs,
        tr_els,
        tr_y,
        val_occs,
        val_els,
        max_threads=max_threads,
        seed=seed,
    )
    onet_proficiency_val = {
        "per_skill_mean_floor": evaluate_proficiency(
            val_y, pred_mean, val_els, val_occs, val_se, n_boot=300, seed=seed
        ),
        "tfidf_ridge": evaluate_proficiency(
            val_y, pred_tfidf, val_els, val_occs, val_se, n_boot=300, seed=seed
        ),
        "e5_small_ridge": evaluate_proficiency(
            val_y, pred_e5_ridge, val_els, val_occs, val_se, n_boot=300, seed=seed
        ),
        "e5_small_residual_lgbm": evaluate_proficiency(
            val_y, pred_e5_lgb, val_els, val_occs, val_se, n_boot=300, seed=seed
        ),
    }

    # --- 6. Task 3: Job-Family Similarity (DOS) on val ---
    esco_true_dos = _build_esco_true_dos_matrix(esco_val_uris, esco_rel, skill_uris)
    esco_tfidf_mat = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(
        esco_val_texts
    )
    esco_tfidf_sim = (esco_tfidf_mat @ esco_tfidf_mat.T).toarray()
    esco_task1_bm25_dos = _build_predicted_skill_dos_matrix(bm25_esco_out, skill_uris, top_k=50)
    esco_task1_e5_dos = _build_predicted_skill_dos_matrix(e5_esco_out, skill_uris, top_k=50)
    esco_e5_sim = _cosine_matrix(e5_esco_val_emb)

    dos_esco_val: dict[str, Any] = {
        "tfidf_text_cosine": evaluate_dos_similarity(
            esco_tfidf_sim, esco_true_dos, esco_val_groups, n_boot=200, seed=seed
        ),
        "task1_bm25_skill_overlap": evaluate_dos_similarity(
            esco_task1_bm25_dos, esco_true_dos, esco_val_groups, n_boot=200, seed=seed
        ),
        "task1_e5_skill_overlap": evaluate_dos_similarity(
            esco_task1_e5_dos, esco_true_dos, esco_val_groups, n_boot=200, seed=seed
        ),
        "e5_small_text_cosine": evaluate_dos_similarity(
            esco_e5_sim, esco_true_dos, esco_val_groups, n_boot=200, seed=seed
        ),
    }
    for slug, emb in jobbert_esco_val_embs.items():
        dos_esco_val[f"{slug}_anchor_cosine"] = evaluate_dos_similarity(
            _cosine_matrix(emb), esco_true_dos, esco_val_groups, n_boot=200, seed=seed
        )

    # O*NET val DOS (filter to occupations with IM*LV ratings).
    onet_val_df = onet_occ.filter(pl.col("split") == "val")
    rated_codes = set(onet_ratings["onetsoc_code"].unique().to_list())
    onet_val_rated = onet_val_df.filter(pl.col("onetsoc_code").is_in(list(rated_codes)))
    onet_val_codes = onet_val_rated["onetsoc_code"].to_list()
    onet_val_groups = onet_val_rated["onet_broad_group"].to_list()
    onet_true_dos = _build_onet_true_dos_matrix(onet_val_codes, onet_ratings)

    onet_val_rated_texts = [onet_text_rich[c] for c in onet_val_codes]
    onet_tfidf_mat = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(
        onet_val_rated_texts
    )
    onet_tfidf_sim = (onet_tfidf_mat @ onet_tfidf_mat.T).toarray()
    onet_e5_sim = _cosine_matrix(np.vstack([onet_emb_map[c] for c in onet_val_codes]))

    dos_onet_val: dict[str, Any] = {
        "tfidf_text_cosine": evaluate_dos_similarity(
            onet_tfidf_sim, onet_true_dos, onet_val_groups, n_boot=200, seed=seed
        ),
        "e5_small_text_cosine": evaluate_dos_similarity(
            onet_e5_sim, onet_true_dos, onet_val_groups, n_boot=200, seed=seed
        ),
    }
    onet_val_code_to_pos = {c: i for i, c in enumerate(onet_val_df["onetsoc_code"].to_list())}
    rated_positions = [onet_val_code_to_pos[c] for c in onet_val_codes]
    for slug, emb in jobbert_onet_val_embs.items():
        dos_onet_val[f"{slug}_anchor_cosine"] = evaluate_dos_similarity(
            _cosine_matrix(emb[rated_positions]),
            onet_true_dos,
            onet_val_groups,
            n_boot=200,
            seed=seed,
        )

    total_seconds = round(time.perf_counter() - t_total, 2)
    report: dict[str, Any] = {
        "milestone": "milestone_2_baselines",
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": seed,
        "max_threads": max_threads,
        "wall_clock_seconds": total_seconds,
        "peak_rss_gib_after_e5": rss_after_e5,
        "peak_rss_gib_overall": round(peak_rss_gib(), 3),
        "task1a_esco_val_retrieval": retrieval_esco_val,
        "task1b_skillspan_outside_judge": retrieval_skillspan,
        "task2a_esco_essential_val": esco_essential_val,
        "task2b_onet_proficiency_val": onet_proficiency_val,
        "task3_dos_esco_val": dos_esco_val,
        "task3_dos_onet_val": dos_onet_val,
    }

    json_path = manifests_dir / "milestone2_baselines.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    md_path = manifests_dir / "milestone2_baselines.md"
    md_path.write_text(_render_m2_markdown(report), encoding="utf-8")
    return report


def _fmt_ci(stat: dict[str, float]) -> str:
    return f"{stat['mean']:.4f} [{stat['ci_low']:.4f}, {stat['ci_high']:.4f}]"


def _render_m2_markdown(r: dict[str, Any]) -> str:
    lines = [
        "# Milestone 2 Baseline Benchmark Report",
        "",
        f"Generated UTC: `{r['generated_utc']}` "
        f"(seed `{r['seed']}`, max threads `{r['max_threads']}`).",
        f"Wall clock: `{r['wall_clock_seconds']}s`; "
        f"peak RSS overall: `{r['peak_rss_gib_overall']} GiB` "
        f"(after ONNX E5-small: `{r['peak_rss_gib_after_e5']} GiB`).",
        "Internal O*NET and ESCO metrics are reported on `val` splits "
        "(keeping `test` locked for v1 final checks).",
        "`SkillSpan-ESCO` subsets are strictly zero-shot outside judges.",
        "",
        "## 1A. ESCO Occupation-to-Skill Retrieval (`val`, 451 unseen occupations)",
        "",
        "| Model | nDCG@10 (95% CI) | Recall@10 | RP@10 | MRR@10 | p50 ms |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for model_name, payload in r["task1a_esco_val_retrieval"].items():
        m = payload["metrics"]
        lines.append(
            f"| `{model_name}` | {_fmt_ci(m['ndcg_at_10'])} | "
            f"{m['recall_at_10']['mean']:.4f} | {m['rp_at_10']['mean']:.4f} | "
            f"{m['mrr_at_10']['mean']:.4f} | {payload['latency_p50_ms']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 1B. Outside Judge - Real Job Postings (`SkillSpan-ESCO`, zero-shot)",
            "",
        ]
    )
    for slice_name, models in r["task1b_skillspan_outside_judge"].items():
        lines.extend(
            [
                f"### `{slice_name}`",
                "",
                "| Model | MRR (95% CI) | RP@5 | RP@10 | p50 ms |",
                "| --- | --- | ---: | ---: | ---: |",
            ]
        )
        for model_name, payload in models.items():
            m = payload["metrics"]
            lines.append(
                f"| `{model_name}` | {_fmt_ci(m['mrr'])} | "
                f"{m['rp_at_5']['mean']:.4f} | {m['rp_at_10']['mean']:.4f} | "
                f"{payload['latency_p50_ms']:.2f} |"
            )
        lines.append("")

    lines.extend(
        [
            "## 2A. ESCO Essential vs. Optional Classification (`val`)",
            "",
            "| Model | Macro-F1 (95% CI) | PR-AUC | ECE (95% CI) |",
            "| --- | --- | ---: | --- |",
        ]
    )
    for model_name, m in r["task2a_esco_essential_val"].items():
        lines.append(
            f"| `{model_name}` | {_fmt_ci(m['macro_f1'])} | "
            f"{m['pr_auc']['mean']:.4f} | {_fmt_ci(m['ece'])} |"
        )

    lines.extend(
        [
            "",
            "## 2B. O*NET Proficiency (`LV`) Against Human-Rater SE Floor (`val`)",
            "",
            "| Model | MAE | MAE / Mean SE | Within-Skill Spearman (95% CI) | "
            "Within-Occ Spearman | Pooled Spearman | Low-SE MAE | High-SE MAE |",
            "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for model_name, m in r["task2b_onet_proficiency_val"].items():
        lines.append(
            f"| `{model_name}` | {m['mae']:.4f} | {m['mae_to_se_ratio']:.2f}x | "
            f"{_fmt_ci(m['within_skill_spearman'])} | "
            f"{m['within_occupation_spearman']['mean']:.4f} | "
            f"{m['pooled_spearman']:.4f} | {m['low_se_mae']:.4f} | {m['high_se_mae']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Job-Family Similarity (Defined Ground-Truth DOS, `val`)",
            "",
            "### ESCO DOS (weighted cosine: essential=1.0, optional=0.5)",
            "",
            "| Model | Pairwise Spearman | Per-Occupation Spearman (95% CI) | Family ARI |",
            "| --- | ---: | --- | ---: |",
        ]
    )
    for model_name, m in r["task3_dos_esco_val"].items():
        lines.append(
            f"| `{model_name}` | {m['pairwise_spearman']:.4f} | "
            f"{_fmt_ci(m['per_occupation_spearman'])} | {m['family_recovery_ari']:.4f} |"
        )

    lines.extend(
        [
            "",
            "### O*NET DOS (cosine over standardized `IM * LV`)",
            "",
            "| Model | Pairwise Spearman | Per-Occupation Spearman (95% CI) | Family ARI |",
            "| --- | ---: | --- | ---: |",
        ]
    )
    for model_name, m in r["task3_dos_onet_val"].items():
        lines.append(
            f"| `{model_name}` | {m['pairwise_spearman']:.4f} | "
            f"{_fmt_ci(m['per_occupation_spearman'])} | {m['family_recovery_ari']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)
