"""Milestone 3 Indonesian cross-lingual (KBJI -> ESCO) and in-domain (KKNI -> SKKNI) benchmark."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from rumpun.eval.benchmark_m2 import _query_pl
from rumpun.eval.metrics import (
    evaluate_classification,
    evaluate_retrieval_rankings,
    peak_rss_gib,
)
from rumpun.ingest.build_graph import compute_token_containment
from rumpun.models.encoders import JobBertEncoder, OnnxMultilingualEncoder, dense_retrieve
from rumpun.models.lexical import BM25Retriever, TfidfRetriever


def _char_ngram_jaccard(a: str, b: str, n: int = 3) -> float:
    sa = a.lower().strip()
    sb = b.lower().strip()
    if len(sa) < n or len(sb) < n:
        return 0.0
    ga = {sa[i : i + n] for i in range(len(sa) - n + 1)}
    gb = {sb[i : i + n] for i in range(len(sb) - n + 1)}
    union = len(ga | gb)
    return (len(ga & gb) / union) if union > 0 else 0.0


def run_milestone3_benchmark(
    repo_root: Path,
    max_threads: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Milestone 3 zero-shot cross-lingual and in-domain Indonesian benchmarks."""
    t_total = time.perf_counter()
    db_path = repo_root / "data" / "processed" / "rumpun.duckdb"
    cache_dir = repo_root / "data" / "processed" / "embeddings"
    manifests_dir = repo_root / "data" / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        # ESCO skills & occupations (for KBJI -> ESCO zero-shot and ESCO -> KKNI transfer).
        esco_occ = _query_pl(
            con,
            """
            SELECT o.esco_uri, o.preferred_label, o.description,
                   o.isco_group, o.isco_minor_group, s.split
            FROM esco_occupations o
            JOIN splits_esco_standalone s USING (esco_uri)
            ORDER BY o.esco_uri
            """,
        )
        esco_skills = _query_pl(
            con,
            "SELECT skill_uri, preferred_label, description FROM esco_skills ORDER BY skill_uri",
        )
        esco_rel = _query_pl(
            con,
            "SELECT esco_uri, skill_uri, relation_type FROM esco_occ_skill_relations",
        )
        # Indonesian KBJI 2026 occupations whose ISCO minor group is in ESCO's val split
        # (keeps ESCO test ISCO minor groups locked for Milestone 4).
        kbji_val = _query_pl(
            con,
            """
            WITH val_isco_groups AS (
                SELECT DISTINCT o.isco_group
                FROM esco_occupations o
                JOIN splits_esco_standalone s USING (esco_uri)
                JOIN esco_occ_skill_relations r USING (esco_uri)
                WHERE s.split = 'val'
            )
            SELECT k.kbji_code, k.isco_group, k.isco_minor_group, k.title_id, k.description_id
            FROM kbji_occupations k
            JOIN val_isco_groups v USING (isco_group)
            ORDER BY k.kbji_code
            """,
        )
        skkni_units = _query_pl(
            con,
            "SELECT unit_code, unit_title, sector, kbli_prefix FROM skkni_units ORDER BY unit_code",
        )
        kkni_qual = _query_pl(
            con,
            """
            SELECT q.kkni_level_id, q.kkni_doc_id, q.kkni_doc_title, q.level,
                   q.codification, q.positions_text, q.query_text_id, s.split
            FROM kkni_qualifications q
            JOIN splits_kkni_indonesian s USING (kkni_level_id)
            ORDER BY q.kkni_level_id
            """,
        )
        kkni_rel = _query_pl(
            con,
            "SELECT kkni_level_id, unit_code, relation_type FROM kkni_unit_relations",
        )
    finally:
        con.close()

    # =========================================================================
    # TASK 3A: Zero-Shot Cross-Lingual (Indonesian KBJI 2026 -> English ESCO Skills)
    # =========================================================================
    esco_skill_uris = esco_skills["skill_uri"].to_list()
    esco_skill_labels = esco_skills["preferred_label"].to_list()
    esco_skill_full = [
        f"{lbl}: {desc}"
        for lbl, desc in zip(
            esco_skills["preferred_label"].to_list(),
            esco_skills["description"].to_list(),
            strict=True,
        )
    ]

    # Map each 4-digit ISCO group -> ESCO skill relevance weights (essential=1.0, optional=0.5).
    occ_to_isco4 = dict(esco_occ.select(["esco_uri", "isco_group"]).iter_rows())
    isco4_golds: dict[str, dict[str, float]] = defaultdict(dict)
    for r in esco_rel.iter_rows(named=True):
        isco4 = occ_to_isco4.get(str(r["esco_uri"]))
        if not isco4:
            continue
        su = str(r["skill_uri"])
        w = 1.0 if r["relation_type"] == "essential" else 0.5
        if w > isco4_golds[isco4].get(su, 0.0):
            isco4_golds[isco4][su] = w

    kbji_titles = kbji_val["title_id"].to_list()
    kbji_full_texts = [
        f"{t}. {d}"
        for t, d in zip(
            kbji_val["title_id"].to_list(),
            kbji_val["description_id"].to_list(),
            strict=True,
        )
    ]
    kbji_golds = [isco4_golds.get(g, {}) for g in kbji_val["isco_group"].to_list()]

    # Lexical baselines on KBJI -> ESCO
    esco_bm25 = BM25Retriever().fit(esco_skill_uris, esco_skill_full)
    esco_tfidf = TfidfRetriever().fit(esco_skill_uris, esco_skill_full)
    task3a_kbji_to_esco: dict[str, Any] = {}
    for name, retr in (("bm25", esco_bm25), ("tfidf", esco_tfidf)):
        out = retr.retrieve(kbji_full_texts, top_k=100)
        task3a_kbji_to_esco[name] = {
            "metrics": evaluate_retrieval_rankings(out.rankings, kbji_golds, n_boot=400, seed=seed),
            "latency_p50_ms": out.latency_p50_ms,
        }

    # =========================================================================
    # TASK 3B: Indonesian KKNI -> Ratified SKKNI Units (Unseen KKNI Decrees, val)
    # =========================================================================
    unit_codes = skkni_units["unit_code"].to_list()
    unit_titles = skkni_units["unit_title"].to_list()
    unit_code_to_idx = {c: i for i, c in enumerate(unit_codes)}
    unit_title_map = dict(zip(unit_codes, unit_titles, strict=True))

    kkni_gold_by_lvl: dict[str, dict[str, float]] = defaultdict(dict)
    for r in kkni_rel.iter_rows(named=True):
        kkni_gold_by_lvl[str(r["kkni_level_id"])][str(r["unit_code"])] = (
            1.0 if r["relation_type"] == "essential" else 0.5
        )

    kkni_all_ids = kkni_qual["kkni_level_id"].to_list()
    kkni_all_queries = kkni_qual["query_text_id"].to_list()
    kkni_all_splits = kkni_qual["split"].to_list()
    kkni_id_to_idx = {qid: i for i, qid in enumerate(kkni_all_ids)}
    kkni_split_map = dict(zip(kkni_all_ids, kkni_all_splits, strict=True))
    kkni_query_map = dict(zip(kkni_all_ids, kkni_all_queries, strict=True))

    val_kkni_idxs = [i for i, sp in enumerate(kkni_all_splits) if sp == "val"]
    train_kkni_idxs = [i for i, sp in enumerate(kkni_all_splits) if sp == "train"]

    kkni_val_queries = [kkni_all_queries[i] for i in val_kkni_idxs]
    kkni_val_golds = [kkni_gold_by_lvl.get(kkni_all_ids[i], {}) for i in val_kkni_idxs]

    # Lexical baselines on KKNI -> SKKNI (pure unit_title corpus - no sector string leakage).
    skkni_bm25 = BM25Retriever().fit(unit_codes, unit_titles)
    skkni_tfidf = TfidfRetriever().fit(unit_codes, unit_titles)
    bm25_kkni_val = skkni_bm25.retrieve(kkni_val_queries, top_k=100)
    tfidf_kkni_val = skkni_tfidf.retrieve(kkni_val_queries, top_k=100)

    task3b_kkni_to_skkni: dict[str, Any] = {}
    for name, out in (("bm25_id", bm25_kkni_val), ("tfidf_id", tfidf_kkni_val)):
        task3b_kkni_to_skkni[name] = {
            "metrics": evaluate_retrieval_rankings(
                out.rankings, kkni_val_golds, n_boot=400, seed=seed
            ),
            "latency_p50_ms": out.latency_p50_ms,
        }

    # --- Dense ONNX Encoder (intfloat/multilingual-e5-small) ---
    e5 = OnnxMultilingualEncoder(
        model_id="intfloat/multilingual-e5-small",
        max_length=128,
        max_threads=max_threads,
        cache_dir=cache_dir,
    )
    e5_esco_skills = e5.encode(esco_skill_full, role="passage", batch_size=64)
    e5_esco_all = e5.encode(
        [
            f"{lbl}. {desc}"
            for lbl, desc in zip(
                esco_occ["preferred_label"].to_list(),
                esco_occ["description"].to_list(),
                strict=True,
            )
        ],
        role="query",
        batch_size=64,
    )
    e5_kbji_full = e5.encode(kbji_full_texts, role="query", batch_size=64)
    e5_kbji_out = dense_retrieve(
        e5_kbji_full.embeddings,
        e5_esco_skills.embeddings,
        esco_skill_uris,
        top_k=100,
        encode_p50_ms=e5_kbji_full.per_item_p50_ms,
        encode_p95_ms=e5_kbji_full.per_item_p95_ms,
    )
    task3a_kbji_to_esco["e5_small_onnx"] = {
        "metrics": evaluate_retrieval_rankings(
            e5_kbji_out.rankings, kbji_golds, n_boot=400, seed=seed
        ),
        "latency_p50_ms": e5_kbji_out.latency_p50_ms,
    }

    e5_skkni_units = e5.encode(unit_titles, role="passage", batch_size=64)
    e5_kkni_all = e5.encode(kkni_all_queries, role="query", batch_size=64)
    e5_kkni_val_out = dense_retrieve(
        e5_kkni_all.embeddings[val_kkni_idxs],
        e5_skkni_units.embeddings,
        unit_codes,
        top_k=100,
        encode_p50_ms=e5_kkni_all.per_item_p50_ms,
        encode_p95_ms=e5_kkni_all.per_item_p95_ms,
    )
    task3b_kkni_to_skkni["e5_small_onnx_zeroshot"] = {
        "metrics": evaluate_retrieval_rankings(
            e5_kkni_val_out.rankings, kkni_val_golds, n_boot=400, seed=seed
        ),
        "latency_p50_ms": e5_kkni_val_out.latency_p50_ms,
    }
    e5.close()

    # --- JobBERT-v2 (English-only) vs JobBERT-v3 (Multilingual) on Bahasa Indonesia ---
    jb_kkni_all_embs: dict[str, np.ndarray] = {}
    jb_skkni_unit_embs: dict[str, np.ndarray] = {}
    for model_id, slug in (
        ("TechWolf/JobBERT-v2", "jobbert_v2_en_only"),
        ("TechWolf/JobBERT-v3", "jobbert_v3_multilingual"),
    ):
        jb = JobBertEncoder(model_id=model_id, max_threads=max_threads, cache_dir=cache_dir)
        # Task 3A: KBJI Indonesian -> ESCO English skills (both title-only and fulltext)
        jb_esco_skills = jb.encode(esco_skill_labels, text_key="positive", batch_size=64)
        jb_kbji_title = jb.encode(kbji_titles, text_key="anchor", batch_size=64)
        jb_kbji_full = jb.encode(kbji_full_texts, text_key="anchor", batch_size=64)

        for vname, enc in (
            (f"{slug}_title", jb_kbji_title),
            (f"{slug}_fulltext", jb_kbji_full),
        ):
            out = dense_retrieve(
                enc.embeddings,
                jb_esco_skills.embeddings,
                esco_skill_uris,
                top_k=100,
                encode_p50_ms=enc.per_item_p50_ms,
                encode_p95_ms=enc.per_item_p95_ms,
            )
            task3a_kbji_to_esco[vname] = {
                "metrics": evaluate_retrieval_rankings(
                    out.rankings, kbji_golds, n_boot=400, seed=seed
                ),
                "latency_p50_ms": out.latency_p50_ms,
            }

        # Task 3B: Indonesian KKNI -> Indonesian SKKNI units (zero-shot)
        jb_units = jb.encode(unit_titles, text_key="positive", batch_size=64)
        jb_kkni = jb.encode(kkni_all_queries, text_key="anchor", batch_size=64)
        jb_skkni_unit_embs[slug] = jb_units.embeddings
        jb_kkni_all_embs[slug] = jb_kkni.embeddings

        jb_kkni_val_out = dense_retrieve(
            jb_kkni.embeddings[val_kkni_idxs],
            jb_units.embeddings,
            unit_codes,
            top_k=100,
            encode_p50_ms=jb_kkni.per_item_p50_ms,
            encode_p95_ms=jb_kkni.per_item_p95_ms,
        )
        task3b_kkni_to_skkni[f"{slug}_zeroshot"] = {
            "metrics": evaluate_retrieval_rankings(
                jb_kkni_val_out.rankings, kkni_val_golds, n_boot=400, seed=seed
            ),
            "latency_p50_ms": jb_kkni_val_out.latency_p50_ms,
        }
        jb.close()

    # --- Task 3B In-Domain Indonesian Hybrid Reranker (BM25 + E5 + JobBERT-v3 + LightGBM) ---
    # Stage 1: retrieve top-60 BM25 + top-60 E5 candidates for train and val KKNI qualifications.
    train_kkni_queries = [kkni_all_queries[i] for i in train_kkni_idxs]
    bm25_kkni_tr = skkni_bm25.retrieve(train_kkni_queries, top_k=60)
    tfidf_kkni_tr = skkni_tfidf.retrieve(train_kkni_queries, top_k=60)
    e5_kkni_tr = dense_retrieve(
        e5_kkni_all.embeddings[train_kkni_idxs],
        e5_skkni_units.embeddings,
        unit_codes,
        top_k=60,
    )

    # Use only query-candidate matching signals (NO train_unit_freq, which memorizes seen sectors
    # and fails on unseen KKNI decrees).
    jb3_q_all = jb_kkni_all_embs["jobbert_v3_multilingual"]
    jb3_u_all = jb_skkni_unit_embs["jobbert_v3_multilingual"]

    def _build_rerank_dataset(
        kkni_idxs: list[int],
        bm25_out: Any,
        tfidf_out: Any,
        e5_out: Any,
        top_cand: int = 60,
    ) -> tuple[np.ndarray, np.ndarray, list[list[str]], list[int]]:
        feats: list[list[float]] = []
        labels: list[int] = []
        cand_lists: list[list[str]] = []
        group_sizes: list[int] = []

        for local_i, global_i in enumerate(kkni_idxs):
            qid = kkni_all_ids[global_i]
            qtext = kkni_all_queries[global_i]
            golds = kkni_gold_by_lvl.get(qid, {})

            bm_rank_list = bm25_out.rankings[local_i][:top_cand]
            tf_rank_list = tfidf_out.rankings[local_i][:top_cand]
            e5_rank_list = e5_out.rankings[local_i][:top_cand]

            bm_map = dict(zip(bm_rank_list, bm25_out.top_scores[local_i][:top_cand], strict=True))
            tf_map = dict(zip(tf_rank_list, tfidf_out.top_scores[local_i][:top_cand], strict=True))
            bm_rr = {u: 1.0 / (60.0 + r) for r, u in enumerate(bm_rank_list, start=1)}
            tf_rr = {u: 1.0 / (60.0 + r) for r, u in enumerate(tf_rank_list, start=1)}
            e5_rr = {u: 1.0 / (60.0 + r) for r, u in enumerate(e5_rank_list, start=1)}

            cands = list(dict.fromkeys([*tf_rank_list, *bm_rank_list, *e5_rank_list]))
            cand_lists.append(cands)
            group_sizes.append(len(cands))

            q_e5 = e5_kkni_all.embeddings[global_i]
            q_jb3 = jb3_q_all[global_i]

            bm_max = max(bm_map.values(), default=1.0) or 1.0
            tf_max = max(tf_map.values(), default=1.0) or 1.0

            for uc in cands:
                ui = unit_code_to_idx[uc]
                ut = unit_title_map[uc]
                bm_s = float(bm_map.get(uc, 0.0))
                tf_s = float(tf_map.get(uc, 0.0))
                e5_cos = float(np.dot(q_e5, e5_skkni_units.embeddings[ui]))
                jb3_cos = float(np.dot(q_jb3, jb3_u_all[ui]))
                lex = compute_token_containment(ut, qtext)
                cjac = _char_ngram_jaccard(ut, qtext, n=3)
                feats.append(
                    [
                        bm_s,
                        bm_s / bm_max,
                        bm_rr.get(uc, 0.0),
                        tf_s,
                        tf_s / tf_max,
                        tf_rr.get(uc, 0.0),
                        e5_cos,
                        e5_rr.get(uc, 0.0),
                        jb3_cos,
                        lex,
                        cjac,
                        float(len(ut)),
                    ]
                )
                labels.append(1 if uc in golds else 0)
        return (
            np.array(feats, dtype=np.float32),
            np.array(labels, dtype=np.int64),
            cand_lists,
            group_sizes,
        )

    x_rr_tr, y_rr_tr, _, g_rr_tr = _build_rerank_dataset(
        train_kkni_idxs, bm25_kkni_tr, tfidf_kkni_tr, e5_kkni_tr, top_cand=60
    )
    x_rr_val, _, val_cand_lists, _ = _build_rerank_dataset(
        val_kkni_idxs, bm25_kkni_val, tfidf_kkni_val, e5_kkni_val_out, top_cand=60
    )

    t_rr = time.perf_counter()
    reranker = lgb.LGBMRanker(
        objective="lambdarank",
        n_estimators=150,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=40,
        colsample_bytree=0.8,
        subsample=0.8,
        random_state=seed,
        n_jobs=max_threads,
        verbose=-1,
    )
    reranker.fit(x_rr_tr, y_rr_tr, group=g_rr_tr)
    val_rr_scores = np.asarray(reranker.predict(x_rr_val), dtype=np.float64)
    rr_ms = ((time.perf_counter() - t_rr) * 1000.0) / max(len(val_kkni_idxs), 1)

    reranked_val: list[list[str]] = []
    cursor = 0
    for cands in val_cand_lists:
        n_c = len(cands)
        sc = val_rr_scores[cursor : cursor + n_c]
        cursor += n_c
        order = np.argsort(sc)[::-1]
        reranked_val.append([cands[int(j)] for j in order])

    # Also evaluate pure zero-shot hybrid RRF (BM25 + E5) without Indonesian training!
    rrf_rankings: list[list[str]] = []
    for local_i in range(len(val_kkni_idxs)):
        rrf_scores: dict[str, float] = defaultdict(float)
        for rank, uc in enumerate(bm25_kkni_val.rankings[local_i][:100], start=1):
            rrf_scores[uc] += 1.0 / (60.0 + rank)
        for rank, uc in enumerate(e5_kkni_val_out.rankings[local_i][:100], start=1):
            rrf_scores[uc] += 1.0 / (60.0 + rank)
        rrf_rankings.append(sorted(rrf_scores, key=lambda u: rrf_scores[u], reverse=True)[:100])

    task3b_kkni_to_skkni["hybrid_rrf_zeroshot_bm25_e5"] = {
        "metrics": evaluate_retrieval_rankings(rrf_rankings, kkni_val_golds, n_boot=400, seed=seed),
        "latency_p50_ms": round(bm25_kkni_val.latency_p50_ms + e5_kkni_val_out.latency_p50_ms, 2),
    }
    task3b_kkni_to_skkni["indomain_lgbm_reranker"] = {
        "metrics": evaluate_retrieval_rankings(reranked_val, kkni_val_golds, n_boot=400, seed=seed),
        "latency_p50_ms": round(
            bm25_kkni_val.latency_p50_ms + e5_kkni_val_out.latency_p50_ms + rr_ms, 2
        ),
    }

    # =========================================================================
    # TASK 3C: Zero-Shot EN->ID vs In-Domain Indonesian Essential (inti) vs Optional (pilihan)
    # =========================================================================
    # Language-agnostic pair features:
    # [e5_cos, token_containment, char_3gram_jaccard, log_len_ratio]
    esco_occ_idx = {u: i for i, u in enumerate(esco_occ["esco_uri"].to_list())}
    esco_skill_idx = {u: i for i, u in enumerate(esco_skill_uris)}
    esco_occ_split = dict(esco_occ.select(["esco_uri", "split"]).iter_rows())
    esco_occ_text = {
        str(r["esco_uri"]): f"{r['preferred_label']}. {r['description']}"
        for r in esco_occ.select(["esco_uri", "preferred_label", "description"]).iter_rows(
            named=True
        )
    }
    esco_skill_lbl = dict(zip(esco_skill_uris, esco_skill_labels, strict=True))

    x_en_tr_list: list[list[float]] = []
    y_en_tr_list: list[int] = []
    for r in esco_rel.iter_rows(named=True):
        ou = str(r["esco_uri"])
        if esco_occ_split.get(ou) != "train":
            continue
        su = str(r["skill_uri"])
        oi = esco_occ_idx[ou]
        si = esco_skill_idx[su]
        cos = float(np.dot(e5_esco_all.embeddings[oi], e5_esco_skills.embeddings[si]))
        sl = esco_skill_lbl[su]
        ot = esco_occ_text[ou]
        x_en_tr_list.append(
            [
                cos,
                compute_token_containment(sl, ot),
                _char_ngram_jaccard(sl, ot, 3),
                float(np.log1p(len(sl)) / max(np.log1p(len(ot)), 1.0)),
            ]
        )
        y_en_tr_list.append(1 if r["relation_type"] == "essential" else 0)

    def _build_id_essential(split_target: str) -> tuple[np.ndarray, np.ndarray]:
        xs: list[list[float]] = []
        ys: list[int] = []
        for r in kkni_rel.iter_rows(named=True):
            qid = str(r["kkni_level_id"])
            if kkni_split_map.get(qid) != split_target:
                continue
            uc = str(r["unit_code"])
            qi = kkni_id_to_idx[qid]
            ui = unit_code_to_idx[uc]
            cos = float(np.dot(e5_kkni_all.embeddings[qi], e5_skkni_units.embeddings[ui]))
            ut = unit_title_map[uc]
            qt = kkni_query_map[qid]
            xs.append(
                [
                    cos,
                    compute_token_containment(ut, qt),
                    _char_ngram_jaccard(ut, qt, 3),
                    float(np.log1p(len(ut)) / max(np.log1p(len(qt)), 1.0)),
                ]
            )
            ys.append(1 if r["relation_type"] == "essential" else 0)
        return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.int64)

    x_en_tr = np.array(x_en_tr_list, dtype=np.float32)
    y_en_tr = np.array(y_en_tr_list, dtype=np.int64)
    x_id_tr, y_id_tr = _build_id_essential("train")
    x_id_val, y_id_val = _build_id_essential("val")

    # 1. Zero-shot English ESCO -> Indonesian KKNI
    sc_en = StandardScaler()
    lr_en = LogisticRegression(max_iter=500, random_state=seed)
    lr_en.fit(sc_en.fit_transform(x_en_tr), y_en_tr)
    p_zs_lr = lr_en.predict_proba(sc_en.transform(x_id_val))[:, 1]

    gbm_en = lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        random_state=seed,
        n_jobs=max_threads,
        verbose=-1,
    )
    gbm_en.fit(x_en_tr, y_en_tr)
    p_zs_gbm = np.asarray(gbm_en.predict_proba(x_id_val), dtype=np.float64)[:, 1]

    # 2. In-domain Indonesian KKNI train -> unseen Indonesian KKNI val
    sc_id = StandardScaler()
    lr_id = LogisticRegression(max_iter=500, random_state=seed)
    lr_id.fit(sc_id.fit_transform(x_id_tr), y_id_tr)
    p_id_lr = lr_id.predict_proba(sc_id.transform(x_id_val))[:, 1]

    gbm_id = lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        random_state=seed,
        n_jobs=max_threads,
        verbose=-1,
    )
    gbm_id.fit(x_id_tr, y_id_tr)
    p_id_gbm = np.asarray(gbm_id.predict_proba(x_id_val), dtype=np.float64)[:, 1]

    task3c_essential_transfer = {
        "zeroshot_en_esco_logistic": evaluate_classification(
            y_id_val, p_zs_lr, n_boot=300, seed=seed
        ),
        "zeroshot_en_esco_lgbm": evaluate_classification(y_id_val, p_zs_gbm, n_boot=300, seed=seed),
        "indomain_id_kkni_logistic": evaluate_classification(
            y_id_val, p_id_lr, n_boot=300, seed=seed
        ),
        "indomain_id_kkni_lgbm": evaluate_classification(y_id_val, p_id_gbm, n_boot=300, seed=seed),
    }

    report: dict[str, Any] = {
        "milestone": "milestone_3_indonesian",
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": seed,
        "max_threads": max_threads,
        "wall_clock_seconds": round(time.perf_counter() - t_total, 2),
        "peak_rss_gib": round(peak_rss_gib(), 3),
        "kbji_val_queries": kbji_val.height,
        "kkni_val_queries": len(val_kkni_idxs),
        "skkni_unit_corpus_size": len(unit_codes),
        "task3a_kbji_id_to_esco_en": task3a_kbji_to_esco,
        "task3b_kkni_id_to_skkni_id": task3b_kkni_to_skkni,
        "task3c_inti_pilihan_transfer": task3c_essential_transfer,
    }

    (manifests_dir / "milestone3_indonesian.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (manifests_dir / "milestone3_indonesian.md").write_text(
        _render_m3_markdown(report), encoding="utf-8"
    )
    return report


def _fmt_ci(stat: dict[str, float]) -> str:
    return f"{stat['mean']:.4f} [{stat['ci_low']:.4f}, {stat['ci_high']:.4f}]"


def _render_m3_markdown(r: dict[str, Any]) -> str:
    lines = [
        "# Milestone 3 Indonesian Cross-Lingual and In-Domain Benchmark",
        "",
        f"Generated UTC: `{r['generated_utc']}` "
        f"(seed `{r['seed']}`, max threads `{r['max_threads']}`).",
        f"Wall clock: `{r['wall_clock_seconds']}s`; peak RSS: `{r['peak_rss_gib']} GiB`.",
        "",
        f"## 3A. Zero-Shot Cross-Lingual Transfer: Indonesian `KBJI 2026` -> English `ESCO` Skills "
        f"(`{r['kbji_val_queries']}` jobs, val ISCO-08 groups)",
        "",
        "| Model | nDCG@10 (95% CI) | Recall@10 | RP@10 | MRR@10 | p50 ms |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for model_name, payload in r["task3a_kbji_id_to_esco_en"].items():
        m = payload["metrics"]
        lines.append(
            f"| `{model_name}` | {_fmt_ci(m['ndcg_at_10'])} | "
            f"{m['recall_at_10']['mean']:.4f} | {m['rp_at_10']['mean']:.4f} | "
            f"{m['mrr_at_10']['mean']:.4f} | {payload['latency_p50_ms']:.2f} |"
        )

    lines.extend(
        [
            "",
            f"## 3B. Indonesian `KKNI` -> Ratified `SKKNI` Unit Retrieval "
            f"(`{r['kkni_val_queries']}` unseen qualifications, "
            f"`{r['skkni_unit_corpus_size']:,}` units)",
            "",
            "| Model | nDCG@10 (95% CI) | Recall@10 | RP@10 | MRR@10 | p50 ms |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for model_name, payload in r["task3b_kkni_id_to_skkni_id"].items():
        m = payload["metrics"]
        lines.append(
            f"| `{model_name}` | {_fmt_ci(m['ndcg_at_10'])} | "
            f"{m['recall_at_10']['mean']:.4f} | {m['rp_at_10']['mean']:.4f} | "
            f"{m['mrr_at_10']['mean']:.4f} | {payload['latency_p50_ms']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 3C. Essential (`inti`) vs. Optional (`pilihan`) - Zero-Shot vs. In-Domain",
            "",
            "| Model | Macro-F1 (95% CI) | PR-AUC | ECE (95% CI) |",
            "| --- | --- | ---: | --- |",
        ]
    )
    for model_name, m in r["task3c_inti_pilihan_transfer"].items():
        lines.append(
            f"| `{model_name}` | {_fmt_ci(m['macro_f1'])} | "
            f"{m['pr_auc']['mean']:.4f} | {_fmt_ci(m['ece'])} |"
        )
    lines.append("")
    return "\n".join(lines)
