"""Unit tests for lexical retrievers and tabular proficiency/essential baselines."""

from __future__ import annotations

import numpy as np

from rumpun.models.encoders import dense_retrieve
from rumpun.models.lexical import BM25Retriever, TfidfRetriever
from rumpun.models.tabular import (
    fit_predict_essential_classifiers,
    fit_predict_per_skill_mean,
    fit_predict_per_skill_ridge_dense,
    fit_predict_per_skill_ridge_tfidf,
)


def test_lexical_retrievers_rank_matching_skill_first() -> None:
    doc_ids = ["s_py", "s_fin", "s_cook"]
    docs = [
        "python programming: write software services in Python",
        "financial accounting: prepare audit statements and ledgers",
        "culinary arts: cook meals and manage kitchen prep",
    ]
    queries = ["senior python software developer", "corporate audit accountant"]

    for retriever in (BM25Retriever().fit(doc_ids, docs), TfidfRetriever().fit(doc_ids, docs)):
        out = retriever.retrieve(queries, top_k=3)
        assert out.rankings[0][0] == "s_py"
        assert out.rankings[1][0] == "s_fin"


def test_dense_retrieve_ranks_highest_cosine_first() -> None:
    corpus = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    queries = np.array([[0.9, 0.1], [0.1, 0.9]], dtype=np.float32)
    out = dense_retrieve(queries, corpus, ["s1", "s2"], top_k=2)
    assert out.rankings[0][0] == "s1"
    assert out.rankings[1][0] == "s2"


def test_tabular_proficiency_and_essential_baselines() -> None:
    tr_els = ["a", "a", "b", "b"]
    tr_y = np.array([2.0, 4.0, 6.0, 8.0])
    preds = fit_predict_per_skill_mean(tr_els, tr_y, ["a", "b", "unseen"])
    assert np.allclose(preds, [3.0, 7.0, 5.0])

    tr_texts = {"o1": "python code", "o2": "audit finance"}
    ev_texts = {"o3": "python developer"}
    tfidf_preds = fit_predict_per_skill_ridge_tfidf(
        tr_texts,
        ev_texts,
        ["o1", "o2"],
        ["a", "a"],
        np.array([6.0, 1.0]),
        ["o3"],
        ["a"],
    )
    assert tfidf_preds[0] > 3.5

    tr_emb = {"o1": np.array([1.0, 0.0]), "o2": np.array([0.0, 1.0])}
    ev_emb = {"o3": np.array([0.9, 0.1])}
    dense_preds = fit_predict_per_skill_ridge_dense(
        tr_emb,
        ev_emb,
        ["o1", "o2"],
        ["a", "a"],
        np.array([6.0, 1.0]),
        ["o3"],
        ["a"],
    )
    assert dense_preds[0] > 3.5

    rng = np.random.default_rng(0)
    x_tr = rng.normal(size=(40, 4)).astype(np.float32)
    y_tr = (x_tr[:, 0] > 0).astype(np.int64)
    x_ev = rng.normal(size=(10, 4)).astype(np.float32)
    lr_p, gbm_p = fit_predict_essential_classifiers(x_tr, y_tr, x_ev, max_threads=2, seed=0)
    assert lr_p.shape == (10,) and gbm_p.shape == (10,)
    assert np.all((lr_p >= 0.0) & (lr_p <= 1.0))
    assert np.all((gbm_p >= 0.0) & (gbm_p <= 1.0))
