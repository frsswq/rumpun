"""Unit tests for retrieval, calibration, O*NET proficiency, and DOS metrics."""

from __future__ import annotations

import numpy as np

from rumpun.eval.metrics import (
    evaluate_classification,
    evaluate_dos_similarity,
    evaluate_proficiency,
    evaluate_retrieval_rankings,
    expected_calibration_error,
    mrr_at_k,
    ndcg_at_k,
    r_precision_at_k,
    recall_at_k,
)


def test_retrieval_metrics_exact_values() -> None:
    ranked = ["s1", "s2", "s3", "s4", "s5"]
    gold = {"s2", "s4"}
    assert recall_at_k(ranked, gold, 5) == 1.0
    assert recall_at_k(ranked, gold, 2) == 0.5
    assert r_precision_at_k(ranked, gold, 5) == 1.0
    assert r_precision_at_k(ranked, gold, 1) == 0.0
    assert mrr_at_k(ranked, gold) == 0.5
    assert ndcg_at_k(ranked, {"s1": 1.0, "s2": 1.0}, 2) == 1.0

    summary = evaluate_retrieval_rankings(
        rankings=[ranked, ["s9", "s1", "s2"]],
        gold_maps=[{"s2": 1.0, "s4": 1.0}, {"s1": 1.0}],
        n_boot=50,
    )
    assert summary["mrr"]["mean"] == 0.5
    assert summary["rp_at_5"]["mean"] == 1.0


def test_calibration_and_classification() -> None:
    # Perfectly calibrated predictions have ECE = 0.
    assert expected_calibration_error([0, 0, 1, 1], [0.0, 0.0, 1.0, 1.0]) == 0.0
    res = evaluate_classification([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], n_boot=50)
    assert res["macro_f1"]["mean"] == 1.0
    assert res["pr_auc"]["mean"] == 1.0
    assert res["ece"]["mean"] < 0.2


def test_proficiency_detects_constant_per_skill_mean_baseline() -> None:
    # Two skills with different mean levels: predicting per-skill mean gives high pooled Spearman
    # but zero within-skill Spearman!
    y_true = [1.0, 2.0, 3.0, 5.0, 6.0, 7.0]
    y_mean_pred = [2.0, 2.0, 2.0, 6.0, 6.0, 6.0]
    elements = ["sk_low", "sk_low", "sk_low", "sk_high", "sk_high", "sk_high"]
    occs = ["o1", "o2", "o3", "o1", "o2", "o3"]
    ses = [0.2, 0.2, 0.2, 0.3, 0.3, 0.3]

    out = evaluate_proficiency(y_true, y_mean_pred, elements, occs, ses, n_boot=50)
    assert out["pooled_spearman"] > 0.8
    assert out["within_skill_spearman"]["mean"] == 0.0
    assert out["constant_skill_predictions"] == 2
    assert out["mean_onet_standard_error"] == 0.25


def test_dos_similarity_metrics() -> None:
    true_dos = np.array(
        [
            [1.0, 0.9, 0.1, 0.1],
            [0.9, 1.0, 0.1, 0.1],
            [0.1, 0.1, 1.0, 0.9],
            [0.1, 0.1, 0.9, 1.0],
        ]
    )
    res = evaluate_dos_similarity(true_dos, true_dos, ["g1", "g1", "g2", "g2"], n_boot=50)
    assert res["pairwise_spearman"] > 0.99
    assert res["family_recovery_ari"] == 1.0
