"""Evaluation metrics, bootstrap confidence intervals, and CPU resource telemetry."""

from __future__ import annotations

import math
import resource
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, average_precision_score, f1_score


def peak_rss_gib() -> float:
    """Return process peak resident set size (RSS) in GiB on Linux."""
    # On Linux, ru_maxrss is in kilobytes.
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Compute mean and percentile bootstrap confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0}
    mean_val = float(np.mean(arr))
    if arr.size == 1 or n_boot <= 0:
        return {"mean": mean_val, "ci_low": mean_val, "ci_high": mean_val, "n": int(arr.size)}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = np.mean(arr[idx], axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {
        "mean": round(mean_val, 5),
        "ci_low": round(lo, 5),
        "ci_high": round(hi, 5),
        "n": int(arr.size),
    }


def recall_at_k(ranked_ids: Sequence[str], gold_ids: set[str], k: int) -> float:
    """Compute Recall@k for one query."""
    if not gold_ids or k <= 0:
        return 0.0
    hits = sum(1 for item in ranked_ids[:k] if item in gold_ids)
    return hits / len(gold_ids)


def r_precision_at_k(ranked_ids: Sequence[str], gold_ids: set[str], k: int) -> float:
    """Compute R-Precision@k (RP@k = hits@k / min(k, |gold|)), matching SkillSpan-ESCO."""
    if not gold_ids or k <= 0:
        return 0.0
    denom = min(k, len(gold_ids))
    hits = sum(1 for item in ranked_ids[:k] if item in gold_ids)
    return hits / denom


def mrr_at_k(ranked_ids: Sequence[str], gold_ids: set[str], k: int | None = None) -> float:
    """Compute Reciprocal Rank (optionally truncated at k)."""
    if not gold_ids:
        return 0.0
    limit = len(ranked_ids) if k is None else min(k, len(ranked_ids))
    for idx in range(limit):
        if ranked_ids[idx] in gold_ids:
            return 1.0 / (idx + 1)
    return 0.0


def ndcg_at_k(
    ranked_ids: Sequence[str],
    gold_weights: Mapping[str, float],
    k: int,
) -> float:
    """Compute nDCG@k with binary or graded relevance weights."""
    if not gold_weights or k <= 0:
        return 0.0
    dcg = 0.0
    for idx, item in enumerate(ranked_ids[:k]):
        rel = float(gold_weights.get(item, 0.0))
        if rel > 0.0:
            dcg += rel / math.log2(idx + 2.0)

    ideal_rels = sorted((float(w) for w in gold_weights.values() if w > 0.0), reverse=True)[:k]
    idcg = sum(rel / math.log2(idx + 2.0) for idx, rel in enumerate(ideal_rels))
    return (dcg / idcg) if idcg > 0.0 else 0.0


def evaluate_retrieval_rankings(
    rankings: Sequence[Sequence[str]],
    gold_maps: Sequence[Mapping[str, float]],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate retrieval rankings with 95% bootstrap CIs across queries."""
    if len(rankings) != len(gold_maps):
        raise ValueError("rankings and gold_maps must have equal length")

    per_query: dict[str, list[float]] = {
        "recall_at_5": [],
        "recall_at_10": [],
        "rp_at_5": [],
        "rp_at_10": [],
        "mrr": [],
        "mrr_at_10": [],
        "ndcg_at_10": [],
    }
    for ranked, weights in zip(rankings, gold_maps, strict=True):
        gold_ids = {k for k, v in weights.items() if v > 0.0}
        if not gold_ids:
            continue
        per_query["recall_at_5"].append(recall_at_k(ranked, gold_ids, 5))
        per_query["recall_at_10"].append(recall_at_k(ranked, gold_ids, 10))
        per_query["rp_at_5"].append(r_precision_at_k(ranked, gold_ids, 5))
        per_query["rp_at_10"].append(r_precision_at_k(ranked, gold_ids, 10))
        per_query["mrr"].append(mrr_at_k(ranked, gold_ids, None))
        per_query["mrr_at_10"].append(mrr_at_k(ranked, gold_ids, 10))
        per_query["ndcg_at_10"].append(ndcg_at_k(ranked, weights, 10))

    return {
        metric: bootstrap_ci(vals, n_boot=n_boot, seed=seed) for metric, vals in per_query.items()
    }


def expected_calibration_error(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute weighted Expected Calibration Error (ECE) over uniform probability bins."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    if yt.size == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (yp >= lo) & (yp <= hi)
        else:
            mask = (yp >= lo) & (yp < hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        acc = float(np.mean(yt[mask]))
        conf = float(np.mean(yp[mask]))
        ece += (count / yt.size) * abs(acc - conf)
    return float(ece)


def evaluate_classification(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    threshold: float = 0.5,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute Macro-F1, PR-AUC, and ECE with percentile bootstrap CIs."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    preds = (yp >= threshold).astype(np.int64)

    macro_f1 = float(f1_score(yt, preds, average="macro", zero_division=0))
    pr_auc = float(average_precision_score(yt, yp)) if len(np.unique(yt)) > 1 else 0.0
    ece = expected_calibration_error(yt, yp, n_bins=10)

    rng = np.random.default_rng(seed)
    boot_f1: list[float] = []
    boot_ap: list[float] = []
    boot_ece: list[float] = []
    n = yt.size
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = yt[idx]
        pb = yp[idx]
        if len(np.unique(yb)) < 2:
            continue
        boot_f1.append(float(f1_score(yb, (pb >= threshold).astype(np.int64), average="macro")))
        boot_ap.append(float(average_precision_score(yb, pb)))
        boot_ece.append(expected_calibration_error(yb, pb, n_bins=10))

    def _pack(point: float, samples: list[float]) -> dict[str, float]:
        if not samples:
            return {"mean": round(point, 5), "ci_low": round(point, 5), "ci_high": round(point, 5)}
        return {
            "mean": round(point, 5),
            "ci_low": round(float(np.quantile(samples, 0.025)), 5),
            "ci_high": round(float(np.quantile(samples, 0.975)), 5),
        }

    return {
        "n_pairs": int(n),
        "positive_rate": round(float(np.mean(yt)), 5),
        "macro_f1": _pack(macro_f1, boot_f1),
        "pr_auc": _pack(pr_auc, boot_ap),
        "ece": _pack(ece, boot_ece),
    }


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, bool]:
    """Compute Spearman correlation, returning (0.0, True) when either vector is constant."""
    if x.size < 2 or np.all(x == x[0]) or np.all(y == y[0]):
        return 0.0, True
    res = spearmanr(x, y)
    corr = float(res.statistic)  # type: ignore[union-attr]
    if math.isnan(corr):
        return 0.0, True
    return corr, False


def evaluate_proficiency(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    element_ids: Sequence[str],
    occ_ids: Sequence[str],
    standard_errors: Sequence[float | None] | np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate O*NET proficiency regression against per-skill ranking and human-rater SE floor."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    abs_err = np.abs(yt - yp)
    sq_err = (yt - yp) ** 2

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(sq_err)))
    pooled_rho, _ = _safe_spearman(yt, yp)

    by_skill: dict[str, list[int]] = defaultdict(list)
    by_occ: dict[str, list[int]] = defaultdict(list)
    for i, (el, occ) in enumerate(zip(element_ids, occ_ids, strict=True)):
        by_skill[el].append(i)
        by_occ[occ].append(i)

    within_skill_rhos: list[float] = []
    constant_skill_preds = 0
    for idxs in by_skill.values():
        idx_arr = np.asarray(idxs, dtype=np.int64)
        rho, was_const = _safe_spearman(yt[idx_arr], yp[idx_arr])
        within_skill_rhos.append(rho)
        if was_const:
            constant_skill_preds += 1

    within_occ_rhos: list[float] = []
    for idxs in by_occ.values():
        idx_arr = np.asarray(idxs, dtype=np.int64)
        rho, _ = _safe_spearman(yt[idx_arr], yp[idx_arr])
        within_occ_rhos.append(rho)

    # Compare MAE directly to O*NET human-rater Standard Error floor.
    se_arr = np.array(
        [np.nan if s is None else float(s) for s in standard_errors],
        dtype=np.float64,
    )
    valid_se = ~np.isnan(se_arr)
    mean_se = float(np.mean(se_arr[valid_se])) if np.any(valid_se) else float("nan")
    mae_to_se = (mae / mean_se) if (not math.isnan(mean_se) and mean_se > 0.0) else float("nan")

    # Low-SE vs High-SE MAE split.
    se_median = float(np.median(se_arr[valid_se])) if np.any(valid_se) else float("nan")
    low_se_mae = (
        float(np.mean(abs_err[valid_se & (se_arr <= se_median)]))
        if np.any(valid_se)
        else float("nan")
    )
    high_se_mae = (
        float(np.mean(abs_err[valid_se & (se_arr > se_median)]))
        if np.any(valid_se & (se_arr > se_median))
        else float("nan")
    )

    # Occupation-level bootstrap CIs for MAE and within-occupation Spearman.
    occ_keys = sorted(by_occ.keys())
    occ_maes = [float(np.mean(abs_err[np.asarray(by_occ[o], dtype=np.int64)])) for o in occ_keys]

    return {
        "n_rows": int(yt.size),
        "n_skills": len(by_skill),
        "n_occupations": len(by_occ),
        "mae": round(mae, 5),
        "mae_occ_bootstrap": bootstrap_ci(occ_maes, n_boot=n_boot, seed=seed),
        "rmse": round(rmse, 5),
        "pooled_spearman": round(pooled_rho, 5),
        "within_skill_spearman": bootstrap_ci(within_skill_rhos, n_boot=n_boot, seed=seed),
        "within_occupation_spearman": bootstrap_ci(within_occ_rhos, n_boot=n_boot, seed=seed),
        "constant_skill_predictions": constant_skill_preds,
        "mean_onet_standard_error": round(mean_se, 5) if not math.isnan(mean_se) else None,
        "mae_to_se_ratio": round(mae_to_se, 4) if not math.isnan(mae_to_se) else None,
        "low_se_mae": round(low_se_mae, 5) if not math.isnan(low_se_mae) else None,
        "high_se_mae": round(high_se_mae, 5) if not math.isnan(high_se_mae) else None,
    }


def evaluate_dos_similarity(
    pred_sim_matrix: np.ndarray,
    true_dos_matrix: np.ndarray,
    group_labels: Sequence[str],
    n_boot: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate pairwise similarity matrix against ground-truth DOS and group-recovery ARI."""
    n = pred_sim_matrix.shape[0]
    if pred_sim_matrix.shape != (n, n) or true_dos_matrix.shape != (n, n):
        raise ValueError("Similarity matrices must be square with matching shapes")
    if len(group_labels) != n:
        raise ValueError("group_labels length must match matrix dimension")

    tri_i, tri_j = np.triu_indices(n, k=1)
    pred_pairs = pred_sim_matrix[tri_i, tri_j]
    true_pairs = true_dos_matrix[tri_i, tri_j]
    overall_rho, _ = _safe_spearman(pred_pairs, true_pairs)

    # Occupation-level row Spearman (average correlation of each job's similarity profile).
    row_rhos: list[float] = []
    for idx in range(n):
        mask = np.ones(n, dtype=bool)
        mask[idx] = False
        rho, _ = _safe_spearman(pred_sim_matrix[idx, mask], true_dos_matrix[idx, mask])
        row_rhos.append(rho)

    # Job-family recovery ARI via average-linkage clustering on cosine distance.
    unique_groups = sorted(set(group_labels))
    n_clusters = len(unique_groups)
    dist = np.clip(1.0 - pred_sim_matrix, 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)
    if n_clusters >= 2 and n > n_clusters:
        clustering = AgglomerativeClustering(
            n_clusters=n_clusters,
            metric="precomputed",
            linkage="average",
        )
        pred_clusters = clustering.fit_predict(dist)
        ari = float(adjusted_rand_score(list(group_labels), pred_clusters))
    else:
        ari = 0.0

    return {
        "n_occupations": n,
        "n_pairs": int(pred_pairs.size),
        "n_groups": n_clusters,
        "pairwise_spearman": round(overall_rho, 5),
        "per_occupation_spearman": bootstrap_ci(row_rhos, n_boot=n_boot, seed=seed),
        "family_recovery_ari": round(ari, 5),
    }
