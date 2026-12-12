"""Pessimistic malformed-output scoring, held-out threshold calibration, Clopper-Pearson CIs,
cluster-stratified bootstrap CIs, DeLong AUROC tests, and Krippendorff's alpha."""

from __future__ import annotations

import collections
import math
from typing import Sequence

import numpy as np
from scipy import stats as sp_stats
from sklearn.metrics import average_precision_score, roc_auc_score


def pessimistic_scores(y_true: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Score malformed/NaN predictions pessimistically as errors:
    - Missing positive (y=1) receives -inf-equivalent (guaranteed false negative / miss).
    - Missing negative (y=0) receives +inf-equivalent (guaranteed false positive).
    Returns (adjusted_scores, n_nan_pos, n_nan_neg).
    """
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=np.float64).copy()
    bad = ~np.isfinite(s)
    n_nan_pos = int(np.sum(bad & (y == 1)))
    n_nan_neg = int(np.sum(bad & (y == 0)))
    if np.any(bad):
        finite_vals = s[np.isfinite(s)]
        lo = float(np.min(finite_vals) - 10.0) if len(finite_vals) else -10.0
        hi = float(np.max(finite_vals) + 10.0) if len(finite_vals) else 10.0
        s[bad & (y == 1)] = lo
        s[bad & (y == 0)] = hi
    return s, n_nan_pos, n_nan_neg


def select_heldout_threshold(cal_neg_scores: np.ndarray, target_fpr: float) -> float:
    """Select the smallest threshold t so empirical FPR on calibration negatives is <= target_fpr."""
    s_raw = np.asarray(cal_neg_scores, dtype=np.float64)
    n = len(s_raw)
    if n == 0:
        return 1.0
    max_fp = int(np.floor(target_fpr * n))
    finite = s_raw[np.isfinite(s_raw)]
    n_nan = n - len(finite)
    rem_fp = max_fp - n_nan
    if rem_fp < 0:
        return float(np.max(finite) + 1e-6) if len(finite) else 1.0
    if rem_fp >= len(finite):
        return float(np.min(finite) - 1e-9)
    kth = len(finite) - 1 - rem_fp
    cand = float(np.partition(finite, kth)[kth])
    eps = 1e-9
    thr = float(np.nextafter(cand, np.inf)) if int(np.sum(finite >= cand)) > rem_fp else cand
    if int(np.sum(finite >= thr)) > rem_fp:
        higher = finite[finite > cand]
        thr = (
            float(np.min(higher))
            if len(higher) <= rem_fp and len(higher) > 0
            else float(cand + max(eps, abs(cand) * 1e-7))
        )
    return thr


def oracle_tpr_at_fpr(pos_scores: np.ndarray, neg_scores: np.ndarray, target_fpr: float) -> tuple[float, float, int]:
    """Conservative tie-aware TPR at <= target_fpr (scoring malformed outputs pessimistically)."""
    thr = select_heldout_threshold(neg_scores, target_fpr)
    p_raw = np.asarray(pos_scores, dtype=np.float64)
    n_raw = np.asarray(neg_scores, dtype=np.float64)
    tp = int(np.sum(np.isfinite(p_raw) & (p_raw >= thr)))
    fp = int(np.sum((~np.isfinite(n_raw)) | (n_raw >= thr)))
    return tp / max(1, len(p_raw)), fp / max(1, len(n_raw)), fp


def clopper_pearson_ci_pct(k: int, n: int, digits: int = 1) -> list[float]:
    """Exact two-sided 95% Clopper-Pearson confidence interval in percentage points."""
    if n <= 0:
        return [0.0, 100.0]
    lo = 0.0 if k == 0 else float(sp_stats.beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(sp_stats.beta.ppf(0.975, k + 1, n - k))
    return [round(lo * 100.0, digits), round(hi * 100.0, digits)]


def compute_ranking_metrics(pos_scores: np.ndarray, neg_scores: np.ndarray) -> dict[str, float]:
    y = np.concatenate([np.ones(len(pos_scores), dtype=int), np.zeros(len(neg_scores), dtype=int)])
    s_raw = np.concatenate([np.asarray(pos_scores, dtype=np.float64), np.asarray(neg_scores, dtype=np.float64)])
    s_fc, n_nan_pos, n_nan_neg = pessimistic_scores(y, s_raw)
    return {
        "auroc": float(roc_auc_score(y, s_fc)),
        "pauroc_05": float(roc_auc_score(y, s_fc, max_fpr=0.05)),
        "pr_auc": float(average_precision_score(y, s_fc)),
        "n_nan_pos": n_nan_pos,
        "n_nan_neg": n_nan_neg,
    }


def cluster_bootstrap_ci(
    pos_scores: np.ndarray,
    pos_groups: Sequence[str],
    neg_scores: np.ndarray,
    neg_groups: Sequence[str],
    threshold: float | None = None,
    cal_neg_scores: np.ndarray | None = None,
    cal_neg_groups: Sequence[str] | None = None,
    target_fpr: float = 0.005,
    n_boot: int = 1000,
    seed: int = 13,
) -> dict[str, list[float]]:
    """Cluster-stratified bootstrap 95% CIs for AUROC, held-out TPR/FPR, and oracle TPR."""
    rng = np.random.default_rng(seed)

    def _group_strata(scores: np.ndarray, groups: Sequence[str]) -> list[np.ndarray]:
        by_g: dict[str, list[float]] = collections.defaultdict(list)
        for s, g in sorted(zip(scores, groups), key=lambda x: (str(x[1]), float(x[0]) if np.isfinite(x[0]) else -999.0)):
            by_g[str(g)].append(float(s))
        by_len: dict[int, list[list[float]]] = collections.defaultdict(list)
        for k in sorted(by_g.keys()):
            vals = by_g[k]
            by_len[len(vals)].append(vals)
        return [np.asarray(by_len[L], dtype=np.float64) for L in sorted(by_len.keys())]

    def _draw(strata: list[np.ndarray]) -> np.ndarray:
        if len(strata) == 1:
            mat = strata[0]
            return mat[rng.integers(0, len(mat), len(mat))].ravel()
        return np.concatenate([mat[rng.integers(0, len(mat), len(mat))].ravel() for mat in strata])

    pos_s = _group_strata(np.asarray(pos_scores, dtype=np.float64), pos_groups)
    neg_s = _group_strata(np.asarray(neg_scores, dtype=np.float64), neg_groups)
    cal_s = (
        _group_strata(np.asarray(cal_neg_scores, dtype=np.float64), cal_neg_groups)
        if cal_neg_scores is not None and cal_neg_groups is not None
        else None
    )

    aurocs, tprs_held, fprs_held, tprs_ora = [], [], [], []
    for _ in range(n_boot):
        p_samp = _draw(pos_s)
        n_samp = _draw(neg_s)
        p_fc = np.where(np.isfinite(p_samp), p_samp, -1e9)
        n_fc = np.where(np.isfinite(n_samp), n_samp, 1e9)
        n_sorted = np.sort(n_fc)
        r_idx = np.searchsorted(n_sorted, p_fc, side="right")
        l_idx = np.searchsorted(n_sorted, p_fc, side="left")
        aurocs.append(float(np.sum(r_idx + l_idx)) / (2.0 * len(p_fc) * len(n_sorted)))

        max_fps = int(math.floor(target_fpr * len(n_sorted)))
        if max_fps < len(n_sorted):
            cand_thr = float(n_sorted[len(n_sorted) - 1 - max_fps])
            ora_thr = math.nextafter(cand_thr, math.inf) if int(np.sum(n_sorted >= cand_thr)) > max_fps else cand_thr
        else:
            ora_thr = -math.inf
        tprs_ora.append(float(np.mean(p_fc >= ora_thr)))

        if cal_s is not None:
            thr_b = select_heldout_threshold(_draw(cal_s), target_fpr)
        else:
            thr_b = threshold
        if thr_b is not None:
            tprs_held.append(float(np.mean(p_fc >= thr_b)))
            fprs_held.append(float(np.mean(n_fc >= thr_b)))

    def _ci(vals: list[float]) -> list[float]:
        if not vals:
            return [float("nan"), float("nan")]
        return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]

    return {
        "auroc_ci95": _ci(aurocs),
        "tpr_heldout_ci95": _ci(tprs_held),
        "fpr_heldout_ci95": _ci(fprs_held),
        "tpr_oracle_ci95": _ci(tprs_ora),
    }


def delong_roc_test(y_true: np.ndarray, scores_a: np.ndarray, scores_b: np.ndarray) -> tuple[float, float]:
    """Two-sided DeLong z-test comparing correlated AUROCs on the same examples."""
    y = np.asarray(y_true, dtype=int)
    sa, _, _ = pessimistic_scores(y, scores_a)
    sb, _, _ = pessimistic_scores(y, scores_b)
    pos_mask = y == 1
    neg_mask = y == 0
    m = int(np.sum(pos_mask))
    n = int(np.sum(neg_mask))
    if m == 0 or n == 0:
        return 0.0, 1.0

    def _struct(pos_x: np.ndarray, neg_x: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        all_x = np.concatenate([pos_x, neg_x])
        ranks = sp_stats.rankdata(all_x, method="average")
        r_pos, r_neg = ranks[:m], ranks[m:]
        auc = float((np.sum(r_pos) - m * (m + 1) / 2.0) / (m * n))
        v10 = (r_pos - sp_stats.rankdata(pos_x, method="average")) / n
        v01 = 1.0 - (r_neg - sp_stats.rankdata(neg_x, method="average")) / m
        return auc, v10, v01

    auc_a, v10_a, v01_a = _struct(sa[pos_mask], sa[neg_mask])
    auc_b, v10_b, v01_b = _struct(sb[pos_mask], sb[neg_mask])
    cov = np.cov(np.vstack([v10_a, v10_b]), ddof=1) / m + np.cov(np.vstack([v01_a, v01_b]), ddof=1) / n
    var_diff = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    diff = auc_a - auc_b
    if var_diff <= 1e-15:
        return diff, (1.0 if abs(diff) < 1e-12 else 0.0)
    z = diff / np.sqrt(var_diff)
    return float(diff), float(2.0 * sp_stats.norm.sf(abs(z)))


def krippendorff_alpha_interval(ratings_matrix: np.ndarray) -> float:
    """Exact interval Krippendorff's alpha across N items x M raters (complete rows)."""
    mat = np.asarray(ratings_matrix, dtype=np.float64)
    valid = np.all(np.isfinite(mat), axis=1)
    M = mat[valid]
    n, r = M.shape
    if n < 2 or r < 2:
        return float("nan")
    diffs = [np.mean((M[:, i] - M[:, j]) ** 2) for i in range(r) for j in range(i + 1, r)]
    do = float(np.mean(diffs))
    de = float(2.0 * np.var(M.ravel(), ddof=1))
    return float(1.0 - do / max(de, 1e-12))
