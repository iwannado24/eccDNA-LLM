# -*- coding: utf-8 -*-
"""Fast DeLong test (Sun & Xu 2014), O(n log n) / O(n) memory.
与 delong.delong_test(y_true, pa, pb) -> (auc_a, auc_b, p_value) 接口一致。
"""
import numpy as np
from scipy import stats


def _compute_midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=np.float64)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=np.float64)
    T2[J] = T
    return T2


def _fast_delong(preds_sorted, m):
    """preds_sorted: (k, n) 每行已按 正样本在前 排序；m = 正样本数。"""
    n = preds_sorted.shape[1] - m
    k = preds_sorted.shape[0]
    pos = preds_sorted[:, :m]
    neg = preds_sorted[:, m:]
    tx = np.empty([k, m]); ty = np.empty([k, n]); tz = np.empty([k, m + n])
    for r in range(k):
        tx[r, :] = _compute_midrank(pos[r, :])
        ty[r, :] = _compute_midrank(neg[r, :])
        tz[r, :] = _compute_midrank(preds_sorted[r, :])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    cov = sx / m + sy / n
    return aucs, cov


def fast_delong_test(y_true, pa, pb):
    y_true = np.asarray(y_true).astype(bool)
    pa = np.asarray(pa, dtype=np.float64)
    pb = np.asarray(pb, dtype=np.float64)
    if not (len(pa) == len(pb) == len(y_true)):
        raise ValueError("长度不一致")
    m = int(y_true.sum())
    if m == 0 or m == len(y_true):
        return np.nan, np.nan, np.nan
    # 正样本排前
    order = np.argsort(-y_true.astype(np.int8), kind="stable")
    preds = np.vstack([pa[order], pb[order]])
    aucs, cov = _fast_delong(preds, m)
    l = np.array([[1.0, -1.0]])
    var = float(np.dot(np.dot(l, cov), l.T).squeeze())
    if var <= 0:
        return aucs[0], aucs[1], np.nan
    z = abs(aucs[0] - aucs[1]) / np.sqrt(var)
    p = 2.0 * (1.0 - stats.norm.cdf(z))
    return float(aucs[0]), float(aucs[1]), float(p)


def delong_test_with_variance_floor(y_true, pa, pb):
    """Match the variance floor of the historical pairwise DeLong implementation."""
    labels = np.asarray(y_true, dtype=bool)
    order = np.concatenate((np.flatnonzero(labels), np.flatnonzero(~labels)))
    aucs, cov = _fast_delong(np.stack((np.asarray(pa)[order], np.asarray(pb)[order])), int(labels.sum()))
    variance = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = abs(aucs[0] - aucs[1]) / np.sqrt(max(variance, 1e-12))
    return float(aucs[0]), float(aucs[1]), float(2 * (1 - stats.norm.cdf(z)))
