#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""【金标准·参考】评测_DeLong检验.py —— DeLong 检验（Sun & Xu 2014）比较两条相关 ROC 的 AUC。

来源：/data3/zyd/scripts/delong.py（服务器，与归档
      项目信息_弃用_20260901/服务器/指令/delong.py md5 一致）。
用途（阶段7 评测第 4 环）：两分类器在**同一批样本**上的预测分数是否显著不同
（配对样本相关结构，非独立两样本 z 检验）。被【评测_嵌入分类.py】调用做
"大模型 vs CNN 基线" 的 ΔAUC 显著性检验；也可命令行直接比对两个 npy。

算法（Sun & Xu 2014，与 pROC R 包一致）：
  AUC = mean(ψ(pa_pos, pa_neg))，ψ=I(pa>pb)+0.5*I(pa==pb)
  Var 由正/负样本结构分量 V10/V01 估计；z=(AUCa-AUCb)/SE → 双侧 p。

用法（库调用）:
  from 评测_DeLong检验 import delong_test
  auc_a, auc_b, p = delong_test(y_true, pred_a, pred_b)

用法（命令行）:
  python 评测_DeLong检验.py --y test_y.npy --pred-a caduceus_test_probs_rf.npy \
      --pred-b cnn_test_cnn_probs.npy
运行环境: numpy/scipy（任意 env）。
"""
import argparse
import numpy as np
from scipy import stats


def _psi(pa, pb):
    """逐元素 I(pa>pb) + 0.5*I(pa==pb)"""
    return (pa > pb).astype(float) + 0.5 * (pa == pb).astype(float)


def delong_test(y_true, pa, pb):
    """DeLong 检验。y_true: 0/1 标签；pa, pb: 两分类器在相同样本上的预测分数。
    返回 (auc_a, auc_b, p_value)。"""
    y_true = np.asarray(y_true, dtype=bool)
    pa = np.asarray(pa, dtype=float)
    pb = np.asarray(pb, dtype=float)
    if len(pa) != len(pb) or len(pa) != len(y_true):
        raise ValueError("pa/pb/y_true 长度不一致")
    pos = np.where(y_true)[0]
    neg = np.where(~y_true)[0]
    n1, n0 = len(pos), len(neg)
    if n1 == 0 or n0 == 0:
        return np.nan, np.nan, np.nan

    P = pos[:, None]   # (n1, 1)
    N = neg[None, :]   # (1, n0)
    Sa = _psi(pa[P], pa[N])   # 分类器 A 的正负成对比较矩阵 (n1, n0)
    Sb = _psi(pb[P], pb[N])   # 分类器 B
    auc_a = Sa.mean()
    auc_b = Sb.mean()

    # 结构分量：V10（每个正样本）与 V01（每个负样本）
    v10_a, v01_a = Sa.mean(axis=1), Sa.mean(axis=0)
    v10_b, v01_b = Sb.mean(axis=1), Sb.mean(axis=0)

    var_a = np.var(v10_a, ddof=1) / n1 + np.var(v01_a, ddof=1) / n0
    var_b = np.var(v10_b, ddof=1) / n1 + np.var(v01_b, ddof=1) / n0
    cov = (np.cov(v10_a, v10_b, ddof=1)[0, 1] / n1 +
           np.cov(v01_a, v01_b, ddof=1)[0, 1] / n0)

    se = np.sqrt(max(var_a + var_b - 2 * cov, 1e-12))
    z = (auc_a - auc_b) / se
    p = 2.0 * (1.0 - stats.norm.cdf(abs(z)))
    return auc_a, auc_b, p


def main():
    ap = argparse.ArgumentParser(description="DeLong 检验：比较两条相关 ROC 的 AUC")
    ap.add_argument("--y", required=True, help="标签 npy（0/1）")
    ap.add_argument("--pred-a", required=True, help="分类器 A 概率 npy")
    ap.add_argument("--pred-b", required=True, help="分类器 B 概率 npy")
    args = ap.parse_args()
    y = np.load(args.y)
    pa = np.load(args.pred_a)
    pb = np.load(args.pred_b)
    a, b, p = delong_test(y, pa, pb)
    print("AUC_A=%.4f  AUC_B=%.4f  ΔAUC=%.4f  p=%.6g  显著=%s"
          % (a, b, a - b, p, "是" if p < 0.05 else "否"))


if __name__ == "__main__":
    main()
