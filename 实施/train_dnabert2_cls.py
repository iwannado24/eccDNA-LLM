#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DNABERT-2 下游分类器（按 测评.pdf 方法论）：RF(主) + LogReg(次)。
输出 test AUC/Acc/混淆矩阵 + 每样本概率 + DeLong 检验(vs CNN 基线)。
用法: python train_dnabert2_cls.py [--emb_dir .] [--cnn_probs test_cnn_probs.npy]
"""
import argparse
import importlib.util
import os

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score


def _load_delong():
    """加载 DeLong 模块：仓库根的 12_评测_DeLong检验.py（文件名带数字前缀，不能直接 import）；
    回退服务器布局的 delong.py。"""
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(here)
    for d in (repo, here):
        for fn in sorted(os.listdir(d)):
            if fn.endswith("评测_DeLong检验.py"):
                spec = importlib.util.spec_from_file_location("gs_delong", os.path.join(d, fn))
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod
    import delong  # 服务器布局回退
    return delong


delong_test = _load_delong().delong_test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb_dir", default=".", help="嵌入 npy 所在目录")
    ap.add_argument("--cnn_probs", default="test_cnn_probs.npy", help="CNN 基线 test 逐样本概率")
    args = ap.parse_args()

    Xtr = np.load(os.path.join(args.emb_dir, "train_emb.npy"))
    ytr = np.load(os.path.join(args.emb_dir, "train_y.npy"))
    Xte = np.load(os.path.join(args.emb_dir, "test_emb.npy"))
    yte = np.load(os.path.join(args.emb_dir, "test_y.npy"))
    print("train %s (正%d) / test %s (正%d)" % (Xtr.shape, int(ytr.sum()), Xte.shape, int(yte.sum())))

    # ---- RF（主）----
    rf = RandomForestClassifier(n_estimators=500, random_state=42, n_jobs=-1)
    rf.fit(Xtr, ytr)
    p_rf = rf.predict_proba(Xte)[:, 1]
    auc_rf = roc_auc_score(yte, p_rf)
    cm_rf = confusion_matrix(yte, (p_rf > 0.5).astype(int))
    acc_rf = accuracy_score(yte, (p_rf > 0.5).astype(int))

    # ---- LogReg（次）----
    lr = LogisticRegression(max_iter=2000, random_state=42)
    lr.fit(Xtr, ytr)
    p_lr = lr.predict_proba(Xte)[:, 1]
    auc_lr = roc_auc_score(yte, p_lr)
    acc_lr = accuracy_score(yte, (p_lr > 0.5).astype(int))

    np.save(os.path.join(args.emb_dir, "test_probs_rf.npy"), p_rf)
    np.save(os.path.join(args.emb_dir, "test_probs_lr.npy"), p_lr)

    lines = ["=== DNABERT-2 零样本嵌入 + 下游分类器 ===",
             "RF    : AUC=%.4f  Acc=%.4f  CM=%s" % (auc_rf, acc_rf, cm_rf.tolist()),
             "LogReg: AUC=%.4f  Acc=%.4f" % (auc_lr, acc_lr)]
    print("\n".join(lines))

    # ---- DeLong vs CNN ----
    if os.path.exists(args.cnn_probs):
        p_cnn = np.load(args.cnn_probs)
        if len(p_cnn) == len(yte):
            a_rf, a_cnn, pval = delong_test(yte, p_rf, p_cnn)
            a_lr, _, pval_lr = delong_test(yte, p_lr, p_cnn)
            dl = ("DeLong(RF vs CNN): ΔAUC=%.4f (%.4f-%.4f)  p=%.6g 显著=%s\n"
                  "DeLong(LogReg vs CNN): ΔAUC=%.4f  p=%.6g 显著=%s"
                  % (a_rf - a_cnn, a_rf, a_cnn, pval, "是" if pval < 0.05 else "否",
                     a_lr - a_cnn, pval_lr, "是" if pval_lr < 0.05 else "否"))
            print(dl)
            lines.append(dl)
        else:
            print("!! cnn_probs 长度不匹配，跳过 DeLong")
    else:
        print("未找到 %s，跳过 DeLong" % args.cnn_probs)

    with open(os.path.join(args.emb_dir, "results.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("已写 results.txt")


if __name__ == "__main__":
    main()
