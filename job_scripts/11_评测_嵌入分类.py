#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""【金标准·参考】评测_嵌入分类.py —— 嵌入下游分类器（RF 主 + LogReg 次）→ AUC/Acc/混淆矩阵/DeLong。

来源：/data3/zyd/scripts/train_dnabert2_cls.py（服务器，与归档
      脚本/本地/图3/模型评测脚本/被动调用脚本/train_dnabert2_cls.py md5 一致）。
用途（阶段7 评测第 3 环）：消费【10_评测_大模型嵌入.py】的 {train,test}_emb.npy / {train,test}_y.npy：
  - RF（500 棵树，random_state=42）为主分类器，LogReg（max_iter=2000）为次
  - 输出 test AUC/Acc/混淆矩阵 + 每样本概率 test_probs_rf.npy / test_probs_lr.npy
  - 若存在 CNN 概率（--cnn_probs，默认 test_cnn_probs.npy，由【09_评测_CNN基线.py】产出），
    做 DeLong 配对检验（vs CNN 基线，p<0.05 显著）
  - 结果写入 results.txt
关键坑：
  - 同一 train/test 分区、正样本在前（与 CNN 同序）——嵌入与 CNN 可逐样本配对比较
  - cnn_probs 长度与 yte 不一致时跳过 DeLong（不报错）
  - DeLong 算法见【12_评测_DeLong检验.py】。因金标准文件名带数字前缀（Python 标识符不能以
    数字开头），本脚本用 importlib 按文件名后缀动态加载同目录金标准版，找不到时回退服务器
    delong.py（/data3/zyd/scripts/delong.py）。

用法:
  python 评测_嵌入分类.py --emb_dir $ECCDNA_ROOT/05_results/gh_single_all_512/caduceus \
      --cnn_probs $ECCDNA_ROOT/05_results/gh_single_all_512/cnn/test_cnn_probs.npy
运行环境: numpy/sklearn/scipy（cnn 或 caduceus env 均可）；DeLong 模块自动加载见关键坑。
"""
import argparse
import importlib.util
import os

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score


def _load_delong():
    """加载 DeLong 模块：优先同目录金标准版（任意数字前缀），回退服务器 delong.py。"""
    here = os.path.dirname(os.path.abspath(__file__))
    for fn in sorted(os.listdir(here)):
        if fn.endswith("评测_DeLong检验.py"):
            spec = importlib.util.spec_from_file_location("gs_delong", os.path.join(here, fn))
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

    lines = ["=== 零样本嵌入 + 下游分类器 ===",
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
