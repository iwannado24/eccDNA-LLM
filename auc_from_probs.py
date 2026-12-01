#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从逐样本概率 + 标签复算 AUC/Acc/混淆矩阵（eval-only 通道的统一口径，2026-10-20 图5 迁移用）。

标签来源一律用大模型嵌入根的 test_y.npy（正在前、负在后，与全部基线脚本同序），
避免各模型各自重读 fasta 造成行序口径分叉。

用法:
  python auc_from_probs.py --probs test_cnn_probs.npy --y <某物种 test_y.npy> --out auc.txt
"""
import argparse
import os

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", required=True)
    ap.add_argument("--y", required=True, help="test_y.npy（与概率同序的标签）")
    ap.add_argument("--out", default="auc.txt")
    args = ap.parse_args()

    p = np.load(args.probs)
    y = np.load(args.y)
    assert len(p) == len(y), "概率 %d 与标签 %d 行数不符" % (len(p), len(y))
    auc = roc_auc_score(y, p)
    pred = (p > 0.5).astype(int)
    line = "AUC=%.4f Acc=%.4f CM=%s prob_std=%.3e" % (
        auc, accuracy_score(y, pred), confusion_matrix(y, pred).tolist(), float(p.std()))
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line)


if __name__ == "__main__":
    main()
