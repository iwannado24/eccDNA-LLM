#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""4merlr_baseline.py —— 传统组成序列特征基线（4-mer 频率 + 逻辑回归）。

定位
----
图3 现有两个**任务特异性基准模型**：CNN（`cnn_baseline_v2.py`）与 DeepBind
（`deepbind_baseline_v2.py`），二者均为「从零训练的卷积小模型」（见《材料与方法v3.2》
§2.9.1 的四条资格标准）。本脚本提供**另一族**的传统基线：以 **4-mer 频率**为特征的
**L2 逻辑回归**，其唯一能利用的信息是**序列组成**（碱基百分比），**不含任何碱基顺序/
位置信息**（k-mer 计数对窗口位置不敏感）。
用途：作为「只看组成、不看位置」的对照——若它明显低于 CNN，则说明**位置信息对
eccDNA 判别至关重要**；本例中正是论文可用的讨论点。

设计来源
--------
`主图/图表3_模型性能/传统基线模型方案说明.md`（**仅作参考**），并按本项目既有约定改造：
  · 固定全部随机性（seed），复现判据＝同参数跑两遍 `test_4merlr_probs.npy` md5 一致
    （见根 `CLAUDE.md`「生成结果必须可复现」）；
  · 读 FASTA 与 CNN / 大模型嵌入脚本一致：**剔除含 N 的整条序列**、
    **正样本在前、负样本在后**（保证与 CNN 逐样本配对）；
  · 产物**分开命名**，不与 CNN / DeepBind 产物混淆；逐样本概率供 `12_评测_DeLong检验.py`
    做「本基线 vs CNN」的配对检验。

特征
----
4⁴ = 256 个 4-mer；按反向互补（revcomp）合并为 **136 个 canonical 4-mer**；
每条序列输出 136 维**频率**（各 canonical 计数 ÷ 有效窗口总数），**跳过含 N 的窗口**。
频率归一化 ⇒ 不同序列长度（128 / 256 / … / 4096 bp）可直接比较。

模型与训练协议
--------------
L2 逻辑回归（lbfgs，max_iter=2000）；在训练集上做 5 折分层交叉验证
（StratifiedKFold, shuffle=True, random_state=42），在 C ∈ {0.01,0.1,1,10,100} 中按
roc_auc 选优；以最优 C 在**全训练集**重训；于**独立测试集**评估（概率阈值 0.5）。
⛔ `GridSearchCV(n_jobs=1)` 是为「同参数两遍结果逐字节一致」而设；136 维 × 25 折的
拟合开销可忽略，无需并行。

指标
----
AUC（主）、Accuracy、Precision、Recall、F1、MCC + 混淆矩阵。

用法
----
  python 4merlr_baseline.py --train_dir <dir> --test_dir <dir> [--seq_len 512] [--seed 42]
  其中 <dir> 内含 positive.fa 与 negative.fa。

输出（当前工作目录）
--------------------
  test_4merlr_probs.npy   逐样本概率（正样本在前，供 DeLong 配对）
  best_logreg_model.pkl   训练好的逻辑回归模型
  自检结果.txt             机器可读摘要（原子写：.tmp → os.replace）
  stdout 由驱动重定向到 train.log；末尾含一行可 grep 的 `[4merLR] ...` 摘要。

运行环境：仅需 numpy / scikit-learn / biopython。
服务器 ~/miniconda3/envs/cnn/bin/python 即满足（与 CNN / DeepBind 基线同环境）。
"""

import argparse
import datetime
import itertools
import os
import pickle
import warnings

import numpy as np
from Bio import SeqIO
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score, recall_score,
    f1_score, matthews_corrcoef, confusion_matrix,
)

warnings.filterwarnings('ignore')

# ============================================
# 0. 常量与落盘文件名
# ============================================
BASES = ['A', 'C', 'G', 'T']
_COMP = {'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C'}

SEED = 42                       # 逻辑回归与 CV 的默认种子（CLI 可覆盖）
C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
N_SPLITS = 5                    # 5 折分层交叉验证
MAX_ITER = 2000

PROBS_NPY = "test_4merlr_probs.npy"
MODEL_PKL = "best_logreg_model.pkl"
SELFCHECK = "自检结果.txt"

# 训练退化（"塌缩"）判据 —— 与其他基线同款（prob_std < 1e-5）。
# 逻辑回归在 136 维上极少退化为常数解，此处仅作回归护栏、如实记录。
DEGENERATE_STD = 1e-5


# ============================================
# 1. 4-mer canonical 词表（反向互补合并）
# ============================================
def revcomp(kmer):
    """反向互补。只对 ACGT 合法（窗口含其它字符时在特征提取处被跳过）。"""
    return ''.join(_COMP[b] for b in reversed(kmer))


def build_canonical(k):
    """生成 canonical k-mer 词表与映射。

    每个 k-mer 映射到 {kmer, revcomp(kmer)} 中字典序较小者（DNA 双链等价）。
    k=4 时 ⇒ 256 个 k-mer 合并为 **136** 个 canonical。
    返回 (cmap: kmer→canonical, idx: canonical→列号, canonical 列表)。
    """
    all_kmers = [''.join(p) for p in itertools.product(BASES, repeat=k)]
    cmap = {km: min(km, revcomp(km)) for km in all_kmers}
    canonical = sorted(set(cmap.values()))
    idx = {km: i for i, km in enumerate(canonical)}
    return cmap, idx, canonical


def kmer_freq(seq, cmap, idx, n_feat, k):
    """单条序列的 k-mer 频率向量（长度 n_feat，和≈1）。

    跳过错任何非 ACGT 字符（含 N）的窗口；全无有效窗口时返回全 0。
    """
    seq = seq.upper()
    counts = np.zeros(n_feat, dtype=np.float64)
    total = 0
    for i in range(len(seq) - k + 1):
        km = seq[i:i + k]
        c = cmap.get(km)          # 含 N 或其它字符 ⇒ None ⇒ 跳过
        if c is None:
            continue
        counts[idx[c]] += 1.0
        total += 1
    if total == 0:
        return counts
    return counts / total


# ============================================
# 2. 数据加载（与 CNN / 嵌入脚本同约定）
# ============================================
def read_fasta_sequences(filepath):
    """读取单个 FASTA（正或负），返回序列列表。剔除**含 N 的整条序列**（与 CNN 一致）。"""
    sequences = []
    for record in SeqIO.parse(filepath, "fasta"):
        seq = str(record.seq).upper()
        if 'N' not in seq:
            sequences.append(seq)
    return sequences


def build_dataset_from_folder(folder, cmap, idx, n_feat, k):
    """从文件夹构建 X, y。顺序 = 正样本在前、负样本在后（与 CNN 一致，可逐样本配对）。"""
    pos_file = os.path.join(folder, "positive.fa")
    neg_file = os.path.join(folder, "negative.fa")
    if not os.path.exists(pos_file) or not os.path.exists(neg_file):
        raise FileNotFoundError(f"在 {folder} 中找不到 positive.fa 或 negative.fa")

    pos_seqs = read_fasta_sequences(pos_file)
    neg_seqs = read_fasta_sequences(neg_file)
    print(f"  [加载] 正样本: {len(pos_seqs)}, 负样本: {len(neg_seqs)}")

    X = np.empty((len(pos_seqs) + len(neg_seqs), n_feat), dtype=np.float64)
    y = np.empty(len(pos_seqs) + len(neg_seqs), dtype=np.int64)
    r = 0
    for seq in pos_seqs:
        X[r] = kmer_freq(seq, cmap, idx, n_feat, k); y[r] = 1; r += 1
    for seq in neg_seqs:
        X[r] = kmer_freq(seq, cmap, idx, n_feat, k); y[r] = 0; r += 1
    return X, y


# ============================================
# 3. 主流程
# ============================================
def main():
    ap = argparse.ArgumentParser(
        description="传统组成序列特征基线（4-mer 频率 + 逻辑回归）")
    ap.add_argument("--train_dir", required=True,
                    help="训练集文件夹（内含 positive.fa 与 negative.fa）")
    ap.add_argument("--test_dir", required=True,
                    help="测试集文件夹（内含 positive.fa 与 negative.fa）")
    ap.add_argument("--seq_len", type=int, default=512,
                    help="数据集序列长度(bp)，仅用于记录与对齐（特征已长度无关，默认 512）")
    ap.add_argument("--seed", type=int, default=SEED,
                    help="随机种子；固定后结果可复现（默认 42）")
    ap.add_argument("--k", type=int, default=4,
                    help="k-mer 长度（默认 4）")
    ap.add_argument("--C-grid", type=str, default=",".join(str(c) for c in C_GRID),
                    help="逻辑回归 C 的候选，逗号分隔（默认 0.01,0.1,1,10,100）")
    args = ap.parse_args()

    C_grid = [float(c) for c in args.C_grid.split(",") if c.strip()]
    k = args.k

    cmap, idx, canonical = build_canonical(k)
    n_feat = len(canonical)

    print(f"[脚本] 4merlr_baseline.py  k={k}  seed={args.seed}")
    print(f"[特征] canonical {k}-mer 数 = {n_feat}（{len(BASES)**k} 个原始 {k}-mer 反向互补合并）")
    print(f"[配置] C 候选 = {C_grid}  5 折分层 CV 选优  阈值 0.5  max_iter={MAX_ITER}")

    print("\n[加载数据]")
    print(f"  训练集: {args.train_dir}")
    X_train, y_train = build_dataset_from_folder(args.train_dir, cmap, idx, n_feat, k)
    print(f"  测试集: {args.test_dir}")
    X_test, y_test = build_dataset_from_folder(args.test_dir, cmap, idx, n_feat, k)
    print(f"\n[数据概要] 训练集: {X_train.shape[0]} 条, 测试集: {X_test.shape[0]} 条, "
          f"特征 {n_feat} 维")

    # ---- 5 折 CV 选 C（n_jobs=1 保确定性）----
    print("\n" + "=" * 60)
    print("步骤1: 5 折分层交叉验证选择最佳 C")
    print("=" * 60)
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    gs = GridSearchCV(
        LogisticRegression(penalty='l2', solver='lbfgs', max_iter=MAX_ITER,
                           random_state=SEED),
        {'C': C_grid}, cv=cv, scoring='roc_auc', n_jobs=1, refit=True,
    )
    gs.fit(X_train, y_train)
    best_C = gs.best_params_['C']
    cv_auc = float(gs.best_score_)
    print(f"  ✅ 最佳 C = {best_C}   CV AUC = {cv_auc:.4f}")

    # ---- 独立测试集评估 ----
    print("\n" + "=" * 60)
    print("步骤2: 在独立测试集上评估")
    print("=" * 60)
    model = gs.best_estimator_
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba > 0.5).astype(int)

    auc = float(roc_auc_score(y_test, proba))
    acc = float(accuracy_score(y_test, pred))
    prec = float(precision_score(y_test, pred, zero_division=0))
    rec = float(recall_score(y_test, pred, zero_division=0))
    f1 = float(f1_score(y_test, pred, zero_division=0))
    mcc = float(matthews_corrcoef(y_test, pred))
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()

    print(f"  测试集样本数: {len(y_test)}")
    print(f"  AUC:              {auc:.4f}")
    print(f"  准确率 (Accuracy): {acc:.4f}")
    print(f"  Precision:        {prec:.4f}")
    print(f"  Recall:           {rec:.4f}")
    print(f"  F1:               {f1:.4f}")
    print(f"  MCC:              {mcc:.4f}")
    print(f"  混淆矩阵: [[{tn:4d}, {fp:4d}], [{fn:4d}, {tp:4d}]]")
    print("=" * 60)

    # ---- 落盘 ----
    np.save(PROBS_NPY, proba.astype(np.float64))
    with open(MODEL_PKL, "wb") as f:
        pickle.dump(model, f)
    n_uniq = int(len(np.unique(proba)))
    prob_std = float(np.std(proba))
    verdict = "训练失败" if prob_std < DEGENERATE_STD else "OK"
    print(f"  已保存 {PROBS_NPY} (unique 概率值 {n_uniq}, prob_std={prob_std:.3e})")

    # 机器可读摘要行：驱动用 `grep -E '^\[4merLR\]'` 取（锚定，避免误取他行）
    print(f"  [4merLR] AUC={auc:.4f} Acc={acc:.4f} P={prec:.4f} R={rec:.4f} "
          f"F1={f1:.4f} MCC={mcc:.4f} C={best_C} cv_auc={cv_auc:.4f} "
          f"prob_std={prob_std:.3e} 判定={verdict}")

    # 原子写自检文件：先写 .tmp 再 os.replace —— 半截文件不会留在终态名上
    tmp = SELFCHECK + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("model: 4merlr\n")
        f.write("script: 4merlr_baseline.py\n")
        f.write("seq_len: %d\n" % args.seq_len)
        f.write("seed: %d\n" % args.seed)
        f.write("k: %d\n" % k)
        f.write("n_features: %d\n" % n_feat)
        f.write("n_train: %d\nn_test: %d\n" % (len(y_train), len(y_test)))
        f.write("C_best: %s\n" % best_C)
        f.write("cv_auc: %.4f\n" % cv_auc)
        f.write("auc: %.4f\nacc: %.4f\nprecision: %.4f\nrecall: %.4f\n"
                "f1: %.4f\nmcc: %.4f\n" % (auc, acc, prec, rec, f1, mcc))
        f.write("cm: [[%d, %d], [%d, %d]]\n" % (tn, fp, fn, tp))
        f.write("prob_std: %.6e\nunique: %d\n" % (prob_std, n_uniq))
        f.write("verdict: %s\n" % ("DEGENERATE" if prob_std < DEGENERATE_STD else "OK"))
        f.write("criterion: prob_std < %g -> 退化（护栏）\n" % DEGENERATE_STD)
        f.write("finished_at: %s\n" % datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    os.replace(tmp, SELFCHECK)


if __name__ == "__main__":
    main()
