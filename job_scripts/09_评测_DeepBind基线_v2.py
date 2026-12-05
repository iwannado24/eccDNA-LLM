#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""【实施】deepbind_baseline.py —— DeepBind 基线（第 6 个模型）。

骨架**逐行复制**自 `09_评测_CNN基线.py`
（= 服务器 /data3/zyd/scripts/cnn_baseline.py，md5 `aafaae52`）。
为保住"512 批与长度梯度的 CNN 结果出自同一份金标准代码"这个可复现性前提，
**不修改 09**，而是新写本脚本；两者除下列 4 处差异外必须保持一致。

## 与 09 的差异清单（仅此 4 处）

  1. 模型类          SimpleCNN → DeepBind
  2. 落盘文件名      best_cnn_model.pth  → best_deepbind_model.pth
                     test_cnn_probs.npy  → test_deepbind_probs.npy
                     ⛔ **故意不叫 test_cnn_probs.npy**，避免与 CNN 基线的产物混淆/误取
  3. one-hot 编码    非 ACGT 字符（含 N）与 padding 位置填 **0.25**（09 填 0.0）
                     —— 依据原文 "one-of-four encoding，N 与 padding 填 0.25"
  4. 追加            训练崩溃自检（prob_std）+ 一行机器可读摘要 + `自检结果.txt`

协议常量（BATCH_SIZE / EPOCHS_PER_FOLD / EARLY_STOP_PATIENCE / N_FOLDS /
LEARNING_RATE / DROPOUT_CANDIDATES）**从 09 导入而非重定义**，并带断言护栏：
09 若被改动，本脚本立刻报错，逼迫人工复核，而不是静默分叉。

## DeepBind 架构（Alipanahi et al. 2015, Nat Biotechnol）

    f(s) = net_w( pool( rect_b( conv_M(s) ) ) )

  padded one-hot → Conv1d(4→d, kernel=m, padding=m-1)
      · 卷积核 (d, 4, m) 即原文的 m×4 motif detector 矩阵（**不受 PWM/概率约束**）
      · conv 的 bias 即原文 rect 层的每检测器阈值 b_k
  → ReLU → **全局 max 池化（无参数）** → Dropout
  → Linear(d→32) + ReLU → Linear(32→1) → Sigmoid

  ⭐ **关键性质**：全局池化（不是固定步长的池化阶梯）⇒ **没有长度下限**，
     可在任意 L 运行。对比 SimpleCNN 因 conv+pool 阶梯硬性要求 **L ≥ 184**。

  ⚠️ 文献转述纠错：`_lit_txt/tfbs.txt:165` 称 DeepBind 用 "absolute-value" 整流 ——
     **原文是 ReLU**（也允许 softplus），本项目按 ReLU 实现。

## 固定超参（用户 2026-09-22 定：全数据集固定一套，不做逐任务搜索）

原文的 `d`（检测器数）与初始化尺度是**由 calibration 随机搜索按任务选**的；
本项目为跨长度/跨数据集严格可比而固定一套。见下方 MOTIF_LEN / N_MOTIFS / HIDDEN / SIGMA_*。

## 有意偏离原文之处（为与 CNN 列同协议可比；列在此以免日后被当成 bug）

  · 优化器用 **Adam(lr=1e-3)**，原文用 SGD+momentum
  · epoch/patience 沿用 09 的 50/10（CV 折内）与 50/999（全量重训）
  · **不做 reverse-complement 增强**：① 09 也没有，加了两列就不可比；
    ② 本项目正样本已按链方向规范化为 5'→3'，左右翼有上下游语义，RC 会互换；
    ③ 原文"同一检测器作用于正反链"是数据增强还是权重绑定未核实

用法:
  python deepbind_baseline.py --train_dir <dir> --test_dir <dir> --seq_len 512

输出（当前工作目录）:
  best_deepbind_model.pth / test_deepbind_probs.npy / 自检结果.txt
  （stdout 由驱动重定向到 train.log）

运行环境: cnn env（~/miniconda3/envs/cnn/bin/python）
"""


# ============================================================================
# 【v2 · 2026-10-11】deepbind_baseline_v2.py
#
# 由 deepbind_baseline.py（md5 `5e8ac77b82d46e1443d675570331ac92`）精确派生，**原件不覆盖**。
# 上文原始文档字符串**逐字保留**，作为 v1 口径的留痕。
#
# ## 与原件 deepbind_baseline.py 的差异清单（仅此 5 处，其余逐行保持）
#
#   ① `best_model_state = model.state_dict().copy()` → `copy.deepcopy(...)`（2 处）
#      原写法是**别名**，优化器就地改参数 ⇒ 保存的永远是最后一轮权重，
#      「最佳 checkpoint」机制从未生效。修好后死网那一轮（训练集 AUC 掉回 0.5）
#      评不上「最优」⇒ 步骤2 自动回滚到死亡之前的健康轮次。**这是一道兜底。**
#
#   ② 整流层可换：`--activation {relu, leakyrelu, softplus}`，**默认 softplus**。
#      治本 —— 消除 ReLU 死区这个吸收态。软加（softplus）是原文明确允许的另一选项。
#      `relu` 保留可跑，供与旧口径并列对照。
#
#   ③ `_load_cnn_ref()` 优先加载 `cnn_baseline_v2`（协议常量仍取自 CNN 基线，漂移护栏不变）
#   ④ `自检结果.txt` 追加 `script:` 一行（原有键一律保留）
#   ⑤ `import copy`、`--activation` CLI、启动时打印脚本名
#
# ## 有意**没有**做的事
#   · 步骤2 仍按原件跑满 `EPOCHS_PER_FOLD`(50) 轮、`patience=999` 禁早停 —— 未改
#   · 未引入验证集划分，数据划分与 `04_datasets/` **完全未动**
# ============================================================================
import argparse
import copy
import datetime
import importlib.util
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset
from Bio import SeqIO
import warnings
warnings.filterwarnings('ignore')


# ============================================
# 0. 从 09_评测_CNN基线.py 取协议常量（单一真源）+ 护栏
# ============================================
def _load_cnn_ref():
    """加载 CNN 基线（v2 优先 `cnn_baseline_v2.py`，回落到 `cnn_baseline.py`）。

    ★v2：优先取 `cnn_baseline_v2`，使两列基线跑在同一套协议下。

    三条路径，按优先级：
      1. 正常用法 `python /data3/zyd/scripts/deepbind_baseline.py` —— 脚本目录已在 sys.path[0]
      2. 本文件被别处**按路径 importlib 加载**时，sys.path 可能不含脚本目录 → 手动补上
      3. 发布目录副本：文件名 `09_评测_CNN基线_v2.py`（或 v1 `09_评测_CNN基线.py`），**不是合法标识符** → 按后缀 importlib 加载
    """
    here = os.path.dirname(os.path.abspath(__file__))
    for modname in ("cnn_baseline_v2", "cnn_baseline"):
        for _ in range(2):
            try:
                m = __import__(modname)
                print("[协议来源] %s (%s)" % (modname, os.path.abspath(m.__file__)))
                return m
            except ImportError:
                if here not in sys.path:
                    sys.path.insert(0, here)
                else:
                    break
    # 发布目录布局：文件名带数字前缀（不是合法标识符）→ 按文件名后缀 importlib 加载；v2 优先、v1 兜底
    cands = [fn for fn in sorted(os.listdir(here)) if fn.endswith("评测_CNN基线_v2.py")]
    cands += [fn for fn in sorted(os.listdir(here)) if fn.endswith("评测_CNN基线.py")]
    for fn in cands:
        spec = importlib.util.spec_from_file_location("_gs_cnn", os.path.join(here, fn))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    raise RuntimeError("找不到 cnn_baseline_v2.py / cnn_baseline.py / 09_评测_CNN基线_v2.py（协议常量与骨架的来源）")


cb = _load_cnn_ref()

set_seed = cb.set_seed
BATCH_SIZE = cb.BATCH_SIZE
EPOCHS_PER_FOLD = cb.EPOCHS_PER_FOLD
EARLY_STOP_PATIENCE = cb.EARLY_STOP_PATIENCE
N_FOLDS = cb.N_FOLDS
LEARNING_RATE = cb.LEARNING_RATE
DROPOUT_CANDIDATES = cb.DROPOUT_CANDIDATES

# ⚠️ 漂移护栏：09 若被改动，这里立刻炸 —— 逼迫人工复核，而不是静默分叉。
_EXPECT = dict(BATCH_SIZE=64, EPOCHS_PER_FOLD=50, EARLY_STOP_PATIENCE=10,
               N_FOLDS=5, LEARNING_RATE=0.001, DROPOUT_CANDIDATES=[0.1, 0.3, 0.5])
_GOT = {k: getattr(cb, k) for k in _EXPECT}
if _GOT != _EXPECT:
    raise SystemExit(
        "!! cnn_baseline.py（09_评测_CNN基线.py）的协议常量已变，DeepBind 与 CNN 的\n"
        "   可比性依赖同一套协议，请人工复核后再同步本文件。\n"
        "   实际：%r\n   期望：%r" % (_GOT, _EXPECT))

# ============================================
# 1. 固定超参（DeepBind）
# ============================================
MOTIF_LEN = 24      # m：motif 检测器长度。原文 DNA 结合模型的默认量级（RBP 才是 16）
N_MOTIFS = 128      # d：检测器个数。原文由 calibration 搜索决定；此处固定（见文件头说明）
HIDDEN = 32         # 原文「one hidden layer of 32 ReLU units」
# 初始化尺度：原文 calibration 搜索域 σ_motifs ∈ [1e-7,1e-3]、σ_net ∈ [1e-5,1e-2]，取上端
SIGMA_MOTIFS = 1e-3
SIGMA_NET = 1e-2

PAD_VALUE = 0.25    # 非 ACGT 与 padding 位置
BEST_MODEL = "best_deepbind_model.pth"
PROBS_NPY = "test_deepbind_probs.npy"
SELFCHECK = "自检结果.txt"

# 训练崩溃（"坍缩"）判据 —— 与 collect_512_metrics.py / collect_lengrad_metrics.py 的 COLLAPSE_STD 同款。
# 崩溃时模型退化成恒输出同一常数：prob_std ≈ 0、AUC 恰好 0.5000，那是**训练失败**不是真实性能。
# ⛔ 不能改用 unique 概率值个数：小测试集上会误杀
#    （实测 Gr_union_512_5_S test 仅 76 条 ⇒ unique 必然 <100，但 prob_std=0.246、AUC=0.6371 完全健康）。
COLLAPSE_STD = 1e-5


# ★v2 新增：整流层可选。原件的 ReLU 存在一个**吸收态** —— 某层 ReLU 一旦对所有输入恒为 0，
#   该层与上游权重的梯度恒为 0、永久冻结，网络只剩末层 bias 可学 ⇒ 输出恒为常数
#   = sigmoid(bias)。实测塌缩件即此形态（conv 通道全样本恒 0、输出恒 sigmoid(末层 bias)）。
#   LeakyReLU 负半轴有梯度、Softplus 处处有梯度 ⇒ 吸收态结构上不存在。
#   ⭐ `relu` 保留可跑，供与旧口径**并列对照**，不是删掉。
#   注：DeepBind 原文（Alipanahi 2015）用 rectified linear，**同时明确允许 softplus** ⇒
#   换 softplus 属原文给出的选项，不构成对原文的偏离。
ACTIVATION = "softplus"       # CLI 会覆盖；DeepBind 默认 softplus
NEGATIVE_SLOPE = 0.01         # LeakyReLU 的负半轴斜率


def _make_act():
    """整流层工厂。三种都**不带参数** ⇒ 切换不消耗任何随机源。"""
    if ACTIVATION == "relu":
        return nn.ReLU()
    if ACTIVATION == "leakyrelu":
        return nn.LeakyReLU(NEGATIVE_SLOPE)
    if ACTIVATION == "softplus":
        return nn.Softplus()
    raise ValueError("未知 activation: %s" % ACTIVATION)

MAPPING = {'A': 0, 'C': 1, 'G': 2, 'T': 3}


# ============================================
# 2. 数据加载（差异点 3：非 ACGT 填 0.25）
# ============================================
def read_fasta_sequences(filepath):
    """读取单个 FASTA（正或负），返回序列列表。与 09 一致：**剔除含 N 的序列**。"""
    sequences = []
    for record in SeqIO.parse(filepath, "fasta"):
        seq = str(record.seq).upper()
        if 'N' not in seq:
            sequences.append(seq)
    return sequences


def one_hot_encode(seq, max_len):
    """one-hot 编码：A/C/G/T = 1.0；**非 ACGT 与 padding 位置 = 0.25**（原文口径）。"""
    encoded = np.full((4, max_len), PAD_VALUE, dtype=np.float32)
    for i, base in enumerate(seq[:max_len]):
        if base in MAPPING:
            encoded[MAPPING[base], i] = 1.0
    return encoded


def build_dataset_from_folder(folder_path, max_len):
    """从文件夹构建 X, y。顺序 = 正样本在前、负样本在后（与 09 一致，可逐样本配对）。"""
    pos_file = os.path.join(folder_path, "positive.fa")
    neg_file = os.path.join(folder_path, "negative.fa")
    if not os.path.exists(pos_file) or not os.path.exists(neg_file):
        raise FileNotFoundError(f"在 {folder_path} 中找不到 positive.fa 或 negative.fa")

    pos_seqs = read_fasta_sequences(pos_file)
    neg_seqs = read_fasta_sequences(neg_file)
    print(f"  [加载] 正样本: {len(pos_seqs)}, 负样本: {len(neg_seqs)}")

    X, y = [], []
    for seq in pos_seqs:
        X.append(one_hot_encode(seq, max_len))
        y.append(1)
    for seq in neg_seqs:
        X.append(one_hot_encode(seq, max_len))
        y.append(0)
    return np.array(X), np.array(y)


# ============================================
# 3. DeepBind 模型（差异点 1）
# ============================================
class DeepBind(nn.Module):
    """原文架构：f(s) = net_w( pool( rect_b( conv_M(s) ) ) )。

    接口与 SimpleCNN 同构（构造收 dropout_rate、forward 返回 (B,) 概率），
    这是"整段复用 09 训练循环"的前提。
    """

    def __init__(self, n_motifs=N_MOTIFS, motif_len=MOTIF_LEN,
                 dropout_rate=0.3, hidden=HIDDEN):
        super(DeepBind, self).__init__()
        self.act = _make_act()          # ★v2：整流层可换（默认 softplus）
        self.motif_len = motif_len
        self.conv = nn.Conv1d(4, n_motifs, kernel_size=motif_len, bias=True)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc1 = nn.Linear(n_motifs, hidden)
        self.fc2 = nn.Linear(hidden, 1)
        # ⚠️ 初始化语句**顺序固定** ⇒ RNG 消耗确定，逐样本概率才可复现。不要重排。
        # （nn.Conv1d/Linear 构造时已先消耗一次默认 reset_parameters 的 RNG，这里是第二次）
        nn.init.normal_(self.conv.weight, 0.0, SIGMA_MOTIFS)
        nn.init.zeros_(self.conv.bias)
        nn.init.normal_(self.fc1.weight, 0.0, SIGMA_NET)
        nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.fc2.weight, 0.0, SIGMA_NET)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        # x: (B, 4, L)
        # F.pad 补 0.25（不是 nn.Conv1d(padding=m-1) 的补 0）——按原文口径
        x = F.pad(x, (self.motif_len - 1, self.motif_len - 1), value=PAD_VALUE)
        y = self.act(self.conv(x))              # (B, d, L+m-1)  ← 原文 rect 层（v2：可选整流）
        z = y.max(dim=2).values                 # (B, d)  全局 max 池化，无参数
        z = self.dropout(z)
        z = self.act(self.fc1(z))               # (B, hidden)   ← v2：fc1 后的整流同样可换
        return torch.sigmoid(self.fc2(z)).squeeze(-1)   # (B,)


# ============================================
# 4. 单次训练（骨架照抄 09，只换模型类）
# ============================================
def train_single_model(X_train, y_train, X_val, y_val, dropout_rate, device,
                       epochs=EPOCHS_PER_FOLD, patience=EARLY_STOP_PATIENCE,
                       log_every_epoch=False):
    # ⚠️ 必须显式传 N_MOTIFS/MOTIF_LEN：类默认参数是在 def 时绑定的，
    #    main() 里 `global N_MOTIFS = args.n_motifs` 改不到它们。
    model = DeepBind(n_motifs=N_MOTIFS, motif_len=MOTIF_LEN,
                     dropout_rate=dropout_rate).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.BCELoss()

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32))
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.float32))
    # ⚠️ num_workers 保持默认 0：加 worker 会换 RNG 流、改变结果
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    best_val_auc = 0.0
    best_model_state = None
    counter = 0
    best_epoch = -1

    for epoch in range(epochs):
        model.train()
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch_X), batch_y)
            loss.backward()
            optimizer.step()

        model.eval()
        val_preds, val_labels = [], []
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                preds = model(batch_X.to(device))
                val_preds.extend(preds.cpu().numpy())
                val_labels.extend(batch_y.numpy())
        val_auc = roc_auc_score(val_labels, val_preds)

        if log_every_epoch:
            print("    [epoch %2d/%d] val_auc=%.4f" % (epoch + 1, epochs, val_auc))

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            # ★v2 修复：必须是 deepcopy。原件的 state_dict().copy() 是**别名**，
            #   保存的永远是最后一轮的权重，「最佳 checkpoint」机制等于空转。
            best_model_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                break

    if best_model_state is None:
        # 一个 epoch 都没跑出 >0 的 val AUC（理论上不可能，除非 NaN）——留痕后交外层
        best_model_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_model_state)
    return model, best_val_auc, best_epoch


# ============================================
# 5. 5 折 CV + 全量重训 + 独立测试（骨架照抄 09）
# ============================================
def run_5fold_cv_and_test(X_train, y_train, X_test, y_test, device, args):
    print("\n" + "=" * 60)
    print("步骤1: 5折交叉验证选择最佳Dropout")
    print("=" * 60)

    # ⚠️ random_state=42 是 09 里**写死**的，与本脚本 --seed 是两回事，不要"顺手统一"
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    dropout_scores = {d: [] for d in DROPOUT_CANDIDATES}

    for dropout in DROPOUT_CANDIDATES:
        print(f"\n  尝试 Dropout = {dropout}")
        fold_aucs = []
        fold_best_eps = []
        for fold, (train_idx, val_idx) in enumerate(kf.split(X_train)):
            X_tr, y_tr = X_train[train_idx], y_train[train_idx]
            X_val, y_val = X_train[val_idx], y_train[val_idx]
            model, val_auc, best_ep = train_single_model(
                X_tr, y_tr, X_val, y_val, dropout, device,
                log_every_epoch=args.log_every_epoch)
            fold_aucs.append(val_auc)
            fold_best_eps.append(best_ep)
            # 打出最佳 epoch 是**为了判 R1（epoch 预算够不够）**：折内是样本外验证集 +
            # patience=10 早停 ⇒ 若 best_ep 普遍远小于 50，说明 50 epoch 绰绰有余；
            # 若普遍贴着 50，说明还没收敛、epoch 预算偏紧（需上报用户决策）。
            print(f"    Fold {fold+1}: Val AUC = {val_auc:.4f} (最佳 epoch {best_ep}/{EPOCHS_PER_FOLD})")

        avg_auc = np.mean(fold_aucs)
        dropout_scores[dropout] = avg_auc
        print(f"  平均 AUC = {avg_auc:.4f}   ‖ 折内最佳 epoch 均值 "
              f"{np.mean(fold_best_eps):.1f}/{EPOCHS_PER_FOLD}")

    best_dropout = max(dropout_scores, key=dropout_scores.get)
    print(f"\n✅ 最佳 Dropout = {best_dropout} (平均AUC: {dropout_scores[best_dropout]:.4f})")

    print("\n" + "=" * 60)
    print("步骤2: 使用最佳参数在全部训练集上重新训练")
    print("=" * 60)
    # 与 09 一致：用训练集自身当"验证集"（只为跑满 epoch），patience=999 禁早停
    final_model, final_val_auc, final_epoch = train_single_model(
        X_train, y_train, X_train, y_train, best_dropout, device,
        epochs=EPOCHS_PER_FOLD, patience=999,
        log_every_epoch=args.log_every_epoch)
    torch.save(final_model.state_dict(), BEST_MODEL)
    print(f"  全量重训: 最佳 checkpoint 落在 epoch {final_epoch}/{EPOCHS_PER_FOLD}")

    print("\n" + "=" * 60)
    print("步骤3: 在独立测试集上最终评估")
    print("=" * 60)

    final_model.eval()
    test_dataset = TensorDataset(
        torch.tensor(X_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.float32))
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            preds = final_model(batch_X.to(device))
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch_y.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    auc = roc_auc_score(all_labels, all_preds)
    pred_labels = (all_preds > 0.5).astype(int)
    acc = accuracy_score(all_labels, pred_labels)
    tn, fp, fn, tp = confusion_matrix(all_labels, pred_labels).ravel()

    print(f"  测试集样本数: {len(all_labels)}")
    print(f"  AUC:              {auc:.4f}")
    print(f"  准确率 (Accuracy): {acc:.4f}")
    print(f"  混淆矩阵: [[{tn:4d}, {fp:4d}], [{fn:4d}, {tp:4d}]]")
    print("=" * 60)

    np.save(PROBS_NPY, all_preds)
    n_uniq = int(len(np.unique(all_preds)))
    print(f"  已保存 {PROBS_NPY} (unique 概率值 {n_uniq})")

    # ---- 差异点 4：训练崩溃自检 + 机器可读摘要 ----
    prob_std = float(np.std(all_preds))
    verdict = "训练失败" if prob_std < COLLAPSE_STD else "OK"
    print(f"  自检: prob_std={prob_std:.3e} unique={n_uniq} 判定={verdict}")
    # 摘要行同时含 AUC= 与 Acc=：驱动 `grep -E 'AUC' train.log | tail -1` 与
    # 采集器的 RE_CNN_AUC / RE_CNN_ACC 都能解析到同一组值
    print(f"  [DeepBind] AUC={auc:.4f} Acc={acc:.4f} prob_std={prob_std:.3e} "
          f"unique={n_uniq} 判定={verdict}")

    # 原子写：先写 .tmp 再 os.replace —— 半截文件不会留在终态名上
    tmp = SELFCHECK + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("model: deepbind\n")
        f.write("script: deepbind_baseline_v2.py\n")
        f.write("activation: %s\n" % ACTIVATION)
        f.write("seq_len: %d\n" % args.seq_len)
        f.write("seed: %d\n" % args.seed)
        f.write("n_motifs: %d\nmotif_len: %d\nhidden: %d\n"
                % (N_MOTIFS, MOTIF_LEN, HIDDEN))
        f.write("n_train: %d\nn_test: %d\n" % (len(y_train), len(all_labels)))
        f.write("best_dropout: %s\n" % best_dropout)
        f.write("final_epoch: %d/%d\n" % (final_epoch, EPOCHS_PER_FOLD))
        f.write("auc: %.4f\nacc: %.4f\n" % (auc, acc))
        f.write("prob_std: %.6e\nunique: %d\n" % (prob_std, n_uniq))
        f.write("verdict: %s\n" % ("TRAIN_FAILED" if verdict != "OK" else "OK"))
        f.write("criterion: prob_std < %g -> 训练失败\n" % COLLAPSE_STD)
        f.write("finished_at: %s\n" % datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    os.replace(tmp, SELFCHECK)

    return auc, acc


# ============================================
# 6. 主程序入口
# ============================================
def main():
    # ⚠️ global 必须在函数内**首次使用之前**声明（否则 SyntaxError:
    #    "name 'N_MOTIFS' is used prior to global declaration"）
    global N_MOTIFS, MOTIF_LEN, ACTIVATION
    ap = argparse.ArgumentParser(description="DeepBind 基线（第 6 个模型，Alipanahi 2015 架构）")
    ap.add_argument("--train_dir", required=True)
    ap.add_argument("--test_dir", required=True)
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every-epoch", action="store_true",
                    help="每个 epoch 打印 val_auc（冒烟用；只增 stdout 行，不消耗 RNG）")
    ap.add_argument("--activation", type=str, default="softplus",
                    choices=["relu", "leakyrelu", "softplus"],
                    help="★v2：整流层。relu=旧口径（存在死区吸收态）；softplus=默认（原文允许）")
    # 下面两个只用于冒烟期扫参；**默认值就是冻结配置**，正式跑不要传。
    ap.add_argument("--n-motifs", type=int, default=N_MOTIFS,
                    help="d：motif 检测器数（默认 %d = 冻结值）" % N_MOTIFS)
    ap.add_argument("--motif-len", type=int, default=MOTIF_LEN,
                    help="m：motif 长度（默认 %d = 冻结值）" % MOTIF_LEN)
    args = ap.parse_args()

    N_MOTIFS = args.n_motifs
    MOTIF_LEN = args.motif_len
    ACTIVATION = args.activation

    set_seed(args.seed)      # ⚠️ 必须早于任何建网/建 DataLoader

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[设备] {device}")
    print(f"[脚本] deepbind_baseline_v2.py  activation={ACTIVATION}"
          + ("  ⚠️relu=旧口径，存在死区吸收态" if ACTIVATION == "relu" else ""))
    print(f"[配置] m={MOTIF_LEN} d={N_MOTIFS} hidden={HIDDEN} "
          f"sigma_motifs={SIGMA_MOTIFS:g} sigma_net={SIGMA_NET:g} "
          f"pad={PAD_VALUE} seq_len={args.seq_len} seed={args.seed}")
    _n = sum(p.numel() for p in DeepBind(n_motifs=N_MOTIFS, motif_len=MOTIF_LEN,
                                         dropout_rate=0.3).parameters())
    print(f"[参数量] {_n:,}")

    print("\n[加载数据]")
    print(f"  训练集: {args.train_dir}")
    X_train, y_train = build_dataset_from_folder(args.train_dir, args.seq_len)
    print(f"  测试集: {args.test_dir}")
    X_test, y_test = build_dataset_from_folder(args.test_dir, args.seq_len)

    print(f"\n[数据概要] 训练集: {len(X_train)} 条, 测试集: {len(X_test)} 条")

    run_5fold_cv_and_test(X_train, y_train, X_test, y_test, device, args)


if __name__ == "__main__":
    main()
