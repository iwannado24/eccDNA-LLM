#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""【金标准·参考】评测_CNN基线.py —— CNN 任务特异性基线（5 折 CV 选 Dropout + 全量重训 + 独立测试）。

来源：/data3/zyd/scripts/cnn_baseline.py（服务器，与归档
      分析脚本_弃用_20260826/cnn_baseline.py md5 一致；cnn 环境）。
用途（阶段7 评测第 1 环）：与 DNA 大模型共享同一 train/test 数据集（positive.fa/negative.fa，
One-hot 编码 vs 大模型分词——两者唯一区别是输入编码方式），产出可比的 CNN AUC。
流程：
  1) 5 折 CV 在训练集上选最佳 Dropout（候选 0.1/0.3/0.5，早停 patience=10，50 epoch 上限）
  2) 最佳 Dropout 在全部训练集重训（patience=999 禁早停，跑满 50 epoch）
  3) 独立测试集评估 AUC / Acc / 混淆矩阵 → 保存 best_cnn_model.pth
  ★ 相比原脚本的补充：直接保存 test 逐样本概率 test_cnn_probs.npy（供
    【评测_嵌入分类.py】DeLong 配对检验与【复核_读段分层.py】使用；
    原脚本需另跑 eval_cnn_probs.py 由 best_cnn_model.pth 复算概率）。

关键坑：
  - CNN 高分可能是 reads=0 噪声拟合伪影（分层复核证实 200/400bp CNN 高分集中在 reads=0 层），
    必须配【复核_读段分层.py】核实。
  - ⭐【2026-09-16 根因修复】原先记的「概率唯一值<100 的训练崩溃伪影」（cross_union_all_512
    CNN=0.5000 系此因）**根因是本脚本完全没有随机种子** —— 权重初始化 / DataLoader shuffle /
    Dropout mask 三处全随机，使步骤1(5折CV) 与步骤2(全量重训) 成为两次独立随机过程，
    重训偶尔收敛到常数解。已加 set_seed(42) 并固定 cudnn 算法选择；实测同一数据集跑两次，
    逐样本概率 md5 完全一致。⚠️ 种子引入使**旧 CNN 结果一律作废**（数值必变），须重跑；
    unique 值数核查仍保留作为回归护栏。
  - 序列长度 --seq_len 必须与数据集一致（200/400/512/600），One-hot 编码截断到 max_len。
  - 数据加载会剔除含 N 序列（与正样本构建口径一致）。

用法:
  python 评测_CNN基线.py --train_dir $ECCDNA_ROOT/04_datasets/gh_single_all_512/train \
      --test_dir $ECCDNA_ROOT/04_datasets/gh_single_all_512/test --seq_len 512
输出: best_cnn_model.pth / test_cnn_probs.npy（当前目录）
运行环境: cnn env（torch/sklearn/biopython）；服务器 ~/miniconda3/envs/cnn/bin/python。
"""


# ============================================================================
# 【v2 · 2026-10-11】cnn_baseline_v2.py
#
# 由 cnn_baseline.py（md5 `aafaae52487078e7c8548f1439effc8d`）精确派生，**原件不覆盖**
# （用户 2026-10-11 定：「脚本修改不要覆盖，而是创建新脚本」）。上文原始文档字符串
# **逐字保留**，作为 v1 口径的留痕。
#
# ## 为什么要 v2
#
# 现象：**步骤1 的 5 折 CV 完全健康，步骤3 的独立测试却突然归零**。例：
# `F1_union_512_N_S_negREG` 十五折 AUC 全在 0.7399–0.7538，步骤3 却是 AUC 0.5000、
# 混淆矩阵 [[37120,0],[37120,0]]（一整列为 0），概率向量 unique=3、恒 0.49837。
#
# ## 与原件 cnn_baseline.py 的差异清单（仅此 5 处，其余逐行保持）
#
#   ① `best_model_state = model.state_dict().copy()` → `copy.deepcopy(...)`
#      原写法是**别名**：state_dict 里装的是参数张量的引用，浅拷贝只复制字典外壳，
#      而优化器是就地改参数的 ⇒ 这个 "best" 一路跟着训练变，最终等于**最后一轮**权重，
#      「最佳 checkpoint」机制从未生效。实测：
#          拷贝后立刻        sd['weight'][0,0] = -0.005293981172144413
#          原参数被就地改 0 后 sd['weight'][0,0] = -0.0
#      ⇒ 修好后，死网那一轮的**训练集 AUC 会掉回 0.5**，永远评不上「最优」，
#        步骤2 会自动回滚到死亡之前的健康轮次。**这是一道兜底。**
#
#   ② 整流层可换：`--activation {relu, leakyrelu, softplus}`，**默认 leakyrelu**。
#      治本 —— 从结构上消除 ReLU 死区这个吸收态（详见文件内 ACTIVATION 处注释）。
#      `relu` 保留可跑，供与旧口径并列对照。
#
#   ③ `train_single_model()` 额外回传 `best_epoch`（**纯诊断**，不参与任何决策）
#   ④ 步骤1 打印各折最佳 epoch；步骤2 打印「训练集 AUC 最高的一轮」（**均为新增行**，
#      不改动原有行的格式 ⇒ 用 `--activation relu` 时，步骤1 的原有日志行必须与原件逐字一致）
#   ⑤ `import copy`、`--activation` CLI、启动时打印脚本名
#
# ## 有意**没有**做的事（留痕，以免日后被当成遗漏）
#   · 步骤2 仍按原件跑满 `EPOCHS_PER_FOLD`(50) 轮、`patience=999` 禁早停 —— 未改
#   · 未引入验证集划分，数据划分与 `04_datasets/` **完全未动**
#   · ⛔ 曾考虑过的「步骤2 轮数改由步骤1 五折最佳 epoch 均值决定 + 硬下限」**已否决**：
#     实测 18 个数据集的折内最佳 epoch 均值为 1.4–37.8，下限会在**最该缩短的弱数据集上
#     反向延长**训练，且会抵消 ① 的兜底作用。
#
# ## 复现
# `set_seed(seed)` 在 main() 里最先行；整流层不带参数 ⇒ 切换激活不消耗随机源。
# 判据：**同参数跑两遍 ⇒ 逐样本概率 md5 一致**。
# ============================================================================
import copy
import os
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix
from Bio import SeqIO
import warnings
warnings.filterwarnings('ignore')


def set_seed(seed=42):
    """[2026-09-16 修复] 固定全部随机源。

    本脚本原先**完全没有种子**，导致两个后果：
      ① 同一数据集两次运行 AUC 不同（不可复现）；
      ② 步骤2「全量重训」偶发收敛到常数解 —— 混淆矩阵退化为
         [[n,0],[n,0]] 或 [[0,n],[0,n]]，AUC=0.5000，即本文档「关键坑」里
         记的「概率唯一值<100 的训练崩溃伪影」（cross_union_all_512 曾因此误报）。

    随机源共三处，缺一不可：
      · SimpleCNN 的权重初始化（torch 默认随机）
      · DataLoader(shuffle=True) 的样本顺序
      · nn.Dropout 的 mask
    另固定 cudnn 卷积算法选择（benchmark=True 时非确定）。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ============================================
# 1. 超参数配置（可直接修改，也可命令行传入）
# ============================================
SEQUENCE_LEN = 200
BATCH_SIZE = 64
EPOCHS_PER_FOLD = 50          # 每折内最大训练轮次
EARLY_STOP_PATIENCE = 10      # 早停耐心值
N_FOLDS = 5                   # 交叉验证折数
LEARNING_RATE = 0.001
DROPOUT_CANDIDATES = [0.1, 0.3, 0.5]  # 通过CV选择的Dropout候选


# ★v2 新增：整流层可选。原件的 ReLU 存在一个**吸收态** —— 某层 ReLU 一旦对所有输入恒为 0，
#   该层与上游权重的梯度恒为 0、永久冻结，网络只剩末层 bias 可学 ⇒ 输出恒为常数
#   = sigmoid(bias)。实测塌缩件即此形态（conv 通道全样本恒 0、输出恒 sigmoid(末层 bias)）。
#   LeakyReLU 负半轴有梯度、Softplus 处处有梯度 ⇒ 吸收态结构上不存在。
#   ⭐ `relu` 保留可跑，供与旧口径**并列对照**，不是删掉。
ACTIVATION = "leakyrelu"      # CLI 会覆盖；CNN 默认 leakyrelu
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

# ============================================
# 2. 数据加载工具
# ============================================
def read_fasta_sequences(filepath):
    """读取单个FASTA文件（正或负），返回序列列表"""
    sequences = []
    for record in SeqIO.parse(filepath, "fasta"):
        seq = str(record.seq).upper()
        if 'N' not in seq:  # 剔除含N的（与前期过滤保持一致）
            sequences.append(seq)
    return sequences

def load_fasta_folder(folder_path):
    """加载一个文件夹下的所有FASTA（自动识别正负样本）"""
    pos_file = os.path.join(folder_path, "positive.fa")
    neg_file = os.path.join(folder_path, "negative.fa")

    if not os.path.exists(pos_file) or not os.path.exists(neg_file):
        raise FileNotFoundError(f"在 {folder_path} 中找不到 positive.fa 或 negative.fa")

    pos_seqs = read_fasta_sequences(pos_file)
    neg_seqs = read_fasta_sequences(neg_file)

    print(f"  [加载] 正样本: {len(pos_seqs)}, 负样本: {len(neg_seqs)}")
    return pos_seqs, neg_seqs

def one_hot_encode(seq, max_len=200):
    """One-hot编码：A=0, C=1, G=2, T=3"""
    mapping = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
    encoded = np.zeros((4, max_len), dtype=np.float32)
    for i, base in enumerate(seq[:max_len]):
        if base in mapping:
            encoded[mapping[base], i] = 1.0
    return encoded

def build_dataset_from_folder(folder_path):
    """从文件夹构建完整的X, y数组"""
    pos_seqs, neg_seqs = load_fasta_folder(folder_path)
    X = []
    y = []
    for seq in pos_seqs:
        X.append(one_hot_encode(seq, SEQUENCE_LEN))
        y.append(1)
    for seq in neg_seqs:
        X.append(one_hot_encode(seq, SEQUENCE_LEN))
        y.append(0)
    return np.array(X), np.array(y)

# ============================================
# 3. CNN模型定义（带可调Dropout）
# ============================================
class SimpleCNN(nn.Module):
    def __init__(self, dropout_rate=0.3):
        super(SimpleCNN, self).__init__()
        self.act = _make_act()          # ★v2：整流层可换（默认 LeakyReLU）
        self.conv1 = nn.Conv1d(4, 64, kernel_size=9)
        self.pool1 = nn.MaxPool1d(4)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=9)
        self.pool2 = nn.MaxPool1d(4)
        self.conv3 = nn.Conv1d(128, 256, kernel_size=9)
        self.global_pool = nn.AdaptiveMaxPool1d(1)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(256, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.pool1(self.act(self.conv1(x)))
        x = self.pool2(self.act(self.conv2(x)))
        x = self.act(self.conv3(x))
        x = self.global_pool(x).squeeze(-1)
        x = self.dropout(x)
        x = self.sigmoid(self.fc(x))
        return x.squeeze(-1)

# ============================================
# 4. 单次训练函数（用于CV内部和最终训练）
# ============================================
def train_single_model(X_train, y_train, X_val, y_val, dropout_rate, device,
                       epochs=EPOCHS_PER_FOLD, patience=EARLY_STOP_PATIENCE):
    """在给定训练/验证集上训练一个模型。

    返回 (model, best_val_auc, best_epoch)；`best_epoch` 仅用于日志诊断。
    """
    model = SimpleCNN(dropout_rate=dropout_rate).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.BCELoss()

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.float32)
    )
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    best_val_auc = 0.0
    best_model_state = None
    best_epoch = -1
    counter = 0

    for epoch in range(epochs):
        # 训练阶段
        model.train()
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch_X), batch_y)
            loss.backward()
            optimizer.step()

        # 验证阶段
        model.eval()
        val_preds, val_labels = [], []
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X = batch_X.to(device)
                preds = model(batch_X)
                val_preds.extend(preds.cpu().numpy())
                val_labels.extend(batch_y.numpy())
        val_auc = roc_auc_score(val_labels, val_preds)

        # 早停检查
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

    # 加载最佳模型状态（★v2：现在是真正的"最佳"，不再是"最后"）
    model.load_state_dict(best_model_state)
    return model, best_val_auc, best_epoch

# ============================================
# 5. 核心：5折交叉验证 + 最终测试
# ============================================
def run_5fold_cv_and_test(X_train, y_train, X_test, y_test, device):
    """
    1. 在训练集上做5折CV，选出最佳Dropout
    2. 用最佳Dropout在全部训练集上重新训练
    3. 在独立测试集上评估最终模型
    """
    print("\n" + "="*60)
    print("步骤1: 5折交叉验证选择最佳Dropout")
    print("="*60)

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

    # 存储每种Dropout的5折平均AUC
    dropout_scores = {d: [] for d in DROPOUT_CANDIDATES}

    for dropout in DROPOUT_CANDIDATES:
        print(f"\n  尝试 Dropout = {dropout}")
        fold_aucs = []
        fold_best_eps = []              # ★v2：纯诊断，记录各折 val AUC 见顶的轮数
        for fold, (train_idx, val_idx) in enumerate(kf.split(X_train)):
            X_tr, y_tr = X_train[train_idx], y_train[train_idx]
            X_val, y_val = X_train[val_idx], y_train[val_idx]

            model, val_auc, best_ep = train_single_model(
                X_tr, y_tr, X_val, y_val, dropout, device
            )
            fold_aucs.append(val_auc)
            fold_best_eps.append(best_ep)
            print(f"    Fold {fold+1}: Val AUC = {val_auc:.4f}")

        avg_auc = np.mean(fold_aucs)
        dropout_scores[dropout] = avg_auc
        print(f"  平均 AUC = {avg_auc:.4f}")
        # ★v2 新增行（不改上面两行的格式）：诊断用，供核对"跑满 50 轮"是否够
        print(f"  折内最佳 epoch 均值 {np.mean(fold_best_eps):.1f}/{EPOCHS_PER_FOLD}"
              f"   逐折：{fold_best_eps}")

    # 选出最佳Dropout
    best_dropout = max(dropout_scores, key=dropout_scores.get)
    print(f"\n✅ 最佳 Dropout = {best_dropout} (平均AUC: {dropout_scores[best_dropout]:.4f})")

    print("\n" + "="*60)
    print("步骤2: 使用最佳参数在全部训练集上重新训练")
    print("="*60)
    final_model, final_train_auc, final_best_ep = train_single_model(
        X_train, y_train,
        X_train, y_train,  # 用训练集本身作为"验证集"（实际不再早停，只用它跑完整epoch）
        best_dropout, device,
        epochs=EPOCHS_PER_FOLD, patience=999  # 禁用早停，跑满epoch
    )
    torch.save(final_model.state_dict(), "best_cnn_model.pth")
    # ★v2 新增行：① 修好后会回滚到"训练集 AUC 最高"的那一轮；若它明显早于末轮，
    #   说明末段发生了退化（塌缩），日志里直接可见。
    print(f"  步骤2: 跑满 {EPOCHS_PER_FOLD} 轮；训练集 AUC 最高的一轮是第 {final_best_ep} 轮"
          f"（该轮 AUC={final_train_auc:.4f}）")

    print("\n" + "="*60)
    print("步骤3: 在独立测试集上最终评估")
    print("="*60)

    final_model.eval()
    test_dataset = TensorDataset(
        torch.tensor(X_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.float32)
    )
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            batch_X = batch_X.to(device)
            preds = final_model(batch_X)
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
    print("="*60)

    # ★ 保存逐样本概率（供 DeLong 配对检验 / 分层复核；核验 unique 值>100 防训练崩溃伪影）
    np.save("test_cnn_probs.npy", all_preds)
    print(f"  已保存 test_cnn_probs.npy (unique 概率值 {len(np.unique(all_preds))})")

    return auc, acc

# ============================================
# 6. 主程序入口
# ============================================
def main():
    parser = argparse.ArgumentParser(description="通用CNN基准测试（5折CV+独立测试集）")
    parser.add_argument("--train_dir", type=str, required=True,
                        help="训练集文件夹路径（内含 positive.fa 和 negative.fa）")
    parser.add_argument("--test_dir", type=str, required=True,
                        help="测试集文件夹路径（内含 positive.fa 和 negative.fa）")
    parser.add_argument("--seq_len", type=int, default=200,
                        help="序列长度(bp)，如 200 / 400 / 512 / 600（默认 200）")
    parser.add_argument("--seed", type=int, default=42,
                        help="[2026-09-16 修复] 随机种子；固定后结果可复现（默认 42）")
    parser.add_argument("--activation", type=str, default="leakyrelu",
                        choices=["relu", "leakyrelu", "softplus"],
                        help="★v2：整流层。relu=旧口径（存在死区吸收态）；"
                             "leakyrelu=默认；softplus=光滑版")
    args = parser.parse_args()

    set_seed(args.seed)          # [2026-09-16 修复] 必须早于任何建网/建 DataLoader

    global SEQUENCE_LEN, ACTIVATION
    SEQUENCE_LEN = args.seq_len
    ACTIVATION = args.activation

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[设备] {device}")
    print(f"[脚本] cnn_baseline_v2.py  activation={ACTIVATION}"
          + ("  ⚠️relu=旧口径，存在死区吸收态" if ACTIVATION == "relu" else ""))

    print("\n[加载数据]")
    print(f"  训练集: {args.train_dir}")
    X_train, y_train = build_dataset_from_folder(args.train_dir)
    print(f"  测试集: {args.test_dir}")
    X_test, y_test = build_dataset_from_folder(args.test_dir)

    print(f"\n[数据概要] 训练集: {len(X_train)} 条, 测试集: {len(X_test)} 条")

    run_5fold_cv_and_test(X_train, y_train, X_test, y_test, device)

if __name__ == "__main__":
    main()
