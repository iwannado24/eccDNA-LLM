#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用已训 DeepBind（best_deepbind_model.pth）对指定 test 目录输出逐样本概率（迁移评测 eval-only）。

与 eval_cnn_probs.py 同构（载入 state_dict → 正在前/负在后逐批前向 → 存 npy）。
模型类与数据构建从 deepbind_baseline_v2.py 导入（不复制实现，杜绝分叉）；
整流层默认 softplus（与 v2 训练口径一致，--activation 可换）。

用法:
  python eval_deepbind_probs.py --test_dir ... --model <best_deepbind_model.pth> \
      --out test_deepbind_probs.npy --seq_len 512 [--activation softplus]
"""
import argparse
import importlib.util
import os
import sys

import numpy as np
import torch


def _load_deepbind_baseline():
    """加载 DeepBind 基线实现（模型类与数据构建的单一来源，不复制实现）。
    发布目录：同目录的 09_评测_DeepBind基线_v2.py（文件名带数字前缀，不能直接 import）；
    回退服务器布局的同名模块 deepbind_baseline_v2。"""
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [fn for fn in sorted(os.listdir(here)) if fn.endswith("评测_DeepBind基线_v2.py")]
    if cands:
        spec = importlib.util.spec_from_file_location("_gs_deepbind", os.path.join(here, cands[0]))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    sys.path.insert(0, here)
    import deepbind_baseline_v2  # noqa: E402  服务器布局回退
    return deepbind_baseline_v2


dbv = _load_deepbind_baseline()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_dir", required=True)
    ap.add_argument("--model", required=True, help="best_deepbind_model.pth 路径")
    ap.add_argument("--out", default="test_deepbind_probs.npy")
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--activation", default="softplus", choices=["relu", "leakyrelu", "softplus"])
    args = ap.parse_args()

    dbv.ACTIVATION = args.activation
    X, y = dbv.build_dataset_from_folder(args.test_dir, args.seq_len)
    model = dbv.DeepBind(dropout_rate=0.3)
    model.load_state_dict(torch.load(args.model, map_location="cpu"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    probs = []
    with torch.no_grad():
        for i in range(0, len(X), 128):
            bx = torch.tensor(X[i:i + 128], dtype=torch.float32).to(device)
            probs.append(model(bx).cpu().numpy())
    p = np.concatenate(probs)
    np.save(args.out, p)
    from sklearn.metrics import roc_auc_score
    print("DeepBind test probs: %s, AUC(复算)=%.4f, prob_std=%.3e (应≈基线)"
          % (p.shape, roc_auc_score(y, p), float(p.std())))


if __name__ == "__main__":
    main()
