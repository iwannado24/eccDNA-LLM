#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 CNN 基线（best_cnn_model.pth）对同一 test 集输出逐样本概率，供 DeLong 检验配对比较。
用法: python eval_cnn_probs.py --test_dir ... --model <best_cnn_model.pth> --out test_cnn_probs.npy [--seq_len 200]
"""
import argparse
import importlib.util
import os

import numpy as np
import torch
from sklearn.metrics import roc_auc_score


def _load_cnn_baseline():
    """加载 CNN 基线实现（协议常量 / 数据构建 / SimpleCNN 的单一来源）。
    发布目录：上级目录的 09_评测_CNN基线_v2.py（文件名带数字前缀，不能直接 import）；
    回退服务器布局的同名模块 cnn_baseline_v2 / cnn_baseline。"""
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(here)
    cands = [fn for fn in sorted(os.listdir(repo)) if fn.endswith("评测_CNN基线_v2.py")]
    cands += [fn for fn in sorted(os.listdir(repo)) if fn.endswith("评测_CNN基线.py")]
    if cands:
        spec = importlib.util.spec_from_file_location("_gs_cnn", os.path.join(repo, cands[0]))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    for modname in ("cnn_baseline_v2", "cnn_baseline"):
        try:
            return __import__(modname)
        except ImportError:
            pass
    raise RuntimeError("找不到 CNN 基线实现（09_评测_CNN基线_v2.py / cnn_baseline_v2.py / cnn_baseline.py）")


cb = _load_cnn_baseline()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_dir", required=True)
    ap.add_argument("--model", required=True, help="best_cnn_model.pth 路径")
    ap.add_argument("--out", default="test_cnn_probs.npy")
    ap.add_argument("--seq_len", type=int, default=200)
    args = ap.parse_args()

    cb.SEQUENCE_LEN = args.seq_len
    X, y = cb.build_dataset_from_folder(args.test_dir)
    model = cb.SimpleCNN(dropout_rate=0.3)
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
    print("CNN test probs: %s, AUC(复算)=%.4f (应≈基线)" % (p.shape, roc_auc_score(y, p)))


if __name__ == "__main__":
    main()
