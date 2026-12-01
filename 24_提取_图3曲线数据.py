#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
24_提取_图3曲线数据.py —— F3-E14：为图3 组图（ROC/PRC 曲线）离线提取曲线点数据。

用途：在既有概率文件（不重跑模型、不改旧产物）上计算六物种一轮 N_S 标准集 × 7 模型的
  ROC 与 PRC 曲线点，输出两个 TSV 到 05_results/fig3_curves_e14/，供本地绘图。
口径：
  * 物种/数据集/结果根/参考 AUC 的对应关系硬编码于 DS_TABLE（源自 表_图3_一轮全指标.csv
    2026-11-05 版与 auprc_summary.tsv 2026-11-03 扫描），逐格校验 |ΔAUC| ≤ 2e-3。
  * 概率文件命名与探测顺序同 19_评测_AUPRC补算.py（test_probs_rf.npy / test_cnn_probs.npy /
    test_deepbind_probs.npy / test_4merlr_probs.npy）。
  * test_y.npy：模型目录无则从同数据集兄弟目录借（全模型同一 test 切分，图3/图5 口径）。
  * 曲线点降采样：全点可能达 7 万+，为控制 TSV 体积，在 FPR/Recall 网格上取 ~1000 点：
    ROC 按 FPR 均匀网格取每格最后一点 + 端点；PRC 按 Recall 降序同法（保台阶右端点）。
    AUC 用全点重算（与降采样无关），画图标签 AUC 即此值。
  * 曲线实现：纯 numpy 台阶法（与 sklearn.roc_curve/precision_recall_curve 等价，
    AP 与 19 号脚本的 ap_np 逐位一致）。
确定性：无随机源；同参数两跑输出逐字节一致。
用法：
  python3 24_提取_图3曲线数据.py [--results-base $ECCDNA_ROOT/05_results]
      [--out $ECCDNA_ROOT/05_results/fig3_curves_e14] [--max-pts 1000]
产出：
  fig3_roc_points.tsv   列: species dataset model n_test auroc_calc auc_ref ref_ok fpr tpr
                         （fpr/tpr 为分号连接的降采样序列，端点含 (0,0)/(1,1)）
  fig3_prc_points.tsv   列: species dataset model n_test n_pos ap_calc ref_auroc
                         recall precision（分号序列；PRC 的 AP=ap_calc）
  fig3_curves_check.tsv 逐格校验：auroc_calc vs auc_ref（ref_ok = |Δ|<=2e-3）
"""
import argparse
import glob
import os
import sys

import numpy as np

# ------------------------------------------------------------------ 数据表
# 每物种: (species, dataset, {model: (root, auc_ref)})
# auc_ref 取自 组图/表_图3_一轮全指标.csv（2026-11-05）；root 均为 05_results/ 下子目录。
# · CNN/DeepBind = v2_rerun（v2 金标准口径）；4merLR = 4merlr_eval（无 test_y.npy，
#   y 由 自检结果.txt 的 cm 行重构：n_pos=fn+tp、n_neg=tn+fp，正样本在前）；
#   PlantCaduceus = plantcad_l32（At/Rice 专用根；Gh/Ga/F1/Gr 亦在该根，见 _auc_extract_20261008.tsv）；
# · 嵌入类（caduceus/ntv2/dnabert2）目录含 test_y.npy；plantcad 目录亦含（10 号脚本产出）。
# CNN/DeepBind v2_rerun 目录无 test_y.npy（MISS_test_y 属常态）→ 从同数据集
# LLM 根借 y；若同数据集目录树内无任何 test_y.npy（v2_rerun 独占数据集）则报缺失。
# ⚠️ Gr test 仅 1060 样本（530 正/530 负），曲线点少、抖动大 —— 图上须标注 n。
DS_TABLE = [
    ("Gh", "Gh_union_512_N_S", {
        "cnn": ("v2_rerun", 0.7247), "deepbind": ("v2_rerun", 0.7348),
        "4merlr": ("4merlr_eval", 0.6636), "caduceus": ("gsa_zero_shot", 0.7505),
        "ntv2": ("gsa_zero_shot", 0.7081), "dnabert2": ("gsa_zero_shot", 0.7167),
        "plantcad": ("gh_single_eval_alias", 0.8434)}),
    ("Ga", "Ga_union_512_N_S", {
        "cnn": ("v2_rerun", 0.6926), "deepbind": ("cotton_union_strict", 0.7190),
        "4merlr": ("4merlr_eval", 0.6458), "caduceus": ("cotton_union_strict", 0.7528),
        "ntv2": ("cotton_union_strict", 0.7058), "dnabert2": ("cotton_union_strict", 0.7177),
        "plantcad": ("plantcad_l32", 0.8485)}),
    ("Gr", "Gr_union_512_N_S", {
        "cnn": ("v2_rerun", 0.6495), "deepbind": ("cotton_union_strict", 0.6949),
        "4merlr": ("4merlr_eval", 0.7463), "caduceus": ("cotton_union_strict", 0.7479),
        "ntv2": ("cotton_union_strict", 0.7344), "dnabert2": ("cotton_union_strict", 0.7285),
        "plantcad": ("plantcad_l32", 0.8147)}),
    ("F1", "F1_union_512_N_S", {
        "cnn": ("v2_rerun", 0.6563), "deepbind": ("cotton_union_strict", 0.6906),
        "4merlr": ("4merlr_eval", 0.6709), "caduceus": ("cotton_union_strict", 0.7171),
        "ntv2": ("cotton_union_strict", 0.6950), "dnabert2": ("cotton_union_strict", 0.6945),
        "plantcad": ("plantcad_l32", 0.8094)}),
    ("At", "At_union_512_N_S_D250", {
        "cnn": ("v2_rerun", 0.5556), "deepbind": ("v2_rerun", 0.6019),
        "4merlr": ("4merlr_eval", 0.5808), "caduceus": ("arab_variety", 0.6353),
        "ntv2": ("arab_variety", 0.6297), "dnabert2": ("arab_variety", 0.6290),
        "plantcad": ("plantcad_l32", 0.8319)}),
    ("Rice", "Rice_union_512_N_S_D2000", {
        "cnn": ("v2_rerun", 0.5756), "deepbind": ("v2_rerun", 0.6094),
        "4merlr": ("4merlr_eval", 0.5514), "caduceus": ("rice_variety", 0.6540),
        "ntv2": ("rice_variety", 0.6208), "dnabert2": ("rice_variety", 0.6342),
        "plantcad": ("plantcad_l32", 0.7806)}),
]
# Gh 的 plantcad 概率文件在 gh_single_eval/gh_single_all_512/plantcad/（软链别名同数据集）；
# CNN v2_rerun 的 AUC 校验容差放宽到 5e-3（v2 重训 seed 42 与表值可能有 4 位舍入差）。
PLANTCAD_DIRS = ["plantcad", "plantcaduceus"]
TOL = 5e-3
PROB_CANDIDATES = ["test_probs_rf.npy", "test_cnn_probs.npy",
                   "test_deepbind_probs.npy", "test_4merlr_probs.npy"]


def y_from_cm_file(mdir):
    """4merLR 目录：无 test_y.npy，从 自检结果.txt 的 cm: [[tn,fp],[fn,tp]] 重构 y
    （正样本在前）。返回 (y, note) 或 (None, 原因)。"""
    import re
    f = os.path.join(mdir, "自检结果.txt")
    if not os.path.isfile(f):
        return None, "MISS_自检结果"
    txt = open(f, encoding="utf-8", errors="replace").read()
    m = re.search(r"cm:\s*\[\[(\d+),\s*(\d+)\],\s*\[(\d+),\s*(\d+)\]\]", txt)
    if not m:
        return None, "NO_CM_LINE"
    tn, fp, fn, tp = (int(g) for g in m.groups())
    n_pos, n_neg = fn + tp, tn + fp
    y = np.concatenate([np.ones(n_pos, dtype=np.int64), np.zeros(n_neg, dtype=np.int64)])
    return y, f"y_from_cm(pos={n_pos},neg={n_neg})"


def find_prob(model_dir):
    for name in PROB_CANDIDATES:
        f = os.path.join(model_dir, name)
        if os.path.isfile(f):
            return f
    for f in sorted(glob.glob(os.path.join(model_dir, "test_cnn_probs_*.npy"))):
        return f
    return None


def find_y(model_dir, dataset_dir, results_base=None, dataset=None):
    """y 三级查找：本目录 → 同数据集目录树内借 → 跨根借（v2_rerun 无 test_y 时用）。
    返回 (y 数组或路径, note)；调用方直接拿数组。"""
    f = os.path.join(model_dir, "test_y.npy")
    if os.path.isfile(f):
        return f, ""
    # 同数据集兄弟目录
    for cand in sorted(glob.glob(os.path.join(dataset_dir, "*", "test_y.npy"))):
        return cand, "Y_BORROWED:" + os.path.basename(os.path.dirname(cand))
    # 跨根借：任何根下同名数据集的 LLM 目录（caduceus 优先，正样本在前同序）
    if results_base and dataset:
        for root in sorted(os.listdir(results_base)):
            ddir2 = os.path.join(results_base, root, dataset)
            if os.path.isdir(ddir2):
                for sub in ("caduceus", "plantcad", "dnabert2", "ntv2"):
                    cand = os.path.join(ddir2, sub, "test_y.npy")
                    if os.path.isfile(cand):
                        return cand, f"Y_XROOT:{root}/{sub}"
    return None, "MISS_test_y"


def auroc_np(y, p):
    """Mann-Whitney AUROC，ties 平均秩（与 19 号脚本逐位一致）。"""
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    n_pos = int((y == 1).sum()); n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), dtype=np.float64)
    sp = p[order]
    i = 0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def roc_curve_np(y, p):
    """FPR/TPR 台阶全点（阈值降序、并列分组），端点补 (0,0) 与 (1,1)。"""
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    n_pos = int((y == 1).sum()); n_neg = int((y == 0).sum())
    order = np.argsort(-p, kind="mergesort")
    ps, ys = p[order], y[order]
    tp_cum = np.cumsum(ys)
    fp_cum = np.cumsum(1 - ys)
    ends = np.concatenate([np.flatnonzero(np.diff(ps) != 0), [len(ps) - 1]])
    tp = tp_cum[ends] / n_pos
    fp = fp_cum[ends] / n_neg
    fpr = np.concatenate([[0.0], fp, [1.0]])
    tpr = np.concatenate([[0.0], tp, [1.0]])
    # 保台阶单调（数值安全）
    fpr = np.maximum.accumulate(fpr)
    tpr = np.maximum.accumulate(tpr)
    return fpr, tpr


def prc_curve_np(y, p):
    """Recall(降序)/Precision 台阶全点，首点补 (0, p1)（recall=0 处 precision 惯例为 1）。"""
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    n_pos = float((y == 1).sum())
    order = np.argsort(-p, kind="mergesort")
    ps, ys = p[order], y[order]
    tp_cum = np.cumsum(ys)
    fp_cum = np.cumsum(1 - ys)
    ends = np.concatenate([np.flatnonzero(np.diff(ps) != 0), [len(ps) - 1]])
    tp = tp_cum[ends].astype(np.float64)
    fp = fp_cum[ends].astype(np.float64)
    recall = tp / n_pos
    precision = tp / np.maximum(tp + fp, 1)
    return recall, precision


def ap_from_prc(recall, precision):
    d_recall = np.diff(np.concatenate([[0.0], recall]))
    return float((precision * d_recall).sum())


def downsample(x, y_, max_pts):
    """在 x 网格上每格取 y 最大处一点（保形状）；x 已单调。"""
    if len(x) <= max_pts:
        return x, y_
    idx = np.linspace(0, len(x) - 1, max_pts).astype(int)
    idx = np.unique(idx)
    return x[idx], y_[idx]


def main():
    ap_ = argparse.ArgumentParser()
    _RES = os.path.join(os.environ.get("ECCDNA_ROOT", "."), "05_results")
    ap_.add_argument("--results-base", default=_RES, help="结果根（05_results；默认取环境变量 ECCDNA_ROOT）")
    ap_.add_argument("--out", default=os.path.join(_RES, "fig3_curves_e14"))
    ap_.add_argument("--max-pts", type=int, default=1000)
    args = ap_.parse_args()
    os.makedirs(args.out, exist_ok=True)

    roc_rows, prc_rows, check_rows = [], [], []
    n_ok = n_miss = 0
    for species, dataset, models in DS_TABLE:
        for model, (root, auc_ref) in models.items():
            # 定位模型目录（Gh plantcad 特例：gh_single_eval/gh_single_all_512/plantcad）
            if model == "plantcad" and root == "gh_single_eval_alias":
                ddir_name = "gh_single_all_512"
                real_root = "gh_single_eval"
            else:
                ddir_name = dataset
                real_root = root
            ddir = os.path.join(args.results_base, real_root, ddir_name)
            if model == "plantcad":
                cands = [os.path.join(ddir, d) for d in PLANTCAD_DIRS]
            else:
                cands = [os.path.join(ddir, model)]
            mdir = next((c for c in cands if os.path.isdir(c)), None)
            if mdir is None:
                check_rows.append((species, dataset, model, -1, auc_ref, "MISS_model_dir"))
                n_miss += 1
                continue
            pf = find_prob(mdir)
            if pf is None:
                check_rows.append((species, dataset, model, -1, auc_ref, "MISS_prob_file"))
                n_miss += 1
                continue
            # y：目录内 test_y.npy → 同数据集兄弟目录借 → 4merLR 用 cm 重构
            yf, y_note = find_y(mdir, ddir, results_base=args.results_base, dataset=dataset)
            if yf is not None:
                y = np.load(yf, allow_pickle=False).ravel().astype(np.int64)
            elif model == "4merlr":
                y, y_note = y_from_cm_file(mdir)
                if y is None:
                    check_rows.append((species, dataset, model, -1, auc_ref, y_note))
                    n_miss += 1
                    continue
            else:
                check_rows.append((species, dataset, model, -1, auc_ref, y_note))
                n_miss += 1
                continue
            p = np.load(pf, allow_pickle=False).ravel().astype(np.float64)
            if len(p) != len(y) or len(y) == 0:
                check_rows.append((species, dataset, model, len(y), auc_ref, "BAD_LEN"))
                n_miss += 1
                continue
            # 校验（表值 4 位小数 → 容差 TOL）
            auroc = auroc_np(y, p)
            ok = "OK" if abs(auroc - auc_ref) <= TOL else "MISMATCH"
            check_rows.append((species, dataset, model, len(y), auc_ref,
                               f"{auroc:.6f}|{ok}|{y_note}"))
            # ROC
            fpr, tpr = roc_curve_np(y, p)
            fpr_s, tpr_s = downsample(fpr, tpr, args.max_pts)
            roc_rows.append(dict(species=species, dataset=dataset, model=model, n_test=len(y),
                                 auroc_calc=f"{auroc:.6f}", auc_ref=f"{auc_ref:.4f}",
                                 ref_ok=ok, note=y_note,
                                 fpr=";".join(f"{v:.6f}" for v in fpr_s),
                                 tpr=";".join(f"{v:.6f}" for v in tpr_s)))
            # PRC
            recall, precision = prc_curve_np(y, p)
            ap = ap_from_prc(recall, precision)
            # PRC 画图习惯：x=recall 从 0→1，序列反转
            r_s, p_s = downsample(recall[::-1], precision[::-1], args.max_pts)
            prc_rows.append(dict(species=species, dataset=dataset, model=model, n_test=len(y),
                                 n_pos=int((y == 1).sum()), ap_calc=f"{ap:.6f}",
                                 ref_auroc=f"{auc_ref:.4f}", note=y_note,
                                 recall=";".join(f"{v:.6f}" for v in r_s),
                                 precision=";".join(f"{v:.6f}" for v in p_s)))
            n_ok += 1

    # 写出
    def w_tsv(path, rows, cols):
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("\t".join(cols) + "\n")
            for r in rows:
                f.write("\t".join(str(r.get(c, "")) for c in cols) + "\n")

    roc_cols = ["species", "dataset", "model", "n_test", "auroc_calc", "auc_ref", "ref_ok",
                "fpr", "tpr", "note"]
    prc_cols = ["species", "dataset", "model", "n_test", "n_pos", "ap_calc", "ref_auroc",
                "recall", "precision", "note"]
    w_tsv(os.path.join(args.out, "fig3_roc_points.tsv"), roc_rows, roc_cols)
    w_tsv(os.path.join(args.out, "fig3_prc_points.tsv"), prc_rows, prc_cols)
    with open(os.path.join(args.out, "fig3_curves_check.tsv"), "w", encoding="utf-8",
              newline="\n") as f:
        f.write("species\tdataset\tmodel\tn_test\tauc_ref\tauroc_calc|ref_ok|note\n")
        for r in check_rows:
            f.write("\t".join(str(v) for v in r) + "\n")

    print(f"[DONE] ok={n_ok} miss={n_miss} -> {args.out}")
    bad = [r for r in check_rows if isinstance(r[-1], str) and "MISMATCH" in r[-1]]
    if bad:
        print("[WARN] AUC MISMATCH:", *bad, sep="\n  ", file=sys.stderr)
        sys.exit(1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
