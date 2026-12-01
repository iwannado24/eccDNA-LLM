#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
20_分析_谱系距离相关性.py —— SUP-E10：谱系/组成距离 × 泛化差距 ΔAUC 的定量相关
输入：fig5_xfer/_analysis/xfer_delta_delong.tsv（224 行：32 对 × 7 模型）
距离代理（两套，均写死并可追溯）：
  A. 文献分歧时间（Mya，取区间中点；敏感性用区间均匀抽样 10^4 次检验 Spearman 稳定性）
     - Ga↔Gr（棉属 A/D 二倍体分化）5–10 Mya 中点 7.5：Wendel/Cronn 棉属系统发育通说
     - 异源多倍体 Gh 形成 1–2 Mya 中点 1.5：Gh 与 Ga/Gr 的全基因组距离取亚基因组平均
     - F1（Ga×Gr 杂交）与任一亲本取 (0+7.5)/2，与 Gh 取亚基因组平均
     - 棉属↔拟南芥（锦葵目↔十字花目，rosid 内）100–120 Mya 中点 110
     - 棉属/拟南芥↔水稻（真双子叶↔单子叶）140–160 Mya 中点 150
  B. 基因组 AT% 距离 |AT_i−AT_j|（项目 Fig2.6 整基因组本底：Gh 65.64 / Ga 64.80 /
     Gr 66.77 / F1 65.42 / At 63.94 / Rice 56.43）
统计：
  - 方向对级（n=30，去阶梯 2 对）：Spearman ρ（距离 vs Δ）+ 置换检验 p（10^4，random.Random(42)）
  - 无向对级（n=15）：双向 Δ 取均值后同上
  - 逐模型 + 七模型平均 两层
  - 剔除 note 非空行（对照塌缩等）作敏感性
确定性：置换用 random.Random(42)；无其他随机源；两跑逐字节一致。
"""
import argparse, os, random, sys

import numpy as np

SP = {"Gh": "Gh", "Ga": "Ga", "Gr": "Gr", "F1": "F1", "At": "At", "Rice": "Rice"}
MYA_MID = {frozenset(("Ga", "Gr")): 7.5, frozenset(("Gh", "Ga")): 4.5, frozenset(("Gh", "Gr")): 4.5,
           frozenset(("Gh", "F1")): 4.5, frozenset(("Ga", "F1")): 3.75, frozenset(("Gr", "F1")): 3.75}
for cotton in ("Gh", "Ga", "Gr", "F1"):
    MYA_MID[frozenset((cotton, "At"))] = 110.0
    MYA_MID[frozenset((cotton, "Rice"))] = 150.0
MYA_MID[frozenset(("At", "Rice"))] = 150.0
# 抽样区间（敏感性用）：(lo, hi)
MYA_RANGE = {k: (v - 2.5, v + 2.5) if v <= 10 else ((v - 10, v + 10) if v <= 110 else (v - 10, v + 10))
             for k, v in MYA_MID.items()}
AT_PCT = {"Gh": 65.64, "Ga": 64.80, "Gr": 66.77, "F1": 65.42, "At": 63.94, "Rice": 56.43}
LADDER_PAIRS = {"GaGrF1-2-At", "Cotton4-2-At"}  # 训练侧多物种，距离未定义，排除
MODELS = ["cnn", "deepbind", "4merlr", "caduceus", "dnabert2", "ntv2", "plantcaduceus"]


def spearman(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    rx = rankdata_simple(x); ry = rankdata_simple(y)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def rankdata_simple(a):
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), float)
    sa = a[order]
    i = 0
    while i < len(sa):
        j = i
        while j + 1 < len(sa) and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def perm_p(x, y, n_perm, seed=42):
    """双侧置换检验：|rho_observed| 与置换分布比较。random.Random(seed) 显式种子。"""
    rng = random.Random(seed)
    rho0 = spearman(x, y)
    if rho0 != rho0:
        return float("nan"), 0
    y = list(y)
    cnt = 0
    for _ in range(n_perm):
        rng.shuffle(y)
        r = spearman(x, y)
        if r == r and abs(r) >= abs(rho0) - 1e-12:
            cnt += 1
    return rho0, (cnt + 1) / (n_perm + 1)


def parse_pairs(pair):
    tr, te = pair.split("-2-")
    return tr, te


def main():
    ap = argparse.ArgumentParser()
    _XFER = os.path.join(os.environ.get("ECCDNA_ROOT", "."), "05_results", "fig5_xfer")
    ap.add_argument("--delta", default=os.path.join(_XFER, "_analysis", "xfer_delta_delong.tsv"),
                    help="26 号产出的 Δ 表（默认取环境变量 ECCDNA_ROOT）")
    ap.add_argument("--out", default=os.path.join(_XFER, "e10_phylodist"))
    ap.add_argument("--n-perm", type=int, default=10000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = []
    with open(args.delta, encoding="utf-8") as f:
        head = f.readline().rstrip("\n").split("\t")
        for line in f:
            p = line.rstrip("\n").split("\t")
            r = dict(zip(head, p))
            if not (r.get("delta") or "").strip():
                continue   # 池级测试行无 Δ（26 号自 F5-E08 起写「池级测试无单物种对照」），不参与相关分析
            r["delta"] = float(r["delta"])
            rows.append(r)

    # 方向对级（去阶梯对与 note 异常行在敏感性中处理）
    pairs = [p for p in sorted({r["pair"] for r in rows}) if p not in LADDER_PAIRS]

    def dist_of(pair, table):
        tr, te = parse_pairs(pair)
        return table[frozenset((tr, te))]

    def at_dist(pair):
        tr, te = parse_pairs(pair)
        return abs(AT_PCT[tr] - AT_PCT[te])

    out_corr = []  # scope, model, dist_type, n, rho, perm_p
    # 无向聚合
    undirected = {}
    for p in pairs:
        tr, te = parse_pairs(p)
        rev = f"{te}-2-{tr}"
        undirected[frozenset((tr, te))] = (p, rev)

    def mean_delta(model_rows, p, rev, model=None):
        vals = [r["delta"] for r in model_rows
                if r["pair"] in (p, rev) and (model is None or r["model"] == model)]
        return sum(vals) / len(vals) if vals else float("nan")

    clean = [r for r in rows if not (r.get("note") or "").strip()]
    for scope_name, rowset in (("all", rows), ("clean", clean)):
        for model in MODELS + ["MEAN7"]:
            rs = rowset if model == "MEAN7" else [r for r in rowset if r["model"] == model]
            if not rs:
                continue
            # 方向级：每对取该方向（train→test）的 Δ
            xs_m = [dist_of(p, MYA_MID) for p in pairs]
            xs_a = [at_dist(p) for p in pairs]
            ys = []
            for p in pairs:
                tr, te = parse_pairs(p)
                vals = [r["delta"] for r in rs if r["pair"] == p]
                ys.append(sum(vals) / len(vals) if vals else float("nan"))
            ok = [i for i, v in enumerate(ys) if v == v]
            rho_m, p_m = perm_p([xs_m[i] for i in ok], [ys[i] for i in ok], args.n_perm)
            rho_a, p_a = perm_p([xs_a[i] for i in ok], [ys[i] for i in ok], args.n_perm)
            out_corr.append((f"{scope_name}/directed", model, "divergence_Mya", len(ok),
                             f"{rho_m:.4f}", f"{p_m:.5f}"))
            out_corr.append((f"{scope_name}/directed", model, "AT_pct_dist", len(ok),
                             f"{rho_a:.4f}", f"{p_a:.5f}"))
            # 无向级
            xs_mu, xs_au, ys_u = [], [], []
            for key, (p, rev) in undirected.items():
                vals = [r["delta"] for r in rs if r["pair"] in (p, rev)]
                if vals:
                    xs_mu.append(MYA_MID[key]); xs_au.append(abs(
                        AT_PCT[list(key)[0]] - AT_PCT[list(key)[1]]))
                    ys_u.append(sum(vals) / len(vals))
            rho_mu, p_mu = perm_p(xs_mu, ys_u, args.n_perm)
            rho_au, p_au = perm_p(xs_au, ys_u, args.n_perm)
            out_corr.append((f"{scope_name}/undirected", model, "divergence_Mya", len(ys_u),
                             f"{rho_mu:.4f}", f"{p_mu:.5f}"))
            out_corr.append((f"{scope_name}/undirected", model, "AT_pct_dist", len(ys_u),
                             f"{rho_au:.4f}", f"{p_au:.5f}"))

    # 敏感性：区间抽样下无向 MEAN7 Spearman 分布
    rng = random.Random(42)
    sens = []
    clean_mean = [r for r in clean]
    base_ys = []
    keys = []
    for key, (p, rev) in undirected.items():
        vals = [r["delta"] for r in clean_mean if r["pair"] in (p, rev)]
        if vals:
            base_ys.append(sum(vals) / len(vals)); keys.append(key)
    for _ in range(10000):
        xs = [rng.uniform(*MYA_RANGE[k]) for k in keys]
        rho = spearman(xs, base_ys)
        if rho == rho:
            sens.append(rho)
    sens_arr = np.array(sens)

    with open(f"{args.out}/e10_correlation.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("scope\tmodel\tdistance_type\tn\tspearman_rho\tperm_p\n")
        for r in out_corr:
            f.write("\t".join(map(str, r)) + "\n")
    with open(f"{args.out}/e10_pair_level.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("pair_undirected\tpair_fwd\tpair_rev\tdivergence_Mya_mid\tAT_pct_dist\tmean_delta_all")
        for m in MODELS:
            f.write(f"\tdelta_{m}")
        f.write("\n")
        for key, (p, rev) in undirected.items():
            f.write("/".join(sorted(key)) + f"\t{p}\t{rev}\t{MYA_MID[key]}\t"
                    f"{abs(AT_PCT[list(key)[0]] - AT_PCT[list(key)[1]]):.2f}\t"
                    f"{mean_delta(rows, p, rev):.4f}")
            for m in MODELS:
                f.write(f"\t{mean_delta([r for r in rows if r['model'] == m], p, rev):.4f}")
            f.write("\n")
    with open(f"{args.out}/e10_sensitivity.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("n_draws\tseed\trho_mean\trho_p2.5\trho_p50\trho_p97.5\tfrac_negative\tfrac_sig5pct_na\n")
        qs = np.percentile(sens_arr, [2.5, 50, 97.5])
        f.write(f"10000\t42\t{sens_arr.mean():.4f}\t{qs[0]:.4f}\t{qs[1]:.4f}\t{qs[2]:.4f}\t"
                f"{float((sens_arr < 0).mean()):.4f}\tna\n")
    print(f"[DONE] corr_rows={len(out_corr)} pairs_undirected={len(keys)} "
          f"sens_rho_mean={sens_arr.mean():.4f} -> {args.out}")


if __name__ == "__main__":
    main()
