#!/usr/bin/env python3
"""
23_分析_嵌入系统发育.py —— 六物种冻结嵌入的"系统发育"结构
问题：模型内部（嵌入空间）的物种间距离结构，是否与真实谱系距离同构（DNABERT-S 范式）？
做法：
  1. 六物种现行标准集 test_emb.npy（LLM 冻结嵌入，与图3/图5 同一份）→ 物种质心
  2. 质心两两余弦距离 → WPGMA 聚类树（纯 numpy 确定性实现）
  3. 树的 cophenetic 距离 vs 文献分歧时间（与 20 号同一 MYA 矩阵）的 Spearman 相关 + 置换 p
  4. t-SNE 散点数据（sklearn；每物种降采样 ≤2000，random.Random(42) 取样、random_state=42）
输出（--out）：
  emb_phylodata/<model>/pairwise_dist.tsv · upgma_cophenetic_vs_mya.tsv · tsne_coords.tsv · summary.tsv
确定性：WPGMA/质心/相关全部确定性；t-SNE random_state=42；两跑逐字节一致（sklearn 版本锁定）。
嵌入路径（2026-10-20 审计锁定口径，同图5）：
  caduceus/dnabert2/ntv2 : Gh=lengrad/Gh_union_512_N_S; Ga/Gr/F1=cotton_union_strict/*_union_512_N_S;
                           At=arab_variety/At_union_512_N_S_D250; Rice=rice_variety/Rice_union_512_N_S_D2000
  plantcaduceus          : Gh=lengrad_plantcad/Gh_union_512_N_S; 余=plantcad_l32/<同名>
"""
from itertools import permutations
import argparse, json, os, random, sys

import numpy as np

SPECIES = ["Gh", "Ga", "Gr", "F1", "At", "Rice"]
DS = {"Gh": "Gh_union_512_N_S", "Ga": "Ga_union_512_N_S", "Gr": "Gr_union_512_N_S",
      "F1": "F1_union_512_N_S", "At": "At_union_512_N_S_D250", "Rice": "Rice_union_512_N_S_D2000"}
MYA_MID = {frozenset(("Ga", "Gr")): 7.5, frozenset(("Gh", "Ga")): 4.5, frozenset(("Gh", "Gr")): 4.5,
           frozenset(("Gh", "F1")): 4.5, frozenset(("Ga", "F1")): 3.75, frozenset(("Gr", "F1")): 3.75,
           frozenset(("At", "Gh")): 110.0, frozenset(("At", "Ga")): 110.0, frozenset(("At", "Gr")): 110.0,
           frozenset(("At", "F1")): 110.0, frozenset(("Rice", "Gh")): 150.0,
           frozenset(("Rice", "Ga")): 150.0, frozenset(("Rice", "Gr")): 150.0,
           frozenset(("Rice", "F1")): 150.0, frozenset(("At", "Rice")): 150.0}
ROOTS = {"caduceus": {"Gh": "lengrad", "Ga": "cotton_union_strict", "Gr": "cotton_union_strict",
                      "F1": "cotton_union_strict", "At": "arab_variety", "Rice": "rice_variety"},
         "dnabert2": None, "ntv2": None,
         "plantcaduceus": {"Gh": "lengrad_plantcad", "Ga": "plantcad_l32", "Gr": "plantcad_l32",
                           "F1": "plantcad_l32", "At": "plantcad_l32", "Rice": "plantcad_l32"}}
for m in ("dnabert2", "ntv2"):
    ROOTS[m] = ROOTS["caduceus"]


def spearman(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    rx = rankdata(x); ry = rankdata(y)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def rankdata(a):
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), float)
    sa = a[order]; i = 0
    while i < len(sa):
        j = i
        while j + 1 < len(sa) and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def wpgma(D):
    """D: 对称距离方阵 → cophenetic 距离方阵（确定性：并列取最小索引）。"""
    n = D.shape[0]
    clusters = [[i] for i in range(n)]
    cop = np.zeros((n, n))
    cur = D.astype(float).copy()
    heights = [0.0] * n
    node_of = list(range(n))
    while len(clusters) > 1:
        m = len(cur)
        best = None
        for a in range(m):
            for b in range(a + 1, m):
                if best is None or cur[a, b] < cur[best[0], best[1]]:
                    best = (a, b)
        a, b = best
        h = cur[a, b] / 2.0
        newc = clusters[a] + clusters[b]
        for i in clusters[a]:
            for j in clusters[b]:
                cop[i, j] = cop[j, i] = 2 * h
        for idx in clusters[a] + clusters[b]:
            heights[idx] = h
        newrow = (cur[a] + cur[b]) / 2.0  # 新距离=平均（WPGMA）；确定性并列取最小索引
        keep = [k for k in range(m) if k not in (a, b)]
        newcur = np.zeros((m - 1, m - 1))
        for xi, x in enumerate(keep):
            for yi, y in enumerate(keep):
                newcur[xi, yi] = cur[x, y]
            newrow_sub = (cur[a][x] + cur[b][x]) / 2.0
            newcur[xi, m - 2] = newcur[m - 2, xi] = newrow_sub
        cur = newcur
        clusters = [clusters[k] for k in keep] + [newc]
    return cop


def exact_label_permutation_p(cophenetic, times, indices):
    """Two-sided exact test with dataset labels as the permutation units."""
    if len(times) != len(indices[0]):
        raise ValueError("The divergence matrix must cover every dataset pair.")
    observed = spearman(times, cophenetic[indices])
    if not np.isfinite(observed):
        return float("nan")
    count = hits = 0
    for order in permutations(range(cophenetic.shape[0])):
        statistic = spearman(times, cophenetic[np.ix_(order, order)][indices])
        hits += abs(statistic) >= abs(observed) - 1e-12
        count += 1
    return hits / count


def main():
    ap = argparse.ArgumentParser()
    _RES = os.path.join(os.environ.get("ECCDNA_ROOT", "."), "05_results")
    ap.add_argument("--results-base", default=_RES, help="结果根（05_results；默认取环境变量 ECCDNA_ROOT）")
    ap.add_argument("--out", default=os.path.join(_RES, "emb_phylodata"))
    ap.add_argument("--tsne-per-species", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--models", default="caduceus,dnabert2,ntv2,plantcaduceus")
    ap.add_argument("--no-tsne", action="store_true", help="跳过 t-SNE（冒烟用，避免 sklearn 依赖）")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    summary = []
    for model in args.models.split(","):
        roots = ROOTS[model]
        emb, n_per = {}, {}
        for sp in SPECIES:
            sub = "" if model == "plantcaduceus" else model  # plantcaduceus 的结果目录为扁平结构（root/<ds>/test_emb.npy，无模型子层）
            f = os.path.join(args.results_base, roots[sp], DS[sp], sub, "test_emb.npy")
            if not os.path.isfile(f):
                print(f"[WARN] {model}/{sp} 缺嵌入：{f}", file=sys.stderr)
                continue
            e = np.load(f, allow_pickle=False)
            if e.ndim > 2:
                e = e.reshape(e.shape[0], -1)
            emb[sp] = e.astype(np.float64)
            n_per[sp] = e.shape[0]
        sps = [s for s in SPECIES if s in emb]
        if len(sps) < 4:
            summary.append((model, "INSUFFICIENT_SPECIES", len(sps)))
            continue
        cents = np.stack([emb[s].mean(axis=0) for s in sps])
        cents_n = cents / np.maximum(np.linalg.norm(cents, axis=1, keepdims=True), 1e-12)
        D = 1.0 - cents_n @ cents_n.T
        D = np.maximum(D, 0.0)
        D = (D + D.T) / 2.0
        np.fill_diagonal(D, 0.0)
        cop = wpgma(D)
        iu = np.triu_indices(len(sps), 1)
        xs, ys = [], []
        for i, j in zip(*iu):
            key = frozenset((sps[i], sps[j]))
            if key in MYA_MID:
                xs.append(MYA_MID[key]); ys.append(cop[i, j])
        rho0 = spearman(xs, ys)  # 置换 p（seed 固定）
        prng = random.Random(args.seed)
        ys_l = list(ys); cnt = 0
        for _ in range(10000):
            prng.shuffle(ys_l)
            r = spearman(xs, ys_l)
            if r == r and abs(r) >= abs(rho0) - 1e-12:
                cnt += 1
        p = (cnt + 1) / 10001
        exact_p = exact_label_permutation_p(np.round(cop, 6), xs, iu)  # Match the precision of the published pairwise table.
        od = os.path.join(args.out, model)
        os.makedirs(od, exist_ok=True)
        with open(f"{od}/pairwise_dist.tsv", "w", encoding="utf-8", newline="\n") as f:
            f.write("sp_i\tsp_j\tcos_dist\tcophenetic\tmya_mid\n")
            for i, j in zip(*iu):
                f.write(f"{sps[i]}\t{sps[j]}\t{D[i,j]:.6f}\t{cop[i,j]:.6f}\t"
                        f"{MYA_MID.get(frozenset((sps[i], sps[j])), float('nan'))}\n")
        with open(f"{od}/upgma_cophenetic_vs_mya.tsv", "w", encoding="utf-8", newline="\n") as f:
            f.write("mya_mid\tcophenetic\n")
            for x, y in zip(xs, ys):
                f.write(f"{x}\t{y:.6f}\n")
        summary.append((model, "OK", len(sps), f"rho={rho0:.4f}", f"perm_p={p:.5f}",
                        "n_per_sp=" + ",".join(f"{s}:{n_per[s]}" for s in sps), f"{exact_p:.10g}"))
        if not args.no_tsne:  # t-SNE
            try:
                from sklearn.manifold import TSNE
            except ImportError:
                summary.append((model, "TSNE_SKLEARN_MISSING"))
                continue
            idx, lab = [], []
            for si, s in enumerate(sps):
                take = list(range(emb[s].shape[0]))
                if len(take) > args.tsne_per_species:
                    take = sorted(rng.sample(take, args.tsne_per_species))
                idx.extend(emb[s][t] for t in take)
                lab.extend([s] * len(take))
            X = np.stack(idx)
            Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
            ts = TSNE(n_components=2, init="pca", perplexity=30, random_state=args.seed)
            Y = ts.fit_transform(Xn)
            with open(f"{od}/tsne_coords.tsv", "w", encoding="utf-8", newline="\n") as f:
                f.write("species\ttsne1\ttsne2\n")
                for s, y in zip(lab, Y):
                    f.write(f"{s}\t{y[0]:.6f}\t{y[1]:.6f}\n")
    os.makedirs(args.out, exist_ok=True)
    with open(f"{args.out}/summary.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("model\tstatus\tn_species\tcophenetic_vs_mya_spearman\tperm_p\tn_per_species\texact_label_permutation_p\n")
        for r in summary:
            f.write("\t".join(map(str, r)) + "\n")
    print("[DONE]", *summary, sep="\n  ")


if __name__ == "__main__":
    main()
