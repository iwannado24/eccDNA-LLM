#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
21_分析_敏感度微同源对齐.py —— SUP-E11（v2）：图6 模型敏感度曲线 × 断点机制特征曲线
问题：模型位置敏感性（|Δp|~rel）锚定在什么数据特征上？检验两个机制假设：
  H-MH：断点微同源（直接重复）密度 —— 容差版：在 junc+o（|o|≤16，吸收位点合并接点抖动）处
        找最长精确直接重复 k（≤64bp），窗口被 [j-o-k, j-o+k) 覆盖的序列比例即密度
  H-AT：窗口 AT 比例曲线（Fig2.6 已见断点 0 位 AT 下凹，此处逐窗口对齐）
数据：
  A. fig6_perturb/{sp}/{model}/perturb_profile.json（服务器命名）或 {model}_perturb_profile.json（镜像命名）
  B. 04_datasets/<ds>/test/positive.fa（512bp，断点=第256位；全量不抽样）
统计：逐物种×模型×特征 Spearman(dp_mean[50], curve[50]) + 置换 p（10^4，random.Random(42)）
输出：mh_stats.tsv、align_correlation.tsv、curve_<sp>.tsv（rel, mh_density, at_pct, dp_<model>…）
确定性：除置换（显式 seed）外无随机源；同参数两跑逐字节一致。
"""
import argparse, glob, json, os, random

import numpy as np

SPECIES_DS = {"Gh": "Gh_union_512_N_S", "Ga": "Ga_union_512_N_S", "Gr": "Gr_union_512_N_S",
              "F1": "F1_union_512_N_S", "At": "At_union_512_N_S_D250", "Rice": "Rice_union_512_N_S_D2000"}
KMAX = 64
OFF_MAX = 16
WLEN = 20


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


def perm_p(x, y, n_perm, seed=42):
    rng = random.Random(seed)
    rho0 = spearman(x, y)
    if rho0 != rho0:
        return float("nan"), float("nan")
    y2 = list(y); cnt = 0
    for _ in range(n_perm):
        rng.shuffle(y2)
        r = spearman(x, y2)
        if r == r and abs(r) >= abs(rho0) - 1e-12:
            cnt += 1
    return rho0, (cnt + 1) / (n_perm + 1)


def read_fasta(path):
    seqs, seq = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith(">"):
                if seq:
                    seqs.append("".join(seq).upper()); seq = []
            else:
                seq.append(line.strip())
    if seq:
        seqs.append("".join(seq).upper())
    return seqs


def best_ko(s, junc=256, off_max=OFF_MAX):
    """在 junc+o 处找最长直接重复；并列 k 取 |o| 最小、再取 o 最小（确定性）。"""
    L = len(s)
    best_k, best_o = 0, 0
    for o in range(-off_max, off_max + 1):
        j = junc + o
        hi = min(KMAX, j, L - j)
        for k in range(hi, 0, -1):
            if s[j - k:j] == s[j:j + k]:
                key = (-k, abs(o), o)
                bkey = (-best_k, abs(best_o), best_o)
                if key < bkey:
                    best_k, best_o = k, o
                break
    return best_k, best_o


def main():
    ap = argparse.ArgumentParser()
    _WORK = os.path.join(os.environ.get("ECCDNA_ROOT", "."))
    _RES = os.path.join(_WORK, "05_results")
    ap.add_argument("--perturb-root", default=os.path.join(_RES, "fig6_perturb"),
                    help="18 号产物根（默认取环境变量 ECCDNA_ROOT）")
    ap.add_argument("--ds-root", default=os.path.join(_WORK, "04_datasets"))
    ap.add_argument("--out", default=os.path.join(_RES, "fig6_perturb", "e11_mh_align"))
    ap.add_argument("--n-perm", type=int, default=10000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    corr_rows, mh_rows = [], []
    for sp, ds in SPECIES_DS.items():
        fa = os.path.join(args.ds_root, ds, "test", "positive.fa")
        if not os.path.isfile(fa):
            print(f"[WARN] {sp} 缺正样本 fasta: {fa}")
            continue
        seqs = read_fasta(fa)
        kos = [best_ko(s) for s in seqs]
        ks = np.array([k for k, _ in kos], dtype=np.int64)
        os_arr = np.array([o for _, o in kos], dtype=np.int64)
        mh_rows.append((sp, ds, len(seqs), float(ks.mean()), float(np.median(ks)),
                        float((ks >= 5).mean()), float((ks >= 2).mean()), float((ks == 0).mean()),
                        float((os_arr != 0).mean())))

        prof_files = [f for f in
                      sorted(glob.glob(os.path.join(args.perturb_root, sp, "*_perturb_profile.json")) +
                             glob.glob(os.path.join(args.perturb_root, sp, "*", "perturb_profile.json")))
                      if os.path.isfile(f)]
        rels, starts, dp_models = None, None, {}
        for pf in prof_files:
            base = os.path.basename(pf)
            model = (os.path.basename(os.path.dirname(pf)) if base == "perturb_profile.json"
                     else base.replace("_perturb_profile.json", ""))
            prof = json.load(open(pf, encoding="utf-8"))["profile"]
            if rels is None:
                rels = np.array([p["rel"] for p in prof], dtype=float)
                starts = [int(p["start"]) for p in prof]
            dp_models[model] = np.array([p["dp_mean"] for p in prof], dtype=float)
        if rels is None:
            print(f"[WARN] {sp} 无 profile json")
            continue
        # MH 密度：窗口中心 pos=256+rel 是否被 [256+o-k, 256+o+k) 覆盖
        pos = 256.0 + rels
        cover = ((pos[None, :] >= (256 + os_arr - ks)[:, None]) &
                 (pos[None, :] < (256 + os_arr + ks)[:, None]))
        dens = cover.mean(axis=0)
        # AT 曲线：每窗口 20bp 的 AT 比例
        at = np.array([np.mean([sum(ch in "AT" for ch in s[st:st + WLEN]) / max(len(s[st:st + WLEN]), 1)
                                for s in seqs]) for st in starts], dtype=float)
        with open(f"{args.out}/curve_{sp}.tsv", "w", encoding="utf-8", newline="\n") as f:
            f.write("rel\tmh_density\tat_pct\t" + "\t".join(f"dp_{m}" for m in sorted(dp_models)) + "\n")
            for i in range(len(rels)):
                f.write(f"{rels[i]:.0f}\t{dens[i]:.6f}\t{at[i]:.6f}\t" +
                        "\t".join(f"{dp_models[m][i]:.8f}" for m in sorted(dp_models)) + "\n")
        for model, dp in sorted(dp_models.items()):
            rho_m, p_m = perm_p(list(dens), list(dp), args.n_perm)
            rho_a, p_a = perm_p(list(at), list(dp), args.n_perm)
            corr_rows.append((sp, model, len(seqs), "MH_density",
                              f"{rho_m:.4f}", f"{p_m:.5f}"))
            corr_rows.append((sp, model, len(seqs), "AT_pct",
                              f"{rho_a:.4f}", f"{p_a:.5f}"))
    with open(f"{args.out}/mh_stats.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("species\tdataset\tn_seq\tmean_k\tmedian_k\tfrac_k_ge5\tfrac_k_ge2\tfrac_k_eq0\tfrac_off_ne0\n")
        for r in mh_rows:
            f.write("\t".join(map(str, (r[0], r[1], r[2]))) + "\t" +
                    "\t".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r[3:]) + "\n")
    with open(f"{args.out}/align_correlation.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("species\tmodel\tn_seq\tfeature\tspearman_rho\tperm_p\n")
        for r in corr_rows:
            f.write("\t".join(map(str, r)) + "\n")
    print(f"[DONE] species={len(mh_rows)} corr_rows={len(corr_rows)} -> {args.out}")


if __name__ == "__main__":
    main()
