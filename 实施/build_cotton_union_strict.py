#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ga/Gr/F1 单品种并集【严格负样本】构建：镜像 build_gh_single_all.py 金标准流程。
流程：读两样本 union all_loci.tsv -> same_locus(TOL=250) 合并 -> 主染色体过滤 -> 染色体级 ~70/30 切分
      -> 对每个规则(N/0/5) x 长度(512/600)：build_union_fa(侧翼，正样本) + extract_negative(无 --te，严格负样本)
      -> 组装 {V}_union_{L}_{N|0|5}_S/{train,test}/{positive,negative}.fa。
区别 build_cotton_union_variety.py：负样本改用 extract_negative（严格：非重复MAPQ==0 + GC匹配 + >=500bp + 染色体分布一致），
而非自写纯随机 random_negatives()。输出建到 _strict_build/ 暂存，与纯随机(仍 _S)不冲突。
用法: python3 build_cotton_union_strict.py Ga [--all]
  每品种：Ga/Gr 用 ChrNN、F1 用 A2_Chr/D5_Chr。
"""
import argparse
import itertools
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))               # 实施/
SCR = os.path.dirname(HERE)                                      # 仓库根
_WORK = os.path.join(os.environ.get("ECCDNA_ROOT", "."))
GENOME = os.path.join(_WORK, "00_genome")
BUILD_BASE = os.path.join(_WORK, "04_datasets", "_union_build", "cotton")
OUT_BASE = os.path.join(_WORK, "04_datasets", "_strict_build")

# 命名后缀/阈值
SUFFIX = {"all": "N", "ge1": "0", "ge5": "5"}
thr_map = {"all": 0, "ge1": 1, "ge5": 5}
# [2026-09-21] 600 档已弃用（其负样本脚本 extract_negative_600.py 已归档）
NEG = {512: SCR + "/06_负样本_严格.py"}          # 发布版：参数化严格负样本（调用时传 --seq-len）
LENS = [512]   # [2026-09-21] 600 档已弃用

VAR = {
    "Ga": dict(ref=GENOME + "/cotton/cotton_Ga.fa", samples=("Ga-1", "Ga-2"),
               MAIN_RE=re.compile(r"^Chr\d+$"), method="simple"),
    "Gr": dict(ref=GENOME + "/cotton/cotton_Gr.fa", samples=("Gr-1", "Gr-2"),
               MAIN_RE=re.compile(r"^Chr\d+$"), method="simple"),
    "F1": dict(ref=GENOME + "/cotton/cotton_F1.fa", samples=("F1-1", "F1-2"),
               MAIN_RE=re.compile(r"^A2_Chr\d+$|^D5_Chr\d+$"), method="kakd"),
}


def read_all_loci(path):
    rows = []
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 5:
                continue
            try:
                rows.append((p[0], int(p[1]), int(p[2]), int(p[3]), int(p[4])))
            except ValueError:
                continue
    return rows


def same_locus(a, b, tol=250):
    if a[0] != b[0]:
        return False
    c1, s1, e1 = a
    c2, s2, e2 = b
    if e1 < s2 - tol or e2 < s1 - tol:
        return False
    if abs(s1 - s2) > tol or abs(e1 - e2) > tol:
        return False
    return True


def cnum(c):
    m_main = re.search(r"(\d+)$", c)
    return int(m_main.group(1)) if m_main else 0


def pick_test_simple(chrom_counts, total):
    """diploid(Ga/Gr ChrNN)：k 组合搜 ~70/30。"""
    chroms = sorted(chrom_counts.keys(), key=cnum)
    best = None
    for k in range(1, len(chroms)):
        for combo in itertools.combinations(chroms, k):
            te = sum(chrom_counts[c] for c in combo)
            err = abs((total - te) / total - 0.70)
            if best is None or err < best[0]:
                best = (err, set(combo), te, total - te)
    _, test_set, te, tr = best
    return test_set, tr, te


def pick_test_ad(chrom_counts, total):
    """tetraploid(F1 A2_Chr/D5_Chr)：kA/kD 平衡搜 ~70/30。"""
    A = sorted([c for c in chrom_counts if c.startswith("A2_Chr")], key=cnum)
    D = sorted([c for c in chrom_counts if c.startswith("D5_Chr")], key=cnum)
    best = None
    for kA in range(1, len(A) + 1):
        for kD in range(1, len(D) + 1):
            for ta in itertools.combinations(A, kA):
                for td in itertools.combinations(D, kD):
                    te = sum(chrom_counts[c] for c in ta) + sum(chrom_counts[c] for c in td)
                    err = abs((total - te) / total - 0.70)
                    if best is None or err < best[0]:
                        best = (err, set(ta) | set(td), te, total - te)
    _, test_set, te, tr = best
    return test_set, tr, te


def count_fa(path):
    n = 0
    with open(path) as f:
        for line in f:
            if line.startswith(">"):
                n += 1
    return n


def build_one(v, cfg, L, thr_name, thr, loci_all, test_chroms):
    """thr 读段过滤 -> 切 train/test -> build_union_fa(正) + extract_negative(严格负)。"""
    loci = [m for m in loci_all if m[3] >= thr]
    train = [m for m in loci if m[0] not in test_chroms]
    test = [m for m in loci if m[0] in test_chroms]
    print("[%s %s %s] 位点 %d -> train %d / test %d" % (v, SUFFIX[thr_name], L, len(loci), len(train), len(test)))
    for part, ploci in (("train", train), ("test", test)):
        d = "%s/%s_union_%d_%s_S/%s" % (OUT_BASE, v, L, SUFFIX[thr_name], part)
        os.makedirs(d, exist_ok=True)
        # 正样本 bed（断点区间，供 build_union_fa 测距）
        bed = "%s/%s_union_%d_%s_%s.bed" % (OUT_BASE, v, L, SUFFIX[thr_name], part)
        with open(bed, "w") as f:
            for c, s, e, r, rep in ploci:
                f.write("%s\t%d\t%d\n" % (c, s, e))
        pos_fa = "%s/positive.fa" % d
        neg_fa = "%s/negative.fa" % d
        pos_bed = "%s/pos.bed" % d
        subprocess.run([sys.executable, HERE + "/build_union_fa.py", bed, cfg["ref"],
                        "--seq-len", str(L), "--out", pos_fa], check=True)
        # 由 FA header 生成 pos.bed（仿 rice）/ 供负样本 GC 匹配与距离
        with open(pos_bed, "w") as pbi, open(pos_fa) as fi:
            for line in fi:
                if line.startswith(">"):
                    h = line[1:].rstrip()
                    parts = h.split(":")
                    if len(parts) >= 3 and "-" in parts[2]:
                        pbi.write("%s\t%s\n" % (parts[1], parts[2].replace("-", "\t")))
        # 严格负样本：无 --te（棉花同物种 0% TE），高搜索容量
        subprocess.run([sys.executable, NEG[L], "--name", "%s-union-%s-%s" % (v, thr_name, part),
                        "--ref", cfg["ref"], "--bed", pos_bed, "--pos-fa", pos_fa, "--out", neg_fa,
                        "--seq-len", str(L)],
                       env={**dict(os.environ), "NEG_ROUNDS": "32", "NEG_MULT": "32"}, check=True)
        np_ = count_fa(pos_fa); nn_ = count_fa(neg_fa)
        print("  [%s %s] 正 %d / 负 %d %s" % (v, part, np_, nn_, "OK" if abs(np_ - nn_) <= 1 else "FAIL"))
        if abs(np_ - nn_) > 1:
            print("!! %s %s %s 正负不一致" % (v, SUFFIX[thr_name], part))
    print("[%s %s %s] 完成" % (v, SUFFIX[thr_name], L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variety", choices=["Ga", "Gr", "F1"])
    ap.add_argument("--thr", nargs="+", default=["all", "ge1", "ge5"])
    ap.add_argument("--len", nargs="+", type=int, default=LENS)
    args = ap.parse_args()
    v = args.variety
    cfg = VAR[v]

    all_rows = []
    for s in cfg["samples"]:
        p = "%s/%s.union.all_loci.tsv" % (BUILD_BASE, s)
        if not os.path.exists(p):
            print("!! 缺失 %s" % p, file=sys.stderr); sys.exit(1)
        all_rows += read_all_loci(p)
    all_rows.sort(key=lambda r: (r[0], r[1]))
    merged = []
    for r in all_rows:
        c, s, e, rd, rep = r
        if not merged:
            merged.append([c, s, e, rd, rep]); continue
        last = merged[-1]
        if same_locus((c, s, e), (last[0], last[1], last[2])):
            last[1] = min(last[1], s); last[2] = max(last[2], e)
            last[3] = max(last[3], rd); last[4] = last[4] or rep
        else:
            merged.append([c, s, e, rd, rep])
    main_loci = [m for m in merged if cfg["MAIN_RE"].match(m[0])]
    print("[%s] 合并后主染色体位点: %d" % (v, len(main_loci)))
    chrom_counts = {}
    for m in main_loci:
        chrom_counts[m[0]] = chrom_counts.get(m[0], 0) + 1
    method = cfg["method"]
    test_set, tr, te = (pick_test_ad(chrom_counts, len(main_loci)) if method == "kakd"
                        else pick_test_simple(chrom_counts, len(main_loci)))
    print("[%s] 切分方法=%s  test染色体=%s  train %d / test %d" % (v, method, sorted(test_set), tr, te))
    os.makedirs(OUT_BASE, exist_ok=True)
    for thr_name in args.thr:
        for L in args.len:
            build_one(v, cfg, L, thr_name, thr_map[thr_name], main_loci, test_set)


if __name__ == "__main__":
    main()
