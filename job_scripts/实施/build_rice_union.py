#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""水稻 Rice 并集版数据集构建（仿 build_arab_union.py）：27 样本三工具并集（含单工具 n_support=1）
→ 三档过滤 无门槛(all)/剔0(ge1)/剔5(ge5) × 512/600 → 染色体分区(train=1-8 / test=9-12)
→ build_union_fa 提取正样本 → extract_negative 负样本(含 30% TE 诱饵) → 组装 train/test。

命名（数据集命名规则）：Rice_union_<L>_<N|0|5>_S/ 下 {train,test}/positive.fa+negative.fa。
依赖：p27_rice_union_all.sh 已生成 {sample}.union.all_loci.tsv（04_datasets/_union_build/rice/）。
用法: python build_rice_union.py [--thr all ge1 ge5] [--len 512 600]
"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))               # 实施/
SCR = os.path.dirname(HERE)                                      # 仓库根
_WORK = os.path.join(os.environ.get("ECCDNA_ROOT", "."))
GENOME = os.path.join(_WORK, "00_genome")
BUILD = os.path.join(_WORK, "04_datasets", "_union_build", "rice")
DS = os.path.join(_WORK, "04_datasets")
REF = os.path.join(GENOME, "rice", "rice_IRGSP1.0.fa")
TEBED = os.path.join(GENOME, "rice", "rice_IRGSP_TE_norm.bed")  # NCBI RepeatMasker → 主染色体 1-12
SAMPLES = (
    "ERR10889836 ERR10889837 ERR10889838 ERR10889839 ERR10889840 ERR10889841 ERR10889842 "
    "ERR10889843 ERR10889846 ERR10889847 ERR10889848 ERR10889849 ERR10889850 ERR10889851 "
    "ERR10889852 ERR10889853 ERR10889854 ERR10889855 ERR12389800 ERR12389801 ERR12389802 "
    "ERR12389803 ERR12389804 ERR12389805 ERR12389806 ERR12389807 ERR12389808"
).split()
MAIN_RE = re.compile(r"^([1-9]|1[0-2])$")  # 水稻主染色体 1-12（RAP 命名）
TOL = 250
TEST_CHROMS = {"9", "10", "11", "12"}  # 4/12 条染色体为测试（~33% 位点），train=1-8
# [2026-09-21] 600 档已弃用（其负样本脚本 extract_negative_600.py 已归档）
NEG = {512: SCR + "/06_负样本_严格.py"}          # 发布版：参数化严格负样本（调用时传 --seq-len）
SUFFIX = {"all": "N", "ge1": "0", "ge5": "5"}


def read_all_loci(path):
    rows = []
    for line in open(path):
        p = line.rstrip("\n").split("\t")
        if len(p) < 4:
            continue
        try:
            rows.append((p[0], int(p[1]), int(p[2]), int(p[3])))
        except ValueError:
            continue
    return rows


def same_locus(a, b, tol=TOL):
    if a[0] != b[0]:
        return False
    s1, e1 = a[1], a[2]
    s2, e2 = b[1], b[2]
    if e1 < s2 - tol or e2 < s1 - tol:
        return False
    if abs(s1 - s2) > tol or abs(e1 - e2) > tol:
        return False
    return True


def merge_all():
    rows = []
    for s in SAMPLES:
        p = "%s/%s.union.all_loci.tsv" % (BUILD, s)
        if os.path.isfile(p):
            rows += read_all_loci(p)
    rows.sort(key=lambda r: (r[0], r[1]))
    merged = []
    for c, s, e, rd in rows:
        if not MAIN_RE.match(c):
            continue
        if not merged:
            merged.append([c, s, e, rd])
            continue
        last = merged[-1]
        if same_locus((c, s, e), (last[0], last[1], last[2])):
            last[1] = min(last[1], s)
            last[2] = max(last[2], e)
            last[3] = max(last[3], rd)
        else:
            merged.append([c, s, e, rd])
    return merged


def count_fa(path):
    return sum(1 for _ in open(path) if _.startswith(">"))


def build_one(thr_name, thr, L, loci_all):
    loci = [m for m in loci_all if m[3] >= thr]
    train = [m for m in loci if m[0] not in TEST_CHROMS]
    test = [m for m in loci if m[0] in TEST_CHROMS]
    print("[%s %d] 位点 %d → train %d / test %d" % (thr_name, L, len(loci), len(train), len(test)))
    for part, ploci in (("train", train), ("test", test)):
        bed = "%s/rice_union_%s_%s_%d.bed" % (BUILD, thr_name, part, L)
        pos_fa = "%s/rice_union_%s_%s_%d.fa" % (BUILD, thr_name, part, L)
        pos_bed = "%s/rice_union_%s_%s_%d.pos.bed" % (BUILD, thr_name, part, L)
        neg_fa = "%s/rice_union_%s_%s_%d.neg.fa" % (BUILD, thr_name, part, L)
        with open(bed, "w") as f:
            for c, s, e, r in ploci:
                f.write("%s\t%d\t%d\n" % (c, s, e))
        subprocess.run(["python3", HERE + "/build_union_fa.py", bed, REF,
                        "--seq-len", str(L), "--out", pos_fa], check=True)
        np_ = count_fa(pos_fa)
        # 由 FA header 生成 pos.bed（供负样本 GC 匹配）
        with open(pos_bed, "w") as f, open(pos_fa) as fi:
            for line in fi:
                if line.startswith(">"):
                    h = line[1:].rstrip()
                    parts = h.split(":")
                    if len(parts) >= 3 and "-" in parts[2]:
                        f.write("%s\t%s\n" % (parts[1], parts[2].replace("-", "\t")))
        subprocess.run(["python3", NEG[L], "--name", "rice-union-%s-%s" % (thr_name, part),
                        "--ref", REF, "--bed", pos_bed, "--pos-fa", pos_fa, "--out", neg_fa,
                        "--seq-len", str(L),
                        "--te", "0.3", "--te-bed", TEBED],
                       env={**dict(os.environ), "NEG_ROUNDS": "32", "NEG_MULT": "32"}, check=True)
        nn_ = count_fa(neg_fa)
        print("  [%s] 正 %d / 负 %d %s" % (part, np_, nn_, "OK" if np_ == nn_ else "FAIL"))
        if abs(np_ - nn_) > 1:
            print("!! %s %s 正负不一致，跳过该版本" % (thr_name, part))
            return
        suffix = SUFFIX[thr_name]
        d = "%s/Rice_union_%d_%s_S/%s" % (DS, L, suffix, part)
        os.makedirs(d, exist_ok=True)
        os.system("cp %s %s/positive.fa" % (pos_fa, d))
        os.system("cp %s %s/negative.fa" % (neg_fa, d))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", nargs="+", choices=["all", "ge1", "ge5"], default=["all", "ge1", "ge5"])
    ap.add_argument("--len", nargs="+", type=int, choices=[512], default=[512])  # [2026-09-21] 600 档已弃用
    args = ap.parse_args()
    thr_map = {"all": 0, "ge1": 1, "ge5": 5}

    loci_all = merge_all()
    print("合并后主染色体位点: %d" % len(loci_all))
    for thr_name in args.thr:
        for L in args.len:
            build_one(thr_name, thr_map[thr_name], L, loci_all)
    print("=== RICE_UNION_BUILD_DONE ===")


if __name__ == "__main__":
    main()
