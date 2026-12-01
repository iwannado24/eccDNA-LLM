#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gh_single_all 数据集：三工具并集全部位点（取消读段要求），仅 N 剔除（all_loci 已含），
无重复区/读段过滤。按 kA+kD（kA=kD 保持长短比 1:1）搜索 7:3，输出 train/test BED。
用法: python build_gh_single_all.py --out-prefix $ECCDNA_ROOT/04_datasets/_union_build/gh_single_all
"""
import argparse
import itertools
import os
import sys

BUILD = os.path.join(os.environ.get("ECCDNA_ROOT", "."), "04_datasets", "_union_build")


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
    c1, s1, e1 = a[0], a[1], a[2]
    c2, s2, e2 = b[0], b[1], b[2]
    if e1 < s2 - tol or e2 < s1 - tol:
        return False
    if abs(s1 - s2) > tol or abs(e1 - e2) > tol:
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--kA", type=int, default=4)
    ap.add_argument("--kD", type=int, default=4)
    args = ap.parse_args()

    all_rows = []
    for s in ("Gh-1", "Gh-2"):
        p = "%s/%s/combined_asym.all_loci.tsv" % (BUILD, s)
        try:
            all_rows += read_all_loci(p)
        except FileNotFoundError:
            print("!! 缺失 %s" % p, file=sys.stderr)
            sys.exit(1)
    all_rows.sort(key=lambda r: (r[0], r[1]))
    merged = []
    for r in all_rows:
        c, s, e, rd, rep = r
        if not merged:
            merged.append([c, s, e, rd, rep])
            continue
        last = merged[-1]
        if same_locus((c, s, e), (last[0], last[1], last[2])):
            last[1] = min(last[1], s); last[2] = max(last[2], e)
            last[3] = max(last[3], rd); last[4] = last[4] or rep
        else:
            merged.append([c, s, e, rd, rep])
    ad = [m for m in merged if m[0].startswith(("A", "D"))]
    print("合并 A/D 位点: %d" % len(ad))

    n_chrom = {}
    for m in ad:
        n_chrom[m[0]] = n_chrom.get(m[0], 0) + 1
    A_chroms = sorted([c for c in n_chrom if c.startswith("A")], key=lambda x: (x[0], int(x[1:])))
    D_chroms = sorted([c for c in n_chrom if c.startswith("D")], key=lambda x: (x[0], int(x[1:])))

    # 搜索 kA+kD
    best = None
    for testA in itertools.combinations(A_chroms, args.kA):
        for testD in itertools.combinations(D_chroms, args.kD):
            test_set = set(testA) | set(testD)
            te = sum(n_chrom[c] for c in test_set)
            tr = len(ad) - te
            ratio = tr / len(ad)
            err = abs(ratio - 0.70)
            if best is None or err < best[0]:
                best = (err, ratio, tr, te, sorted(test_set))
    err, ratio, tr, te, test_set = best
    print("最优 kA=%d kD=%d: train %.1f%% (%d) / test %.1f%% (%d)" % (args.kA, args.kD, ratio * 100, tr, (1 - ratio) * 100, te))
    print("test 染色体: %s" % ",".join(test_set))
    a_test = sum(1 for m in ad if m[0] in test_set and m[0].startswith("A"))
    d_test = sum(1 for m in ad if m[0] in test_set and m[0].startswith("D"))
    print("test 断点 A:%d D:%d" % (a_test, d_test))

    train_loci = [m for m in ad if m[0] not in set(test_set)]
    test_loci = [m for m in ad if m[0] in set(test_set)]
    with open(args.out_prefix + ".train_pos.bed", "w") as f:
        for m in train_loci:
            f.write("%s\t%d\t%d\n" % (m[0], m[1], m[2]))
    with open(args.out_prefix + ".test_pos.bed", "w") as f:
        for m in test_loci:
            f.write("%s\t%d\t%d\n" % (m[0], m[1], m[2]))
    print("已写 %s.{train,test}_pos.bed" % args.out_prefix)


if __name__ == "__main__":
    main()
