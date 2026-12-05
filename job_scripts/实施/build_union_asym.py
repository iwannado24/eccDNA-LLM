#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""并集数据集不对称构建：读 build_union_asym_dump.sh 产出的 Gh-{1,2}/combined_asym.all_loci.tsv
（chrom,start,end,reads,is_repeat），合并 Gh-1/Gh-2 → 按固定 test 染色体切分 → 应用训练/测试不对称读段门槛 → 输出 train/test 正样本 BED。

规则（用户 2026-08-19 拍板）：
  训练集: 非重复区读段>=3，重复区读段>=5
  测试集: 非重复区读段>=5，重复区读段>=10
  + 含N剔除（all_loci 已含）、仅 A/D 主染色体、染色体严格分离、test 染色体 = 固定 TEST_CHROMS 5A+5D
    （A01,A02,A08,A10,A11 / D01,D02,D07,D08,D11；注意并非 build_gh_single_512_600.sh 的 4A+4D）。
用法: python build_union_asym.py --out-prefix $ECCDNA_ROOT/04_datasets/_union_build/gh_union_asym
输出: <prefix>.train_pos.bed / <prefix>.test_pos.bed（chrom,start,end,reads,is_repeat）
"""
import argparse
import os
import sys

BUILD = os.path.join(os.environ.get("ECCDNA_ROOT", "."), "04_datasets", "_union_build")
# 5A+5D（用户 2026-08-19 拍板）：精确 7:3 + 长短比例 1:1
TEST_CHROMS = ["A01", "A02", "A08", "A10", "A11", "D01", "D02", "D07", "D08", "D11"]

# 不对称门槛: (非重复区, 重复区)
TRAIN_TH = (3, 5)
TEST_TH = (5, 10)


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
    c1, s1, e1 = a[0], a[1], a[2]
    c2, s2, e2 = b[0], b[1], b[2]
    if c1 != c2:
        return False
    if e1 < s2 - tol or e2 < s1 - tol:
        return False
    if abs(s1 - s2) > tol or abs(e1 - e2) > tol:
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-prefix", required=True)
    args = ap.parse_args()

    all_rows = []
    for s in ("Gh-1", "Gh-2"):
        p = "%s/%s/combined_asym.all_loci.tsv" % (BUILD, s)
        try:
            rows = read_all_loci(p)
            all_rows += rows
            print("读取 %s: %d 位点" % (p, len(rows)))
        except FileNotFoundError:
            print("!! 缺失 %s" % p, file=sys.stderr)
            sys.exit(1)

    # 合并去重（同一位点 tolerance 250，reads 取 max，repeat 取或）
    all_rows.sort(key=lambda r: (r[0], r[1]))
    merged = []  # [chrom, s, e, reads, is_repeat]
    for r in all_rows:
        c, s, e, rd, rep = r
        if not merged:
            merged.append([c, s, e, rd, rep])
            continue
        last = merged[-1]
        if same_locus((c, s, e), (last[0], last[1], last[2])):
            last[1] = min(last[1], s)
            last[2] = max(last[2], e)
            last[3] = max(last[3], rd)
            last[4] = last[4] or rep
        else:
            merged.append([c, s, e, rd, rep])
    print("合并后唯一位点: %d" % len(merged))

    # 仅 A/D 主染色体
    ad = [m for m in merged if m[0].startswith(("A", "D"))]
    print("A/D 位点: %d（剔除 CTG 等 %d）" % (len(ad), len(merged) - len(ad)))

    # 按染色体切分 + 不对称阈值
    test_set = set(TEST_CHROMS)
    train_loci, test_loci = [], []
    n_stats = {"train": {"rep": 0, "nonrep": 0, "drop_rep": 0, "drop_nonrep": 0},
               "test": {"rep": 0, "nonrep": 0, "drop_rep": 0, "drop_nonrep": 0}}
    for m in ad:
        c, s, e, rd, rep = m
        if c in test_set:
            th_non, th_rep = TEST_TH   # (非重复, 重复)
            which = "test"
        else:
            th_non, th_rep = TRAIN_TH
            which = "train"
        if rep:
            n_stats[which]["rep"] += 1
            if rd < th_rep:
                n_stats[which]["drop_rep"] += 1
                continue
        else:
            n_stats[which]["nonrep"] += 1
            if rd < th_non:
                n_stats[which]["drop_nonrep"] += 1
                continue
        (test_loci if which == "test" else train_loci).append(m)

    print("\n=== 阈值统计 ===")
    for w in ("train", "test"):
        st = n_stats[w]
        print("  %s: 重复区 %d (剔%d) / 非重复区 %d (剔%d)" % (
            w, st["rep"], st["drop_rep"], st["nonrep"], st["drop_nonrep"]))

    total = len(train_loci) + len(test_loci)
    print("\ntrain %d (%.1f%%) / test %d (%.1f%%)" % (
        len(train_loci), len(train_loci) / total * 100,
        len(test_loci), len(test_loci) / total * 100))

    # 长短染色体统计
    a_test = sum(1 for m in test_loci if m[0].startswith("A"))
    d_test = len(test_loci) - a_test
    a_train = sum(1 for m in train_loci if m[0].startswith("A"))
    d_train = len(train_loci) - a_train
    print("train A:%d D:%d (%.2f:1) | test A:%d D:%d (%.2f:1)" % (
        a_train, d_train, a_train / d_train if d_train else 0,
        a_test, d_test, a_test / d_test if d_test else 0))

    # 输出 BED（chrom,start,end,reads,is_repeat）
    with open(args.out_prefix + ".train_pos.bed", "w") as f:
        for m in train_loci:
            f.write("%s\t%d\t%d\t%d\t%d\n" % (m[0], m[1], m[2], m[3], m[4]))
    with open(args.out_prefix + ".test_pos.bed", "w") as f:
        for m in test_loci:
            f.write("%s\t%d\t%d\t%d\t%d\n" % (m[0], m[1], m[2], m[3], m[4]))
    print("已写 %s.{train,test}_pos.bed" % args.out_prefix)


if __name__ == "__main__":
    main()
