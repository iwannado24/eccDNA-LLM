#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""【金标准·参考】过滤_读段三口径.py —— 对并集位点按支持读段数做三口径过滤（N/0/5）。

来源：/data3/zyd/scripts/filter_gsa.py（服务器，与归档
      项目信息_弃用_20260901/服务器/指令/filter_gsa.py md5 一致）。
用途：Gh 单物种并集链的"读段门槛"环节（阶段2 过滤层）：
  先由【位点合并_并集判定.py】产出每样本 {样本}.all_loci.tsv（列=chrom start end reads is_rep），
  再经【正样本_并集.py】合并为位点 BED（含每条位点的 reads），本脚本把 train/test 位点
  按 reads>=MIN 过滤，输出 gsa_ge{MIN}.{train,test}_pos.bed。
口径对照（--min-reads）：
  N (无门槛) = 0   （reads>=0，仅 N 剔，全位点保留）
  0 (剔0)    = 1   （reads>=1，剔除 reads=0 弱检出层）
  5 (剔5)    = 5   （reads>=5）
注意：与【位点合并_并集判定.py --reads-min】的语义一致；本脚本是在**合并后的位点 BED**
层面做二次过滤（查找每个位点在 all_loci 中的最大 reads，TOL=250）。
文件布局与原始脚本一致：all_loci 在 {loci-dir}/{sample}/{loci-file}（如
_union_build/Gh-1/combined_asym.all_loci.tsv），位点 BED 在 {loci-dir} 根下。

用法:
  python 过滤_读段三口径.py --min-reads 5 \
      --loci-dir $ECCDNA_ROOT/04_datasets/_union_build --samples Gh-1 Gh-2 \
      --loci-file combined_asym.all_loci.tsv \
      --bed-prefix gsa4_4 --out-prefix gsa_ge5
（原始版本地硬编码 BUILD=$ECCDNA_ROOT/04_datasets/_union_build、样本 Gh-1/Gh-2、
  gsa4_4.{train,test}_pos.bed → gsa_ge{MIN}.{train,test}_pos.bed）
运行环境: 任意 python3（纯标准库）。
"""
import argparse
import os
import sys

DEFAULT_BUILD = os.path.join(os.environ.get("ECCDNA_ROOT", "."), "04_datasets", "_union_build")


def read_all_loci(path):
    """读 all_loci.tsv（chrom start end reads [is_rep]）→ [(chrom,start,end,reads)]。"""
    rows = []
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 4:
                continue
            try:
                rows.append((p[0], int(p[1]), int(p[2]), int(p[3])))
            except ValueError:
                continue
    return rows


def same_locus(a, b, tol=250):
    """两 locus 是否算同一并集位点：同染色体、两端点差均 <=tol 且区间相邻/重叠。"""
    if a[0] != b[0]:
        return False
    s1, e1 = a[1], a[2]
    s2, e2 = b[1], b[2]
    if e1 < s2 - tol or e2 < s1 - tol:
        return False
    if abs(s1 - s2) > tol or abs(e1 - e2) > tol:
        return False
    return True


def main():
    ap = argparse.ArgumentParser(description="并集位点读段三口径过滤（N/0/5）")
    ap.add_argument("--min-reads", type=int, default=5, help="读段门槛：N=0, 0=1, 5=5")
    ap.add_argument("--loci-dir", default=DEFAULT_BUILD, help="含 {sample}/{loci-file} 的目录")
    ap.add_argument("--samples", nargs="+", default=["Gh-1", "Gh-2"], help="合并用样本（如 Gh-1 Gh-2）")
    ap.add_argument("--loci-file", default="combined_asym.all_loci.tsv", help="每样本 all_loci 文件名")
    ap.add_argument("--bed-prefix", default="gsa4_4", help="输入 BED 前缀（含 {train,test}_pos.bed）")
    ap.add_argument("--out-prefix", default=None, help="输出前缀（默认 gsa_ge{MIN}）")
    args = ap.parse_args()
    MIN = args.min_reads
    outp = args.out_prefix or "gsa_ge%d" % MIN
    build = args.loci_dir

    # 读所有样本 all_loci → same_locus 合并（min/max 拓界，reads 取最大）
    all_rows = []
    for s in args.samples:
        p = os.path.join(build, s, args.loci_file)
        if not os.path.exists(p):
            print("!! 缺失 %s" % p)
            sys.exit(1)
        all_rows += read_all_loci(p)
    all_rows.sort(key=lambda r: (r[0], r[1]))
    merged = []
    for c, s, e, rd in all_rows:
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
    by_chrom = {}
    for c, s, e, rd in merged:
        by_chrom.setdefault(c, []).append((s, e, rd))
    for c in by_chrom:
        by_chrom[c].sort()

    def lookup(chrom, s, e, tol=250):
        best = 0
        for ps, pe, r in by_chrom.get(chrom, []):
            if pe < s - tol:
                continue
            if ps > e + tol:
                break
            if abs(ps - s) <= tol and abs(pe - e) <= tol:
                best = max(best, r)
        return best

    for part in ("train", "test"):
        inp = os.path.join(build, "%s.%s_pos.bed" % (args.bed_prefix, part))
        out = os.path.join(build, "%s.%s_pos.bed" % (outp, part))
        keep = drop = 0
        with open(inp) as fi, open(out, "w") as fo:
            for line in fi:
                p = line.rstrip("\n").split("\t")
                if len(p) < 3:
                    continue
                c, s, e = p[0], int(p[1]), int(p[2])
                if lookup(c, s, e) >= MIN:
                    fo.write("%s\t%d\t%d\n" % (c, s, e))
                    keep += 1
                else:
                    drop += 1
        print("%s: 保留 %d (reads>=%d)，剔除 %d" % (part, keep, MIN, drop))
        if keep == 0:
            print("!! 保留 0，中止")
            sys.exit(1)


if __name__ == "__main__":
    main()
