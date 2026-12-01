#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""并集正样本 FA 提取：读合并后的并集 BED（chrom,start,end,reads,n_support,tools），
按侧翼法提取 200/400/512bp 序列 = 左断点上游 flank + 右断点下游 flank（flank=seq_len//2），
与现有 gh_single(100+100)/gh_single_400(200+200) 同构 → 512 用 256+256。
header 保留完整区间坐标 `>cotton:chrom:start-end`（0-based，与 BED 一致）。
跳过：边界不足（s<flank 或 e+flank>chrlen）或提取序列含 N（现有正样本 FA 无 N）。
用法: python build_union_fa.py <merged.bed> <ref.fa> --seq-len 512 --out union_512.fa
"""
import argparse
import os
import re
import shutil
import subprocess
import sys

MAIN_RE = re.compile(r"^(?:A2_Chr\d+|D5_Chr\d+|A\d+|D\d+|Chr\d+|\d+)$")

def find_tool(name):
    """可执行文件查找（发布版：不写死服务器绝对路径）。
    ① 环境变量 <NAME 大写>（如 SAMTOOLS / BWA / BEDTOOLS）显式指定；② PATH（激活 eccdna_shortread 环境即可）。"""
    p = os.environ.get(name.upper())
    if p:
        return p
    w = shutil.which(name)
    if not w:
        raise RuntimeError("找不到可执行文件 %s：请激活 eccdna_shortread 环境，或设环境变量 %s=/path/to/%s"
                           % (name, name.upper(), name))
    return w


SAM = find_tool("samtools")


def get_chr_len(fa):
    d = {}
    with open(fa + ".fai") as f:
        for line in f:
            p = line.split("\t")
            d[p[0]] = int(p[1])
    return d


def faidx(fa, regions):
    out = {}
    for i in range(0, len(regions), 1500):
        batch = regions[i:i + 1500]
        proc = subprocess.run([SAM, "faidx", fa] + batch, capture_output=True, text=True)
        lines = proc.stdout.split("\n")
        j = 0
        while j < len(lines):
            if lines[j].startswith(">"):
                hdr = lines[j][1:]
                buf = []
                k = j + 1
                while k < len(lines) and not lines[k].startswith(">"):
                    buf.append(lines[k].strip())
                    k += 1
                out[hdr] = "".join(buf)
                j = k
            else:
                j += 1
    return out


def read_bed(path):
    loci = []
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            p = line.split("\t")
            if len(p) < 3:
                continue
            try:
                chrom, s, e = p[0], int(p[1]), int(p[2])
            except ValueError:
                continue
            loci.append((chrom, s, e))
    return loci


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bed", help="并集合并 BED（chrom start end ...）")
    ap.add_argument("ref", help="参考基因组 fasta（需 .fai）")
    ap.add_argument("--seq-len", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    flank = args.seq_len // 2
    cl = get_chr_len(args.ref)
    loci = read_bed(args.bed)
    print("读取位点: %d" % len(loci))

    regions, ok = [], []
    for chrom, s, e in loci:
        if not MAIN_RE.match(chrom):
            continue  # 仅保留主染色体（A2_Chr/D5_Chr/A/D/Chr，剔除 CTG_* 未定位contig）
        L = cl.get(chrom, 0)
        if L == 0 or s < flank or e + flank > L:
            continue  # 边界不足
        regions.append("%s:%d-%d" % (chrom, s - flank + 1, s))
        regions.append("%s:%d-%d" % (chrom, e + 1, e + flank))
        ok.append((chrom, s, e))

    seqs = faidx(args.ref, regions)
    n = 0
    with open(args.out, "w") as fo:
        for chrom, s, e in ok:
            left = seqs.get("%s:%d-%d" % (chrom, s - flank + 1, s), "")
            right = seqs.get("%s:%d-%d" % (chrom, e + 1, e + flank), "")
            if not left or not right or len(left) != flank or len(right) != flank:
                continue
            seq = left + right
            if "N" in seq or "n" in seq:
                continue
            fo.write(">cotton:%s:%d-%d\n%s\n" % (chrom, s, e, seq))
            n += 1
    print("位点 %d -> 边界OK %d -> 写FA %d -> %s" % (len(loci), len(ok), n, args.out))


if __name__ == "__main__":
    main()
