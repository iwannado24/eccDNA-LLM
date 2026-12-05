#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""【金标准·参考】正样本_序列提取.py —— 按位点从参考基因组提取正样本序列（侧翼法）。

来源：/data3/zyd/scripts/build_union_fa.py。
用途：给定并集/3中2 合并后的位点 BED（chrom start end），按"侧翼法"从参考基因组切出每条正样本
序列。**只做"序列提取"这一件事**，位点来源（并集 or 3中2、N/0/5 门槛）由上游决定，不在此混入。

侧翼法（与 gh_single 100+100 / 400 200+200 同构）：
  对圆形连接断点 (start=左断点, end=右断点)，取 左断点上游 L//2 + 右断点下游 L//2 拼接为一条序列
  （即模拟"跨越环化连接点"的上下文窗口）。L=512 → 256+256；L=600 → 300+300。
header 保留完整断点区间坐标 `>cotton:chrom:start-end`（0-based，与 BED 一致）。

参数（常被误解为"窗口"，实为"序列长度"）：
  --seq-len : 输出正样本序列长度（用 200/400/512/600 等。非"窗口"，即每条正样本的总长度）。

用法:
  python 正样本_序列提取.py <位点.bed> <参考.fa> --seq-len 512 --out positive.fa
运行环境: samtools（PATH 查找，或用环境变量 SAMTOOLS=/path/to/samtools 指定；
          参考基因组需已建 .fai）。
"""
import argparse
import os
import re
import shutil
import subprocess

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
BATCH = 400
# 主染色体：四倍体 Gh/F1 用 A2_Chr/D5_Chr（或 A/D），二倍体 Ga/Gr 用 Chr；剔除未定位 contig
MAIN_RE = re.compile(r"^(?:A2_Chr\d+|D5_Chr\d+|A\d+|D\d+|Chr\d+|\d+)$")


def get_chr_len(fa):
    """从 .fai 读 {chrom: length}。"""
    d = {}
    with open(fa + ".fai") as f:
        for line in f:
            p = line.split("\t")
            if len(p) >= 2:
                d[p[0]] = int(p[1])
    return d


def faidx(fa, regions):
    """samtools faidx 批量提取，返回 {region: seq}。"""
    out = {}
    for i in range(0, len(regions), BATCH):
        batch = regions[i:i + BATCH]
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
    """读 BED3：chrom start end → [(chrom, start, end)]。"""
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
                loci.append((p[0], int(p[1]), int(p[2])))
            except ValueError:
                continue
    return loci


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bed", help="并集/3中2 合并后位点 BED（chrom start end）")
    ap.add_argument("ref", help="参考基因组 fasta（需 .fai）")
    ap.add_argument("--seq-len", type=int, required=True, help="正样本序列长度（如 512/600）")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    flank = args.seq_len // 2           # 每条序列 = 左断点上游 flank + 右断点下游 flank
    cl = get_chr_len(args.ref)
    loci = read_bed(args.bed)
    print("读取位点: %d" % len(loci))

    regions, ok = [], []
    for chrom, s, e in loci:
        if not MAIN_RE.match(chrom):
            continue
        L = cl.get(chrom, 0)
        if L == 0 or s < flank or e + flank > L:
            continue  # 边界不足
        regions.append("%s:%d-%d" % (chrom, s - flank + 1, s))   # 左断点上游 flank
        regions.append("%s:%d-%d" % (chrom, e + 1, e + flank))   # 右断点下游 flank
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
            fo.write(">cotton:%s:%d-%d\n%s\n" % (chrom, s, e, seq))   # header=断点区间坐标
            n += 1
    print("位点 %d -> 边界OK %d -> 写FA %d -> %s" % (len(loci), len(ok), n, args.out))


if __name__ == "__main__":
    main()
