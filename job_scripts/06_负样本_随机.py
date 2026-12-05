#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""【金标准·参考】负样本_随机.py —— 纯随机负样本构建（宽松口径，AUC 易虚高）。

来源：/data3/zyd/scripts/make_random_negatives.py（Gh 参考基因组随机负样本）。
算法：按参考基因组染色体长度加权随机选 (chrom, start) → samtools faidx 批量提取
      → 过滤含 N 区间 → 截足 n 条。**无 GC 匹配、无非重复区过滤、无距正样本约束、无染色体分层。**

⚠️ 用途警示（2026-09-02 实锤）：
  - 本随机负样本是"宽松"口径，负样本来自全基因组均匀随机，与真实 eccDNA 断点特征差异大，
    → 模型极易分开 → AUC 系统性虚高（纯随机并集 0.99+、负样本零假阳性）。
  - 它不等于"严格负样本"（见 负样本_严格.py）。18 个 Ga/Gr/F1 纯随机并集即用此口径 → 0.99+ 虚高。
  - 若要跨方法可比 / 与 Gh、At 严格口径可比，必须用【负样本_严格.py】。
  - 纯随机结果仍是重要数据（保持一致性/稳健性佐证），但标注"非严格"，不做严格比较基准。

用法:
  python 负样本_随机.py --fai $ECCDNA_ROOT/00_genome/cotton/cotton_Gh.fa.fai \
      --fa $ECCDNA_ROOT/00_genome/cotton/cotton_Gh.fa --len 512 --n 89503 \
      --out $ECCDNA_ROOT/04_datasets/_strict_build/random_test/negative.fa [--seed 42]
运行环境: samtools 需在 PATH（可用 eccdna_shortread env）。
"""
import argparse
import bisect
import os
import random
import subprocess

BATCH = 400  # 每批 faidx 区间数，避免参数过长


def load_chroms(fai):
    """读取 .fai，返回主染色体 [(name, length)]（排除未定位 contig）。"""
    chroms = []
    for line in open(fai):
        p = line.split("\t")
        if len(p) < 2:
            continue
        name, length = p[0], int(p[1])
        # 仅保留形如 A01/D01、Chr01 等主染色体（可按物种改判）
        if name[0] in ("A", "D") and name[1:].isdigit():
            chroms.append((name, length))
    return chroms


def faidx_regions(fa, regions):
    """批量 samtools faidx 提取，返回 {region: seq}。"""
    out = {}
    for i in range(0, len(regions), BATCH):
        batch = regions[i:i + BATCH]
        proc = subprocess.run(["samtools", "faidx", fa] + batch, capture_output=True, text=True)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fai", required=True)
    ap.add_argument("--fa", required=True)
    ap.add_argument("--len", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    chroms = load_chroms(args.fai)
    if not chroms:
        chroms = [(p[0], int(p[1])) for p in (l.split("\t") for l in open(args.fai)) if len(p) >= 2]
    total = sum(l for _, l in chroms)
    cum, acc = [], 0
    for _, l in chroms:
        acc += l
        cum.append(acc)
    rng = random.Random(args.seed)

    def pick_chrom():
        return chroms[bisect.bisect_left(cum, rng.random() * total)]

    # 2 倍余量候选，过滤 N 后截足 n
    cand, n_cand = [], int(args.n * 2) + 50
    while len(cand) < n_cand:
        c, l = pick_chrom()
        if l <= args.len:
            continue
        s = rng.randrange(0, l - args.len + 1)
        cand.append((c, s, s + args.len))

    regions = ["%s:%d-%d" % (c, s + 1, e) for c, s, e in cand]
    seqmap = faidx_regions(args.fa, regions)
    print("候选 %d 区间" % len(cand))

    out_seqs = []
    for (c, s, e), region in zip(cand, regions):
        seq = seqmap.get(region, "")
        if len(seq) != args.len or "N" in seq.upper():
            continue
        out_seqs.append((c, s + 1, e, seq))
        if len(out_seqs) >= args.n:
            break

    if len(out_seqs) < args.n:
        print("[WARN] 过滤后仅 %d/%d，建议增大余量" % (len(out_seqs), args.n))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        for i, (c, s, e, seq) in enumerate(out_seqs):
            f.write(">random_neg%d_Gh:%s-%d-%d\n%s\n" % (i, c, s, e, seq))
    print("已写 %d 条（%dbp）-> %s" % (len(out_seqs), args.len, args.out))


if __name__ == "__main__":
    main()
