#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""【金标准·参考】切分_单物种_染色体隔离.py —— 染色体级 train/test 严格分离 + 1:1 严格负样本。

来源：/data3/zyd/scripts/split_variety.py（服务器，与归档
      脚本/本地/图3/模型评测脚本/主动触发脚本/split_variety.py md5 一致）。
用途：给定正样本 FA（header 格式 >物种:染色体:start-end），按**整条染色体**切分：
  test 断点 ~30%（TARGET=0.30），train 断点 ~70%；同一染色体所有断点只进一边，
  train/test 染色体零交叉（2026-08-18 用户拍板：绝对不能出现同一条染色体的任何断点交叉）。
切分策略（三选一）：
  1. --test-chroms 显式指定 test 染色体集（最常用：保证不同长度版本分区一致，
     如 gh_single 固定 A01,A02,A03,A04,D03,D04,D05,D07 = 4长+4短）
  2. A/D 双系基因组（Gh A01..D13、F1 A2_Chr/D5_Chr）：贪心从 A、D 两组各取染色体到
     test≈30% 且 A:D 数目平衡（防模型学到"长短染色体"虚假特征）
  3. 单基因组（Ga/Gr 的 Chr01..）：贪心按断点数从多到少取到 ~30%
同时为 train/test 各调同目录【06_负样本_严格.py --seq-len <len>】（1:1 严格负样本）。

变体口径（本脚本只做通用版，差异点写在此处，勿混用）：
  - split_gh_single_chrom.py（Gh 专属，2026-08-18 修正口径）：在断点占比 err≤15 容差内
    优先优化"长:短染色体数目比"（长=A01-13 / 短=D01-13，test 尽量 A:D≈1:1 如 4A+4D）
  - build_union_asym.py 内嵌切分：test 染色体 = 5A+5D（非 4A+4D）

用法:
  python 切分_单物种_染色体隔离.py --pos-files $ECCDNA_ROOT/02_positive_fa/cotton/Gh_rep1.fa \
      $ECCDNA_ROOT/02_positive_fa/cotton/Gh_rep2.fa \
      --ref $ECCDNA_ROOT/00_genome/cotton/cotton_Gh.fa --name Gh \
      --out $ECCDNA_ROOT/04_datasets/gh_single_512 --len 512 \
      --test-chroms A01,A02,A03,A04,D03,D04,D05,D07
输出: {out}/train/{positive.fa, train_pos.bed, negative.fa} 与 test/ 同构（1:1 校验）。
运行环境: 任意 python3（内部调同目录 06_负样本_严格.py，需 PATH 上有 eccdna_shortread env 的
          bwa/samtools 与 bedtools）。

关键坑：
  - header 正则 ^>([^:]+):([^:]+):(\\d+)-(\\d+)$；主染色体过滤 A2_Chr/D5_Chr/A/D/Chr（剔 contig）
  - 负样本统一走参数化的 06_负样本_严格.py，窗口长度经 --seq-len 显式传入
    （服务器实跑时按长度分文件 extract_negative_{200,400,512,600}.py，逻辑同构）
  - 正负数量不一致会打印 ✗（负样本生成失败时 raise）
"""
import argparse
import os
import re
import subprocess
import sys
from collections import OrderedDict

# 发布版：统一调用同目录参数化的【06_负样本_严格.py】，窗口长度由 --seq-len 显式传入
# （服务器实跑时按长度分文件 extract_negative_{200,400,512,600}.py，逻辑同构，见发布说明）
NEG_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "06_负样本_严格.py")
TARGET = 0.30

HDR_RE = re.compile(r"^>([^:]+):([^:]+):(\d+)-(\d+)$")
MAIN_RE = re.compile(r"^(?:A2_Chr|D5_Chr|A\d+|D\d+|Chr)\d+$")


def parse_rec(h, seq):
    m = HDR_RE.match(h)
    if not m:
        return None
    chrom = m.group(2)
    if not MAIN_RE.match(chrom):
        return None
    return (h, chrom, int(m.group(3)), int(m.group(4)), seq)


def read_pos(fa_files):
    recs = []
    for fa in fa_files:
        h = None
        seq = []
        for line in open(fa):
            line = line.rstrip("\n")
            if line.startswith(">"):
                if h:
                    r = parse_rec(h, "".join(seq))
                    if r:
                        recs.append(r)
                h = line
                seq = []
            else:
                seq.append(line.strip())
        if h:
            r = parse_rec(h, "".join(seq))
            if r:
                recs.append(r)
    return recs


def chrom_class(chrom):
    """返回 (kind, num)。kind: 'A' 或 'D' 或 'N'（未知，单基因组）。"""
    if re.match(r"^A2_Chr\d+$", chrom) or re.match(r"^A\d+$", chrom):
        return ("A", int(re.search(r"\d+$", chrom).group()))
    if re.match(r"^D5_Chr\d+$", chrom) or re.match(r"^D\d+$", chrom):
        return ("D", int(re.search(r"\d+$", chrom).group()))
    m = re.match(r"^Chr(\d+)$", chrom)
    if m:
        return ("N", int(m.group(1)))
    return ("N", 0)


def write_fa(recs, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for h, c, s, e, seq in recs:
            f.write(h + "\n" + seq + "\n")


def write_bed(recs, path):
    with open(path, "w") as f:
        for h, c, s, e, seq in recs:
            f.write("%s\t%d\t%d\n" % (c, s, e))


def make_negative(bed, pos_fa, out, name, ref, seq_len, negative_script=NEG_SCRIPT):
    ex = negative_script
    cmd = ["python3", ex, "--name", name, "--ref", ref, "--bed", bed, "--pos-fa", pos_fa, "--out", out,
           "--seq-len", str(seq_len)]
    print(">>> " + " ".join(cmd))
    sys.stdout.flush()
    rc = subprocess.call(cmd)
    if rc != 0:
        raise RuntimeError("extract_negative 失败 rc=%d" % rc)
    n = sum(1 for line in open(out) if line.startswith(">"))
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos-files", nargs="+", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--len", type=int, default=200, choices=[200, 400, 512, 600])
    ap.add_argument("--test-chroms", default=None)
    ap.add_argument("--negative-script", default=NEG_SCRIPT)
    args = ap.parse_args()

    recs = read_pos(args.pos_files)
    total = len(recs)
    print("正样本记录总数: %d" % total)
    if total < 50:
        print("!! 样本过少（%d），分区可能不稳定" % total)

    n_chrom = OrderedDict()
    for h, c, s, e, seq in recs:
        n_chrom[c] = n_chrom.get(c, 0) + 1
    chroms = sorted(n_chrom.keys(), key=lambda c: (chrom_class(c)[0] != "A", chrom_class(c)[1]))
    target = round(total * TARGET)

    has_ab = any(chrom_class(c)[0] == "A" for c in chroms) and any(chrom_class(c)[0] == "D" for c in chroms)

    if args.test_chroms:
        test_cset = sorted(args.test_chroms.split(","))
    elif has_ab:
        # 二分搜索两组的染色体组合，test 断点 ~30% 且 A:D 平衡
        a_chroms = [c for c in chroms if chrom_class(c)[0] == "A"]
        d_chroms = [c for c in chroms if chrom_class(c)[0] == "D"]
        best = None
        # 简化：贪心从两组各取染色体直到 ~30%
        def pick(grp, grp_target):
            chosen = []
            s = 0
            for c in sorted(grp, key=lambda x: -n_chrom[x]):
                if s >= grp_target:
                    break
                chosen.append(c)
                s += n_chrom[c]
            return chosen, s
        a_need = target // 2
        d_need = target - a_need
        test_cset = sorted(pick(a_chroms, a_need)[0] + pick(d_chroms, d_need)[0])
        print("[平衡模式] A组%d条染色体 + D组%d条" % (
            len([c for c in test_cset if chrom_class(c)[0] == "A"]),
            len([c for c in test_cset if chrom_class(c)[0] == "D"])))
    else:
        # 单基因组：贪心取染色体到 ~30%
        test_cset, s = [], 0
        for c in sorted(chroms, key=lambda x: -n_chrom[x]):
            if s >= target:
                break
            test_cset.append(c)
            s += n_chrom[c]
        test_cset.sort(key=lambda c: chrom_class(c)[1])

    test_cset = sorted(test_cset, key=lambda c: (chrom_class(c)[0], chrom_class(c)[1]))
    train_cset = sorted([c for c in chroms if c not in test_cset],
                        key=lambda c: (chrom_class(c)[0], chrom_class(c)[1]))
    s_test = sum(n_chrom[c] for c in test_cset)
    s_train = total - s_test
    print("== 分区 == test: %d 断点(%.1f%%) 染色体 %d 条: %s" % (s_test, s_test / total * 100, len(test_cset), ",".join(test_cset)))
    print("   train: %d 断点(%.1f%%) 染色体 %d 条" % (s_train, s_train / total * 100, len(train_cset)))

    test_recs = [r for r in recs if r[1] in test_cset]
    train_recs = [r for r in recs if r[1] not in test_cset]
    for name2, rs in (("train", train_recs), ("test", test_recs)):
        write_fa(rs, "%s/%s/positive.fa" % (args.out, name2))
        write_bed(rs, "%s/%s/%s_pos.bed" % (args.out, name2, name2))
        n_neg = make_negative("%s/%s/%s_pos.bed" % (args.out, name2, name2),
                              "%s/%s/positive.fa" % (args.out, name2),
                              "%s/%s/negative.fa" % (args.out, name2),
                              args.name, args.ref, args.len, args.negative_script)
        print("  %s: 正 %d = 负 %d %s" % (name2, len(rs), n_neg, "✓" if n_neg == len(rs) else "✗"))
    print("=== 完成 ===")


if __name__ == "__main__":
    main()
