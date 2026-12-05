#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""通用染色体分层分区 + 严格负样本（任意棉花品种 F1/Ga/Gh/Gr）。
- 主染色体检测：仅保留 主要染色体（Chr\\d+ / A\\d+ / D\\d+ / A2_Chr\\d+ / D5_Chr\\d+），剔除 contig。
- 分区：染色体整条切分，test 断点 ~30%；若检测到两类（A 系/D 系，如 Gh 的 A01/D01、F1 的 A2_Chr/D5_Chr）则尽量平衡两类数目；单基因组（Ga/Gr 的 Chr01..）则仅按断点比例切。
- 负样本：统一调用上级目录 06_负样本_严格.py（窗口长度经 --seq-len 传入；严格：非重复区+GC匹配+1:1）。
用法:
  python split_variety.py --pos-files F1_rep1.fa F1_rep2.fa --ref cotton_F1.fa \
      --name F1 --out 04_datasets/f1_single [--len 200|400|512|600] [--test-chroms A2_Chr01,...]
"""
import argparse
import os
import re
import subprocess
import sys
from collections import OrderedDict

# [2026-09-21] 200/400/600 三档已弃用（其负样本脚本均已归档）；现役长度只有 512
# 发布版：统一调用上级目录参数化的 06_负样本_严格.py，窗口长度由 --seq-len 显式传入
NEG_SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "06_负样本_严格.py")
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
    ap.add_argument("--len", type=int, default=512, choices=[512])  # [2026-09-21] 仅 512 现役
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
