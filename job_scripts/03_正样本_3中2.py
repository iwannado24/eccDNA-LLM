#!/usr/bin/env python3
"""3中2 正样本位点构建：跨样本合并 → 读段门槛 → 主染色体 → 70/30 切分 → 写 bed。

3中2 判定（至少 2 个工具检出）在上游 02_位点合并_3中2判定.py 里完成，本脚本只做合并和切分。
输入：{loci-dir}/{sample}/{loci-file}（默认 combined.filtered.bed），每行依次为 chrom、start、end、reads、n_support、tools。
输出：{out-prefix}.train_pos.bed 和 .test_pos.bed，供 05_正样本_序列提取.py 提取序列。

用法：python 03_正样本_3中2.py --samples Gh-1 Gh-2 --ref <参考.fa> --loci-dir <目录> --out-prefix <前缀> [--thr 5] [--main-re <正则>]
"""
import argparse
import itertools
import os
import re

TOL = 250


def read_filtered(path):
    """读 combined.filtered.bed（chrom start end reads n_support [tools]）→ [(chrom,start,end,reads,nsup)]。"""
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


def cnum(c):
    m = re.search(r"(\d+)$", c)
    return int(m.group(1)) if m else 0


def merge_loci(rows):
    rows.sort(key=lambda r: (r[0], r[1]))
    merged = []
    for c, s, e, rd, ns in rows:
        if not merged:
            merged.append([c, s, e, rd, ns])
            continue
        last = merged[-1]
        if same_locus((c, s, e), (last[0], last[1], last[2])):
            last[1] = min(last[1], s); last[2] = max(last[2], e)
            last[3] = max(last[3], rd); last[4] = max(last[4], ns)
        else:
            merged.append([c, s, e, rd, ns])
    return merged


def split_70_30(loci, main_re):
    n_chrom = {}
    for m in loci:
        n_chrom[m[0]] = n_chrom.get(m[0], 0) + 1
    A = sorted([c for c in n_chrom if re.match(r"^(A\d+|A2_Chr\d+)$", c)], key=cnum)
    D = sorted([c for c in n_chrom if re.match(r"^(D\d+|D5_Chr\d+)$", c)], key=cnum)
    best = None
    if A and D:
        for kA in range(1, len(A) + 1):
            for kD in range(1, len(D) + 1):
                for ta in itertools.combinations(A, kA):
                    for td in itertools.combinations(D, kD):
                        ts = set(ta) | set(td)
                        te = sum(n_chrom[c] for c in ts)
                        err = abs((len(loci) - te) / len(loci) - 0.70)
                        if best is None or err < best[0]:
                            best = (err, ts, te, len(loci) - te)
    else:
        chroms = sorted(n_chrom, key=cnum)
        for k in range(1, len(chroms)):
            for combo in itertools.combinations(chroms, k):
                te = sum(n_chrom[c] for c in combo)
                err = abs((len(loci) - te) / len(loci) - 0.70)
                if best is None or err < best[0]:
                    best = (err, set(combo), te, len(loci) - te)
    _, test_set, te, tr = best
    return test_set, tr, te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", nargs="+", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--loci-dir", required=True, help="含 {sample}/{loci-file} 的目录")
    ap.add_argument("--loci-file", default="combined.filtered.bed",
                    help="每样本 02 判定 filtered 文件名（列=chrom start end reads n_support tools）")
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--thr", type=int, default=0, help="读段门槛：N=0, 0=1, 5=5")
    ap.add_argument("--main-re", default=r"^(?:A2_Chr\d+|D5_Chr\d+|A\d+|D\d+|Chr\d+)$")
    ap.add_argument("--min-nsup", type=int, default=2, help="3中2：至少支持工具数（防御性二次门槛，默认=2）")
    args = ap.parse_args()
    main_re = re.compile(args.main_re)

    all_rows = []
    for s in args.samples:
        p = os.path.join(args.loci_dir, s, args.loci_file)
        if not os.path.exists(p):
            print("!! 缺失 %s" % p); return
        all_rows += read_filtered(p)
    loci = [m for m in merge_loci(all_rows)  # 读段门槛 + n_support 门槛 + 主染色体（n_support 是 filtered 文件的第 5 列）
            if m[3] >= args.thr and m[4] >= args.min_nsup and main_re.match(m[0])]
    print("3中2 thr=%d 且 n_support>=%d 后主染色体位点: %d" % (args.thr, args.min_nsup, len(loci)))

    test_set, tr, te = split_70_30(loci, main_re)
    print("切分: train %.1f%% (%d) / test %.1f%% (%d)" % (tr / len(loci) * 100, tr, te / len(loci) * 100, te))
    train_loci = [m for m in loci if m[0] not in test_set]
    test_loci = [m for m in loci if m[0] in test_set]
    with open(args.out_prefix + ".train_pos.bed", "w") as f:
        for m in train_loci:
            f.write("%s\t%d\t%d\n" % (m[0], m[1], m[2]))
    with open(args.out_prefix + ".test_pos.bed", "w") as f:
        for m in test_loci:
            f.write("%s\t%d\t%d\n" % (m[0], m[1], m[2]))
    print("已写 %s.{train,test}_pos.bed —— 下一步用【正样本_序列提取.py】提正样本序列" % args.out_prefix)


if __name__ == "__main__":
    main()
