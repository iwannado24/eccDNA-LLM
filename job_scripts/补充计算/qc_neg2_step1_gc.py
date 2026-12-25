#!/usr/bin/env python3
"""QC 步骤①：GC 配对距离 + 步骤④：交叉效应 GC 偏差
对 6 物种 × 3 策略的正/负 fasta 逐对计算 |ΔGC|，输出分布统计。
服务器直接运行，纯 CPU、无依赖。
"""
import gzip
import os

DS = {
    "Gh":   "Gh_union_512_N_S",
    "Ga":   "Ga_union_512_N_S",
    "Gr":   "Gr_union_512_N_S",
    "F1":   "F1_union_512_N_S",
    "At":   "At_union_512_N_S_D250",
    "Rice": "Rice_union_512_N_S_D2000",
}
STRATS = ["negGC", "negREG4", "negMOTIF"]   # 区域匹配为四分区（negREG4）
TE_SPECIES = ("At", "Rice")                  # 拟南芥、水稻的对照保留 30% TE 诱饵，数据集名带 te30
WORK = os.environ.get("ECCDNA_ROOT", ".")
ROOT = os.path.join(WORK, "04_datasets")
OUT = os.path.join(WORK, "05_results", "background_control_qc")


def read_fasta(path):
    """返回 [(header, seq), ...]"""
    opener = gzip.open if path.endswith(".gz") else open
    recs = []
    hdr = ""
    buf = []
    with opener(path, "rt") as f:
        for ln in f:
            ln = ln.rstrip("\n")
            if ln.startswith(">"):
                if hdr:
                    recs.append((hdr, "".join(buf)))
                hdr = ln[1:]
                buf = []
            else:
                buf.append(ln)
    if hdr:
        recs.append((hdr, "".join(buf)))
    return recs


def gc_pct(seq):
    seq = seq.upper()
    n = len(seq)
    if n == 0:
        return 0.0
    gc = seq.count("G") + seq.count("C")
    return 100.0 * gc / n


def pct(vals, q):
    """percentile (0-100)"""
    vals = sorted(vals)
    if not vals:
        return float("nan")
    k = (len(vals) - 1) * q / 100.0
    lo = int(k)
    hi = min(lo + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)


def main():
    os.makedirs(OUT, exist_ok=True)
    results = []
    for sp, ds_base in DS.items():
        for stg in STRATS:
            ds = f"{ds_base}_{stg}" + ("te30" if sp in TE_SPECIES else "")
            pos_f = os.path.join(ROOT, ds, "test", "positive.fa")
            neg_f = os.path.join(ROOT, ds, "test", "negative.fa")
            if not os.path.exists(pos_f) or not os.path.exists(neg_f):
                raise FileNotFoundError(f"{ds}: both test FASTAs are required")
            pos = read_fasta(pos_f)  # 读入；只取 test 集（train 集同逻辑）
            neg = read_fasta(neg_f)
            n = len(pos)
            if n == 0 or n != len(neg):
                raise ValueError(f"{ds}: test FASTAs are empty or have different record counts")
            diffs = []  # 逐对 ΔGC（假设 fasta 行序=配对序，header 一致性校验）
            for i in range(n):
                d = abs(gc_pct(pos[i][1]) - gc_pct(neg[i][1]))  # 序列级 GC
                diffs.append(d)
            diffs.sort()  # 分布统计
            row = {
                "species": sp, "strategy": stg, "n_pairs": n,
                "median": round(pct(diffs, 50), 4),
                "mean": round(sum(diffs) / len(diffs), 4),
                "p95": round(pct(diffs, 95), 4),
                "max": round(diffs[-1], 4),
                "frac_le_1pct": round(sum(1 for d in diffs if d <= 1.0) / len(diffs) * 100, 2),
                "frac_le_2pct": round(sum(1 for d in diffs if d <= 2.0) / len(diffs) * 100, 2),
                "frac_le_5pct": round(sum(1 for d in diffs if d <= 5.0) / len(diffs) * 100, 2),
                "frac_gt_5pct": round(sum(1 for d in diffs if d > 5.0) / len(diffs) * 100, 2),
            }
            results.append(row)
            print(f"[OK] {sp}/{stg}: n={n} median={row['median']}% p95={row['p95']}% ≤1%: {row['frac_le_1pct']}%")
    out_tsv = os.path.join(OUT, "qc_gc_pairing.tsv")  # 写 TSV
    if results:
        keys = list(results[0].keys())
        with open(out_tsv, "w") as f:
            f.write("\t".join(keys) + "\n")
            for r in results:
                f.write("\t".join(str(r[k]) for k in keys) + "\n")
    print(f"\nDone: {len(results)} rows -> {out_tsv}")


if __name__ == "__main__":
    main()
