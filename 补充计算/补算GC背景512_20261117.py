#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""补算 GC 背景：六物种参考基因组全基因组 512 bp 非重叠窗 GC 分布（2026-11-17）

背景：图l_GC背景vs断点（稿件图3 GC 双箱）的灰箱此前为合成示意带
（rng.normal(本底常数, 目标窗σ, n)，fig_schematic_singles.py fig_f），
全基因组逐窗背景原始数据从未计算。本脚本补齐该数据，供双箱改用真实背景。

口径：
  * 窗口＝512 bp 非重叠（与目标窗口等长；目标窗=断点两侧各 256 bp 拼接）；
  * 范围＝各物种参考基因组**主染色体**（与数据集宇宙一致：Gh A/D01–13、Ga/Gr Chr01–13、
    F1 A2/D5_Chr01–13、At 1–5、Rice 1–12）；
  * 剔除＝含非 ACGT 碱基（N 等）的整窗（与正样本「含N检查」同向）；
  * gc_pct = (G+C)/(A+C+G+T)×100，四位小数；
  * 确定性：fasta 文件序遍历、窗口起点固定、gzip mtime=0、numpy 线性插值分位数
    （与 pandas 默认一致）——同命令两跑逐字节一致。

输出（/data3/zyd/05_results/fig2/gc_bg512/）：
  <SP>.windows.csv.gz   逐窗明细：species,chrom,start,gc_pct（UTF-8 无 BOM，gzip mtime=0）
  bg512_summary.tsv     各物种汇总：n_window/n_skipped/mean/std(ddof=1)/min/q1/median/q3/
                        max/p1/p99/whisker_lo/whisker_hi（箱线须线=Q1/Q3±1.5IQR 内极值）
运行：在安装 NumPy 的 Python 环境中运行本脚本（单线程）。
"""
import gzip
import os

WORK = os.path.abspath(os.environ.get("ECCDNA_ROOT", "."))
import sys

import numpy as np

GENOME = os.path.join(WORK, '00_genome')
OUT = os.path.join(WORK, '05_results/fig2/gc_bg512')
os.makedirs(OUT, exist_ok=True)

# (本地物种名, 参考fasta, 主染色体集合)
SPECIES = [
    ("Gh",     f"{GENOME}/cotton/cotton_Gh.fa",   {f"{a}{i:02d}" for a in "AD" for i in range(1, 14)}),
    ("Ga",     f"{GENOME}/cotton/cotton_Ga.fa",   {f"Chr{i:02d}" for i in range(1, 14)}),
    ("Gr",     f"{GENOME}/cotton/cotton_Gr.fa",   {f"Chr{i:02d}" for i in range(1, 14)}),
    ("F1",     f"{GENOME}/cotton/cotton_F1.fa",   {f"{p}_Chr{i:02d}" for p in ("A2", "D5") for i in range(1, 14)}),
    ("AT",     f"{GENOME}/arab/arab_TAIR10.fa",   {str(i) for i in range(1, 6)}),
    ("Rice-27", f"{GENOME}/rice/rice_IRGSP1.0.fa", {str(i) for i in range(1, 13)}),
]
WIN = 512


def iter_fasta(path):
    name, buf = None, []
    with open(path, "r", errors="replace") as f:
        for line in f:
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(buf)
                name = line[1:].split()[0]
                buf = []
            else:
                buf.append(line.strip())
    if name is not None:
        yield name, "".join(buf)


def scan(sp, path, mains):
    gcs = []
    n_skipped = n_chrom = 0
    out_gz = os.path.join(OUT, f"{sp}.windows.csv.gz")
    with gzip.GzipFile(out_gz, "wb", mtime=0) as zo:
        zo.write(b"species,chrom,start,gc_pct\n")
        for name, seq in iter_fasta(path):
            if name not in mains:
                continue
            n_chrom += 1
            seq = seq.upper()
            for s0 in range(0, len(seq) - WIN + 1, WIN):
                w = seq[s0:s0 + WIN]
                a, c, g, t = w.count("A"), w.count("C"), w.count("G"), w.count("T")
                tot = a + c + g + t
                if tot != WIN:                      # 含 N/非 ACGT → 整窗剔除
                    n_skipped += 1
                    continue
                gc = round((g + c) / WIN * 100, 4)
                gcs.append(gc)
                zo.write(f"{sp},{name},{s0},{gc:.4f}\n".encode("ascii"))
    return np.array(gcs), n_skipped, n_chrom, out_gz


def main():
    out_lines = ["species\tn_window\tn_skipped\tn_chrom\tmean\tstd\tmin\tq1\tmedian\tq3\tmax\tp1\tp99\twhisker_lo\twhisker_hi\tmd5_windows"]
    import hashlib
    for sp, path, mains in SPECIES:
        arr, n_skip, n_chrom, out_gz = scan(sp, path, mains)
        if n_chrom != len(mains):
            raise SystemExit("!! %s 主染色体命中 %d != 预期 %d" % (sp, n_chrom, len(mains)))
        q1, med, q3 = (float(x) for x in np.quantile(arr, [0.25, 0.5, 0.75]))
        iqr = q3 - q1
        lo_b, hi_b = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        inside = arr[(arr >= lo_b) & (arr <= hi_b)]
        w_lo, w_hi = float(inside.min()), float(inside.max())
        h = hashlib.md5()
        with open(out_gz, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        line = ("%s\t%d\t%d\t%d\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%s"
                % (sp, arr.size, n_skip, n_chrom, arr.mean(), arr.std(ddof=1), arr.min(),
                   q1, med, q3, arr.max(),
                   *(float(x) for x in np.quantile(arr, [0.01, 0.99])), w_lo, w_hi, h.hexdigest()))
        out_lines.append(line)
        print(line)
        sys.stdout.flush()
    with open(os.path.join(OUT, "bg512_summary.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out_lines) + "\n")


if __name__ == "__main__":
    main()
