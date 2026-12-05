#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fig2_locus_stats.py — 位点级特征重算（统一"并集+N 策略"位点口径）

位点源：各物种 512bp 数据集 train+test positive.fa 的 header 去重（>…:chrom:start-end；
        首段前缀是数据集 header 模板遗留，本脚本只用后两段，不受影响）。
特征：
  1. 长度（end−start 逐位点）
  2. 基因组区域（基因区/基因间区/CDS/启动子=基因上游2kb；bedtools intersect -u 任意重叠）
  3. TE 占比（与 TE 注释任意重叠；Gr/F1 无 TE 注释，输出待补；TE 暂不作图，仅留痕）

2026-09-28：① 数据集换 512 新版；② 加入水稻 18 样本版 Rice-18
  —— 水稻注释由用户裁定用 RAP-DB IRGSP-1.0（新生成 `Rice_{genes,cds,promoters}.bed`，
  见 脚本/本地/图2/特征统计/fig2_rice_anno_beds.py）。原文 Zhuang 2024 用的是 MSU v7 基因模型，
  两者坐标一致、基因模型不同 ⇒ 水稻区域占比不与原文直接互比。

输出：/data3/zyd/05_results/fig2/fig2_length_union.csv、fig2_regions_union.csv、fig2_te_union.csv
"""
import argparse
import os

WORK = os.path.abspath(os.environ.get("ECCDNA_ROOT", "."))
import subprocess
import tempfile
import csv
from collections import defaultdict

BASE = os.path.join(WORK, '04_datasets')
GR = os.path.join(WORK, '05_results/eccDNA-LLM-2/genomic_regions')
TE = os.path.join(WORK, '05_results/eccDNA-LLM-2/TE_annotation')
OUT = os.path.join(WORK, '05_results/fig2')

SPECIES = ['Gh', 'Ga', 'Gr', 'F1', 'AT', 'Rice-27']
# 512 新版数据集（AT 带 NMS D250；水稻 2026-10-30 起 27 样本新口径 Rice_union_512_N_S_D2000）
DS = {'Gh': 'Gh_union_512_N_S', 'Ga': 'Ga_union_512_N_S', 'Gr': 'Gr_union_512_N_S',
      'F1': 'F1_union_512_N_S', 'AT': 'At_union_512_N_S_D250',
      'Rice-27': 'Rice_union_512_N_S_D2000'}
GENES = {'Gh': 'genes.bed', 'Ga': 'Ga_genes.bed', 'Gr': 'Gr_genes.bed',
         'F1': 'F1_genes.bed', 'AT': 'AT_genes.bed', 'Rice-27': 'Rice_genes.bed'}
CDS = {'Gh': 'cds.bed', 'Ga': 'Ga_cds.bed', 'Gr': 'Gr_cds.bed',
       'F1': 'F1_cds.bed', 'AT': 'AT_cds.bed', 'Rice-27': 'Rice_cds.bed'}
PROM = {'Gh': 'promoters_2kb.bed', 'Ga': 'Ga_promoters.bed', 'Gr': 'Gr_promoters.bed',
        'F1': 'F1_promoters.bed', 'AT': 'AT_promoters.bed', 'Rice-27': 'Rice_promoters.bed'}
TE_BED = {
    'Gh': os.path.join(WORK, '05_results/eccDNA-LLM-2/TE_annotation/Gh_TE.bed'),
    'Ga': os.path.join(WORK, '05_results/eccDNA-LLM-2/TE_annotation/Ga_TE.bed'),
    'AT': os.path.join(WORK, '00_genome/arab/TAIR10_TE.bed'),
    'Rice-27': os.path.join(WORK, '00_genome/rice/rice_IRGSP_TE_norm.bed'),
}  # Gr/F1 待 EDTA；AT 在 00_genome/arab/；水稻 TE 来自 NCBI RepeatMasker（仅留痕，暂不作图）


def norm_chr(c):
    c = c.strip()
    if c.lower().startswith('chr'):
        c = c[3:]
    return c


def read_loci(sp):
    loci = set()
    for part in ('train', 'test'):
        p = os.path.join(BASE, DS[sp], part, 'positive.fa')
        if not os.path.exists(p):
            print('!! missing', p)
            continue
        with open(p) as f:
            for line in f:
                if line.startswith('>'):
                    parts = line[1:].strip().split(':')
                    if len(parts) == 3 and '-' in parts[2]:
                        try:
                            s, e = parts[2].split('-')
                            loci.add((parts[1], int(s), int(e)))
                        except ValueError:
                            continue
    return sorted(loci)


def intersect_count(loci, bed_path, scratch):
    """bedtools intersect -u 任意重叠计数；位点与注释染色体名统一去 Chr 前缀（AT: '1' vs 'Chr1'）。"""
    if not os.path.exists(bed_path):
        print('!! missing annotation', bed_path)
        return None
    tmp_a = os.path.join(scratch, 'loci.bed')
    tmp_b = os.path.join(scratch, 'annotation.bed')
    with open(tmp_a, 'w') as f:
        for c, s, e in loci:
            f.write(f'{norm_chr(c)}\t{s}\t{e}\n')
    with open(bed_path) as f, open(tmp_b, 'w') as g:
        for line in f:
            p = line.rstrip('\n').split('\t')
            if len(p) >= 3:
                g.write(f'{norm_chr(p[0])}\t{p[1]}\t{p[2]}\n')
    r = subprocess.run([os.environ.get('BEDTOOLS', 'bedtools'), 'intersect', '-a', tmp_a, '-b', tmp_b, '-u'],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip())
    return len(r.stdout.strip().splitlines()) if r.stdout.strip() else 0


def calculate(length_only, scratch):
    os.makedirs(OUT, exist_ok=True)
    len_rows, reg_rows, te_rows = [], [], []
    for sp in SPECIES:
        loci = read_loci(sp)
        n = len(loci)
        print(f'=== {sp}: {n} union loci ===')
        if n == 0:
            continue
        # 1. 长度
        for c, s, e in loci:
            len_rows.append([sp, f'{c}:{s}-{e}', e - s])
        if length_only:
            continue
        # 2. 基因组区域
        genes = intersect_count(loci, os.path.join(GR, GENES[sp]), scratch)
        cds = intersect_count(loci, os.path.join(GR, CDS[sp]), scratch)
        prom = intersect_count(loci, os.path.join(GR, PROM[sp]), scratch)
        if None in (genes, cds, prom):
            raise FileNotFoundError(f'{sp}: gene, CDS and promoter BEDs are required')
        inter = n - genes if genes is not None else None
        reg_rows.append([sp, n,
                         genes, round(genes / n * 100, 2) if genes is not None else '',
                         inter, round(inter / n * 100, 2) if inter is not None else '',
                         cds, round(cds / n * 100, 2) if cds is not None else '',
                         prom, round(prom / n * 100, 2) if prom is not None else ''])
        print(f'  基因区 {genes} ({genes/n*100:.2f}%)  CDS {cds} ({cds/n*100:.2f}%)  启动子 {prom} ({prom/n*100:.2f}%)')
        # 3. TE
        if sp in TE_BED:
            te_n = intersect_count(loci, TE_BED[sp], scratch)
            if te_n is not None:
                te_rows.append([sp, n, te_n, round(te_n / n * 100, 2)])
                print(f'  TE {te_n} ({te_n/n*100:.2f}%)')
            else:
                te_rows.append([sp, n, '待补', '待补'])
                print('  TE 待补（注释缺失）')
        else:
            te_rows.append([sp, n, '待EDTA', '待EDTA'])
            print('  TE 待 EDTA 注释')

    with open(os.path.join(OUT, 'fig2_length_union.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['species', 'locus', 'length'])
        w.writerows(len_rows)
    if length_only:
        return
    with open(os.path.join(OUT, 'fig2_regions_union.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['物种', '位点数', '基因区数', '基因区占比(%)', '基因间区数', '基因间区占比(%)',
                    'CDS数', 'CDS占比(%)', '启动子数', '启动子占比(%)'])
        w.writerows(reg_rows)
    with open(os.path.join(OUT, 'fig2_te_union.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['物种', '位点数', 'TE重叠数', 'TE占比(%)'])
        w.writerows(te_rows)
    print('saved ->', OUT)


def main():
    parser = argparse.ArgumentParser(description='Calculate locus lengths and optional overlapping annotation counts.')
    parser.add_argument('--length-only', action='store_true', help='compute lengths without annotation BEDs or bedtools')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='eccdna-loci-') as scratch:
        calculate(args.length_only, scratch)


if __name__ == '__main__':
    main()
