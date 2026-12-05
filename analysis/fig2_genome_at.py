#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fig2_genome_at.py — 服务器端：各物种整基因组 A/T/G/C 计数 → AT% 本底

背景（2026-09-02 用户判定）：碱基序列偏好图不能拿"50% 随机基线"作对照——
棉花/拟南芥基因组本身 AT-rich（~65-67%）。正确 null = 各物种整基因组 AT% 本底
（或同窗口随机基因组负样本，用户决定只取正样本 + 基因组本底作对照线）。

输出：/data3/zyd/05_results/fig2/fig2_genome_at.csv（species, genome_bp, A, T, G, C, N_skip, AT_pct, GC_pct）
流式读取（每行 str.count），跳过非 ACGT；主染色体+scaf 全量；结果供 Fig2.1/Fig2.6 对照线。

2026-09-28：新增 Rice（IRGSP-1.0，供图2 的 Rice-27 对照）；加 `--species` 与**合并写回**
（只算指定物种、其余保留旧行，避免每次重算 5 个棉花基因组）。
本底是**基因组级**属性，与样本集无关；水稻行 token 2026-10-30 起统一为 `Rice-27`（原 `Rice`）。
"""
import argparse
import os

WORK = os.path.abspath(os.environ.get("ECCDNA_ROOT", "."))
import csv

GENOMES = {
    'Gh': os.path.join(WORK, '00_genome/cotton/cotton_Gh.fa'),
    'Ga': os.path.join(WORK, '00_genome/cotton/cotton_Ga.fa'),
    'Gr': os.path.join(WORK, '00_genome/cotton/cotton_Gr.fa'),
    'F1': os.path.join(WORK, '00_genome/cotton/cotton_F1.fa'),
    'AT': os.path.join(WORK, '00_genome/arab/arab_TAIR10.fa'),
    'Rice-27': os.path.join(WORK, '00_genome/rice/rice_IRGSP1.0.fa'),
}
OUT = os.path.join(WORK, '05_results/fig2/fig2_genome_at.csv')
FIELDS = ['species', 'genome_bp', 'A', 'T', 'G', 'C', 'AT_pct', 'GC_pct']


def count_fasta(path):
    a = t = g = c = 0
    with open(path) as f:
        for line in f:
            if line.startswith('>'):
                continue
            s = line.strip().upper()
            a += s.count('A')
            t += s.count('T')
            g += s.count('G')
            c += s.count('C')
    return a, t, g, c


def main():
    ap = argparse.ArgumentParser(description='整基因组 AT% 本底（合并写回）')
    ap.add_argument('--species', nargs='+', default=list(GENOMES),
                    choices=list(GENOMES), help='只算这些物种；其余保留旧行')
    ap.add_argument("--genome-root", default=os.path.join(WORK, "00_genome"))
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    # 读既有结果（保留未重算的行）
    existing = {}
    order = list(GENOMES)
    if os.path.exists(args.out):
        with open(args.out, newline='') as f:
            for r in csv.DictReader(f):
                existing[r['species']] = r
                if r['species'] not in order:
                    order.append(r['species'])

    for sp in args.species:
        path = os.path.join(args.genome_root, os.path.relpath(GENOMES[sp], os.path.join(WORK, "00_genome")))
        if not os.path.exists(path):
            print('!! missing', path)
            continue
        print(f'counting {sp} ...', flush=True)
        a, t, g, c = count_fasta(path)
        total = a + t + g + c
        at = (a + t) / total * 100 if total else 0
        gc = 100 - at
        existing[sp] = dict(zip(FIELDS, [sp, total, a, t, g, c, round(at, 4), round(gc, 4)]))
        print(f'  {sp}: {total:,} bp  AT {at:.2f}%  GC {gc:.2f}%', flush=True)

    with open(args.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for sp in order:
            if sp in existing:
                w.writerow([existing[sp][k] for k in FIELDS])
    print('GENOME_AT_DONE ->', args.out)


if __name__ == '__main__':
    main()
