#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fig2_base_pref.py — 图2_数据特点 服务器端：断点侧翼碱基组成偏好（Fig2.6）

对 6 物种（Gh/Ga/Gr/F1/AT + 水稻 18 样本版 Rice-27）的 512bp 正样本窗口
（断点 = 窗口中心，512 → 索引 256）：
  以断点为中心对称取两侧各 win bp（win∈{20,50,100}），逐位置统计 A/C/G/T 频率矩阵。
  位置偏移含 0（0 = 断点处那一个碱基，即索引 256；断点实际落在索引 255/256 之间）。

基准（2026-09-28 定）：金标准脚本 + 新版数据集 512bp（512bp = 断点两侧各 256bp）。
仅正样本：本脚本只读 train/positive.fa，**不读也不产出负样本**——图2 的序列特征用于构建
二轮负样本，必须独立于负样本本身（口径见 主图/图表2_数据特点/表/中间文件/命名规则.md）。

输入（服务器）：
  /data3/zyd/04_datasets/{物种}_union_512_N_S/train/positive.fa
  （AT 为 At_union_512_N_S_D250；水稻为 Rice_union_512_N_S_D2000，2026-10-30 起 27 样本新口径）
输出：
  /data3/zyd/05_results/fig2/fig2_base_pref_{sp}_{win}.csv
  列：species, win, pos_offset（-win..+win，含 0）, freq_A, freq_T, freq_G, freq_C, n

2026-10-08 两处修订（512 重做）：
  ① **全量**：去掉原 MAX_N=3000 采样（seed=42，Gr 全量）——与 Fig2.1/2.2/2.4 的 512 口径一致；
     实测 6 物种 512 窗口全部等长 512 bp（如 Gh 66,156 / Rice-27 74,367），故 len//2 恒为 256。
  ② **物种扩到 6 个**：新增 Rice-27。
上一版（600bp 基准）输出已归档：服务器 05_results/fig2/归档_20260928_600bp/base_pref/，
本地 主图/图表2_数据特点/表/中间文件/归档_20260928/_server_raw/。
"""
import argparse
import os

WORK = os.path.abspath(os.environ.get("ECCDNA_ROOT", "."))
import csv

SPECIES = {
    'Gh': 'Gh_union_512_N_S',
    'Ga': 'Ga_union_512_N_S',
    'Gr': 'Gr_union_512_N_S',
    'F1': 'F1_union_512_N_S',
    'AT': 'At_union_512_N_S_D250',
    'Rice-27': 'Rice_union_512_N_S_D2000',
}
BASE = os.path.join(WORK, '04_datasets')
OUT = os.path.join(WORK, '05_results/fig2')
WINS = (20, 50, 100)


def read_fasta(path):
    seqs = []
    sid = None
    buf = []
    with open(path) as f:
        for line in f:
            line = line.rstrip('\n')
            if line.startswith('>'):
                if sid is not None:
                    seqs.append((sid, ''.join(buf)))
                sid = line[1:].split()[0]
                buf = []
            else:
                buf.append(line.strip())
        if sid is not None:
            seqs.append((sid, ''.join(buf)))
    return seqs


def base_freq_matrix(seqs, win):
    """统计断点两侧各 win bp 的逐位置碱基频率。

    返回 ({pos_offset: [A,T,G,C 计数, n]}, 参与序列数)，pos_offset ∈ [-win, +win]（0=断点）。
    窗口 = 以断点(索引 c=len(seq)//2)为中心，左右各 win bp。
    """
    counts = {}
    n = 0
    for sid, seq in seqs:
        s = seq.upper()
        if len(s) < 2 * win + 1:
            continue
        c = len(s) // 2
        n += 1
        for off in range(-win, win + 1):
            i = c + off
            if 0 <= i < len(s):
                b = s[i]
                if b in 'ATGC':
                    acc = counts.setdefault(off, [0, 0, 0, 0, 0])
                    acc['ATGC'.index(b)] += 1
                    acc[4] += 1
    return counts, n


def main():
    global BASE, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default=BASE)
    parser.add_argument("--out-dir", default=OUT)
    args = parser.parse_args()
    BASE, OUT = os.path.abspath(args.input_dir), os.path.abspath(args.out_dir)
    os.makedirs(OUT, exist_ok=True)
    for sp, ds in SPECIES.items():
        path = os.path.join(BASE, ds, 'train', 'positive.fa')
        if not os.path.exists(path):
            print(f'!! missing {path}')
            continue
        seqs = read_fasta(path)
        lens = {len(s) for _, s in seqs}
        print(f'=== {sp} ({ds}): {len(seqs)} seqs, 长度集合 {sorted(lens)[:3]}'
              f'{"..." if len(lens) > 3 else ""} (共 {len(lens)} 种) ===')
        for win in WINS:
            counts, n = base_freq_matrix(seqs, win)
            if not counts:
                print(f'  win={win}: no data')
                continue
            with open(os.path.join(OUT, f'fig2_base_pref_{sp}_{win}.csv'), 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['species', 'win', 'pos_offset', 'freq_A', 'freq_T',
                            'freq_G', 'freq_C', 'n'])
                for off in sorted(counts):
                    a, t, g, c, tot = counts[off]
                    w.writerow([sp, win, off,
                                round(a / tot, 4), round(t / tot, 4),
                                round(g / tot, 4), round(c / tot, 4), tot])
            offsets = sorted(counts)

            def at_gc(o):
                a, t, g, c, tot = counts[o]
                return (a + t) / tot, (g + c) / tot

            at0 = at_gc(0)[0] if 0 in counts else float('nan')
            atw = sum(at_gc(o)[0] for o in offsets) / len(offsets)
            print(f'  win={win}: {len(offsets)} positions, n={n}; '
                  f'AT% 0位={at0:.3f} 全窗均值={atw:.3f} '
                  f'min/max={min(at_gc(o)[0] for o in offsets):.3f}/{max(at_gc(o)[0] for o in offsets):.3f}')
        print('  done')
    print('BASE_PREF_DONE')


if __name__ == '__main__':
    main()
