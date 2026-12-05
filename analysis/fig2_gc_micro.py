#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fig2_gc_micro.py — 图2_数据特点 服务器端特征计算（特征2 GC含量 + 特征3 断点微同源性）

按《序列特征分析手册v1》口径，对 5 物种（Gh/Ga/Gr/F1/AT）+ 水稻 18 样本版（Rice-27）的 512bp 正样本窗口：
1. GC 含量（逐窗口）
2. 断点微同源性（断点 = 窗口中心；左/右各取 20bp，手册口径：left[-l:] == right[:l] 精确匹配 2-10bp，取最大 l 与命中数）
3. 20bp 侧翼一致性（matches/20，旧口径，作图对照用）
4. 断点周围滑动窗口 GC（窗 50bp / 步 10bp，按物种-类别-位置汇总 mean/std/n）

基准（2026-09-28 定）：金标准脚本 + 新版数据集 512bp（512bp = 断点两侧各 256bp）。
仅正样本：本脚本只读 train/positive.fa，**不读也不产出负样本**——图2 的序列特征用于构建二轮负样本，
必须独立于负样本本身（口径见 主图/图表2_数据特点/表/中间文件/命名规则.md）。
上一版（600bp 基准）已归档：本地 主图/图表2_数据特点/表/中间文件/归档_20260928/，
服务器 05_results/fig2/归档_20260928_600bp/。

输入（服务器）：
  /data3/zyd/04_datasets/{物种}_union_512_N_S/train/positive.fa
  （AT 为 At_union_512_N_S_D250；水稻为 Rice_union_512_N_S_D2000，2026-10-30 起 27 样本新口径）
输出：
  /data3/zyd/05_results/fig2/fig2_gc_micro_{species}.csv    逐窗口明细（**全量**，不采样）
  /data3/zyd/05_results/fig2/fig2_gc_slide_{species}.csv    滑动窗口 GC 汇总（按位置，**对称网格**）

2026-09-28 三处修订（用户裁定）：
  ① **全量**：去掉原 MAX_N=5000 采样（seed=42）——本步只是计数，无模型推理，全量成本可忽略，
     且 Fig2.1 看的是分布形状，采样会失真。
  ② **对称滑动网格**：窗口中心严格落在 center+offset，offset 取 …, -2*step, -step, 0, step, …，
     范围对称于 0（512bp → -230..230 共 47 点）。旧实现按 i=0,step,2step… 切窗、
     offset=i+win//2-center，末窗止于 n-win，而 n-win 不是 step 整数倍时两端不齐
     （512 下为 -231..229，整体偏 -1）。
  ③ **seq_id 前缀**：数据集 header 一律写 `cotton:`（对 AT/水稻 是错的），本脚本按物种 token 改写为
     `<物种>:<染色体>:<起>-<止>`，与 图2 物种名一致（如 `Rice-27:6:23659815-23660243`）。
"""
import argparse
import os

WORK = os.path.abspath(os.environ.get("ECCDNA_ROOT", "."))
import csv
import math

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
SLIDE_WIN = 50        # 滑动窗口大小
SLIDE_STEP = 10


def read_fasta(path, sp=None):
    """读取 FASTA，返回 (id, seq) 列表。
    sp 非空时把 header 首段前缀改写为物种 token（修掉数据集 header 统一的 `cotton:` 前缀）。"""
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
                if sp and ':' in sid:
                    sid = sp + ':' + sid.split(':', 1)[1]
                buf = []
            else:
                buf.append(line.strip())
        if sid is not None:
            seqs.append((sid, ''.join(buf)))
    return seqs


def gc_pct(seq):
    s = seq.upper()
    total = s.count('A') + s.count('T') + s.count('G') + s.count('C')
    if total == 0:
        return 0.0
    return (s.count('G') + s.count('C')) / total * 100.0


def microhomology(seq, flank=20, min_len=2, max_len=10):
    """手册口径：断点 = 窗口中心；左侧 flank bp 与右侧 flank bp 之间精确匹配 2-10bp。
    返回 (max_len_matched, n_hits)。若序列不足 2*flank，返回 (0, 0)。"""
    n = len(seq)
    if n < 2 * flank:
        return 0, 0
    center = n // 2
    left = seq[center - flank:center].upper()
    right = seq[center:center + flank].upper()
    hits = []
    for l in range(min_len, max_len + 1):
        if left[-l:] == right[:l]:
            hits.append(l)
    return (max(hits) if hits else 0), len(hits)


def flank_identity(seq, flank=20):
    """旧口径对照：左右 20bp 一致性比例。"""
    n = len(seq)
    if n < 2 * flank:
        return None
    center = n // 2
    left = seq[center - flank:center].upper()
    right = seq[center:center + flank].upper()
    return sum(1 for a, b in zip(left, right) if a == b) / flank


def sliding_gc(seq, win=SLIDE_WIN, step=SLIDE_STEP):
    """返回 [(pos_offset, gc), ...]，pos_offset 相对断点（序列中心，0-based 边界）。
    对称网格：窗口中心 = center + offset，offset ∈ {…, -2*step, -step, 0, step, 2*step, …}，
    且窗口完全落在序列内 ⇒ offset 范围严格对称于 0。"""
    n = len(seq)
    center = n // 2
    half = win // 2
    lim = min(center - half, n - center - half)   # 允许的最大 |offset|
    lim -= lim % step                             # 对齐到步长
    out = []
    for off in range(-lim, lim + 1, step):
        i = center + off - half
        out.append((off, gc_pct(seq[i:i + win])))
    return out


def main():
    global BASE, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default=BASE)
    parser.add_argument("--out-dir", default=OUT)
    args = parser.parse_args()
    BASE, OUT = os.path.abspath(args.input_dir), os.path.abspath(args.out_dir)
    os.makedirs(OUT, exist_ok=True)
    # 仅正样本模式（负样本已按要求移除；union 数据集只取 train 分区，与 Gh/AT 现有统计一致）
    for sp, ds in SPECIES.items():
        print(f'=== {sp} ({ds}) ===')
        path = os.path.join(BASE, ds, 'train', 'positive.fa')
        if not os.path.exists(path):
            print(f'  !! missing {path}')
            continue
        seqs = read_fasta(path, sp)
        print(f'  positive: {len(seqs)} sequences (全量，不采样)')

        rows = []
        slide_acc = {}
        for sid, seq in seqs:
            seq = seq.upper()
            g = gc_pct(seq)
            ml, mh = microhomology(seq)
            fi = flank_identity(seq)
            rows.append((sp, 'positive', sid, round(g, 4), ml, mh,
                         '' if fi is None else round(fi, 4)))
            for off, sg in sliding_gc(seq):
                acc = slide_acc.setdefault(off, [])
                acc.append(sg)
        # 逐窗口明细
        with open(os.path.join(OUT, f'fig2_gc_micro_{sp}.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['species', 'class', 'seq_id', 'gc_pct', 'micro_len_max',
                        'micro_n_hits', 'flank_identity'])
            w.writerows(rows)
        # 滑动汇总
        with open(os.path.join(OUT, f'fig2_gc_slide_{sp}.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['species', 'class', 'pos_offset', 'mean_gc', 'std_gc', 'n'])
            for off in sorted(slide_acc):
                vals = slide_acc[off]
                mean = sum(vals) / len(vals)
                std = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))
                w.writerow([sp, 'positive', off, round(mean, 4), round(std, 4), len(vals)])
        print('  done')


if __name__ == '__main__':
    main()
