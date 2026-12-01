#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""图2 总图 · 面板 f/g —— 跨材料基序家族聚类与共享核心（初稿）。

读 6 个 `中间文件/图2_基序_HOMER_{sp}.xlsx`（共 155 条 PFM），按《图2-参考图-讲解.md》§f 计算：
  每个位置碱基概率归一化 → 正向 / 反向互补 **整数错位对齐**（重叠 ≥6 bp 且覆盖较短矩阵 ≥75%）
  → 对齐重叠区展开后的**最大 Pearson 相关**为相似度 → **complete-linkage**，以 r≥0.85 划分家族。
用相似度 s 的距离 d=1−s，`fcluster(t=0.15,'distance')`。

输出（`组图/中间文件/`）：
  图2_基序家族_聚类.tsv    每条 PFM：sp, rank, consensus, log2, target_pct, bg_pct, family
  图2_基序家族_矩阵.tsv     family × material：consensus, log2, target_pct, bg_pct, n_members, report
  图2_共享核心_PFM.tsv      共享家族的 Gh/Ga/F1 成员（链统一、对齐到核心）的碱基概率
说明：家族相似性为**描述性**，不做 P 值 / 多重校正（与参考图一致）；家族编号仅本项目内部序，不与参考图 MF 编号硬套。
"""
import argparse
import csv
import json
import os

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

SP = ['Gh', 'Ga', 'Gr', 'F1', 'AT', 'Rice-27']
MIN_OVERLAP = 6          # 最小重叠 bp
MIN_FRAC = 0.75          # 覆盖较短矩阵的最小比例
R_FAMILY = 0.85          # 家族划分阈值
MAX_LOG2 = 6.0           # 面板 f 点色封顶（仅记录，绘制端用）


def rc_pfm(p):
    """PFM 反向互补：列序 [A,C,G,T] → [T,G,C,A]，并反转位置。"""
    return p[::-1][:, [3, 2, 1, 0]]


def load_motifs(homer_dir):
    rows = []
    for sp in SP:
        path = os.path.join(homer_dir, 'fig2_homer_%s.csv' % sp)
        with open(path, encoding='utf-8-sig', newline='') as stream:
            for d in csv.DictReader(stream):
                pfm = np.asarray(json.loads(d['pfm']), dtype=float)
                if pfm.ndim != 2 or pfm.shape[1] != 4:
                    raise ValueError('%s rank %s PFM shape: %s' % (sp, d['rank'], pfm.shape))
                total = pfm.sum(axis=1, keepdims=True)
                pfm = pfm / np.where(total == 0, 1, total)
                rows.append(dict(sp=sp, rank=int(d['rank']), consensus=d['consensus'],
                                 log2=float(d['log2_enrichment']), target=float(d['target_pct']),
                                 bg=float(d['bg_pct']), pfm=pfm))
    return rows


def sim(a, b):
    """a、b 两 PFM 的最大 Pearson 相似度（遍历 b 的正向/反向互补 × 整数错位）。无有效对齐返回 -1。"""
    La, Lb = len(a), len(b)
    best = -1.0
    for bb in (b, rc_pfm(b)):
        for d in range(-(Lb - 1), La):     # a[i] 对应 bb[i-d]
            i0, i1 = max(0, d), min(La, d + Lb)
            ov = i1 - i0
            if ov < MIN_OVERLAP or ov < MIN_FRAC * min(La, Lb):
                continue
            av = a[i0:i1].ravel()
            bv = bb[i0 - d:i1 - d].ravel()
            if av.std() < 1e-9 or bv.std() < 1e-9:
                continue
            r = float(np.corrcoef(av, bv)[0, 1])
            if r > best:
                best = r
    return best


def best_alignment(a, b):
    """返回把 b 对齐到 a 的最优(链, 偏移)，用于面板 g 取成员在核心上的碱基概率。"""
    La, Lb = len(a), len(b)
    best = (-1.0, False, 0)
    for rev in (False, True):
        bb = rc_pfm(b) if rev else b
        for d in range(-(Lb - 1), La):
            i0, i1 = max(0, d), min(La, d + Lb)
            ov = i1 - i0
            if ov < MIN_OVERLAP or ov < MIN_FRAC * min(La, Lb):
                continue
            av = a[i0:i1].ravel()
            bv = bb[i0 - d:i1 - d].ravel()
            if av.std() < 1e-9 or bv.std() < 1e-9:
                continue
            r = float(np.corrcoef(av, bv)[0, 1])
            if r > best[0]:
                best = (r, rev, d)
    return best   # (r, rev, d)：显示 b 时用 (rc if rev)+offset d 对齐到 a 的坐标


def consensus_from_core(core_pfm):
    """由核心区 PFM 生成简并共识串。"""
    code = {(0, 0, 0, 0): 'N'}
    out = []
    for row in core_pfm:
        idx = int(np.argmax(row))
        out.append('ACGT'[idx])
    return ''.join(out)


def main():
    parser = argparse.ArgumentParser(description="Compute shared motif families and core PFM from HOMER CSVs.")
    parser.add_argument("--homer-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    OUTDIR = args.out_dir
    os.makedirs(OUTDIR, exist_ok=True)
    M = load_motifs(args.homer_dir)
    if len(M) < 2:
        parser.error("at least two HOMER motifs are required")
    n = len(M)
    print('载入 PFM 数: %d（%s）' % (n, '/'.join('%s %d' % (sp, sum(1 for m in M if m['sp'] == sp)) for sp in SP)))

    # 155×155 相似度（对称取双向最大）
    S = np.full((n, n), -1.0)
    for i in range(n):
        S[i, i] = 1.0
        for j in range(i + 1, n):
            s = max(sim(M[i]['pfm'], M[j]['pfm']), sim(M[j]['pfm'], M[i]['pfm']))
            S[i, j] = S[j, i] = s
    D = 1.0 - np.clip(S, 0.0, 1.0)
    np.fill_diagonal(D, 0.0)

    Z = linkage(squareform(D, checks=False), method='complete')
    fam = fcluster(Z, t=1.0 - R_FAMILY, criterion='distance')
    for m, f_ in zip(M, fam):
        m['family'] = int(f_)
    # 家族编号重排：成员数降序、再最高 log2 降序 → 1,2,3...
    order = sorted(set(int(x) for x in fam),
                   key=lambda f_: (-sum(1 for m in M if m['family'] == f_),
                                   -max(m['log2'] for m in M if m['family'] == f_)))
    remap = {f_: i + 1 for i, f_ in enumerate(order)}
    for m in M:
        m['family'] = remap[m['family']]
    n_fam = len(order)
    print('家族数 = %d（参考图 91，按本项目实得为准）' % n_fam)

    # ---- 聚类明细 ----
    pd.DataFrame([dict(sp=m['sp'], rank=m['rank'], consensus=m['consensus'],
                       log2=m['log2'], target_pct=m['target'], bg_pct=m['bg'],
                       family=m['family'], pfm_len=len(m['pfm'])) for m in M]
                 ).to_csv(os.path.join(OUTDIR, '图2_基序家族_聚类.tsv'), sep='\t',
                          index=False, encoding='utf-8-sig')

    # ---- family × material 矩阵 ----
    fams_ge3 = []
    mat_rows = []
    for f_ in sorted(set(m['family'] for m in M)):
        members = [m for m in M if m['family'] == f_]
        mats = sorted(set(m['sp'] for m in members), key=SP.index)
        if len(mats) >= 3:
            fams_ge3.append(f_)
        rep = max(members, key=lambda m: (m['log2'], m['target']))
        for sp in SP:
            sub = [m for m in members if m['sp'] == sp]
            if not sub:
                report, cons, l2, tp, bp = 'not_reported', '', np.nan, np.nan, np.nan
            else:
                pos = [m for m in sub if m['bg'] > 0]
                best = max(pos, key=lambda m: m['log2']) if pos else max(sub, key=lambda m: m['log2'])
                if not pos:
                    report = 'zero_bg'
                else:
                    report = 'ok'
                cons, l2, tp, bp = best['consensus'], best['log2'], best['target'], best['bg']
            mat_rows.append(dict(family=f_, rep_consensus=rep['consensus'], material=sp,
                                 consensus=cons, log2=l2, target_pct=tp, bg_pct=bp,
                                 n_members=len(members), report=report))
    pd.DataFrame(mat_rows).to_csv(os.path.join(OUTDIR, '图2_基序家族_矩阵.tsv'), sep='\t',
                                  index=False, encoding='utf-8-sig')
    print('≥3 材料的家族数 = %d（参考图 15）' % len(fams_ge3))

    # ---- 共享核心（面板 g）：找含 GC 型基序 GTAACAC 的家族，取 Gh/Ga/F1 ----
    target_fam = None
    for f_ in sorted(set(m['family'] for m in M)):
        members = [m for m in M if m['family'] == f_]
        if len(set(m['sp'] for m in members) & {'Gh', 'Ga', 'F1'}) >= 3:
            for m in members:
                if 'GTAACAC' in m['consensus'].replace('W', 'T').replace('V', 'G'):
                    target_fam = f_
                    break
        if target_fam:
            break
    if target_fam is None:      # 兜底：取 Gh/Ga/F1 共有且 log2 最高家族
        cand = [f_ for f_ in sorted(set(m['family'] for m in M))
                if len(set(m['sp'] for m in M if m['family'] == f_) & {'Gh', 'Ga', 'F1'}) >= 3]
        target_fam = max(cand, key=lambda f_: max(m['log2'] for m in M if m['family'] == f_)) if cand else None
    print('共享核心家族 = %s' % target_fam)

    core_records = []
    core_str = ''
    if target_fam is not None:
        members = [m for m in M if m['family'] == target_fam]
        trio = [m for m in members if m['sp'] in ('Gh', 'Ga', 'F1')] or members
        gh = [m for m in trio if m['sp'] == 'Gh']        # 以 Gh 方向为参照（对齐参考图：Gh/F1 正向、Ga 反向互补）
        rep = gh[0] if gh else max(trio, key=lambda m: m['log2'])
        # 核心 = 代表 PFM 中逐位 max prob ≥0.5 的最长连续块（≥6 列）
        mx = rep['pfm'].max(axis=1)
        runs, s = [], None
        for k, v in enumerate(mx):
            if v >= 0.5 and s is None:
                s = k
            elif v < 0.5 and s is not None:
                runs.append((s, k)); s = None
        if s is not None:
            runs.append((s, len(mx)))
        if runs:
            c0, c1 = max(runs, key=lambda r_: r_[1] - r_[0])
        else:
            c0, c1 = 0, len(mx)
        if c1 - c0 < MIN_OVERLAP:
            c0, c1 = 0, len(mx)
        core = rep['pfm'][c0:c1]
        core_str = consensus_from_core(core)
        for sp in ('Gh', 'Ga', 'F1'):
            sub = [m for m in members if m['sp'] == sp]
            if not sub:
                continue
            m = max(sub, key=lambda x: x['log2'])
            r, rev, d = best_alignment(rep['pfm'], m['pfm'])
            bb = rc_pfm(m['pfm']) if rev else m['pfm']
            for pos, col in enumerate(range(c0, c1), 1):
                j = col - d                       # bb 中的对应列
                if 0 <= j < len(bb):
                    probs = bb[j]
                else:
                    probs = np.full(4, np.nan)
                core_records.append(dict(material=sp, consensus=m['consensus'], log2=m['log2'],
                                         strand=('revcomp' if rev else 'forward'),
                                         core_pos=pos, base='ACGT',
                                         pA=probs[0], pC=probs[1], pG=probs[2], pT=probs[3],
                                         core_consensus=core_str, rep_consensus=rep['consensus']))
    pd.DataFrame(core_records).to_csv(os.path.join(OUTDIR, '图2_共享核心_PFM.tsv'), sep='\t',
                                      index=False, encoding='utf-8-sig')
    print('共享核心 = %s（%d 列）' % (core_str, len(core_str)))
    print('已写：%s' % OUTDIR)


if __name__ == '__main__':
    main()
