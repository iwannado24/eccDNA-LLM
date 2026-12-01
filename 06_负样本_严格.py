#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""负样本构建（严格版 · 任意长度；其余规则与 extract_negative.py 完全一致）：与正样本 1:1。
规则（见 负样本构建规则.md）：
  - 100% 非重复区 + GC 含量匹配正样本（±范围）；距正样本 ≥500bp；染色体分布与正样本一致；仅主染色体
  - --te 比例（测试集）：其余比例从 TE 注释（RepeatMasker/TE bed）采样作高难度诱饵，过滤含 N
非重复区判定：复用层2方法 —— 区间两侧翼 50bp bwa aln 回贴参考，MAPQ==0(非唯一) 视为重复区剔除。
注意：候选长度为 SEQLEN（-l SEQLEN，输出 seq[:SEQLEN]），由 --seq-len 指定，默认 600。

【2026-09-19 参数化】原文件把长度写死在模块常量里（600 / 512 / 400 三份副本）。
  本次改为 --seq-len（默认 600 = 加参数前的行为，逐字节一致），一份文件覆盖全部长度。
  同时把 /tmp/neg_*_600.* 等中间文件名改为按 SEQLEN 打标，避免不同长度互相覆盖。
【发布版】中间文件写入系统临时目录并按「长度 + 进程号」命名（并行/多用户互不覆写；不影响任何输出）。

【2026-09-16 修复记录 · 待转正】见 待定/负样本严格_修复说明_20260916.md：
  C1 语义错(主因)：原把 pos.bed 的 [s,e) 整个当「禁入区间」。但 [s,e) 是一个 eccDNA 的
     两个断点，e-s 是环的内部长度（实测最大 131 Mb），内部根本不是正样本；正样本序列只在
     两断点处各 SEQLEN/2 bp。实测按原语义连 Gh 都无解（可用候选 8,289 远小于需要的 68,625）
     —— 现有数据集能建出来全靠 C2 误放行，密度高的 AT 因此泄漏 11.70%。
     → 新增 expand_to_seq_intervals()，索引建在「正样本序列区间」上。
  C2 算法错：原只查起点数组的 idx-1..idx+1 三个区间，隐含假设正样本区间互不重叠；而序列
     区间大量重叠（rice chr1 实测放行 14,664 条、精确只放行 1 条，误放行 99.9%）。
     → 改用「起点数组 + 前缀最大终点(pme)」，与二轮金标准 06_负样本_GC含量.py 同款。
  D  候选池 seed 原用 hash(chrom)，而 CPython 的 hash(str) 按 PYTHONHASHSEED 每进程随机化
     → 同一命令两次运行抽到完全不同的候选（实测两个 seed 的 20 万候选逐条相同 = 0 条）。
     → 改用 zlib.crc32（跨进程/版本/平台稳定）。
  E  候选染色体范围原用 is_main_chrom 的名字黑名单，会把水稻 Syng_TIGR_* 等未定位 contig
     也算作主染色体，而正样本只有 chr1-12 → 负样本可能落在无任何正样本的 contig 上。
     → 改为「只从正样本所在的染色体抽」。
  ⚠️ 另：本文件原先未打 2026-09-15 的热循环性能补丁（O(n_pos)/候选，4,346× 慢），本次一并补齐。
用法（本文件是**参数化**的唯一版本，取代了按长度物化的 extract_negative_{200,400,600,len}.py；
      后四者已于 2026-09-21 归档）:
  python 06_负样本_严格.py --name arab --ref ref.fa --seq-len 600 \
      --bed 01_raw_bed/arab/SRRxxx.bed [...] \
      --out 03_negative_fa/arab/arab_neg.fa \
      [--te 0.3 --te-bed 00_genome/arab/TAIR10_TE.bed]
"""
import argparse
import bisect
import os
import random
import shutil
import subprocess
import sys
import tempfile
import zlib

import os as _os
NEG_ROUNDS = int(_os.environ.get("NEG_ROUNDS", "8"))
NEG_MULT = int(_os.environ.get("NEG_MULT", "8"))
from collections import defaultdict

FLANK = 50          # 非重复区判定侧翼
MIN_DIST = 500      # 与正样本最小距离
SEQLEN = 600        # 负样本序列长度（默认值；可由 --seq-len 覆盖，见 main()）
def find_tool(name):
    """可执行文件查找（发布版：不写死服务器绝对路径）。
    ① 环境变量 <NAME 大写>（如 SAMTOOLS / BWA / BEDTOOLS）显式指定；② PATH（激活 eccdna_shortread 环境即可）。"""
    p = os.environ.get(name.upper())
    if p:
        return p
    w = shutil.which(name)
    if not w:
        raise RuntimeError("找不到可执行文件 %s：请激活 eccdna_shortread 环境，或设环境变量 %s=/path/to/%s"
                           % (name, name.upper(), name))
    return w


BWA = find_tool("bwa")
SAM = find_tool("samtools")
BEDTOOLS = find_tool("bedtools")


def is_main_chrom(name):
    low = name.lower()
    for k in ("contig", "scaffold", "random", "pt", "mt", "un"):
        if k in low:
            return False
    return True


def read_pos(beds):
    """读取正样本 bed（可多个），返回 (loci_list, pos_by_chrom, gc_list, sizes)"""
    loci = []           # (chrom, start, end)
    pos_by_chrom = defaultdict(list)
    gc_list = []
    for b in beds:
        with open(b) as f:
            for line in f:
                line = line.rstrip("\n")
                if not line or line.startswith("#"):
                    continue
                p = line.split("\t")
                if len(p) < 3:
                    continue
                try:
                    s, e = int(p[1]), int(p[2])
                except ValueError:
                    continue
                chrom = p[0]
                if not is_main_chrom(chrom):
                    continue
                loci.append((chrom, s, e))
                pos_by_chrom[chrom].append((s, e))
    for c in pos_by_chrom:
        pos_by_chrom[c].sort()
    return loci, pos_by_chrom


def gc(seq):
    seq = seq.upper()
    n = len(seq)
    if n == 0:
        return 0.0
    return (seq.count("G") + seq.count("C")) / n * 100.0


def make_sizes(ref):
    """从 .fai 生成 sizes 文件（主染色体），返回 {chrom: length}"""
    sizes = {}
    with open(ref + ".fai") as f:
        for line in f:
            p = line.split("\t")
            if is_main_chrom(p[0]):
                sizes[p[0]] = int(p[1])
    return sizes


def random_candidates(sizes, n, seed=42):
    """bedtools random 全基因组生成 n 个 SEQLEN(400)bp 候选，返回 [(chrom,start,end)]"""
    sizef = os.path.join(tempfile.gettempdir(), "neg_genome_%d_%d.sizes" % (SEQLEN, os.getpid()))
    with open(sizef, "w") as f:
        for c, l in sizes.items():
            f.write("%s\t%d\n" % (c, l))
    out = os.path.join(tempfile.gettempdir(), "neg_candidates_%d_%d.bed" % (SEQLEN, os.getpid()))
    subprocess.run([BEDTOOLS, "random", "-l", str(SEQLEN), "-n", str(n), "-g", sizef, "-seed", str(seed)],
                   stdout=open(out, "w"), stderr=subprocess.DEVNULL, check=True)
    cand = []
    with open(out) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 3:
                continue
            try:
                cand.append((p[0], int(p[1]), int(p[2])))
            except ValueError:
                continue
    return cand


def expand_to_seq_intervals(pos_by_chrom, flank):
    """把位点区间 {chrom: [(s,e)]} 换成**正样本序列区间** {chrom: [(a,b)]}。

    [2026-09-16 修复 C1·语义] ⭐核心。位点 bed 的 [s,e) 是一个 eccDNA 的**两个断点**，
    e-s 是环的**内部长度**（实测可达整条染色体，最大 131 Mb），内部根本不是正样本。
    正样本序列只在这两个断点处各 flank bp：
        左翼 [s-flank, s)   +   右翼 (e, e+flank]
    所以「距正样本 ≥MIN_DIST」的禁入区应当是这两段各外扩 MIN_DIST，而不是整个 [s,e)。

    实测（各物种 train；①=原语义 [s,e)、②=本修复 正样本序列）：
         │  ①覆盖率 / 可用候选     │  ②覆盖率 / 可用候选     │ 需要条数
      Gh │ 99.17%  /      8,289    │  2.41%  /    920,655    │   68,625
      Ga │ 99.94%  /        346    │  4.79%  /    545,247    │   89,492
      F1 │ 99.69%  /      2,883    │  3.32%  /    849,462    │   89,791
      AT │ 99.89%  /         27    │ 37.58%  /      9,863    │   65,660
    **按原语义连 Gh 都无解** —— 现有数据集能建出来全靠旧 min_dist_to_pos 的近似算法误放行；
    密度高的 AT 因此泄漏 11.70%。
    """
    out = defaultdict(list)
    for c, L in pos_by_chrom.items():
        for s, e in L:
            out[c].append((max(0, s - flank), s))
            out[c].append((e, e + flank))
    for c in out:
        out[c].sort()
    return out


def build_pos_index(pos_by_chrom):
    """把区间集转成 {chrom: (starts, pme)} 索引，建一次复用。

    starts = 各区间起点（升序）；pme = 各位置的**前缀最大终点**。
    pme 是判断「区间是否互相重叠」的关键——只用 starts 做二分是不够的。
    """
    idx = {}
    for c, L in pos_by_chrom.items():
        L = sorted(L)
        starts = [x[0] for x in L]
        pme, m = [], -1
        for _, e in L:
            m = max(m, e)
            pme.append(m)
        idx[c] = (starts, pme)
    return idx


def min_dist_to_pos(s, e, starts, pme):
    """候选 [s,e) 与区间集的最小距离(bp)；0 = 与任一区间重叠/相触。

    [2026-09-16 修复 C2] 原实现只查 starts 的 idx-1..idx+1 三个区间，隐含假设
    「区间互不重叠」。而正样本序列区间大量重叠 → 假设不成立。实测 rice chr1：
    原实现放行 14,664 条候选，精确算法只放行 1 条（误放行 99.9%）。
    改用「起点数组 + 前缀最大终点(pme)」，与金标准 06_负样本_GC含量.py 同款，
    重叠加安全、O(log n)。

    [2026-09-15 修复·性能] pos_starts 由调用方预建，不在热循环里重建列表。
    """
    if not starts:
        return 999999999
    j0 = bisect.bisect_left(starts, e) - 1
    if j0 >= 0 and pme[j0] > s:          # 存在 start<e 且 end>s 的区间 → 重叠
        return 0
    best = 999999999
    i = bisect.bisect_right(starts, s) - 1
    if i >= 0:
        best = min(best, s - pme[i])      # 左侧最近
    j1 = bisect.bisect_left(starts, e)
    if j1 < len(starts):
        best = min(best, starts[j1] - e)  # 右侧最近
    return best


def chrom_seed(chrom, salt=0):
    """按染色体名生成**确定性** seed。

    [2026-09-16 修复 D] 原写法 seed=42+rounds+hash(chrom)%1000 用了 CPython 的
    hash(str)，它按 PYTHONHASHSEED 每进程随机化 → 同一命令两次运行会抽到完全不同的
    候选池（实测两个 seed 的 20 万候选逐条相同 = 0 条），负样本因此不可复现。
    改用 zlib.crc32：跨进程、跨 Python 版本、跨平台稳定。
    """
    return 42 + salt * 1000 + (zlib.crc32(chrom.encode()) % 1000)


def extract_seqs(ref, regions):
    """samtools faidx 提取区间序列。regions: [(chrom, s, e)] -> [seq]"""
    res = [None] * len(regions)
    for i in range(0, len(regions), 1200):
        batch = regions[i:i + 1200]
        regs = ["%s:%d-%d" % (c, s + 1, e) for c, s, e in batch]
        proc = subprocess.run([SAM, "faidx", ref] + regs, capture_output=True, text=True)
        lines = proc.stdout.split("\n")
        j = 0
        seqs = []
        while j < len(lines):
            if lines[j].startswith(">"):
                buf = []
                k = j + 1
                while k < len(lines) and not lines[k].startswith(">"):
                    buf.append(lines[k].strip())
                    k += 1
                seqs.append("".join(buf))
                j = k
            else:
                j += 1
        for k, seq in enumerate(seqs):
            res[i + k] = seq
    return res


def mark_repeat(ref, regions):
    """50bp 侧翼 bwa aln 回贴，MAPQ==0 -> 重复。返回 [bool(重复)]"""
    fa = os.path.join(tempfile.gettempdir(), "neg_flanks_%d_%d.fa" % (SEQLEN, os.getpid()))
    reqs = []   # (idx, side, chrom, s1, e1) 1-based
    for idx, (chrom, s, e) in enumerate(regions):
        if s >= FLANK:
            reqs.append((idx, "L", chrom, s - FLANK + 1, s))
        reqs.append((idx, "R", chrom, e + 1, e + FLANK))
    seqs = []
    for i in range(0, len(reqs), 1200):
        regs = ["%s:%d-%d" % (c, a, b) for _, _, c, a, b in reqs[i:i + 1200]]
        proc = subprocess.run([SAM, "faidx", ref] + regs, capture_output=True, text=True)
        lines = proc.stdout.split("\n")
        j = 0
        while j < len(lines):
            if lines[j].startswith(">"):
                buf = []
                k = j + 1
                while k < len(lines) and not lines[k].startswith(">"):
                    buf.append(lines[k].strip())
                    k += 1
                seqs.append("".join(buf))
                j = k
            else:
                j += 1
    with open(fa, "w") as f:
        for (idx, side, chrom, a, b), seq in zip(reqs, seqs):
            f.write(">%s%d\n%s\n" % (side, idx, seq))
    sai = os.path.join(tempfile.gettempdir(), "neg_flanks_%d_%d.sai" % (SEQLEN, os.getpid()))
    sam = os.path.join(tempfile.gettempdir(), "neg_flanks_%d_%d.sam" % (SEQLEN, os.getpid()))
    with open(sai, "w") as fo:
        subprocess.run([BWA, "aln", "-t", "8", "-k", "15", ref, fa],
                       stdout=fo, stderr=subprocess.DEVNULL)
    with open(sam, "w") as fo:
        subprocess.run([BWA, "samse", ref, sai, fa], stdout=fo, stderr=subprocess.DEVNULL)
    rep = defaultdict(dict)
    with open(sam) as f:
        for line in f:
            if line.startswith("@"):
                continue
            p = line.split("\t")
            if len(p) < 5:
                continue
            name = p[0]
            if len(name) < 2 or name[0] not in ("L", "R"):
                continue
            try:
                ridx = int(name[1:])
                mapq = int(p[4])
            except (ValueError, IndexError):
                continue
            rep[ridx][name[0]] = (mapq == 0)
    # 注：取不到 SAM 记录时返回 None（falsy）→ 按**非重复**保留（宽松口径）。
    # 这与服务器版 extract_negative_{512,600}.py 同款，保持数据可比。
    # 金标准存档版写的是 d.get("L", True) or d.get("R", True)（未知=重复的保守口径），
    # 但那版 header 写成 ">%s" % (chrom:start-end)，与下面的 name[0] in ("L","R")
    # 过滤器不匹配 → rep 恒为空 → 每个候选都被判重复区，功能上是坏的（且无调用方）。
    return [rep.get(idx, {}).get("L") or rep.get(idx, {}).get("R") for idx in range(len(regions))]


def main():
    global SEQLEN          # 必须在函数内任何 SEQLEN 读取之前声明
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--seq-len", type=int, default=None,
                    help="负样本序列长度（bp）；默认沿用模块常量 %d（=加参数前的行为）" % SEQLEN)
    ap.add_argument("--bed", action="append", required=True)
    ap.add_argument("--pos-fa", action="append", required=True, help="正样本 fasta（一个或多个，用于 GC 范围）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--te", type=float, default=0.0, help="TE 诱饵比例（如 0.3）")
    ap.add_argument("--te-bed", default=None)
    ap.add_argument("--te-only", action="store_true", help="只生成 TE 诱饵（跳过非重复区部分）")
    args = ap.parse_args()
    # [2026-09-19] --seq-len 覆盖模块常量；不传时行为与加参数前逐字节一致
    if args.seq_len:
        SEQLEN = args.seq_len
    print("负样本序列长度 SEQLEN=%d" % SEQLEN, flush=True)
    random.seed(42)

    loci, pos_by_chrom = read_pos(args.bed)
    # [2026-09-16 修复 C1] 索引建在**正样本序列区间**上，不是整个 [s,e)
    pos_idx = build_pos_index(expand_to_seq_intervals(pos_by_chrom, SEQLEN // 2))
    total_pos = len(loci)
    print("正样本(主染色体): %d" % total_pos)
    sizes = make_sizes(args.ref)
    # [2026-09-16 修复 E] 候选只从「正样本所在染色体」抽，保证正负样本的基因组范围一致。
    # 原写法依赖 is_main_chrom 的名字黑名单，对水稻会把 Syng_TIGR_* 等未定位 contig 算进来，
    # 而正样本只有 chr1-12 → TE 诱饵可能落在没有任何正样本的 contig 上。
    sizes = {c: L for c, L in sizes.items() if c in pos_by_chrom}
    print("主染色体: %s" % ",".join(sizes.keys()))

    # 正样本 GC 范围（从正样本 fasta 计算）
    pos_gc = []
    for fa in args.pos_fa:
        with open(fa) as f:
            seq = []
            for line in f:
                if line.startswith(">"):
                    if seq:
                        pos_gc.append(gc("".join(seq)))
                        seq = []
                else:
                    seq.append(line.strip())
            if seq:
                pos_gc.append(gc("".join(seq)))
    gc_min, gc_max = min(pos_gc), max(pos_gc)
    print("正样本 GC 范围(%dbp): %.1f%% ~ %.1f%% (n=%d)" % (SEQLEN, gc_min, gc_max, len(pos_gc)))

    # 染色体分层目标（按正样本分布）
    n_neg_total = total_pos
    n_main = int(round(n_neg_total * (1 - args.te)))
    n_te = n_neg_total - n_main
    chrom_count = defaultdict(int)
    for c, s, e in loci:
        chrom_count[c] += 1
    target_per_chrom = {}
    for c, n in chrom_count.items():
        target_per_chrom[c] = max(1, int(round(n_main * n / total_pos)))

    # ---- 非重复区负样本（逐染色体）----
    selected = []   # (chrom, s, e, seq)
    if not args.te_only:
        for chrom, target in target_per_chrom.items():
            got = 0
            rounds = 0
            cand_pool = []
            while got < target and rounds < NEG_ROUNDS:
                rounds += 1
                if not cand_pool:
                    cand_pool = random_candidates(sizes, max(n_main * NEG_MULT, 20000), seed=chrom_seed(chrom, rounds))
                    cand_pool = [x for x in cand_pool if x[0] == chrom]
                batch = []
                for c, s, e in cand_pool:
                    if got >= target:
                        break
                    if min_dist_to_pos(s, e, *pos_idx.get(chrom, ((), ()))) >= MIN_DIST:
                        batch.append((c, s, e))
                seqs = extract_seqs(args.ref, batch)
                reps = mark_repeat(args.ref, batch)
                pool = []
                for (c, s, e), seq, isrep in zip(batch, seqs, reps):
                    if seq is None or len(seq) < SEQLEN or "N" in seq:
                        continue
                    if isrep:
                        continue  # 重复区剔除
                    g = gc(seq)
                    if g < gc_min - 1 or g > gc_max + 1:
                        continue
                    pool.append((c, s, e, seq))
                for item in pool:
                    if got >= target:
                        break
                    selected.append(item)
                    got += 1
                cand_pool = []
            print("  chr %s: 负样本 %d/%d" % (chrom, got, target))
        print("非重复区负样本: %d (目标 %d)" % (len(selected), n_main))
    else:
        print("TE-only 模式，跳过非重复区部分")

    # ---- TE 诱饵负样本（可选）----
    # [2026-09-19 修复] 原实现只生成**一次**候选池 max(n_te*20, 50000)，命中不够就算了 →
    #   长序列 + 紧净空时（实测 At L=4096：非重复区 5521/5520 达标，TE 只到 2207/2366）会
    #   静默少给负样本 → 正负不再 1:1 → 数据集报废。
    #   改为按需**重试**：每轮换 seed、池子 ×4，直到补齐或达 8 轮上限。
    #   ⚠️ 第 1 轮与修复前逐字节等价（seed 仍为 99、池仍为 max(n_te*20,50000)、只 shuffle 一次，
    #      故后续 random.shuffle(all_neg) 的随机流不变）→ 能建成的数据集产物不变。
    te_selected = []
    if args.te and args.te_bed:
        seen = set()
        mult, attempt = 20, 0
        while len(te_selected) < n_te and attempt < 8:
            attempt += 1
            cand = random_candidates(sizes, max(n_te * mult, 50000), seed=98 + attempt)
            candbed = os.path.join(tempfile.gettempdir(), "te_cand_%d_%d.bed" % (SEQLEN, os.getpid()))
            with open(candbed, "w") as f:
                for c, s, e in cand:
                    f.write("%s\t%d\t%d\n" % (c, s, e))
            tebed = os.path.join(tempfile.gettempdir(), "te_hit_%d_%d.bed" % (SEQLEN, os.getpid()))
            subprocess.run([BEDTOOLS, "intersect", "-a", candbed, "-b", args.te_bed, "-u"],
                           stdout=open(tebed, "w"), stderr=subprocess.DEVNULL)
            hits = []
            with open(tebed) as f:
                for line in f:
                    p = line.split("\t")
                    hits.append((p[0], int(p[1]), int(p[2])))
            random.shuffle(hits)
            for c, s, e in hits:
                if len(te_selected) >= n_te:
                    break
                if c not in sizes or (c, s, e) in seen:
                    continue
                seen.add((c, s, e))
                if min_dist_to_pos(s, e, *pos_idx.get(c, ((), ()))) < MIN_DIST:
                    continue
                seq = extract_seqs(args.ref, [(c, s, e)])[0]
                if seq is None or "N" in seq or len(seq) < SEQLEN:
                    continue
                te_selected.append((c, s, e, seq))
            if len(te_selected) < n_te:
                print("  TE 第 %d 轮未补齐（%d/%d，池 %d），扩池重试"
                      % (attempt, len(te_selected), n_te, max(n_te * mult, 50000)))
            mult *= 4
        print("TE 诱饵负样本: %d (目标 %d)" % (len(te_selected), n_te))

    # ---- 合并输出 ----
    all_neg = selected + te_selected
    random.shuffle(all_neg)
    with open(args.out, "w") as fo:
        for i, (c, s, e, seq) in enumerate(all_neg):
            fo.write(">%s_neg%d_%s:%s-%d-%d\n%s\n" % (args.name, i, args.name, c, s, e, seq[:SEQLEN]))
    print("总计负样本: %d (目标 %d) -> %s" % (len(all_neg), n_neg_total, args.out))


if __name__ == "__main__":
    main()
