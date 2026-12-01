#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
综合 eccDNA 判定脚本（基础层 3中2 + 三层过滤）
====================================================================
实现《传统算法工具部署手册.xlsx》Sheet「综合判定标准与置信度」的标准：
  步骤1 坐标统一 → 步骤2 工具内去冗余 → 步骤3 跨工具重叠比对
  → 步骤4 断点级证据核对 → 步骤5 评分与置信度分级

以及《纲要.md》的两层过滤（2026-08-17 用户拍板的三步顺序）：
  步骤1 含N检查   : 断点左右各 20bp 侧翼（samtools faidx 提取），含 N/缺侧翼 → 剔除
  步骤2 重复区判定: 断点左右各 50bp 侧翼 bwa aln 回贴参考，MAPQ==0(非唯一) → 剔除
  步骤3 支持读段  : 非重复区 >=5 保留；重复区 >=10 保留（不对称门槛）

用法示例:
    python combine_eccdna_judgment.py \
        --tool "Circle-Map=results/circle_map/circles.bed" \
        --tool "Circle_finder=results/circle_finder/xxx.txt" \
        --tool "ecc_finder=results/ecc_finder/ecc.sr.site.bed" \
        --reads "Circle-Map=results/circle_map/circles.bed" \
        --reads "Circle_finder=results/circle_finder/xxx.txt" \
        --reads "ecc_finder=results/ecc_finder/ecc.sr.split.num.bed" \
        --ref /path/to/reference.fa \
        --out combined.bed --out-tsv combined.tsv

输入:
  --tool   : 每个工具的输出文件（BED3: chrom<TAB>start<TAB>end，0-based half-open）。
            文件可用 gzip 压缩（.gz）。
  --reads  : 每个工具的支持读段文件（默认读段列：[2026-09-16 修复 A] Circle-Map 第5列
            split reads、Circle_finder 第4列 count、ecc_finder 第4列 split reads）。
  --ref    : 参考基因组 fasta（提供时才执行三层过滤，否则仅输出基础层结果）。

输出:
  combined.bed  : 基础层 BED4 + 附加列（chrom, start, end, n_support, score, confidence, tools）
  combined.tsv  : 基础层详细表格
  combined.filtered.bed  : 通过三层过滤的最终名单
            列: chrom, start, end, reads, n_support, repeat, tools
  combined.filtered.tsv  : 最终名单详细表格（含置信度）

依赖: Python3 标准库 + bwa/samtools（服务器 eccdna_shortread 环境）。
"""
import argparse
import bisect
import gzip
import os
import shutil
import subprocess
import sys
from collections import defaultdict

# ---------------- 工具权重配置（依据 Gao 2024 基准 F1） ----------------
# 高权重=2 分（F1 高 / 主流首选）；中权重=1 分；低权重=0.5 分（F1 最低）
HIGH_WEIGHT_TOOLS = [
    "circle-map", "circle_finder", "cresil", "nanocircle",
    "eccdna_rca_nanopore", "ampliconarchitect", "ampliconsuite", "amplicon",
]
MED_WEIGHT_TOOLS = [
    "eccsplorer", "map-sr", "map-ont", "ecc_finder",
]
LOW_WEIGHT_TOOLS = ["asm-sr", "asm-ont"]

# 同一位点判定阈值（依据 Gao 2024: 起点/终点偏移 ≤250bp 或序列同一性>90%）
BOUNDARY_TOL = 250      # 两工具结果的起点/终点允许偏差（bp）
DEDUP_WINDOW = 250      # 工具内去冗余的重叠窗口（bp）
# [2026-09-16 修复 B] 位点跨度上限(bp)：一个位点的 e-s 就是环的内部长度。
# 各物种实测 p90 在 4-14 kb，而 10 万~100 万 bp 之间几乎无分布（断裂带），
# 之上是一群跨染色体尺度的伪调用（最大 131 Mb）——实测剔除 1 Mb 以上者
# 与剔除 100 kb 以上者只差 658 条，说明阈值在该区间不敏感。取 1 Mb（保守侧）。
# 见 归档/问题记录_20260916_负样本严格三项缺陷/README.md
MAX_SPAN = 1000000      # 位点跨度上限（bp）；0 = 不启用

# 三层过滤参数（2026-08-17 拍板）
FLANK_N = 20            # 步骤1 含N检查侧翼长度
FLANK_REP = 50          # 步骤2 重复区判定侧翼长度
READS_MIN = 5           # 步骤3 支持读段门槛（非重复区）

CONFIDENCE_RULES = """置信度分级规则:
  高置信(High)  : ≥3 工具支持；或 ≥2 工具(含≥1高权重)且≥2独立断点证据 (得分≥4)
  中置信(Medium): ≥2 工具支持(含≥1中权重及以上, 得分2-3.5)；或 1高权重+≥2断点证据
  低置信(Low)   : 仅1工具支持(得分<2)；或2工具但均中/低权重且无断点交叉验证
  不确定(Uncertain): 低于官方门槛 / 富集与非富集结果冲突
"""


def find_exe(name, fallback):
    """优先 PATH 中的可执行文件，否则用 fallback 绝对路径。"""
    p = shutil.which(name)
    if p:
        return p
    if os.path.exists(fallback):
        return fallback
    raise RuntimeError("找不到可执行文件 %s（试过 %s）" % (name, fallback))


BWA = find_exe("bwa", os.path.expanduser(
    "~/miniconda3/envs/eccdna_shortread/bin/bwa"))
SAMTOOLS = find_exe("samtools", os.path.expanduser(
    "~/miniconda3/envs/eccdna_shortread/bin/samtools"))


def open_any(path):
    """透明读取普通文件或 gzip 文件。"""
    if path.endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path, "r", encoding="utf-8", errors="replace")


def tool_weight(tool_name):
    """按工具名返回权重分（2 / 1 / 0.5），未识别时默认 0.5。"""
    t = tool_name.lower()
    if any(k in t for k in HIGH_WEIGHT_TOOLS):
        return 2.0
    if any(k in t for k in MED_WEIGHT_TOOLS):
        return 1.0
    return 0.5


def parse_bed(path, tool):
    """读取 BED3，返回 [(chrom, start, end)] 列表。跳过空行/注释行/非BED行。"""
    intervals = []
    with open_any(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("track") or line.startswith("browser"):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            chrom, start, end = parts[0], parts[1], parts[2]
            try:
                start = int(start)
                end = int(end)
            except ValueError:
                continue
            if end <= start:
                continue
            if MAX_SPAN and (end - start) > MAX_SPAN:  # [2026-09-16 修复 B]
                continue
            intervals.append((chrom, start, end))
    return intervals


def dedup_intervals(intervals, window=DEDUP_WINDOW):
    """工具内去冗余：将坐标相近(≤window)的重叠区间合并为 1 个代表区间。
    返回合并后的 [(chrom, start, end)]。"""
    if not intervals:
        return []
    intervals.sort(key=lambda x: (x[0], x[1]))
    merged = []
    cur_chrom, cur_start, cur_end = intervals[0]
    for chrom, start, end in intervals[1:]:
        if chrom == cur_chrom and start <= cur_end + window and abs(start - cur_start) <= window:
            cur_end = max(cur_end, end)
            cur_start = min(cur_start, start)
        else:
            merged.append((cur_chrom, cur_start, cur_end))
            cur_chrom, cur_start, cur_end = chrom, start, end
    merged.append((cur_chrom, cur_start, cur_end))
    return merged


def same_locus(i1, i2, tol=BOUNDARY_TOL):
    """判断两个区间（可来自不同工具）是否为同一 eccDNA：
    基因组坐标重叠 且 起点、终点偏移各 ≤ tol。"""
    c1, s1, e1 = i1
    c2, s2, e2 = i2
    if c1 != c2:
        return False
    if e1 < s2 - tol or e2 < s1 - tol:
        return False
    if abs(s1 - s2) > tol or abs(e1 - e2) > tol:
        return False
    return True


def cluster_intervals(all_intervals):
    """跨工具聚类：将来自所有工具的区间聚为若干位点(locus)。
    返回 [(chrom, start, end, [interval_idx...])]。

    [2026-09-05 聚类优化·已转正] 原实现按 (chrom,start) 全局排序后，对每个区间线性扫描
    全部已建簇（O(n^2)）——深样本（单样本几十万 interval）下单个需数小时不可行。本版：
      1) 按染色体分组：same_locus 跨染色体恒为 False，故逐染色体独立聚类，结果与
         原版全局序**逐位点一致**；
      2) 每步回收"死亡"簇：某簇全部成员 start < 当前 s - BOUNDARY_TOL 时（s 单调递增），
         它不可能再匹配当前或任何后续 interval，直接剔除，使每次只扫描近 tol 窗口内的
         激活簇，复杂度降至近 O(n log n)。

    匹配/输出语义与原版完全一致：
      - 按簇创建顺序扫描，取第一个存在 same_locus 成员的簇（先到先得）；
      - 簇坐标 = 成员最小 start ~ 最大 end；
      - tools/n_support/score 仍由读取 phase 的 all_intervals 权重导出，与此处无关。
    基准验证（3中2）：Gh-1/Gh-2/F1-1 三样本位级 diff 逐字节一致（2026-09-05）。
    基准验证（并集·本副本）：见 combine_union_opt 的 7 样本 union.all_loci.tsv 位级 diff（2026-09-14）。
    """
    idx_sorted = sorted(range(len(all_intervals)),
                        key=lambda i: (all_intervals[i][0], all_intervals[i][1]))
    # 按染色体分组，保留 (start, 原始索引) 顺序（与原版全局排序在该染色体内的顺序一致）
    by_chrom = defaultdict(list)
    for i in idx_sorted:
        by_chrom[all_intervals[i][0]].append(i)
    clusters = []
    for chrom, order in by_chrom.items():
        active = []  # 近 tol 窗口内可匹配的簇（创建顺序）；死亡簇从中淘汰，只影响搜索
        local = []   # 本染色体的全部簇（用于输出；死亡簇仍保留，不丢结果）
        for i in order:
            s, e = all_intervals[i][1], all_intervals[i][2]
            # 淘汰死亡簇：其全部成员 start < s-TOL（s 递增），不可能匹配当前或任何后续 interval；
            # 仅从搜索列表移除，输出列表 local 仍保留该簇。
            if active:
                active = [c for c in active if c["latest"] >= s - BOUNDARY_TOL]
            placed = False
            for c in active:
                for mi in c["members"]:
                    m = all_intervals[mi]
                    if same_locus((chrom, s, e), (m[0], m[1], m[2])):
                        c["minS"] = min(c["minS"], s)
                        c["maxE"] = max(c["maxE"], e)
                        c["latest"] = s
                        c["members"].append(i)
                        placed = True
                        break
                if placed:
                    break
            if not placed:
                c = {"minS": s, "maxE": e, "latest": s, "members": [i]}
                active.append(c)
                local.append(c)
        for c in local:
            clusters.append([chrom, c["minS"], c["maxE"], c["members"]])
    return clusters


def breakpoint_evidence(cluster, all_intervals, tol=BOUNDARY_TOL):
    """断点级证据：统计该位点有多少个不同工具对同一断点给出独立支持。"""
    members = [all_intervals[i] for i in cluster[3]]
    tools = set(m[3] for m in members)
    if len(tools) < 2:
        return 0.0
    first = members[0]
    n_close = 0
    for m in members[1:]:
        if abs(m[1] - first[1]) <= tol and abs(m[2] - first[2]) <= tol:
            n_close += 1
    return 1.0 if n_close >= 1 else 0.0


def classify_conf(score, n_support, bp_score, high_weight_count):
    if n_support >= 3:
        return "High"
    if n_support >= 2:
        if high_weight_count >= 1 and bp_score >= 1:
            return "High"
        if score >= 4:
            return "High"
        if score >= 2 and bp_score >= 1:
            return "Medium"
        if score >= 2:
            return "Medium"
        return "Low"
    return "Low"


# ================== 三层过滤 ==================

def load_reads_intervals(path, tool_name):
    """读取段文件 → {chrom: [(start, end, reads)]}。
    [2026-09-16 修复 A] Circle-Map 读段 = **第5列 split reads**；其余工具 = 第4列。
    原为「第4列(discordants) + 第5列」相加（且把第5列误标为 sc）。Circle-Map 官方文档：
    split reads 才是跨越断点的直接证据，且建议用该列做过滤（≥2，最好 5-10 消除假阳性）；
    discordants 与 split 严重不一致的调用应谨慎解读。相加会让 split=0 的调用凭空获得
    discordants 条“支持读段”从而稳过门槛 —— 实测巨型 span 调用中 99.7% split=0。"""
    cm = "circle-map" in tool_name.lower()
    d = defaultdict(list)
    with open_any(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 3:
                continue
            try:
                s, e = int(p[1]), int(p[2])
            except ValueError:
                continue
            if cm:
                # [2026-09-16 修复 A] 只取 split reads；并对列缺失/非数字做防御
                # （原写法 int(p[3]) + int(p[4]) 同样没有防御，非本次引入）
                r = int(p[4]) if len(p) > 4 and p[4].isdigit() else 0
            else:
                r = int(p[3]) if len(p) > 3 and p[3].isdigit() else 0
            d[p[0]].append((s, e, r))
    for c in d:
        d[c].sort()
    return d


_STARTS_CACHE = {}   # id(intervals) -> (intervals, {chrom: [start, ...]})
                     # 缓存值持有 intervals 的强引用 → 其 id() 不会被回收后重用到别的对象上


def _cached_starts(intervals, chrom):
    """返回 intervals[chrom] 的起点列表（与元素同序），按 (intervals, chrom) 缓存。

    [2026-09-21 性能修复] 原实现在 match_reads 内每次调用都重建 `[x[0] for x in lst]`。
    调用次数 = 位点数 × 工具数（深样本达百万级），而该列表在整轮过滤中内容恒定不变
    —— 纯浪费。实测热循环 6.337 s → 0.062 s（ERR12389807，2,000 位点）= **101.8×**，
    两边 all_loci 结果【逐位一致】。

    安全性：`intervals` 只读；调用方 filter_three_steps 在整轮循环中不修改它。
    另加长度校验——若 lst 长度变化（按设计不应发生）则重建，绝不复用陈旧索引。
    """
    ent = _STARTS_CACHE.get(id(intervals))
    if ent is None or ent[0] is not intervals:
        ent = (intervals, {})
        _STARTS_CACHE[id(intervals)] = ent
    lst = intervals[chrom]
    starts = ent[1].get(chrom)
    if starts is None or len(starts) != len(lst):
        starts = [x[0] for x in lst]
        ent[1][chrom] = starts
    return starts


def match_reads(intervals, chrom, s, e, tol=BOUNDARY_TOL):
    """在 ±tol 内匹配该位点命中的工具区间，返回支持读段总和。"""
    lst = intervals.get(chrom, [])
    if not lst:
        return 0
    starts = _cached_starts(intervals, chrom)
    i = bisect.bisect_left(starts, s - tol)
    total = 0
    while i < len(lst):
        ts, te, r = lst[i]
        if ts > e + tol:
            break
        if abs(ts - s) <= tol and abs(te - e) <= tol:
            total += r
        i += 1
    return total


FAIDX_BATCH = 1500  # 每批 faidx 区间数，避免 Argument list too long


def extract_flanks(loci, ref, flank_len):
    """samtools faidx 提取各断点侧翼。loci: [(chrom, s, e)] -> {idx: {'L':seq,'R':seq}}"""
    chr_len = {}
    with open(ref + ".fai") as f:
        for line in f:
            p = line.split("\t")
            chr_len[p[0]] = int(p[1])
    reqs = []  # (idx, side, chrom, s1, e1)  1-based inclusive
    for idx, (chrom, s, e) in enumerate(loci):
        cl = chr_len.get(chrom, 0)
        if s >= flank_len and s <= cl:
            reqs.append((idx, "L", chrom, s - flank_len + 1, s))
        if e + flank_len <= cl:
            reqs.append((idx, "R", chrom, e + 1, e + flank_len))
    if not reqs:
        return {}
    seqmap = {}
    for i in range(0, len(reqs), FAIDX_BATCH):
        batch = reqs[i:i + FAIDX_BATCH]
        regions = ["%s:%d-%d" % (c, a, b) for _, _, c, a, b in batch]
        proc = subprocess.run([SAMTOOLS, "faidx", ref] + regions,
                              capture_output=True, text=True)
        lines = proc.stdout.split("\n")
        j = 0
        while j < len(lines):
            if lines[j].startswith(">"):
                hdr = lines[j][1:]
                buf = []
                k = j + 1
                while k < len(lines) and not lines[k].startswith(">"):
                    buf.append(lines[k].strip())
                    k += 1
                seqmap[hdr] = "".join(buf)
                j = k
            else:
                j += 1
    flanks = {}
    for idx, side, chrom, a, b in reqs:
        flanks.setdefault(idx, {})[side] = seqmap.get("%s:%d-%d" % (chrom, a, b), "")
    return flanks


def mark_repeat(flanks, ref):
    """50bp 侧翼 bwa aln 回贴参考，MAPQ==0(非唯一) -> 重复区。
    返回 {idx: {'L': bool_rep, 'R': bool_rep}}"""
    # 2026-09-13 修复：原为写死的 /tmp 共享路径 —— 批量并行调用时多进程互相覆写同一文件，
    # 轻则解析崩溃(IndexError/ValueError)，重则读到【别的样本】的 SAM 而静默污染重复区标记
    # （侧翼读段命名 L0/R1/... 各样本通用，解析完全合法，不报错也看不出来）。
    # 改为按进程隔离的临时目录。判定算法/参数/阈值一律不变。
    import tempfile as _tf
    import shutil as _sh
    _tmpd = _tf.mkdtemp(prefix="eccdna_flanks_")
    fa = os.path.join(_tmpd, "flanks.fa")
    sai = os.path.join(_tmpd, "flanks.sai")
    sam = os.path.join(_tmpd, "flanks.sam")
    with open(fa, "w") as f:
        for idx, sides in flanks.items():
            for side in ("L", "R"):
                seq = sides.get(side, "")
                if seq:
                    f.write(">%s%d\n%s\n" % (side, idx, seq))
    with open(sai, "w") as fo:
        subprocess.run([BWA, "aln", "-t", "8", "-k", "15", ref, fa],
                       stdout=fo, stderr=subprocess.DEVNULL)
    with open(sam, "w") as fo:
        subprocess.run([BWA, "samse", ref, sai, fa],
                       stdout=fo, stderr=subprocess.DEVNULL)
    rep = defaultdict(dict)
    with open(sam) as f:
        for line in f:
            if line.startswith("@"):
                continue
            p = line.split("\t")
            name = p[0]
            mapq = int(p[4])
            rep[int(name[1:])][name[0]] = (mapq == 0)
    _sh.rmtree(_tmpd, ignore_errors=True)   # 用完即清，避免 /tmp 堆积
    return rep


def filter_three_steps(loci, reads_intervals, ref, reads_min=5):
    """对聚类位点执行三步过滤。loci: [(chrom, s, e)]。
    返回 (final_list, stats)。final_list: [(chrom, s, e, reads, repeat_flag)]"""
    n0 = len(loci)
    # 步骤1: 20bp 含N检查
    flanks20 = extract_flanks(loci, ref, FLANK_N)
    keep1 = []
    for idx, (chrom, s, e) in enumerate(loci):
        f = flanks20.get(idx, {})
        left, right = f.get("L", ""), f.get("R", "")
        if not left or not right or "N" in left or "N" in right:
            continue
        keep1.append(idx)
    # 步骤2: 50bp 重复区判定
    flanks50 = extract_flanks([loci[i] for i in keep1], ref, FLANK_REP)
    rep = mark_repeat(flanks50, ref) if flanks50 else {}
    keep2 = []
    for j, idx in enumerate(keep1):
        rp = rep.get(j, {})
        if rp.get("L") or rp.get("R"):
            continue
        keep2.append(idx)
    # 步骤3: 支持读段 >=5
    all_loci = []  # 全部 N 通过位点: (chrom, s, e, reads, is_repeat)，供不对称门槛
    for j, idx in enumerate(keep1):
        chrom, s, e = loci[idx]
        r = sum(match_reads(iv, chrom, s, e) for iv in reads_intervals.values())
        rp = rep.get(j, {})
        is_rep = 1 if (rp.get("L") or rp.get("R")) else 0
        if MAX_SPAN and (e - s) > MAX_SPAN:   # [2026-09-16 修复 B] 位点级兜底
            continue
        all_loci.append((chrom, s, e, r, is_rep))
    # 不对称门槛（用户 2026-08-22 确认）：非重复区 reads>=5，重复区 reads>=10（高度重复区在步骤2已剔）
    final = [(c, s, e, r, _) for c, s, e, r, _ in all_loci if (not _ and r >= reads_min) or (_ and r >= 10)]
    stats = (n0, len(keep1), len(keep2), len(final))
    return final, stats, all_loci


def main():
    global MAX_SPAN                          # [2026-09-16] 允许 --max-span 覆盖模块级常量
    ap = argparse.ArgumentParser(
        description="综合 eccDNA 判定：多工具合并 + 评分分级 + 三层过滤。\n" + CONFIDENCE_RULES,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tool", action="append", metavar="NAME=PATH", required=True,
                    help="工具输出文件，NAME 为工具名(用于自动判权重)，PATH 为文件路径(支持 .gz)。可重复。")
    ap.add_argument("--reads", action="append", metavar="NAME=PATH", default=None,
                    help="各工具支持读段文件。[2026-09-16 修复 A] Circle-Map 读段=第5列 split reads；Circle_finder/ecc_finder 读段=第4列。可重复。")
    ap.add_argument("--ref", default=None, metavar="FASTA",
                    help="参考基因组 fasta（提供时才执行三层过滤，否则仅基础层）。")
    ap.add_argument("--out", default="combined.bed", help="输出 BED 文件路径")
    ap.add_argument("--out-tsv", default="combined.tsv", help="输出详细 TSV 路径")
    ap.add_argument("--boundary-tol", type=int, default=BOUNDARY_TOL,
                    help="跨工具断点/边界一致性阈值 bp (默认 250)")
    ap.add_argument("--dedup-window", type=int, default=DEDUP_WINDOW,
                    help="工具内去冗余窗口 bp (默认 250)")
    ap.add_argument("--no-dedup", action="store_true",
                    help="不做工具内去冗余（默认会做）")
    ap.add_argument("--filter-all", action="store_true",
                    help="对全部位点（含单工具 n_support=1）执行三层过滤；默认仅 3中2 位点")
    ap.add_argument("--reads-min", type=int, default=5,
                    help="步骤3 支持读段门槛（默认 5）")
    ap.add_argument("--max-span", type=int, default=MAX_SPAN, metavar="BP",
                    help="[2026-09-16 修复 B] 位点跨度 (e-s) 上限 bp，超限的原始调用与位点一律丢弃；"
                         "0 = 不启用。依据：各物种实测 p90 在 4-14 kb，10 万~100 万 bp 之间几乎无"
                         "分布（断裂带），之上是跨染色体尺度的伪调用（最大 131 Mb）；剔 100 kb 与剔 "
                         "1 Mb 只差 658 条，阈值在该区间不敏感，取 1 Mb 属保守侧。")
    args = ap.parse_args()
    MAX_SPAN = args.max_span                 # [2026-09-16] CLI 覆盖模块级常量

    # 解析 --tool
    tool_files = []
    for item in args.tool:
        if "=" in item:
            name, path = item.split("=", 1)
        else:
            name, path = os.path.splitext(os.path.basename(item))[0], item
        if not os.path.exists(path):
            print("[ERROR] 文件不存在: %s" % path, file=sys.stderr)
            sys.exit(1)
        tool_files.append((name.strip(), path.strip()))

    # 读取 + 工具内去冗余
    all_intervals = []  # (chrom, start, end, tool, weight, orig_idx)
    print("=== 读取工具结果 ===")
    for name, path in tool_files:
        raw = parse_bed(path, name)
        uniq = dedup_intervals(raw, args.dedup_window) if not args.no_dedup else raw
        w = tool_weight(name)
        for (chrom, s, e) in uniq:
            all_intervals.append((chrom, s, e, name, w, len(all_intervals)))
        print("  %-30s 读取 %6d 条, 去冗余后 %6d 条, 权重 %s" % (name, len(raw), len(uniq), w))
    if not all_intervals:
        print("无任何检出区间，输出空结果。")
        for p in (args.out, args.out_tsv):
            with open(p, "w") as f:
                f.write("")
        return 0

    # 跨工具聚类
    clusters = cluster_intervals(all_intervals)
    print("=== 合并为 %d 个位点 ===" % len(clusters))

    # 评分 + 分级
    rows = []  # (chrom, start, end, n_support, score, conf, tools)
    loci_geo = []  # 与 clusters 同序的几何坐标，供过滤使用
    with open(args.out, "w") as fout, open(args.out_tsv, "w") as ftsv:
        ftsv.write("# chrom\tstart\tend\tn_support\ttools\tscore\tbp_evidence\thigh_weight_tools\tconfidence\n")
        for chrom, start, end, member_idx in clusters:
            members = [all_intervals[i] for i in member_idx]
            tools = sorted(set(m[3] for m in members))
            n_support = len(tools)
            score = sum(m[4] for m in members)
            bp = breakpoint_evidence([chrom, start, end, member_idx], all_intervals, args.boundary_tol)
            high_w = sum(1 for m in members if m[4] >= 2)
            conf = classify_conf(score, n_support, bp, high_w)
            fout.write("%s\t%d\t%d\t%d\t%.1f\t%s\t%s\n" %
                       (chrom, start, end, n_support, score, conf, ",".join(tools)))
            ftsv.write("%s\t%d\t%d\t%d\t%s\t%.1f\t%.1f\t%d\t%s\n" %
                       (chrom, start, end, n_support, ",".join(tools), score, bp, high_w, conf))
            rows.append((chrom, start, end, n_support, score, conf, tools))
            # 三层过滤只作用于 3中2 通过（n_support>=2）的位点
            if args.filter_all or n_support >= 2:
                loci_geo.append((chrom, start, end))

    from collections import Counter
    cnt = Counter(r[5] for r in rows)
    print("=== 置信度汇总（基础层） ===")
    for k in ["High", "Medium", "Low", "Uncertain"]:
        print("  %-12s: %d 个位点" % (k, cnt.get(k, 0)))
    print("输出: %s / %s" % (args.out, args.out_tsv))

    # 三层过滤
    if args.ref and args.reads:
        if not os.path.exists(args.ref + ".fai"):
            print("  [INFO] 参考无 .fai，运行 samtools faidx ...")
            subprocess.run([SAMTOOLS, "faidx", args.ref], check=True)
        reads_files = {}
        for item in args.reads:
            name, path = item.split("=", 1)
            reads_files[name.strip()] = path.strip()
        reads_intervals = {}
        for name, path in tool_files:
            rp = reads_files.get(name, path)  # 默认用 --tool 同路径
            reads_intervals[name] = load_reads_intervals(rp, name)
            print("  [READS] %-15s %s" % (name, rp))
        final, stats, nrep = filter_three_steps(loci_geo, reads_intervals, args.ref, args.reads_min)
        n0, n1, n2, n3 = stats
        print("=== 三层过滤 ===")
        print("  候选(3中2): %d" % n0)
        print("  步骤1 含N检查(20bp): %d" % n1)
        print("  步骤2 重复区(50bp MAPQ==0): %d" % n2)
        print("  步骤3 读段>=%d: %d" % (args.reads_min, n3))
        with open(args.out.rsplit(".", 1)[0] + ".all_loci.tsv", "w") as fn:
            for chrom, s, e, r, is_rep in nrep:
                fn.write("%s\t%d\t%d\t%d\t%d\n" % (chrom, s, e, r, is_rep))
        print("  全部N通过位点(含重复区): %d -> %s.all_loci.tsv" % (len(nrep), args.out.rsplit(".", 1)[0]))
        fout_bed = args.out.rsplit(".", 1)[0] + ".filtered.bed"
        fout_tsv = args.out.rsplit(".", 1)[0] + ".filtered.tsv"
        # 建立 chrom:start:end -> row 索引
        rowidx = {}
        for i, (chrom, s, e, *_ ) in enumerate(rows):
            rowidx[(chrom, s, e)] = i
        with open(fout_bed, "w") as fb, open(fout_tsv, "w") as ft:
            ft.write("# chrom\tstart\tend\tn_support\ttools\treads\trepeat\tconfidence\n")
            for chrom, s, e, r, rep_flag in final:
                i = rowidx[(chrom, s, e)]
                _, _, _, ns, sc, conf, tools = rows[i]
                fb.write("%s\t%d\t%d\t%d\t%d\t%s\n" % (chrom, s, e, r, ns, ",".join(tools)))
                ft.write("%s\t%d\t%d\t%d\t%s\t%d\t%d\t%s\n" %
                         (chrom, s, e, ns, ",".join(tools), r, rep_flag, conf))
        print("  最终通过: %d -> %s / %s" % (n3, fout_bed, fout_tsv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
