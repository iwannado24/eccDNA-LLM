#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""【待定·二轮负样本】负样本_GC含量.py —— 逐正样本 GC 最近匹配的负样本构建（控制变量 1/3）。

用途：材料与方法 v2.0 §2.7「阶段二 (1) GC含量匹配」：为每条正样本从非重复区匹配 GC 含量
      最接近的序列（差异 ≤ --tol，默认 1%），使 GC 维度在正负样本间逐条不可区分。
      GC 是图2.1 实证的伴生特征（断点 600bp 窗口 GC 高于基因组本底 +0.5~+3.4pp，5/5 物种），
      本脚本用于消除模型仅凭 GC 判别正负的捷径。

与一轮负样本的关系（口径要点）：
  - 一轮严格负样本（金标准 06_负样本_严格.py）只要求负样本 GC 落在 [正样本min−1, 正样本max+1]
    区间（宽松口径）；本脚本把 GC 约束收紧为「逐条配对最近匹配」（控制口径）。
  - 一轮随机负样本（金标准 06_负样本_随机.py）是二轮实验的对照组，不在本脚本构建。
  - 除 GC 配对外，其余构建条件与一轮严格负样本脚本同套（非重复/分层/无N 等；**距离对象例外**：
    一轮金标准为位点区间 [s,e)，本脚本默认 breakpoint=断点 s/e（控制变量设计，见"关键坑"），
    --dist-mode locus 可切回区间口径）。三套二轮负样本之间只差被控制的那个维度。

构建条件：
  1. 负样本总数 = 正样本总数（严格 1:1，数量不等直接报错退出，绝不静默产出）
  2. 100% 非重复区：窗口两侧翼 FLANK(50)bp bwa aln 回贴参考，MAPQ==0（非唯一）→ 剔除
  3. 距同切分正样本 ≥ MIN_DIST(500)bp（对象由 --dist-mode 决定：breakpoint=位点断点 s/e（默认，
     见"关键坑"），locus=位点区间 [s,e)；前缀最大-end 索引判定，正确处理长位点/嵌套）
  4. 逐染色体分层：候选只在「该正样本所在染色体」上采样 → 负样本染色体分布与正样本一致，
     train/test 染色体隔离天然保持（绝不跨染色体兜底，隔离性优先于全局最近）
  5. 仅主染色体；窗口序列完整且无 N；窗口避开染色体两端（两侧翼需可提取）
  6. 序列长度 = --seq-len（512/600 等；负样本为连续窗口 [s, s+L)，与正样本侧翼拼接不同属预期）

匹配算法（每染色体独立）：
  1) 随机生成候选窗口（同染色体、距正样本 ≥500bp）→ samtools faidx 批量提序列 → 剔 N → 算 GC
  2) 正样本按 GC 升序匹配：候选按 GC 升序排列，用双向并查集（UnusedSet）做「最近未占用候选」
     查询（均摊 O(α)，不会退化为 O(n²) 扫描）；接受条件 |ΔGC| ≤ 当前容差
  3) 只对被选中的窗口做 bwa 重复区判定（相比一轮「全池 bwa」显著节省）；重复 → 永久剔除该窗口
  4) 容差自适应：默认 1% 档跑不出新配对时自动放宽到 2% → 5% → 最终「最近可用」（每档有
     计数与日志；无兜底跨染色体）。全部档位耗尽仍有未配对 → 报错并建议调大 NEG_MULT/NEG_ROUNDS
  5) 【候选池跨轮保留（2026-09-07 审查优化）】每染色体的候选窗口只提取/评分一次，去重后
     跨轮复用，重复区判定失败者永久剔除——紧染色体（可用窗口≈需求 1.7~2x，如 Gh 并集
     A08/A10/A11/A13）不会因「单轮候选用完即丢」而失败，1:1 可行性只取决于该染色体真实
     存在的合格窗口数

输出：
  - negative.fa：header 沿用 06_负样本_严格.py 模板；【与输入正样本同序】——第 i 条负样本即
    第 i 条正样本的配对，便于逐对 |ΔGC| 复核
  - stdout 统计：各容差档配对数、|ΔGC| 均值/中位/p95/max、>tol 计数、正/负 GC 均值±SD

用法（示例：Gh 并集 512 N_S 的 test 切分 → 新数据集目录 Gh_union_512_N_S_negGC）：
  mkdir -p $ECCDNA_ROOT/04_datasets/Gh_union_512_N_S_negGC/{train,test}
  cp $ECCDNA_ROOT/04_datasets/Gh_union_512_N_S/test/positive.fa \
     $ECCDNA_ROOT/04_datasets/Gh_union_512_N_S_negGC/test/
  cp $ECCDNA_ROOT/04_datasets/Gh_union_512_N_S/test/test_pos.bed \
     $ECCDNA_ROOT/04_datasets/Gh_union_512_N_S_negGC/test/
  python 负样本_GC含量.py --name Gh_union_512_N_S_negGC \
      --ref $ECCDNA_ROOT/00_genome/cotton/cotton_Gh.fa \
      --bed $ECCDNA_ROOT/04_datasets/Gh_union_512_N_S/test/test_pos.bed \
      --pos-fa $ECCDNA_ROOT/04_datasets/Gh_union_512_N_S/test/positive.fa \
      --seq-len 512 \
      --out $ECCDNA_ROOT/04_datasets/Gh_union_512_N_S_negGC/test/negative.fa
运行环境: 任意 python3；bwa/samtools 按脚本常量路径（与 06_负样本_严格.py 相同，
          eccdna_shortread env）；参考基因组需已 samtools faidx。
          BWA_THREADS 环境变量可给 bwa aln 开多线程（默认 1；只提速、不改判定口径）。
关键坑：
  - --bed 与 --pos-fa 必须是同一切分的同一正样本集合（08_组装_数据集.sh 的 *_pos.bed 由
    positive.fa header 反推，天然满足）。header 解析失败/长度不符/非主染色体会被跳过并计数；
    若跳过数异常请先检查数据。
  - 不要把这个脚本退化成「只控区间不配对」——区间口径属于阶段一，逐条配对才是本脚本的控制变量。
  - --tolerance N（2026-09-07 用户批准新增）：1:1 差 ≤N 条时豁免输出已匹配部分（完成行标注"1:1 差 N
    条豁免"）。供 GC 极端尾值在断点距离+非重复+无N 口径下真实无匹配窗口时使用（实测 Ga union
    test 38350 条差 3 条属此类，NEG_MULT 8→16 只补 1 条=空间限制非候选不足）；默认 0=现行严格行为，
    勿常规使用。
  - 本脚本为纯 Python 随机窗口生成 + 全严格过滤（无 bedtools random 依赖，避开其畸形行坑；
    过滤条件一处不少，勿以「性能」为由删减过滤）。
  - 重复区判定与一轮负样本（06_负样本_严格.py）同为 bwa aln 默认参数；材料与方法 §2.4 的
    -k 15 仅用于正样本断点判定，负样本侧不采用（2026-09-07 审查确认）。
  - 距离约束（2026-09-07 实测 + 作者确认）：默认 --dist-mode breakpoint——负样本窗口须距
    【位点断点 s 与 e 坐标】≥500bp，可落在大跨度位点内部。设计理由：二轮控制的是"断点区
    特征"，负样本若含断点区会污染控制变量，故须避开断点两端——这是控制变量设计，**不是声称
    与一轮同口径**。观测事实（勿过度归因）：既有 union 数据集一轮负样本在 A08 上 6317/6317
    距【位点区间】<500bp、99% 距【断点】≥500bp——该几何更可能是巨跨度位点禁入缓冲近乎铺满
    染色体后的挤压结果（金标准 06 的位点区间约束在 union 巨跨度数据上因无 ≥500bp 外空间而
    静默失效），不能反推一轮"按断点语义构建"。--dist-mode locus = 距位点区间[s,e)≥500bp
    （金标准 06 存档口径；在 A08 类巨跨度数据上实测 24 轮仅匹配 788/6317、1:1 不可行，
    适合 3中2 等小位点数据集）。
  - 耗时（2026-09-07 实测）：大 train 集（~7 万条）GC 全量约 0.5~2 小时（单核外推，A08
    6317 条 1m14s），正式跑前先小样本冒烟（NEG_MULT=2 NEG_ROUNDS=2），多数据集并行用配套
    驱动脚本（见 二轮负样本_说明.md）。
"""
import argparse
import bisect
import os
import random
import re
import shutil
import subprocess
import sys
from collections import defaultdict

# ---- 环境/路径常量（与金标准 06_负样本_严格.py 一致，按服务器实际环境核对）----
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
FLANK = 50        # 非重复区判定侧翼（bwa aln 回贴长度）
MIN_DIST = 500    # 与正样本最小距离
BATCH = 2000      # 每批 faidx 区间数（>金标准 400：减少子进程开销，纯性能与口径无关）
NEG_ROUNDS = int(os.environ.get("NEG_ROUNDS", "8"))   # 每容差档的最大轮数
NEG_MULT = int(os.environ.get("NEG_MULT", "8"))       # 每轮候选数 = 待匹配数 * NEG_MULT

HDR_RE = re.compile(r"^([^:]+):([^:]+):(\d+)-(\d+)$")   # 输入为去掉 '>' 的 header


# ---------------------------------------------------------------- 基础工具
def is_main_chrom(name):
    """仅保留主染色体（剔除 contig/scaffold/random/pt/mt/un）。"""
    low = name.lower()
    for k in ("contig", "scaffold", "random", "pt", "mt", "un"):
        if k in low:
            return False
    return True


def gc(seq):
    seq = seq.upper()
    if not seq:
        return 0.0
    return (seq.count("G") + seq.count("C")) / len(seq) * 100.0


def read_pos_fa(paths, seq_len):
    """解析 positive.fa（header 形如 >name:chrom:s-e，0-based）→ [(chrom,s,e,gc)]，保持文件顺序。"""
    recs = []

    def push(hdr, seq):
        m = HDR_RE.match(hdr)
        if not m:
            print("[WARN] 无法解析 header: %s" % hdr)
            return
        seq = seq.upper()
        if len(seq) != seq_len:
            print("[WARN] 长度异常 %s len=%d (期望 %d)，跳过" % (hdr, len(seq), seq_len))
            return
        chrom = m.group(2)
        recs.append((chrom, int(m.group(3)), int(m.group(4)), gc(seq)))

    for path in paths:
        hdr, seq = None, []
        for line in open(path):
            line = line.rstrip("\n")
            if line.startswith(">"):
                if hdr is not None:
                    push(hdr, "".join(seq))
                hdr, seq = line[1:], []
            else:
                seq.append(line.strip())
        if hdr is not None:
            push(hdr, "".join(seq))
    return recs


def read_bed(paths):
    """读 BED3 → (key集, 每染色体 [(s,e)] 排序)。仅作距离约束与集合校验，不作计数源。"""
    keys, pos_by_chrom = {}, defaultdict(list)
    for path in paths:
        for line in open(path):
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
            keys[(p[0], s, e)] = True
            pos_by_chrom[p[0]].append((s, e))
    for c in pos_by_chrom:
        pos_by_chrom[c].sort()
    return keys, pos_by_chrom


def make_sizes(ref):
    """从 .fai 读主染色体 {chrom: length}。"""
    fai = ref + ".fai"
    if not os.path.exists(fai):
        sys.exit("缺少 %s：请先运行 samtools faidx %s" % (fai, ref))
    sizes = {}
    with open(fai) as f:
        for line in f:
            p = line.split("\t")
            if len(p) < 2:
                continue
            name, length = p[0], int(p[1])
            if is_main_chrom(name):
                sizes[name] = length
    return sizes


def build_pos_index(pos_list):
    """[(s,e)] → (starts, ends, 前缀最大end)。供 O(log n) 距离/重叠查询。"""
    ps = sorted(pos_list)
    starts = [x[0] for x in ps]
    ends = [x[1] for x in ps]
    pme, m = [], 0
    for e2 in ends:
        if e2 > m:
            m = e2
        pme.append(m)
    return starts, ends, pme


def min_dist_to_pos(s, e, starts, ends, pme):
    """候选 [s,e) 与正样本区间（排序索引）的最小距离；0 = 重叠/相触。"""
    if not starts:
        return 10 ** 9
    j0 = bisect.bisect_left(starts, e) - 1
    if j0 >= 0 and pme[j0] > s:      # 存在 start<e 且 end>s 的位点 → 重叠
        return 0
    best = 10 ** 9
    i = bisect.bisect_right(starts, s) - 1
    if i >= 0:
        best = min(best, s - pme[i])  # 左侧最近（无重叠时全部 end≤s）
    j1 = bisect.bisect_left(starts, e)
    if j1 < len(starts):
        best = min(best, starts[j1] - e)  # 右侧最近
    return best


def faidx_regions(fa, regions):
    """批量 samtools faidx 提取，返回 {region: seq}。"""
    out = {}
    for i in range(0, len(regions), BATCH):
        batch = regions[i:i + BATCH]
        proc = subprocess.run([SAM, "faidx", fa] + batch, capture_output=True, text=True)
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
                out[hdr] = "".join(buf)
                j = k
            else:
                j += 1
    return out


def extract_windows(fa, windows):
    """windows: [(c,s,e)]（0-based half-open）→ [seq|None]。"""
    if not windows:
        return []
    regions = ["%s:%d-%d" % (c, s + 1, e) for c, s, e in windows]
    seqmap = faidx_regions(fa, regions)
    return [seqmap.get(r) for r in regions]


def mark_repeat(ref, windows):
    """windows [(c,s,e)] → [True=重复]。两侧翼 FLANK bp bwa aln 回贴参考，MAPQ==0（非唯一）判重复。
    与一轮口径一致（bwa aln 默认参数）；fasta id 用合成 L{i}/R{i}，避免以 region 字符串为
    SAM 查询名带来的解析歧义。"""
    if not windows:
        return []
    ids, queries = [], []
    for i, (c, s, e) in enumerate(windows):
        ids.append("L%d" % i)
        queries.append("%s:%d-%d" % (c, max(1, s - FLANK + 1), s))
        ids.append("R%d" % i)
        queries.append("%s:%d-%d" % (c, e + 1, e + FLANK))
    tmpfa = "/tmp/neg2_flank_%d.fa" % os.getpid()
    with open(tmpfa, "w") as f:
        seqmap = faidx_regions(ref, queries)
        for ident, q in zip(ids, queries):
            f.write(">%s\n%s\n" % (ident, seqmap.get(q, "")))
    try:
        bt = int(os.environ.get("BWA_THREADS", "1"))
        aln_cmd = [BWA, "aln"] + (["-t", str(bt)] if bt > 1 else []) + [ref, tmpfa]
        # bwa aln 的 stdout 是二进制 .sai：以字节流捕获后喂给 samse（勿用 text=True，会解码崩溃）
        bwaout = subprocess.run(aln_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout
        sam_proc = subprocess.run([BWA, "samse", ref, "/dev/stdin", tmpfa],
                                input=bwaout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        sam = sam_proc.stdout.decode("utf-8", errors="replace")
    finally:
        if os.path.exists(tmpfa):
            os.remove(tmpfa)
    rep = {}
    for line in sam.split("\n"):
        p = line.split("\t")
        if len(p) < 5 or p[0].startswith("@"):
            continue
        nm = p[0]
        if len(nm) < 2 or nm[0] not in ("L", "R"):
            continue
        try:
            i2, mapq = int(nm[1:]), int(p[4])
        except (ValueError, IndexError):
            continue
        rep.setdefault(i2, {})[nm[0]] = (mapq == 0)
    out = []
    for i in range(len(windows)):
        d = rep.get(i, {})
        out.append(d.get("L", True) or d.get("R", True))  # 任一侧翼非唯一/缺失 → 重复
    return out


class UnusedSet:
    """有序下标集合 {0..m-1} 上的删除 + 双向最近未删除查询（并查集路径压缩，均摊 O(α)）。"""

    def __init__(self, m):
        self.m = m
        self.rp = list(range(m + 1))   # find_next(i) = 最小未删 ≥ i（m 为哨兵）
        self.lp = list(range(m))       # find_prev(i) = 最大未删 ≤ i（-1 为哨兵）

    def find_next(self, i):
        if i >= self.m:
            return self.m
        p = self.rp
        root = i
        while p[root] != root:
            root = p[root]
        while p[i] != root:
            nxt, p[i] = p[i], root
            i = nxt
        return root

    def find_prev(self, i):
        if i < 0:
            return -1
        if i >= self.m:
            i = self.m - 1
        p = self.lp
        # 允许根为 -1（左侧已无未删除元素）
        root = i
        while root != -1 and p[root] != root:
            root = p[root]
        while i != root and i != -1:
            nxt, p[i] = p[i], root
            i = nxt
        return root

    def remove(self, i):
        self.rp[i] = self.find_next(i + 1)
        self.lp[i] = self.find_prev(i - 1)


def gen_candidate_windows(chrom, n, chrom_len, seq_len, rng, starts, ends, pme):
    """在 chrom 上随机抽 n 个长度 seq_len 的窗口；剔除距正样本 < MIN_DIST 及两端放不下侧翼的。
    返回 [(c,s,e)]（可能不足 n 条，调用方按所得处理）。"""
    hi = chrom_len - seq_len - FLANK
    if hi <= FLANK:
        return []
    out = []
    max_try = n * 30 + 1000
    tries = 0
    while len(out) < n and tries < max_try:
        tries += 1
        s = rng.randrange(FLANK, hi + 1)
        e = s + seq_len
        if min_dist_to_pos(s, e, starts, ends, pme) < MIN_DIST:
            continue
        out.append((chrom, s, e))
    return out


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser(description="二轮负样本：逐正样本 GC 最近匹配（控制变量）")
    ap.add_argument("--name", required=True, help="数据集名（写入 negative.fa header）")
    ap.add_argument("--ref", required=True, help="参考基因组 fasta（需 .fai）")
    ap.add_argument("--bed", action="append", required=True, help="正样本 bed（可多个，建议为 08 产物 *_pos.bed）")
    ap.add_argument("--pos-fa", action="append", required=True, help="正样本 fasta（可多个）")
    ap.add_argument("--out", required=True, help="输出 negative.fa")
    ap.add_argument("--seq-len", type=int, default=512, help="序列长度（默认 512）")
    ap.add_argument("--tol", type=float, default=1.0, help="首档 |ΔGC| 容差 %% (默认 1.0)")
    ap.add_argument("--dist-mode", default="seq", choices=["breakpoint", "locus", "seq"],
                    help="距正样本约束对象（2026-09-16 统一：默认已由 breakpoint 改为 seq）："
                         "seq=距【正样本序列】（断点两侧各 seq-len/2 bp）≥500bp —— 默认，"
                         "与一轮 06_负样本_严格.py 的 C1 修复语义一致；"
                         "breakpoint=距位点断点(s/e 坐标)≥500bp（2026-09-07 起的旧默认，"
                         "比 seq 松 seq-len/2 bp，属控制变量设计口径）；"
                         "locus=距位点区间[s,e)≥500bp（金标准 06 存档口径；union 巨跨度位点"
                         "数据集如 Gh 并集 A08 实测无法 1:1）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tolerance", type=int, default=0,
                    help="1:1 容忍条数（默认 0=严格；差≤N 条时输出已匹配部分并在完成行标注豁免，"
                         "2026-09-07 用户批准。供 GC 极端尾值真实无匹配窗口时豁免，勿常规使用）")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    # ---- 1. 正样本（计数与配对源 = positive.fa；bed 作距离约束与校验）
    poss = read_pos_fa(args.pos_fa, args.seq_len)
    n_raw = len(poss)
    sizes = make_sizes(args.ref)
    poss = [r for r in poss if r[0] in sizes]
    n_main = len(poss)
    print("正样本 fa 记录: %d；主染色体且参考内有: %d（跳过: %d）"
          % (n_raw, n_main, n_raw - n_main))
    if n_main == 0:
        sys.exit("无可用正样本，退出")
    bed_keys, bed_pos = read_bed(args.bed)

    # fa 与 bed 集合一致性校验（只警告：fa 是计数源，bed 仅作距离约束）
    fa_keys = {(c, s, e) for c, s, e, _ in poss}
    miss_bed = len(fa_keys - set(bed_keys))
    extra_bed = len(set(bed_keys) - fa_keys)
    if miss_bed or extra_bed:
        print("[WARN] bed 与 positive.fa 集合不一致：fa 有而 bed 无 %d 条；bed 有而 fa 无 %d 条。"
              "（若两者本应同源，请检查输入）" % (miss_bed, extra_bed))

    # ---- 2. 分染色体索引
    pos_gc = {}                       # 全局顺序 idx → gc
    by_chrom = defaultdict(list)      # chrom → [全局 idx]（保持 fa 顺序）
    for i, (c, s, e, g) in enumerate(poss):
        pos_gc[i] = g
        by_chrom[c].append(i)
    # 距离约束用的正样本索引（bed ∪ fa；按 --dist-mode 选对象）
    if args.dist_mode == "breakpoint":
        # 断点模式：约束对象 = 各位点的 s 与 e 两个断点坐标（单位区间 [p,p+1)，与区间模式同套几何）
        pts = defaultdict(set)
        for c, lst in bed_pos.items():
            if c in sizes:
                for s2, e2 in lst:
                    pts[c].add(s2)
                    pts[c].add(e2)
        for c, s, e, _ in poss:
            pts[c].add(s)
            pts[c].add(e)
        dist_idx = {c: build_pos_index(sorted((p, p + 1) for p in ps)) for c, ps in pts.items()}
    elif args.dist_mode == "seq":
        # [2026-09-16 新增] 距【正样本序列】：断点两侧各 seq_len//2 bp。
        # 与一轮 06_负样本_严格.py 的 expand_to_seq_intervals() 同义 ——「距正样本 ≥MIN_DIST」
        # 的禁入区是这两段各外扩 MIN_DIST，而不是整个 [s,e)（那是环的内部长度，最大 131 Mb）。
        flank = args.seq_len // 2
        dist_pos = defaultdict(list)
        for c, lst in bed_pos.items():
            if c in sizes:
                for s2, e2 in lst:
                    dist_pos[c].append((max(0, s2 - flank), s2))
                    dist_pos[c].append((e2, e2 + flank))
        for c, s, e, _ in poss:
            dist_pos[c].append((max(0, s - flank), s))
            dist_pos[c].append((e, e + flank))
        dist_idx = {c: build_pos_index(dist_pos[c]) for c in dist_pos}
    else:
        dist_pos = {}
        for c, lst in bed_pos.items():
            if c in sizes:
                dist_pos.setdefault(c, []).extend(lst)
        for c, s, e, _ in poss:
            dist_pos.setdefault(c, []).append((s, e))
        dist_idx = {c: build_pos_index(dist_pos[c]) for c in dist_pos}
    _dm_name = {"breakpoint": "位点断点(s/e)", "locus": "位点区间[s,e)",
                "seq": "正样本序列(断点两侧各 %dbp)" % (args.seq_len // 2)}[args.dist_mode]
    print("距离约束: 距%s ≥ %dbp（--dist-mode=%s；候选只在同染色体采样）"
          % (_dm_name, MIN_DIST, args.dist_mode))

    # ---- 3. 容差档 + 轮次匹配
    # 跨轮候选池保留（2026-09-07 审查优化）：每个染色体的候选窗口只提取/评分一次，去重后
    # 跨轮复用；重复区判定失败的窗口永久标记 dead。紧染色体（Gh 并集 A08/A10/A11/A13 等
    # 可用窗口≈需求的 1.7~2x）不再因"单轮候选用完即丢"而失败，1:1 可行性只取决于该染色体
    # 真实存在的合格窗口数。
    levels = sorted({args.tol, 2.0, 5.0})
    accepted = {}                     # 全局 idx → (chrom, s, e)
    dgc_all = []                      # 配对 |ΔGC|
    cands = {c: [] for c in by_chrom}           # 已评分候选 [(s,e,gc)]（去重，distance/N 已过）
    state = {c: {} for c in by_chrom}           # (s,e) → free / dead / done

    def top_up(chrom, n_target):
        """抽取新窗口并评分入池（去重、跳过 dead/done），返回新入池数；空间饱和自然停止。"""
        added, stall = 0, 0
        for _ in range(60):
            if added >= n_target:
                break
            n_batch = max(n_target - added, 1000)
            windows = gen_candidate_windows(chrom, n_batch, sizes[chrom], args.seq_len, rng,
                                            *dist_idx[chrom])
            new_w = []
            for (c, s, e) in windows:
                key = (s, e)
                if key in state[chrom]:
                    continue
                state[chrom][key] = "dead"      # 先占位防重抽；评分/过滤不过则保持 dead
                new_w.append((c, s, e, key))
            if not new_w:
                break                            # 采样空间已饱和
            seqs = extract_windows(args.ref, [(c, s, e) for (c, s, e, _key) in new_w])
            for (c, s, e, key), seq in zip(new_w, seqs):
                if seq is None or len(seq) != args.seq_len or "N" in seq.upper():
                    continue                     # 保持 dead
                cands[chrom].append((s, e, gc(seq)))
                state[chrom][key] = "free"
                added += 1
            if len(new_w) < n_batch * 0.5:
                stall += 1
                if stall >= 3:
                    break
        return added

    for level in levels + [None]:
        if len(accepted) >= n_main:
            break
        for rnd in range(NEG_ROUNDS):
            if len(accepted) >= n_main:
                break
            n_new = 0
            for chrom in sorted(by_chrom):
                pend = [i for i in by_chrom[chrom] if i not in accepted]
                if not pend:
                    continue
                need = len(pend)
                top_up(chrom, max(need * NEG_MULT, 1000))
                # 当前池中的 free 候选
                free = [i for i in range(len(cands[chrom]))
                        if state[chrom][(cands[chrom][i][0], cands[chrom][i][1])] == "free"]
                if not free:
                    continue
                free_sorted = sorted(free, key=lambda i: cands[chrom][i][2])
                fgc = [cands[chrom][i][2] for i in free_sorted]
                us = UnusedSet(len(free_sorted))
                pend_sorted = sorted(pend, key=lambda i: pos_gc[i])
                matched = []          # (pos_idx, free_sorted下标)
                for pidx in pend_sorted:
                    g = pos_gc[pidx]
                    b = bisect.bisect_left(fgc, g)
                    jl = us.find_prev(b - 1)
                    jr = us.find_next(b)
                    if jl >= 0 and (jr >= len(free_sorted) or g - fgc[jl] <= fgc[jr] - g):
                        j = jl
                    else:
                        j = jr
                    if j >= len(free_sorted):
                        continue
                    d = abs(g - fgc[j])
                    if level is not None and d > level:
                        continue
                    us.remove(j)
                    matched.append((pidx, j))
                if not matched:
                    continue
                cand_i = [free_sorted[j] for _, j in matched]
                wins = [(chrom, cands[chrom][k][0], cands[chrom][k][1]) for k in cand_i]
                reps = mark_repeat(args.ref, wins)
                for (pidx, j), k, isrep in zip(matched, cand_i, reps):
                    s2, e2, g2 = cands[chrom][k]
                    if isrep:
                        state[chrom][(s2, e2)] = "dead"
                        continue
                    state[chrom][(s2, e2)] = "done"
                    accepted[pidx] = (chrom, s2, e2)
                    dgc_all.append(abs(pos_gc[pidx] - g2))
                    n_new += 1
            if level is None:
                tag = "最近可用(无容差)"
            else:
                tag = "<=%.1f%%" % level
            print("  [%s] 轮%d: 新增 %d（累计 %d/%d）"
                  % (tag, rnd + 1, n_new, len(accepted), n_main))
            if n_new == 0:            # 本档无进展 → 自动进入下一档
                break

    # ---- 4. 结果完整性（--tolerance 容忍：差 ≤N 条时豁免输出，默认 0=严格）
    tolerated = 0
    if len(accepted) < n_main:
        miss = defaultdict(int)
        for i in range(n_main):
            if i not in accepted:
                miss[poss[i][0]] += 1
        n_miss = n_main - len(accepted)
        if n_miss <= args.tolerance:
            tolerated = n_miss
            print("[WARN] 1:1 差 %d 条（≤ --tolerance %d），按豁免处理；缺失正样本按染色体: %s"
                  % (n_miss, args.tolerance, dict(miss)))
        else:
            sys.exit("!! 1:1 失败：仍有 %d 条正样本未匹配到负样本（按染色体: %s）。"
                     "建议调大环境变量 NEG_MULT/NEG_ROUNDS 后重试，或检查 --ref/--bed 与 --seq-len。"
                     % (n_miss, dict(miss)))

    # ---- 5. 统计 + 写 FA
    dgc_all.sort()
    n = len(dgc_all)
    mean = sum(dgc_all) / n
    med = dgc_all[n // 2]
    p95 = dgc_all[min(n - 1, int(n * 0.95))]
    mx = dgc_all[-1]
    le1 = sum(1 for x in dgc_all if x <= 1.0)
    le2 = sum(1 for x in dgc_all if x <= 2.0)
    le5 = sum(1 for x in dgc_all if x <= 5.0)
    print("== 配对统计 ==")
    print("  配对总数: %d；|ΔGC|≤1%%: %d (%.1f%%)；≤2%%: %d (%.1f%%)；≤5%%: %d (%.1f%%)；>5%%: %d"
          % (n, le1, le1 / n * 100, le2, le2 / n * 100, le5, le5 / n * 100, n - le5))
    print("  |ΔGC| 中位 %.2f%% | 均值 %.2f%%±%.2f | p95 %.2f%% | max %.2f%%"
          % (med, mean, (sum((x - mean) ** 2 for x in dgc_all) / n) ** 0.5, p95, mx))
    pos_gs = [pos_gc[i] for i in range(n_main)]
    pos_m = sum(pos_gs) / n_main
    pos_sd = (sum((x - pos_m) ** 2 for x in pos_gs) / n_main) ** 0.5
    print("  正样本 GC: %.2f%%±%.2f (min %.1f max %.1f)"
          % (pos_m, pos_sd, min(pos_gs), max(pos_gs)))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    wins_out = [accepted[i] for i in range(n_main) if i in accepted]   # 只输出已匹配（跳过豁免）
    seqs_out = extract_windows(args.ref, wins_out)
    neg_gs = []
    with open(args.out, "w") as fo:
        for i, (chrom, s2, e2) in enumerate(wins_out):
            seq = seqs_out[i]
            if seq is None or len(seq) != args.seq_len or "N" in seq.upper():
                sys.exit("!! 内部错误：输出窗口 %d 提取失败/含N（%s:%d-%d）" % (i, chrom, s2, e2))
            fo.write(">%s_neg%d_%s:%s-%d-%d\n%s\n" % (args.name, i, args.name, chrom, s2, e2, seq.upper()))
            neg_gs.append(gc(seq))
    neg_m = sum(neg_gs) / len(neg_gs)
    neg_sd = (sum((x - neg_m) ** 2 for x in neg_gs) / len(neg_gs)) ** 0.5
    print("  负样本 GC: %.2f%%±%.2f (min %.1f max %.1f)" % (neg_m, neg_sd, min(neg_gs), max(neg_gs)))
    if tolerated:
        print("== 完成：%d 负样本（1:1 差 %d 条豁免 ✓[tolerance=%d]）-> %s =="
              % (len(neg_gs), tolerated, args.tolerance, args.out))
    else:
        print("== 完成：%d 负样本（1:1 ✓）-> %s ==" % (len(neg_gs), args.out))


if __name__ == "__main__":
    main()
