#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""【待定·二轮负样本】负样本_区域匹配.py —— 基因组区域分层匹配的负样本构建（控制变量 2/3）。

用途：材料与方法 v2.0 §2.7「阶段二 (2) 基因组区域匹配」：按正样本在基因区/基因间区（可选再加
      启动子区）等区域类型的比例分层采样负样本，使「位点落在哪种基因组区域」这一维度在正负
      样本间不可区分。图2.3 实证基因区/CDS/启动子相对基因组背景全部富集（基因区 ×1.4–2.4、
      CDS ×2.5–5.5、启动子 ×1.4–2.7），是图2 中最强的伴生特征，本脚本用于消除该判别捷径。

区域划分（互斥分区，优先级 基因体 > 启动子 > 基因间区）：
  - 默认二分区：基因区（与 --gene-bed 任意重叠）/ 基因间区（其余，含启动子区）
  - 传入 --promoter-bed 后进入三分区：启动子区 = 不落基因体但与基因上游 2kb bed 任意重叠
  - 传入 --cds-bed 仅用于 QC 对照（CDS ⊂ 基因体，不做独立分层）
  - ⚠️ 图2.3/2.6 的统计口径是「允许重叠、非互斥」的位点占比；本脚本分层必须互斥，因此用
    「基因体 > 启动子 > 基因间区」优先级做分区，两类口径的对照数值都会打印，分层目标以本分区为准。
  - 正样本归类用【位点区间 [s,e)】（与图2.3「位点级」同源，脚本内按输入 bed/fa 自算）；
    负样本候选是整段窗口，用【窗口区间 [w,w+L)】归类。QC 里另打印正样本「窗口级」基因区占比
    供解读（正样本输入窗口=断点左右侧翼各 L/2，与负样本整窗结构不同属预期）。

采样策略（保证稀有格子也能填满，避免全基因组随机抽样的低命中率）：
  - 基因区/启动子区格子：**定向采样**——从该染色体上对应注释区间（按长度加权随机取区间，
    再在区间可重叠范围内随机取窗口起点）生成候选，类别命中率≈100%；
    启动子窗口额外要求不与任何基因体重叠（避免被基因体优先级抢走）。
  - 基因间区格子：全染色体通用随机采样 + 重叠过滤（窗口不得与基因体/启动子注释重叠）。
  - 【候选池跨轮保留（2026-09-07 审查优化）】每格子的候选窗口去重后跨轮保留：入池时完成
    N/GC/类别过滤，bwa 重复区判定失败者永久出局。紧空间（可用窗口≈需求的 1.7~2x）不因
    "单轮候选丢弃"浪费已提取窗口，格子能否填满只取决于真实存在的合格窗口数。
  三类候选均需通过下述严格过滤后才被接受。

构建条件（与 06_负样本_严格.py 一轮同套过滤；**距离对象例外**：默认 --dist-mode breakpoint=
断点 s/e，locus=位点区间 [s,e) 可切回一轮金标准口径，见"关键坑"）：
  1. 负样本总数 = 正样本总数（严格 1:1；每（染色体 × 区域类）格子的目标数 = 该格正样本数）
  2. 100% 非重复区（两侧翼 50bp bwa aln 回贴，MAPQ==0 → 剔除）
  3. GC 含量落正样本 [min−1, max+1]%（与一轮相同，保证除区域外其他维度与一轮可比）
  4. 距同切分正样本 ≥ MIN_DIST(500)bp（对象由 --dist-mode 决定：breakpoint=位点断点 s/e（默认，
     见"关键坑"），locus=位点区间 [s,e)）；逐染色体采样 → train/test 染色体隔离天然保持
  5. 仅主染色体；窗口完整且无 N；窗口避开染色体两端 FLANK bp
  6. 同一格子内窗口去重（同坐标只取一次）

输出：
  - negative.fa（header 沿用 06_负样本_严格.py 模板；整体打乱顺序，不与正样本逐条对应）
  - stdout QC 表：各区域类 正样本(位点级) vs 负样本(窗口级) 条数与占比；
    另含 正样本窗口级基因区占比（解读用）、CDS 重叠率对照（--cds-bed 时）

用法（示例：Gh 并集 512 N_S 的 test 切分 → Gh_union_512_N_S_negREG）：
  mkdir -p $ECCDNA_ROOT/04_datasets/Gh_union_512_N_S_negREG/{train,test}
  cp $ECCDNA_ROOT/04_datasets/Gh_union_512_N_S/test/positive.fa \
     $ECCDNA_ROOT/04_datasets/Gh_union_512_N_S/test/test_pos.bed \
     $ECCDNA_ROOT/04_datasets/Gh_union_512_N_S_negREG/test/
  python 负样本_区域匹配.py --name Gh_union_512_N_S_negREG \
      --ref $ECCDNA_ROOT/00_genome/cotton/cotton_Gh.fa \
      --bed $ECCDNA_ROOT/04_datasets/Gh_union_512_N_S/test/test_pos.bed \
      --pos-fa $ECCDNA_ROOT/04_datasets/Gh_union_512_N_S/test/positive.fa \
      --gene-bed $ECCDNA_ROOT/05_results/eccDNA-LLM-2/genomic_regions/genes.bed \
      --promoter-bed $ECCDNA_ROOT/05_results/eccDNA-LLM-2/genomic_regions/promoters_2kb.bed \
      --cds-bed $ECCDNA_ROOT/05_results/eccDNA-LLM-2/genomic_regions/cds.bed \
      --seq-len 512 \
      --out $ECCDNA_ROOT/04_datasets/Gh_union_512_N_S_negREG/test/negative.fa
  其他物种注释文件名（fig2_locus_stats.py 实测映射，Gh 在 genomic_regions/ 下无前缀）：
    Ga: Ga_{genes,promoters,cds}.bed   Gr: Gr_{genes,promoters,cds}.bed
    F1: F1_{genes,promoters,cds}.bed   AT: AT_{genes,promoters,cds}.bed
    AT 若注释与数据集染色体名差 Chr 前缀，加 --norm-chr strip_chr（与 fig2 同款处理）。
运行环境: 任意 python3；bwa/samtools 按脚本常量路径；参考基因组需 .fai。
          BWA_THREADS 环境变量可给 bwa aln 开多线程（默认 1；只提速、不改判定口径）。
关键坑：
  - 注释 bed 染色体名必须能与参考/数据集对齐；不匹配时脚本会警告并列出未命中的正样本染色体数。
  - 互斥分区与图2.3 重叠口径的系统差异是设计使然（分层必须互斥），解读负样本 QC 时看同口径列。
  - 各（染色体×区域类）格子如长期填不满会报错并列出赤字，先查注释/--norm-chr，再考虑加大
    NEG_MULT/NEG_ROUNDS。启动子格子若所在物种基因密集（如拟南芥），启动子注释区间本身大量
    落于其他基因体内，可用率低属基因组结构使然；此类情况建议退回二分区（去掉 --promoter-bed）。
  - 重复区判定与一轮负样本同为 bwa aln 默认参数（材料方法 §2.4 的 -k 15 仅用于正样本断点判定——
    2026-09-07 审查确认）。
  - 距离约束（2026-09-07 实测 + 作者确认）：默认 --dist-mode breakpoint——负样本窗口须距
    【位点断点 s 与 e 坐标】≥500bp，可落在大跨度位点内部。设计理由：二轮控制的是"断点区
    特征"，负样本若含断点区会污染控制变量，故须避开断点两端——这是控制变量设计，**不是声称
    与一轮同口径**。观测事实（勿过度归因）：既有 union 数据集一轮负样本在 A08 上 6317/6317
    距【位点区间】<500bp、99% 距【断点】≥500bp——该几何更可能是巨跨度位点禁入缓冲近乎铺满
    染色体后的挤压结果（金标准 06 的位点区间约束在 union 巨跨度数据上因无 ≥500bp 外空间而
    静默失效），不能反推一轮"按断点语义构建"。--dist-mode locus = 距位点区间[s,e)≥500bp
    （金标准 06 存档口径；在 A08 类巨跨度数据上实测 24 轮仅匹配 788/6317、1:1 不可行，
    适合 3中2 等小位点数据集）。
  - 耗时（2026-09-07 实测）：大 train 集（~7 万条）全量约 0.5~2 小时（单核外推，A08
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

# ---- 环境/路径常量（与金标准 06_负样本_严格.py 一致）----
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
FLANK = 50        # 非重复区判定侧翼
MIN_DIST = 500    # 与正样本最小距离
BATCH = 2000      # 每批 faidx 区间数（>金标准 400：减少子进程开销，纯性能与口径无关）
NEG_ROUNDS = int(os.environ.get("NEG_ROUNDS", "8"))
NEG_MULT = int(os.environ.get("NEG_MULT", "8"))
BWA_CHUNK = 2000   # bwa 重复区判定每批窗口数（每批一次 bwa 进程，>200 减少索引加载开销）
DRAW_TRY = 200    # 定向采样的单窗口重试上限

HDR_RE = re.compile(r"^([^:]+):([^:]+):(\d+)-(\d+)$")   # 输入为去掉 '>' 的 header
CLASS_ORDER = ["gene", "prom", "inter"]
CLASS_CN = {"gene": "基因区", "prom": "启动子区", "inter": "基因间区"}


# ---------------------------------------------------------------- 基础工具
def is_main_chrom(name):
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
    """解析 positive.fa → [(chrom,s,e,gc)]，保持文件顺序。"""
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
        recs.append((m.group(2), int(m.group(3)), int(m.group(4)), gc(seq)))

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


def build_index(intervals):
    """[(s,e)] → (starts, ends, 前缀最大end)。"""
    ps = sorted(intervals)
    starts = [x[0] for x in ps]
    ends = [x[1] for x in ps]
    pme, m = [], 0
    for e2 in ends:
        if e2 > m:
            m = e2
        pme.append(m)
    return starts, ends, pme


def overlaps(s, e, idx):
    """区间 [s,e) 是否与索引 idx 的任一区间重叠。"""
    starts, ends, pme = idx
    if not starts:
        return False
    j0 = bisect.bisect_left(starts, e) - 1
    return j0 >= 0 and pme[j0] > s


def min_dist_to_pos(s, e, starts, ends, pme):
    if not starts:
        return 10 ** 9
    j0 = bisect.bisect_left(starts, e) - 1
    if j0 >= 0 and pme[j0] > s:
        return 0
    best = 10 ** 9
    i = bisect.bisect_right(starts, s) - 1
    if i >= 0:
        best = min(best, s - pme[i])
    j1 = bisect.bisect_left(starts, e)
    if j1 < len(starts):
        best = min(best, starts[j1] - e)
    return best


def load_annot_bed(path, norm):
    """注释 bed → {chrom: {'idx': 重叠索引, 'raw': 排序区间, 'cum': 长度累计, 'total': 总长}}。"""
    raw = defaultdict(list)
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#") or line.startswith("track") or line.startswith("browser"):
                continue
            p = line.split("\t")
            if len(p) < 3:
                continue
            try:
                s, e = int(p[1]), int(p[2])
            except ValueError:
                continue
            if e <= s:
                continue
            c = p[0].strip()
            if norm:
                c = norm(c)
            if is_main_chrom(c):
                raw[c].append((s, e))
    out = {}
    for c, lst in raw.items():
        ps = sorted(lst)
        cum, acc = [], 0
        for s, e in ps:
            acc += e - s
            cum.append(acc)
        out[c] = {"idx": build_index(ps), "raw": ps, "cum": cum, "total": acc}
    return out


def faidx_regions(fa, regions):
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
    if not windows:
        return []
    regions = ["%s:%d-%d" % (c, s + 1, e) for c, s, e in windows]
    seqmap = faidx_regions(fa, regions)
    return [seqmap.get(r) for r in regions]


def mark_repeat(ref, windows):
    """windows [(c,s,e)] → [True=重复]；任一侧翼 MAPQ==0/缺失 → True。合成 id L{i}/R{i}。"""
    if not windows:
        return []
    ids, queries = [], []
    for i, (c, s, e) in enumerate(windows):
        ids.append("L%d" % i)
        queries.append("%s:%d-%d" % (c, max(1, s - FLANK + 1), s))
        ids.append("R%d" % i)
        queries.append("%s:%d-%d" % (c, e + 1, e + FLANK))
    tmpfa = "/tmp/neg3_flank_%d.fa" % os.getpid()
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
    return [rep.get(i, {}).get("L", True) or rep.get(i, {}).get("R", True) for i in range(len(windows))]


def gen_candidate_windows(chrom, n, chrom_len, seq_len, rng, starts, ends, pme):
    """全染色体通用随机采样：抽 n 个窗口；剔除距正样本 < MIN_DIST 及两端放不下侧翼的。"""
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


def draw_window_from_ann(chrom, chrom_len, seq_len, rng, ann, d_idx, avoid_idx=None):
    """定向采样：随机抽一个与该染色体注释区间重叠的窗口（按区间长度加权）。
    窗口需满足：距正样本 ≥ MIN_DIST、两端可放侧翼、不与 avoid_idx 重叠。
    返回 (s,e) 或 None（重试上限内无可用窗口）。"""
    if chrom not in ann or ann[chrom]["total"] <= 0:
        return None
    raw, cum, total = ann[chrom]["raw"], ann[chrom]["cum"], ann[chrom]["total"]
    d_starts, d_ends, d_pme = d_idx
    hi = chrom_len - seq_len - FLANK
    if hi <= FLANK:
        return None
    for _ in range(DRAW_TRY):
        r = rng.randrange(0, total)
        k = bisect.bisect_right(cum, r)
        iv_s, iv_e = raw[k]
        s_low = max(FLANK, iv_s - seq_len + 1)
        s_high = min(hi, iv_e - 1)
        if s_low > s_high:
            continue
        s = rng.randrange(s_low, s_high + 1)
        e = s + seq_len
        if min_dist_to_pos(s, e, d_starts, d_ends, d_pme) < MIN_DIST:
            continue
        if avoid_idx is not None and overlaps(s, e, avoid_idx):
            continue
        return (s, e)
    return None


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser(description="二轮负样本：基因组区域分层匹配（控制变量）")
    ap.add_argument("--name", required=True)
    ap.add_argument("--ref", required=True, help="参考基因组 fasta（需 .fai）")
    ap.add_argument("--bed", action="append", required=True, help="正样本 bed（可多个）")
    ap.add_argument("--pos-fa", action="append", required=True, help="正样本 fasta（可多个）")
    ap.add_argument("--gene-bed", required=True, help="基因体注释 bed")
    ap.add_argument("--promoter-bed", default=None, help="基因上游 2kb 注释 bed（给则三分区）")
    ap.add_argument("--cds-bed", default=None, help="CDS 注释 bed（仅 QC 对照，不分层）")
    ap.add_argument("--norm-chr", default="none", choices=["none", "strip_chr"],
                    help="注释染色体名归一化：strip_chr=去 Chr/chr 前缀（两侧都去，AT 类用）")
    ap.add_argument("--dist-mode", default="seq", choices=["breakpoint", "locus", "seq"],
                    help="距正样本约束对象（2026-09-16 统一：默认已由 breakpoint 改为 seq）："
                         "seq=距【正样本序列】（断点两侧各 seq-len/2 bp）≥500bp —— 默认，"
                         "与一轮 06_负样本_严格.py 的 C1 修复语义一致；"
                         "breakpoint=距位点断点(s/e 坐标)≥500bp（2026-09-07 起的旧默认，"
                         "比 seq 松 seq-len/2 bp，属控制变量设计口径）；"
                         "locus=距位点区间[s,e)≥500bp（金标准 06 存档口径；union 巨跨度位点"
                         "数据集如 Gh 并集 A08 实测无法 1:1）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    norm = (lambda x: x[3:] if x.lower().startswith("chr") else x) if args.norm_chr == "strip_chr" else None

    # ---- 1. 正样本与注释
    poss = read_pos_fa(args.pos_fa, args.seq_len)
    n_raw = len(poss)
    sizes = make_sizes(args.ref)
    poss = [r for r in poss if r[0] in sizes]
    n_main = len(poss)
    print("正样本 fa 记录: %d；主染色体且参考内有: %d（跳过: %d）" % (n_raw, n_main, n_raw - n_main))
    if n_main == 0:
        sys.exit("无可用正样本，退出")

    gann = load_annot_bed(args.gene_bed, norm)
    pann = load_annot_bed(args.promoter_bed, norm) if args.promoter_bed else None
    cann = load_annot_bed(args.cds_bed, norm) if args.cds_bed else None
    extra_info = ""
    if pann is not None:
        extra_info += "；启动子 %d" % len(pann)
    if cann is not None:
        extra_info += "；CDS %d" % len(cann)
    print("注释区间染色体数: 基因区 %d%s" % (len(gann), extra_info))
    hit = 0
    for c, _, _, _ in poss:
        key = norm(c) if norm else c
        if key in gann:
            hit += 1
    if hit < n_main:
        print("[WARN] 仅 %d/%d 条正样本染色体能在基因注释中找到"
              "（染色体名不一致？可试 --norm-chr strip_chr）" % (hit, n_main))

    bed_keys, bed_pos = read_bed(args.bed)
    fa_keys = {(c, s, e) for c, s, e, _ in poss}
    miss_bed = len(fa_keys - set(bed_keys))
    extra_bed = len(set(bed_keys) - fa_keys)
    if miss_bed or extra_bed:
        print("[WARN] bed 与 positive.fa 集合不一致：fa 有而 bed 无 %d 条；bed 有而 fa 无 %d 条。" % (miss_bed, extra_bed))
    # 距离约束索引（bed ∪ fa；按 --dist-mode 选对象：breakpoint=断点 s/e，locus=位点区间）
    if args.dist_mode == "breakpoint":
        pts = defaultdict(set)
        for c, lst in bed_pos.items():
            if c in sizes:
                for s2, e2 in lst:
                    pts[c].add(s2)
                    pts[c].add(e2)
        for c, s, e, _ in poss:
            pts[c].add(s)
            pts[c].add(e)
        dist_idx = {c: build_index(sorted((p, p + 1) for p in ps)) for c, ps in pts.items()}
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
        dist_idx = {c: build_index(dist_pos[c]) for c in dist_pos}
    else:
        dist_pos = {}
        for c, lst in bed_pos.items():
            if c in sizes:
                dist_pos.setdefault(c, []).extend(lst)
        for c, s, e, _ in poss:
            dist_pos.setdefault(c, []).append((s, e))
        dist_idx = {c: build_index(dist_pos[c]) for c in dist_pos}
    _dm_name = {"breakpoint": "位点断点(s/e)", "locus": "位点区间[s,e)",
                "seq": "正样本序列(断点两侧各 %dbp)" % (args.seq_len // 2)}[args.dist_mode]
    print("距离约束: 距%s ≥ %dbp（--dist-mode=%s；候选只在同染色体采样）"
          % (_dm_name, MIN_DIST, args.dist_mode))

    # GC 区间（同 06_负样本_严格.py：min−1 ~ max+1）
    gcs = [g for _, _, _, g in poss]
    gc_min, gc_max = min(gcs), max(gcs)
    print("正样本 GC 范围: %.1f%% ~ %.1f%%（负样本过滤区间 [%.1f, %.1f]）"
          % (gc_min, gc_max, gc_min - 1, gc_max + 1))

    # 区域类 = 固定顺序（按模式裁剪）
    classes = CLASS_ORDER if pann is not None else ["gene", "inter"]

    # 正样本（位点级）目标计数
    cell_target = defaultdict(int)     # (chrom, class) → n
    for c, s, e, _ in poss:
        key = norm(c) if norm else c
        gi = gann.get(key, {}).get("idx", ())
        if overlaps(s, e, gi):
            cls = "gene"
        elif pann is not None and overlaps(s, e, pann.get(key, {}).get("idx", ())):
            cls = "prom"
        else:
            cls = "inter"
        cell_target[(c, cls)] += 1
    total_target = sum(cell_target.values())
    print("分层目标: 共 %d（按 染色体×区域类 格子 %d 个）" % (total_target, len(cell_target)))
    for cl in classes:
        pn = sum(cell_target.get((c, cl), 0) for c in sorted({k[0] for k in cell_target}))
        if pn:
            print("  正样本 %s(位点级): %d (%.2f%%)" % (CLASS_CN[cl], pn, pn / n_main * 100))

    # ---- 2. 分层采样（逐格子：候选池跨轮保留 + 严格过滤）
    # 2026-09-07 审查优化：每格子候选去重后跨轮保留——窗口在入池时完成 N/GC/类别过滤，
    # bwa 重复区判定失败者永久出局（不再抽取）；紧空间不因"单轮候选丢弃"浪费已提取窗口，
    # 格子能填满与否只取决于真实存在的合格窗口数。
    accepted = defaultdict(list)       # (chrom, class) → [(c,s,e)]（最终负样本）
    ready = defaultdict(list)          # (chrom, class) → 已过滤、待 bwa 判定的候选
    seen = defaultdict(set)            # (chrom, class) → 已出现的 (s,e)（含失败，去重用）

    def top_up(cell, n_want):
        """为该格子抽取并过滤新候选入 ready（类别定向/通用采样 + 去重 + N/GC 过滤）；返回新增数。"""
        chrom, cl = cell
        key = norm(chrom) if norm else chrom
        d_idx = dist_idx[chrom]
        chrom_len = sizes[chrom]
        seen_c = seen[cell]
        batch = []
        if cl == "gene":
            for _ in range(n_want * 4 + 40):
                if len(batch) >= n_want:
                    break
                w = draw_window_from_ann(chrom, chrom_len, args.seq_len, rng, gann, d_idx)
                if w is None:
                    break
                if w in seen_c:
                    continue
                seen_c.add(w)
                batch.append((chrom, w[0], w[1]))
        elif cl == "prom":
            g_idx = gann.get(key, {}).get("idx", ())
            for _ in range(n_want * 4 + 40):
                if len(batch) >= n_want:
                    break
                w = draw_window_from_ann(chrom, chrom_len, args.seq_len, rng, pann, d_idx,
                                         avoid_idx=g_idx)
                if w is None:
                    break
                if w in seen_c:
                    continue
                seen_c.add(w)
                batch.append((chrom, w[0], w[1]))
        else:  # inter：通用采样 + 重叠过滤（不得碰基因体/启动子）
            g_idx = gann.get(key, {}).get("idx", ())
            p_idx = pann.get(key, {}).get("idx", ()) if pann is not None else ()
            stall = 0
            for _ in range(40):
                if len(batch) >= n_want:
                    break
                cands = gen_candidate_windows(chrom, n_want, chrom_len, args.seq_len, rng, *d_idx)
                if not cands:
                    break
                before = len(batch)
                for c2, s2, e2 in cands:
                    if len(batch) >= n_want:
                        break
                    w = (s2, e2)
                    if w in seen_c:
                        continue
                    if overlaps(s2, e2, g_idx) or (pann is not None and overlaps(s2, e2, p_idx)):
                        continue
                    seen_c.add(w)
                    batch.append((c2, s2, e2))
                if len(batch) == before:      # 一轮无新增 → 空间已饱和
                    stall += 1
                    if stall >= 2:
                        break
        if not batch:
            return 0
        seqs = extract_windows(args.ref, batch)
        n_add = 0
        for (c2, s2, e2), seq in zip(batch, seqs):
            if seq is None or len(seq) != args.seq_len:
                continue
            seq = seq.upper()
            if "N" in seq:
                continue
            g = gc(seq)
            if g < gc_min - 1 or g > gc_max + 1:
                continue
            ready[cell].append((c2, s2, e2))
            n_add += 1
        return n_add

    empty_rounds = 0
    for rnd in range(NEG_ROUNDS):
        todo_cells = [k for k in cell_target if len(accepted[k]) < cell_target[k]]
        if not todo_cells:
            break
        n_new = 0
        for chrom in sorted({k[0] for k in todo_cells}):
            for cl in classes:
                cell = (chrom, cl)
                need = cell_target[cell] - len(accepted[cell])
                if need <= 0:
                    continue
                # 贪心填充：消耗 ready（bwa 判定）→ 不足则补候选，直到格子满或空间/注释耗尽
                while need > 0:
                    if ready[cell]:
                        chunk = ready[cell][:BWA_CHUNK]
                        del ready[cell][:BWA_CHUNK]
                        reps = mark_repeat(args.ref, chunk)
                        for w, isrep in zip(chunk, reps):
                            if isrep:
                                continue      # 永久出局（seen 已记录，不再抽取）
                            if need <= 0:
                                break
                            accepted[cell].append(w)
                            need -= 1
                            n_new += 1
                        continue
                    added = top_up(cell, max(need * NEG_MULT, 200))
                    if added == 0:
                        break
        done = sum(1 for k in cell_target if len(accepted[k]) >= cell_target[k])
        print("  轮%d: 新增 %d（%d/%d 格完成）" % (rnd + 1, n_new, done, len(cell_target)))
        if n_new == 0:
            empty_rounds += 1
            if empty_rounds >= 2:      # 连续两轮无进展才中止（单轮空转可能只是随机波动）
                break
        else:
            empty_rounds = 0

    # ---- 3. 完整性校验
    deficits = [(k, cell_target[k] - len(accepted[k])) for k in cell_target
                if len(accepted[k]) < cell_target[k]]
    if deficits:
        msg = "；".join("%s/%s 缺 %d" % (k[0], CLASS_CN[k[1]], d) for k, d in deficits[:10])
        sys.exit("!! 1:1 失败：仍有 %d 个格子未填满（共缺 %d 条）。%s。"
                 "请先检查注释 bed 染色体名（--norm-chr）与 --gene-bed/--promoter-bed 路径，"
                 "再考虑调大 NEG_MULT/NEG_ROUNDS。" % (len(deficits), sum(d for _, d in deficits), msg))

    # ---- 4. QC 统计（位点级正样本 vs 窗口级负样本）
    n_all = n_main
    half = args.seq_len // 2
    print("== QC：区域占比（分层目标=正样本位点级；负样本为窗口级）==")
    pos_win_gene = 0
    for c, s, e, _ in poss:
        cn = norm(c) if norm else c
        gi = gann.get(cn, {}).get("idx", ())
        if overlaps(s - half, s, gi) or overlaps(e, e + half, gi):
            pos_win_gene += 1
    print("  （参考）正样本窗口级基因区占比: %.1f%%（%d/%d）"
          % (pos_win_gene / n_all * 100, pos_win_gene, n_all))
    chroms = sorted({k[0] for k in cell_target})
    for cl in classes:
        pn = sum(cell_target.get((c, cl), 0) for c in chroms)
        nn = sum(len(accepted.get((c, cl), ())) for c in chroms)
        print("  %s: 正样本(位点级) %d (%.2f%%) | 负样本(窗口级) %d (%.2f%%)"
              % (CLASS_CN[cl], pn, pn / n_all * 100, nn, nn / n_all * 100))
    if cann is not None:
        pc = 0
        for c, s, e, _ in poss:
            cn = norm(c) if norm else c
            if overlaps(s, e, cann.get(cn, {}).get("idx", ())):
                pc += 1
        negs = [(c, s, e) for lst in accepted.values() for (c, s, e) in lst]
        nc = 0
        for c, s, e in negs:
            cn = norm(c) if norm else c
            if overlaps(s, e, cann.get(cn, {}).get("idx", ())):
                nc += 1
        print("  CDS 重叠率（QC 参考）: 正样本 %.2f%% (%d/%d) | 负样本 %.2f%% (%d/%d)"
              % (pc / n_all * 100, pc, n_all, nc / len(negs) * 100, nc, len(negs)))

    # ---- 5. 写 FA
    all_neg = []
    for cl in classes:
        for c in sorted({k[0] for k in cell_target}):
            all_neg.extend(accepted[(c, cl)])
    rng.shuffle(all_neg)
    if len(all_neg) != n_all:
        sys.exit("!! 内部错误：负样本 %d != 正样本 %d" % (len(all_neg), n_all))
    seqs = extract_windows(args.ref, all_neg)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fo:
        for i, ((c, s, e), seq) in enumerate(zip(all_neg, seqs)):
            if seq is None or len(seq) != args.seq_len or "N" in seq.upper():
                sys.exit("!! 内部错误：输出窗口 %d 提取失败/含N（%s:%d-%d）" % (i, c, s, e))
            fo.write(">%s_neg%d_%s:%s-%d-%d\n%s\n" % (args.name, i, args.name, c, s, e, seq.upper()))
    print("== 完成：%d 负样本（1:1 ✓，区域分层匹配）-> %s ==" % (len(all_neg), args.out))


if __name__ == "__main__":
    main()
