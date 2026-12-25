#!/usr/bin/env python3
"""负样本构建（严格版 · 任意长度）：与正样本 1:1。

规则：
  - 100% 非重复区 + GC 含量匹配正样本（±范围）；距正样本 ≥500bp；染色体分布与正样本一致；仅主染色体
  - --te 比例（测试集）：其余比例从 TE 注释（RepeatMasker/TE bed）采样作高难度诱饵，过滤含 N
非重复区判定：区间两侧翼 50bp bwa aln 回贴参考，MAPQ==0(非唯一) 视为重复区剔除。
候选长度为 SEQLEN（-l SEQLEN，输出 seq[:SEQLEN]），由 --seq-len 指定，默认 600。
中间文件写入系统临时目录并按「长度 + 进程号」命名（并行/多用户互不覆写）。
禁入区间是「正样本序列区间」（两断点处各 SEQLEN/2 bp 的左翼/右翼，再各外扩 MIN_DIST），不是整个 [s,e)；
区间重叠用「起点数组 + 前缀最大终点(pme)」判断；候选池 seed 用 zlib.crc32（禁 hash()）；候选只从正样本所在染色体抽。

水稻、拟南芥的严格背景含 30% TE 诱饵；这两个物种的特征匹配对照（06_负样本_GC含量.py、06_负样本_区域匹配.py、
06_负样本_基序植入_v2.py，加 --te 0.3 --te-bed …）同样保留这 30% 诱饵：
  te_decoys()          生成诱饵（与本脚本带 --te-only 单独运行一次等价）
  compose_te()         把对照脚本建好的特征匹配窗口与诱饵合成一份负样本（按分层键抽取 + 打乱），并给出 origin 表
  main() 自身的用法、参数和输出不变。

用法:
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
    """可执行文件查找：① 环境变量 <NAME 大写>（如 SAMTOOLS / BWA / BEDTOOLS）显式指定；② PATH（激活 eccdna_shortread 环境即可）。"""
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

    位点 bed 的 [s,e) 是一个 eccDNA 的两个断点，e-s 是环的内部长度（内部根本不是正样本）。
    正样本序列只在这两个断点处各 flank bp：
        左翼 [s-flank, s)   +   右翼 (e, e+flank]
    所以「距正样本 ≥MIN_DIST」的禁入区应当是这两段各外扩 MIN_DIST，而不是整个 [s,e)。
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

    用「起点数组 + 前缀最大终点(pme)」判断重叠（正样本序列区间大量重叠，只查 starts 的相邻区间不够），O(log n)。
    pos_starts 由调用方预建，不在热循环里重建列表。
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
    """按染色体名生成确定性 seed（zlib.crc32，跨进程/版本/平台稳定；禁 CPython hash(str)）。"""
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
    return [rep.get(idx, {}).get("L") or rep.get(idx, {}).get("R") for idx in range(len(regions))]  # 取不到 SAM 记录时返回 None → 按非重复保留（宽松口径，与服务器版一致）




def te_decoy_block(ref, te_bed, sizes, pos_idx, n_te):  # 供特征匹配对照脚本调用的诱饵部分
    """TE 诱饵负样本：main() 里「TE 诱饵负样本（可选）」一段移出，main() 与 te_decoys() 共用。
    代码、打印和所用的随机数（模块级 random）都不变。返回 [(chrom, s, e, seq)]。"""
    te_selected = []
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
        subprocess.run([BEDTOOLS, "intersect", "-a", candbed, "-b", te_bed, "-u"],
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
            seq = extract_seqs(ref, [(c, s, e)])[0]
            if seq is None or "N" in seq or len(seq) < SEQLEN:
                continue
            te_selected.append((c, s, e, seq))
        if len(te_selected) < n_te:
            print("  TE 第 %d 轮未补齐（%d/%d，池 %d），扩池重试"
                  % (attempt, len(te_selected), n_te, max(n_te * mult, 50000)))
        mult *= 4
    print("TE 诱饵负样本: %d (目标 %d)" % (len(te_selected), n_te))
    return te_selected


def te_decoys(ref, seq_len, beds, te, te_bed):
    """生成一份负样本里的 TE 诱饵部分，规则与本脚本为水稻、拟南芥主评测生成诱饵时完全相同
    （等价于本脚本带 --te-only 单独运行一次：不做非重复区部分，只抽诱饵）。

    水稻、拟南芥的严格背景 = (1 - te) 的严格背景窗口 + te 的 TE 诱饵窗口；这两个物种的特征匹配对照
    （06_负样本_GC含量.py、06_负样本_区域匹配.py、06_负样本_基序植入_v2.py）同样保留 te 的诱饵，
    由它们在建完特征匹配窗口后调用本函数，再用 compose_te() 合成。
    参数：ref 参考基因组；seq_len 窗口长度；beds 正样本 bed（列表，同 --bed）；te 诱饵比例；te_bed TE 注释 bed。
    条数 = N - round(N × (1 - te))，N 为正样本（主染色体）条数。
    返回 [(chrom, s, e, seq)]，顺序即 --te-only 输出文件里的顺序。调用前后的全局随机数状态和 SEQLEN 都恢复原样。"""
    global SEQLEN
    state, seqlen = random.getstate(), SEQLEN
    try:
        SEQLEN = seq_len
        random.seed(42)
        loci, pos_by_chrom = read_pos(beds)
        pos_idx = build_pos_index(expand_to_seq_intervals(pos_by_chrom, SEQLEN // 2))
        sizes = make_sizes(ref)
        sizes = {c: L for c, L in sizes.items() if c in pos_by_chrom}
        n_te = len(loci) - int(round(len(loci) * (1 - te)))
        te_selected = te_decoy_block(ref, te_bed, sizes, pos_idx, n_te)
        random.shuffle(te_selected)          # 与 main()「合并输出」的打乱一致（--te-only 时非重复区部分为空）
        return te_selected
    finally:
        SEQLEN = seqlen
        random.setstate(state)


def stratified_sample(labels, target, seed_key):
    """按分层配额随机抽取：labels 为每个元素的分层键，各层配额 = 各层现有数 × (target / 总数)（最大余数法），
    层内用 random.Random(seed_key) 抽取。返回按原下标升序排列的 [(原下标, 分层键)]。"""
    groups = defaultdict(list)
    for index, lab in enumerate(labels):
        groups[lab].append(index)
    left = {key: len(value) for key, value in groups.items()}
    assigned = {key: 0 for key in left}
    remaining = min(target, sum(left.values()))
    while remaining > 0:
        active = [key for key in sorted(left, key=str) if left[key] > 0]
        total = sum(left[key] for key in active)
        take = min(remaining, total)
        base = {key: left[key] * take // total for key in active}
        rest = {key: left[key] * take % total for key in active}
        for key in active:
            assigned[key] += base[key]
            left[key] -= base[key]
        remaining -= sum(base.values())
        for key in sorted(active, key=lambda k: (-rest[k], str(k))):
            if remaining <= 0:
                break
            if left[key] > 0:
                assigned[key] += 1
                left[key] -= 1
                remaining -= 1
    rng = random.Random(seed_key)
    chosen = []
    for lab in sorted(groups, key=str):
        chosen.extend((index, lab) for index in sorted(rng.sample(groups[lab], assigned[lab])))
    return chosen


def compose_te(records, labels, decoys, name, sample_seed, shuffle_seed):
    """把特征匹配对照的全部负样本与 TE 诱饵按主评测的构成合成一份负样本（总数不变，仍与正样本 1:1）：
    诱饵全部保留（te_decoys() 的返回值），特征匹配窗口按分层键随机抽取「总数 - 诱饵数」条，再整体打乱。

    records: [(chrom, s, e, seq)]，对照脚本建好的全部特征匹配负样本；
    labels:  与 records 等长的分层键（GC 匹配按 GC 含量 0.1 个百分点一档，区域匹配按 染色体 × 区域类，基序植入按染色体）；
    decoys:  te_decoys() 的返回值；name: 写入 header 的名称；sample_seed、shuffle_seed: 抽样与打乱各自所用的随机种子（字符串）。
    返回 (negative.fa 文本, negative.fa.origin.tsv 文本)。origin 表逐条给出 序号、染色体、起点、终点、来源（feature / te_decoy）、分层键。"""
    if len(records) != len(labels):
        raise ValueError("records 与 labels 长度不同：%d / %d" % (len(records), len(labels)))
    n_total, n_decoy, width = len(records), len(decoys), len(records[0][3])
    if n_decoy == 0:
        raise ValueError("没有 TE 诱饵")
    if n_decoy > n_total:
        raise ValueError("TE 诱饵 %d 条多于负样本总数 %d 条" % (n_decoy, n_total))
    chosen = stratified_sample(labels, n_total - n_decoy, sample_seed)
    items = [(records[index][3], records[index][0], records[index][1], records[index][2], 'feature',
              '|'.join(str(x) for x in (lab if isinstance(lab, tuple) else (lab,))[1:])) for index, lab in chosen]
    items += [(seq[:width], c, s, e, 'te_decoy', 'TE') for c, s, e, seq in decoys]
    order = list(range(len(items)))
    random.Random(shuffle_seed).shuffle(order)
    fasta, origin = [], ['index\tchrom\tstart\tend\tsource\tgroup']
    for k, index in enumerate(order):
        seq, chrom, start, end, source, group = items[index]
        fasta.append('>%s_neg%d_%s:%s-%d-%d\n%s\n' % (name, k, name, chrom, start, end, seq))
        origin.append('%d\t%s\t%d\t%d\t%s\t%s' % (k, chrom, start, end, source, group))
    return ''.join(fasta), '\n'.join(origin) + '\n'


def te_seeds(key, split):
    """由种子键和切分名得到抽样、打乱两个随机种子。key 的写法是「整数种子|物种键|对照键」，如 '42|AT|negGC'；
    切分为 'train' 时 → 抽样 '42|AT|negGC|train'，打乱 '42|shuffle|AT|negGC|train'。"""
    parts = key.split('|')
    return '%s|%s' % (key, split), '|'.join([parts[0], 'shuffle'] + parts[1:] + [split])

TE_HELP = ("TE 诱饵比例（如 0.3）。水稻、拟南芥的严格背景含 30%% TE 诱饵，这两个物种的特征匹配对照同样保留："
          "建完特征匹配窗口后，按本比例换成 TE 诱饵（规则见 06_负样本_严格.py），其余物种不传本参数")


def te_arguments(parser):
    """三个特征匹配对照脚本（06_负样本_GC含量.py、06_负样本_区域匹配.py、06_负样本_基序植入_v2.py）共用：
    给 argparse 加上 --te、--te-bed、--te-seed-key。"""
    parser.add_argument("--te", type=float, default=0.0, help=TE_HELP)
    parser.add_argument("--te-bed", default=None, help="TE 注释 bed（与 --te 一起给）")
    parser.add_argument("--te-seed-key", default=None,
                        help="诱饵合成时分层抽样、打乱所用随机种子的键「整数种子|物种键|对照键」，默认「<--seed>|<--name>」")
    return parser


def write_te(out, ref, seq_len, beds, te, te_bed, records, labels, name, seed, seed_key):
    """特征匹配对照脚本建完特征匹配窗口后调用：生成 TE 诱饵、按分层键抽取特征匹配窗口、打乱，
    写出 negative.fa 和 negative.fa.origin.tsv（切分名取自输出路径的上一级目录，如 …/<数据集>/train/negative.fa）。
    records: [(chrom, s, e, seq)]，顺序须与不带 --te 时写出的 negative.fa 相同；labels: 等长的分层键；name: --name。
    返回 (特征匹配条数, 诱饵条数)。"""
    split = os.path.basename(os.path.dirname(os.path.abspath(out)))
    decoys = te_decoys(ref, seq_len, beds, te, te_bed)
    fasta, origin = compose_te(records, labels, decoys, "%s-%s" % (name, split),
                               *te_seeds(seed_key or "%s|%s" % (seed, name), split))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", newline="\n") as fo:
        fo.write(fasta)
    with open(out + ".origin.tsv", "w", newline="\n") as fo:
        fo.write(origin)
    return len(records) - len(decoys), len(decoys)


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
    if args.seq_len:  # --seq-len 覆盖模块常量；不传时行为与加参数前逐字节一致
        SEQLEN = args.seq_len
    print("负样本序列长度 SEQLEN=%d" % SEQLEN, flush=True)
    random.seed(42)

    loci, pos_by_chrom = read_pos(args.bed)
    pos_idx = build_pos_index(expand_to_seq_intervals(pos_by_chrom, SEQLEN // 2))  # 索引建在正样本序列区间上，不是整个 [s,e)
    total_pos = len(loci)
    print("正样本(主染色体): %d" % total_pos)
    sizes = make_sizes(args.ref)
    sizes = {c: L for c, L in sizes.items() if c in pos_by_chrom}  # 候选只从正样本所在染色体抽，保证正负样本的基因组范围一致
    print("主染色体: %s" % ",".join(sizes.keys()))

    pos_gc = []  # 正样本 GC 范围（从正样本 fasta 计算）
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

    n_neg_total = total_pos  # 染色体分层目标（按正样本分布）
    n_main = int(round(n_neg_total * (1 - args.te)))
    n_te = n_neg_total - n_main
    chrom_count = defaultdict(int)
    for c, s, e in loci:
        chrom_count[c] += 1
    target_per_chrom = {}
    for c, n in chrom_count.items():
        target_per_chrom[c] = max(1, int(round(n_main * n / total_pos)))

    selected = []  # 非重复区负样本（逐染色体）；(chrom, s, e, seq)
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

    te_selected = []  # TE 诱饵负样本（可选）：候选池按需重试（每轮换 seed、池子 ×4，直到补齐或达 8 轮上限）
    if args.te and args.te_bed:
        te_selected = te_decoy_block(args.ref, args.te_bed, sizes, pos_idx, n_te)

    all_neg = selected + te_selected  # 合并输出
    random.shuffle(all_neg)
    with open(args.out, "w") as fo:
        for i, (c, s, e, seq) in enumerate(all_neg):
            fo.write(">%s_neg%d_%s:%s-%d-%d\n%s\n" % (args.name, i, args.name, c, s, e, seq[:SEQLEN]))
    print("总计负样本: %d (目标 %d) -> %s" % (len(all_neg), n_neg_total, args.out))


if __name__ == "__main__":
    main()
