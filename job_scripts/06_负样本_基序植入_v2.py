#!/usr/bin/env python3
"""负样本_基序植入_v2.py —— 富集基序植入型负样本构建（控制变量 3/3）。

用途：在非重复区负样本的「类断点区」中植入与正样本同频的富集基序，检验模型是否过度依赖该基序。
基序来自图2.4 HOMER de novo 富集分析（断点 ±100bp 区，5/5 物种显著）。

设计决策：
  - 植入位置：负样本窗口【中心 ± --zone(默认100) bp】（正样本基序富集在断点区，= 600bp 构造序列中心 ±100bp）；负样本以窗口中心为「类断点区」。
  - 链方向：50% 概率植入反向互补。
  - 植入方式：替换式（不改变序列长度，不引入插入/缺失）；每条负样本至多 1 拷贝。
  - 剂量：不直接抄 HOMER 的 target_pct，而是在输入 positive.fa 上实测中心区含基序的正样本比例 p；
    目标 = round(n·p·--dose-scale) 条负样本含基序。原生校正：最终含基序条数 = 原生条数 + 在无原生基序的负样本中植入 (目标 − 原生条数) 条。
  - 植入后复核 GC：若窗口 GC 被推出正样本 [min−1, max+1] 区间，换位置/链/基序重试，多次失败则放弃该条并计数。

多基序并集剂量：--motif-consensus 可传多个（可重复），剂量 = 中心区含任一基序的正样本比例（并集）；
  植入 = 按各基序正样本命中率加权随机选基序，仍守「每条负样本 ≤1 拷贝」。
PFM 模型口径（--pfm-json，与 --motif-consensus 一一对应；自动兼容 4×L 碱基行 与 HOMER L×4 位置行）：
  命中判定 = PFM log-odds 双链扫描 ≥ max_score − --pfm-thr-drop（默认 4.0 bit）。
  纯 ACGT 基序可省略 PFM（视为精确匹配）；简并(IUPAC)基序一律不允许缺 PFM。
  未提供任何 --pfm-json → exact 模式（仅接受纯 ACGT 基序：精确串/正则双链，保守对照）。
--dose-scale 剂量倍率（默认 1.0）；--bg-gc 背景频率（默认 None=均匀 0.25；填物种基因组 GC% 则 A/T=(1-g)/2、C/G=g/2）；
--tolerance N（默认 0）：1:1 差 ≤N 条时豁免输出已采到部分，豁免是最后手段。

构建条件（与 06_负样本_严格.py 一轮同套过滤；距离对象例外：默认 --dist-mode breakpoint=断点 s/e）：
  1. 负样本总数 = 正样本总数（严格 1:1；逐染色体目标 = 该染色体正样本数）
  2. 100% 非重复区：窗口两侧翼 50bp bwa aln 回贴，MAPQ==0 → 剔除（判定在植入前完成）
  3. GC 含量落正样本 [min−1, max+1]%（植入后复核）
  4. 距同切分正样本 ≥ MIN_DIST(500)bp（对象由 --dist-mode 决定：breakpoint=位点断点 s/e（默认），
     locus=位点区间 [s,e)，seq=正样本序列）；仅主染色体；窗口完整且无 N；避开染色体两端
  5. 序列长度 = --seq-len

输出：negative.fa（header 沿用 06_负样本_严格.py 模板；整体打乱，不与正样本逐条对应）；
      stdout 剂量统计：模式（exact/pfm）、各基序正样本命中率、并集 p、负样本原生率 r、目标（含 scale）、植入条数、最终率与偏差、GC 越界回退/放弃条数。
TE 诱饵（水稻、拟南芥）：带 --te 0.3 --te-bed <TE 注释> 时，建完特征匹配窗口后按 06_负样本_严格.py 的同一套规则生成诱饵，
  特征匹配窗口按染色体分层随机抽取 (1 - te)，合成后的 negative.fa 总数不变（与正样本 1:1），另写 negative.fa.origin.tsv。其余物种不传 --te，行为不变。

运行环境: 任意 python3；参考基因组需 .fai；BWA_THREADS 环境变量可给 bwa aln 开多线程（默认 1；只提速、不改判定口径）。
"""

import argparse
import bisect
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
from collections import defaultdict

def find_tool(name):  # 环境/路径常量（与 06_负样本_严格.py 一致）
    """可执行文件查找：① 环境变量 <NAME 大写>（如 SAMTOOLS / BWA / BEDTOOLS）显式指定；② PATH（激活 eccdna_shortread 环境即可）。"""
    p = os.environ.get(name.upper())
    if p:
        return p
    w = shutil.which(name)
    if not w:
        raise RuntimeError("找不到可执行文件 %s：请激活 eccdna_shortread 环境，或设环境变量 %s=/path/to/%s"
                           % (name, name.upper(), name))
    return w


FLANK = 50
MIN_DIST = 500
BATCH = 2000      # 每批 faidx 区间数（>金标准 400：减少子进程开销，纯性能与口径无关）
NEG_ROUNDS = int(os.environ.get("NEG_ROUNDS", "8"))
NEG_MULT = int(os.environ.get("NEG_MULT", "8"))
BWA_CHUNK = 2000
EMBED_TRY = 40    # 单条植入的（位置×链×基序）尝试次数上限
PFM_SAMPLE_TRY = 200   # PFM 实例抽样"过阈"重试上限

HDR_RE = re.compile(r"^([^:]+):([^:]+):(\d+)-(\d+)$")   # 输入为去掉 '>' 的 header

IUPAC = {"A": "A", "C": "C", "G": "G", "T": "T",
         "R": "[AG]", "Y": "[CT]", "S": "[GC]", "W": "[AT]",
         "K": "[GT]", "M": "[AC]", "B": "[CGT]", "D": "[AGT]",
         "H": "[ACT]", "V": "[ACG]"}
IUPAC_CHARS = set(IUPAC)
COMP = {"A": "T", "C": "G", "G": "C", "T": "A"}
AMB = "RYSWKMBDHV"   # 简并字符


def is_main_chrom(name):  # 基础工具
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


def revcomp(seq):
    return "".join(COMP.get(b, "N") for b in reversed(seq.upper()))


def read_pos_fa(paths, seq_len):
    """解析 positive.fa → [(chrom,s,e,gc,seq)]（seq 保留供中心区基序扫描）。"""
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
        recs.append((m.group(2), int(m.group(3)), int(m.group(4)), gc(seq), seq))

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
    ps = sorted(intervals)
    starts = [x[0] for x in ps]
    ends = [x[1] for x in ps]
    pme, m = [], 0
    for e2 in ends:
        if e2 > m:
            m = e2
        pme.append(m)
    return starts, ends, pme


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


def faidx_regions(fa, regions):
    out = {}
    samtools = find_tool("samtools")
    for i in range(0, len(regions), BATCH):
        batch = regions[i:i + BATCH]
        proc = subprocess.run([samtools, "faidx", fa] + batch, capture_output=True, text=True)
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
    if not windows:
        return []
    bwa = find_tool("bwa")
    ids, queries = [], []
    for i, (c, s, e) in enumerate(windows):
        ids.append("L%d" % i)
        queries.append("%s:%d-%d" % (c, max(1, s - FLANK + 1), s))
        ids.append("R%d" % i)
        queries.append("%s:%d-%d" % (c, e + 1, e + FLANK))
    tmpfa = "/tmp/neg4_flank_%d.fa" % os.getpid()
    with open(tmpfa, "w") as f:
        seqmap = faidx_regions(ref, queries)
        for ident, q in zip(ids, queries):
            f.write(">%s\n%s\n" % (ident, seqmap.get(q, "")))
    try:
        bt = int(os.environ.get("BWA_THREADS", "1"))
        aln_cmd = [bwa, "aln"] + (["-t", str(bt)] if bt > 1 else []) + [ref, tmpfa]
        bwaout = subprocess.run(aln_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout  # bwa aln 的 stdout 是二进制 .sai：以字节流捕获后喂给 samse（勿用 text=True）
        sam_proc = subprocess.run([bwa, "samse", ref, "/dev/stdin", tmpfa],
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


def motif_regex(motif):  # 基序工具（v2：exact / PFM 双口径）
    """ACGT/IUPAC → 编译正则；禁 N。"""
    bad = [b for b in motif.upper() if b not in IUPAC_CHARS]
    if bad:
        sys.exit("!! 基序含不合法碱基 %s（仅允许 ACGT + IUPAC 简并 RYSWKMBDHV，禁 N）" % sorted(set(bad)))
    if "N" in motif.upper():
        sys.exit("!! 基序不允许含 N")
    return re.compile("".join(IUPAC[b] for b in motif.upper()))


def parse_pfm_json(s, length, label):
    """PFM JSON → {base: [p_i]}，逐【列】(=motif 位置) 归一化。
    自动兼容两种形状：① 4×L（碱基行 A,C,G,T × 位置列，unit 构造即此）；② L×4
    （位置行 × 碱基列 A,C,G,T——HOMER .motif 与 fig2_homer_{sp}.csv 的 pfm 列即此形状）。
    按列归一化（勿按行求和，会把概率减半）。"""
    try:
        raw = json.loads(s)
    except ValueError:
        sys.exit("!! %s 的 --pfm-json 不是合法 JSON" % label)
    ok1 = len(raw) == 4 and all(len(r) == length for r in raw)
    ok2 = len(raw) == length and all(len(r) == 4 for r in raw)
    if not (ok1 or ok2):
        sys.exit("!! %s 的 --pfm-json 形状应为 4×%d（碱基行）或 %d×4（位置行，HOMER 格式）"
                 % (label, length, length))
    if ok1:
        rows = raw                          # 碱基行 × 位置列
    else:
        rows = [[raw[j][i] for j in range(length)] for i in range(4)]   # 转置为碱基行
    pfm = {b: [0.0] * length for b in "ACGT"}
    for j in range(length):
        tot = sum(max(0.0, float(rows[i][j])) for i in range(4))
        if tot <= 0:
            sys.exit("!! %s 的 --pfm-json 第 %d 列全为 0" % (label, j))
        for i, b in enumerate("ACGT"):
            pfm[b][j] = max(0.0, float(rows[i][j])) / tot
    return pfm


def bg_probs(bg_gc):
    """背景频率 {A,T,C,G}；默认均匀 0.25；给 GC% 则 A/T=(1-g)/2、C/G=g/2。"""
    if bg_gc is None:
        return {"A": 0.25, "C": 0.25, "G": 0.25, "T": 0.25}
    if not (0.0 < bg_gc < 1.0):
        sys.exit("!! --bg-gc 应为 0~1 的小数（如 0.35），或省略用均匀背景")
    at = (1.0 - bg_gc) / 2.0
    cg = bg_gc / 2.0
    return {"A": at, "C": cg, "G": cg, "T": at}


def build_motif_specs(consensuses, pfm_jsons, drop, bg):
    """返回 [spec]；spec = {consensus, ml, kind:'exact'|'pfm', rx?, lo?, maxs?, drop?}。
    - kind=exact：精确串/正则双链匹配（仅纯 ACGT 基序）
    - kind=pfm：PFM log-odds 双链扫描，命中 = best ≥ maxs − drop
    模式：任一基序给了 PFM → pfm 模式；全未给 → exact 模式。
    **无 PFM 的简并(IUPAC)基序一律报错**（两种模式都禁止——exact 的植入实例即 consensus 原文，
    会把 R/Y/W 等非 ACGT 字符写入序列造成污染且检测不到、剂量虚高）。"""
    motifs = [m.upper() for m in consensuses]
    if not motifs or any(not m for m in motifs):
        sys.exit("!! --motif-consensus 为空")
    for m in motifs:
        bad = [b for b in m if b not in IUPAC_CHARS or b == "N"]
        if bad:
            sys.exit("!! 基序 %s 含不合法碱基 %s（仅 ACGT + IUPAC 简并，禁 N）" % (m, sorted(set(bad))))
    n = len(motifs)
    if len(pfm_jsons) > n:
        sys.exit("!! --pfm-json 数量(%d) 多于 --motif-consensus 数量(%d)" % (len(pfm_jsons), n))
    missing_amb = [m for k, m in enumerate(motifs)
                   if k >= len(pfm_jsons) and any(b in AMB for b in m)]
    if missing_amb:
        sys.exit("!! 简并(IUPAC)基序缺 --pfm-json：%s（简并基序必须给 PFM；纯 ACGT 基序可省略 "
                 "PFM 视为精确匹配）" % "、".join(missing_amb))
    specs = []
    for i, m in enumerate(motifs):
        pfm = parse_pfm_json(pfm_jsons[i], len(m), m) if i < len(pfm_jsons) else None
        if pfm is not None:
            lo = {b: [math.log2(p / bg[b]) if p > 0 else -50.0 for p in row]
                  for b, row in pfm.items()}
            maxs = sum(max(lo[b][j] for b in "ACGT") for j in range(len(m)))
            am = "".join(max("ACGT", key=lambda b: lo[b][j]) for j in range(len(m)))  # 每位置最优碱基串（HOMER consensus 通常即此）：zone 含其精确串 ⇒ 必过阈（预筛用）
            specs.append({"consensus": m, "ml": len(m), "kind": "pfm",
                          "pfm": pfm, "lo": lo, "maxs": maxs, "drop": drop, "am": am})
        else:
            specs.append({"consensus": m, "ml": len(m), "kind": "exact",
                          "rx": motif_regex(m)})
    return specs


def spec_hit(zone_seq, spec):
    """zone_seq（中心区切片）是否命中 spec（双链）。
    kind=exact：精确串/正则；kind=pfm：log-odds 双链扫描 ≥ maxs − drop（先做最优串预筛提速）。"""
    if spec["kind"] == "exact":
        rx = spec["rx"]
        return rx.search(zone_seq) is not None or rx.search(revcomp(zone_seq)) is not None
    lo, maxs, drop, ml = spec["lo"], spec["maxs"], spec["drop"], spec["ml"]
    am = spec["am"]
    if am:
        rc = revcomp(zone_seq)
        if am in zone_seq or am in rc:
            return True
    best = -1e18
    for s in (zone_seq, revcomp(zone_seq)):
        for j in range(0, len(s) - ml + 1):
            sc = 0.0
            for k in range(ml):
                b = s[j + k]
                if b not in lo:
                    sc = None  # v2 兜底：序列含非 ACGT 碱基（IUPAC 简并码或 revcomp 兜出的 N）时该 offset 判为不命中并跳过
                    break
                sc += lo[b][k]
            if sc is not None and sc > best:
                best = sc
    return best >= maxs - drop


def spec_instance(spec, rng):
    """生成一个"必命中"实例：exact=consensus 原样；pfm=按列抽样并过阈（重试上限内）。"""
    if spec["kind"] == "exact":
        return spec["consensus"]
    lo, maxs, drop, ml = spec["lo"], spec["maxs"], spec["drop"], spec["ml"]
    bases = "ACGT"
    for _ in range(PFM_SAMPLE_TRY):
        inst = []
        for j in range(ml):
            col = [spec["pfm"][b][j] for b in bases]
            r = rng.random() * sum(col)
            acc, pick = 0.0, "A"
            for b, pr in zip(bases, col):
                acc += pr
                if r <= acc:
                    pick = b
                    break
            inst.append(pick)
        inst = "".join(inst)
        sc = 0.0
        for k, b in enumerate(inst):
            sc += lo[b][k]
        if sc >= maxs - drop:
            return inst
    sys.exit("!! %s 的 PFM 抽样 %d 次均不过阈（阈值过高？drop=%.1f）——请调大 --pfm-thr-drop"
             % (spec["consensus"], PFM_SAMPLE_TRY, drop))


def load_strict():  # 主流程
    """取同目录 06_负样本_严格.py 里的诱饵函数（文件名以数字开头，不能直接 import）。"""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "strict_background", os.path.join(os.path.dirname(os.path.abspath(__file__)), "06_负样本_严格.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    ap = argparse.ArgumentParser(description="二轮负样本：富集基序植入 v2（多基序并集 + PFM 口径）")
    ap.add_argument("--name", required=True)
    ap.add_argument("--ref", required=True, help="参考基因组 fasta（需 .fai）")
    ap.add_argument("--bed", action="append", required=True, help="正样本 bed（可多个）")
    ap.add_argument("--pos-fa", action="append", required=True, help="正样本 fasta（可多个）")
    ap.add_argument("--motif-consensus", action="append", required=True,
                    help="植入基序 consensus（可重复传多个=并集；ACGT/IUPAC，禁 N）")
    ap.add_argument("--pfm-json", action="append", default=[],
                    help="PFM JSON（与 --motif-consensus 一一对应；自动兼容 4×L 碱基行 与 HOMER "
                         "L×4 位置行两种形状，fig2_homer_{sp}.csv 的 pfm 列为后者）；"
                         "给任一 PFM 即启用 PFM 口径；纯 ACGT 基序可省略（精确匹配）")
    ap.add_argument("--pfm-thr-drop", type=float, default=4.0,
                    help="PFM 命中阈值：得分 ≥ max_score − drop（bits；默认 4.0，可校准；0=仅最优匹配）")
    ap.add_argument("--bg-gc", type=float, default=None,
                    help="PFM 打分背景 GC（0~1，如 0.35；默认 None=均匀 0.25）")
    ap.add_argument("--dose-scale", type=float, default=1.0,
                    help="剂量倍率：目标 = round(n·p·scale)（默认 1.0；剂量-响应实验用 0.5/2 等）")
    ap.add_argument("--tolerance", type=int, default=0,
                    help="1:1 豁免阈值：差 ≤N 条时输出已采到部分（默认 0=严格；与 06_负样本_GC含量.py "
                         "同构，2026-09-07 用户批准：豁免是最后手段，能严格就严格）")
    ap.add_argument("--zone", type=int, default=100, help="中心 ±zone bp 为植入/检测区（默认 100）")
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
    ap.add_argument("--te", type=float, default=0.0,
                    help="TE 诱饵比例（如 0.3）。水稻、拟南芥的严格背景含 30%% TE 诱饵，这两个物种的对照同样保留："
                         "建完特征匹配窗口后按本比例换成 TE 诱饵（规则见 06_负样本_严格.py）；其余物种不传")
    ap.add_argument("--te-bed", default=None, help="TE 注释 bed（与 --te 一起给）")
    ap.add_argument("--te-seed-key", default=None,
                    help="诱饵合成时分层抽样、打乱所用随机种子的键「整数种子|物种键|对照键」，默认「<--seed>|<--name>」")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    if args.dose_scale <= 0:
        sys.exit("!! --dose-scale 必须 > 0")

    bg = bg_probs(args.bg_gc)
    specs = build_motif_specs(args.motif_consensus, args.pfm_json, args.pfm_thr_drop, bg)
    mode = "pfm" if any(s["kind"] == "pfm" for s in specs) else "exact"
    ml_max = max(s["ml"] for s in specs)
    print("基序集(%s 模式): %s" % (mode, " | ".join(
        "%s(%dbp%s)" % (s["consensus"], s["ml"],
                        ",PFM drop%.1f" % args.pfm_thr_drop if s["kind"] == "pfm" else ",精确")
        for s in specs)))

    poss = read_pos_fa(args.pos_fa, args.seq_len)  # 1. 正样本与中心区剂量实测（并集）
    n_raw = len(poss)
    sizes = make_sizes(args.ref)
    poss = [r for r in poss if r[0] in sizes]
    n_main = len(poss)
    print("正样本 fa 记录: %d；主染色体且参考内有: %d（跳过: %d）" % (n_raw, n_main, n_raw - n_main))
    if n_main == 0:
        sys.exit("无可用正样本，退出")

    seq_len = args.seq_len
    mid = seq_len // 2
    zs, ze = mid - args.zone, mid + args.zone          # 中心 ±zone 区 [zs, ze)
    if zs < 0 or ze > seq_len or 2 * args.zone < ml_max:
        sys.exit("!! 中心区(±%d)无法容纳最长基序(%dbp)或超出序列(%dbp)：请调 --zone 或 --seq-len"
                 % (args.zone, ml_max, seq_len))

    cnt_motif = [0] * len(specs)          # 各基序单基序命中数（正样本）
    n_motif_pos = 0
    for _, _, _, _, seq in poss:
        zone = seq[zs:ze]
        hit_any = False
        for k, s in enumerate(specs):
            if spec_hit(zone, s):
                cnt_motif[k] += 1
                hit_any = True
        if hit_any:
            n_motif_pos += 1
    p = n_motif_pos / n_main
    print("正样本中心区(±%dbp)单基序命中: %s" % (args.zone, "，".join(
        "%s %d (%.2f%%)" % (s["consensus"], cnt_motif[k], cnt_motif[k] / n_main * 100)
        for k, s in enumerate(specs))))
    print("正样本中心区含基序(并集) p: %d/%d = %.2f%%（剂量目标，×scale %.2f = %.2f%%）"
          % (n_motif_pos, n_main, p * 100, args.dose_scale, p * args.dose_scale * 100))
    if n_motif_pos == 0:
        sys.exit("!! 并集 p=0：剂量为 0 时本套退化为严格负样本，无控制意义。建议：① 扩充基序集"
                 "（同物种 top3/GC 型家族并集）；② 启用 PFM 口径（--pfm-json，对齐图2.4 的"
                 "target_pct）；③ 换用基序富集所在口径的数据集（图2.4 用 union_600_N_S train 抽样）。"
                 "可先小样本试跑确认 p>0 再全量。")
    if p * args.dose_scale < 0.005:
        print("[WARN] 目标率 p×scale=%.2f%% 偏低：剂量很小，本套将接近严格负样本；建议扩充基序集"
              "或启用 PFM 口径。" % (p * args.dose_scale * 100))

    gcs = [g for _, _, _, g, _ in poss]
    gc_min, gc_max = min(gcs), max(gcs)
    print("正样本 GC 范围: %.1f%% ~ %.1f%%（负样本过滤与植入后复核区间 [%.1f, %.1f]）"
          % (gc_min, gc_max, gc_min - 1, gc_max + 1))

    bed_keys, bed_pos = read_bed(args.bed)
    fa_keys = {(c, s, e) for c, s, e, _, _ in poss}
    miss_bed = len(fa_keys - set(bed_keys))
    extra_bed = len(set(bed_keys) - fa_keys)
    if miss_bed or extra_bed:
        print("[WARN] bed 与 positive.fa 集合不一致：fa 有而 bed 无 %d 条；bed 有而 fa 无 %d 条。" % (miss_bed, extra_bed))

    if args.dist_mode == "breakpoint":  # 距离约束索引（bed ∪ fa；按 --dist-mode 选对象：breakpoint=断点 s/e，locus=位点区间）
        pts = defaultdict(set)
        for c, lst in bed_pos.items():
            if c in sizes:
                for s2, e2 in lst:
                    pts[c].add(s2)
                    pts[c].add(e2)
        for c, s, e, _, _ in poss:
            pts[c].add(s)
            pts[c].add(e)
        dist_idx = {c: build_index(sorted((p, p + 1) for p in ps)) for c, ps in pts.items()}
    elif args.dist_mode == "seq":
        flank = args.seq_len // 2  # 距正样本序列：断点两侧各 seq_len//2 bp；禁入区是这两段各外扩 MIN_DIST，而不是整个 [s,e)
        dist_pos = defaultdict(list)
        for c, lst in bed_pos.items():
            if c in sizes:
                for s2, e2 in lst:
                    dist_pos[c].append((max(0, s2 - flank), s2))
                    dist_pos[c].append((e2, e2 + flank))
        for c, s, e, _, _ in poss:
            dist_pos[c].append((max(0, s - flank), s))
            dist_pos[c].append((e, e + flank))
        dist_idx = {c: build_index(dist_pos[c]) for c in dist_pos}
    else:
        dist_pos = {}
        for c, lst in bed_pos.items():
            if c in sizes:
                dist_pos.setdefault(c, []).extend(lst)
        for c, s, e, _, _ in poss:
            dist_pos.setdefault(c, []).append((s, e))
        dist_idx = {c: build_index(dist_pos[c]) for c in dist_pos}
    _dm_name = {"breakpoint": "位点断点(s/e)", "locus": "位点区间[s,e)",
                "seq": "正样本序列(断点两侧各 %dbp)" % (args.seq_len // 2)}[args.dist_mode]
    print("距离约束: 距%s ≥ %dbp（--dist-mode=%s；候选只在同染色体采样）"
          % (_dm_name, MIN_DIST, args.dist_mode))

    n_by_chrom = defaultdict(int)
    for c, _, _, _, _ in poss:
        n_by_chrom[c] += 1

    selected = []  # 2. 非重复区窗口采样（逐染色体 1:1，同 06_负样本_严格.py 流程）；候选池去重后跨轮保留，bwa 失败者永久出局；[(chrom, s, e)]
    deficits = defaultdict(int)         # 染色体 → 采样缺口（--tolerance 豁免用）
    for chrom in sorted(n_by_chrom):
        target = n_by_chrom[chrom]
        got = 0
        starts, ends, pme = dist_idx[chrom]
        ready = []                      # 已过滤、待 bwa 判定的候选
        seen = set()
        for rnd in range(NEG_ROUNDS):
            if got >= target:
                break
            while got < target:
                if ready:
                    chunk = ready[:BWA_CHUNK]
                    del ready[:BWA_CHUNK]
                    reps = mark_repeat(args.ref, chunk)
                    for w, isrep in zip(chunk, reps):
                        if isrep:
                            continue
                        if got >= target:
                            break
                        selected.append(w)
                        got += 1
                    continue
                windows = gen_candidate_windows(chrom, max((target - got) * NEG_MULT, 1000),
                                                sizes[chrom], seq_len, rng, starts, ends, pme)
                if not windows:
                    break
                new_w = []
                for (c, s, e) in windows:
                    key = (s, e)
                    if key in seen:
                        continue
                    seen.add(key)
                    new_w.append((c, s, e))
                if not new_w:
                    break               # 空间已饱和（抽到的全是已见窗口）
                seqs = extract_windows(args.ref, new_w)
                for (c, s, e), seq in zip(new_w, seqs):
                    if seq is None or len(seq) != seq_len:
                        continue
                    seq = seq.upper()
                    if "N" in seq:
                        continue
                    g = gc(seq)
                    if g < gc_min - 1 or g > gc_max + 1:
                        continue
                    ready.append((c, s, e))
            if got >= target:
                break
        print("  chr %s: 负样本 %d/%d%s" % (chrom, got, target,
              "" if got >= target else "（缺 %d 条）" % (target - got)))
        if got < target:
            deficits[chrom] = target - got
    n_miss = sum(deficits.values())  # 完整性（--tolerance 豁免；默认 0=严格 1:1）
    if n_miss > args.tolerance:
        sys.exit("!! 1:1 失败：仍有 %d 条正样本未采到负样本（按染色体: %s）。"
                 "建议调大环境变量 NEG_MULT/NEG_ROUNDS；若确认是真实空间限制，可用 --tolerance N "
                 "豁免（N≤实际缺口）后重跑。" % (n_miss, dict(deficits)))
    if n_miss:
        print("[WARN] 1:1 差 %d 条（≤ --tolerance %d），按豁免处理；缺失正样本按染色体: %s"
              % (n_miss, args.tolerance, dict(deficits)))
    print("非重复区候选负样本: %d（目标 %d，差 %d 条%s）"
          % (len(selected), n_main, n_miss, "豁免" if n_miss else ""))

    seqs = extract_windows(args.ref, selected)  # 3. 基序植入（并集剂量 + 原生校正 + dose-scale；分母=已采到的负样本数 n_sel）
    seqs = [s.upper() if s is not None else None for s in seqs]
    if any(s is None or len(s) != seq_len or "N" in s for s in seqs):
        sys.exit("!! 内部错误：候选窗口提取失败/含N")
    n_sel = len(seqs)
    native = []
    for s in seqs:
        zone = s[zs:ze]
        native.append(any(spec_hit(zone, spec) for spec in specs))
    n_native = sum(native)
    r = n_native / n_sel if n_sel else 0.0
    target_total = min(n_sel, int(round(n_sel * p * args.dose_scale)))
    embed_target = target_total - n_native
    target_rate = target_total / n_sel if n_sel else 0.0  # 目标率按已采负样本 n_sel 口径（豁免时 n_sel<n_main；与 final_rate 分母一致）
    print("负样本中心区原生含基序(并集): %d (%.2f%%)；目标含基序总条数: %d（scale=%.2f，n=%d）"
          % (n_native, r * 100, target_total, args.dose_scale, n_sel))
    print("  富集差(功效参考): p−r = %+.2f pp（负样本原生率低于正样本率越多，"
          "本套与严格套差异越大、控制越有力；p 为正样本口径 n_main=%d）" % ((p - r) * 100, n_main))
    if embed_target < 0:
        print("[WARN] 原生率已 ≥ 目标率（目标率=%.2f%% ≤ r=%.2f%%，均按 n_sel=%d 口径），无法下调；"
              "剂量置 0，负样本含基序率将高于目标。建议加大 --dose-scale、扩充基序集或换数据集。"
              % (target_rate * 100, r * 100, n_sel))
        embed_target = 0

    eligible = [i for i in range(len(seqs)) if not native[i]]
    rng.shuffle(eligible)
    if embed_target > len(eligible):
        print("[WARN] 目标 %d 超过无原生基序的负样本数 %d，按后者封顶。"
              % (embed_target, len(eligible)))
        embed_target = len(eligible)
    weights = [max(cnt_motif[k], 0) for k in range(len(specs))]
    if sum(weights) == 0:
        sys.exit("!! 内部错误：无基序在正样本中命中")
    embed_success, embed_fail = 0, 0
    embed_cnt = [0] * len(specs)          # 各基序植入计数
    for i in eligible:
        if embed_success >= embed_target:
            break
        s = seqs[i]
        ok = False
        for _ in range(EMBED_TRY):
            k = rng.choices(range(len(specs)), weights=weights)[0]
            spec = specs[k]
            ml = spec["ml"]
            st = rng.randrange(zs, ze - ml + 1)
            inst = spec_instance(spec, rng)
            if rng.random() < 0.5:
                inst = revcomp(inst)
            new = s[:st] + inst + s[st + ml:]
            g = gc(new)
            if gc_min - 1 <= g <= gc_max + 1:
                seqs[i] = new
                ok = True
                embed_cnt[k] += 1
                break
        if ok:
            embed_success += 1
        else:
            embed_fail += 1
    if embed_success < embed_target:
        print("[WARN] 植入未达目标：成功 %d/%d（GC 越界回退失败 %d 条）——达成率见下。"
              % (embed_success, embed_target, embed_fail))
    final_rate = (n_native + embed_success) / n_sel if n_sel else 0.0
    print("== 剂量核对 ==")
    print("  各基序植入数: %s" % "，".join(
        "%s %d" % (s["consensus"], embed_cnt[k]) for k, s in enumerate(specs)))
    print("  正样本含基序率(并集) p: %.2f%% (%d/%d，正样本口径 n_main)"
          % (p * 100, n_motif_pos, n_main))
    print("  目标率(按已采负样本 n_sel=%d): %.2f%% (=round(n_sel·p·scale)/n_sel, scale=%.2f)"
          % (n_sel, target_rate * 100, args.dose_scale))
    print("  负样本最终含基序率: %.2f%% (%d/%d) | 原生 %d + 植入 %d"
          % (final_rate * 100, n_native + embed_success, n_sel, n_native, embed_success))
    print("  偏差: %+.2f pp（最终率 − 目标率，均按 n_sel 口径；|偏差| ≤ 0.5pp 判合格）"
          % ((final_rate - target_rate) * 100))

    order = list(range(len(selected)))  # 4. 写 FA
    rng.shuffle(order)
    if args.te:
        strict = load_strict()  # TE 诱饵：特征匹配窗口按染色体分层随机抽取 (1 - te)，其余换成 TE 诱饵
        records = [(selected[i][0], selected[i][1], selected[i][2], seqs[i]) for i in order]     # 顺序与不带 --te 时写出的相同
        n_feature, n_decoy = strict.write_te(args.out, args.ref, args.seq_len, args.bed, args.te, args.te_bed, records,
                                             [("chrom", rec[0]) for rec in records], args.name, args.seed, args.te_seed_key)
        print("== 完成：%d 负样本（1:1 %s，基序集 %s）= 特征匹配 %d + TE 诱饵 %d（--te %g）-> %s =="
              % (n_feature + n_decoy, "OK" if not n_miss else "差 %d 条豁免" % n_miss,
                 "+".join(s["consensus"] for s in specs), n_feature, n_decoy, args.te, args.out))
        return
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fo:
        for j, i in enumerate(order):
            c, s, e = selected[i]
            fo.write(">%s_neg%d_%s:%s-%d-%d\n%s\n" % (args.name, j, args.name, c, s, e, seqs[i]))
    if n_miss:
        print("== 完成：%d 负样本（1:1 差 %d 条豁免 OK[tolerance=%d]，基序集 %s）-> %s =="
              % (len(order), n_miss, args.tolerance,
                 "+".join(s["consensus"] for s in specs), args.out))
    else:
        print("== 完成：%d 负样本（1:1 OK，基序集 %s）-> %s =="
              % (len(order), "+".join(s["consensus"] for s in specs), args.out))


if __name__ == "__main__":
    main()
