#!/usr/bin/env python3
"""fig1_collect_param.py — 图1_数据来源 数据收集（参数化版）

对每个物种（Gh/Ga/Gr/F1/TAIR10/Rice）：
  1) 读各样本 00_intermediate/<species>/<sample>/combined.tsv（跳过 # 头）；
  2) 跨样本合并位点：同染色体、起点与终点偏移各 <=250bp（复用 combine_union.py 的 same_locus 语义）；
  3) 主染色体过滤（MAIN_RE，剔除 CTG_*/Contig*/Mt/Pt 等）；
  4) 位点 tools 并集 + 支持样本数 + 长度分布；
  5) samtools faidx 批量提取完整区间序列：len<=20kb 提取全文；20kb<len<=50kb 序列列记占位符；>50kb 整行剔除（计数入统计）；
  6) 输出表2 统计 fig1_<sp>.stats.tsv 与表3 明细 fig1_<sp>.loci.tsv，以及 rawdata 实测体积 fig1_<sp>.sizes.txt。

用法: python3 fig1_collect_param.py [--species Gh Ga Gr F1 TAIR10 Rice] [--base /path/to/data]
"""
import argparse
import os

WORK = os.path.abspath(os.environ.get("ECCDNA_ROOT", "."))
import re
import shutil
import subprocess
import sys
from collections import defaultdict

BASE = WORK
OUT_DIR = os.path.join(BASE, "00_intermediate", "_fig1")

INTER_DIR = ""  # 参数化开关（默认值 = 金标准行为）
TSV_TPL = "{s}/combined.tsv"                     # --tsv-tpl
FILT_TPL = "{s}/combined.filtered.tsv"           # --filt-tpl
SAMPLES = []                                     # --samples-file
TAG = ""                                         # --tag
SKIP_ARTIFACTS = False                           # --stats-only
TOL = 250          # 跨样本位点合并边界容差（与 combine_union.py BOUNDARY_TOL 一致）
SEQ_MAX_FULL = 20000   # 完整序列提取上限（Excel 单单元格 32767 字符以内）
SEQ_MAX_KEEP = 50000   # 超过则整行剔除（误聚类伪影）

RICE_SAMPLES = ["ERR10889836", "ERR10889837", "ERR10889838", "ERR10889839",  # 各物种配置：样本列表 / 参考基因组 / 主染色体正则
                "ERR10889840", "ERR10889841", "ERR10889842", "ERR10889843",
                "ERR10889846", "ERR10889847", "ERR10889848", "ERR10889849",
                "ERR10889850", "ERR10889851", "ERR10889852", "ERR10889853",
                "ERR10889854", "ERR10889855", "ERR12389800", "ERR12389801",
                "ERR12389802", "ERR12389803", "ERR12389804", "ERR12389805",
                "ERR12389806", "ERR12389807", "ERR12389808"]
AT_SAMPLES = ["SRR101632%d" % i for i in range(28, 40)]

SPECIES = {
    "Gh":     dict(samples=["Gh-1", "Gh-2"],
                   ref=os.path.join(BASE, "00_genome/cotton/cotton_Gh.fa"),
                   mainre=r"^(A|D)\d{2}$",
                   rawdir=os.path.join(BASE, "00_rawdata/cotton"),
                   rawsuffix="_clean_R{}.fastq.gz"),
    "Ga":     dict(samples=["Ga-1", "Ga-2"],
                   ref=os.path.join(BASE, "00_genome/cotton/cotton_Ga.fa"),
                   mainre=r"^Chr\d{2}$",
                   rawdir=os.path.join(BASE, "00_rawdata/cotton"),
                   rawsuffix="_clean_R{}.fastq.gz"),
    "Gr":     dict(samples=["Gr-1", "Gr-2"],
                   ref=os.path.join(BASE, "00_genome/cotton/cotton_Gr.fa"),
                   mainre=r"^Chr\d{2}$",
                   rawdir=os.path.join(BASE, "00_rawdata/cotton"),
                   rawsuffix="_clean_R{}.fastq.gz"),
    "F1":     dict(samples=["F1-1", "F1-2"],
                   ref=os.path.join(BASE, "00_genome/cotton/cotton_F1.fa"),
                   mainre=r"^(A2_Chr|D5_Chr)\d{2}$",
                   rawdir=os.path.join(BASE, "00_rawdata/cotton"),
                   rawsuffix="_clean_R{}.fastq.gz"),
    "TAIR10": dict(samples=AT_SAMPLES,
                   ref=os.path.join(BASE, "00_genome/arab/arab_TAIR10.fa"),
                   mainre=r"^[1-5]$",
                   rawdir=os.path.join(BASE, "00_rawdata/arab"),
                   rawsuffix="_{}.fastq.gz"),
    "Rice":   dict(samples=RICE_SAMPLES,
                   ref=os.path.join(BASE, "00_genome/rice/rice_IRGSP1.0.fa"),
                   mainre=r"^([1-9]|1[0-2])$",
                   rawdir=os.path.join(BASE, "00_rawdata/rice"),
                   rawsuffix="_{}.fastq.gz"),
}

TOOL_NAMES = ["Circle-Map", "Circle_finder", "ecc_finder"]


SAMTOOLS = os.environ.get("SAMTOOLS", "samtools")


def parse_combined(path):
    """读 combined.tsv，返回 [(chrom, start, end, tools_set)]（跳过 # 头）。"""
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 5:
                continue
            try:
                s, e = int(p[1]), int(p[2])
            except ValueError:
                continue
            tools = set(t for t in p[4].split(",") if t)
            rows.append((p[0], s, e, tools))
    return rows


def parse_filtered_count(path):
    """combined.filtered.tsv 数据行数（用于'3中2+三层过滤后(按样本合计)'列）。"""
    n = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line and not line.startswith("#"):
                n += 1
    return n


def merge_loci(rows, tol=TOL):
    """跨样本合并位点（按染色体分组，start 排序，滑动窗口贪心）。
    返回 {chrom: [{'smin','emax','tools','samples'}]}，samples 为样本名集合。"""
    by_chrom = defaultdict(list)
    for chrom, s, e, tools, sample in rows:
        by_chrom[chrom].append((s, e, tools, sample))
    out = {}
    for chrom, ivs in by_chrom.items():
        ivs.sort(key=lambda x: (x[0], x[1]))
        clusters = []
        active = []
        for s, e, tools, sample in ivs:
            active = [c for c in active if c["smin"] >= s - tol]
            matched = None
            for c in active:
                if (s - c["smin"] <= tol and abs(c["emax"] - e) <= tol
                        and s <= c["emax"]):
                    matched = c
                    break
            if matched:
                matched["smin"] = min(matched["smin"], s)
                matched["emax"] = max(matched["emax"], e)
                matched["tools"] |= tools
                matched["samples"].add(sample)
            else:
                c = {"smin": s, "emax": e, "tools": set(tools),
                     "samples": {sample}}
                clusters.append(c)
                active.append(c)
        out[chrom] = clusters
    return out


LEN_BUCKETS = [(0, 500), (500, 1000), (1000, 2000), (2000, 5000),
               (5000, 10000), (10000, 20000), (20000, 50000), (50000, None)]


def bucket_len(length):
    for lo, hi in LEN_BUCKETS:
        if hi is None or length < hi:
            return lo, hi
    return LEN_BUCKETS[-1]


def extract_seqs(ref, regions):
    """samtools faidx 批量提取，返回 {chrom:s-e: seq}。regions=[(chrom,s,e)]。"""
    if not regions:
        return {}
    seqmap = {}
    BATCH = 1500
    for i in range(0, len(regions), BATCH):
        batch = regions[i:i + BATCH]
        args = [SAMTOOLS, "faidx", ref] + \
               ["%s:%d-%d" % (c, s, e) for c, s, e in batch]
        proc = subprocess.run(args, capture_output=True, text=True)
        hdr = None
        buf = []
        for line in proc.stdout.split("\n"):
            if line.startswith(">"):
                if hdr is not None:
                    seqmap[hdr] = "".join(buf)
                hdr = line[1:]
                buf = []
            elif hdr is not None:
                buf.append(line.strip())
        if hdr is not None:
            seqmap[hdr] = "".join(buf)
    return seqmap


def raw_sizes(cfg, species):
    """实测各样本 rawdata 体积（双端合计，GB 十进制两位小数）。"""
    sizes = {}
    for smp in (SAMPLES if SAMPLES else cfg["samples"]):
        total = 0
        for end in ("1", "2"):
            path = os.path.join(cfg["rawdir"], smp + cfg["rawsuffix"].format(end))
            if os.path.exists(path):
                total += os.path.getsize(path)
        if total:
            sizes[smp] = total / 1e9
    return sizes


def collect(species):
    cfg = SPECIES[species]
    inter_dir = INTER_DIR if INTER_DIR else os.path.join(
        BASE, "00_intermediate",
        "cotton" if species in ("Gh", "Ga", "Gr", "F1")
        else ("arab" if species == "TAIR10" else os.environ.get("ECCDNA_RICE_INTERMEDIATE", "rice_20261019")))
    rows = []
    raw_sum = 0
    filt_sum = 0
    n_ok = 0
    slist = SAMPLES if SAMPLES else cfg["samples"]
    for smp in slist:
        cpath = os.path.join(inter_dir, TSV_TPL.format(d=inter_dir, s=smp))
        if not os.path.exists(cpath):
            raise FileNotFoundError(cpath)
        rr = parse_combined(cpath)
        for chrom, s, e, tools in rr:
            rows.append((chrom, s, e, tools, smp))
        raw_sum += len(rr)
        fpath = (os.path.join(inter_dir, FILT_TPL.format(d=inter_dir, s=smp))
                 if FILT_TPL else "")
        if os.path.exists(fpath):
            filt_sum += parse_filtered_count(fpath)
        n_ok += 1
        print("[%s] %s: raw 行数 %d" % (species, smp, len(rr)))

    os.makedirs(OUT_DIR, exist_ok=True)

    if n_ok == 0:
        with open(os.path.join(OUT_DIR, "fig1_%s%s.stats.tsv" % (species, TAG)),
                  "w", encoding="utf-8") as f:
            f.write("species\tstatus\n%s\t待三工具流水线完成（p26，%d 样本）\n"
                    % (species, len(slist)))
        print("[%s] 无可用 combined.tsv，输出占位统计" % species)
        return

    merged = merge_loci(rows)

    mainre = re.compile(cfg["mainre"])  # 主染色体过滤 + 长度统计
    kept = []          # (chrom, smin, emax, tools, samples)
    n_nonmain = 0
    n_gt50k = 0
    len_hist = dict(((lo, hi), 0) for lo, hi in LEN_BUCKETS)
    for chrom, clusters in merged.items():
        if not mainre.match(chrom):
            n_nonmain += len(clusters)
            continue
        for c in clusters:
            length = c["emax"] - c["smin"]
            lo, hi = bucket_len(length)
            len_hist[(lo, hi)] += 1
            if length > SEQ_MAX_KEEP:
                n_gt50k += 1
                continue
            kept.append((chrom, c["smin"], c["emax"], c["tools"], c["samples"]))

    union = sum(len(cl) for cl in merged.values()) - n_nonmain
    n_sup = {1: 0, 2: 0, 3: 0}
    cm = cf = ef = cm_cf = cm_ef = cf_ef = all3 = 0
    for chrom, s, e, tools, samples in kept:
        ns = len(tools)
        n_sup[ns] = n_sup.get(ns, 0) + 1
        has_cm = "Circle-Map" in tools
        has_cf = "Circle_finder" in tools
        has_ef = "ecc_finder" in tools
        cm += has_cm
        cf += has_cf
        ef += has_ef
        cm_cf += has_cm and has_cf
        cm_ef += has_cm and has_ef
        cf_ef += has_cf and has_ef
        all3 += ns == 3

    to_extract = [(chrom, s, e) for chrom, s, e, t, sm in kept  # 序列提取（len<=50kb 全部提取：TSV 中 <=20kb 写全文、20-50kb 占位符；FASTA 写完整序列）
                  if e - s <= SEQ_MAX_KEEP]
    seqmap = {} if SKIP_ARTIFACTS else extract_seqs(cfg["ref"], to_extract)
    print("[%s] 序列提取: 请求 %d / 成功 %d" %
          (species, len(to_extract), len(seqmap)))

    fa_path = (os.devnull if SKIP_ARTIFACTS  # FASTA：完整区间序列（主染色体且 <=50kb，20-50kb 也含全文）
               else os.path.join(OUT_DIR, "fig1_%s%s.loci.fa" % (species, TAG)))
    bed_path = (os.devnull if SKIP_ARTIFACTS
                else os.path.join(OUT_DIR, "fig1_%s%s.loci.bed" % (species, TAG)))
    n_fa = 0
    n_fa_missing = 0
    with open(fa_path, "w", encoding="utf-8") as ffa, \
            open(bed_path, "w", encoding="utf-8") as fbed:
        for chrom, s, e, tools, samples in sorted(
                kept, key=lambda x: (x[0], x[1])):
            key = "%s:%d-%d" % (chrom, s, e)
            sid = "%s:%s" % (species, key)
            fbed.write("%s\t%d\t%d\t%s\n" % (chrom, s, e, sid))
            seq = seqmap.get(key, "")
            if not seq:
                n_fa_missing += 1
                continue
            ffa.write(">%s\n%s\n" % (sid, seq))
            n_fa += 1
    print("[%s] FASTA %d 条（缺失 %d）-> %s；BED -> %s"
          % (species, n_fa, n_fa_missing, fa_path, bed_path))

    loci_path = (os.devnull if SKIP_ARTIFACTS
                 else os.path.join(OUT_DIR, "fig1_%s%s.loci.tsv" % (species, TAG)))
    with open(loci_path, "w", encoding="utf-8") as f:
        f.write("序列编号\t染色体\t起始\t终止\t长度\t序列\tCircle-Map"
                "\tCircle_finder\tecc_finder\t支持样本数\t样本\n")
        for chrom, s, e, tools, samples in sorted(
                kept, key=lambda x: (x[0], x[1])):
            length = e - s
            if length <= SEQ_MAX_FULL:
                seq = seqmap.get("%s:%d-%d" % (chrom, s, e), "")
            else:
                seq = "[长度>20kb]"
            key = "%s:%d-%d" % (chrom, s, e)
            f.write("%s:%s\t%s\t%d\t%d\t%d\t%s\t%d\t%d\t%d\t%d\t%s\n" % (
                species, key, chrom, s, e, length, seq,
                1 if "Circle-Map" in tools else 0,
                1 if "Circle_finder" in tools else 0,
                1 if "ecc_finder" in tools else 0,
                len(samples), ",".join(sorted(samples))))

    stats_path = os.path.join(OUT_DIR, "fig1_%s%s.stats.tsv" % (species, TAG))  # 表2 统计
    with open(stats_path, "w", encoding="utf-8") as f:
        f.write("species\tCircle-Map\tCircle_finder\tecc_finder\tCM∩CF\tCM∩EF"
                "\tCF∩EF\t三工具交集\t并集(主染色体全长度)\tn_support=1"
                "\tn_support=2\tn_support=3\t3中2+三层过滤后(按样本合计)"
                "\t原始候选行数(按样本合计)\t非主染色体剔除\t长度>50kb剔除"
                "\t表3行数\t样本数\t参考基因组\n")
        f.write("%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d"
                "\t%d\t%d\t%d\t%d\t%s\n" % (
                    species, cm, cf, ef, cm_cf, cm_ef, cf_ef, all3, union,
                    n_sup[1], n_sup[2], n_sup[3], filt_sum, raw_sum,
                    n_nonmain, n_gt50k, len(kept), n_ok, cfg["ref"]))

    sizes = raw_sizes(cfg, species)
    sizes_path = (os.devnull if SKIP_ARTIFACTS
                  else os.path.join(OUT_DIR, "fig1_%s%s.sizes.txt" % (species, TAG)))
    with open(sizes_path, "w", encoding="utf-8") as f:
        f.write("sample\tGB\n")
        for smp in sorted(sizes):
            f.write("%s\t%.2f\n" % (smp, sizes[smp]))
        tot = sum(sizes.values())
        f.write("TOTAL\t%.2f\n" % tot)
        f.write("N_SAMPLES\t%d\n" % len(sizes))

    print("[%s] 完成: union=%d 表3行数=%d 非主染色体=%d >50kb=%d"
          % (species, union, len(kept), n_nonmain, n_gt50k))
    print("[%s] 长度分布: %s" % (species, dict(len_hist)))


def main():
    global BASE, OUT_DIR, INTER_DIR, TSV_TPL, FILT_TPL, SAMPLES, TAG, SKIP_ARTIFACTS
    ap = argparse.ArgumentParser(description="图1_数据来源 服务器端收集")
    ap.add_argument("--species", nargs="+",
                    default=list(SPECIES.keys()),
                    choices=list(SPECIES.keys()))
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--inter-dir", default="",
                    help="样本产物根目录（默认 <base>/00_intermediate/<物种群>）")
    ap.add_argument("--tsv-tpl", default="{s}/combined.tsv",
                    help="每样本合并 tsv 的路径模板（相对 --inter-dir，{s}=样本名）")
    ap.add_argument("--filt-tpl", default="{s}/combined.filtered.tsv",
                    help="combined.filtered.tsv 模板；置空则不计该列")
    ap.add_argument("--samples-file", default="", help="样本清单（每行一个）")
    ap.add_argument("--out-dir", default="", help="输出目录")
    ap.add_argument("--tag", default="", help="输出文件名后缀，如 _P18")
    ap.add_argument("--stats-only", action="store_true",
                    help="只出 stats.tsv，不提取序列、不写 loci.*/sizes")
    args = ap.parse_args()
    old_base = os.path.abspath(BASE)
    BASE = os.path.abspath(args.base)
    for config in SPECIES.values():
        for key in ("ref", "rawdir"):
            config[key] = os.path.join(BASE, os.path.relpath(config[key], old_base))
    INTER_DIR = args.inter_dir
    TSV_TPL = args.tsv_tpl
    FILT_TPL = args.filt_tpl
    SAMPLES = ([l.strip() for l in open(args.samples_file, encoding="utf-8")
                if l.strip()] if args.samples_file else [])
    TAG = args.tag
    SKIP_ARTIFACTS = args.stats_only
    OUT_DIR = args.out_dir or os.path.join(BASE, "00_intermediate", "_fig1")
    for sp in args.species:
        collect(sp)
    print("ALL_DONE")


if __name__ == "__main__":
    main()
