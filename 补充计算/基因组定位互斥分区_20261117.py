#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""基因组定位·真互斥层级分区（方案C，2026-11-17）

动机：图j/图d 热图现口径「Promoter/CDS/Gene excl.CDS」称互斥但未兑现——只在数值上做了
基因区−CDS，Promoter 未扣除与基因体的交叠（bedtools 任意重叠口径），且缺基因间区格。

本脚本建立**真正互斥**的全基因组四分区并重算断点归属与背景覆盖：
  bin1 CDS        ：merge(CDS bed)
  bin2 Intron+UTR ：merge(genes) − CDS        （基因体非编码部分）
  bin3 Promoter*  ：merge(promoters_2kb 链特异) − merge(genes)   （启动子独占部分）
  bin4 Intergenic ：主染色体 − merge(genes ∪ promoters)
  四区不重叠、并集＝主染色体全域。
断点（并集位点，train+test positive.fa header 去重，同 fig2_locus_stats 口径）按优先级
CDS > Intron+UTR > Promoter* > Intergenic 归入唯一分区。
背景覆盖率＝各分区合并碱基长 ÷ 主染色体总长（含 N，.fai 计）。

确定性：bedtools sort/merge/subtract/complement 输出确定；两跑逐字节一致（md5 核验）。

输入：/data3/zyd/05_results/eccDNA-LLM-2/genomic_regions/{genes,cds,promoters}.bed 族
      （染色体名去 Chr 前缀、限主染色体；AT 注释为 Chr1 式）
输出：/data3/zyd/05_results/fig2/exclusive_regions_20261117/fig2_exclusive_regions.tsv
校验：CDS 分区断点数须与旧口径 CDS 数一致（CDS 为最高优先级、与旧 -u 计数同集合）。
"""
import os

WORK = os.path.abspath(os.environ.get("ECCDNA_ROOT", "."))
import subprocess
import sys
import tempfile

OUT = os.path.join(WORK, '05_results/fig2/exclusive_regions_20261117')
os.makedirs(OUT, exist_ok=True)
GR = os.path.join(WORK, '05_results/eccDNA-LLM-2/genomic_regions')
BASE = os.path.join(WORK, '04_datasets')
FAI = {"Gh": os.path.join(WORK, '00_genome/cotton/cotton_Gh.fa.fai'),
       "Ga": os.path.join(WORK, '00_genome/cotton/cotton_Ga.fa.fai'),
       "Gr": os.path.join(WORK, '00_genome/cotton/cotton_Gr.fa.fai'),
       "F1": os.path.join(WORK, '00_genome/cotton/cotton_F1.fa.fai'),
       "AT": os.path.join(WORK, '00_genome/arab/arab_TAIR10.fa.fai'),
       "Rice-27": os.path.join(WORK, '00_genome/rice/rice_IRGSP1.0.fa.fai')}
DS = {"Gh": "Gh_union_512_N_S", "Ga": "Ga_union_512_N_S", "Gr": "Gr_union_512_N_S",
      "F1": "F1_union_512_N_S", "AT": "At_union_512_N_S_D250",
      "Rice-27": "Rice_union_512_N_S_D2000"}
BED = {"Gh": ("genes.bed", "cds.bed", "promoters_2kb.bed"),
       "Ga": ("Ga_genes.bed", "Ga_cds.bed", "Ga_promoters.bed"),
       "Gr": ("Gr_genes.bed", "Gr_cds.bed", "Gr_promoters.bed"),
       "F1": ("F1_genes.bed", "F1_cds.bed", "F1_promoters.bed"),
       "AT": ("AT_genes.bed", "AT_cds.bed", "AT_promoters.bed"),
       "Rice-27": ("Rice_genes.bed", "Rice_cds.bed", "Rice_promoters.bed")}
MAIN = {"Gh": {f"{a}{i:02d}" for a in "AD" for i in range(1, 14)},
        "Ga": {f"{i:02d}" for i in range(1, 14)},
        "Gr": {f"{i:02d}" for i in range(1, 14)},
        "F1": {f"{p}_Chr{i:02d}" for p in ("A2", "D5") for i in range(1, 14)},
        "AT": {str(i) for i in range(1, 6)},
        "Rice-27": {str(i) for i in range(1, 13)}}
# 染色体名规范化（统一到 bed/基因组文件口径）：AT/Ga/Gr 剥前导 Chr（'Chr1'→'1'、'Chr01'→'01'）；
# F1 的 A2_Chr01 含内部 Chr 不剥；Gh/Rice 本就裸名
STRIP = {"AT", "Ga", "Gr"}


def canon(sp, c):
    return c[3:] if sp in STRIP and c.startswith("Chr") else c
# 旧口径 CDS 断点数（fig2_regions_union.csv，校验用）
OLD_CDS_N = {"Gh": 10764, "Ga": 13060, "Gr": 479, "F1": 16774, "AT": 23584, "Rice-27": 23985}
BINS = ("CDS", "Intron+UTR", "Promoter*", "Intergenic")
TMP = None
ORDER = []      # 当前物种主染色体的 fai 顺序（bedtools 要求 bed 与 genomeFile 同序）
CHROM_LEN = {}  # 当前物种主染色体长度（钳制越界注释区间）


ENV = dict(os.environ, LC_ALL="C")
_SEQ = [0]


def to_file(txt):
    """bed 文本排序后落临时文件（bedtools 需文件路径且要求全局有序；勿把大文本当参数——E2BIG）"""
    recs = []
    for l in txt.splitlines():
        q = l.split("\t")
        if len(q) >= 3:
            recs.append((q[0], int(q[1]), int(q[2])))
    oi = {c: i for i, c in enumerate(ORDER)}
    recs.sort(key=lambda r: (oi.get(r[0], 1 << 30), r[1], r[2]))
    _SEQ[0] += 1
    p = os.path.join(TMP, "s%d.bed" % _SEQ[0])
    with open(p, "w") as f:
        f.write("".join("%s\t%d\t%d\n" % r for r in recs))
    return p


def bt_file(*stages):
    """顺序执行 bedtools 管道，首段为 bed 文本，各 stage=(子命令,额外参数)"""
    cur = to_file(stages[0]) if isinstance(stages[0], str) else stages[0]
    for cmd_args in stages[1:]:
        sub, args = cmd_args[0], list(cmd_args[1:])
        if sub == "merge":
            out = bt(["merge", "-i", cur])
        elif sub == "subtract":
            out = bt(["subtract", "-a", cur, "-b", to_file(args[0])] + args[1:])
        elif sub == "complement":
            out = bt(["complement", "-i", cur, "-g", args[0]])
        else:
            raise SystemExit("!! 未知子命令 %s" % sub)
        cur = to_file(out)
    with open(cur) as f:
        return f.read()


def bt(args, stdin=None):
    r = subprocess.run([os.environ.get("BEDTOOLS", "bedtools")] + args, input=stdin, capture_output=True, text=True, env=ENV)
    if r.returncode != 0:
        raise SystemExit("!! bedtools %s: %s" % (args[:2], r.stderr[:300]))
    return r.stdout


def norm_load(path, mains, sp):
    """读注释 bed：染色体名去 Chr/chr 前缀、限主染色体、排序合并"""
    out = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) < 3:
                continue
            c = canon(sp, p[0])
            if c not in mains:
                continue
            e = min(int(p[2]), CHROM_LEN.get(c, int(p[2])))
            if int(p[1]) >= e:
                continue
            out.append((c, int(p[1]), e))
    out.sort()
    txt = "".join("%s\t%d\t%d\n" % r for r in out)
    return bt(["merge", "-i", "-"], stdin=txt)


def read_loci(sp):
    loci = set()
    for part in ("train", "test"):
        p = os.path.join(BASE, DS[sp], part, "positive.fa")
        with open(p) as f:
            for line in f:
                if line.startswith(">"):
                    q = line[1:].strip().split(":")
                    if len(q) == 3 and "-" in q[2]:
                        try:
                            s, e = q[2].split("-")
                            loci.add((canon(sp, q[1]), int(s), int(e)))
                        except ValueError:
                            continue
    return sorted(loci)


def genome_len(mains, fai, sp):
    tot = 0
    with open(fai) as f:
        for line in f:
            c, ln = line.split("\t")[0], int(line.split("\t")[1])
            if canon(sp, c) in mains:
                tot += ln
    return tot


def covered(merged_txt):
    return sum(int(l.split("\t")[2]) - int(l.split("\t")[1]) for l in merged_txt.splitlines() if l)


def hits(loci, merged_txt):
    """返回与 merged 区间任一重叠的位点集合（区间 0-based half-open，任一重叠即算）"""
    regs = []
    for l in merged_txt.splitlines():
        c, s, e = l.split("\t")[:3]
        regs.append((c, int(s), int(e)))
    import bisect
    byc = {}
    for c, s, e in regs:
        byc.setdefault(c, []).append((s, e))
    for c in byc:
        byc[c].sort()
    out = set()
    for loc in loci:
        regs_c = byc.get(loc[0])
        if not regs_c:
            continue
        ls, le = loc[1], loc[2]
        i = bisect.bisect_right(regs_c, (ls, 1 << 60)) - 1
        if i >= 0 and regs_c[i][1] > ls:
            out.add(loc)
            continue
        j = i + 1
        if j < len(regs_c) and regs_c[j][0] < le:
            out.add(loc)
    return out


def calculate():
    lines = ["species\tn_loci\tbin\tcount\tocc_pct\tbg_bp\tbg_pct\tfold"]
    for sp in ("Gh", "Ga", "Gr", "F1", "AT", "Rice-27"):
        mains = MAIN[sp]
        ORDER[:] = []
        CHROM_LEN.clear()
        with open(FAI[sp]) as f:
            for line in f:
                q = line.split("	")
                cc = canon(sp, q[0])
                if cc in mains:
                    ORDER.append(cc)
                    CHROM_LEN[cc] = int(q[1])
        g, c, p = (os.path.join(GR, x) for x in BED[sp])
        for x in (g, c, p):
            if not os.path.isfile(x):
                raise SystemExit("!! missing %s" % x)
        genes_m = norm_load(g, mains, sp)
        cds_m = norm_load(c, mains, sp)
        prom_m = norm_load(p, mains, sp)
        intronutr = bt_file(genes_m, ("subtract", cds_m), ("merge",))
        prom_clean = bt_file(prom_m, ("subtract", genes_m), ("merge",))
        gp_union = bt_file(genes_m + prom_m, ("merge",))
        gsize = os.path.join(TMP, "%s.genome" % sp)
        with open(FAI[sp]) as f, open(gsize, "w") as w:
            for line in f:
                q = line.split("\t")
                cc = canon(sp, q[0])
                if cc in mains:
                    w.write("%s\t%s\n" % (cc, q[1]))
        inter = bt(["complement", "-i", "-", "-g", gsize], stdin=gp_union)
        glen = genome_len(mains, FAI[sp], sp)

        loci = read_loci(sp)
        n = len(loci)
        h = {b: hits(loci, t) for b, t in zip(BINS, (cds_m, intronutr, prom_clean, inter))}
        # 优先级唯一归属
        used = set()
        counts = {}
        for b in BINS:
            counts[b] = len(h[b] - used)
            used |= h[b]
        assert sum(counts.values()) == n, (sp, counts, n)
        # 校验：CDS 分区数 == 旧口径 CDS 数（CDS 最高优先级 ⇒ 同集合）
        if sp in OLD_CDS_N and counts["CDS"] != OLD_CDS_N[sp]:
            print("!! %s CDS=%d 与旧口径 %d 不符" % (sp, counts["CDS"], OLD_CDS_N[sp]), file=sys.stderr)

        for b, merged in zip(BINS, (cds_m, intronutr, prom_clean, inter)):
            bp = covered(merged)
            occ = counts[b] / n * 100
            bgp = bp / glen * 100
            lines.append("%s\t%d\t%s\t%d\t%.2f\t%d\t%.2f\t%.2f"
                         % (sp, n, b, counts[b], occ, bp, bgp, occ / bgp))
        print("=== %s n=%d %s" % (sp, n, " ".join("%s=%d" % (b, counts[b]) for b in BINS)))
    with open(os.path.join(OUT, "fig2_exclusive_regions.tsv"), "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print("saved ->", OUT)


def main():
    global TMP
    with tempfile.TemporaryDirectory(prefix="eccdna-regions-") as directory:
        TMP = directory
        calculate()


if __name__ == "__main__":
    main()
