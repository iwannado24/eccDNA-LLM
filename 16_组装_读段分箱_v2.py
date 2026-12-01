#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""支持读段数分箱数据集构建（2026-10-15）——「复用母集」版

【v2 · 2026-11-07 · F4-E12】在 v1 基础上仅扩三处，功能体逐字保留：
  ① SPEC 增加 Ga / F1 / Gr 三物种（源=_union_build/cotton/{样本}.union.all_loci.tsv）；
  ② 空箱守卫：某箱正样本为 0 时显式跳过并记录（不产空数据集）；五箱最小下采样目标为 0 时中止；
  ③ 其余逻辑（读段重算/合并/NMS/逐字节切分/下采样/md5 manifest）与 v1 一致，v1 保留不动。

═══ 设计要点 ═══════════════════════════════════════════════════════════════════
固定 512 bp，按**位点原生支持读段数**分箱（0 / 1-2 / 3-4 / 5-7 / 8-14 / ≥15）。
每个箱一个数据集，**唯一变量是正样本所属读段箱**：

  * 正样本：**逐字节切自母集 `positive.fa`**（母集正样本就是各箱正样本的超集），不重新提序列；
  * 负样本：**直接复用母集 `negative.fa` 的前 N 条**（母集正样本 ⊇ 各箱正样本 ⇒ 母集负样本
    已避开全部箱的正样本）。各箱取同样的 N ⇒ **箱间负样本逐字节一致**，不新建任何负样本；
  * 各箱 train 统一下采样至五箱最小值、test 保持全量（与「样本量梯度」同款控法）；
  * 0 箱单列为诊断层，不参与统一下采样（At 874 / Rice-18 978 太小，会把目标压到 ~600）。

读段数的取得：按母集构建脚本的同一口径重算合并位点
（`read_all_loci` → `merge_all`(TOL=250) → 母集 NMS D），再以**精确坐标**匹配母集
`positive.fa` 的 header（`>cotton:{chrom}:{start}-{end}`）。匹配不上的条数会显式报告；
若匹配率不是 100%，说明重算口径与母集不一致，**必须先查清再往下走**。

═══ 与金标准的关系 ═══════════════════════════════════════════════════════════
`read_all_loci` / `merge_all` / `nms_peel` 三函数的语义抄自 `14_组装_长度梯度.py`
（该件已对 At/Gh 做过与既有数据集的逐字节等价性验证，见
`论文/2 材料与方法/补充_序列长度与样本量梯度_设计与依据.md` §8.1）；
`merge_all` 与 `实施/build_rice_union.py::same_locus` 亦等价。改动须三处同步。

═══ 命名与产物 ═══════════════════════════════════════════════════════════════
  <母集名>_rc{lo}-{hi}（末箱 _rcge15）
  {outdir}/{name}/{train,test}/{positive.fa, negative.fa}
另写 {outdir}/_rcbin_build/rcbin_manifest.tsv（逐箱条数与各产物 md5，供填表与复核）

═══ 用法 ═══════════════════════════════════════════════════════════════════
  python3 16_组装_读段分箱.py --species Gh                 # 建 Gh 六箱
  python3 16_组装_读段分箱.py --species At --only rc3-4    # 单箱（便于逐个记录）
  python3 16_组装_读段分箱.py --species Gh --dry-run       # 只报数、不落盘
"""
import argparse
import glob
import hashlib
import os
import random
import re
import sys

_WORK = os.path.join(os.environ.get("ECCDNA_ROOT", "."))
DS = os.path.join(_WORK, "04_datasets")
BUILD = os.path.join(DS, "_union_build")
TOL = 250
SEED = 42

# 分箱（沿用 13_复核_读段分层.py 的 BINS，前置 0 箱）
BINS = [(0, 0, "0"), (1, 2, "1-2"), (3, 4, "3-4"), (5, 7, "5-7"),
        (8, 14, "8-14"), (15, 10 ** 9, "ge15")]
DOWN_LABELS = {"1-2", "3-4", "5-7", "8-14", "ge15"}     # 参与统一下采样的五箱

SPEC = {
    "At": dict(
        mother="At_union_512_N_S_D250",
        sources=[BUILD + "/arab/*.union.all_loci.tsv"],
        min_cols=4, main_re=re.compile(r"^[1-5]$"), nms_D=250,
    ),
    "Gh": dict(
        mother="Gh_union_512_N_S",
        sources=[BUILD + "/Gh-1/combined_asym.all_loci.tsv",
                 BUILD + "/Gh-2/combined_asym.all_loci.tsv"],
        min_cols=5, main_re=re.compile(r"^([AD]\d+)$"), nms_D=0,
    ),
    "Rice": dict(
        mother="Rice_union_512_N_S_D2000",
        sources=[BUILD + "/rice27/*.union.all_loci.tsv"],
        min_cols=4, main_re=re.compile(r"^([1-9]|1[0-2])$"), nms_D=2000,
    ),
    # ── v2 (F4-E12)：Ga / F1 / Gr，源在 _union_build/cotton/（2026-11-07 核实在位）──
    "Ga": dict(
        mother="Ga_union_512_N_S",
        sources=[BUILD + "/cotton/Ga-1.union.all_loci.tsv",
                 BUILD + "/cotton/Ga-2.union.all_loci.tsv"],
        min_cols=4, main_re=re.compile(r"^Chr(0[1-9]|1[0-3])$"), nms_D=0,
    ),
    "F1": dict(
        mother="F1_union_512_N_S",
        sources=[BUILD + "/cotton/F1-1.union.all_loci.tsv",
                 BUILD + "/cotton/F1-2.union.all_loci.tsv"],
        min_cols=4, main_re=re.compile(r"^(A2|D5)_Chr\d+$"), nms_D=0,
    ),
    "Gr": dict(
        mother="Gr_union_512_N_S",
        sources=[BUILD + "/cotton/Gr-1.union.all_loci.tsv",
                 BUILD + "/cotton/Gr-2.union.all_loci.tsv"],
        min_cols=4, main_re=re.compile(r"^Chr(0[1-9]|1[0-3])$"), nms_D=0,
    ),
}

HDR_RE = re.compile(r"^>cotton:([^:]+):(\d+)-(\d+)$")


# ─────────────────────── 位点重算（口径同 14_组装_长度梯度.py）───────────────────────
def read_all_loci(files, min_cols, main_re):
    rows = []
    for f in files:
        with open(f, errors="replace") as fh:
            for line in fh:
                p = line.rstrip("\n").split("\t")
                if len(p) < min_cols:
                    continue
                try:
                    c, s, e, rd = p[0], int(p[1]), int(p[2]), int(p[3])
                except ValueError:
                    continue
                if main_re.match(c):
                    rows.append((c, s, e, rd))
    return rows


def merge_all(rows):
    """(chrom,start) 排序后按 TOL 贪心合并；reads 取 max。语义同 build_rice_union.py::same_locus。"""
    rows.sort(key=lambda r: (r[0], r[1]))
    merged = []
    for c, s, e, rd in rows:
        if merged:
            last = merged[-1]
            if last[0] == c and abs(s - last[1]) <= TOL and abs(e - last[2]) <= TOL:
                last[1] = min(last[1], s)
                last[2] = max(last[2], e)
                last[3] = max(last[3], rd)
                continue
        merged.append([c, s, e, rd])
    return merged


def nms_peel(loci, D):
    """最小间距 D 的贪心选点（按支持读段降序，稳定排序）。语义同 03_正样本_并集.py --nms-D。"""
    if D <= 0 or not loci:
        return list(range(len(loci)))
    buckets, picked = {}, []
    for i in sorted(range(len(loci)), key=lambda j: -loci[j][3]):
        c, s, e = loci[i][0], loci[i][1], loci[i][2]
        b0, b1 = s // D, e // D
        ok = True
        for b in range(b0 - 1, b1 + 2):
            for s2, e2 in buckets.get((c, b), ()):
                if (s - e2) < D and (s2 - e) < D:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            for b in range(b0, b1 + 1):
                buckets.setdefault((c, b), []).append((s, e))
            picked.append(i)
    return picked


# ────────────────────────────────── 读段数查表 ──────────────────────────────────
def reads_index(sp, build_root, log):
    spc = SPEC[sp]
    files = []
    for pat in spc["sources"]:
        if build_root != BUILD:
            pat = pat.replace(BUILD, build_root)
        files += sorted(glob.glob(pat))
    if not files:
        sys.exit("!! 找不到 all_loci 源文件：%s（build_root=%s）" % (spc["sources"], build_root))
    rows = read_all_loci(files, spc["min_cols"], spc["main_re"])
    loci = merge_all(rows)
    if spc["nms_D"] > 0:
        loci = [loci[i] for i in nms_peel(loci, spc["nms_D"])]
    exact = {(l[0], l[1], l[2]): l[3] for l in loci}
    by_chrom = {}
    for c, s, e, rd in sorted(loci, key=lambda r: (r[0], r[1])):
        by_chrom.setdefault(c, []).append((s, e, rd))
    log("[%s] 源文件 %d 个 → 合并+NMS(D=%d) 位点 %d" % (sp, len(files), spc["nms_D"], len(loci)))
    return exact, by_chrom


def lookup(exact, by_chrom, chrom, s, e):
    r = exact.get((chrom, s, e))
    if r is not None:
        return r, True
    best = 0                                        # TOL 兜底（正常运行下应为 0 次）
    for ps, pe, rd in by_chrom.get(chrom, ()):
        if pe < s - TOL:
            continue
        if ps > e + TOL:
            break
        if abs(ps - s) <= TOL and abs(pe - e) <= TOL:
            best = max(best, rd)
    return best, False


def bin_of(r):
    for lo, hi, lbl in BINS:
        if lo <= r <= hi:
            return lbl
    raise AssertionError(r)


# ────────────────────────── FASTA：整条记录逐字节保留 ──────────────────────────
def read_fa_records(path):
    """返回 [整条记录文本]，header 与所有序列行的原始换行全部保留（用于逐字节切分与拼装）。"""
    with open(path) as f:
        txt = f.read()
    recs, cur = [], []
    for line in txt.splitlines(keepends=True):
        if line.startswith(">"):
            if cur:
                recs.append("".join(cur))
            cur = [line]
        else:
            cur.append(line)
    if cur:
        recs.append("".join(cur))
    return recs


def header_of(rec):
    return rec.split("\n", 1)[0]


def write_records(path, recs):
    with open(path, "w") as f:
        for r in recs:
            f.write(r)


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", required=True, choices=sorted(SPEC))
    ap.add_argument("--mother", default=None, help="覆盖母集名（默认取 SPEC）")
    ap.add_argument("--only", default=None, help="只建这一箱（如 rc3-4 / rcge15）")
    ap.add_argument("--ds-root", default=DS)
    ap.add_argument("--build-root", default=BUILD)
    ap.add_argument("--outdir-root", default=None, help="默认 = --ds-root")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_root = args.outdir_root or args.ds_root

    def log(m):
        print(m, flush=True)

    mother = args.mother or SPEC[args.species]["mother"]
    mdir = os.path.join(args.ds_root, mother)
    if not os.path.isdir(mdir):
        sys.exit("!! 母集目录不存在：%s" % mdir)

    exact, by_chrom = reads_index(args.species, args.build_root, log)

    # ── 逐 part 读母集正/负样本、给每条正样本定箱 ──
    parts = {}
    for part in ("train", "test"):
        pos = read_fa_records(os.path.join(mdir, part, "positive.fa"))
        neg = read_fa_records(os.path.join(mdir, part, "negative.fa"))
        ass = {lbl: [] for _, _, lbl in BINS}
        n_tol = 0
        for rec in pos:
            m = HDR_RE.match(header_of(rec))
            if not m:
                sys.exit("!! header 解析失败：%r" % header_of(rec)[:80])
            r, ok = lookup(exact, by_chrom, m.group(1), int(m.group(2)), int(m.group(3)))
            if not ok:
                n_tol += 1
            ass[bin_of(r)].append(rec)
        assert sum(len(v) for v in ass.values()) == len(pos), "分箱丢条"
        parts[part] = dict(pos=pos, neg=neg, ass=ass, n_tol=n_tol)
        log("[%s %s] 母集正 %d / 负 %d；分箱 %s；未精确匹配 %d 条"
            % (args.species, part, len(pos), len(neg),
               {k: len(v) for k, v in ass.items()}, n_tol))
        if n_tol:
            log("  ⚠️ 有 %d 条未精确匹配到重算位点（走了 TOL 兜底）——口径可能有出入，须核" % n_tol)

    # ── 空箱守卫（v2）：正样本为 0 的箱跳过；五箱最小值为 0 则中止 ──
    empty_bins = [lbl for _, _, lbl in BINS
                  if len(parts["train"]["ass"][lbl]) == 0 and len(parts["test"]["ass"][lbl]) == 0]
    if empty_bins:
        log("[%s] ⚠️ 空箱（正样本 0 条，跳过不建）：%s" % (args.species, empty_bins))
    only_five = [lbl for lbl in DOWN_LABELS if lbl not in empty_bins]
    tgt_train = min(len(parts["train"]["ass"][lbl]) for lbl in only_five) if only_five else 0
    if tgt_train == 0:
        sys.exit("!! 五箱中最小 train 为 0，统一下采样无法执行——样本量不足以分箱，停")
    log("[%s] train 统一下采样目标（五箱最小值）= %d；test 全量" % (args.species, tgt_train))

    only_lbl = None
    if args.only:
        only_lbl = args.only[2:] if args.only.startswith("rc") else args.only
        assert only_lbl in [l for _, _, l in BINS], "--only 取值须为 %s" % [l for _, _, l in BINS]

    manifest = []
    for _, _, lbl in BINS:
        if only_lbl and lbl != only_lbl:
            continue
        if lbl in empty_bins and not only_lbl:
            continue
        name = "%s_rc%s" % (mother, lbl)
        for part in ("train", "test"):
            recs = list(parts[part]["ass"][lbl])
            if part == "train" and lbl in DOWN_LABELS:
                rnd = random.Random("%s|%s|%d" % (name, part, args.seed))   # 逐箱独立、跨平台稳定
                idx = list(range(len(recs)))
                rnd.shuffle(idx)
                recs = [recs[i] for i in sorted(idx[:tgt_train])]           # 保序，便于与母集 diff
            n = len(recs)
            negs = parts[part]["neg"][:n]      # 母集 negative.fa 前缀（已 shuffle ⇒ 等价随机子集）
            assert len(negs) == n, (name, part, n, len(negs))
            d = os.path.join(out_root, name, part)
            if args.dry_run:
                log("  [dry-run] %-52s %-5s 正 %d / 负 %d" % (name, part, n, len(negs)))
                continue
            if os.path.isdir(d) and os.listdir(d) and not args.force:
                log("  [%s] %s 已存在且非空，跳过（--force 覆盖）" % (part, d))
            else:
                os.makedirs(d, exist_ok=True)
                write_records(os.path.join(d, "positive.fa"), recs)
                write_records(os.path.join(d, "negative.fa"), negs)
                # 断点 bed（col=chrom start end），由正样本 header 反推，同 build_rice_union.py 的做法
                with open(os.path.join(d, "%s_pos.bed" % part), "w") as bf:
                    for rec in recs:
                        m = HDR_RE.match(header_of(rec))
                        bf.write("%s\t%s\t%s\n" % (m.group(1), m.group(2), m.group(3)))
                log("  [%s] %-5s 正 %d / 负 %d 写盘 %s" % (name, part, n, len(negs), d))
            manifest.append(dict(species=args.species, dataset=name, bin=lbl, part=part,
                                 mother=mother, n_pos=n, n_neg=len(negs),
                                 train_target=tgt_train if part == "train" else "",
                                 pos_md5=md5_file(os.path.join(d, "positive.fa")),
                                 neg_md5=md5_file(os.path.join(d, "negative.fa")),
                                 seed=args.seed))

    if not args.dry_run and manifest:
        scratch = os.path.join(out_root, "_rcbin_build")
        os.makedirs(scratch, exist_ok=True)
        man = os.path.join(scratch, "rcbin_manifest.tsv")
        cols = ["species", "dataset", "bin", "part", "mother", "n_pos", "n_neg",
                "train_target", "pos_md5", "neg_md5", "seed"]
        old = []
        if os.path.isfile(man):
            with open(man) as f:
                old = [l.rstrip("\n").split("\t") for l in f][1:]
        new_keys = {(r["dataset"], r["part"]) for r in manifest}
        old = [r for r in old if len(r) == len(cols) and (r[1], r[3]) not in new_keys]
        with open(man, "w") as f:
            f.write("\t".join(cols) + "\n")
            for r in old:
                f.write("\t".join(r) + "\n")
            for r in manifest:
                f.write("\t".join(str(r.get(c, "")) for c in cols) + "\n")
        log("清单: %s" % man)
    log("=== RCBIN_BUILD_DONE %s ===" % args.species)


if __name__ == "__main__":
    main()
