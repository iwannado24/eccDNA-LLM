#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""序列长度梯度数据集构建 v3（2026-11-09，F4-E13）—— 在 v2 的 SPEC 上**新增 Rice / Gr 两物种**

相对 v2 的改动仅 SPEC 两项（构建/切分/扫描逻辑逐字不动，v2/v1 保留）。

**本文件是 `14_组装_长度梯度.py`（v1）的扩展版；v1 原样保留、未被覆盖。**
相对 v1 的改动**仅三处**：
  ① SPEC 新增 `Ga` 与 `F1` 两项（棉花，D=0；ref/samples/主染色体正则照
     `实施/build_cotton_union_strict.py`，负样本仍是 `06_负样本_严格.py`、无 --te）；
  ② 新增 `split="from_mother"` 模式：**test 染色体直接从各自 512 母集的 `test/positive.fa`
     反解**，保证梯度与母集用同一套切分（Ga 母集→`Ga_union_512_N_S`；F1 母集→`F1_union_512_N_S`）。
     实测两母集的 train/test 染色体互斥（Ga test={Chr02,06,07,12}；F1 test={A2_Chr06 +
     D5_Chr01-05,07,08,10,12,13}），故可由 test 侧单独反解；
  ③ 新增 `--scan-D`：按 ρ 判据扫「各长度所需的最小 NMS 半径 D*」，
     替代已从服务器丢失的 `D_scan_by_L.py`（该脚本被
     `论文/2 材料与方法/补充_序列长度与样本量梯度_设计与依据.md` §3.2 引用，但磁盘上已不存在）。
     合并进本文件是为了**避免物种配置（ref / sources / main_re）在两处重复**、进而漂移。

═══ 设计要点（与 v1 相同，原样保留）════════════════════════════════════════════
每个物种**固定一套位点**（含固定的 train/test 切分），8 个长度（128…4096）全部复用
同一套位点，只把断点两侧的序列长度换掉。于是：
  * **长度是唯一变量**：位点身份、train/test 条数在所有档位完全相同；
  * 不需要再做「统一下采样 train」——样本量本来就恒定。

═══ 物种参数（实测，见论文/2 材料与方法/补充_序列长度与样本量梯度_设计与依据.md）═
  At  119.1 Mb，合并位点 96,500；D=5000（4096bp 下的可行最小值，ρ=0.945）→ 11,698 位点
  Gh  2,292.9 Mb，合并位点 94,511；D=0（ρ@4096=0.208）→ 94,511 位点
  Ga  A2_WHU，合并位点 119,914（主染色体）；D=0（须先经 --scan-D 确认 ρ≤1）→ 全保留
  F1  A2+D5 亲本拼接，合并位点 123,813（主染色体）；D=0（同上）→ 全保留

═══ 命名与产物 ═══════════════════════════════════════════════════════════════
  <物种>_union_<L>_N_S[_D<D>]      （D=0 不带后缀，与既有命名规则一致）
  {outdir}/{name}/{train,test}/{positive.fa, negative.fa, {train,test}_pos.bed}
另写清单 {outdir}/_lengrad_build/lengrad_manifest.tsv（供填 数据集表）

═══ 用法 ═══════════════════════════════════════════════════════════════════
  python3 14_组装_长度梯度_v2.py --species Ga --scan-D                    # 前置门：先扫 ρ/D*
  python3 14_组装_长度梯度_v2.py --species Ga --nms-D 0 --only 512        # 等价性验证（比母集）
  python3 14_组装_长度梯度_v2.py --species Ga --nms-D 0                   # 全 8 档
"""
import argparse
import glob
import itertools
import os
import re
import subprocess
import sys
import time

SCR = os.path.dirname(os.path.abspath(__file__))          # 仓库根（本脚本所在目录）
_WORK = os.path.join(os.environ.get("ECCDNA_ROOT", "."))
BUILD = os.path.join(_WORK, "04_datasets", "_union_build")
DS = os.path.join(_WORK, "04_datasets")
GENOME = os.path.join(_WORK, "00_genome")
TOL = 250
MIN_DIST = 500
MAX_SPAN = 1000000
NEG_SCRIPT = os.path.join(SCR, "06_负样本_严格.py")       # 参数化严格负样本（--seq-len）
POS_SCRIPT = os.path.join(SCR, "05_正样本_序列提取.py")    # 侧翼法正样本提取（＝服务器 build_union_fa.py）

SPEC = {
    "At": dict(
        ref=GENOME + "/arab/arab_TAIR10.fa",
        tebed=GENOME + "/arab/TAIR10_TE_norm.bed",
        te=0.3,
        neg_name="arab-union-all-%s",           # 与 build_arab_union.py 逐字一致（影响 FA header）
        sources=[BUILD + "/arab/*.union.all_loci.tsv"],
        min_cols=4,
        main_re=re.compile(r"^[1-5]$"),
        split="chrom", test_chroms={"2", "4"},
    ),
    "Gh": dict(
        ref=GENOME + "/cotton/cotton_Gh.fa",
        tebed=None,
        te=0.0,
        neg_name="Gh-union-all-%s",
        sources=[BUILD + "/Gh-1/*.all_loci.tsv", BUILD + "/Gh-2/*.all_loci.tsv"],
        min_cols=5,
        main_re=re.compile(r"^([AD]\d+)$"),
        split="kad", ka=4, kd=4,
    ),
    # ── v2 新增 ──
    "Ga": dict(
        ref=GENOME + "/cotton/cotton_Ga.fa",
        tebed=None, te=0.0,
        neg_name="Ga-union-all-%s",             # 与 build_cotton_union_strict.py 逐字一致
        sources=[BUILD + "/cotton/Ga-1.union.all_loci.tsv",
                 BUILD + "/cotton/Ga-2.union.all_loci.tsv"],
        min_cols=5,
        main_re=re.compile(r"^Chr\d+$"),
        split="from_mother", mother="Ga_union_512_N_S",
    ),
    "F1": dict(
        ref=GENOME + "/cotton/cotton_F1.fa",
        tebed=None, te=0.0,
        neg_name="F1-union-all-%s",
        sources=[BUILD + "/cotton/F1-1.union.all_loci.tsv",
                 BUILD + "/cotton/F1-2.union.all_loci.tsv"],
        min_cols=5,
        main_re=re.compile(r"^A2_Chr\d+$|^D5_Chr\d+$"),
        split="from_mother", mother="F1_union_512_N_S",
    ),
    # ── v3 新增（F4-E13，2026-11-09）──
    "Gr": dict(
        ref=GENOME + "/cotton/cotton_Gr.fa",
        tebed=None, te=0.0,
        neg_name="Gr-union-all-%s",            # 与母集 negative.fa header 一致（2026-11-09 核）
        sources=[BUILD + "/cotton/Gr-1.union.all_loci.tsv",
                 BUILD + "/cotton/Gr-2.union.all_loci.tsv"],
        min_cols=5,
        main_re=re.compile(r"^Chr\d+$"),
        split="from_mother", mother="Gr_union_512_N_S",
    ),
    "Rice": dict(
        ref=GENOME + "/rice/rice_IRGSP1.0.fa",
        tebed=GENOME + "/rice/rice_IRGSP_TE_norm.bed", te=0.3,   # 同 build_rice_union.py
        neg_name="rice-union-all-%s",
        sources=[BUILD + "/rice27/*.union.all_loci.tsv"],
        min_cols=4,
        main_re=re.compile(r"^([1-9]|1[0-2])$"),
        split="from_mother", mother="Rice_union_512_N_S_D2000",
    ),
}


def read_all_loci(files, min_cols, main_re):
    """⚠️ 不在这里做 span 过滤：build_arab_union.py / build_gh_union.py 都没有，
       多一道会把数据集改掉。MAX_SPAN 是上游 02/并集组装阶段的事（实测现网数据 span>1Mb 为 0 条）。"""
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
    """(chrom,start) 排序后按 TOL 贪心合并同名位点；语义同 build_arab_union.py / build_gh_union.py"""
    rows.sort(key=lambda r: (r[0], r[1]))
    merged = []
    for c, s, e, rd in rows:
        if merged:
            last = merged[-1]
            if (last[0] == c and abs(s - last[1]) <= TOL and abs(e - last[2]) <= TOL):
                last[1] = min(last[1], s)
                last[2] = max(last[2], e)
                last[3] = max(last[3], rd)
                continue
        merged.append([c, s, e, rd])
    return merged


def nms_peel(loci, D):
    """最小间距 D 贪心选点（按支持读段降序）。语义同 03_正样本_并集.py 的 --nms-D 与两个构建器。

    ⚠️ 排序键必须**只有** -reads 且保持稳定（Python sort 稳定 → 同 reads 时按输入的
       (chrom,start) 升序）。build_arab_union.py 原句即 `sorted(remaining, key=lambda i: -loci[i][3])`。
       2026-09-19 实测：多挂一个 tie-break（如 -end / -n_support）会让 512bp/D=250 的
       At 数据集与既有 At_union_512_N_S_D250 差 28 个位点 —— 不是同一个数据集。
    """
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


def cnum(c):
    m = re.search(r"(\d+)$", c)
    return int(m.group(1)) if m else 0


def pick_test_ad(chrom_counts, total, kA, kD):
    """四倍体棉花 kA/kD 平衡搜 ~70/30（照 build_gh_union.py）"""
    A = sorted([c for c in chrom_counts if c.startswith("A")], key=cnum)
    D = sorted([c for c in chrom_counts if c.startswith("D")], key=cnum)
    best = None
    for ta in itertools.combinations(A, kA):
        for td in itertools.combinations(D, kD):
            ts = set(ta) | set(td)
            te = sum(chrom_counts[c] for c in ts)
            err = abs((total - te) / total - 0.70)
            if best is None or err < best[0]:
                best = (err, ts, total - te, te)
    return best[1]


# ───────────────────────── v2 新增：从母集反解 test 染色体 ─────────────────────────
def test_chroms_from_mother(ds_root, mother):
    """读母集 test/positive.fa 的 header（>cotton:{chrom}:{s}-{e}）反解 test 染色体集合。"""
    f = os.path.join(ds_root, mother, "test", "positive.fa")
    if not os.path.isfile(f):
        sys.exit("!! 母集 test 正样本不存在：%s" % f)
    chroms = set()
    rx = re.compile(r"^>cotton:([^:]+):(\d+)-(\d+)$")
    with open(f) as fh:
        for line in fh:
            if line.startswith(">"):
                m = rx.match(line.rstrip())
                if not m:
                    sys.exit("!! 母集 header 解析失败：%r" % line[:80])
                chroms.add(m.group(1))
    return chroms


# ───────────────────── v2 新增：ρ 判据扫描（替代已丢失的 D_scan_by_L.py）─────────────────────
def read_fai_lens(ref):
    fai = ref + ".fai"
    if not os.path.isfile(fai):
        sys.exit("!! 缺 .fai：%s（先 samtools faidx）" % fai)
    lens = {}
    with open(fai) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 2:
                lens[p[0]] = int(p[1])
    return lens


def clear_len(loci, L, lens, main_re, min_dist=MIN_DIST):
    """主染色体上「距任一正样本序列（两侧各扩 L/2）≥ min_dist」的总长（净空）。"""
    total = sum(v for k, v in lens.items() if main_re.match(k))
    half = L // 2
    prot = []
    for c, s, e, rd in loci:
        if c not in lens:
            continue
        a = max(0, s - half - min_dist)
        b = min(lens[c], e + half + min_dist)
        if b > a:
            prot.append((c, a, b))
    prot.sort()
    covered = 0
    cur_c = cur_a = cur_b = None
    for c, a, b in prot:
        if cur_c == c and a <= cur_b:
            cur_b = max(cur_b, b)
        else:
            if cur_c is not None:
                covered += cur_b - cur_a
            cur_c, cur_a, cur_b = c, a, b
    if cur_c is not None:
        covered += cur_b - cur_a
    return total - covered


def scan_D(loci_all, lens, main_re, sp):
    """逐长度给出 D*=min{D: ρ(D)≤1}（候选档照设计文档 §3.2 的量级）。"""
    cand = [0, 50, 250, 500, 1000, 2000, 5000, 10000]
    print("[%s] ρ 判据扫描（MIN_DIST=%d，候选 D=%s）" % (sp, MIN_DIST, cand), flush=True)
    print("  %-6s %-8s %-10s %-8s %s" % ("L", "D*", "n_pos@D*", "ρ@D*", "净空(Mb)@D*"))
    for L in (128, 256, 384, 512, 768, 1024, 2048, 4096):
        row = None
        for D in cand:
            loc = [loci_all[i] for i in nms_peel(loci_all, D)] if D > 0 else list(loci_all)
            clear = clear_len(loc, L, lens, main_re)
            rho = len(loc) / (clear / L) if clear > 0 else float("inf")
            if rho <= 1.0:
                row = (D, len(loc), rho, clear)
                break
        if row is None:
            print("  %-6d %s" % (L, "❌ 候选档内无 D 满足 ρ≤1（需更大 D，须人工") )
        else:
            print("  %-6d %-8d %-10d %-8.3f %.1f" % (L, row[0], row[1], row[2], row[3] / 1e6))


def count_fa(path):
    return sum(1 for _ in open(path) if _.startswith(">"))


def trim_fa_to(path, n):
    """把 FA 截到前 n 条（负样本已 shuffle 过 → 截尾等价于随机丢弃，无偏）。

    [2026-09-19 新增] 06_负样本_严格.py 的「非重复区」段按染色体配额 max(1, round(...)) 取数，
    多条染色体的四舍五入可能合计**多出 1~几条**（实测 At 4096：非重复区 5521 / 目标 5520）。
    项目标准是**严格 1:1**，所以这里兜一道，多了就截、少了仍然判失败。
    """
    tmp = path + ".trim"
    kept = 0
    with open(path) as fi, open(tmp, "w") as fo:
        for line in fi:
            if line.startswith(">"):
                if kept >= n:
                    break
                kept += 1
            fo.write(line)
    os.replace(tmp, path)
    return kept


def build_one(sp, spc, L, nms_d, loci_all, test_chroms, root, scratch, force):
    name = "%s_union_%d_N_S%s" % (sp, L, "_D%d" % nms_d if nms_d > 0 else "")
    outdir = os.path.join(root, name)
    loci = [m for m in loci_all if m[3] >= 0]          # N 档（无门槛）
    if nms_d > 0:
        idx = nms_peel(loci, nms_d)
        loci = [loci[i] for i in idx]
    train = [m for m in loci if m[0] not in test_chroms]
    test = [m for m in loci if m[0] in test_chroms]
    print("[%s L=%d] NMS D=%d → 位点 %d（train %d / test %d）"
          % (sp, L, nms_d, len(loci), len(train), len(test)), flush=True)

    rec = dict(species=sp, seq_len=L, nms_D=nms_d, dataset=name,
               loci_total=len(loci), loci_train=len(train), loci_test=len(test))
    for part, ploci in (("train", train), ("test", test)):
        d = os.path.join(outdir, part)
        if os.path.isdir(d) and os.listdir(d) and not force:
            print("  [%s] %s 已存在且非空，跳过（--force 可覆盖）" % (part, d), flush=True)
            continue
        os.makedirs(d, exist_ok=True)
        bed = os.path.join(scratch, "%s_%d_all_%s.bed" % (sp, L, part))
        with open(bed, "w") as f:
            for c, s, e, r in ploci:
                f.write("%s\t%d\t%d\n" % (c, s, e))
        pos_fa = os.path.join(d, "positive.fa")
        neg_fa = os.path.join(d, "negative.fa")
        pos_bed = os.path.join(d, "%s_pos.bed" % part)
        subprocess.run(["python3", POS_SCRIPT, bed, spc["ref"],
                        "--seq-len", str(L), "--out", pos_fa], check=True)
        # 由正样本 FA header 反推断点 bed（保证负样本严格 1:1 对齐，同既有构建器）
        with open(pos_bed, "w") as pbi, open(pos_fa) as fi:
            for line in fi:
                if line.startswith(">"):
                    p = line[1:].rstrip().split(":")
                    if len(p) >= 3 and "-" in p[2]:
                        pbi.write("%s\t%s\n" % (p[1], p[2].replace("-", "\t")))
        cmd = ["python3", NEG_SCRIPT, "--name", spc["neg_name"] % part,
               "--ref", spc["ref"], "--seq-len", str(L),
               "--bed", pos_bed, "--pos-fa", pos_fa, "--out", neg_fa]
        if spc["te"] > 0:
            cmd += ["--te", str(spc["te"]), "--te-bed", spc["tebed"]]
        subprocess.run(cmd, check=True,
                       env={**dict(os.environ), "NEG_ROUNDS": "32", "NEG_MULT": "32"})
        np_, nn_ = count_fa(pos_fa), count_fa(neg_fa)
        if nn_ > np_:
            nn_ = trim_fa_to(neg_fa, np_)
            print("  [%s] 负样本多出，已截到严格 1:1（%d）" % (part, nn_), flush=True)
        rec["%s_pos" % part] = np_
        rec["%s_neg" % part] = nn_
        flag = "OK" if np_ == nn_ else "FAIL"
        print("  [%s] 正 %d / 负 %d %s" % (part, np_, nn_, flag), flush=True)
        if flag == "FAIL":
            print("!! %s %s 正负不一致，构建不通过" % (name, part), flush=True)
            return None
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", required=True, choices=sorted(SPEC))
    ap.add_argument("--lens", nargs="+", type=int, default=[128, 256, 384, 512, 768, 1024, 2048, 4096])
    ap.add_argument("--nms-D", type=int, default=None,
                    help="公共位点集的 NMS 半径（全长度共用；0=不启用）。--scan-D 时可省")
    ap.add_argument("--outdir-root", default=DS)
    ap.add_argument("--ds-root", default=DS, help="母集所在根（split=from_mother 用）")
    ap.add_argument("--only", type=int, default=None, help="只建这一个长度（便于逐个记录）")
    ap.add_argument("--scan-D", action="store_true", help="只做 ρ/D* 扫描（前置门），不建集")
    ap.add_argument("--force", action="store_true", help="已存在的产物目录允许覆盖")
    args = ap.parse_args()

    spc = SPEC[args.species]
    scratch = os.path.join(args.outdir_root, "_lengrad_build")
    os.makedirs(scratch, exist_ok=True)

    files = []
    for p in spc["sources"]:
        files += sorted(glob.glob(p))
    if not files:
        sys.exit("!! 找不到 all_loci 源文件：%s" % spc["sources"])
    rows = read_all_loci(files, spc["min_cols"], spc["main_re"])
    loci_all = merge_all(rows)
    print("[%s] 源文件 %d 个 → 合并后主染色体位点 %d" % (args.species, len(files), len(loci_all)), flush=True)

    if args.scan_D:
        lens = read_fai_lens(spc["ref"])
        scan_D(loci_all, lens, spc["main_re"], args.species)
        print("=== SCAN_D_DONE %s ===" % args.species)
        return

    if args.nms_D is None:
        sys.exit("!! 需要 --nms-D（或用 --scan-D 先扫）")

    if spc["split"] == "chrom":
        test_chroms = spc["test_chroms"]
    elif spc["split"] == "from_mother":
        test_chroms = test_chroms_from_mother(args.ds_root, spc["mother"])
        print("[%s] test 染色体（反解自母集 %s）：%s"
              % (args.species, spc["mother"], sorted(test_chroms, key=cnum)), flush=True)
    else:
        cc = {}
        for m in loci_all:
            cc[m[0]] = cc.get(m[0], 0) + 1
        test_chroms = pick_test_ad(cc, len(loci_all), spc["ka"], spc["kd"])
        print("[%s] test 染色体 %s" % (args.species, sorted(test_chroms)), flush=True)

    lens = [args.only] if args.only else args.lens
    recs = []
    for L in lens:
        t0 = time.time()
        rec = build_one(args.species, spc, L, args.nms_D, loci_all, test_chroms,
                        args.outdir_root, scratch, args.force)
        if rec:
            rec["seconds"] = int(time.time() - t0)
            rec["ts"] = time.strftime("%F %T")
            recs.append(rec)
        print("---- L=%d 用时 %d min ----" % (L, (time.time() - t0) / 60), flush=True)

    man = os.path.join(scratch, "lengrad_manifest.tsv")
    cols = ["species", "seq_len", "nms_D", "dataset", "loci_total", "loci_train", "loci_test",
            "train_pos", "train_neg", "test_pos", "test_neg", "seconds", "ts"]
    new = not os.path.isfile(man)
    with open(man, "a") as f:
        if new:
            f.write("\t".join(cols) + "\n")
        for r in recs:
            f.write("\t".join(str(r.get(c, "-")) for c in cols) + "\n")
    print("清单: %s" % man)
    print("=== LENGRAD_BUILD_DONE %s ===" % args.species)


if __name__ == "__main__":
    main()
