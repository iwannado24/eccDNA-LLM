#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""棉花 Gh 并集版数据集构建（2026-09-16 重建用）

结构照搬 build_arab_union.py（At 驱动），只有三处不同：
  1. 数据源 = Gh-1/Gh-2/combined_asym.all_loci.tsv（build_union_asym_dump.sh 产物，已按 A+B 重跑）
  2. 切分 = 按 kA/kD 平衡搜索 ~70/30（照 build_gh_single_all.py，默认 kA=kD=4），
     而 At 是固定染色体 {2,4}
  3. 负样本**不带 --te 诱饵**（照 assemble_union_asym.sh；At 带 --te 0.3）

NMS：Gh 全部档位 D=0（新位点集上实测 ρ≤0.027，负样本净空充裕）→ 输出名不带 _D<N> 后缀。
产物：{DS}/Gh_union_{L}_{N|0|5}_S/{train,test}/{positive.fa,negative.fa,{train,test}_pos.bed}

用法: python3 build_gh_union.py [--thr all ge1 ge5] [--len 512]
"""
import argparse
import itertools
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))               # 实施/
SCR = os.path.dirname(HERE)                                      # 仓库根
_WORK = os.path.join(os.environ.get("ECCDNA_ROOT", "."))
GENOME = os.path.join(_WORK, "00_genome")
BUILD = os.path.join(_WORK, "04_datasets", "_union_build")
DS = os.path.join(_WORK, "04_datasets")
REF = os.path.join(GENOME, "cotton", "cotton_Gh.fa")
SAMPLES = ("Gh-1", "Gh-2")
MAIN_RE = re.compile(r"^([AD]\d+)$")
TOL = 250
SUFFIX = {"all": "N", "ge1": "0", "ge5": "5"}
# [2026-09-21] 600 档已弃用（其负样本脚本 extract_negative_600.py 已归档）
NEG = {512: SCR + "/06_负样本_严格.py"}          # 发布版：参数化严格负样本（调用时传 --seq-len）
# [2026-09-16] Gh 全部档位无需 NMS（D=0 时 ρ≤0.027）→ 保持历史口径，名字不变
NMS_D_BY_THR = {"all": 0, "ge1": 0, "ge5": 0}
KA, KD = 4, 4          # 照 build_gh_single_all.py 的默认（kA=kD 保持长短比 1:1）


def read_all_loci(path):
    rows = []
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 5:
                continue
            try:
                rows.append((p[0], int(p[1]), int(p[2]), int(p[3])))
            except ValueError:
                continue
    return rows


def same_locus(a, b, tol=TOL):
    if a[0] != b[0]:
        return False
    s1, e1 = a[1], a[2]
    s2, e2 = b[1], b[2]
    if e1 < s2 - tol or e2 < s1 - tol:
        return False
    if abs(s1 - s2) > tol or abs(e1 - e2) > tol:
        return False
    return True


def nms_peel(loci, D, k=1):
    """同步自 03_正样本_并集.py / build_arab_union.py（Gh 目前恒 D=0，保留以备后用）。"""
    if D <= 0 or not loci:
        return list(range(len(loci)))
    remaining = list(range(len(loci)))
    picked = []
    for round_i in range(1, k + 1):
        order = sorted(remaining, key=lambda i: -loci[i][3])
        buckets = {}
        picked = []
        for i in order:
            c, s, e = loci[i][0], loci[i][1], loci[i][2]
            b0, b1 = s // D, e // D
            ok = True
            for b in range(b0 - 1, b1 + 2):
                for (s2, e2) in buckets.get((c, b), ()):
                    if (s - e2) < D and (s2 - e) < D:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                for b in range(b0, b1 + 1):
                    buckets.setdefault((c, b), []).append((s, e))
                picked.append(i)
        if round_i >= k:
            break
        ps = set(picked)
        remaining = [i for i in remaining if i not in ps]
        if not remaining:
            return []
    return picked


def cnum(c):
    m = re.search(r"(\d+)$", c)
    return int(m.group(1)) if m else 0


def merge_all():
    rows = []
    for s in SAMPLES:
        p = "%s/%s/combined_asym.all_loci.tsv" % (BUILD, s)
        if os.path.isfile(p):
            rows += read_all_loci(p)
        else:
            sys.exit("!! 缺失 %s" % p)
    rows.sort(key=lambda r: (r[0], r[1]))
    merged = []
    for c, s, e, rd in rows:
        if not MAIN_RE.match(c):
            continue
        if not merged:
            merged.append([c, s, e, rd])
            continue
        last = merged[-1]
        if same_locus((c, s, e), (last[0], last[1], last[2])):
            last[1] = min(last[1], s)
            last[2] = max(last[2], e)
            last[3] = max(last[3], rd)
        else:
            merged.append([c, s, e, rd])
    return merged


def pick_test_ad(chrom_counts, total, kA=KA, kD=KD):
    """tetraploid：kA/kD 平衡搜 ~70/30（照 build_gh_single_all.py）。"""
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
    return best[1], best[2], best[3]


def count_fa(path):
    return sum(1 for _ in open(path) if _.startswith(">"))


def build_one(thr_name, thr, L, loci_all, test_chroms):
    loci = [m for m in loci_all if m[3] >= thr]
    _d = NMS_D_BY_THR.get(thr_name, 0)
    _nms = "_D%d" % _d if _d > 0 else ""
    if _d > 0:
        _before = len(loci)
        _idx = nms_peel(loci, _d)
        loci = [loci[i] for i in _idx]
        print("[%s %d] NMS D=%d: %d -> %d 位点" % (thr_name, L, _d, _before, len(loci)))
    train = [m for m in loci if m[0] not in test_chroms]
    test = [m for m in loci if m[0] in test_chroms]
    print("[Gh %s %d] 位点 %d -> train %d / test %d" % (thr_name, L, len(loci), len(train), len(test)))
    for part, ploci in (("train", train), ("test", test)):
        d = "%s/Gh_union_%d_%s_S%s/%s" % (DS, L, SUFFIX[thr_name], _nms, part)
        os.makedirs(d, exist_ok=True)
        bed = "%s/Gh_union_%d_%s_%s.bed" % (BUILD, L, SUFFIX[thr_name], part)
        with open(bed, "w") as f:
            for c, s, e, r in ploci:
                f.write("%s\t%d\t%d\n" % (c, s, e))
        pos_fa = "%s/positive.fa" % d
        neg_fa = "%s/negative.fa" % d
        pos_bed = "%s/%s_pos.bed" % (d, part)
        subprocess.run(["python3", HERE + "/build_union_fa.py", bed, REF,
                        "--seq-len", str(L), "--out", pos_fa], check=True)
        # 由 FA header 重建 bed（与 positive.fa 完全一致，保证负样本 1:1）
        with open(pos_bed, "w") as pbi, open(pos_fa) as fi:
            for line in fi:
                if line.startswith(">"):
                    h = line[1:].rstrip()
                    parts = h.split(":")
                    if len(parts) >= 3 and "-" in parts[2]:
                        pbi.write("%s\t%s\n" % (parts[1], parts[2].replace("-", "\t")))
        # 严格负样本（无 --te，照 assemble_union_asym.sh）
        subprocess.run(["python3", NEG[L], "--name", "Gh-union-%s-%s" % (thr_name, part),
                        "--ref", REF, "--bed", pos_bed, "--pos-fa", pos_fa, "--out", neg_fa,
                        "--seq-len", str(L)],
                       env={**dict(os.environ), "NEG_ROUNDS": "32", "NEG_MULT": "32"}, check=True)
        np_ = count_fa(pos_fa)
        nn_ = count_fa(neg_fa)
        print("  [%s] 正 %d / 负 %d %s" % (part, np_, nn_, "OK" if np_ == nn_ else "FAIL"))
        if abs(np_ - nn_) > 1:
            print("!! Gh %s %s 正负不一致" % (SUFFIX[thr_name], part))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", nargs="+", choices=["all", "ge1", "ge5"], default=["all", "ge1", "ge5"])
    ap.add_argument("--len", nargs="+", type=int, choices=[512], default=[512])  # [2026-09-21] 600 档已弃用
    args = ap.parse_args()
    thr_map = {"all": 0, "ge1": 1, "ge5": 5}

    loci_all = merge_all()
    print("Gh 合并后主染色体位点: %d" % len(loci_all))
    chrom_counts = {}
    for m in loci_all:
        chrom_counts[m[0]] = chrom_counts.get(m[0], 0) + 1
    test_chroms, tr, te = pick_test_ad(chrom_counts, len(loci_all))
    print("切分 kA=%d kD=%d: test 染色体 %s  train %d / test %d"
          % (KA, KD, sorted(test_chroms), tr, te))
    for thr_name in args.thr:
        for L in args.len:
            build_one(thr_name, thr_map[thr_name], L, loci_all, test_chroms)
    print("=== GH_UNION_BUILD_DONE ===")


if __name__ == "__main__":
    main()
