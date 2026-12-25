#!/usr/bin/env python3
"""拟南芥 AT 并集版数据集构建：12 样本三工具并集（含单工具 n_support=1）→
三档过滤 无门槛(all)/剔0(ge1)/剔5(ge5) × 512/600 → 7:3 染色体分区(train=chr1,3,5 / test=chr2,4)
→ build_union_fa 提取正样本 → extract_negative 负样本(含 30% TE 诱饵) → 组装 train/test。
依赖：run_arab_union_all.sh 已生成 {sample}.union.all_loci.tsv。
NMS：在「读段门槛过滤」之后、「train/test 切分」之前做正样本最小间距 NMS；At N 档/0 档 D=250，5 档 D=0。
输出：At_union_{512,600}_{N,0,5}_S[_D250]/{train,test}/，并写入 {train,test}_pos.bed（由正样本 FA header 反推的断点 bed）。
用法: python build_arab_union.py [--thr all ge1 ge5] [--len 512 600]
"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))               # 实施/
SCR = os.path.dirname(HERE)                                      # 仓库根
_WORK = os.path.join(os.environ.get("ECCDNA_ROOT", "."))
GENOME = os.path.join(_WORK, "00_genome")
BUILD = os.path.join(_WORK, "04_datasets", "_union_build", "arab")
DS = os.path.join(_WORK, "04_datasets")
REF = os.path.join(GENOME, "arab", "arab_TAIR10.fa")
TEBED = os.path.join(GENOME, "arab", "TAIR10_TE_norm.bed")
SAMPLES = ["SRR101632%d" % i for i in range(28, 40)]
MAIN_RE = re.compile(r"^\d+$")  # AT 主染色体 1-5
TOL = 250
TEST_CHROMS = {"2", "4"}
NEG = {512: SCR + "/06_负样本_严格.py"}          # 发布版：参数化严格负样本（调用时传 --seq-len）

NMS_D_BY_THR = {"all": 250, "ge1": 250, "ge5": 0}  # 各档位的 NMS 半径（bp）；0 = 不启用
SUFFIX = {"all": "N", "ge1": "0", "ge5": "5"}  # 命名规则后缀：<物种>_union_<长度>_<N/0/5>_<S>[_D<N>]


def read_all_loci(path):
    rows = []
    for line in open(path):
        p = line.rstrip("\n").split("\t")
        if len(p) < 4:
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
    """按最小间距 D 贪心选点，返回被选中位点的下标（支持读段数降序优先）。

    loci : [(chrom, start, end, reads, ...), ...]（只用前 4 列；本驱动为 4 元素 list）
    D    : 最小间距（bp）。两点间距 = max(0, max(s1-e2, s2-e1))，< D 视为"太近"。
    k    : 错位序号（本驱动暂不使用，保留参数以与 03 保持同款）。
    邻域查询必须用「按 D 分桶」，不能用按 reads 序排列的列表。
    """
    if D <= 0 or not loci:
        return list(range(len(loci)))
    remaining = list(range(len(loci)))
    picked = []
    for round_i in range(1, k + 1):
        order = sorted(remaining, key=lambda i: -loci[i][3])
        buckets = {}
        picked = []
        for i in order:
            c, s, e, _rd = loci[i][0], loci[i][1], loci[i][2], loci[i][3]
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
        picked_set = set(picked)
        remaining = [i for i in remaining if i not in picked_set]
        if not remaining:
            return []
    return picked


def merge_all():
    rows = []
    for s in SAMPLES:
        p = "%s/%s.union.all_loci.tsv" % (BUILD, s)
        if os.path.isfile(p):
            rows += read_all_loci(p)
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


def count_fa(path):
    return sum(1 for _ in open(path) if _.startswith(">"))


def build_one(thr_name, thr, L, loci_all):
    loci = [m for m in loci_all if m[3] >= thr]
    _d = NMS_D_BY_THR.get(thr_name, 0)  # 正样本最小间距 NMS（必须在门槛之后、切分之前：D 是全局约束）
    _nms = "_D%d" % _d if _d > 0 else ""  # 启用 NMS 才带 _D<N> 后缀
    if _d > 0:
        _before = len(loci)
        _idx = nms_peel(loci, _d)
        loci = [loci[i] for i in _idx]
        print("[%s %d] NMS D=%d: %d -> %d 位点（保留 %.1f%%）"
              % (thr_name, L, _d, _before, len(loci),
                 100.0 * len(loci) / _before if _before else 0.0))
    train = [m for m in loci if m[0] not in TEST_CHROMS]
    test = [m for m in loci if m[0] in TEST_CHROMS]
    print("[%s %d] 位点 %d → train %d / test %d" % (thr_name, L, len(loci), len(train), len(test)))
    for part, ploci in (("train", train), ("test", test)):
        bed = "%s/arab_union_%s_%s_%d.bed" % (BUILD, thr_name, part, L)
        pos_fa = "%s/arab_union_%s_%s_%d.fa" % (BUILD, thr_name, part, L)
        pos_bed = "%s/arab_union_%s_%s_%d.pos.bed" % (BUILD, thr_name, part, L)
        neg_fa = "%s/arab_union_%s_%s_%d.neg.fa" % (BUILD, thr_name, part, L)
        with open(bed, "w") as f:
            for c, s, e, r in ploci:
                f.write("%s\t%d\t%d\n" % (c, s, e))
        subprocess.run(["python3", HERE + "/build_union_fa.py", bed, REF,
                        "--seq-len", str(L), "--out", pos_fa], check=True)
        np_ = count_fa(pos_fa)
        with open(pos_bed, "w") as f, open(pos_fa) as fi:  # 由 FA header 生成 pos.bed（供负样本 GC 匹配）
            for line in fi:
                if line.startswith(">"):
                    h = line[1:].rstrip()
                    parts = h.split(":")
                    if len(parts) >= 3 and "-" in parts[2]:
                        f.write("%s\t%s\n" % (parts[1], parts[2].replace("-", "\t")))
        subprocess.run(["python3", NEG[L], "--name", "arab-union-%s-%s" % (thr_name, part),
                        "--ref", REF, "--bed", pos_bed, "--pos-fa", pos_fa, "--out", neg_fa,
                        "--seq-len", str(L),
                        "--te", "0.3", "--te-bed", TEBED],
                       env={**dict(os.environ), "NEG_ROUNDS": "32", "NEG_MULT": "32"}, check=True)
        nn_ = count_fa(neg_fa)
        print("  [%s] 正 %d / 负 %d %s" % (part, np_, nn_, "OK" if np_ == nn_ else "FAIL"))
        if abs(np_ - nn_) > 1:
            print("!! %s %s 正负不一致，跳过该版本" % (thr_name, part))
            return
        d = "%s/At_union_%d_%s_S%s/%s" % (DS, L, SUFFIX[thr_name], _nms, part)
        os.makedirs(d, exist_ok=True)
        os.system("cp %s %s/positive.fa" % (pos_fa, d))
        os.system("cp %s %s/negative.fa" % (neg_fa, d))
        os.system("cp %s %s/%s_pos.bed" % (pos_bed, d, part))   # 下游评测读这个


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", nargs="+", choices=["all", "ge1", "ge5"], default=["all", "ge1", "ge5"])
    ap.add_argument("--len", nargs="+", type=int, choices=[512], default=[512])  # 600 档已弃用
    args = ap.parse_args()
    thr_map = {"all": 0, "ge1": 1, "ge5": 5}

    loci_all = merge_all()
    print("合并后主染色体位点: %d" % len(loci_all))
    for thr_name in args.thr:
        for L in args.len:
            build_one(thr_name, thr_map[thr_name], L, loci_all)
    print("=== ARAB_UNION_BUILD_DONE ===")


if __name__ == "__main__":
    main()
