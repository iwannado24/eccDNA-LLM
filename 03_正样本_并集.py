#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""【金标准·参考】正样本_并集.py —— 并集正样本位点构建（三工具任一检出，命名后缀 union）。

来源：/data3/zyd/scripts/build_gh_single_all.py（Gh 并集金标准）。
"并集"= 三工具（Circle-Map / Circle_finder / ecc_finder）任一出检出合并；与【03_正样本_3中2.py】
（≥2 工具检出，3中2）是**两个并列的位点来源口径**，各自独立成脚本，互不混入。
⚠️ 口径判定（并集=任一工具检出）发生在上游 **02_位点合并_并集判定.py --filter-all**，
   本脚本**不做并集判定**，只做：跨样本合并 → 读段门槛 → 主染色体 → **NMS/错位** → 切分 → 写 bed。

输入（每样本）: {loci-dir}/{sample}.union.all_loci.tsv（02 并集判定产物）
  列 = chrom  start  end  reads  is_rep
  - 第4列 reads = 三工具支持读段汇总（**本脚本唯一消费的列**）
  - 第5列 is_rep = 重复区标记 0/1（**不是 n_support**，服务器真实文件核实：
    Ga-1.union.all_loci.tsv 52759/35473 分列 0/1）；合并时做 OR（任一重复即标重复）
🚫 历史坑（2026-09-02 评审确认）：union.all_loci.tsv 第5列曾误当 n_support 用
   （3中2 版因此产出 0 位点，已修）；本脚本过滤不依赖第5列，仅 reads 门槛生效。

流程：
  1. 读两样本（如 Ga-1/Ga-2）的 union.all_loci.tsv → same_locus(TOL=250) 合并（min/max 拓界）
  2. 读段门槛（--thr 0/1/5 = N/0/5：N=无门槛、0=剔0(reads>=1)、5=剔5(reads>=5)）→ 过滤
  3. 仅保留主染色体（--main-re，四倍体 A2_Chr/D5_Chr、二倍体 Chr）
  4. **[2026-09-16 新增] 正样本最小间距 NMS / 错位**（--nms-D / --displace-k，见下）
  5. 染色体级 ~70/30 切分 train/test（四倍体 kA/kD 平衡、二倍体简单 k 组合），染色体不交叉
  6. 写 train_pos.bed / test_pos.bed（断点跨度区间）→ 后续调用【05_正样本_序列提取.py】提序列

[2026-09-16 新增] 正样本最小间距 NMS / 错位 —— 为什么放在本脚本：
  D 是一个**跨样本的全局约束**，必须在 merge_loci() 之后施加。
  （曾在 02 里试过逐样本 NMS —— 实测无效：同一个 eccDNA 被 27 个样本各调用一次、
    坐标几乎相同，逐样本 NMS 看不见彼此。水稻实测：逐样本 NMS 后 ρ=44.7 仍不可行，
    全局 NMS 后 ρ=0.425 可行。见 归档/问题记录_20260916_.../README.md）

  动机：负样本必须距任一**正样本序列** >= MIN_DIST。正样本越密，净空越小；
        密到一定程度负样本就构建不出来（水稻按原口径需要 18 倍净空，完全不可行）。
  做法：**NMS** —— 每个 D 邻域只保留支持读段数最高的那个位点。
  D 由「能否构建出负样本」**直接解出**，不拍脑袋：
        ρ(D) = n_pos(D) / ( 净空(MIN_DIST) / L )  <= 1  的**最小** D
        因为 D↑ → 保留点↓ 且保护区域↓ → 净空↑ → ρ **单调下降**，故 D* 唯一。
  实测（2026-09-16，详见 待定/正负样本通用规则_研究_20260916.md）：
        Rice  N/0/5 → D=2000   (n_pos 186万 → 10.6万，含 71% 支持读段)
        At    N/0/5 → D=250    (ρ 0.44 / 0.42 / 0.14)
        Gh/Ga/Gr/F1 → D=250    (ρ <= 0.034)
  --displace-k k  **错位**：NMS 会丢掉 <D 的邻近位点，而那些可能是**真实的不同** eccDNA。
        剔除已用于构建的位点、在剩余位点里再取一轮 → 得到与第 1 份**正样本互斥、分布相似**
        的并列数据集（命名后缀 _off2/_off3…）。实测水稻 D=2000 的覆盖曲线：
        5 份 71% 支持度、9 份 85%、14 份 95%（每份成本线性，建议 5 份）。
        ⚠️ 只保证**各份内部**间距 ≥D；与第 1 份的点之间**仍可能 <D**。故各份可作为**并列
        数据集**独立训练/评测，但**不可交叉用作 train/test**（正样本序列空间重叠 → 泄漏）。
        输出自动加 `_off<k>` 后缀（k=1 不加），避免同名覆盖第 1 份。

用法:
  python 正样本_并集.py --samples Ga-1 Ga-2 \
      --ref $ECCDNA_ROOT/00_genome/cotton/cotton_Ga.fa \
      --loci-dir $ECCDNA_ROOT/04_datasets/_union_build/cotton \
      --out-prefix $ECCDNA_ROOT/04_datasets/Ga_union_512_N_S \
      --thr 0 --main-re '^Chr[0-9]+$'        # N=thr 0, 0=thr 1, 5=thr 5
  # 水稻（含 NMS 与错位第 3 份）：
  python 正样本_并集.py --samples <27 个样本> --ref .../rice_IRGSP1.0.fa \
      --loci-dir $ECCDNA_ROOT/04_datasets/_union_build/rice \
      --out-prefix .../Rice_union_600_N_S --thr 0 \
      --main-re '^([1-9]|1[0-2])$' --nms-D 2000 --displace-k 3
运行环境: 任意 python3（纯标准库）；服务器用 ~/miniconda3/envs/eccdna_shortread/bin/python。
"""
import argparse
import itertools
import os
import re
import sys
from collections import defaultdict

TOL = 250
NMS_D = 0          # NMS 半径（bp）；0 = 不启用（保持与历史口径一致）
DISPLACE_K = 1     # 错位序号：1=第一份；k>1 = 先剥离 k-1 轮再取第 k 轮


def read_all_loci(path):
    """读 union.all_loci.tsv（chrom start end reads is_rep）→ [(chrom,start,end,reads,is_rep)]。"""
    rows = []
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 5:
                continue
            try:
                rows.append((p[0], int(p[1]), int(p[2]), int(p[3]), int(p[4])))
            except ValueError:
                continue
    return rows


def same_locus(a, b, tol=TOL):
    """两 locus 是否算同一并集位点：同染色体、两端点差均 <=tol 且区间相邻/重叠（容差扩展）。"""
    if a[0] != b[0]:
        return False
    s1, e1 = a[1], a[2]
    s2, e2 = b[1], b[2]
    if e1 < s2 - tol or e2 < s1 - tol:
        return False
    if abs(s1 - s2) > tol or abs(e1 - e2) > tol:
        return False
    return True


def cnum(c):
    m = re.search(r"(\d+)$", c)
    return int(m.group(1)) if m else 0


def merge_loci(rows):
    """排序后 same_locus 合并（min/max 拓界；reads 取最大；is_rep 取 OR=任一重复即标重复）。
    注：第5列是 is_rep（0/1），非 n_support——并集口径本就不看工具数，本列不参与过滤。"""
    rows.sort(key=lambda r: (r[0], r[1]))
    merged = []
    for c, s, e, rd, rep in rows:
        if not merged:
            merged.append([c, s, e, rd, rep])
            continue
        last = merged[-1]
        if same_locus((c, s, e), (last[0], last[1], last[2])):
            last[1] = min(last[1], s); last[2] = max(last[2], e)
            last[3] = max(last[3], rd); last[4] = last[4] or rep
        else:
            merged.append([c, s, e, rd, rep])
    return merged


def nms_peel(loci, D, k=1):
    """按最小间距 D 贪心选点，返回**被选中位点的下标**（调用方据此保留其余列）。

    loci : [(chrom, start, end, reads, is_rep), ...]（只用到前 4 列）
    D    : 最小间距（bp）。两点间距 = max(0, max(s1-e2, s2-e1))，< D 视为"太近"。
    k    : 错位序号。1 = 直接选一轮（第一份数据集）；
           k>1 = 先把前 k-1 轮已选的位点**剔出候选**，再选一轮 —— 得到与第 1 份
                 正样本互斥、但分布相似的并列数据集（命名后缀 _off2/_off3…）。

    ⚠️ 实现要点（踩过的坑，别改回去）：
      · 邻域查询必须用「按 D 分桶」，O(n) 均摊。
        早期版本用 bisect 查一个 starts 列表，但那列表是按 reads 序 append 的、
        **并非有序** → bisect 返回垃圾区间 → 约束完全失效
        （症状：D 从 250 涨到 10000，保留数只从 178 万降到 129 万；
         而 373 Mb 基因组在 10 kb 间距下最多只能放 3.7 万个点）。
      · 贪心优先级 = 支持读段数降序（reads 高者优先保留）。
      · 由此得到单调性：D↑ → 保留点↓ → 净空↑ → ρ↓，故 D* 唯一可解。
    """
    if D <= 0 or not loci:
        return list(range(len(loci)))
    remaining = list(range(len(loci)))
    picked = []
    for round_i in range(1, k + 1):
        order = sorted(remaining, key=lambda i: -loci[i][3])
        buckets = defaultdict(list)     # (chrom, s//D) -> [(s, e)]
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
                    buckets[(c, b)].append((s, e))
                picked.append(i)
        if round_i >= k:
            break
        picked_set = set(picked)
        remaining = [i for i in remaining if i not in picked_set]
        if not remaining:
            return []
    return picked


def split_70_30(loci, main_re):
    """染色体级 ~70/30 切分：四倍体(A/D)用 kA/kD 平衡，二倍体用简单 k 组合。test_set 来自某些染色体。"""
    n_chrom = {}
    for m in loci:
        n_chrom[m[0]] = n_chrom.get(m[0], 0) + 1
    A = sorted([c for c in n_chrom if re.match(r"^(A\d+|A2_Chr\d+)$", c)], key=cnum)
    D = sorted([c for c in n_chrom if re.match(r"^(D\d+|D5_Chr\d+)$", c)], key=cnum)
    best = None
    if A and D:
        for kA in range(1, len(A) + 1):
            for kD in range(1, len(D) + 1):
                for ta in itertools.combinations(A, kA):
                    for td in itertools.combinations(D, kD):
                        ts = set(ta) | set(td)
                        te = sum(n_chrom[c] for c in ts)
                        err = abs((len(loci) - te) / len(loci) - 0.70)
                        if best is None or err < best[0]:
                            best = (err, ts, te, len(loci) - te)
    else:
        chroms = sorted(n_chrom, key=cnum)
        for k in range(1, len(chroms)):
            for combo in itertools.combinations(chroms, k):
                te = sum(n_chrom[c] for c in combo)
                err = abs((len(loci) - te) / len(loci) - 0.70)
                if best is None or err < best[0]:
                    best = (err, set(combo), te, len(loci) - te)
    _, test_set, te, tr = best
    return test_set, tr, te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", nargs="+", required=True, help="如 Ga-1 Ga-2")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--loci-dir", required=True, help="含 {sample}.union.all_loci.tsv")
    ap.add_argument("--out-prefix", required=True,
                    help="如 .../Ga_union_512_N_S。⚠️ 请勿在 prefix 末尾包含 _off<k> —— "
                         "错位后缀由 --displace-k 自动追加（k=1 不加）")
    ap.add_argument("--thr", type=int, default=0, help="读段门槛：N=0, 0=1, 5=5")
    ap.add_argument("--main-re", default=r"^(?:A2_Chr\d+|D5_Chr\d+|A\d+|D\d+|Chr\d+)$")
    ap.add_argument("--nms-D", type=int, default=NMS_D,
                    help="[2026-09-16 新增] 正样本最小间距 NMS 半径 bp；"
                         "0=不启用（默认，保持历史口径）。按负样本可行性解出："
                         "棉花/拟南芥 250、水稻 2000")
    ap.add_argument("--displace-k", type=int, default=DISPLACE_K,
                    help="[2026-09-16 新增] 错位序号：1=第一份（默认）；k>1=先剥离 k-1 轮再取，"
                         "产出与第 1 份互斥的并列数据集（命名后缀 _off<k>）")
    args = ap.parse_args()
    main_re = re.compile(args.main_re)

    all_rows = []
    for s in args.samples:
        p = os.path.join(args.loci_dir, "%s.union.all_loci.tsv" % s)
        if not os.path.exists(p):
            print("!! 缺失 %s" % p); return
        all_rows += read_all_loci(p)
    loci = [m for m in merge_loci(all_rows) if m[3] >= args.thr and main_re.match(m[0])]
    print("并集 thr=%d 后主染色体位点: %d" % (args.thr, len(loci)))

    # [2026-09-16 新增] 正样本最小间距 NMS / 错位（必须在此处：跨样本合并之后）
    if args.nms_D > 0:
        _before = len(loci)
        _idx = nms_peel(loci, args.nms_D, args.displace_k)
        loci = [loci[i] for i in _idx]
        print("  [NMS] D=%d bp, 错位第 %d 份: %d -> %d 位点（保留 %.1f%%）"
              % (args.nms_D, args.displace_k, _before, len(loci),
                 100.0 * len(loci) / _before if _before else 0.0))
    elif args.displace_k != 1:
        print("  [NMS] --nms-D=0 时 --displace-k 无效（错位依赖 NMS），已忽略 k=%d"
              % args.displace_k)

    # [2026-09-16 修复] 空位点保护：NMS / thr 过滤后 loci 可能为空
    # （例如 --displace-k 超过可用轮数时 nms_peel 返回 []），此时 split_70_30 里 best
    # 保持 None → 解包报 "TypeError: cannot unpack non-sequence NoneType"，报错难懂。
    if not loci:
        print("!! 过滤后无位点（--thr=%d, --nms-D=%d, --displace-k=%d），无法切分，退出"
              % (args.thr, args.nms_D, args.displace_k))
        return

    test_set, tr, te = split_70_30(loci, main_re)
    print("切分: train %.1f%% (%d) / test %.1f%% (%d)" % (tr / len(loci) * 100, tr, te / len(loci) * 100, te))
    train_loci = [m for m in loci if m[0] not in test_set]
    test_loci = [m for m in loci if m[0] in test_set]
    # [2026-09-16 修复] 错位数据集自动加 _off<k> 后缀（k=1 不加）—— 否则用同一个 --out-prefix
    # 跑 --displace-k 2 会静默覆盖第 1 份（canonical）数据集。与 §1.3「_off<k> 省略 = 第 1 份」一致。
    # [2026-09-16 二审/三审] --out-prefix 自带 _off<k> 的处理：
    #   · 与 --displace-k **一致** → 规范化（去重），避免产出 ..._off2_off2
    #   · 与 --displace-k **不一致** → 直接报错退出（三审方案 1，最安全）
    #     否则会出现这个陷阱：用户本想产 off2，脚本却把 **canonical 名**按当前参数
    #     （默认 k=1）重写一遍；若该 canonical 集原本是用别的参数（如别的 --thr / NMS）建的，
    #     就会被静默改变内容。
    _base = args.out_prefix
    _m = re.search(r"_off(\d+)$", _base)
    if _m:
        _pk = int(_m.group(1))
        if _pk != args.displace_k:
            sys.exit("!! --out-prefix 自带 _off%d，但 --displace-k=%d，两者不一致，已退出。"
                     "请二选一：① prefix 去掉 _off%d、用 --displace-k %d 控制份数；"
                     "② prefix 保留 _off%d 且显式传 --displace-k %d。"
                     % (_pk, args.displace_k, _pk, _pk, _pk, _pk))
        _base = re.sub(r"_off\d+$", "", _base)
        print("  [提示] --out-prefix 自带 _off%d，与 --displace-k 一致，已规范化" % _pk)
    _suffix = "" if args.displace_k == 1 else "_off%d" % args.displace_k
    with open(_base + _suffix + ".train_pos.bed", "w") as f:
        for m in train_loci:
            f.write("%s\t%d\t%d\n" % (m[0], m[1], m[2]))
    with open(_base + _suffix + ".test_pos.bed", "w") as f:
        for m in test_loci:
            f.write("%s\t%d\t%d\n" % (m[0], m[1], m[2]))
    print("已写 %s%s.{train,test}_pos.bed —— 下一步用【正样本_序列提取.py】提正样本序列"
          % (_base, _suffix))


if __name__ == "__main__":
    main()
