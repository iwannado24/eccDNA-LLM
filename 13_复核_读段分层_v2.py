#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""读段分层 AUC 复核 v2（2026-10-15）—— 由「只跑 Gh」扩到**全部 6 物种 × 7 模型**

**本文件是 `13_复核_读段分层.py`（v1）的多物种扩展版；v1 原样保留、未被覆盖。**
v2 与 v1 的关系：
  * v1 是本地一次性脚本（硬编码 `--samples Gh-1 Gh-2`、只支持 4 个模型、只算 Gh）；
  * v2 把「物种 → all_loci 源 + 主染色体正则 + 母集名」抽成 SPEC，**在服务器上直接跑**
    （读 `04_datasets` 与 `05_results`，不需要先把数据下载到本地）；
  * 模型扩到 **7 列**（+ PlantCaduceus-l32 / DeepBind / 4merLR）。

═══ 它回答什么（与 16_组装_读段分箱.py 的分工）═══════════════════════════════
16 是**建数据集**轨：按读段箱切出独立数据集、各箱独立训练 → 用于图4 的 AUC–读段数曲线。
本脚本是**不重训练**轨：在**同一个已训练模型**上，把测试正样本按读段数分层、逐层与全部负样本
算 AUC。两者互为交叉验证：
  * 不重训练轨**零样本量混淆**（模型不变），是本轴最干净的证据；
  * 但它产不出数据集行，故图4 表仍以 16 的产物为准。

分箱沿用 v1 的 `BINS = [(1,2),(3,4),(5,7),(8,14),(15,∞)]`，另单列 `reads=0`（未匹配/弱检出层）。
读段数口径：按母集构建脚本重算合并位点（TOL=250、reads 取 max、母集 NMS D），
以 header 精确坐标匹配测试正样本；匹配不上的条数会显式报告。

用法：
  python3 13_复核_读段分层_v2.py --species Gh At Rice
  python3 13_复核_读段分层_v2.py --species Gh --res-root $ECCDNA_ROOT/05_results/fig4_rcbin_mother
输出：TSV 到 --out（默认 $ECCDNA_ROOT/05_results/fig4_rcbin/_read_strata/read_strata_<物种>.tsv）
"""
import argparse
import glob
import os
import re
import sys

import numpy as np

_WORK = os.path.join(os.environ.get("ECCDNA_ROOT", "."))
DS = os.path.join(_WORK, "04_datasets")
BUILD = os.path.join(DS, "_union_build")
RES = os.path.join(_WORK, "05_results")
TOL = 250
BINS = [(1, 2), (3, 4), (5, 7), (8, 14), (15, 10 ** 9)]
BIG3 = ("Caduceus-Ph", "NT-v2", "DNABERT-2")     # 达标判定锚点用的三个 DNA 大模型

# 模型 -> 概率文件（相对 <res>/<ds>/<子目录>/）；y 取自任一嵌入模型目录
MODELS = [
    ("CNN", "cnn", "test_cnn_probs.npy"),
    ("Caduceus-Ph", "caduceus", "test_probs_rf.npy"),
    ("NT-v2", "ntv2", "test_probs_rf.npy"),
    ("DNABERT-2", "dnabert2", "test_probs_rf.npy"),
    ("PlantCaduceus-l32", "plantcad", "test_probs_rf.npy"),
    ("DeepBind", "deepbind", "test_deepbind_probs.npy"),
    ("4merLR", "4merlr", "test_4merlr_probs.npy"),
]
Y_CAND = [("caduceus", "test_y.npy"), ("dnabert2", "test_y.npy"),
          ("ntv2", "test_y.npy"), ("plantcad", "test_y.npy")]

# 与 14_组装_长度梯度_v2.py / 16_组装_读段分箱.py 的 SPEC 同源
SPEC = {
    "At": dict(mother="At_union_512_N_S_D250",
               sources=[BUILD + "/arab/*.union.all_loci.tsv"],
               min_cols=4, main_re=re.compile(r"^[1-5]$"), nms_D=250),
    "Gh": dict(mother="Gh_union_512_N_S",
               sources=[BUILD + "/Gh-1/combined_asym.all_loci.tsv",
                        BUILD + "/Gh-2/combined_asym.all_loci.tsv"],
               min_cols=5, main_re=re.compile(r"^([AD]\d+)$"), nms_D=0),
    "Ga": dict(mother="Ga_union_512_N_S",
               sources=[BUILD + "/cotton/Ga-1.union.all_loci.tsv",
                        BUILD + "/cotton/Ga-2.union.all_loci.tsv"],
               min_cols=5, main_re=re.compile(r"^Chr\d+$"), nms_D=0),
    "Gr": dict(mother="Gr_union_512_N_S",
               sources=[BUILD + "/cotton/Gr-1.union.all_loci.tsv",
                        BUILD + "/cotton/Gr-2.union.all_loci.tsv"],
               min_cols=5, main_re=re.compile(r"^Chr\d+$"), nms_D=0),
    "F1": dict(mother="F1_union_512_N_S",
               sources=[BUILD + "/cotton/F1-1.union.all_loci.tsv",
                        BUILD + "/cotton/F1-2.union.all_loci.tsv"],
               min_cols=5, main_re=re.compile(r"^A2_Chr\d+$|^D5_Chr\d+$"), nms_D=0),
    "Rice": dict(mother="Rice_union_512_N_S_D2000",
                 sources=[BUILD + "/rice27/*.union.all_loci.tsv"],
                 min_cols=4, main_re=re.compile(r"^([1-9]|1[0-2])$"), nms_D=2000),
}
HDR_RE = re.compile(r"^>cotton:([^:]+):(\d+)-(\d+)$")


# ── 位点重算（口径与 14_组装_长度梯度_v2.py / 16_组装_读段分箱.py **同源**；
#    三处实现语义逐行等价（仅语句折行与 docstring 不同），改动须三处同步）──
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
    rows.sort(key=lambda r: (r[0], r[1]))
    merged = []
    for c, s, e, rd in rows:
        if merged:
            last = merged[-1]
            if last[0] == c and abs(s - last[1]) <= TOL and abs(e - last[2]) <= TOL:
                last[1] = min(last[1], s); last[2] = max(last[2], e)
                last[3] = max(last[3], rd); continue
        merged.append([c, s, e, rd])
    return merged


def nms_peel(loci, D):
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
                    ok = False; break
            if not ok:
                break
        if ok:
            for b in range(b0, b1 + 1):
                buckets.setdefault((c, b), []).append((s, e))
            picked.append(i)
    return picked


def auc(y, p):
    y = np.asarray(y); p = np.asarray(p)
    n_pos = int((y == 1).sum()); n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), dtype=float)
    ranks[order] = np.arange(1, len(p) + 1)
    ps = p[order]; j = 0
    while j < len(ps):
        k = j
        while k < len(ps) and ps[k] == ps[j]:
            k += 1
        if k - j > 1:
            ranks[order[j:k]] = (j + k + 1) / 2.0
        j = k
    return (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def read_reads(sp, build_root=None):
    spc = SPEC[sp]
    files = []
    for pat in spc["sources"]:
        if build_root and build_root != BUILD:      # --build-root 覆盖：整体替换默认前缀（同 16 号做法）
            pat = pat.replace(BUILD, build_root)
        files += sorted(glob.glob(pat))
    if not files:
        sys.exit("!! 找不到 all_loci 源：%s" % spc["sources"])
    loci = merge_all(read_all_loci(files, spc["min_cols"], spc["main_re"]))
    if spc["nms_D"] > 0:
        loci = [loci[i] for i in nms_peel(loci, spc["nms_D"])]
    exact = {(l[0], l[1], l[2]): l[3] for l in loci}
    print("[%s] 源 %d → 合并+NMS(D=%d) 位点 %d" % (sp, len(files), spc["nms_D"], len(loci)))
    return exact


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", nargs="+", choices=sorted(SPEC), required=True)
    ap.add_argument("--ds-root", default=DS)
    ap.add_argument("--build-root", default=BUILD,
                    help="每样本 all_loci 所在根（_union_build；默认取环境变量 ECCDNA_ROOT）")
    ap.add_argument("--res-root", default=RES + "/neg2_eval_v2",
                    help="母集评测结果根，**可逗号分隔多个**、按序优先命中"
                         "（建议 '…/v2_rerun,…/cotton_union_strict,…/arab_variety,…/plantcad_l32,…/4merlr_eval'："
                         "cnn/deepbind 取 v2_rerun 的 v2 口径，嵌入类取各物种根）")
    ap.add_argument("--out-dir", default=RES + "/fig4_rcbin/_read_strata")
    args = ap.parse_args()

    roots = [r for r in args.res_root.split(",") if r.strip()]
    for r in roots:
        if not os.path.isdir(r):
            sys.exit("!! 结果根不存在：%s" % r)
    os.makedirs(args.out_dir, exist_ok=True)
    print("结果根（按序优先命中）：%s" % " → ".join(roots))
    for sp in args.species:
        mother = SPEC[sp]["mother"]
        pos_fa = os.path.join(args.ds_root, mother, "test", "positive.fa")
        if not os.path.isfile(pos_fa):
            print("!! 跳过 %s：母集 test 正样本不存在 %s" % (sp, pos_fa)); continue
        exact = read_reads(sp, args.build_root)

        # 测试正样本坐标 + 读段数
        coords, n_miss = [], 0
        with open(pos_fa) as f:
            for line in f:
                if not line.startswith(">"):
                    continue
                m = HDR_RE.match(line.rstrip())
                if not m:
                    sys.exit("!! header 解析失败：%r" % line[:70])
                c, s, e = m.group(1), int(m.group(2)), int(m.group(3))
                r = exact.get((c, s, e))
                if r is None:
                    n_miss += 1; r = 0
                coords.append(r)
        r_arr = np.array(coords); n_pos = len(r_arr)
        print("[%s] 测试正样本 %d；读段 min=%d max=%d；未精确匹配 %d（其读段按 0 计）"
              % (sp, n_pos, r_arr.min(), r_arr.max(), n_miss))

        # 标签：任一嵌入模型的 test_y.npy（各模型共享同一测试集）
        def first_hit(sub, fn):
            """两种目录布局都要吃：<root>/<母集>/<模型>/<文件>  与  <root>/<母集>/<文件>（平目录，
            plantcad_l32/ 与 4merlr_eval/ 就是这种）。"""
            for rt in roots:
                for cand in (os.path.join(rt, mother, sub, fn), os.path.join(rt, mother, fn)):
                    if os.path.isfile(cand):
                        return cand, rt
            return None, None

        y = None
        y_root = None
        for sub, fn in Y_CAND:
            p, rt = first_hit(sub, fn)
            if p:
                y = np.load(p); y_root = rt; break
        if y is None:
            print("!! 跳过 %s：在任何结果根里都找不到 test_y.npy（%s）" % (sp, roots)); continue
        y = np.asarray(y)
        assert int((y == 1).sum()) == n_pos, \
            "标签与正样本数不符：y 正 %d / 正样本 %d" % (int((y == 1).sum()), n_pos)
        pos_idx = np.where(y == 1)[0]; neg_mask = (y == 0)

        rows = []
        for model, sub, fn in MODELS:
            pfile, used_root = first_hit(sub, fn)
            if pfile is None:
                print("  [%s] %s 无概率文件（%s），跳过" % (sp, model, fn)); continue
            print("      [%s] %s ← %s" % (sp, model, used_root))
            p = np.load(pfile)
            if len(p) != len(y):
                print("  [%s] %s 概率长度 %d != 标签 %d，跳过" % (sp, model, len(p), len(y))); continue
            def sub_auc(sel):
                yy = np.concatenate([np.ones(int(sel.sum())), np.zeros(int(neg_mask.sum()))])
                pp = np.concatenate([p[pos_idx[sel]], p[neg_mask]])
                return auc(yy, pp)
            rows.append(dict(species=sp, mother=mother, model=model, layer="全部", root=used_root,
                             n=int(n_pos), auc=sub_auc(np.ones(n_pos, dtype=bool))))
            rows.append(dict(species=sp, mother=mother, model=model, layer="reads=0", root=used_root,
                             n=int((r_arr == 0).sum()), auc=sub_auc(r_arr == 0)))
            for lo, hi in BINS:
                sel = (r_arr >= lo) & (r_arr <= hi)
                if sel.sum() == 0:
                    continue
                lbl = "%d+" % lo if hi >= 10 ** 8 else "%d-%d" % (lo, hi)
                rows.append(dict(species=sp, mother=mother, model=model, layer=lbl, root=used_root,
                                 n=int(sel.sum()), auc=sub_auc(sel)))
            rows.append(dict(species=sp, mother=mother, model=model, layer="剔 reads=0", root=used_root,
                             n=int((r_arr > 0).sum()), auc=sub_auc(r_arr > 0)))

        out = os.path.join(args.out_dir, "read_strata_%s.tsv" % sp)
        cols = ["species", "mother", "model", "layer", "n", "auc", "root"]
        with open(out, "w") as f:
            f.write("\t".join(cols) + "\n")
            for r in rows:
                f.write("\t".join(str(r[c]) for c in cols) + "\n")
        # 达标锚点（照 v1：剔 reads=0 后三 DNA 大模型 AUC 全 >0.70 且全 > CNN）
        def get(model, layer):
            for r in rows:
                if r["model"] == model and r["layer"] == layer:
                    return r["auc"]
            return float("nan")
        anchor = {m: get(m, "剔 reads=0") for m in BIG3 + ("CNN",)}
        ok = all(anchor[m] > 0.70 and anchor[m] > anchor["CNN"] for m in BIG3)
        print("  [%s] 达标锚点（剔 reads=0）：CNN=%.4f %s → %s"
              % (sp, anchor["CNN"],
                 " ".join("%s=%.4f" % (m, anchor[m]) for m in BIG3),
                 "✅达标" if ok else "❌未达标"))
        print("  → %s" % out)

    print("=== READ_STRATA_DONE ===")


if __name__ == "__main__":
    main()
