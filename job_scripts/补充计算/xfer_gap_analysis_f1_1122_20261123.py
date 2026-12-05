#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""xfer_gap_analysis_f1_1122_20261123.py —— F1_1122 迁移对 · 迁移差距统计（2026-11-23）

口径来源：金标准 26_分析_迁移差距_20261020.py（服务器现行副本 /data3/zyd/scripts/26_分析_迁移差距_20261020.py，
  md5 d79620d9…，与本地 脚本/服务器/金标准/ 同名件逐字节一致）。
本脚本**不改金标准**：以 importlib 载入它，复用其常量（DATASET / KIND_DIR / INSP_PROB / XFER_PROB / MODELS / POOL_Y）
与函数（flags / load_transfer）；迁移差距主循环逐行照搬其 main()（for pair, tr, te in pairs() 起，至模型间对比止）。
只换三处：
  ① 迁移对登记表：_manifest/xfer_pairs.tsv → _manifest/xfer_pairs_1122.tsv（Gh/Ga/Gr/At/Rice ↔ F1_1122 共 10 对）
  ② 物种表加一项 F1_1122 → F1_union_512_N_S_1122：其单物种对照概率与标签即 F1_1122 自己的图3 口径单物种结果
     （v2_rerun / 4merlr_eval / cotton_union_strict / plantcad_l32 下的 F1_union_512_N_S_1122 目录，由
     run_f1_1122_eval_20261122.sh 产出）；其余测试物种沿用现有图3 单物种概率，与官方分析相同
  ③ 输出目录：fig5_xfer/_analysis/ → fig5_xfer/_analysis_1122/（不覆盖官方 _analysis/）
不做组合测试（Gh-2-{Ga,Gr,F1} 与 F1_1122 无关）。模型 7 个，不含 AgroNT。

产出（/data3/zyd/05_results/fig5_xfer/_analysis_1122/）：
  xfer_summary.tsv        10 对 × 7 模型 AUC/Acc/CM/prob_std/塌缩标注（列同官方）
  xfer_delta_delong.tsv   每对每模型：Δ = AUC(迁移) − AUC(单物种) + 同测试集配对 DeLong p（列同官方）
  xfer_model_delong.tsv   每对：PlantCaduceus vs Caduceus-Ph（列同官方）
  single_summary.tsv      单物种 F1_union_512_N_S（旧）与 F1_union_512_N_S_1122（新）× 7 模型：
                          图3 口径五指标 AUC/Acc/Precision/Recall/F1（阈值 0.5，正类）+ CM + prob_std + flag；
                          旧行带 selfcheck 列＝与 主图/3-单物种/表/表_图3_一轮全指标.csv 的 F1 行逐值核对

用法（服务器 cnn env）：
  ~/miniconda3/envs/cnn/bin/python /data3/zyd/scripts/待定/xfer_gap_analysis_f1_1122_20261123.py selfcheck
      用同一套代码重算两个既有正式对（Gr-2-Ga、Gr-2-F1），与官方 _analysis/*.tsv 对应行逐字节比对；
      并用旧 F1 的单物种概率复算五指标，与图3 表值核对。产物落 _analysis_1122/_selfcheck/。
  ~/miniconda3/envs/cnn/bin/python /data3/zyd/scripts/待定/xfer_gap_analysis_f1_1122_20261123.py run
      10 对全量（77 格满后跑）；缺任一概率/标签文件即退出，不写半成品。
"""
import importlib.util
import os
import sys

import numpy as np
from fastdelong import delong_test_with_variance_floor
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)

GS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "26_分析_迁移差距_20261020.py")
TAG = "F1_1122"
OLD = "F1"
DS = "F1_union_512_N_S_1122"
FIG3_F1 = {  # 主图/3-单物种/表/表_图3_一轮全指标.csv 第 14 行（F1_union_512_N_S）：(AUC, Acc, P, R, F1)，仅作新旧对照与算法自检
    "cnn": (0.6563, 0.6097, 0.6153, 0.5856, 0.6001),
    "deepbind": (0.6906, 0.6315, 0.6112, 0.7227, 0.6623),
    "4merlr": (0.6709, 0.6152, 0.6173, 0.6066, 0.6119),
    "caduceus": (0.7171, 0.6541, 0.6499, 0.6679, 0.6588),
    "ntv2": (0.6950, 0.6419, 0.6245, 0.7114, 0.6652),
    "dnabert2": (0.6945, 0.6398, 0.6276, 0.6879, 0.6564),
    "plantcaduceus": (0.8094, 0.7242, 0.7300, 0.7116, 0.7207),
}


def load_gs():
    spec = importlib.util.spec_from_file_location("xfer_gap_gs", GS)
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    g.DATASET[TAG] = DS                                                       # 供 INSP_PROB 各 lambda 取路径
    g.KIND_DIR[TAG] = "%s/cotton_union_strict/%s/caduceus" % (g.RES, DS)      # test_y.npy / caduceus 概率宿主目录
    return g


def read_pairs(tsv):
    """同金标准 pairs()：pair, train_side, test_species。"""
    out = []
    for i, line in enumerate(open(tsv, encoding="utf-8")):
        if i == 0 or line.startswith("_selfcheck"):
            continue
        f = line.rstrip("\n").split("\t")
        out.append((f[0], f[1], f[4]))
    return out


def analyse(g, pair_list, out_dir):
    """迁移差距主循环——逐行照搬金标准 main()（省略与其无关的组合测试段）。"""
    os.makedirs(out_dir, exist_ok=True)
    f_sum = open(os.path.join(out_dir, "xfer_summary.tsv"), "w", encoding="utf-8", newline="\n")
    f_dl = open(os.path.join(out_dir, "xfer_delta_delong.tsv"), "w", encoding="utf-8", newline="\n")
    f_md = open(os.path.join(out_dir, "xfer_model_delong.tsv"), "w", encoding="utf-8", newline="\n")
    f_sum.write("pair\ttrain\ttest\tmodel\tauc\tacc\tcm\tprob_std\tflag\n")
    f_dl.write("pair\ttest\tmodel\tauc_transfer\tauc_inspecies\tdelta\tdelong_p\tnote\n")
    f_md.write("pair\ttest\tauc_plantcad\tauc_caduceus\tdelta\tdelong_p\n")

    insp_cache = {}
    for pair, tr, te in pair_list:
        y = np.load(g.POOL_Y[te] if te in g.POOL_Y else g.KIND_DIR[te] + "/test_y.npy")
        per_model = {}
        for m in g.MODELS:
            p = g.load_transfer(pair, m)
            if p is None:
                f_sum.write("%s\t%s\t%s\t%s\tMISSING\t\t\t\t\n" % (pair, tr, te, m))
                continue
            std, flag = g.flags(p, y)
            auc = roc_auc_score(y, p)
            acc = accuracy_score(y, (p > 0.5).astype(int))
            cm = confusion_matrix(y, (p > 0.5).astype(int)).tolist()
            f_sum.write("%s\t%s\t%s\t%s\t%.4f\t%.4f\t%s\t%.3e\t%s\n"
                        % (pair, tr, te, m, auc, acc, cm, std, flag))
            per_model[m] = (p, auc, flag)
        # Δ + DeLong（迁移 vs 单物种，同一 test 集）
        for m in g.MODELS:
            if m not in per_model:
                continue
            if te in g.POOL_Y:  # 池级测试：无单物种对照，只报迁移 AUC，不算 Δ/DeLong
                f_dl.write("%s\t%s\t%s\t%.4f\t\t\t\t池级测试无单物种对照\n" % (pair, te, m, per_model[m][1]))
                continue
            key = (te, m)
            if key not in insp_cache:
                q = g.INSP_PROB[m](te)
                insp_cache[key] = (np.load(q), g.flags(np.load(q), y)[1]) if os.path.exists(q) else (None, "对照缺失")
            q, qflag = insp_cache[key]
            if q is None:
                f_dl.write("%s\t%s\t%s\t%.4f\t\t\t\t对照缺失\n" % (pair, te, m, per_model[m][1]))
                continue
            auc_i = roc_auc_score(y, q)
            tflag = per_model[m][2]
            note = ";".join(x for x in (tflag, "对照塌缩，Δ/DeLong不可引用" if "失败" in qflag else "") if x)
            _, _, pval = delong_test_with_variance_floor(y, per_model[m][0], q)
            f_dl.write("%s\t%s\t%s\t%.4f\t%.4f\t%+.4f\t%.6g\t%s\n"
                       % (pair, te, m, per_model[m][1], auc_i, per_model[m][1] - auc_i, pval, note))
        # PlantCaduceus vs Caduceus（迁移场景）
        if "plantcaduceus" in per_model and "caduceus" in per_model:
            _, _, pval = delong_test_with_variance_floor(y, per_model["plantcaduceus"][0], per_model["caduceus"][0])
            f_md.write("%s\t%s\t%.4f\t%.4f\t%+.4f\t%.6g\n"
                       % (pair, te, per_model["plantcaduceus"][1], per_model["caduceus"][1],
                          per_model["plantcaduceus"][1] - per_model["caduceus"][1], pval))
    for f in (f_sum, f_dl, f_md):
        f.close()


def single_species(g, out_path):
    """单物种五指标（图3 口径：阈值 0.5、正类 P/R/F1）。旧 F1 行与图3 表值逐值核对。"""
    rows = []
    for sp in (OLD, TAG):
        y = np.load(g.KIND_DIR[sp] + "/test_y.npy")
        for m in g.MODELS:
            q = g.INSP_PROB[m](sp)
            if not os.path.exists(q):
                rows.append([sp, g.DATASET[sp], m, "MISSING", "", "", "", "", "", "", "对照缺失", ""])
                continue
            p = np.load(q)
            std, flag = g.flags(p, y)
            pred = (p > 0.5).astype(int)
            auc, acc = roc_auc_score(y, p), accuracy_score(y, pred)
            prec, rec, f1 = precision_score(y, pred), recall_score(y, pred), f1_score(y, pred)
            chk = ""
            if sp == OLD:
                chk = ("与图3表值一致" if all(abs(a - b) < 5e-5 for a, b in
                                              zip((auc, acc, prec, rec, f1), FIG3_F1[m])) else "≠图3表值")
            rows.append([sp, g.DATASET[sp], m, "%.4f" % auc, "%.4f" % acc, "%.4f" % prec, "%.4f" % rec,
                         "%.4f" % f1, str(confusion_matrix(y, pred).tolist()), "%.3e" % std, flag, chk])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("species\tdataset\tmodel\tauc\tacc\tprecision\trecall\tf1\tcm\tprob_std\tflag\tselfcheck\n")
        for r in rows:
            f.write("\t".join(r) + "\n")
    return rows


def cmd_selfcheck(g):
    out = g.XFER + "/_analysis_1122/_selfcheck"
    official = g.XFER + "/_analysis"
    ok_all = True
    for pair in ("Gr-2-Ga", "Gr-2-F1"):
        pl = [x for x in read_pairs(g.XFER + "/_manifest/xfer_pairs.tsv") if x[0] == pair]
        analyse(g, pl, out)
        for n in ("xfer_summary.tsv", "xfer_delta_delong.tsv", "xfer_model_delong.tsv"):
            mine = open(os.path.join(out, n), encoding="utf-8").read().splitlines()[1:]
            ref = [ln for ln in open(os.path.join(official, n), encoding="utf-8").read().splitlines()
                   if ln.startswith(pair + "\t")]
            same = (mine == ref)
            ok_all = ok_all and same
            print("[%s] %s %s：%d 行%s" % ("PASS" if same else "FAIL", pair, n, len(mine),
                                          "与官方 _analysis 逐字节一致" if same else "与官方不一致"))
            if not same:
                for a, b in zip(mine, ref):
                    if a != b:
                        print("    本脚本：%s\n    官方  ：%s" % (a, b))
    chk_ok = True
    for r in single_species(g, os.path.join(out, "single_summary.tsv")):
        if r[0] == OLD:
            print("  旧 F1 %-14s AUC=%s Acc=%s P=%s R=%s F1=%s  %s" % (r[2], r[3], r[4], r[5], r[6], r[7], r[11]))
            chk_ok = chk_ok and r[11] == "与图3表值一致"
    print("单物种五指标复算 vs 图3 表值：%s" % ("7/7 一致" if chk_ok else "存在不一致"))
    print("SELF_CHECK %s" % ("PASS" if (ok_all and chk_ok) else "FAIL"))
    return 0 if (ok_all and chk_ok) else 4


def cmd_run(g):
    pl = read_pairs(g.XFER + "/_manifest/xfer_pairs_1122.tsv")
    need = [(pr, m, os.path.join(g.XFER, pr, m, g.XFER_PROB[m])) for pr, _, _ in pl for m in g.MODELS]
    need += [(TAG + "-单物种", m, g.INSP_PROB[m](TAG)) for m in g.MODELS]
    need.append((TAG, "test_y", g.KIND_DIR[TAG] + "/test_y.npy"))
    miss = [x for x in need if not os.path.exists(x[2])]
    if miss:
        for x in miss:
            print("!! 缺 %s / %s：%s" % x)
        raise SystemExit("!! 共缺 %d 个文件，未写任何产物（待 77 格满后重跑）" % len(miss))
    out = g.XFER + "/_analysis_1122"
    analyse(g, pl, out)
    single_species(g, os.path.join(out, "single_summary.tsv"))
    print("分析完成 -> %s" % out)
    for ln in open(os.path.join(out, "xfer_summary.tsv"), encoding="utf-8").read().splitlines()[1:]:
        f = ln.split("\t")
        print("  %-16s %-5s %-7s %-14s %s" % (f[0], f[1], f[2], f[3], f[4]))
    return 0


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    g = load_gs()
    if mode == "selfcheck":
        return cmd_selfcheck(g)
    if mode == "run":
        return cmd_run(g)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
