#!/usr/bin/env python3
"""图5 跨物种迁移 · 阶段3 迁移差距统计（Δ + DeLong + 组合测试）

读入：
  · 迁移结果根 $ECCDNA_ROOT/05_results/fig5_xfer/{Pair}/{model}/ 的逐样本概率与 AUC；
  · 单物种（图3）对照概率（来源根锁定于 _manifest/xfer_emb_manifest.tsv 的 inspecies_prob 行）；
  · 测试标签 test_y.npy（各大模型嵌入根同源、与全部基线同序：正在前、负在后）。
  · 4mer-LR 收敛修正：物种内概率优先读 05_results/4merlr_eval_tolfix/<数据集>/，
    迁移概率优先读 05_results/4merlr_tolfix/fig5_xfer/<方向>/4merlr/；没有重跑结果时退回原目录。

产出（$ECCDNA_ROOT/05_results/fig5_xfer/_analysis/）：
  xfer_summary.tsv        32 对 × 7 模型 AUC/Acc/CM/prob_std/塌缩标注
  xfer_delta_delong.tsv   每对每模型：Δ = AUC(迁移) − AUC(单物种) + 同测试集配对 DeLong p
  xfer_model_delong.tsv   每对：PlantCaduceus vs Caduceus-Ph（迁移场景下植物预训练优势检验）
  xfer_combined.tsv       组合测试行（Gh-2-{Ga,Gr,F1} 合并；各 train→棉属合并）

口径红线：
  · 塌缩/退化格（prob_std < 1e-5）标注「训练失败」，其 AUC 不得引用；
  · 近常数盲区：过判据但 AUC 贴 0.5（|AUC−0.5|<0.01）者加警示标注；
  · 单物种对照侧若本身塌缩（如 Ga 的 DeepBind），Δ 与 DeLong 标注「对照塌缩，不可引用」。

用法（全部格满后；数据根由环境变量 ECCDNA_ROOT 指定）：
  <cnn-env-python> 26_分析_迁移差距_20261020.py
"""
import argparse
import importlib.util
import os
import sys

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score


def _load_delong():
    """加载 DeLong 模块：同目录（文件名以「评测_DeLong检验.py」结尾，带数字前缀不能直接 import），
    回退 delong.py。"""
    here = os.path.dirname(os.path.abspath(__file__))
    for fn in sorted(os.listdir(here)):
        if fn.endswith("评测_DeLong检验.py"):
            spec = importlib.util.spec_from_file_location("gs_delong", os.path.join(here, fn))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    import delong  # 服务器布局回退
    return delong


delong = _load_delong()

RES = os.path.join(os.environ.get("ECCDNA_ROOT", "."), "05_results")   # 数据根（含 05_results/）；由环境变量 ECCDNA_ROOT 指定
XFER = os.path.join(RES, "fig5_xfer")
SPECIES = ["Ga", "Gr", "F1", "Gh", "At", "Rice"]
DATASET = {
    "Ga": "Ga_union_512_N_S", "Gr": "Gr_union_512_N_S", "F1": "F1_union_512_N_S",
    "Gh": "Gh_union_512_N_S", "At": "At_union_512_N_S_D250",
    "Rice": "Rice_union_512_N_S_D2000",
}
KIND_DIR = {  # 各物种 test_y.npy 与 test_probs_rf.npy 的宿主目录（caduceus 根即够）
    "Ga": RES + "/cotton_union_strict/Ga_union_512_N_S/caduceus",
    "Gr": RES + "/cotton_union_strict/Gr_union_512_N_S/caduceus",
    "F1": RES + "/cotton_union_strict/F1_union_512_N_S/caduceus",
    "Gh": RES + "/lengrad/Gh_union_512_N_S/caduceus",
    "At": RES + "/arab_variety/At_union_512_N_S_D250/caduceus",
    "Rice": RES + "/rice_variety/Rice_union_512_N_S_D2000/caduceus",
}
POOL_Y = {  # 池级测试的 test_y（成员 test 拼接；F5-E08 起，F5-E09 扩两池）
    "Cotton4": XFER + "/_combo_emb/CottonPool_test/caduceus/test_y.npy",
    "GaGrPool": XFER + "/_combo_emb/GaGrPool_test/caduceus/test_y.npy",
    "GaGrF1Pool": XFER + "/_combo_emb/GaGrF1Pool_test/caduceus/test_y.npy",
}
FASTA_ORDER_MODELS = ("cnn", "deepbind", "4merlr")  # 概率行序＝数据集 fasta 行序（全部正样本在前）的模型；池级测试时行序与 POOL_Y 不同 ⇒ 必须改用 fasta 行序标签


def pool_labels_fasta_order(y_pool):
    """池级测试、fasta 行序概率所用的标签：[1]*n_pos + [0]*n_neg（n_pos＝池内正样本总数）。"""
    y_pool = np.asarray(y_pool)
    n_pos = int((y_pool == 1).sum())
    return np.concatenate([np.ones(n_pos, dtype=y_pool.dtype),
                            np.zeros(len(y_pool) - n_pos, dtype=y_pool.dtype)])


def fourmer_eval_probs(ds):
    """4mer-LR 物种内概率：重跑目录 4merlr_eval_tolfix/<数据集>/ 有该文件就用它，否则用原 4merlr_eval/<数据集>/。"""
    new = "%s/4merlr_eval_tolfix/%s/test_4merlr_probs.npy" % (RES, ds)
    return new if os.path.exists(new) else "%s/4merlr_eval/%s/test_4merlr_probs.npy" % (RES, ds)


INSP_PROB = {  # 单物种（图3）逐样本概率
    "cnn": lambda sp: RES + "/v2_rerun/%s/cnn/test_cnn_probs.npy" % DATASET[sp],
    "deepbind": lambda sp: RES + "/v2_rerun/%s/deepbind/test_deepbind_probs.npy" % DATASET[sp],
    "4merlr": lambda sp: fourmer_eval_probs(DATASET[sp]),
    "caduceus": lambda sp: KIND_DIR[sp] + "/test_probs_rf.npy",
    "dnabert2": lambda sp: KIND_DIR[sp].replace("/caduceus", "/dnabert2") + "/test_probs_rf.npy",
    "ntv2": lambda sp: KIND_DIR[sp].replace("/caduceus", "/ntv2") + "/test_probs_rf.npy",
    "plantcaduceus": lambda sp: (RES + "/lengrad_plantcad/Gh_union_512_N_S/test_probs_rf.npy"
                                 if sp == "Gh" else
                                 RES + "/plantcad_l32/%s/test_probs_rf.npy" % DATASET[sp]),
}
XFER_PROB = {  # 迁移侧概率文件名
    "cnn": "test_cnn_probs.npy", "deepbind": "test_deepbind_probs.npy",
    "4merlr": "test_4merlr_probs.npy",
    "caduceus": "test_probs_rf.npy", "dnabert2": "test_probs_rf.npy",
    "ntv2": "test_probs_rf.npy", "plantcaduceus": "test_probs_rf.npy",
}
MODELS = ["cnn", "deepbind", "4merlr", "caduceus", "dnabert2", "ntv2", "plantcaduceus"]
COLLAPSE_STD = 1e-5


def pairs():
    tsv = os.path.join(XFER, "_manifest", "xfer_pairs.tsv")
    out = []
    for i, line in enumerate(open(tsv, encoding="utf-8")):
        if i == 0 or line.startswith("_selfcheck"):
            continue
        f = line.rstrip("\n").split("\t")
        out.append((f[0], f[1], f[4]))  # pair, train_side, test_species
    return out


def flags(p, y):
    """塌缩/近常数标注。"""
    std = float(np.std(p))
    if std < COLLAPSE_STD:
        return std, "训练失败(prob_std<1e-5)"
    try:
        auc = roc_auc_score(y, p)
    except ValueError:
        return std, "无法计算AUC"
    if abs(auc - 0.5) < 0.01:
        return std, "警示:过判据但AUC贴0.5"
    return std, ""


def load_transfer(pair, model):
    p = os.path.join(XFER, pair, model, XFER_PROB[model])
    if model == "4merlr":  # 迁移侧 4mer-LR 重跑结果在 4merlr_tolfix/fig5_xfer/<方向>/4merlr/
        new = os.path.join(RES, "4merlr_tolfix", "fig5_xfer", pair, model, XFER_PROB[model])
        if os.path.exists(new):
            p = new
    return np.load(p) if os.path.exists(p) else None


def main(out_dir=None):
    if out_dir is None:
        out_dir = os.path.join(XFER, "_analysis")
    os.makedirs(out_dir, exist_ok=True)
    f_sum = open(os.path.join(out_dir, "xfer_summary.tsv"), "w", encoding="utf-8", newline="\n")
    f_dl = open(os.path.join(out_dir, "xfer_delta_delong.tsv"), "w", encoding="utf-8", newline="\n")
    f_md = open(os.path.join(out_dir, "xfer_model_delong.tsv"), "w", encoding="utf-8", newline="\n")
    f_cb = open(os.path.join(out_dir, "xfer_combined.tsv"), "w", encoding="utf-8", newline="\n")
    f_sum.write("pair\ttrain\ttest\tmodel\tauc\tacc\tcm\tprob_std\tflag\n")
    f_dl.write("pair\ttest\tmodel\tauc_transfer\tauc_inspecies\tdelta\tdelong_p\tnote\n")
    f_md.write("pair\ttest\tauc_plantcad\tauc_caduceus\tdelta\tdelong_p\n")

    insp_cache = {}
    for pair, tr, te in pairs():
        y = np.load(POOL_Y[te] if te in POOL_Y else KIND_DIR[te] + "/test_y.npy")
        per_model = {}
        for m in MODELS:
            p = load_transfer(pair, m)
            if p is None:
                f_sum.write("%s\t%s\t%s\t%s\tMISSING\t\t\t\t\n" % (pair, tr, te, m))
                continue
            ym = pool_labels_fasta_order(y) if (te in POOL_Y and m in FASTA_ORDER_MODELS) else y  # 池级测试：cnn/deepbind/4merlr 的概率按池 fasta 行序输出 → 用 fasta 行序标签
            std, flag = flags(p, ym)
            auc = roc_auc_score(ym, p)
            acc = accuracy_score(ym, (p > 0.5).astype(int))
            cm = confusion_matrix(ym, (p > 0.5).astype(int)).tolist()
            f_sum.write("%s\t%s\t%s\t%s\t%.4f\t%.4f\t%s\t%.3e\t%s\n"
                        % (pair, tr, te, m, auc, acc, cm, std, flag))
            per_model[m] = (p, auc, flag)
        for m in MODELS:  # Δ + DeLong（迁移 vs 单物种，同一 test 集）
            if m not in per_model:
                continue
            if te in POOL_Y:  # 池级测试：无单物种对照，只报迁移 AUC，不算 Δ/DeLong
                f_dl.write("%s\t%s\t%s\t%.4f\t\t\t\t池级测试无单物种对照\n" % (pair, te, m, per_model[m][1]))
                continue
            key = (te, m)
            if key not in insp_cache:
                q = INSP_PROB[m](te)
                insp_cache[key] = (np.load(q), flags(np.load(q), y)[1]) if os.path.exists(q) else (None, "对照缺失")
            q, qflag = insp_cache[key]
            if q is None:
                f_dl.write("%s\t%s\t%s\t%.4f\t\t\t\t对照缺失\n" % (pair, te, m, per_model[m][1]))
                continue
            auc_i = roc_auc_score(y, q)
            tflag = per_model[m][2]
            note = ";".join(x for x in (tflag, "对照塌缩，Δ/DeLong不可引用" if "失败" in qflag else "") if x)
            _, _, pval = delong.delong_test(y, per_model[m][0], q)
            f_dl.write("%s\t%s\t%s\t%.4f\t%.4f\t%+.4f\t%.6g\t%s\n"
                       % (pair, te, m, per_model[m][1], auc_i, per_model[m][1] - auc_i, pval, note))
        if "plantcaduceus" in per_model and "caduceus" in per_model:  # PlantCaduceus vs Caduceus（迁移场景）
            _, _, pval = delong.delong_test(y, per_model["plantcaduceus"][0], per_model["caduceus"][0])
            f_md.write("%s\t%s\t%.4f\t%.4f\t%+.4f\t%.6g\n"
                       % (pair, te, per_model["plantcaduceus"][1], per_model["caduceus"][1],
                          per_model["plantcaduceus"][1] - per_model["caduceus"][1], pval))

    f_cb.write("combined\ttrain\tmembers_test\tmodel\tauc\tn_pos\tn_neg\tnote\n")  # 组合测试：Gh-2-{Ga,Gr,F1} 合并
    for m in MODELS:
        ps, ys = [], []
        for te in ("Ga", "Gr", "F1"):
            p = load_transfer("Gh-2-%s" % te, m)
            if p is None:
                ps = None
                break
            ps.append(p)
            ys.append(np.load(KIND_DIR[te] + "/test_y.npy"))
        if ps is None:
            f_cb.write("Gh-2-{Ga,Gr,F1}\tGh\tGa+Gr+F1\t%s\tMISSING\t\t\t\n" % m)
            continue
        p = np.concatenate(ps)
        yv = np.concatenate(ys)
        f_cb.write("Gh-2-{Ga,Gr,F1}\tGh\tGa+Gr+F1\t%s\t%.4f\t%d\t%d\tRice不在内；Gr样本小CI宽\n"
                   % (m, roc_auc_score(yv, p), int(yv.sum()), int(len(yv) - yv.sum())))

    for f in (f_sum, f_dl, f_md, f_cb):
        f.close()
    print("分析完成 -> %s" % out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", default=RES, help="Within-dataset result root")
    parser.add_argument("--input-dir", help="Transfer result directory")
    parser.add_argument("--out-dir", help="Directory for summary tables")
    args = parser.parse_args()
    previous_res, previous_xfer = RES, XFER
    RES = os.path.abspath(args.results_root)
    XFER = os.path.abspath(args.input_dir or os.path.join(RES, "fig5_xfer"))
    KIND_DIR = {key: os.path.join(RES, os.path.relpath(path, previous_res)) for key, path in KIND_DIR.items()}
    POOL_Y = {key: os.path.join(XFER, os.path.relpath(path, previous_xfer)) for key, path in POOL_Y.items()}
    main(args.out_dir)
