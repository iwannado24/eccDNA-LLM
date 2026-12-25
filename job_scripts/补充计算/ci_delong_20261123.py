#!/usr/bin/env python3
"""ci_delong_20261123.py —— 13 个关键比较的配对 DeLong 95% CI。

对象：
  A. 物种内 6 配置：PlantCaduceus vs Caduceus-Ph（各数据集 test 集，配对）。
  B. Gh→Ga 7 配置：各模型迁移 vs Ga 物种内同模型（同 Ga test 集，配对）。
SE 按 Sun & Xu 2014 协方差公式；p 与 delong_test 输出交叉校验（应一致）。纯 CPU（cnn env）。
"""
import os

WORK = os.path.abspath(os.environ.get("ECCDNA_ROOT", "."))
import sys

import numpy as np
from scipy import stats

from fastdelong import _fast_delong

RES = os.path.join(WORK, '05_results')
XFER = os.path.join(RES, "fig5_xfer")
SPECIES_DS = {
    "At": "At_union_512_N_S_D250",
    "Gh": "Gh_union_512_N_S",
    "Ga": "Ga_union_512_N_S",
    "Gr": "Gr_union_512_N_S",
    "F1": "F1_union_512_N_S",
    "Rice": "Rice_union_512_N_S_D2000",
}
XFER_PROB = {
    "cnn": "test_cnn_probs.npy", "deepbind": "test_deepbind_probs.npy",
    "4merlr": "test_4merlr_probs.npy", "caduceus": "test_probs_rf.npy",
    "ntv2": "test_probs_rf.npy", "dnabert2": "test_probs_rf.npy",
    "plantcaduceus": "test_probs_rf.npy",
}
MODELS = ["cnn", "deepbind", "4merlr", "caduceus", "ntv2", "dnabert2", "plantcaduceus"]


def kind_root(sp, kind, ds):
    if kind in ("caduceus", "dnabert2", "ntv2"):
        if sp == "Gh":
            return "%s/lengrad/%s/%s" % (RES, ds, kind)
        if sp in ("Ga", "Gr", "F1"):
            return "%s/cotton_union_strict/%s/%s" % (RES, ds, kind)
        if sp == "At":
            return "%s/arab_variety/%s/%s" % (RES, ds, kind)
        return "%s/rice_variety/%s/%s" % (RES, ds, kind)
    if sp == "Gh":
        return "%s/lengrad_plantcad/Gh_union_512_N_S" % RES
    return "%s/plantcad_l32/%s" % (RES, ds)


def fourmer_path(ds, name):
    """4mer-LR 物种内结果文件：重跑目录 4merlr_eval_tolfix/<数据集>/ 下有该文件就用它，否则用原 4merlr_eval/<数据集>/。"""
    new = "%s/4merlr_eval_tolfix/%s/%s" % (RES, ds, name)
    return new if os.path.exists(new) else "%s/4merlr_eval/%s/%s" % (RES, ds, name)


def fourmer_xfer_dir(pair):
    """4mer-LR 迁移结果目录：重跑在 4merlr_tolfix/fig5_xfer/<方向>/4merlr/，不存在时用原 fig5_xfer/<方向>/4merlr/。"""
    new = os.path.join(RES, "4merlr_tolfix", "fig5_xfer", pair, "4merlr")
    return new if os.path.isdir(new) else os.path.join(XFER, pair, "4merlr")


def within_probs_files(sp, model):
    """物种内概率文件路径（不含加载，供 --check-only 预检）。"""
    ds = SPECIES_DS[sp]
    if model == "cnn":
        return "%s/v2_rerun/%s/cnn/test_cnn_probs.npy" % (RES, ds)
    if model == "deepbind":
        return "%s/v2_rerun/%s/deepbind/test_deepbind_probs.npy" % (RES, ds)
    if model == "4merlr":
        return fourmer_path(ds, "test_4merlr_probs.npy")
    return os.path.join(kind_root(sp, model, ds), "test_probs_rf.npy")


def within_probs(sp, model):
    """物种内 native 概率（与 18 号 stored_probs 同源：基线用数据集全名）。标签一律取 Caduceus 目录的 test_y（规范顺序）。"""
    ds = SPECIES_DS[sp]
    if model == "cnn":
        d = "%s/v2_rerun/%s/cnn" % (RES, ds)
        f = "test_cnn_probs.npy"
    elif model == "deepbind":
        d = "%s/v2_rerun/%s/deepbind" % (RES, ds)
        f = "test_deepbind_probs.npy"
    elif model == "4merlr":
        return np.load(fourmer_path(ds, "test_4merlr_probs.npy")).astype(np.float64)
    else:
        d = kind_root(sp, model, ds)
        f = "test_probs_rf.npy"
    return np.load(os.path.join(d, f)).astype(np.float64)


def canonical_y(sp):
    """数据集级规范标签（各模型在同一测试集上按同一顺序评估；18 号校验已证明行对位）。"""
    return np.load(os.path.join(kind_root(sp, "caduceus", SPECIES_DS[sp]), "test_y.npy")).astype(bool)


def xfer_probs_file(pair, model):
    d = fourmer_xfer_dir(pair) if model == "4merlr" else os.path.join(XFER, pair, model)
    return os.path.join(d, XFER_PROB[model])


def transfer_probs(pair, model):
    return np.load(xfer_probs_file(pair, model)).astype(np.float64)


def delong_ci(y, pa, pb):
    """配对 DeLong：AUC 差的 SE 与 95% CI（Sun & Xu 2014 协方差式）。
    用中秩直接计算 DeLong 协方差，避免构造正负样本成对矩阵。"""
    y = np.asarray(y, dtype=bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if min(n1, n0) < 2:
        raise ValueError("DeLong requires at least two examples in each class")
    order = np.concatenate((np.flatnonzero(y), np.flatnonzero(~y)))
    aucs, cov = _fast_delong(np.stack((pa[order], pb[order])), n1)
    auc_a, auc_b = map(float, aucs)
    var_d = float(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    se = np.sqrt(max(var_d, 0.0))
    delta = auc_a - auc_b
    z = delta / se if se > 0 else 0.0
    p_mine = 2 * stats.norm.sf(abs(z))
    p_mod = 2 * (1 - stats.norm.cdf(abs(delta) / np.sqrt(max(var_d, 1e-12))))  # Match the numerical floor and tail subtraction of the original 12 script.
    z95 = stats.norm.ppf(0.975)
    return dict(n_pos=n1, n_neg=n0, auc_a=auc_a, auc_b=auc_b, delta=delta, se=se,
                ci_lo=delta - z95 * se, ci_hi=delta + z95 * se, z=z, p_mine=p_mine,
                p_module=p_mod)


def main():
    out = os.path.join(WORK, '05_results/fig5_xfer/_ci_delong_20261123')
    if "--check-only" in sys.argv:
        miss = []
        for sp in SPECIES_DS:
            miss += [p for p in (within_probs_files(sp, "plantcaduceus"), within_probs_files(sp, "caduceus"),
                                 os.path.join(kind_root(sp, "caduceus", SPECIES_DS[sp]), "test_y.npy"))
                     if not os.path.isfile(p)]
        miss += [p for m in MODELS
                 for p in (xfer_probs_file("Gh-2-Ga", m), within_probs_files("Ga", m))
                 if not os.path.isfile(p)]
        if miss:
            print("缺失 %d 个输入文件：" % len(miss))
            for p in miss:
                print("  ", p)
            return 3
        print("预检通过：全部输入文件在位（A 6×2+1 y、B 7×2+1 y）")
        return 0
    os.makedirs(out, exist_ok=True)
    rows = []
    print("== A. 物种内 PlantCaduceus vs Caduceus-Ph（6 配置）")
    for sp, ds in SPECIES_DS.items():
        y = canonical_y(sp)
        pa = within_probs(sp, "plantcaduceus")
        pb = within_probs(sp, "caduceus")
        assert len(pa) == len(pb) == len(y), (sp, "长度不一致")
        r = delong_ci(y, pa, pb)
        r.update(kind="A_within", comparison="%s: PlantCaduceus vs Caduceus-Ph" % sp,
                 test="%s (%d)" % (SPECIES_DS[sp], r["n_pos"]))
        rows.append(r)
        print("  %-4s Δ=%+.4f  SE=%.4f  CI=[%+.4f, %+.4f]  p=%s" % (
            sp, r["delta"], r["se"], r["ci_lo"], r["ci_hi"], r["p_mine"]))
    print("== B. Gh→Ga 各模型 vs Ga 物种内（7 配置）")
    y_ga = canonical_y("Ga")
    for m in MODELS:
        pa = transfer_probs("Gh-2-Ga", m)
        pb = within_probs("Ga", m)
        assert len(pa) == len(pb) == len(y_ga), (m, "长度不一致")
        r = delong_ci(y_ga, pa, pb)
        r.update(kind="B_gh2ga", comparison="Gh→Ga: %s (迁移) vs %s (Ga 物种内)" % (m, m),
                 test="Ga (%d)" % r["n_pos"])
        rows.append(r)
        print("  %-13s Δ=%+.4f  SE=%.4f  CI=[%+.4f, %+.4f]  p=%s" % (
            m, r["delta"], r["se"], r["ci_lo"], r["ci_hi"], r["p_mine"]))
    pmax = max(abs(r["p_mine"] - r["p_module"]) for r in rows)
    print("p 交叉校验最大差：%.3e" % pmax)
    with open(os.path.join(out, "ci_delong_20261123.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("kind\tcomparison\ttest\tn_pos\tn_neg\tauc_a\tauc_b\tdelta\tse\tci_lo\tci_hi\tz\tp_mine\tp_module\n")
        for r in rows:
            f.write("%s\t%s\t%s\t%d\t%d\t%.6f\t%.6f\t%+.6f\t%.6f\t%+.6f\t%+.6f\t%+.4f\t%.3e\t%.3e\n" % (
                r["kind"], r["comparison"], r["test"], r["n_pos"], r["n_neg"],
                r["auc_a"], r["auc_b"], r["delta"], r["se"], r["ci_lo"], r["ci_hi"],
                r["z"], r["p_mine"], r["p_module"]))
    print("完成 →", os.path.join(out, "ci_delong_20261123.tsv"))


if __name__ == "__main__":
    main()
