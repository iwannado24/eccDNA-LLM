#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""rf_seed_20261123.py —— zt#901 模型运行间变异（基础模型读出侧）：随机森林换 seed 重拟合。
对 6 数据集 × 4 基础模型：加载金标准嵌入（train_emb/train_y/test_emb/test_y/test_probs_rf），
以 random_state ∈ {42,43,44,45} 重拟合 RF(500)；seed 42 应复现留存 test_probs_rf 的 AUC（硬闸 ≤1e-12）。
输出 TSV：dataset, model, seed, auc, stored_auc, absdiff。CPU（cnn env）。"""
import os
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

RES = os.path.join(os.environ.get("ECCDNA_ROOT", "."), "05_results")   # 结果根；由环境变量 ECCDNA_ROOT 指定
SPECIES_DS = {
    "At": "At_union_512_N_S_D250",
    "Gh": "Gh_union_512_N_S",
    "Ga": "Ga_union_512_N_S",
    "Gr": "Gr_union_512_N_S",
    "F1": "F1_union_512_N_S",
    "Rice": "Rice_union_512_N_S_D2000",
}
MODELS = ["caduceus", "ntv2", "dnabert2", "plantcaduceus"]
SEEDS = [42, 43, 44, 45]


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


def main():
    out = os.path.join(RES, "seed_recheck_20261123")
    os.makedirs(out, exist_ok=True)
    tsv = os.path.join(out, "rf_seed_20261123.tsv")
    with open(tsv, "w", encoding="utf-8", newline="\n") as f:
        f.write("dataset\tmodel\tseed\tauc\tstored_auc\tabsdiff\n")
        for sp, ds in SPECIES_DS.items():
            for m in MODELS:
                d = kind_root(sp, m, ds)
                Xtr = np.load(os.path.join(d, "train_emb.npy"))
                ytr = np.load(os.path.join(d, "train_y.npy"))
                Xte = np.load(os.path.join(d, "test_emb.npy"))
                yte = np.load(os.path.join(d, "test_y.npy")).astype(bool)
                p_stored = np.load(os.path.join(d, "test_probs_rf.npy")).astype(np.float64)
                auc_stored = roc_auc_score(yte, p_stored)
                for sd in SEEDS:
                    rf = RandomForestClassifier(n_estimators=500, random_state=sd, n_jobs=16)
                    rf.fit(Xtr, ytr)
                    p = rf.predict_proba(Xte)[:, 1]
                    auc = roc_auc_score(yte, p)
                    ad = 0.0 if sd == 42 else abs(auc - auc_stored)
                    if sd == 42:
                        ad = abs(auc - auc_stored)
                        gate = "OK" if ad <= 1e-12 else "GATE-FAIL"
                        print("  [gate] %s %s seed42 diff=%.3e %s" % (sp, m, ad, gate))
                        if ad > 1e-12:
                            raise SystemExit("seed42 未复现留存 AUC——嵌入或口径有误，停")
                    f.write("%s\t%s\t%d\t%.6f\t%.6f\t%.3e\n" % (ds, m, sd, auc, auc_stored, ad))
                    print("  %s %s seed=%d auc=%.4f" % (sp, m, sd, auc))
    print("完成 →", tsv)


if __name__ == "__main__":
    main()
