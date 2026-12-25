#!/usr/bin/env python3
"""seed_recheck_aggregate_20261123.py —— 汇总换 seed 的 AUC：stored(42) + 各模型各 seed，输出 TSV。"""
import os
import re

import numpy as np
from sklearn.metrics import roc_auc_score

RES = os.path.join(os.environ.get("ECCDNA_ROOT", "."), "05_results")   # 结果根；由环境变量 ECCDNA_ROOT 指定
OUT = os.path.join(RES, "seed_recheck_20261123")
SPECIES_DS = {
    "At": "At_union_512_N_S_D250",
    "Gh": "Gh_union_512_N_S",
    "Ga": "Ga_union_512_N_S",
    "Gr": "Gr_union_512_N_S",
    "F1": "F1_union_512_N_S",
    "Rice": "Rice_union_512_N_S_D2000",
}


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


def y_of(sp):
    return np.load(os.path.join(kind_root(sp, "caduceus", SPECIES_DS[sp]), "test_y.npy")).astype(bool)


def auc_of(probs, sp):
    return roc_auc_score(y_of(sp), np.asarray(probs, dtype=np.float64))


def main():
    rows = []
    for sp, ds in SPECIES_DS.items():
        y = y_of(sp)
        rf = os.path.join(OUT, "rf_seed_20261123.tsv")  # LLM：RF 换 seed（rf_seed tsv）
        for ln in open(rf, encoding="utf-8").read().splitlines()[1:]:
            p = ln.split("\t")
            if p[0] == ds:
                rows.append(("RF(读出) 换 seed", p[0], p[1], int(p[2]), float(p[3])))
        for m, pf in (("cnn", "test_cnn_probs.npy"), ("deepbind", "test_deepbind_probs.npy"),  # 基线：stored 42 + 换 seed
                      ("4merlr", "test_4merlr_probs.npy")):
            if m in ("cnn", "deepbind"):
                base = "%s/v2_rerun/%s/%s" % (RES, ds, m)
                f = pf
            else:
                base = "%s/4merlr_eval_tolfix/%s" % (RES, ds)  # stored 42 的 4mer-LR 概率优先读收敛修正重跑结果（4merlr_eval_tolfix）
                if not os.path.exists(os.path.join(base, pf)):
                    base = "%s/4merlr_eval/%s" % (RES, ds)
                f = pf
            auc42 = auc_of(np.load(os.path.join(base, f)), sp)
            rows.append(("%s 换 seed" % m, ds, m, 42, auc42))
            for sd in (43, 44, 45):
                p = os.path.join(OUT, ds, m, "seed%d" % sd, f)
                if os.path.isfile(p):
                    rows.append(("%s 换 seed" % m, ds, m, sd, auc_of(np.load(p), sp)))
                else:
                    rows.append(("%s 换 seed" % m, ds, m, sd, None))
    tsv = os.path.join(OUT, "seed_recheck_summary.tsv")
    with open(tsv, "w", encoding="utf-8", newline="\n") as f:
        f.write("kind\tdataset\tmodel\tseed\tauc\n")
        for r in rows:
            f.write("%s\t%s\t%s\t%d\t%s\n" % (r[0], r[1], r[2], r[3], ("%.6f" % r[4]) if r[4] is not None else "NA"))
    print("完成 →", tsv, "行", len(rows))


if __name__ == "__main__":
    main()
