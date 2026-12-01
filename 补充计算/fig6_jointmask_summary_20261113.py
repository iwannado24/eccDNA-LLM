# -*- coding: utf-8 -*-
"""图6 F6-E07 联合遮蔽交互项 · 汇总出表(2026-11-13)。

输入:主图/6-掩蔽和微同源扰乱/表/_server_raw/fig6_jointmask/<物种>/<模型>/joint_mask_profile.json(42 件)
输出:主图/6-掩蔽和微同源扰乱/表/表_图6_联合遮蔽交互项_F6E07_20261113.{tsv,xlsx}
口径(照金标准 29_评测_联合遮蔽交互项_20261113.py):
  I = Δp_B −(Δp_L+Δp_R);I_far = Δp_FB −(Δp_FL+Δp_FR);I_excess = I − I_far(主报项)
  显著性 = 符号翻转置换 p(n_perm=10000);跨 42 格 BH-FDR(本脚本补做,金标准只出逐格 p)
  status=「无信号、不可判读」的格不得记为无交互(本批 42/42 均可判读)
确定性:只读+确定性排序/BH;无随机源。
"""
import argparse
import json
import pathlib


SP_ORDER = ["At", "Gh", "Ga", "Gr", "F1", "Rice"]
M_ORDER = ["cnn", "deepbind", "4merlr", "caduceus", "dnabert2", "ntv2", "plantcaduceus"]
M_CN = {"cnn": "CNN", "deepbind": "DeepBind", "4merlr": "4merLR",
        "caduceus": "Caduceus-Ph", "dnabert2": "DNABERT-2",
        "ntv2": "NT-v2", "plantcaduceus": "PlantCaduceus-l32"}
ARMS = ["native", "L", "R", "B", "FL", "FR", "FB"]


def bh_fdr(pvals):
    """Benjamini-Hochberg;返回 q 值(与输入同序)。"""
    n = len(pvals)
    order = sorted(range(n), key=lambda i: pvals[i])
    q = [0.0] * n
    prev = 1.0
    for rank in range(n, 0, -1):
        i = order[rank - 1]
        val = pvals[i] * n / rank
        prev = min(prev, val)
        q[i] = min(1.0, prev)
    return q


def main():
    parser = argparse.ArgumentParser(description="Aggregate joint perturbation and apply BH across 42 cells.")
    parser.add_argument("--input-dir", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    args = parser.parse_args()
    SRC, OUTDIR = args.input_dir, args.out_dir
    recs = []
    for sp in SP_ORDER:
        for m in M_ORDER:
            f = SRC / sp / m / "joint_mask_profile.json"
            with f.open(encoding="utf-8") as stream:
                d = json.load(stream)
            s = d["stats"]
            emb = d.get("emb") or {}
            rec = {
                "物种": sp, "模型": M_CN[m], "段": d["meta"]["segment"],
                "n": d["meta"]["n_seq"], "指纹": d["meta"]["chosen_seqs_fingerprint"][:12],
                "I": s["I"]["mean"], "I_ci_lo": s["I"]["ci95"][0], "I_ci_hi": s["I"]["ci95"][1],
                "p_I": s["I"]["p_signflip"],
                "I_far": s["I_far"]["mean"], "p_I_far": s["I_far"]["p_signflip"],
                "I_excess": s["I_excess"]["mean"],
                "I_ex_ci_lo": s["I_excess"]["ci95"][0], "I_ex_ci_hi": s["I_excess"]["ci95"][1],
                "p_I_excess": s["I_excess"]["p_signflip"],
                "frac_pos": s["I_excess"]["frac_positive"],
                "signal": s["signal_strength"], "status": s["status"],
                "I_rel": s["I_rel_mean"],
                "norm_v": emb.get("norm_v_mean"), "norm_v_far": emb.get("norm_v_far_mean"),
                "native_p": d["native"]["prob_mean"],
            }
            for a in ARMS:
                rec[f"dp_{a}"] = s["dp_mean"].get(a)
            for a in ARMS:
                rec[f"|dp|{a}"] = s["abs_dp_mean"].get(a)
            recs.append(rec)

    q = bh_fdr([r["p_I_excess"] for r in recs])
    for r, qv in zip(recs, q):
        r["q_I_excess"] = qv
        if r["status"] != "可判读":
            r["判定"] = "不可判读"
        elif qv < 0.05:
            r["判定"] = ("超可加(协同)" if r["I_excess"] < 0 else "次可加(冗余)")
        else:
            r["判定"] = "未检出交互"

    cols = ["物种", "模型", "段", "n", "指纹", "native_p",
            "I", "I_ci_lo", "I_ci_hi", "p_I",
            "I_far", "p_I_far",
            "I_excess", "I_ex_ci_lo", "I_ex_ci_hi", "p_I_excess", "q_I_excess", "判定",
            "frac_pos", "signal", "status", "I_rel", "norm_v", "norm_v_far"] + \
           [f"dp_{a}" for a in ARMS] + [f"|dp|{a}" for a in ARMS]

    OUTDIR.mkdir(parents=True, exist_ok=True)
    tsv = OUTDIR / "表_图6_联合遮蔽交互项_F6E07_20261113.tsv"
    with open(tsv, "w", encoding="utf-8-sig", newline="") as f:
        f.write("\t".join(cols) + "\n")
        for r in recs:
            f.write("\t".join("" if r[c] is None else (f"{r[c]:.6g}" if isinstance(r[c], float) else str(r[c]))
                              for c in cols) + "\n")


if __name__ == "__main__":
    main()
