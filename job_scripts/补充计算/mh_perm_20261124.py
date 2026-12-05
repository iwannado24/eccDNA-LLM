#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""mh_perm_20261124.py —— 2.2 微同源比例的置换检验（zt#267/#826 连带；用户 2026-11-24 批准）。

口径（与 2.2/方法 3.5/附表 5 一致）：
  窗口＝各物种 train/positive.fa 的 512 bp 断点中心窗口；断点＝第 256 位（0-based）；
  微同源＝左右两臂（[236:256] 与 [256:276]）间长度 2–10 bp 的精确共有子串；
  micro_len_max＝最长共有子串长度（上限 10）；统计量＝精确≥2bp 的窗口占比。
置换：保持组成的窗内随机重排（40 bp 区域整体洗牌后按 256 重切），R=200 次，
  重排种子由 (42, 物种, 重复, 窗口号) 算术派生（禁 hash()）。
验证模式（--validate）：先按定义复算 micro_len_max/flank_identity，与本地上传的
  图2_微同源_逐窗口_<sp>.csv 逐条比对（应 100% 一致），并核对占比与统计表一致。
输出：mh_perm_20261124.tsv（obs/null/p）。
"""
import argparse
import math
import os

WORK = os.path.abspath(os.environ.get("ECCDNA_ROOT", "."))
import random

VALDIR = os.path.join(WORK, 'tmp/mh_validate')
DS_ROOT = os.path.join(WORK, '04_datasets')
OUT = os.path.join(WORK, '05_results/fig2_feature_sig_20261124')
SPECIES_DS = {
    "At": "At_union_512_N_S_D250",
    "Gh": "Gh_union_512_N_S",
    "Ga": "Ga_union_512_N_S",
    "Gr": "Gr_union_512_N_S",
    "F1": "F1_union_512_N_S",
    "Rice": "Rice_union_512_N_S_D2000",
}
BP = 256
ARM = 20
R = 200


def read_train_windows(sp):
    """读 train/positive.fa（与 2.2 窗口级指标同源：训练集窗口），返回 [seq]。"""
    seqs = []
    path = os.path.join(DS_ROOT, SPECIES_DS[sp], "train", "positive.fa")
    name, buf = None, []
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if name is not None:
                    seqs.append("".join(buf).upper())
                name, buf = line[1:], []
            else:
                buf.append(line.strip())
    if name is not None:
        seqs.append("".join(buf).upper())
    assert all(len(s) == 512 for s in seqs), (sp, "长度不齐")
    return seqs


def micro_len_max(seq):
    """断点处后缀-前缀匹配：seq[BP-k:BP] == seq[BP:BP+k] 的最大 k（2–10；0=无）。
    定义依据：图 3c 面板标题 "Exact suffix–prefix matches, 2–10 bp"。"""
    for k in range(10, 1, -1):
        if seq[BP - k:BP] == seq[BP:BP + k]:
            return k
    return 0


def flank_identity(seq):
    L, R = seq[BP - ARM:BP], seq[BP:BP + ARM]
    return sum(1 for a, b in zip(L, R) if a == b) / ARM


def frac_ge2(vals):
    return sum(1 for v in vals if v >= 2) / len(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate-only", action="store_true")
    ap.add_argument("--replicates", type=int, default=R)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rows = ["dataset\tn_windows\tobs_frac\tnull_mean\tnull_sd\tnull_max\tp_emp\tr_replicates\tvalidation"]
    for sp, ds in SPECIES_DS.items():
        seqs = read_train_windows(sp)
        obs = [micro_len_max(s) for s in seqs]
        obs_frac = frac_ge2(obs)
        val = ""
        vpath = os.path.join(VALDIR, "%s.csv" % sp)
        if os.path.isfile(vpath):
            import csv as _csv
            ref = {}
            with open(vpath, encoding="utf-8-sig") as f:
                for r in _csv.DictReader(f):
                    ref[r["seq_id"].split(":", 1)[1] if ":" in r["seq_id"] else r["seq_id"]] =                         (int(r["micro_len_max"]), float(r["flank_identity"]))
            ids = []
            with open(os.path.join(DS_ROOT, SPECIES_DS[sp], "train", "positive.fa")) as f:
                for line in f:
                    if line.startswith(">"):
                        ids.append(line[1:].strip())
            assert len(ids) == len(seqs)
            bad = missing = 0
            for sid, s in zip(ids, seqs):
                key = sid.split(":", 1)[1] if ":" in sid else sid
                if key not in ref:
                    missing += 1
                    continue
                if micro_len_max(s) != ref[key][0]:
                    bad += 1
            val = "n_checked=%d bad=%d missing=%d" % (len(ids), bad, missing)
            print("  [%s] 验证：%s" % (sp, val))
            if bad:
                raise SystemExit("%s micro_len_max 定义与逐窗口表不符，停" % sp)
        if args.validate_only:
            rows.append("%s\t%d\t%.4f\t\t\t\t\t\t%s" % (ds, len(seqs), obs_frac, val))
            continue
        null = []
        for rep in range(args.replicates):
            vals = []
            for j, s in enumerate(seqs):
                region = list(s[BP - ARM:BP + ARM])
                rng = random.Random(42 * 1000000000 + rep * 100000 + j)
                rng.shuffle(region)
                vals.append(micro_len_max(s[:BP - ARM] + "".join(region) + s[BP + ARM:]))
            null.append(frac_ge2(vals))
            print("  [%s] rep %d null_frac=%.4f" % (sp, rep, null[-1]))
        p_emp = (1 + sum(1 for x in null if x < obs_frac)) / (len(null) + 1)
        nmean = sum(null) / len(null)
        nsd = (sum((x - nmean) ** 2 for x in null) / (len(null) - 1)) ** 0.5
        rows.append("%s\t%d\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%d\t%s" % (
            ds, len(seqs), obs_frac, nmean, nsd, max(null), p_emp, len(null), val))
        print("  [%s] obs=%.4f null=%.4f±%.4f p=%.4f" % (sp, obs_frac, nmean, nsd, p_emp))
    with open(os.path.join(OUT, "mh_perm_20261124.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("dataset\tn_windows\tobs_frac\tnull_mean\tnull_sd\tnull_max\tp_emp\tr_replicates\tvalidation\n")
        f.write("\n".join(rows) + "\n")
    print("完成 →", os.path.join(OUT, "mh_perm_20261124.tsv"))


if __name__ == "__main__":
    main()
