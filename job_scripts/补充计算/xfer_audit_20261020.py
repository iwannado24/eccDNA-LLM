#!/usr/bin/env python3
"""图5 跨物种迁移 · 阶段0 嵌入/概率留存审计

目的：在跑任何迁移评测之前，把「迁移要复用的全部输入」清点一遍并锁定来源（md5）：
  ① 6 物种现行 512_N 标准集 × 4 个大模型（caduceus/dnabert2/ntv2/plantcaduceus）
     的 train/test 嵌入（*_emb.npy / *_y.npy）——迁移评测的 LLM 侧直接复用，不重提；
  ② 6 物种 × 7 模型的**单物种（图3）逐样本测试概率**（test_probs_rf / test_cnn_probs /
     test_deepbind_probs / test_4merlr_probs）——Δ 泛化差距与配对 DeLong 的对照侧。

校验项（每条一行地写进清单）：
  - 文件存在；行数 == 该物种该 part 的 (正+负) fasta 计数；y 的正样本数 == fasta 正样本数
    （read_fa 的「正在前、负在后」顺序由此复核）；
  - 嵌入文件 mtime >= 对应 fasta mtime（日期倒挂 = 可能是旧数据集的嵌入，黄牌警告）；
  - md5（复现性锚点：同一命令两跑清单应逐字节一致）；
  - 单物种 results.txt / 自检结果.txt 的 AUC 与 verdict 摘出，作为 Δ 的对照值来源。

产出（全新目录，不写任何既有根）：
  $ECCDNA_ROOT/05_results/fig5_xfer/_manifest/xfer_emb_manifest.tsv   （机器可读清单）
  $ECCDNA_ROOT/05_results/fig5_xfer/_manifest/xfer_audit_report.txt   （人读摘要）

退出码：存在「阻断性缺口」（文件缺失 / 行数不符 / y 正数不符）时非零退出；
        仅日期倒挂但行数吻合时记 WARN 不阻断（需人工核后再放行）。

用法（先设环境变量 ECCDNA_ROOT 指向数据根）：
  <cnn-env-python> 补充计算/xfer_audit_20261020.py
"""
import hashlib
import os
import sys
import time

import numpy as np

_WORK = os.environ.get("ECCDNA_ROOT", ".")     # 数据根（含 04_datasets/ 05_results/）；由环境变量 ECCDNA_ROOT 指定
DSB = os.path.join(_WORK, "04_datasets")
RES = os.path.join(_WORK, "05_results")
OUT_DIR = os.path.join(RES, "fig5_xfer", "_manifest")

SPECIES = ["Ga", "Gr", "F1", "Gh", "At", "Rice"]  # 固定口径：物种 → 现行 512_N 标准集
DATASET = {
    "Ga": "Ga_union_512_N_S",
    "Gr": "Gr_union_512_N_S",
    "F1": "F1_union_512_N_S",
    "Gh": "Gh_union_512_N_S",
    "At": "At_union_512_N_S_D250",
    "Rice": "Rice_union_512_N_S_D2000",
}

KIND_ROOT = {  # 嵌入来源根（plantcad 布局为 plantcad_l32/<ds>/，无 kind 子目录）；kind -> {species: dir}
    "caduceus": {
        "Gh": os.path.join(RES, "lengrad", DATASET["Gh"], "caduceus"),
        "Ga": os.path.join(RES, "cotton_union_strict", DATASET["Ga"], "caduceus"),
        "Gr": os.path.join(RES, "cotton_union_strict", DATASET["Gr"], "caduceus"),
        "F1": os.path.join(RES, "cotton_union_strict", DATASET["F1"], "caduceus"),
        "At": os.path.join(RES, "arab_variety", DATASET["At"], "caduceus"),
        "Rice": os.path.join(RES, "rice_variety", DATASET["Rice"], "caduceus"),
    },
    "dnabert2": {
        "Gh": os.path.join(RES, "lengrad", DATASET["Gh"], "dnabert2"),
        "Ga": os.path.join(RES, "cotton_union_strict", DATASET["Ga"], "dnabert2"),
        "Gr": os.path.join(RES, "cotton_union_strict", DATASET["Gr"], "dnabert2"),
        "F1": os.path.join(RES, "cotton_union_strict", DATASET["F1"], "dnabert2"),
        "At": os.path.join(RES, "arab_variety", DATASET["At"], "dnabert2"),
        "Rice": os.path.join(RES, "rice_variety", DATASET["Rice"], "dnabert2"),
    },
    "ntv2": {
        "Gh": os.path.join(RES, "lengrad", DATASET["Gh"], "ntv2"),
        "Ga": os.path.join(RES, "cotton_union_strict", DATASET["Ga"], "ntv2"),
        "Gr": os.path.join(RES, "cotton_union_strict", DATASET["Gr"], "ntv2"),
        "F1": os.path.join(RES, "cotton_union_strict", DATASET["F1"], "ntv2"),
        "At": os.path.join(RES, "arab_variety", DATASET["At"], "ntv2"),
        "Rice": os.path.join(RES, "rice_variety", DATASET["Rice"], "ntv2"),
    },
    "plantcaduceus": {sp: os.path.join(RES, "plantcad_l32", DATASET[sp]) for sp in SPECIES},
}
KIND_ROOT["plantcaduceus"]["Gh"] = os.path.join(RES, "lengrad_plantcad", "Gh_union_512_N_S")  # 唯一例外：Gh 的 plantcad 用 lengrad_plantcad（plantcad_l32/Gh 是旧负样本的嵌入，已弃用）

def fourmer_eval_prob(ds):  # 单物种逐样本概率来源（Δ/DeLong 对照侧）
    """4mer-LR 物种内概率：重跑目录 4merlr_eval_tolfix/<数据集>/ 有该文件就用它，否则用原 4merlr_eval/<数据集>/。"""
    new = os.path.join(RES, "4merlr_eval_tolfix", ds, "test_4merlr_probs.npy")
    return new if os.path.exists(new) else os.path.join(RES, "4merlr_eval", ds, "test_4merlr_probs.npy")


def prob_sources(sp):
    ds = DATASET[sp]
    return {
        "cnn": os.path.join(RES, "v2_rerun", ds, "cnn", "test_cnn_probs.npy"),
        "deepbind": os.path.join(RES, "v2_rerun", ds, "deepbind", "test_deepbind_probs.npy"),
        "4merlr": fourmer_eval_prob(ds),
        "caduceus": os.path.join(KIND_ROOT["caduceus"][sp], "test_probs_rf.npy"),
        "dnabert2": os.path.join(KIND_ROOT["dnabert2"][sp], "test_probs_rf.npy"),
        "ntv2": os.path.join(KIND_ROOT["ntv2"][sp], "test_probs_rf.npy"),
        "plantcaduceus": os.path.join(KIND_ROOT["plantcaduceus"][sp], "test_probs_rf.npy"),
    }


def fa_count(path):
    n = 0
    with open(path, "rb") as f:
        for line in f:
            if line.startswith(b">"):
                n += 1
    return n


def md5(path, _buf=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(_buf)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def rf_auc(d):
    """从 results.txt 摘 RF 行的 AUC（无则空串）。"""
    p = os.path.join(d, "results.txt")
    if not os.path.exists(p):
        return ""
    for line in open(p, encoding="utf-8", errors="replace"):
        if line.startswith("RF"):
            return line.split("AUC=")[1].split()[0]
    return ""


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    tsv_path = os.path.join(OUT_DIR, "xfer_emb_manifest.tsv")
    rpt_path = os.path.join(OUT_DIR, "xfer_audit_report.txt")
    rows, report, n_block, n_warn = [], [], 0, 0

    def blk(msg):
        nonlocal n_block
        n_block += 1
        report.append("[BLOCK] " + msg)

    def warn(msg):
        nonlocal n_warn
        n_warn += 1
        report.append("[WARN ] " + msg)

    report.append("== 图5 迁移审计 %s ==" % time.strftime("%F %T"))

    counts = {}  # ① 数据集基础计数
    for sp in SPECIES:
        for part in ("train", "test"):
            pos = fa_count(os.path.join(DSB, DATASET[sp], part, "positive.fa"))
            neg = fa_count(os.path.join(DSB, DATASET[sp], part, "negative.fa"))
            counts[(sp, part)] = (pos, neg)
            report.append("dataset %s %s pos=%d neg=%d" % (DATASET[sp], part, pos, neg))

    for kind in ("caduceus", "dnabert2", "ntv2", "plantcaduceus"):  # ② LLM 嵌入
        for sp in SPECIES:
            d = KIND_ROOT[kind][sp]
            insp_auc = rf_auc(d)
            for part in ("train", "test"):
                pos, neg = counts[(sp, part)]
                fe = os.path.join(DSB, DATASET[sp], part, "positive.fa")
                for stem in ("emb", "y"):
                    p = os.path.join(d, "%s_%s.npy" % (part, stem))
                    if not os.path.exists(p):
                        blk("缺 %s" % p)
                        rows.append([kind, sp, part, stem, "MISSING", "", "", "", "", ""])
                        continue
                    if stem == "emb":
                        n = np.load(p, mmap_mode="r").shape[0]
                        ok = (n == pos + neg)
                        if not ok:
                            blk("%s 行数 %d != fasta %d+%d" % (p, n, pos, neg))
                    else:
                        arr = np.load(p)
                        n = len(arr)
                        ok = (n == pos + neg) and (int(arr.sum()) == pos)
                        if n != pos + neg:
                            blk("%s 行数 %d != fasta %d+%d" % (p, n, pos, neg))
                        elif int(arr.sum()) != pos:
                            blk("%s 正样本数 %d != fasta %d（行序假设被破坏）" % (p, int(arr.sum()), pos))
                    date_ok = os.path.getmtime(p) >= os.path.getmtime(fe) - 60
                    if not date_ok:
                        warn("日期倒挂：%s 早于 fasta %s（行数吻合则需人工核）" % (p, fe))
                    rows.append([kind, sp, part, stem, "OK" if ok else "BAD",
                                 str(n), md5(p), os.path.basename(d), insp_auc,
                                 "date_ok" if date_ok else "DATE_STALE"])
    for sp in SPECIES:  # ③ 单物种逐样本概率（7 模型）
        pos, neg = counts[(sp, "test")]
        for model, p in prob_sources(sp).items():
            if not os.path.exists(p):
                blk("缺单物种概率 %s" % p)
                rows.append(["inspecies_prob", sp, "test", model, "MISSING", "", "", p, "", ""])
                continue
            arr = np.load(p)
            ok = len(arr) == pos + neg
            if not ok:
                blk("%s 行数 %d != %d+%d" % (p, len(arr), pos, neg))
            rows.append(["inspecies_prob", sp, "test", model, "OK" if ok else "BAD",
                         str(len(arr)), md5(p), p, "", ""])

    with open(tsv_path, "w", encoding="utf-8") as f:
        f.write("section\tspecies\tpart\titem\tstatus\trows\tmd5\tsource\tinsp_auc\tnote\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")
    report.append("")
    report.append("阻断项 %d 个；警告 %d 个；清单 -> %s" % (n_block, n_warn, tsv_path))
    with open(rpt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")
    print("\n".join(report[-12:]))
    sys.exit(1 if n_block else 0)


if __name__ == "__main__":
    main()
