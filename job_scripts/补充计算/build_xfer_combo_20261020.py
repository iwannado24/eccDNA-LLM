#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""图5 跨物种迁移 · 阶段1 联训目录/联训嵌入/配对登记（2026-10-20）

做三件事（全部确定性，无随机源 ⇒ 同命令两跑产物逐字节一致）：

  ① 薄拼接联训 train 目录（fasta 头加物种前缀防 Ga/Gr 同名染色体撞头）：
       $ECCDNA_ROOT/04_datasets/XFER_train_GaGrF1_union_512_N_S/train/{positive,negative}.fa
       $ECCDNA_ROOT/04_datasets/XFER_train_Cotton4_union_512_N_S/train/{positive,negative}.fa
     固定拼接序 [Ga, Gr, F1, Gh]（A 基因组二倍体 → D 基因组二倍体 → 杂交种 → 异源四倍体）。
     负样本 = 各成员物种严格负样本原样拼接（不新建任何负样本）；无 test 目录
     （test 侧一律直接引用各物种现行标准集的 test 切分）。

  ② 联训嵌入（LLM 侧复用审计清单锁定的来源，同序 vstack）：
       $ECCDNA_ROOT/05_results/fig5_xfer/_combo_emb/{GaGrF1,Cotton4}/{kind}/train_{emb,y}.npy

  ③ 配对登记表（迁移评测的唯一对清单来源）：
       $ECCDNA_ROOT/05_results/fig5_xfer/_manifest/xfer_pairs.tsv
     32 个迁移对 = 六物种有向矩阵 30 对 + GaGrF1-2-At + Cotton4-2-At；
     另登记 6 条 _selfcheck 对角线（train=A、test=A，管道正确性自校用）。

依赖：先跑 xfer_audit_20261020.py 且退出码 0（嵌入来源以审计清单为准）。

用法（先设环境变量 ECCDNA_ROOT 指向数据根）：
  <cnn-env-python> 补充计算/build_xfer_combo_20261020.py
  --check   只做校验不落盘（构建后可重复运行核对 md5）
"""
import argparse
import hashlib
import os
import sys

import numpy as np

_WORK = os.environ.get("ECCDNA_ROOT", ".")     # 数据根（含 04_datasets/ 05_results/）；由环境变量 ECCDNA_ROOT 指定
DSB = os.path.join(_WORK, "04_datasets")
RES = os.path.join(_WORK, "05_results")
XFER = os.path.join(RES, "fig5_xfer")
SPECIES = ["Ga", "Gr", "F1", "Gh", "At", "Rice"]
DATASET = {
    "Ga": "Ga_union_512_N_S",
    "Gr": "Gr_union_512_N_S",
    "F1": "F1_union_512_N_S",
    "Gh": "Gh_union_512_N_S",
    "At": "At_union_512_N_S_D250",
    "Rice": "Rice_union_512_N_S_D2000",
}
# 嵌入来源根 —— 与 xfer_audit_20261020.py 逐字一致（审计清单是其运行时证据）
KIND_ROOT = {
    "caduceus": {"Gh": RES + "/lengrad/Gh_union_512_N_S/caduceus",
                 "Ga": RES + "/cotton_union_strict/Ga_union_512_N_S/caduceus",
                 "Gr": RES + "/cotton_union_strict/Gr_union_512_N_S/caduceus",
                 "F1": RES + "/cotton_union_strict/F1_union_512_N_S/caduceus",
                 "At": RES + "/arab_variety/At_union_512_N_S_D250/caduceus",
                 "Rice": RES + "/rice_variety/Rice_union_512_N_S_D2000/caduceus"},
    "dnabert2": {"Gh": RES + "/lengrad/Gh_union_512_N_S/dnabert2",
                 "Ga": RES + "/cotton_union_strict/Ga_union_512_N_S/dnabert2",
                 "Gr": RES + "/cotton_union_strict/Gr_union_512_N_S/dnabert2",
                 "F1": RES + "/cotton_union_strict/F1_union_512_N_S/dnabert2",
                 "At": RES + "/arab_variety/At_union_512_N_S_D250/dnabert2",
                 "Rice": RES + "/rice_variety/Rice_union_512_N_S_D2000/dnabert2"},
    "ntv2": {"Gh": RES + "/lengrad/Gh_union_512_N_S/ntv2",
             "Ga": RES + "/cotton_union_strict/Ga_union_512_N_S/ntv2",
             "Gr": RES + "/cotton_union_strict/Gr_union_512_N_S/ntv2",
             "F1": RES + "/cotton_union_strict/F1_union_512_N_S/ntv2",
             "At": RES + "/arab_variety/At_union_512_N_S_D250/ntv2",
             "Rice": RES + "/rice_variety/Rice_union_512_N_S_D2000/ntv2"},
    "plantcaduceus": {sp: RES + "/plantcad_l32/" + DATASET[sp] for sp in SPECIES},
}
# ⚠️ 例外：Gh 的 plantcad 用 lengrad_plantcad（见 xfer_audit_20261020.py 同款注释）
KIND_ROOT["plantcaduceus"]["Gh"] = RES + "/lengrad_plantcad/Gh_union_512_N_S"
# 联训组合（固定序）；Cotton4 全序 [Ga, Gr, F1, Gh]
COMBOS = {
    "GaGrF1": ["Ga", "Gr", "F1"],
    "Cotton4": ["Ga", "Gr", "F1", "Gh"],
}
COMBO_DS = {"GaGrF1": "XFER_train_GaGrF1_union_512_N_S",
            "Cotton4": "XFER_train_Cotton4_union_512_N_S"}
# 阶梯用组合 → At 的两个额外对（Gh-2-At 已在矩阵内）
EXTRA_PAIRS = [("GaGrF1", "At"), ("Cotton4", "At")]


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def concat_fa_with_prefix(members, part_file, out_path):
    """拼接各成员 {part_file}，fasta 头改写为 >{物种}|{原头}，序列行原样保留。"""
    n = 0
    with open(out_path, "w", encoding="utf-8", newline="\n") as out:
        for sp in members:
            src = os.path.join(DSB, DATASET[sp], "train", part_file)
            with open(src, "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith(">"):
                        out.write(">%s|%s" % (sp, line[1:]))
                        n += 1
                    else:
                        out.write(line)
    return n


def build_combo_fa(members, combo):
    d = os.path.join(DSB, COMBO_DS[combo], "train")
    os.makedirs(d, exist_ok=True)
    info = {"dir": d}
    for part_file in ("positive.fa", "negative.fa"):
        out = os.path.join(d, part_file)
        n = concat_fa_with_prefix(members, part_file, out)
        info[part_file] = {"path": out, "seqs": n, "md5": md5(out)}
    return info


def build_combo_emb(members, combo, kind):
    d = os.path.join(XFER, "_combo_emb", combo, kind)
    os.makedirs(d, exist_ok=True)
    embs, ys = [], []
    for sp in members:
        embs.append(np.load(os.path.join(KIND_ROOT[kind][sp], "train_emb.npy")))
        ys.append(np.load(os.path.join(KIND_ROOT[kind][sp], "train_y.npy")))
    E = np.vstack(embs)
    Y = np.concatenate(ys)
    pe = os.path.join(d, "train_emb.npy")
    py = os.path.join(d, "train_y.npy")
    np.save(pe, E)
    np.save(py, Y)
    return {"dir": d, "emb": {"path": pe, "shape": "%d×%d" % E.shape, "md5": md5(pe)},
            "y": {"path": py, "rows": len(Y), "pos": int(Y.sum()), "md5": md5(py)},
            "expect_rows": sum(e.shape[0] for e in embs)}


def train_dir_of(train_side):
    """train 侧（单物种名或组合名）→ cnn/4merlr 可用的 --train_dir。"""
    if train_side in DATASET:
        return os.path.join(DSB, DATASET[train_side], "train")
    return os.path.join(DSB, COMBO_DS[train_side], "train")


def write_pairs_tsv(path):
    rows = []
    for tr in SPECIES:
        for te in SPECIES:
            if tr != te:
                rows.append((tr, te))
    for tr, te in EXTRA_PAIRS:
        rows.append((tr, te))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("pair\ttrain_side\ttrain_species\ttrain_dir\ttest_species\ttest_dataset\t"
                "test_dir\tinspecies_auc_note\n")
        for tr, te in rows:
            members = COMBOS.get(tr, [tr])
            f.write("\t".join([
                "%s-2-%s" % (tr, te), tr, "+".join(members), train_dir_of(tr), te,
                DATASET[te], os.path.join(DSB, DATASET[te], "test"),
                "Rice=18样本抢跑版(_part18)，27版定稿后整体重跑" if te == "Rice" else ""]) + "\n")
        for sp in SPECIES:  # 对角线自校行（非迁移对，仅管道校验）
            f.write("\t".join([
                "_selfcheck-%s" % sp, sp, sp, train_dir_of(sp), sp, DATASET[sp],
                os.path.join(DSB, DATASET[sp], "test"),
                "自校：应复现图3 单物种 RF AUC"]) + "\n")
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只校验既有产物 md5，不重建")
    args = ap.parse_args()

    manifest = []
    for combo, members in COMBOS.items():
        if not args.check:
            fa_info = build_combo_fa(members, combo)
            for kind in KIND_ROOT:
                manifest.append(("combo_emb", combo, kind,
                                 build_combo_emb(members, combo, kind)))
            manifest.append(("combo_fa", combo, "", fa_info))
        else:
            d = os.path.join(DSB, COMBO_DS[combo], "train")
            for pf in ("positive.fa", "negative.fa"):
                p = os.path.join(d, pf)
                print("[check] %s md5=%s" % (p, md5(p) if os.path.exists(p) else "MISSING"))
            for kind in KIND_ROOT:
                for stem in ("train_emb.npy", "train_y.npy"):
                    p = os.path.join(XFER, "_combo_emb", combo, kind, stem)
                    print("[check] %s md5=%s" % (p, md5(p) if os.path.exists(p) else "MISSING"))

    if not args.check:
        os.makedirs(os.path.join(XFER, "_manifest"), exist_ok=True)
        npairs = write_pairs_tsv(os.path.join(XFER, "_manifest", "xfer_pairs.tsv"))
        mf = os.path.join(XFER, "_manifest", "xfer_combo_build_manifest.tsv")
        with open(mf, "w", encoding="utf-8", newline="\n") as f:
            f.write("type\tcombo\tkind\tdetail\n")
            for t, c, k, info in manifest:
                f.write("%s\t%s\t%s\t%s\n" % (t, c, k, repr(info)))
        print("迁移对 %d 条 + 自校 6 条已登记；联训目录/嵌入已构建；manifest -> %s" % (npairs, mf))
        # 行数守恒断言
        for t, c, k, info in manifest:
            if t == "combo_emb":
                assert info["emb"]["shape"].split("×")[0] == str(info["expect_rows"]), \
                    "%s/%s 行数不守恒" % (c, k)
                assert info["y"]["rows"] == info["expect_rows"]
        print("行数守恒断言通过")
    sys.exit(0)


if __name__ == "__main__":
    main()
