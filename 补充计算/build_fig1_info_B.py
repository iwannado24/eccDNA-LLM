#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""图1 B区：以物种为单位（而非组织）的论证数据（元素 B1/B2/B3）。

输入（全部只读）：
  图1_样本主表.csv
  ../表3_三工具分析结果详细/中间文件/表3_位点明细_{sp}.tsv.gz（位点×样本 0/1 检出信息源）

输出（本目录 + 中间文件/）：
  图1_B1_方差分解.csv      图1_B2_单元样本量.csv      图1_B3_重复一致性.csv
  中间文件/矩阵_{sp}_支持≥2.csv.gz   中间文件/位点支持分布_{sp}.csv
  中间文件/PCA坐标_{sp}.csv          中间文件/B区_内部校验.txt

统计口径（写入产物）：
  矩阵 = 位点×样本 0/1 检出（跨样本合并 TOL=250bp 后该样本检出=1）；
  过滤 = 支持样本数≥2（主）/≥3（敏感性）；常数位点（全样本同值）剔除并计数；
  方差分解 = 每位点嵌套 SS 分解（矩估计，无随机效应拟合）：
    TAIR10: 组织(4水平,df3) + 组织内重复/残差(df8)
    Rice:   组织细(8水平,df7) + 条件|组织(df3) + 组织内重复/批次/残差(df16)
  重复一致性 = 过滤位点集合的样本对 Jaccard；
  PCA = 列中心化 0/1 矩阵的样本协方差谱分解（eigh，符号规则=最大|载荷|分量取正）。
复现：py build_fig1_info_B.py（确定性输出；同参数两跑逐字节一致；无随机源）
"""
import argparse
import csv
import gzip
import io
import os
import sys
from collections import Counter, OrderedDict

import numpy as np

SPECIES = ["Gh", "Ga", "Gr", "F1", "TAIR10", "Rice"]


def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def wcsv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def load_matrix(sp, samples):
    """流式读 明细 tsv.gz → (loci_ids, M[bool L×n], nsup[np int])，样本列按 samples 顺序。"""
    path = os.path.join(LOCI_DIR, "fig1_%s.loci.tsv" % sp)
    opener = open
    if not os.path.isfile(path):
        path = os.path.join(LOCI_DIR, "表3_位点明细_%s.tsv.gz" % sp)
        opener = gzip.open
    idx = {s: i for i, s in enumerate(samples)}
    ids, rows_buf, nsup = [], [], []
    with opener(path, "rt", encoding="utf-8-sig") as f:
        header = f.readline().rstrip("\n").split("\t")
        i_id = header.index("序列编号")
        i_ns = header.index("支持样本数")
        i_smp = header.index("样本")
        for line in f:
            parts = line.rstrip("\n").split("\t")
            sset = [s for s in parts[i_smp].split(",") if s]
            vec = np.zeros(len(samples), dtype=bool)
            for s in sset:
                vec[idx[s]] = True          # 样本名必须全部可映射
            ids.append(parts[i_id])
            rows_buf.append(vec)
            nsup.append(int(parts[i_ns]))
    M = np.array(rows_buf, dtype=bool)
    nsup = np.array(nsup, dtype=np.int32)
    assert (M.sum(axis=1) == nsup).all(), "支持样本数与样本列不一致"
    return ids, M, nsup


def det_gzip_csv(path, header, rows):
    """gzip mtime=0 + 顺序写 → 同参数两跑逐字节一致。"""
    raw = io.StringIO()
    w = csv.writer(raw)
    w.writerow(header)
    w.writerows(rows)
    with open(path, "wb") as fbin:
        with gzip.GzipFile(fileobj=fbin, mode="wb", mtime=0) as gz:
            gz.write(raw.getvalue().encode("utf-8"))


# ---------------- B1 嵌套 SS 方差分解 ----------------
def group_center(Mf, groups):
    """按 groups（list[list[int]] 列索引组）中心化：返回 (Xc, SS_total, SS_within)。"""
    X = Mf.astype(np.float64)
    total_ss = ((X - X.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    Xc = X.copy()
    for g in groups:
        Xc[:, g] -= Xc[:, g].mean(axis=1, keepdims=True)
    within_ss = (Xc ** 2).sum(axis=1)
    return Xc, total_ss, within_ss


def variance_partition(sp, master_rows, filters=(2, 3)):
    """返回 [行...]：每 (过滤, 成分) 的均值/中位数占比 + P(组织内>组织间)。"""
    samples = [r["sample_id"] for r in master_rows]
    fine = [r["组织(细口径)"] for r in master_rows]
    cond = [r["条件/处理"] for r in master_rows]
    _, M, nsup = load_matrix(sp, samples)

    # 组织水平列表与 df
    if sp == "TAIR10":
        fac_names = ["组织", "组织内重复/残差"]
        fac_df = [3, 8]
    elif sp == "Rice":
        fac_names = ["组织(细口径)", "条件|组织", "组织内重复/批次/残差"]
        fac_df = [7, 3, 16]
    else:
        return []  # 棉花各材料仅 2 样本：组织/重复不可分，只进 B2/B3

    out = []
    for k in filters:
        Mf = M[nsup >= k]
        n_const = int((np.var(Mf.astype(np.float64), axis=1) == 0).sum())
        X = Mf.astype(np.float64)
        ok = np.var(X, axis=1) > 0
        Mf = Mf[ok]
        X = X[ok]
        # 嵌套中心化：组织 → (Rice) 组织×条件 → 残差
        def center_by(keys):
            groups = OrderedDict()
            for i, key in enumerate(keys):
                groups.setdefault(key, []).append(i)
            gl = list(groups.values())
            return gl

        gl_fine = center_by(fine)
        Xc1, ss_tot, ss_w1 = group_center(X, gl_fine)
        ss_org = ss_tot - ss_w1
        if sp == "Rice":
            gl_cell = center_by(list(zip(fine, cond)))
            Xc2, _, ss_w2 = group_center(Xc1, gl_cell)
            ss_cond = ss_w1 - ss_w2
            ss_resid = ss_w2
            fracs = np.column_stack([ss_org, ss_cond, ss_resid]) / ss_tot[:, None]
        else:
            ss_resid = ss_w1
            fracs = np.column_stack([ss_org, ss_resid]) / ss_tot[:, None]

        for j, name in enumerate(fac_names):
            fr = fracs[:, j]
            out.append([sp, "支持样本数≥%d" % k, name, fac_df[j],
                        "%.4f" % fr.mean(), "%.4f" % np.median(fr),
                        "%.4f" % np.percentile(fr, 25), "%.4f" % np.percentile(fr, 75),
                        "", int(Mf.shape[0])])
        p_inorg = float((fracs[:, -1] > fracs[:, 0]).mean())
        out.append([sp, "支持样本数≥%d" % k,
                    "P(组织内>组织间)（组织内成分占比>组织间占比的位点比例）",
                    "", "%.4f" % p_inorg, "", "", "",
                    "常数位点剔除=%d" % n_const, int(Mf.shape[0])])
    return out


# ---------------- B3 样本对 Jaccard + PCA ----------------
def pair_class(sp, ra, rb):
    if sp != "Rice":
        same = ra["组织(细口径)"] == rb["组织(细口径)"]
        return "同组织生物学重复间" if same else "跨组织"
    ta, tb = ra["组织(细口径)"], rb["组织(细口径)"]
    ca, cb = ra["条件/处理"], rb["条件/处理"]
    if ta == tb and ca == cb:
        if ta == "萌发胚":
            if ra["生物学重复"] == rb["生物学重复"]:
                return "同组织同条件·萌发胚重复1批次间"
            return "同组织同条件·萌发胚重复间(批×重复2)"
        return "同组织同条件·重复间"
    if ta == tb:
        return "同组织跨条件"
    return "跨组织"


def jaccard_pca(sp, master_rows, checks):
    samples = [r["sample_id"] for r in master_rows]
    _, M, nsup = load_matrix(sp, samples)
    n = len(samples)

    # ---- Jaccard 样本对（两种口径：全位点 / 支持≥2） ----
    # 2 样本物种（棉花各材料）在「支持≥2」口径下两样本检出向量恒同（Jaccard≡1），
    # 故其主口径=全位点；≥2 行保留并标注「恒为1，仅参照」。
    rows = []
    bases = [("全位点(支持≥1)", np.ones(M.shape[0], dtype=bool))]
    if n > 2:
        bases.append(("支持≥2", nsup >= 2))
    for basis, keep in bases:
        Xb = M[keep]
        stats_pairs = OrderedDict()
        for i in range(n):
            for j in range(i + 1, n):
                cls = pair_class(sp, master_rows[i], master_rows[j])
                inter = int((Xb[:, i] & Xb[:, j]).sum())
                union = int((Xb[:, i] | Xb[:, j]).sum())
                jac = inter / union if union else 1.0
                stats_pairs.setdefault(cls, []).append(jac)
        note = "%s 位点（n=%d）集合 Jaccard" % (basis, int(keep.sum()))
        if n == 2 and basis.startswith("支持"):
            note += "；2 样本该口径恒为 1，仅参照（主口径=全位点）"
        for cls, vals in stats_pairs.items():
            v = np.array(vals)
            rows.append([sp, cls, len(v), "%.4f" % np.median(v),
                         "%.4f" % np.percentile(v, 25), "%.4f" % np.percentile(v, 75),
                         "%.4f" % v.min(), "%.4f" % v.max(), note])

    # ---- PCA（仅 n>2 物种；棉花 n=2 过滤后无方差，不适用） ----
    pca_rows = []
    if n <= 2:
        checks.append("[%s] PCA：不适用（n=2，支持≥2 口径下两样本检出向量恒同，无样本间方差）" % sp)
        return rows, pca_rows
    Mf = M[nsup >= 2]
    Xc = Mf.astype(np.float64)
    Xc = Xc - Xc.mean(axis=0, keepdims=True)
    L = Xc.shape[0]
    C = (Xc.T @ Xc) / (L - 1) if L > 1 else np.zeros((n, n))
    eigvals, eigvecs = np.linalg.eigh(C)   # 升序
    order = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]
    total_var = eigvals.sum()
    coords = {"sample_id": samples}
    for pc in range(min(5, n)):
        v = eigvecs[:, pc]
        if v[np.argmax(np.abs(v))] < 0:
            v = -v
        varpct = eigvals[pc] / total_var * 100 if total_var > 0 else 0.0
        coords["PC%d" % (pc + 1)] = Xc @ v
        pca_rows.append([sp, "PC%d" % (pc + 1), "%.4f" % varpct,
                         "%.4f" % (sum(eigvals[:pc + 1]) / total_var * 100 if total_var > 0 else 0.0)])
    coord_header = ["sample_id", "species", "组织(细口径)", "条件/处理", "生物学重复", "测序批次"] + \
                   ["PC%d" % (i + 1) for i in range(min(5, n))]
    coord_rows = [[r["sample_id"], r["species"], r["组织(细口径)"], r["条件/处理"],
                   r["生物学重复"], r["测序批次"]] +
                  ["%.6f" % coords["PC%d" % (i + 1)][k] for i in range(min(5, n))]
                  for k, r in enumerate(master_rows)]
    wcsv(os.path.join(MID, "PCA坐标_%s.csv" % sp), coord_header, coord_rows)
    checks.append("[%s] PCA：n样本=%d，纳入位点=%d（支持≥2），PC1+PC2=%.2f%%" % (
        sp, n, int((nsup >= 2).sum()),
        (eigvals[0] + eigvals[1]) / total_var * 100 if total_var > 0 else 0.0))
    return rows, pca_rows


def main():
    global HERE, LOCI_DIR, MID
    parser = argparse.ArgumentParser(description="Calculate locus support, Jaccard, nested variance and PCA.")
    parser.add_argument("--sample-metadata", required=True)
    parser.add_argument("--loci-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    HERE = MID = args.out_dir
    LOCI_DIR = args.loci_dir
    master = read_csv(args.sample_metadata)
    os.makedirs(HERE, exist_ok=True)
    checks = []

    # ---------------- B2 单元样本量 ----------------
    def tier(n):
        return ("≥10（可支撑物种级评估）" if n >= 10 else
                "5–9（有限评估）" if n >= 5 else
                "2–4（仅重复性检查/冒烟）" if n >= 2 else "1（单样本，无重复）")

    b2_h = ["候选单元类型", "单元", "物种", "样本数", "分级(本图口径)", "样本列表"]
    b2 = []
    for sp in SPECIES:
        rows = [r for r in master if r["species"] == sp]
        b2.append(["物种", sp, sp, len(rows), tier(len(rows)),
                   "；".join(r["sample_id"] for r in rows)])
    for sp in ("TAIR10", "Rice"):
        rows = [r for r in master if r["species"] == sp]
        for t in sorted(set(r["组织(细口径)"] for r in rows)):
            rs = [r for r in rows if r["组织(细口径)"] == t]
            b2.append(["组织(物种内)", t, sp, len(rs), tier(len(rs)),
                       "；".join(r["sample_id"] for r in rs)])
    for sp in ("TAIR10", "Rice"):
        rows = [r for r in master if r["species"] == sp]
        for (t, c) in sorted(set((r["组织(细口径)"], r["条件/处理"]) for r in rows)):
            rs = [r for r in rows if r["组织(细口径)"] == t and r["条件/处理"] == c]
            b2.append(["物种×组织×条件(重复组)", "%s｜%s" % (t, c), sp, len(rs), tier(len(rs)),
                       "；".join(r["sample_id"] for r in rs)])
    for sp, t in (("Gh", "叶片"), ("Ga", "叶片"), ("Gr", "叶片"), ("F1", "叶片")):
        rs = [r for r in master if r["species"] == sp and r["组织(细口径)"] == t]
        b2.append(["组织(物种内)", t, sp, len(rs), tier(len(rs)),
                   "；".join(r["sample_id"] for r in rs)])
    # 跨物种合并同名组织（不可行佐证：合并后物种混杂，且叶/根/茎仍不足以支撑评估）
    cross = {
        "叶（棉花叶片+拟南芥叶+水稻叶两类）": ("叶片", "叶", "叶（开花前植株）", "叶（10 日龄幼苗）"),
        "根（拟南芥+水稻）": ("根",),
        "茎（拟南芥+水稻）": ("茎",),
    }
    for label, keys in cross.items():
        rs = [r for r in master if r["组织(细口径)"] in keys]
        b2.append(["组织(跨物种合并,不可行佐证)", label, "多物种", len(rs), tier(len(rs)),
                   "；".join("%s(%s)" % (r["sample_id"], r["species"]) for r in rs)])
    wcsv(os.path.join(HERE, "图1_B2_单元样本量.csv"), b2_h, b2)

    # ---------------- 矩阵与支持分布（中间文件） ----------------
    for sp in SPECIES:
        rows = [r for r in master if r["species"] == sp]
        samples = [r["sample_id"] for r in rows]
        ids, M, nsup = load_matrix(sp, samples)
        keep = nsup >= 2
        header = ["序列编号"] + samples
        out_rows = [[ids[i]] + ["1" if M[i, j] else "0" for j in range(len(samples))]
                    for i in np.nonzero(keep)[0]]
        det_gzip_csv(os.path.join(MID, "矩阵_%s_支持≥2.csv.gz" % sp), header, out_rows)
        hist = Counter(nsup.tolist())
        wcsv(os.path.join(MID, "位点支持分布_%s.csv" % sp),
             ["支持样本数", "位点数"], [["%d" % k, hist[k]] for k in sorted(hist)])
        checks.append("[%s] 位点总数=%d（=表3行数） 支持≥2=%d 支持≥3=%d" % (
            sp, M.shape[0], int((nsup >= 2).sum()), int((nsup >= 3).sum())))
        del ids, M, nsup, out_rows

    # ---------------- B1 方差分解 ----------------
    b1_h = ["物种", "位点过滤", "成分", "df", "均值占比", "中位数占比", "Q25", "Q75",
            "P值/备注", "纳入位点数"]
    b1 = []
    for sp in ("TAIR10", "Rice"):
        b1.extend(variance_partition(sp, [r for r in master if r["species"] == sp]))
    b1.append(["Gh/Ga/Gr/F1", "—", "不适用", "—", "—", "—", "—", "—",
               "每材料仅 2 样本：组织与重复不可分离（棉花 8 样本均为叶片，组织内无重复结构）",
               "—"])
    wcsv(os.path.join(HERE, "图1_B1_方差分解.csv"), b1_h, b1)

    # ---------------- B3 Jaccard + PCA ----------------
    b3_h = ["物种", "样本对类别", "对数", "Jaccard中位数", "Q25", "Q75", "最小", "最大", "口径"]
    b3 = []
    pca_h = ["物种", "主成分", "方差占比%", "累计%"]
    pca_all = []
    for sp in SPECIES:
        rows, pca_rows = jaccard_pca(sp, [r for r in master if r["species"] == sp], checks)
        b3.extend(rows)
        pca_all.extend(pca_rows)
    wcsv(os.path.join(HERE, "图1_B3_重复一致性.csv"), b3_h, b3)
    wcsv(os.path.join(MID, "PCA_方差占比.csv"), pca_h, pca_all)

    with open(os.path.join(MID, "B区_内部校验.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(checks) + "\n")
    print("[OK] B1/B2/B3 写出；校验：")
    print("\n".join(checks))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
