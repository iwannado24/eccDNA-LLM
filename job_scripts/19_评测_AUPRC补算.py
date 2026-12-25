#!/usr/bin/env python3
"""
19_评测_AUPRC补算.py —— 在既有 test_probs_rf/test_y 上离线补算 PR-AUC（Average Precision）
用途：全项目此前只报 AUROC；本脚本不重跑模型、不改任何旧产物，只新增 auprc_e09/ 汇总。
口径：
  * 概率 = 各目录 test_probs_rf.npy（RF 500 树主口径；lr 口径如需另跑 --prob-suffix）
  * AUPRC = average_precision（与 sklearn average_precision_score 等价的台阶实现，纯 numpy，mergesort 稳定排序）
  * 一致性自校：同目录复算 AUROC（Mann-Whitney 法）与 results.txt/auc.txt 中的 AUC 对照（容差 2e-3）
确定性：无任何随机源；同参数重复运行输出逐字节一致（冒烟已验证）。
用法：
  python3 19_评测_AUPRC补算.py --roots arab_variety,cotton_union_strict --out $ECCDNA_ROOT/05_results/auprc_e09
  python3 19_评测_AUPRC补算.py --manifest-only ...   # 只产清单不算数
"""
import argparse, glob, os, re, sys

import numpy as np

AUC_REF_PATTERNS = ["results.txt", "auc.txt"]
PROB_CANDIDATES = ["test_probs_rf.npy", "test_cnn_probs.npy", "test_deepbind_probs.npy",  # 各模型概率文件命名（同一模型目录内按序探测；LLM=RF 主口径，基线各自专属命名）
                   "test_4merlr_probs.npy"]
POOL_TESTS = ("Cotton4", "GaGrPool", "GaGrF1Pool")  # 池级迁移对（测试侧＝合并测试池）与「概率按数据集 fasta 行序（全部正样本在前）」的模型：借到的兄弟 test_y.npy 是各成员逐个按 [正,负] 拼接，样本数相同而行序不同 ⇒ 须改用 fasta 行序标签（同 26 号）
FASTA_ORDER_MODELS = ("cnn", "deepbind", "4merlr")


def find_prob(model_dir):
    for name in PROB_CANDIDATES:
        f = os.path.join(model_dir, name)
        if os.path.isfile(f):
            return f
    for f in sorted(glob.glob(os.path.join(model_dir, "test_cnn_probs_*.npy"))):
        return f
    return None


FLAT_MODEL = {"plantcad_l32": "plantcaduceus", "lengrad_plantcad": "plantcaduceus",  # 扁平结构根（root/<数据集>/ 直接放概率文件，无模型子层）→ 模型归属
              "plantcad_l20": "plantcaduceus", "4merlr_eval": "4merlr",
              "4merlr_eval_tolfix": "4merlr"}  # 4merlr_eval_tolfix：收敛修正重跑（--roots 可直接给）


def build_y_index(base_roots):
    """全根扫描：数据集名 → test_y.npy 候选列表（root 字典序，确定性）。
    依据：同一数据集各模型共用同一 test 切分（图5 口径，对角线自校已证）。"""
    idx = {}
    for base in base_roots:
        for f in sorted(glob.glob(os.path.join(base, "*", "*", "test_y.npy")) +
                        glob.glob(os.path.join(base, "*", "test_y.npy"))):
            parts = os.path.relpath(f, base).split(os.sep)
            ds = parts[0]  # 两层 [ds,model,file] 与扁平 [ds,file] 的数据集层都是首段
            if f not in idx.setdefault(ds, []):
                idx[ds].append(f)
    return idx


Y_INDEX = {}


def y_candidates(model_dir, dataset_dir):
    """有序候选：本目录 → 同数据集兄弟目录（含扁平） → 跨根同名数据集索引。"""
    out = []
    f = os.path.join(model_dir, "test_y.npy")
    if os.path.isfile(f):
        out.append((f, ""))
    for cand in sorted(glob.glob(os.path.join(dataset_dir, "*", "test_y.npy")) +
                       glob.glob(os.path.join(dataset_dir, "test_y.npy"))):
        if os.path.isfile(cand) and cand != f:
            out.append((cand, "Y_BORROWED:" + os.path.basename(os.path.dirname(cand))))
    ds = os.path.basename(dataset_dir)
    for cand in Y_INDEX.get(ds, []):
        if cand != f:
            root = os.path.basename(os.path.dirname(os.path.dirname(cand)))
            out.append((cand, "Y_XROOT:" + root))
    return out


def fasta_order_labels(y_pool):
    """池级 fasta 行序标签：[1]*n_pos + [0]*n_neg（n_pos＝池内正样本总数，取自拼接 y）。"""
    n_pos = int((y_pool == 1).sum())
    return np.concatenate([np.ones(n_pos, dtype=np.int64), np.zeros(len(y_pool) - n_pos, dtype=np.int64)])


def load_p_and_y(prob_file, model_dir, dataset_dir, pool_fa=False):
    """读概率与 y：按候选序取第一个 长度相等 且标签∈{0,1} 的 y。返回 (p,y,note) 或错误标记。
    pool_fa=True（池级 fasta 行序概率）时把借到的拼接 y 转成 fasta 行序标签。"""
    p = np.load(prob_file, allow_pickle=False).ravel().astype(np.float64)
    for yf, note in y_candidates(model_dir, dataset_dir):
        try:
            y = np.load(yf, allow_pickle=False).ravel().astype(np.int64)
        except Exception:  # noqa: BLE001
            continue
        if len(y) == len(p) and len(y) > 0 and set(np.unique(y)).issubset({0, 1}):
            if pool_fa:
                y = fasta_order_labels(y)
                note = (note + ";" if note else "") + "POOL_FASTA_ORDER"
            return p, y, (note + "@" + os.path.basename(yf)) if note else ""
    return p, None, ""


def auroc_np(y, p):
    """Mann-Whitney AUROC，ties 取平均秩，纯 numpy 确定性实现。"""
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    n_pos = int((y == 1).sum()); n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), dtype=np.float64)
    sp = p[order]
    i = 0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0  # 1-based 平均秩
        i = j + 1
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def ap_np(y, p):
    """Average Precision（sklearn average_precision_score 等价）：按并列阈值分组后作阶梯积分。"""
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    n_pos = float((y == 1).sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-p, kind="mergesort")  # 降序、并列保持稳定
    y_sorted = y[order]
    p_sorted = p[order]
    tp_cum = np.cumsum(y_sorted)
    fp_cum = np.cumsum(1 - y_sorted)
    ends = np.concatenate([np.flatnonzero(np.diff(p_sorted) != 0), [len(p_sorted) - 1]])  # 各并列组末位
    tp = tp_cum[ends].astype(np.float64)
    fp = fp_cum[ends].astype(np.float64)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / n_pos
    d_recall = np.diff(np.concatenate([[0.0], recall]))
    return float((precision * d_recall).sum())


def read_auc_ref(d):
    """从 results.txt / auc.txt 抓第一个 AUC 数值（RF 口径优先行序按文件原序）。"""
    for pat in AUC_REF_PATTERNS:
        f = os.path.join(d, pat)
        if not os.path.isfile(f):
            continue
        try:
            txt = open(f, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        for line in txt.splitlines():
            if re.search(r"RF\s*:?\s*AUC", line) or line.startswith("AUC"):
                m = re.search(r"AUC[=:\s]+([01]?\.\d+)", line)
                if m:
                    return float(m.group(1)), os.path.basename(f)
        m = re.search(r"AUC[=:\s]+([01]?\.\d+)", txt)
        if m:
            return float(m.group(1)), os.path.basename(f)
    return float("nan"), ""


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--roots", required=True, help="逗号分隔的 05_results 子目录名")
    _RES = os.path.join(os.environ.get("ECCDNA_ROOT", "."), "05_results")
    ap_.add_argument("--results-base", default=_RES,
                     help="结果根（05_results；默认取环境变量 ECCDNA_ROOT）")
    ap_.add_argument("--out", default=os.path.join(_RES, "auprc_e09"))
    ap_.add_argument("--prob-suffix", default="test_probs_rf.npy")
    ap_.add_argument("--limit", type=int, default=0, help=">0 时仅处理前 N 个目录（冒烟用）")
    ap_.add_argument("--manifest-only", action="store_true")
    args = ap_.parse_args()

    roots_in = [r.strip() for r in args.roots.split(",") if r.strip()]
    global Y_INDEX
    Y_INDEX = build_y_index([os.path.join(args.results_base, r) for r in roots_in])

    rows = []
    for root in roots_in:
        base = os.path.join(args.results_base, root)
        if not os.path.isdir(base):
            print(f"[WARN] 根不存在：{base}", file=sys.stderr)
            continue
        pat = os.path.join(base, "*", "*")
        for model_dir in sorted(d for d in glob.glob(pat) if os.path.isdir(d)):
            dataset_dir = os.path.dirname(model_dir)
            dataset = os.path.basename(dataset_dir)
            model = os.path.basename(model_dir)
            pool_fa = dataset.split("-2-")[-1] in POOL_TESTS and model in FASTA_ORDER_MODELS
            pf = find_prob(model_dir)
            if pf is None:
                continue  # 无概率文件的目录（仅日志/中间件）直接跳过
            y_note = ""
            if args.manifest_only:
                rows.append((root, dataset, model, 0, 0, "MANIFEST", "", "", ""))
                continue
            try:
                p, y, ysrc = load_p_and_y(pf, model_dir, dataset_dir, pool_fa)
            except Exception as e:  # noqa: BLE001
                rows.append((root, dataset, model, -1, -1, f"LOAD_ERR:{type(e).__name__}", "", "", ""))
                continue
            if y is None:
                rows.append((root, dataset, model, len(p), -1, "NO_MATCHED_Y", "", "", ""))
                continue
            y_note = ysrc
            auprc = ap_np(y, p)
            auroc = auroc_np(y, p)
            auc_ref, auc_src = read_auc_ref(model_dir)
            match = ""
            if auc_ref == auc_ref:  # 非 nan
                match = "OK" if abs(auroc - auc_ref) <= 2e-3 else f"MISMATCH({auroc:.4f}vs{auc_ref:.4f})"
            tail = ";".join(x for x in (f"{match}@{auc_src}" if match else "", y_note) if x)
            rows.append((root, dataset, model, len(y), int((y == 1).sum()),
                         f"{auprc:.6f}", f"{auroc:.6f}", f"{auc_ref:.4f}" if auc_ref == auc_ref else "",
                         tail))

        if root in FLAT_MODEL:  # 扁平根扫描：root/<ds>/{prob}（模型按根名归属）
            model = FLAT_MODEL[root]
            for ds_dir in sorted(d for d in glob.glob(os.path.join(base, "*")) if os.path.isdir(d)):
                dataset = os.path.basename(ds_dir)
                pf = find_prob(ds_dir)
                if pf is None:
                    continue
                try:
                    p_, y_, ysrc_ = load_p_and_y(pf, ds_dir, ds_dir)
                except Exception as e:  # noqa: BLE001
                    rows.append((root, dataset, model, -1, -1, f"LOAD_ERR:{type(e).__name__}", "", "", ""))
                    continue
                if y_ is None:
                    rows.append((root, dataset, model, len(p_), -1, "NO_MATCHED_Y", "", "", ""))
                    continue
                y_note = ysrc_
                auprc_ = ap_np(y_, p_)
                auroc_ = auroc_np(y_, p_)
                auc_ref_, auc_src_ = read_auc_ref(ds_dir)
                match_ = ""
                if auc_ref_ == auc_ref_:
                    match_ = "OK" if abs(auroc_ - auc_ref_) <= 2e-3 else f"MISMATCH({auroc_:.4f}vs{auc_ref_:.4f})"
                tail_ = ";".join(x for x in (f"{match_}@{auc_src_}" if match_ else "", "FLAT", y_note) if x)
                rows.append((root, dataset, model, len(y_), int((y_ == 1).sum()),
                             f"{auprc_:.6f}", f"{auroc_:.6f}",
                             f"{auc_ref_:.4f}" if auc_ref_ == auc_ref_ else "", tail_))

    if args.limit > 0:
        rows = rows[: args.limit]

    os.makedirs(args.out, exist_ok=True)
    tag = "manifest" if args.manifest_only else "summary"
    out_tsv = os.path.join(args.out, f"auprc_{tag}.tsv")
    with open(out_tsv, "w", encoding="utf-8", newline="\n") as f:
        f.write("root\tdataset\tmodel\tn_test\tn_pos\tauprc\tauroc_recalc\tauc_ref\tref_check\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")
    n_ok = sum(1 for r in rows if r[5] not in ("MANIFEST",) and not r[5].startswith(("MISS", "LOAD_ERR", "BAD_Y")))
    print(f"[DONE] dirs={len(rows)} computed={n_ok} -> {out_tsv}")


if __name__ == "__main__":
    main()
