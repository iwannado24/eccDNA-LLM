#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""【金标准 29】评测_联合遮蔽交互项 —— 图6 F6-E07（F6-E05 的盲区补充）。

转正：2026-11-13，用户批准；来源 `待定/perturb_joint_mask_20261113.py`（md5 154549f8）。
转正版与待定冒烟版功能体逐字一致（--round-decimals 修正在冒烟阶段完成并复验）：
  Gh/dnabert2、Gh/caduceus、At/dnabert2、At/caduceus 四格两跑 md5 全一致；
  基线段 cnn/deepbind/4merlr 两跑一致 + native 闸零差。

科学问题：图6 的单窗遮蔽是**边际扰动**（每次只移一个 20 bp 窗），对"各窗位作用可加而
分散"与"作用集中在断点局部、但被均值池化稀释或存在窗位间交互"两类情形给出相同的平坦
曲线。本脚本用**联合遮蔽**直接检验后者：在断点区设坐标对齐的三臂，并用同长度远端臂扣除
"掩蔽碱基数加倍"本身的非特异性效应。

七臂（0-based half-open，断点位于 L//2=256）：
    native  —           参照
    L       [192,256)   断点左 64 bp
    R       [256,320)   断点右 64 bp
    B       [192,320)   **L∪R**（128 bp，非另取窗口）
    FL      [0,64)      远端左 64 bp
    FR      [448,512)   远端右 64 bp
    FB      [0,64)∪[448,512)   FL∪FR

指标（全部**有符号**；取绝对值会使 I 在数学上不成立）：
    Δp_臂      = p_臂 − p_native
    I          = Δp_B − (Δp_L + Δp_R)            断点区交互
    I_far      = Δp_FB − (Δp_FL + Δp_FR)         远端同长度对照
    I_excess   = I − I_far                       主报项
    I_rel      = I ÷ mean(|Δp_L|, |Δp_R|)        相对交互
    v          = e_B − e_L − e_R + e_native      嵌入侧（仅四大模型），报 ‖v‖、‖v_far‖

判读：I_excess **显著偏离 0（双向）** ⇒ 断点区存在超额非可加性（依据集中在局部、被单窗扰动/
      池化掩盖）；≈0 ⇒ 该口径下未检出交互，正文维持"未检出单窗边际位置集中"。
      符号只区分类型：I>0 次可加（两段冗余，遮任一侧即已破坏信号）；I<0 超可加（两段协同，
      须同时在位）。两种都属"依据在断点"，不得只把 >0 当作阳性。
护栏：mean(|Δp_L|,|Δp_R|) < 1e-3 的格记「无信号、不可判读」，**不得**记为"无交互"。

用法（与金标准 18 号同构，两段独立运行）：
  --segment baseline   CNN / DeepBind / 4merLR（纯 CPU；env: cnn）
  --segment llm        Caduceus-Ph / DNABERT-2 / NT-v2 / PlantCaduceus（GPU）

  python 本脚本 --segment baseline --species Gh --model cnn --n 20 --out /tmp/smoke
  HF_ENDPOINT=https://hf-mirror.com PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python 本脚本 --segment llm --species Gh --model dnabert2 --n 20 --out /tmp/smoke

复现判据（CLAUDE.md）：同参数两跑 → joint_mask_profile.json 逐字节一致（md5 相同）。
  JSON 不含时间戳；随机性仅采样/bootstrap/置换，均走显式 random.Random(seed)；禁 hash()。

复现性说明（2026-11-13 冒烟实测）：概率侧指标天然逐位可复现（RF 概率＝投票数/500，
为 1/500 的整数倍）；但 Caduceus-Ph 的 mamba 选择性扫描核在 CUDA 上存在末位浮点
非确定性，两次运行的同一条序列嵌入可差 ~1e-8，导致由其导出的 ‖v‖、‖v_far‖ 末位漂移。
故落盘前对所有浮点数统一取 --round-decimals 位小数（默认 6），并在 meta 记录该值。
该取整精度远高于任何可解释差异（本实验关心的效应量为 1e-3 以上），不掩盖真实信号。

口径对齐：采样（--seed 42）、数据集映射、native 闸、RF 参数（500 树/rs=42）与金标准
18 号逐字一致，故六物种子集与 F6-E05 完全相同（脚本内置指纹比对闸）。
BH-FDR 校正跨 42 格进行，在汇总阶段完成（本脚本只出逐格原始 p）。
"""

import argparse
import hashlib
import importlib.util
import json
import os
import random
import sys

import numpy as np

# ============================================================
# 0. 路径与协议常量（与金标准 18_评测_扰动分析.py 逐字一致）
# ============================================================
_WORK = os.path.join(os.environ.get("ECCDNA_ROOT", "."))
DS_ROOT = os.path.join(_WORK, "04_datasets")
RES = os.path.join(_WORK, "05_results")
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))   # 仓库根：09_评测_CNN基线_v2 / 09_评测_DeepBind基线_v2 / 09_评测_4merLR基线
OUT_ROOT_DEFAULT = RES + "/fig6_jointmask"
PRIOR_ROOT = RES + "/fig6_perturb"      # F6-E05 既有 42 件，用于子集指纹比对

SPECIES_DS = {
    "At": "At_union_512_N_S_D250",
    "Gh": "Gh_union_512_N_S",
    "Ga": "Ga_union_512_N_S",
    "Gr": "Gr_union_512_N_S",
    "F1": "F1_union_512_N_S",
    "Rice": "Rice_union_512_N_S_D2000",
}

LLM_HF = {
    # 论文实跑用本地快照 commit b0477522ac5d044ad03578aa724ec8e4bdbd405b；发布版默认用 HF 仓库 id，
    # 可用环境变量 ECCDNA_CADUCEUS_MODEL 指向本地快照目录（或 "repo@revision"）
    "caduceus": os.environ.get("ECCDNA_CADUCEUS_MODEL",
                               "kuleshov-group/caduceus-ph_seqlen-131k_d_model-256_n_layer-16"),
    "dnabert2": "zhihan1996/DNABERT-2-117M",
    "ntv2": "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species",
    "plantcaduceus": "kuleshov-group/PlantCaduceus_l32",
}
LLM_KIND_CFG = {
    "dnabert2": dict(model_cls="AutoModel", pad6=False, max_len=512, force_attn_dropout=True,
                     no_attn_mask=False),
    "ntv2": dict(model_cls="AutoModelForMaskedLM", pad6=True, max_len=None, force_attn_dropout=False,
                 no_attn_mask=False),
    "caduceus": dict(model_cls="AutoModelForMaskedLM", pad6=False, max_len=None, force_attn_dropout=False,
                     no_attn_mask=True),
    "plantcaduceus": dict(model_cls="AutoModelForMaskedLM", pad6=False, max_len=None,
                          force_attn_dropout=False, no_attn_mask=True),
}

BASELINE_MODELS = ("cnn", "deepbind", "4merlr")

# ---- 七臂定义（相对断点 L//2；L 固定 512）----
ARM_HALF = 64
def arms_for(L):
    mid = L // 2
    return {
        "native": [],
        "L": [(mid - ARM_HALF, mid)],
        "R": [(mid, mid + ARM_HALF)],
        "B": [(mid - ARM_HALF, mid + ARM_HALF)],          # 恒等于 L∪R
        "FL": [(0, ARM_HALF)],
        "FR": [(L - ARM_HALF, L)],
        "FB": [(0, ARM_HALF), (L - ARM_HALF, L)],         # 恒等于 FL∪FR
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


def stored_probs(sp, ds, model):
    if model == "cnn":
        return "%s/v2_rerun/%s/cnn/test_cnn_probs.npy" % (RES, ds)
    if model == "deepbind":
        return "%s/v2_rerun/%s/deepbind/test_deepbind_probs.npy" % (RES, ds)
    if model == "4merlr":
        return "%s/4merlr_eval/%s/test_4merlr_probs.npy" % (RES, ds)
    return kind_root(sp, model, ds) + "/test_probs_rf.npy"


def ckpt_path(sp, ds, model):
    if model == "cnn":
        return "%s/v2_rerun/%s/cnn/best_cnn_model.pth" % (RES, ds)
    if model == "deepbind":
        return "%s/v2_rerun/%s/deepbind/best_deepbind_model.pth" % (RES, ds)
    if model == "4merlr":
        return "%s/4merlr_eval/%s/best_logreg_model.pkl" % (RES, ds)
    raise ValueError(model)


# ============================================================
# 1. 公共：读样本 / 抽样 / 掩蔽 / 统计
# ============================================================
def read_positives(test_dir):
    import Bio.SeqIO as SeqIO
    ids, seqs, skipped = [], [], 0
    for r in SeqIO.parse(os.path.join(test_dir, "positive.fa"), "fasta"):
        s = str(r.seq).upper()
        if "N" in s:
            skipped += 1
            continue
        ids.append(r.id)
        seqs.append(s)
    assert seqs and skipped == 0, "positive.fa 含 N %d 条（应=0）" % skipped
    L = len(seqs[0])
    assert all(len(s) == L for s in seqs), "正样本长度不齐"
    return ids, seqs, L


def choose_subset(n_seq, n, seed):
    rng = random.Random(seed)
    return rng.sample(range(n_seq), min(n, n_seq))


def md5_bytes(b):
    return hashlib.md5(b).hexdigest()


def mask_segments(seq, segs):
    """多段联合掩蔽（段间不重叠，坐标逐个断言）。"""
    out = list(seq)
    for (s, e) in segs:
        for i in range(s, e):
            out[i] = "N"
    return "".join(out)


def assert_arms(L):
    """坐标断言：B 必须恰为 L∪R，FB 必须恰为 FL∪FR，单臂严格等长。"""
    a = arms_for(L)
    mid = L // 2
    def idx(segs):
        return set(i for (s, e) in segs for i in range(s, e))
    for nm in ("L", "R", "FL", "FR"):
        assert len(idx(a[nm])) == ARM_HALF, "%s 长度应=%d" % (nm, ARM_HALF)
    assert len(idx(a["B"])) == 2 * ARM_HALF and idx(a["B"]) == idx(a["L"]) | idx(a["R"]), "B 须为 L∪R"
    assert not (idx(a["L"]) & idx(a["R"])), "L∩R 须为空"
    assert len(idx(a["FB"])) == 2 * ARM_HALF and idx(a["FB"]) == idx(a["FL"]) | idx(a["FR"]), "FB 须为 FL∪FR"
    assert not (idx(a["FL"]) & idx(a["FR"])), "FL∩FR 须为空"
    assert not (idx(a["FB"]) & idx(a["B"])), "远端臂不得与断点臂重叠"
    assert min(idx(a["FB"])) == 0 and max(idx(a["FB"])) == L - 1, "远端臂须贴齐序列两端"
    return a


def boot_ci(x, n_boot, seed):
    """bootstrap 95% CI（对样本重采样）。"""
    rng = np.random.RandomState(seed)
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    means = np.empty(n_boot)
    for i in range(n_boot):
        means[i] = x[rng.randint(0, n, n)].mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def signflip_p(x, n_perm, seed):
    """符号翻转置换检验：H0 为均值=0。返回双侧 p。"""
    rng = np.random.RandomState(seed)
    x = np.asarray(x, dtype=np.float64)
    obs = abs(x.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(x)))
    perm = np.abs((signs * x).mean(axis=1))
    return float((np.sum(perm >= obs - 1e-15) + 1) / (n_perm + 1))


def round_floats(o, nd):
    """落盘前统一取 nd 位小数（见头注"复现性说明"）。"""
    if isinstance(o, dict):
        return {k: round_floats(v, nd) for k, v in o.items()}
    if isinstance(o, list):
        return [round_floats(v, nd) for v in o]
    if isinstance(o, float):
        return round(o, nd)
    return o


def cell_stats(x, n_boot, n_perm, seed):
    lo, hi = boot_ci(x, n_boot, seed)
    return {"mean": float(np.mean(x)), "ci95": [lo, hi], "p_signflip": signflip_p(x, n_perm, seed),
            "frac_negative": float(np.mean(np.asarray(x) < 0)),
            "frac_positive": float(np.mean(np.asarray(x) > 0))}


# ============================================================
# 2. 基线段：CNN / DeepBind / 4merLR（纯 CPU）
# ============================================================
def load_script_module(fname, name):
    p = os.path.join(SCRIPTS_DIR, fname)
    assert os.path.exists(p), "基线脚本缺失：%s" % p
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def forward_probs_torch(net, X, batch=256):
    import torch
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(X[i:i + batch]).float()
            out.append(net(xb).cpu().numpy().astype(np.float64))
    return np.concatenate(out)


def build_baseline_scorer(args, L):
    import torch
    torch.set_num_threads(min(8, os.cpu_count() or 8))
    ds = SPECIES_DS[args.species]

    if args.model in ("cnn", "deepbind"):
        mod = load_script_module(
            "09_评测_CNN基线_v2.py" if args.model == "cnn" else "09_评测_DeepBind基线_v2.py",
            "fig6j_" + args.model)
        net = mod.SimpleCNN() if args.model == "cnn" else mod.DeepBind()
        state = torch.load(ckpt_path(args.species, ds, args.model), map_location="cpu")
        net.load_state_dict(state)
        net.eval()

        def probs_of(seq_list):
            X = np.stack([mod.one_hot_encode(s, L) for s in seq_list])
            return forward_probs_torch(net, X)
        return probs_of, None

    import pickle
    mod = load_script_module("09_评测_4merLR基线.py", "fig6j_4merlr")
    cmap, kidx, canon = mod.build_canonical(4)
    with open(ckpt_path(args.species, ds, "4merlr"), "rb") as f:
        lr = pickle.load(f)

    def probs_of(seq_list):
        X = np.stack([mod.kmer_freq(s, cmap, kidx, len(canon), 4) for s in seq_list])
        return lr.predict_proba(X)[:, 1].astype(np.float64)
    return probs_of, None


# ============================================================
# 3. LLM 段：四大模型（GPU），嵌入协议与金标准 10 号逐字一致
# ============================================================
def build_llm_scorer(args, L):
    import torch
    from transformers import AutoConfig, AutoModel, AutoModelForMaskedLM, AutoTokenizer
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    cfg = LLM_KIND_CFG[args.model]
    print("加载模型: %s" % LLM_HF[args.model])
    config = AutoConfig.from_pretrained(LLM_HF[args.model], trust_remote_code=True)
    if cfg["force_attn_dropout"]:
        config.attention_probs_dropout_prob = 0.1
    tokenizer = AutoTokenizer.from_pretrained(LLM_HF[args.model], trust_remote_code=True)
    cls = AutoModel if cfg["model_cls"] == "AutoModel" else AutoModelForMaskedLM
    model = cls.from_pretrained(LLM_HF[args.model], config=config, trust_remote_code=True)
    if torch.cuda.is_available():
        model = model.cuda()
    model.eval()
    device = next(model.parameters()).device

    def embed(seq_list):
        sl = list(seq_list)
        if cfg["pad6"]:
            sl = [s + "N" * ((6 - len(s) % 6) % 6) for s in sl]
        outs = []
        for i in range(0, len(sl), args.batch):
            batch = sl[i:i + args.batch]
            kw = dict(return_tensors="pt", padding=True, truncation=True)
            if cfg["max_len"]:
                kw["max_length"] = cfg["max_len"]
            inp = tokenizer(batch, **kw)
            ids_t = inp["input_ids"].to(device)
            attn = inp.get("attention_mask", (ids_t != tokenizer.pad_token_id).long()).to(device)
            m_kw = {"output_hidden_states": True}
            if not cfg["no_attn_mask"]:
                m_kw["attention_mask"] = attn
            with torch.no_grad():
                out = model(ids_t, **m_kw)
            hs = out.hidden_states[-1] if getattr(out, "hidden_states", None) else out[0]
            mask = attn.unsqueeze(-1).float()
            emb = (hs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            outs.append(emb.cpu().float().numpy())
        return np.vstack(outs)

    return embed


# ============================================================
# 4. 主流程
# ============================================================
def run(args, ids, seqs, L, idx, chosen_fp):
    ds = SPECIES_DS[args.species]
    arms = assert_arms(L)
    chosen = [seqs[i] for i in idx]

    # ---- native 闸（与 18 号同构）----
    if args.segment == "baseline":
        probs_of, _ = build_baseline_scorer(args, L)
        p_nat = probs_of(chosen)
        ref = np.load(stored_probs(args.species, ds, args.model))[idx]
        maxdiff = float(np.max(np.abs(p_nat - ref)))
        r = float(np.corrcoef(p_nat, ref)[0, 1])
        print("  [校验] native vs 留存 probs 最大差 = %.3e（闸 1e-2）；Pearson r = %.6f（闸 0.9999）"
              % (maxdiff, r))
        if maxdiff > 1e-2 or r <= 0.9999:
            raise SystemExit("native 概率与留存件不符——行对位或口径有误，停")
        native_info = {"prob_mean": float(p_nat.mean()), "match_ref_maxdiff": maxdiff,
                       "match_ref_r": r}
    else:
        from sklearn.ensemble import RandomForestClassifier
        embed = build_llm_scorer(args, L)
        root = kind_root(args.species, args.model, ds)
        E_nat = embed(chosen)
        E_ref = np.load(os.path.join(root, "test_emb.npy"))[idx]
        emb_maxdiff = float(np.max(np.abs(E_nat - E_ref)))
        print("  [报告] native 嵌入 vs 留存 test_emb 最大差 = %.3e（仅报告）" % emb_maxdiff)

        Xtr = np.load(os.path.join(root, "train_emb.npy"))
        ytr = np.load(os.path.join(root, "train_y.npy"))
        Xte_ref = np.load(os.path.join(root, "test_emb.npy"))
        rf = RandomForestClassifier(n_estimators=500, random_state=42, n_jobs=args.rf_jobs)
        rf.fit(Xtr, ytr)
        rf_maxdiff = float(np.max(np.abs(rf.predict_proba(Xte_ref[idx])[:, 1]
                                         - np.load(os.path.join(root, "test_probs_rf.npy"))[idx])))
        print("  [校验] RF(disk emb) vs 留存 test_probs_rf 最大差 = %.3e（闸 1e-9）" % rf_maxdiff)
        if rf_maxdiff > 1e-9:
            raise SystemExit("RF 概率未复现留存件——嵌入目录指向或 RF 口径有误，停")
        p_nat = rf.predict_proba(E_nat)[:, 1].astype(np.float64)
        native_info = {"prob_mean": float(p_nat.mean()), "emb_match_ref_maxdiff": emb_maxdiff,
                       "rf_ref_maxdiff": rf_maxdiff}

    # ---- 七臂前向 ----
    rec = {}
    for arm, segs in arms.items():
        seq_list = [mask_segments(q, segs) for q in chosen] if segs else list(chosen)
        if args.segment == "baseline":
            p = probs_of(seq_list)
            rec[arm] = {"p": p}
        else:
            E = embed(seq_list)
            rec[arm] = {"p": rf.predict_proba(E)[:, 1].astype(np.float64), "E": E}
        print("  arm=%-6s 段=%s  p_mean=%.5f" % (arm, segs, rec[arm]["p"].mean()))

    # ---- 交互项 ----
    dp = {a: rec[a]["p"] - p_nat for a in arms}
    I = dp["B"] - (dp["L"] + dp["R"])
    I_far = dp["FB"] - (dp["FL"] + dp["FR"])
    I_excess = I - I_far
    denom = np.mean(np.stack([np.abs(dp["L"]), np.abs(dp["R"])]), axis=0)
    sig = float(np.mean(denom))
    guard = sig < 1e-3
    I_rel = I / np.where(denom < 1e-12, np.nan, denom)

    stats = {
        "I": cell_stats(I, args.n_boot, args.n_perm, args.seed),
        "I_far": cell_stats(I_far, args.n_boot, args.n_perm, args.seed),
        "I_excess": cell_stats(I_excess, args.n_boot, args.n_perm, args.seed),
        "signal_strength": sig,
        "status": "无信号、不可判读" if guard else "可判读",
        "dp_mean": {a: float(dp[a].mean()) for a in arms},
        "abs_dp_mean": {a: float(np.abs(dp[a]).mean()) for a in arms},
    }
    if not guard:
        stats["I_rel_mean"] = float(np.nanmean(I_rel))
    else:
        stats["I_rel_mean"] = None

    emb_info = None
    if args.segment == "llm":
        v = rec["B"]["E"] - rec["L"]["E"] - rec["R"]["E"] + rec["native"]["E"]
        v_far = rec["FB"]["E"] - rec["FL"]["E"] - rec["FR"]["E"] + rec["native"]["E"]
        emb_info = {"norm_v_mean": float(np.linalg.norm(v, axis=1).mean()),
                    "norm_v_far_mean": float(np.linalg.norm(v_far, axis=1).mean())}

    print("  信号强度 %.3e | I=%.5f [%.5f,%.5f] p=%.4g | I_far=%.5f | I_excess=%.5f p=%.4g | %s"
          % (sig, stats["I"]["mean"], stats["I"]["ci95"][0], stats["I"]["ci95"][1],
             stats["I"]["p_signflip"], stats["I_far"]["mean"],
             stats["I_excess"]["mean"], stats["I_excess"]["p_signflip"], stats["status"]))

    meta = {
        "species": args.species, "dataset": ds, "model": args.model, "segment": args.segment,
        "seed": args.seed, "n_seq": len(idx), "L": L, "breakpoint_pos": L // 2,
        "arm_half": ARM_HALF,
        "arms": {k: [list(s) for s in v] for k, v in arms.items()},
        "chosen_idx": idx, "chosen_seqs_fingerprint": chosen_fp,
        "n_boot": args.n_boot, "n_perm": args.n_perm,
        "python": "%d.%d.%d" % sys.version_info[:3],
    }
    if args.segment == "llm":
        import torch
        import transformers
        meta.update({"torch": torch.__version__, "transformers": transformers.__version__,
                     "batch": args.batch, "rf_jobs": args.rf_jobs,
                     "rf": "RF(500, random_state=42)"})
    return {"meta": meta, "native": native_info, "stats": stats, "emb": emb_info}


def load_prior(args):
    """读 F6-E05 既有件，返回 (chosen_idx, fingerprint)；不存在返回 (None, None)。"""
    p = os.path.join(PRIOR_ROOT, args.species, args.model, "perturb_profile.json")
    if not os.path.exists(p):
        print("  [提示] 未找到 F6-E05 既有件，跳过指纹比对：%s" % p)
        return None, None
    prior = json.load(open(p))
    meta = prior.get("meta", {})
    return meta.get("chosen_idx"), meta.get("chosen_seqs_fingerprint")


def check_prior_fp(args, idx, prior_idx, prior_fp, chosen_fp):
    """与 F6-E05 比对：同 n 时严格相等；派生自父集时记录派生关系；其余仅提示。"""
    if prior_fp is None:
        return
    if args.subset_from_prior:
        assert set(idx).issubset(set(prior_idx)), "派生索引必须落在 F6-E05 子集内"
        print("  [校验] 子集派生自 F6-E05 父集：父指纹 %s（本次前 %d 条，指纹 %s）"
              % (prior_fp, len(idx), chosen_fp))
        return
    if len(prior_idx) == len(idx):
        print("  [校验] 子集指纹 vs F6-E05：%s（本次 %s）" % (prior_fp, chosen_fp))
        if prior_fp != chosen_fp:
            raise SystemExit("子集指纹与 F6-E05 不一致——采样口径漂移，停")
        return
    print("  [提示] n 与 F6-E05 不同（本次 %d vs 既往 %d），跳过严格比对；"
          "如需逐样本对齐请加 --subset-from-prior" % (len(idx), len(prior_idx)))


def main():
    global SCRIPTS_DIR, DS_ROOT, RES, OUT_ROOT_DEFAULT, PRIOR_ROOT
    ap = argparse.ArgumentParser(description="图6 联合遮蔽交互项（F6-E06）")
    ap.add_argument("--segment", required=True, choices=["baseline", "llm"])
    ap.add_argument("--species", required=True, choices=list(SPECIES_DS))
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=32, help="LLM 前向批大小（plantcaduceus 建议 8）")
    ap.add_argument("--rf-jobs", type=int, default=16)
    ap.add_argument("--scripts-dir", default=SCRIPTS_DIR)
    ap.add_argument("--ds-root", default=DS_ROOT, help="数据集根（04_datasets；默认取环境变量 ECCDNA_ROOT）")
    ap.add_argument("--res-root", default=RES, help="结果根（05_results；默认取环境变量 ECCDNA_ROOT）")
    ap.add_argument("--out", default=None,
                    help="输出目录（默认 %s/{sp}/{model}）" % OUT_ROOT_DEFAULT)
    ap.add_argument("--no-prior-check", action="store_true", help="跳过与 F6-E05 的子集指纹比对")
    ap.add_argument("--subset-from-prior", action="store_true",
                    help="从 F6-E05 那批样本中取前 n 条（冒烟用；保证与正式跑同批）")
    ap.add_argument("--round-decimals", type=int, default=6,
                    help="落盘前浮点数统一取几位小数（默认 6，见头注复现性说明）")
    args = ap.parse_args()

    if args.segment == "baseline":
        assert args.model in BASELINE_MODELS, "--model 须为 %s" % (BASELINE_MODELS,)
    else:
        assert args.model in LLM_HF, "--model 须为 %s" % (list(LLM_HF),)

    SCRIPTS_DIR = args.scripts_dir
    DS_ROOT = args.ds_root
    RES = args.res_root
    OUT_ROOT_DEFAULT = RES + "/fig6_jointmask"
    PRIOR_ROOT = RES + "/fig6_perturb"

    ds = SPECIES_DS[args.species]
    test_dir = os.path.join(DS_ROOT, ds, "test")
    ids, seqs, L = read_positives(test_dir)
    prior_idx, prior_fp = (None, None) if args.no_prior_check else load_prior(args)
    if args.subset_from_prior and prior_idx:
        idx = list(prior_idx)[:min(args.n, len(prior_idx))]
        print("[子集] 取自 F6-E05 同批（父指纹 %s），前 %d 条" % (prior_fp, len(idx)))
    else:
        idx = choose_subset(len(seqs), n=args.n, seed=args.seed)
    chosen_fp = md5_bytes("".join(seqs[i] for i in idx).encode())
    print("[联合遮蔽] %s/%s 池 %d → 抽 %d 条  L=%d  七臂" %
          (args.species, args.model, len(seqs), len(idx), L))
    print("  子集指纹 %s" % chosen_fp)
    if not args.no_prior_check:
        check_prior_fp(args, idx, prior_idx, prior_fp, chosen_fp)

    out = run(args, ids, seqs, L, idx, chosen_fp)
    out["meta"]["round_decimals"] = args.round_decimals
    out = round_floats(out, args.round_decimals)

    out_dir = args.out or os.path.join(OUT_ROOT_DEFAULT, args.species, args.model)
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, "joint_mask_profile.json")
    with open(out_json, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, sort_keys=False)
    print("完成 →", out_json)


if __name__ == "__main__":
    main()
