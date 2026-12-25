#!/usr/bin/env python3
"""评测_扰动分析.py —— 图6 可解释性：滑窗 N-掩蔽位置重要性（occlusion，F6-E05）。

用途：7 模型 × 6 物种标准集的判别依据位置谱——
  |Δ嵌入|（四大模型，编码器敏感度）+ |Δ概率|（全 7 模型，全链路判别变化）。

两段独立运行：
  --segment baseline   CNN / DeepBind / 4merLR：加载 v2 checkpoint/pickle 前向 → |Δ概率|
                       （纯 CPU；env: cnn）
  --segment llm        Caduceus-Ph / DNABERT-2 / NT-v2 / PlantCaduceus：
                        重嵌入 → |Δ嵌入|（L2）+ RF(500, rs=42) → |Δ概率|
                        （GPU；caduceus=HF_ENDPOINT=https://hf-mirror.com，env 依模型）

科学问题：模型判别依据落在序列哪个位置（环化连接点 vs 分布式上下文）？
口径：
  - 样本：{sp}_union_512_N_S 的 test/positive.fa，过滤含 N 后
           random.Random(seed).sample 抽 n 条（全模型共用同一子集，JSON 记录指纹互证）
  - 扰动：20bp 窗口 → 全 N，步进 10bp，L=512 共 50 个窗位；断点=第 256 位（0-based）
  - 指标：|Δemb| = ||嵌入扰动 − 嵌入native||₂（仅 LLM；嵌入协议与 10 号一致）
          |Δp|   = |概率扰动 − 概率native|（全 7 模型；LLM 概率来自在 train_emb 上重训的 RF——与 11 号同参：500 树 / random_state=42）
  - 汇总：断点富集度 = mean(|rel|≤64) / mean(|rel|>64)，配对置换检验 p（10⁴ 次，固定种子）
  - 放行校验：native 概率须与留存 test_*_probs.npy 抽行一致（LLM 另校 RF 复现 test_probs_rf.npy；重嵌入 native 与留存 test_emb.npy 抽行的最大差仅报告不设闸）

复现判据：同参数跑两遍 → perturb_profile.json 逐字节一致（md5 同）。
  ⇒ JSON 不含时间戳；随机性仅采样与置换检验，均走显式 random.Random(seed)；禁用 hash()；LLM 段固定 cudnn deterministic。

嵌入/权重/概率来源：
  caduceus/dnabert2/ntv2 : Gh→05_results/lengrad/{ds}/{kind}
                           Ga/Gr/F1→05_results/cotton_union_strict/{ds}/{kind}
                           At→05_results/arab_variety/{ds}/{kind}
                           Rice→05_results/rice_variety/{ds}/{kind}
  plantcaduceus          : Gh→05_results/lengrad_plantcad/Gh_union_512_N_S
                           其余→05_results/plantcad_l32/{ds}
  CNN/DeepBind (v2)      : 05_results/v2_rerun/{ds}/{cnn,deepbind}/best_*.pth
  4merLR                 : 05_results/4merlr_eval_tolfix/{ds}/best_logreg_model.pkl
                           （无重跑结果时退回 4merlr_eval/{ds}/）

用法（基线段示例）：
  nice -n 19 /path/to/miniconda3/envs/cnn/bin/python perturb_analysis.py \
      --segment baseline --species Gh --model cnn --n 20 \
      --out $ECCDNA_ROOT/05_results/fig6_perturb/_smoke/run1/Gh/cnn
  （同参数 run2 再跑一遍 → md5sum 比对两份 perturb_profile.json）
用法（正式，基线段全量）：
  nice -n 19 <cnn-env-python> perturb_analysis.py \
      --segment baseline --species Gh --model deepbind
用法（LLM 段，GPU 锁内）：
  HF_ENDPOINT=https://hf-mirror.com PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      flock $ECCDNA_ROOT/.lock/fig4_gpu_eval.lock \
      /path/to/miniconda3/envs/caduceus/bin/python perturb_analysis.py \
      --segment llm --species Gh --model caduceus --batch 32
"""
import argparse
import hashlib
import importlib.util
import json
import os
import random
import sys

import numpy as np

_WORK = os.path.join(os.environ.get("ECCDNA_ROOT", "."))  # 0. 路径与协议常量
DS_ROOT = os.path.join(_WORK, "04_datasets")
RES = os.path.join(_WORK, "05_results")
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))   # 仓库根：09_评测_CNN基线_v2 / 09_评测_DeepBind基线_v2 / 09_评测_4merLR基线
OUT_ROOT_DEFAULT = RES + "/fig6_perturb"

SPECIES_DS = {
    "At": "At_union_512_N_S_D250",
    "Gh": "Gh_union_512_N_S",
    "Ga": "Ga_union_512_N_S",
    "Gr": "Gr_union_512_N_S",
    "F1": "F1_union_512_N_S",
    "Rice": "Rice_union_512_N_S_D2000",
}

LLM_HF = {
    "caduceus": os.environ.get("ECCDNA_CADUCEUS_MODEL",  # 默认用 HF 仓库 id；可用环境变量 ECCDNA_CADUCEUS_MODEL 指向本地快照目录（或 "repo@revision"）
                               "kuleshov-group/caduceus-ph_seqlen-131k_d_model-256_n_layer-16"),
    "dnabert2": "zhihan1996/DNABERT-2-117M",
    "ntv2": "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species",  # 原版嵌入实际加载的是 500m 版；扰动须与留存嵌入同权重 ⇒ 用 500m
    "plantcaduceus": "kuleshov-group/PlantCaduceus_l32",
}
LLM_KIND_CFG = {  # 与 10_评测_大模型嵌入.py 的 KINDS 逐字一致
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
NEAR_BP = 64            # 断点富集度的「近断点」界：|rel| ≤ 64


def kind_root(sp, kind, ds):
    """嵌入/概率目录（与 run_xfer_eval_20261020.py kind_root() 逐字一致）。"""
    if kind in ("caduceus", "dnabert2", "ntv2"):
        if sp == "Gh":
            return "%s/lengrad/%s/%s" % (RES, ds, kind)
        if sp in ("Ga", "Gr", "F1"):
            return "%s/cotton_union_strict/%s/%s" % (RES, ds, kind)
        if sp == "At":
            return "%s/arab_variety/%s/%s" % (RES, ds, kind)
        return "%s/rice_variety/%s/%s" % (RES, ds, kind)
    if sp == "Gh":  # plantcaduceus
        return "%s/lengrad_plantcad/Gh_union_512_N_S" % RES
    return "%s/plantcad_l32/%s" % (RES, ds)


def fourmer_file(ds, name):
    """4mer-LR 拟合结果文件：重跑目录 4merlr_eval_tolfix/<数据集>/ 下有该文件就用它，
    否则用原 4merlr_eval/<数据集>/。"""
    new = "%s/4merlr_eval_tolfix/%s/%s" % (RES, ds, name)
    return new if os.path.exists(new) else "%s/4merlr_eval/%s/%s" % (RES, ds, name)


def stored_probs(sp, ds, model):
    """留存 native test 概率（放行校验用）。正样本在数组前段（read_fa=pos+neg）。"""
    if model == "cnn":
        return "%s/v2_rerun/%s/cnn/test_cnn_probs.npy" % (RES, ds)
    if model == "deepbind":
        return "%s/v2_rerun/%s/deepbind/test_deepbind_probs.npy" % (RES, ds)
    if model == "4merlr":
        return fourmer_file(ds, "test_4merlr_probs.npy")
    return kind_root(sp, model, ds) + "/test_probs_rf.npy"


def ckpt_path(sp, ds, model):
    if model == "cnn":
        return "%s/v2_rerun/%s/cnn/best_cnn_model.pth" % (RES, ds)
    if model == "deepbind":
        return "%s/v2_rerun/%s/deepbind/best_deepbind_model.pth" % (RES, ds)
    if model == "4merlr":
        return fourmer_file(ds, "best_logreg_model.pkl")
    raise ValueError(model)


def read_positives(test_dir):  # 1. 公共：采样 / 窗位 / 汇总
    """读 positive.fa：大写、剔除含 N（数据集构建已保证无 N，此处为口径双保险）。"""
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
    """固定种子抽样（全模型共用；禁 hash()，走 random.Random）。"""
    rng = random.Random(seed)
    return rng.sample(range(n_seq), min(n, n_seq))


def md5_bytes(b):
    return hashlib.md5(b).hexdigest()


def window_starts(L, w, step):
    return list(range(0, L - w + 1, step))


def mask_seq(seq, s, e):
    return seq[:s] + "N" * (e - s) + seq[e:]


def summarize(rels, vals, perm_seed, n_perm):
    """断点富集度 + 配对置换检验 p + 峰值。vals=逐窗位均值（|Δp| 或 |Δemb|）。"""
    rels = np.asarray(rels, dtype=np.int64)
    vals = np.asarray(vals, dtype=np.float64)
    near = np.abs(rels) <= NEAR_BP
    near_mean = float(vals[near].mean())
    far_mean = float(vals[~near].mean())
    ratio = near_mean / far_mean if far_mean > 0 else float("nan")
    obs = near_mean - far_mean
    rng = random.Random(perm_seed)
    cnt = 0
    for _ in range(n_perm):
        perm = np.array([True if rng.random() < 0.5 else False for _ in range(len(vals))])
        if len(vals[perm]) and len(vals[~perm]):
            d = vals[perm].mean() - vals[~perm].mean()
            if abs(d) >= abs(obs) - 1e-15:
                cnt += 1
    peak_i = int(np.argmax(vals))
    return {
        "near_mean": near_mean, "far_mean": far_mean, "junction_enrich": ratio,
        "perm_p": (cnt + 1) / (n_perm + 1), "peak_rel": int(rels[peak_i]),
        "peak_val": float(vals[peak_i]), "n_near": int(near.sum()), "n_far": int((~near).sum()),
    }


def load_script_module(fname, name):  # 2. 基线段：CNN / DeepBind / 4merLR（纯 CPU）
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



def auc_comparison(args, ds, L, positive, probs_of, native_pos):
    from sklearn.metrics import roc_auc_score
    test_dir = os.path.join(DS_ROOT, ds, "test")
    from Bio import SeqIO
    negatives = [str(r.seq).upper() for r in SeqIO.parse(os.path.join(test_dir, "negative.fa"), "fasta")]
    rng = random.Random(args.seed)
    chosen_neg = rng.sample(range(len(negatives)), len(positive))
    inputs = positive + [negatives[i] for i in chosen_neg]
    assert all(len(s) == L for s in inputs)
    labels = np.repeat([1, 0], len(positive))
    a, b = L//2-10, L//2+10
    scores_native = np.concatenate((native_pos, probs_of(inputs[len(positive):])))
    masked = [mask_seq(s, a, b) for s in inputs]
    shuffled = []
    for s in inputs:
        block = list(s[a:b])
        rng.shuffle(block)
        shuffled.append(s[:a]+''.join(block)+s[b:])
    result = {k:float(roc_auc_score(labels,v)) for k,v in (
        ('original',scores_native),('masked',probs_of(masked)),('shuffled',probs_of(shuffled)))}
    result.update(dict(model=args.model,dataset=args.species,n_positive=len(positive),n_negative=len(chosen_neg),start=a,end=b,seed=args.seed))
    print("AUROC",json.dumps(result,sort_keys=True),flush=True)
    return [], result, {}



def run_baseline(args, ids, seqs, L, idx):
    import torch
    torch.set_num_threads(min(8, os.cpu_count() or 8))
    ds = SPECIES_DS[args.species]

    if args.model in ("cnn", "deepbind"):
        mod = load_script_module(
            "09_评测_CNN基线_v2.py" if args.model == "cnn" else "09_评测_DeepBind基线_v2.py",
            "fig6_" + args.model)
        net = mod.SimpleCNN() if args.model == "cnn" else mod.DeepBind()
        state = torch.load(ckpt_path(args.species, ds, args.model), map_location="cpu")
        net.load_state_dict(state)                      # 结构不一致会在此硬报错
        net.eval()

        def probs_of(seq_list):
            X = np.stack([mod.one_hot_encode(s, L) for s in seq_list])
            return forward_probs_torch(net, X)
    else:  # 4merlr
        import pickle
        mod = load_script_module("09_评测_4merLR基线.py", "fig6_4merlr")
        cmap, kidx, canon = mod.build_canonical(4)
        with open(ckpt_path(args.species, ds, "4merlr"), "rb") as f:
            lr = pickle.load(f)

        def probs_of(seq_list):
            X = np.stack([mod.kmer_freq(s, cmap, kidx, len(canon), 4) for s in seq_list])
            return lr.predict_proba(X)[:, 1].astype(np.float64)

    chosen = [seqs[i] for i in idx]
    p_nat = probs_of(chosen)

    ref = np.load(stored_probs(args.species, ds, args.model))[idx]  # 放行校验：max|Δ| < 1e-2 且 Pearson r > 0.9999（对 float32 漂移免疫、对错位敏感）
    maxdiff = float(np.max(np.abs(p_nat - ref)))
    r = float(np.corrcoef(p_nat, ref)[0, 1])
    print("  [校验] native vs 留存 probs 最大差 = %.3e（闸 1e-2）；Pearson r = %.6f（闸 0.9999）"
          % (maxdiff, r))
    if maxdiff > 1e-2 or r <= 0.9999:
        raise SystemExit("native 概率与留存件不符——行对位或口径有误，停")

    if args.central_auroc:
        return auc_comparison(args, ds, L, chosen, probs_of, p_nat)

    profile = []
    starts = window_starts(L, args.window, args.step)
    for s0 in starts:
        masked = [mask_seq(q, s0, s0 + args.window) for q in chosen]
        dp = np.abs(probs_of(masked) - p_nat)
        c = s0 + args.window // 2
        profile.append({"start": s0, "center": c, "rel": c - L // 2,
                        "dp_mean": float(dp.mean()), "dp_std": float(dp.std())})
        print("  win start=%3d rel=%+4d  |Δp|=%.5f" % (s0, c - L // 2, dp.mean()))
    summary = {"dp": summarize([p["rel"] for p in profile], [p["dp_mean"] for p in profile],
                               args.perm_seed, args.n_perm)}
    native = {"prob_mean": float(p_nat.mean()), "match_ref_maxdiff": maxdiff,
              "match_ref_r": r}
    return profile, summary, native


def run_llm(args, ids, seqs, L, idx):  # 3. LLM 段：四大模型（GPU）——嵌入协议同 10 号
    import torch
    from transformers import AutoConfig, AutoModel, AutoModelForMaskedLM, AutoTokenizer
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    ds = SPECIES_DS[args.species]
    cfg = LLM_KIND_CFG[args.model]
    root = kind_root(args.species, args.model, ds)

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

    chosen = [seqs[i] for i in idx]
    E_nat = embed(chosen)

    E_ref = np.load(os.path.join(root, "test_emb.npy"))[idx]  # 报告项（不设闸）：重嵌入 native vs 留存 test_emb 抽行
    emb_maxdiff = float(np.max(np.abs(E_nat - E_ref)))
    print("  [报告] native 嵌入 vs 留存 test_emb 最大差 = %.3e（仅报告）" % emb_maxdiff)

    from sklearn.ensemble import RandomForestClassifier  # RF：同 11 号参；硬闸=复现留存 test_probs_rf 抽行
    Xtr = np.load(os.path.join(root, "train_emb.npy"))
    ytr = np.load(os.path.join(root, "train_y.npy"))
    Xte_ref = np.load(os.path.join(root, "test_emb.npy"))
    rf = RandomForestClassifier(n_estimators=500, random_state=42, n_jobs=args.rf_jobs)
    rf.fit(Xtr, ytr)
    p_ref_chk = rf.predict_proba(Xte_ref[idx])[:, 1]
    p_stored = np.load(os.path.join(root, "test_probs_rf.npy"))[idx]
    rf_maxdiff = float(np.max(np.abs(p_ref_chk - p_stored)))
    print("  [校验] RF(disk emb) vs 留存 test_probs_rf 最大差 = %.3e（闸 1e-9）" % rf_maxdiff)
    if rf_maxdiff > 1e-9:
        raise SystemExit("RF 概率未复现留存件——嵌入目录指向或 RF 口径有误，停")

    p_nat = rf.predict_proba(E_nat)[:, 1].astype(np.float64)

    if args.central_auroc:
        return auc_comparison(args, ds, L, chosen, lambda sequences: rf.predict_proba(embed(sequences))[:, 1], p_nat)

    profile = []
    starts = window_starts(L, args.window, args.step)
    for s0 in starts:
        masked = [mask_seq(q, s0, s0 + args.window) for q in chosen]
        E_w = embed(masked)
        demb = np.linalg.norm(E_w - E_nat, axis=1)
        dp = np.abs(rf.predict_proba(E_w)[:, 1].astype(np.float64) - p_nat)
        c = s0 + args.window // 2
        profile.append({"start": s0, "center": c, "rel": c - L // 2,
                        "demb_mean": float(demb.mean()), "demb_std": float(demb.std()),
                        "dp_mean": float(dp.mean()), "dp_std": float(dp.std())})
        print("  win start=%3d rel=%+4d  |Δemb|=%.4f |Δp|=%.5f"
              % (s0, c - L // 2, demb.mean(), dp.mean()))
    summary = {
        "demb": summarize([p["rel"] for p in profile], [p["demb_mean"] for p in profile],
                          args.perm_seed, args.n_perm),
        "dp": summarize([p["rel"] for p in profile], [p["dp_mean"] for p in profile],
                        args.perm_seed, args.n_perm),
    }
    native = {"prob_mean": float(p_nat.mean()), "emb_match_ref_maxdiff": emb_maxdiff,
              "rf_ref_maxdiff": rf_maxdiff}
    return profile, summary, native


def main():  # 4. main
    global SCRIPTS_DIR, DS_ROOT, RES, OUT_ROOT_DEFAULT
    ap = argparse.ArgumentParser(description="图6 扰动分析（F6-E05）")
    ap.add_argument("--segment", required=True, choices=["baseline", "llm"])
    ap.add_argument("--species", required=True, choices=list(SPECIES_DS))
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--window", type=int, default=20)
    ap.add_argument("--step", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--perm-seed", type=int, default=42)
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=32, help="LLM 前向批大小（plantcaduceus 建议 8）")
    ap.add_argument("--rf-jobs", type=int, default=16)
    ap.add_argument("--scripts-dir", default=SCRIPTS_DIR)
    ap.add_argument("--ds-root", default=DS_ROOT, help="数据集根（04_datasets；默认取环境变量 ECCDNA_ROOT）")
    ap.add_argument("--res-root", default=RES, help="结果根（05_results；默认取环境变量 ECCDNA_ROOT）")
    ap.add_argument("--out", default=None,
                    help="输出目录（默认 %s/{sp}/{model}）" % OUT_ROOT_DEFAULT)
    ap.add_argument("--central-auroc", action="store_true", help="Compare AUROC before and after center 20-bp perturbations for sampled positives and negatives.")
    args = ap.parse_args()
    if args.central_auroc and not args.out:
        ap.error("--central-auroc requires --out")

    if args.segment == "baseline":
        assert args.model in BASELINE_MODELS, "--model 须为 %s" % (BASELINE_MODELS,)
    else:
        assert args.model in LLM_HF, "--model 须为 %s" % (list(LLM_HF),)

    SCRIPTS_DIR = args.scripts_dir
    DS_ROOT = args.ds_root
    RES = args.res_root
    OUT_ROOT_DEFAULT = RES + "/fig6_perturb"

    ds = SPECIES_DS[args.species]
    test_dir = os.path.join(DS_ROOT, ds, "test")
    ids, seqs, L = read_positives(test_dir)
    idx = choose_subset(len(seqs), args.n, args.seed)
    chosen_fp = md5_bytes("".join(seqs[i] for i in idx).encode())
    fa_fp = md5_bytes(open(os.path.join(test_dir, "positive.fa"), "rb").read())
    print("[扰动] %s/%s  池 %d 条 → 抽 %d 条  L=%d  窗 %d 步 %d → %d 窗位"
          % (args.species, args.model, len(seqs), len(idx), L,
             args.window, args.step, len(window_starts(L, args.window, args.step))))
    print("  子集指纹 %s  输入fa md5 %s" % (chosen_fp, fa_fp))

    if args.segment == "baseline":
        profile, summary, native = run_baseline(args, ids, seqs, L, idx)
    else:
        profile, summary, native = run_llm(args, ids, seqs, L, idx)

    meta = {
        "species": args.species, "dataset": ds, "model": args.model, "segment": args.segment,
        "seed": args.seed, "n_seq": len(idx), "window": args.window, "step": args.step,
        "L": L, "breakpoint_pos": L // 2, "n_windows": len(profile),
        "near_bp": NEAR_BP, "perm_seed": args.perm_seed, "n_perm": args.n_perm,
        "chosen_idx": idx,
        "chosen_seqs_fingerprint": chosen_fp, "input_fa_md5": fa_fp,
        "python": "%d.%d.%d" % sys.version_info[:3],
    }
    if args.segment == "llm":
        import torch
        import transformers
        meta.update({"torch": torch.__version__, "transformers": transformers.__version__,
                     "batch": args.batch, "rf_jobs": args.rf_jobs, "rf": "RF(500, random_state=42)"})

    out_root = RES + "/fig6_perturb_tolfix" if args.model == "4merlr" else OUT_ROOT_DEFAULT  # 4mer-LR 用收敛修正重跑模型，默认写入对应的重跑结果树（与旧结果分开）
    out_dir = args.out or os.path.join(out_root, args.species, args.model)
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, "central_auroc.json" if args.central_auroc else "perturb_profile.json")
    with open(out_json, "x" if args.central_auroc else "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "native": native, "summary": summary, "profile": profile},
                  f, ensure_ascii=False, indent=1, sort_keys=False)
    print("完成 →", out_json)


if __name__ == "__main__":
    main()
