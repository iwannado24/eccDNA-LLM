#!/usr/bin/env python3
"""perturb_shuf_20261123.py —— 窗内保持组成的滑窗扰动（对照 18_评测_扰动分析.py 的换 N 遮蔽）。

与 18_评测_扰动分析.py 逐字同轨，仅三处差异：
  1. 新增 --mode {shuf,nmask}：shuf＝窗内随机重排（保持碱基组成，rng 由 (seed,i_seq,s0) 算术派生，
     禁 hash()）；nmask＝与 18 号逐字一致（自校用：同参数应与 fig6_perturb/<sp>/<model>/perturb_profile.json
     逐字节一致）。
  2. 默认输出根改 05_results/fig6_perturb_shuf/（不覆盖 18 号产物）。
     4mer-LR 的模型与留存概率读收敛修正重跑结果（4merlr_eval_tolfix；不存在则退回 4merlr_eval），
     且 --model 4merlr 的默认输出根为 05_results/fig6_perturb_shuf_tolfix/。
  3. meta 增加 "mode" 字段。
其余（采样、窗位、嵌入协议、RF 同参、放行校验、置换统计）逐字沿用 18 号。

用法（自校，CPU）：
  /path/to/miniconda3/envs/cnn/bin/python perturb_shuf_20261123.py --mode nmask --segment baseline \
      --species At --model 4merlr --out /path/to/data/tmp/shuf_check/At/4merlr
用法（正式，GPU 锁内）：
  flock /path/to/data/.lock/fig4_gpu_eval.lock /path/to/miniconda3/envs/caduceus/bin/python \
      perturb_shuf_20261123.py --mode shuf --segment llm --species At --model caduceus --batch 32
"""
import argparse
import hashlib
import importlib.util
import json
import os

WORK = os.path.abspath(os.environ.get("ECCDNA_ROOT", "."))
import random
import sys

import numpy as np

DS_ROOT = os.path.join(WORK, '04_datasets')
RES = os.path.join(WORK, '05_results')
SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_ROOT_DEFAULT = RES + "/fig6_perturb_shuf"

SPECIES_DS = {
    "At": "At_union_512_N_S_D250",
    "Gh": "Gh_union_512_N_S",
    "Ga": "Ga_union_512_N_S",
    "Gr": "Gr_union_512_N_S",
    "F1": "F1_union_512_N_S",
    "Rice": "Rice_union_512_N_S_D2000",
}

LLM_HF = {
    "caduceus": os.environ.get("ECCDNA_CADUCEUS_MODEL", "kuleshov-group/caduceus-ph_seqlen-131k_d_model-256_n_layer-16"),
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
NEAR_BP = 64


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


def fourmer_file(ds, name):
    """4mer-LR 拟合结果文件：重跑目录 4merlr_eval_tolfix/<数据集>/ 下有该文件就用它，否则用原 4merlr_eval/<数据集>/。"""
    new = "%s/4merlr_eval_tolfix/%s/%s" % (RES, ds, name)
    return new if os.path.exists(new) else "%s/4merlr_eval/%s/%s" % (RES, ds, name)


def stored_probs(sp, ds, model):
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


def window_starts(L, w, step):
    return list(range(0, L - w + 1, step))


def mask_seq(seq, s, e):
    return seq[:s] + "N" * (e - s) + seq[e:]


def shuffle_window(seq, s, e, sp_seed):
    """窗内保持组成的确定性重排：rng 由 (seed, i_seq, s0) 算术派生（禁 hash()）。"""
    rng = random.Random(sp_seed)
    w = list(seq[s:e])
    rng.shuffle(w)
    return seq[:s] + "".join(w) + seq[e:]


def summarize(rels, vals, perm_seed, n_perm):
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


def load_script_module(fname, name):
    p = os.path.join(SCRIPTS_DIR, fname)
    assert os.path.exists(p), "服务器脚本缺失：%s" % p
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
        net.load_state_dict(state)
        net.eval()

        def probs_of(seq_list):
            X = np.stack([mod.one_hot_encode(s, L) for s in seq_list])
            return forward_probs_torch(net, X)
    else:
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

    ref = np.load(stored_probs(args.species, ds, args.model))[idx]
    maxdiff = float(np.max(np.abs(p_nat - ref)))
    r = float(np.corrcoef(p_nat, ref)[0, 1])
    print("  [校验] native vs 留存 probs 最大差 = %.3e（闸 1e-2）；Pearson r = %.6f（闸 0.9999）"
          % (maxdiff, r))
    if maxdiff > 1e-2 or r <= 0.9999:
        raise SystemExit("native 概率与留存件不符——行对位或口径有误，停")

    profile = []
    starts = window_starts(L, args.window, args.step)
    for k, s0 in enumerate(starts):
        if args.mode == "nmask":
            pert = [mask_seq(q, s0, s0 + args.window) for q in chosen]
        else:
            pert = [shuffle_window(q, s0, s0 + args.window, args.seed * 10000000 + k * 100000 + j)
                    for j, q in enumerate(chosen)]
        dp = np.abs(probs_of(pert) - p_nat)
        c = s0 + args.window // 2
        profile.append({"start": s0, "center": c, "rel": c - L // 2,
                        "dp_mean": float(dp.mean()), "dp_std": float(dp.std())})
        print("  win start=%3d rel=%+4d  |Δp|=%.5f" % (s0, c - L // 2, dp.mean()))
    summary = {"dp": summarize([p["rel"] for p in profile], [p["dp_mean"] for p in profile],
                               args.perm_seed, args.n_perm)}
    native = {"prob_mean": float(p_nat.mean()), "match_ref_maxdiff": maxdiff,
              "match_ref_r": r}
    return profile, summary, native


def run_llm(args, ids, seqs, L, idx):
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

    E_ref = np.load(os.path.join(root, "test_emb.npy"))[idx]
    emb_maxdiff = float(np.max(np.abs(E_nat - E_ref)))
    print("  [报告] native 嵌入 vs 留存 test_emb 最大差 = %.3e（仅报告）" % emb_maxdiff)

    from sklearn.ensemble import RandomForestClassifier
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

    profile = []
    starts = window_starts(L, args.window, args.step)
    for k, s0 in enumerate(starts):
        if args.mode == "nmask":
            pert = [mask_seq(q, s0, s0 + args.window) for q in chosen]
        else:
            pert = [shuffle_window(q, s0, s0 + args.window, args.seed * 10000000 + k * 100000 + j)
                    for j, q in enumerate(chosen)]
        E_w = embed(pert)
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


def main():
    global SCRIPTS_DIR
    ap = argparse.ArgumentParser(description="zt#579③ 窗内组成保持滑窗扰动（18 号变体）")
    ap.add_argument("--mode", required=True, choices=["shuf", "nmask"])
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
    ap.add_argument("--out", default=None,
                    help="输出目录（默认 %s/{sp}/{model}）" % OUT_ROOT_DEFAULT)
    args = ap.parse_args()

    if args.segment == "baseline":
        assert args.model in BASELINE_MODELS, "--model 须为 %s" % (BASELINE_MODELS,)
    else:
        assert args.model in LLM_HF, "--model 须为 %s" % (list(LLM_HF),)

    SCRIPTS_DIR = args.scripts_dir

    ds = SPECIES_DS[args.species]
    test_dir = os.path.join(DS_ROOT, ds, "test")
    ids, seqs, L = read_positives(test_dir)
    idx = choose_subset(len(seqs), args.n, args.seed)
    chosen_fp = md5_bytes("".join(seqs[i] for i in idx).encode())
    fa_fp = md5_bytes(open(os.path.join(test_dir, "positive.fa"), "rb").read())
    print("[扰动-%s] %s/%s  池 %d 条 → 抽 %d 条  L=%d  窗 %d 步 %d → %d 窗位"
          % (args.mode, args.species, args.model, len(seqs), len(idx), L,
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
    if args.mode == "shuf":
        meta["mode"] = "shuf"          # nmask 模式不写 mode 字段：与 18 号 JSON 逐字节一致，供自校

    out_root = RES + "/fig6_perturb_shuf_tolfix" if args.model == "4merlr" else OUT_ROOT_DEFAULT  # 4mer-LR 用收敛修正重跑模型，默认写入对应的重跑结果树（与旧结果分开）
    out_dir = args.out or os.path.join(out_root, args.species, args.model)
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, "perturb_profile.json")
    with open(out_json, "w") as f:
        json.dump({"meta": meta, "native": native, "summary": summary, "profile": profile},
                  f, ensure_ascii=False, indent=1, sort_keys=False)
    print("完成 →", out_json)


if __name__ == "__main__":
    main()
