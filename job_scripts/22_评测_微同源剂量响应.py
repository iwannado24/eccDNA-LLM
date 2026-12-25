#!/usr/bin/env python3
"""22_评测_微同源剂量响应.py —— 断点微同源梯度破坏 → 概率响应曲线

科学问题：正样本的判别是否依赖断点直接重复（微同源）？破坏 m bp 后概率掉多少（剂量响应）——
           与图3B `_negMOTIF`（数据侧）互为模型侧闭环。
协议（骨架与 18_评测_扰动分析.py 逐字一致，仅扰动算子不同）：
  - 样本：{sp}_union_512_N_S 标准 test 正样本，random.Random(42) 抽 n=200（与图6 同子集同指纹）
  - 微同源：junc+o（|o|≤16）处最长精确直接重复 k（≤64）
  - 剂量：m ∈ levels（默认 2,4,6,8,10,12）；每档仅用 k≥m 的序列，把右拷贝 [j, j+m)
           替换为其自身的组成保持随机重排（random.Random(seed 派生) ⇒ 控 GC、确定性可复现）
  - 度量：p_native 与 p_m（全 7 模型）；LLM 另报 |Δ嵌入|。native 放行校验与 RF 复现闸同 18 号
两段运行：--segment baseline（CPU, cnn env）/ --segment llm（GPU, flock fig4_gpu_eval.lock）
输出：--out 下 dose_profile.json（含 meta/native/response/n_per_level）。
复现判据：同参数两跑 JSON 逐字节一致（随机源仅序列抽样与重排置换，均显式 random.Random(seed)）。
"""
import argparse
import hashlib
import importlib.util
import json
import os
import random
import sys

import numpy as np

_WORK = os.path.join(os.environ.get("ECCDNA_ROOT", "."))  # 以下常量与函数与 18_评测_扰动分析.py 逐字一致
DS_ROOT = os.path.join(_WORK, "04_datasets")
RES = os.path.join(_WORK, "05_results")
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))   # 仓库根：09_评测_CNN基线_v2 / 09_评测_DeepBind基线_v2 / 09_评测_4merLR基线
OUT_ROOT_DEFAULT = RES + "/e12_dose"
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
KMAX = 64
OFF_MAX = 16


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
    """4mer-LR 拟合结果文件：重跑目录 4merlr_eval_tolfix/<数据集>/ 下有该文件就用它，
    否则用原 4merlr_eval/<数据集>/。"""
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


def best_ko(s, junc, off_max=OFF_MAX):  # E12 专属：微同源定位与组成保持破坏
    L = len(s)
    best_k, best_o = 0, 0
    for o in range(-off_max, off_max + 1):
        j = junc + o
        hi = min(KMAX, j, L - j)
        for k in range(hi, 0, -1):
            if s[j - k:j] == s[j:j + k]:
                key = (-k, abs(o), o)
                bkey = (-best_k, abs(best_o), best_o)
                if key < bkey:
                    best_k, best_o = k, o
                break
    return best_k, best_o


def disrupt_right_copy(seq, j, m, rank, seed):
    """把右拷贝 [j, j+m) 替换为其自身的随机重排（组成保持；随机源=random.Random(seed)）。"""
    seg = list(seq[j:j + m])
    rng = random.Random(seed * 1_000_003 + rank * 101 + m)
    rng.shuffle(seg)
    return seq[:j] + "".join(seg) + seq[j + m:]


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


def run_baseline(args, chosen_seqs, L, idx, ko, junc):
    import torch
    torch.set_num_threads(min(8, os.cpu_count() or 8))
    ds = SPECIES_DS[args.species]
    if args.model in ("cnn", "deepbind"):
        mod = load_script_module(
            "09_评测_CNN基线_v2.py" if args.model == "cnn" else "09_评测_DeepBind基线_v2.py",
            "e12_" + args.model)
        net = mod.SimpleCNN() if args.model == "cnn" else mod.DeepBind()
        state = torch.load(ckpt_path(args.species, ds, args.model), map_location="cpu")
        net.load_state_dict(state)
        net.eval()

        def probs_of(seq_list):
            X = np.stack([mod.one_hot_encode(s, L) for s in seq_list])
            return forward_probs_torch(net, X)
    else:
        import pickle
        mod = load_script_module("09_评测_4merLR基线.py", "e12_4merlr")
        cmap, kidx, canon = mod.build_canonical(4)
        with open(ckpt_path(args.species, ds, "4merlr"), "rb") as f:
            lr = pickle.load(f)

        def probs_of(seq_list):
            X = np.stack([mod.kmer_freq(s, cmap, kidx, len(canon), 4) for s in seq_list])
            return lr.predict_proba(X)[:, 1].astype(np.float64)

    p_nat = probs_of(chosen_seqs)
    ref = np.load(stored_probs(args.species, ds, args.model))[idx]
    maxdiff = float(np.max(np.abs(p_nat - ref)))
    r = float(np.corrcoef(p_nat, ref)[0, 1])
    print("  [校验] native vs 留存 probs 最大差 = %.3e（闸 1e-2）；Pearson r = %.6f" % (maxdiff, r))
    if maxdiff > 1e-2 or r <= 0.9999:
        raise SystemExit("native 概率与留存件不符，停")
    response = []
    for m in args.levels:
        rows = [t for t, (k, _) in enumerate(ko) if k >= m]
        if not rows:
            continue
        pert = [disrupt_right_copy(chosen_seqs[t], junc + ko[t][1], m, t, args.seed)
                for t in rows]
        dp = np.abs(probs_of(pert) - p_nat[rows])
        response.append({"m_bp": m, "n": len(rows),
                         "mean_p": float(np.mean(probs_of(pert))),
                         "mean_dp": float(dp.mean()), "dp_std": float(dp.std()),
                         "frac_p_drop_gt_05": float((dp > 0.5).mean())})
        print("  m=%2d n=%3d  mean|Δp|=%.5f  mean p=%.5f" %
              (m, len(rows), dp.mean(), response[-1]["mean_p"]))
    return response, {"prob_mean": float(p_nat.mean()), "match_ref_maxdiff": maxdiff,
                      "match_ref_r": r}


def run_llm(args, chosen_seqs, L, idx, ko, junc):
    import torch
    from transformers import AutoConfig, AutoModel, AutoModelForMaskedLM, AutoTokenizer
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    ds = SPECIES_DS[args.species]
    cfg = LLM_KIND_CFG[args.model]
    root = kind_root(args.species, args.model, ds)

    config = AutoConfig.from_pretrained(LLM_HF[args.model], trust_remote_code=True)
    if cfg["force_attn_dropout"]:
        config.attention_probs_dropout_prob = 0.1
    tokenizer = AutoTokenizer.from_pretrained(LLM_HF[args.model], trust_remote_code=True)
    cls = AutoModel if cfg["model_cls"] == "AutoModel" else AutoModelForMaskedLM
    try:
        model = cls.from_pretrained(LLM_HF[args.model], config=config, trust_remote_code=True)
    except ValueError:
        kw = dict(trust_remote_code=True)  # dnabert2 远端码 config 类与内置注册冲突 → 回退 kwargs 传参
        if cfg["force_attn_dropout"]:
            kw["attention_probs_dropout_prob"] = 0.1
        model = cls.from_pretrained(LLM_HF[args.model], **kw)
    if getattr(args, "det", False):
        torch.use_deterministic_algorithms(True, warn_only=True)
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

    E_nat = embed(chosen_seqs)
    E_ref = np.load(os.path.join(root, "test_emb.npy"))[idx]
    emb_maxdiff = float(np.max(np.abs(E_nat - E_ref)))
    print("  [报告] native 嵌入 vs 留存 test_emb 最大差 = %.3e" % emb_maxdiff)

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
        raise SystemExit("RF 概率未复现留存件，停")

    p_nat = rf.predict_proba(E_nat)[:, 1].astype(np.float64)
    response = []
    for m in args.levels:
        rows = [t for t, (k, _) in enumerate(ko) if k >= m]
        if not rows:
            continue
        pert = [disrupt_right_copy(chosen_seqs[t], junc + ko[t][1], m, t, args.seed)
                for t in rows]
        E_w = embed(pert)
        demb = np.linalg.norm(E_w - E_nat[rows], axis=1)
        dp = np.abs(rf.predict_proba(E_w)[:, 1].astype(np.float64) - p_nat[rows])
        response.append({"m_bp": m, "n": len(rows),
                         "mean_demb": float(demb.mean()), "demb_std": float(demb.std()),
                         "mean_p": float(np.mean(rf.predict_proba(E_w)[:, 1])),
                         "mean_dp": float(dp.mean()), "dp_std": float(dp.std()),
                         "frac_p_drop_gt_05": float((dp > 0.5).mean())})
        print("  m=%2d n=%3d  |Δemb|=%.4f  mean|Δp|=%.5f" %
              (m, len(rows), demb.mean(), dp.mean()))
    return response, {"prob_mean": float(p_nat.mean()), "emb_match_ref_maxdiff": emb_maxdiff,
                      "rf_ref_maxdiff": rf_maxdiff}


def main():
    global SCRIPTS_DIR, DS_ROOT, RES, OUT_ROOT_DEFAULT
    ap = argparse.ArgumentParser(description="SUP-E12 微同源剂量响应")
    ap.add_argument("--segment", required=True, choices=["baseline", "llm"])
    ap.add_argument("--species", required=True, choices=list(SPECIES_DS))
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--levels", default="2,4,6,8,10,12")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--rf-jobs", type=int, default=16)
    ap.add_argument("--scripts-dir", default=SCRIPTS_DIR)
    ap.add_argument("--ds-root", default=DS_ROOT, help="数据集根（04_datasets；默认取环境变量 ECCDNA_ROOT）")
    ap.add_argument("--res-root", default=RES, help="结果根（05_results；默认取环境变量 ECCDNA_ROOT）")
    ap.add_argument("--out", default=None, help="默认 %s/{sp}/{model}" % OUT_ROOT_DEFAULT)
    ap.add_argument("--det", action="store_true",
                    help="硬确定性：torch.use_deterministic_algorithms（配 CUBLAS_WORKSPACE_CONFIG=:4096:8）")
    args = ap.parse_args()
    args.levels = [int(x) for x in args.levels.split(",") if x.strip()]

    if args.segment == "baseline":
        assert args.model in BASELINE_MODELS
    else:
        assert args.model in LLM_HF

    SCRIPTS_DIR = args.scripts_dir
    DS_ROOT = args.ds_root
    RES = args.res_root
    OUT_ROOT_DEFAULT = RES + "/e12_dose"
    ds = SPECIES_DS[args.species]
    test_dir = os.path.join(DS_ROOT, ds, "test")
    ids, seqs, L = read_positives(test_dir)
    idx = choose_subset(len(seqs), args.n, args.seed)
    chosen = [seqs[i] for i in idx]
    junc = L // 2
    ko = [best_ko(s, junc) for s in chosen]
    chosen_fp = md5_bytes("".join(chosen).encode())
    fa_fp = md5_bytes(open(os.path.join(test_dir, "positive.fa"), "rb").read())
    ks = [k for k, _ in ko]
    print("[剂量] %s/%s 池 %d → 抽 %d；k: mean=%.2f median=%d  k≥2 %.1f%%  k≥12 %.1f%%"
          % (args.species, args.model, len(seqs), len(chosen), float(np.mean(ks)),
             int(np.median(ks)), 100 * np.mean([k >= 2 for k in ks]),
             100 * np.mean([k >= max(args.levels) for k in ks])))
    print("  子集指纹 %s  输入fa md5 %s" % (chosen_fp, fa_fp))

    if args.segment == "baseline":
        response, native = run_baseline(args, chosen, L, idx, ko, junc)
    else:
        response, native = run_llm(args, chosen, L, idx, ko, junc)

    meta = {
        "species": args.species, "dataset": ds, "model": args.model, "segment": args.segment,
        "seed": args.seed, "n_seq": len(chosen), "levels": args.levels, "L": L,
        "breakpoint_pos": junc, "kmax": KMAX, "off_max": OFF_MAX,
        "k_stats": {"mean": float(np.mean(ks)), "median": float(np.median(ks)),
                    "frac_ge2": float(np.mean([k >= 2 for k in ks])),
                    "frac_ge_max_level": float(np.mean([k >= max(args.levels) for k in ks]))},
        "chosen_idx": idx, "chosen_seqs_fingerprint": chosen_fp, "input_fa_md5": fa_fp,
        "python": "%d.%d.%d" % sys.version_info[:3],
    }
    if args.segment == "llm":
        import torch
        import transformers
        meta.update({"torch": torch.__version__, "transformers": transformers.__version__,
                     "batch": args.batch, "rf_jobs": args.rf_jobs, "rf": "RF(500, random_state=42)"})

    out_dir = args.out or os.path.join(OUT_ROOT_DEFAULT, args.species, args.model)
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, "dose_profile.json")
    with open(out_json, "w") as f:
        json.dump({"meta": meta, "native": native, "response": response},
                  f, ensure_ascii=False, indent=1, sort_keys=False)
    print("完成 →", out_json)


if __name__ == "__main__":
    main()
