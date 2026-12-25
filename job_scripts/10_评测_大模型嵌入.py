#!/usr/bin/env python3
"""评测_大模型嵌入.py —— DNA 大模型零样本嵌入提取（均值池化，冻结表征）。

同一 train/test 分区 → 各模型最后层 hidden state → masked mean pooling → 每样本嵌入 *_emb.npy（正样本在前，与 CNN 同序）+ 标签 *_y.npy。

支持模型（--kind）：
  dnabert2      : AutoModel（zhihan1996/DNABERT-2-117M），max_len=512，强制 attention dropout=0.1
  ntv2          : AutoModelForMaskedLM（InstaDeepAI/nucleotide-transformer-v2-500m-multi-species）；6-mer 分词需长度是 6 的倍数（pad6 补 N）
  caduceus      : AutoModelForMaskedLM（kuleshov-group/caduceus-ph_seqlen-131k_d_model-256_n_layer-16）
  plantcaduceus : AutoModelForMaskedLM（plantcaduceus l32/l20，植物预训练，--batch 8 + expandable_segments 防 OOM）
  agront        : AutoModelForMaskedLM（InstaDeepAI/agro-nucleotide-transformer-1b，本地权重；1B 参数、EsmForMaskedLM；6-mer 非重叠分词，先按 N 切分，pad6 补 N；max_position_embeddings=1026）
  plantcad2     : AutoModelForMaskedLM（kuleshov-group/PlantCAD2-Large-l48-d1536，本地权重；植物预训练、694M 参数、Mamba2/d_model 1536/48 层、单碱基 vocab 8、RC 等变（rcps）、输入窗 8,192bp，架构同 Caduceus 系 ⇒ forward 不传 attention_mask、pad6=False）
输出: {out_dir}/{train,test}_emb.npy 与 {train,test}_y.npy

关键坑：
  - HF 走 hf-mirror：HF_ENDPOINT=https://hf-mirror.com；离线缓存 + 各模型各自 transformers 版本
  - Caduceus/PlantCaduceus forward 不接受 attention_mask（代码里已排除）
  - dnabert2 的 max_len=512 是模型位置编码上限（config.max_position_embeddings=512）；DNABERT-2 走 BPE 分词，512/600bp 数据均有约 4 倍余量，仅当序列超过约 2,800bp 时才会截断。
  - 长序列(>700bp) 16G 显存溢出：--batch 8 + PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  - 数据加载剔除含 N 序列（read_fa 内过滤）

环境（env）：
  - caduceus  env（transformers 4.38）：caduceus / plantcaduceus / dnabert2 均可用
  - ntv2     env（transformers 4.32）：nucleotide-transformer-v2 / agront
  - 命令形如：HF_ENDPOINT=https://hf-mirror.com /path/to/miniconda3/envs/caduceus/bin/python 评测_大模型嵌入.py ...

用法:
  HF_ENDPOINT=https://hf-mirror.com <env-python> 评测_大模型嵌入.py \
      --model <hf_id> --kind <dnabert2|ntv2|caduceus|plantcaduceus> \
      --train_dir $ECCDNA_ROOT/04_datasets/gh_single_all_512/train \
      --test_dir $ECCDNA_ROOT/04_datasets/gh_single_all_512/test \
      --out_dir $ECCDNA_ROOT/05_results/gh_single_all_512/caduceus
"""
import argparse
import os

import numpy as np
import torch
from transformers import AutoConfig, AutoModel, AutoModelForMaskedLM, AutoTokenizer
from Bio import SeqIO

BATCH = 32

KINDS = {
    "dnabert2": dict(model_cls="AutoModel", pad6=False, max_len=512, force_attn_dropout=True),
    "ntv2":     dict(model_cls="AutoModelForMaskedLM", pad6=True, max_len=None, force_attn_dropout=False),
    "caduceus":     dict(model_cls="AutoModelForMaskedLM", pad6=False, max_len=None, force_attn_dropout=False),
    "plantcaduceus": dict(model_cls="AutoModelForMaskedLM", pad6=False, max_len=None, force_attn_dropout=False),
    "agront":        dict(model_cls="AutoModelForMaskedLM", pad6=True, max_len=None, force_attn_dropout=False),
    "plantcad2":     dict(model_cls="AutoModelForMaskedLM", pad6=False, max_len=None, force_attn_dropout=False),
}


def read_fa(folder):
    pos = [str(r.seq).upper() for r in SeqIO.parse(os.path.join(folder, "positive.fa"), "fasta") if "N" not in str(r.seq)]
    neg = [str(r.seq).upper() for r in SeqIO.parse(os.path.join(folder, "negative.fa"), "fasta") if "N" not in str(r.seq)]
    seqs = pos + neg
    y = np.array([1] * len(pos) + [0] * len(neg), dtype=np.int64)
    return seqs, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF 模型 id")
    ap.add_argument("--kind", required=True, choices=list(KINDS))
    ap.add_argument("--train_dir", help="训练集目录（--test-only 时可不填）")
    ap.add_argument("--test_dir", help="测试集目录（--train-only 时可不填）")
    ap.add_argument("--train-only", action="store_true", help="只提取训练集嵌入")
    ap.add_argument("--test-only", action="store_true", help="只提取测试集嵌入")
    ap.add_argument("--out_dir", default=".")
    ap.add_argument("--batch", type=int, default=32, help="批大小；长序列(>700bp)溢出 16G 时可调小(如 8)")
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"],
                    help="推理精度；默认 fp32（与其他模型同口径）。bf16 仅用于算力受限模型（如 PlantCAD2），"
                         "实测提速 3.5×、需在结果表披露口径差异")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    cfg_k = KINDS[args.kind]

    print("加载模型:", args.model)
    config = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    if cfg_k["force_attn_dropout"]:
        config.attention_probs_dropout_prob = 0.1  # DNABERT-2 强制标准注意力
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    cls = AutoModel if cfg_k["model_cls"] == "AutoModel" else AutoModelForMaskedLM
    model = cls.from_pretrained(args.model, config=config, trust_remote_code=True)
    if args.dtype == "bf16":
        model = model.to(torch.bfloat16)
    if torch.cuda.is_available():
        model = model.cuda()
    model.eval()
    print("模型就绪:", model.device, "参数 %.1fM" % (sum(p.numel() for p in model.parameters()) / 1e6))

    jobs = []
    if not args.test_only:
        if not args.train_dir:
            raise SystemExit("--train-only 需要 --train_dir")
        jobs.append(("train", args.train_dir))
    if not args.train_only:
        if not args.test_dir:
            raise SystemExit("--test-only 需要 --test_dir")
        jobs.append(("test", args.test_dir))
    for name, d in jobs:
        seqs, y = read_fa(d)
        print("[%s] 序列 %d（正%d 负%d），长度示例 %d" % (name, len(seqs), int(y.sum()), len(y) - int(y.sum()), len(seqs[0])))
        if cfg_k["pad6"]:  # NT-v2 6-mer 需要长度是 6 的倍数
            seqs = [s + "N" * ((6 - len(s) % 6) % 6) for s in seqs]
        embs = []
        for i in range(0, len(seqs), args.batch):
            batch = seqs[i:i + args.batch]
            kw = dict(return_tensors="pt", padding=True, truncation=True)
            if cfg_k["max_len"]:
                kw["max_length"] = cfg_k["max_len"]
            inp = tokenizer(batch, **kw)
            ids = inp["input_ids"].to(model.device)
            attn = inp.get("attention_mask", (ids != tokenizer.pad_token_id).long()).to(model.device)
            m_kw = {"output_hidden_states": True}
            if args.kind not in ("caduceus", "plantcaduceus", "plantcad2"):   # Mamba 系 forward 不接受 attention_mask
                m_kw["attention_mask"] = attn
            with torch.no_grad():
                out = model(ids, **m_kw)
            hs = out.hidden_states[-1] if getattr(out, "hidden_states", None) else out[0]
            mask = attn.unsqueeze(-1).float()
            emb = (hs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            embs.append(emb.cpu().float().numpy())
        E = np.vstack(embs)
        print("[%s] 嵌入 %s" % (name, E.shape))
        np.save(os.path.join(args.out_dir, "%s_emb.npy" % name), E)
        np.save(os.path.join(args.out_dir, "%s_y.npy" % name), y)
    print("完成 ->", args.out_dir)


if __name__ == "__main__":
    main()
