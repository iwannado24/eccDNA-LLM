#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""token_count_masking_20261123.py —— zt #579②：换 N 遮蔽对各分词器 token 数的影响（CPU，无 GPU）。

复现 18_评测_扰动分析.py 的测试子集（test/positive.fa 过滤含 N 后 random.Random(42).sample 200 条），
对原版与 50 个遮蔽变体（20bp→N，步进 10，start=0..490）逐条分词计 token 数。
计数约定与 10_评测_大模型嵌入.py 一致：AutoTokenizer(trust_remote_code) 默认调用（含特殊记号），len(input_ids)。
输出：每配置 1 行 summary + 50 行 position 的 TSV。
用法（分别在各模型环境）：
  ~/miniconda3/envs/cnn/bin/python      token_count_masking_20261123.py --models dnabert2 --out <dir>
  ~/miniconda3/envs/ntv2/bin/python     token_count_masking_20261123.py --models ntv2 --out <dir>
  ~/miniconda3/envs/caduceus/bin/python token_count_masking_20261123.py --models caduceus plantcaduceus --out <dir>
"""
import argparse
import json
import os

WORK = os.path.abspath(os.environ.get("ECCDNA_ROOT", "."))
import random

DATASETS = {
    "Gh": os.path.join(WORK, '04_datasets/Gh_union_512_N_S'),
    "Ga": os.path.join(WORK, '04_datasets/Ga_union_512_N_S'),
    "Gr": os.path.join(WORK, '04_datasets/Gr_union_512_N_S'),
    "F1": os.path.join(WORK, '04_datasets/F1_union_512_N_S'),
    "At": os.path.join(WORK, '04_datasets/At_union_512_N_S_D250'),
    "Rice": os.path.join(WORK, '04_datasets/Rice_union_512_N_S_D2000'),
}
HFHUB = os.environ.get("HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub"))
SNAP = {
    "dnabert2": ("models--zhihan1996--DNABERT-2-117M", "7bce263b15377fc15361f52cfab88f8b586abda0"),
    "ntv2": ("models--InstaDeepAI--nucleotide-transformer-v2-500m-multi-species", "06615c1660c892fc199840c18123f8385b3542a8"),
    "caduceus": ("models--kuleshov-group--caduceus-ph_seqlen-131k_d_model-256_n_layer-16", "b0477522ac5d044ad03578aa724ec8e4bdbd405b"),
    "plantcaduceus": ("models--kuleshov-group--PlantCaduceus_l32", "e624c13c3d35415348b854c87a218893b23564f7"),
}


def read_test_pos(ds_dir):
    seqs, name, buf = [], None, []
    with open(os.path.join(ds_dir, "test", "positive.fa")) as f:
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
    seqs = [s for s in seqs if "N" not in s]
    rng = random.Random(42)
    idx = rng.sample(range(len(seqs)), min(200, len(seqs)))
    return [seqs[i] for i in idx], len(seqs)


def model_path(key):
    d, c = SNAP[key]
    p = os.path.join(HFHUB, d, "snapshots", c)
    assert os.path.isdir(p), p
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.makedirs(args.out, exist_ok=True)
    from transformers import AutoTokenizer
    windows = [(s, s + 20) for s in range(0, 500, 10)]
    for key in args.models:
        tok = AutoTokenizer.from_pretrained(model_path(key), trust_remote_code=True, local_files_only=True)
        outp = os.path.join(args.out, "tokencount_%s.tsv" % key)
        with open(outp, "w", encoding="utf-8", newline="\n") as f:
            f.write("kind\tdataset\tposition_start\tn_seq\tnative_mean\tnative_min\tnative_max\t"
                    "masked_mean\tmasked_min\tmasked_max\tdelta_mean\tdelta_maxabs\n")
            for sp, ds in DATASETS.items():
                seqs, n_total = read_test_pos(ds)
                nat = [len(tok(s)["input_ids"]) for s in seqs]
                nm = sum(nat) / len(nat)
                mm_all, mmin_all, mmax_all, deltas = [], [], [], []
                for s0, e0 in windows:
                    masked = [len(tok(x[:s0] + "N" * 20 + x[e0:])["input_ids"]) for x in seqs]
                    mm = sum(masked) / len(masked)
                    dmax = max(abs(m - n0) for m, n0 in zip(masked, nat))
                    f.write("position\t%s\t%d\t%d\t%.2f\t%d\t%d\t%.2f\t%d\t%d\t%+.2f\t%+.2f\n" % (
                        sp, s0, len(seqs), nm, min(nat), max(nat), mm, min(masked), max(masked),
                        mm - nm, dmax))
                    mm_all.append(mm)
                    mmin_all.append(min(masked))
                    mmax_all.append(max(masked))
                    deltas.append(dmax)
                f.write("summary\t%s\tall\t%d\t%.2f\t%d\t%d\t%.2f\t%d\t%d\t%+.2f\t%+.2f\n" % (
                    sp, len(seqs), nm, min(nat), max(nat), sum(mm_all) / len(mm_all),
                    min(mmin_all), max(mmax_all), sum(mm_all) / len(mm_all) - nm, max(deltas)))
                print("[ok] %s %s native=%.1f masked=%.1f delta=%+.2f maxabs=%+.2f" % (
                    key, sp, nm, sum(mm_all) / len(mm_all), sum(mm_all) / len(mm_all) - nm, max(deltas)))
        print("[done]", key, "->", outp)


if __name__ == "__main__":
    main()
