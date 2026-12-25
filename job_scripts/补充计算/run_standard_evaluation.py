#!/usr/bin/env python3
"""Run or summarize the seven-model evaluation on the six final datasets."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from xfer_audit_20261020 import DATASET, RES as AUDIT_RESULTS_ROOT, prob_sources


REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("ECCDNA_ROOT", ".")).resolve()
DATASET_ROOT = ROOT / "04_datasets"
RESULTS_ROOT = ROOT / "05_results"
BASELINES = {
    "cnn": ("09_评测_CNN基线_v2.py", "best_cnn_model.pth"),
    "deepbind": ("09_评测_DeepBind基线_v2.py", "best_deepbind_model.pth"),
    "4merlr": ("09_评测_4merLR基线.py", "best_logreg_model.pkl"),
}
MODELS = {
    "caduceus": ("kuleshov-group/caduceus-ph_seqlen-131k_d_model-256_n_layer-16", "CADUCEUS", 32),
    "dnabert2": ("zhihan1996/DNABERT-2-117M", "CNN", 32),
    "ntv2": ("InstaDeepAI/nucleotide-transformer-v2-500m-multi-species", "NTV2", 32),
    "plantcaduceus": ("kuleshov-group/PlantCaduceus_l32", "CADUCEUS", 8),
}
ORDER = ("Gh", "Ga", "Gr", "F1", "At", "Rice")
CONTROLS = ("negGC", "negREG4", "negMOTIF")   # 区域匹配为四分区（negREG4）
TE_SPECIES = ("At", "Rice")                  # 拟南芥、水稻的特征匹配对照保留 30% TE 诱饵，数据集名带 te30


def python_for(env):
    envs = Path(os.environ.get("CONDA_ENVS_DIR", Path.home() / "miniconda3" / "envs"))
    fallback = sys.executable if env == "CNN" else envs / env.lower() / "bin" / "python"
    return Path(os.environ.get(f"ECCDNA_PY_{env}", fallback)).resolve()


def launch(python, script, args, directory, log):
    directory.mkdir(parents=True, exist_ok=True)
    command = [python, REPO / script, *args]
    with (directory / log).open("w", encoding="utf-8") as stream:
        subprocess.run(command, cwd=directory, stdout=stream, stderr=subprocess.STDOUT, check=True)


def result_files(species, dataset):
    audit_root = Path(AUDIT_RESULTS_ROOT).resolve()
    paths = {kind: RESULTS_ROOT / Path(path).resolve().relative_to(audit_root)
             for kind, path in prob_sources(species).items()}
    if dataset == DATASET[species]:
        return paths
    root = RESULTS_ROOT / "background_controls" / dataset
    return {kind: root / kind / path.name for kind, path in paths.items()}


def evaluate(name, files):
    dataset = DATASET_ROOT / name
    arguments = ["--train_dir", dataset / "train", "--test_dir", dataset / "test"]
    for part in ("train", "test"):
        for name in ("positive.fa", "negative.fa"):
            path = dataset / part / name
            if not path.is_file():
                raise FileNotFoundError(path)
    for kind, path in files.items():
        out = path.parent
        print(name, kind, out, flush=True)
        if kind in BASELINES:
            script, model = BASELINES[kind]
            if not (path.is_file() and (out / model).is_file()):
                launch(python_for("CNN"), script, [*arguments, "--seq_len", "512", "--seed", "42"], out, "train.log")
        else:
            model_id, env, batch = MODELS[kind]
            embedding_files = [out / f"{part}_{item}.npy" for part in ("train", "test") for item in ("emb", "y")]
            if not all(file.is_file() for file in embedding_files):
                if path.exists():
                    raise ValueError(f"{path} exists but its embedding inputs are incomplete")
                model = os.environ.get(f"ECCDNA_MODEL_{kind.upper()}", model_id)
                launch(python_for(env), "10_评测_大模型嵌入.py",
                       [*arguments, "--model", model, "--kind", kind, "--batch", str(batch), "--out_dir", "."],
                       out, "emb.log")
            if not path.is_file():
                launch(python_for("CNN"), "11_评测_嵌入分类.py", ["--emb_dir", "."], out, "cls.log")


def summarize(species, name, files):
    labels = np.load(files["caduceus"].parent / "test_y.npy")
    if labels.ndim != 1 or set(labels) != {0, 1} or np.any(np.diff(labels.astype(int)) > 0):
        raise ValueError(f"{species}: expected binary labels in positive-then-negative FASTA order")
    for kind in MODELS:
        other = np.load(files[kind].parent / "test_y.npy")
        if not np.array_equal(labels, other):
            raise ValueError(f"{species}: {kind} test labels differ")
    for kind, path in files.items():
        probabilities = np.load(path)
        if probabilities.shape != labels.shape or not np.isfinite(probabilities).all():
            raise ValueError(f"{species}: invalid probability vector for {kind}: {path}")
        if np.any((probabilities < 0) | (probabilities > 1)):
            raise ValueError(f"{species}: scores for {kind} fall outside [0, 1]")
        tn, fp, fn, tp = confusion_matrix(labels, probabilities > 0.5, labels=[0, 1]).ravel()
        yield (
            species, name, kind, len(labels), roc_auc_score(labels, probabilities),
            average_precision_score(labels, probabilities), tn, fp, fn, tp,
            float(np.std(probabilities)), "collapsed" if np.std(probabilities) < 1e-5 else "ok",
        )


def main():
    global ROOT, REPO, DATASET_ROOT, RESULTS_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("species", nargs="*", metavar="SPECIES", help="Gh Ga Gr F1 At Rice (default: all)")
    parser.add_argument("--metrics-only", action="store_true", help="reuse existing probability files without training")
    parser.add_argument("--controls", nargs="+", choices=CONTROLS,
                        help="also evaluate named, already-built background-control datasets")
    parser.add_argument("--plan", action="store_true", help="list dataset and probability paths without writing")
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--results-root", type=Path)
    parser.add_argument("--scripts-dir", type=Path, default=REPO)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    ROOT = args.data_root.resolve()
    REPO = args.scripts_dir.resolve()
    DATASET_ROOT = (args.dataset_root or ROOT / "04_datasets").resolve()
    RESULTS_ROOT = (args.results_root or ROOT / "05_results").resolve()
    if args.out is None:
        args.out = RESULTS_ROOT / "standard_evaluation.tsv"
    chosen = args.species or ORDER
    if len(set(chosen)) != len(chosen) or any(species not in DATASET for species in chosen):
        parser.error("choose distinct members of Gh Ga Gr F1 At Rice")
    runs = [(species, DATASET[species]) for species in chosen]
    for suffix in dict.fromkeys(args.controls or ()):
        runs.extend((species, f"{DATASET[species]}_{suffix}" + ("te30" if species in TE_SPECIES else ""))  # 拟南芥、水稻的对照含 30% TE 诱饵（06 号脚本 --te 0.3），数据集名后缀 <对照>te30
                    for species in chosen)
    if args.plan:
        for species, name in runs:
            for model, path in result_files(species, name).items():
                print(species, name, model, path, sep="\t")
        return
    if not args.metrics_only:
        for species, name in runs:
            evaluate(name, result_files(species, name))
    rows = [row for species, name in runs for row in summarize(species, name, result_files(species, name))]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("species", "dataset", "model", "n_test", "AUROC", "AUPRC",
                         "TN", "FP", "FN", "TP", "prob_std", "status"))
        writer.writerows(rows)
    print(args.out)


if __name__ == "__main__":
    main()
