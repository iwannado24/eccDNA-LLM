#!/usr/bin/env python3
"""Recompute the descriptive tests for Supplementary Table 7d from S7b deltas."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import stats

from xfer_audit_20261020 import DATASET


MODEL_NAMES = {
    "cnn": "CNN", "deepbind": "DeepBind", "4merlr": "4merLR", "caduceus": "Caduceus-Ph",
    "ntv2": "NT-v2", "dnabert2": "DNABERT-2", "plantcaduceus": "PlantCaduceus",
}
CONTROLS = {"negGC": "GC-matched", "negREG4": "Four-region vs main", "negMOTIF": "Motif-insertion"}
TE_SPECIES = ("At", "Rice")   # 拟南芥、水稻的特征匹配对照保留 30% TE 诱饵，数据集名带 te30
SPECIES = ("Gh", "Ga", "Gr", "F1", "At", "Rice")

def read_deltas(path):
    if path.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook

        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            sheet = workbook["Table S7b"]
            return [tuple(row[:8]) for row in sheet.iter_rows(min_row=3, values_only=True)
                    if len(row) >= 8 and all(isinstance(value, (int, float)) for value in row[2:8])]
        finally:
            workbook.close()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, delimiter="\t")
        next(rows)
        return [(*row[:2], *map(float, row[2:8])) for row in rows]


def deltas_from_evaluation(paths):
    scores = {}
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                key = row["dataset"], row["model"]
                if key in scores:
                    raise ValueError(f"duplicate evaluation row {key}")
                scores[key] = None if row["status"] != "ok" else round(float(row["AUROC"]), 4)
    for suffix, label in CONTROLS.items():
        for model, model_name in MODEL_NAMES.items():
            deltas = []
            for species in SPECIES:
                parent = DATASET[species]
                tag = suffix + ("te30" if species in TE_SPECIES else "")
                before, after = scores[parent, model], scores[f"{parent}_{tag}", model]
                if before is None or after is None:
                    raise ValueError(f"{species}/{model}/{suffix}: a usable AUROC is required for S7d")
                deltas.append(round(after - before, 4))
            yield label, model_name, *deltas


def summarize(rows):
    strategies = {}
    for strategy, model, *values in rows:
        if len(values) != 6 or not np.isfinite(values).all():
            raise ValueError(f"{strategy}/{model}: expected six finite deltas")
        group = strategies.setdefault(strategy, {})
        if model in group:
            raise ValueError(f"duplicate {strategy}/{model}")
        group[model] = np.asarray(values, dtype=float)
    if len(strategies) != 3 or any(len(group) != 7 for group in strategies.values()):
        raise ValueError("expected three strategies and seven models per strategy")

    for strategy, group in strategies.items():
        entries = []
        for model, values in group.items():
            mean = values.mean()
            sd = values.std(ddof=1)
            t, p = stats.ttest_1samp(values, 0)
            wilcoxon = stats.wilcoxon(values, method="exact", alternative="two-sided").pvalue
            margin = stats.t.ppf(0.975, 5) * sd / np.sqrt(6)
            entries.append((strategy, model, 6, mean, sd, mean - margin, mean + margin, t, 5, p, wilcoxon))
        p_values = np.array([row[9] for row in entries])
        order = np.argsort(p_values)
        adjusted = np.minimum.accumulate((p_values[order] * 7 / np.arange(1, 8))[::-1])[::-1]
        q = np.empty(7)
        q[order] = np.minimum(adjusted, 1)
        for row, bh in zip(entries, q):
            p = row[9]
            marker = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
            yield (*row, bh, int(p < 0.05 / 7), marker)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--deltas", type=Path,
                        help="S7b workbook or TSV with strategy, model, Gh, Ga, Gr, F1, At, Rice columns")
    inputs.add_argument("--evaluation", type=Path, nargs="+",
                        help="evaluation TSV(s) with dataset, model, AUROC and status columns")
    parser.add_argument("--out-deltas", type=Path, help="also write the S7b input deltas as TSV")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    deltas = list(read_deltas(args.deltas) if args.deltas else deltas_from_evaluation(args.evaluation))
    rows = list(summarize(deltas))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("strategy", "model", "n", "mean_delta", "sd", "ci_low", "ci_high", "t", "df",
                         "p_t", "p_wilcoxon", "bh_q", "bonferroni_pass", "marker"))
        writer.writerows(rows)
    if args.out_deltas:
        args.out_deltas.parent.mkdir(parents=True, exist_ok=True)
        with args.out_deltas.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            writer.writerow(("strategy", "model", *SPECIES))
            writer.writerows(deltas)


if __name__ == "__main__":
    main()
