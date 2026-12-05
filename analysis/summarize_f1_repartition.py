#!/usr/bin/env python3
"""Write the numeric comparisons for S15, S15b, S15c and S15d as TSV files."""
import argparse
import csv
from pathlib import Path


MODELS = ("cnn", "deepbind", "4merlr", "caduceus", "ntv2", "dnabert2", "plantcaduceus")
METRICS = ("auc", "acc", "precision", "recall", "f1")
SPECIES = ("Gh", "Ga", "Gr", "At", "Rice")


def read_index(path, index_field):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = {}
        for row in csv.DictReader(stream, delimiter="\t"):
            key = (row[index_field], row["model"])
            if key in rows:
                raise ValueError(f"{path}: duplicate row {key}")
            rows[key] = row
        return rows


def write_table(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--repartitioned", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    old_auc = read_index(args.original / "xfer_summary.tsv", "pair")
    new_auc = read_index(args.repartitioned / "xfer_summary.tsv", "pair")
    old_gap = read_index(args.original / "xfer_delta_delong.tsv", "pair")
    new_gap = read_index(args.repartitioned / "xfer_delta_delong.tsv", "pair")
    within = read_index(args.repartitioned / "single_summary.tsv", "species")
    direction_pairs = [
        pair for sp in SPECIES
        for pair in ((f"{sp}-2-F1", f"{sp}-2-F1_1122"), (f"F1-2-{sp}", f"F1_1122-2-{sp}"))
    ]
    comparisons, gaps, singles = [], [], []
    for old, new in direction_pairs:
        for model in MODELS:
            a, b = float(old_auc[old, model]["auc"]), float(new_auc[new, model]["auc"])
            c, d = float(old_gap[old, model]["delta"]), float(new_gap[new, model]["delta"])
            comparisons.append((old, model, a, b, round(b - a, 4)))
            test = "changed (F1)" if old.endswith("-2-F1") else "unchanged"
            gaps.append((old, model, c, d, round(d - c, 4), new_gap[new, model]["delong_p"], test))
    for model in MODELS:
        for metric in METRICS:
            a, b = (float(within[sp, model][metric]) for sp in ("F1", "F1_1122"))
            singles.append((model, metric, a, b, round(b - a, 4)))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    comparison_header = ("transfer", "model", "original", "repartitioned", "change")
    write_table(args.out_dir / "s15_transfer_auroc.tsv", ("transfer", "model", "auroc"),
                [(pair, model, new) for pair, model, _, new, _ in comparisons])
    within_auc = [("F1 within-species", model, a, b, d) for model, metric, a, b, d in singles if metric == "auc"]
    write_table(args.out_dir / "s15b_auroc_comparison.tsv", comparison_header, within_auc + comparisons)
    write_table(args.out_dir / "s15c_gap_comparison.tsv", (*comparison_header, "delong_p", "test_set"), gaps)
    write_table(args.out_dir / "s15d_within_f1.tsv", ("model", "metric", "original", "repartitioned", "change"), singles)


if __name__ == "__main__":
    main()
