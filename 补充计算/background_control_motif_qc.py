#!/usr/bin/env python3
"""Calculate S7c motif-hit rates with the published PFM set and scanner."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import random

from qc_neg2_step1_gc import DS, ROOT, STRATS, read_fasta


HERE = Path(__file__).resolve().parent


def load_scanner():
    path = HERE.parent / "06_负样本_基序植入_v2.py"
    spec = importlib.util.spec_from_file_location("motif_insertion", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def hit_rate(records, specs, scanner):
    if not records:
        raise ValueError("empty FASTA")
    hits = 0
    for _, seq in records:
        center = len(seq) // 2
        zone = seq[max(0, center - 100):center + 100].upper()
        hits += any(scanner.spec_hit(zone, spec) for spec in specs)
    return 100 * hits / len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motifs", type=Path, default=HERE / "background_control_motif_sets.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--targets", action="store_true", help="also calculate full train/test positive-set target hit rates")
    args = parser.parse_args()
    configs = json.loads(args.motifs.read_text(encoding="utf-8"))
    scanner = load_scanner()
    rows, targets = [], []
    for species, dataset in DS.items():
        config = configs[{"At": "AT", "Rice": "Rice-27"}.get(species, species)]
        specs = scanner.build_motif_specs(config["consensus"], config["pfm"], 4.0, dict.fromkeys("ACGT", 0.25))
        for strategy in STRATS:
            directory = Path(ROOT) / f"{dataset}_{strategy}" / "test"
            rng = random.Random(42)
            samples = {}
            for key in ("negative", "positive"):
                records = read_fasta(str(directory / f"{key}.fa"))
                samples[key] = rng.sample(records, min(5000, len(records)))
            pos, neg = [hit_rate(samples[key], specs, scanner) for key in ("positive", "negative")]
            rows.append((species, strategy, len(samples["positive"]), len(samples["negative"]),
                         round(pos, 2), round(neg, 2), round(pos - neg, 2)))
        if args.targets:
            for part in ("train", "test"):
                records = read_fasta(str(Path(ROOT) / dataset / part / "positive.fa"))
                targets.append((species, part, len(records), hit_rate(records, specs, scanner)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for output, header, records in (
        (args.out, ("species", "strategy", "n_positive", "n_negative", "positive_pct", "negative_pct", "delta_pp"), rows),
        (args.out.with_name(f"{args.out.stem}_targets.tsv"), ("species", "split", "n_positive", "hit_pct"), targets),
    ):
        if records:
            with output.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
                writer.writerow(header)
                writer.writerows(records)


if __name__ == "__main__":
    main()
