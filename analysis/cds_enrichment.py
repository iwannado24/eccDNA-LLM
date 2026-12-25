"""One-sided exact binomial CDS enrichment tests with Holm adjustment."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import binom

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("regions", type=Path, help="exclusive_regions.tsv")
    args = parser.parse_args()
    groups = defaultdict(list)
    with args.regions.open() as handle:
        for r in csv.DictReader(handle, delimiter="\t"):
            groups[r["species"]].append(r)
    values = []
    for sp, rows in groups.items():
        cds, = [r for r in rows if r["bin"] == "CDS"]
        n, k = int(cds["n_loci"]), int(cds["count"])
        p = int(cds["bg_bp"]) / sum(int(r["bg_bp"]) for r in rows)
        log_p = float(logsumexp(binom.logpmf(np.arange(k, n+1), n, p)) / math.log(10))
        values.append((log_p, sp, k, n, p))
    previous = -math.inf
    print("dataset\tcds_loci\ttotal_loci\tcds_fraction\tHolm_P")
    for i, (lp, sp, k, n, coverage) in enumerate(sorted(values)):
        previous = min(0, max(previous, lp + math.log10(len(values)-i)))
        e = math.floor(previous)
        sp = {"AT":"At","Rice-27":"Os"}.get(sp,sp)
        print(f"{sp}\t{k}\t{n}\t{coverage:.12g}\t{10**(previous-e):.3f}e{e}")

if __name__ == "__main__":
    main()

