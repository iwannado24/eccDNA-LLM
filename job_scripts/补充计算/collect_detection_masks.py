"""Export per-dataset counts and library detection patterns for two merged-span limits."""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
from runpy import run_path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    base = args.data_root.resolve()
    os.environ["ECCDNA_ROOT"] = str(base)
    source = run_path(str(Path(__file__).parent / "fig1_collect_param.py"))
    names = ("Circle-Map", "Circle_finder", "ecc_finder")
    limits = (50_000, 1_000_000)
    with args.out.open("x", encoding="utf-8") as out:
        for species, cfg in source["SPECIES"].items():
            group = ("arab" if species == "TAIR10" else
                     os.environ.get("ECCDNA_RICE_INTERMEDIATE", "rice_20261019") if species == "Rice" else
                     "cotton")
            libraries = cfg["samples"]
            bits = {library: 1 << i for i, library in enumerate(libraries)}
            rows = defaultdict(list)
            raw = main_all = 0
            for library in libraries:
                path = base / "00_intermediate" / group / library / "combined.tsv"
                for chrom, start, end, tools in source["parse_combined"](path):
                    raw += 1
                    if re.fullmatch(cfg["mainre"], chrom):
                        rows[chrom].append((chrom, start, end, tools, library))
            stats = {limit: (Counter(), Counter()) for limit in limits}
            while rows:
                chrom, intervals = rows.popitem()
                loci = source["merge_loci"](intervals)[chrom]
                main_all += len(loci)
                for loc in loci:
                    span = loc["emax"] - loc["smin"]
                    if span > limits[-1]:
                        continue
                    tool_mask = sum(1 << i for i, tool in enumerate(names) if tool in loc["tools"])
                    lib_mask = sum(bits[library] for library in loc["samples"])
                    if not tool_mask or not lib_mask:
                        raise ValueError(f"No detection source for a {species} locus")
                    for limit, (intersections, patterns) in stats.items():
                        if span <= limit:
                            intersections[tool_mask] += 1
                            patterns[lib_mask] += 1
            for limit, (intersections, patterns) in stats.items():
                row = dict(sp=species, cap=limit, raw=raw, main_all=main_all,
                           union=sum(intersections.values()), libraries=libraries, masks=patterns,
                           exclusive=[intersections[i] for i in (1, 2, 4, 3, 5, 6, 7)],
                           tool_counts=[sum(n for i, n in intersections.items() if i & (1 << j))
                                        for j in range(3)])
                out.write(json.dumps(row) + "\n")
                out.flush()

if __name__ == "__main__":
    main()

