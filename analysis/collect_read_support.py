"""Collect held-out AUROC from the completed read-support-bin runs."""
import argparse
import csv
from pathlib import Path
import re
import sys

models = {
    "plantcad": "PlantCaduceus", "caduceus": "Caduceus-Ph",
    "dnabert2": "DNABERT-2", "ntv2": "NT-v2", "cnn": "CNN",
    "deepbind": "DeepBind", "4merlr": "4merLR",
}
bins = {"0": "rc0†", "1-2": "1–2 reads", "3-4": "3–4 reads",
        "5-7": "5–7 reads", "8-14": "8–14 reads", "ge15": "≥15 reads"}

def extract(path, model):
    if model == "cnn":
        pattern, file = r"^[ \t]*AUC:\s*([0-9.]+)", "auc.txt"
    elif model in ("deepbind", "4merlr"):
        pattern, file = r"^auc:\s*([0-9.]+)", "自检结果.txt"
    else:
        pattern, file = r"^RF\s*:\s*AUC=([0-9.]+)", "results.txt"
    text = (path / file).read_text(encoding="utf-8-sig")
    if model in ("deepbind", "4merlr"):
        verdict = re.search(r"^verdict:\s*([A-Z_]+)", text, re.M)
        if verdict is None:
            raise ValueError(f"No verdict in {path}")
        if verdict.group(1) != "OK":
            return "N/A"
    numbers = re.findall(pattern, text, re.M)
    if not numbers:
        raise ValueError(f"No AUROC in {path / file}")
    return f"{float(numbers[-1]):.4f}"

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--datasets", type=Path, required=True)
    a = p.parse_args()
    datasets = [ln.strip() for ln in a.datasets.read_text().splitlines() if ln.strip()]
    if len(set(datasets)) != 36:
        raise ValueError("Expected six unique datasets per material")
    groups = {}
    for ds in datasets:
        prefix, b = ds.rsplit("_rc", 1)
        groups.setdefault(prefix, {})[b] = ds
    out = csv.writer(sys.stdout)
    out.writerow(["Dataset", "Model", "Analysis", "Setting", "AUROC"])
    for prefix, rows in groups.items():
        if set(rows) != set(bins):
            raise ValueError(f"Incomplete support bins for {prefix}")
        sp = prefix.split("_", 1)[0]
        for model, name in models.items():
            for b, label in bins.items():
                out.writerow(["Os" if sp == "Rice" else sp, name, "Read-support stratum",
                              label, extract(a.results / rows[b] / model, model)])

if __name__ == "__main__":
    main()

