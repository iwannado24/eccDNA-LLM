"""Load and check the model order and centroid-clustering data for Fig. 4."""
from pathlib import Path
from runpy import run_path

import numpy as np
from openpyxl import load_workbook
from scipy.cluster.hierarchy import cophenet, linkage
from scipy.stats import spearmanr

PLATE = run_path(str(Path(__file__).resolve().parents[1] / "_plate.py"))
BOOK = "Table S11.xlsx"  # per-figure extract; raw intermediate data, not in supplementary Tables S1-S15
table_rows = PLATE["table_rows"]
load_within = PLATE["load_within"]
ranked_models = PLATE["ranked_models"]
SPECIES = list(PLATE["MATERIALS"])
PAIRS = [(i, j) for i in range(len(SPECIES)) for j in range(i + 1, len(SPECIES))]


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def clades(z):
    """一棵 linkage 树的拓扑：各内节点包含的叶（物种下标）的集合。"""
    members = {i: {i} for i in range(len(z) + 1)}
    out = []
    for k, (a, b, h, n) in enumerate(z):
        members[len(z) + 1 + k] = members[int(a)] | members[int(b)]
        out.append(frozenset(members[len(z) + 1 + k]))
    return set(out)


def load_inputs():
    published = {
        row[0]: (float(row[3]), float(row[4]))
        for row in table_rows(BOOK, "Table S11b")[2:6]
    }
    audit = {row[0]: row for row in table_rows(BOOK, "Table S11h")[2:]}
    all_pairs = table_rows(BOOK, "Table S11g")[2:]
    out = {}
    for model in ranked_models(*load_within()):
        if model not in published:
            continue
        rows = [row for row in all_pairs if row[0] == model]
        require(len(rows) == len(PAIRS), f"{model}: expected 15 dataset pairs")
        cosine = np.zeros((len(SPECIES), len(SPECIES)))
        values = {}
        for _, first, second, distance, cophenetic, divergence in rows:
            i, j = SPECIES.index(first), SPECIES.index(second)
            cosine[i, j] = cosine[j, i] = distance
            values[frozenset((i, j))] = (cophenetic, divergence)
        heights, times = zip(*(values[frozenset(pair)] for pair in PAIRS), strict=True)
        heights = np.asarray(heights)
        tree = linkage(heights, method="average")
        require(np.max(np.abs(cophenet(tree) - heights)) <= 1e-9,
                f"{model}: reconstructed tree disagrees with stored distances")
        weighted = linkage(cosine[np.triu_indices(len(SPECIES), 1)], method="weighted")
        require(clades(tree) == clades(weighted), f"{model}: WPGMA topology disagrees")
        require(np.max(np.abs(cophenet(weighted) - heights)) <= 1e-6,
                f"{model}: WPGMA merge heights disagree")
        rho, original_p = published[model]
        require(abs(spearmanr(times, heights).statistic - rho) <= 0.00005 + 1e-9,
                f"{model}: Spearman rho differs from Supplementary Table 11b")
        require(audit[model][3:5] == (rho, original_p),
                f"{model}: archived export checks differ from Supplementary Table 11b")
        out[model] = (tree, list(times), list(heights))
    return out
