"""Generate the AUROC-only Fig. 5 from Supplementary Table 9 (AUROC and AUPRC of the seven models)."""
from decimal import Decimal
from pathlib import Path
from runpy import run_path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from openpyxl import load_workbook

PATHS = run_path(str(Path(__file__).resolve().parents[1] / "_paths.py"))
FORMAL = PATHS["FORMAL_TABLES"]
OUTPUT = PATHS["OUTPUT"] / "Fig5.pdf"
MATERIALS = ("Gh", "Ga", "Gr", "F1", "At", "Os")
MODELS = ("CNN", "DeepBind", "4merLR", "Caduceus-Ph", "NT-v2", "DNABERT-2", "PlantCaduceus")
MODEL_SERIES = {"4merLR":"#687684", "CNN":"#9F5A13", "DeepBind":"#D29421",
                "PlantCaduceus":"#0072B2", "Caduceus-Ph":"#284369",
                "NT-v2":"#3195AA", "DNABERT-2":"#6555A2"}

plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.linewidth": .5,
                     "pdf.fonttype": 42, "text.color": "black", "axes.labelcolor": "black",
                     "xtick.color": "black", "ytick.color": "black",
                     "xtick.major.width": .5, "ytick.major.width": .5})


def table_rows(path):
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        return list(workbook.active.values)
    finally:
        workbook.close()


def normalize(name):
    return {"AT":"At", "Rice":"Os"}.get(name, name)


def load_within():
    rows = table_rows(FORMAL / "Table_S9_Model_Performance.xlsx")  # AUROC / AUPRC from the formal Supplementary Table S9 ('AUROC (union_N)', 'AUPRC')
    header = rows[1]
    auc_column, ap_column = header.index("AUROC (union_N)"), header.index("AUPRC")
    records = [(row[1], normalize(row[0]), float(row[auc_column]), float(row[ap_column]))
               for row in rows[2:] if len(row) > ap_column and row[1] in MODELS]
    within = {(model, material): value for model, material, value, _ in records}
    pr = {(model, material): value for model, material, _, value in records}
    assert set(within) == {(model, material) for model in MODELS for material in MATERIALS}
    assert set(pr) == set(within)
    assert all(0 < value <= 1 for value in (*within.values(), *pr.values()))
    assert [pr["Caduceus-Ph", material] for material in ("Gh", "Ga", "Gr")] == [.7509, .7474, .7649]
    return within, pr


def model_scores(within, pr):
    """Preserve the published order by mean AUROC and AUPRC across datasets."""
    return {
        model: sum(Decimal(str(table[model, material]))
                   for table in (within, pr) for material in MATERIALS) / (2*len(MATERIALS))
        for model in MODELS
    }


def ranked_models(within, pr):
    scores = model_scores(within, pr)
    return tuple(sorted(scores, key=lambda model: (-scores[model], model)))


def plate_axes(fig, x, y, width, height):
    """Add an axis at a position measured from the plate's top-left in points."""
    w, h = fig.get_size_inches()*72
    return fig.add_axes((x/w, 1-(y+height)/h, width/w, height/h))


def plate_text(fig, x, y, value, *, va="center", **kwargs):
    w, h = fig.get_size_inches()*72
    return fig.text(x/w, 1-y/h, value, va=va, **kwargs)


def plate_panel_heading(fig, x, y, index, title, fontsize, *, va="center"):
    plate_text(fig, x, y, chr(ord("a")+index), fontsize=14, fontweight="normal", va=va)
    plate_text(fig, x+17, y, title, fontsize=fontsize, va=va)


def build_fig5(output):
    within, pr = load_within()
    order = ranked_models(within, pr)
    colors = [MODEL_SERIES[model] for model in order]
    fig = plt.figure(figsize=(600 / 72, 361 / 72), facecolor="white")
    for index, material in enumerate(MATERIALS):
        cell_x = 15 + (index % 3) * 194
        cell_y = 41 + (index // 3) * 151
        plate_panel_heading(fig, cell_x, cell_y - 3, index, material, 10, va="baseline")
        ax = plate_axes(fig, cell_x + 52, cell_y + 20, 130, 101)
        values = [within[model, material] for model in order]
        ax.barh(range(7), [value - .5 for value in values], left=.5,
                height=.51, color=colors, zorder=2)
        ax.set(xlim=(.5, .90), xticks=(.5, .6, .7, .8, .9), ylim=(6.55, -.55))
        ax.set_yticks(range(7), order)
        ax.tick_params(axis="y", length=0, pad=3, labelsize=8)
        ax.tick_params(axis="x", length=2, pad=2, labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines["left"].set_color("#637785")
        ax.spines["bottom"].set_color("#637785")
        ax.set_title("AUROC", fontsize=10, pad=5)
    handles = [Patch(facecolor=MODEL_SERIES[model], edgecolor="none", label=model) for model in order]
    fig.legend(handles=handles, loc="lower right", bbox_to_anchor=(.985, .027),
               frameon=False, ncol=7, fontsize=8, borderaxespad=0)
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    build_fig5(OUTPUT)
