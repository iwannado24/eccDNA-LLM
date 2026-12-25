"""Draw Supplementary Figure S4 from the released Table S10 (three rows: a GC-matched, b Motif-insertion, c Four-region matched).\n"""
import argparse
from pathlib import Path
from textwrap import fill

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from openpyxl import load_workbook

from _paths import FORMAL_TABLES, OUTPUT

DATASETS = ("Gh", "Ga", "Gr", "F1", "At", "Os")
COLORS = ("#0072B2", "#56A8CC", "#E69F00", "#B4519A", "#009E73", "#544AA0")
MODELS = ("PlantCaduceus", "Caduceus-Ph", "DNABERT-2", "NT-v2", "CNN", "DeepBind", "4merLR")
CONTROLS = {
    "GC-matched": "GC-matched",
    "Motif-insertion": "Motif-insertion",
    "Four-region vs main": "Four-region matched",
}
ROW_MM = 18.15699658703072
TOP_MM, BOTTOM_MM = 27.36, 18.24
CAPTION_EXTRA = ("For Arabidopsis and rice, each control keeps the 30% TE decoys of the main benchmark (Table S10).")
META = {"CreationDate": None, "ModDate": None}        # no timestamps: the same data give the same file


def read_values(path):
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = workbook.active.values
        next(rows)
        header = next(rows)
        columns = [header.index(dataset) for dataset in DATASETS]
        values = {}
        for row in rows:
            key = row[:2]
            if key[0] in CONTROLS:
                if key in values:
                    raise ValueError(f"Repeated row: {key}")
                values[key] = [float(row[i]) for i in columns]
    finally:
        workbook.close()
    if values.keys() != {(c, m) for c in CONTROLS for m in MODELS}:
        raise ValueError("Table S10 must contain seven models for each control")
    if not np.isfinite(list(values.values())).all():
        raise ValueError("Non-finite ΔAUROC in Table S10")
    return values


def draw(values, path):
    plt.rcParams.update({"font.family": "Arial", "font.size": 7, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    n = len(CONTROLS)
    height = TOP_MM + BOTTOM_MM + n * ROW_MM + (n - 1) * .62 * ROW_MM
    fig, axes = plt.subplots(n, 7, figsize=(180/25.4, height/25.4), sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(left=.11, right=.985, top=1-TOP_MM/height, bottom=BOTTOM_MM/height, hspace=.62, wspace=.29)
    fig.text(.04,1 - 4.256 / height,"Supplementary Figure S4. AUROC change under background-window controls",
             fontsize=9, fontweight="bold", va="top")
    caption = ("Each point shows the AUROC of a model retrained with the indicated background control "
               "minus its main-benchmark AUROC for the same dataset (Table S10). "
               "The dashed line marks zero change. Positive windows are shared across settings.")
    caption += " " + CAPTION_EXTRA
    fig.text(.04,1 - 9.12 / height,fill(caption,113),fontsize=7.5,va="top")
    bottom = min(-.105, min(map(min,values.values()))-.005)
    top = max(.055, max(map(max,values.values()))+.005)
    for i, (control, label) in enumerate(CONTROLS.items()):
        x0, y1 = axes[i,0].get_position().x0, axes[i,0].get_position().y1
        fig.text(x0,y1+2.432/height,f"{chr(97+i)}  {label}",fontweight="bold",va="bottom")
        for j, model in enumerate(MODELS):
            ax = axes[i,j]
            ax.axhline(0,color="#696969",lw=.6,ls="--")
            ax.scatter(range(6),values[control,model],c=COLORS,s=10,linewidths=0,zorder=3)
            ax.set(xlim=(-.5,5.5),ylim=(bottom,top),yticks=[-.1,-.05,0,.05])
            ax.tick_params(length=2,labelsize=6,pad=2)
            if i==0:
                ax.set_title(model,fontsize=7,pad=17)
            ax.set_xticks(range(6),DATASETS,rotation=90)
    fig.supylabel("ΔAUROC",x=.018,fontsize=8)
    fig.savefig(path, metadata=META)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=FORMAL_TABLES / "Table_S10_Negative_Controls.xlsx")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    values = read_values(args.table)
    args.output.mkdir(parents=True, exist_ok=True)
    draw(values, args.output / "Figure S4.pdf")


if __name__ == "__main__":
    main()
