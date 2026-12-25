"""Generate Fig. 6 from Supplementary Tables 6 and 11d.

NOTE: the inputs are per-figure extracts; some are raw intermediate data
and are NOT included in the supplementary tables (Table S1-S15).
"""
from pathlib import Path
from runpy import run_path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

PLATE = run_path(str(Path(__file__).resolve().parents[1] / "_plate.py"))
OUTPUT = PLATE["OUTPUT"] / "Fig6.pdf"
COLORS, INK, MATERIALS = (PLATE[name] for name in ("COLORS", "INK", "MATERIALS"))
plate_axes = PLATE["plate_axes"]
plate_text = PLATE["plate_text"]

PRINT_WIDTH = 170                                   # mm, BIB double-column width
PLATE_PT = 778                                      # design width in points
SCALE = PRINT_WIDTH / (PLATE_PT / 72 * 25.4)        # shrink so 8 pt stays 8 pt at print size

plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.linewidth": .5,
                     "pdf.fonttype": 42, "text.color": "black", "axes.labelcolor": "black",
                     "xtick.color": "black", "ytick.color": "black",
                     "xtick.major.width": .5, "ytick.major.width": .5})


def grouped_transfer_figure(model, within, transfer, *, show_notes=True, title=True):
    s = SCALE
    fig = plt.figure(figsize=(PLATE_PT * s / 72, 430 * s / 72), facecolor="white")
    if title:
        plate_text(fig, 22 * s, 18 * s, f"{model} transfer across datasets", fontsize=12 * s)
    ax = plate_axes(fig, 70 * s, 88 * s, 685 * s, 268 * s)
    width = .79
    centers = []
    for i, train in enumerate(MATERIALS):
        group = i * 7.2
        centers.append(group + 2.5)
        for j, test in enumerate(MATERIALS):
            held_out = train == test
            value = within[model, train] if held_out else transfer[model, train, test]
            xpos = group + j
            ax.bar(xpos, value, width=width, color=COLORS[j], edgecolor=INK if held_out else "none",
                   linewidth=.55 * s, hatch="///" if held_out else None, zorder=2)
            ax.annotate(f"{value:.4f}", (xpos, value), xytext=(0, 3), textcoords="offset points",
                        fontsize=7.5, rotation=90, ha="center", va="bottom")
        if i < 5:
            ax.axvline(group + 6.1, lw=.6, color="#D3E0E8", zorder=0)
    ax.set(xlim=(-.7, centers[-1] + 3.2), ylim=(0, 1.07), ylabel="AUROC",
           yticks=(0, .2, .4, .6, .8, 1))
    ax.set_xticks(centers, MATERIALS)
    ax.tick_params(axis="x", length=0, pad=5, labelsize=9)
    ax.tick_params(axis="y", length=2, pad=3, labelsize=8)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DCE7EC", linewidth=.55)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Training dataset", fontsize=10, labelpad=7)
    palette = [Patch(facecolor=color, edgecolor="none", label=test)
               for test, color in zip(MATERIALS, COLORS, strict=True)]
    legend = fig.legend(handles=palette, loc="upper left", bbox_to_anchor=(.084, .975),
                        title="Test dataset", frameon=False, ncol=6, fontsize=8,
                        title_fontsize=10, columnspacing=1.2)
    legend._legend_box.align = "left"
    fig.legend(handles=[Patch(facecolor="white", edgecolor=INK, lw=.55, hatch="///", label="Within dataset"),
                        Patch(facecolor=COLORS[0], edgecolor="none", label="Across datasets")],
               loc="upper right", bbox_to_anchor=(.974, .970), ncol=2, frameon=False, fontsize=8.1)
    if show_notes:
        plate_text(fig, 71 * s, 397 * s, "Each bar uses the held-out test set of the dataset shown by its color.", fontsize=8)
        plate_text(fig, 71 * s, 414 * s, "Within-dataset AUROC (Table S6) and transfer AUROC (Table S11d). Os (Oryza sativa).", fontsize=8)
    return fig


if __name__ == "__main__":
    fig = grouped_transfer_figure("PlantCaduceus", *PLATE["load_transfer"](), show_notes=False, title=False)
    fig.savefig(OUTPUT)
    plt.close(fig)
