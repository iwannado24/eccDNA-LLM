"""Generate Fig4_v2.pdf with uniform scatter markers."""
import math
from pathlib import Path
from runpy import run_path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from scipy.cluster.hierarchy import dendrogram

HERE = Path(__file__).resolve().parent
OUTPUT = run_path(str(HERE.parent / "_paths.py"))["OUTPUT"] / "Fig4.pdf"
FONT_MAIN = "Arial"
FONT_CJK = "Microsoft YaHei"
INK = "#000000"
WIDTH = 180
FS_TICK, FS_LABEL = 6, 7.5
LW, LW_DATA = .375, .675
TICK_LEN = 1.875


def setup():
    plt.rcParams.update({
        "font.family": [FONT_MAIN, FONT_CJK], "font.weight": "normal", "font.size": FS_TICK,
        "axes.labelsize": FS_LABEL, "axes.titlesize": FS_LABEL, "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
        "legend.fontsize": FS_LABEL, "mathtext.fontset": "custom", "mathtext.rm": FONT_MAIN,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK,
        "axes.linewidth": LW, "xtick.major.width": LW, "ytick.major.width": LW, "xtick.minor.width": LW, "ytick.minor.width": LW,
        "xtick.major.size": TICK_LEN, "ytick.major.size": TICK_LEN, "xtick.direction": "out", "ytick.direction": "out",   # 刻度线在轴线外
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": LW_DATA, "lines.markersize": 1.95, "patch.linewidth": LW, "axes.grid": False,
        "legend.frameon": False, "legend.handlelength": 2.2, "axes.unicode_minus": True,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "savefig.facecolor": "white", "figure.facecolor": "white",
    })


def ticks(vmax, want=3):
    """从 0 到 vmax 的刻度：步长取 1、2、2.5、5 × 10ⁿ，约 want 段；返回 (刻度值, 不用科学计数的文字)。"""
    raw = vmax / (want + 0.5)
    mag = 10 ** math.floor(math.log10(raw))
    step = mag * next(s for s in (1, 2, 2.5, 5, 10) if s * mag >= raw)
    values = [0] + [step * k for k in range(1, int(vmax / step) + 1)]
    dec = max(0, -math.floor(math.log10(step)))
    return values, ["%.*f" % (dec, v) for v in values]


def draw(data, species):
    fig = plt.figure(figsize=(WIDTH / 25.4, 121 / 25.4))
    top = fig.add_gridspec(1, 4, left=.112, right=.971, bottom=.590,
                           top=.917, wspace=.48)
    bottom = fig.add_gridspec(1, 4, left=.112, right=.971, bottom=.157,
                              top=.423, wspace=.48)
    panel_font = FontProperties(family=FONT_MAIN, size=9, weight="normal")
    headings = []
    for index, (model, (tree_matrix, divergence, heights)) in enumerate(data.items()):
        tree_ax = fig.add_subplot(top[0, index])
        tree = dendrogram(tree_matrix, no_plot=True)
        for xs, ys in zip(tree["dcoord"], tree["icoord"]):
            tree_ax.plot(xs, ys, color=INK, lw=.65, solid_capstyle="butt", solid_joinstyle="miter")
        labels = [species[int(i)] for i in tree["ivl"]]
        tree_ax.set_yticks(range(5, 60, 10), ["Os" if s == "Rice" else s for s in labels])
        tree_ax.tick_params(axis="y", length=0, pad=4, labelsize=8, labelleft=True, labelright=False)
        tree_ax.spines["left"].set_visible(False)
        peak = tree_matrix[-1, 2]
        tree_ax.set_xlim(0, peak * 1.07)
        tree_ax.set_ylim(0, 60)
        values, labels = ticks(peak)
        tree_ax.set_xticks(values, labels)

        points_ax = fig.add_subplot(bottom[0, index])
        pairs = list(zip(divergence, heights))
        assert len(pairs) == 15
        coordinates = dict.fromkeys(pairs)
        points_ax.scatter(*zip(*coordinates), s=9,
                          color="#225873", edgecolors="white", linewidths=.45, zorder=3)
        points_ax.grid(axis="y", color="#DDE2E6", lw=.45)
        points_ax.set_xlim(-8, 165)
        points_ax.set_xticks([0, 50, 100, 150])
        points_ax.set_ylim(-max(heights) * .055, max(heights) * 1.11)
        values, labels = ticks(max(heights))
        points_ax.set_yticks(values, labels)
        if index == 0:
            points_ax.set_ylabel("Cophenetic distance", fontsize=8, labelpad=2.5)
        for ax, letter in ((tree_ax, "abcd"[index]), (points_ax, "efgh"[index])):
            glyph = TextPath((0, 0), letter, prop=panel_font).get_extents()
            shift = -glyph.x0
            letter_label = ax.annotate(letter, (0, 1), xycoords="axes fraction", xytext=(shift, 3),
                        textcoords="offset points", va="bottom", fontproperties=panel_font)
            ax.annotate(model, (.5, 1), xycoords="axes fraction", xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=8)
            headings.append(letter_label)
    first_scatter = fig.axes[1]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tick_left = min(label.get_window_extent(renderer).x0
                    for label in first_scatter.get_yticklabels() if label.get_visible())
    shift_points = (tick_left - first_scatter.bbox.x0) * 72 / fig.dpi - 1.75
    for label in headings:
        x, y = label.get_position()
        label.set_position((x + shift_points, y))
    fig.text(.545, .499, "Cosine distance at merge", ha="center", fontsize=8)
    fig.text(.545, .077, "Divergence time (Mya)", ha="center", fontsize=8)
    return fig


def main():
    data_module = run_path(str(HERE / "Fig4_聚类数据.py"))
    data = data_module["load_inputs"]()
    setup()
    fig = draw(data, data_module["SPECIES"])
    fig.savefig(OUTPUT)
    plt.close(fig)


if __name__ == "__main__":
    main()
