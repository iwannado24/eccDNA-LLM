"""Generate the official vector Fig4.pdf from per-figure extracts.

NOTE: the inputs are raw intermediate data and are NOT included in the
supplementary tables (Table S1-S15) supplied with the manuscript.
"""
from pathlib import Path
from runpy import run_path

from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from matplotlib.ticker import FuncFormatter
from scipy.cluster.hierarchy import dendrogram

HERE = Path(__file__).resolve().parent
LAYOUT = run_path(str(HERE / "Fig4_v2.py"))
DATA = run_path(str(HERE / "Fig4_聚类数据.py"))
OUTPUT = run_path(str(HERE.parent / "_paths.py"))["OUTPUT"] / "Fig4.pdf"
SPECIES_COLORS = dict(zip(DATA["PLATE"]["MATERIALS"], DATA["PLATE"]["COLORS"], strict=True))
GROUP_COLORS = {"Cotton group": "#586573", "A. thaliana": SPECIES_COLORS["At"],
                "O. sativa": SPECIES_COLORS["Os"]}
MARKER_AREA = 14
DISTANCE_TICKS = FuncFormatter(lambda value, _: f"{value * 1000:g}")


def draw(data):
    fig = LAYOUT["plt"].figure(figsize=(LAYOUT["WIDTH"] / 25.4, 121 / 25.4))
    top = fig.add_gridspec(1, 4, left=.112, right=.971, bottom=.590,
                           top=.917, wspace=.48)
    bottom = fig.add_gridspec(1, 4, left=.112, right=.971, bottom=.157,
                              top=.446, wspace=.48)
    panel_font = FontProperties(family=LAYOUT["FONT_MAIN"], size=9, weight="normal")
    headings = []
    scatter_peak = max(max(heights) for _, _, heights in data.values())
    scatter_limits = (-scatter_peak * .055, scatter_peak * 1.12)
    scatter_ticks, _ = LAYOUT["ticks"](scatter_limits[1])
    for index, (model, (tree_matrix, divergence, heights)) in enumerate(data.items()):
        tree_ax = fig.add_subplot(top[0, index])
        tree = dendrogram(tree_matrix, no_plot=True)
        for xs, ys in zip(tree["dcoord"], tree["icoord"]):
            tree_ax.plot(xs, ys, color=LAYOUT["INK"], lw=.65, solid_capstyle="butt", solid_joinstyle="miter")
        labels = [DATA["SPECIES"][int(i)] for i in tree["ivl"]]
        tree_ax.set_yticks(range(5, 60, 10), ["Os" if s == "Rice" else s for s in labels])
        tree_ax.tick_params(axis="y", length=0, pad=4, labelsize=8, labelleft=True, labelright=False)
        tree_ax.spines["left"].set_visible(False)
        peak = tree_matrix[-1, 2]
        tree_ax.set_xlim(0, peak * 1.07)
        tree_ax.set_ylim(0, 60)
        values, _ = LAYOUT["ticks"](peak)
        tree_ax.set_xticks(values)
        tree_ax.xaxis.set_major_formatter(DISTANCE_TICKS)

        points_ax = fig.add_subplot(bottom[0, index])
        coordinates = dict.fromkeys(zip(divergence, heights, strict=True))
        assert len(divergence) == 15
        points_ax.grid(axis="y", color="#DDE2E6", lw=.45)
        points_ax.set_xlim(-8, 165)
        points_ax.set_xticks([0, 50, 100, 150])
        points_ax.set_ylim(*scatter_limits)
        points_ax.set_yticks(scatter_ticks)
        points_ax.yaxis.set_major_formatter(DISTANCE_TICKS)
        groups = {group: [] for group in GROUP_COLORS}
        for (first, second), time, distance in zip(DATA["PAIRS"], divergence, heights, strict=True):
            species = {DATA["SPECIES"][first], DATA["SPECIES"][second]}
            group = "O. sativa" if "Os" in species else "A. thaliana" if "At" in species else "Cotton group"
            groups[group].append((time, distance))
        coordinate_colors = {}
        for group, pairs in groups.items():
            for pair in pairs:
                assert coordinate_colors.setdefault(pair, GROUP_COLORS[group]) == GROUP_COLORS[group]
        points_ax.scatter(*zip(*coordinates), s=MARKER_AREA,
                          color=[coordinate_colors[pair] for pair in coordinates],
                          edgecolors="white", linewidths=.35, zorder=3)
        for group, offset, alignment in (
            ("Cotton group", (-4, 15), "left"),
            ("A. thaliana", (9, 8), "center"),
            ("O. sativa", (-7, 9), "right"),
        ):
            anchor = max(groups[group], key=lambda pair: pair[1])
            points_ax.annotate(group, anchor, xytext=offset, textcoords="offset points",
                               ha=alignment, va="center", fontsize=7, color=LAYOUT["INK"],
                               fontstyle="normal" if group == "Cotton group" else "italic")
        if index == 0:
            points_ax.set_ylabel("Cophenetic distance (×10$^{-3}$)", fontsize=8, labelpad=2.5)
        for ax, letter in ((tree_ax, "abcd"[index]), (points_ax, "efgh"[index])):
            glyph = TextPath((0, 0), letter, prop=panel_font).get_extents()
            shift = -glyph.x0
            letter_label = ax.annotate(letter, (0, 1), xycoords="axes fraction", xytext=(shift, 3),
                        textcoords="offset points", va="bottom", fontproperties=panel_font)
            if ax is tree_ax:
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
    fig.text(.545, .499, "Cosine distance at merge (×10$^{-3}$)", ha="center", fontsize=8)
    fig.text(.545, .077, "Divergence time (Mya)", ha="center", fontsize=8)
    return fig


def main():
    LAYOUT["setup"]()
    fig = draw(DATA["load_inputs"]())
    fig.savefig(OUTPUT)
    LAYOUT["plt"].close(fig)


if __name__ == "__main__":
    main()
