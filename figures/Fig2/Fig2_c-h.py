"""Draw Fig. 2c–h from the verified caller-intersection counts."""

from pathlib import Path
from runpy import run_path
from tempfile import NamedTemporaryFile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


PATHS = run_path(str(Path(__file__).resolve().parents[1] / "_paths.py"))
INTERSECTIONS = Path(__file__).with_name("Fig2_交集.py")
OUTPUT = PATHS["OUTPUT"] / "Fig2_c-h.pdf"
WIDTH = 210 * 72 / 25.4
HEIGHT = 462
MARGIN, GUTTER = 8, 9
PANEL_WIDTH = (WIDTH - 2 * MARGIN - 2 * GUTTER) / 3
LINE_WIDTH = .5
INK = "#000000"
WHITE = "#FFFFFF"
TOTAL_FILL = "#EDF5FA"
GRID = "#E4EEF4"
# Give the longer counts room beside adjacent tall bars at A4 width.
COLUMN_CENTERS = (0, 1.15, 2.30, 3.45, 4.49, 5.32, 6.34)
BAR_WIDTH = .55


def align_count_labels(figure, axes):
    """Use the nearest clear position directly above each bar."""
    renderer = figure.canvas.get_renderer()
    bars = axes.patches
    labels = axes.texts
    if len(bars) != 7 or len(labels) != len(bars):
        raise ValueError("Expected one count label per intersection bar.")
    bar_bounds = [bar.get_window_extent(renderer) for bar in bars]
    placed = []
    label_gap = renderer.points_to_pixels(2.6)
    pairs = sorted(zip(bars, labels, strict=True), key=lambda pair: -pair[0].get_height())
    for _, label in pairs:
        bounds = label.get_window_extent(renderer)
        while (any(bounds.overlaps(box) for box in bar_bounds)
               or any(bounds.expanded(1 + 2 * label_gap / bounds.width, 1.05).overlaps(box)
                      for box in placed)):
            label.set_y(label.get_position()[1] + 1)
            bounds = label.get_window_extent(renderer)
            if bounds.ymax > axes.bbox.ymax:
                raise ValueError(f"Count label {label.get_text()} exceeds the plot.")
        placed.append(bounds)


def add_axes(figure, left, top, width, height):
    return figure.add_axes((left / WIDTH, 1 - (top + height) / HEIGHT,
                            width / WIDTH, height / HEIGHT))


def draw_panel(figure, index, inputs, style):
    row, column = divmod(index, 3)
    left = MARGIN + column * (PANEL_WIDTH + GUTTER)
    top = 6 + 230 * row
    combinations = style["COMBINATIONS"]
    values, union, caller_totals = inputs
    percentages = [count / union * 100 for count in values]
    figure.text(left / WIDTH, 1 - top / HEIGHT, "cdefgh"[index],
                fontsize=14, ha="left", va="top")

    plot_left = left + 48.5
    plot_width = PANEL_WIDTH - 53
    matrix_top = top + 173
    bars = add_axes(figure, plot_left, top + 24, plot_width, 143)
    bars.set(xlim=(-1.17, 6.63), ylim=(0, 80), xticks=COLUMN_CENTERS, yticks=range(0, 81, 20),
             ylabel="Share of union (%)")
    bars.spines[["top", "right"]].set_visible(False)
    bars.tick_params(axis="x", bottom=True, labelbottom=False)
    bars.set_axisbelow(True)
    bars.grid(axis="y", color=GRID, linewidth=LINE_WIDTH)
    bars.bar(COLUMN_CENTERS, percentages, width=BAR_WIDTH,
             color=[style["SINGLE_FILL"] if len(group) == 1 else style["MULTI_FILL"]
                    for group in combinations])
    for center, height, count in zip(COLUMN_CENTERS, percentages, values, strict=True):
        bars.annotate(f"{count:,}", (center, height), xytext=(0, 2.5),
                      textcoords="offset points", ha="center", va="bottom")

    matrix = add_axes(figure, plot_left, matrix_top, plot_width, 33)
    matrix.set(xlim=bars.get_xlim(), ylim=(2.55, -.55))
    matrix.set_axis_off()
    tool_label_x = (left + 49.5 - plot_left) / plot_width
    for index, tool in enumerate(style["TOOLS"]):
        matrix.text(tool_label_x, index, tool, transform=matrix.get_yaxis_transform(),
                    fontsize=10, ha="left", va="center")
    for center, members in zip(COLUMN_CENTERS, combinations, strict=True):
        if len(members) > 1:
            matrix.plot([center, center], [members[0], members[-1]], color=INK, lw=LINE_WIDTH)
        matrix.scatter([center] * 3, range(3), s=8, linewidths=LINE_WIDTH, edgecolors=INK,
                       facecolors=[INK if i in members else WHITE for i in range(3)], zorder=3)

    totals = add_axes(figure, left + 25, matrix_top, 22, 33)
    peak = max(caller_totals)
    magnitude = 10 ** (len(str(peak)) - 1)
    limit = next(step * magnitude for step in (1, 2, 5, 10) if step * magnitude >= peak)
    totals.set(xlim=(limit, 0), ylim=matrix.get_ylim(), xticks=(limit, 0),
               xticklabels=(style["axis_count"](limit), "0"))
    totals.spines[["top", "left", "right"]].set_visible(False)
    totals.tick_params(axis="y", left=False, labelleft=False)
    totals.barh(range(3), caller_totals, height=.46, color=TOTAL_FILL, edgecolor=INK,
                linewidth=LINE_WIDTH)
    for index, count in enumerate(caller_totals):
        totals.annotate(f"{count:,}", (0, index), xycoords=totals.get_yaxis_transform(),
                        xytext=(-3, 0), textcoords="offset points", ha="right", va="center")
    return bars


def make_figure():
    style = run_path(str(INTERSECTIONS))
    inputs = style["load_inputs"]()
    with plt.rc_context({
        "font.family": "Arial", "font.size": 8, "font.weight": "normal",
        "axes.labelsize": 10, "axes.labelpad": 3, "axes.linewidth": LINE_WIDTH,
        "xtick.major.width": LINE_WIDTH, "ytick.major.width": LINE_WIDTH,
        "xtick.major.size": 2, "ytick.major.size": 2,
        "xtick.major.pad": 2, "ytick.major.pad": 2, "pdf.fonttype": 42,
    }):
        figure = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), dpi=300, facecolor=WHITE)
        panels = [draw_panel(figure, index, item, style)
                  for index, item in enumerate(inputs.values())]
        figure.canvas.draw()
        for axes in panels:
            align_count_labels(figure, axes)
    return figure


def main():
    figure = make_figure()
    with NamedTemporaryFile(dir=OUTPUT.parent, suffix=".pdf", delete=False) as temporary:
        pending = Path(temporary.name)
    try:
        with plt.rc_context({"pdf.fonttype": 42}):
            figure.savefig(pending)
        pending.replace(OUTPUT)
    finally:
        plt.close(figure)
        pending.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
