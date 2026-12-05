"""Draw the two-column Fig. 2c–h variant at A4-equivalent width."""

from pathlib import Path
from runpy import run_path
from tempfile import NamedTemporaryFile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


LAYOUT = run_path(str(Path(__file__).with_name("Fig2_c-h.py")))
OUTPUT = LAYOUT["OUTPUT"].with_name("Fig2_c-h_v2.pdf")
WIDTH = LAYOUT["WIDTH"]
HEIGHT = 609
MARGIN, GUTTER = 15, 20
PANEL_WIDTH = (WIDTH - 2 * MARGIN - GUTTER) / 2


def add_axes(figure, left, top, width, height):
    return figure.add_axes((left / WIDTH, 1 - (top + height) / HEIGHT,
                            width / WIDTH, height / HEIGHT))


def draw_panel(figure, index, inputs, style):
    row, column = divmod(index, 2)
    left = MARGIN + column * (PANEL_WIDTH + GUTTER)
    top = 10 + 198 * row
    counts, union, caller_totals = inputs
    combinations = style["COMBINATIONS"]
    ink = LAYOUT["INK"]
    line = LAYOUT["LINE_WIDTH"]
    categories = range(7)
    percentages = [count / union * 100 for count in counts]
    figure.text(left / WIDTH, 1 - top / HEIGHT, "cdefgh"[index],
                fontsize=14, va="top")

    plot_left = left + 70
    plot_width = PANEL_WIDTH - 70
    plot_top, plot_height = top + 22, 124
    matrix_top, matrix_height = plot_top + plot_height + 7, 33

    bars = add_axes(figure, plot_left, plot_top, plot_width, plot_height)
    bars.set(xlim=(-.74, 6.58), ylim=(0, 80), xticks=categories, yticks=range(0, 81, 20),
             ylabel="Share of union (%)")
    bars.spines[["top", "right"]].set_visible(False)
    bars.tick_params(axis="x", bottom=True, labelbottom=False)
    bars.set_axisbelow(True)
    bars.grid(axis="y", color=LAYOUT["GRID"], linewidth=line)
    bars.bar(categories, percentages, width=.58,
             color=[style["SINGLE_FILL"] if len(group) == 1 else style["MULTI_FILL"]
                    for group in combinations])
    for center, height, count in zip(categories, percentages, counts, strict=True):
        bars.annotate(f"{count:,}", (center, height), xytext=(0, 2.5),
                      textcoords="offset points", ha="center", va="bottom")

    matrix = add_axes(figure, plot_left, matrix_top, plot_width, matrix_height)
    matrix.set(xlim=bars.get_xlim(), ylim=(2.55, -.55))
    matrix.set_axis_off()
    for caller, tool in enumerate(style["TOOLS"]):
        matrix.text(-2 / plot_width, caller, tool, transform=matrix.get_yaxis_transform(),
                    fontsize=10, ha="left", va="center")
    for center, members in zip(categories, combinations, strict=True):
        if len(members) > 1:
            matrix.plot([center, center], [members[0], members[-1]], color=ink, lw=line)
        matrix.scatter([center] * 3, range(3), s=8, linewidths=line, edgecolors=ink,
                       facecolors=[ink if caller in members else LAYOUT["WHITE"]
                                   for caller in range(3)], zorder=3)

    totals = add_axes(figure, left + 33, matrix_top, 31, matrix_height)
    peak = max(caller_totals)
    magnitude = 10 ** (len(str(peak)) - 1)
    limit = next(step * magnitude for step in (1, 2, 5, 10) if step * magnitude >= peak)
    totals.set(xlim=(limit, 0), ylim=matrix.get_ylim(), xticks=(limit, 0),
               xticklabels=(style["axis_count"](limit), "0"))
    totals.spines[["top", "left", "right"]].set_visible(False)
    totals.tick_params(axis="y", left=False, labelleft=False)
    totals.barh(range(3), caller_totals, height=.46, color=LAYOUT["TOTAL_FILL"],
                edgecolor=ink, linewidth=line)
    for caller, count in enumerate(caller_totals):
        totals.annotate(f"{count:,}", (0, caller), xycoords=totals.get_yaxis_transform(),
                        xytext=(-3, 0), textcoords="offset points", ha="right", va="center")
    return bars


def make_figure():
    style = run_path(str(LAYOUT["INTERSECTIONS"]))
    line = LAYOUT["LINE_WIDTH"]
    with plt.rc_context({
        "font.family": "Arial", "font.size": 8, "font.weight": "normal",
        "axes.labelsize": 10, "axes.labelpad": 3, "axes.linewidth": line,
        "xtick.major.width": line, "ytick.major.width": line,
        "xtick.major.size": 2, "ytick.major.size": 2,
        "xtick.major.pad": 2, "ytick.major.pad": 2, "pdf.fonttype": 42,
    }):
        figure = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), dpi=300,
                            facecolor=LAYOUT["WHITE"])
        panels = [draw_panel(figure, index, data, style)
                  for index, data in enumerate(style["load_inputs"]().values())]
        figure.canvas.draw()
        for bars in panels:
            LAYOUT["align_count_labels"](figure, bars)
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
