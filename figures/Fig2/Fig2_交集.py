# -*- coding: utf-8 -*-
"""Fig. 2c–h: exact intersections of callers on main chromosomes, ≤50 kb."""
import argparse
from decimal import Decimal
import shutil
from pathlib import Path
from runpy import run_path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PATHS = run_path(str(Path(__file__).resolve().parents[1] / "_paths.py"))
WORKBOOK = PATHS["TABLES"] / "附表1-4_数据集检出与稳定性.xlsx"
OUTPUT_DIR = PATHS["OUTPUT"]
MATERIALS = ("Gh", "Ga", "Gr", "F1", "AT", "Rice")
TOOLS = ("CM", "CF", "EF")
COMBINATIONS = ((0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2))
REGIONS = ("CM only", "CF only", "EF only", "CM∩CF only", "CM∩EF only",
           "CF∩EF only", "Three-tool intersection")
AUDIT_REGIONS = ("Only Circle-Map", "Only Circle_finder", "Only ecc_finder",
                 "CM and CF only", "CM and EF only", "CF and EF only", "All three callers")
INK = "#000000"
TOTAL_FILL = "#D9D9D9"
SINGLE_FILL, MULTI_FILL = run_path(str(Path(__file__).with_name("项目配色.py")))["INTERSECTION_COLORS"]
GRID = "#E4EEF4"
WIDTH_MM, HEIGHT_MM = 300, 185


def count(value):
    result = Decimal(str(value).replace(",", ""))
    if not result.is_finite() or result < 0 or result != result.to_integral_value():
        raise ValueError(f"Invalid locus count: {value}")
    return int(result)


def load_table(sheet):
    table = pd.read_excel(WORKBOOK, sheet_name=sheet, header=1)
    table["Dataset"] = table["Dataset"].replace({"At": "AT", "TAIR10": "AT", "Os": "Rice"})
    table = table[table["Dataset"].isin(MATERIALS)]
    if sorted(table["Dataset"]) != sorted(MATERIALS):
        raise ValueError(f"{sheet} requires exactly one row per material")
    return table.set_index("Dataset")


def load_inputs():
    overlaps = load_table("附表3")
    totals = load_table("附表2")
    audit = pd.read_excel(WORKBOOK, sheet_name="附表3b_三工具交集核对", header=1)
    audit_rows = audit.loc[audit["Method"].eq("U2a")].to_dict("records")
    dataset_keys = {"At": "AT", "Os": "Rice"}
    audits = {dataset_keys.get(row["Dataset"], row["Dataset"]): row for row in audit_rows}
    if len(audit_rows) != len(MATERIALS) or set(audits) != set(MATERIALS):
        raise ValueError("U2a requires exactly one row per material")
    inputs = {}
    for material in MATERIALS:
        row = overlaps.loc[material]
        values = tuple(count(row[region]) for region in REGIONS)
        union = sum(values)
        audit_row = audits[material]
        recorded_unions = (count(row["Total loci"]),
                           count(totals.loc[material, "Main-chromosome loci ≤50 kb"]),
                           count(audit_row["Union ≤50 kb"]))
        if not union or any(union != total for total in recorded_unions):
            raise ValueError(f"{material}: inconsistent union {union}, {recorded_unions}")
        if values != tuple(count(audit_row[region]) for region in AUDIT_REGIONS):
            raise ValueError(f"{material}: workbook intersection counts disagree with U2a")
        caller_totals = []
        for index, tool in enumerate(("Circle-Map", "Circle_finder", "ecc_finder")):
            subtotal = sum(value for value, members in zip(values, COMBINATIONS) if index in members)
            if subtotal != count(totals.loc[material, tool]):
                raise ValueError(f"{material}: inconsistent {tool} count {subtotal}")
            caller_totals.append(subtotal)
        inputs[material] = (values, union, caller_totals)
    return inputs


def axis_count(value):
    if value >= 1_000_000:
        return f"{value / 1_000_000:g}M"
    if value >= 1_000:
        return f"{value / 1_000:g}k"
    return str(value)


def draw_totals(fig, slot, matrix, caller_totals):
    totals = fig.add_subplot(slot, sharey=matrix)
    peak = max(caller_totals)
    magnitude = 10 ** int(np.floor(np.log10(peak)))
    limit = next(step * magnitude for step in (1, 2, 5, 10) if step * magnitude >= peak)
    totals.barh(range(3), caller_totals, height=.50, color=TOTAL_FILL, edgecolor=INK, lw=.5)
    totals.set(xlim=(limit, 0), xticks=(limit, 0), xticklabels=(axis_count(limit), "0"))
    totals.spines[["top", "left", "right"]].set_visible(False)
    totals.tick_params(axis="y", left=False, labelleft=False)
    totals.tick_params(axis="x", length=2.5, pad=2)
    totals.set_title("Caller totals", loc="right", fontsize=10, pad=3)
    for row, value in enumerate(caller_totals):
        totals.annotate(f"{value:,}", (0, row), xycoords=totals.get_yaxis_transform(),
                        xytext=(-4, 0), textcoords="offset points",
                        va="center", ha="right", clip_on=False)


def draw_panel(fig, slot, letter, values, union, caller_totals, axis_max,
               panel_fontsize=14, panel_weight="normal", clear_grid=False):
    cells = slot.subgridspec(2, 2, height_ratios=(4.02, 1), width_ratios=(1, 2.2),
                             hspace=.105, wspace=.22)
    bars = fig.add_subplot(cells[0, 1])
    matrix = fig.add_subplot(cells[1, 1], sharex=bars)
    x = np.arange(len(values))
    percentages = np.array(values) / union * 100
    bounds = slot.get_position(fig)
    fig.text(bounds.x0, bounds.y1 + .018, letter, fontsize=panel_fontsize,
             fontweight=panel_weight, va="center")
    bars.set(xlim=(-.83, 6.83), ylim=(0, axis_max), yticks=np.arange(0, axis_max + 1, 20),
             ylabel="Share of union (%)")
    bars.tick_params(axis="x", bottom=True, labelbottom=False, length=2.5)
    bars.tick_params(axis="y", left=True, labelleft=True, length=2.5, pad=2)
    bars.set_axisbelow(True)
    bars.grid(axis="y", color=GRID, linewidth=.5)
    bars.spines[["top", "right"]].set_visible(False)
    bars.bar(x, percentages, width=.64, zorder=3,
             color=[SINGLE_FILL if len(group) == 1 else MULTI_FILL for group in COMBINATIONS])

    background = dict(fc="white", ec="none", boxstyle="square,pad=.10") if clear_grid else None
    labels = [bars.annotate(f"{value:,}", (col, height), xytext=(0, 3),
                            textcoords="offset points", ha="center", va="bottom", bbox=background)
              for col, (height, value) in enumerate(zip(percentages, values))]
    matrix.set_ylim(2.55, -.55)
    matrix.set_axis_off()
    for index, tool in enumerate(TOOLS):
        matrix.text(-.95, index, tool, ha="right", va="center", fontsize=10)
    for col, members in enumerate(COMBINATIONS):
        if len(members) > 1:
            matrix.plot([col, col], [members[0], members[-1]], color=INK, lw=.5)
        matrix.scatter([col] * 3, range(3), s=11, linewidths=.5, edgecolors=INK,
                       facecolors=[INK if i in members else "#FFFFFF" for i in range(3)], zorder=3)
    draw_totals(fig, cells[1, 0], matrix, caller_totals)
    return bars, labels


def separate_labels(fig, groups, avoid_bars=False):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for axes, labels in groups:
        occupied = [patch.get_window_extent(renderer) for patch in axes.patches] if avoid_bars else []
        for label in labels:
            bounds = label.get_window_extent(renderer).expanded(1.20, 1.12)
            while any(bounds.overlaps(previous) for previous in occupied):
                x, y = label.get_position()
                label.set_position((x, y + 9.5))
                bounds = label.get_window_extent(renderer).expanded(1.20, 1.12)
            if bounds.ymax > axes.bbox.ymax:
                raise ValueError("Count label exceeds the plot. Increase common y-axis headroom.")
            occupied.append(bounds)


def make_figure(panel_fontsize=14, panel_weight="normal", clear_grid=False):
    inputs = load_inputs()
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 8, "font.weight": "normal",
        "axes.linewidth": .5, "xtick.major.width": .5, "ytick.major.width": .5,
        "axes.labelsize": 10, "axes.labelpad": 6, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.edgecolor": INK, "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4))
    grid = fig.add_gridspec(2, 3, left=.084, right=.966, top=.916, bottom=.093,
                           wspace=.25, hspace=.27)
    peak = max(max(values) / union * 100 for values, union, _ in inputs.values())
    axis_max = int(np.ceil((peak + 10) / 20) * 20)
    groups = []
    for i, material in enumerate(MATERIALS):
        values, union, caller_totals = inputs[material]
        groups.append(draw_panel(fig, grid[i // 3, i % 3],
                                 chr(ord("c") + i), values, union, caller_totals, axis_max,
                                 panel_fontsize, panel_weight, clear_grid))
    separate_labels(fig, groups, avoid_bars=clear_grid)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    fig = make_figure()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / "Fig2_交集"
    pdf = stem.with_suffix(".pdf")
    fig.savefig(pdf)
    fig.savefig(stem.with_suffix(".svg"))
    shutil.copyfile(pdf, stem.with_suffix(".ai"))
    if args.preview:
        fig.savefig(args.preview, dpi=300)
    plt.close(fig)
    print("Checked 42 intersections, 18 caller totals and 6 unions.")


if __name__ == "__main__":
    main()
