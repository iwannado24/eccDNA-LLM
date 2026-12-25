"""Render the <=1 Mb supporting-library distribution from the verified figure data."""
import json
from io import BytesIO
import os

import fitz
from pathlib import Path
from runpy import run_path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

paths = run_path(str(Path(__file__).with_name("_paths.py")))
data = json.loads((paths["TABLES"] / "fig2_s1_1Mb.json").read_text(encoding="utf-8"))
if data["max_merged_span_bp"] != 1_000_000:
    raise ValueError("Expected a 1 Mb post-merge span limit")
order = ("Gh", "Ga", "Gr", "F1", "At", "Os")
colors = ("#0072B2", "#56A8CC", "#E69F00", "#B4519A", "#009E73", "#544AA0")
totals = {row[0]: row[5] for row in data["s3"]}
plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "font.size": 7,
                     "axes.labelsize": 9, "axes.linewidth": .375,
                     "xtick.major.width": .375, "ytick.major.width": .375,
                     "xtick.major.size": 1.875, "ytick.major.size": 1.875})
fig, axes = plt.subplots(2, 3, figsize=(180/25.4, 141/25.4))
fig.subplots_adjust(left=.075, right=.985, bottom=.20, top=.82, wspace=.22, hspace=.65)
for i, (ax, sp, color) in enumerate(zip(axes.flat, order, colors)):
    pairs = sorted((int(n), k) for n, k in data["library_support"][sp].items())
    n, k = zip(*pairs)
    if sum(k) != totals[sp]:
        raise ValueError(f"{sp}: supporting-library counts do not reproduce the union")
    ax.bar(n, k, width=.75, color=color)
    ax.set_yscale("log")
    ax.set_ylim(100, 3e6)
    ax.set_yticks([100, 1000, 10000, 100000, 1000000], ["100", "1k", "10k", "100k", "1M"])
    ax.set_xlim(.2, max(n)+.8)
    ticks = list(range(1, max(n)+1)) if max(n)<=6 else [x for x in (1, 2, 3, 5, 10, 20) if x<max(n)]+[max(n)]
    ax.set_xticks(ticks)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=7, width=.5)
    ax.set_xlabel("Supporting libraries", fontsize=9)
    if i % 3 == 0:
        ax.set_ylabel("Loci", fontsize=9)
    ax.annotate("abcdef"[i], (0,1), xycoords="axes fraction", xytext=(-5,5),
                textcoords="offset points", fontsize=12, ha="right", va="bottom", annotation_clip=False)
    ax.annotate(sp, (0,1), xycoords="axes fraction", xytext=(3,5),
                textcoords="offset points", fontsize=9, ha="left", va="bottom", annotation_clip=False)
paths["OUTPUT"].mkdir(parents=True, exist_ok=True)
stream = BytesIO()
fig.savefig(stream, format="pdf")
caption = ("(a-f) Candidate extrachromosomal circular DNA (eccDNA) loci on main chromosomes with "
           "merged interval spans of at most 1 Mb, grouped by the number of supporting libraries. "
           "Panels follow Gh, Ga, Gr, F1, At and Os. The vertical axis is logarithmic. "
           "Gh, Gossypium hirsutum; Ga, Gossypium arboreum; Gr, Gossypium raimondii; "
           "F1, Ga × Gr hybrid; At, Arabidopsis thaliana; Os, Oryza sativa.")
fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
regular = fonts / "arial.ttf"
bold = fonts / "arialbd.ttf"
font = fitz.Font(fontfile=str(regular)) if regular.exists() else fitz.Font("helv")
with fitz.open(stream=stream.getvalue(), filetype="pdf") as chart, fitz.open() as pdf:
    source = chart[0]
    width = source.rect.width
    bottom = min(source.rect.height, max(b[3] for b in source.get_text("blocks")) + 10)
    lines = []
    current = ""
    for word in caption.split():
        combined = (current + " " + word).strip()
        if current and font.text_length(combined, fontsize=9) > width - 36:
            lines.append(current)
            current = word
        else:
            current = combined
    lines.append(current)
    header = 26 + 11 * len(lines)
    top = 29
    page = pdf.new_page(width=width, height=header+bottom-top)
    if regular.exists() and bold.exists():
        page.insert_font(fontname="ArialBody", fontfile=str(regular))
        page.insert_font(fontname="ArialBold", fontfile=str(bold))
        names = ("ArialBody", "ArialBold")
    else:
        names = ("helv", "hebo")
    page.insert_text((18,14), "Supplementary Figure S1. Locus support", fontsize=9, fontname=names[1])
    for i, line in enumerate(lines):
        page.insert_text((18,28+11*i), line, fontsize=9, fontname=names[0])
    page.show_pdf_page(fitz.Rect(0,header,width,header+bottom-top),chart,0,clip=fitz.Rect(0,top,width,bottom))
    pdf.save(paths["OUTPUT"] / "Figure S1.pdf", garbage=4, deflate=True, no_new_id=True)
plt.close(fig)

