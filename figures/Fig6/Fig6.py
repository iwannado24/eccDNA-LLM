"""Generate Fig. 6 from Supplementary Tables 6 and 11d."""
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

plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.linewidth": .5,
                     "pdf.fonttype": 42, "text.color": "black", "axes.labelcolor": "black",
                     "xtick.color": "black", "ytick.color": "black",
                     "xtick.major.width": .5, "ytick.major.width": .5})


def grouped_transfer_figure(model, within, transfer, *, show_notes=True):
    fig=plt.figure(figsize=(778/72,350/72),facecolor="white")
    plate_text(fig,22,18,f"{model} transfer across datasets",fontsize=12)
    ax=plate_axes(fig,60,70,699,208)
    width=.79
    centers=[]
    for i,train in enumerate(MATERIALS):
        group=i*7.2
        centers.append(group+2.5)
        for j,test in enumerate(MATERIALS):
            held_out=train==test
            value=within[model,train] if held_out else transfer[model,train,test]
            xpos=group+j
            ax.bar(xpos,value,width=width,color=COLORS[j],edgecolor=INK if held_out else "none",
                   linewidth=.55,hatch="///" if held_out else None,zorder=2)
            ax.annotate(f"{value:.4f}",(xpos,value),xytext=(0,3),textcoords="offset points",
                        fontsize=8,rotation=90,ha="center",va="bottom")
        if i<5:
            ax.axvline(group+6.1,lw=.6,color="#D3E0E8",zorder=0)
    ax.set(xlim=(-.7,centers[-1]+3.2),ylim=(0,1.01),ylabel="AUROC",
           yticks=(0,.2,.4,.6,.8,1))
    ax.set_xticks(centers,MATERIALS)
    ax.tick_params(axis="x",length=0,pad=5,labelsize=9)
    ax.tick_params(axis="y",length=2,pad=3,labelsize=8)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#DCE7EC",linewidth=.55)
    ax.spines[["top","right"]].set_visible(False)
    ax.set_xlabel("Training dataset",fontsize=10,labelpad=7)
    palette=[Patch(facecolor=color,edgecolor="none",label=test)
             for test,color in zip(MATERIALS,COLORS,strict=True)]
    legend=fig.legend(handles=palette,loc="upper left",bbox_to_anchor=(.067,.888),title="Test dataset",
                     frameon=False,ncol=6,fontsize=8,title_fontsize=10,columnspacing=1.2)
    legend._legend_box.align="left"
    fig.legend(handles=[Patch(facecolor="white",edgecolor=INK,lw=.55,hatch="///",label="Within dataset"),
                        Patch(facecolor="#BFCAD3",edgecolor="none",label="Across datasets")],
               loc="upper right",bbox_to_anchor=(.979,.895),ncol=2,frameon=False,fontsize=8.1)
    if show_notes:
        plate_text(fig,61,323,"Each bar uses the held-out test set of the dataset shown by its color.",fontsize=8)
        plate_text(fig,61,337,"Within-dataset AUROC (Supplementary Table 6) and transfer AUROC (Supplementary Table 11d). Os (Oryza sativa).",fontsize=8)
    return fig


if __name__ == "__main__":
    fig = grouped_transfer_figure("PlantCaduceus", *PLATE["load_transfer"](), show_notes=False)
    fig.savefig(OUTPUT)
    plt.close(fig)
