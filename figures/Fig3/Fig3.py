"""Compose Fig. 3 at A4 scale from the project's sequence-feature tables."""
from pathlib import Path
from runpy import run_path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import transforms
from matplotlib.colors import Normalize
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import Patch, PathPatch, Rectangle
from matplotlib.textpath import TextPath
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd
from openpyxl import load_workbook

PATHS = run_path(str(Path(__file__).resolve().parents[1] / "_paths.py"))
WORKBOOK = PATHS["TABLES"] / "附表5_序列特征.xlsx"
OUTPUT = PATHS["OUTPUT"] / "Fig3.pdf"
MATERIALS = ("Gh", "Ga", "Gr", "F1", "At", "Os")
FILE_KEYS = ("Gh", "Ga", "Gr", "F1", "AT", "Rice-27")
PALETTE = run_path(str(Path(__file__).resolve().parents[1] / "项目配色.py"))
COLORS = PALETTE["MATERIAL_COLORS"]
INK = "#172735"
MOTIF_ROW_TINT = "#F6EBD7"
W, H = 210 / 25.4 * 72, 297 / 25.4 * 72
BOX_STYLE = {"color": "#000000", "linewidth": .5}
BOX_ARGS = dict(patch_artist=True, showfliers=False, medianprops=BOX_STYLE,
                whiskerprops=BOX_STYLE, capprops=BOX_STYLE, boxprops={"edgecolor": "#000000", "linewidth": .5})


def axes(fig, x, y, w, h):
    ax = fig.add_axes((x/W, 1-(y+h)/H, w/W, h/H))
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2.4, pad=3)
    return ax


def words(fig, x, y, value, size=10, **kwargs):
    return fig.text(x/W, 1-y/H, value, fontsize=size, va="center", **kwargs)


def header(fig, x, y, letter):
    words(fig, x, y, letter, 14)


def materials(ax):
    ax.set_xticks(range(6), MATERIALS)
    ax.set_xlim(-.57, 5.57)


def panel_a(fig):
    header(fig, 23, 25, "a")
    ax = axes(fig, 58, 55, 138, 159)
    lengths = pd.read_excel(WORKBOOK, sheet_name="附表5d_位点长度逐位点", usecols=["species", "length"])
    arrays = [lengths.loc[lengths.species == key, "length"] for key in FILE_KEYS]
    expected_medians = (3794, 2546, 1883, 1854, 748, 503)
    assert tuple(round(float(a.median())) for a in arrays) == expected_medians
    boxes = ax.boxplot(arrays, positions=range(6), widths=.55, **BOX_ARGS)
    for patch, color in zip(boxes["boxes"], COLORS, strict=True):
        patch.set_facecolor(color)
    ax.set_yscale("log")
    ax.set_ylim(8, 20000)
    ax.set_yticks([10,100,1000,10000], ["1","2","3","4"])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylabel("log$_{10}$(length/bp)", fontsize=11.5)
    materials(ax)


def panel_b(fig, book_rows):
    header(fig, 220, 25, "b")
    headers = ("CDS", "Intron + UTR", "Promoter (exclusive)", "Intergenic region")
    records = {{"AT":"At","Rice":"Os"}.get(r[0],r[0]): r for r in book_rows if r[0] in (*MATERIALS, "AT", "Rice")}
    for i,(name,column) in enumerate(zip(headers,(5,9,13,17),strict=True)):
        ax = axes(fig, 254 + 170*(i%2), 51 + 97*(i//2), 143, 65)
        folds = [float(records[m][column]) for m in MATERIALS]
        ax.bar(range(6),folds,width=.58,color=COLORS,zorder=2)
        ax.axhline(1,color="#4D6676",ls=(0,(4,3)),lw=.5,zorder=3)
        ax.set_title(name,fontsize=10,pad=5)
        ax.set_ylim(0,5.4)
        ax.set_yticks((0,1,2,3,4,5))
        materials(ax)
        for x,value in enumerate(folds):
            y = max(1, value)
            ax.annotate(f"{value:.2f}", (x,y), ha="center", va="bottom",
                        xytext=(0,2),textcoords="offset points",fontsize=8)
        if i%2:
            ax.tick_params(axis="y",left=False,labelleft=False)
            ax.spines["left"].set_visible(False)
    words(fig,224,138,"Fold enrichment",10,rotation=90,ha="center")
    baseline = plt.Line2D([0], [0], color="#4D6676", ls=(0,(4,3)), lw=.5,
                              label="1× expected from genomic coverage")
    fig.legend(handles=[baseline], loc="center", bbox_to_anchor=(411/W, 1-240/H),
               frameon=False, fontsize=9, handlelength=2)


def panel_c(fig):
    header(fig,23,257,"c")
    ax = axes(fig, 53, 306, 119, 113)
    values = []
    micro = pd.read_excel(WORKBOOK, sheet_name="附表5e_微同源逐窗口")
    for key in FILE_KEYS:
        lengths = micro.loc[micro["物种"] == key, "micro_len_max"]
        values.append([(lengths==k).mean()*100 for k in (2,3,4)]+[(lengths>=5).mean()*100])
    baseline = np.zeros(6)
    for i,(name,color) in enumerate(zip(("2","3","4","5–10"),("#C9E2DF","#7DB9B7","#3C8993","#244F70"))):
        segment=np.asarray(values)[:,i]
        ax.bar(range(6),segment,bottom=baseline,width=.58,color=color,label=name)
        baseline += segment
    materials(ax)
    ax.set_ylim(0,12)
    ax.set_yticks((0,5,10))
    ax.set_ylabel("Training windows (%)")
    ax.legend(title="Longest match (bp)",title_fontsize=10,fontsize=8,ncol=4,
              loc="lower left",bbox_to_anchor=(-.1,1.015),handlelength=.85,
              handletextpad=.35,columnspacing=.6,frameon=False,borderpad=0)


def panel_d(fig, significance_rows):
    header(fig,199,257,"d")
    ax = axes(fig, 228, 306, 119, 113)
    summary=pd.read_excel(WORKBOOK, sheet_name="附表5g_GC背景统计")
    bg=summary[summary["特征"]=="GC背景"].set_index("统计量")
    fields={"q1":"背景Q1(%)","med":"背景中位数(%)","q3":"背景Q3(%)",
            "whislo":"背景须线下界(%)","whishi":"背景须线上界(%)"}
    stats=[{out:float(bg.at[field,key]) for out,field in fields.items()} for key in FILE_KEYS]
    gc = pd.read_excel(WORKBOOK, sheet_name="附表5f_GC逐窗口")
    windows = [gc.loc[gc["物种"] == key, "gc_pct"] for key in FILE_KEYS]
    x=np.arange(6)
    back=ax.bxp(stats,positions=x-.16,widths=.25,**BOX_ARGS)
    observed=ax.boxplot(windows,positions=x+.16,widths=.25,**BOX_ARGS)
    fills=("#D9EAF0","#8FC4C0")
    for boxes,fill in zip((back,observed),fills):
        for box in boxes["boxes"]:
            box.set_facecolor(fill)
    tests={{"AT":"At","Rice":"Os"}.get(r[1],r[1]):r[6] for r in significance_rows
           if str(r[0]).startswith("GC 偏移")}
    assert set(tests)==set(MATERIALS)
    for i,name in enumerate(MATERIALS):
        upper=max(back["caps"][2*i+1].get_ydata()[0],observed["caps"][2*i+1].get_ydata()[0])
        y=upper+5
        p=float(str(tests[name]).removeprefix("<").strip())
        star="***" if p<.001 else "**" if p<.01 else "*" if p<.05 else "ns"
        ax.plot([i-.16,i-.16,i+.16,i+.16],[y-1,y,y,y-1],color=INK,lw=.5)
        ax.text(i,y+1.5,star,ha="center",va="bottom",fontsize=8)
    materials(ax)
    ax.set_ylim(12,93)
    ax.set_yticks((25,50,75))
    ax.set_ylabel("GC content (%)")
    ax.legend(handles=[Patch(facecolor=fill,edgecolor=INK,lw=.5,label=label)
                       for fill,label in zip(fills,("Background","Target"))],
              loc="lower left",bbox_to_anchor=(-.13,1.025),ncol=2,frameon=False,
              handlelength=.9,columnspacing=.8,handletextpad=.35,borderpad=0)

def panel_e(fig):
    header(fig,361,257,"e")
    matrix=pd.read_excel(WORKBOOK, sheet_name="附表5h_基序家族矩阵", keep_default_na=False)
    sequences=("AYAYATAYATAT","RRRRRRRRRRRR","CACGVYCGTGTG","GCTTASTAAGCT",
               "TCTCTCTC","GARTCTATTTTC","GAACTTACCTCG","GGGGTGTTACAV",
               "CACTTDGTGTGC","TAGGGTTT","WKGRCTAAATTG","TTGAAGCTTB","TGATGA","CCAAAA")
    accepted=matrix[matrix.report=="ok"]
    assert all(accepted[accepted.rep_consensus==s].material.nunique()>=3 for s in sequences)
    entries=matrix.set_index(["rep_consensus","material"])
    ax=axes(fig,361,301,211,251)
    ax.set(xlim=(0,211),ylim=(13.5,-.5))
    ax.axis("off")
    starts=[101+(i+.5)*110/6 for i in range(6)]
    cmap=plt.get_cmap("Blues")
    norm=Normalize(0,6,clip=True)
    words(fig,361,288,"ID",8)
    words(fig,384,288,"Consensus",8)
    for y,seq in enumerate(sequences):
        if y%2:
            ax.axhspan(y-.5,y+.5,color=MOTIF_ROW_TINT,lw=0)
        ax.text(1,y,f"F{y+1:02d}",ha="left",va="center",fontsize=8)
        for pos,char in enumerate(seq):
            ax.text(24+5.55*pos,y,char,ha="center",va="center",fontsize=8)
        for x,key in zip(starts,FILE_KEYS,strict=True):
            row=entries.loc[(seq,key)]
            if row.report == "ok":
                ax.scatter(x,y,s=3+row.target_pct/100*96,color=cmap(norm(row.log2)),
                           linewidths=0,zorder=2)
            elif row.report == "zero_bg":
                ax.scatter(x,y,s=14,marker="x",color="#B34734",linewidths=.5,zorder=2)
            elif row.report == "not_reported":
                ax.scatter(x,y,s=8,facecolor="white",edgecolor="#8CA6B5",
                           linewidths=.5,zorder=2)
            else:
                raise ValueError(f"Unexpected motif report status: {row.report}")
    for x,name in zip(starts,MATERIALS,strict=True):
        words(fig,361+x,560,name,8,ha="center")
    words(fig,361,579,"log2 ratio",9)
    cb=axes(fig,413,574,156,8)
    cb.set(xlim=(0,6),ylim=(0,1))
    for i in range(96):
        cb.add_patch(Rectangle((i/16,0),1/16+.009,1,facecolor=cmap(i/95),lw=0))
    cb.set_xticks(range(7))
    cb.set_yticks([])
    cb.tick_params(length=0,pad=2)
    cb.spines[:].set_visible(False)
    words(fig,361,614,"Target (%)",9)
    size=axes(fig,416,604,153,22)
    size.set(xlim=(-.32,3.32),ylim=(0,1))
    size.axis("off")
    for i,value in enumerate((1,10,50,100)):
        size.scatter(i,.72,s=3+value/100*96,color=cmap(.55),linewidths=0)
        size.text(i,.04,str(value),ha="center",fontsize=8)
    status=axes(fig,361,633,211,14)
    status.set(xlim=(0,211),ylim=(0,1))
    status.axis("off")
    status.scatter(5,.5,s=8,facecolor="white",edgecolor="#8CA6B5",linewidths=.5)
    status.text(13,.5,"Not detected",va="center",fontsize=8)
    status.scatter(89,.5,s=14,marker="x",color="#B34734",linewidths=.5)
    status.text(98,.5,"No background occurrence",va="center",fontsize=8)


def panel_f(fig):
    header(fig,23,464,"f")
    pfm=pd.read_excel(WORKBOOK, sheet_name="附表5i_共享核心PFM")
    font=FontProperties(family="Arial",weight="normal")
    letters={base:TextPath((0,0),base,size=1,prop=font) for base in "ACGT"}
    base_colors=dict(zip("ACGT",("#2C9A78","#45689D","#BB762E","#C44E52")))
    for i,(material,title) in enumerate((("Gh","Gh · forward"),("Ga","Ga · rev. comp."),
                                        ("F1","F1 · forward"))):
        ax=axes(fig,53+99*i,505,87,99)
        rows=pfm[pfm.material==material].sort_values("core_pos")
        assert len(rows)==11
        ax.set_title(title,fontsize=10,pad=5)
        ax.set(xlim=(.5,11.5),ylim=(0,1.02))
        ax.set_xticks((1,6,11))
        ax.set_yticks((0,.25,.5,.75,1),("0","25","50","75","100"))
        if i:
            ax.tick_params(axis="y",left=False,labelleft=False)
            ax.spines["left"].set_visible(False)
        else:
            ax.set_ylabel("Base probability (%)")
        for row in rows.itertuples(index=False):
            frequencies={base:getattr(row,"p"+base) for base in letters}
            total=sum(frequencies.values())
            current=0
            for base,value in sorted(frequencies.items(),key=lambda item:item[1]):
                fraction=value/total
                if fraction<=.012:
                    continue
                path=letters[base]
                bounds=path.get_extents()
                trans=(transforms.Affine2D().translate(-bounds.x0-bounds.width/2,-bounds.y0)
                       .scale(.91/bounds.width,fraction/bounds.height)
                       .translate(row.core_pos,current)+ax.transData)
                ax.add_patch(PathPatch(path,transform=trans,facecolor=base_colors[base],edgecolor="none"))
                current+=fraction
    words(fig,194,631,"Position in shared core",10,ha="center")


def panel_g(fig):
    header(fig,23,660,"g")
    ax=axes(fig,53,692,516,103)
    background=pd.read_excel(WORKBOOK, sheet_name="附表5k_基因组AT本底").set_index("物种")["AT%"]
    composition = pd.read_excel(WORKBOOK, sheet_name="附表5j_逐位置碱基偏好")
    for key,material,color,style in zip(FILE_KEYS,MATERIALS,COLORS,PALETTE["MATERIAL_LINES"],strict=True):
        bases = composition.loc[composition["物种"] == key]
        offset=(bases.freq_A+bases.freq_T)*100-background[key]
        ax.plot(bases.pos_offset,offset,color=color,linestyle=style,lw=.65,label=material)
    ax.axhline(0,color=INK,lw=.5)
    ax.axvline(0,color="#7894A4",ls=(0,(2,3)),lw=.5)
    ax.set_xlim(-20,20)
    ax.set_xticks(range(-20,21,5))
    ax.set_xlabel("Distance from junction (bp)")
    ax.set_ylabel("ΔAT (pp)")
    ax.legend(loc="lower left",ncol=3,frameon=False,handlelength=1.25,
              columnspacing=.8,handletextpad=.4)


def build_fig3(output=OUTPUT):
    findfont("Arial",fallback_to_default=False)
    with plt.rc_context({"font.family":"Arial","font.size":8,"font.weight":"normal",
                         "axes.labelsize":10,"axes.linewidth":.5,"lines.linewidth":.5,
                         "xtick.major.width":.5,"ytick.major.width":.5,
                         "pdf.fonttype":42,"mathtext.fontset":"custom",
                         "mathtext.rm":"Arial","mathtext.it":"Arial:italic",
                         "mathtext.bf":"Arial:bold","mathtext.fallback":None,
                         "text.color":"black","axes.labelcolor":"black",
                         "xtick.color":"black","ytick.color":"black"}):
        workbook=load_workbook(WORKBOOK,read_only=True,data_only=True)
        try:
            enrichment=list(workbook["附表5c_四类互斥分区"].values)
            significance=list(workbook["附表5b_特征显著性"].values)
        finally:
            workbook.close()
        fig=plt.figure(figsize=(W/72,H/72),facecolor="white")
        panel_a(fig)
        panel_b(fig,enrichment)
        panel_c(fig)
        panel_d(fig,significance)
        panel_e(fig)
        panel_f(fig)
        panel_g(fig)
        fig.savefig(output,dpi=300)
        plt.close(fig)


if __name__=="__main__":
    build_fig3()