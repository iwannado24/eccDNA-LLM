"""Shared data, palette, and layout helpers for the 20261203 main figures."""
from decimal import Decimal
from pathlib import Path
from runpy import run_path

from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
PATHS = run_path(str(HERE / "_paths.py"))
TABLE, OUTPUT = PATHS["TABLES"], PATHS["OUTPUT"]
MATERIALS = ("Gh", "Ga", "Gr", "F1", "At", "Os")
PALETTE = run_path(str(Path(__file__).with_name("项目配色.py")))
COLORS = PALETTE["MATERIAL_COLORS"]
MODELS = ("CNN", "DeepBind", "4merLR", "Caduceus-Ph", "NT-v2", "DNABERT-2", "PlantCaduceus")
ARIAL = Path("C:/Windows/Fonts/arial.ttf")
INK, TEAL, GOLD, BLUE = "#172735", "#137F81", "#AA702F", "#45689D"
WHITE = "#FFFFFF"

def table_rows(file, sheet):
    workbook = load_workbook(TABLE / file, read_only=True, data_only=True)
    try:
        return list(workbook[sheet].values)
    finally:
        workbook.close()


def normalize(name):
    return {"AT":"At", "Rice":"Os"}.get(name, name)


def load_within():
    file = "附表6-10_模型性能与敏感性.xlsx"
    auc = table_rows(file, "附表6")
    ap = table_rows(file, "附表6b_AUPRC")
    auc_rows = {normalize(row[0]): row for row in auc[2:] if normalize(row[0]) in MATERIALS}
    ap_rows = {row[0]: row for row in ap[2:] if row[0] in MODELS}
    ap_headers = tuple(normalize(value) for value in ap[1])
    within = {(model, material): float(str(auc_rows[material][auc[1].index(model)]).split()[0])
              for model in MODELS for material in MATERIALS}
    pr = {(model, material): float(ap_rows[model][ap_headers.index(material)])
          for model in MODELS for material in MATERIALS}
    assert all(0 < value <= 1 for value in (*within.values(), *pr.values()))
    assert [pr["Caduceus-Ph", material] for material in ("Gh", "Ga", "Gr")] == [.7509, .7474, .7649]
    return within, pr


def model_scores(within, pr):
    """The twelve equally weighted cells per model in Fig. 4."""
    return {
        model: sum(Decimal(str(table[model, material]))
                   for table in (within, pr) for material in MATERIALS) / (2*len(MATERIALS))
        for model in MODELS
    }


def ranked_models(within, pr):
    scores = model_scores(within, pr)
    return tuple(sorted(scores, key=lambda model: (-scores[model], model)))


def plate_axes(fig, x, y, width, height):
    """Add an axis at a position measured from the plate's top-left in points."""
    w, h = fig.get_size_inches()*72
    return fig.add_axes((x/w, 1-(y+height)/h, width/w, height/h))


def plate_text(fig, x, y, value, *, va="center", **kwargs):
    w, h = fig.get_size_inches()*72
    return fig.text(x/w, 1-y/h, value, va=va, **kwargs)


def plate_panel_heading(fig, x, y, index, title, fontsize, *, va="center"):
    plate_text(fig, x, y, chr(ord("a")+index), fontsize=14, fontweight="normal", va=va)
    plate_text(fig, x+17, y, title, fontsize=fontsize, va=va)


def load_transfer():
    within, _ = load_within()
    records = table_rows("附表11_跨物种迁移.xlsx", "附表11d_30方向全模型")
    data = {}
    for _,train,test,model,auc,baseline,*_ in records[2:]:
        if model not in MODELS:
            continue
        train,test = normalize(train),normalize(test)
        key = model,train,test
        if key in data or train == test:
            raise ValueError(f"Invalid or duplicate transfer: {key}")
        if abs(baseline-within[model,test]) > .000051:
            raise ValueError(f"Inconsistent within-dataset AUROC: {key}")
        data[key] = float(auc)
    keys = {(m,tr,te) for m in MODELS for tr in MATERIALS for te in MATERIALS if tr != te}
    if set(data) != keys:
        raise ValueError("Expected 210 directed transfers across seven models.")
    published = table_rows("附表11_跨物种迁移.xlsx", "附表11")
    for row in published[2:]:
        train = normalize(row[0])
        if train in MATERIALS:
            for test, value in zip(map(normalize,published[1][1:]),row[1:]):
                if test in MATERIALS and test != train:
                    assert abs(value-data["PlantCaduceus",train,test]) <= .000051
    return within, data


