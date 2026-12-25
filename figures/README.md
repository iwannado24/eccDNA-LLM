# Quantitative main and supplementary figures

From the code package root, install the plotting dependencies and select the supplementary-table directory and an output directory.

```bash
python -m pip install -r figures/requirements.txt
python figures/render.py all --out-dir figures/output
```

Use figure numbers to render a subset. For example, run `python figures/render.py 3 5 --tables-dir /path/to/extracts`. Set ECCDNA_FORMAL_TABLES to the directory containing the published workbooks. The default extract directory is the extracts subdirectory of that folder. Fig. S4 reads the formal Table S10 alongside the submission and can run on its own with `python figures/render.py S4`. The scripts use Arial where available.

| Figure | Output | Input worksheets |
| --- | --- | --- |
| 2c–h | `Fig2_c-h_1Mb.pdf` | fig2_s1_1Mb.json, seven caller intersections and caller totals |
| S4 | `Figure S4.pdf` | Formal `../附表/Table_S10_Negative_Controls.xlsx`, three background controls relative to the main benchmark (GC-matched, motif-insertion, four-region matched); the Arabidopsis and rice columns keep the 30 % TE decoys of the main benchmark |
| S1 | `Figure S1.pdf` | fig2_s1_1Mb.json, counts by supporting library |
| 3 | `Fig3.pdf` | Table S5c, S5d, S5j and S5k for b, a and g. Full training and test positives for c-f: `Fig3c_full_positive.tsv`, `Fig3d_GC_full_positive_histogram.tsv`, `Fig3d_GC_background.tsv`, `Fig3e_full_positive.tsv`, `Fig3f_full_positive.tsv`. Panel f includes all four cotton members of family 1 aligned to the Gh core. |
| 4 | `Fig4.pdf` | Tables S11b, S11g, S11h, S6 and S6b |
| 5 | `Fig5.pdf` | Formal `../附表/Table_S9_Model_Performance.xlsx` (AUROC (union_N) and AUPRC of the seven models; the archived `Table S6-S10.xlsx` keeps the 4merLR values before the 2026-12-21 solver correction) |
| 6 | `Fig6.pdf` | Tables S6, S6b, S11 and S11d |

Fig. 2c–h and Fig. S1 use loci with merged spans at most 1 Mb. The complete hand-composed Fig. 2 remains the earlier figure. The renderer creates only c–h. Fig. 3 reconstructs the quantitative plate before Illustrator adjustments. Fig. 4 uses equal-sized scatter markers, a common vertical scale and the panel labels in the submission PDF. The entry point is Fig4/Fig4.py. Fig. 5 displays AUROC only and uses both AUROC and AUPRC for the retained model order.

## Inputs

The renderers read per-figure extracts (workbook sheets and intermediate tables) produced by the
analysis scripts. Several of these inputs are raw intermediate data and are not part of the
supplementary tables (Tables S1–S18) supplied with the manuscript; provide them with
`--tables-dir` or at the paths noted in each script.
