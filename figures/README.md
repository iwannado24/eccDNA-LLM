# Quantitative main figures

From the code package root, install the plotting dependencies and select the supplementary-table directory and an output directory.

```bash
python -m pip install -r figures/requirements.txt
python figures/render.py all --tables-dir ../附表 --out-dir figures/output
```

Use figure numbers in place of `all` to generate a subset, for example `python figures/render.py 3 5 --tables-dir ../附表`. The tables default to the submission's sibling `附表` directory. If distributing the code by itself, obtain the formal supplementary workbooks and specify their directory. The scripts use Arial where available.

| Figure | Output | Input worksheets |
| --- | --- | --- |
| 2c–h | `Fig2_c-h_v2.pdf` | Tables 2, 3 and 3b |
| 3 | `Fig3.pdf` | Tables 5b–5k |
| 4 | `Fig4.pdf` | Tables 11b, 11g, 11h, 6 and 6b |
| 5 | `Fig5.pdf` | Tables 6 and 6b |
| 6 | `Fig6.pdf` | Tables 6, 6b, 11 and 11d |

Fig. 2 covers the quantitative panels c–h. Fig. 3 reconstructs the quantitative plate before Illustrator adjustments. Fig. 4 uses uniform scatter markers. Fig. 5 displays AUROC only and uses both AUROC and AUPRC for the retained model order.
