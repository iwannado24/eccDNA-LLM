# Where the published numbers come from

The figure and supplementary-table numbers follow the 2026-12-21 submission (4merLR values: solver rerun of that date). File names containing
`fig2`, `fig3` or `fig6` can reflect older numbering. See [commands and inputs](job_scripts/补充计算/README.md).

## Main figures

| Figure | Computation | Inputs and outputs |
|---|---|---|
| Fig. 1 Data and study design | `analysis/sequencing_library_stats.py` and `job_scripts/补充计算/replicate_sample_metadata.csv`, and `03`–`08` for benchmark construction | Clean FASTQs and sample metadata → library read counts and dataset sizes |
| Fig. 2 Candidate-locus detection and caller overlap | `01`, `02`, `job_scripts/补充计算/fig1_collect_param.py` | Caller results and per-sample combined TSVs → integrated calls, tool intersections and support counts. The separately delivered Fig. 2c–h uses merged main-chromosome loci with spans at most 1 Mb. |
| Fig. 3 Genomic distribution and sequence features | Scripts: `fig2_locus_stats.py`, `基因组定位互斥分区_20261117.py`, `analysis/fig2_gc_micro.py`, `补算GC背景512_20261117.py`, `analysis/fig2_base_pref.py`, `analysis/fig2_genome_at.py`, `fig2_homer_512.sh`, `analysis/fig2_motif_families.py` | Standard datasets, genome FASTAs/FAIs, annotation BEDs and HOMER PFMs → locus lengths, fold enrichment, microhomology, GC and base profiles, motif families and core PFM |
| Fig. 4 Embedding centroid clustering | job_scripts/23_分析_嵌入系统发育.py | WPGMA and an exact dataset-label permutation test. Legacy pair-level P values are retained for audit. See Tables S11b, S11g and S11h. |
| Fig. 5 Within-dataset performance | `job_scripts/补充计算/run_standard_evaluation.py` calls `09`–`11`. Use `12` for paired tests and `19` and `24` for AUPRC and curve data. | Six standard datasets and model snapshots → seven models' probabilities, AUROC, AUPRC and confusion matrices |
| Fig. 6 Cross-dataset transfer | `job_scripts/补充计算/xfer_audit_20261020.py` → `build_xfer_combo_20261020.py` → `run_xfer_eval_20261020.sh` → `26`. Use `20` and `23` for additional transfer analyses. | Standard datasets, embeddings and model checkpoints → directed transfer metrics and comparisons |

## Supplementary tables

| Table | Computation or source |
|---|---|
| S1–S2 | Library metadata and sequencing-library statistics |
| S3–S4 | collect_detection_masks.py and summarize_detection_masks.py, with a 1 Mb cap on merged main-chromosome spans |
| S5–S6 | Dataset construction settings, software and annotation records |
| S7 | Sequence and genomic-distribution summaries. cds_enrichment.py computes the six CDS tests and their Holm adjustments. |
| S8 | HOMER de novo motifs and fig2_motif_families.py |
| S9 | Main evaluation and support-threshold settings |
| S10 | Background controls, background_control_significance.py. Fig. S4 plots the three background controls (GC-matched, motif-insertion, four-region matched) against the main benchmark. |
| S11 | Window lengths and support strata. The 36 support-stratum datasets and seven-model AUROC export are in the input directory. |
| S12–S13 | Directed transfer and transfer significance |
| S14–S15 | F1 re-partitioning and divergence-time correlations |
| S16 | Jobs 32 and 33, 47 Circle-seq and five WGS libraries |
| S17 | Job 18 with `--central-auroc`, which compares AUROC on the same 200 positive and 200 background windows before and after perturbation |
| S18 | Per-position shuffling responses and descriptive response ratios for shuffling and N masking (Figs. S7 and S8) |

Reproduction commands and input provenance are in [the figure input instructions](figures/README.md).

## Verification status

The current S15c workbook and the archived migration TSVs differ by 0.0004 in the original and re-partitioned
generalization gaps for F1 → Gh with Caduceus-Ph. The TSV-derived values are −0.0436 and −0.0417.
The workbook reports −0.0432 and −0.0413. Their change is +0.0019 in both sources.
The numeric export preserves the values calculated from its supplied input tables.

The release provides TSV, CSV and JSON outputs for numerical review. Exact workbook assembly and figure formatting
are outside this index. Full data regeneration, full model reruns, and some final aggregates, including
raw caller-count collection and the single-window perturbation summary, still need end-to-end verification.

## S16 alignment-rate comparison

Table S16 reports 47 Circle-seq libraries from job 32 and five public WGS libraries from job 33. See [alignment-rate commands and definitions](job_scripts/ALIGNMENT_RATES.md).
