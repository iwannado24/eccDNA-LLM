# Where the published numbers come from

The figure numbers follow the five main figures in the 2026-12-01 review version. File names containing
`fig2`, `fig3` or `fig6` can reflect older numbering. See [commands and inputs](job_scripts/补充计算/README.md).

## Main figures

| Figure | Computation | Inputs and outputs |
|---|---|---|
| Fig. 1 Data and study design | `analysis/sequencing_library_stats.py` and `job_scripts/补充计算/replicate_sample_metadata.csv`, and `03`–`08` for benchmark construction | Clean FASTQs and sample metadata → library read counts and dataset sizes |
| Fig. 2 Candidate-locus detection and caller overlap | `01`, `02`, `job_scripts/补充计算/fig1_collect_param.py` | Caller results and per-sample combined TSVs → integrated calls, tool intersections and support counts. Fig. 2c–h use the main-chromosome, 50 kb subset. |
| Fig. 3 Genomic distribution and sequence features | Scripts: `fig2_locus_stats.py`, `基因组定位互斥分区_20261117.py`, `analysis/fig2_gc_micro.py`, `补算GC背景512_20261117.py`, `analysis/fig2_base_pref.py`, `analysis/fig2_genome_at.py`, `fig2_homer_512.sh`, `analysis/fig2_motif_families.py` | Standard datasets, genome FASTAs/FAIs, annotation BEDs and HOMER PFMs → locus lengths, fold enrichment, microhomology, GC and base profiles, motif families and core PFM |
| Fig. 4 Within-dataset performance | `job_scripts/补充计算/run_standard_evaluation.py` calls `09`–`11`. Use `12` for paired tests and `19` and `24` for AUPRC and curve data. | Six standard datasets and model snapshots → seven models' probabilities, AUROC, AUPRC and confusion matrices |
| Fig. 5 Cross-dataset transfer | `job_scripts/补充计算/xfer_audit_20261020.py` → `build_xfer_combo_20261020.py` → `run_xfer_eval_20261020.sh` → `26`. Use `20` and `23` for additional transfer analyses. | Standard datasets, embeddings and model checkpoints → directed transfer metrics and comparisons |

## Supplementary tables

| Table | Entry points and outputs |
|---|---|
| S1–S4 | `analysis/sequencing_library_stats.py`, `01`, `02`, `fig1_collect_param.py`, `build_fig1_info_B.py` → library counts, per-sample and cross-sample calls, support distributions, Jaccard and variance components. Use the per-caller outputs and logs for raw counts. |
| S5 | Fig. 3 scripts and `job_scripts/补充计算/mh_perm_20261124.py` → sequence-feature summaries and permutation results. The overlapping annotation counts and exclusive Fig. 3b enrichment use different scripts. |
| S6, S6b/c/d/f | Fig. 4 scripts and `ENVIRONMENT.md`. The batch entry covers the six `union_N` sets. Use the individual evaluation entries with the `union_0` and `union_5` inputs for those settings. |
| S6e | `job_scripts/补充计算/seed_recheck_driver_20261123.sh`, `rf_seed_20261123.py`, `seed_recheck_aggregate_20261123.py` → random-seed rerun metrics. |
| S7 | `06` control builders, `run_standard_evaluation.py --controls`, `background_control_significance.py` → S7b deltas and S7d descriptive tests. `qc_neg2_step1_gc.py`, `background_control_motif_qc.py` and `background_control_motif_sets.json` → matching checks and motif configuration. |
| S8–S10 | `14`–`17` and `13` → length-gradient and support-bin results. |
| S11 | Fig. 5 scripts and `job_scripts/补充计算/ci_delong_20261123.py` → transfer metrics and the 13 key comparison intervals in S11c. |
| S12–S14 | `18`, `21`, `22`, `29` and the supplementary scripts `perturb_shuf_20261123.py`, `token_count_masking_20261123.py` and `fig6_jointmask_summary_20261113.py` → perturbation profiles, shuffle results, masked-token counts, and the 42-cell joint-mask summary with BH adjustment. |
| S15 | `build_f1_1122_dataset_20261122.sh` → `run_f1_1122_eval_20261122.sh` → `xfer_gap_analysis_f1_1122_20261123.py` → `analysis/summarize_f1_repartition.py` → four numeric TSVs for S15/S15b/S15c/S15d. |

## Verification status

The current S15c workbook and the archived migration TSVs differ by 0.0004 in the original and re-partitioned
generalization gaps for F1 → Gh with Caduceus-Ph. The TSV-derived values are −0.0436 and −0.0417.
The workbook reports −0.0432 and −0.0413. Their change is +0.0019 in both sources.
The numeric export preserves the values calculated from its supplied input tables.

The release provides TSV, CSV and JSON outputs for numerical review. Exact workbook assembly and figure formatting
are outside this index. Full data regeneration, full model reruns, and some final aggregates, including
raw caller-count collection and the single-window perturbation summary, still need end-to-end verification.
