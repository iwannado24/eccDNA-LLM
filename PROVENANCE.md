# Provenance: release files versus the files that produced the published results

The main-chain release is derived from the project's reference copies of the analysis scripts. The tables below give the original filenames, checksums and changes for the first pass. The later supplementary additions are described at the end.

Checksums are the first 8 hex digits of the MD5.


## Main chain and helper scripts

| Release file | Original | md5 pre-release | md5 release | Change |
|---|---|---|---|---|
| `01_工具检出_三工具流程.sh` | `~/eccdna/scripts/run_sample.sh` | `74f7dd9f` | `522ed45a` | paths → environment variables; calls in-repo `02_位点合并_3中2判定.py` (option `MAX_SPAN`); pre-flight tool check; stops if the judgement step fails |
| `02_位点合并_3中2判定.py` | `03_combine_eccdna_judgment.py` | `091957da` | `33178e27` | docstring examples only |
| `02_位点合并_并集判定.py` | `combine_union.py` | `75d6b2af` | `75d6b2af` | none |
| `03_正样本_3中2.py` | — (reference implementation) | `16106048` | `ee47fe63` | docstring examples only |
| `03_正样本_并集.py` | `build_gh_single_all.py` | `7bdbca86` | `bd497b35` | docstring examples only |
| `04_过滤_读段三口径.py` | `filter_gsa.py` | `89a1e264` | `8ed588e8` | default path → `ECCDNA_ROOT` |
| `05_正样本_序列提取.py` | `build_union_fa.py` | `2d1ef7db` | `9512ef84` | samtools via `SAMTOOLS` / PATH |
| `06_负样本_GC含量.py` | `extract_negative_gc.py` | `ae2cc41c` | `0edd6370` | tools via environment variables / PATH |
| `06_负样本_严格.py` | `06_负样本_严格.py`; per-length `extract_negative_{200,400,512,600}.py` | `718f33c8` | `297c9c15` | tools via environment variables / PATH; temp files per process |
| `06_负样本_区域匹配.py` | `extract_negative_region.py` | `e30e0222` | `cd2bd7f0` | tools via environment variables / PATH |
| `06_负样本_基序植入_v2.py` | `extract_negative_motif.py` | `b059fe27` | `609cb316` | tools via environment variables / PATH, resolved at point of use so PFM scoring can be imported independently |
| `06_负样本_随机.py` | `make_random_negatives.py` | `9cedb967` | `b129f263` | docstring examples only |
| `07_切分_单物种_染色体隔离.py` | `split_variety.py` | `a35af76d` | `3e125cd1` | negative samples via in-repo `06_负样本_严格.py --seq-len` |
| `08_组装_数据集.sh` | `build_gsa_datasets.sh` (retired on the server; not used for the final results) | `37561980` | `d83b261d` | paths → environment variables; calls in-repo `05` + `06` (`--seq-len`) |
| `09_评测_4merLR基线.py` | `4merlr_baseline.py` | `23404139` | `23404139` | none |
| `09_评测_CNN基线_v2.py` | `cnn_baseline_v2.py` (also reached through the `cnn_baseline.py` symlink) | `f472430e` | `8e14adaa` | docstring examples only |
| `09_评测_DeepBind基线_v2.py` | `deepbind_baseline_v2.py` (also reached through `deepbind_baseline.py`) | `9f409edd` | `e47147f5` | **fix:** protocol constants are loaded from the in-repo `09_评测_CNN基线_v2.py` |
| `10_评测_大模型嵌入.py` | `extract_hf_emb.py` | `f210b172` | `6dbb1531` | docstring only |
| `11_评测_嵌入分类.py` | `train_dnabert2_cls.py` | `ef2ec82b` | `a1dcd228` | docstring examples only |
| `12_评测_DeLong检验.py` | `delong.py` | `3ec4ab10` | `3ec4ab10` | none |
| `13_复核_读段分层_v2.py` | `复核_读段分层_v2.py` | `e4bde0e0` | `9c42ea7f` | paths → `ECCDNA_ROOT`; new optional `--build-root` |
| `14_组装_长度梯度_v3.py` | `build_len_gradient_v3.py` | `29344bc8` | `e12aa0f3` | paths → `ECCDNA_ROOT`; calls in-repo `05` + `06` |
| `15_评测_长度梯度_v3.sh` | `run_lengrad_eval_v3.sh` | `c164440e` | `6112f301` | paths → environment variables; in-repo script calls |
| `16_组装_读段分箱_v2.py` | `16_组装_读段分箱_v2.py` | `8313fc66` | `e0d963ae` | paths → `ECCDNA_ROOT` |
| `17_评测_读段分箱.sh` | `run_readbin_eval.sh` | `f17ee8f0` | `346ca2ad` | paths → environment variables; in-repo script calls |
| `18_评测_扰动分析.py` | `perturb_analysis.py` | `686fd9c3` | `9b74d8fa` | paths → `ECCDNA_ROOT` (+ `--ds-root` / `--res-root`); loads in-repo baseline scripts; Caduceus weights via HF ID or `ECCDNA_CADUCEUS_MODEL` |
| `19_评测_AUPRC补算.py` | `19_评测_AUPRC补算.py` | `f19f232e` | `ed7dbdfb` | paths → `ECCDNA_ROOT`; **fix:** fasta-order labels for CNN/DeepBind/4merLR on merged test pools |
| `20_分析_谱系距离相关性.py` | `20_分析_谱系距离相关性.py` | `c178d979` | `39c7d871` | paths → `ECCDNA_ROOT`; **fix:** skips rows without Δ (merged-pool rows) |
| `21_分析_敏感度微同源对齐.py` | `21_分析_敏感度微同源对齐_20261104.py` | `fbda4e9d` | `ffae7084` | paths → `ECCDNA_ROOT` |
| `22_评测_微同源剂量响应.py` | `22_评测_微同源剂量响应.py` | `2b0d3150` | `bc84a822` | paths → `ECCDNA_ROOT` (+ `--ds-root` / `--res-root`); loads in-repo baseline scripts; Caduceus weights via HF ID or `ECCDNA_CADUCEUS_MODEL` |
| `23_分析_嵌入系统发育.py` | `23_分析_嵌入系统发育_20261104.py` | `12adfb36` | `e812701e` | paths → `ECCDNA_ROOT` |
| `24_提取_图3曲线数据.py` | `24_提取_图3曲线数据.py` | `68db94c1` | `0ab07c1a` | paths → `ECCDNA_ROOT` |
| `25_评测_迁移扩展_20261110.sh` | `run_xfer_ext_20261110.sh` | `8192a0d1` | `119eaef5` | paths → environment variables; in-repo script calls; **fix:** fasta-order labels for CNN/DeepBind on merged test pools |
| `26_分析_迁移差距_20261020.py` | `xfer_gap_analysis_20261020.py` | `d79620d9` | `393a7a27` | paths → `ECCDNA_ROOT`; loads in-repo `12_评测_DeLong检验.py`; **fix:** fasta-order labels for CNN/DeepBind/4merLR on merged test pools |
| `27_评测_迁移扩展2_20261111.sh` | `run_xfer_ext2_20261111.sh` | `e2055950` | `3e6286a9` | paths → environment variables; in-repo script calls; **fix:** fasta-order labels for CNN/DeepBind on merged test pools |
| `28_评测_迁移扩展3_20261112.sh` | `run_xfer_ext3_20261112.sh` | `812a4040` | `51136d0a` | paths → environment variables; in-repo script calls; **fix:** fasta-order labels for CNN/DeepBind on merged test pools |
| `29_评测_联合遮蔽交互项_20261113.py` | `29_评测_联合遮蔽交互项_20261113.py` | `c71626f8` | `6bfc35a2` | paths → `ECCDNA_ROOT` (+ `--ds-root` / `--res-root`); loads in-repo baseline scripts; Caduceus weights via HF ID or `ECCDNA_CADUCEUS_MODEL` |
| `auc_from_probs.py` | `auc_from_probs.py` | `a3893654` | `a3893654` | none |
| `eval_deepbind_probs.py` | `eval_deepbind_probs.py` | `f6dbad5d` | `cf90dbb7` | loads the in-repo `09_评测_DeepBind基线_v2.py` |

## Implementation layer (`实施/`)

| Release file | Original | md5 pre-release | md5 release | Change |
|---|---|---|---|---|
| `实施/assemble_union_asym.sh` | `assemble_union_asym.sh` (`/data3/zyd/scripts/`) | `2e6af400` | `c8e31d8d` | paths → environment variables; negative samples via in-repo `06` (`--seq-len`) |
| `实施/build_arab_union.py` | `build_arab_union.py` (`/data3/zyd/scripts/`) | `8c57891f` | `3adeb3b8` | paths → `ECCDNA_ROOT`; negative samples via in-repo `06_负样本_严格.py --seq-len` |
| `实施/build_cotton_union_strict.py` | `build_cotton_union_strict.py` (`/data3/zyd/scripts/`) | `a549f9fa` | `80d32758` | paths → `ECCDNA_ROOT`; negative samples via in-repo `06_负样本_严格.py --seq-len` |
| `实施/build_gh_single_all.py` | `build_gh_single_all.py` (`/data3/zyd/scripts/`) | `04561ee1` | `130b30ef` | paths → `ECCDNA_ROOT`; negative samples via in-repo `06_负样本_严格.py --seq-len` |
| `实施/build_gh_union.py` | `build_gh_union.py` (`/data3/zyd/scripts/`) | `dbc26392` | `d0156569` | paths → `ECCDNA_ROOT`; negative samples via in-repo `06_负样本_严格.py --seq-len` |
| `实施/build_rice_union.py` | `build_rice_union.py` (`/data3/zyd/scripts/`) | `2bf131a6` | `01cb1e1a` | paths → `ECCDNA_ROOT`; negative samples via in-repo `06_负样本_严格.py --seq-len` |
| `实施/build_union_asym.py` | `build_union_asym.py` (`/data3/zyd/scripts/`) | `1aab572d` | `c2929168` | paths → `ECCDNA_ROOT`; negative samples via in-repo `06_负样本_严格.py --seq-len` |
| `实施/build_union_fa.py` | `build_union_fa.py` (`/data3/zyd/scripts/`) | `08c846cb` | `9406a189` | samtools via `SAMTOOLS` / PATH |
| `实施/eval_cnn_probs.py` | `eval_cnn_probs.py` (`/data3/zyd/scripts/`) | `577374ea` | `5cb2e355` | loads the in-repo `09_评测_CNN基线_v2.py` |
| `实施/extract_hf_emb.py` | `extract_hf_emb.py` (`/data3/zyd/scripts/`) | `48eb91d4` | `48eb91d4` | none |
| `实施/p27_rice_union_all.sh` | `p27_rice_union_all.sh` (`/data3/zyd/scripts/`) | `3e90748c` | `c7192cf6` | paths → environment variables; calls in-repo `02_位点合并_并集判定.py` |
| `实施/split_variety.py` | `split_variety.py` (`/data3/zyd/scripts/`) | `786af906` | `f789e0e8` | negative samples via in-repo `06_负样本_严格.py --seq-len` |
| `实施/train_dnabert2_cls.py` | `train_dnabert2_cls.py` (`/data3/zyd/scripts/`) | `09bba999` | `cd9ef3f3` | loads the in-repo `12_评测_DeLong检验.py` |

## Supplementary computations (`补充计算/`)

| Release file | Original | md5 pre-release | md5 release | Change |
|---|---|---|---|---|
| `补充计算/build_xfer_combo_20261020.py` | `/data3/zyd/scripts/待定/build_xfer_combo_20261020.py` | — (new in release) | `9b415921` | paths → `ECCDNA_ROOT` |
| `补充计算/fig2_homer_512.sh` | `fig2_homer_512.sh` (Fig. 2 server script directory) | — (new in release) | `37c0dc0d` | paths → environment variables; HOMER activation only when not already on PATH |
| `补充计算/rf_seed_20261123.py` | `rf_seed_20261123.py` (server scratch directory) | — (new in release) | `0e80eaf8` | paths → `ECCDNA_ROOT` |
| `补充计算/run_xfer_eval_20261020.sh` | `/data3/zyd/scripts/待定/run_xfer_eval_20261020.sh` | — (new in release) | `5553d77a` | paths → environment variables; in-repo script calls |
| `补充计算/seed_recheck_aggregate_20261123.py` | `seed_recheck_aggregate_20261123.py` (server scratch directory) | — (new in release) | `0c8543a8` | paths → `ECCDNA_ROOT` |
| `补充计算/seed_recheck_driver_20261123.sh` | `seed_recheck_driver_20261123.sh` (server scratch directory) | — (new in release) | `39d6028b` | paths → environment variables; in-repo script calls |
| `补充计算/xfer_audit_20261020.py` | `/data3/zyd/scripts/待定/xfer_audit_20261020.py` | — (new in release) | `b8a1b403` | paths → `ECCDNA_ROOT` |

## Defect fixes that change outputs relative to the original runs

1. **Merged test pools: label order for CNN / DeepBind / 4merLR** (`25`, `27`, `28`, `26`, `19`). The probabilities of the three FASTA-order baselines are written in dataset order (all positives, then all negatives), whereas the label file of a merged pool (`_combo_emb/<pool>_test/<kind>/test_y.npy`) concatenates the members' labels one member after the other. Sample counts agree, the row order does not. The release generates FASTA-order labels for these models (`pool_y_fasta` in the drivers; `pool_labels_fasta_order` / `fasta_order_labels` in `26` / `19`). Affected: the six merged-pool transfer pairs for these three baselines in the internal analysis tables. The 30 single-species directions of Fig. 5 and Tables S11 are not affected.
2. **`20_分析_谱系距离相关性.py`** stopped with a `ValueError` on Δ tables that contain merged-pool rows (empty Δ); these rows are now skipped.
3. **`09_评测_DeepBind基线_v2.py`** could not locate the CNN baseline under the release file name and aborted at start-up.
4. **`01_工具检出_三工具流程.sh`** now checks that `bedtools` / `mergeBed` / `awk` / `sort` exist before starting (otherwise the depth blacklist would silently be empty) and stops when the judgement step fails (previously it logged "done").

## Intentional differences from the server originals

- **`01` → `02_位点合并_3中2判定.py`**: the in-repo implementation has a locus-span limit (`--max-span`, default 1 Mb) and a stricter read-column defence that the last verified server copy of `03_combine_eccdna_judgment.py` (md5 `2be793ae`) did not have. On the basic layer the outputs are byte-identical with `--max-span 0`; set `MAX_SPAN=0` in `01` to reproduce that behaviour.
- **Negative samples**: the per-length server scripts (`extract_negative_512.py`, md5 `f110cace`) were replaced by the parameterised `06_负样本_严格.py --seq-len <L>`. Nine of twelve functions are identical; two differ only in temp-file naming. The remaining one (`main`) adds a retry loop for TE decoys that only takes effect when the first candidate pool (same seed and size as the old version) falls short, so datasets that reached 1:1 with the old script are reproduced byte for byte.
## 2026-12-01 supplementary calculation additions

The supplementary entry points and input formats are listed in [the calculation README](补充计算/README.md).
The source names are retained for the project scripts that were ported. The public inputs replace internal
server paths and workbook formatting dependencies. The motif-family script consumes the existing HOMER CSV
schema directly. The S11c and S15 DeLong calculations use midranks to avoid allocating the positive-by-negative
matrix. A small tied-score regression checks this against the original pairwise computation.

The S7d script implements the six-dataset, seven-model procedure from the final workbook. The earlier
`_neg2_sigtest.py` and `_neg2_final_table.py` use an earlier four-model layout and are excluded.
The existing motif builder now resolves BWA and SAMtools where they are used, so its PFM scorer can be
imported for post hoc QC without either executable.

