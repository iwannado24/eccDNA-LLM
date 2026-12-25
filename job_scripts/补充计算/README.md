# 补充计算脚本（`补充计算/`）

建立于 **2026-12-01**。本目录收录批量评测、统计计算和数值汇总脚本。历史文件名中的 fig1、fig2、fig3
和 fig6 沿用实跑名称，论文定稿的图号见 [数值索引](../../NUMERICAL_INDEX.md)。纯绘图和表格排版在项目内留档。

## 新增复现入口

以下命令从仓库根目录执行。含数据根的入口读取 `ECCDNA_ROOT`，归档输入和输出可按示例替换。

### 六个标准集与背景窗口对照（Fig. 5、S6、S7）

```bash
python job_scripts/补充计算/run_standard_evaluation.py --plan
python job_scripts/补充计算/run_standard_evaluation.py
# 已构建三种背景对照数据集后，复用相同评测入口
python job_scripts/补充计算/run_standard_evaluation.py --controls negGC negREG4 negMOTIF --out "$ECCDNA_ROOT/05_results/control_evaluation.tsv"
python job_scripts/补充计算/background_control_significance.py --evaluation "$ECCDNA_ROOT/05_results/control_evaluation.tsv" --out-deltas s7b.tsv --out s7d.tsv
# 也可用附表 7b 的工作簿或导出的 TSV 作为统计输入
python job_scripts/补充计算/background_control_significance.py --deltas <S7b-workbook-or-tsv> --out s7d.tsv
python job_scripts/补充计算/qc_neg2_step1_gc.py
python job_scripts/补充计算/background_control_motif_qc.py --out s7c_motif.tsv --targets
```

标准集的结果写到迁移评测已识别的路径，包含模型概率、AUROC、AUPRC、以 `p > 0.5` 判正的混淆矩阵和
塌缩标记。三种对照输入目录为 `<标准集>_negGC`、`<标准集>_negREG4`、`<标准集>_negMOTIF`（区域匹配为四分区；
拟南芥、水稻为 `<标准集>_negGCte30`、`<标准集>_negREG4te30`、`<标准集>_negMOTIFte30`，含 30% TE 诱饵）。
构建时分别调用主链的三个 `06` 对照入口（拟南芥、水稻加 `--te 0.3 --te-bed …`）。附表 7e 的已用 PFM 冻结在
`background_control_motif_sets.json`，共六套，水稻版本为 27 样本。GC QC 按 FASTA 行序配对且要求正负记录数一致。
对照评测、GC 和基序 QC 仍需以论文六套真实数据复跑并对照 S7b/c/e。

### 文库及跨样本统计（Fig. 1–2、S1–S4）

```bash
python job_scripts/补充计算/sequencing_library_stats.py --libraries <clean_fastq_manifest.tsv> --out s1b.tsv
python job_scripts/补充计算/fig1_collect_param.py --species Gh Ga Gr F1 TAIR10 Rice --out-dir <loci_dir>
python job_scripts/补充计算/build_fig1_info_B.py --sample-metadata 补充计算/replicate_sample_metadata.csv --loci-dir <loci_dir> --out-dir <stability_dir>
```

文库清单列为 `sample_id`、`read1`、`read2`，指定最终口径的双端 clean FASTQ。
`fig1_collect_param.py` 使用逐样本 `combined.tsv`，可用 `--inter-dir`、`--tsv-tpl` 和 `--samples-file`
复核其他布局。水稻默认 `rice_20261019`，可用 `ECCDNA_RICE_INTERMEDIATE` 调整。`--stats-only` 跳过序列提取。
重复统计入口读取收集脚本产生的 `fig1_<species>.loci.tsv`，也兼容归档的
`表3_位点明细_<species>.tsv.gz`。附表 2 的逐工具原始计数来自逐样本工具输出与 01/02 日志，跨样本统计从收集结果读取。

### 位点和断点序列特征（Fig. 3、S5）

```bash
python job_scripts/补充计算/fig2_locus_stats.py --length-only
python job_scripts/补充计算/基因组定位互斥分区_20261117.py
python job_scripts/补充计算/fig2_gc_micro.py
python job_scripts/补充计算/补算GC背景512_20261117.py
python job_scripts/补充计算/fig2_base_pref.py
python job_scripts/补充计算/fig2_genome_at.py
python job_scripts/补充计算/mh_perm_20261124.py
bash 补充计算/fig2_homer_512.sh
python job_scripts/补充计算/fig2_motif_families.py --homer-dir "$ECCDNA_ROOT/05_results/fig2/motif_512/homer" --out-dir <feature_dir>
```

长度使用标准数据集的正样本 FASTA 坐标。用 `fig2_locus_stats.py` 不带 `--length-only` 获取 S5 的重叠口径统计，
用互斥分区脚本生成 Fig. 3b／S5c，所需 FAI、genes/CDS/promoter BED 见 [输入说明](../../INPUTS.md)。
微同源置换入口默认直接复算，`--validate-only` 需要额外的留存逐窗口校验文件。

### DeLong 区间、扰动与 F1（S11c、S12–S15）

```bash
python job_scripts/补充计算/ci_delong_20261123.py --check-only
python job_scripts/补充计算/ci_delong_20261123.py
python job_scripts/补充计算/perturb_shuf_20261123.py --mode shuf --segment baseline --species At --model 4merlr --out <profile_dir>
python job_scripts/补充计算/token_count_masking_20261123.py --models <kinds> --out <token_dir>
python job_scripts/补充计算/fig6_jointmask_summary_20261113.py --input-dir <s13_jointmask_root> --out-dir <summary_dir>
bash 补充计算/build_f1_1122_dataset_20261122.sh
bash 补充计算/run_f1_1122_eval_20261122.sh
python job_scripts/补充计算/xfer_gap_analysis_f1_1122_20261123.py run
python job_scripts/补充计算/summarize_f1_repartition.py --original "$ECCDNA_ROOT/05_results/fig5_xfer/_analysis" --repartitioned "$ECCDNA_ROOT/05_results/fig5_xfer/_analysis_1122" --out-dir <s15_dir>
```

扰动入口按已有概率、权重和嵌入结果路径取输入（4mer-LR 优先读 `4merlr_eval_tolfix`；`--model 4merlr` 的默认输出到 `fig6_perturb_shuf_tolfix`）。`token_count_masking` 按模型分环境运行，`HF_HUB_CACHE` 可指定固定快照缓存。
联合遮蔽汇总要求六数据集 × 七模型的 42 个 JSON 齐备后才计算 BH 校正。
F1 重分侧的旧位点 BED 见脚本头说明。单物种标准集、主迁移留存模型和嵌入应先到位。F1 评测驱动无参数时
要求 77 格齐备，`manifest` 阶段可只生成十个迁移对登记表。数值汇总读取旧划分和重分侧的结果 TSV。
留存结果中的附表 15c 两格与定稿表存在 0.0004 差异，详见数值索引。

## 执行顺序

```
图6 迁移（30 个有向方向）        xfer_audit_20261020.py → build_xfer_combo_20261020.py → run_xfer_eval_20261020.sh
                                 → ../26_分析_迁移差距_20261020.py → ../20_分析_谱系距离相关性.py / ../23_分析_嵌入系统发育.py
                                 （阶梯与合并测试池的扩展见 ../25、27、28 号）

附表6e 换种子                    seed_recheck_driver_20261123.sh（内部依次调用 rf_seed_20261123.py、
                                 ../09_评测_4merLR基线.py、../09_评测_{CNN,DeepBind}基线_v2.py、seed_recheck_aggregate_20261123.py）

HOMER 基序富集                   fig2_homer_512.sh [物种...]   缺省 = Gr F1 Rice-27 Gh Ga AT
```

迁移评测的前置输入是主链已产出的**单物种标准集**（`{物种}_union_512_N_S[_D250|_D2000]/{train,test}`）及其嵌入
（`10_评测_大模型嵌入.py`）与基线概率（`09_*`、`11_*`）；结果根的目录名须与 `xfer_audit_20261020.py` 的
`KIND_ROOT` / `prob_sources` 一致（见根目录 `INPUTS.md`「已有中间结果的目录布局」）。

## 配置

与主链一致，全部经环境变量指定（脚本内不再有服务器绝对路径）：

| 变量 | 含义 | 默认 |
|---|---|---|
| `ECCDNA_ROOT` | 数据根，其下有 `04_datasets/`、`05_results/` | `.`（当前目录） |
| `ECCDNA_PY_CNN` | `cnn` 环境的 Python 解释器 | `$CONDA_ENVS_DIR/cnn/bin/python` |
| `CONDA_ENVS_DIR` | conda 环境所在目录 | `/path/to/miniconda3/envs` |
| `LOG_DIR` / `LOCK_DIR` | 日志目录 / GPU 单实例锁目录（与 15、17、25、27、28 号共用同一锁文件） | `$ECCDNA_ROOT/.log` / `$ECCDNA_ROOT/.lock` |
| `HOMER_ENV` / `CONDA_BASE` | （仅 `fig2_homer_512.sh`）HOMER 所在 conda 环境名 / conda 安装位置；PATH 上已有 `findMotifs.pl` 则不需要 | `homer` / `/path/to/miniconda3` |

## 已知口径（引用数值前须读）

- **迁移测试侧一律是单物种标准集**；本驱动不涉及合并测试池，因此不存在池级行序问题。
- `run_xfer_eval_20261020.sh` 的 `wait_fig4_done` 会等待名为 `run_lengrad_eval_v2.sh` / `_supervise_lengrad_eval_20261019`
  的进程结束——这是实跑时的排队保护；在新环境中没有这些进程，直接通过。
- **水稻口径**：配对表由 `build_xfer_combo_20261020.py` 按当前数据集目录名生成；论文最终结果为水稻 **27 样本**版
  （`Rice_union_512_N_S_D2000`）。实跑历史中先用过 18 样本抢跑版，2026-11-01 由一次性迁移脚本
  （`xfer_rice27_prep_20261101.py`，未收录）替换为 27 样本版；从头复现时直接使用 27 样本数据集即可，无需该迁移脚本。
- **HOMER**：背景为 HOMER fasta 模式内置随机化背景（不使用数据集负样本，以保证图2 特征与二轮负样本相互独立）；
  输入为 train 正样本窗口中心 ±100 bp、全量不抽样。更早的 600 bp 口径脚本（`fig2_homer_ga_gr_f1.sh`、
  `fig2_homer_rerun.sh`、`fig2_homer_parse.py`）已被本脚本取代，未收录。
