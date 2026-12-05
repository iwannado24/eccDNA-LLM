# eccDNA-LLM reproducibility package

- `job_scripts/` contains dataset preparation, model jobs and analyses that share existing script dependencies.
- `analysis/` contains standalone result and sequence-feature analysis entry points.
- [`figures/`](figures/README.md) contains the quantitative main-figure scripts and their supplementary-table inputs.
- `env/` contains environment definitions. See [inputs](INPUTS.md), [numerical index](NUMERICAL_INDEX.md) and [file map](FILE_MAP.tsv).
- The data root is supplied separately. Preserve the directory structure in [INPUTS.md](INPUTS.md).

From the package root, the launcher accepts the data root and selected entry point explicitly:

```bash
python run.py --data-root /path/to/data job_scripts/补充计算/run_standard_evaluation.py --plan
python run.py --data-root /path/to/data job_scripts/补充计算/run_standard_evaluation.py --metrics-only --out /path/to/check.tsv
python run.py job_scripts/26_分析_迁移差距_20261020.py --results-root /path/to/results --input-dir /path/to/transfer --out-dir /path/to/tables
python run.py analysis/fig2_gc_micro.py --input-dir /path/to/04_datasets --out-dir /path/to/features
```

Python scripts also accept their existing options when invoked directly. For Bash drivers, place path options before existing positional arguments. Data-root overrides apply to drivers that use the eccDNA data layout. Dataset, result, output and script-directory overrides are available where the driver uses those respective paths. Unsupported path overrides stop with an error. Default lookups retain the packaged script positions and existing data layout.

The [test plan](TEST_PLAN.md) specifies future checks. Tests and evaluation runs have not been executed.


Code for building plant eccDNA breakpoint datasets from Circle-seq data and for evaluating DNA foundation
models and baselines on them: locus detection and integration, positive/negative sample construction,
model evaluation, and the statistical analyses behind the figures and supplementary tables.

**This repository contains analysis code only.** Plotting code (layout, colour, annotation, image export),
sequencing reads, reference genomes, model weights and result files are not included — see `INPUTS.md` for
what the scripts expect and `NUMERICAL_INDEX.md` for which script computes which published number.

| Document | Content |
|---|---|
| `README.md` | this page: requirements, configuration, quick start, entry points |
| `ENVIRONMENT.md` | software versions, conda environments, external tools, CPU/GPU needs |
| `INPUTS.md` | sequencing data, genomes, model weights, directory layout, stored intermediate results |
| `NUMERICAL_INDEX.md` | figure / table → computing script → inputs → numeric output |
| `PROVENANCE.md` | release files versus the files that produced the published results; list of changes |
| `代码介绍_完整口径索引.md` | public entry-point index in Chinese |

## Prior workflow details and data layout

```
NN_阶段_功能.py|.sh        main chain. The number prefix is the order of execution;
                           the same number marks alternatives (choose one).
实施/                       per-species / per-scenario implementation scripts (original file names)
补充计算/                   batch evaluation and numerical analyses for the main and supplementary figures
env/                        conda / pip environment files
```

## Requirements

Linux (the original runs: Ubuntu 22.04). One GPU with ≥16 GB for the embedding extraction and the CNN/DeepBind
baselines; everything else runs on CPU. Seven conda environments are used; three of them carry the DNA
foundation models because they need different `transformers` versions. Full details: `ENVIRONMENT.md`.

## Configuration

Set external data and executables through the environment variables below.

```bash
export ECCDNA_ROOT=/path/to/workspace      # data root, containing 00_genome/, 04_datasets/, 05_results/
export ECCDNA_PY_CNN=/path/to/envs/cnn/bin/python            # optional; default $CONDA_ENVS_DIR/cnn/bin/python
export ECCDNA_PY_CADUCEUS=/path/to/envs/caduceus/bin/python  # optional
export ECCDNA_PY_NTV2=/path/to/envs/ntv2/bin/python          # optional
```

| Variable | Used by | Meaning (default) |
|---|---|---|
| `ECCDNA_ROOT` | everything | data root (`.` = current directory) |
| `CONDA_ENVS_DIR` | shell drivers | directory of the conda environments (`$HOME/miniconda3/envs`) |
| `ECCDNA_PY_CNN`, `ECCDNA_PY_CADUCEUS`, `ECCDNA_PY_NTV2` | `15`, `17`, `25`, `27`, `28`, `补充计算/run_xfer_eval…`, `seed_recheck_driver…` | Python interpreters of the `cnn`, `caduceus`, `ntv2` environments |
| `SAMTOOLS`, `BWA`, `BEDTOOLS` | `05`, `06_*` | executables; otherwise looked up on `PATH` |
| `LOG_DIR`, `LOCK_DIR` | shell drivers | logs (`$ECCDNA_ROOT/.log`), GPU lock directory (`$ECCDNA_ROOT/.lock`) |
| `HF_ENDPOINT` | `10`, `18`, `22`, `29` | Hugging Face mirror, if needed |
| `ECCDNA_CADUCEUS_MODEL` | `18`, `22`, `29` | local snapshot of the Caduceus-Ph weights (default: Hugging Face ID) |
| `FASTQ_DIR`, `OUT_ROOT`, `CIRCLE_FINDER_DIR`, `ECC_FINDER_DIR`, `MAMBA`, `MAX_SPAN` | `01` | see the header of the script |
| `BEDTOOLS` | `job_scripts/06_负样本_严格.py` | set to bedtools 2.30.0 to reproduce negative samples byte for byte |

Python scripts take their paths as command-line arguments (run with `--help`); defaults derive from
`ECCDNA_ROOT`. The transfer summary also accepts independent result, transfer-input and output directories.

## Quick start A — evaluate a built dataset

Skips read processing and dataset construction. You need one dataset directory with `train/` and `test/`,
each containing `positive.fa` and `negative.fa` (equal numbers of sequences of one length, e.g. 512 bp;
sequences containing `N` are dropped when loaded).

```bash
export ECCDNA_ROOT=/path/to/workspace
REPO="$(pwd)/job_scripts"
PY=/path/to/envs/cnn/bin/python
DS=Gh_union_512_N_S                       # any dataset directory under $ECCDNA_ROOT/04_datasets/
T=$ECCDNA_ROOT/04_datasets/$DS/train; Q=$ECCDNA_ROOT/04_datasets/$DS/test

# 1. CNN baseline (GPU)                       -> best_cnn_model.pth, test_cnn_probs.npy; last "AUC:" line of the log
O=$ECCDNA_ROOT/05_results/v2_rerun/$DS/cnn; mkdir -p $O; cd $O
$PY $REPO/09_评测_CNN基线_v2.py --train_dir $T --test_dir $Q --seq_len 512 | tee train.log

# 2. DeepBind baseline (GPU)                 -> best_deepbind_model.pth, test_deepbind_probs.npy, 自检结果.txt
O=$ECCDNA_ROOT/05_results/v2_rerun/$DS/deepbind; mkdir -p $O; cd $O
$PY $REPO/09_评测_DeepBind基线_v2.py --train_dir $T --test_dir $Q --seq_len 512 | tee train.log

# 3. 4-mer frequencies + logistic regression (CPU) -> test_4merlr_probs.npy, best_logreg_model.pkl, 自检结果.txt
O=$ECCDNA_ROOT/05_results/4merlr_eval/$DS; mkdir -p $O; cd $O
$PY $REPO/09_评测_4merLR基线.py --train_dir $T --test_dir $Q --seq_len 512 | tee train.log

# 4. Frozen embeddings of a foundation model (GPU) -> train_emb.npy, test_emb.npy, train_y.npy, test_y.npy
K=caduceus; M=kuleshov-group/caduceus-ph_seqlen-131k_d_model-256_n_layer-16
O=$ECCDNA_ROOT/05_results/quickstart/$DS/$K; mkdir -p $O; cd $O
/path/to/envs/caduceus/bin/python $REPO/10_评测_大模型嵌入.py --model $M --kind $K --train_dir $T --test_dir $Q --out_dir . | tee emb.log

# 5. Random-forest / logistic-regression classifier on the embeddings (CPU) -> results.txt, test_probs_rf.npy
$PY $REPO/11_评测_嵌入分类.py --emb_dir . | tee cls.log
```

Step 4 with `--kind dnabert2` uses the `cnn` environment, `--kind ntv2` the `ntv2` environment and
`--kind plantcaduceus` the `caduceus` environment (model IDs: `INPUTS.md` §4). Step 5 prints
`RF    : AUC=…  Acc=…` and `LogReg: AUC=…`. To compare two models on the same test set:

```bash
$PY $REPO/12_评测_DeLong检验.py --y $O/test_y.npy --pred-a $O/test_probs_rf.npy --pred-b <CNN test_cnn_probs.npy>
```

Downstream analyses that only need stored probabilities can then be run directly, e.g. AUPRC for a whole
results root: `job_scripts/19_评测_AUPRC补算.py --roots v2_rerun,4merlr_eval,quickstart`.

To run all six published `union_N` sets, start with the same `ECCDNA_ROOT` used for the data:

```bash
python "job_scripts/补充计算/run_standard_evaluation.py" --plan         # inspect the 42 model and dataset paths
python "job_scripts/补充计算/run_standard_evaluation.py"               # run missing outputs and collect metrics
python "job_scripts/补充计算/run_standard_evaluation.py" --metrics-only # collect existing predictions
```

The batch command follows the result layout used by transfer and perturbation scripts. It expects the CNN
environment for the driver and the separately configured Caduceus and NT-v2 Python interpreters for extraction.
Use `ECCDNA_MODEL_CADUCEUS`, `ECCDNA_MODEL_DNABERT2`, `ECCDNA_MODEL_NTV2` and
`ECCDNA_MODEL_PLANTCADUCEUS` to point to the archived model snapshots used in the original runs.
See [supplementary commands](job_scripts/补充计算/README.md) for background controls, feature statistics and the F1 re-partition.

## Quick start B — from reads to a dataset

```bash
export ECCDNA_ROOT=/path/to/workspace REPO="$(pwd)/job_scripts"
export CIRCLE_FINDER_DIR=/path/to/Circle_finder-master ECC_FINDER_DIR=/path/to/ecc_finder-main
REF=$ECCDNA_ROOT/00_genome/cotton/cotton_Gh.fa; MMI=$REF.mmi; B=$ECCDNA_ROOT/04_datasets/_union_build
DS=$ECCDNA_ROOT/04_datasets/Gh_union_512_N_S; mkdir -p $B $DS/train $DS/test

# 1. per sample: three detection tools + basic-layer 2-of-3 judgement   (CPU; eccdna_shortread, circle_map, ecc_finder envs)
THREADS=12 bash $REPO/01_工具检出_三工具流程.sh Gh-1 $REF $MMI        # -> $ECCDNA_ROOT/00_intermediate/Gh-1/{Circle-Map,Circle_finder,ecc_finder}, combined.bed/.tsv
THREADS=12 bash $REPO/01_工具检出_三工具流程.sh Gh-2 $REF $MMI

# 2. per sample: tool-internal de-duplication, cross-tool clustering, union of all calls (CPU)
for S in Gh-1 Gh-2; do D=$ECCDNA_ROOT/00_intermediate/$S
  python3 $REPO/02_位点合并_并集判定.py \
    --tool "Circle-Map=$D/Circle-Map/circles.bed" --tool "Circle_finder=$D/Circle_finder/$S-custom.microDNA-JT.txt" \
    --tool "ecc_finder=$D/ecc_finder/map_sr_out/ecc.sr.site.bed" \
    --reads "Circle-Map=$D/Circle-Map/circles.bed" --reads "Circle_finder=$D/Circle_finder/$S-custom.microDNA-JT.txt" \
    --reads "ecc_finder=$D/ecc_finder/map_sr_out/ecc.sr.split.num.bed" \
    --ref $REF --filter-all --out $B/$S.union.bed --out-tsv $B/$S.union.tsv      # -> $B/$S.union.all_loci.tsv
done

# 3. across samples: merge loci (250 bp tolerance), read-support threshold, main chromosomes, chromosome-level split
python3 $REPO/03_正样本_并集.py --samples Gh-1 Gh-2 --ref $REF --loci-dir $B --out-prefix $DS --thr 0 --main-re '^(?:A\d+|D\d+)$'
#    -> $DS.train_pos.bed, $DS.test_pos.bed

# 4 + 5. positive sequences (flanks around the two breakpoints) and strict negative samples, per split
for P in train test; do
  python3 $REPO/05_正样本_序列提取.py $DS.$P_pos.bed $REF --seq-len 512 --out $DS/$P/positive.fa
  grep '>' $DS/$P/positive.fa | sed 's/>cotton://; s/:/\t/; s/-/\t/' > $DS/$P/${P}_pos.bed
  python3 $REPO/06_负样本_严格.py --name $DS --ref $REF --seq-len 512 --bed $DS/$P/${P}_pos.bed --pos-fa $DS/$P/positive.fa --out $DS/$P/negative.fa
done
```

Steps 4–5 are also available as one command (`job_scripts/07_切分_单物种_染色体隔离.py`, or `job_scripts/08_组装_数据集.sh`), and
`实施/` holds the per-species builders used in the original runs (fixed sample names, reference files, test
chromosomes; Arabidopsis and rice add 30 % transposable-element decoys with `--te 0.3 --te-bed …`).
Steps 2–5 need `bwa`, `samtools` and `bedtools` (environment `eccdna_shortread`). Then continue with
Quick start A.

## Entry points

| Script | Stage | Environment · device | Main inputs | Main outputs |
|---|---|---|---|---|
| `job_scripts/01_工具检出_三工具流程.sh` | 0 detection | `eccdna_shortread` `circle_map` `ecc_finder` · CPU | cleaned reads, reference | per-tool calls, `combined.bed/.tsv` |
| `job_scripts/02_位点合并_并集判定.py` / `job_scripts/02_位点合并_3中2判定.py` | 1 integration | any Python · CPU | per-tool calls | `*.union.all_loci.tsv` / `combined.*` |
| `job_scripts/03_正样本_并集.py` / `job_scripts/03_正样本_3中2.py`, `job_scripts/04_过滤_读段三口径.py` | 1–2 loci | any Python · CPU | merged loci | `{train,test}_pos.bed` |
| `job_scripts/05_正样本_序列提取.py`, `job_scripts/06_负样本_严格.py` (+ 4 control variants), `07`, `08` | 3–6 dataset | any Python + bwa/samtools/bedtools · CPU | loci, reference, BEDs | `positive.fa`, `negative.fa` |
| `job_scripts/09_评测_CNN基线_v2.py`, `job_scripts/09_评测_DeepBind基线_v2.py`, `job_scripts/09_评测_4merLR基线.py` | 7 baselines | `cnn` · GPU / GPU / CPU | dataset | checkpoints, `test_*_probs.npy` |
| `job_scripts/10_评测_大模型嵌入.py`, `job_scripts/11_评测_嵌入分类.py`, `job_scripts/12_评测_DeLong检验.py` | 7 foundation models | model env / `cnn` · GPU / CPU | dataset | embeddings, `results.txt`, `test_probs_rf.npy` |
| `job_scripts/13_复核_读段分层_v2.py` | 8 read-stratified check | `cnn` · CPU | stored probabilities | `read_strata_<species>.tsv` |
| `job_scripts/14_组装_长度梯度_v3.py` → `job_scripts/15_评测_长度梯度_v3.sh` | length gradient | `cnn` `ntv2` `caduceus` · CPU + GPU | loci, reference | `fig4_lengrad_v2/` |
| `job_scripts/16_组装_读段分箱_v2.py` → `job_scripts/17_评测_读段分箱.sh` | read-support bins | `cnn` `ntv2` `caduceus` · CPU + GPU | standard datasets | `fig4_rcbin/` |
| `job_scripts/18_评测_扰动分析.py`, `job_scripts/22_评测_微同源剂量响应.py`, `job_scripts/29_评测_联合遮蔽交互项_20261113.py` | perturbation | `cnn` / model env · CPU / GPU | standard datasets, stored results | `*_profile.json` |
| `19`–`24`, `26` | statistics on stored results | `cnn` · CPU | stored probabilities / embeddings / JSON | TSV |
| `25`, `27`, `28`, `job_scripts/补充计算/run_xfer_eval_20261020.sh` (+ `xfer_audit…`, `build_xfer_combo…`) | cross-species transfer | `cnn` · CPU + GPU | embeddings, baselines | `fig5_xfer/` |
| `job_scripts/补充计算/seed_recheck_driver_20261123.sh` (+ 2 helpers) | baseline seed re-runs | `cnn` · CPU + GPU | standard datasets, embeddings | `seed_recheck_20261123/*.tsv` |
| `job_scripts/补充计算/fig2_homer_512.sh` | motif enrichment | `homer` · CPU | `train/positive.fa` | `fig2_homer_<species>.csv` |

---

## 中文说明

### 目录内容

- `NN_阶段_功能.py` / `.sh`：主链脚本，**文件名数字前缀 = 执行顺序**（同号 = 并列口径，按需取其一）。
- `实施/`：各物种 / 各场景的具体实施脚本，文件名与服务器原件逐字对应（见 `job_scripts/实施/README.md`）。
- `补充计算/`：迁移主链、基线换种子重跑、HOMER 基序富集（见 `job_scripts/补充计算/README.md`）。
- [公开代码索引](代码介绍_完整口径索引.md)：按数据构建、模型评测和统计分析列出入口及关键复现口径。

**发布版（2026-12-01）相对实跑版的改动**：脚本内不再有服务器绝对路径，一律由环境变量 `ECCDNA_ROOT` 等
指定（见上文 Configuration）；对基线 / 嵌入 / 分类 / DeLong 的调用改为仓库内同源实现；负样本统一走
`job_scripts/06_负样本_严格.py --seq-len`；另修正 4 处缺陷（合并测试池的标签行序等），明细见 `PROVENANCE.md`。
**不含任何绘图脚本。**

### 主链（并集口径）

```
job_scripts/01_工具检出_三工具流程.sh          阶段0  每样本三工具检出（Circle-Map / Circle_finder / ecc_finder）
   ↓
job_scripts/02_位点合并_并集判定.py            阶段1  工具内去冗余 + 跨工具聚类（TOL=250）
   ↓
job_scripts/03_正样本_并集.py                  阶段1-2 跨样本合并 + 读段门槛（N/0/5）+ 主染色体过滤
   ↓                                （交集口径改走 job_scripts/02_位点合并_3中2判定.py → job_scripts/03_正样本_3中2.py）
job_scripts/04_过滤_读段三口径.py              阶段2  读段门槛二次过滤（可选）
   ↓
job_scripts/05_正样本_序列提取.py              阶段3  侧翼法提序列（断点两侧各 L/2，主用 L=512）
   ↓
job_scripts/06_负样本_严格.py                  阶段4  1:1 严格负样本（非重复区 / GC 匹配 / 距正样本≥500 bp / 染色体分层）
   ↓
job_scripts/07_切分_单物种_染色体隔离.py       阶段5  整染色体 train/test 零交叉（约 70/30）
   ↓
job_scripts/08_组装_数据集.sh                  可选   提取+切分+负样本一体（1:1 硬校验）
   ↓
job_scripts/09_评测_CNN基线_v2.py              阶段7  基线训练评测
job_scripts/09_评测_DeepBind基线_v2.py
job_scripts/09_评测_4merLR基线.py
job_scripts/10_评测_大模型嵌入.py              阶段7  冻结表征提取（末层 hidden state + masked mean pooling）
job_scripts/11_评测_嵌入分类.py                阶段7  下游随机森林/逻辑回归
job_scripts/12_评测_DeLong检验.py              阶段7  AUC 差异显著性
   ↓
job_scripts/13_复核_读段分层_v2.py             阶段8  支持读段数分层复核
```

### 分支与扩展链

| 编号 | 用途 |
|---|---|
| `job_scripts/06_负样本_随机.py` | 随机负样本（诊断口径，勿作严格基准） |
| `job_scripts/06_负样本_GC含量.py` / `_区域匹配.py` / `_基序植入_v2.py` | 阶段二控制变量负样本（逐维匹配） |
| `job_scripts/14_组装_长度梯度_v3.py` → `job_scripts/15_评测_长度梯度_v3.sh` | 长度梯度（128–4096 bp 八档，公共位点集） |
| `job_scripts/16_组装_读段分箱_v2.py` → `job_scripts/17_评测_读段分箱.sh` | 支持读段数分箱（六档） |
| `job_scripts/18_评测_扰动分析.py` | 滑窗遮蔽位置重要性（单窗边际扰动） |
| `job_scripts/29_评测_联合遮蔽交互项_20261113.py` | 联合遮蔽交互项（七臂，主报 I_excess） |
| `job_scripts/19_评测_AUPRC补算.py` | 既有概率文件补算 PR-AUC（不重跑模型） |
| `job_scripts/20_分析_谱系距离相关性.py` / `job_scripts/23_分析_嵌入系统发育.py` | 谱系距离与嵌入系统发育分析 |
| `job_scripts/21_分析_敏感度微同源对齐.py` / `job_scripts/22_评测_微同源剂量响应.py` | 微同源机制对齐与剂量响应 |
| `job_scripts/24_提取_图3曲线数据.py` | 从结果件提取曲线数据 |
| `补充计算/`（迁移主链三件）→ `25` / `27` / `28` | 跨物种迁移评测（30 个有向方向；25/27/28 为阶梯与合并测试池扩展） |
| `job_scripts/26_分析_迁移差距_20261020.py` | 迁移差距 Δ 与 DeLong 汇总 |
| `job_scripts/auc_from_probs.py` / `job_scripts/eval_deepbind_probs.py` / `job_scripts/实施/eval_cnn_probs.py` | 迁移驱动运行期引用的概率→AUC、eval-only 前向工具件 |
| `补充计算/seed_recheck_*`、`job_scripts/补充计算/fig2_homer_512.sh` | 基线换种子重跑（附表6e）、HOMER 基序富集 |

### 关键口径提醒（复现前必读）

1. **CNN 存在输入长度硬下限 L≥184**（卷积栈无 padding），故长度梯度 128 档无 CNN 结果——架构原因，非数据问题。
2. **训练塌缩判据**：测试集概率向量 `prob_std < 1e-5` 视为训练失败，其 AUC=0.5000 不得作为真实性能引用。
3. **数据集后缀语义**：`union`=三工具任一检出，`N/0/5`=读段门槛，`512`=窗口长度，`S`=已切分，`_D<n>`=NMS 最小间距（用于控制正样本密度）。
4. **HOMER 基序富集**：比较富集强度前须剔除 `bg_pct < 0.05%` 的条目（背景计数为 0 时 log2 发散）；全量窗口下 P 值会双精度下溢，P 排序只表示次序。
5. **水稻数据口径**：现行结果基于 27 样本版（`Rice_union_512_N_S_D2000`），Circle-Map 输入经过病态高深度区黑名单预过滤；早期 18 样本版已归档。
6. **DNABERT-2 运行环境**：实际使用 `cnn` 环境（transformers 4.28），而非 `caduceus` 环境。
7. **负样本的可复现性**：候选窗口由 `bedtools random -seed` 产生，跨 bedtools 版本不保证逐字节一致（见 `ENVIRONMENT.md`）。
