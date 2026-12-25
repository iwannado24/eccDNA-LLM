# Environment

The analyses used a Linux server. The reference machine and version inventory were recorded on 2026-11-15.
The full `ntv2`, `caduceus`, `homer` and `edta` environments were exported from that server on 2026-12-01.

## Reference machine

Ubuntu 22.04.5 LTS · 2 × AMD EPYC 7542 (64 physical cores / 128 threads) · 503 GiB RAM ·
1 × NVIDIA GeForce RTX 5070 Ti (16 GB), driver 570.133.07, CUDA 12.8. No job scheduler: GPU jobs are
serialized with a `flock` on one lock file (`$LOCK_DIR/fig4_gpu_eval.lock`), and drivers wait for free GPU memory
(`nvidia-smi`; bypass with `SKIP_GPU_WAIT=1` in `15_…` / `17_…`).

## Base software

| Component | Version |
|---|---|
| Miniconda / mamba | 26.7.0 / 2.9.0 |
| Python (model environments) | 3.11.15 |
| PyTorch | 2.11.0+cu128 |
| scikit-learn | 1.9.0 |
| NumPy | 2.4.6 |
| SciPy | 1.17.1 |
| biopython | 1.88 |

## conda environments

| env | Python | transformers | Used for | Device | Environment file |
|---|---|---|---|---|---|
| `cnn` | 3.11.15 | 4.28.0 | CNN, DeepBind and 4-mer logistic-regression baselines; **DNABERT-2 embeddings**; RF / logistic-regression classifier; DeLong test; all NumPy/scikit-learn analyses | GPU for `09_CNN/DeepBind`, `10` (DNABERT-2); CPU otherwise | `env/requirements_cnn.txt` (pip freeze) |
| `ntv2` | 3.11.15 | 4.32.0 | NT-v2 embeddings (`10` with `--kind ntv2`) | GPU | [env_ntv2.yml](env/env_ntv2.yml) |
| `caduceus` | 3.11.15 | 4.38.1 (+ `mamba_ssm` 2.2.2) | Caduceus-Ph and PlantCaduceus embeddings (`10` with `--kind caduceus` / `plantcaduceus`), LLM segments of `18`, `22`, `29` for these models | GPU | [env_caduceus.yml](env/env_caduceus.yml) |
| `eccdna_shortread` | 3.10.20 | — | alignment and locus processing: bwa 0.7.19, samtools 1.24, bedtools 2.31.1, bowtie2 2.5.5, samblaster 0.1.26 | CPU | `env/env_eccdna_shortread.yml` |
| `circle_map` | 3.8.20 | — | Circle-Map 1.1.5 (pysam 0.24.0) | CPU | `env/env_circle_map.yml` |
| `ecc_finder` | 3.8.20 | — | ecc_finder `map-sr` (source checkout, not in the env file) | CPU | `env/env_ecc_finder.yml` |
| `homer` | — (Perl) | — | HOMER 5.1 `findMotifs.pl` (`补充计算/fig2_homer_512.sh`) | CPU | [env_homer.yml](env/env_homer.yml) |
| `edta` | 3.11.16 | — | EDTA 2.3.0 / RepeatMasker 4.2.4, upstream annotation tools | CPU | [env_edta.yml](env/env_edta.yml) |

### Recreating the four exported environments

The exports retain the installed Linux-64 Conda builds and pip package versions. The machine-specific
`prefix` is omitted. The GPU exports add the official [PyTorch CUDA 12.8 wheel index](https://pytorch.org/get-started/previous-versions/)
so that pip can resolve `torch==2.11.0+cu128`. The HOMER export retains the public mirrors recorded on the server.

```bash
conda env create -f env/env_ntv2.yml
conda env create -f env/env_caduceus.yml
conda env create -f env/env_homer.yml
conda env create -f env/env_edta.yml
```

The installed Caduceus extensions `mamba-ssm==2.2.2` and `causal-conv1d==1.4.0` were built from local
source directories. The YAML records their versions. If the pip phase cannot build them together, create
the rest of the environment from a copy of the YAML with those two entries omitted, activate it,
and install the two versions with `pip install --no-build-isolation` using the CUDA toolkit compatible
with the installed PyTorch. Validate with `python -c 'import torch, selective_scan_cuda, causal_conv1d_cuda'`.
The exact source-tree contents and compiled binaries were not archived in the exported metadata.
The YAMLs were checked against the server metadata. A clean Linux recreation is still pending.

The three detection-tool files are the ones used to create the environments (conda-forge + bioconda).
`env/requirements_cnn.txt` is the pip-level freeze of the `cnn` environment with two local-path entries rewritten
(see its header); the conda-level packages (Python itself, CUDA runtime libraries) are not in it —
**[to confirm]** add `conda env export -n cnn` before release.

External tools that are called by name and must be on `PATH`:

| Tool | Version in the original runs | Where used |
|---|---|---|
| fastp | 1.3.6 | read QC/trimming (upstream of step 01) |
| bwa | 0.7.17 (base / `circle_map`), 0.7.19 (`eccdna_shortread`) | `01` (bwa mem), `02` (bwa aln), `06_负样本_*` (bwa aln) |
| samtools | 1.13 (base / `circle_map`), 1.24 (`eccdna_shortread`) | `01`, `02`, `05`, `06_负样本_*` |
| samblaster | 0.1.26 | `01` (Circle_finder pipeline) |
| bedtools | v2.30.0 (system); `eccdna_shortread` pins 2.31.1 | `01` (blacklist), `06_负样本_严格.py` (`random`, `intersect`) |
| Circle-Map | 1.1.5 | `01` |
| Circle_finder | GitHub source checkout (commit not recorded) | `01` |
| ecc_finder | GitHub source checkout (commit not recorded) | `01` |
| HOMER | 5.1 | `补充计算/fig2_homer_512.sh` |
| `flock`, `nvidia-smi`, GNU awk/sort | — | GPU locking and gating in the batch drivers |

How the scripts find the tools: on `PATH`, or through the environment variables `SAMTOOLS`, `BWA`, `BEDTOOLS`
(`05`, `06_负样本_*`); the two `02` scripts use `PATH` first and fall back to
`/path/to/miniconda3/envs/eccdna_shortread/bin/`. Activate `eccdna_shortread` before running steps 01–08.

**bedtools version matters for byte-identical negative samples.** Candidate windows are drawn with
`bedtools random -seed <n>`; the random generator is not guaranteed to be identical across bedtools versions.
The original datasets were produced with bedtools v2.30.0, whereas `env_eccdna_shortread.yml` installs 2.31.1.
To reproduce `negative.fa` byte for byte, install bedtools 2.30.0 and point `BEDTOOLS` at it.

## CPU / GPU requirement per entry point

| Entry point | Environment | Device |
|---|---|---|
| `01_工具检出_三工具流程.sh` | `eccdna_shortread` (alignment), `circle_map`, `ecc_finder` via mamba | CPU |
| `02` (both), `03` (both), `04` | any Python 3 + bwa/samtools on PATH (`eccdna_shortread`) | CPU |
| `05`, `06` (all five), `07`, `08`, `实施/` | any Python 3 + bwa/samtools/bedtools (`eccdna_shortread`) | CPU |
| `09_评测_CNN基线_v2.py`, `09_评测_DeepBind基线_v2.py` | `cnn` | GPU (falls back to CPU; slow) |
| `09_评测_4merLR基线.py` | `cnn` | CPU |
| `10_评测_大模型嵌入.py` | `cnn` for `dnabert2`; `ntv2` for `ntv2`; `caduceus` for `caduceus` / `plantcaduceus` | GPU, 16 GB: batch 32 up to 512 bp; 8 / 4 / 2 for 768–1024 / 2048 / 4096 bp |
| `11`, `12`, `13`, `14`, `16`, `19`, `20`, `21`, `23`, `24`, `26` | `cnn` (NumPy / scikit-learn / SciPy) | CPU |
| `15_评测_长度梯度_v3.sh`, `17_评测_读段分箱.sh` | `cnn` + `ntv2` + `caduceus` | GPU + CPU (GPU lock) |
| `18`, `22`, `29` | `--segment baseline`: `cnn`, CPU · `--segment llm`: model env, GPU | CPU / GPU |
| `25`, `27`, `28` (transfer extensions) | `cnn` (+ `ntv2`, `caduceus` for embeddings) | CPU (`build`, `llm4mer`) / GPU (`gpucnn`) |
| `补充计算/xfer_audit…`, `build_xfer_combo…` | `cnn` | CPU |
| `补充计算/run_xfer_eval_20261020.sh` | `cnn` | CPU (`selfcheck`, `llm`, `base4mer`) / GPU (`gpucnn`) |
| `补充计算/seed_recheck_driver_20261123.sh` (+ two helpers) | `cnn` | CPU (RF, 4merLR) / GPU (CNN, DeepBind re-training) |
| `补充计算/fig2_homer_512.sh` | `homer` | CPU (8 threads) |

## Known environment caveats

The supplementary motif-family calculation uses pandas in addition to NumPy and SciPy.
Reading an existing S7b Excel workbook also requires openpyxl. The same S7d command accepts a TSV
without openpyxl. Tokenizer QC uses the three Transformers environments listed above and reads the
recorded snapshots from `HF_HUB_CACHE`.

1. **DNABERT-2 uses transformers 4.28.0** (the `cnn` environment). Use the snapshot preparation documented below.
2. **NT-v2 weights are the 500M multi-species model**, not the 100M one. The 100M repository lacks a file
   needed for offline use (`modeling_esm.py`).
3. **Caduceus-Ph and PlantCaduceus** are loaded with `trust_remote_code=True`; their forward pass does not
   accept an attention mask (handled in `10`). The selective-scan CUDA kernel has last-bit non-determinism,
   which `29` absorbs by writing probabilities with 6 decimals.

### DNABERT-2 snapshot

The server used [revision `7bce263b15377fc15361f52cfab88f8b586abda0`](https://huggingface.co/zhihan1996/DNABERT-2-117M/tree/7bce263b15377fc15361f52cfab88f8b586abda0).
The cached `bert_layers.py` has one inserted `ImportError` immediately before the optional Triton
flash-attention import. The existing handler sets the function to `None`, enabling the standard PyTorch
attention path. The cached snapshot and three Transformers module-cache copies had the same SHA-256
`b41212660d12501074144ca923bb2a90e209744f5c6ce436e5ae6c6adc3c992c`.

```bash
export DNABERT2_SOURCE=/path/to/downloaded/7bce263b15377fc15361f52cfab88f8b586abda0
export ECCDNA_MODEL_DNABERT2=/path/to/new/dnabert2-pytorch-attention
python env/prepare_dnabert2_snapshot.py "$DNABERT2_SOURCE" "$ECCDNA_MODEL_DNABERT2"
```

The helper verifies the recorded file digest and writes a separate copy. The batch evaluator reads
`ECCDNA_MODEL_DNABERT2`. For the single-dataset embedding command pass the path as `--model`.
The repository contains the preparation helper. Obtain the upstream snapshot separately under its own license.
4. Model weights were fetched through a Hugging Face mirror (`HF_ENDPOINT=https://hf-mirror.com`); set it if
   huggingface.co is not reachable.
5. Randomness is fixed in every script that produces results (explicit seeds, `random.Random(seed)`,
   stable hashing); the acceptance criterion in the project is that running the same command twice gives
   byte-identical outputs.
