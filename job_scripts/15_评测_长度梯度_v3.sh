#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/_paths.sh" || exit $?
eccdna_paths " dataset-root results-root output-root scripts-dir " "$@" || exit $?
set -- "${ECCDNA_PATH_ARGS[@]}"

# 15_评测_长度梯度_v3.sh —— 【图4 批B · 长度梯度扩物种评测编排】（2026-10-15）
#
# 跑什么：Ga / F1 的 8 档长度梯度数据集（各 8 个，共 16 集）× 7 列模型
#   CNN / Caduceus-Ph / NT-v2 / DNABERT-2 / PlantCaduceus-l32 / DeepBind / 4merLR
#
# 与 15_评测_长度梯度.sh（v1，只跑 At/Gh × 5 模型）的差异：
#   ① 物种可传参（默认 Ga F1）；
#   ② 补 DeepBind 与 4merLR 两列（v1 时两者尚未接入梯度）；
#   ③ 输出落**新根** 05_results/fig4_lengrad_v2/，不覆盖 v1 的 lengrad{,_plantcad}/；
#   ④ **L=128 跳过 CNN**——`SimpleCNN` 卷积栈无 padding，架构硬下限 L≥184
#      （L=128 实测必报 `RuntimeError: Calculated padded input size per channel: (5). Kernel size: (9).`）；
#      表中记 `N/A（架构硬下限）`。DeepBind 用全局最大池化，无此下限，L=128 照跑。
#
# ⚠️ 已知模型侧限制（须在结果中标注，不是 bug）：
#   DNABERT-2  max_len=512 **token**（≈2,650 bp）→ L=4096 档被截断，属分布外；
#   NT-v2      12,000 nt 硬上限 → 4096 档在限内；
#   PlantCad   预训练 512 bp → L>512 全部是外推观察。
#
# 批大小随长度下调（照 v1 实测，不按公式外推）：768/1024→8、2048→4、4096→2、其余 32。
#
# 用法:
#   bash 15_评测_长度梯度_v3.sh                     # 默认 Ga F1 全 16 集
#   bash 15_评测_长度梯度_v3.sh Ga                  # 只跑 Ga
#   bash 15_评测_长度梯度_v3.sh At Gh               # 复跑 At/Gh（需先有数据）
#   LENS="128 512" bash 15_评测_长度梯度_v3.sh Ga    # 只跑指定档
set -uo pipefail

SCR=${ECCDNA_SCRIPTS_OVERRIDE:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}   # 仓库根（本脚本所在目录）；基线/嵌入/分类一律调用仓库内实现
WORK=${ECCDNA_ROOT:-.}                  # 数据根：含 04_datasets/ 05_results/
DSB=${ECCDNA_DATASET_OVERRIDE:-$WORK/04_datasets}
RES=${ECCDNA_RESULTS_OVERRIDE:-$WORK/05_results}
ROOT=${ECCDNA_OUTPUT_OVERRIDE:-$RES/fig4_lengrad_v2}
LOG=${LOG_DIR:-$WORK/.log}/fig4_lengrad_v2_eval_20261015.log
ATT=$RES/fig4_lengrad_v2/_4merlr_attempts.tsv
LOCK_DIR=${LOCK_DIR:-$WORK/.lock}       # GPU 单实例锁目录（与 17/25/27/28 号共用同一锁文件）

CONDA_ENVS=${CONDA_ENVS_DIR:-$HOME/miniconda3/envs}
CNNPY=${ECCDNA_PY_CNN:-$CONDA_ENVS/cnn/bin/python}
CE=${ECCDNA_PY_CADUCEUS:-$CONDA_ENVS/caduceus/bin/python}
NT=${ECCDNA_PY_NTV2:-$CONDA_ENVS/ntv2/bin/python}
export HF_ENDPOINT=https://hf-mirror.com
export PYTHONUNBUFFERED=1

CAD=kuleshov-group/caduceus-ph_seqlen-131k_d_model-256_n_layer-16
DB2=zhihan1996/DNABERT-2-117M
NTV2=InstaDeepAI/nucleotide-transformer-v2-500m-multi-species
PLANT=kuleshov-group/PlantCaduceus_l32

LENS=${LENS:-"128 256 384 512 768 1024 2048 4096"}
SPECIES=${*:-"Ga F1"}
# 每物种的 NMS 后缀（D=0 不带）
declare -A SUF=( [At]="_D5000" [Gh]="" [Ga]="" [F1]="" [Gr]="" [Rice]="_D10000" )   # v3(2026-11-09,F4-E13): extend Gr/Rice, rest identical to v2

log(){ echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
getf(){ grep -E "^$1:" "$2" 2>/dev/null | head -1 | awk '{print $2}'; }
batch_for(){ case $1 in 768|1024) echo 8;; 2048) echo 4;; 4096) echo 2;; *) echo 32;; esac; }

mkdir -p "$(dirname "$LOG")" "$ROOT"

# ---------- 0. 单实例锁（GPU 独占）----------
# 两个评测实例并行会抢同一块 16 GB 卡 ⇒ CUDA OOM（2026-10-16 实测：Ga_768 与 F1_512 的
# plantcad 因此失败）。此锁与 17_评测_读段分箱.sh 共用同一文件名，任一方在跑另一方即退出。
mkdir -p "$LOCK_DIR"
LOCK=$LOCK_DIR/fig4_gpu_eval.lock
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "!! 已有另一个图4 GPU 评测在跑（锁 $LOCK），本实例退出（避免 CUDA OOM）"
  exit 3
fi

# ---------- 0. 前置 ----------
for c in "$CNNPY" "$CE" "$NT" \
         "$SCR/09_评测_CNN基线_v2.py" "$SCR/实施/eval_cnn_probs.py" "$SCR/10_评测_大模型嵌入.py" \
         "$SCR/11_评测_嵌入分类.py" "$SCR/09_评测_DeepBind基线_v2.py" "$SCR/09_评测_4merLR基线.py"; do
  [ -e "$c" ] || { echo "!! 找不到 $c"; exit 1; }
done

# ---------- 0.4 数据自检 ----------
log "=== 数据自检（物种=$SPECIES 档=$LENS）==="
NDS=0; MISS=""
for sp in $SPECIES; do
  for L in $LENS; do
    ds="${sp}_union_${L}_N_S${SUF[$sp]}"
    ok=1
    for part in train test; do
      p=$DSB/$ds/$part/positive.fa; n=$DSB/$ds/$part/negative.fa
      # 断点 bed 名历史不统一（参数说明 r18）：At/Gh 及本轮新建档 = {part}_pos.bed；棉花 512 母集 = pos.bed
      b=$DSB/$ds/$part/${part}_pos.bed; [ -s "$b" ] || b=$DSB/$ds/$part/pos.bed
      [ -s "$p" ] && [ -s "$n" ] && [ -s "$b" ] || { ok=0; break; }
      a=$(grep -c '^>' "$p"); bb=$(grep -c '^>' "$n"); nb=$(wc -l < "$b")
      bl=$(awk -v L=$L 'NR>1 && !/^>/ {if (length($0)!=L) c++} END{print c+0}' "$p")
      { [ "$a" -eq "$bb" ] && [ "$nb" -eq "$a" ] && [ "$bl" -eq 0 ]; } || { ok=0; break; }
    done
    if [ "$ok" = "1" ]; then NDS=$((NDS+1)); else MISS="$MISS $ds"; fi
  done
done
log "  可用数据集 $NDS 个；缺/不合格：${MISS:-（无）}"
[ "$NDS" -gt 0 ] || { log "!! 无可评数据集，退出（先跑 14_组装_长度梯度_v3.py 建集）"; exit 1; }

# ---------- 0.5 GPU 门 ----------
GPU_NEED_MB=${GPU_NEED_MB:-10000}; GPU_MAX_UTIL=${GPU_MAX_UTIL:-30}
wait_for_gpu(){
  local st used rest total util free
  while :; do
    st=$(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    if [ -z "$st" ]; then log "  [gpu] nvidia-smi 无输出，60s 后重试"; sleep 60; continue; fi
    used=${st%%,*}; rest=${st#*,}; total=${rest%%,*}; util=${rest##*,}; free=$(( total - used ))
    if [ "$free" -ge "$GPU_NEED_MB" ] && [ "$util" -lt "$GPU_MAX_UTIL" ]; then
      log "  [gpu] 可用：free=${free}MiB util=${util}%"; return 0
    fi
    log "  [gpu] 等待中：free=${free}MiB util=${util}%"; sleep 60
  done
}
SKIP_GPU_WAIT=${SKIP_GPU_WAIT:-0}; [ "$SKIP_GPU_WAIT" = "1" ] || wait_for_gpu

run_one(){
  local ds=$1 L=$2 B=$3 train=$DSB/$1/train test=$DSB/$1/test out=$ROOT/$1
  [ -s "$train/positive.fa" ] || { log "  [skip] $ds 缺数据"; return; }

  # --- CNN（L=128 跳过：架构硬下限 L≥184）---
  if [ "$L" -lt 184 ]; then
    log "  [CNN] $ds L=$L 跳过（架构硬下限 L≥184）"
  else
    mkdir -p "$out/cnn"; cd "$out/cnn" || return
    if [ -s auc.txt ] && [ -s test_cnn_probs.npy ]; then log "  [CNN] $ds 已完成，跳过"
    else
      log "  [CNN] $ds (L=$L)"
      "$CNNPY" "$SCR/09_评测_CNN基线_v2.py" --train_dir "$train" --test_dir "$test" --seq_len "$L" > train.log 2>&1
      grep 'AUC' train.log | tail -1 | tee auc.txt
      "$CNNPY" "$SCR/实施/eval_cnn_probs.py" --test_dir "$test" --model best_cnn_model.pth --seq_len "$L" \
          --out test_cnn_probs.npy >> train.log 2>&1
    fi
  fi

  # --- 三个嵌入模型 ---
  for kind in caduceus dnabert2 ntv2; do
    case $kind in
      caduceus) M=$CAD; ENV=$CE;;
      dnabert2) M=$DB2; ENV=$CNNPY;;
      ntv2)     M=$NTV2; ENV=$NT;;
    esac
    mkdir -p "$out/$kind"; cd "$out/$kind" || continue
    if grep -qE '^RF\s*:' results.txt 2>/dev/null; then log "  [$kind] $ds 已完成，跳过"; continue; fi
    log "  [$kind] $ds (L=$L batch=$B)"
    "$ENV" "$SCR/10_评测_大模型嵌入.py" --model "$M" --kind "$kind" \
        --train_dir "$train" --test_dir "$test" --out_dir . --batch "$B" > emb.log 2>&1 \
        || { log "    !! 嵌入失败（见 emb.log）"; continue; }
    "$CNNPY" "$SCR/11_评测_嵌入分类.py" --emb_dir . > cls.log 2>&1
    grep -E '^RF\s*:' results.txt | tail -1 | tee auc.txt || log "    !! 无 RF 行"
  done

  # --- PlantCaduceus ---
  mkdir -p "$out/plantcad"; cd "$out/plantcad" || return
  if grep -qE '^RF\s*:' results.txt 2>/dev/null; then log "  [plantcad] $ds 已完成，跳过"
  else
    log "  [plantcad] $ds (L=$L batch=$B)"
    # ⚠️ 嵌入失败时**只跳过本模型**，不得 return —— 早期的 return 会把同数据集的
    #    deepbind 与 4merlr 一起跳过（2026-10-16 实测：两个批次并行抢 16 GB 卡 ⇒ plantcad
    #    CUDA OOM ⇒ Ga_768 / F1_512 各连带缺 3 格）。故改为 if/else，后续段照跑。
    if "$CE" "$SCR/10_评测_大模型嵌入.py" --model "$PLANT" --kind plantcaduceus \
        --train_dir "$train" --test_dir "$test" --out_dir . --batch "$B" > emb.log 2>&1; then
      "$CNNPY" "$SCR/11_评测_嵌入分类.py" --emb_dir . > cls.log 2>&1
      grep -E '^RF\s*:' results.txt | tail -1 | tee auc.txt || log "    !! 无 RF 行"
    else
      log "    !! plantcad 嵌入失败（见 emb.log）——只跳过本模型，继续 deepbind/4merlr"
    fi
  fi

  # --- DeepBind ---
  mkdir -p "$out/deepbind"; cd "$out/deepbind" || return
  if [ -s test_deepbind_probs.npy ] && [ -s 自检结果.txt ] \
     && grep -qE '^verdict: (OK|TRAIN_FAILED)$' 自检结果.txt; then
    log "  [deepbind] $ds 已完成，跳过"
  else
    log "  [deepbind] $ds (L=$L)"
    nice -n 19 "$CNNPY" "$SCR/09_评测_DeepBind基线_v2.py" --train_dir "$train" --test_dir "$test" \
        --seq_len "$L" --seed 42 > train.log 2>&1
    grep -E '^\s*\[DeepBind\]' train.log | tail -1 || log "    !! 未产出摘要行"
  fi

  # --- 4merLR（CPU）---
  mkdir -p "$out/4merlr"; cd "$out/4merlr" || return
  if [ -s test_4merlr_probs.npy ] && [ -s 自检结果.txt ]; then
    log "  [4merlr] $ds 已完成，跳过"
  else
    log "  [4merlr] $ds (L=$L)"
    nice -n 19 "$CNNPY" "$SCR/09_评测_4merLR基线.py" --train_dir "$train" --test_dir "$test" \
        --seq_len "$L" --seed 42 > train.log 2>&1
    printf '%s\t%s\t42\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$ds" "$L" \
      "$(getf auc 自检结果.txt)" "$(getf acc 自检结果.txt)" "$(getf precision 自检结果.txt)" \
      "$(getf recall 自检结果.txt)" "$(getf f1 自检结果.txt)" "$(getf mcc 自检结果.txt)" \
      "$(getf C_best 自检结果.txt)" "$(getf prob_std 自检结果.txt)" "$(getf verdict 自检结果.txt)" >> "$ATT" 2>/dev/null \
      || log "    !! 无自检结果.txt"
  fi
}

mkdir -p "$(dirname "$ATT")"
[ -s "$ATT" ] || printf 'dataset\tseq_len\tseed\tauc\tacc\tprecision\trecall\tf1\tmcc\tc_best\tprob_std\tverdict\n' > "$ATT"

for sp in $SPECIES; do
  for L in $LENS; do
    ds="${sp}_union_${L}_N_S${SUF[$sp]}"
    log "---- $ds  L=$L  batch=$(batch_for $L) ----"
    run_one "$ds" "$L" "$(batch_for $L)"
  done
done

log "=== FIG4_LENGRAD_v2_EVAL_DONE 物种=[$SPECIES] 档=[$LENS] 根=$ROOT ==="
