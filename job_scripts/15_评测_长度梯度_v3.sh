#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/_paths.sh" || exit $?
eccdna_paths " dataset-root results-root output-root scripts-dir " "$@" || exit $?
set -- "${ECCDNA_PATH_ARGS[@]}"  # 长度梯度评测编排：每个物种 × 长度档的数据集依次跑 CNN、3 个嵌入模型、PlantCaduceus、DeepBind、4merLR
set -uo pipefail

SCR=${ECCDNA_SCRIPTS_OVERRIDE:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}   # 仓库根（本脚本所在目录）；基线/嵌入/分类一律调用仓库内实现
WORK=${ECCDNA_ROOT:-.}                  # 数据根：含 04_datasets/ 05_results/
DSB=${ECCDNA_DATASET_OVERRIDE:-$WORK/04_datasets}
RES=${ECCDNA_RESULTS_OVERRIDE:-$WORK/05_results}
ROOT=${ECCDNA_OUTPUT_OVERRIDE:-$RES/fig4_lengrad_v2}
LOG=${LOG_DIR:-$WORK/.log}/fig4_lengrad_v2_eval_20261015.log
ATT=$RES/fig4_lengrad_v2/_4merlr_attempts.tsv
LOCK_DIR=${LOCK_DIR:-$WORK/.lock}       # GPU 单实例锁目录（与 17/25/27/28 号共用同一锁文件）

CONDA_ENVS=${CONDA_ENVS_DIR:-/path/to/miniconda3/envs}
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
declare -A SUF=( [At]="_D5000" [Gh]="" [Ga]="" [F1]="" [Gr]="" [Rice]="_D10000" )  # 每物种的 NMS 后缀（D=0 不带）

log(){ echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
getf(){ grep -E "^$1:" "$2" 2>/dev/null | head -1 | awk '{print $2}'; }
batch_for(){ case $1 in 768|1024) echo 8;; 2048) echo 4;; 4096) echo 2;; *) echo 32;; esac; }

mkdir -p "$(dirname "$LOG")" "$ROOT"

mkdir -p "$LOCK_DIR"
LOCK=$LOCK_DIR/fig4_gpu_eval.lock
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "!! 已有另一个图4 GPU 评测在跑（锁 $LOCK），本实例退出（避免 CUDA OOM）"
  exit 3
fi

for c in "$CNNPY" "$CE" "$NT" \
         "$SCR/09_评测_CNN基线_v2.py" "$SCR/实施/eval_cnn_probs.py" "$SCR/10_评测_大模型嵌入.py" \
         "$SCR/11_评测_嵌入分类.py" "$SCR/09_评测_DeepBind基线_v2.py" "$SCR/09_评测_4merLR基线.py"; do
  [ -e "$c" ] || { echo "!! 找不到 $c"; exit 1; }
done

log "=== 数据自检（物种=$SPECIES 档=$LENS）==="
NDS=0; MISS=""
for sp in $SPECIES; do
  for L in $LENS; do
    ds="${sp}_union_${L}_N_S${SUF[$sp]}"
    ok=1
    for part in train test; do
      p=$DSB/$ds/$part/positive.fa; n=$DSB/$ds/$part/negative.fa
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

GPU_NEED_MB=${GPU_NEED_MB:-10000}; GPU_MAX_UTIL=${GPU_MAX_UTIL:-30}  # GPU 门：空闲显存（MiB）下限、利用率（%）上限，不满足则等待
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

  if [ "$L" -lt 184 ]; then  # CNN 卷积栈无 padding，架构硬下限 L≥184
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

  mkdir -p "$out/plantcad"; cd "$out/plantcad" || return
  if grep -qE '^RF\s*:' results.txt 2>/dev/null; then log "  [plantcad] $ds 已完成，跳过"
  else
    log "  [plantcad] $ds (L=$L batch=$B)"
    if "$CE" "$SCR/10_评测_大模型嵌入.py" --model "$PLANT" --kind plantcaduceus \
        --train_dir "$train" --test_dir "$test" --out_dir . --batch "$B" > emb.log 2>&1; then
      "$CNNPY" "$SCR/11_评测_嵌入分类.py" --emb_dir . > cls.log 2>&1
      grep -E '^RF\s*:' results.txt | tail -1 | tee auc.txt || log "    !! 无 RF 行"
    else
      log "    !! plantcad 嵌入失败（见 emb.log）——只跳过本模型，继续 deepbind/4merlr"
    fi
  fi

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
