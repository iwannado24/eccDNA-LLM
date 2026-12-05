#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/_paths.sh" || exit $?
eccdna_paths " dataset-root results-root output-root scripts-dir " "$@" || exit $?
set -- "${ECCDNA_PATH_ARGS[@]}"

# 17_评测_读段分箱.sh —— 【图4 批A · 支持读段数分箱 18 集 × 7 模型评测编排】（2026-10-15）
#
# 跑什么：18 个读段分箱数据集（At/Gh/Rice-18 × 0/1-2/3-4/5-7/8-14/≥15，各 train/test）× 7 列模型
#   CNN（任务特异性基线，本机训练） / Caduceus-Ph / NT-v2 / DNABERT-2 / PlantCaduceus-l32
#   （零样本嵌入 + RF）/ DeepBind（基线）/ 4merLR（组成特征基线，CPU）
#
# 落点（新根，刻意避开既有结果根）：
#   $ROOT/<ds>/{cnn,caduceus,dnabert2,ntv2,plantcad,deepbind,4merlr}/
#
# ⛔ 两处口径红线（沿用 neg2_eval_6models_v2.sh 的实测结论，勿改回）：
#   1. 取 AUC 一律 `grep -E '^RF\s*:' results.txt | tail -1`——results.txt 里 LogReg 行排在 RF 行
#      之后且同样带 "AUC="，`grep -iE "RF|AUC" | tail -1` 会取到 LogReg。
#   2. CNN 的 AUC 在 train.log 的 `  AUC:  <v>` 行，用 `grep 'AUC' train.log | tail -1`。
#   服务器侧 cnn_baseline.py / deepbind_baseline.py 已是指向 _v2 的软链（md5 f472430e / 9f409edd），
#   故本脚本调用即 v2 口径（CNN LeakyReLU / DeepBind Softplus）。
#
# 用法:
#   bash 17_评测_读段分箱.sh                                  # 全部 18 集（幂等：已齐即跳过）
#   bash 17_评测_读段分箱.sh Gh_union_512_N_S_rc3-4           # 单集冒烟
#   SKIP_GPU_WAIT=1 bash 17_评测_读段分箱.sh <ds>             # 跳过 GPU 等待门（仅调试）
#
# GPU：本机单卡 16GB。启动前等「空闲 ≥ $GPU_NEED_MB MiB 且利用率 < $GPU_MAX_UTIL%」。L 恒 512 ⇒ batch 默认 32。
set -uo pipefail

SCR=${ECCDNA_SCRIPTS_OVERRIDE:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}   # 仓库根（本脚本所在目录）；基线/嵌入/分类一律调用仓库内实现
WORK=${ECCDNA_ROOT:-.}                  # 数据根：含 04_datasets/ 05_results/
DSB=${ECCDNA_DATASET_OVERRIDE:-$WORK/04_datasets}
RES=${ECCDNA_RESULTS_OVERRIDE:-$WORK/05_results}
ROOT=${ECCDNA_OUTPUT_OVERRIDE:-$RES/fig4_rcbin}
LOG=${LOG_DIR:-$WORK/.log}/fig4_rcbin_eval_20261015.log
ATT=${ATT:-$WORK/.log/fig4_rcbin_4merlr_attempts.tsv}
LOCK_DIR=${LOCK_DIR:-$WORK/.lock}       # GPU 单实例锁目录（与 15/25/27/28 号共用同一锁文件）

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
L=512
B=${BATCH:-32}

ALL_DS="At_union_512_N_S_D250_rc0 At_union_512_N_S_D250_rc1-2 At_union_512_N_S_D250_rc3-4
        At_union_512_N_S_D250_rc5-7 At_union_512_N_S_D250_rc8-14 At_union_512_N_S_D250_rcge15
        Gh_union_512_N_S_rc0 Gh_union_512_N_S_rc1-2 Gh_union_512_N_S_rc3-4
        Gh_union_512_N_S_rc5-7 Gh_union_512_N_S_rc8-14 Gh_union_512_N_S_rcge15
        Rice_union_512_N_S_D2000_rc0 Rice_union_512_N_S_D2000_rc1-2 Rice_union_512_N_S_D2000_rc3-4
        Rice_union_512_N_S_D2000_rc5-7 Rice_union_512_N_S_D2000_rc8-14 Rice_union_512_N_S_D2000_rcge15"
DS_LIST="${*:-$ALL_DS}"

log(){ echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
getf(){ grep -E "^$1:" "$2" 2>/dev/null | head -1 | awk '{print $2}'; }

mkdir -p "$(dirname "$LOG")" "$ROOT"

# ---------- 0. 单实例锁（GPU 独占，与 15_评测_长度梯度_v2.sh 共用）----------
# 两个评测实例并行会抢同一块 16 GB 卡 ⇒ CUDA OOM（2026-10-16 实测于长度梯度侧）。
mkdir -p "$LOCK_DIR"
LOCK=$LOCK_DIR/fig4_gpu_eval.lock
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "!! 已有另一个图4 GPU 评测在跑（锁 $LOCK），本实例退出（避免 CUDA OOM）"
  exit 3
fi

# ---------- 0. 前置：解释器 + 组件脚本 ----------
for c in "$CNNPY" "$CE" "$NT" \
         "$SCR/09_评测_CNN基线_v2.py" "$SCR/实施/eval_cnn_probs.py" "$SCR/10_评测_大模型嵌入.py" \
         "$SCR/11_评测_嵌入分类.py" "$SCR/09_评测_DeepBind基线_v2.py" "$SCR/09_评测_4merLR基线.py"; do
  [ -e "$c" ] || { echo "!! 找不到 $c"; exit 1; }
done

# ---------- 0.4 数据硬门：正负严格 1:1、段长 512、断点 bed 齐 ----------
log "=== 数据自检 ==="
NDS=0
for ds in $DS_LIST; do
  ok=1
  for part in train test; do
    p=$DSB/$ds/$part/positive.fa; n=$DSB/$ds/$part/negative.fa; b=$DSB/$ds/$part/${part}_pos.bed
    if [ ! -s "$p" ] || [ ! -s "$n" ] || [ ! -s "$b" ]; then log "  !! $ds/$part 缺文件"; ok=0; break; fi
    a=$(grep -c '^>' "$p"); bb=$(grep -c '^>' "$n"); nb=$(wc -l < "$b")
    bl=$(awk -v L=$L 'NR>1 && !/^>/ {if (length($0)!=L) c++} END{print c+0}' "$p")
    if [ "$a" -ne "$bb" ] || [ "$nb" -ne "$a" ] || [ "$bl" -ne 0 ]; then
      log "  !! $ds/$part 未过自检（正$a 负$bb bed$nb 段长异常$bl）"; ok=0; break
    fi
  done
  [ "$ok" = "1" ] && { NDS=$((NDS+1)); log "  ok  $ds  train 正=$(grep -c '^>' $DSB/$ds/train/positive.fa) test 正=$(grep -c '^>' $DSB/$ds/test/positive.fa)"; }
done
log "  通过自检数据集数: $NDS / $(echo $DS_LIST | wc -w)"
[ "$NDS" -gt 0 ] || { log "!! 无可用数据集，退出"; exit 1; }

# ---------- 0.5 GPU 门 ----------
ONE_GPU=${ONE_GPU:-1}; GPU_NEED_MB=${GPU_NEED_MB:-10000}; GPU_MAX_UTIL=${GPU_MAX_UTIL:-30}
wait_for_gpu(){
  local st used rest total util free
  while :; do
    st=$(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    if [ -z "$st" ]; then log "  [gpu] nvidia-smi 无输出，60s 后重试"; sleep 60; continue; fi
    used=${st%%,*}; rest=${st#*,}; total=${rest%%,*}; util=${rest##*,}; free=$(( total - used ))
    if [ "$free" -ge "$GPU_NEED_MB" ] && [ "$util" -lt "$GPU_MAX_UTIL" ]; then
      log "  [gpu] 可用：free=${free}MiB util=${util}%"; return 0
    fi
    log "  [gpu] 等待中：free=${free}MiB(<${GPU_NEED_MB}) util=${util}%(>=${GPU_MAX_UTIL})"; sleep 60
  done
}
[ "${SKIP_GPU_WAIT:-0}" = "1" ] || wait_for_gpu

# ---------- 1/4  CNN + 三个嵌入模型 ----------
log "=== [1/4] CNN / Caduceus-Ph / DNABERT-2 / NT-v2 ==="
for ds in $DS_LIST; do
  train="$DSB/$ds/train"; test="$DSB/$ds/test"
  [ -s "$train/positive.fa" ] || { log "  [1/4] 跳过（缺数据）$ds"; continue; }
  out="$ROOT/$ds"

  mkdir -p "$out/cnn"; cd "$out/cnn" || continue
  if [ -s auc.txt ] && [ -s test_cnn_probs.npy ]; then
    log "  [1/4] $ds/cnn 已完成，跳过"
  else
    log "  [1/4] $ds  CNN"
    "$CNNPY" "$SCR/09_评测_CNN基线_v2.py" --train_dir "$train" --test_dir "$test" --seq_len "$L" > train.log 2>&1
    grep 'AUC' train.log | tail -1 | tee auc.txt
    "$CNNPY" "$SCR/实施/eval_cnn_probs.py" --test_dir "$test" --model best_cnn_model.pth --seq_len "$L" \
        --out test_cnn_probs.npy >> train.log 2>&1
  fi

  for kind in caduceus dnabert2 ntv2; do
    case $kind in
      caduceus) M=$CAD; ENV=$CE;;
      dnabert2) M=$DB2; ENV=$CNNPY;;
      ntv2)     M=$NTV2; ENV=$NT;;
    esac
    mkdir -p "$out/$kind"; cd "$out/$kind" || continue
    if grep -qE '^RF\s*:' results.txt 2>/dev/null; then log "  [1/4] $ds/$kind 已完成，跳过"; continue; fi
    log "  [1/4] $ds  $kind (batch=$B)"
    "$ENV" "$SCR/10_评测_大模型嵌入.py" --model "$M" --kind "$kind" \
        --train_dir "$train" --test_dir "$test" --out_dir . --batch "$B" > emb.log 2>&1 \
        || { log "    !! 嵌入失败（见 emb.log）"; continue; }
    "$CNNPY" "$SCR/11_评测_嵌入分类.py" --emb_dir . > cls.log 2>&1
    grep -E '^RF\s*:' results.txt | tail -1 | tee auc.txt || log "    !! 无 RF 行"
  done
done

# ---------- 2/4  PlantCaduceus-l32 ----------
log "=== [2/4] PlantCaduceus-l32 ==="
for ds in $DS_LIST; do
  [ -s "$DSB/$ds/train/positive.fa" ] || continue
  out="$ROOT/$ds/plantcad"; mkdir -p "$out"; cd "$out" || continue
  if grep -qE '^RF\s*:' results.txt 2>/dev/null; then log "  [2/4] $ds 已完成，跳过"; continue; fi
  log "  [2/4] $ds"
  "$CE" "$SCR/10_评测_大模型嵌入.py" --model "$PLANT" --kind plantcaduceus \
      --train_dir "$DSB/$ds/train" --test_dir "$DSB/$ds/test" --out_dir . --batch "$B" > emb.log 2>&1 \
      || { log "    !! 嵌入失败（见 emb.log）"; continue; }
  "$CNNPY" "$SCR/11_评测_嵌入分类.py" --emb_dir . > cls.log 2>&1
  grep -E '^RF\s*:' results.txt | tail -1 | tee auc.txt || log "    !! 无 RF 行"
done

# ---------- 3/4  DeepBind ----------
log "=== [3/4] DeepBind ==="
for ds in $DS_LIST; do
  [ -s "$DSB/$ds/train/positive.fa" ] || continue
  out="$ROOT/$ds/deepbind"; mkdir -p "$out"; cd "$out" || continue
  if [ -s test_deepbind_probs.npy ] && [ -s 自检结果.txt ] \
     && grep -qE '^verdict: (OK|TRAIN_FAILED)$' 自检结果.txt; then
    log "  [3/4] $ds/deepbind 已完成，跳过"; continue
  fi
  log "  [3/4] $ds"
  nice -n 19 "$CNNPY" "$SCR/09_评测_DeepBind基线_v2.py" --train_dir "$DSB/$ds/train" --test_dir "$DSB/$ds/test" \
      --seq_len "$L" --seed 42 > train.log 2>&1
  grep -E '^\s*\[DeepBind\]' train.log | tail -1 || log "    !! 未产出摘要行"
done

# ---------- 4/4  4merLR（CPU） ----------
log "=== [4/4] 4merLR ==="
[ -s "$ATT" ] || printf 'dataset\tseq_len\tseed\tauc\tacc\tprecision\trecall\tf1\tmcc\tc_best\tprob_std\tverdict\n' > "$ATT"
for ds in $DS_LIST; do
  [ -s "$DSB/$ds/train/positive.fa" ] || continue
  out="$ROOT/$ds/4merlr"; mkdir -p "$out"; cd "$out" || continue
  if [ -s test_4merlr_probs.npy ] && [ -s 自检结果.txt ]; then
    log "  [4/4] $ds/4merlr 已完成，跳过"; continue
  fi
  log "  [4/4] $ds"
  nice -n 19 "$CNNPY" "$SCR/09_评测_4merLR基线.py" --train_dir "$DSB/$ds/train" --test_dir "$DSB/$ds/test" \
      --seq_len "$L" --seed 42 > train.log 2>&1
  if [ -s 自检结果.txt ]; then
    printf '%s\t%s\t42\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$ds" "$L" \
      "$(getf auc 自检结果.txt)" "$(getf acc 自检结果.txt)" "$(getf precision 自检结果.txt)" \
      "$(getf recall 自检结果.txt)" "$(getf f1 自检结果.txt)" "$(getf mcc 自检结果.txt)" \
      "$(getf C_best 自检结果.txt)" "$(getf prob_std 自检结果.txt)" "$(getf verdict 自检结果.txt)" >> "$ATT"
    log "    ⇒ AUC=$(getf auc 自检结果.txt) 判定=$(getf verdict 自检结果.txt)"
  else
    printf '%s\t%s\t42\t—\t—\t—\t—\t—\t—\t—\tNA\tFAIL\n' "$ds" "$L" >> "$ATT"
    log "    !! 无自检结果.txt，记 FAIL"
  fi
done

log "=== FIG4_RCBIN_EVAL_DONE 数据集数=$(echo $DS_LIST | wc -w) 根=$ROOT ==="
