#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/../_paths.sh" || exit $?
eccdna_paths " dataset-root results-root output-root scripts-dir " "$@" || exit $?
set -- "${ECCDNA_PATH_ARGS[@]}"

# run_xfer_eval_20261020.sh —— 【图5 泛化能力 · 跨物种迁移评测编排】（2026-10-20）
#
# 跑什么：32 个迁移对（六物种有向矩阵 30 对 + GaGrF1-2-At + Cotton4-2-At，N 口径）
#         × 7 列模型（CNN / DeepBind / 4merLR / Caduceus-Ph / NT-v2 / DNABERT-2 / PlantCaduceus-l32）
#   阶段 selfcheck : A→A 对角线自校（LLM staging 应复现图3 单物种 RF AUC）——失败即停
#   阶段 llm       : 32 对 × 4 大模型 = 128 次分类器拟合（CPU，复用已留存嵌入，不重提）
#   阶段 base4mer  : 32 对 × 4merLR（CPU）
#   阶段 gpucnn    : 8 个 train 侧（6 单物种 + 2 联训）CNN/DeepBind 各训一次 + eval-only 扫测
#                    ——等 fig4 批B 全部结束后才动 GPU；与 15_v2/17 共用单实例锁 fig4_gpu_eval.lock
#                    （两实例并行抢 16GB 卡曾致 CUDA OOM，2026-10-16 实测）
#
# 输入依赖：同目录 xfer_audit_20261020.py 退出码 0；build_xfer_combo_20261020.py 已构建联训目录/嵌入/配对表。
# 环境变量：ECCDNA_ROOT（数据根，必需语义上的默认 .）、LOG_DIR、LOCK_DIR、CONDA_ENVS_DIR、ECCDNA_PY_CNN（同 25 号）。
# 输出根（全新）：$ECCDNA_ROOT/05_results/fig5_xfer/{Pair}/{model}/
# 协议：与图3 完全同轨——RF 500 树 random_state=42；CNN v2 LeakyReLU seed42；DeepBind v2 Softplus
#       seed42；4merLR seed42。test 侧一律用测试物种现行标准集 test 切分（同测试集 ⇒ Δ 可配对 DeLong）。
# 幂等：每个（对 × 模型）格有产物即跳过；中断重跑只补缺格。
#
# 用法:
#   bash run_xfer_eval_20261020.sh            # 顺序跑全部阶段
#   bash run_xfer_eval_20261020.sh llm        # 只跑某阶段（selfcheck|llm|base4mer|gpucnn）
set -uo pipefail

SCR=${ECCDNA_SCRIPTS_OVERRIDE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}   # 仓库根（本脚本在 补充计算/ 下）；一律调用仓库内实现
WORK=${ECCDNA_ROOT:-.}                  # 数据根：含 04_datasets/ 05_results/
DSB=${ECCDNA_DATASET_OVERRIDE:-$WORK/04_datasets}; RES=${ECCDNA_RESULTS_OVERRIDE:-$WORK/05_results}
ROOT=${ECCDNA_OUTPUT_OVERRIDE:-$RES/fig5_xfer}
LOG=${LOG_DIR:-$WORK/.log}/fig5_xfer_eval_20261020.log
ATT=$ROOT/_4merlr_attempts.tsv
LOCK_DIR=${LOCK_DIR:-$WORK/.lock}       # GPU 单实例锁目录（与 15/17/25/27/28 号共用同一锁文件）

CONDA_ENVS=${CONDA_ENVS_DIR:-$HOME/miniconda3/envs}
CNNPY=${ECCDNA_PY_CNN:-$CONDA_ENVS/cnn/bin/python}

SPECIES="Ga Gr F1 Gh At Rice"
KINDS="caduceus dnabert2 ntv2 plantcaduceus"
COMBOS="GaGrF1 Cotton4"
PAIRTSV=$ROOT/_manifest/xfer_pairs.tsv

log(){ echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
getf(){ grep -E "^$1:" "$2" 2>/dev/null | head -1 | awk '{print $2}'; }

dataset(){ case $1 in
  Ga) echo Ga_union_512_N_S;;  Gr) echo Gr_union_512_N_S;;
  F1) echo F1_union_512_N_S;;  Gh) echo Gh_union_512_N_S;;
  At) echo At_union_512_N_S_D250;; Rice) echo Rice_union_512_N_S_D2000;;
esac; }

# 嵌入来源根（与 xfer_audit_20261020.py 的 KIND_ROOT 逐字一致）
kind_root(){ # $1=kind $2=species
  case "$1:$2" in
    caduceus:Gh)  echo $RES/lengrad/Gh_union_512_N_S/caduceus;;
    caduceus:Ga)  echo $RES/cotton_union_strict/Ga_union_512_N_S/caduceus;;
    caduceus:Gr)  echo $RES/cotton_union_strict/Gr_union_512_N_S/caduceus;;
    caduceus:F1)  echo $RES/cotton_union_strict/F1_union_512_N_S/caduceus;;
    caduceus:At)  echo $RES/arab_variety/At_union_512_N_S_D250/caduceus;;
    caduceus:Rice) echo $RES/rice_variety/Rice_union_512_N_S_D2000/caduceus;;
    dnabert2:Gh)  echo $RES/lengrad/Gh_union_512_N_S/dnabert2;;
    dnabert2:Ga)  echo $RES/cotton_union_strict/Ga_union_512_N_S/dnabert2;;
    dnabert2:Gr)  echo $RES/cotton_union_strict/Gr_union_512_N_S/dnabert2;;
    dnabert2:F1)  echo $RES/cotton_union_strict/F1_union_512_N_S/dnabert2;;
    dnabert2:At)  echo $RES/arab_variety/At_union_512_N_S_D250/dnabert2;;
    dnabert2:Rice) echo $RES/rice_variety/Rice_union_512_N_S_D2000/dnabert2;;
    ntv2:Gh)      echo $RES/lengrad/Gh_union_512_N_S/ntv2;;
    ntv2:Ga)      echo $RES/cotton_union_strict/Ga_union_512_N_S/ntv2;;
    ntv2:Gr)      echo $RES/cotton_union_strict/Gr_union_512_N_S/ntv2;;
    ntv2:F1)      echo $RES/cotton_union_strict/F1_union_512_N_S/ntv2;;
    ntv2:At)      echo $RES/arab_variety/At_union_512_N_S_D250/ntv2;;
    ntv2:Rice)    echo $RES/rice_variety/Rice_union_512_N_S_D2000/ntv2;;
    plantcaduceus:Gh) echo $RES/lengrad_plantcad/Gh_union_512_N_S;;  # ⚠️ 09-20 版嵌入；plantcad_l32/Gh 是 09-17 旧负抽样，弃用
    plantcaduceus:*) echo $RES/plantcad_l32/$(dataset $2);;
  esac; }

members_of(){ case $1 in GaGrF1) echo "Ga Gr F1";; Cotton4) echo "Ga Gr F1 Gh";; *) echo "$1";; esac; }
train_dir_of(){ # 单物种 → 标准集 train；组合 → 薄拼接目录
  case $1 in GaGrF1) echo $DSB/XFER_train_GaGrF1_union_512_N_S/train;;
             Cotton4) echo $DSB/XFER_train_Cotton4_union_512_N_S/train;;
             *) echo $DSB/$(dataset $1)/train;; esac; }

# 已登记迁移对（train|test 两列；_selfcheck 行除外）
pairs(){ awk -F'\t' 'NR>1 && $1!~/_selfcheck/ {print $2"|"$5}' "$PAIRTSV"; }

mkdir -p "$(dirname "$LOG")" "$ROOT"
PHASES=${*:-"selfcheck llm base4mer gpucnn"}

# ---------- 阶段 selfcheck：A→A 对角线 ----------
phase_selfcheck(){
  log "=== 阶段 selfcheck：对角线复现图3 RF AUC ==="
  local fail=0
  for sp in $SPECIES; do
    for kind in $KINDS; do
      local out=$ROOT/_selfcheck-$sp/$kind src=$(kind_root $kind $sp)
      mkdir -p "$out"; cd "$out" || { fail=1; continue; }
      for f in train_emb.npy train_y.npy test_emb.npy test_y.npy; do ln -sf "$src/$f" "$f"; done
      if ! grep -qE '^RF\s*:' results.txt 2>/dev/null; then
        log "  [$kind] selfcheck $sp 拟合中"
        "$CNNPY" "$SCR/11_评测_嵌入分类.py" --emb_dir . > cls.log 2>&1
      fi
      local got ref
      got=$(grep -oE 'AUC=[0-9.]+' results.txt | head -1 | cut -d= -f2)
      ref=$(awk -F'\t' -v k="$kind" -v sp="$sp" '$1==k && $2==sp && $3=="train" && $4=="emb"{print $9; exit}' \
            "$ROOT/_manifest/xfer_emb_manifest.tsv")
      if [ -n "$got" ] && [ -n "$ref" ] && awk -v a="$got" -v b="$ref" 'BEGIN{exit (a==b)?0:1}'; then
        log "  [PASS] $kind $sp 复现 AUC=$got"
      else
        log "  [FAIL] $kind $sp 复现 AUC=$got ≠ 图3 $ref —— staging 有错，停止后续阶段"
        fail=1
      fi
    done
  done
  [ "$fail" = "0" ] || exit 4
  log "=== selfcheck 全部通过 ==="
}

# ---------- 阶段 llm：32 对 × 4 大模型 ----------
stage_llm(){ # $1=out_dir $2=train_side $3=test_species $4=kind
  local out=$1 tr=$2 te=$3 kind=$4 src_te=$(kind_root $kind $te)
  mkdir -p "$out"; cd "$out"
  case $tr in
    GaGrF1|Cotton4) ln -sf "$ROOT/_combo_emb/$tr/$kind/train_emb.npy" train_emb.npy
                    ln -sf "$ROOT/_combo_emb/$tr/$kind/train_y.npy" train_y.npy;;
    *)              ln -sf "$(kind_root $kind $tr)/train_emb.npy" train_emb.npy
                    ln -sf "$(kind_root $kind $tr)/train_y.npy" train_y.npy;;
  esac
  ln -sf "$src_te/test_emb.npy" test_emb.npy
  ln -sf "$src_te/test_y.npy"   test_y.npy
}
phase_llm(){
  log "=== 阶段 llm：迁移对 × 4 大模型（CPU，复用嵌入）==="
  local n=0
  while IFS='|' read -r tr te; do
    for kind in $KINDS; do
      local out=$ROOT/$tr-2-$te/$kind
      if grep -qE '^RF\s*:' "$out/results.txt" 2>/dev/null; then continue; fi
      log "  [$kind] $tr-2-$te"
      stage_llm "$out" "$tr" "$te" "$kind"
      "$CNNPY" "$SCR/11_评测_嵌入分类.py" --emb_dir . > cls.log 2>&1 \
        || { log "    !! 分类器失败（见 $out/cls.log）"; continue; }
      grep -E '^RF\s*:' results.txt | tail -1 | tee auc.txt
      n=$((n+1))
    done
  done < <(pairs)
  log "=== 阶段 llm 完成（新拟合 $n 格）==="
}

# ---------- 阶段 base4mer：32 对 × 4merLR（CPU）----------
phase_base4mer(){
  log "=== 阶段 base4mer：迁移对 × 4merLR ==="
  mkdir -p "$(dirname "$ATT")"
  [ -s "$ATT" ] || printf 'pair\tseed\tauc\tacc\tprecision\trecall\tf1\tmcc\tc_best\tprob_std\tverdict\n' > "$ATT"
  while IFS='|' read -r tr te; do
    local pair="$tr-2-$te"
    local out=$ROOT/$pair/4merlr
    if [ -s "$out/test_4merlr_probs.npy" ] && [ -s "$out/自检结果.txt" ] \
       && grep -qE '^verdict: (OK|TRAIN_FAILED)$' "$out/自检结果.txt"; then continue; fi
    log "  [4merlr] $pair"
    mkdir -p "$out"; cd "$out"
    nice -n 19 "$CNNPY" "$SCR/09_评测_4merLR基线.py" \
      --train_dir "$(train_dir_of $tr)" --test_dir "$DSB/$(dataset $te)/test" \
      --seq_len 512 --seed 42 > train.log 2>&1
    printf '%s\t42\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$pair" \
      "$(getf auc 自检结果.txt)" "$(getf acc 自检结果.txt)" "$(getf precision 自检结果.txt)" \
      "$(getf recall 自检结果.txt)" "$(getf f1 自检结果.txt)" "$(getf mcc 自检结果.txt)" \
      "$(getf c_best 自检结果.txt)" "$(getf prob_std 自检结果.txt)" "$(getf verdict 自检结果.txt)" \
      >> "$ATT" 2>/dev/null || log "    !! 无自检结果.txt"
  done < <(pairs)
  log "=== 阶段 base4mer 完成 ==="
}

# ---------- 阶段 gpucnn：CNN/DeepBind 训一次/侧 + eval-only ----------
wait_fig4_done(){
  while pgrep -f 'run_lengrad_eval_v2.sh' >/dev/null 2>&1 \
     || pgrep -f '_supervise_lengrad_eval_20261019' >/dev/null 2>&1; do
    log "  [gpu-wait] fig4 批B 仍在跑（守护/驱动存活），600s 后再查"
    sleep 600
  done
  log "  [gpu-wait] fig4 批B 已结束，可动 GPU"
}
wait_for_gpu(){
  local st used rest total util free
  while :; do
    st=$(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    if [ -z "$st" ]; then log "  [gpu] nvidia-smi 无输出，60s 后重试"; sleep 60; continue; fi
    used=${st%%,*}; rest=${st#*,}; total=${rest%%,*}; util=${rest##*,}; free=$(( total - used ))
    if [ "$free" -ge "${GPU_NEED_MB:-6000}" ] && [ "$util" -lt "${GPU_MAX_UTIL:-30}" ]; then
      log "  [gpu] 可用：free=${free}MiB util=${util}%"; return 0
    fi
    log "  [gpu] 等待中：free=${free}MiB util=${util}%"; sleep 60
  done
}
pair_full(){ # 满格判据：7 列模型产物齐
  local d=$ROOT/$1 ok=1
  for m in cnn deepbind caduceus dnabert2 ntv2 plantcaduceus; do [ -s "$d/$m/auc.txt" ] || ok=0; done
  [ -s "$d/4merlr/自检结果.txt" ] || ok=0
  [ "$ok" = "1" ]
}
phase_gpucnn(){
  log "=== 阶段 gpucnn：CNN/DeepBind（先等 fig4 批B，再取共用 GPU 锁）==="
  wait_fig4_done
  mkdir -p "$LOCK_DIR"
  exec 9>"$LOCK_DIR/fig4_gpu_eval.lock"
  if ! flock -w 86400 9; then log "!! 24h 未取得 GPU 锁（fig4_gpu_eval.lock），退出"; exit 3; fi
  log "  已取得单实例 GPU 锁"
  wait_for_gpu

  local sides="$SPECIES $COMBOS"
  for tr in $sides; do
    local members="$(members_of $tr)"
    # 该 train 侧已登记的 test 物种（来自配对表）
    local tests=$(awk -F'\t' -v t="$tr" 'NR>1 && $2==t && $1!~/_selfcheck/{print $5}' "$PAIRTSV")
    [ -n "$tests" ] || { log "  [skip] $tr 无登记 test，跳过"; continue; }
    # 主 test = 登记表中第一个（固定序，训练运行直接产出它的概率）
    local primary=$(echo "$tests" | head -1)

    for M in cnn deepbind; do
      local tlib=$ROOT/_trainlib/$tr/$M
      mkdir -p "$tlib"; cd "$tlib"
      local model_pth probs_npy
      if [ "$M" = "cnn" ]; then model_pth=best_cnn_model.pth; probs_npy=test_cnn_probs.npy
      else model_pth=best_deepbind_model.pth; probs_npy=test_deepbind_probs.npy; fi
      if [ ! -s "$model_pth" ] || [ ! -s "$probs_npy" ]; then
        log "  [$M] 训练 train=$tr（主 test=$primary）"
        if [ "$M" = "cnn" ]; then
          "$CNNPY" "$SCR/09_评测_CNN基线_v2.py" --train_dir "$(train_dir_of $tr)" \
            --test_dir "$DSB/$(dataset $primary)/test" --seq_len 512 --seed 42 > train.log 2>&1 \
            || log "    !! CNN 训练异常（见 train.log）"
        else
          nice -n 19 "$CNNPY" "$SCR/09_评测_DeepBind基线_v2.py" --train_dir "$(train_dir_of $tr)" \
            --test_dir "$DSB/$(dataset $primary)/test" --seq_len 512 --seed 42 > train.log 2>&1 \
            || log "    !! DeepBind 训练异常（见 train.log）"
        fi
      else
        log "  [$M] train=$tr 已有模型，跳过训练"
      fi
      # 主 test：训练产物拷入对目录并统一复算 auc
      local pdir=$ROOT/$tr-2-$primary/$M
      mkdir -p "$pdir"; cd "$pdir"
      [ -s "$probs_npy" ] || cp "$tlib/$probs_npy" . 2>/dev/null
      ln -sf "$tlib/train.log" train.log
      [ -s 自检结果.txt ] || cp "$tlib/自检结果.txt" . 2>/dev/null   # deepbind 有则带
      if [ -s "$probs_npy" ] && [ ! -s auc.txt ]; then
        "$CNNPY" "$SCR/auc_from_probs.py" --probs "$probs_npy" \
          --y "$(kind_root caduceus $primary)/test_y.npy" --out auc.txt
      fi
      # 其余 test：eval-only
      for te in $tests; do
        local skip=0
        for m in $members; do [ "$te" = "$m" ] && skip=1; done
        [ "$skip" = "1" ] && continue
        pdir=$ROOT/$tr-2-$te/$M; mkdir -p "$pdir"; cd "$pdir"
        [ -s "$probs_npy" ] && [ -s auc.txt ] && continue
        log "  [$M] eval-only $tr-2-$te"
        if [ "$M" = "cnn" ]; then
          "$CNNPY" "$SCR/实施/eval_cnn_probs.py" --test_dir "$DSB/$(dataset $te)/test" \
            --model "$tlib/$model_pth" --seq_len 512 --out "$probs_npy" > eval.log 2>&1
        else
          "$CNNPY" "$SCR/eval_deepbind_probs.py" --test_dir "$DSB/$(dataset $te)/test" \
            --model "$tlib/$model_pth" --seq_len 512 --out "$probs_npy" > eval.log 2>&1
        fi
        "$CNNPY" "$SCR/auc_from_probs.py" --probs "$probs_npy" \
          --y "$(kind_root caduceus $te)/test_y.npy" --out auc.txt >> eval.log 2>&1 \
          || log "    !! $tr-2-$te/$M 复算 AUC 失败"
      done
    done
  done
  log "=== 阶段 gpucnn 完成 ==="
}

# ---------- 进度汇报 ----------
progress(){
  local total=0 full=0
  while IFS='|' read -r tr te; do
    total=$((total+1)); pair_full "$tr-2-$te" && full=$((full+1))
  done < <(pairs)
  log "进度：满格 $full/$total 对"
}

for ph in $PHASES; do
  case $ph in
    selfcheck) phase_selfcheck;;
    llm)       phase_llm;;
    base4mer)  phase_base4mer;;
    gpucnn)    phase_gpucnn;;
    progress)  progress;;
    *) echo "未知阶段 $ph"; exit 2;;
  esac
done
progress
log "=== FIG5_XFER_EVAL_DONE 阶段=[$PHASES] 根=$ROOT ==="
