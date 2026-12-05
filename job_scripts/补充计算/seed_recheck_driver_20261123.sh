#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/../_paths.sh" || exit $?
eccdna_paths " output-root scripts-dir " "$@" || exit $?
set -- "${ECCDNA_PATH_ARGS[@]}"

# seed_recheck driver —— zt#901 运行间变异（用户批准）：基线换 seed 重训 + RF 换 seed 重拟合 + 汇总
set -u
# 环境变量：ECCDNA_ROOT（数据根，含 04_datasets/ 05_results/）、LOG_DIR、LOCK_DIR、CONDA_ENVS_DIR、ECCDNA_PY_CNN（cnn 环境解释器）。
# 调用仓库内实现：09_评测_{CNN基线,DeepBind基线}_v2.py、09_评测_4merLR基线.py；RF 换种子与汇总脚本在本目录。
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)   # 补充计算/
SC=${ECCDNA_SCRIPTS_OVERRIDE:-$(dirname "$HERE")}                                 # 仓库根
WORK=${ECCDNA_ROOT:-.}
DSROOT=$WORK/04_datasets
OUT=${ECCDNA_OUTPUT_OVERRIDE:-$WORK/05_results/seed_recheck_20261123}
LOG=${LOG_DIR:-$WORK/.log}/seed_recheck_20261123.log
LOCK_DIR=${LOCK_DIR:-$WORK/.lock}
CONDA_ENVS=${CONDA_ENVS_DIR:-$HOME/miniconda3/envs}
CNNPY=${ECCDNA_PY_CNN:-$CONDA_ENVS/cnn/bin/python}
DS="At_union_512_N_S_D250 Gh_union_512_N_S Ga_union_512_N_S Gr_union_512_N_S F1_union_512_N_S Rice_union_512_N_S_D2000"
SEEDS="43 44 45"
mkdir -p "$OUT" "$(dirname "$LOG")" "$LOCK_DIR"
echo "[start] $(date '+%F %T')" >> "$LOG"

echo "[part1] RF 换 seed（CPU，基础模型读出侧）" >> "$LOG"
"$CNNPY" "$HERE/rf_seed_20261123.py" >> "$LOG" 2>&1 || echo "[FAIL] rf seed" >> "$LOG"

echo "[part2] 4merLR 换 seed（CPU）" >> "$LOG"
for ds in $DS; do
  for sd in $SEEDS; do
    O=$OUT/$ds/4merlr/seed$sd
    mkdir -p "$O"
    echo "[$(date '+%T')] 4merlr $ds seed$sd" >> "$LOG"
    (cd "$O" && nice -n 19 "$CNNPY" "$SC/09_评测_4merLR基线.py" \
        --train_dir $DSROOT/$ds/train --test_dir $DSROOT/$ds/test --seq_len 512 --seed $sd) >> "$LOG" 2>&1 \
      || echo "[FAIL] 4merlr $ds seed$sd" >> "$LOG"
  done
done

echo "[part3] CNN / DeepBind 换 seed 重训（GPU 锁内）" >> "$LOG"
for ds in $DS; do
  for m in cnn deepbind; do
    S="$SC/09_评测_CNN基线_v2.py"; [ "$m" = deepbind ] && S="$SC/09_评测_DeepBind基线_v2.py"
    ACT=leakyrelu; [ $m = deepbind ] && ACT=softplus
    for sd in $SEEDS; do
      O=$OUT/$ds/$m/seed$sd
      mkdir -p "$O"
      echo "[$(date '+%T')] $m $ds seed$sd" >> "$LOG"
      (cd "$O" && flock "$LOCK_DIR/fig4_gpu_eval.lock" \
          "$CNNPY" "$S" --train_dir $DSROOT/$ds/train --test_dir $DSROOT/$ds/test \
          --seq_len 512 --seed $sd --activation $ACT) >> "$LOG" 2>&1 \
        || echo "[FAIL] $m $ds seed$sd" >> "$LOG"
    done
  done
done

echo "[part4] 汇总" >> "$LOG"
"$CNNPY" "$HERE/seed_recheck_aggregate_20261123.py" >> "$LOG" 2>&1 || echo "[FAIL] aggregate" >> "$LOG"
echo "[done] $(date '+%F %T')" >> "$LOG"
touch "$OUT/_DONE"
