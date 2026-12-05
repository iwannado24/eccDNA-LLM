#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/_paths.sh" || exit $?
eccdna_paths " dataset-root results-root output-root scripts-dir " "$@" || exit $?
set -- "${ECCDNA_PATH_ARGS[@]}"

# run_xfer_ext3_20261112.sh —— F5-E10：At→棉花池三件（反向池系列补 At 老师）
#   ① At-2-GaGrPool    （Ga+Gr test 池 36,481 正）
#   ② At-2-GaGrF1Pool  （Ga+Gr+F1 test 池 73,601 正）
#   ③ At-2-Cotton4     （四棉 test 池 101,951 正）
# 池 fasta（F5-E09 修毕验证：仅表头替换式前缀）与池嵌入（_combo_emb/{GaGrPool,GaGrF1Pool,CottonPool}_test）
# 全部现成；At 训练嵌入/_trainlib/At 现成 —— 本轮零 fasta 构建、零新训练。
# 阶段：verify（物料齐备断言）→ llm4mer（CPU）→ gpucnn（GPU 锁，全 eval-only）
# 协议同 25/27 号；幂等跳过已有产物。
set -uo pipefail
SCR=${ECCDNA_SCRIPTS_OVERRIDE:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}   # 仓库根（本脚本所在目录）；基线/嵌入/分类/指标辅助脚本一律调用仓库内实现
WORK=${ECCDNA_ROOT:-.}                  # 数据根：含 04_datasets/ 05_results/
DSB=${ECCDNA_DATASET_OVERRIDE:-$WORK/04_datasets}; RES=${ECCDNA_RESULTS_OVERRIDE:-$WORK/05_results}
ROOT=${ECCDNA_OUTPUT_OVERRIDE:-$RES/fig5_xfer}
LOG=${LOG_DIR:-$WORK/.log}/fig5_xfer_ext3_20261112.log
LOCK_DIR=${LOCK_DIR:-$WORK/.lock}       # GPU 单实例锁目录（与 15/17 及其余迁移驱动共用同一锁文件）
CONDA_ENVS=${CONDA_ENVS_DIR:-$HOME/miniconda3/envs}
CNNPY=${ECCDNA_PY_CNN:-$CONDA_ENVS/cnn/bin/python}
KINDS="caduceus dnabert2 ntv2 plantcaduceus"

log(){ echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
kind_root(){ case "$1:$2" in
  caduceus:At) echo $RES/arab_variety/At_union_512_N_S_D250/caduceus;;
  dnabert2:At) echo $RES/arab_variety/At_union_512_N_S_D250/dnabert2;;
  ntv2:At)     echo $RES/arab_variety/At_union_512_N_S_D250/ntv2;;
  plantcaduceus:At) echo $RES/plantcad_l32/At_union_512_N_S_D250;;
esac; }
pool_testdir(){ case $1 in
  GaGrPool) echo $DSB/XFER_test_GaGrPool_union_512_N_S/test;;
  GaGrF1Pool) echo $DSB/XFER_test_GaGrF1Pool_union_512_N_S/test;;
  Cotton4) echo $DSB/XFER_test_Cotton4_union_512_N_S/test;; esac; }
pool_embdir(){ case $1 in
  GaGrPool) echo $ROOT/_combo_emb/GaGrPool_test;;
  GaGrF1Pool) echo $ROOT/_combo_emb/GaGrF1Pool_test;;
  Cotton4) echo $ROOT/_combo_emb/CottonPool_test;; esac; }
pool_posexpect(){ case $1 in
  GaGrPool) echo 36481;; GaGrF1Pool) echo 73601;; Cotton4) echo 101951;; esac; }

# ---------- 池级测试的 fasta 行序标签 ----------
# cnn / deepbind（以及 4merlr）的概率按测试目录的 fasta 行序输出：全部正样本在前、全部负样本在后。
# 合并测试池的 _combo_emb/<pool>_test/<kind>/test_y.npy 则是各成员 test_y 逐个按 [正,负] 拼接 —— 与 fasta 行序
# 相比样本数相同、行序不同，不能直接当作这三个模型的标签（错位会把 AUC 压向 0.5）。
# 本函数按池 fasta 行序生成标签（计数口径与基线脚本 read_fasta_sequences 一致：剔除含 N 的整条序列）。
pool_y_fasta(){  # $1 = 池 test 目录（含 positive.fa / negative.fa）；stdout = 标签 npy 路径
  local pd=$1 name yf
  name=$(basename "$(dirname "$pd")")
  yf="$ROOT/_combo_emb/_fasta_order_y/$name.fasta_order.npy"
  if [ ! -s "$yf" ]; then
    mkdir -p "$(dirname "$yf")"
    # ⚠️ 下面这段 Python 不得向 stdout 打印：本函数的返回值靠 $(...) 捕获 stdout，提示信息一律走 stderr
    "$CNNPY" - "$pd" "$yf" <<'PYEOF'
import sys
import numpy as np
from Bio import SeqIO
d, out = sys.argv[1], sys.argv[2]
def n_nofn(fa):
    return sum(1 for r in SeqIO.parse(fa, "fasta") if "N" not in str(r.seq).upper())
n_pos, n_neg = n_nofn(d + "/positive.fa"), n_nofn(d + "/negative.fa")
np.save(out, np.array([1] * n_pos + [0] * n_neg, dtype=np.int64))
PYEOF
    echo "  [pool_y_fasta] 已生成池 fasta 行序标签文件：$yf" >&2
  fi
  echo "$yf"
}

# ---------- 阶段 verify：物料齐备 + 池计数断言（不给静默错数留门） ----------
phase_verify(){
  log "=== verify：三池 fasta/嵌入 + At 侧物料断言 ==="
  local ok=1
  for pool in GaGrPool GaGrF1Pool Cotton4; do
    local pd; pd=$(pool_testdir $pool)
    if [ ! -s "$pd/positive.fa" ]; then log "  !! 缺 $pd/positive.fa"; ok=0; fi
    # 计数断言：池正例数必须精确匹配（ fasta 头行数；序列行不以 > 开头——F5-E09 事故口径）
    local n; n=$(grep -c '^>' "$pd/positive.fa" 2>/dev/null || echo 0)
    if [ "$n" != "$(pool_posexpect $pool)" ]; then log "  !! $pool pos=$n 应=$(pool_posexpect $pool)"; ok=0; fi
    # 抽查第二行必须为纯序列（不带 > 前缀）
    local l2; l2=$(sed -n 2p "$pd/positive.fa")
    case "$l2" in ">"*) log "  !! $pool 第二行以>开头（行首插入事故特征）"; ok=0;; esac
    for kind in $KINDS; do
      [ -s "$(pool_embdir $pool)/$kind/test_emb.npy" ] || { log "  !! 缺 池嵌入 $pool/$kind"; ok=0; }
    done
  done
  for kind in $KINDS; do
    [ -s "$(kind_root $kind At)/train_emb.npy" ] || { log "  !! 缺 At train_emb $kind"; ok=0; }
  done
  for M in cnn deepbind; do
    [ -s "$ROOT/_trainlib/At/$M/best_${M}_model.pth" ] || { log "  !! 缺 _trainlib/At/$M 模型"; ok=0; }
  done
  [ "$ok" = 1 ] && log "  物料断言全过" || { log "!! 物料断言失败，终止"; exit 3; }
}

# ---------- 阶段 llm4mer（CPU） ----------
phase_llm4mer(){
  log "=== llm4mer：At-2-{GaGrPool, GaGrF1Pool, Cotton4} ==="
  for pool in GaGrPool GaGrF1Pool Cotton4; do
    for kind in $KINDS; do
      local out=$ROOT/At-2-$pool/$kind
      if grep -qE '^RF\s*:' "$out/results.txt" 2>/dev/null; then continue; fi
      log "  [$kind] At-2-$pool"
      mkdir -p "$out"; cd "$out"
      ln -sf "$(kind_root $kind At)/train_emb.npy" train_emb.npy
      ln -sf "$(kind_root $kind At)/train_y.npy" train_y.npy
      ln -sf "$(pool_embdir $pool)/$kind/test_emb.npy" test_emb.npy
      ln -sf "$(pool_embdir $pool)/$kind/test_y.npy" test_y.npy
      "$CNNPY" "$SCR/11_评测_嵌入分类.py" --emb_dir . > cls.log 2>&1 || log "    !! 分类器失败"
      grep -E '^RF\s*:' results.txt | tail -1 | tee auc.txt
    done
    local out4=$ROOT/At-2-$pool/4merlr
    if ! grep -qE '^verdict:' "$out4/自检结果.txt" 2>/dev/null; then
      log "  [4merlr] At-2-$pool"
      mkdir -p "$out4"; cd "$out4"
      "$CNNPY" "$SCR/09_评测_4merLR基线.py" --train_dir "$DSB/At_union_512_N_S_D250/train" \
        --test_dir "$(pool_testdir $pool)" --seq_len 512 --seed 42 > train.log 2>&1 || log "    !! 4merlr 失败"
    fi
  done
  log "=== llm4mer 完成 ==="
}

# ---------- 阶段 gpucnn（全 eval-only，复用 _trainlib/At） ----------
wait_for_gpu(){
  while :; do
    local st used rest total util free
    st=$(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    [ -z "$st" ] && { sleep 60; continue; }
    used=${st%%,*}; rest=${st#*,}; total=${rest%%,*}; util=${rest##*,}; free=$(( total - used ))
    if [ "$free" -ge 6000 ] && [ "$util" -lt 30 ]; then log "  [gpu] 可用 free=${free}MiB"; return 0; fi
    log "  [gpu] 等待 free=${free}MiB util=${util}%"; sleep 60
  done
}
phase_gpucnn(){
  log "=== gpucnn：3 池 × cnn/deepbind eval-only（_trainlib/At） ==="
  mkdir -p "$LOCK_DIR"
  exec 9>"$LOCK_DIR/fig4_gpu_eval.lock"
  flock -w 86400 9 || { log "!! 24h 未取得 GPU 锁"; exit 3; }
  log "  已取得 GPU 锁"; wait_for_gpu
  for pool in GaGrPool GaGrF1Pool Cotton4; do
    for M in cnn deepbind; do
      if [ "$M" = cnn ]; then mp=$ROOT/_trainlib/At/cnn/best_cnn_model.pth; pn=test_cnn_probs.npy; ev=$SCR/实施/eval_cnn_probs.py
      else mp=$ROOT/_trainlib/At/deepbind/best_deepbind_model.pth; pn=test_deepbind_probs.npy; ev=$SCR/eval_deepbind_probs.py; fi
      local pdir=$ROOT/At-2-$pool/$M; mkdir -p "$pdir"; cd "$pdir"
      [ -s "$pn" ] && [ -s auc.txt ] && continue
      log "  [$M] eval-only At-2-$pool"
      "$CNNPY" "$ev" --test_dir "$(pool_testdir $pool)" --model "$mp" --seq_len 512 --out "$pn" > eval.log 2>&1
      "$CNNPY" "$SCR/auc_from_probs.py" --probs "$pn" --y "$(pool_y_fasta "$(pool_testdir $pool)")" --out auc.txt >> eval.log 2>&1 || log "    !! AUC 复算失败"   # fasta 行序标签
    done
  done
  log "=== gpucnn 完成 ==="
}

PHASES=${*:-"verify llm4mer gpucnn"}
for ph in $PHASES; do
  case $ph in verify) phase_verify;; llm4mer) phase_llm4mer;; gpucnn) phase_gpucnn;; *) echo "未知阶段 $ph"; exit 2;; esac
done
log "=== F5E10_EXT_DONE 阶段=[$PHASES] ==="
