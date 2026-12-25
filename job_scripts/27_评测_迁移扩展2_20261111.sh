#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/_paths.sh" || exit $?
eccdna_paths " dataset-root results-root output-root scripts-dir " "$@" || exit $?
set -- "${ECCDNA_PATH_ARGS[@]}"

set -uo pipefail  # 迁移阶梯补全四件：GaGr-2-Rice、GaGrF1-2-Rice、Rice-2-GaGrPool、Rice-2-GaGrF1Pool；阶段 build → llm4mer → gpucnn（幂等）
SCR=${ECCDNA_SCRIPTS_OVERRIDE:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}   # 仓库根（本脚本所在目录）；基线/嵌入/分类/指标辅助脚本一律调用仓库内实现
WORK=${ECCDNA_ROOT:-.}                  # 数据根：含 04_datasets/ 05_results/
DSB=${ECCDNA_DATASET_OVERRIDE:-$WORK/04_datasets}; RES=${ECCDNA_RESULTS_OVERRIDE:-$WORK/05_results}
ROOT=${ECCDNA_OUTPUT_OVERRIDE:-$RES/fig5_xfer}
LOG=${LOG_DIR:-$WORK/.log}/fig5_xfer_ext2_20261111.log
LOCK_DIR=${LOCK_DIR:-$WORK/.lock}       # GPU 单实例锁目录（与 15/17 及其余迁移驱动共用同一锁文件）
CONDA_ENVS=${CONDA_ENVS_DIR:-/path/to/miniconda3/envs}
CNNPY=${ECCDNA_PY_CNN:-$CONDA_ENVS/cnn/bin/python}
KINDS="caduceus dnabert2 ntv2 plantcaduceus"

log(){ echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
dataset(){ case $1 in
  Ga) echo Ga_union_512_N_S;; Gr) echo Gr_union_512_N_S;; F1) echo F1_union_512_N_S;;
  Gh) echo Gh_union_512_N_S;; At) echo At_union_512_N_S_D250;; Rice) echo Rice_union_512_N_S_D2000;;
esac; }
kind_root(){ case "$1:$2" in
  caduceus:Gh)  echo $RES/lengrad/Gh_union_512_N_S/caduceus;;
  caduceus:Rice) echo $RES/rice_variety/Rice_union_512_N_S_D2000/caduceus;;
  dnabert2:Gh)  echo $RES/lengrad/Gh_union_512_N_S/dnabert2;;
  dnabert2:Rice) echo $RES/rice_variety/Rice_union_512_N_S_D2000/dnabert2;;
  ntv2:Gh)      echo $RES/lengrad/Gh_union_512_N_S/ntv2;;
  ntv2:Rice)    echo $RES/rice_variety/Rice_union_512_N_S_D2000/ntv2;;
  plantcaduceus:Gh) echo $RES/lengrad_plantcad/Gh_union_512_N_S;;
  plantcaduceus:Rice) echo $RES/plantcad_l32/$(dataset Rice);;
  caduceus:*|dnabert2:*|ntv2:*) echo $RES/cotton_union_strict/$(dataset $2)/$1;;
  plantcaduceus:*) echo $RES/plantcad_l32/$(dataset $2);;
esac; }
train_dir_of(){ case $1 in
  GaGr) echo $DSB/XFER_train_GaGr_union_512_N_S/train;;
  GaGrF1) echo $DSB/XFER_train_GaGrF1_union_512_N_S/train;;
  Cotton4) echo $DSB/XFER_train_Cotton4_union_512_N_S/train;;
  GaGrPool|GaGrF1Pool) echo "";;
  *) echo $DSB/$(dataset $1)/train;; esac; }
pool_testdir(){ case $1 in
  GaGrPool) echo $DSB/XFER_test_GaGrPool_union_512_N_S/test;;
  GaGrF1Pool) echo $DSB/XFER_test_GaGrF1Pool_union_512_N_S/test;; esac; }
pool_members(){ case $1 in
  GaGrPool) echo "Ga Gr";; GaGrF1Pool) echo "Ga Gr F1";; esac; }

pool_y_fasta(){  # $1 = 池 test 目录（含 positive.fa / negative.fa）；stdout = 标签 npy 路径；cnn/deepbind/4merlr 概率按池 fasta 行序输出，不能用成员拼接的 test_y（错位会把 AUC 压向 0.5）
  local pd=$1 name yf
  name=$(basename "$(dirname "$pd")")
  yf="$ROOT/_combo_emb/_fasta_order_y/$name.fasta_order.npy"
  if [ ! -s "$yf" ]; then
    mkdir -p "$(dirname "$yf")"
    "$CNNPY" - "$pd" "$yf" <<'PYEOF'  # 内嵌 Python 不得向 stdout 打印（返回值靠 $(...) 捕获 stdout，提示走 stderr）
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

phase_build(){  # 阶段 build：仅两池 fasta + 池嵌入
  log "=== build：GaGrPool / GaGrF1Pool 测试池（fasta + 4 kind 嵌入） ==="
  for pool in GaGrPool GaGrF1Pool; do
    local pd; pd=$(pool_testdir $pool)
    if [ ! -s "$pd/positive.fa" ]; then
      mkdir -p "$pd"
      for part in positive negative; do
        : > "$pd/$part.fa"
        for sp in $(pool_members $pool); do
          sed "s/^>/>${sp}|/" "$DSB/$(dataset $sp)/test/$part.fa" >> "$pd/$part.fa"
        done
      done
      log "  $pool 测试池建成 pos=$(grep -c '^>' $pd/positive.fa) neg=$(grep -c '^>' $pd/negative.fa)"
    else log "  $pool fasta 已存在"; fi
    for kind in $KINDS; do
      local c=$ROOT/_combo_emb/${pool}_test/$kind
      if [ -s "$c/test_emb.npy" ]; then continue; fi
      mkdir -p "$c"
      local args=""; for sp in $(pool_members $pool); do args="$args $sp"; done
      "$CNNPY" - "$RES" "$c" $args <<'PYEOF'
import sys, os
import numpy as np
root, out, members = sys.argv[1], sys.argv[2], sys.argv[3:]   # root＝结果根 05_results（由调用方传入）
def kr(kind, sp):
    ds = {"Gh":"Gh_union_512_N_S","Ga":"Ga_union_512_N_S","Gr":"Gr_union_512_N_S",
          "F1":"F1_union_512_N_S","At":"At_union_512_N_S_D250","Rice":"Rice_union_512_N_S_D2000"}[sp]
    if kind in ("caduceus","dnabert2","ntv2"):
        if sp=="Gh": return f"{root}/lengrad/{ds}/{kind}"
        return f"{root}/cotton_union_strict/{ds}/{kind}"
    if sp=="Gh": return f"{root}/lengrad_plantcad/{ds}"
    return f"{root}/plantcad_l32/{ds}"
kind = os.path.basename(out)
E=[np.load(os.path.join(kr(kind,sp),"test_emb.npy")) for sp in members]
Y=[np.load(os.path.join(kr(kind,sp),"test_y.npy")) for sp in members]
np.save(os.path.join(out,"test_emb.npy"), np.vstack(E))
np.save(os.path.join(out,"test_y.npy"), np.concatenate(Y))
print(f"  _combo_emb/{os.path.basename(os.path.dirname(out))}/{kind}: emb={np.vstack(E).shape} pos={int(np.concatenate(Y).sum())}")
PYEOF
    done
  done
  log "=== build 完成 ==="
}

phase_llm4mer(){  # 阶段 llm4mer（CPU）
  log "=== llm4mer：GaGr-2-Rice / GaGrF1-2-Rice / Rice-2-{GaGrPool,GaGrF1Pool} ==="
  for pair in "GaGr Rice" "GaGrF1 Rice"; do  # ① 常规两对（combo 训练 → Rice 测试）
    set -- $pair; local tr=$1 te=$2
    for kind in $KINDS; do
      local out=$ROOT/$tr-2-$te/$kind
      if grep -qE '^RF\s*:' "$out/results.txt" 2>/dev/null; then continue; fi
      log "  [$kind] $tr-2-$te"
      mkdir -p "$out"; cd "$out"
      ln -sf "$ROOT/_combo_emb/$tr/$kind/train_emb.npy" train_emb.npy
      ln -sf "$ROOT/_combo_emb/$tr/$kind/train_y.npy" train_y.npy
      ln -sf "$(kind_root $kind $te)/test_emb.npy" test_emb.npy
      ln -sf "$(kind_root $kind $te)/test_y.npy" test_y.npy
      "$CNNPY" "$SCR/11_评测_嵌入分类.py" --emb_dir . > cls.log 2>&1 || log "    !! 分类器失败"
      grep -E '^RF\s*:' results.txt | tail -1 | tee auc.txt
    done
  done
  for pool in GaGrPool GaGrF1Pool; do  # ② 反向两池（Rice 训练 → 池拼接嵌入测试）
    for kind in $KINDS; do
      local out=$ROOT/Rice-2-$pool/$kind
      if grep -qE '^RF\s*:' "$out/results.txt" 2>/dev/null; then continue; fi
      log "  [$kind] Rice-2-$pool"
      mkdir -p "$out"; cd "$out"
      ln -sf "$(kind_root $kind Rice)/train_emb.npy" train_emb.npy
      ln -sf "$(kind_root $kind Rice)/train_y.npy" train_y.npy
      ln -sf "$ROOT/_combo_emb/${pool}_test/$kind/test_emb.npy" test_emb.npy
      ln -sf "$ROOT/_combo_emb/${pool}_test/$kind/test_y.npy" test_y.npy
      "$CNNPY" "$SCR/11_评测_嵌入分类.py" --emb_dir . > cls.log 2>&1 || log "    !! 分类器失败"
      grep -E '^RF\s*:' results.txt | tail -1 | tee auc.txt
    done
  done
  for pair in "GaGr Rice" "GaGrF1 Rice"; do  # ③ 4merLR 四格
    set -- $pair; local tr=$1 te=$2
    local out=$ROOT/$tr-2-$te/4merlr
    if grep -qE '^verdict:' "$out/自检结果.txt" 2>/dev/null; then continue; fi
    log "  [4merlr] $tr-2-$te"
    mkdir -p "$out"; cd "$out"
    "$CNNPY" "$SCR/09_评测_4merLR基线.py" --train_dir "$(train_dir_of $tr)" \
      --test_dir "$DSB/$(dataset $te)/test" --seq_len 512 --seed 42 > train.log 2>&1 || log "    !! 4merlr 失败"
  done
  for pool in GaGrPool GaGrF1Pool; do
    local out=$ROOT/Rice-2-$pool/4merlr
    if grep -qE '^verdict:' "$out/自检结果.txt" 2>/dev/null; then continue; fi
    log "  [4merlr] Rice-2-$pool"
    mkdir -p "$out"; cd "$out"
    "$CNNPY" "$SCR/09_评测_4merLR基线.py" --train_dir "$DSB/$(dataset Rice)/train" \
      --test_dir "$(pool_testdir $pool)" --seq_len 512 --seed 42 > train.log 2>&1 || log "    !! 4merlr 失败"
  done
  log "=== llm4mer 完成 ==="
}

wait_for_gpu(){  # 阶段 gpucnn（全部 eval-only，复用 _trainlib）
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
  log "=== gpucnn：4 对 × cnn/deepbind 全 eval-only（_trainlib/{GaGr,GaGrF1,Rice}） ==="
  mkdir -p "$LOCK_DIR"
  exec 9>"$LOCK_DIR/fig4_gpu_eval.lock"
  flock -w 86400 9 || { log "!! 24h 未取得 GPU 锁"; exit 3; }
  log "  已取得 GPU 锁"; wait_for_gpu
  for job in "GaGr Rice single" "GaGrF1 Rice single" "Rice GaGrPool pool" "Rice GaGrF1Pool pool"; do
    set -- $job; local tr=$1 te=$2 mode=$3
    local ysrc tdir
    if [ "$mode" = pool ]; then
      tdir=$(pool_testdir $te)
      ysrc=$(pool_y_fasta "$tdir")     # cnn/deepbind 的概率按池 fasta 行序输出 → fasta 行序标签（pool_y_fasta）
    else
      ysrc=$(kind_root caduceus $te)/test_y.npy
      tdir=$DSB/$(dataset $te)/test
    fi
    for M in cnn deepbind; do
      if [ "$M" = cnn ]; then mp=$ROOT/_trainlib/$tr/cnn/best_cnn_model.pth; pn=test_cnn_probs.npy; ev=$SCR/实施/eval_cnn_probs.py
      else mp=$ROOT/_trainlib/$tr/deepbind/best_deepbind_model.pth; pn=test_deepbind_probs.npy; ev=$SCR/eval_deepbind_probs.py; fi
      [ -s "$mp" ] || { log "  [skip] _trainlib/$tr/$M 无模型"; continue; }
      local pdir=$ROOT/$tr-2-$te/$M; mkdir -p "$pdir"; cd "$pdir"
      [ -s "$pn" ] && [ -s auc.txt ] && continue
      log "  [$M] eval-only $tr-2-$te($mode)"
      "$CNNPY" "$ev" --test_dir "$tdir" --model "$mp" --seq_len 512 --out "$pn" > eval.log 2>&1
      "$CNNPY" "$SCR/auc_from_probs.py" --probs "$pn" --y "$ysrc" --out auc.txt >> eval.log 2>&1 || log "    !! AUC 复算失败"
    done
  done
  log "=== gpucnn 完成 ==="
}

PHASES=${*:-"build llm4mer gpucnn"}
for ph in $PHASES; do
  case $ph in build) phase_build;; llm4mer) phase_llm4mer;; gpucnn) phase_gpucnn;; *) echo "未知阶段 $ph"; exit 2;; esac
done
log "=== F5E09_EXT_DONE 阶段=[$PHASES] ==="
