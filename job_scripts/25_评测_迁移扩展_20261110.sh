#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/_paths.sh" || exit $?
eccdna_paths " dataset-root results-root output-root scripts-dir " "$@" || exit $?
set -- "${ECCDNA_PATH_ARGS[@]}"

# run_xfer_ext_20261110.sh —— F5-E08：迁移阶梯/组合扩展三件
#   ① GaGr-2-At     （2 种档；新建 XFER_train_GaGr + _combo_emb/GaGr）
#   ② Cotton4-2-Rice（阶梯开水稻方向；组合嵌入与 _trainlib/Cotton4 全部现成）
#   ③ Rice-2-Cotton4（反向组合池；新建合并 test 池 CottonPool=Ga,Gr,F1,Gh 固定序）
# 阶段：build（CPU，建联训目录/组合嵌入/合并测试池）→ llm4mer（CPU）→ gpucnn（GPU 锁）
# 协议与 run_xfer_eval_20261020.sh 完全同轨：RF(500, rs=42)；CNN/DeepBind v2 seed42；4merLR seed42。
# 幂等：每格有产物即跳过。
set -uo pipefail
SCR=${ECCDNA_SCRIPTS_OVERRIDE:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}   # 仓库根（本脚本所在目录）；基线/嵌入/分类/指标辅助脚本一律调用仓库内实现
WORK=${ECCDNA_ROOT:-.}                  # 数据根：含 04_datasets/ 05_results/
DSB=${ECCDNA_DATASET_OVERRIDE:-$WORK/04_datasets}; RES=${ECCDNA_RESULTS_OVERRIDE:-$WORK/05_results}
ROOT=${ECCDNA_OUTPUT_OVERRIDE:-$RES/fig5_xfer}
LOG=${LOG_DIR:-$WORK/.log}/fig5_xfer_ext_20261110.log
LOCK_DIR=${LOCK_DIR:-$WORK/.lock}       # GPU 单实例锁目录（与 15/17 及其余迁移驱动共用同一锁文件）
CONDA_ENVS=${CONDA_ENVS_DIR:-$HOME/miniconda3/envs}
CNNPY=${ECCDNA_PY_CNN:-$CONDA_ENVS/cnn/bin/python}
KINDS="caduceus dnabert2 ntv2 plantcaduceus"
POOL_ORDER="Ga Gr F1 Gh"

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
  Cotton4) echo $DSB/XFER_train_Cotton4_union_512_N_S/train;;
  CottonPool) echo "";;
  *) echo $DSB/$(dataset $1)/train;; esac; }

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

# ---------- 阶段 build ----------
phase_build(){
  log "=== build：XFER_train_GaGr + _combo_emb/GaGr + CottonPool 测试池 ==="
  # ① GaGr 联训 fasta（Ga|/Gr| 前缀，同 Cotton4 风格）
  local d=$DSB/XFER_train_GaGr_union_512_N_S/train
  if [ ! -s "$d/positive.fa" ]; then
    mkdir -p "$d"
    for part in positive negative; do
      : > "$d/$part.fa"
      for sp in Ga Gr; do
        sed "s/^>/>${sp}|/" "$DSB/$(dataset $sp)/train/$part.fa" >> "$d/$part.fa"
      done
    done
    log "  XFER_train_GaGr 建成 pos=$(grep -c '^>' $d/positive.fa) neg=$(grep -c '^>' $d/negative.fa)"
  else log "  XFER_train_GaGr 已存在"; fi
  # ② 组合嵌入 _combo_emb/GaGr/{kind}（固定序 Ga,Gr 拼接）
  for kind in $KINDS; do
    local c=$ROOT/_combo_emb/GaGr/$kind
    if [ -s "$c/train_emb.npy" ]; then continue; fi
    mkdir -p "$c"
    "$CNNPY" - "$RES" "$c" Ga Gr <<'PYEOF'
import sys, os
import numpy as np
root, out, members = sys.argv[1], sys.argv[2], sys.argv[3:]   # root＝结果根 05_results（由调用方传入）
def kr(kind, sp):
    ds = {"Gh":"Gh_union_512_N_S","Ga":"Ga_union_512_N_S","Gr":"Gr_union_512_N_S",
          "F1":"F1_union_512_N_S","At":"At_union_512_N_S_D250","Rice":"Rice_union_512_N_S_D2000"}[sp]
    if kind=="caduceus" or kind=="dnabert2" or kind=="ntv2":
        if sp=="Gh": return f"{root}/lengrad/{ds}/{kind}"
        return f"{root}/cotton_union_strict/{ds}/{kind}"
    if sp=="Gh": return f"{root}/lengrad_plantcad/{ds}"
    return f"{root}/plantcad_l32/{ds}"
kind = os.path.basename(out)
E=[np.load(os.path.join(kr(kind,sp),"train_emb.npy")) for sp in members]
Y=[np.load(os.path.join(kr(kind,sp),"train_y.npy")) for sp in members]
np.save(os.path.join(out,"train_emb.npy"), np.vstack(E))
np.save(os.path.join(out,"train_y.npy"), np.concatenate(Y))
print(f"  _combo_emb/{os.path.basename(os.path.dirname(out))}/{kind}: emb={np.vstack(E).shape} pos={int(np.concatenate(Y).sum())}")
PYEOF
  done
  # ③ CottonPool 合并测试池（fasta + 每 kind 的 emb/y 拼接）
  local pd=$DSB/XFER_test_Cotton4_union_512_N_S/test
  if [ ! -s "$pd/positive.fa" ]; then
    mkdir -p "$pd"
    for part in positive negative; do
      : > "$pd/$part.fa"
      for sp in $POOL_ORDER; do
        sed "s/^>/>${sp}|/" "$DSB/$(dataset $sp)/test/$part.fa" >> "$pd/$part.fa"
      done
    done
    log "  CottonPool 测试池建成 pos=$(grep -c '^>' $pd/positive.fa)"
  else log "  CottonPool fasta 已存在"; fi
  for kind in $KINDS; do
    local c=$ROOT/_combo_emb/CottonPool_test/$kind
    if [ -s "$c/test_emb.npy" ]; then continue; fi
    mkdir -p "$c"
    "$CNNPY" - "$RES" "$c" Ga Gr F1 Gh <<'PYEOF'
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
print(f"  _combo_emb/CottonPool_test/{kind}: emb={np.vstack(E).shape} pos={int(np.concatenate(Y).sum())}")
PYEOF
  done
  log "=== build 完成 ==="
}

# ---------- 阶段 llm4mer（CPU） ----------
phase_llm4mer(){
  log "=== llm4mer：GaGr-2-At / Cotton4-2-Rice / Rice-2-Cotton4 ==="
  # 常规两对（test=单物种）
  for pair in "GaGr At" "Cotton4 Rice"; do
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
  # 反向组合池 Rice-2-Cotton4（test=CottonPool 拼接嵌入）
  for kind in $KINDS; do
    local out=$ROOT/Rice-2-Cotton4/$kind
    if grep -qE '^RF\s*:' "$out/results.txt" 2>/dev/null; then continue; fi
    log "  [$kind] Rice-2-Cotton4"
    mkdir -p "$out"; cd "$out"
    ln -sf "$(kind_root $kind Rice)/train_emb.npy" train_emb.npy
    ln -sf "$(kind_root $kind Rice)/train_y.npy" train_y.npy
    ln -sf "$ROOT/_combo_emb/CottonPool_test/$kind/test_emb.npy" test_emb.npy
    ln -sf "$ROOT/_combo_emb/CottonPool_test/$kind/test_y.npy" test_y.npy
    "$CNNPY" "$SCR/11_评测_嵌入分类.py" --emb_dir . > cls.log 2>&1 || log "    !! 分类器失败"
    grep -E '^RF\s*:' results.txt | tail -1 | tee auc.txt
  done
  # 4merLR 三格
  for pair in "GaGr At" "Cotton4 Rice"; do
    # 注意：out 必须在 tr/te 赋值生效后的下一条语句计算（bash local 一行多赋值时，
    # 后面的 $tr/$te 会按本语句之前的旧值展开 —— 2026-11-10 两格 4merlr 目录交叉事故根因）
    set -- $pair; local tr=$1 te=$2
    local out=$ROOT/$tr-2-$te/4merlr
    if grep -qE '^verdict:' "$out/自检结果.txt" 2>/dev/null; then continue; fi
    log "  [4merlr] $tr-2-$te"
    mkdir -p "$out"; cd "$out"
    "$CNNPY" "$SCR/09_评测_4merLR基线.py" --train_dir "$(train_dir_of $tr)" \
      --test_dir "$DSB/$(dataset $te)/test" --seq_len 512 --seed 42 > train.log 2>&1 || log "    !! 4merlr 失败"
  done
  local out=$ROOT/Rice-2-Cotton4/4merlr
  if ! grep -qE '^verdict:' "$out/自检结果.txt" 2>/dev/null; then
    log "  [4merlr] Rice-2-Cotton4"
    mkdir -p "$out"; cd "$out"
    "$CNNPY" "$SCR/09_评测_4merLR基线.py" --train_dir "$DSB/$(dataset Rice)/train" \
      --test_dir "$DSB/XFER_test_Cotton4_union_512_N_S/test" --seq_len 512 --seed 42 > train.log 2>&1 || log "    !! 4merlr 失败"
  fi
  log "=== llm4mer 完成 ==="
}

# ---------- 阶段 gpucnn ----------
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
  log "=== gpucnn：GaGr 新训；Cotton4/Rice 复用 _trainlib ==="
  mkdir -p "$LOCK_DIR"
  exec 9>"$LOCK_DIR/fig4_gpu_eval.lock"
  flock -w 86400 9 || { log "!! 24h 未取得 GPU 锁"; exit 3; }
  log "  已取得 GPU 锁"; wait_for_gpu
  # ① GaGr 侧训练（主 test=At）
  for M in cnn deepbind; do
    local tlib=$ROOT/_trainlib/GaGr/$M
    if [ "$M" = cnn ]; then mp=best_cnn_model.pth; pn=test_cnn_probs.npy
      tr_cmd=("$SCR/09_评测_CNN基线_v2.py"); else mp=best_deepbind_model.pth; pn=test_deepbind_probs.npy
      tr_cmd=("$SCR/09_评测_DeepBind基线_v2.py"); fi
    mkdir -p "$tlib"; cd "$tlib"
    if [ ! -s "$mp" ] || [ ! -s "$pn" ]; then
      log "  [$M] 训练 train=GaGr（主 test=At）"
      "$CNNPY" "${tr_cmd[@]}" --train_dir "$DSB/XFER_train_GaGr_union_512_N_S/train" \
        --test_dir "$DSB/$(dataset At)/test" --seq_len 512 --seed 42 > train.log 2>&1 || log "    !! 训练异常"
    else log "  [$M] GaGr 已有模型"; fi
    local pdir=$ROOT/GaGr-2-At/$M; mkdir -p "$pdir"; cd "$pdir"
    [ -s "$pn" ] || cp "$tlib/$pn" . 2>/dev/null
    ln -sf "$tlib/train.log" train.log
    [ -s 自检结果.txt ] || cp "$tlib/自检结果.txt" . 2>/dev/null
    if [ -s "$pn" ] && [ ! -s auc.txt ]; then
      "$CNNPY" "$SCR/auc_from_probs.py" --probs "$pn" --y "$(kind_root caduceus At)/test_y.npy" --out auc.txt
    fi
  done
  # ② Cotton4→Rice / Rice→CottonPool eval-only（复用 _trainlib/Cotton4 与 _trainlib/Rice）
  for job in "Cotton4 Rice Rice" "Rice Cotton4 CottonPool"; do
    set -- $job; local tr=$1 te=$2 mode=$3
    # 池级测试（mode=CottonPool）：cnn/deepbind 的概率按池 fasta 行序输出 → 用 fasta 行序标签（pool_y_fasta）；
    # 单物种目标沿用嵌入根 test_y.npy（该布局下 fasta 行序与 test_y 行序一致）
    local ysrc=$( [ "$mode" = CottonPool ] && pool_y_fasta "$DSB/XFER_test_Cotton4_union_512_N_S/test" \
                  || echo "$(kind_root caduceus $te)/test_y.npy" )
    local tdir=$( [ "$mode" = CottonPool ] && echo "$DSB/XFER_test_Cotton4_union_512_N_S/test" \
                  || echo "$DSB/$(dataset $te)/test" )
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
log "=== F5E08_EXT_DONE 阶段=[$PHASES] ==="
