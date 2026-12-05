#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/../_paths.sh" || exit $?
eccdna_paths " dataset-root results-root output-root scripts-dir " "$@" || exit $?
set -- "${ECCDNA_PATH_ARGS[@]}"

# run_f1_1122_eval_20261122.sh —— F1_1122（统一分侧）重评：单物种 1 + 迁移 10 对 × 7 模型（2026-11-22）
#
# 跑什么（共 77 格）：
#   ① 单物种 F1_union_512_N_S_1122 × {CNN, DeepBind, 4merLR, Caduceus-Ph, DNABERT-2, NT-v2, PlantCaduceus-l32}
#   ② 迁移 10 对（Gh/Ga/Gr/At/Rice ↔ F1_1122 双向）× 同 7 模型
#   AgroNT 不在本脚本范围（另有负责；用户 2026-11-22 指示）。
# 数据集：F1_union_512_N_S_1122 由现行 F1_union_512_N_S 的正负样本按染色体重新分侧得到（只换分侧，样本不变）：
#   test = {A2_Chr02,A2_Chr06,A2_Chr07,A2_Chr12} ∪ {D5_Chr04,D5_Chr07}（＝ Ga test ∪ Gr test 对应的 6 条）。
#   F1 参考＝Ga 的 A2 + Gr 的 D5 直接拼接，同号染色体序列相同；同名染色体同侧后，双向均无 train/test 重叠。
# 协议：与图3（待定/v2_rerun_20261011.sh、待定/4merlr_eval_20261012.sh、原单物种嵌入提取）和
#   图5（待定/run_xfer_eval_20261020.sh 及 25/27/28 号）完全同轨；唯一变量＝F1 的染色体划分：
#     Caduceus-Ph / DNABERT-2 / NT-v2 / PlantCaduceus-l32：冻结嵌入（extract_hf_emb.py，L=512 batch=32，
#         各模型沿用原 F1 单物种评测所用 env）+ RF(500 棵, random_state=42) 主 / LogReg 次；
#         迁移格复用其他物种已留存嵌入，只重拟合分类器（嵌入来源根 kind_root 与 run_xfer_eval 逐字一致）
#     CNN（v2 LeakyReLU, seed 42）/ DeepBind（v2 Softplus, seed 42）：训练侧各训一次，其余 test 仅前向（_trainlib）
#     4merLR（seed 42）：每格直接训练
#     test 侧一律用目标数据集的 test 切分（同测试集 ⇒ Δ 可与 F1_1122 单物种配对 DeLong）
#     CNN/DeepBind 迁移格的 AUC 由 auc_from_probs.py 统一复算，标签用 caduceus 嵌入根的 test_y.npy
# 落点（「原名+_1122、放原位」，不建新根；不覆盖任何既有结果）：
#   05_results/cotton_union_strict/F1_union_512_N_S_1122/{caduceus,dnabert2,ntv2}/
#   05_results/plantcad_l32/F1_union_512_N_S_1122/
#   05_results/v2_rerun/F1_union_512_N_S_1122/{cnn,deepbind}/   05_results/4merlr_eval/F1_union_512_N_S_1122/
#   05_results/fig5_xfer/{Gh,Ga,Gr,At,Rice}-2-F1_1122/<model>/   05_results/fig5_xfer/F1_1122-2-{Gh,Ga,Gr,At,Rice}/<model>/
#   05_results/fig5_xfer/_trainlib/F1_1122/{cnn,deepbind}/      05_results/fig5_xfer/_manifest/xfer_pairs_1122.tsv
#   05_results/fig5_xfer/_selfcheck-staging_1122/（staging 自校留痕）  05_results/fig5_xfer/_4merlr_attempts_1122.tsv
# 阶段（幂等：每格有产物即跳过；中断后重跑只补缺格）：
#   verify    物料断言 + 数据集自检 + staging 自校 —— 任一失败即停（退出码 3/4）
#             staging 自校：取训练侧 Gr（最小）的 4 个既有迁移格重拟合，results.txt 须与正式格一致
#   gpu       等共用单实例锁 fig4_gpu_eval.lock（flock 等待，默认至多 21 天）→ F1_1122 × 4 kind 嵌入
#             → CNN/DeepBind：_trainlib/F1_1122 各训一次（主 test = Ga，同原 F1 侧）+ 迁移格 eval-only
#             → 图3 口径单物种 CNN/DeepBind（v2_rerun 同款命令，各独立训一次）→ 释放锁
#   base4mer  11 格 4merLR（CPU，不取 GPU 锁）
#   cpu       RF 格：单物种 4 kind + 迁移 10 对 × 4 kind（CPU）
#   progress  77 格汇总     count  只打印「满格数 总格数」（供守护用）
# 模型加载：全部走本地权重（HF 缓存 snapshot），嵌入命令带 HF_HUB_OFFLINE=1，不联网。
# 确定性旁证：图3 口径训练与 _trainlib 训练的训练集、seed 相同，仅 test 不同；原 F1/Ga 两次独立训练权重 md5 相同
#   （2026-10-12 vs 2026-10-23），本脚本对 F1_1122 同样记录两者权重 md5 以供核对。
# 修订：2026-11-23 04:50 primary_cell / eval_cell 取训练库路径时补上 /<model> 一层（初版漏写，致迁移格误判
#       「无模型」而跳过；嵌入与训练本身不受影响；驱动幂等，重跑即补齐缺格）。
# 修订：2026-11-23 09:35 单物种格的满格判据与进度显示改按图3 口径布局（DeepBind 以 test_deepbind_probs.npy + 自检结果.txt
#       判定；CNN 的 auc.txt 为「AUC: x」格式）。初版沿用迁移格的 auc.txt 判据，致单物种 DeepBind 被误计为未完成（显示 76/77），
#       实际 77 格结果已于 09:24 齐备；守护因此每 10 分钟空重启一次。
# 用法: bash run_f1_1122_eval_20261122.sh                  # 顺序跑全部阶段
#       bash run_f1_1122_eval_20261122.sh verify base4mer   # 只跑指定阶段
#       bash run_f1_1122_eval_20261122.sh count
set -uo pipefail

SCR=${ECCDNA_SCRIPTS_OVERRIDE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
WORK=$(cd "${ECCDNA_ROOT:-.}" && pwd)
DSB=${ECCDNA_DATASET_OVERRIDE:-$WORK/04_datasets}
RES=${ECCDNA_RESULTS_OVERRIDE:-$WORK/05_results}
LOG_DIR=${LOG_DIR:-$WORK/.log}
LOCK_DIR=${LOCK_DIR:-$WORK/.lock}
CONDA_ENVS=${CONDA_ENVS_DIR:-$HOME/miniconda3/envs}
XFER=${ECCDNA_OUTPUT_OVERRIDE:-$RES/fig5_xfer}
DS=F1_union_512_N_S_1122; DSD=$DSB/$DS
TAG=F1_1122                                   # 物种记号（迁移对目录名用）
LOG=$LOG_DIR/fig5_xfer_f1_1122_eval_20261122.log
ATT=$XFER/_4merlr_attempts_1122.tsv
PAIRTSV=$XFER/_manifest/xfer_pairs_1122.tsv
LOCK=$LOCK_DIR/fig4_gpu_eval.lock
CNNPY=${ECCDNA_PY_CNN:-$CONDA_ENVS/cnn/bin/python}
CE=${ECCDNA_PY_CADUCEUS:-$CONDA_ENVS/caduceus/bin/python}
NT=${ECCDNA_PY_NTV2:-$CONDA_ENVS/ntv2/bin/python}
HUB=${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}
EMBENV=(env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1)
L=512; B=32; SEED=42
PRIMARY=Ga                                   # F1_1122 作训练侧时的「主 test」＝登记表首位（同原 F1 侧）
SPECIES5="Gh Ga Gr At Rice"
KINDS="caduceus dnabert2 ntv2 plantcaduceus"
MODELS="cnn deepbind 4merlr caduceus dnabert2 ntv2 plantcaduceus"

log(){ echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
getf(){ grep -E "^$1:" "$2" 2>/dev/null | head -1 | awk '{print $2}'; }
mkdir -p "$(dirname "$LOG")" "$LOCK_DIR" "$XFER" "$XFER/_manifest"

dataset(){ case $1 in
  F1_1122) echo F1_union_512_N_S_1122;;
  Ga) echo Ga_union_512_N_S;;  Gr) echo Gr_union_512_N_S;;  F1) echo F1_union_512_N_S;;
  Gh) echo Gh_union_512_N_S;;  At) echo At_union_512_N_S_D250;; Rice) echo Rice_union_512_N_S_D2000;;
esac; }

# 嵌入来源根：其他物种与 待定/run_xfer_eval_20261020.sh 的 kind_root() 逐字一致；F1_1122 为本次新提
kind_root(){ local K=$1 S=$2
  case "$K:$S" in
    caduceus:F1_1122|dnabert2:F1_1122|ntv2:F1_1122) echo $RES/cotton_union_strict/$DS/$K;;
    plantcaduceus:F1_1122) echo $RES/plantcad_l32/$DS;;
    caduceus:Gh)  echo $RES/lengrad/Gh_union_512_N_S/caduceus;;
    caduceus:At)  echo $RES/arab_variety/At_union_512_N_S_D250/caduceus;;
    caduceus:Rice) echo $RES/rice_variety/Rice_union_512_N_S_D2000/caduceus;;
    dnabert2:Gh)  echo $RES/lengrad/Gh_union_512_N_S/dnabert2;;
    dnabert2:At)  echo $RES/arab_variety/At_union_512_N_S_D250/dnabert2;;
    dnabert2:Rice) echo $RES/rice_variety/Rice_union_512_N_S_D2000/dnabert2;;
    ntv2:Gh)      echo $RES/lengrad/Gh_union_512_N_S/ntv2;;
    ntv2:At)      echo $RES/arab_variety/At_union_512_N_S_D250/ntv2;;
    ntv2:Rice)    echo $RES/rice_variety/Rice_union_512_N_S_D2000/ntv2;;
    caduceus:*|dnabert2:*|ntv2:*) echo $RES/cotton_union_strict/$(dataset $S)/$K;;
    plantcaduceus:Gh) echo $RES/lengrad_plantcad/Gh_union_512_N_S;;  # ⚠️ 09-20 版嵌入；plantcad_l32/Gh 是 09-17 旧负抽样，弃用
    plantcaduceus:*) echo $RES/plantcad_l32/$(dataset $S);;
  esac; }

env_of(){ case $1 in caduceus|plantcaduceus) echo "$CE";; dnabert2) echo "$CNNPY";; ntv2) echo "$NT";; esac; }  # 沿用原 F1 单物种评测的 env
snap(){ local d; d=$(ls -d "$HUB/$1"/snapshots/*/ 2>/dev/null)
  [ "$(printf '%s\n' "$d" | grep -c /)" = 1 ] || { log "!! HF 缓存 snapshot 缺失或不唯一：$1"; return 1; }
  printf '%s\n' "${d%/}"; }
model_of(){
  local key="ECCDNA_MODEL_${1^^}"
  if [ -n "${!key:-}" ]; then printf '%s\n' "${!key}"; return; fi
  case $1 in
  dnabert2)      snap models--zhihan1996--DNABERT-2-117M;;
  ntv2)          snap models--InstaDeepAI--nucleotide-transformer-v2-500m-multi-species;;
  caduceus)      snap models--kuleshov-group--caduceus-ph_seqlen-131k_d_model-256_n_layer-16;;
  plantcaduceus) snap models--kuleshov-group--PlantCaduceus_l32;;
esac; }

pairs(){ local s; for s in $SPECIES5; do echo "$s $TAG"; echo "$TAG $s"; done; }   # 每行：train test
pair_name(){ echo "$1-2-$2"; }
lib_of(){ echo $XFER/_trainlib/$1; }
mp_of(){ if [ "$1" = cnn ]; then echo best_cnn_model.pth; else echo best_deepbind_model.pth; fi; }
pn_of(){ if [ "$1" = cnn ]; then echo test_cnn_probs.npy; else echo test_deepbind_probs.npy; fi; }
ev_of(){ if [ "$1" = cnn ]; then echo $SCR/实施/eval_cnn_probs.py; else echo $SCR/eval_deepbind_probs.py; fi; }
single_dir(){ case $1 in cnn|deepbind) echo $RES/v2_rerun/$DS/$1;; 4merlr) echo $RES/4merlr_eval/$DS;; *) kind_root $1 $TAG;; esac; }
cell_ok(){ case $2 in
  4merlr) [ -s "$1/test_4merlr_probs.npy" ] && grep -qE '^verdict: (OK|TRAIN_FAILED)$' "$1/自检结果.txt" 2>/dev/null;;
  *)      [ -s "$1/auc.txt" ];;
esac; }
single_ok(){ local d; d=$(single_dir $1)      # 单物种格：CNN/DeepBind 为图3 口径（v2_rerun 布局）——DeepBind 无 auc.txt，以概率件+自检为准
  case $1 in
    cnn)      [ -s "$d/auc.txt" ] && [ -s "$d/test_cnn_probs.npy" ];;
    deepbind) [ -s "$d/test_deepbind_probs.npy" ] && grep -qE '^verdict: (OK|TRAIN_FAILED)$' "$d/自检结果.txt" 2>/dev/null;;
    *)        cell_ok "$d" "$1";;
  esac; }
count_cells(){ local full=0 total=0 tr te m
  for m in $MODELS; do total=$((total+1)); single_ok "$m" && full=$((full+1)); done
  while read -r tr te; do for m in $MODELS; do total=$((total+1)); cell_ok "$XFER/$(pair_name $tr $te)/$m" "$m" && full=$((full+1)); done; done < <(pairs)
  echo "$full $total"; }

# ---------- 迁移对登记表（同 xfer_pairs.tsv 列结构）----------
manifest(){ local m=$PAIRTSV tr te
  [ -s "$m" ] && return 0
  { printf 'pair\ttrain_side\ttrain_species\ttrain_dir\ttest_species\ttest_dataset\ttest_dir\tinspecies_auc_note\n'
    while read -r tr te; do
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(pair_name $tr $te)" "$tr" "$tr" "$DSB/$(dataset $tr)/train" \
        "$te" "$(dataset $te)" "$DSB/$(dataset $te)/test" \
        "统一分侧_1122（2026-11-22）：F1 test = Ga test ∪ Gr test 对应的 6 条染色体；F1 与 Ga/Gr 同名染色体同侧，双向均无零差异重叠；对照＝原 F1_union_512_N_S 同名迁移对"
    done < <(pairs); } > "$m"
  log "  已写迁移对登记表 $m（$(($(wc -l < "$m") - 1)) 对）"; }

# ---------- staging 自校 ----------
staging_selfcheck(){ local cell tr te k ref out m1 m2 a1 a2 fail=0
  log "=== staging 自校：训练侧 Gr 的 4 个既有迁移格重拟合，须复现正式格 ==="
  for cell in "Gr Ga caduceus" "Gr At dnabert2" "Gr Rice ntv2" "Gr Gh plantcaduceus"; do
    set -- $cell; tr=$1; te=$2; k=$3
    ref=$XFER/$(pair_name $tr $te)/$k; out=$XFER/_selfcheck-staging_1122/$(pair_name $tr $te)__"$k"; mkdir -p "$out"
    [ -s "$ref/results.txt" ] && [ -s "$ref/test_probs_rf.npy" ] || { log "  [FAIL] 缺正式格 $ref"; fail=1; continue; }
    if ! grep -qE '^RF\s*:' "$out/results.txt" 2>/dev/null; then
      log "  [$k] $(pair_name $tr $te) 拟合中"
      ( cd "$out" && for f in train_emb train_y; do ln -sf "$(kind_root $k $tr)/$f.npy" "$f.npy"; done \
        && for f in test_emb test_y; do ln -sf "$(kind_root $k $te)/$f.npy" "$f.npy"; done \
        && "$CNNPY" "$SCR/11_评测_嵌入分类.py" --emb_dir . > cls.log 2>&1 ) || { log "  [FAIL] $k $(pair_name $tr $te) 分类器失败"; fail=1; continue; }
    fi
    m1=$(md5sum "$out/results.txt" | cut -d' ' -f1); m2=$(md5sum "$ref/results.txt" | cut -d' ' -f1)
    a1=$(grep -E '^RF\s*:' "$out/results.txt" | tail -1);   a2=$(grep -E '^RF\s*:' "$ref/results.txt" | tail -1)
    if [ "$m1" = "$m2" ]; then log "  [PASS] $k $(pair_name $tr $te) 逐字节复现正式格（results.txt md5 ${m1:0:12}）：$a2"
    elif [ -n "$a1" ] && [ "$a1" = "$a2" ]; then log "  [PASS] $k $(pair_name $tr $te) RF 行复现（字节不同）：$a2"
    else log "  [FAIL] $k $(pair_name $tr $te) 自校「$a1」≠ 正式格「$a2」—— staging 有错，停止后续阶段"; fail=1; fi
  done
  [ "$fail" = 0 ] || exit 4
  log "=== staging 自校 4/4 通过 ==="; }

# ---------- 阶段 verify ----------
phase_verify(){ local ok=1 c f k s r part np nn nb bl
  log "=== verify：物料 + 数据集 + staging 自校 ==="
  for c in "$CNNPY" "$CE" "$NT" "$SCR/10_评测_大模型嵌入.py" "$SCR/11_评测_嵌入分类.py" "$SCR/12_评测_DeLong检验.py" \
           "$SCR/09_评测_CNN基线_v2.py" "$SCR/09_评测_DeepBind基线_v2.py" "$SCR/09_评测_4merLR基线.py" "$SCR/实施/eval_cnn_probs.py" \
           "$SCR/eval_deepbind_probs.py" "$SCR/auc_from_probs.py"; do
    [ -e "$c" ] || { log "  !! 缺 $c"; ok=0; }; done
  log "  工具 md5: extract_hf_emb=$(md5sum "$SCR/10_评测_大模型嵌入.py" | cut -c1-8) train_dnabert2_cls=$(md5sum "$SCR/11_评测_嵌入分类.py" | cut -c1-8) cnn_v2=$(md5sum "$SCR/09_评测_CNN基线_v2.py" | cut -c1-8) deepbind_v2=$(md5sum "$SCR/09_评测_DeepBind基线_v2.py" | cut -c1-8) 4merlr=$(md5sum "$SCR/09_评测_4merLR基线.py" | cut -c1-8)"
  for part in train test; do                                   # 数据自检（同 15_v3 / agront 驱动的 verify_ds）
    local p=$DSD/$part/positive.fa n=$DSD/$part/negative.fa b=$DSD/$part/pos.bed
    [ -s "$p" ] && [ -s "$n" ] && [ -s "$b" ] || { log "  !! 缺数据 $DSD/$part"; ok=0; continue; }
    np=$(grep -c '^>' "$p"); nn=$(grep -c '^>' "$n"); nb=$(wc -l < "$b")
    bl=$(awk -v L=$L 'NR>1 && !/^>/ {if (length($0)!=L) c++} END{print c+0}' "$p")
    { [ "$np" -eq "$nn" ] && [ "$nb" -eq "$np" ] && [ "$bl" -eq 0 ]; } || { log "  !! $part 自检不过：正=$np 负=$nn bed=$nb 非${L}bp=$bl"; ok=0; }
    log "  数据 $part: 正 $np / 负 $nn / bed $nb / 染色体 $(cut -f1 "$b" | sort -u | wc -l) 条"
  done
  [ "$ok" = 1 ] && log "  数据集 md5（记录）：$(cd "$DSD" && md5sum train/positive.fa train/negative.fa train/pos.bed test/positive.fa test/negative.fa test/pos.bed | awk '{printf "%s=%s ", $2, substr($1,1,8)}')"
  for s in $SPECIES5; do                                      # 可复用物料：其他物种嵌入 + 训练库
    for k in $KINDS; do r=$(kind_root $k $s); for f in train_emb.npy train_y.npy test_emb.npy test_y.npy; do
      [ -s "$r/$f" ] || { log "  !! 缺嵌入 $r/$f"; ok=0; }; done; done
    for f in cnn/best_cnn_model.pth deepbind/best_deepbind_model.pth; do
      [ -s "$XFER/_trainlib/$s/$f" ] || { log "  !! 缺 _trainlib/$s/$f"; ok=0; }; done
  done
  for k in $KINDS; do r=$(model_of $k) || ok=0; [ -e "$r/config.json" ] || { log "  !! 模型目录缺 config.json：$r"; ok=0; }; log "  模型 $k <- $r（env $(env_of $k)）"; done
  [ "$ok" = 1 ] || { log "!! 物料断言失败，终止"; exit 3; }
  log "  物料断言全过"
  manifest
  staging_selfcheck
}

# ---------- 阶段 base4mer（CPU）----------
phase_base4mer(){ local tr te out label t0
  log "=== base4mer：单物种 1 + 迁移 10 对 × 4merLR（CPU）==="
  [ -s "$ATT" ] || printf 'pair\tseed\tauc\tacc\tprecision\trecall\tf1\tmcc\tc_best\tprob_std\tverdict\n' > "$ATT"
  while read -r tr te; do
    if [ "$tr" = "$te" ]; then out=$RES/4merlr_eval/$DS; label="单物种 $TAG"; else out=$XFER/$(pair_name $tr $te)/4merlr; label=$(pair_name $tr $te); fi
    if cell_ok "$out" 4merlr; then log "  [4merlr] $label 已完成，跳过"; continue; fi
    log "  [4merlr] $label（train=$(dataset $tr) test=$(dataset $te)）"; t0=$(date +%s)
    mkdir -p "$out"
    ( cd "$out" && nice -n 19 "$CNNPY" "$SCR/09_评测_4merLR基线.py" \
        --train_dir "$DSB/$(dataset $tr)/train" --test_dir "$DSB/$(dataset $te)/test" --seq_len $L --seed $SEED > train.log 2>&1 ) \
      || log "    !! 4merlr 失败（见 $out/train.log）"
    if [ -s "$out/自检结果.txt" ]; then
      log "    ⇒ AUC=$(getf auc "$out/自检结果.txt") C_best=$(getf C_best "$out/自检结果.txt") 判定=$(getf verdict "$out/自检结果.txt") 耗时$(( $(date +%s) - t0 ))s"
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$label" "$SEED" "$(getf auc "$out/自检结果.txt")" "$(getf acc "$out/自检结果.txt")" \
        "$(getf precision "$out/自检结果.txt")" "$(getf recall "$out/自检结果.txt")" "$(getf f1 "$out/自检结果.txt")" "$(getf mcc "$out/自检结果.txt")" \
        "$(getf C_best "$out/自检结果.txt")" "$(getf prob_std "$out/自检结果.txt")" "$(getf verdict "$out/自检结果.txt")" >> "$ATT"
    else log "    !! 无 自检结果.txt"; fi
  done < <(pairs; echo "$TAG $TAG")
  log "=== base4mer 完成 ==="; }

# ---------- 阶段 gpu ----------
wait_for_gpu(){ local st used rest total util free
  while :; do
    st=$(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    [ -z "$st" ] && { log "  [gpu] nvidia-smi 无输出，60s 后重试"; sleep 60; continue; }
    used=${st%%,*}; rest=${st#*,}; total=${rest%%,*}; util=${rest##*,}; free=$(( total - used ))
    if [ "$free" -ge "${GPU_NEED_MB:-10000}" ] && [ "$util" -lt "${GPU_MAX_UTIL:-30}" ]; then log "  [gpu] 可用 free=${free}MiB util=${util}%"; return 0; fi
    log "  [gpu] 等待 free=${free}MiB util=${util}%"; sleep 60
  done; }

gpu_emb(){ local k out py mid
  log "=== 嵌入提取：F1_1122 × 4 kind（L=$L batch=$B）==="
  for k in $KINDS; do                                           # 快的先跑；失败只跳过本 kind
    out=$(kind_root $k $TAG); py=$(env_of $k); mid=$(model_of $k) || { log "  !! 无模型路径：$k"; continue; }
    if [ -s "$out/train_emb.npy" ] && [ -s "$out/train_y.npy" ] && [ -s "$out/test_emb.npy" ] && [ -s "$out/test_y.npy" ]; then
      log "  [$k] 已有嵌入，跳过"; continue; fi
    mkdir -p "$out"; log "  [$k] 提取中 -> $out"
    ( cd "$out" && "${EMBENV[@]}" "$py" "$SCR/10_评测_大模型嵌入.py" --model "$mid" --kind "$k" \
        --train_dir "$DSD/train" --test_dir "$DSD/test" --out_dir . --batch "$B" > emb.log 2>&1 ) \
      || { log "    !! $k 嵌入失败（见 $out/emb.log）——只跳过本 kind，继续"; continue; }
    log "  [$k] 完成：$(grep -E '^\[(train|test)\] 嵌入' "$out/emb.log" | sed 's/^\[//; s/\] 嵌入 /:/' | tr '\n' ' ')"
  done
  log "=== 嵌入提取阶段结束 ==="; }

primary_cell(){ local tr=$1 te=$2 M=$3 tlib pn pdir             # 训练产物拷入「主 test」对目录，AUC 统一复算
  tlib=$(lib_of $tr)/$M; pn=$(pn_of $M); pdir=$XFER/$(pair_name $tr $te)/$M; mkdir -p "$pdir"
  [ -s "$pdir/$pn" ] || cp "$tlib/$pn" "$pdir/" 2>/dev/null
  ( cd "$pdir" && ln -sf "$tlib/train.log" train.log; [ -s 自检结果.txt ] || cp "$tlib/自检结果.txt" . 2>/dev/null; true )
  if [ -s "$pdir/$pn" ] && [ ! -s "$pdir/auc.txt" ]; then
    ( cd "$pdir" && "$CNNPY" "$SCR/auc_from_probs.py" --probs "$pn" --y "$(kind_root caduceus $te)/test_y.npy" --out auc.txt >> eval.log 2>&1 ) \
      || log "    !! $(pair_name $tr $te)/$M 复算 AUC 失败"
  fi; }

eval_cell(){ local tr=$1 te=$2 M=$3 tlib pn pdir                      # eval-only：训练库模型考 test 物种
  tlib=$(lib_of $tr)/$M; pn=$(pn_of $M)
  [ -s "$tlib/$(mp_of $M)" ] || { log "  [skip] _trainlib/$tr/$M 无模型"; return 0; }
  pdir=$XFER/$(pair_name $tr $te)/$M; mkdir -p "$pdir"
  [ -s "$pdir/$pn" ] && [ -s "$pdir/auc.txt" ] && return 0
  log "  [$M] eval-only $(pair_name $tr $te)"
  ( cd "$pdir" && "$CNNPY" "$(ev_of $M)" --test_dir "$DSB/$(dataset $te)/test" --model "$tlib/$(mp_of $M)" --seq_len $L --out "$pn" > eval.log 2>&1 )
  ( cd "$pdir" && "$CNNPY" "$SCR/auc_from_probs.py" --probs "$pn" --y "$(kind_root caduceus $te)/test_y.npy" --out auc.txt >> eval.log 2>&1 ) \
    || log "    !! $(pair_name $tr $te)/$M 复算 AUC 失败"; }

gpu_cnn(){ local M tr te tlib m1 m2
  log "=== CNN / DeepBind：训练侧 F1_1122 各训一次（主 test=$PRIMARY）+ 迁移格 eval-only ==="
  for M in cnn deepbind; do
    tlib=$(lib_of $TAG)/$M; mkdir -p "$tlib"
    if [ ! -s "$tlib/$(mp_of $M)" ] || [ ! -s "$tlib/$(pn_of $M)" ]; then
      log "  [$M] 训练 train=$TAG（主 test=$PRIMARY）"
      if [ "$M" = cnn ]; then
        ( cd "$tlib" && "$CNNPY" "$SCR/09_评测_CNN基线_v2.py" --train_dir "$DSD/train" --test_dir "$DSB/$(dataset $PRIMARY)/test" --seq_len $L --seed $SEED > train.log 2>&1 ) \
          || log "    !! CNN 训练异常（见 train.log）"
      else
        ( cd "$tlib" && nice -n 19 "$CNNPY" "$SCR/09_评测_DeepBind基线_v2.py" --train_dir "$DSD/train" --test_dir "$DSB/$(dataset $PRIMARY)/test" --seq_len $L --seed $SEED > train.log 2>&1 ) \
          || log "    !! DeepBind 训练异常（见 train.log）"
      fi
    else log "  [$M] train=$TAG 已有模型，跳过训练"; fi
    primary_cell $TAG $PRIMARY $M
    for te in $SPECIES5; do [ "$te" = "$PRIMARY" ] && continue; eval_cell $TAG $te $M; done
  done
  for tr in $SPECIES5; do for M in cnn deepbind; do eval_cell $tr $TAG $M; done; done
  log "=== 图3 口径单物种 CNN / DeepBind（待定/v2_rerun_20261011.sh 同款命令，各独立训练一次）==="
  local d=$RES/v2_rerun/$DS/cnn; mkdir -p "$d"
  if [ -s "$d/auc.txt" ] && [ -s "$d/test_cnn_probs.npy" ]; then log "  [cnn] 图3 口径单物种已有，跳过"
  else
    log "  [cnn] 训练 train=$DS/train test=$DS/test"
    ( cd "$d" && "$CNNPY" "$SCR/09_评测_CNN基线_v2.py" --train_dir "$DSD/train" --test_dir "$DSD/test" --seq_len $L --seed $SEED --activation leakyrelu > train.log 2>&1 )
    ( cd "$d" && grep 'AUC' train.log | tail -1 | tee auc.txt; echo "seed=$SEED activation=leakyrelu script=cnn_baseline_v2.py" > seed.txt ) | while IFS= read -r l; do [ -n "$l" ] && log "    $l"; done
  fi
  d=$RES/v2_rerun/$DS/deepbind; mkdir -p "$d"
  if [ -s "$d/test_deepbind_probs.npy" ]; then log "  [deepbind] 图3 口径单物种已有，跳过"
  else
    log "  [deepbind] 训练 train=$DS/train test=$DS/test"
    ( cd "$d" && nice -n 19 "$CNNPY" "$SCR/09_评测_DeepBind基线_v2.py" --train_dir "$DSD/train" --test_dir "$DSD/test" --seq_len $L --seed $SEED --activation softplus > train.log 2>&1 )
    log "    $(grep -E '^\s*\[DeepBind\]' "$d/train.log" | tail -1)"
  fi
  m1=$(md5sum "$RES/v2_rerun/$DS/cnn/best_cnn_model.pth" 2>/dev/null | cut -c1-32); m2=$(md5sum "$(lib_of $TAG)/cnn/best_cnn_model.pth" 2>/dev/null | cut -c1-32)
  log "  确定性佐证 CNN：图3 口径权重 md5=${m1:-缺} vs _trainlib 权重 md5=${m2:-缺} $([ -n "$m1" ] && [ "$m1" = "$m2" ] && echo '（一致）')"
  m1=$(md5sum "$RES/v2_rerun/$DS/deepbind/best_deepbind_model.pth" 2>/dev/null | cut -c1-32); m2=$(md5sum "$(lib_of $TAG)/deepbind/best_deepbind_model.pth" 2>/dev/null | cut -c1-32)
  log "  确定性佐证 DeepBind：图3 口径权重 md5=${m1:-缺} vs _trainlib 权重 md5=${m2:-缺} $([ -n "$m1" ] && [ "$m1" = "$m2" ] && echo '（一致）')"; }

phase_gpu(){
  log "=== gpu：等共用单实例锁 $LOCK（flock，至多等待 $(( ${LOCK_WAIT_S:-1814400} / 3600 )) 小时）==="
  exec 9>"$LOCK"
  flock -w "${LOCK_WAIT_S:-1814400}" 9 || { log "!! 未取得 GPU 锁，退出"; exit 3; }
  log "  已取得 GPU 锁"; wait_for_gpu
  gpu_emb
  gpu_cnn
  exec 9>&-
  log "=== gpu 阶段完成，已释放 GPU 锁 ==="; }

# ---------- 阶段 cpu（RF 格）----------
phase_cpu(){ local k out tr te
  log "=== cpu：RF 格（单物种 4 kind + 迁移 10 对 × 4 kind）==="
  for k in $KINDS; do
    out=$(kind_root $k $TAG)
    if grep -qE '^RF\s*:' "$out/results.txt" 2>/dev/null; then log "  [$k] 单物种已有，跳过"; continue; fi
    [ -s "$out/test_emb.npy" ] || { log "  !! [$k] 单物种缺嵌入，跳过"; continue; }
    log "  [$k] 单物种 RF 拟合中"
    ( cd "$out" && "$CNNPY" "$SCR/11_评测_嵌入分类.py" --emb_dir . > cls.log 2>&1 ) || { log "    !! [$k] 单物种分类器失败"; continue; }
    log "    $(grep -E '^RF\s*:' "$out/results.txt" | tail -1 | tee "$out/auc.txt")"
  done
  while read -r tr te; do
    for k in $KINDS; do
      out=$XFER/$(pair_name $tr $te)/$k
      grep -qE '^RF\s*:' "$out/results.txt" 2>/dev/null && continue
      log "  [$k] $(pair_name $tr $te)"
      mkdir -p "$out"
      ( cd "$out" && for f in train_emb train_y; do ln -sf "$(kind_root $k $tr)/$f.npy" "$f.npy"; done \
        && for f in test_emb test_y; do ln -sf "$(kind_root $k $te)/$f.npy" "$f.npy"; done \
        && "$CNNPY" "$SCR/11_评测_嵌入分类.py" --emb_dir . > cls.log 2>&1 ) || { log "    !! 分类器失败（见 $out/cls.log）"; continue; }
      log "    $(grep -E '^RF\s*:' "$out/results.txt" | tail -1 | tee "$out/auc.txt")"
    done
  done < <(pairs)
  log "=== cpu 阶段完成 ==="; }

# ---------- 阶段 progress ----------
cell_auc(){ if [ "$2" = 4merlr ]; then grep -oE '^auc: [0-9.]+' "$1/自检结果.txt" 2>/dev/null | grep -oE '[0-9.]+'
  else grep -oE 'AUC=[0-9.]+' "$1/auc.txt" 2>/dev/null | head -1 | cut -d= -f2; fi; }
single_auc(){ local d; d=$(single_dir $1)      # 单物种格的 AUC（图3 口径布局：CNN 的 auc.txt 为「AUC: x」，DeepBind 在 自检结果.txt）
  case $1 in
    cnn)      awk '/AUC:/{print $NF}' "$d/auc.txt" 2>/dev/null | tail -1;;
    deepbind) awk -F': ' '/^auc:/{print $2}' "$d/自检结果.txt" 2>/dev/null;;
    *)        cell_auc "$d" "$1";;
  esac; }
phase_progress(){ local m tr te line
  log "=== progress：满格 $(count_cells | tr ' ' '/') ==="
  line="单物种 $TAG"; for m in $MODELS; do line="$line  $m=$(single_auc "$m")"; done; log "$line"
  while read -r tr te; do
    line="$(pair_name $tr $te)"; for m in $MODELS; do line="$line  $m=$(cell_auc "$XFER/$(pair_name $tr $te)/$m" "$m")"; done; log "$line"
  done < <(pairs)
  log "（空＝该格尚无结果；cnn/deepbind/LLM 取 auc.txt 的 AUC，4merlr 取 自检结果.txt 的 auc）"; }

if [ "${1:-}" = count ]; then count_cells; exit 0; fi
PHASES=${*:-"verify gpu base4mer cpu progress"}
for ph in $PHASES; do
  case $ph in
    verify)   phase_verify;;
    base4mer) phase_base4mer;;
    gpu)      phase_gpu;;
    cpu)      phase_cpu;;
    progress) phase_progress;;
    manifest) manifest;;
    *) echo "未知阶段 $ph"; exit 2;;
  esac
done
if [ "$#" -eq 0 ] && [ "$(count_cells)" != "77 77" ]; then
  log "!! incomplete F1 evaluation: $(count_cells | tr ' ' '/')"
  exit 5
fi
log "=== F1_1122_EVAL_DONE 阶段=[$PHASES] 满格 $(count_cells | tr ' ' '/') ==="
