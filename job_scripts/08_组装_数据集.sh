#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/_paths.sh" || exit $?
eccdna_paths " scripts-dir dataset-root output-root " "$@" || exit $?
set -- "${ECCDNA_PATH_ARGS[@]}"

# -*- coding: utf-8 -*-
# 【金标准·参考】组装_数据集.sh —— 从位点 BED 组装 train/test 正负 FA 数据集（含 1:1 校验）。
#
# 来源：/data3/zyd/scripts/build_gsa_datasets.sh（服务器，与归档
#       项目信息_弃用_20260901/服务器/指令/build_gsa_datasets.sh md5 一致）。
# 用途（阶段6 组装）：对每个序列长度 L，把 {prefix}.{train,test}_pos.bed 组装为
#   {out}/{train,test}/positive.fa + negative.fa，正负严格 1:1（不等则 exit 1）。
# 组装链条（每 part in train/test）：
#   【正样本_序列提取.py】(build_union_fa.py) 位点BED → positive.fa（侧翼法）
#   → 由 FA header 反推 pos.bed（>cotton:chrom:start-end → chrom TAB start TAB end）
#   → 【06_负样本_严格.py --seq-len L】1:1 严格负样本（发布版统一入口；服务器实跑为 extract_negative_{L}.py）
#   → 正/负条数不一致 exit 1（硬校验，防静默失败）
#
# 用法:
#   ECCDNA_ROOT=/path/to/workspace bash 08_组装_数据集.sh   # 默认：Gh 并集 gsa4_4 切分 → gh_single_all_{L}，L=200/400/512
# 可用环境变量覆盖：ECCDNA_ROOT（数据根，含 00_genome/ 04_datasets/）/ BUILD / DS / REF / PREFIX / OUT_PREFIX / LENS / BED_SUFFIX
#   ECCDNA_ROOT=... LENS="512" PREFIX=gsa_ge5 OUT_PREFIX=gh_ge5 bash 08_组装_数据集.sh
#
# ⚠️ 端到端落地（一个完整数据集需要的前置，本脚本只负责"组装"这一环）：
#   01 工具检出_三工具流程.sh           每样本三工具位点
#   → 02 位点合并_并集判定.py --filter-all  每样本 union.all_loci.tsv
#   → 03 正样本_并集.py --thr N/0/5    合并+门槛+70/30 切分 → {PREFIX}.{train,test}_pos.bed
#     （或 04 过滤_读段三口径.py 在合并 BED 上二次过滤）
#   → 08 组装_数据集.sh（本脚本）      提取序列+严格负样本+1:1 校验 → 完整数据集
# 一键示例（Gh 并集 N/0/5 全套）：
#   for TH in 0 1 5; do PREFIX=gsa_ge$TH OUT_PREFIX=gh_single_all_ge$TH \
#       LENS="512 600" bash 08_组装_数据集.sh; done
#   （注意：PREFIX 与 OUT_PREFIX 需与 03/04 步骤的实际产物一致）
#
# 变体（同构，见 代码介绍.md）：build_gh_single_512_600.sh（3中2 口径，用 extract_pos_{L}.py
# + split_variety.py 而非 build_union_fa.py）、build_cotton_512_600.sh（棉花 F1/Ga/Gr）。
set -euo pipefail
SCR=${ECCDNA_SCRIPTS_OVERRIDE:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}   # 仓库根（本脚本所在目录）；脚本一律调用仓库内实现
WORK=${ECCDNA_ROOT:-.}                               # 数据根（含 00_genome/ 04_datasets/）
BUILD=${BUILD:-${ECCDNA_DATASET_OVERRIDE:-$WORK/04_datasets}/_union_build}
DS=${ECCDNA_OUTPUT_OVERRIDE:-${ECCDNA_DATASET_OVERRIDE:-${DS:-$WORK/04_datasets}}}
REF=${REF:-$WORK/00_genome/cotton/cotton_Gh.fa}
PREFIX=${PREFIX:-gsa4_4}
OUT_PREFIX=${OUT_PREFIX:-gh_single_all}
LENS=${LENS:-"200 400 512"}
BED_SUFFIX=${BED_SUFFIX:-_pos.bed}
POS="$SCR/05_正样本_序列提取.py"       # 侧翼法正样本提取（＝服务器 build_union_fa.py）
NEG="$SCR/06_负样本_严格.py"           # 参数化严格负样本；窗口长度由 --seq-len 显式传入

for L in $LENS; do
  case $L in 200|400|512|600) ;;   # 现行长度的历史取值；统一实现支持任意长度
    *)   echo "!! 未知长度 $L"; exit 1;; esac
  OUT=$DS/${OUT_PREFIX}_$L
  rm -rf "$OUT"
  mkdir -p "$OUT/train" "$OUT/test"
  echo "=== ${OUT_PREFIX}_$L $(date '+%F %T') ==="
  for s in train test; do
    python3 "$POS" "$BUILD/$PREFIX.${s}${BED_SUFFIX}" "$REF" --seq-len "$L" --out "$OUT/$s/positive.fa"
    grep '>' "$OUT/$s/positive.fa" | sed 's/>cotton://; s/:/\t/; s/-/\t/' > "$OUT/$s/${s}_pos.bed"
    n=$(grep -c '>' "$OUT/$s/positive.fa")
    echo "  $L $s FA: $n，负样本生成中 $(date '+%H:%M:%S')"
    python3 "$NEG" --name "$OUT_PREFIX" --ref "$REF" --seq-len "$L" \
        --bed "$OUT/$s/${s}_pos.bed" --pos-fa "$OUT/$s/positive.fa" \
        --out "$OUT/$s/negative.fa" > /dev/null 2>&1 || { echo "!! $L $s 负样本失败"; exit 1; }
    nn=$(grep -c '>' "$OUT/$s/negative.fa")
    echo "  $s: 正 $n = 负 $nn $([ "$n" -eq "$nn" ] && echo ✓ || echo FAIL)"
    [ "$n" -eq "$nn" ] || exit 1
  done
done
echo "=== DATASETS_DONE $(date '+%F %T') ==="
