#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/_paths.sh" || exit $?
eccdna_paths " scripts-dir dataset-root output-root " "$@" || exit $?
set -- "${ECCDNA_PATH_ARGS[@]}"  # 从位点 BED 组装 train/test 正负 FA 数据集，正负严格 1:1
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
POS="$SCR/05_正样本_序列提取.py"  # 侧翼法正样本提取
NEG="$SCR/06_负样本_严格.py"           # 参数化严格负样本；窗口长度由 --seq-len 显式传入

for L in $LENS; do
  case $L in 200|400|512|600) ;;  # 现行长度的取值；统一实现支持任意长度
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
    echo "  $s: 正 $n = 负 $nn $([ "$n" -eq "$nn" ] && echo OK || echo FAIL)"
    [ "$n" -eq "$nn" ] || exit 1
  done
done
echo "=== DATASETS_DONE $(date '+%F %T') ==="
