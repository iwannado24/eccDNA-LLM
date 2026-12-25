#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/../_paths.sh" || exit $?
eccdna_paths " scripts-dir dataset-root output-root " "$@" || exit $?
set -- "${ECCDNA_PATH_ARGS[@]}"  # 并集不对称数据集组装：对每个长度构建 train/test FA（侧翼法）+ 1:1 严格负样本
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)  # 本脚本所在目录（实施/）
SCR=${ECCDNA_SCRIPTS_OVERRIDE:-$(dirname "$HERE")}  # 仓库根（实施/ 的上级）
WORK=${ECCDNA_ROOT:-.}                                   # 数据根（含 00_genome/ 04_datasets/）；环境变量 ECCDNA_ROOT 指定
BUILD=${BUILD:-${ECCDNA_DATASET_OVERRIDE:-$WORK/04_datasets}/_union_build}
DS=${ECCDNA_OUTPUT_OVERRIDE:-${ECCDNA_DATASET_OVERRIDE:-${DS:-$WORK/04_datasets}}}
REF=${REF:-$WORK/00_genome/cotton/cotton_Gh.fa}
PREFIX=$BUILD/gh_union_asym

[ -f "$PREFIX.train_pos.bed" ] || { echo "缺 train_pos.bed"; exit 1; }

NEG="$SCR/06_负样本_严格.py"  # 参数化严格负样本；窗口长度由 --seq-len 显式传入
for L in 512; do
  OUT=$DS/gh_union_$L
  rm -rf "$OUT"
  mkdir -p "$OUT/train" "$OUT/test"
  echo "=== gh_union_$L $(date '+%F %T') ==="
  for s in train test; do
    python3 "$HERE/build_union_fa.py" "$PREFIX.${s}_pos.bed" "$REF" --seq-len "$L" --out "$OUT/$s/positive.fa"  # 正样本 FA（侧翼法，A/D 过滤 + 边界/N 剔除）
    grep '>' "$OUT/$s/positive.fa" | sed 's/>cotton://; s/:/\t/; s/-/\t/' > "$OUT/$s/${s}_pos.bed"  # 从 FA header 重建 bed，保证与 positive.fa 完全一致（负样本 1:1）
    n=$(grep -c '>' "$OUT/$s/positive.fa")
    python3 "$NEG" --name Gh-union --ref "$REF" --seq-len "$L" \
        --bed "$OUT/$s/${s}_pos.bed" --pos-fa "$OUT/$s/positive.fa" \
        --out "$OUT/$s/negative.fa" > /dev/null 2>&1 || { echo "!! $L $s 负样本失败"; exit 1; }
    nn=$(grep -c '>' "$OUT/$s/negative.fa")
    echo "  $s: 正 $n = 负 $nn $([ "$n" -eq "$nn" ] && echo OK || echo FAIL)"
    [ "$n" -eq "$nn" ] || exit 1
  done
done
echo "=== UNION_ASYM_ALL_DONE $(date '+%F %T') ==="
