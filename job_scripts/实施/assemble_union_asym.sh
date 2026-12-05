#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/../_paths.sh" || exit $?
eccdna_paths " scripts-dir dataset-root output-root " "$@" || exit $?
set -- "${ECCDNA_PATH_ARGS[@]}"

# 并集不对称数据集组装：对每个长度构建 train/test FA（侧翼法）+ 1:1 严格负样本。
# 前提: build_union_asym.py 已生成 <prefix>.{train,test}_pos.bed
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)     # 实施/
SCR=${ECCDNA_SCRIPTS_OVERRIDE:-$(dirname "$HERE")}                                 # 仓库根
WORK=${ECCDNA_ROOT:-.}                                   # 数据根（含 00_genome/ 04_datasets/）；环境变量 ECCDNA_ROOT 指定
BUILD=${BUILD:-${ECCDNA_DATASET_OVERRIDE:-$WORK/04_datasets}/_union_build}
DS=${ECCDNA_OUTPUT_OVERRIDE:-${ECCDNA_DATASET_OVERRIDE:-${DS:-$WORK/04_datasets}}}
REF=${REF:-$WORK/00_genome/cotton/cotton_Gh.fa}
PREFIX=$BUILD/gh_union_asym

[ -f "$PREFIX.train_pos.bed" ] || { echo "缺 train_pos.bed"; exit 1; }

# [2026-09-21] 200/400 已弃用（负样本脚本已归档）；现役长度只有 512
NEG="$SCR/06_负样本_严格.py"     # 发布版：参数化严格负样本（窗口长度经 --seq-len 传入）
for L in 512; do
  OUT=$DS/gh_union_$L
  rm -rf "$OUT"
  mkdir -p "$OUT/train" "$OUT/test"
  echo "=== gh_union_$L $(date '+%F %T') ==="
  for s in train test; do
    # 正样本 FA（侧翼法，A/D 过滤 + 边界/N 剔除）
    python3 "$HERE/build_union_fa.py" "$PREFIX.${s}_pos.bed" "$REF" --seq-len "$L" --out "$OUT/$s/positive.fa"
    # 从 FA header 重建 bed（保证与 positive.fa 完全一致，负样本 1:1）
    grep '>' "$OUT/$s/positive.fa" | sed 's/>cotton://; s/:/\t/; s/-/\t/' > "$OUT/$s/${s}_pos.bed"
    n=$(grep -c '>' "$OUT/$s/positive.fa")
    # 严格负样本
    python3 "$NEG" --name Gh-union --ref "$REF" --seq-len "$L" \
        --bed "$OUT/$s/${s}_pos.bed" --pos-fa "$OUT/$s/positive.fa" \
        --out "$OUT/$s/negative.fa" > /dev/null 2>&1 || { echo "!! $L $s 负样本失败"; exit 1; }
    nn=$(grep -c '>' "$OUT/$s/negative.fa")
    echo "  $s: 正 $n = 负 $nn $([ "$n" -eq "$nn" ] && echo ✓ || echo FAIL)"
    [ "$n" -eq "$nn" ] || exit 1
  done
done
echo "=== UNION_ASYM_ALL_DONE $(date '+%F %T') ==="
