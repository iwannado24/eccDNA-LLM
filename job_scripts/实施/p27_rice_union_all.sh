#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/../_paths.sh" || exit $?
eccdna_paths " output-root scripts-dir " "$@" || exit $?
set -- "${ECCDNA_PATH_ARGS[@]}"

# P27: 水稻 27 样本并集（三工具任意检出 + 仅N剔）all_loci 生成（仿 run_arab_union_all.sh）
# 对 27 样本跑 combine_union.py --filter-all（含单工具 n_support=1 位点）
# 输出: $ECCDNA_ROOT/04_datasets/_union_build/rice/{sample}.union.all_loci.tsv
# 运行: nohup bash p27_rice_union_all.sh > ${LOG_DIR:-$ECCDNA_ROOT/.log}/rice_union_all.log 2>&1 &
set -uo pipefail
SCR=${ECCDNA_SCRIPTS_OVERRIDE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}   # 仓库根（实施/ 的上级）
WORK=${ECCDNA_ROOT:-.}                                 # 数据根（含 00_intermediate/ 00_genome/ 04_datasets/）
BASE=${BASE:-$WORK/00_intermediate/rice}               # 每样本三工具输出（01 号产物）；现行口径目录见发布说明
OUT=${ECCDNA_OUTPUT_OVERRIDE:-${OUT:-$WORK/04_datasets/_union_build/rice}}
REF=${REF:-$WORK/00_genome/rice/rice_IRGSP1.0.fa}
mkdir -p "$OUT"

SAMPLES="ERR10889836 ERR10889837 ERR10889838 ERR10889839 ERR10889840 ERR10889841 ERR10889842 ERR10889843 ERR10889846 ERR10889847 ERR10889848 ERR10889849 ERR10889850 ERR10889851 ERR10889852 ERR10889853 ERR10889854 ERR10889855 ERR12389800 ERR12389801 ERR12389802 ERR12389803 ERR12389804 ERR12389805 ERR12389806 ERR12389807 ERR12389808"

for s in $SAMPLES; do
  if [ -s "$OUT/$s.union.all_loci.tsv" ]; then echo "$s 已存在，跳过"; continue; fi
  D=$BASE/$s
  [ -f "$D/Circle-Map/circles.bed" ] || { echo "!! $s 缺输入"; continue; }
  echo "=== $s $(date '+%F %T') ==="
  python3 "$SCR/02_位点合并_并集判定.py" \
    --tool "Circle-Map=$D/Circle-Map/circles.bed" \
    --tool "Circle_finder=$D/Circle_finder/$s-custom.microDNA-JT.txt" \
    --tool "ecc_finder=$D/ecc_finder/map_sr_out/ecc.sr.site.bed" \
    --reads "Circle-Map=$D/Circle-Map/circles.bed" \
    --reads "Circle_finder=$D/Circle_finder/$s-custom.microDNA-JT.txt" \
    --reads "ecc_finder=$D/ecc_finder/map_sr_out/ecc.sr.split.num.bed" \
    --ref "$REF" \
    --filter-all \
    --out "$OUT/$s.union.bed" --out-tsv "$OUT/$s.union.tsv" || { echo "!! $s 失败"; exit 1; }
  echo "[$s] all_loci: $(wc -l < "$OUT/$s.union.all_loci.tsv")"
done
echo "=== RICE_UNION_ALL_DONE $(date '+%F %T') ==="
