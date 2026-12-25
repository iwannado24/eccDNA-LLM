#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/../_paths.sh" || exit $?
eccdna_paths " dataset-root output-root scripts-dir " "$@" || exit $?
set -- "${ECCDNA_PATH_ARGS[@]}"

set -euo pipefail  # F1_union_512_N_S_1122 数据集构建：test 染色体集与 Ga/Gr 的 test 同名同侧，消除 F1↔亲本迁移的零差异序列重叠

SCR=${ECCDNA_SCRIPTS_OVERRIDE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
WORK=$(cd "${ECCDNA_ROOT:-.}" && pwd)
DSB=${ECCDNA_DATASET_OVERRIDE:-$WORK/04_datasets}
POS=$SCR/实施/build_union_fa.py
NEG=$SCR/06_负样本_严格.py
STAGE=$DSB/_strict_build
REF=$WORK/00_genome/cotton/cotton_F1.fa
V=F1; L=512; SUF=N
OUT=${ECCDNA_OUTPUT_OVERRIDE:-${1:-$DSB/${V}_union_${L}_${SUF}_S_1122}}
TEST_CHROMS="A2_Chr02 A2_Chr06 A2_Chr07 A2_Chr12 D5_Chr04 D5_Chr07"

for c in "$POS" "$NEG" "$REF" "$REF.fai" "$REF.bwt" \
         "$STAGE/${V}_union_${L}_${SUF}_train.bed" "$STAGE/${V}_union_${L}_${SUF}_test.bed"; do
  [ -e "$c" ] || { echo "Missing $c" >&2; exit 1; }
done
if [ -e "$OUT/train/positive.fa" ] || [ -e "$OUT/test/positive.fa" ]; then  # = Ga test ∪ Gr test，使 F1 每条染色体与 Ga/Gr 同名染色体同侧
  echo "Output already contains positive FASTA files: $OUT" >&2
  exit 1
fi

echo "[$(date '+%F %T')] === build ${V}_union_${L}_${SUF}_S_1122 开始 ==="
echo "工具 md5: build_union_fa.py=$(md5sum "$POS" | cut -c1-8)  extract_negative_512.py=$(md5sum "$NEG" | cut -c1-8)"
echo "输出目录: $OUT"
mkdir -p "$OUT"

python3 - "$STAGE" "$V" "$L" "$SUF" "$TEST_CHROMS" <<'PY'  # 合并原两 split 的位点 bed → (chrom,start) 排序 → 按新 test 集分侧
import sys
stage, v, L, suf, test_chroms = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], set(sys.argv[5].split())
rows = []
for part in ("train", "test"):
    with open("%s/%s_union_%s_%s_%s.bed" % (stage, v, L, suf, part)) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3:
                rows.append((p[0], int(p[1]), int(p[2])))
rows.sort(key=lambda r: (r[0], r[1]))          # 同 build_cotton_union_strict.main(): all_rows.sort(key=(chrom,start))
n_te = [r for r in rows if r[0] in test_chroms]
n_tr = [r for r in rows if r[0] not in test_chroms]
for part, rs in (("train", n_tr), ("test", n_te)):
    with open("%s/%s_union_%s_%s_1122_%s.bed" % (stage, v, L, suf, part), "w") as f:
        for c, s, e in rs:
            f.write("%s\t%d\t%d\n" % (c, s, e))
print("[位点] 合并 %d -> train %d / test %d（test 染色体 %d 条：%s）" % (len(rows), len(n_tr), len(n_te), len(test_chroms), ",".join(sorted(test_chroms))))
PY

for part in train test; do  # 每个 split：正样本 → pos.bed → 严格负样本（逐步同 build_one）
  d=$OUT/$part; mkdir -p "$d"
  bed=$STAGE/${V}_union_${L}_${SUF}_1122_${part}.bed
  echo "--- [$part] 正样本（build_union_fa.py）"
  python3 "$POS" "$bed" "$REF" --seq-len "$L" --out "$d/positive.fa"
  python3 - "$d/positive.fa" "$d/pos.bed" <<'PY'  # 由 FA header 生成 pos.bed（供负样本 GC 范围与距离约束；逐字同 build_one）
import sys
pos_fa, pos_bed = sys.argv[1], sys.argv[2]
with open(pos_bed, "w") as pbi, open(pos_fa) as fi:
    for line in fi:
        if line.startswith(">"):
            h = line[1:].rstrip()
            parts = h.split(":")
            if len(parts) >= 3 and "-" in parts[2]:
                pbi.write("%s\t%s\n" % (parts[1], parts[2].replace("-", "\t")))
PY
  echo "--- [$part] 严格负样本（extract_negative_512.py，NEG_ROUNDS=32 NEG_MULT=32，无 --te）"
  NEG_ROUNDS=32 NEG_MULT=32 python3 "$NEG" \
      --name "${V}-union-all-${part}_1122" --ref "$REF" --seq-len "$L" \
      --bed "$d/pos.bed" --pos-fa "$d/positive.fa" --out "$d/negative.fa"
  np=$(grep -c '^>' "$d/positive.fa"); nn=$(grep -c '^>' "$d/negative.fa")
  echo "  [$V $SUF $L] $part: 正 $np / 负 $nn $([ "$np" -eq "$nn" ] && echo OK || echo FAIL)"
  [ "$np" -eq "$nn" ] || { echo "!! $part 正负不一致"; exit 4; }
done

echo "--- md5"  # 产物 md5（供「同参数跑两遍」比对）
(cd "$OUT" && md5sum train/positive.fa train/negative.fa train/pos.bed test/positive.fa test/negative.fa test/pos.bed)
echo "[$(date '+%F %T')] === build 完成 -> $OUT ==="
