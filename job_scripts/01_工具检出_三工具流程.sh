#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/_paths.sh" || exit $?
eccdna_paths " output-root scripts-dir " "$@" || exit $?
set -- "${ECCDNA_PATH_ARGS[@]}"  # 单样本三工具检出（Circle-Map、Circle_finder、ecc_finder map-sr）+ 基础层综合判定

set -uo pipefail
HERE=${ECCDNA_SCRIPTS_OVERRIDE:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}   # 仓库根（本脚本所在目录）
WORK=${ECCDNA_ROOT:-.}                               # 数据根（含 00_genome/ 等）
M=${MAMBA:-$(command -v mamba 2>/dev/null || echo "/path/to/miniconda3/bin/mamba")}
PYTHON=${PYTHON:-python3}
ENV_ALIGN=${ENV_ALIGN:-eccdna_shortread}
ENV_CIRCLEMAP=${ENV_CIRCLEMAP:-circle_map}
ENV_ECCFINDER=${ENV_ECCFINDER:-ecc_finder}
CIRCLE_FINDER_DIR=${CIRCLE_FINDER_DIR:?请设置 CIRCLE_FINDER_DIR=Circle_finder 源码目录（含 circle_finder-pipeline-bwa-mem-samblaster.sh）}
ECC_FINDER_DIR=${ECC_FINDER_DIR:?请设置 ECC_FINDER_DIR=ecc_finder 源码目录（含 ecc_finder.py）}

SAMPLE="$1"; REF="$2"; MMI="$3"; THREADS="${THREADS:-12}"
R1="${FASTQ_DIR:-$WORK}/${SAMPLE}_clean_R1.fastq.gz"
R2="${FASTQ_DIR:-$WORK}/${SAMPLE}_clean_R2.fastq.gz"
OUT="${ECCDNA_OUTPUT_OVERRIDE:-${OUT_ROOT:-$WORK/00_intermediate}}/${SAMPLE}"
LOG_DIR=${LOG_DIR:-$WORK/.log/01_detect}
LOGF="$LOG_DIR/${SAMPLE}.log"
mkdir -p "$LOG_DIR"
touch "$LOGF"
for c in bedtools mergeBed awk sort; do      # 缺工具时黑名单过滤会被静默跳过，故前置检查
    command -v "$c" >/dev/null 2>&1 || { echo "!! 缺少可执行文件 $c（需在 PATH 中）" >&2; exit 1; }
done

log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> "$LOGF"; }

while [ ! -f "$REF.bwt" ] || [ ! -f "$REF.fai" ] || [ ! -f "$MMI" ]; do
    log "[wait] 参考索引未就绪，30秒后重试"
    sleep 30
done

log "========== $SAMPLE 开始 (THREADS=$THREADS, REF=$(basename "$REF")) =========="
mkdir -p "$OUT/Circle-Map" "$OUT/Circle_finder" "$OUT/ecc_finder"
ln -sf "$MMI" "$OUT/ref.mmi"

log "[Circle-Map] bwa mem ..."
$M run -n "$ENV_ALIGN" bwa mem -t $THREADS "$REF" "$R1" "$R2" > "$OUT/Circle-Map/aln.sam" 2>>"$LOGF"
log "[Circle-Map] bwa 完成 ($(stat -c%s "$OUT/Circle-Map/aln.sam" 2>/dev/null | numfmt --to=iec 2>/dev/null || echo '?') SAM)"
$M run -n "$ENV_ALIGN" samtools sort -n -O BAM -o "$OUT/Circle-Map/qname.bam" "$OUT/Circle-Map/aln.sam" 2>>"$LOGF"
$M run -n "$ENV_ALIGN" samtools sort -O BAM -o "$OUT/Circle-Map/coord.bam" "$OUT/Circle-Map/aln.sam" 2>>"$LOGF"
$M run -n "$ENV_ALIGN" samtools index "$OUT/Circle-Map/coord.bam" 2>>"$LOGF"
rm -f "$OUT/Circle-Map/aln.sam"
log "[Circle-Map] sort+index 完成，删除 SAM"
BL="$OUT/Circle-Map/cm_blacklist.bed"  # CM 前置黑名单：剔除超高读深区（平均深度 >1000×）的读段，否则 Realign 耗时无上界
bedtools genomecov -bg -ibam "$OUT/Circle-Map/coord.bam" \
    | sort -k1,1 -k2,2n | mergeBed -d 500 -c 4 -o mean \
    | awk '$4>1000 {s=$2-2000; if (s<0) s=0; print $1 "\t" s "\t" $3+2000}' \
    | sort -k1,1 -k2,2n | mergeBed > "$BL"  # mergeBed -d 500 取 Realign -K 默认值，复刻 CM peaks 生成式
if [ -s "$BL" ]; then
    for b in coord qname; do
        $M run -n "$ENV_ALIGN" samtools view -@ $THREADS -b -L "$BL" \
            -U "$OUT/Circle-Map/$b.f.bam" "$OUT/Circle-Map/$b.bam" \
            > "$OUT/Circle-Map/removed_$b.bam" 2>>"$LOGF"  # -b 必带：stdout（removed 留档）也必须是 BAM，漏写会输出 SAM 文本
        $M run -n "$ENV_ALIGN" samtools index "$OUT/Circle-Map/$b.f.bam" 2>>"$LOGF"
        N0=$($M run -n "$ENV_ALIGN" samtools view -c "$OUT/Circle-Map/$b.bam")
        N1=$($M run -n "$ENV_ALIGN" samtools view -c "$OUT/Circle-Map/$b.f.bam")
        N2=$($M run -n "$ENV_ALIGN" samtools view -c "$OUT/Circle-Map/removed_$b.bam")
        if [ "$N0" -ne $((N1+N2)) ]; then
            log "[CM黑名单] !! $b 读数不守恒 $N0 != $N1+$N2，中止"
            exit 1
        fi
    done
    log "[CM黑名单] $(wc -l < "$BL") 区间 / $(awk '{s+=$3-$2} END{print s+0}' "$BL") bp；coord/qname 已过滤为 .f.bam"
    CMQ="$OUT/Circle-Map/qname.f.bam"; CMS="$OUT/Circle-Map/coord.f.bam"
else
    log "[CM黑名单] 本样本无 >1000× 区间，跳过过滤"
    CMQ="$OUT/Circle-Map/qname.bam"; CMS="$OUT/Circle-Map/coord.bam"
fi
$M run -n "$ENV_CIRCLEMAP" Circle-Map ReadExtractor -i "$CMQ" -o "$OUT/Circle-Map/reads.bed" >>"$LOGF" 2>&1
$M run -n "$ENV_CIRCLEMAP" Circle-Map Realign -i "$OUT/Circle-Map/reads.bed" -qbam "$CMQ" -sbam "$CMS" -fasta "$REF" -o "$OUT/Circle-Map/circles.bed" >>"$LOGF" 2>&1
CM=$(wc -l < "$OUT/Circle-Map/circles.bed" 2>/dev/null || echo 0)
log "[Circle-Map] 完成, circles.bed 行数: $CM"

log "[Circle_finder] 运行管线 ..."
cd "$OUT/Circle_finder"
$M run -n "$ENV_ALIGN" bash "$CIRCLE_FINDER_DIR/circle_finder-pipeline-bwa-mem-samblaster.sh" $THREADS "$REF" "$R1" "$R2" 10 "$SAMPLE" custom >>"$LOGF" 2>&1
CF=$(wc -l < "${SAMPLE}-custom.microDNA-JT.txt" 2>/dev/null || echo 0)
log "[Circle_finder] 完成, microDNA-JT 行数: $CF"

log "[ecc_finder] map-sr ..."
cd "$ECC_FINDER_DIR"  # ecc_finder 按相对路径查找数据/脚本，必须先 cd 进其目录
$M run -n "$ENV_ECCFINDER" python ecc_finder.py map-sr "$REF" "$R1" "$R2" -r "$REF" -t $THREADS -o "$OUT/ecc_finder/map_sr_out" >>"$LOGF" 2>&1
EF=$(wc -l < "$OUT/ecc_finder/map_sr_out/ecc.sr.site.bed" 2>/dev/null || echo 0)
log "[ecc_finder] map-sr 完成, site.bed 行数: $EF"

log "[03] 综合判定 ..."  # 只做基础层判定（不给 --ref）；三层过滤由 02 脚本拿到 --ref 后另行执行
MAX_SPAN_OPT=()
[ -n "${MAX_SPAN:-}" ] && MAX_SPAN_OPT=(--max-span "$MAX_SPAN")  # MAX_SPAN＝位点跨度上限 bp；不设＝默认 1 Mb，0＝不设上限
"$PYTHON" "$HERE/02_位点合并_3中2判定.py" \
    --tool "Circle-Map=$OUT/Circle-Map/circles.bed" \
    --tool "Circle_finder=$OUT/Circle_finder/${SAMPLE}-custom.microDNA-JT.txt" \
    --tool "ecc_finder=$OUT/ecc_finder/map_sr_out/ecc.sr.site.bed" \
    ${MAX_SPAN_OPT[@]+"${MAX_SPAN_OPT[@]}"} \
    --out "$OUT/combined.bed" --out-tsv "$OUT/combined.tsv" >>"$LOGF" 2>&1 \
    || { log "[03] 综合判定失败（非零退出），中止"; exit 1; }
log "[03] 完成"

log "========== $SAMPLE 完成: Circle-Map=$CM, Circle_finder=$CF, ecc_finder=$EF =========="
echo "[$SAMPLE] DONE" >> "$LOG_DIR/status.txt"  # 完成标记，批处理脚本据此轮询
