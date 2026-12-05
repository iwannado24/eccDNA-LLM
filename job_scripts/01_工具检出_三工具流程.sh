#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/_paths.sh" || exit $?
eccdna_paths " output-root scripts-dir " "$@" || exit $?
set -- "${ECCDNA_PATH_ARGS[@]}"

# -*- coding: utf-8 -*-
# 【金标准·参考】工具检出_三工具流程.sh —— 单样本三工具检出完整流程
# （Circle-Map + Circle_finder + ecc_finder map-sr + 03 基础层综合判定）。
#
# 来源：~/eccdna/scripts/run_sample.sh（服务器家目录，2026-08-12 起用；
#       归档副本 项目信息_弃用_20260901/服务器/指令/run_sample.sh 与服务器 md5 一致）。
# 2026-10-19：CM 段新增前置黑名单过滤（SUP-E08；水稻 846 冒烟实证尾部病态消除）。
#       产物树：水稻新口径入 00_intermediate/rice_20261019/（旧 rice/＝第4轮口径，仅存档）。
# 说明：这是整个金标准链的**最上游**——每个样本的 clean fastq 经本脚本产出三个工具的
#       检出位点（circles.bed / microDNA-JT.txt / ecc.sr.site.bed），供下游
#       【位点合并_3中2判定.py】或【位点合并_并集判定.py】做合并/过滤。
#
# 流程（每样本）：
#   R1/R2(<FASTQ_DIR>/<SAMPLE>_clean_R1/R2.fastq.gz)
#     ├─ Circle-Map  : bwa mem(eccdna_shortread) → sort(-n qname / coord)+index → SAM 即删
#     │                → [2026-10-19 起] 黑名单过滤(coord/qname → .f.bam) → ReadExtractor → Realign → circles.bed
#     ├─ Circle_finder: bash circle_finder-pipeline-bwa-mem-samblaster.sh
#     │                (bwa-mem+samblaster 管线，eccdna_shortread) → {SAMPLE}-custom.microDNA-JT.txt
#     ├─ ecc_finder   : cd ecc_finder-main → python ecc_finder.py map-sr → ecc.sr.site.bed
#     └─ 03 综合判定   : 02_位点合并_3中2判定.py --tool ×3（基础层，无 --ref）→ combined.bed/.tsv
#                        （＝服务器 03_combine_eccdna_judgment.py 在仓库内的同源实现，见下方「发布版改动」）
#
# 用法:
#   export ECCDNA_ROOT=/path/to/workspace        # 数据根（clean fastq 直接放在其下；输出写 00_intermediate/）
#   export CIRCLE_FINDER_DIR=/path/to/Circle_finder-master   ECC_FINDER_DIR=/path/to/ecc_finder-main
#   bash 01_工具检出_三工具流程.sh <样本名> <参考.fa> <参考.mmi>
#   THREADS=12 bash 01_工具检出_三工具流程.sh Gh-1 $ECCDNA_ROOT/00_genome/cotton/cotton_Gh.fa \
#       $ECCDNA_ROOT/00_genome/cotton/cotton_Gh.mmi
# 可选环境变量：MAMBA（mamba 可执行文件；默认 PATH 上的 mamba，其次 ~/miniconda3/bin/mamba）、
#   PYTHON（跑 02 号脚本的解释器，默认 python3）、FASTQ_DIR（默认 $ECCDNA_ROOT）、
#   OUT_ROOT（默认 $ECCDNA_ROOT/00_intermediate；写 <OUT_ROOT>/<样本>/）、LOG_DIR（默认 $ECCDNA_ROOT/.log/01_detect）、
#   ENV_ALIGN / ENV_CIRCLEMAP / ENV_ECCFINDER（三个 conda 环境名；默认 eccdna_shortread / circle_map / ecc_finder）、
#   MAX_SPAN（位点跨度上限 bp：不设＝仓库实现默认 1 Mb；设 0＝不设上限，同服务器旧版 03 脚本的口径）。
# 运行环境: mamba run -n <env>（比对/Circle_finder → eccdna_shortread；Circle-Map 本体 → circle_map；
#           ecc_finder → ecc_finder）；bedtools、mergeBed、awk、sort 需在 PATH。
#
# 关键坑（均为实战踩过）：
#   1. 非交互 SSH 不读 .bashrc → 必须用全路径 $HOME/miniconda3/bin/mamba run -n <env> <cmd>。
#   2. ecc_finder 必须先 cd 进 ecc_finder-main（其数据/脚本按相对路径查找）；-t 建议 8
#      （≥12 会与 fastp 死锁，曾致任务卡死）。
#   3. Circle_finder 用 bwa-mem+samblaster 管线脚本，参数 (THREADS REF R1 R2 10 SAMPLE custom)。
#   4. 服务器磁盘全分区共享：中间 SAM 即删；大批量跑时需实时清理中间 BAM/clean fastq。
#   5. 本脚本的 03 判定只做基础层（不给 --ref，不做三层过滤）；三层过滤由
#      【位点合并_3中2判定.py】在拿到 --ref 后单独执行（见 p22_cotton_judge.sh 的调用方式）。
#   6. 启动前等待参考索引（.bwt/.fai/.mmi）就绪，避免竞争。
#   7. 完成标记写 $LOG_DIR/status.txt，批处理脚本靠它轮询。
set -uo pipefail
# ---------- 发布版改动：路径不再写死服务器目录，全部相对仓库或由环境变量指定 ----------
HERE=${ECCDNA_SCRIPTS_OVERRIDE:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}   # 仓库根（本脚本所在目录）
WORK=${ECCDNA_ROOT:-.}                               # 数据根（含 00_genome/ 等）
M=${MAMBA:-$(command -v mamba 2>/dev/null || echo "$HOME/miniconda3/bin/mamba")}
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

# 等待参考索引就绪
while [ ! -f "$REF.bwt" ] || [ ! -f "$REF.fai" ] || [ ! -f "$MMI" ]; do
    log "[wait] 参考索引未就绪，30秒后重试"
    sleep 30
done

log "========== $SAMPLE 开始 (THREADS=$THREADS, REF=$(basename "$REF")) =========="
mkdir -p "$OUT/Circle-Map" "$OUT/Circle_finder" "$OUT/ecc_finder"
ln -sf "$MMI" "$OUT/ref.mmi"

# ---------- Circle-Map ----------
log "[Circle-Map] bwa mem ..."
$M run -n "$ENV_ALIGN" bwa mem -t $THREADS "$REF" "$R1" "$R2" > "$OUT/Circle-Map/aln.sam" 2>>"$LOGF"
log "[Circle-Map] bwa 完成 ($(stat -c%s "$OUT/Circle-Map/aln.sam" 2>/dev/null | numfmt --to=iec 2>/dev/null || echo '?') SAM)"
$M run -n "$ENV_ALIGN" samtools sort -n -O BAM -o "$OUT/Circle-Map/qname.bam" "$OUT/Circle-Map/aln.sam" 2>>"$LOGF"
$M run -n "$ENV_ALIGN" samtools sort -O BAM -o "$OUT/Circle-Map/coord.bam" "$OUT/Circle-Map/aln.sam" 2>>"$LOGF"
$M run -n "$ENV_ALIGN" samtools index "$OUT/Circle-Map/coord.bam" 2>>"$LOGF"
rm -f "$OUT/Circle-Map/aln.sam"
log "[Circle-Map] sort+index 完成，删除 SAM"
# ---------- [2026-10-19 起] CM 前置黑名单过滤（SUP-E08；超高读深病态区） ----------
# 超高读深区（区间平均深度 >1000×：线粒体/质体插入/着丝粒旁重复等）会使 Realign 单窗口
# 计算耗时无上界（水稻 846 三次作业中断死因）；输入前剔除该区读段即可消除
# （846 冒烟实证：尾部最后 4 桶 >240h 未完成 → 6min44s）。
# 黑名单由样本自身覆盖度生成，复刻 CM peaks 生成式（mergeBed -d 500 = Realign -K 默认值），
# 取 col4>1000 的区间 ±2kb 外扩合并；读数守恒校验（原 = 保留 + 滤除留档 removed_*.bam）。
BL="$OUT/Circle-Map/cm_blacklist.bed"
bedtools genomecov -bg -ibam "$OUT/Circle-Map/coord.bam" \
    | sort -k1,1 -k2,2n | mergeBed -d 500 -c 4 -o mean \
    | awk '$4>1000 {s=$2-2000; if (s<0) s=0; print $1 "\t" s "\t" $3+2000}' \
    | sort -k1,1 -k2,2n | mergeBed > "$BL"
if [ -s "$BL" ]; then
    for b in coord qname; do
        # 注意：-b 必带 —— stdout（removed 留档）也必须是 BAM，漏写会输出 SAM 文本
        $M run -n "$ENV_ALIGN" samtools view -@ $THREADS -b -L "$BL" \
            -U "$OUT/Circle-Map/$b.f.bam" "$OUT/Circle-Map/$b.bam" \
            > "$OUT/Circle-Map/removed_$b.bam" 2>>"$LOGF"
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

# ---------- Circle_finder ----------
log "[Circle_finder] 运行管线 ..."
cd "$OUT/Circle_finder"
$M run -n "$ENV_ALIGN" bash "$CIRCLE_FINDER_DIR/circle_finder-pipeline-bwa-mem-samblaster.sh" $THREADS "$REF" "$R1" "$R2" 10 "$SAMPLE" custom >>"$LOGF" 2>&1
CF=$(wc -l < "${SAMPLE}-custom.microDNA-JT.txt" 2>/dev/null || echo 0)
log "[Circle_finder] 完成, microDNA-JT 行数: $CF"

# ---------- ecc_finder map-sr ----------
log "[ecc_finder] map-sr ..."
cd "$ECC_FINDER_DIR"
$M run -n "$ENV_ECCFINDER" python ecc_finder.py map-sr "$REF" "$R1" "$R2" -r "$REF" -t $THREADS -o "$OUT/ecc_finder/map_sr_out" >>"$LOGF" 2>&1
EF=$(wc -l < "$OUT/ecc_finder/map_sr_out/ecc.sr.site.bed" 2>/dev/null || echo 0)
log "[ecc_finder] map-sr 完成, site.bed 行数: $EF"

# ---------- 03 综合判定（基础层） ----------
log "[03] 综合判定 ..."
# 发布版：调用仓库内同源实现 02_位点合并_3中2判定.py（＝服务器 03_combine_eccdna_judgment.py 的金标准版，
# 命令行为其超集）。仓库实现默认带 --max-span 1000000（位点跨度上限）；MAX_SPAN=0 可复现服务器旧版的无上限口径。
MAX_SPAN_OPT=()
[ -n "${MAX_SPAN:-}" ] && MAX_SPAN_OPT=(--max-span "$MAX_SPAN")
"$PYTHON" "$HERE/02_位点合并_3中2判定.py" \
    --tool "Circle-Map=$OUT/Circle-Map/circles.bed" \
    --tool "Circle_finder=$OUT/Circle_finder/${SAMPLE}-custom.microDNA-JT.txt" \
    --tool "ecc_finder=$OUT/ecc_finder/map_sr_out/ecc.sr.site.bed" \
    ${MAX_SPAN_OPT[@]+"${MAX_SPAN_OPT[@]}"} \
    --out "$OUT/combined.bed" --out-tsv "$OUT/combined.tsv" >>"$LOGF" 2>&1 \
    || { log "[03] 综合判定失败（非零退出），中止"; exit 1; }
log "[03] 完成"

log "========== $SAMPLE 完成: Circle-Map=$CM, Circle_finder=$CF, ecc_finder=$EF =========="
echo "[$SAMPLE] DONE" >> "$LOG_DIR/status.txt"
