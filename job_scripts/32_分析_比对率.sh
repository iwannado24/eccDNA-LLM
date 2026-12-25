#!/bin/bash
set -uo pipefail  # 各文库全基因组比对率核算：抽 N 对 reads →（公共数据 fastp）→ BWA-MEM 比对 → samtools 统计；产物 <结果根>/<文库>/maprate.tsv 与 all_libraries.tsv

M=${MAMBA:-/path/to/miniconda3/bin/mamba}
ENV_ALIGN=${ENV_ALIGN:-eccdna_shortread}
ENV_FASTP=${ENV_FASTP:-ecc_finder}
ROOT=${ECCDNA_ROOT:?Set ECCDNA_ROOT to the project data directory}
RAW=${RAW:-$ROOT/00_rawdata}
GEN=${GEN:-$ROOT/00_genome}
N=${N:-10000000}                 # 每库抽样读对数
SEED=${SEED:-42}                 # seqtk 抽样种子
THREADS=${THREADS:-16}           # bwa mem 线程
PAR=${PAR:-3}                    # 并行通道数
NICE=${NICE:-10}
OUT=${OUT:-$ROOT/05_results/maprate_circleseq}
WORK=${WORK:-}
LOG=${LOG:-}
ONLY=""

WORKER=${1:-}                                  # --worker <文库> = 单文库模式（批量段经 xargs 调起，参数经环境变量传入）
while [ "$WORKER" != "--worker" ] && getopts ":n:s:t:j:l:o:w:p:" opt; do
  case $opt in
    n) N=$OPTARG ;; s) SEED=$OPTARG ;; t) THREADS=$OPTARG ;; j) PAR=$OPTARG ;;
    l) ONLY=$OPTARG ;; o) OUT=$OPTARG ;; w) WORK=$OPTARG ;; p) LOG=$OPTARG ;;
    \?) echo "未知参数 -$OPTARG"; exit 2 ;;
  esac
done
shift $((OPTIND - 1))
WORK=${WORK:-$OUT/work}
LOG=${LOG:-$OUT/run.log}

log(){ echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

ref_of(){  # 文库 → 物种 / 参考基因组 / 输入类型
  case $1 in
    SRR*) echo "At $GEN/arab/arab_TAIR10.fa raw" ;;
    ERR*) echo "Os $GEN/rice/rice_IRGSP1.0.fa raw" ;;
    Gh-*) echo "Gh $GEN/cotton/cotton_Gh.fa clean" ;;     # TM-1 T2T（ZJU_v1.0）
    Ga-*) echo "Ga $GEN/cotton/cotton_Ga.fa clean" ;;     # A2_WHU
    Gr-*) echo "Gr $GEN/cotton/cotton_Gr.fa clean" ;;     # D5_HAU
    F1-*) echo "F1 $GEN/cotton/cotton_F1.fa clean" ;;     # A2 + D5 拼接（染色体名 A2_Chr* / D5_Chr*）
    *) return 1 ;;
  esac
}
fq_of(){ local s=$1 lib=$2
  case $s in
    At) echo "$RAW/arab/${lib}_1.fastq.gz $RAW/arab/${lib}_2.fastq.gz" ;;
    Os) echo "$RAW/rice/${lib}_1.fastq.gz $RAW/rice/${lib}_2.fastq.gz" ;;
    *)  echo "$RAW/cotton/${lib}_clean_R1.fastq.gz $RAW/cotton/${lib}_clean_R2.fastq.gz" ;;
  esac
}

all_libs(){  # 全部文库清单：拟南芥 → 棉属 → 水稻（体积小 → 大）
  local f
  for f in "$RAW"/arab/SRR*_1.fastq.gz; do f=${f##*/}; echo "${f%_1.fastq.gz}"; done
  for f in "$RAW"/cotton/*_clean_R1.fastq.gz; do f=${f##*/}; echo "${f%_clean_R1.fastq.gz}"; done
  for f in $(ls -Sr "$RAW"/rice/ERR*_1.fastq.gz); do f=${f##*/}; echo "${f%_1.fastq.gz}"; done
}

worker(){  # 单文库：抽样 →（fastp）→ bwa mem → 统计 → maprate.tsv
  local lib=$1 s ref kind r1 r2 od wd t0 p1 p2 h1 h2 n_pairs in1 in2 n_clean
  read -r s ref kind < <(ref_of "$lib")
  [ -n "${s:-}" ] || { log "!! [$lib] 物种无法识别"; return 1; }
  read -r r1 r2 < <(fq_of "$s" "$lib")
  od=$OUT/$lib; wd=$WORK/$lib; t0=$(date +%s)
  if [ -s "$od/maprate.tsv" ]; then log "[$lib] 已有结果，跳过"; return 0; fi
  for f in "$ref" "$ref.bwt" "$r1" "$r2"; do
    [ -s "$f" ] || { log "!! [$lib] 缺 $f"; return 1; }
  done
  mkdir -p "$od" "$WORK"
  wd=$(mktemp -d "$WORK/$lib.XXXXXX") || return 1
  log "==== [$lib] 开始：物种 $s，输入 $kind，参考 $(basename "$ref") ===="

  fail(){ log "!! [$lib] $*"; return 0; }
  nice -n "$NICE" bash -o pipefail -c "pigz -dc '$r1' | seqtk sample -s $SEED - $N > '$wd/s_1.fq'" \
    2> "$od/seqtk_1.log" &  # 抽样：单遍流式（pigz 解压 → seqtk 蓄水池抽样）；R1/R2 同种子同 N 取同一批读对
  p1=$!
  nice -n "$NICE" bash -o pipefail -c "pigz -dc '$r2' | seqtk sample -s $SEED - $N > '$wd/s_2.fq'" \
    2> "$od/seqtk_2.log" &
  p2=$!
  wait "$p1" || { fail "seqtk R1 失败（见 $od/seqtk_1.log）"; return 1; }
  wait "$p2" || { fail "seqtk R2 失败（见 $od/seqtk_2.log）"; return 1; }
  [ -s "$wd/s_1.fq" ] && [ -s "$wd/s_2.fq" ] || { fail "抽样结果为空"; return 1; }
  h1=$(awk 'NR%4==1{print $1}' "$wd/s_1.fq" | sed -E 's#/[12]$##' | md5sum | cut -c1-32)  # 配对核对：两份抽样文件的全部读段名（去掉末尾 /1 或 /2）必须逐一相同
  h2=$(awk 'NR%4==1{print $1}' "$wd/s_2.fq" | sed -E 's#/[12]$##' | md5sum | cut -c1-32)
  [ "$h1" = "$h2" ] || { fail "抽样后双端读段名不一致（$h1 vs $h2）"; return 1; }
  n_pairs=$(( $(wc -l < "$wd/s_1.fq") / 4 ))
  log "[$lib] 抽样完成：$n_pairs 对（请求 $N；读段名核对 $h1），用时 $(( ($(date +%s) - t0) / 60 )) 分钟"

  in1=$wd/s_1.fq; in2=$wd/s_2.fq; n_clean=$((n_pairs * 2))  # fastp（仅公共数据；命令与当年一致）
  if [ "$kind" = raw ]; then
    nice -n "$NICE" "$M" run -n "$ENV_FASTP" fastp -i "$wd/s_1.fq" -I "$wd/s_2.fq" \
        -o "$wd/c_1.fastq.gz" -O "$wd/c_2.fastq.gz" \
        -h "$od/fastp_report.html" -j "$od/fastp_report.json" -t 8 --detect_adapter_for_pe \
        > "$od/fastp.log" 2>&1 || { fail "fastp 失败（见 $od/fastp.log）"; return 1; }
    rm -f "$wd/s_1.fq" "$wd/s_2.fq"
    in1=$wd/c_1.fastq.gz; in2=$wd/c_2.fastq.gz
    n_clean=$("$M" run -n "$ENV_FASTP" python -c \
      "import json,sys;d=json.load(open(sys.argv[1],encoding='utf-8'));print(d['filtering_result']['passed_filter_reads'])" \
      "$od/fastp_report.json" 2>/dev/null | tail -1)
    [[ "$n_clean" =~ ^[0-9]+$ ]] || { fail "读不到 fastp 过滤读数（$n_clean）"; return 1; }
  fi

  nice -n "$NICE" "$M" run -n "$ENV_ALIGN" bwa mem -t "$THREADS" "$ref" "$in1" "$in2" 2> "$od/bwa.log" \
    | nice -n "$NICE" "$M" run -n "$ENV_ALIGN" samtools view -b -o "$wd/aln.bam" - 2>> "$od/bwa.log" \
    || { fail "bwa mem / samtools view 失败（见 $od/bwa.log）"; return 1; }  # 3) bwa mem（默认参数）→ BAM（未排序，仅供计数）
  [ -s "$wd/aln.bam" ] || { fail "BAM 为空"; return 1; }
  rm -f "$in1" "$in2"
  log "[$lib] 比对完成，用时 $(( ($(date +%s) - t0) / 60 )) 分钟"

  ST(){ "$M" run -n "$ENV_ALIGN" samtools "$@"; }  # 4) 统计（排除 secondary 0x100 / supplementary 0x800 的主记录为分母）
  ST flagstat "$wd/aln.bam" > "$od/flagstat.txt" 2> /dev/null
  local n_total n_map n_prop n_unq n_q20 n_sec n_sup
  n_total=$(ST view -c -F 0x900 "$wd/aln.bam")
  n_map=$(ST view -c -F 0x904 "$wd/aln.bam")
  n_prop=$(ST view -c -F 0x900 -f 0x2 "$wd/aln.bam")
  n_unq=$(ST view -c -F 0x904 -q 1 "$wd/aln.bam")
  n_q20=$(ST view -c -F 0x904 -q 20 "$wd/aln.bam")
  n_sec=$(ST view -c -f 0x100 "$wd/aln.bam")
  n_sup=$(ST view -c -f 0x800 "$wd/aln.bam")
  rm -f -- "$wd/aln.bam"
  rmdir -- "$wd" || return 1
  [[ "$n_total" =~ ^[0-9]+$ ]] && [ "$n_total" -gt 0 ] || { log "!! [$lib] 统计读数异常"; return 1; }
  local check=NA
  [ "$n_total" -eq "$n_clean" ] && check=OK || check=FAIL
  [ "$check" = OK ] || { log "!! [$lib] 主记录数 $n_total ≠ clean reads $n_clean"; return 1; }   # 暂存已清
  local p_map p_prop p_unq p_q20
  read -r p_map p_prop p_unq p_q20 < <(awk -v a="$n_map" -v b="$n_prop" -v c="$n_unq" -v d="$n_q20" -v t="$n_total" \
    'BEGIN{printf "%.4f %.4f %.4f %.4f", 100*a/t, 100*b/t, 100*c/t, 100*d/t}')

  local v_bwa v_st v_fp v_sk  # 5) 软件版本
  v_bwa=$("$M" run -n "$ENV_ALIGN" bwa 2>&1 | awk '/Version/{print $2; exit}')
  v_st=$("$M" run -n "$ENV_ALIGN" samtools --version | awk 'NR==1{print $2}')
  v_sk=$(seqtk 2>&1 | awk '/Version/{print $2; exit}')
  if [ "$kind" = raw ]; then
    v_fp=$("$M" run -n "$ENV_FASTP" fastp --version 2>&1 | awk 'NR==1{print $2}')
  else
    v_fp=NA
  fi

  local refname=${ref##*/}  # 6) 结果（先写临时件再改名；不含时间与耗时）
  {
    printf '%s\n' "library species input reference n_pairs_requested n_pairs_sampled n_reads_clean n_total n_mapped n_proper n_unique n_mapq20 n_secondary n_supplementary pct_mapped pct_proper pct_unique pct_mapq20 clean_check pair_check seed threads bwa samtools fastp seqtk"
    printf '%s\n' "$lib $s $kind $refname $N $n_pairs $n_clean $n_total $n_map $n_prop $n_unq $n_q20 $n_sec $n_sup $p_map $p_prop $p_unq $p_q20 $check OK $SEED $THREADS $v_bwa $v_st $v_fp $v_sk"
  } > "$od/maprate.tsv.tmp"
  mv "$od/maprate.tsv.tmp" "$od/maprate.tsv"
  log "==== [$lib] 完成：比对率 $p_map% ｜ 正确定位 $p_prop% ｜ 唯一 $p_unq% ｜ MAPQ≥20 $p_q20%（$n_total reads）总用时 $(( ($(date +%s) - t0) / 60 )) 分钟 ===="
  return 0
}

if [ "$WORKER" = "--worker" ]; then
  mkdir -p "$(dirname "$LOG")"
  worker "${2:-}"
  exit $?
fi

SELF=$(readlink -f "$0")  # 批量
mkdir -- "$OUT" || exit 1
mkdir -p "$WORK" "$(dirname "$LOG")"
mapfile -t LIBS < <(all_libs)
if [ -n "$ONLY" ]; then
  mapfile -t LIBS < <(printf '%s\n' "${LIBS[@]}" | grep -xF -f <(tr ' ' '\n' <<< "$ONLY" | grep -v '^$'))
  want=$(tr ' ' '\n' <<< "$ONLY" | grep -vc '^$')
  [ "${#LIBS[@]}" -eq "$want" ] || { log "!! -l 指定的文库有 ${want} 个，只匹配到 ${#LIBS[@]} 个"; exit 1; }
fi
export OUT WORK LOG N SEED THREADS NICE ENV_ALIGN ENV_FASTP RAW GEN MAMBA="$M"
log "==== SUP-E19 批量开始：${#LIBS[@]} 个文库，每库 $N 对，种子 $SEED，$PAR 通道 × $THREADS 线程 ===="
log "      结果根 $OUT；暂存根 $WORK"
printf '%s\n' "${LIBS[@]}" | xargs -P "$PAR" -I{} bash "$SELF" --worker {}
xrc=$?
sleep 5
{  # 汇总
  head -1 "$OUT/${LIBS[0]}/maprate.tsv" 2>/dev/null || echo "(无结果)"
  for lib in "${LIBS[@]}"; do
    [ -s "$OUT/$lib/maprate.tsv" ] && tail -n +2 "$OUT/$lib/maprate.tsv"
  done
} > "$OUT/all_libraries.tsv.tmp" && mv "$OUT/all_libraries.tsv.tmp" "$OUT/all_libraries.tsv"
miss=0
for lib in "${LIBS[@]}"; do [ -s "$OUT/$lib/maprate.tsv" ] || { log "!! 未完成：$lib"; miss=$((miss + 1)); }; done
if [ "$xrc" -eq 0 ] && [ "$miss" -eq 0 ]; then
  log "==== SUP-E19 批量完成：$((${#LIBS[@]} - miss))/${#LIBS[@]}，汇总 $OUT/all_libraries.tsv ===="
  date '+%F %T' > "$OUT/_DONE"
  exit 0
fi
log "==== SUP-E19 批量结束但有失败：$miss/${#LIBS[@]} 未完成（xargs rc=$xrc）；重跑同一命令可续跑 ===="
exit 1
