#!/usr/bin/env bash
set -euo pipefail  # Reproduce the five public WGS controls. Activate eccdna_shortread first.
if [[ $# -ne 2 ]]; then
  printf 'Usage: bash %s <reference-root> <new-output-directory>\n' "$0" >&2
  exit 2
fi
reference_root=$(realpath -- "$1")
out=$(realpath -m -- "$2")
for exe in fastq-dump bwa samtools; do command -v "$exe" >/dev/null; done
mkdir -- "$out"
printf 'species\trun\tprimary_reads\tpct_mapped\tpct_proper\tpct_mapq_gt0\tpct_mapq_ge20\n' > "$out/wgs.tsv"

while read -r species run fasta; do
  ref="$reference_root/$fasta"
  test -s "$ref"
  test -s "$ref.bwt"
  work="$out/$species"
  mkdir -- "$work"
  cd -- "$work"
  fastq-dump --split-files --defline-seq '@$ac.$si' -N 1 -X 1000000 --outdir . "$run" > sra.log 2>&1
  r1="${run}_1.fastq"
  r2="${run}_2.fastq"
  paste <(awk 'NR%4==1{print $1}' "$r1") <(awk 'NR%4==1{print $1}' "$r2") |
    awk 'NF!=2 || $1!=$2{bad=1} END{if(bad || NR!=1000000) exit 1; print NR}' > sampled_pairs.txt
  bwa mem -t 16 "$ref" "$r1" "$r2" 2>bwa.log | samtools view -b -o alignment.bam -
  samtools flagstat alignment.bam > flagstat.txt
  total=$(samtools view -c -F 0x900 alignment.bam)
  test "$total" -eq 2000000
  mapped=$(samtools view -c -F 0x904 alignment.bam)
  proper=$(samtools view -c -F 0x900 -f 0x2 alignment.bam)
  q1=$(samtools view -c -F 0x904 -q 1 alignment.bam)
  q20=$(samtools view -c -F 0x904 -q 20 alignment.bam)
  awk -v s="$species" -v r="$run" -v t="$total" -v a="$mapped" -v b="$proper" -v c="$q1" -v d="$q20" \
    'BEGIN{printf "%s\t%s\t%d\t%.4f\t%.4f\t%.4f\t%.4f\n",s,r,t,100*a/t,100*b/t,100*c/t,100*d/t}' >> "$out/wgs.tsv"
done <<'SAMPLES'
At SRR519624 arab/arab_TAIR10.fa
Os SRR25241092 rice/rice_IRGSP1.0.fa
Gh SRR1534688 cotton/cotton_Gh.fa
Ga SRR1216982 cotton/cotton_Ga.fa
Gr SRR13061941 cotton/cotton_Gr.fa
SAMPLES
touch "$out/COMPLETE"

