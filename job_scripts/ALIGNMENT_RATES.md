# Alignment-rate comparison (Table S16)

Activate the recorded environments for BWA-MEM 0.7.19-r1273, SAMtools 1.24 and fastp 1.3.6. Job 32 also uses seqtk 1.3-r106 and pigz. Job 33 uses the SRA Toolkit command fastq-dump and requires access to the public runs.

```bash
ECCDNA_ROOT=/path/to/data bash job_scripts/32_分析_比对率.sh -o /path/to/new-circle-output
bash job_scripts/33_分析_WGS比对率.sh /path/to/data/00_genome /path/to/new-wgs-output
```

The Circle-seq values in S16 come from the completed SUP-E19 run. Job 32 samples up to 10 million read pairs per library with seqtk seed 42. Arabidopsis and rice use the recorded fastp settings, including 8-base 3-prime trimming. Cotton uses the delivered clean FASTQs. Job 33 takes the first 1 million spots from each of five public paired-end WGS runs, verifies mate identifiers and aligns the deposited reads directly. The assays differ in library preparation, read lengths, preprocessing and sampling. F1 has Circle-seq values only because a WGS run from the same hybrid material could not be verified.

All four rates use primary records as the denominator. Mapped, properly paired, mapped at MAPQ >0 and mapped at MAPQ ≥20 correspond to SAMtools filters `-F 0x904`, `-F 0x900 -f 0x2`, `-F 0x904 -q 1` and `-F 0x904 -q 20`, respectively. MAPQ >0 is a mapping-quality threshold.
