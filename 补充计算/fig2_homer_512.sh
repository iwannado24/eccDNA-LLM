#!/bin/bash
# fig2_homer_512.sh — Fig2.4 基序富集：512 新版数据集 + 水稻 27 样本新口径（2026-10-30 起 Rice-27）
#
# 口径（与旧版一致处、改动处都写明）：
#   输入  = 各物种 512 数据集 train/positive.fa 的【窗口中心 ±100 bp】（200 bp）
#   背景  = HOMER fasta 模式内置随机化背景（GC/CpG 校正）
#           —— **不使用数据集负样本**：图2 的序列特征用于构建二轮负样本，必须独立于负样本本身。
#           旧版 5 物种的 *_homer.log「Selected Options」里同样没有 -bg，故口径未变。
#   数量  = **全量**（旧版为每物种抽样 ≤3000、seed=42；2026-09-28 改全量，与 Fig2.1/2.2 一致）
#   参数  = -len 6,8,10,12 -S 20 -p 8（与旧版逐字一致）
#   输出  = $ECCDNA_ROOT/05_results/fig2/motif_512/（**独立目录，不覆盖 600bp 基准的 fig2/motif/**）
#             {sp}_positive_200.fa · {sp}_motifs/ · {sp}_homer.log · homer/fig2_homer_{sp}.csv
#
# 用法：bash 补充计算/fig2_homer_512.sh [物种...]   缺省=全部 6 个（需 HOMER 的 findMotifs.pl 可用）
set -uo pipefail

# 环境变量：ECCDNA_ROOT（数据根，含 04_datasets/ 05_results/）；HOMER_ENV / CONDA_BASE（HOMER 所在 conda 环境名与 conda 安装位置）。
WORK=${ECCDNA_ROOT:-.}
BASE=$WORK/04_datasets
M=$WORK/05_results/fig2/motif_512
HOMEROUT=$M/homer
mkdir -p "$M" "$HOMEROUT"

# HOMER：PATH 上已有 findMotifs.pl 则直接用；否则激活 conda 环境（默认名为 homer）
if ! command -v findMotifs.pl >/dev/null 2>&1; then
  CONDA_BASE=${CONDA_BASE:-$HOME/miniconda3}
  # shellcheck disable=SC1091
  source "$CONDA_BASE/etc/profile.d/conda.sh"
  conda activate "${HOMER_ENV:-homer}"
fi
command -v findMotifs.pl >/dev/null || { echo "!! findMotifs.pl NOT FOUND"; exit 1; }

ALL="Gr F1 Rice-27 Gh Ga AT"
WANT="${*:-$ALL}"

# ---------- 1. 造 200bp 输入（全量） ----------
python3 - "$BASE" "$M" <<'PYEOF'
import os
import sys
BASE = sys.argv[1]          # 数据集根（04_datasets）
SPEC = {'Gh': 'Gh_union_512_N_S', 'Ga': 'Ga_union_512_N_S', 'Gr': 'Gr_union_512_N_S',
        'F1': 'F1_union_512_N_S', 'AT': 'At_union_512_N_S_D250',
        'Rice-27': 'Rice_union_512_N_S_D2000'}
OUT = sys.argv[2]          # 输出根（fig2/motif_512）
def read_fasta(p):
    seqs = []; sid = None; buf = []
    with open(p) as f:
        for line in f:
            line = line.rstrip('\n')
            if line.startswith('>'):
                if sid is not None:
                    seqs.append((sid, ''.join(buf)))
                sid = line[1:].split()[0]; buf = []
            else:
                buf.append(line.strip())
        if sid is not None:
            seqs.append((sid, ''.join(buf)))
    return seqs
for sp, ds in SPEC.items():
    p = f'{OUT}/{sp}_positive_200.fa'
    if os.path.exists(p):
        print(sp, 'input exists, skip'); continue
    seqs = read_fasta(f'{BASE}/{ds}/train/positive.fa')
    n = 0
    with open(p, 'w') as o:
        for sid, s in seqs:
            s = s.upper(); c = len(s) // 2
            w = s[c - 100:c + 100]
            if len(w) == 200:
                o.write('>%s:%s\n%s\n' % (sp, sid, w)); n += 1
    print(sp, ds, 'input windows:', n, flush=True)
PYEOF

# ---------- 2. 逐个跑 findMotifs（串行，避免与其他任务抢核） ----------
for sp in $WANT; do
  [ -d "$M/${sp}_motifs/homerResults" ] && { echo "$sp 已有结果，跳过；要重跑先 rm -rf $M/${sp}_motifs"; continue; }
  S=$(date '+%F %T')
  echo "=== findMotifs $sp  start=$S ==="
  findMotifs.pl "$M/${sp}_positive_200.fa" fasta "$M/${sp}_motifs" \
      -len 6,8,10,12 -S 20 -p 8 > "$M/${sp}_homer.log" 2>&1
  rc=$?
  echo "=== $sp end=$(date '+%F %T') start=$S exit=$rc ==="
  tail -3 "$M/${sp}_homer.log"
done

# ---------- 3. 解析 top 基序 -> fig2_homer_{sp}.csv（schema 与旧版一致） ----------
python3 - "$M" <<'PYEOF'
import re, os, csv, json, math, sys
M = sys.argv[1]              # 输出根（fig2/motif_512）
OUT = os.path.join(M, 'homer')
os.makedirs(OUT, exist_ok=True)
for sp in ('Gr', 'F1', 'Rice-27', 'Gh', 'Ga', 'AT'):
    d = os.path.join(M, '%s_motifs' % sp, 'homerResults')
    if not os.path.isdir(d):
        print(sp, 'no homerResults dir:', d); continue
    motifs = []
    for fn in sorted(os.listdir(d)):
        m = re.match(r'motif(\d+)\.motif$', fn)
        if not m:
            continue
        rank = int(m.group(1))
        lines = open(os.path.join(d, fn)).read().strip().splitlines()
        cm = re.search(r'>(\S+)', lines[0])
        consensus = cm.group(1) if cm else ''
        stats = {}
        tm = re.search(r'T:([\d.]+)\(([\d.]+)%\),B:([\d.]+)\(([\d.]+)%\),P:([\d.eE+-]+)', lines[0])
        if tm:
            stats = {'t_pct': float(tm.group(2)), 'b_pct': float(tm.group(4)), 'p': float(tm.group(5))}
        pfm = []
        for line in lines[1:]:
            parts = line.strip().split()
            if len(parts) == 4:
                try: pfm.append([float(x) for x in parts])
                except ValueError: continue
        if not pfm:
            continue
        t, b = stats.get('t_pct', 0), stats.get('b_pct', 0)
        motifs.append({'rank': rank, 'consensus': consensus, 'p_value': stats.get('p', ''),
                       'target_pct': t, 'bg_pct': b,
                       'log2_enrichment': round(math.log2((t + 1e-6) / (b + 1e-6)), 3),
                       'pfm': json.dumps(pfm)})
    motifs.sort(key=lambda r: r['rank'])
    with open(os.path.join(OUT, 'fig2_homer_%s.csv' % sp), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['rank', 'consensus', 'p_value', 'target_pct', 'bg_pct', 'log2_enrichment', 'pfm'])
        for r in motifs:
            w.writerow([r['rank'], r['consensus'], r['p_value'], r['target_pct'],
                        r['bg_pct'], r['log2_enrichment'], r['pfm']])
    print(sp, 'motifs parsed:', len(motifs))
    for r in motifs[:3]:
        print('   ', r['rank'], r['consensus'], 'P=', r['p_value'],
              't=', r['target_pct'], 'b=', r['bg_pct'], 'log2=', r['log2_enrichment'])
PYEOF
echo FIG2_HOMER_512_DONE
