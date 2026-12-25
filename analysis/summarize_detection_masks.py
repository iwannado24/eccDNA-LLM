from pathlib import Path
import csv, json, numpy as np, openpyxl, itertools, collections, sys
import argparse
parser=argparse.ArgumentParser(description='Summarize <=1 Mb detection and library stability into S3, S4 and figure inputs.')
parser.add_argument('--tables',type=Path,required=True)
parser.add_argument('--extracts', type=Path, help='Directory with candidate_detection_masks.jsonl and sample_groups.csv')
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
directory=args.tables.resolve()
work=args.out.resolve()
work.mkdir()
extracts=args.extracts or directory/'extracts'
inputs=extracts/'candidate_detection_masks.jsonl'
data={}
for ln in inputs.read_text().splitlines():
 r=json.loads(ln)
 data[r['sp'],r['cap']]=r
assert len(data)==12
with (extracts/'sample_groups.csv').open(encoding='utf-8-sig',newline='') as f:
 meta={r['sample_id']:r for r in csv.DictReader(f)}
alias={'At':'TAIR10','Os':'Rice'}
def detail(r):
 libs=r['libraries']; n=len(libs); rr=[meta[k] for k in libs]
 masks=r['masks']
 vals=np.array(list(map(int,masks)),dtype=np.uint32); w=np.array(list(masks.values()),dtype=np.int64)
 X=((vals[:,None]>>np.arange(n,dtype=np.uint32))&1).astype(float)
 sup=X.sum(axis=1).astype(int)
 dist=np.bincount(sup,weights=w,minlength=n+1).astype('int64')
 def same_group(i,j):
  a,b=rr[i],rr[j]
  t1,t2=a['组织(细口径)'],b['组织(细口径)']
  if t1!=t2:return 'Across tissues'
  if r['sp']!='Rice':return 'Between biological replicates within tissue'
  if a['条件/处理']!=b['条件/处理']:return 'Across conditions within tissue'
  if t1=='萌发胚':
   return ('Between batches of germinating-embryo replicate 1' if a['生物学重复']==b['生物学重复'] else 'Between germinating-embryo replicates within condition (batch × replicate 2)')
  return 'Between replicates within tissue and condition'
 jac={}
 for minimum in ([1] if n==2 else [1,2]):
  k=sup>=minimum; sub=X[k]; ww=w[k]; tot=int(ww.sum())
  car=sub.T@ww; ints=(sub.T*ww)@sub
  groups=collections.defaultdict(list)
  for i,j in itertools.combinations(range(n),2):
   den=car[i]+car[j]-ints[i,j]
   groups[same_group(i,j)].append(float(ints[i,j]/den if den else 1))
  jac[minimum]={g:[round(float(np.median(y)),4),*(round(float(z),4) for z in np.percentile(y,[25,75])),len(y),tot] for g,y in groups.items()}
 var={};pca=[]
 if n>2:
  tissue={}; cond={}
  for i,a in enumerate(rr):
   tissue.setdefault(a['组织(细口径)'],[]).append(i)
   cond.setdefault((a['组织(细口径)'],a['条件/处理']),[]).append(i)
  def ss(X,groups):
   out=np.zeros(X.shape[0])
   for ix in groups:
    a=X[:,ix];out+=((a-a.mean(axis=1,keepdims=True))**2).sum(axis=1)
   return out
  for minimum in (2,3):
   inv=int(w[(sup>=minimum)&(sup==n)].sum())
   k=(sup>=minimum)&(sup<n); sub=X[k]; ww=w[k]; tot=int(ww.sum())
   total=ss(sub,[list(range(n))]); within=ss(sub,tissue.values())
   if r['sp']=='Rice':
    residual=ss(sub,cond.values()); values=[total-within,within-residual,residual]
   else: values=[total-within,within]
   values=[a/total for a in values]
   stats=[]
   for v in values:
    x=np.repeat(v,ww)
    stats.append([round(100*float(np.average(v,weights=ww)),2),*(round(100*float(z),2) for z in np.percentile(x,[25,75]))])
   var[minimum]=(stats,round(100*float(np.average(values[-1]>values[0],weights=ww)),2),tot,inv)
  k=sup>=2;sub=X[k];ww=w[k];center=np.average(sub,axis=0,weights=ww)
  v=sub-center
  e=np.linalg.eigvalsh((v.T*ww)@v/(ww.sum()-1))[::-1];e=e/e.sum()*100
  pca=[[round(float(e[i]),4),round(float(sum(e[:i+1])),4)] for i in range(5)]
 ebit=sum(1<<i for i,a in enumerate(rr) if a['组织(细口径)']=='萌发胚' and str(a['生物学重复'])=='1')
 emb=int(w[(sup>=2)&((vals&~np.uint32(ebit))==0)].sum()) if r['sp']=='Rice' else 0
 return jac,var,pca,{int(i):int(v) for i,v in enumerate(dist) if i and v},emb
def workbook(name):
 return list(openpyxl.load_workbook(directory/name,read_only=True,data_only=True).active.values)
s3=workbook('Table_S3_Detection_Overlap.xlsx')
s4=workbook('Table_S4_Support_Stability.xlsx')
order=('Gh','Ga','Gr','F1','At','Os')
for cap in (1000000,):
 cache={sp:detail(data[alias.get(sp,sp),cap]) for sp in order}
 rows3=[]; rows4=[]; gap=[]
 for row in s3[2:8]:
  sp=row[0]; z=data[alias.get(sp,sp),cap]
  q=[sp,*z['tool_counts'],z['main_all'],z['union'],z['raw'],*z['exclusive']]
  if cap==50000:assert tuple(q)==tuple(row),('S3 mismatch',q,row)
  rows3.append(q)
 for idx,row in enumerate(s4[2:49],3):
  q=list(row);section,sp,metric,defs=q[:4]
  if sp not in cache:
   rows4.append(q); continue
  jac,va,pc,d,_=cache[sp]
  if section.startswith('A.'):
   group=1 if not defs.startswith('Support') else 2
   if group==2 and sp in order[:4]:q[10]=d[2]
   else:q[4:8]=jac[group][metric][:4];q[10]=jac[group][metric][4]
  elif section.startswith('B.'):
   k=2 if '≥2' in defs else 3
   stats,gt,n,inv=va[k]
   q[10]=n
   if metric.startswith('P('):q[4]=gt;q[11]='No invariant loci removed' if inv==0 else f'{inv} invariant loci removed'
   else:
    label=('Tissue','Within-tissue replicates or residuals') if sp=='At' else ('Detailed tissue','Condition within tissue','Within-tissue replicates, batch and residual')
    q[4:7]=stats[label.index(metric)]
  elif section=='C_PCA':
   q[4],q[9]=pc[int(metric[2:])-1]
  if cap==50000:
   for i,(a,b) in enumerate(zip(q,row)):
    if isinstance(a,(int,float)) and isinstance(b,(int,float)) and abs(a-b)>0.010001:gap.append((idx,i,a,b))
    elif a!=b and not (isinstance(a,(int,float)) and isinstance(b,(int,float))):gap.append((idx,i,a,b))
  rows4.append(q)
 if gap:
  print('BASELINE differences',gap[:25],file=sys.stderr)
  if any(i in (7,10) for _,i,_,_ in gap):raise ValueError('S4 pair or locus count disagreement')
 if cap==1000000:
  payload={'s3':rows3,'s4':rows4,'distribution':{sp:cache[sp][3] for sp in order},'embryo':cache['Os'][4],'support2_os':sum(v for k,v in cache['Os'][3].items() if k>=2)}
  (work/'prepared.json').write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False),encoding='utf-8')
  print('new union counts:',[(r[0],r[5]) for r in rows3], 'rows S4:',len(rows4), 'embryo:',cache['Os'][4])

