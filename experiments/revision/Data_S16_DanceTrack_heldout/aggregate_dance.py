"""Aggregate the 12 DanceTrack val runs (PLAN.json statistics)."""
import os,json,hashlib,pathlib,importlib.util
from functools import lru_cache
import numpy as np
X=pathlib.Path(__file__).resolve().parent; D=X.parent; R=pathlib.Path(os.environ['ACMOT_ROOT'])
W=pathlib.Path.home()/'acmot_work/dancetrack'
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
L=json.loads((D/'LOCK_BEFORE.json').read_text())['actual'];assert len(L)==12 and all(sha(R/k)==v for k,v in L.items()),'LOCK'
assert sha(X/'PLAN.json')==(X/'PLAN_SHA256.txt').read_text().split()[0],'PLAN'
sp=importlib.util.spec_from_file_location('te',R/'tools/v7/recent/te_eval.py');te=importlib.util.module_from_spec(sp);sp.loader.exec_module(te)
seqs=sorted(p.name for p in (W/'labels/val').iterdir());assert len(seqs)==25
smap=X/'seqmap_dancetrack_val.txt'
if not smap.exists(): smap.write_text('name\n'+'\n'.join(seqs)+'\n')
bench=dict(kind='mot',gt_folder=str(W/'labels/val'),seqmap=str(smap),benchmark='DanceTrack',split='val')
RUNS=X/'runs'
names=[f'DT_{h}_{a}_{c}' for h in ('official','ultra','ocsort') for c in ('orig','half') for a in ('NATIVE','V7f')]
per={}
for n in names:
 m=json.load(open(RUNS/n/'meta.json'));assert m['det_sha256'].startswith('a692fea4') and len(list((RUNS/n/'data').glob('*.txt')))==25
 e=te.evaluate(bench,RUNS,n);assert sorted(e)==seqs;per[n]={s:e[s]['pedestrian'] for s in seqs}
pooled={n:dict(te.combine([per[n][s] for s in seqs]),modes=json.load(open(RUNS/n/'meta.json'))['modes']) for n in names}
K=['HOTA','DetA','AssA','MOTA','IDF1','IDS','FP','FN']
def boot(a,b):
 @lru_cache(None)
 def comb(n,counts):
  return te.combine([per[n][s] for s,c in zip(seqs,counts) for _ in range(c)])
 rng=np.random.default_rng(42);draws=rng.integers(0,len(seqs),(10000,len(seqs)))
 smp={k:[] for k in K}
 for x in draws:
  c=tuple(np.bincount(x,minlength=len(seqs)));ra,rb=comb(a,c),comb(b,c)
  for k in K: smp[k].append(rb[k]-ra[k])
 one=(1,)*len(seqs);ma,mb=comb(a,one),comb(b,one);r={}
 for k in K:
  s=np.array(smp[k]);r[k]=dict(diff=mb[k]-ma[k],ci95=np.quantile(s,[.025,.975]).tolist())
  if k=='HOTA': r[k]['p_two_sided_bootstrap']=float(min(1.0,2*min((s>=0).mean(),(s<=0).mean())))
 dh=[te.combine([per[b][s]])['HOTA']-te.combine([per[a][s]])['HOTA'] for s in seqs]
 r['seq_wins_ties_losses']=[sum(d>=0.01 for d in dh),sum(abs(d)<0.01 for d in dh),sum(d<=-0.01 for d in dh)]
 r['per_seq_dHOTA']=dict(zip(seqs,map(float,dh)));return r
prim={}
for h in ('official','ultra','ocsort'):
 for c in ('orig','half'):
  prim[f'{h}_{c}']=boot(f'DT_{h}_NATIVE_{c}',f'DT_{h}_V7f_{c}');print(h,c,'dHOTA',round(prim[f'{h}_{c}']['HOTA']['diff'],3),prim[f'{h}_{c}']['HOTA']['ci95'],flush=True)
order=sorted(prim,key=lambda k:prim[k]['HOTA']['p_two_sided_bootstrap'])
for i,k in enumerate(order): prim[k]['HOTA']['p_holm']=min(1.0,max(prim[o]['HOTA']['p_two_sided_bootstrap']*(len(order)-j) for j,o in enumerate(order[:i+1])))
out=dict(plan_sha256=sha(X/'PLAN.json'),bench=bench,trackeval='12c8791 (te_eval.py)',motion_cue=None,device='Mac CPU',bootstrap='paired sequence, 10000 draws, seed 42, 95% percentile; two-sided p; Holm over 6',pooled=pooled,contrasts_V7f_minus_NATIVE=prim)
with open(X/'RESULTS.json','x') as f: json.dump(out,f,indent=1,default=float)
L2=json.loads((D/'LOCK_BEFORE.json').read_text())['actual'];assert all(sha(R/k)==v for k,v in L2.items())
print('AGGREGATE DONE')
