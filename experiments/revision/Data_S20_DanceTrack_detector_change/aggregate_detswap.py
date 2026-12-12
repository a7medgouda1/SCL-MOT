"""Aggregate the 18 DanceTrack detector-swap runs (PLAN.json statistics)."""
import os,json,hashlib,pathlib,importlib.util,pickle
from functools import lru_cache
import numpy as np
X=pathlib.Path(__file__).resolve().parent; D=X.parent; R=pathlib.Path(os.environ['ACMOT_ROOT'])
W=pathlib.Path.home()/'acmot_work/dancetrack'
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def lockcheck():
 L=json.loads((D/'LOCK_BEFORE.json').read_text())['actual'];assert len(L)==12 and all(sha(R/k)==v for k,v in L.items()),'LOCK'
lockcheck()
assert sha(X/'PLAN.json')==(X/'PLAN_SHA256.txt').read_text().split()[0],'PLAN'
sp=importlib.util.spec_from_file_location('te',R/'tools/v7/recent/te_eval.py');te=importlib.util.module_from_spec(sp);sp.loader.exec_module(te)
seqs=sorted(p.name for p in (W/'labels/val').iterdir());assert len(seqs)==25
smap=X/'seqmap_dancetrack_val.txt'
if not smap.exists(): smap.write_text('name\n'+'\n'.join(seqs)+'\n')
bench=dict(kind='mot',gt_folder=str(W/'labels/val'),seqmap=str(smap),benchmark='DanceTrack',split='val')
RUNS=X/'runs'; DETS=('yolov8n','rtdetr_l'); HOSTS=('official','ultra','ocsort'); GATE=dict(official=0.6,ultra=0.25,ocsort=0.6)
dmeta={d:json.loads((X/'colab/result'/f'det_{d}_736.json').read_text()) for d in DETS}
names=[f'DS_{d}_{h}_{a}' for d in DETS for h in HOSTS for a in ('NATIVE','V7f','THR')]
per={}
for n in names:
 m=json.load(open(RUNS/n/'meta.json'));d=n.split('_')[1] if not n.startswith('DS_rtdetr_l') else 'rtdetr_l'
 assert m['det_sha256']==dmeta[d]['pickle_sha256'] and len(list((RUNS/n/'data').glob('*.txt')))==25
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
def holm(fam):
 order=sorted(fam,key=lambda k:fam[k]['HOTA']['p_two_sided_bootstrap'])
 for i,k in enumerate(order): fam[k]['HOTA']['p_holm']=min(1.0,max(fam[o]['HOTA']['p_two_sided_bootstrap']*(len(order)-j) for j,o in enumerate(order[:i+1])))
prim={f'{d}_{h}':boot(f'DS_{d}_{h}_NATIVE',f'DS_{d}_{h}_V7f') for d in DETS for h in HOSTS}; holm(prim)
sec={f'{d}_{h}':boot(f'DS_{d}_{h}_THR',f'DS_{d}_{h}_V7f') for d in DETS for h in HOSTS}; holm(sec)
for k in prim: print('V7f-NATIVE',k,round(prim[k]['HOTA']['diff'],3),[round(v,3) for v in prim[k]['HOTA']['ci95']],'holm',round(prim[k]['HOTA']['p_holm'],4),prim[k]['seq_wins_ties_losses'],flush=True)
for k in sec: print('V7f-THR',k,round(sec[k]['HOTA']['diff'],3),[round(v,3) for v in sec[k]['HOTA']['ci95']],'holm',round(sec[k]['HOTA']['p_holm'],4),flush=True)
share={}
for d in DETS:
 dets=pickle.load(open(X/'colab/result'/f'det_{d}_736.pickle','rb'));sc=np.concatenate([a[:,4] for s in dets for a in dets[s].values() if len(a)])
 share[d]={h:float((sc>=g).mean()) for h,g in GATE.items()}|dict(n=int(len(sc)),median=float(np.median(sc)))
tt=json.loads((D/'extra_dancetrack_heldout_20261210_v1/RESULTS.json').read_text())
ref={k:v['HOTA'] for k,v in tt['pooled'].items() if k.endswith('_orig')}
out=dict(plan_sha256=sha(X/'PLAN.json'),bench=bench,trackeval='12c8791 (te_eval.py)',motion_cue=None,device='Mac CPU (tracking); detections on one Colab GPU',
 detectors={d:{k:dmeta[d][k] for k in ('gpu','device','torch','ultralytics','n_detections','score_quantiles','pickle_sha256','weights_sha256','suppression','resolution','floor')} for d in DETS},
 candidate_share_at_or_above_gate=share,tracktrack_yolox_original_HOTA_DataS16=ref,
 bootstrap='paired sequence, 10000 draws, seed 42, 95% percentile; two-sided p; Holm over 6 per family',
 pooled=pooled,primary_V7f_minus_NATIVE=prim,secondary_V7f_minus_THR=sec)
with open(X/'RESULTS.json','x') as f: json.dump(out,f,indent=1,default=float)
lockcheck();print('AGGREGATE DONE')
