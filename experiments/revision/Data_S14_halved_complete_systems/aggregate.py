import os,hashlib,json,pathlib,pickle
from functools import lru_cache
import numpy as np
import trackeval
from tools.v7.mot17_eval_v7 import load_mot17_eval
X=pathlib.Path(__file__).parent; D=X.parent; R=pathlib.Path(os.environ['ACMOT_ROOT'])
h=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def integrity():
 L=json.loads((D/'LOCK_BEFORE.json').read_text())['actual']; assert len(L)==12 and all(h(R/k)==v for k,v in L.items())
integrity()
assert h(X/'PLAN.json')==(X/'PLAN_SHA256.txt').read_text().split()[0]
plan=json.loads((X/'PLAN.json').read_text()); seqs=plan['sequences']; keys=sorted(seqs)
me=load_mot17_eval()
ec=trackeval.Evaluator.get_default_eval_config()
ec.update(dict(USE_PARALLEL=False,PRINT_RESULTS=False,PRINT_CONFIG=False,OUTPUT_SUMMARY=False,OUTPUT_DETAILED=False,PLOT_CURVES=False,TIME_PROGRESS=False,DISPLAY_LESS_PROGRESS=True))
def te(folder,name):
 dc=trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
 dc.update(dict(GT_FOLDER=str(me.GT),TRACKERS_FOLDER=str(folder),BENCHMARK='MOT17',SPLIT_TO_EVAL='val',TRACKERS_TO_EVAL=[name],TRACKER_SUB_FOLDER='data',PRINT_CONFIG=False,SEQ_INFO=seqs))
 rr,err=trackeval.Evaluator(ec).evaluate([trackeval.datasets.MotChallenge2DBox(dc)],[trackeval.metrics.HOTA(),trackeval.metrics.CLEAR(),trackeval.metrics.Identity()])
 return {s:rr['MotChallenge2DBox'][name][s]['pedestrian'] for s in keys}
# ConfTrack halved: per-sequence manifests must match the prediction files
for s in keys:
 j=json.loads((X/'conftrack'/(s+'.result.json')).read_text())
 assert j['sequence']==s and j['frames']==seqs[s] and j['frozen_files_match']==12 and j['plan_sha256']==h(X/'PLAN.json') and j['detections_sha256']==plan['det_sha']
 assert h(X/'conftrack/runs/MOT17-val/ConfTrackHalved/data'/(s+'.txt'))==j['prediction_sha256']
a=json.loads((X/'adaptrack/RESULT.json').read_text()); assert a['plan_sha256']==h(X/'PLAN.json')
ref={}
ref['ConfTrackHalved']=te(X/'conftrack/runs','ConfTrackHalved')
ref['AdapTrackHalved']=te(X/'adaptrack/runs','AdapTrackHalved')
for name in ('BY_official_st_V7f_t_scale05','BY_official_st_NATIVE_t_scale05'):
 f=D/'phase1/runs/MOT17-val'/name/'trackeval_per_seq.pkl'
 for s in keys:
  assert json.loads((X/'conftrack'/(s+'.result.json')).read_text())['reference'][name]['cache_sha256']==h(f)
 ref[name]=pickle.loads(f.read_bytes()); assert set(ref[name])==set(seqs)
pooled={k:me.combine([z[s] for s in keys]) for k,z in ref.items()}
per={s:{k:me.combine([z[s]]) for k,z in ref.items()} for s in keys}
B='BY_official_st_V7f_t_scale05'
def boot(comp):
 @lru_cache(None)
 def delta(counts):
  ids=[s for s,c in zip(keys,counts) for _ in range(c)]
  return me.combine([ref[comp][s] for s in ids])['HOTA']-me.combine([ref[B][s] for s in ids])['HOTA']
 rng=np.random.default_rng(42)
 smp=np.array([delta(tuple(np.bincount(x,minlength=len(keys)))) for x in rng.integers(0,len(keys),(10000,len(keys)))])
 d=delta((1,)*len(keys)); p=min(1.0,2*min((smp>=0).mean(),(smp<=0).mean()))
 return dict(delta_HOTA=d,ci95=np.quantile(smp,[.025,.975]).tolist(),p_two_sided_bootstrap=float(p))
prim={c:boot(c) for c in ('ConfTrackHalved','AdapTrackHalved')}
order=sorted(prim,key=lambda c:prim[c]['p_two_sided_bootstrap'])
for i,c in enumerate(order): prim[c]['p_holm']=min(1.0,max(prim[o]['p_two_sided_bootstrap']*(len(order)-j) for j,o in enumerate(order[:i+1])))
cf=json.loads((D/'extra_conftrack_full_match_20261202_v1/AGGREGATE.json').read_text())['pooled']['ConfTrackFull']
drop=dict(ConfTrack=dict(original_HOTA=cf['HOTA'],original_source='extra_conftrack_full_match_20261202_v1/AGGREGATE.json',halved_HOTA=pooled['ConfTrackHalved']['HOTA']),
 AdapTrack=dict(original_HOTA=71.22,original_source='manuscript V95 complete-system comparison (Data S11), T4 run',halved_HOTA=pooled['AdapTrackHalved']['HOTA']))
for v in drop.values(): v['drop']=v['halved_HOTA']-v['original_HOTA']
integrity()
keep=['HOTA','DetA','AssA','MOTA','IDF1','FP','FN','IDS']
z=dict(status='COMPLETE',plan_sha256=h(X/'PLAN.json'),
 pooled={k:{m:float(v[m]) for m in keep} for k,v in pooled.items()},
 per_sequence={s:{k:{m:float(v[m]) for m in keep} for k,v in d.items()} for s,d in per.items()},
 primary_vs=B,primary=prim,secondary_drop=drop,
 adaptrack_note='AdapTrack filters candidates below conf_thresh 0.6 (MOT17) before tracking; after halving no candidate reaches 0.6 (adaptrack/RESULT.json counts), so its output is empty by code path; see adaptrack/DECISION.md.',
 conftrack_note='ConfTrack run on MPS FP32 with the original-score runner and only the score change; see conftrack/RUNNER_NOTE.md.')
(X/'RESULTS.json').open('x').write(json.dumps(z,indent=2)+'\n');print(json.dumps(dict(pooled=z['pooled'],primary=prim,drop=drop),indent=1))
