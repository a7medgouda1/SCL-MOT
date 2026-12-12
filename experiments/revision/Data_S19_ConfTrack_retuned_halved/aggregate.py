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
C='ConfTrackHalvedRetuned'
for s in keys:
 j=json.loads((X/'conftrack'/(s+'.result.json')).read_text())
 assert j['status']=='COMPLETE_HALVED_RETUNED' and j['sequence']==s and j['frames']==seqs[s] and j['frozen_files_match']==12
 assert j['plan_sha256']==h(X/'PLAN.json') and j['detections_sha256']==plan['det_sha']
 assert h(X/'conftrack/runs/MOT17-val'/C/'data'/(s+'.txt'))==j['prediction_sha256']
ref={C:te(X/'conftrack/runs',C)}
for name in ('BY_official_st_V7f_t_scale05','BY_official_st_NATIVE_t_scale05'):
 f=D/'phase1/runs/MOT17-val'/name/'trackeval_per_seq.pkl'
 for s in keys:
  assert json.loads((X/'conftrack'/(s+'.result.json')).read_text())['reference'][name]['cache_sha256']==h(f)
 ref[name]=pickle.loads(f.read_bytes()); assert set(ref[name])==set(seqs)
pooled={k:me.combine([z[s] for s in keys]) for k,z in ref.items()}
per={s:{k:me.combine([z[s]]) for k,z in ref.items()} for s in keys}
B='BY_official_st_V7f_t_scale05'
@lru_cache(None)
def delta(counts):
 ids=[s for s,c in zip(keys,counts) for _ in range(c)]
 return me.combine([ref[B][s] for s in ids])['HOTA']-me.combine([ref[C][s] for s in ids])['HOTA']
rng=np.random.default_rng(42)
smp=np.array([delta(tuple(np.bincount(x,minlength=len(keys)))) for x in rng.integers(0,len(keys),(10000,len(keys)))])
d=delta((1,)*len(keys)); p=min(1.0,2*min((smp>=0).mean(),(smp<=0).mean()))
prim=dict(contrast=B+' minus '+C,delta_HOTA=d,ci95=np.quantile(smp,[.025,.975]).tolist(),p_two_sided_bootstrap=float(p),
 seq_wins=int(sum(per[s][B]['HOTA']>per[s][C]['HOTA'] for s in keys)))
cf=json.loads((D/'extra_conftrack_full_match_20261202_v1/AGGREGATE.json').read_text())['pooled']['ConfTrackFull']
sec=dict(ConfTrack_original_HOTA=cf['HOTA'],retuned_over_original=pooled[C]['HOTA']/cf['HOTA'],SCL_halved_over_retuned=pooled[B]['HOTA']/pooled[C]['HOTA'])
integrity()
keep=['HOTA','DetA','AssA','MOTA','IDF1','FP','FN','IDS']
z=dict(status='COMPLETE',plan_sha256=h(X/'PLAN.json'),
 pooled={k:{m:float(v[m]) for m in keep} for k,v in pooled.items()},
 per_sequence={s:{k:{m:float(v[m]) for m in keep} for k,v in dd.items()} for s,dd in per.items()},
 primary=prim,secondary=sec,
 reid=dict((s,json.loads((X/'conftrack'/(s+'.result.json')).read_text())['embeddings']) for s in keys))
(X/'RESULTS.json').open('x').write(json.dumps(z,indent=2)+'\n');print(json.dumps(dict(pooled=z['pooled'],primary=prim,secondary=sec),indent=1))
