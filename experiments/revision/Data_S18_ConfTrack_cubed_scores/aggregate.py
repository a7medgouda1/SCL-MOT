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
ref={};above={};dev=set()
for name in ('ConfTrack_pow3_colab','ConfTrack_orig_colab'):
 above[name]={}
 for s in keys:
  j=json.loads((X/(name+'_'+s+'.result.json')).read_text())
  assert j['sequence']==s and j['frames']==seqs[s] and j['frozen_files_match']==12 and j['plan_sha256']==h(X/'PLAN.json') and j['detections_sha256']==plan['det_sha']
  assert h(X/'runs/MOT17-val'/name/'data'/(s+'.txt'))==j['prediction_sha256']
  above[name][s]=j['candidates_at_or_above_high_thr']; dev.add(j['device'])
 ref[name]=te(X/'runs',name)
REFS=('BY_official_st_V7f_t_pow3','BY_official_st_NATIVE_t_pow3','BY_official_st_V7f','BY_official_st_BASELINE')
src={}
for name in REFS:
 f=D/'phase1/runs/MOT17-val'/name/'trackeval_per_seq.pkl'; src[name]=h(f)
 ref[name]=pickle.loads(f.read_bytes()); assert set(keys)<=set(ref[name]); ref[name]={s:ref[name][s] for s in keys}
pooled={k:me.combine([z[s] for s in keys]) for k,z in ref.items()}
per={s:{k:me.combine([z[s]]) for k,z in ref.items()} for s in keys}
def boot(a,b):
 @lru_cache(None)
 def delta(counts):
  ids=[s for s,c in zip(keys,counts) for _ in range(c)]
  return me.combine([ref[a][s] for s in ids])['HOTA']-me.combine([ref[b][s] for s in ids])['HOTA']
 rng=np.random.default_rng(42)
 smp=np.array([delta(tuple(np.bincount(x,minlength=len(keys)))) for x in rng.integers(0,len(keys),(10000,len(keys)))])
 d=delta((1,)*len(keys)); p=min(1.0,2*min((smp>=0).mean(),(smp<=0).mean()))
 return dict(a=a,b=b,delta_HOTA=float(d),ci95=np.quantile(smp,[.025,.975]).tolist(),p_two_sided_bootstrap=float(p),n=len(keys))
primary=boot('BY_official_st_V7f_t_pow3','ConfTrack_pow3_colab')
secondary=dict(native_minus_conftrack_pow3=boot('BY_official_st_NATIVE_t_pow3','ConfTrack_pow3_colab'),
 scl_minus_conftrack_orig_colab=boot('BY_official_st_V7f','ConfTrack_orig_colab'))
H=lambda k:float(pooled[k]['HOTA'])
ratios=dict(ConfTrack_colab=H('ConfTrack_pow3_colab')/H('ConfTrack_orig_colab'),ByteTrack_SCL=H('BY_official_st_V7f_t_pow3')/H('BY_official_st_V7f'),ByteTrack_native=H('BY_official_st_NATIVE_t_pow3')/H('BY_official_st_BASELINE'))
cf=json.loads((D/'extra_conftrack_full_match_20261202_v1/AGGREGATE.json').read_text())['pooled']['ConfTrackFull']
device_check=dict(conftrack_orig_mps_HOTA=float(cf['HOTA']),conftrack_orig_colab_HOTA=H('ConfTrack_orig_colab'),diff=H('ConfTrack_orig_colab')-float(cf['HOTA']))
integrity()
keep=['HOTA','DetA','AssA','MOTA','IDF1','FP','FN','IDS']
z=dict(status='COMPLETE',plan_sha256=h(X/'PLAN.json'),device=sorted(dev),reference_sha256=src,
 pooled={k:{m:float(v[m]) for m in keep} for k,v in pooled.items()},
 per_sequence={s:{k:{m:float(v[m]) for m in keep} for k,v in d.items()} for s,d in per.items()},
 primary=primary,secondary=secondary,hota_ratio_pow3_over_orig=ratios,device_check=device_check,candidates_at_or_above_0p60=above)
(X/'RESULTS.json').open('x').write(json.dumps(z,indent=2)+'\n')
print(json.dumps(dict(pooled={k:round(v['HOTA'],3) for k,v in z['pooled'].items()},primary=primary,secondary=secondary,ratios=ratios,device_check=device_check),indent=1))
