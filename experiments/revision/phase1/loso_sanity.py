import os,sys,pathlib,json,time,hashlib,subprocess,contextlib,io,shutil
from tools.v7.mot17_eval_v7 import load_mot17_eval
r=pathlib.Path(os.environ['ACMOT_ROOT']);d=r/'research/final/revision_tvc_2026_12';p=d/'phase1';e=pathlib.Path(os.environ['ACMOT_EXT']);t=time.monotonic()
lock=json.loads((d/'LOCK_BEFORE.json').read_text())['actual'];assert all(hashlib.sha256((r/n).read_bytes()).hexdigest()==h for n,h in lock.items())
full=json.loads((p/'C2_full.json').read_text());assert len(full['conditions'])==18
me=load_mot17_eval();stage=p/'LOSO_sanity_boost_isolated';assert not stage.exists();shutil.copytree(p/'boost_isolated',stage)
hosts={'ByteTrack (official setting)':'official','ByteTrack (ultralytics setting)':'ultra','OC-SORT':'ocsort','BoostTrack online':'boost'}
rows=[]
def save():
 (p/'LOSO_sanity.json').write_text(json.dumps({'protocol':'Unshifted only. Rolling source contains candidates from preceding 10 frames of target sequence; expanding source all preceding frames from same sequence, reset at sequence start. Reference is all unshifted scores from six other sequences of same stream, candidate-weighted. Source tie midrank = first zero-based index +(count-1)/2. Scale to reference index r*(Nref-1)/max(1,Nsource-1). Linear interpolation over sorted reference scores; then interpolate current scores between unique sorted source knots and their mapped values; tails clipped. If history empty, current scores unchanged. Source singleton maps to minimum reference. No GT used in mapping. Float32 for BoostTrack, float64 other hosts. GT count uses category 1, conf>0 in original val-half annotations. Counts above assoc threshold include all raw emitted boxes before host filtering, including BoostTrack before internal confidence boosting. No labels used for selection.','conditions':rows,'wall_seconds':time.monotonic()-t},indent=2)+'\n')
for label,host in hosts.items():
 st=time.monotonic();c=next(x for x in full['conditions'] if x['host']==label and x['transform']=='identity');control=full['controls'][label];q={'host':label,'baseline':control['baseline']['metrics'],'rolling_loso':c['variants']['loso']['metrics'],'status':'RUNNING'};rows.append(q);save()
 for variant in ['rolling','expanding']:
  name=f'QM_{host}_identity_loso_{variant}_sanity';env=dict(os.environ,ACMOT_EXT=str(stage if host=='boost' else e))
  cmd=[sys.executable,'-B',str(p/'namespace_wrapper.py'),str(p/'loso_sanity_worker.py'),host,variant,name]
  with (p/(name+'.log')).open('x') as f:cp=subprocess.run(cmd,env=env,cwd=p,stdout=f,stderr=subprocess.STDOUT,timeout=240)
  assert cp.returncode==0,name
  q[variant+'_counts']=json.loads((p/f'LOSO_sanity_{host}_{variant}_counts.json').read_text());save()
  if variant=='expanding':
   with contextlib.redirect_stdout(io.StringIO()):q['expanding_loso']=me.table(p/'LOSO_sanity_runs',[name])[name]
   save()
 q['status']='PASS';q['seconds']=time.monotonic()-st;save()
 print('SANITY',host,'baseline',q['baseline']['pooled']['HOTA'],'rolling',q['rolling_loso']['pooled']['HOTA'],'expanding',q['expanding_loso']['pooled']['HOTA'],flush=True)
 for s in me.SEQS:
  a=q['rolling_counts']['counts'][s];print(s,q['baseline']['per_seq'][s]['HOTA'],q['rolling_loso']['per_seq'][s]['HOTA'],q['expanding_loso']['per_seq'][s]['HOTA'],a['mean_before'],a['mean_after'],a['mean_gt'],flush=True)
assert all(hashlib.sha256((r/n).read_bytes()).hexdigest()==h for n,h in lock.items());print('SANITY COMPLETE',time.monotonic()-t,'LOCK',len(lock),flush=True)
